"""CockroachDB-style RaftTransport Replication Interceptor (§5, p.15 & §6.3, p.18).

Demonstrates non-intrusive integration of GeoCoCo into Raft-based geo-distributed SQL databases:
intercepts `AppendEntries` / `Heartbeat` replication streams at the `RaftTransport` layer to exploit
latency-aware group relays, TIV forwarding, and replication-log white-data deduplication while
strictly preserving standard Raft majority quorum commit semantics (`floor(N/2) + 1`).
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from geococo.config import GeoCoCoConfig
from geococo.crdt.delta_crdt import EpochDeltaBatch
from geococo.db.multimaster import DbBenchmarkMetrics, TransactionSpec
from geococo.filter.white_data_filter import TaskPreservedFilter
from geococo.planner.baselines import GroupingOrchestrator
from geococo.planner.models import GroupPlan
from geococo.transport.tcp_overlay import TcpOverlayClusterTransport
from geococo.crdt.delta_crdt import UpdateOp


@dataclass
class RaftAppendEntriesBatch:
    """Represents a Raft log replication batch emitted by a range leaseholder/leader."""

    term: int
    leader_id: int
    batch_seq: int
    entries: List[UpdateOp]


class RaftGeoCoCoCluster:
    """Evaluates native RaftTransport vs. GeoCoCo-enhanced RaftTransport across geo-regions."""

    def __init__(
        self,
        config: GeoCoCoConfig,
        initial_latency_ms: np.ndarray,
        enable_geococo: bool = True,
        seed: int = 42,
    ) -> None:
        self.config = config
        self.num_nodes = config.num_nodes
        self.enable_geococo = enable_geococo
        self.quorum_size = (self.num_nodes // 2) + 1
        self.orchestrator = GroupingOrchestrator(config.planner, seed=seed)
        self.filter_engine = TaskPreservedFilter(config.filter)
        self.transport = TcpOverlayClusterTransport(
            num_nodes=self.num_nodes,
            config=config.transport,
            latency_matrix_ms=initial_latency_ms,
            seed=seed,
        )
        self._plan: GroupPlan = self.orchestrator.compute_plan(initial_latency_ms)
        for nid in range(self.num_nodes):
            self.transport.register_handler(nid, self._handle_raft_rpc)

    async def _handle_raft_rpc(self, header: Dict[str, object], body: bytes) -> bytes:
        return b"APPEND_ACK"

    async def start(self) -> None:
        await self.transport.start()

    async def stop(self) -> None:
        await self.transport.stop()

    def _compute_quorum_commit_latency_ms(
        self,
        leader_id: int,
        raw_lat: np.ndarray,
        payload_kb: float,
        wan_bw_mbps: float = 40.0,
    ) -> float:
        """Compute majority-quorum Raft commit RTT from `leader_id` with or without GeoCoCo."""
        msg_ser_ms = (payload_kb * 8.0 * 1024.0) / (max(1.0, wan_bw_mbps) * 1e6) * 1000.0
        follower_rtts: List[float] = [0.0]  # Leader itself counts as 1 vote

        if not self.enable_geococo or self._plan.is_flat_baseline:
            # Native RaftTransport: leader sends (N-1) direct WAN streams concurrently
            fanout_penalty = (self.num_nodes - 1) * msg_ser_ms
            for f in range(self.num_nodes):
                if f != leader_id:
                    rtt = float(raw_lat[leader_id, f] + raw_lat[f, leader_id]) + fanout_penalty
                    follower_rtts.append(rtt)
        else:
            # GeoCoCo RaftTransport hook:
            # 1) Direct TIV-aware 2-hop relay for single/intra-group followers
            # 2) Consolidated 1-stream WAN push to remote group aggregator `f_agg` + intra-group fanout,
            #    with lightweight ACK returning along TIV-optimized path `plan.link_latency(f, leader)`.
            plan = self._plan
            intra_ratio = max(0.0, float(self.config.evaluation.intra_to_wan_serialization_ratio))
            inter_fanout_penalty = max(1, plan.num_groups - 1) * msg_ser_ms

            for f in range(self.num_nodes):
                if f == leader_id:
                    continue
                if plan.group_of(f) == plan.group_of(leader_id):
                    rtt = (
                        plan.link_latency(leader_id, f, raw_lat)
                        + plan.link_latency(f, leader_id, raw_lat)
                        + intra_ratio * msg_ser_ms
                    )
                else:
                    f_agg = plan.aggregator_for(f)
                    fwd = (
                        plan.link_latency(leader_id, f_agg, raw_lat)
                        + (0.0 if f == f_agg else plan.link_latency(f_agg, f, raw_lat) + intra_ratio * msg_ser_ms)
                    )
                    ack = plan.link_latency(f, leader_id, raw_lat)
                    tiv_direct_rtt = (
                        plan.link_latency(leader_id, f, raw_lat)
                        + plan.link_latency(f, leader_id, raw_lat)
                        + inter_fanout_penalty
                    )
                    rtt = min(tiv_direct_rtt, fwd + ack + inter_fanout_penalty)
                follower_rtts.append(rtt)

        follower_rtts.sort()
        return float(follower_rtts[self.quorum_size - 1])

    async def run_ycsb_workload(
        self,
        workload_name: str,
        epoch_transactions: List[List[TransactionSpec]],
        trace_fn: Optional[object] = None,
        wan_bandwidth_mbps: Optional[float] = None,
    ) -> DbBenchmarkMetrics:
        """Execute YCSB workload across range leaders and measure quorum throughput & p99 latency."""
        eval_cfg = self.config.evaluation
        eff_wan_bw = wan_bandwidth_mbps if wan_bandwidth_mbps is not None else eval_cfg.wan_bandwidth_mbps
        use_wall_clock = eval_cfg.timing_mode == "wall_clock"

        self.transport.stats.reset(self.num_nodes)
        t0 = time.perf_counter()

        committed = 0
        pruned_ops = 0
        tx_latencies: List[float] = []
        sim_total_ms = 0.0

        for r_idx, txs in enumerate(epoch_transactions, start=1):
            t_batch0 = time.perf_counter()
            raw_lat = trace_fn(r_idx - 1) if callable(trace_fn) else self.transport._latency_ms
            if self.enable_geococo and r_idx % 10 == 1:
                self._plan = self.orchestrator.compute_plan(raw_lat)
            self.transport.set_latency_matrix(raw_lat)

            # Partition write txs by range leader (hash of primary key % num_nodes)
            leader_writes: Dict[int, List[UpdateOp]] = {i: [] for i in range(self.num_nodes)}
            ro_cnt = 0
            for seq, tx in enumerate(txs, start=1):
                if tx.is_read_only:
                    ro_cnt += 1
                    tx_latencies.append(0.8)
                else:
                    w_key, op_k, val = tx.writes[0]
                    leader = hash(w_key) % self.num_nodes
                    leader_writes[leader].append(
                        UpdateOp(
                            tx_id=tx.tx_id,
                            origin_node=leader,
                            epoch_id=r_idx,
                            key=w_key,
                            op_kind=op_k,
                            value=val,
                            version=(r_idx, seq, leader),
                        )
                    )

            rpc_tasks = []
            batch_max_quorum_ms = 1.5
            write_ops_in_round = 0
            for leader, ops in leader_writes.items():
                if not ops:
                    continue
                write_ops_in_round += len(ops)
                if self.enable_geococo and self.config.filter.enabled:
                    kept, _, fstats = self.filter_engine.filter_updates(ops)
                    pruned_ops += fstats.total_pruned_ops
                else:
                    kept = ops

                batch_bytes = EpochDeltaBatch(r_idx, leader, kept).to_bytes()
                payload_kb = max(4.0, len(batch_bytes) / 1024.0)

                if not self.enable_geococo or self._plan.is_flat_baseline:
                    for f in range(self.num_nodes):
                        if f != leader:
                            rpc_tasks.append(
                                self.transport.send_rpc(
                                    leader, f, {"epoch_id": r_idx, "stage": "RAFT_AE"}, batch_bytes, None, True
                                )
                            )
                else:
                    l_agg = self._plan.aggregator_for(leader)
                    if leader != l_agg:
                        rpc_tasks.append(
                            self.transport.send_rpc(
                                leader,
                                l_agg,
                                {"epoch_id": r_idx, "stage": "RAFT_S1"},
                                batch_bytes,
                                self._plan.get_relay(leader, l_agg),
                                False,
                            )
                        )
                    for g_idx in range(self._plan.num_groups):
                        agg = self._plan.group_aggregators[g_idx]
                        if agg != l_agg:
                            rpc_tasks.append(
                                self.transport.send_rpc(
                                    l_agg,
                                    agg,
                                    {"epoch_id": r_idx, "stage": "RAFT_S2"},
                                    batch_bytes,
                                    self._plan.get_relay(l_agg, agg),
                                    True,
                                )
                            )
                        for m in self._plan.group_members[g_idx]:
                            if m != agg and m != leader:
                                rpc_tasks.append(
                                    self.transport.send_rpc(
                                        agg,
                                        m,
                                        {"epoch_id": r_idx, "stage": "RAFT_S3"},
                                        batch_bytes,
                                        self._plan.get_relay(agg, m),
                                        False,
                                    )
                                )

                if not use_wall_clock:
                    q_ms = self._compute_quorum_commit_latency_ms(
                        leader, raw_lat, payload_kb=payload_kb, wan_bw_mbps=eff_wan_bw
                    ) + eval_cfg.local_tx_exec_overhead_ms
                    batch_max_quorum_ms = max(batch_max_quorum_ms, q_ms)
                    for _ in ops:
                        tx_latencies.append(q_ms)

            if rpc_tasks:
                await asyncio.gather(*rpc_tasks, return_exceptions=True)

            if use_wall_clock:
                real_batch_ms = (time.perf_counter() - t_batch0) * 1000.0
                for _ in range(write_ops_in_round):
                    tx_latencies.append(real_batch_ms)
                sim_total_ms += real_batch_ms
            else:
                sim_total_ms += batch_max_quorum_ms

            committed += len(txs)

        wall_sec = max(1e-6, time.perf_counter() - t0)
        if use_wall_clock:
            effective_sec = wall_sec
        else:
            raft_pipeline_factor = max(1.0, float(eval_cfg.raft_pipeline_concurrency))
            effective_sec = max(1e-6, (sim_total_ms / 1000.0) / raft_pipeline_factor)
        ops_s = committed / effective_sec
        lat_arr = np.array(tx_latencies, dtype=np.float64) if tx_latencies else np.zeros(1)

        return DbBenchmarkMetrics(
            strategy_name="geococo_crdb" if self.enable_geococo else "native_crdb",
            workload_name=workload_name,
            total_committed_tx=committed,
            committed_new_order_tx=0,
            aborted_tx=0,
            simulated_elapsed_sec=effective_sec,
            wall_elapsed_sec=wall_sec,
            ops_per_sec=float(ops_s),
            tpm_total=float(ops_s * 60.0),
            tpm_c=0.0,
            p50_latency_ms=float(np.percentile(lat_arr, 50)),
            p95_latency_ms=float(np.percentile(lat_arr, 95)),
            p99_latency_ms=float(np.percentile(lat_arr, 99)),
            total_wire_bytes=self.transport.stats.total_wire_bytes,
            inter_group_wan_bytes=self.transport.stats.inter_group_wan_bytes,
            pruned_white_ops=pruned_ops,
        )

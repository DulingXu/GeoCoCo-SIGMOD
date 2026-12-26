"""CockroachDB-style RaftTransport Replication Interceptor (§5, p.15 & §6.3, p.18).

Demonstrates non-intrusive integration of GeoCoCo into Raft-based geo-distributed SQL databases:
intercepts `AppendEntries` / `Heartbeat` replication streams at the `RaftTransport` layer to exploit
latency-aware group relays, TIV forwarding, and replication-log white-data deduplication while
strictly preserving standard Raft majority quorum commit semantics (`floor(N/2) + 1`).
"""

from __future__ import annotations

import asyncio
import time
import zlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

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
        self._epoch_id: int = 0
        self._lease_valid_until_epoch: Dict[int, int] = {}
        for nid in range(self.num_nodes):
            self.transport.register_handler(nid, self._handle_raft_rpc)

    async def _handle_raft_rpc(self, header: Dict[str, object], body: bytes) -> bytes:
        return b"APPEND_ACK"

    async def start(self) -> None:
        await self.transport.start()

    async def stop(self) -> None:
        await self.transport.stop()

    def _select_range_leader(self, key: str, surviving: List[int]) -> int:
        h = zlib.crc32(key.encode("utf-8"))
        primary = int(h % self.num_nodes)
        if not self.transport.is_node_failed(primary):
            return primary
        if len(surviving) >= self.quorum_size:
            return surviving[int(h % len(surviving))]
        return primary

    async def _try_raft_rpc(
        self,
        src: int,
        dst: int,
        epoch_id: int,
        stage: str,
        payload: bytes,
        relay: Optional[int],
        is_inter: bool,
    ) -> tuple[bool, int]:
        try:
            resp = await self.transport.send_rpc(
                src=src,
                dst=dst,
                header={"epoch_id": epoch_id, "stage": stage},
                raw_payload=payload,
                relay_node=relay,
                is_inter_group=is_inter,
            )
            return (resp == b"APPEND_ACK"), dst
        except Exception:
            return False, dst

    async def _replicate_from_leader(
        self,
        leader: int,
        epoch_id: int,
        batch_bytes: bytes,
        stage_prefix: str = "RAFT",
    ) -> Set[int]:
        """Replicate a Raft batch/heartbeat from `leader` and return the set of ACKed replicas."""
        if self.transport.is_node_failed(leader):
            return set()

        ack_nodes: Set[int] = {leader}
        if not self.enable_geococo or self._plan.is_flat_baseline:
            coros = [
                self._try_raft_rpc(leader, f, epoch_id, f"{stage_prefix}_AE", batch_bytes, None, True)
                for f in range(self.num_nodes)
                if f != leader
            ]
            if coros:
                for ok, dst in await asyncio.gather(*coros):
                    if ok:
                        ack_nodes.add(dst)
            return ack_nodes

        plan = self._plan
        l_agg = plan.aggregator_for(leader)
        hub = leader
        if leader != l_agg:
            ok_s1, _ = await self._try_raft_rpc(
                leader,
                l_agg,
                epoch_id,
                f"{stage_prefix}_S1",
                batch_bytes,
                plan.get_relay(leader, l_agg),
                False,
            )
            if ok_s1:
                ack_nodes.add(l_agg)
                hub = l_agg
            elif not self.config.transport.failover_to_direct:
                return ack_nodes

        s2_coros = []
        remote_aggs: List[tuple[int, int]] = []
        for g_idx in range(plan.num_groups):
            agg = plan.group_aggregators[g_idx]
            if agg != hub and agg != leader:
                remote_aggs.append((g_idx, agg))
                s2_coros.append(
                    self._try_raft_rpc(
                        hub,
                        agg,
                        epoch_id,
                        f"{stage_prefix}_S2",
                        batch_bytes,
                        plan.get_relay(hub, agg) if hub == l_agg else None,
                        True,
                    )
                )

        own_group = plan.group_of(hub)
        for m in plan.group_members[own_group]:
            if m != hub and m != leader:
                s2_coros.append(
                    self._try_raft_rpc(
                        hub,
                        m,
                        epoch_id,
                        f"{stage_prefix}_S3",
                        batch_bytes,
                        plan.get_relay(hub, m) if hub == l_agg else None,
                        False,
                    )
                )

        reached_aggs: Set[int] = set()
        if s2_coros:
            for ok, dst in await asyncio.gather(*s2_coros):
                if ok:
                    ack_nodes.add(dst)
                    reached_aggs.add(dst)
                elif dst not in {a for _, a in remote_aggs} and self.config.transport.failover_to_direct and hub != leader:
                    ok_fb, _ = await self._try_raft_rpc(
                        leader, dst, epoch_id, f"{stage_prefix}_FALLBACK", batch_bytes, None, True
                    )
                    if ok_fb:
                        ack_nodes.add(dst)

        s3_coros = []
        for g_idx, agg in remote_aggs:
            if agg in reached_aggs:
                for m in plan.group_members[g_idx]:
                    if m != agg and m != leader:
                        s3_coros.append(
                            self._try_raft_rpc(
                                agg,
                                m,
                                epoch_id,
                                f"{stage_prefix}_S3",
                                batch_bytes,
                                plan.get_relay(agg, m),
                                False,
                            )
                        )
            elif self.config.transport.failover_to_direct:
                for m in plan.group_members[g_idx]:
                    if m != leader:
                        s3_coros.append(
                            self._try_raft_rpc(
                                leader, m, epoch_id, f"{stage_prefix}_FALLBACK", batch_bytes, None, True
                            )
                        )

        if s3_coros:
            for ok, dst in await asyncio.gather(*s3_coros):
                if ok:
                    ack_nodes.add(dst)
                elif self.config.transport.failover_to_direct:
                    ok_fb, _ = await self._try_raft_rpc(
                        leader, dst, epoch_id, f"{stage_prefix}_FALLBACK", batch_bytes, None, True
                    )
                    if ok_fb:
                        ack_nodes.add(dst)

        return ack_nodes

    def _compute_quorum_commit_latency_ms(
        self,
        leader_id: int,
        raw_lat: np.ndarray,
        payload_kb: float,
        wan_bw_mbps: float = 40.0,
        ack_nodes: Optional[Set[int]] = None,
    ) -> float:
        """Compute majority-quorum Raft commit RTT from `leader_id` across ACKed replicas."""
        msg_ser_ms = (payload_kb * 8.0 * 1024.0) / (max(1.0, wan_bw_mbps) * 1e6) * 1000.0
        follower_rtts: List[float] = [0.0]  # Leader itself counts as 1 vote
        eligible = ack_nodes if ack_nodes is not None else set(range(self.num_nodes))

        if not self.enable_geococo or self._plan.is_flat_baseline:
            fanout_penalty = (self.num_nodes - 1) * msg_ser_ms
            for f in range(self.num_nodes):
                if f != leader_id and f in eligible:
                    rtt = float(raw_lat[leader_id, f] + raw_lat[f, leader_id]) + fanout_penalty
                    follower_rtts.append(rtt)
        else:
            plan = self._plan
            intra_ratio = max(0.0, float(self.config.evaluation.intra_to_wan_serialization_ratio))
            inter_fanout_penalty = max(1, plan.num_groups - 1) * msg_ser_ms

            for f in range(self.num_nodes):
                if f == leader_id or f not in eligible:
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
        idx = min(len(follower_rtts) - 1, self.quorum_size - 1)
        return float(follower_rtts[idx])

    async def run_ycsb_workload(
        self,
        workload_name: str,
        epoch_transactions: List[List[TransactionSpec]],
        trace_fn: Optional[object] = None,
        wan_bandwidth_mbps: Optional[float] = None,
    ) -> DbBenchmarkMetrics:
        """Execute YCSB workload across range leaders with strict Raft majority quorum checks."""
        eval_cfg = self.config.evaluation
        eff_wan_bw = wan_bandwidth_mbps if wan_bandwidth_mbps is not None else eval_cfg.wan_bandwidth_mbps
        use_wall_clock = eval_cfg.timing_mode == "wall_clock"

        self.transport.stats.reset(self.num_nodes)
        t0 = time.perf_counter()

        committed = 0
        aborted = 0
        pruned_ops = 0
        tx_latencies: List[float] = []
        sim_total_ms = 0.0

        for local_idx, txs in enumerate(epoch_transactions):
            t_batch0 = time.perf_counter()
            self._epoch_id += 1
            ep_id = self._epoch_id

            raw_lat = trace_fn(local_idx) if callable(trace_fn) else self.transport._latency_ms
            failed_set = {n for n in range(self.num_nodes) if self.transport.is_node_failed(n)}
            surviving = [n for n in range(self.num_nodes) if n not in failed_set]

            agg_down = any(a in failed_set for a in self._plan.group_aggregators)
            if self.enable_geococo and (local_idx % 10 == 0 or agg_down):
                if len(surviving) >= 2:
                    self._plan = self.orchestrator.compute_plan(raw_lat, unhealthy_nodes=failed_set)
            self.transport.set_latency_matrix(raw_lat)

            leader_writes: Dict[int, List[UpdateOp]] = {i: [] for i in range(self.num_nodes)}
            leader_reads: Dict[int, int] = {i: 0 for i in range(self.num_nodes)}

            for seq, tx in enumerate(txs, start=1):
                if tx.is_read_only:
                    r_key = tx.read_keys[0] if tx.read_keys else tx.tx_id
                    leader = self._select_range_leader(r_key, surviving)
                    leader_reads[leader] += 1
                else:
                    w_key, op_k, val = tx.writes[0]
                    leader = self._select_range_leader(w_key, surviving)
                    leader_writes[leader].append(
                        UpdateOp(
                            tx_id=tx.tx_id,
                            origin_node=leader,
                            epoch_id=ep_id,
                            key=w_key,
                            op_kind=op_k,
                            value=val,
                            version=(ep_id, seq, leader),
                        )
                    )

            active_write_leaders: List[tuple[int, List[UpdateOp], float, bytes]] = []
            for leader, ops in leader_writes.items():
                if not ops:
                    continue
                if self.enable_geococo and self.config.filter.enabled:
                    kept, _, fstats = self.filter_engine.filter_updates(ops)
                    pruned_ops += fstats.total_pruned_ops
                else:
                    kept = ops
                batch_bytes = EpochDeltaBatch(ep_id, leader, kept).to_bytes()
                payload_kb = max(4.0, len(batch_bytes) / 1024.0)
                active_write_leaders.append((leader, ops, payload_kb, batch_bytes))

            write_ack_sets = (
                await asyncio.gather(
                    *[
                        self._replicate_from_leader(leader, ep_id, batch_bytes, stage_prefix="RAFT")
                        for leader, _, _, batch_bytes in active_write_leaders
                    ]
                )
                if active_write_leaders
                else []
            )

            leader_quorum_ok: Dict[int, bool] = {}
            batch_max_quorum_ms = 1.5
            committed_writes_in_round = 0

            for (leader, ops, payload_kb, _), ack_nodes in zip(active_write_leaders, write_ack_sets):
                if len(ack_nodes) >= self.quorum_size:
                    leader_quorum_ok[leader] = True
                    self._lease_valid_until_epoch[leader] = ep_id + 9
                    committed += len(ops)
                    committed_writes_in_round += len(ops)
                    if not use_wall_clock:
                        q_ms = (
                            self._compute_quorum_commit_latency_ms(
                                leader,
                                raw_lat,
                                payload_kb=payload_kb,
                                wan_bw_mbps=eff_wan_bw,
                                ack_nodes=ack_nodes,
                            )
                            + eval_cfg.local_tx_exec_overhead_ms
                        )
                        batch_max_quorum_ms = max(batch_max_quorum_ms, q_ms)
                        tx_latencies.extend([q_ms] * len(ops))
                else:
                    leader_quorum_ok[leader] = False
                    self._lease_valid_until_epoch.pop(leader, None)
                    aborted += len(ops)

            # Confirm quorum leases for leaders serving read-only requests without writes in this round
            ro_only_leaders = [
                leader
                for leader, cnt in leader_reads.items()
                if cnt > 0 and leader not in leader_quorum_ok
            ]
            for leader in ro_only_leaders:
                if leader in failed_set or len(surviving) < self.quorum_size:
                    leader_quorum_ok[leader] = False
                    self._lease_valid_until_epoch.pop(leader, None)
                elif self._lease_valid_until_epoch.get(leader, 0) >= ep_id:
                    leader_quorum_ok[leader] = True
                else:
                    hb_acks = await self._replicate_from_leader(
                        leader, ep_id, b"", stage_prefix="RAFT_HB"
                    )
                    if len(hb_acks) >= self.quorum_size:
                        leader_quorum_ok[leader] = True
                        self._lease_valid_until_epoch[leader] = ep_id + 9
                    else:
                        leader_quorum_ok[leader] = False

            for leader, ro_cnt in leader_reads.items():
                if ro_cnt <= 0:
                    continue
                if leader_quorum_ok.get(leader, False) and len(surviving) >= self.quorum_size:
                    committed += ro_cnt
                    tx_latencies.extend([0.8] * ro_cnt)
                else:
                    aborted += ro_cnt

            if use_wall_clock:
                real_batch_ms = (time.perf_counter() - t_batch0) * 1000.0
                if committed_writes_in_round > 0:
                    tx_latencies.extend([real_batch_ms] * committed_writes_in_round)
                sim_total_ms += real_batch_ms
            else:
                sim_total_ms += batch_max_quorum_ms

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
            aborted_tx=aborted,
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

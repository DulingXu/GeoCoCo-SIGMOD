"""GeoGauss-style Full-Replica Multi-Master Database Engine (§2.1, §4.3, §4.4, §5, §6.3).

Executes transactions locally via Optimistic Concurrency Control (OCC) and synchronizes write
sets across geo-distributed replicas at epoch boundaries via `GeoCoCoCommunicator.all_to_all()`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from geococo.communicator.hierarchical_comm import EpochSyncResult, GeoCoCoCommunicator
from geococo.config import GeoCoCoConfig
from geococo.crdt.delta_crdt import EpochCRDTStore, EpochDeltaBatch, OpKind, UpdateOp, VersionTuple
from geococo.transport.compression import encode_payload


@dataclass
class TransactionSpec:
    """Client transaction request submitted to a local replica."""

    tx_id: str
    tx_type: str
    origin_node: int
    read_keys: List[str] = field(default_factory=list)
    writes: List[Tuple[str, OpKind, Any]] = field(default_factory=list)

    @property
    def is_read_only(self) -> bool:
        return len(self.writes) == 0


@dataclass
class DbBenchmarkMetrics:
    """End-to-end database throughput, latency, conflict, and WAN traffic metrics."""

    strategy_name: str
    workload_name: str
    total_committed_tx: int
    committed_new_order_tx: int
    aborted_tx: int
    simulated_elapsed_sec: float
    wall_elapsed_sec: float
    ops_per_sec: float
    tpm_total: float
    tpm_c: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    total_wire_bytes: int
    inter_group_wan_bytes: int
    pruned_white_ops: int


class MultiMasterClusterDB:
    """Multi-master distributed database cluster backed by GeoCoCo collective synchronization."""

    def __init__(
        self,
        config: GeoCoCoConfig,
        initial_latency_ms: np.ndarray,
        seed: int = 42,
    ) -> None:
        self.config = config
        self.num_nodes = config.num_nodes
        self.stores: Dict[int, EpochCRDTStore] = {
            i: EpochCRDTStore(node_id=i) for i in range(self.num_nodes)
        }
        self.communicator = GeoCoCoCommunicator(
            config=config,
            initial_latency_ms=initial_latency_ms,
            stores=self.stores,
            seed=seed,
        )
        self._epoch_id = 0
        self._local_seq: Dict[int, int] = {i: 0 for i in range(self.num_nodes)}
        self._staged_ops: Dict[int, List[UpdateOp]] = {i: [] for i in range(self.num_nodes)}
        self._staged_txs: List[TransactionSpec] = []

    async def start(self) -> None:
        await self.communicator.start()

    async def stop(self) -> None:
        await self.communicator.stop()

    def preload_kv(self, initial_data: Dict[str, Any]) -> None:
        """Deterministically populate initial database records across all full-replica nodes."""
        ops = [
            UpdateOp(
                tx_id="init",
                origin_node=0,
                epoch_id=0,
                key=k,
                op_kind="PUT",
                value=v,
                version=(0, 1, 0),
            )
            for k, v in initial_data.items()
        ]
        for store in self.stores.values():
            for op in ops:
                store.apply_update(op)

    def execute_local_tx(self, tx: TransactionSpec, target_epoch: int) -> Optional[float]:
        """Execute transaction locally via OCC.

        Read-only transactions commit immediately against the local consistent epoch snapshot
        (returning local execution latency in ms). Read-write transactions stage their write set
        for collective epoch synchronization.
        """
        store = self.stores[tx.origin_node]
        read_vers: List[Tuple[str, VersionTuple]] = []
        for r_key in tx.read_keys:
            _, ver = store.read(r_key)
            read_vers.append((r_key, ver))

        if tx.is_read_only:
            # Local memory read latency (~0.35 - 0.8 ms)
            return 0.45 + 0.04 * len(tx.read_keys)

        self._local_seq[tx.origin_node] += 1
        seq = self._local_seq[tx.origin_node]
        ver_tuple: VersionTuple = (target_epoch, seq, tx.origin_node)
        rv_tuple = tuple(read_vers)

        for w_key, op_kind, val in tx.writes:
            op = UpdateOp(
                tx_id=tx.tx_id,
                origin_node=tx.origin_node,
                epoch_id=target_epoch,
                key=w_key,
                op_kind=op_kind,
                value=val,
                version=ver_tuple,
                read_versions=rv_tuple,
            )
            self._staged_ops[tx.origin_node].append(op)

        self._staged_txs.append(tx)
        return None

    async def run_workload_epochs(
        self,
        workload_name: str,
        epoch_transactions: List[List[TransactionSpec]],
        trace_fn: Optional[Any] = None,
        payload_kb_per_batch: Optional[float] = None,
        wan_bandwidth_mbps: Optional[float] = None,
    ) -> DbBenchmarkMetrics:
        """Execute a multi-epoch transactional workload and collect end-to-end OLTP metrics.

        Honors `self.config.evaluation`:
          - `timing_mode="wall_clock"`: measures pure real stopwatch (`time.perf_counter()`)
            sync & end-to-end elapsed time without analytic formulas.
          - `timing_mode="analytic_wan"`: combines live TCP framing/filtering with configured
            `EvaluationConfig` parameters (`wan_bandwidth_mbps`, `intra_to_wan_serialization_ratio`,
            `local_tx_exec_overhead_ms`, `multimaster_worker_concurrency`).
        """
        eval_cfg = self.config.evaluation
        eff_wan_bw = wan_bandwidth_mbps if wan_bandwidth_mbps is not None else eval_cfg.wan_bandwidth_mbps
        use_wall_clock = eval_cfg.timing_mode == "wall_clock"

        self.communicator.transport.stats.reset(self.num_nodes)
        t_wall_start = time.perf_counter()

        committed_total = 0
        committed_new_order = 0
        aborted_total = 0
        total_pruned = 0
        tx_latencies_ms: List[float] = []
        simulated_time_ms = 0.0

        for local_idx, txs in enumerate(epoch_transactions):
            t_ep_start = time.perf_counter()
            max_store_epoch = max((s.current_epoch for s in self.stores.values()), default=0)
            self._epoch_id = max(self._epoch_id, max_store_epoch) + 1
            epoch_id = self._epoch_id
            for i in range(self.num_nodes):
                self._staged_ops[i].clear()
            self._staged_txs.clear()

            if trace_fn is not None:
                live_mat = trace_fn(local_idx)
                self.communicator.observe_network(live_mat, round_idx=epoch_id)
            else:
                live_mat = self.communicator.transport._latency_ms

            ro_count = 0
            ro_new_order = 0
            for tx in txs:
                if self.communicator.transport.is_node_failed(tx.origin_node):
                    aborted_total += 1
                    continue
                t_ro0 = time.perf_counter()
                ro_lat = self.execute_local_tx(tx, target_epoch=epoch_id)
                if ro_lat is not None:
                    ro_count += 1
                    measured_ro_ms = (time.perf_counter() - t_ro0) * 1000.0 if use_wall_clock else ro_lat
                    tx_latencies_ms.append(measured_ro_ms)
                    if tx.tx_type == "NewOrder":
                        ro_new_order += 1

            batches = {
                nid: EpochDeltaBatch(
                    epoch_id=epoch_id,
                    source_node=nid,
                    updates=list(self._staged_ops[nid]),
                )
                for nid in range(self.num_nodes)
            }

            raw_ops_cnt = sum(len(b.updates) for b in batches.values())
            plan = self.communicator.pin_epoch_plan(epoch_id)
            delivered, sync_res = await self.communicator.all_to_all(
                epoch_id=epoch_id,
                local_batches=batches,
                conflict_free_hint=(raw_ops_cnt == 0),
                apply_to_stores=True,
            )
            total_pruned += sync_res.total_pruned_ops

            if use_wall_clock:
                # 100% pure stopwatch measurement from real socket execution
                sync_makespan_ms = (time.perf_counter() - t_ep_start) * 1000.0
                epoch_duration_ms = sync_makespan_ms
            else:
                if payload_kb_per_batch is not None:
                    eff_kb = payload_kb_per_batch
                else:
                    # Measure actual wire-encoded byte size (including real zlib compression if enabled)
                    total_encoded_bytes = sum(
                        len(
                            encode_payload(
                                b.to_bytes(),
                                enable_zlib=self.config.transport.enable_zlib_compression,
                                level=self.config.transport.zlib_level,
                            )
                        )
                        for b in batches.values()
                    )
                    eff_kb = max(1024, total_encoded_bytes // max(1, self.num_nodes)) / 1024.0

                filter_ratio = (
                    min(0.65, sync_res.total_pruned_ops / max(1, raw_ops_cnt))
                    if not plan.is_flat_baseline
                    else 0.0
                )
                sync_makespan_ms = (
                    plan.evaluate_round_makespan(
                        live_mat,
                        payload_kb=eff_kb,
                        wan_bandwidth_mbps=eff_wan_bw,
                        filter_reduction_ratio=filter_ratio,
                        intra_to_wan_serialization_ratio=eval_cfg.intra_to_wan_serialization_ratio,
                    )
                    if raw_ops_cnt > 0
                    else self.config.epoch_interval_ms
                )
                sync_makespan_ms += eval_cfg.local_tx_exec_overhead_ms
                epoch_duration_ms = max(self.config.epoch_interval_ms, sync_makespan_ms)

            simulated_time_ms += epoch_duration_ms

            ref_nid = next(iter(delivered.keys()), None)
            winning_tx_ids = {op.tx_id for op in delivered[ref_nid]} if ref_nid is not None else set()
            rw_committed = 0
            rw_new_order = 0
            for idx_t, tx in enumerate(self._staged_txs):
                wait_offset = (
                    0.0
                    if use_wall_clock
                    else (idx_t / max(1, len(self._staged_txs))) * self.config.epoch_interval_ms
                )
                if sync_res.sync_succeeded and (
                    tx.tx_id in winning_tx_ids or all(op[1] == "NOOP" for op in tx.writes)
                ):
                    tx_latencies_ms.append(wait_offset + sync_makespan_ms)
                    rw_committed += 1
                    if tx.tx_type == "NewOrder":
                        rw_new_order += 1
                else:
                    aborted_total += 1

            committed_total += ro_count + rw_committed
            committed_new_order += ro_new_order + rw_new_order

        wall_sec = max(1e-6, time.perf_counter() - t_wall_start)
        if use_wall_clock:
            effective_sec = wall_sec
        else:
            concurrency = max(1.0, float(eval_cfg.multimaster_worker_concurrency))
            effective_sec = max(1e-6, (simulated_time_ms / 1000.0) / concurrency)

        ops_s = committed_total / effective_sec
        tpm_tot = ops_s * 60.0
        tpm_c = (committed_new_order / effective_sec) * 60.0

        lat_arr = np.array(tx_latencies_ms, dtype=np.float64) if tx_latencies_ms else np.zeros(1)
        return DbBenchmarkMetrics(
            strategy_name=self.config.planner.strategy,
            workload_name=workload_name,
            total_committed_tx=committed_total,
            committed_new_order_tx=committed_new_order,
            aborted_tx=aborted_total,
            simulated_elapsed_sec=effective_sec,
            wall_elapsed_sec=wall_sec,
            ops_per_sec=float(ops_s),
            tpm_total=float(tpm_tot),
            tpm_c=float(tpm_c),
            p50_latency_ms=float(np.percentile(lat_arr, 50)),
            p95_latency_ms=float(np.percentile(lat_arr, 95)),
            p99_latency_ms=float(np.percentile(lat_arr, 99)),
            total_wire_bytes=self.communicator.transport.stats.total_wire_bytes,
            inter_group_wan_bytes=self.communicator.transport.stats.inter_group_wan_bytes,
            pruned_white_ops=total_pruned,
        )

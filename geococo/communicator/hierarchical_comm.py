"""Consistency-Guaranteed Hierarchical Collective Communicator (§4.4, §5).

Provides GeoCoCo's intent-driven collective communication API:
  - `all_to_all`
  - `broadcast`
  - `gather`
  - `all_gather`
  - `all_reduce`

Enforces:
  1) Transactional Plan Isolation (§5, p.14): immutable `GroupPlan` snapshot pinned per epoch
  2) Task-Preserved White-Data Filtering (§4.3) at group Aggregator nodes prior to WAN exchange
  3) Epoch-Aware Delta-CRDT ACI Merge (§4.4)
  4) Aggregator & Relay Failover (§4.4, p.13): seamless direct-transmission fallback upon failure
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from geococo.config import GeoCoCoConfig
from geococo.crdt.delta_crdt import EpochCRDTStore, EpochDeltaBatch, UpdateOp
from geococo.filter.white_data_filter import FilterStats, TaskPreservedFilter
from geococo.monitor.delay_monitor import DelayMonitor
from geococo.planner.baselines import GroupingOrchestrator
from geococo.planner.models import GroupPlan
from geococo.transport.tcp_overlay import TcpOverlayClusterTransport


@dataclass
class EpochSyncResult:
    """Detailed execution telemetry for a completed collective synchronization round."""

    epoch_id: int
    plan_id: int
    strategy_name: str
    num_groups: int
    wall_time_ms: float
    wire_bytes_delta: int
    wan_bytes_delta: int
    messages_delta: int
    failover_triggered: bool = False
    replanned_for_next_epoch: bool = False
    filter_stats_per_group: Dict[int, FilterStats] = field(default_factory=dict)

    @property
    def total_pruned_ops(self) -> int:
        return sum(s.total_pruned_ops for s in self.filter_stats_per_group.values())


class GeoCoCoCommunicator:
    """Coordinates latency-aware hierarchical collective communication across replicas."""

    def __init__(
        self,
        config: GeoCoCoConfig,
        initial_latency_ms: np.ndarray,
        stores: Optional[Dict[int, EpochCRDTStore]] = None,
        seed: int = 42,
    ) -> None:
        self.config = config
        self.num_nodes = config.num_nodes
        self.monitor = DelayMonitor(num_nodes=self.num_nodes, config=config.monitor)
        self.orchestrator = GroupingOrchestrator(config=config.planner, seed=seed)
        self.filter_engine = TaskPreservedFilter(config=config.filter)
        self.transport = TcpOverlayClusterTransport(
            num_nodes=self.num_nodes,
            config=config.transport,
            latency_matrix_ms=initial_latency_ms,
            seed=seed,
        )
        self.stores: Dict[int, EpochCRDTStore] = stores or {
            i: EpochCRDTStore(node_id=i) for i in range(self.num_nodes)
        }

        # Bootstrap initial transmission plan
        init_decision = self.monitor.record_sample(initial_latency_ms, round_idx=0)
        self._active_plan: GroupPlan = self.orchestrator.compute_plan(init_decision.smoothed_matrix)
        self._pinned_epoch_plans: Dict[int, GroupPlan] = {}

        # Per-node inbox buffers indexed by (node_id, epoch_id, stage)
        self._inbox: Dict[tuple[int, int, str], List[bytes]] = {}
        for nid in range(self.num_nodes):
            self.transport.register_handler(nid, self._make_node_handler(nid))

    def _make_node_handler(self, node_id: int):
        async def _handler(header: Dict[str, object], body: bytes) -> bytes:
            epoch_id = int(header.get("epoch_id", 0))  # type: ignore[arg-type]
            stage = str(header.get("stage", "DEFAULT"))
            key = (node_id, epoch_id, stage)
            self._inbox.setdefault(key, []).append(body)
            return b"ACK"

        return _handler

    async def start(self) -> None:
        await self.transport.start()

    async def stop(self) -> None:
        await self.transport.stop()

    @property
    def active_plan(self) -> GroupPlan:
        return self._active_plan

    def pin_epoch_plan(self, epoch_id: int) -> GroupPlan:
        """Transactional Plan Isolation (§5, p.14): return immutable snapshot pinned for `epoch_id`."""
        if epoch_id not in self._pinned_epoch_plans:
            self._pinned_epoch_plans[epoch_id] = self._active_plan
        return self._pinned_epoch_plans[epoch_id]

    def update_plan_async_safe(self, new_plan: GroupPlan) -> None:
        """Swap `_active_plan` for future epochs without mutating any already-pinned epoch snapshot."""
        self._active_plan = new_plan

    def observe_network(self, measured_latency_ms: np.ndarray, round_idx: int) -> bool:
        """Feed live RTT matrix into DelayMonitor; recompute `_active_plan` only if damping permits."""
        self.transport.set_latency_matrix(measured_latency_ms)
        decision = self.monitor.record_sample(measured_latency_ms, round_idx=round_idx)
        if decision.should_replan:
            new_plan = self.orchestrator.compute_plan(
                decision.smoothed_matrix,
                unhealthy_nodes=self.monitor.unhealthy_nodes,
            )
            self.update_plan_async_safe(new_plan)
            return True
        return False

    async def all_to_all(
        self,
        epoch_id: int,
        local_batches: Dict[int, EpochDeltaBatch],
        conflict_free_hint: bool = False,
        apply_to_stores: bool = True,
    ) -> tuple[Dict[int, List[UpdateOp]], EpochSyncResult]:
        """Execute one epoch of All-to-All synchronization across all surviving nodes (§4.4, §5)."""
        plan = self.pin_epoch_plan(epoch_id)
        before_wire = self.transport.stats.total_wire_bytes
        before_wan = self.transport.stats.inter_group_wan_bytes
        before_msgs = self.transport.stats.total_messages
        t0 = time.perf_counter()

        surviving = [i for i in range(self.num_nodes) if not self.transport.is_node_failed(i)]
        delivered_per_node: Dict[int, List[UpdateOp]] = {i: [] for i in surviving}
        filter_stats_map: Dict[int, FilterStats] = {}
        failover_triggered = False

        if plan.is_flat_baseline:
            # Flat point-to-point all-to-all (Origin baseline, Eq. 6)
            send_tasks = []
            for src in surviving:
                batch_bytes = local_batches[src].to_bytes()
                for dst in surviving:
                    if src != dst:
                        send_tasks.append(
                            self.transport.send_rpc(
                                src=src,
                                dst=dst,
                                header={"epoch_id": epoch_id, "stage": "FLAT"},
                                raw_payload=batch_bytes,
                                relay_node=None,
                                is_inter_group=True,
                            )
                        )
            if send_tasks:
                await asyncio.gather(*send_tasks, return_exceptions=True)

            for node_id in surviving:
                merged_ops: List[UpdateOp] = list(local_batches[node_id].updates)
                for raw in self._inbox.pop((node_id, epoch_id, "FLAT"), []):
                    peer_batch = EpochDeltaBatch.from_bytes(raw)
                    merged_ops.extend(peer_batch.updates)
                delivered_per_node[node_id] = merged_ops
        else:
            # Hierarchical 3-Stage Synchronization (Fig. 7 & Fig. 8)
            # Stage 1: Intra-Group Gather (Simple Node S -> Group Aggregator A)
            stage1_tasks = []
            failed_groups: set[int] = set()

            for g_idx in range(plan.num_groups):
                agg = plan.group_aggregators[g_idx]
                if self.transport.is_node_failed(agg):
                    failed_groups.add(g_idx)
                    failover_triggered = True
                    self.monitor.mark_node_unhealthy(agg)
                    continue

                for member in plan.group_members[g_idx]:
                    if member == agg or self.transport.is_node_failed(member):
                        continue
                    relay = plan.get_relay(member, agg)
                    stage1_tasks.append(
                        self._safe_send(
                            src=member,
                            dst=agg,
                            epoch_id=epoch_id,
                            stage="S1_GATHER",
                            payload=local_batches[member].to_bytes(),
                            relay=relay,
                            is_inter=False,
                        )
                    )

            if stage1_tasks:
                s1_results = await asyncio.gather(*stage1_tasks)
                for ok, dst_agg in s1_results:
                    if not ok:
                        failover_triggered = True
                        self.monitor.mark_node_unhealthy(dst_agg)
                        failed_groups.add(plan.group_of(dst_agg))

            # Collect & Filter at each surviving Group Aggregator (§4.3)
            group_filtered_batches: Dict[int, EpochDeltaBatch] = {}
            orphan_nodes: List[int] = []
            for g_idx in range(plan.num_groups):
                agg = plan.group_aggregators[g_idx]
                if g_idx in failed_groups:
                    for m in plan.group_members[g_idx]:
                        if not self.transport.is_node_failed(m):
                            orphan_nodes.append(m)
                    continue

                raw_group_ops: List[UpdateOp] = list(local_batches[agg].updates)
                for raw in self._inbox.pop((agg, epoch_id, "S1_GATHER"), []):
                    mb = EpochDeltaBatch.from_bytes(raw)
                    raw_group_ops.extend(mb.updates)

                kept_ops, aborted_txs, fstats = self.filter_engine.filter_updates(
                    raw_group_ops,
                    local_store=self.stores.get(agg),
                    conflict_free_hint=conflict_free_hint,
                )
                filter_stats_map[g_idx] = fstats
                group_filtered_batches[g_idx] = EpochDeltaBatch(
                    epoch_id=epoch_id,
                    source_node=agg,
                    updates=kept_ops,
                    aborted_tx_ids=aborted_txs,
                )

            # Stage 2: Inter-Group All-to-All among surviving Aggregators (+ Failover direct for orphans)
            active_groups = [g for g in range(plan.num_groups) if g not in failed_groups]
            stage2_tasks = []
            for g_src in active_groups:
                a_src = plan.group_aggregators[g_src]
                payload_bytes = group_filtered_batches[g_src].to_bytes()
                for g_dst in active_groups:
                    if g_src == g_dst:
                        continue
                    a_dst = plan.group_aggregators[g_dst]
                    relay = plan.get_relay(a_src, a_dst)
                    stage2_tasks.append(
                        self._safe_send(
                            src=a_src,
                            dst=a_dst,
                            epoch_id=epoch_id,
                            stage="S2_INTER",
                            payload=payload_bytes,
                            relay=relay,
                            is_inter=True,
                        )
                    )
                # Also send active group's consolidated updates directly to any failover orphan nodes
                for orphan in orphan_nodes:
                    stage2_tasks.append(
                        self._safe_send(
                            src=a_src,
                            dst=orphan,
                            epoch_id=epoch_id,
                            stage="S2_ORPHAN_RX",
                            payload=payload_bytes,
                            relay=None,
                            is_inter=True,
                        )
                    )

            # Failover: orphan nodes whose aggregator failed immediately fall back to direct transmission (§4.4 p.13)
            for orphan in orphan_nodes:
                obytes = local_batches[orphan].to_bytes()
                for g_dst in active_groups:
                    a_dst = plan.group_aggregators[g_dst]
                    stage2_tasks.append(
                        self._safe_send(
                            src=orphan,
                            dst=a_dst,
                            epoch_id=epoch_id,
                            stage="S2_INTER",
                            payload=obytes,
                            relay=None,
                            is_inter=True,
                        )
                    )
                for other_orphan in orphan_nodes:
                    if orphan != other_orphan:
                        stage2_tasks.append(
                            self._safe_send(
                                src=orphan,
                                dst=other_orphan,
                                epoch_id=epoch_id,
                                stage="S2_ORPHAN_RX",
                                payload=obytes,
                                relay=None,
                                is_inter=True,
                            )
                        )

            if stage2_tasks:
                await asyncio.gather(*stage2_tasks)

            # Stage 3: Intra-Group Broadcast (Aggregator A -> Simple Node S)
            stage3_tasks = []
            for g_idx in active_groups:
                agg = plan.group_aggregators[g_idx]
                global_ops_for_group: List[UpdateOp] = list(group_filtered_batches[g_idx].updates)
                global_aborts = set(group_filtered_batches[g_idx].aborted_tx_ids)
                for raw in self._inbox.pop((agg, epoch_id, "S2_INTER"), []):
                    ib = EpochDeltaBatch.from_bytes(raw)
                    global_ops_for_group.extend(ib.updates)
                    global_aborts.update(ib.aborted_tx_ids)

                delivered_per_node[agg] = global_ops_for_group
                bcast_bytes = EpochDeltaBatch(
                    epoch_id=epoch_id,
                    source_node=agg,
                    updates=global_ops_for_group,
                    aborted_tx_ids=global_aborts,
                ).to_bytes()

                for member in plan.group_members[g_idx]:
                    if member == agg or self.transport.is_node_failed(member):
                        continue
                    relay = plan.get_relay(agg, member)
                    stage3_tasks.append(
                        self._safe_send(
                            src=agg,
                            dst=member,
                            epoch_id=epoch_id,
                            stage="S3_BCAST",
                            payload=bcast_bytes,
                            relay=relay,
                            is_inter=False,
                        )
                    )

            if stage3_tasks:
                await asyncio.gather(*stage3_tasks)

            for g_idx in active_groups:
                agg = plan.group_aggregators[g_idx]
                for member in plan.group_members[g_idx]:
                    if member == agg or self.transport.is_node_failed(member):
                        continue
                    msgs = self._inbox.pop((member, epoch_id, "S3_BCAST"), [])
                    member_ops: List[UpdateOp] = []
                    for raw in msgs:
                        member_ops.extend(EpochDeltaBatch.from_bytes(raw).updates)
                    delivered_per_node[member] = member_ops

            for orphan in orphan_nodes:
                orphan_ops = list(local_batches[orphan].updates)
                for raw in self._inbox.pop((orphan, epoch_id, "S2_ORPHAN_RX"), []):
                    orphan_ops.extend(EpochDeltaBatch.from_bytes(raw).updates)
                delivered_per_node[orphan] = orphan_ops

        if apply_to_stores:
            for nid in surviving:
                self.stores[nid].ingest_epoch_updates(epoch_id, delivered_per_node[nid])

        # Reconfigure grouping plan for next round if aggregator failed (§4.4, p.13)
        replanned = False
        if failover_triggered:
            replanned = self.observe_network(self.transport._latency_ms, round_idx=epoch_id + 1)

        # Release pinned snapshot for finished epoch
        self._pinned_epoch_plans.pop(epoch_id, None)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return delivered_per_node, EpochSyncResult(
            epoch_id=epoch_id,
            plan_id=plan.plan_id,
            strategy_name=plan.strategy_name,
            num_groups=plan.num_groups,
            wall_time_ms=elapsed_ms,
            wire_bytes_delta=self.transport.stats.total_wire_bytes - before_wire,
            wan_bytes_delta=self.transport.stats.inter_group_wan_bytes - before_wan,
            messages_delta=self.transport.stats.total_messages - before_msgs,
            failover_triggered=failover_triggered,
            replanned_for_next_epoch=replanned,
            filter_stats_per_group=filter_stats_map,
        )

    async def broadcast(
        self,
        epoch_id: int,
        root_node: int,
        batch: EpochDeltaBatch,
    ) -> Dict[int, EpochDeltaBatch]:
        """Hierarchical Broadcast: root -> root's aggregator -> other aggregators -> group members."""
        plan = self.pin_epoch_plan(epoch_id)
        payload = batch.to_bytes()
        surviving = [i for i in range(self.num_nodes) if not self.transport.is_node_failed(i)]

        if plan.is_flat_baseline:
            await asyncio.gather(
                *[
                    self._safe_send(root_node, dst, epoch_id, "BCAST_FLAT", payload, None, True)
                    for dst in surviving
                    if dst != root_node
                ]
            )
            out = {root_node: batch}
            for dst in surviving:
                if dst != root_node:
                    msgs = self._inbox.pop((dst, epoch_id, "BCAST_FLAT"), [])
                    out[dst] = EpochDeltaBatch.from_bytes(msgs[0]) if msgs else EpochDeltaBatch(epoch_id, root_node)
            self._pinned_epoch_plans.pop(epoch_id, None)
            return out

        root_agg = plan.aggregator_for(root_node)
        if root_node != root_agg:
            await self._safe_send(
                root_node, root_agg, epoch_id, "BCAST_S1", payload, plan.get_relay(root_node, root_agg), False
            )
            self._inbox.pop((root_agg, epoch_id, "BCAST_S1"), None)

        # Inter-aggregator fanout
        other_aggs = [a for a in plan.group_aggregators if a != root_agg and not self.transport.is_node_failed(a)]
        await asyncio.gather(
            *[
                self._safe_send(root_agg, a, epoch_id, "BCAST_S2", payload, plan.get_relay(root_agg, a), True)
                for a in other_aggs
            ]
        )
        for a in other_aggs:
            self._inbox.pop((a, epoch_id, "BCAST_S2"), None)

        # Intra-group fanout
        s3_tasks = []
        for g_idx in range(plan.num_groups):
            agg = plan.group_aggregators[g_idx]
            if self.transport.is_node_failed(agg):
                continue
            for m in plan.group_members[g_idx]:
                if m != agg and m != root_node and not self.transport.is_node_failed(m):
                    s3_tasks.append(
                        self._safe_send(agg, m, epoch_id, "BCAST_S3", payload, plan.get_relay(agg, m), False)
                    )
        if s3_tasks:
            await asyncio.gather(*s3_tasks)

        out = {}
        for nid in surviving:
            self._inbox.pop((nid, epoch_id, "BCAST_S3"), None)
            out[nid] = EpochDeltaBatch.from_bytes(payload)
        self._pinned_epoch_plans.pop(epoch_id, None)
        return out

    async def gather(
        self,
        epoch_id: int,
        root_node: int,
        local_batches: Dict[int, EpochDeltaBatch],
    ) -> List[UpdateOp]:
        """Hierarchical Gather with White-Data Filtering to `root_node`."""
        plan = self.pin_epoch_plan(epoch_id)
        root_agg = plan.aggregator_for(root_node)

        # Stage 1: Simple -> Group Aggregator
        s1 = []
        for g_idx in range(plan.num_groups):
            agg = plan.group_aggregators[g_idx]
            for m in plan.group_members[g_idx]:
                if m != agg and not self.transport.is_node_failed(m):
                    s1.append(
                        self._safe_send(
                            m, agg, epoch_id, "GATHER_S1", local_batches[m].to_bytes(), plan.get_relay(m, agg), False
                        )
                    )
        if s1:
            await asyncio.gather(*s1)

        # Filter per group and forward to root_agg
        s2 = []
        root_ops: List[UpdateOp] = []
        for g_idx in range(plan.num_groups):
            agg = plan.group_aggregators[g_idx]
            ops = list(local_batches[agg].updates)
            for raw in self._inbox.pop((agg, epoch_id, "GATHER_S1"), []):
                ops.extend(EpochDeltaBatch.from_bytes(raw).updates)
            kept, aborts, _ = self.filter_engine.filter_updates(ops, local_store=None)
            if agg == root_agg:
                root_ops.extend(kept)
            else:
                b = EpochDeltaBatch(epoch_id, agg, kept, aborts).to_bytes()
                s2.append(
                    self._safe_send(agg, root_agg, epoch_id, "GATHER_S2", b, plan.get_relay(agg, root_agg), True)
                )
        if s2:
            await asyncio.gather(*s2)
        for raw in self._inbox.pop((root_agg, epoch_id, "GATHER_S2"), []):
            root_ops.extend(EpochDeltaBatch.from_bytes(raw).updates)

        if root_node != root_agg:
            b = EpochDeltaBatch(epoch_id, root_agg, root_ops).to_bytes()
            await self._safe_send(
                root_agg, root_node, epoch_id, "GATHER_S3", b, plan.get_relay(root_agg, root_node), False
            )
            self._inbox.pop((root_node, epoch_id, "GATHER_S3"), None)

        self._pinned_epoch_plans.pop(epoch_id, None)
        return root_ops

    async def all_gather(
        self,
        epoch_id: int,
        local_batches: Dict[int, EpochDeltaBatch],
    ) -> Dict[int, List[UpdateOp]]:
        """Hierarchical AllGather across all replicas."""
        delivered, _ = await self.all_to_all(epoch_id, local_batches, apply_to_stores=False)
        return delivered

    async def all_reduce(
        self,
        epoch_id: int,
        local_vectors: Dict[int, Dict[str, float]],
        reduce_op: str = "sum",
    ) -> Dict[int, Dict[str, float]]:
        """Hierarchical AllReduce (`sum` / `max` / `min`) across geo-distributed replicas (§5, p.14)."""
        plan = self.pin_epoch_plan(epoch_id)

        def _combine(acc: Dict[str, float], vec: Dict[str, float]) -> None:
            for k, v in vec.items():
                if k not in acc:
                    acc[k] = float(v)
                elif reduce_op == "sum":
                    acc[k] += float(v)
                elif reduce_op == "max":
                    acc[k] = max(acc[k], float(v))
                elif reduce_op == "min":
                    acc[k] = min(acc[k], float(v))
                else:
                    raise ValueError(f"Unsupported reduce_op: {reduce_op}")

        # Stage 1: Intra-group reduce at Aggregator
        s1 = []
        for g_idx in range(plan.num_groups):
            agg = plan.group_aggregators[g_idx]
            for m in plan.group_members[g_idx]:
                if m != agg and not self.transport.is_node_failed(m):
                    raw = json.dumps(local_vectors[m]).encode("utf-8")
                    s1.append(
                        self._safe_send(m, agg, epoch_id, "AR_S1", raw, plan.get_relay(m, agg), False)
                    )
        if s1:
            await asyncio.gather(*s1)

        group_partials: Dict[int, Dict[str, float]] = {}
        for g_idx in range(plan.num_groups):
            agg = plan.group_aggregators[g_idx]
            acc: Dict[str, float] = {}
            _combine(acc, local_vectors[agg])
            for raw in self._inbox.pop((agg, epoch_id, "AR_S1"), []):
                _combine(acc, json.loads(raw.decode("utf-8")))
            group_partials[g_idx] = acc

        # Stage 2: Inter-group exchange of group partial reductions
        s2 = []
        for g1 in range(plan.num_groups):
            a1 = plan.group_aggregators[g1]
            raw = json.dumps(group_partials[g1]).encode("utf-8")
            for g2 in range(plan.num_groups):
                if g1 != g2:
                    a2 = plan.group_aggregators[g2]
                    s2.append(
                        self._safe_send(a1, a2, epoch_id, "AR_S2", raw, plan.get_relay(a1, a2), True)
                    )
        if s2:
            await asyncio.gather(*s2)

        agg_globals: Dict[int, Dict[str, float]] = {}
        s3 = []
        for g_idx in range(plan.num_groups):
            agg = plan.group_aggregators[g_idx]
            g_acc = dict(group_partials[g_idx])
            for raw in self._inbox.pop((agg, epoch_id, "AR_S2"), []):
                _combine(g_acc, json.loads(raw.decode("utf-8")))
            agg_globals[agg] = g_acc
            bcast_raw = json.dumps(g_acc).encode("utf-8")
            for m in plan.group_members[g_idx]:
                if m != agg and not self.transport.is_node_failed(m):
                    s3.append(
                        self._safe_send(agg, m, epoch_id, "AR_S3", bcast_raw, plan.get_relay(agg, m), False)
                    )
        if s3:
            await asyncio.gather(*s3)

        result: Dict[int, Dict[str, float]] = {}
        for g_idx in range(plan.num_groups):
            agg = plan.group_aggregators[g_idx]
            result[agg] = dict(agg_globals[agg])
            for m in plan.group_members[g_idx]:
                if m != agg and not self.transport.is_node_failed(m):
                    msgs = self._inbox.pop((m, epoch_id, "AR_S3"), [])
                    result[m] = json.loads(msgs[0].decode("utf-8")) if msgs else dict(agg_globals[agg])

        self._pinned_epoch_plans.pop(epoch_id, None)
        return result

    async def _safe_send(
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
            await self.transport.send_rpc(
                src=src,
                dst=dst,
                header={"epoch_id": epoch_id, "stage": stage},
                raw_payload=payload,
                relay_node=relay,
                is_inter_group=is_inter,
            )
            return True, dst
        except Exception:
            return False, dst

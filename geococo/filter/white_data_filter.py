"""Task-Preserved White-Data Filtering at Group Aggregator Nodes (§4.3, Fig. 7, §6.4).

Identifies and prunes three classes of 'white data' in O(1) amortized time per update before
inter-region WAN transmission without altering final replica state:
  1) Null / sparse / unchanged updates (no-op payloads or identical committed value at newer/equal version)
  2) Conflicting or stale OCC updates (transactions whose read-set versions are already invalidated by
     committed state, or dominated single-key concurrent updates)
  3) Redundant / superseded intra-group writes (multiple writes to the same key within an epoch,
     coalesced via LWW / idempotent UID deduplication).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple

from geococo.config import FilterConfig
from geococo.crdt.delta_crdt import EpochCRDTStore, UpdateOp, VersionTuple


@dataclass
class FilterStats:
    """Telemetry from a single intra-group filtering pass."""

    input_ops: int = 0
    output_ops: int = 0
    pruned_null_ops: int = 0
    pruned_conflict_ops: int = 0
    pruned_redundant_ops: int = 0
    input_bytes: int = 0
    output_bytes: int = 0
    cpu_time_ms: float = 0.0
    fast_bypassed: bool = False

    @property
    def total_pruned_ops(self) -> int:
        return self.pruned_null_ops + self.pruned_conflict_ops + self.pruned_redundant_ops

    @property
    def byte_reduction_ratio(self) -> float:
        if self.input_bytes <= 0:
            return 0.0
        return max(0.0, 1.0 - (self.output_bytes / self.input_bytes))


class TaskPreservedFilter:
    """Aggregator-local O(1) white-data screening engine (§4.3)."""

    def __init__(self, config: FilterConfig = FilterConfig()) -> None:
        self.config = config

    def filter_updates(
        self,
        updates: Iterable[UpdateOp],
        local_store: Optional[EpochCRDTStore] = None,
        conflict_free_hint: bool = False,
    ) -> Tuple[List[UpdateOp], Set[str], FilterStats]:
        """Filter an aggregated batch of intra-group updates, returning (kept_ops, aborted_txs, stats).

        Guaranteed lossless: merging `kept_ops` across all groups yields the exact same `EpochCRDTStore`
        state as merging the unfiltered `updates` across all nodes.
        """
        t0 = time.perf_counter()
        ops = list(updates)
        stats = FilterStats(input_ops=len(ops))

        if not ops or not self.config.enabled:
            stats.output_ops = len(ops)
            b = sum(u.estimated_wire_bytes() for u in ops)
            stats.input_bytes = b
            stats.output_bytes = b
            stats.cpu_time_ms = (time.perf_counter() - t0) * 1000.0
            return ops, set(), stats

        # Conflict-free fast bypass (§6.4 p.20: <1% overhead when conflict-free / distinct keys)
        if self.config.fast_bypass_conflict_free and conflict_free_hint:
            stats.output_ops = len(ops)
            b = sum(u.estimated_wire_bytes() for u in ops)
            stats.input_bytes = b
            stats.output_bytes = b
            stats.fast_bypassed = True
            stats.cpu_time_ms = (time.perf_counter() - t0) * 1000.0
            return ops, set(), stats

        stats.input_bytes = sum(u.estimated_wire_bytes() for u in ops)

        # Group ops by tx_id to enforce atomic transaction abort when OCC read-set is stale
        aborted_txs: Set[str] = set()
        if self.config.validate_occ_conflicts and local_store is not None:
            for op in ops:
                if op.tx_id in aborted_txs or not op.read_versions:
                    continue
                for r_key, r_ver in op.read_versions:
                    committed_ver = local_store.committed_version(r_key)
                    if committed_ver > r_ver:
                        aborted_txs.add(op.tx_id)
                        break

        # Pass 2: O(1) null pruning, duplicate UID dedup, and LWW intra-group write coalescing
        lww_winners: Dict[str, UpdateOp] = {}
        seen_add_uids: Set[str] = set()
        add_ops: List[UpdateOp] = []

        for op in ops:
            if op.tx_id in aborted_txs:
                stats.pruned_conflict_ops += 1
                continue

            # Rule 1: Null / sparse / stale-vs-local-store pruning
            if self.config.prune_null_updates:
                if op.op_kind == "NOOP" or (op.op_kind == "PUT" and op.value is None):
                    stats.pruned_null_ops += 1
                    continue
                if local_store is not None and op.op_kind in ("PUT", "DEL"):
                    cur_ver = local_store.lww_version(op.key)
                    if op.version < cur_ver:
                        stats.pruned_conflict_ops += 1
                        continue
                    if (
                        op.version == cur_ver
                        and op.op_kind == "PUT"
                        and not local_store.is_tombstone(op.key)
                        and op.payload_hash == local_store.committed_hash(op.key)
                    ):
                        stats.pruned_null_ops += 1
                        continue

            # Rule 2 & 3: Coalesce redundant / superseded intra-group updates
            if op.op_kind == "ADD":
                if self.config.coalesce_redundant_writes:
                    if op.op_uid in seen_add_uids or float(op.value) == 0.0:
                        if float(op.value) == 0.0:
                            stats.pruned_null_ops += 1
                        else:
                            stats.pruned_redundant_ops += 1
                        continue
                    seen_add_uids.add(op.op_uid)
                add_ops.append(op)
            else:
                if not self.config.coalesce_redundant_writes:
                    add_ops.append(op)
                    continue
                prev = lww_winners.get(op.key)
                if prev is None:
                    lww_winners[op.key] = op
                else:
                    # Exact same rank comparison as LWWEntry.merge so filtering is 100% lossless!
                    prev_rank = (prev.version, prev.op_kind == "DEL", prev.payload_hash)
                    curr_rank = (op.version, op.op_kind == "DEL", op.payload_hash)
                    # Distinguish write-write OCC conflict (both read same base version) vs repeated write
                    is_occ_ww = bool(op.read_versions and prev.read_versions)
                    if curr_rank > prev_rank:
                        lww_winners[op.key] = op
                        if is_occ_ww:
                            stats.pruned_conflict_ops += 1
                        else:
                            stats.pruned_redundant_ops += 1
                    else:
                        if is_occ_ww:
                            stats.pruned_conflict_ops += 1
                        else:
                            stats.pruned_redundant_ops += 1

        kept_ops = list(lww_winners.values()) + add_ops
        stats.output_ops = len(kept_ops)
        stats.output_bytes = sum(u.estimated_wire_bytes() for u in kept_ops)
        stats.cpu_time_ms = (time.perf_counter() - t0) * 1000.0
        return kept_ops, aborted_txs, stats

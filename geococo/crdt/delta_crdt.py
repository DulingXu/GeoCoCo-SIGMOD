"""Epoch-aware Delta-CRDT replication state and algebraic merge operators (§4.4, p.11-12).

Guarantees Strong Eventual / Epoch-Deterministic Convergence via ACI properties:
  - Commutativity:  u1 ⊕ u2 == u2 ⊕ u1
  - Associativity:  (u1 ⊕ u2) ⊕ u3 == u1 ⊕ (u2 ⊕ u3)
  - Idempotence:    u ⊕ u == u
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Literal, Optional, Set, Tuple

OpKind = Literal["PUT", "DEL", "ADD", "NOOP"]
VersionTuple = Tuple[int, int, int]  # (epoch, logical_seq, node_id)


def compute_payload_hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.blake2b(raw, digest_size=8).hexdigest()


@dataclass(frozen=True)
class UpdateOp:
    """Single atomic key update or delta produced within a synchronization epoch."""

    tx_id: str
    origin_node: int
    epoch_id: int
    key: str
    op_kind: OpKind
    value: Any
    version: VersionTuple
    read_versions: Tuple[Tuple[str, VersionTuple], ...] = ()
    payload_hash: str = ""

    def __post_init__(self) -> None:
        if not self.payload_hash and self.op_kind != "NOOP":
            object.__setattr__(self, "payload_hash", compute_payload_hash(self.value))

    @property
    def op_uid(self) -> str:
        return f"{self.epoch_id}:{self.origin_node}:{self.tx_id}:{self.key}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tx_id": self.tx_id,
            "origin_node": self.origin_node,
            "epoch_id": self.epoch_id,
            "key": self.key,
            "op_kind": self.op_kind,
            "value": self.value,
            "version": list(self.version),
            "read_versions": [[k, list(v)] for k, v in self.read_versions],
            "payload_hash": self.payload_hash,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "UpdateOp":
        ver = tuple(int(x) for x in d["version"])
        rv = tuple(( item[0], (int(item[1][0]), int(item[1][1]), int(item[1][2])) ) for item in d.get("read_versions", []))
        return cls(
            tx_id=str(d["tx_id"]),
            origin_node=int(d["origin_node"]),
            epoch_id=int(d["epoch_id"]),
            key=str(d["key"]),
            op_kind=d["op_kind"],
            value=d["value"],
            version=(ver[0], ver[1], ver[2]),
            read_versions=rv,
            payload_hash=str(d.get("payload_hash", "")),
        )

    def estimated_wire_bytes(self) -> int:
        return len(json.dumps(self.to_dict(), separators=(",", ":")).encode("utf-8"))


@dataclass
class LWWEntry:
    """Last-Writer-Wins CRDT register state with tombstone support."""

    version: VersionTuple
    value: Any
    is_tombstone: bool = False
    payload_hash: str = ""

    def merge(self, incoming: "LWWEntry") -> "LWWEntry":
        """Commutative, associative, idempotent join (⊕) over total-ordered VersionTuple."""
        lhs_rank = (self.version, self.is_tombstone, self.payload_hash)
        rhs_rank = (incoming.version, incoming.is_tombstone, incoming.payload_hash)
        if rhs_rank > lhs_rank:
            return incoming
        return self


@dataclass
class AdditiveCounterEntry:
    """Idempotent delta-set additive CRDT register (safe under reordering and duplicate delivery)."""

    base_value: float = 0.0
    applied_deltas: Dict[str, float] = field(default_factory=dict)
    base_version: VersionTuple = (0, 0, 0)
    delta_versions: Dict[str, VersionTuple] = field(default_factory=dict)

    def active_deltas(self) -> Dict[str, float]:
        return {
            uid: dv
            for uid, dv in self.applied_deltas.items()
            if uid not in self.delta_versions or self.delta_versions[uid] > self.base_version
        }

    @property
    def value(self) -> float:
        return self.base_value + sum(self.active_deltas().values())

    def apply_delta(
        self, op_uid: str, delta: float, version: Optional[VersionTuple] = None
    ) -> None:
        if op_uid not in self.applied_deltas:
            self.applied_deltas[op_uid] = float(delta)
            if version is not None:
                self.delta_versions[op_uid] = version

    def merge(self, other: "AdditiveCounterEntry") -> "AdditiveCounterEntry":
        if (other.base_version, other.base_value) > (self.base_version, self.base_value):
            merged_base_ver = other.base_version
            merged_base = other.base_value
        else:
            merged_base_ver = self.base_version
            merged_base = self.base_value

        merged_deltas = dict(self.applied_deltas)
        merged_vers = dict(self.delta_versions)
        for uid, dv in other.applied_deltas.items():
            if uid not in merged_deltas:
                merged_deltas[uid] = dv
            if uid in other.delta_versions and uid not in merged_vers:
                merged_vers[uid] = other.delta_versions[uid]

        return AdditiveCounterEntry(
            base_value=merged_base,
            applied_deltas=merged_deltas,
            base_version=merged_base_ver,
            delta_versions=merged_vers,
        )


@dataclass
class EpochDeltaBatch:
    """Serializable delta-CRDT batch exchanged during an epoch synchronization round."""

    epoch_id: int
    source_node: int
    updates: List[UpdateOp] = field(default_factory=list)
    aborted_tx_ids: Set[str] = field(default_factory=set)

    def to_bytes(self) -> bytes:
        payload = {
            "epoch_id": self.epoch_id,
            "source_node": self.source_node,
            "updates": [u.to_dict() for u in self.updates],
            "aborted_tx_ids": sorted(self.aborted_tx_ids),
        }
        return json.dumps(payload, separators=(",", ":")).encode("utf-8")

    @classmethod
    def from_bytes(cls, raw: bytes) -> "EpochDeltaBatch":
        d = json.loads(raw.decode("utf-8"))
        return cls(
            epoch_id=int(d["epoch_id"]),
            source_node=int(d["source_node"]),
            updates=[UpdateOp.from_dict(u) for u in d.get("updates", [])],
            aborted_tx_ids=set(d.get("aborted_tx_ids", [])),
        )


class EpochCRDTStore:
    """Replica state machine enforcing Epoch Isolation, Partition Safety, and ACI CRDT Merge (§4.4)."""

    def __init__(self, node_id: int) -> None:
        self.node_id = node_id
        self.current_epoch: int = 0
        self._lww_map: Dict[str, LWWEntry] = {}
        self._counters: Dict[str, AdditiveCounterEntry] = {}
        self._delayed_epoch_queue: Dict[int, List[UpdateOp]] = {}
        self._partition_buffer: Dict[int, List[UpdateOp]] = {}
        self._sealed_epochs: Set[int] = set()

    @staticmethod
    def _numeric_base_of(entry: Optional[LWWEntry]) -> float:
        if entry is None or entry.is_tombstone:
            return 0.0
        if isinstance(entry.value, (int, float)) and not isinstance(entry.value, bool):
            return float(entry.value)
        return 0.0

    def _resolve_key(self, key: str) -> Tuple[bool, Optional[Any], VersionTuple, str]:
        """Resolve `(is_visible, value, latest_version, payload_hash)` across LWW and Counter state."""
        lww = self._lww_map.get(key)
        cnt = self._counters.get(key)

        if cnt is not None:
            active = cnt.active_deltas()
            if active or lww is None:
                val = round(cnt.value, 8)
                max_ver = cnt.base_version
                for uid in active:
                    d_ver = cnt.delta_versions.get(uid)
                    if d_ver is not None and d_ver > max_ver:
                        max_ver = d_ver
                if max_ver == (0, 0, 0) and active:
                    max_ver = (self.current_epoch, len(active), self.node_id)
                return True, val, max_ver, compute_payload_hash(val)

        if lww is None:
            return False, None, (0, 0, 0), ""
        if lww.is_tombstone:
            # Preserve tombstone version so post-delete recreations pass OCC validation (Bug 04)
            return False, None, lww.version, ""
        return True, lww.value, lww.version, lww.payload_hash

    def read(self, key: str) -> Tuple[Optional[Any], VersionTuple]:
        """Read visible value and its version tag from the latest committed snapshot."""
        visible, val, ver, _ = self._resolve_key(key)
        return (val if visible else None), ver

    def committed_version(self, key: str) -> VersionTuple:
        _, _, ver, _ = self._resolve_key(key)
        return ver

    def lww_version(self, key: str) -> VersionTuple:
        entry = self._lww_map.get(key)
        return entry.version if entry is not None else (0, 0, 0)

    def is_tombstone(self, key: str) -> bool:
        visible, _, ver, _ = self._resolve_key(key)
        return (not visible) and ver > (0, 0, 0)

    def committed_hash(self, key: str) -> str:
        visible, _, _, phash = self._resolve_key(key)
        return phash if visible else ""

    def apply_update(self, op: UpdateOp) -> None:
        """Merge a single UpdateOp via ACI operator ⊕."""
        if op.op_kind == "NOOP":
            return
        if op.op_kind == "ADD":
            cnt = self._counters.get(op.key)
            if cnt is None:
                existing_lww = self._lww_map.get(op.key)
                cnt = AdditiveCounterEntry(
                    base_value=self._numeric_base_of(existing_lww),
                    base_version=existing_lww.version if existing_lww is not None else (0, 0, 0),
                )
                self._counters[op.key] = cnt
            cnt.apply_delta(op.op_uid, float(op.value), version=op.version)
            return

        incoming = LWWEntry(
            version=op.version,
            value=None if op.op_kind == "DEL" else op.value,
            is_tombstone=(op.op_kind == "DEL"),
            payload_hash=op.payload_hash,
        )
        existing = self._lww_map.get(op.key)
        winner = incoming if existing is None else existing.merge(incoming)
        self._lww_map[op.key] = winner

        if op.key in self._counters:
            cnt = self._counters[op.key]
            cnt.base_version = winner.version
            cnt.base_value = self._numeric_base_of(winner)

    def ingest_epoch_updates(
        self,
        target_epoch: int,
        updates: Iterable[UpdateOp],
        partitioned: bool = False,
    ) -> int:
        """Apply updates respecting strict epoch boundaries and partition safety (§4.4, p.12).

        - If `partitioned=True`: buffers updates without exposing divergent snapshot until healed.
        - If an update's epoch_id < current sealed epoch (delayed message that missed its round):
          automatically rolls it into `current_epoch + 1` queue so visibility is bounded without
          breaking epoch isolation or CRDT convergence.
        Returns number of updates applied immediately in `target_epoch`.
        """
        if target_epoch < self.current_epoch or (
            not partitioned and target_epoch in self._sealed_epochs
        ):
            raise ValueError(
                f"Epoch regression on node {self.node_id}: target_epoch={target_epoch} "
                f"cannot precede/repeat sealed current_epoch={self.current_epoch}"
            )
        ops = list(updates)
        if partitioned:
            self._partition_buffer.setdefault(target_epoch, []).extend(ops)
            return 0

        applied = 0
        # Drain any rolled-over delayed updates scheduled for this epoch
        rolled = self._delayed_epoch_queue.pop(target_epoch, [])
        for op in rolled:
            self.apply_update(op)
            applied += 1

        for op in ops:
            if op.epoch_id in self._sealed_epochs and op.epoch_id < target_epoch:
                # Late arrival from an already-sealed earlier epoch -> schedule into next epoch (e + 1)
                next_ep = target_epoch + 1
                self._delayed_epoch_queue.setdefault(next_ep, []).append(op)
            elif op.epoch_id > target_epoch:
                self._delayed_epoch_queue.setdefault(op.epoch_id, []).append(op)
            else:
                self.apply_update(op)
                applied += 1

        self._sealed_epochs.add(target_epoch)
        self.current_epoch = max(self.current_epoch, target_epoch)
        return applied

    def heal_partition(self, resume_epoch: int) -> int:
        """Reconcile buffered cross-partition updates deterministically upon partition recovery."""
        reconciled = 0
        for ep in sorted(list(self._partition_buffer.keys())):
            for op in self._partition_buffer.pop(ep):
                self.apply_update(op)
                reconciled += 1
        for ep in list(self._delayed_epoch_queue.keys()):
            if ep <= resume_epoch:
                for op in self._delayed_epoch_queue.pop(ep):
                    self.apply_update(op)
                    reconciled += 1
        self.current_epoch = max(self.current_epoch, resume_epoch)
        self._sealed_epochs.add(resume_epoch)
        return reconciled

    def snapshot_dict(self) -> Dict[str, Any]:
        """Export visible deterministic key-value snapshot for correctness verification."""
        out: Dict[str, Any] = {}
        for k in sorted(set(self._lww_map.keys()) | set(self._counters.keys())):
            visible, val, _, _ = self._resolve_key(k)
            if visible:
                out[k] = val
        return out

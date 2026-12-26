"""Delta-CRDT state and merge primitives."""

from geococo.crdt.delta_crdt import (
    AdditiveCounterEntry,
    EpochCRDTStore,
    EpochDeltaBatch,
    LWWEntry,
    OpKind,
    UpdateOp,
    VersionTuple,
    compute_payload_hash,
)

__all__ = [
    "OpKind",
    "VersionTuple",
    "UpdateOp",
    "LWWEntry",
    "AdditiveCounterEntry",
    "EpochDeltaBatch",
    "EpochCRDTStore",
    "compute_payload_hash",
]

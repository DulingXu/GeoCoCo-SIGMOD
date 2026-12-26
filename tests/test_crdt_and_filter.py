"""Unit tests for Delta-CRDT ACI laws, Epoch Isolation, Partition Safety, and Lossless White-Data Filtering."""

from __future__ import annotations

import random

from geococo.config import FilterConfig
from geococo.crdt import EpochCRDTStore, UpdateOp
from geococo.filter import TaskPreservedFilter


def test_crdt_commutativity_associativity_idempotence() -> None:
    ops = [
        UpdateOp("t1", 0, 1, "k1", "PUT", "alpha", (1, 1, 0)),
        UpdateOp("t2", 1, 1, "k1", "PUT", "beta", (1, 3, 1)),
        UpdateOp("t3", 2, 1, "k1", "PUT", "gamma", (1, 2, 2)),
        UpdateOp("t4", 0, 1, "k2", "PUT", 100, (1, 1, 0)),
        UpdateOp("t5", 1, 1, "k2", "DEL", None, (1, 2, 1)),
        UpdateOp("t6", 0, 1, "cnt", "ADD", 12.5, (1, 1, 0)),
        UpdateOp("t7", 2, 1, "cnt", "ADD", -4.5, (1, 1, 2)),
    ]

    ref_store = EpochCRDTStore(node_id=0)
    for op in ops:
        ref_store.apply_update(op)
    expected = ref_store.snapshot_dict()
    assert expected["k1"] == "beta"
    assert "k2" not in expected
    assert expected["cnt"] == 8.0

    # Arbitrary permutations + random duplicate deliveries must converge to exact same state (§4.4, p.12)
    rng = random.Random(2026)
    for trial in range(25):
        bag = []
        for op in ops:
            multiplicity = rng.randint(1, 4)
            bag.extend([op] * multiplicity)
        rng.shuffle(bag)

        replica = EpochCRDTStore(node_id=trial + 1)
        for op in bag:
            replica.apply_update(op)
        assert replica.snapshot_dict() == expected


def test_epoch_boundary_delayed_rollover_and_partition_healing() -> None:
    store = EpochCRDTStore(node_id=0)
    op_e1 = UpdateOp("tx1", 0, 1, "acct", "PUT", 50, (1, 1, 0))
    store.ingest_epoch_updates(target_epoch=1, updates=[op_e1])
    assert store.snapshot_dict()["acct"] == 50

    # Late update belonging to already-sealed epoch 1 arrives during epoch 2 -> queued for epoch 3
    late_e1 = UpdateOp("tx_late", 1, 1, "late_key", "PUT", "arrived_late", (1, 5, 1))
    op_e2 = UpdateOp("tx2", 0, 2, "acct", "PUT", 75, (2, 1, 0))
    store.ingest_epoch_updates(target_epoch=2, updates=[op_e2, late_e1])
    assert "late_key" not in store.snapshot_dict()

    # Rolled over into epoch 3 cleanly!
    store.ingest_epoch_updates(target_epoch=3, updates=[])
    assert store.snapshot_dict()["late_key"] == "arrived_late"

    # Network partition buffers updates until healed (§4.4, p.12)
    part_op = UpdateOp("tx_part", 2, 4, "p_key", "PUT", "buffered", (4, 1, 2))
    applied = store.ingest_epoch_updates(target_epoch=4, updates=[part_op], partitioned=True)
    assert applied == 0
    assert "p_key" not in store.snapshot_dict()

    store.heal_partition(resume_epoch=5)
    assert store.snapshot_dict()["p_key"] == "buffered"


def test_white_data_filter_is_strictly_lossless() -> None:
    base_store_a = EpochCRDTStore(0)
    base_store_b = EpochCRDTStore(1)
    init_op = UpdateOp("init", 0, 0, "k_committed", "PUT", "v_init", (0, 5, 0))
    base_store_a.apply_update(init_op)
    base_store_b.apply_update(init_op)

    batch = [
        # 1) Null / NOOP white data
        UpdateOp("tx_noop", 0, 1, "k_noop", "NOOP", None, (1, 1, 0)),
        UpdateOp("tx_null", 1, 1, "k_null", "PUT", None, (1, 1, 1)),
        # 2) Stale read-set OCC conflict against k_committed (read version (0,1,0) < (0,5,0))
        UpdateOp("tx_stale_occ", 2, 1, "k_committed", "PUT", "should_abort", (1, 2, 2), read_versions=(("k_committed", (0, 1, 0)),)),
        # 3) Multiple intra-group redundant writes to hot_k -> only highest version (1, 9, 3) matters
        UpdateOp("tx_w1", 0, 1, "hot_k", "PUT", "old_v1", (1, 1, 0)),
        UpdateOp("tx_w2", 1, 1, "hot_k", "PUT", "old_v2", (1, 4, 1)),
        UpdateOp("tx_w3", 3, 1, "hot_k", "PUT", "winner_v3", (1, 9, 3)),
        # 4) Duplicate ADD UID + valid ADD
        UpdateOp("tx_add", 0, 1, "bal", "ADD", 25.0, (1, 1, 0)),
        UpdateOp("tx_add", 0, 1, "bal", "ADD", 25.0, (1, 1, 0)),
    ]

    filt = TaskPreservedFilter(FilterConfig(enabled=True))
    kept_ops, aborted, stats = filt.filter_updates(batch, local_store=base_store_a)

    assert "tx_stale_occ" in aborted
    assert stats.pruned_null_ops >= 2
    assert stats.pruned_redundant_ops >= 2
    assert len(kept_ops) == 2  # Only winner_v3 on hot_k + one ADD on bal!
    assert stats.byte_reduction_ratio > 0.50

    # Apply unfiltered (excluding explicit OCC read-set aborts) vs filtered -> identical state!
    for op in batch:
        if op.tx_id not in aborted and not (op.op_kind == "PUT" and op.value is None):
            base_store_b.apply_update(op)
    for op in kept_ops:
        base_store_a.apply_update(op)

    assert base_store_a.snapshot_dict() == base_store_b.snapshot_dict()

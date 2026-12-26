"""Regression tests covering all 6 reported bugs in GeoCoCo."""

from __future__ import annotations

import numpy as np
import pytest

from geococo import (
    EpochCRDTStore,
    EpochDeltaBatch,
    FilterConfig,
    GeoCoCoCommunicator,
    GeoCoCoConfig,
    PlannerConfig,
    TaskPreservedFilter,
    TransportConfig,
    UpdateOp,
    build_geo_cluster_topology,
    load_latency_file,
)
from geococo.db import MultiMasterClusterDB, RaftGeoCoCoCluster, TransactionSpec
from geococo.workloads import (
    generate_initial_tpcc_dataset,
    generate_tpcc_epochs,
    generate_ycsb_epochs,
)


# ---------------------------------------------------------------------------
# Bug 01: All-to-All communication failure must NEVER cause replica divergence
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_bug01_flat_all_to_all_comm_failure_preserves_consistency() -> None:
    topo = build_geo_cluster_topology(5, preset="alibaba_5")
    # Force WAN delay (50+ ms) with tiny 5ms RPC timeout so cross-region RPCs fail
    cfg = GeoCoCoConfig(
        num_nodes=5,
        planner=PlannerConfig(strategy="none", enable_tiv=False),
        transport=TransportConfig(
            base_port=0,
            emulate_wan_delay=True,
            delay_scale=1.0,
            rpc_timeout_ms=5.0,
        ),
    )
    comm = GeoCoCoCommunicator(cfg, topo.base_latency_ms)
    await comm.start()
    try:
        batches = {
            nid: EpochDeltaBatch(
                1,
                nid,
                [UpdateOp(f"tx-{nid}", nid, 1, f"k:{nid}", "PUT", f"v_{nid}", (1, 1, nid))],
            )
            for nid in range(5)
        }
        delivered, res = await comm.all_to_all(1, batches)
        assert res.sync_succeeded is False
        snaps = [comm.stores[nid].snapshot_dict() for nid in range(5)]
        assert all(s == snaps[0] for s in snaps), f"Divergent flat replicas: {snaps}"
        assert all(v == [] for v in delivered.values())
    finally:
        await comm.stop()


@pytest.mark.asyncio
async def test_bug01_hierarchical_s2_and_s3_failures_preserve_consistency() -> None:
    topo = build_geo_cluster_topology(6, preset="aws_wan", seed=42)

    # Case A: Stage 2 / Stage 3 link failure with failover_to_direct=False -> atomic epoch abort
    cfg_no_fb = GeoCoCoConfig(
        num_nodes=6,
        planner=PlannerConfig(strategy="geococo"),
        transport=TransportConfig(
            base_port=0,
            emulate_wan_delay=False,
            failover_to_direct=False,
        ),
    )
    comm = GeoCoCoCommunicator(cfg_no_fb, topo.base_latency_ms)
    await comm.start()
    try:
        orig_send = comm.transport.send_rpc

        async def _drop_stage3(src, dst, header, raw_payload, relay_node=None, is_inter_group=True):
            if header.get("stage") == "S3_BCAST":
                raise ConnectionError("Injected S3_BCAST failure")
            return await orig_send(src, dst, header, raw_payload, relay_node, is_inter_group)

        comm.transport.send_rpc = _drop_stage3  # type: ignore[method-assign]
        batches = {
            nid: EpochDeltaBatch(
                1,
                nid,
                [UpdateOp(f"tx-{nid}", nid, 1, f"key:{nid}", "PUT", nid * 100, (1, 1, nid))],
            )
            for nid in range(6)
        }
        _, res = await comm.all_to_all(1, batches)
        assert res.sync_succeeded is False
        snaps = [comm.stores[nid].snapshot_dict() for nid in range(6)]
        assert all(s == snaps[0] == {} for s in snaps), f"S3 failure caused divergence: {snaps}"
    finally:
        await comm.stop()

    # Case B: Stage 3 failure with failover_to_direct=True -> direct fallback recovers & converges!
    cfg_fb = GeoCoCoConfig(
        num_nodes=6,
        planner=PlannerConfig(strategy="geococo"),
        transport=TransportConfig(
            base_port=0,
            emulate_wan_delay=False,
            failover_to_direct=True,
        ),
    )
    comm_fb = GeoCoCoCommunicator(cfg_fb, topo.base_latency_ms)
    await comm_fb.start()
    try:
        orig_send_fb = comm_fb.transport.send_rpc

        async def _drop_s2_only(src, dst, header, raw_payload, relay_node=None, is_inter_group=True):
            if header.get("stage") == "S2_INTER":
                raise ConnectionError("Injected S2_INTER failure")
            return await orig_send_fb(src, dst, header, raw_payload, relay_node, is_inter_group)

        comm_fb.transport.send_rpc = _drop_s2_only  # type: ignore[method-assign]
        batches_fb = {
            nid: EpochDeltaBatch(
                1,
                nid,
                [UpdateOp(f"tx-{nid}", nid, 1, f"key:{nid}", "PUT", nid + 1, (1, 1, nid))],
            )
            for nid in range(6)
        }
        _, res_fb = await comm_fb.all_to_all(1, batches_fb)
        assert res_fb.failover_triggered is True
        assert res_fb.sync_succeeded is True
        snaps_fb = [comm_fb.stores[nid].snapshot_dict() for nid in range(6)]
        assert len(snaps_fb[0]) == 6
        assert all(s == snaps_fb[0] for s in snaps_fb)
    finally:
        await comm_fb.stop()


# ---------------------------------------------------------------------------
# Bug 02: Raft must NOT count transactions as committed without majority quorum
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_bug02_raft_quorum_loss_aborts_instead_of_committing() -> None:
    topo = build_geo_cluster_topology(5, preset="alibaba_5")
    epochs = generate_ycsb_epochs(workload="A", num_nodes=5, num_epochs=3, txs_per_epoch=20, seed=11)

    for enable_coco in (False, True):
        cfg = GeoCoCoConfig(
            num_nodes=5,
            planner=PlannerConfig(strategy="geococo" if enable_coco else "none"),
            transport=TransportConfig(base_port=0, emulate_wan_delay=False),
        )
        raft = RaftGeoCoCoCluster(cfg, topo.base_latency_ms, enable_geococo=enable_coco)
        await raft.start()
        try:
            # Fail 3 out of 5 nodes -> only 2 alive < quorum_size (3)
            raft.transport.fail_node(1)
            raft.transport.fail_node(2)
            raft.transport.fail_node(3)

            metrics = await raft.run_ycsb_workload("YCSB-A", epochs)
            assert metrics.total_committed_tx == 0
            assert metrics.aborted_tx == 60
        finally:
            await raft.stop()


@pytest.mark.asyncio
async def test_bug02_raft_minority_failure_still_commits_with_majority() -> None:
    topo = build_geo_cluster_topology(5, preset="alibaba_5")
    epochs = generate_ycsb_epochs(workload="A", num_nodes=5, num_epochs=2, txs_per_epoch=20, seed=11)
    cfg = GeoCoCoConfig(
        num_nodes=5,
        planner=PlannerConfig(strategy="geococo"),
        transport=TransportConfig(base_port=0, emulate_wan_delay=False),
    )
    raft = RaftGeoCoCoCluster(cfg, topo.base_latency_ms, enable_geococo=True)
    await raft.start()
    try:
        # Fail 2 out of 5 nodes -> 3 alive >= quorum_size (3)
        raft.transport.fail_node(3)
        raft.transport.fail_node(4)
        metrics = await raft.run_ycsb_workload("YCSB-A", epochs)
        assert metrics.total_committed_tx == 40
        assert metrics.aborted_tx == 0
    finally:
        await raft.stop()


# ---------------------------------------------------------------------------
# Bug 03: TPC-C ADD operations must preserve preloaded initial balances
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_bug03_tpcc_add_preserves_initial_ytd_balances() -> None:
    topo = build_geo_cluster_topology(5, preset="alibaba_5")
    cfg = GeoCoCoConfig(
        num_nodes=5,
        planner=PlannerConfig(strategy="geococo"),
        transport=TransportConfig(base_port=0, emulate_wan_delay=False),
    )
    db = MultiMasterClusterDB(cfg, topo.base_latency_ms)
    init_data = generate_initial_tpcc_dataset(num_warehouses=2, items_per_wh=10)
    db.preload_kv(init_data)

    # Confirm initial warehouse & district YTD balances are 300000.0 and 30000.0
    assert db.stores[0].read("W:1:ytd")[0] == 300000.0
    assert db.stores[0].read("D:1:1:ytd")[0] == 30000.0

    payment_txs = [
        [
            TransactionSpec(
                tx_id="pay-1",
                tx_type="Payment",
                origin_node=0,
                read_keys=["C:1:1:1"],
                writes=[("W:1:ytd", "ADD", 125.5), ("D:1:1:ytd", "ADD", 125.5)],
            ),
            TransactionSpec(
                tx_id="pay-2",
                tx_type="Payment",
                origin_node=2,
                read_keys=["C:1:1:1"],
                writes=[("W:1:ytd", "ADD", 74.5), ("D:1:1:ytd", "ADD", 74.5)],
            ),
        ]
    ]

    await db.start()
    try:
        await db.run_workload_epochs("TPCC-Payment", payment_txs)
        for nid in range(5):
            snap = db.stores[nid].snapshot_dict()
            assert np.isclose(snap["W:1:ytd"], 300200.0), f"Node {nid} lost initial W:1:ytd: {snap['W:1:ytd']}"
            assert np.isclose(snap["D:1:1:ytd"], 30200.0), f"Node {nid} lost initial D:1:1:ytd: {snap['D:1:1:ytd']}"
    finally:
        await db.stop()


def test_bug03_crdt_put_and_add_commute_out_of_order() -> None:
    op_put = UpdateOp("init", 0, 0, "acct", "PUT", 1000.0, (0, 1, 0))
    op_add = UpdateOp("add1", 1, 1, "acct", "ADD", 55.25, (1, 1, 1))

    s_a = EpochCRDTStore(0)
    s_a.apply_update(op_put)
    s_a.apply_update(op_add)

    s_b = EpochCRDTStore(1)
    s_b.apply_update(op_add)
    s_b.apply_update(op_put)

    assert s_a.snapshot_dict()["acct"] == 1055.25
    assert s_b.snapshot_dict()["acct"] == 1055.25


# ---------------------------------------------------------------------------
# Bug 04: OCC must NOT falsely abort recreating a previously deleted key
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_bug04_occ_allows_recreating_deleted_key() -> None:
    topo = build_geo_cluster_topology(5, preset="alibaba_5")
    cfg = GeoCoCoConfig(
        num_nodes=5,
        planner=PlannerConfig(strategy="geococo"),
        filter=FilterConfig(enabled=True, validate_occ_conflicts=True),
        transport=TransportConfig(base_port=0, emulate_wan_delay=False),
    )
    db = MultiMasterClusterDB(cfg, topo.base_latency_ms)
    await db.start()
    try:
        epochs = [
            # Epoch 1: Create key
            [TransactionSpec("tx-create", "Write", 0, ["user:99"], [("user:99", "PUT", "alice_v1")])],
            # Epoch 2: Delete key
            [TransactionSpec("tx-delete", "Delete", 0, ["user:99"], [("user:99", "DEL", None)])],
            # Epoch 3: Recreate key after reading tombstone
            [TransactionSpec("tx-recreate", "Write", 1, ["user:99"], [("user:99", "PUT", "alice_v2_reborn")])],
        ]
        metrics = await db.run_workload_epochs("Lifecycle", epochs)
        assert metrics.aborted_tx == 0
        assert metrics.total_committed_tx == 3
        for nid in range(5):
            assert db.stores[nid].read("user:99")[0] == "alice_v2_reborn"
            assert db.stores[nid].snapshot_dict()["user:99"] == "alice_v2_reborn"
    finally:
        await db.stop()


# ---------------------------------------------------------------------------
# Bug 05: Repeated workload runs must advance epochs monotonically
# ---------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_bug05_repeated_workload_runs_advance_epochs_without_regression() -> None:
    topo = build_geo_cluster_topology(5, preset="alibaba_5")
    cfg = GeoCoCoConfig(
        num_nodes=5,
        planner=PlannerConfig(strategy="geococo"),
        filter=FilterConfig(enabled=True),
        transport=TransportConfig(base_port=0, emulate_wan_delay=False),
    )
    db = MultiMasterClusterDB(cfg, topo.base_latency_ms)
    await db.start()
    try:
        run1 = [
            [TransactionSpec("r1-e1", "W", 0, ["shared_k"], [("shared_k", "PUT", "phase1_e1")])],
            [TransactionSpec("r1-e2", "W", 1, ["shared_k"], [("shared_k", "PUT", "phase1_e2")])],
            [TransactionSpec("r1-e3", "W", 2, ["shared_k"], [("shared_k", "PUT", "phase1_e3")])],
        ]
        m1 = await db.run_workload_epochs("Phase1", run1)
        assert m1.total_committed_tx == 3
        assert db.stores[0].current_epoch == 3
        assert db.stores[0].read("shared_k")[0] == "phase1_e3"

        # Second invocation on the same DB instance must advance to Epoch 4, NOT reset to Epoch 1!
        run2 = [
            [TransactionSpec("r2-e1", "W", 0, ["shared_k"], [("shared_k", "PUT", "phase2_updated")])],
        ]
        m2 = await db.run_workload_epochs("Phase2", run2)
        assert m2.total_committed_tx == 1
        assert m2.aborted_tx == 0
        assert db.stores[0].current_epoch == 4
        for nid in range(5):
            assert db.stores[nid].read("shared_k")[0] == "phase2_updated"
    finally:
        await db.stop()


# ---------------------------------------------------------------------------
# Bug 06: Custom CSV latency matrix parser alignment, formats, and validation
# ---------------------------------------------------------------------------
def test_bug06_csv_loader_permuted_row_labels_and_header_only_formats(tmp_path) -> None:
    # 1) Permuted row order relative to column header order must align by label
    perm_csv = tmp_path / "permuted.csv"
    perm_csv.write_text(
        "region,Tokyo,Singapore,Frankfurt\n"
        "Singapore,68.9,0.0,171.8\n"
        "Frankfurt,239.1,172.0,0.0\n"
        "Tokyo,0.0,68.4,238.7\n",
        encoding="utf-8",
    )
    names, mat = load_latency_file(perm_csv)
    assert names == ("Tokyo", "Singapore", "Frankfurt")
    assert np.isclose(mat[0, 1], 68.4)   # Tokyo -> Singapore
    assert np.isclose(mat[1, 0], 68.9)   # Singapore -> Tokyo
    assert np.isclose(mat[1, 2], 171.8)  # Singapore -> Frankfurt
    assert np.isclose(mat[2, 0], 239.1)  # Frankfurt -> Tokyo
    assert np.all(np.diag(mat) == 0.0)

    # 2) Header-only square matrix CSV (N column names + N rows of N numbers)
    hdr_only = tmp_path / "header_only.csv"
    hdr_only.write_text(
        "N1,N2,N3\n"
        "0,15.5,90.0\n"
        "15.2,0,45.0\n"
        "91.0,44.5,0\n",
        encoding="utf-8",
    )
    h_names, h_mat = load_latency_file(hdr_only)
    assert h_names == ("N1", "N2", "N3")
    assert np.isclose(h_mat[0, 2], 90.0)
    assert np.isclose(h_mat[2, 1], 44.5)

    # 3) Mismatched row label must raise ValueError
    bad_label = tmp_path / "bad_label.csv"
    bad_label.write_text(
        "region,A,B\n"
        "A,0,10\n"
        "UNKNOWN,10,0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="does not match"):
        load_latency_file(bad_label)

    # 4) Incomplete edge-list missing pairs must raise ValueError instead of silent 0.0 ms
    incomplete_edges = tmp_path / "incomplete_edges.csv"
    incomplete_edges.write_text(
        "src,dst,latency_ms\n"
        "A,B,10.0\n"
        "B,A,10.0\n"
        "B,C,20.0\n"
        "C,B,20.0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Incomplete edge-list"):
        load_latency_file(incomplete_edges)

    # 5) Negative or NaN latency must raise ValueError
    neg_csv = tmp_path / "neg.csv"
    neg_csv.write_text("0,-5\n10,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match=">= 0.0"):
        load_latency_file(neg_csv)

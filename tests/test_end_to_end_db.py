"""End-to-end tests for Multi-Master OCC+CRDT DB and RaftTransport on TPC-C and YCSB."""

from __future__ import annotations

import pytest

from geococo.config import EvaluationConfig, FilterConfig, GeoCoCoConfig, PlannerConfig, TransportConfig
from geococo.db import MultiMasterClusterDB, RaftGeoCoCoCluster
from geococo.topology import build_geo_cluster_topology
from geococo.workloads import (
    generate_initial_tpcc_dataset,
    generate_initial_ycsb_dataset,
    generate_tpcc_epochs,
    generate_ycsb_epochs,
)


@pytest.mark.asyncio
async def test_multimaster_tpcc_geococo_outperforms_baseline() -> None:
    topo = build_geo_cluster_topology(5, preset="alibaba_5", seed=42)
    init_data = generate_initial_tpcc_dataset(num_warehouses=10, items_per_wh=25)
    epochs = generate_tpcc_epochs(mix="A", num_nodes=5, num_warehouses=10, num_epochs=10, txs_per_epoch=50, seed=42)

    cfg_base = GeoCoCoConfig(
        num_nodes=5,
        planner=PlannerConfig(strategy="none", enable_tiv=False),
        filter=FilterConfig(enabled=False),
        transport=TransportConfig(base_port=0, emulate_wan_delay=False),
    )
    db_base = MultiMasterClusterDB(cfg_base, topo.base_latency_ms)
    db_base.preload_kv(init_data)
    await db_base.start()
    try:
        m_base = await db_base.run_workload_epochs("TPCC-A", epochs)
    finally:
        await db_base.stop()

    cfg_coco = GeoCoCoConfig(
        num_nodes=5,
        planner=PlannerConfig(strategy="geococo", enable_tiv=True),
        filter=FilterConfig(enabled=True),
        transport=TransportConfig(base_port=0, emulate_wan_delay=False),
    )
    db_coco = MultiMasterClusterDB(cfg_coco, topo.base_latency_ms)
    db_coco.preload_kv(init_data)
    await db_coco.start()
    try:
        m_coco = await db_coco.run_workload_epochs("TPCC-A", epochs)
        # All 5 replicas must hold identical post-benchmark state
        ref = db_coco.stores[0].snapshot_dict()
        for i in range(1, 5):
            assert db_coco.stores[i].snapshot_dict() == ref
    finally:
        await db_coco.stop()

    assert m_coco.tpm_total > m_base.tpm_total
    assert m_coco.inter_group_wan_bytes < m_base.inter_group_wan_bytes


@pytest.mark.asyncio
async def test_raft_ycsb_geococo_outperforms_baseline() -> None:
    topo = build_geo_cluster_topology(7, preset="aws_wan", seed=55, tiv_detour_ratio=0.45)
    epochs = generate_ycsb_epochs(workload="A", num_nodes=7, num_epochs=10, txs_per_epoch=50, seed=55)

    cfg_base = GeoCoCoConfig(
        num_nodes=7,
        planner=PlannerConfig(strategy="none", enable_tiv=False),
        filter=FilterConfig(enabled=False),
        transport=TransportConfig(base_port=0, emulate_wan_delay=False),
    )
    r_base = RaftGeoCoCoCluster(cfg_base, topo.base_latency_ms, enable_geococo=False)
    await r_base.start()
    try:
        m_base = await r_base.run_ycsb_workload("YCSB-A", epochs)
    finally:
        await r_base.stop()

    cfg_coco = GeoCoCoConfig(
        num_nodes=7,
        planner=PlannerConfig(strategy="geococo", enable_tiv=True),
        filter=FilterConfig(enabled=True),
        transport=TransportConfig(base_port=0, emulate_wan_delay=False),
    )
    r_coco = RaftGeoCoCoCluster(cfg_coco, topo.base_latency_ms, enable_geococo=True)
    await r_coco.start()
    try:
        m_coco = await r_coco.run_ycsb_workload("YCSB-A", epochs)
    finally:
        await r_coco.stop()

    assert m_coco.ops_per_sec > m_base.ops_per_sec
    assert m_coco.inter_group_wan_bytes < m_base.inter_group_wan_bytes


@pytest.mark.asyncio
async def test_wall_clock_timing_mode_and_eval_config() -> None:
    topo = build_geo_cluster_topology(5, preset="alibaba_5")
    epochs = generate_ycsb_epochs(workload="A", num_nodes=5, num_epochs=4, txs_per_epoch=20, seed=7)
    eval_cfg = EvaluationConfig(
        timing_mode="wall_clock",
        intra_to_wan_serialization_ratio=0.25,
        wan_bandwidth_mbps=40.0,
    )
    cfg = GeoCoCoConfig(
        num_nodes=5,
        planner=PlannerConfig(strategy="geococo"),
        transport=TransportConfig(base_port=0, emulate_wan_delay=True, delay_scale=0.05),
        evaluation=eval_cfg,
    )
    db = MultiMasterClusterDB(cfg, topo.base_latency_ms)
    await db.start()
    try:
        m = await db.run_workload_epochs("YCSB-WC", epochs)
        assert m.total_committed_tx > 0
        assert abs(m.simulated_elapsed_sec - m.wall_elapsed_sec) < 1e-6
    finally:
        await db.stop()


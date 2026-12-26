"""Integration tests for Async TCP TIV Overlay, Collective Primitives, Plan Snapshot Isolation, and Failover."""

from __future__ import annotations

import numpy as np
import pytest

from geococo import (
    EpochDeltaBatch,
    GeoCoCoCommunicator,
    GeoCoCoConfig,
    PlannerConfig,
    TransportConfig,
    UpdateOp,
    build_geo_cluster_topology,
)
from geococo.c_bridge import GeoCoCoBridgeServer


@pytest.mark.asyncio
async def test_all_collectives_and_zlib_compression() -> None:
    topo = build_geo_cluster_topology(6, preset="aws_wan", seed=42, tiv_detour_ratio=0.45)
    cfg = GeoCoCoConfig(
        num_nodes=6,
        planner=PlannerConfig(strategy="geococo"),
        transport=TransportConfig(base_port=0, emulate_wan_delay=False, enable_zlib_compression=True),
    )
    comm = GeoCoCoCommunicator(cfg, topo.base_latency_ms)
    await comm.start()
    try:
        # 1) AllToAll
        batches = {
            i: EpochDeltaBatch(1, i, [UpdateOp(f"tx-{i}", i, 1, f"key:{i}", "PUT", f"payload_{i}" * 20, (1, 1, i))])
            for i in range(6)
        }
        _, res = await comm.all_to_all(1, batches)
        assert res.wire_bytes_delta > 0
        ref = comm.stores[0].snapshot_dict()
        assert len(ref) == 6
        for i in range(1, 6):
            assert comm.stores[i].snapshot_dict() == ref

        # 2) Broadcast
        bcast_batch = EpochDeltaBatch(2, 0, [UpdateOp("bcast", 0, 2, "cfg", "PUT", "v2", (2, 1, 0))])
        rx_bcast = await comm.broadcast(2, root_node=0, batch=bcast_batch)
        assert len(rx_bcast) == 6
        assert all(rx_bcast[i].updates[0].value == "v2" for i in range(6))

        # 3) Gather
        gather_ops = await comm.gather(3, root_node=2, local_batches=batches)
        assert len(gather_ops) == 6

        # 4) AllReduce (sum)
        vecs = {i: {"metric_a": float(i + 1), "metric_b": 2.0} for i in range(6)}
        reduced = await comm.all_reduce(4, vecs, reduce_op="sum")
        for i in range(6):
            assert np.isclose(reduced[i]["metric_a"], 21.0)
            assert np.isclose(reduced[i]["metric_b"], 12.0)
    finally:
        await comm.stop()


@pytest.mark.asyncio
async def test_transactional_plan_isolation_and_aggregator_failover() -> None:
    topo = build_geo_cluster_topology(7, preset="aws_wan", seed=19)
    cfg = GeoCoCoConfig(
        num_nodes=7,
        planner=PlannerConfig(strategy="geococo"),
        transport=TransportConfig(base_port=0, emulate_wan_delay=False, rpc_timeout_ms=300.0),
    )
    comm = GeoCoCoCommunicator(cfg, topo.base_latency_ms)
    await comm.start()
    try:
        # Pin epoch 1 plan, then mutate active_plan concurrently before executing epoch 1
        pinned_e1 = comm.pin_epoch_plan(epoch_id=1)
        alt_plan = GroupingOrchestrator_alt = comm.orchestrator.compute_plan(topo.base_latency_ms * 1.3)
        comm.update_plan_async_safe(alt_plan)

        # Pinned epoch 1 snapshot must remain untouched (§5 Transactional Isolation)
        assert comm.pin_epoch_plan(epoch_id=1).plan_id == pinned_e1.plan_id

        # Crash an active aggregator and run Epoch 2 -> must fallback to direct & replan for Epoch 3!
        dead_agg = comm.active_plan.group_aggregators[0]
        comm.transport.fail_node(dead_agg)
        batches = {
            i: EpochDeltaBatch(2, i, [UpdateOp(f"f-{i}", i, 2, f"fk:{i}", "PUT", i, (2, 1, i))])
            for i in range(7)
        }
        _, res = await comm.all_to_all(2, batches)
        assert res.failover_triggered is True
        assert dead_agg not in comm.active_plan.group_aggregators

        alive = [i for i in range(7) if i != dead_agg]
        snap0 = comm.stores[alive[0]].snapshot_dict()
        assert len(snap0) == 6
        for nid in alive[1:]:
            assert comm.stores[nid].snapshot_dict() == snap0
    finally:
        await comm.stop()


@pytest.mark.asyncio
async def test_c_bridge_sidecar_protocol() -> None:
    import asyncio
    import json
    import struct

    topo = build_geo_cluster_topology(5, preset="alibaba_5")
    cfg = GeoCoCoConfig(num_nodes=5, transport=TransportConfig(base_port=0, emulate_wan_delay=False))
    comm = GeoCoCoCommunicator(cfg, topo.base_latency_ms)
    await comm.start()
    bridge = GeoCoCoBridgeServer(comm, bind_port=0)
    await bridge.start()
    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", bridge.bound_port)
        req = json.dumps({"cmd": "GET_PLAN"}).encode("utf-8")
        writer.write(struct.pack("!I", len(req)) + req)
        await writer.drain()
        (rlen,) = struct.unpack("!I", await reader.readexactly(4))
        resp = json.loads((await reader.readexactly(rlen)).decode("utf-8"))
        assert resp["status"] == "OK"
        assert resp["num_groups"] >= 2
        writer.close()
        await writer.wait_closed()
    finally:
        await bridge.stop()
        await comm.stop()

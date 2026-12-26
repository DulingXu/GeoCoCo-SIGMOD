"""Command-line interface (`geococo`) for running demos, benchmarks, and the C++/Go bridge."""

from __future__ import annotations

import argparse
import asyncio
import sys

from geococo.c_bridge import GeoCoCoBridgeServer
from geococo.communicator import GeoCoCoCommunicator
from geococo.config import (
    EvaluationConfig,
    FilterConfig,
    GeoCoCoConfig,
    PlannerConfig,
    TimingMode,
    TransportConfig,
)
from geococo.db.multimaster import MultiMasterClusterDB
from geococo.topology import build_geo_cluster_topology, compute_tiv_ratio
from geococo.workloads.tpcc import generate_initial_tpcc_dataset, generate_tpcc_epochs


async def _run_quickstart_demo(
    num_nodes: int | None = 8,
    latency_file: str | None = None,
    timing_mode: TimingMode = "analytic_wan",
    intra_bw_ratio: float = 0.25,
    wan_bw_mbps: float = 15.0,
    local_exec_ms: float = 0.0,
) -> None:
    topo = build_geo_cluster_topology(num_nodes=num_nodes, preset="aws_wan", seed=42, latency_file=latency_file)
    n = topo.num_nodes
    tiv_pct = compute_tiv_ratio(topo.base_latency_ms, min_gain_ms=2.0) * 100.0
    src_desc = latency_file if latency_file else "datasets/aws_cloudping_empirical.csv"
    print(f"=== GeoCoCo Quickstart Demo ({n}-Node Cluster | Source: {src_desc} | Natural TIV={tiv_pct:.1f}%) ===")
    print(f"Regions  : {', '.join(topo.node_names)}")
    print(f"EvalCfg  : timing_mode={timing_mode}, intra_to_wan_ratio={intra_bw_ratio}, wan_bw={wan_bw_mbps}Mbps")

    init_data = generate_initial_tpcc_dataset(num_warehouses=max(8, n * 2), items_per_wh=30)
    epochs = generate_tpcc_epochs(
        mix="A",
        num_nodes=n,
        num_warehouses=max(8, n * 2),
        num_epochs=8 if timing_mode == "wall_clock" else 15,
        txs_per_epoch=60,
        seed=42,
    )
    eval_cfg = EvaluationConfig(
        timing_mode=timing_mode,
        wan_bandwidth_mbps=wan_bw_mbps,
        intra_to_wan_serialization_ratio=intra_bw_ratio,
        local_tx_exec_overhead_ms=local_exec_ms,
    )

    for label, strat, filt in [
        ("Baseline (Flat All-to-All, No Filter)", "none", False),
        ("GeoCoCo (MILP Grouping + TIV Relays + White-Data Filter)", "geococo", True),
    ]:
        cfg = GeoCoCoConfig(
            num_nodes=n,
            planner=PlannerConfig(strategy=strat, enable_tiv=(strat == "geococo")),  # type: ignore[arg-type]
            filter=FilterConfig(enabled=filt),
            transport=TransportConfig(
                base_port=0,
                emulate_wan_delay=(timing_mode == "wall_clock"),
                delay_scale=0.15 if timing_mode == "wall_clock" else 1.0,
                bandwidth_mbps=wan_bw_mbps if timing_mode == "wall_clock" else None,
            ),
            evaluation=eval_cfg,
        )
        db = MultiMasterClusterDB(cfg, topo.base_latency_ms, seed=42)
        db.preload_kv(init_data)
        await db.start()
        try:
            plan = db.communicator.active_plan
            m = await db.run_workload_epochs("TPCC-A", epochs)
            print(f"\n[{label}]")
            print(f"  Groups (k) / Aggregators : k={plan.num_groups}, aggregators={plan.group_aggregators}")
            print(f"  Throughput (tpmTOTAL)    : {m.tpm_total:8.1f} tpm  (tpmC: {m.tpm_c:7.1f})")
            print(f"  P50 / P99 Latency        : {m.p50_latency_ms:6.2f} ms / {m.p99_latency_ms:6.2f} ms")
            print(f"  Inter-Region WAN Traffic : {m.inter_group_wan_bytes / 1024.0:7.1f} KB  (Pruned White Ops: {m.pruned_white_ops})")
        finally:
            await db.stop()


async def _run_bridge_daemon(num_nodes: int | None, port: int, latency_file: str | None = None) -> None:
    topo = build_geo_cluster_topology(num_nodes=num_nodes, preset="aws_wan", seed=42, latency_file=latency_file)
    cfg = GeoCoCoConfig(
        num_nodes=topo.num_nodes,
        transport=TransportConfig(base_port=0, emulate_wan_delay=False),
    )
    comm = GeoCoCoCommunicator(cfg, topo.base_latency_ms)
    await comm.start()
    bridge = GeoCoCoBridgeServer(comm, bind_port=port)
    await bridge.start()
    print(f"GeoCoCo C++/Go Bridge listening on 127.0.0.1:{bridge.bound_port} for {topo.num_nodes}-node cluster. Press Ctrl+C to stop.")
    try:
        while True:
            await asyncio.sleep(3600)
    except asyncio.CancelledError:
        pass
    finally:
        await bridge.stop()
        await comm.stop()


def _add_common_eval_args(p: argparse.ArgumentParser, default_wan_bw: float = 40.0) -> None:
    p.add_argument(
        "--latency-file",
        type=str,
        default=None,
        help="Optional path to a custom CSV or JSON latency matrix/edge-list dataset",
    )
    p.add_argument(
        "--timing-mode",
        choices=["analytic_wan", "wall_clock"],
        default="analytic_wan",
        help="Evaluation timing mode: fast 'analytic_wan' (default) or pure stopwatch 'wall_clock'",
    )
    p.add_argument(
        "--intra-bw-ratio",
        type=float,
        default=0.25,
        help="Intra-group vs. WAN serialization ratio B_WAN/B_intra (default: 0.25)",
    )
    p.add_argument(
        "--wan-bw-mbps",
        type=float,
        default=default_wan_bw,
        help=f"Inter-region WAN bottleneck bandwidth in Mbps (default: {default_wan_bw})",
    )
    p.add_argument(
        "--local-exec-ms",
        type=float,
        default=0.0,
        help="Optional per-epoch local SQL/storage execution overhead in ms (default: 0.0)",
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="geococo",
        description="GeoCoCo: Performant Synchronization in Geo-Distributed Databases (SIGMOD 2026)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run an interactive multi-region GeoCoCo vs. Baseline demo")
    p_demo.add_argument("--nodes", type=int, default=None, help="Number of nodes (defaults to 8 or CSV size)")
    _add_common_eval_args(p_demo, default_wan_bw=15.0)

    p_bench = sub.add_parser("benchmark", help="Run paper reproduction experiments")
    p_bench.add_argument(
        "target",
        choices=["all", "exp1", "exp2", "exp3", "exp4"],
        default="all",
        nargs="?",
        help="Which experiment suite to run",
    )
    p_bench.add_argument("--output-dir", type=str, default="results", help="Directory for CSV/JSON/PNG outputs")
    _add_common_eval_args(p_bench)

    p_bridge = sub.add_parser("bridge", help="Start local C++/Go IPC sidecar bridge daemon")
    p_bridge.add_argument("--num-nodes", type=int, default=None)
    p_bridge.add_argument("--port", type=int, default=19900)
    p_bridge.add_argument("--latency-file", type=str, default=None, help="Optional custom latency CSV/JSON file")

    args = parser.parse_args(argv)

    if args.command == "demo":
        n_arg = args.nodes if args.nodes is not None else (None if args.latency_file else 8)
        asyncio.run(
            _run_quickstart_demo(
                num_nodes=n_arg,
                latency_file=args.latency_file,
                timing_mode=args.timing_mode,
                intra_bw_ratio=args.intra_bw_ratio,
                wan_bw_mbps=args.wan_bw_mbps,
                local_exec_ms=args.local_exec_ms,
            )
        )
    elif args.command == "bridge":
        n_arg = args.num_nodes if args.num_nodes is not None else (None if args.latency_file else 5)
        try:
            asyncio.run(_run_bridge_daemon(num_nodes=n_arg, port=args.port, latency_file=args.latency_file))
        except KeyboardInterrupt:
            sys.exit(0)
    elif args.command == "benchmark":
        from experiments.exp1_makespan_and_rounds import run_exp1
        from experiments.exp2_grouping_and_tiv import run_exp2
        from experiments.exp3_whitedata_filtering import run_exp3_async
        from experiments.exp4_end_to_end_db import run_exp4_async

        eval_cfg = EvaluationConfig(
            timing_mode=args.timing_mode,
            wan_bandwidth_mbps=args.wan_bw_mbps,
            intra_to_wan_serialization_ratio=args.intra_bw_ratio,
            local_tx_exec_overhead_ms=args.local_exec_ms,
        )
        out = args.output_dir
        if args.target in ("all", "exp1"):
            run_exp1(output_dir=out, latency_file=args.latency_file, eval_config=eval_cfg)
        if args.target in ("all", "exp2"):
            run_exp2(output_dir=out, latency_file=args.latency_file, eval_config=eval_cfg)
        if args.target in ("all", "exp3"):
            asyncio.run(run_exp3_async(output_dir=out, latency_file=args.latency_file, eval_config=eval_cfg))
        if args.target in ("all", "exp4"):
            asyncio.run(run_exp4_async(output_dir=out, latency_file=args.latency_file, eval_config=eval_cfg))


if __name__ == "__main__":
    main()

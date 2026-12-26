"""Experiment 4: End-to-End Throughput on Multi-Master TPC-C (A-D) & Raft YCSB (A-D) (§6.3, Fig. 11)."""

from __future__ import annotations

import argparse
import asyncio
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from geococo.config import EvaluationConfig, FilterConfig, GeoCoCoConfig, PlannerConfig, TransportConfig
from geococo.db.multimaster import MultiMasterClusterDB
from geococo.db.raft_transport import RaftGeoCoCoCluster
from geococo.topology import PchipWanTraceGenerator, build_geo_cluster_topology
from geococo.workloads.tpcc import generate_initial_tpcc_dataset, generate_tpcc_epochs
from geococo.workloads.ycsb import generate_ycsb_epochs


async def run_exp4_async(
    num_epochs: int = 24,
    txs_per_epoch: int = 80,
    output_dir: str = "results",
    latency_file: str | None = None,
    eval_config: EvaluationConfig = EvaluationConfig(),
) -> List[Dict[str, object]]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    use_wc = eval_config.timing_mode == "wall_clock"
    eff_epochs = min(num_epochs, 8) if use_wc else num_epochs
    topo_5 = build_geo_cluster_topology(
        None if latency_file else 5,
        preset="alibaba_5",
        seed=42,
        latency_file=latency_file,
    )
    n5 = topo_5.num_nodes
    traces_5 = PchipWanTraceGenerator(topo_5, num_rounds=eff_epochs + 10, anchor_stride=8, seed=63)
    init_tpcc = generate_initial_tpcc_dataset(num_warehouses=max(10, n5 * 4), items_per_wh=40)

    summary_rows: List[Dict[str, object]] = []
    tpcc_base_vals, tpcc_coco_vals = [], []

    print("\n================ Experiment 4A: Multi-Master (GeoGauss Style) on TPC-C A-D ================")
    for mix in ("A", "B", "C", "D"):
        epochs_tpcc = generate_tpcc_epochs(
            mix=mix,
            num_nodes=n5,
            num_warehouses=max(10, n5 * 4),
            num_epochs=eff_epochs,
            txs_per_epoch=txs_per_epoch,
            seed=100 + ord(mix),
        )

        # 1) Baseline: Default flat all-to-all without grouping or filtering
        cfg_base = GeoCoCoConfig(
            num_nodes=n5,
            planner=PlannerConfig(strategy="none", enable_tiv=False),
            filter=FilterConfig(enabled=False),
            transport=TransportConfig(
                base_port=0,
                emulate_wan_delay=use_wc,
                delay_scale=0.15 if use_wc else 1.0,
                bandwidth_mbps=eval_config.wan_bandwidth_mbps if use_wc else None,
            ),
            evaluation=eval_config,
        )
        db_base = MultiMasterClusterDB(cfg_base, topo_5.base_latency_ms, seed=42)
        db_base.preload_kv(init_tpcc)
        await db_base.start()
        try:
            m_base = await db_base.run_workload_epochs(
                f"TPCC-{mix}", epochs_tpcc, trace_fn=traces_5.get_matrix
            )
        finally:
            await db_base.stop()

        # 2) GeoCoCo: Latency-aware MILP grouping + TIV relays + Task-Preserved White-Data Filter
        cfg_coco = GeoCoCoConfig(
            num_nodes=n5,
            planner=PlannerConfig(strategy="geococo", enable_tiv=True),
            filter=FilterConfig(enabled=True),
            transport=TransportConfig(
                base_port=0,
                emulate_wan_delay=use_wc,
                delay_scale=0.15 if use_wc else 1.0,
                bandwidth_mbps=eval_config.wan_bandwidth_mbps if use_wc else None,
            ),
            evaluation=eval_config,
        )
        db_coco = MultiMasterClusterDB(cfg_coco, topo_5.base_latency_ms, seed=42)
        db_coco.preload_kv(init_tpcc)
        await db_coco.start()
        try:
            m_coco = await db_coco.run_workload_epochs(
                f"TPCC-{mix}", epochs_tpcc, trace_fn=traces_5.get_matrix
            )
        finally:
            await db_coco.stop()

        gain_pct = (m_coco.tpm_total - m_base.tpm_total) / max(1.0, m_base.tpm_total) * 100.0
        wan_cut_pct = (1.0 - m_coco.inter_group_wan_bytes / max(1, m_base.inter_group_wan_bytes)) * 100.0
        tpcc_base_vals.append(m_base.tpm_total)
        tpcc_coco_vals.append(m_coco.tpm_total)

        row = {
            "engine": "MultiMaster_GeoGauss",
            "workload": f"TPCC-{mix}",
            "baseline_throughput": round(m_base.tpm_total, 1),
            "geococo_throughput": round(m_coco.tpm_total, 1),
            "unit": "tpmTOTAL",
            "throughput_gain_pct": round(gain_pct, 2),
            "baseline_p99_ms": round(m_base.p99_latency_ms, 2),
            "geococo_p99_ms": round(m_coco.p99_latency_ms, 2),
            "wan_traffic_reduction_pct": round(wan_cut_pct, 2),
        }
        summary_rows.append(row)
        print(
            f"  TPCC-{mix} | Baseline={m_base.tpm_total:8.1f} tpmTOTAL -> GeoCoCo={m_coco.tpm_total:8.1f} tpmTOTAL"
            f" (+{gain_pct:5.2f}%) | WAN Cut={wan_cut_pct:5.1f}%"
        )

    # --- Part B: Raft Replication (CockroachDB Style) on YCSB A-D (Fig. 11b) ---
    print("\n================ Experiment 4B: Raft Replication (CRDB Style) on YCSB A-D ================")
    topo_raft = build_geo_cluster_topology(
        None if latency_file else 7, preset="aws_wan", seed=55, latency_file=latency_file
    )
    nr = topo_raft.num_nodes
    traces_raft = PchipWanTraceGenerator(topo_raft, num_rounds=eff_epochs + 10, anchor_stride=8, seed=88)
    ycsb_base_vals, ycsb_coco_vals = [], []

    for w in ("A", "B", "C", "D"):
        epochs_ycsb = generate_ycsb_epochs(
            workload=w,
            num_nodes=nr,
            num_epochs=eff_epochs,
            txs_per_epoch=txs_per_epoch,
            num_keys=300,
            zipf_theta=0.75,
            seed=200 + ord(w),
        )

        cfg_r_base = GeoCoCoConfig(
            num_nodes=nr,
            planner=PlannerConfig(strategy="none", enable_tiv=False),
            filter=FilterConfig(enabled=False),
            transport=TransportConfig(
                base_port=0,
                emulate_wan_delay=use_wc,
                delay_scale=0.15 if use_wc else 1.0,
                bandwidth_mbps=eval_config.wan_bandwidth_mbps if use_wc else None,
            ),
            evaluation=eval_config,
        )
        r_base = RaftGeoCoCoCluster(cfg_r_base, topo_raft.base_latency_ms, enable_geococo=False)
        await r_base.start()
        try:
            mr_base = await r_base.run_ycsb_workload(f"YCSB-{w}", epochs_ycsb, trace_fn=traces_raft.get_matrix)
        finally:
            await r_base.stop()

        cfg_r_coco = GeoCoCoConfig(
            num_nodes=nr,
            planner=PlannerConfig(strategy="geococo", enable_tiv=True),
            filter=FilterConfig(enabled=True),
            transport=TransportConfig(
                base_port=0,
                emulate_wan_delay=use_wc,
                delay_scale=0.15 if use_wc else 1.0,
                bandwidth_mbps=eval_config.wan_bandwidth_mbps if use_wc else None,
            ),
            evaluation=eval_config,
        )
        r_coco = RaftGeoCoCoCluster(cfg_r_coco, topo_raft.base_latency_ms, enable_geococo=True)
        await r_coco.start()
        try:
            mr_coco = await r_coco.run_ycsb_workload(f"YCSB-{w}", epochs_ycsb, trace_fn=traces_raft.get_matrix)
        finally:
            await r_coco.stop()

        gain_pct = (mr_coco.ops_per_sec - mr_base.ops_per_sec) / max(1.0, mr_base.ops_per_sec) * 100.0
        p99_red_pct = (mr_base.p99_latency_ms - mr_coco.p99_latency_ms) / max(1e-6, mr_base.p99_latency_ms) * 100.0
        wan_cut_pct = (1.0 - mr_coco.inter_group_wan_bytes / max(1, mr_base.inter_group_wan_bytes)) * 100.0
        ycsb_base_vals.append(mr_base.ops_per_sec)
        ycsb_coco_vals.append(mr_coco.ops_per_sec)

        row = {
            "engine": "Raft_CockroachDB",
            "workload": f"YCSB-{w}",
            "baseline_throughput": round(mr_base.ops_per_sec, 1),
            "geococo_throughput": round(mr_coco.ops_per_sec, 1),
            "unit": "ops/sec",
            "throughput_gain_pct": round(gain_pct, 2),
            "baseline_p99_ms": round(mr_base.p99_latency_ms, 2),
            "geococo_p99_ms": round(mr_coco.p99_latency_ms, 2),
            "wan_traffic_reduction_pct": round(wan_cut_pct, 2),
        }
        summary_rows.append(row)
        print(
            f"  YCSB-{w} | Baseline={mr_base.ops_per_sec:7.1f} ops/s -> GeoCoCo={mr_coco.ops_per_sec:7.1f} ops/s"
            f" (+{gain_pct:5.2f}%) | p99 Cut={p99_red_pct:5.1f}% | WAN Cut={wan_cut_pct:5.1f}%"
        )

    csv_file = out_path / "exp4_summary.csv"
    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Plot Fig. 11 side-by-side bar chart
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), dpi=150)
    x = np.arange(4)
    w_bar = 0.35

    axes[0].bar(x - w_bar / 2, tpcc_base_vals, w_bar, label="GeoGauss Baseline", color="#95a5a6")
    bars0 = axes[0].bar(x + w_bar / 2, tpcc_coco_vals, w_bar, label="GeoCoCo on GeoGauss", color="#2980b9")
    for idx_b, b in enumerate(bars0):
        pct = (tpcc_coco_vals[idx_b] - tpcc_base_vals[idx_b]) / max(1.0, tpcc_base_vals[idx_b]) * 100.0
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            b.get_height() * 1.015,
            f"+{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )
    axes[0].set_ylim(0, max(tpcc_coco_vals) * 1.24)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["TPCC-A", "TPCC-B", "TPCC-C", "TPCC-D"])
    axes[0].set_ylabel("Throughput (tpmTOTAL)")
    axes[0].set_title("(a) Multi-Master Performance on TPC-C")
    axes[0].legend(loc="upper left")
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(x - w_bar / 2, ycsb_base_vals, w_bar, label="CockroachDB Baseline", color="#bdc3c7")
    bars1 = axes[1].bar(x + w_bar / 2, ycsb_coco_vals, w_bar, label="GeoCoCo on CockroachDB", color="#27ae60")
    for idx_b, b in enumerate(bars1):
        pct = (ycsb_coco_vals[idx_b] - ycsb_base_vals[idx_b]) / max(1.0, ycsb_base_vals[idx_b]) * 100.0
        axes[1].text(
            b.get_x() + b.get_width() / 2,
            b.get_height() * 1.015,
            f"+{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )
    axes[1].set_ylim(0, max(ycsb_coco_vals) * 1.24)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["YCSB-A", "YCSB-B", "YCSB-C", "YCSB-D"])
    axes[1].set_ylabel("Throughput (ops/sec)")
    axes[1].set_title("(b) Raft Replication Performance on YCSB")
    axes[1].legend(loc="upper left")
    axes[1].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    plot_file = out_path / "exp4_e2e_throughput.png"
    fig.savefig(plot_file)
    plt.close(fig)
    print(f"  Saved CSV & plot: {csv_file}, {plot_file}")
    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GeoCoCo Experiment 4 (End-to-End DB Throughput)")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--txs-per-epoch", type=int, default=80)
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()
    asyncio.run(run_exp4_async(num_epochs=args.epochs, txs_per_epoch=args.txs_per_epoch, output_dir=args.output_dir))


if __name__ == "__main__":
    main()

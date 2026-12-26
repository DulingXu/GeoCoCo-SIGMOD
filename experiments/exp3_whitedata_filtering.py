"""Experiment 3: Task-Preserved White-Data Filtering & WAN Bandwidth Savings (§6.4, Fig. 14 & Table 1)."""

from __future__ import annotations

import argparse
import asyncio
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from geococo.config import EvaluationConfig, FilterConfig, GeoCoCoConfig, PlannerConfig, TransportConfig
from geococo.db.multimaster import MultiMasterClusterDB
from geococo.topology import build_geo_cluster_topology
from geococo.workloads.ycsb import generate_initial_ycsb_dataset, generate_ycsb_epochs


async def _eval_single_ratio(
    conflict_ratio: float,
    enable_filter: bool,
    num_nodes: int = 8,
    num_epochs: int = 20,
    txs_per_epoch: int = 90,
    latency_file: str | None = None,
    eval_config: EvaluationConfig = EvaluationConfig(),
) -> tuple[Dict[str, object], Dict[str, object]]:
    topo = build_geo_cluster_topology(
        None if latency_file else num_nodes, preset="aws_wan", seed=42, latency_file=latency_file
    )
    n = topo.num_nodes
    init_kv = generate_initial_ycsb_dataset(num_keys=500, value_bytes=180)
    epochs = generate_ycsb_epochs(
        workload="A",
        num_nodes=n,
        num_epochs=num_epochs,
        txs_per_epoch=txs_per_epoch,
        num_keys=500,
        explicit_conflict_ratio=conflict_ratio,
        value_bytes=200,
        seed=2026 + int(conflict_ratio * 100),
    )

    cfg = GeoCoCoConfig(
        num_nodes=n,
        planner=PlannerConfig(strategy="geococo"),
        filter=FilterConfig(enabled=enable_filter),
        transport=TransportConfig(base_port=0, emulate_wan_delay=False),
        evaluation=eval_config,
    )
    db = MultiMasterClusterDB(cfg, topo.base_latency_ms, seed=42)
    db.preload_kv(init_kv)
    await db.start()
    try:
        metrics = await db.run_workload_epochs(
            workload_name=f"YCSB_conflict_{int(conflict_ratio * 100)}",
            epoch_transactions=epochs,
        )
        final_snap = db.stores[0].snapshot_dict()
        for nid in range(1, n):
            assert db.stores[nid].snapshot_dict() == final_snap, f"Replica {nid} diverged!"
    finally:
        await db.stop()

    return (
        {
            "total_wire_bytes": metrics.total_wire_bytes,
            "inter_group_wan_bytes": metrics.inter_group_wan_bytes,
            "pruned_ops": metrics.pruned_white_ops,
            "wall_sec": metrics.wall_elapsed_sec,
            "p99_ms": metrics.p99_latency_ms,
        },
        final_snap,
    )


async def run_exp3_async(
    num_epochs: int = 20,
    txs_per_epoch: int = 90,
    output_dir: str = "results",
    latency_file: str | None = None,
    eval_config: EvaluationConfig = EvaluationConfig(),
) -> List[Dict[str, object]]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ratios = [0.0, 0.05, 0.10, 0.20, 0.30, 0.40]
    rows: List[Dict[str, object]] = []

    print("\n================ Experiment 3: White-Data Filtering & WAN Bandwidth Savings ================")
    for r in ratios:
        no_filt_res, snap_unfiltered = await _eval_single_ratio(
            r,
            enable_filter=False,
            num_epochs=num_epochs,
            txs_per_epoch=txs_per_epoch,
            latency_file=latency_file,
            eval_config=eval_config,
        )
        filt_res, snap_filtered = await _eval_single_ratio(
            r,
            enable_filter=True,
            num_epochs=num_epochs,
            txs_per_epoch=txs_per_epoch,
            latency_file=latency_file,
            eval_config=eval_config,
        )

        # Strict lossless filtering invariant: final DB state with filtering MUST equal unfiltered!
        assert snap_filtered == snap_unfiltered, f"Lossless check failed at conflict_ratio={r}!"

        wan_unfilt = int(no_filt_res["inter_group_wan_bytes"])  # type: ignore[arg-type]
        wan_filt = int(filt_res["inter_group_wan_bytes"])  # type: ignore[arg-type]
        tot_unfilt = int(no_filt_res["total_wire_bytes"])  # type: ignore[arg-type]
        tot_filt = int(filt_res["total_wire_bytes"])  # type: ignore[arg-type]

        wan_saving_pct = (1.0 - wan_filt / max(1, wan_unfilt)) * 100.0
        tot_saving_pct = (1.0 - tot_filt / max(1, tot_unfilt)) * 100.0

        row = {
            "conflict_ratio_pct": int(round(r * 100)),
            "unfiltered_total_kb": round(tot_unfilt / 1024.0, 2),
            "filtered_total_kb": round(tot_filt / 1024.0, 2),
            "total_traffic_reduction_pct": round(tot_saving_pct, 2),
            "inter_group_wan_reduction_pct": round(wan_saving_pct, 2),
            "pruned_white_ops": int(filt_res["pruned_ops"]),  # type: ignore[arg-type]
            "lossless_state_verified": True,
        }
        rows.append(row)
        print(
            f"  Conflict {row['conflict_ratio_pct']:2d}% | Unfiltered={row['unfiltered_total_kb']:7.1f} KB"
            f" -> Filtered={row['filtered_total_kb']:7.1f} KB | Total Cut={row['total_traffic_reduction_pct']:5.2f}%"
            f" | Inter-Region WAN Cut={row['inter_group_wan_reduction_pct']:5.2f}% | Pruned={row['pruned_white_ops']:4d} ops | Lossless=OK"
        )

    csv_file = out_path / "exp3_summary.csv"
    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Bar plot matching Fig. 14
    labels = ["0% (Conflict-Free)"] + [f"{r['conflict_ratio_pct']}%" for r in rows[1:]]
    wan_kb_vals = [float(r["filtered_total_kb"]) for r in rows]
    base_kb = float(rows[0]["unfiltered_total_kb"])

    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=150)
    x = range(len(rows))
    bars = ax.bar(
        x,
        wan_kb_vals,
        color=["#7f8c8d"] + ["#2980b9"] * (len(rows) - 1),
        width=0.58,
    )
    ax.axhline(base_kb, color="#c0392b", linestyle="--", linewidth=1.5, label="Unfiltered Baseline")
    for idx_b, b in enumerate(bars):
        red = float(rows[idx_b]["inter_group_wan_reduction_pct"])
        if idx_b > 0:
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                b.get_height() + base_kb * 0.015,
                f"-{red:.1f}% WAN",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Total Cluster Synchronization Traffic (KB)")
    ax.set_xlabel("Configured Conflict Ratio")
    ax.set_title("Bandwidth Reduction under Task-Preserved White-Data Filtering")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    plot_file = out_path / "exp3_whitedata_bandwidth.png"
    fig.savefig(plot_file)
    plt.close(fig)
    print(f"  Saved CSV & plot: {csv_file}, {plot_file}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GeoCoCo Experiment 3 (White-Data Filtering)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--txs-per-epoch", type=int, default=90)
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()
    asyncio.run(run_exp3_async(num_epochs=args.epochs, txs_per_epoch=args.txs_per_epoch, output_dir=args.output_dir))


if __name__ == "__main__":
    main()

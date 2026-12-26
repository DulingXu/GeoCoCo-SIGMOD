"""Experiment 1: Single-Round Makespan CDF & Communication Rounds Heatmap (§6.2, Fig. 9 & Fig. 10)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from geococo.config import EvaluationConfig, MonitorConfig, PlannerConfig
from geococo.monitor import DelayMonitor
from geococo.planner import (
    BaselineGroupingPlanner,
    GroupingOrchestrator,
    compute_theoretical_lower_bound_makespan,
)
from geococo.topology import PchipWanTraceGenerator, build_geo_cluster_topology


def run_exp1(
    makespan_rounds: int = 200,
    heatmap_rounds: int = 400,
    output_dir: str = "results",
    latency_file: str | None = None,
    eval_config: EvaluationConfig = EvaluationConfig(),
) -> Dict[str, object]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # --- Part A: Single-Round Makespan CDF on empirical WAN traces (Fig. 9) ---
    topo_10 = build_geo_cluster_topology(
        None if latency_file else 10, preset="aws_wan", seed=42, latency_file=latency_file
    )
    traces_10 = PchipWanTraceGenerator(topo_10, num_rounds=makespan_rounds, anchor_stride=12, seed=2026)

    flat_planner = BaselineGroupingPlanner(strategy="none")
    coco_orch = GroupingOrchestrator(PlannerConfig(strategy="geococo"))
    monitor_10 = DelayMonitor(topo_10.num_nodes, MonitorConfig(regroup_deviation_threshold=0.18, min_replan_rounds=8))

    origin_ms, geococo_ms, lowbound_ms = [], [], []
    active_plan = None
    for r in range(makespan_rounds):
        mat = traces_10.get_matrix(r)
        dec = monitor_10.record_sample(mat, round_idx=r)
        if active_plan is None or dec.should_replan:
            active_plan = coco_orch.compute_plan(dec.smoothed_matrix, wan_bandwidth_mbps=eval_config.wan_bandwidth_mbps)

        flat_plan = flat_planner.plan(mat)
        origin_ms.append(
            flat_plan.evaluate_round_makespan(
                mat,
                payload_kb=96.0,
                wan_bandwidth_mbps=eval_config.wan_bandwidth_mbps,
                intra_to_wan_serialization_ratio=eval_config.intra_to_wan_serialization_ratio,
            )
        )
        geococo_ms.append(
            active_plan.evaluate_round_makespan(
                mat,
                payload_kb=96.0,
                wan_bandwidth_mbps=eval_config.wan_bandwidth_mbps,
                filter_reduction_ratio=0.25,
                intra_to_wan_serialization_ratio=eval_config.intra_to_wan_serialization_ratio,
            )
        )
        lowbound_ms.append(compute_theoretical_lower_bound_makespan(mat))

    origin_arr = np.array(origin_ms)
    geococo_arr = np.array(geococo_ms)
    lowbound_arr = np.array(lowbound_ms)

    # Plot Fig. 9 style CDF
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    for arr, label, style in [
        (lowbound_arr, "Lower Bound (Theoretical Optimum)", "--"),
        (geococo_arr, "Grouping (GeoCoCo)", "-"),
        (origin_arr, "Origin (Default Flat All-to-All)", "-."),
    ]:
        xs = np.sort(arr)
        ys = np.arange(1, len(xs) + 1) / len(xs)
        ax.plot(xs, ys, linestyle=style, linewidth=2.2, label=label)
    ax.set_xlabel("Single-Round Makespan (ms)")
    ax.set_ylabel("CDF")
    ax.set_title("CDF Distribution of Single-Round All-to-All Makespan")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    cdf_file = out_path / "exp1_makespan_cdf.png"
    fig.savefig(cdf_file)
    plt.close(fig)

    # --- Part B: 7-Node 400-Round Communication Frequency Heatmap (Fig. 10) ---
    topo_7 = build_geo_cluster_topology(7, preset="aws_wan", seed=77, latency_file=latency_file)
    traces_7 = PchipWanTraceGenerator(topo_7, num_rounds=heatmap_rounds, anchor_stride=20, seed=707)
    freq_origin = np.zeros((7, 7), dtype=np.float64)
    freq_geococo = np.zeros((7, 7), dtype=np.float64)

    flat_7 = BaselineGroupingPlanner(strategy="none")
    coco_7 = GroupingOrchestrator(PlannerConfig(strategy="geococo"))
    mon_7 = DelayMonitor(7, MonitorConfig(regroup_deviation_threshold=0.18, min_replan_rounds=10))
    cur_plan_7 = None
    max_node_rounds_coco = 0
    baseline_node_rounds = 2 * (7 - 1)

    for r in range(heatmap_rounds):
        m7 = traces_7.get_matrix(r)
        d7 = mon_7.record_sample(m7, round_idx=r)
        if cur_plan_7 is None or d7.should_replan:
            cur_plan_7 = coco_7.compute_plan(d7.smoothed_matrix)
        p_flat = flat_7.plan(m7)
        p_flat.record_pair_communications(freq_origin)
        cur_plan_7.record_pair_communications(freq_geococo)
        max_node_rounds_coco = max(max_node_rounds_coco, int(np.max(cur_plan_7.communication_rounds_per_node())))
        assert int(np.max(cur_plan_7.communication_rounds_per_node())) <= baseline_node_rounds

    norm_origin = (freq_origin / heatmap_rounds) * 100.0
    norm_geococo = (freq_geococo / max(1.0, float(np.max(freq_origin)))) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0), dpi=150)
    im0 = axes[0].imshow(norm_origin, cmap="YlGnBu", vmin=0, vmax=100)
    axes[0].set_title("(a) Baseline (Without Grouping)")
    axes[0].set_xlabel("Node ID")
    axes[0].set_ylabel("Node ID")
    im1 = axes[1].imshow(norm_geococo, cmap="YlGnBu", vmin=0, vmax=100)
    axes[1].set_title("(b) With GeoCoCo Hierarchical Grouping")
    axes[1].set_xlabel("Node ID")
    axes[1].set_ylabel("Node ID")
    fig.colorbar(im1, ax=axes.ravel().tolist(), shrink=0.82, label="Normalized Usage (%)")
    heatmap_file = out_path / "exp1_comm_heatmap.png"
    fig.savefig(heatmap_file, bbox_inches="tight")
    plt.close(fig)

    p50_red = float(np.percentile(origin_arr, 50) - np.percentile(geococo_arr, 50))
    p90_red = float(np.percentile(origin_arr, 90) - np.percentile(geococo_arr, 90))
    mean_impr_pct = float((np.mean(origin_arr) - np.mean(geococo_arr)) / np.mean(origin_arr) * 100.0)
    active_pair_reduction_pct = float(
        (1.0 - np.sum(freq_geococo) / max(1.0, np.sum(freq_origin))) * 100.0
    )

    summary = {
        "makespan_rounds": makespan_rounds,
        "origin_mean_ms": round(float(np.mean(origin_arr)), 2),
        "geococo_mean_ms": round(float(np.mean(geococo_arr)), 2),
        "lower_bound_mean_ms": round(float(np.mean(lowbound_arr)), 2),
        "origin_p90_ms": round(float(np.percentile(origin_arr, 90)), 2),
        "geococo_p90_ms": round(float(np.percentile(geococo_arr, 90)), 2),
        "p50_reduction_ms": round(p50_red, 2),
        "p90_reduction_ms": round(p90_red, 2),
        "mean_makespan_improvement_pct": round(mean_impr_pct, 2),
        "heatmap_7node_total_msg_reduction_pct": round(active_pair_reduction_pct, 2),
        "max_node_rounds_geococo": max_node_rounds_coco,
        "baseline_node_rounds": baseline_node_rounds,
        "plots": [str(cdf_file), str(heatmap_file)],
    }

    with open(out_path / "exp1_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n================ Experiment 1: Single-Round Makespan & Comm Rounds ================")
    print(f"  Origin Mean / P90 Makespan  : {summary['origin_mean_ms']:7.2f} ms / {summary['origin_p90_ms']:7.2f} ms")
    print(f"  GeoCoCo Mean / P90 Makespan : {summary['geococo_mean_ms']:7.2f} ms / {summary['geococo_p90_ms']:7.2f} ms")
    print(f"  Theoretical Lower Bound     : {summary['lower_bound_mean_ms']:7.2f} ms")
    print(f"  P90 Makespan Reduction      : {summary['p90_reduction_ms']:7.2f} ms ({summary['mean_makespan_improvement_pct']:.2f}% mean gain)")
    print(f"  7-Node Total Link Msgs Cut  : {summary['heatmap_7node_total_msg_reduction_pct']:6.2f}% (max rounds/node {max_node_rounds_coco} <= baseline {baseline_node_rounds})")
    print(f"  Saved plots                 : {cdf_file}, {heatmap_file}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GeoCoCo Experiment 1 (Makespan CDF & Heatmap)")
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--heatmap-rounds", type=int, default=400)
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()
    run_exp1(makespan_rounds=args.rounds, heatmap_rounds=args.heatmap_rounds, output_dir=args.output_dir)


if __name__ == "__main__":
    main()

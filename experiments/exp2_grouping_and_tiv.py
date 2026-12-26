"""Experiment 2: Grouping Strategy Comparison, TIV Ablation, Optimal k*, & Scalability (§6.4, §6.6)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from geococo.config import EvaluationConfig, PlannerConfig
from geococo.planner import GroupingOrchestrator, theoretical_optimal_k
from geococo.topology import PchipWanTraceGenerator, VivaldiNCS, build_geo_cluster_topology

STRATEGIES = [
    ("none", "No Grouping"),
    ("random", "Random"),
    ("kmeans_2", "KMeans-2"),
    ("kmeans_3", "KMeans-3"),
    ("agglomerative", "Agglomerative"),
    ("geococo_notiv", "GeoCoCo - TIV"),
    ("geococo", "GeoCoCo (Full)"),
]


def run_exp2(
    num_samples: int = 12,
    output_dir: str = "results",
    latency_file: str | None = None,
    eval_config: EvaluationConfig = EvaluationConfig(),
) -> Dict[str, object]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # --- Part A: 12-Node & 15-Node Grouping Cost vs Makespan + TIV Ablation (Fig. 12) ---
    comparison_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=150)

    for ax_idx, n_nodes in enumerate((12, 15)):
        topo = build_geo_cluster_topology(
            n_nodes, preset="aws_wan", seed=40 + n_nodes, latency_file=latency_file
        )
        traces = PchipWanTraceGenerator(topo, num_rounds=num_samples * 5, anchor_stride=5, seed=100 + n_nodes)
        node_key = f"{n_nodes}_node"
        comparison_results[node_key] = {}

        ax = axes[ax_idx]
        for strat_id, label in STRATEGIES:
            orch = GroupingOrchestrator(PlannerConfig(strategy=strat_id), seed=42)  # type: ignore[arg-type]
            makespans, costs = [], []
            for s in range(num_samples):
                mat = traces.get_matrix(s * 4)
                plan = orch.compute_plan(mat, payload_kb=64.0, wan_bandwidth_mbps=eval_config.wan_bandwidth_mbps)
                makespans.append(
                    plan.evaluate_round_makespan(
                        mat,
                        payload_kb=64.0,
                        wan_bandwidth_mbps=eval_config.wan_bandwidth_mbps,
                        intra_to_wan_serialization_ratio=eval_config.intra_to_wan_serialization_ratio,
                    )
                )
                costs.append(plan.planning_time_ms)

            mean_ms = float(np.mean(makespans))
            mean_cost = float(np.mean(costs))
            comparison_results[node_key][strat_id] = {
                "label": label,  # type: ignore[dict-item]
                "makespan_ms": round(mean_ms, 2),
                "planning_cost_ms": round(mean_cost, 2),
            }
            ax.scatter(mean_cost, mean_ms, s=85, label=label)
            ax.annotate(label, (mean_cost, mean_ms), textcoords="offset points", xytext=(5, 4), fontsize=8)

        max_c = max(v["planning_cost_ms"] for v in comparison_results[node_key].values())
        ax.set_xlim(-max_c * 0.06, max_c * 1.32)
        ax.set_title(f"({chr(97 + ax_idx)}) {n_nodes}-Node Grouping Cost vs. Makespan")
        ax.set_xlabel("Grouping Planning Cost (ms)")
        ax.set_ylabel("Single-Round Makespan (ms)")
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    tradeoff_plot = out_path / "exp2_grouping_tradeoff.png"
    fig.savefig(tradeoff_plot)
    plt.close(fig)

    # --- Part B: Optimal Group Count k* Verification on 10 & 15 Nodes (Fig. 19) ---
    k_sweep_results: Dict[str, List[Dict[str, float]]] = {}
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9), dpi=150)

    for idx_c, n_nodes in enumerate((10, 15)):
        topo = build_geo_cluster_topology(n_nodes, preset="aws_wan", seed=88 + n_nodes, latency_file=latency_file)
        mat = topo.base_latency_ms
        flat_ms = GroupingOrchestrator(PlannerConfig(strategy="none")).compute_plan(mat).evaluate_round_makespan(
            mat, payload_kb=80.0, wan_bandwidth_mbps=35.0
        )
        k_star = theoretical_optimal_k(n_nodes)
        ks = list(range(2, min(n_nodes, 12)))
        benefits = []
        rows = []
        for k in ks:
            orch_k = GroupingOrchestrator(PlannerConfig(strategy="geococo", fixed_k=k))
            pk = orch_k.compute_plan(mat, payload_kb=80.0, wan_bandwidth_mbps=35.0)
            ms_k = pk.evaluate_round_makespan(mat, payload_kb=80.0, wan_bandwidth_mbps=35.0)
            benefit_pct = (flat_ms - ms_k) / flat_ms * 100.0
            benefits.append(benefit_pct)
            rows.append({"k": k, "makespan_ms": round(ms_k, 2), "benefit_pct": round(benefit_pct, 2)})

        k_sweep_results[f"{n_nodes}_node_k_star_{k_star}"] = rows
        axes[idx_c].plot(ks, benefits, marker="o", linewidth=2.0, label="Measured Benefit (%)")
        axes[idx_c].axvline(k_star, color="crimson", linestyle="--", label=f"Theoretical k* = {k_star}")
        axes[idx_c].set_title(f"{n_nodes}-Node Optimal Group Count (k*={k_star})")
        axes[idx_c].set_xlabel("Number of Groups (k)")
        axes[idx_c].set_ylabel("Makespan Reduction over Baseline (%)")
        axes[idx_c].grid(True, alpha=0.3)
        axes[idx_c].legend()

    fig.tight_layout()
    k_plot = out_path / "exp2_optimal_k.png"
    fig.savefig(k_plot)
    plt.close(fig)

    # --- Part C: Scalability 5 -> 50 Nodes (Fig. 13) + Vivaldi NCS 256-Node Overhead (§6.4) ---
    scalability_rows = []
    for n_scale in (5, 10, 15, 25, 35, 50):
        topo_s = build_geo_cluster_topology(n_scale, seed=300 + n_scale, tiv_detour_ratio=0.40)
        ms_flat = GroupingOrchestrator(PlannerConfig(strategy="none")).compute_plan(
            topo_s.base_latency_ms
        ).evaluate_round_makespan(topo_s.base_latency_ms)
        p_coco = GroupingOrchestrator(PlannerConfig(strategy="geococo")).compute_plan(topo_s.base_latency_ms)
        ms_coco = p_coco.evaluate_round_makespan(topo_s.base_latency_ms)
        cum_benefit_1000_rounds_s = max(0.0, (ms_flat - ms_coco) * 1000.0 / 1000.0)
        scalability_rows.append(
            {
                "nodes": n_scale,
                "solver_strategy": p_coco.strategy_name,
                "plan_cost_ms": round(p_coco.planning_time_ms, 2),
                "per_round_gain_ms": round(ms_flat - ms_coco, 2),
                "cumulative_1000_round_benefit_sec": round(cum_benefit_1000_rounds_s, 2),
            }
        )

    topo_256 = build_geo_cluster_topology(256, seed=999, tiv_detour_ratio=0.30)
    ncs = VivaldiNCS(num_nodes=256, dims=4, neighbors_per_node=8, calibration_ratio=0.01)
    ncs_stats = ncs.fit_from_oracle(topo_256.base_latency_ms, rounds=10)

    print("\n================ Experiment 2: Grouping Strategies, TIV & Scalability ================")
    for n_nodes in (12, 15):
        nk = f"{n_nodes}_node"
        base_ms = comparison_results[nk]["none"]["makespan_ms"]
        notiv_ms = comparison_results[nk]["geococo_notiv"]["makespan_ms"]
        full_ms = comparison_results[nk]["geococo"]["makespan_ms"]
        overall_gain = (base_ms - full_ms) / base_ms * 100.0
        tiv_gain = (notiv_ms - full_ms) / notiv_ms * 100.0
        print(f"  [{n_nodes}-Node] NoGrouping={base_ms:.1f}ms | Agglom={comparison_results[nk]['agglomerative']['makespan_ms']:.1f}ms"
              f" | GeoCoCo-NoTIV={notiv_ms:.1f}ms | GeoCoCo={full_ms:.1f}ms"
              f" (Total +{overall_gain:.2f}%, TIV additive +{tiv_gain:.2f}%)")

    print(f"  [Vivaldi 256-Node] Probe overhead cut by {ncs_stats.overhead_reduction_ratio * 100:.1f}%"
          f" | Median relative RTT error = {ncs_stats.median_relative_error * 100:.1f}%")
    print(f"  Saved plots: {tradeoff_plot}, {k_plot}")

    summary = {
        "grouping_comparison": comparison_results,
        "optimal_k_sweep": k_sweep_results,
        "scalability_5_to_50": scalability_rows,
        "vivaldi_256_node": {
            "overhead_reduction_pct": round(ncs_stats.overhead_reduction_ratio * 100.0, 2),
            "median_rel_error_pct": round(ncs_stats.median_relative_error * 100.0, 2),
        },
        "plots": [str(tradeoff_plot), str(k_plot)],
    }
    with open(out_path / "exp2_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GeoCoCo Experiment 2 (Grouping, TIV, k*, Scalability)")
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--output-dir", type=str, default="results")
    args = parser.parse_args()
    run_exp2(num_samples=args.samples, output_dir=args.output_dir)


if __name__ == "__main__":
    main()

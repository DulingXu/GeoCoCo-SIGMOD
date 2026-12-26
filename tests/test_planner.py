"""Unit tests for Planner, TIV path analyzer, optimal k* formula, K-Center, Monitor damping, and Vivaldi NCS."""

from __future__ import annotations

import numpy as np

from geococo.config import MonitorConfig, PlannerConfig
from geococo.monitor import DelayMonitor
from geococo.planner import (
    GroupingOrchestrator,
    analyze_tiv_paths,
    compute_theoretical_lower_bound_makespan,
    hierarchical_comm_cost,
    theoretical_optimal_k,
)
from geococo.topology import (
    AWS_10_LATENCY_MS,
    PchipWanTraceGenerator,
    VivaldiNCS,
    build_geo_cluster_topology,
)


def test_optimal_k_matches_paper_analysis() -> None:
    # Paper §4.2 Eq. 5 & §6.6 Fig. 19: k* = round((N^2 / 2)^(1/3)) -> 4 for N=10, 5 for N=15
    assert theoretical_optimal_k(10) == 4
    assert theoretical_optimal_k(15) == 5
    # Cost model C_total(10, k) achieves minimum near k=4
    costs_10 = {k: hierarchical_comm_cost(10, k) for k in range(2, 10)}
    best_k = min(costs_10, key=lambda k: costs_10[k])
    assert best_k in (3, 4)


def test_milp_grouping_constraints_and_lower_bound() -> None:
    topo = build_geo_cluster_topology(12, preset="aws_wan", seed=42, tiv_detour_ratio=0.45)
    mat = topo.base_latency_ms
    orch = GroupingOrchestrator(PlannerConfig(strategy="geococo", fixed_k=4))
    plan = orch.compute_plan(mat)

    assert plan.num_nodes == 12
    assert plan.num_groups == 4
    # Algorithm 1 Line 10: every node joins exactly 1 group
    assert np.all(np.sum(plan.x_matrix, axis=1) == 1)
    # Algorithm 1 Line 13: every group has exactly 1 aggregator
    assert np.all(np.sum(plan.y_matrix, axis=0) == 1)
    # Algorithm 1 Line 15: y_{i,j} <= x_{i,j}
    assert np.all(plan.y_matrix <= plan.x_matrix)
    # Equation (6)-(7): per-node communication rounds <= 2 * (N - 1)
    assert int(np.max(plan.communication_rounds_per_node())) <= 2 * (12 - 1)

    # Theoretical APSP lower bound <= GeoCoCo <= Flat Baseline
    lb = compute_theoretical_lower_bound_makespan(mat)
    flat_plan = GroupingOrchestrator(PlannerConfig(strategy="none")).compute_plan(mat)
    assert lb <= plan.predicted_makespan_ms + 1e-6
    assert plan.predicted_makespan_ms < flat_plan.predicted_makespan_ms


def test_tiv_path_analysis_detects_shortcut() -> None:
    # Direct 0 -> 2 is 100ms, while 0 -> 1 -> 2 is 35 + 40 = 75ms (Observation #3, p.6)
    mat = np.array(
        [
            [0.0, 35.0, 100.0],
            [35.0, 0.0, 40.0],
            [100.0, 40.0, 0.0],
        ]
    )
    tiv = analyze_tiv_paths(mat, enable_tiv=True, min_gain_ms=2.0)
    assert tiv.relay_matrix[0, 2] == 1
    assert np.isclose(tiv.effective_latency_ms[0, 2], 75.0)
    assert tiv.tiv_pair_count >= 2


def test_kcenter_scalable_planner_and_unhealthy_exclusion() -> None:
    topo = build_geo_cluster_topology(45, seed=7)
    orch = GroupingOrchestrator(PlannerConfig(strategy="geococo", kcenter_threshold_nodes=32))
    plan = orch.compute_plan(topo.base_latency_ms, unhealthy_nodes={0, 1})
    assert plan.strategy_name == "kcenter"
    assert 0 not in plan.group_aggregators
    assert 1 not in plan.group_aggregators
    assert plan.planning_time_ms < 100.0


def test_delay_monitor_regroup_damping() -> None:
    mon = DelayMonitor(
        num_nodes=10,
        config=MonitorConfig(
            sliding_window_size=3,
            regroup_deviation_threshold=0.20,
            sustained_breach_count=2,
            min_replan_rounds=4,
        ),
    )
    d0 = mon.record_sample(AWS_10_LATENCY_MS, round_idx=0)
    assert d0.should_replan is True

    # Small 5% jitter should be suppressed by damping
    noisy = AWS_10_LATENCY_MS * 1.05
    np.fill_diagonal(noisy, 0.0)
    for r in range(1, 6):
        assert mon.record_sample(noisy, round_idx=r).should_replan is False

    # Sustained >35% latency shift triggers replanning after sustained window
    shifted = AWS_10_LATENCY_MS * 1.45
    np.fill_diagonal(shifted, 0.0)
    triggered = False
    for r in range(6, 12):
        if mon.record_sample(shifted, round_idx=r).should_replan:
            triggered = True
            break
    assert triggered is True


def test_vivaldi_ncs_and_pchip_traces() -> None:
    topo = build_geo_cluster_topology(80, seed=123)
    ncs = VivaldiNCS(num_nodes=80, dims=4, neighbors_per_node=8, calibration_ratio=0.02)
    stats = ncs.fit_from_oracle(topo.base_latency_ms, rounds=12)
    assert stats.overhead_reduction_ratio > 0.80
    assert stats.median_relative_error < 0.30

    traces = PchipWanTraceGenerator(topo, num_rounds=25, anchor_stride=5)
    m = traces.get_matrix(13)
    assert m.shape == (80, 80)
    assert np.all(np.diag(m) == 0.0)
    assert np.all(m[~np.eye(80, dtype=bool)] > 0.0)


def test_custom_latency_file_loader_formats(tmp_path) -> None:
    from geococo.topology import load_latency_file

    # 1) Labeled square CSV
    sq_csv = tmp_path / "custom_sq.csv"
    sq_csv.write_text("region,A,B,C\nA,0,12.5,80.0\nB,12.5,0,20.0\nC,80.0,20.0,0\n", encoding="utf-8")
    names, mat = load_latency_file(sq_csv)
    assert names == ("A", "B", "C")
    assert np.isclose(mat[0, 2], 80.0)

    topo = build_geo_cluster_topology(latency_file=sq_csv)
    assert topo.num_nodes == 3
    assert topo.node_names == ("A", "B", "C")

    # 2) Edge-list CSV (`src,dst,latency_ms`)
    edge_csv = tmp_path / "edges.csv"
    edge_csv.write_text("src,dst,latency_ms\nR1,R2,33.2\nR2,R1,34.0\n", encoding="utf-8")
    e_names, e_mat = load_latency_file(edge_csv)
    assert e_names == ("R1", "R2")
    assert np.isclose(e_mat[0, 1], 33.2)
    assert np.isclose(e_mat[1, 0], 34.0)


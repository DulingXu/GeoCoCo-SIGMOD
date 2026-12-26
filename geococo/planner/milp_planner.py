"""Algorithm 1: Latency-Aware Grouping via MILP Optimization (§4.2, §5).

Supports dual solver backends:
1) Gurobi (`gurobipy`) when installed with a valid license (matching §5 of the paper)
2) SciPy HiGHS (`scipy.optimize.milp`) out-of-the-box open-source MILP solver (default fallback)
"""

from __future__ import annotations

import time
from typing import Optional, Set, Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from geococo.config import PlannerConfig
from geococo.planner.group_count import candidate_group_counts
from geococo.planner.models import (
    GroupPlan,
    analyze_tiv_paths,
    build_group_plan_from_assignment,
)


def _has_usable_gurobi() -> bool:
    try:
        import gurobipy as gp  # type: ignore

        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        m = gp.Model("probe", env=env)
        v = m.addVar(vtype=gp.GRB.BINARY)
        m.setObjective(v, gp.GRB.MINIMIZE)
        m.optimize()
        m.dispose()
        env.dispose()
        return True
    except Exception:
        return False


_GUROBI_AVAILABLE: Optional[bool] = None


def is_gurobi_available() -> bool:
    global _GUROBI_AVAILABLE
    if _GUROBI_AVAILABLE is None:
        _GUROBI_AVAILABLE = _has_usable_gurobi()
    return _GUROBI_AVAILABLE


class MilpGroupingPlanner:
    """Implements Algorithm 1 (Latency-Aware Grouping via MILP Optimization) with TIV support.

    Uses a symmetry-free aggregator-indexed MILP formulation mathematically equivalent to
    Algorithm 1 (Eq. 1-3):
      - Binary y_u in {0, 1}: node u is chosen as a group aggregator, sum_u y_u = k
      - Binary x_{i,u} in {0, 1}: node i joins aggregator u's group, sum_u x_{i,u} = 1, x_{i,u} <= y_u
      - Continuous l_in >= 0: max_i sum_u D[i, u] x_{i, u}  (Stage 1 intra-group gather)
      - Continuous L_inter >= 0: max_{u < v} max(D[u,v], D[v,u]) * (y_u + y_v - 1)  (Stage 2 inter-group)
      - Continuous l_out >= 0: max_i sum_u D[u, i] x_{i, u}  (Stage 3 intra-group broadcast)
      - Objective: minimize T = l_in + L_inter + l_out (+ tiny tie-breaker for secondary group tightness)
    """

    def __init__(self, config: PlannerConfig = PlannerConfig()) -> None:
        self.config = config
        self._plan_seq = 0

    def plan(
        self,
        raw_latency_ms: np.ndarray,
        unhealthy_nodes: Optional[Set[int]] = None,
        payload_kb: float = 64.0,
        wan_bandwidth_mbps: float = 40.0,
    ) -> GroupPlan:
        t0 = time.perf_counter()
        n = raw_latency_ms.shape[0]
        self._plan_seq += 1

        use_tiv = self.config.enable_tiv and self.config.strategy != "geococo_notiv"
        tiv_info = analyze_tiv_paths(
            raw_latency_ms,
            enable_tiv=use_tiv,
            min_gain_ms=self.config.tiv_min_gain_ms,
            excluded_relays=unhealthy_nodes,
        )
        eff_lat = tiv_info.effective_latency_ms

        if self.config.fixed_k is not None:
            k_candidates = [max(1, min(n - 1, self.config.fixed_k))]
        else:
            k_candidates = candidate_group_counts(n, tolerance=self.config.k_search_tolerance)

        use_gurobi = self.config.solver_backend == "gurobi" or (
            self.config.solver_backend == "auto" and is_gurobi_available()
        )

        best_assignment: Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]] = None
        best_score = float("inf")

        for k in k_candidates:
            if k <= 1:
                # Single star group around minimum-eccentricity medoid
                ecc = np.max(eff_lat + eff_lat.T, axis=1)
                agg = int(np.argmin(ecc))
                node_to_group = tuple(0 for _ in range(n))
                group_aggs = (agg,)
            elif use_gurobi:
                node_to_group, group_aggs = self._solve_gurobi(eff_lat, k, unhealthy_nodes)
            else:
                node_to_group, group_aggs = self._solve_highs(eff_lat, k, unhealthy_nodes)

            candidate_plan = build_group_plan_from_assignment(
                plan_id=self._plan_seq,
                node_to_group=node_to_group,
                group_aggregators=group_aggs,
                relay_matrix=tiv_info.relay_matrix,
                raw_latency_ms=raw_latency_ms,
                planning_time_ms=0.0,
                strategy_name="geococo" if use_tiv else "geococo_notiv",
            )
            score = candidate_plan.evaluate_round_makespan(
                raw_latency_ms,
                payload_kb=payload_kb,
                wan_bandwidth_mbps=wan_bandwidth_mbps,
            )
            if score < best_score:
                best_score = score
                best_assignment = (node_to_group, group_aggs)

        assert best_assignment is not None
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return build_group_plan_from_assignment(
            plan_id=self._plan_seq,
            node_to_group=best_assignment[0],
            group_aggregators=best_assignment[1],
            relay_matrix=tiv_info.relay_matrix,
            raw_latency_ms=raw_latency_ms,
            planning_time_ms=elapsed_ms,
            strategy_name="geococo" if use_tiv else "geococo_notiv",
        )

    def _solve_highs(
        self,
        d_mat: np.ndarray,
        k: int,
        unhealthy_nodes: Optional[Set[int]] = None,
    ) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        """Solve the exact MILP via SciPy's embedded HiGHS solver."""
        n = d_mat.shape[0]
        unhealthy = unhealthy_nodes or set()

        # Variable layout:
        # [0 .. n-1]           : y_u in {0, 1}
        # [n .. n + n^2 - 1]   : x_{i, u} in {0, 1}  (index = n + i * n + u)
        # [n + n^2]            : l_in >= 0
        # [n + n^2 + 1]        : L_inter >= 0
        # [n + n^2 + 2]        : l_out >= 0
        idx_l_in = n + n * n
        idx_l_inter = idx_l_in + 1
        idx_l_out = idx_l_in + 2
        num_vars = idx_l_out + 1

        c = np.zeros(num_vars, dtype=np.float64)
        c[idx_l_in] = 1.0
        c[idx_l_inter] = 1.0
        c[idx_l_out] = 1.0

        # Small secondary tie-breaker so non-bottleneck groups also pick nearest aggregators
        tie_scale = 1e-4 / max(1, n)
        for i in range(n):
            for u in range(n):
                c[n + i * n + u] = tie_scale * float(d_mat[i, u] + d_mat[u, i])

        integrality = np.zeros(num_vars, dtype=np.int8)
        # Only aggregator indicators y_u need binary branching; once y is integer,
        # assignment simplex constraints guarantee extreme-point integral x_{i,u} in {0, 1}.
        integrality[:n] = 1

        lb = np.zeros(num_vars, dtype=np.float64)
        ub = np.full(num_vars, np.inf, dtype=np.float64)
        ub[:idx_l_in] = 1.0

        # Forbid unhealthy nodes from becoming aggregators unless unavoidable
        healthy_cnt = n - len(unhealthy)
        if healthy_cnt >= k:
            for bad in unhealthy:
                if 0 <= bad < n:
                    ub[bad] = 0.0

        num_pair_constrs = n * (n - 1) // 2
        # Tight lower-bound cuts: if node u is one of k aggregators, at least (k-1) other
        # aggregators must be chosen, so L_inter >= (k-1)-th smallest distance from u!
        sym_max = np.maximum(d_mat, d_mat.T)
        kth_lb = np.zeros(n, dtype=np.float64)
        if k >= 2:
            for u in range(n):
                others = np.sort(np.delete(sym_max[u], u))
                kth_lb[u] = float(others[min(len(others) - 1, k - 2)])

        # Also global quantile cut on L_inter: among any k chosen nodes, max pairwise distance
        # is at least the minimum over u of kth_lb[u].
        global_inter_lb = float(np.min(kth_lb)) if k >= 2 else 0.0
        lb[idx_l_inter] = global_inter_lb

        # Rows:
        # 1: sum_u y_u == k
        # n: for each i, sum_u x_{i,u} == 1
        # n: for each u, x_{u,u} - y_u == 0
        # n*(n-1): for each i != u, x_{i,u} - y_u <= 0
        # n: for each i, sum_u D[i,u] x_{i,u} - l_in <= 0
        # n: for each i, sum_u D[u,i] x_{i,u} - l_out <= 0
        # n: for each u, kth_lb[u] * y_u - L_inter <= 0  (tight valid inequality!)
        # n*(n-1)/2: for u < v, sym_max[u,v]*(y_u + y_v) - L_inter <= sym_max[u,v]
        total_rows = 1 + n + n + n * (n - 1) + n + n + n + num_pair_constrs
        a_mat = lil_matrix((total_rows, num_vars), dtype=np.float64)
        b_lo = np.full(total_rows, -np.inf, dtype=np.float64)
        b_hi = np.full(total_rows, np.inf, dtype=np.float64)

        row = 0
        # 1) sum_u y_u == k
        for u in range(n):
            a_mat[row, u] = 1.0
        b_lo[row] = float(k)
        b_hi[row] = float(k)
        row += 1

        # 2) sum_u x_{i,u} == 1
        for i in range(n):
            for u in range(n):
                a_mat[row, n + i * n + u] = 1.0
            b_lo[row] = 1.0
            b_hi[row] = 1.0
            row += 1

        # 3) x_{u,u} - y_u == 0
        for u in range(n):
            a_mat[row, n + u * n + u] = 1.0
            a_mat[row, u] = -1.0
            b_lo[row] = 0.0
            b_hi[row] = 0.0
            row += 1

        # 4) x_{i,u} - y_u <= 0 for i != u
        for i in range(n):
            for u in range(n):
                if i == u:
                    continue
                a_mat[row, n + i * n + u] = 1.0
                a_mat[row, u] = -1.0
                b_hi[row] = 0.0
                row += 1

        # 5) sum_u D[i,u] x_{i,u} - l_in <= 0
        for i in range(n):
            for u in range(n):
                if d_mat[i, u] != 0.0:
                    a_mat[row, n + i * n + u] = float(d_mat[i, u])
            a_mat[row, idx_l_in] = -1.0
            b_hi[row] = 0.0
            row += 1

        # 6) sum_u D[u,i] x_{i,u} - l_out <= 0
        for i in range(n):
            for u in range(n):
                if d_mat[u, i] != 0.0:
                    a_mat[row, n + i * n + u] = float(d_mat[u, i])
            a_mat[row, idx_l_out] = -1.0
            b_hi[row] = 0.0
            row += 1

        # 6b) Tight valid inequality: kth_lb[u] * y_u - L_inter <= 0
        for u in range(n):
            if kth_lb[u] > 0.0:
                a_mat[row, u] = kth_lb[u]
            a_mat[row, idx_l_inter] = -1.0
            b_hi[row] = 0.0
            row += 1

        # 7) Inter-group constraint for u < v
        for u in range(n):
            for v in range(u + 1, n):
                d_uv = float(sym_max[u, v])
                a_mat[row, u] = d_uv
                a_mat[row, v] = d_uv
                a_mat[row, idx_l_inter] = -1.0
                b_hi[row] = d_uv
                row += 1

        res = milp(
            c=c,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(a_mat.tocsc(), b_lo, b_hi),
            options={
                "time_limit": float(self.config.milp_time_limit_sec),
                "mip_rel_gap": float(self.config.milp_mip_gap),
            },
        )

        if res.x is None:
            # Fallback to greedy assignment if solver hits numerical edge case
            from geococo.planner.kcenter_planner import KCenterPlanner

            fallback = KCenterPlanner(self.config).solve_assignment(d_mat, k)
            return fallback

        sol = res.x
        y_vals = sol[:n]
        chosen_aggs = sorted(int(u) for u in np.argsort(-y_vals)[:k])
        agg_to_gid = {agg: gid for gid, agg in enumerate(chosen_aggs)}

        node_to_group = [0] * n
        for i in range(n):
            if i in agg_to_gid:
                node_to_group[i] = agg_to_gid[i]
            else:
                best_agg = max(chosen_aggs, key=lambda u: (sol[n + i * n + u], -d_mat[i, u]))
                node_to_group[i] = agg_to_gid[best_agg]

        return tuple(node_to_group), tuple(chosen_aggs)

    def _solve_gurobi(
        self,
        d_mat: np.ndarray,
        k: int,
        unhealthy_nodes: Optional[Set[int]] = None,
    ) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        """Solve the exact MILP via Gurobi (`gurobipy`) when licensed and available."""
        import gurobipy as gp  # type: ignore

        n = d_mat.shape[0]
        unhealthy = unhealthy_nodes or set()

        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        try:
            model = gp.Model("geococo_grouping", env=env)
            model.setParam("TimeLimit", float(self.config.milp_time_limit_sec))
            model.setParam("MIPGap", float(self.config.milp_mip_gap))

            y = model.addVars(n, vtype=gp.GRB.BINARY, name="y")
            x = model.addVars(n, n, vtype=gp.GRB.BINARY, name="x")
            l_in = model.addVar(lb=0.0, vtype=gp.GRB.CONTINUOUS, name="l_in")
            l_inter = model.addVar(lb=0.0, vtype=gp.GRB.CONTINUOUS, name="l_inter")
            l_out = model.addVar(lb=0.0, vtype=gp.GRB.CONTINUOUS, name="l_out")

            if n - len(unhealthy) >= k:
                for bad in unhealthy:
                    if 0 <= bad < n:
                        y[bad].UB = 0.0

            model.addConstr(gp.quicksum(y[u] for u in range(n)) == k)
            for i in range(n):
                model.addConstr(gp.quicksum(x[i, u] for u in range(n)) == 1)
                model.addConstr(gp.quicksum(float(d_mat[i, u]) * x[i, u] for u in range(n)) <= l_in)
                model.addConstr(gp.quicksum(float(d_mat[u, i]) * x[i, u] for u in range(n)) <= l_out)
                for u in range(n):
                    if i == u:
                        model.addConstr(x[u, u] == y[u])
                    else:
                        model.addConstr(x[i, u] <= y[u])

            for u in range(n):
                for v in range(u + 1, n):
                    d_uv = float(max(d_mat[u, v], d_mat[v, u]))
                    model.addConstr(d_uv * (y[u] + y[v] - 1) <= l_inter)

            tie_scale = 1e-4 / max(1, n)
            tie_expr = gp.quicksum(
                tie_scale * float(d_mat[i, u] + d_mat[u, i]) * x[i, u]
                for i in range(n)
                for u in range(n)
            )
            model.setObjective(l_in + l_inter + l_out + tie_expr, gp.GRB.MINIMIZE)
            model.optimize()

            y_vals = np.array([y[u].X for u in range(n)])
            chosen_aggs = sorted(int(u) for u in np.argsort(-y_vals)[:k])
            agg_to_gid = {agg: gid for gid, agg in enumerate(chosen_aggs)}
            node_to_group = [0] * n
            for i in range(n):
                if i in agg_to_gid:
                    node_to_group[i] = agg_to_gid[i]
                else:
                    best_agg = max(chosen_aggs, key=lambda u: x[i, u].X)
                    node_to_group[i] = agg_to_gid[best_agg]
            model.dispose()
            return tuple(node_to_group), tuple(chosen_aggs)
        finally:
            env.dispose()

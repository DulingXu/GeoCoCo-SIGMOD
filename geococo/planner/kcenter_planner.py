"""K-Center Scalable Heuristic Planner for large geo-distributed clusters (§5, p.14)."""

from __future__ import annotations

import time
from typing import Optional, Set, Tuple

import numpy as np

from geococo.config import PlannerConfig
from geococo.planner.group_count import theoretical_optimal_k
from geococo.planner.models import (
    GroupPlan,
    analyze_tiv_paths,
    build_group_plan_from_assignment,
)


class KCenterPlanner:
    """O(N * k) greedy farthest-first K-Center grouping planner with 2-approximation guarantee (§5).

    Iteratively selects the node farthest from existing group centers (under symmetrized network
    RTT), assigns each node to its nearest center, and performs one pass of intra-group 1-medoid
    refinement to designate each group's lowest-latency hub aggregator.
    """

    def __init__(self, config: PlannerConfig = PlannerConfig()) -> None:
        self.config = config
        self._plan_seq = 0

    def solve_assignment(
        self,
        d_mat: np.ndarray,
        k: int,
        unhealthy_nodes: Optional[Set[int]] = None,
    ) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
        n = d_mat.shape[0]
        k = max(1, min(n - 1, k))
        unhealthy = unhealthy_nodes or set()
        sym = d_mat + d_mat.T

        healthy = [i for i in range(n) if i not in unhealthy]
        pool = healthy if len(healthy) >= k else list(range(n))

        # Start with the node having minimum global eccentricity (central hub)
        ecc = np.max(sym[np.ix_(pool, pool)], axis=1)
        first_center = int(pool[int(np.argmin(ecc))])
        centers = [first_center]

        min_dist = sym[:, first_center].copy()
        for bad in unhealthy:
            if len(healthy) >= k:
                min_dist[bad] = -1.0

        for _ in range(1, k):
            next_c = int(np.argmax(min_dist))
            centers.append(next_c)
            min_dist = np.minimum(min_dist, sym[:, next_c])
            if len(healthy) >= k:
                for bad in unhealthy:
                    min_dist[bad] = -1.0

        # Assign every node to nearest selected center
        center_arr = np.array(centers, dtype=np.int32)
        nearest_idx = np.argmin(sym[:, center_arr], axis=1)
        for g_idx, c in enumerate(centers):
            nearest_idx[c] = g_idx

        # Refine aggregator inside each group to minimize max intra-group RTT
        refined_aggs = []
        for g_idx in range(k):
            members = [i for i in range(n) if int(nearest_idx[i]) == g_idx]
            valid_mems = [m for m in members if m not in unhealthy] or members
            if len(valid_mems) == 1:
                refined_aggs.append(valid_mems[0])
            else:
                sub = sym[np.ix_(valid_mems, members)]
                best_local = valid_mems[int(np.argmin(np.max(sub, axis=1)))]
                refined_aggs.append(best_local)

        # Canonicalize ordering by aggregator ID
        order = np.argsort(refined_aggs)
        old_to_new = {int(old_g): int(new_g) for new_g, old_g in enumerate(order)}
        sorted_aggs = tuple(int(refined_aggs[old_g]) for old_g in order)
        node_to_group = tuple(old_to_new[int(nearest_idx[i])] for i in range(n))
        return node_to_group, sorted_aggs

    def plan(
        self,
        raw_latency_ms: np.ndarray,
        unhealthy_nodes: Optional[Set[int]] = None,
    ) -> GroupPlan:
        t0 = time.perf_counter()
        self._plan_seq += 1
        n = raw_latency_ms.shape[0]
        k = self.config.fixed_k if self.config.fixed_k is not None else theoretical_optimal_k(n)

        tiv_info = analyze_tiv_paths(
            raw_latency_ms,
            enable_tiv=self.config.enable_tiv,
            min_gain_ms=self.config.tiv_min_gain_ms,
            excluded_relays=unhealthy_nodes,
        )
        node_to_group, group_aggs = self.solve_assignment(
            tiv_info.effective_latency_ms, k=k, unhealthy_nodes=unhealthy_nodes
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return build_group_plan_from_assignment(
            plan_id=self._plan_seq,
            node_to_group=node_to_group,
            group_aggregators=group_aggs,
            relay_matrix=tiv_info.relay_matrix,
            raw_latency_ms=raw_latency_ms,
            planning_time_ms=elapsed_ms,
            strategy_name="kcenter",
        )

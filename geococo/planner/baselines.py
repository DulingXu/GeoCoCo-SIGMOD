"""Baseline grouping strategies from §6.1 & §6.4 and unified GroupingOrchestrator factory."""

from __future__ import annotations

import time
from typing import Optional, Set, Tuple

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import squareform

from geococo.config import PlannerConfig
from geococo.planner.group_count import theoretical_optimal_k
from geococo.planner.kcenter_planner import KCenterPlanner
from geococo.planner.milp_planner import MilpGroupingPlanner
from geococo.planner.models import GroupPlan, build_group_plan_from_assignment


def _pick_group_medoids(sym_lat: np.ndarray, labels: np.ndarray, k: int) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Map arbitrary cluster labels to non-empty canonical groups and pick 1-medoid aggregators."""
    n = sym_lat.shape[0]
    unique_labels = sorted(set(int(x) for x in labels))
    groups = [[i for i in range(n) if int(labels[i]) == lbl] for lbl in unique_labels]

    # Ensure exact k non-empty groups if kMeans produced empty cluster
    while len(groups) < k:
        largest_idx = int(np.argmax([len(g) for g in groups]))
        if len(groups[largest_idx]) <= 1:
            break
        moved = groups[largest_idx].pop()
        groups.append([moved])

    aggs = []
    for mems in groups:
        if len(mems) == 1:
            aggs.append(mems[0])
        else:
            sub = sym_lat[np.ix_(mems, mems)]
            best = mems[int(np.argmin(np.max(sub, axis=1)))]
            aggs.append(best)

    order = np.argsort(aggs)
    sorted_aggs = tuple(int(aggs[idx]) for idx in order)
    node_to_group = [0] * n
    for new_gid, old_gid in enumerate(order):
        for m in groups[int(old_gid)]:
            node_to_group[m] = new_gid
    return tuple(node_to_group), sorted_aggs


class BaselineGroupingPlanner:
    """Implements baseline grouping strategies evaluated in §6.4 (Fig. 12):

    - `none`: Flat point-to-point all-to-all synchronization without grouping or TIV
    - `random`: Random k-group partition and aggregator assignment
    - `kmeans_2` / `kmeans_3`: KMeans clustering on node latency vectors (Lloyd's algorithm)
    - `agglomerative`: Hierarchical agglomerative clustering (average linkage) on WAN RTTs
    """

    def __init__(self, strategy: str = "none", fixed_k: Optional[int] = None, seed: int = 42) -> None:
        self.strategy = strategy
        self.fixed_k = fixed_k
        self._rng = np.random.default_rng(seed)
        self._plan_seq = 0

    def plan(self, raw_latency_ms: np.ndarray) -> GroupPlan:
        t0 = time.perf_counter()
        self._plan_seq += 1
        n = raw_latency_ms.shape[0]
        no_relays = np.full((n, n), -1, dtype=np.int32)
        sym = 0.5 * (raw_latency_ms + raw_latency_ms.T)
        np.fill_diagonal(sym, 0.0)

        if self.strategy == "none":
            node_to_group = tuple(range(n))
            aggs = tuple(range(n))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return build_group_plan_from_assignment(
                plan_id=self._plan_seq,
                node_to_group=node_to_group,
                group_aggregators=aggs,
                relay_matrix=no_relays,
                raw_latency_ms=raw_latency_ms,
                planning_time_ms=elapsed_ms,
                strategy_name="none",
                is_flat_baseline=True,
            )

        if self.strategy == "kmeans_2":
            k = min(2, n - 1)
        elif self.strategy == "kmeans_3":
            k = min(3, n - 1)
        elif self.fixed_k is not None:
            k = max(2, min(n - 1, self.fixed_k))
        else:
            k = theoretical_optimal_k(n)

        if self.strategy == "random":
            perm = self._rng.permutation(n)
            labels = np.zeros(n, dtype=np.int32)
            for idx, node in enumerate(perm):
                labels[int(node)] = idx % k
            # Random aggregator per group (not latency-aware medoid)
            groups = [[i for i in range(n) if int(labels[i]) == g] for g in range(k)]
            aggs_raw = [int(self._rng.choice(g)) for g in groups]
            order = np.argsort(aggs_raw)
            aggs = tuple(int(aggs_raw[idx]) for idx in order)
            n2g = [0] * n
            for new_g, old_g in enumerate(order):
                for m in groups[int(old_g)]:
                    n2g[m] = new_g
            node_to_group = tuple(n2g)

        elif self.strategy in ("kmeans_2", "kmeans_3"):
            features = np.hstack([raw_latency_ms, raw_latency_ms.T]).astype(np.float64)
            # Run multi-start Lloyd iterations matching standard scikit-learn KMeans behavior
            best_inertia = float("inf")
            best_labels = np.arange(n) % k
            for trial in range(10):
                try:
                    centroids, lbls = kmeans2(
                        features,
                        k,
                        iter=30,
                        minit="++",
                        missing=" raise" if False else "warn",
                        seed=int(self._rng.integers(1, 1_000_000)),
                    )
                    inertia = float(np.sum((features - centroids[lbls]) ** 2))
                    if inertia < best_inertia:
                        best_inertia = inertia
                        best_labels = lbls
                except Exception:
                    continue
            node_to_group, aggs = _pick_group_medoids(sym, best_labels, k)

        elif self.strategy == "agglomerative":
            condensed = squareform(np.maximum(sym, 0.0), checks=False)
            z_mat = linkage(condensed, method="average")
            raw_lbls = fcluster(z_mat, t=k, criterion="maxclust") - 1
            node_to_group, aggs = _pick_group_medoids(sym, raw_lbls, k)

        else:
            raise ValueError(f"Unknown baseline strategy: {self.strategy}")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return build_group_plan_from_assignment(
            plan_id=self._plan_seq,
            node_to_group=node_to_group,
            group_aggregators=aggs,
            relay_matrix=no_relays,
            raw_latency_ms=raw_latency_ms,
            planning_time_ms=elapsed_ms,
            strategy_name=self.strategy,
        )


class GroupingOrchestrator:
    """Unified planner facade dispatching between MILP, K-Center, and comparison baselines."""

    def __init__(self, config: PlannerConfig = PlannerConfig(), seed: int = 42) -> None:
        self.config = config
        self._milp = MilpGroupingPlanner(config)
        self._kcenter = KCenterPlanner(config)
        self._baseline = BaselineGroupingPlanner(
            strategy=config.strategy if config.strategy not in ("geococo", "geococo_notiv", "kcenter") else "none",
            fixed_k=config.fixed_k,
            seed=seed,
        )

    def compute_plan(
        self,
        raw_latency_ms: np.ndarray,
        unhealthy_nodes: Optional[Set[int]] = None,
        payload_kb: float = 64.0,
        wan_bandwidth_mbps: float = 40.0,
    ) -> GroupPlan:
        n = raw_latency_ms.shape[0]
        strat = self.config.strategy

        if strat in ("geococo", "geococo_notiv"):
            if self.config.solver_backend == "kcenter" or (
                self.config.solver_backend == "auto" and n > self.config.kcenter_threshold_nodes
            ):
                return self._kcenter.plan(raw_latency_ms, unhealthy_nodes=unhealthy_nodes)
            return self._milp.plan(
                raw_latency_ms,
                unhealthy_nodes=unhealthy_nodes,
                payload_kb=payload_kb,
                wan_bandwidth_mbps=wan_bandwidth_mbps,
            )

        if strat == "kcenter":
            return self._kcenter.plan(raw_latency_ms, unhealthy_nodes=unhealthy_nodes)

        self._baseline.strategy = strat
        self._baseline.fixed_k = self.config.fixed_k
        return self._baseline.plan(raw_latency_ms)

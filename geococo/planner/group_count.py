"""Theoretical group number cost model and guided search space (§4.2 Eq. 4-5, §6.6)."""

from __future__ import annotations

from typing import List


def hierarchical_comm_cost(num_nodes: int, num_groups: int) -> float:
    """Refined hierarchical communication cost model C_total (§4.2 Eq. 4):

        C_total(N, k) = 2 * N * (N / k - 1) + 2 * k * (k - 1)
    """
    if num_groups <= 0:
        raise ValueError("num_groups must be positive")
    n = float(num_nodes)
    k = float(num_groups)
    return 2.0 * n * (n / k - 1.0) + 2.0 * k * (k - 1.0)


def theoretical_optimal_k(num_nodes: int) -> int:
    """Compute theoretical optimal group count k* = (N^2 / 2)^(1/3) (§4.2 Eq. 5)."""
    if num_nodes <= 3:
        return max(1, min(2, num_nodes - 1))
    raw_k = ((float(num_nodes) ** 2) / 2.0) ** (1.0 / 3.0)
    k_int = int(round(raw_k))
    return max(2, min(num_nodes - 1, k_int))


def candidate_group_counts(num_nodes: int, tolerance: int = 1) -> List[int]:
    """Return guided search window around k* (§4.2, §6.4)."""
    if num_nodes <= 2:
        return [1]
    k_star = theoretical_optimal_k(num_nodes)
    lo = max(2, k_star - max(0, tolerance))
    hi = min(num_nodes - 1, k_star + max(0, tolerance))
    # Order k_star first so solver warm-starts / prioritizes theoretical optimum
    candidates = [k_star]
    for k in range(lo, hi + 1):
        if k != k_star:
            candidates.append(k)
    return candidates

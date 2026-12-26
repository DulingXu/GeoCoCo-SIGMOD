"""Data models for immutable grouping plans, TIV overlay routing, and round makespan evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Set, Tuple

import numpy as np


@dataclass(frozen=True)
class TIVRouteAnalysis:
    """Result of Triangle Inequality Violation (TIV) 2-hop overlay path analysis (§3 Obs #3, §5)."""

    effective_latency_ms: np.ndarray
    relay_matrix: np.ndarray
    tiv_pair_count: int
    total_pairs: int


def analyze_tiv_paths(
    latency_ms: np.ndarray,
    enable_tiv: bool = True,
    min_gain_ms: float = 2.0,
    excluded_relays: Optional[Set[int]] = None,
) -> TIVRouteAnalysis:
    """Compute shortest direct-or-2-hop user-space relay paths across an N x N latency matrix.

    relay_matrix[u, v] == -1 indicates direct transmission u -> v;
    relay_matrix[u, v] == r (r >= 0) indicates 2-hop overlay forwarding u -> r -> v.
    """
    n = latency_ms.shape[0]
    eff = latency_ms.astype(np.float64, copy=True)
    np.fill_diagonal(eff, 0.0)
    relays = np.full((n, n), -1, dtype=np.int32)
    total_pairs = max(1, n * (n - 1))

    if not enable_tiv or n < 3:
        return TIVRouteAnalysis(
            effective_latency_ms=eff,
            relay_matrix=relays,
            tiv_pair_count=0,
            total_pairs=total_pairs,
        )

    excluded = excluded_relays or set()
    candidates = [r for r in range(n) if r not in excluded]
    tiv_cnt = 0

    if candidates:
        cand_arr = np.array(candidates, dtype=np.int32)
        # two_hop[u, idx, v] = L[u, r] + L[r, v]
        two_hop = latency_ms[:, cand_arr, None] + latency_ms[None, cand_arr, :]
        # Transpose to (n, n, num_cand)
        two_hop = np.transpose(two_hop, (0, 2, 1))
        best_idx = np.argmin(two_hop, axis=2)
        best_val = np.min(two_hop, axis=2)

        for u in range(n):
            for v in range(n):
                if u == v:
                    continue
                r = int(cand_arr[best_idx[u, v]])
                if r == u or r == v:
                    continue
                gain = float(latency_ms[u, v] - best_val[u, v])
                if gain >= min_gain_ms:
                    eff[u, v] = float(best_val[u, v])
                    relays[u, v] = r
                    tiv_cnt += 1

    return TIVRouteAnalysis(
        effective_latency_ms=eff,
        relay_matrix=relays,
        tiv_pair_count=tiv_cnt,
        total_pairs=total_pairs,
    )


@dataclass(frozen=True)
class GroupPlan:
    """Immutable snapshot of a synchronization grouping and routing plan (§4.2, §4.4, §5).

    Pinned at the start of each epoch to guarantee Transactional Plan Isolation (§5).
    """

    plan_id: int
    num_nodes: int
    num_groups: int
    node_to_group: Tuple[int, ...]
    group_aggregators: Tuple[int, ...]
    group_members: Tuple[Tuple[int, ...], ...]
    x_matrix: np.ndarray
    y_matrix: np.ndarray
    relay_matrix: np.ndarray
    predicted_makespan_ms: float
    planning_time_ms: float
    strategy_name: str
    is_flat_baseline: bool = False

    def aggregator_for(self, node_id: int) -> int:
        g = self.node_to_group[node_id]
        return self.group_aggregators[g]

    def is_aggregator(self, node_id: int) -> bool:
        return self.aggregator_for(node_id) == node_id

    def group_of(self, node_id: int) -> int:
        return self.node_to_group[node_id]

    def members_of_group(self, group_id: int) -> Tuple[int, ...]:
        return self.group_members[group_id]

    def get_relay(self, src: int, dst: int) -> Optional[int]:
        r = int(self.relay_matrix[src, dst])
        return r if r >= 0 else None

    def link_latency(self, src: int, dst: int, raw_latency_ms: np.ndarray) -> float:
        """Return actual one-way latency from src to dst with online relay fallback (§5, p.14).

        Per §5 ('Overlay-based Implementation'), GeoCoCo automatically falls back to the direct
        path if an overlay relay fails or no longer provides latency gain under live RTT shifts.
        """
        if src == dst:
            return 0.0
        direct = float(raw_latency_ms[src, dst])
        r = int(self.relay_matrix[src, dst])
        if r >= 0 and r != src and r != dst:
            via_relay = float(raw_latency_ms[src, r] + raw_latency_ms[r, dst])
            return min(direct, via_relay)
        return direct

    def communication_rounds_per_node(self) -> np.ndarray:
        """Compute per-node message transmission+reception count in one synchronization round (§4.4 Eq. 6-7)."""
        counts = np.zeros(self.num_nodes, dtype=np.int32)
        if self.is_flat_baseline:
            counts[:] = 2 * (self.num_nodes - 1)
            return counts

        k = self.num_groups
        for g_idx in range(k):
            agg = self.group_aggregators[g_idx]
            members = self.group_members[g_idx]
            non_agg_cnt = len(members) - 1
            for m in members:
                if m == agg:
                    counts[m] = 2 * (non_agg_cnt + (k - 1))
                else:
                    counts[m] = 2
        return counts

    def record_pair_communications(self, freq_matrix: np.ndarray) -> None:
        """Increment directed N x N point-to-point communication frequency matrix (for §6.2 Fig. 10)."""
        if self.is_flat_baseline:
            for i in range(self.num_nodes):
                for j in range(self.num_nodes):
                    if i != j:
                        freq_matrix[i, j] += 1
            return

        def _add_hop(u: int, v: int) -> None:
            if u == v:
                return
            r = int(self.relay_matrix[u, v])
            if r >= 0 and r != u and r != v:
                freq_matrix[u, r] += 1
                freq_matrix[r, v] += 1
            else:
                freq_matrix[u, v] += 1

        # Stage 1: Simple -> Aggregator
        for g_idx in range(self.num_groups):
            agg = self.group_aggregators[g_idx]
            for m in self.group_members[g_idx]:
                if m != agg:
                    _add_hop(m, agg)

        # Stage 2: Aggregator <-> Aggregator
        for g1 in range(self.num_groups):
            a1 = self.group_aggregators[g1]
            for g2 in range(self.num_groups):
                if g1 != g2:
                    a2 = self.group_aggregators[g2]
                    _add_hop(a1, a2)

        # Stage 3: Aggregator -> Simple
        for g_idx in range(self.num_groups):
            agg = self.group_aggregators[g_idx]
            for m in self.group_members[g_idx]:
                if m != agg:
                    _add_hop(agg, m)

    def evaluate_round_makespan(
        self,
        raw_latency_ms: np.ndarray,
        payload_kb: float = 64.0,
        wan_bandwidth_mbps: float = 40.0,
        filter_reduction_ratio: float = 0.0,
        intra_to_wan_serialization_ratio: float = 0.25,
    ) -> float:
        """Evaluate single-round all-to-all synchronization Makespan (ms) (§6.2 Eq. 8).

        Uses uniform link propagation delay `L[u, v]` across both flat and hierarchical plans plus
        WAN egress serialization proportional to concurrent fanout:
        - Flat baseline (`is_flat_baseline=True`): direct link `max_{i!=j} L[i, j]` + `(N-1)*t_ser`
        - Hierarchical plan: Stage 1 (S->A) + Stage 2 (A->A via TIV relay if planned) + Stage 3 (A->S)
          + group/inter-aggregator serialization scaled by `intra_to_wan_serialization_ratio`
          (`B_WAN / B_intra_group`, default `0.25`, configurable via `EvaluationConfig`).
        Guaranteed to be >= `compute_theoretical_lower_bound_makespan(raw_latency_ms)`.
        """
        msg_bits = max(0.0, payload_kb) * 8.0 * 1024.0
        per_msg_wan_ser_ms = (msg_bits / (max(1.0, wan_bandwidth_mbps) * 1e6)) * 1000.0
        intra_ratio = max(0.0, float(intra_to_wan_serialization_ratio))

        if self.is_flat_baseline:
            max_direct = 0.0
            for i in range(self.num_nodes):
                for j in range(self.num_nodes):
                    if i != j:
                        d = float(raw_latency_ms[i, j])
                        if d > max_direct:
                            max_direct = d
            fanout_ser = (self.num_nodes - 1) * per_msg_wan_ser_ms
            return max_direct + fanout_ser

        # Hierarchical 3-stage round:
        # Stage 1: Intra-group Gather (S -> A)
        gather_finish = np.zeros(self.num_groups, dtype=np.float64)
        for g_idx in range(self.num_groups):
            agg = self.group_aggregators[g_idx]
            members = self.group_members[g_idx]
            max_in = 0.0
            for m in members:
                if m != agg:
                    d = self.link_latency(m, agg, raw_latency_ms)
                    if d > max_in:
                        max_in = d
            intra_ser = max(0, len(members) - 1) * (intra_ratio * per_msg_wan_ser_ms)
            gather_finish[g_idx] = max_in + intra_ser

        # Stage 2: Inter-group All-to-All among k Aggregators (with filtered payload)
        filtered_ser_ms = per_msg_wan_ser_ms * max(0.1, 1.0 - filter_reduction_ratio)
        inter_finish = np.copy(gather_finish)
        if self.num_groups > 1:
            for g_dst in range(self.num_groups):
                a_dst = self.group_aggregators[g_dst]
                latest_arrival = gather_finish[g_dst]
                for g_src in range(self.num_groups):
                    if g_src == g_dst:
                        continue
                    a_src = self.group_aggregators[g_src]
                    arrival = (
                        gather_finish[g_src]
                        + self.link_latency(a_src, a_dst, raw_latency_ms)
                        + (self.num_groups - 1) * filtered_ser_ms
                    )
                    if arrival > latest_arrival:
                        latest_arrival = arrival
                inter_finish[g_dst] = latest_arrival

        # Stage 3: Intra-group Broadcast (A -> S)
        round_makespan = 0.0
        for g_idx in range(self.num_groups):
            agg = self.group_aggregators[g_idx]
            members = self.group_members[g_idx]
            max_out = 0.0
            for m in members:
                if m != agg:
                    d = self.link_latency(agg, m, raw_latency_ms)
                    if d > max_out:
                        max_out = d
            intra_bcast_ser = max(0, len(members) - 1) * (intra_ratio * filtered_ser_ms)
            total_g = inter_finish[g_idx] + max_out + intra_bcast_ser
            if total_g > round_makespan:
                round_makespan = total_g

        return float(round_makespan)


def compute_theoretical_lower_bound_makespan(raw_latency_ms: np.ndarray) -> float:
    """Compute theoretical lower-bound single-round makespan via Floyd-Warshall APSP (§6.2 Fig. 9).

    Represents the minimum achievable all-to-all propagation delay across arbitrary multi-hop
    paths with zero serialization overhead: max_{i != j} dist_APSP(i, j).
    """
    n = raw_latency_ms.shape[0]
    dist = raw_latency_ms.astype(np.float64, copy=True)
    np.fill_diagonal(dist, 0.0)
    for k in range(n):
        dist = np.minimum(dist, dist[:, [k]] + dist[[k], :])
    max_apsp = 0.0
    for i in range(n):
        for j in range(n):
            if i != j:
                d = float(dist[i, j])
                if d > max_apsp:
                    max_apsp = d
    return max_apsp


def build_group_plan_from_assignment(
    plan_id: int,
    node_to_group: Tuple[int, ...],
    group_aggregators: Tuple[int, ...],
    relay_matrix: np.ndarray,
    raw_latency_ms: np.ndarray,
    planning_time_ms: float,
    strategy_name: str,
    is_flat_baseline: bool = False,
) -> GroupPlan:
    """Construct a validated, canonical GroupPlan with binary x_{i,j} and y_{i,j} matrices."""
    n = len(node_to_group)
    k = len(group_aggregators)
    x_mat = np.zeros((n, k), dtype=np.int8)
    y_mat = np.zeros((n, k), dtype=np.int8)
    members_list = []

    for g_idx in range(k):
        agg = group_aggregators[g_idx]
        y_mat[agg, g_idx] = 1
        mems = tuple(i for i in range(n) if node_to_group[i] == g_idx)
        members_list.append(mems)
        for m in mems:
            x_mat[m, g_idx] = 1

    temp_plan = GroupPlan(
        plan_id=plan_id,
        num_nodes=n,
        num_groups=k,
        node_to_group=node_to_group,
        group_aggregators=group_aggregators,
        group_members=tuple(members_list),
        x_matrix=x_mat,
        y_matrix=y_mat,
        relay_matrix=relay_matrix.copy(),
        predicted_makespan_ms=0.0,
        planning_time_ms=planning_time_ms,
        strategy_name=strategy_name,
        is_flat_baseline=is_flat_baseline,
    )
    est_makespan = temp_plan.evaluate_round_makespan(raw_latency_ms)
    return GroupPlan(
        plan_id=plan_id,
        num_nodes=n,
        num_groups=k,
        node_to_group=node_to_group,
        group_aggregators=group_aggregators,
        group_members=tuple(members_list),
        x_matrix=x_mat,
        y_matrix=y_mat,
        relay_matrix=relay_matrix.copy(),
        predicted_makespan_ms=est_makespan,
        planning_time_ms=planning_time_ms,
        strategy_name=strategy_name,
        is_flat_baseline=is_flat_baseline,
    )

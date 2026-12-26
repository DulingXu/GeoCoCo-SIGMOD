"""Real-Time Delay Monitor with sliding-window Re-group Damping (§4.2, §5)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Optional, Set

import numpy as np

from geococo.config import MonitorConfig
from geococo.topology.vivaldi import VivaldiNCS


@dataclass(frozen=True)
class ReplanDecision:
    """Result of evaluating whether the grouping plan should be recomputed."""

    should_replan: bool
    reason: str
    relative_deviation: float
    smoothed_matrix: np.ndarray


class DelayMonitor:
    """Tracks inter-node WAN latencies, node health, and damped re-grouping triggers (§4.2, §5).

    To avoid plan oscillation under transient RTT jitter, re-grouping is triggered only when:
    1) No active plan exists yet (bootstrap), OR
    2) Node membership/health changes (e.g., aggregator/relay failure or recovery), OR
    3) Relative latency deviation exceeds `regroup_deviation_threshold` (default 20%) consistently
       over `sustained_breach_count` sliding-window observations after `min_replan_rounds`.
    """

    def __init__(
        self,
        num_nodes: int,
        config: MonitorConfig = MonitorConfig(),
        probe_fn: Optional[Callable[[], np.ndarray]] = None,
    ) -> None:
        self.num_nodes = num_nodes
        self.config = config
        self._probe_fn = probe_fn
        self._history: Deque[np.ndarray] = deque(maxlen=max(1, config.sliding_window_size))
        self._reference_matrix: Optional[np.ndarray] = None
        self._ReferenceRound: int = -1
        self._consecutive_breaches: int = 0
        self._unhealthy_nodes: Set[int] = set()
        self._health_dirty: bool = False
        self._ncs: Optional[VivaldiNCS] = (
            VivaldiNCS(
                num_nodes=num_nodes,
                dims=config.vivaldi_dims,
                calibration_ratio=config.vivaldi_calibration_ratio,
            )
            if config.enable_vivaldi_ncs
            else None
        )

    @property
    def unhealthy_nodes(self) -> Set[int]:
        return set(self._unhealthy_nodes)

    def mark_node_unhealthy(self, node_id: int) -> None:
        if node_id not in self._unhealthy_nodes:
            self._unhealthy_nodes.add(node_id)
            self._health_dirty = True

    def mark_node_healthy(self, node_id: int) -> None:
        if node_id in self._unhealthy_nodes:
            self._unhealthy_nodes.remove(node_id)
            self._health_dirty = True

    def record_sample(self, measured_matrix: np.ndarray, round_idx: int = 0) -> ReplanDecision:
        """Ingest a new RTT measurement matrix (or Vivaldi estimate) and evaluate damping rules."""
        if measured_matrix.shape != (self.num_nodes, self.num_nodes):
            raise ValueError(
                f"Expected ({self.num_nodes}, {self.num_nodes}) latency matrix, got {measured_matrix.shape}"
            )

        if self._ncs is not None:
            self._ncs.fit_from_oracle(measured_matrix, rounds=8)
            effective_sample = self._ncs.predict_matrix()
        else:
            effective_sample = measured_matrix.astype(np.float64, copy=True)

        # Penalize unhealthy nodes so planners do not choose them as aggregators or relays
        for bad_node in self._unhealthy_nodes:
            effective_sample[bad_node, :] = 1e6
            effective_sample[:, bad_node] = 1e6
        np.fill_diagonal(effective_sample, 0.0)

        self._history.append(effective_sample)
        smoothed = np.mean(np.stack(list(self._history), axis=0), axis=0)
        np.fill_diagonal(smoothed, 0.0)

        if self._reference_matrix is None:
            self._commit_reference(smoothed, round_idx)
            return ReplanDecision(
                should_replan=True,
                reason="initial_bootstrap",
                relative_deviation=1.0,
                smoothed_matrix=smoothed,
            )

        if self._health_dirty:
            self._health_dirty = False
            self._commit_reference(smoothed, round_idx)
            return ReplanDecision(
                should_replan=True,
                reason="node_health_change",
                relative_deviation=1.0,
                smoothed_matrix=smoothed,
            )

        mask = ~np.eye(self.num_nodes, dtype=bool)
        for bad_node in self._unhealthy_nodes:
            mask[bad_node, :] = False
            mask[:, bad_node] = False

        if not np.any(mask):
            return ReplanDecision(False, "no_healthy_pairs", 0.0, smoothed)

        denom = np.maximum(self._reference_matrix[mask], 1.0)
        rel_diff = float(np.percentile(np.abs(smoothed[mask] - self._reference_matrix[mask]) / denom, 75))

        if rel_diff > self.config.regroup_deviation_threshold:
            self._consecutive_breaches += 1
        else:
            self._consecutive_breaches = 0

        rounds_since_replan = round_idx - self._ReferenceRound
        if (
            self._consecutive_breaches >= self.config.sustained_breach_count
            and rounds_since_replan >= self.config.min_replan_rounds
        ):
            self._commit_reference(smoothed, round_idx)
            return ReplanDecision(
                should_replan=True,
                reason=f"sustained_deviation_{rel_diff:.2%}",
                relative_deviation=rel_diff,
                smoothed_matrix=smoothed,
            )

        return ReplanDecision(
            should_replan=False,
            reason="damped_stable",
            relative_deviation=rel_diff,
            smoothed_matrix=smoothed,
        )

    def poll(self, round_idx: int = 0) -> ReplanDecision:
        """Probe current latencies via `probe_fn` and evaluate re-grouping decision."""
        if self._probe_fn is None:
            raise RuntimeError("No probe_fn configured on DelayMonitor")
        return self.record_sample(self._probe_fn(), round_idx=round_idx)

    def _commit_reference(self, matrix: np.ndarray, round_idx: int) -> None:
        self._reference_matrix = matrix.copy()
        self._ReferenceRound = round_idx
        self._consecutive_breaches = 0

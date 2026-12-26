"""Vivaldi Decentralized Network Coordinate System (NCS) with periodic calibration (§5, §6.4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class VivaldiStats:
    """Accuracy and overhead metrics of Vivaldi coordinate estimation."""

    total_nodes: int
    probed_pairs: int
    full_mesh_pairs: int
    overhead_reduction_ratio: float
    median_relative_error: float
    mean_relative_error: float


class VivaldiNCS:
    """Decentralized Euclidean + height Vivaldi network coordinates with calibration cache.

    Models inter-node RTT between i and j as:
        d_hat(i, j) = ||x_i - x_j||_2 + h_i + h_j
    combined with periodic sparse direct sampling & residual correction (§5, p.13 & §6.4, p.20).
    """

    def __init__(
        self,
        num_nodes: int,
        dims: int = 4,
        ce: float = 0.25,
        cc: float = 0.25,
        neighbors_per_node: int = 12,
        calibration_ratio: float = 0.02,
        seed: int = 7,
    ) -> None:
        self.num_nodes = num_nodes
        self.dims = dims
        self.ce = ce
        self.cc = cc
        self.neighbors_per_node = min(max(4, neighbors_per_node), max(1, num_nodes - 1))
        self.calibration_ratio = calibration_ratio
        self._rng = np.random.default_rng(seed)

        self.coords = self._rng.normal(0.0, 10.0, size=(num_nodes, dims))
        self.heights = np.full(num_nodes, 1.0, dtype=np.float64)
        self.errors = np.ones(num_nodes, dtype=np.float64)
        self._calibrated_overrides: dict[Tuple[int, int], float] = {}

        # Persistent gossip neighbor set per node (Vivaldi protocol, Dabek et al. SIGCOMM'04):
        # each node probes only `neighbors_per_node` fixed peers instead of all N-1 peers.
        self._neighbor_sets: list[np.ndarray] = []
        for i in range(num_nodes):
            peers = self._rng.choice(num_nodes - 1, size=self.neighbors_per_node, replace=False)
            peers = np.where(peers >= i, peers + 1, peers)
            self._neighbor_sets.append(peers)

    def fit_from_oracle(self, true_latency_ms: np.ndarray, rounds: int = 15) -> VivaldiStats:
        """Update Vivaldi coordinates by probing each node's k persistent neighbors (O(N*k) vs O(N^2))."""
        n = self.num_nodes
        sym_lat = 0.5 * (true_latency_ms + true_latency_ms.T)
        probed_edges = set()

        for _ in range(rounds):
            for i in range(n):
                for j in self._neighbor_sets[i]:
                    j_int = int(j)
                    probed_edges.add((i, j_int))
                    rtt = float(sym_lat[i, j_int])
                    self._observe(i, j_int, rtt)

        # Periodic calibration sampling (§5): directly sample a tiny fraction to correct outliers
        total_off_diag = n * (n - 1)
        num_cal = int(total_off_diag * self.calibration_ratio)
        self._calibrated_overrides.clear()
        if num_cal > 0:
            src = self._rng.integers(0, n, size=num_cal)
            dst = self._rng.integers(0, n - 1, size=num_cal)
            dst = np.where(dst >= src, dst + 1, dst)
            for s, d in zip(src, dst):
                s_i, d_i = int(s), int(d)
                probed_edges.add((s_i, d_i))
                self._calibrated_overrides[(s_i, d_i)] = float(true_latency_ms[s_i, d_i])

        pred = self.predict_matrix()
        mask = ~np.eye(n, dtype=bool) & (true_latency_ms > 1e-6)
        rel_err = np.abs(pred[mask] - true_latency_ms[mask]) / true_latency_ms[mask]
        probed_cnt = len(probed_edges)
        reduction = max(0.0, 1.0 - (probed_cnt / max(1, total_off_diag)))

        return VivaldiStats(
            total_nodes=n,
            probed_pairs=probed_cnt,
            full_mesh_pairs=total_off_diag,
            overhead_reduction_ratio=float(reduction),
            median_relative_error=float(np.median(rel_err)),
            mean_relative_error=float(np.mean(rel_err)),
        )

    def _observe(self, i: int, j: int, rtt: float) -> None:
        diff = self.coords[i] - self.coords[j]
        dist = float(np.linalg.norm(diff))
        pred = dist + self.heights[i] + self.heights[j]
        err = rtt - pred
        rel_err = abs(err) / max(rtt, 1.0)

        weight = self.errors[i] / max(self.errors[i] + self.errors[j], 1e-6)
        self.errors[i] = rel_err * self.ce * weight + self.errors[i] * (1.0 - self.ce * weight)
        self.errors[i] = float(np.clip(self.errors[i], 0.05, 1.0))

        delta = self.cc * weight
        if dist > 1e-6:
            unit = diff / dist
        else:
            unit = self._rng.normal(size=self.dims)
            unit /= max(float(np.linalg.norm(unit)), 1e-6)

        self.coords[i] += delta * err * unit
        self.heights[i] = max(0.1, self.heights[i] + 0.25 * delta * err)

    def predict_matrix(self) -> np.ndarray:
        """Reconstruct estimated N x N latency matrix from node coordinates + calibration samples."""
        diff = self.coords[:, None, :] - self.coords[None, :, :]
        euclid = np.linalg.norm(diff, axis=-1)
        mat = euclid + self.heights[:, None] + self.heights[None, :]
        np.fill_diagonal(mat, 0.0)
        for (i, j), val in self._calibrated_overrides.items():
            mat[i, j] = val
        return mat

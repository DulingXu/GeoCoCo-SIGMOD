"""YCSB Key-Value Transactional Workload Generator (§6.1, §6.3, §6.4, §6.6).

Supports:
  - Standard YCSB mixes A (50/50 R/W), B (95/5 R/W), C (100% Read / 99/1), D (95/5 Read-Latest)
  - Tunable Zipfian access skew parameter `theta` in [0.0, 0.99] (§6.6 Fig. 18)
  - Controlled conflict/redundancy ratio in [0.0, 0.60] (§6.4 Fig. 14 & Table 1)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from geococo.db.multimaster import TransactionSpec

YCSB_READ_RATIOS: Dict[str, float] = {
    "A": 0.50,
    "B": 0.95,
    "C": 0.98,
    "D": 0.95,
}


class ZipfKeySampler:
    """Bounded Zipfian key sampler over `{0, ..., num_keys - 1}` parameterized by `theta`."""

    def __init__(self, num_keys: int, theta: float = 0.7, seed: int = 42) -> None:
        self.num_keys = max(1, num_keys)
        self.theta = float(np.clip(theta, 0.0, 0.99))
        self._rng = np.random.default_rng(seed)
        ranks = np.arange(1, self.num_keys + 1, dtype=np.float64)
        weights = 1.0 / np.power(ranks, self.theta)
        self._probs = weights / np.sum(weights)

    def sample(self, size: int) -> np.ndarray:
        return self._rng.choice(self.num_keys, size=size, replace=True, p=self._probs)


def generate_initial_ycsb_dataset(num_keys: int = 1000, value_bytes: int = 128) -> Dict[str, Any]:
    pad = "x" * max(8, value_bytes)
    return {f"ycsb_k{i:06d}": f"v0_{pad}" for i in range(num_keys)}


def generate_ycsb_epochs(
    workload: str = "A",
    num_nodes: int = 5,
    num_epochs: int = 30,
    txs_per_epoch: int = 80,
    num_keys: int = 1000,
    zipf_theta: float = 0.70,
    explicit_conflict_ratio: Optional[float] = None,
    value_bytes: int = 160,
    seed: int = 42,
) -> List[List[TransactionSpec]]:
    """Generate multi-epoch YCSB transaction batches distributed across geo-replicas."""
    w = workload.upper()
    if w not in YCSB_READ_RATIOS:
        raise ValueError(f"Unsupported YCSB workload '{workload}'; choose from A, B, C, D")

    read_prob = YCSB_READ_RATIOS[w]
    rng = np.random.default_rng(seed)
    sampler = ZipfKeySampler(num_keys=num_keys, theta=zipf_theta, seed=seed + 1)
    pad = "p" * max(8, value_bytes - 16)

    hot_pool_size = max(2, min(8, num_nodes))
    epochs: List[List[TransactionSpec]] = []
    latest_key_idx = num_keys - 1

    for ep in range(1, num_epochs + 1):
        ep_txs: List[TransactionSpec] = []
        sampled_keys = sampler.sample(txs_per_epoch)

        for t_idx in range(txs_per_epoch):
            origin = int(t_idx % num_nodes)
            is_read = bool(rng.random() < read_prob)

            if explicit_conflict_ratio is not None and not is_read:
                if explicit_conflict_ratio <= 0.0:
                    # Strictly disjoint conflict-free primary keys per transaction
                    key_name = f"ycsb_cf_e{ep}_t{t_idx}_n{origin}"
                elif rng.random() < min(0.95, explicit_conflict_ratio * 1.45):
                    # Regional workload locality (§6.6, p.23): proximate nodes contend on shared regional hot keys
                    region_bucket = origin % max(1, num_nodes // 3)
                    key_name = f"ycsb_reg{region_bucket}_hot{int(rng.integers(0, 2))}"
                else:
                    # Unique non-conflicting key
                    unique_id = (ep * txs_per_epoch + t_idx) % max(100, num_keys) + hot_pool_size
                    key_name = f"ycsb_u{unique_id:06d}_{origin}_{t_idx}"
            else:
                if w == "D":
                    # Read-latest skews toward most recently written keys
                    if is_read and rng.random() < 0.75:
                        k_id = max(0, latest_key_idx - int(rng.integers(0, 10))) % num_keys
                    else:
                        latest_key_idx = (latest_key_idx + 1) % num_keys
                        k_id = latest_key_idx
                else:
                    k_id = int(sampled_keys[t_idx])
                key_name = f"ycsb_k{k_id:06d}"

            tx_id = f"ycsb-{w}-e{ep}-t{t_idx}"
            if is_read:
                ep_txs.append(
                    TransactionSpec(
                        tx_id=tx_id,
                        tx_type="YCSB_READ",
                        origin_node=origin,
                        read_keys=[key_name],
                        writes=[],
                    )
                )
            else:
                # Include occasional sparse/no-op update under high contention (§4.3)
                is_noop = explicit_conflict_ratio is not None and explicit_conflict_ratio > 0 and rng.random() < (0.12 * explicit_conflict_ratio)
                op_kind = "NOOP" if is_noop else "PUT"
                val = None if is_noop else f"e{ep}_n{origin}_t{t_idx}_{pad}"
                ep_txs.append(
                    TransactionSpec(
                        tx_id=tx_id,
                        tx_type="YCSB_UPDATE",
                        origin_node=origin,
                        read_keys=[key_name],
                        writes=[(key_name, op_kind, val)],
                    )
                )

        epochs.append(ep_txs)

    return epochs

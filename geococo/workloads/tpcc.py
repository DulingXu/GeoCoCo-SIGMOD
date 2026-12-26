"""TPC-C OLTP Benchmark Workload Generator for Multi-Master Databases (§6.1, §6.3, Fig. 11a).

Implements the four customized TPC-C transaction mixes evaluated in §6.1 (p.15):
  - `TPCC-A` (Write-Intensive): >90% NewOrder & Payment
  - `TPCC-B` (Read-Intensive): skewed toward OrderStatus & StockLevel
  - `TPCC-C` (Balanced): uniform 20% across all five TPC-C transaction types
  - `TPCC-D` (Real-Time): emphasizes OrderStatus with moderate write transactions
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from geococo.db.multimaster import TransactionSpec

# (NewOrder, Payment, OrderStatus, Delivery, StockLevel) probabilities per §6.1 (p.15)
TPCC_WORKLOAD_MIXES: Dict[str, Tuple[float, float, float, float, float]] = {
    "A": (0.50, 0.42, 0.04, 0.02, 0.02),  # Write-Intensive (>90% NewOrder + Payment)
    "B": (0.10, 0.10, 0.45, 0.05, 0.30),  # Read-Intensive (OrderStatus + StockLevel)
    "C": (0.20, 0.20, 0.20, 0.20, 0.20),  # Balanced across all 5 types
    "D": (0.22, 0.18, 0.48, 0.04, 0.08),  # Real-Time (OrderStatus + moderate writes)
}

TPCC_TX_NAMES = ("NewOrder", "Payment", "OrderStatus", "Delivery", "StockLevel")


def generate_initial_tpcc_dataset(num_warehouses: int = 20, items_per_wh: int = 50) -> Dict[str, Any]:
    """Initialize baseline TPC-C Warehouse, District, Customer, and Stock records."""
    data: Dict[str, Any] = {}
    for w in range(1, num_warehouses + 1):
        data[f"W:{w}:ytd"] = 300000.0
        for d in range(1, 11):
            data[f"D:{w}:{d}:ytd"] = 30000.0
            data[f"D:{w}:{d}:next_o_id"] = 3001
            data[f"C:{w}:{d}:1"] = {"balance": -10.0, "ytd_payment": 10.0, "last_order": 3000}
        for item_id in range(1, items_per_wh + 1):
            data[f"S:{w}:{item_id}"] = 100
    return data


def generate_tpcc_epochs(
    mix: str = "A",
    num_nodes: int = 5,
    num_warehouses: int = 25,
    num_epochs: int = 30,
    txs_per_epoch: int = 75,
    items_per_wh: int = 50,
    seed: int = 42,
) -> List[List[TransactionSpec]]:
    """Generate multi-epoch TPC-C transactional workloads across geo-distributed replicas."""
    m = mix.upper().replace("TPCC-", "")
    if m not in TPCC_WORKLOAD_MIXES:
        raise ValueError(f"Unknown TPC-C mix '{mix}'; expected A, B, C, or D")

    probs = TPCC_WORKLOAD_MIXES[m]
    rng = np.random.default_rng(seed)
    epochs: List[List[TransactionSpec]] = []

    for ep in range(1, num_epochs + 1):
        ep_txs: List[TransactionSpec] = []
        tx_choices = rng.choice(len(TPCC_TX_NAMES), size=txs_per_epoch, p=probs)

        for t_idx, choice_idx in enumerate(tx_choices):
            tx_name = TPCC_TX_NAMES[int(choice_idx)]
            origin = int(t_idx % num_nodes)
            # Home warehouse affinity per region with 15% cross-region remote warehouse contention
            home_w = (origin * max(1, num_warehouses // num_nodes) + int(rng.integers(0, max(1, num_warehouses // num_nodes)))) % num_warehouses + 1
            d_id = int(rng.integers(1, 11))
            c_id = int(rng.integers(1, 20))
            tx_id = f"tpcc-{m}-e{ep}-t{t_idx}"

            if tx_name == "NewOrder":
                num_ol = int(rng.integers(4, 9))
                r_keys = [f"D:{home_w}:{d_id}:next_o_id"]
                writes = [
                    (f"D:{home_w}:{d_id}:next_o_id", "PUT", 3000 + ep * 100 + t_idx),
                    (f"O:{home_w}:{d_id}:{ep}_{t_idx}", "PUT", {"c_id": c_id, "ol_cnt": num_ol}),
                    (f"NO:{home_w}:{d_id}:{ep}_{t_idx}", "PUT", "PENDING"),
                ]
                for _ in range(num_ol):
                    # 15% remote warehouse supply per TPC-C spec -> triggers cross-site stock contention
                    sup_w = int(rng.integers(1, num_warehouses + 1)) if rng.random() < 0.15 else home_w
                    i_id = int(rng.integers(1, items_per_wh + 1))
                    s_key = f"S:{sup_w}:{i_id}"
                    r_keys.append(s_key)
                    writes.append((s_key, "PUT", int(rng.integers(10, 99))))

                ep_txs.append(TransactionSpec(tx_id, "NewOrder", origin, r_keys, writes))

            elif tx_name == "Payment":
                amt = float(np.round(rng.uniform(10.0, 500.0), 2))
                pay_w = int(rng.integers(1, num_warehouses + 1)) if rng.random() < 0.15 else home_w
                c_key = f"C:{pay_w}:{d_id}:{c_id}"
                writes = [
                    (f"W:{home_w}:ytd", "ADD", amt),
                    (f"D:{home_w}:{d_id}:ytd", "ADD", amt),
                    (c_key, "PUT", {"balance_delta": -amt, "ep": ep}),
                ]
                ep_txs.append(TransactionSpec(tx_id, "Payment", origin, [c_key], writes))

            elif tx_name == "OrderStatus":
                r_keys = [
                    f"C:{home_w}:{d_id}:{c_id}",
                    f"D:{home_w}:{d_id}:next_o_id",
                ]
                ep_txs.append(TransactionSpec(tx_id, "OrderStatus", origin, r_keys, []))

            elif tx_name == "Delivery":
                writes = [
                    (f"DELIV:{home_w}:{d_id}", "PUT", {"delivered_ep": ep, "carrier": int(rng.integers(1, 11))}),
                    (f"C:{home_w}:{d_id}:1", "PUT", {"delivered_ep": ep}),
                ]
                ep_txs.append(TransactionSpec(tx_id, "Delivery", origin, [f"D:{home_w}:{d_id}:next_o_id"], writes))

            else:  # StockLevel (read-only scan of recent stock items)
                scan_items = [f"S:{home_w}:{int(rng.integers(1, items_per_wh + 1))}" for _ in range(8)]
                ep_txs.append(TransactionSpec(tx_id, "StockLevel", origin, scan_items, []))

        epochs.append(ep_txs)

    return epochs

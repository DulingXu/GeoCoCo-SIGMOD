"""Open Latency Dataset Loader supporting custom user CSV and JSON files."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import List, Tuple, Union

import numpy as np


def load_latency_file(file_path: Union[str, Path]) -> Tuple[Tuple[str, ...], np.ndarray]:
    """Load an N x N inter-node latency matrix (in ms) from a user-supplied CSV or JSON file.

    Supported formats:
      1) Square Matrix CSV with header row and first-column node/region labels:
             region,us-east-1,eu-west-1,ap-east-1
             us-east-1,0.0,76.2,189.4
             eu-west-1,76.5,0.0,172.1
             ap-east-1,188.9,171.8,0.0
      2) Pure numeric N x N Square Matrix CSV (no header):
             0,76.2,189.4
             76.5,0,172.1
             188.9,171.8,0
      3) Directed Edge-List CSV with columns `src,dst,latency_ms`:
             src,dst,latency_ms
             NodeA,NodeB,42.5
             NodeB,NodeA,43.1
      4) JSON object `{"nodes": [...], "latency_ms": [[...]]}` or raw 2D JSON array `[[...]]`.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Latency dataset file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            mat = np.array(raw, dtype=np.float64)
            names = tuple(f"node-{i}" for i in range(mat.shape[0]))
        elif isinstance(raw, dict) and "latency_ms" in raw:
            mat = np.array(raw["latency_ms"], dtype=np.float64)
            names_list = raw.get("nodes") or raw.get("regions") or [f"node-{i}" for i in range(mat.shape[0])]
            names = tuple(str(x) for x in names_list)
        else:
            raise ValueError(f"Unsupported JSON latency schema in {path}")
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            raise ValueError(f"Expected square N x N matrix in {path}, got {mat.shape}")
        np.fill_diagonal(mat, 0.0)
        return names, mat

    # Parse CSV
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = [
            [cell.strip() for cell in row]
            for row in csv.reader(f)
            if row and any(cell.strip() for cell in row) and not row[0].strip().startswith("#")
        ]

    if not rows:
        raise ValueError(f"Empty latency CSV file: {path}")

    # Check Format 3: Edge-list CSV (`src,dst,latency_ms`)
    first_lower = [c.lower() for c in rows[0]]
    if len(first_lower) == 3 and first_lower[0] in ("src", "source", "from") and first_lower[1] in ("dst", "dest", "target", "to"):
        node_order: List[str] = []
        node_idx: dict[str, int] = {}
        edges: List[Tuple[str, str, float]] = []
        for r in rows[1:]:
            if len(r) < 3:
                continue
            s, d, val = r[0], r[1], float(r[2])
            for name in (s, d):
                if name not in node_idx:
                    node_idx[name] = len(node_order)
                    node_order.append(name)
            edges.append((s, d, val))
        n = len(node_order)
        mat = np.zeros((n, n), dtype=np.float64)
        for s, d, val in edges:
            mat[node_idx[s], node_idx[d]] = val
        np.fill_diagonal(mat, 0.0)
        return tuple(node_order), mat

    # Check Format 2: Pure numeric N x N CSV
    def _is_float(tok: str) -> bool:
        try:
            float(tok)
            return True
        except ValueError:
            return False

    if all(_is_float(c) for c in rows[0]):
        mat = np.array([[float(c) for c in r] for r in rows], dtype=np.float64)
        if mat.shape[0] != mat.shape[1]:
            raise ValueError(f"Numeric CSV in {path} is not square: {mat.shape}")
        np.fill_diagonal(mat, 0.0)
        names = tuple(f"node-{i}" for i in range(mat.shape[0]))
        return names, mat

    # Format 1: Labeled square matrix CSV (header row + row labels in column 0)
    col_names = rows[0][1:]
    n = len(col_names)
    if len(rows) - 1 != n:
        raise ValueError(
            f"Labeled matrix CSV {path} has {n} columns in header but {len(rows) - 1} data rows"
        )
    row_names: List[str] = []
    mat = np.zeros((n, n), dtype=np.float64)
    for i, r in enumerate(rows[1:]):
        if len(r) < n + 1:
            raise ValueError(f"Row {i + 1} in {path} has fewer than {n + 1} columns")
        row_names.append(r[0])
        for j in range(n):
            mat[i, j] = float(r[j + 1])
    np.fill_diagonal(mat, 0.0)
    return tuple(row_names), mat

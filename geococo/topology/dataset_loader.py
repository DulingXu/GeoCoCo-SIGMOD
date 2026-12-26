"""Open Latency Dataset Loader supporting custom user CSV and JSON files."""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
from typing import List, Tuple, Union

import numpy as np

_EDGE_SRC_HEADERS = {"src", "source", "from", "u", "origin", "from_node", "src_node", "node1", "region1"}
_EDGE_DST_HEADERS = {"dst", "dest", "destination", "target", "to", "v", "to_node", "dst_node", "node2", "region2"}


def _is_finite_number(tok: str) -> bool:
    if not tok:
        return False
    try:
        val = float(tok)
        return math.isfinite(val)
    except ValueError:
        return False


def _parse_latency(tok: str, context: str) -> float:
    try:
        val = float(tok)
    except ValueError as exc:
        raise ValueError(f"Invalid non-numeric latency '{tok}' in {context}") from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Latency must be finite and >= 0.0 ms, got '{tok}' in {context}")
    return val


def _validate_unique_names(names: List[str], path: Path) -> None:
    if any(not name for name in names):
        raise ValueError(f"Empty node/region name in {path}")
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate node/region names in header of {path}: {names}")


def load_latency_file(file_path: Union[str, Path]) -> Tuple[Tuple[str, ...], np.ndarray]:
    """Load an N x N inter-node latency matrix (in ms) from a user-supplied CSV or JSON file.

    Supported formats:
      1) Labeled Square Matrix CSV (header row + first-column node/region labels; rows may
         appear in any order and are aligned by label to column headers):
             region,us-east-1,eu-west-1,ap-east-1
             us-east-1,0.0,76.2,189.4
             eu-west-1,76.5,0.0,172.1
             ap-east-1,188.9,171.8,0.0
      2) Header-Only Square Matrix CSV (header row of N names + N numeric rows of length N):
            us-east-1,eu-west-1,ap-east-1
            0.0,76.2,189.4
            76.5,0.0,172.1
            188.9,171.8,0.0
      3) Pure Numeric N x N Square Matrix CSV (no header):
             0,76.2,189.4
             76.5,0,172.1
             188.9,171.8,0
      4) Directed (or Undirected) Edge-List CSV with columns `src,dst,latency_ms`:
             src,dst,latency_ms
             NodeA,NodeB,42.5
             NodeB,NodeA,43.1
      5) JSON object `{"nodes": [...], "latency_ms": [[...]]}` or raw 2D JSON array `[[...]]`.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Latency dataset file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            if not raw or not all(isinstance(r, list) and len(r) == len(raw) for r in raw):
               raise ValueError(f"Expected square N x N 2D array in {path}")
            mat = np.array(raw, dtype=np.float64)
            names_list = [f"node-{i}" for i in range(mat.shape[0])]
        elif isinstance(raw, dict) and "latency_ms" in raw:
            rows_json = raw["latency_ms"]
            if not isinstance(rows_json, list) or not rows_json or not all(
               isinstance(r, list) and len(r) == len(rows_json) for r in rows_json
            ):
               raise ValueError(f"Expected square N x N 'latency_ms' matrix in {path}")
            mat = np.array(rows_json, dtype=np.float64)
            raw_names = raw.get("nodes") if "nodes" in raw else raw.get("regions")
            if raw_names is None:
               names_list = [f"node-{i}" for i in range(mat.shape[0])]
            else:
               names_list = [str(x).strip() for x in raw_names]
        else:
            raise ValueError(f"Unsupported JSON latency schema in {path}")

        n = mat.shape[0]
        if n < 2:
            raise ValueError(f"Latency matrix in {path} must have at least 2 nodes, got {n}")
        if len(names_list) != n:
            raise ValueError(
               f"JSON node count ({len(names_list)}) does not match matrix size ({n}) in {path}"
            )
        _validate_unique_names(names_list, path)
        if not np.all(np.isfinite(mat)) or np.any(mat < 0.0):
            raise ValueError(f"Latency matrix in {path} contains negative or non-finite values")
        np.fill_diagonal(mat, 0.0)
        return tuple(names_list), mat

    # Parse CSV lines (filtering full-line `#` comments and trailing empty comma cells)
    cleaned_lines: List[str] = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        cleaned_lines.append(line)

    if not cleaned_lines:
        raise ValueError(f"Empty latency CSV file: {path}")

    rows: List[List[str]] = []
    for raw_row in csv.reader(io.StringIO("\n".join(cleaned_lines))):
        cells = [c.strip() for c in raw_row]
        while len(cells) > 1 and cells[-1] == "":
            cells.pop()
        if cells and any(c != "" for c in cells):
            rows.append(cells)

    if not rows:
        raise ValueError(f"Empty latency CSV file: {path}")

    # Format 4: Edge-list CSV (`src,dst,latency_ms`)
    first_lower = [c.lower() for c in rows[0]]
    if (
        len(first_lower) >= 3
        and first_lower[0] in _EDGE_SRC_HEADERS
        and first_lower[1] in _EDGE_DST_HEADERS
        and not _is_finite_number(rows[0][2])
    ):
        node_order: List[str] = []
        node_idx: dict[str, int] = {}
        edges: List[Tuple[str, str, float]] = []
        for r_i, r in enumerate(rows[1:], start=2):
            if len(r) < 3:
               raise ValueError(f"Edge-list row {r_i} in {path} has fewer than 3 columns: {r}")
            s, d = r[0], r[1]
            if not s or not d:
               raise ValueError(f"Empty node name on row {r_i} in {path}")
            val = _parse_latency(r[2], f"{path}:{r_i}")
            for name in (s, d):
                if name not in node_idx:
                    node_idx[name] = len(node_order)
                    node_order.append(name)
            edges.append((s, d, val))

        n = len(node_order)
        if n < 2:
            raise ValueError(f"Edge-list CSV {path} must define at least 2 distinct nodes")
        mat = np.zeros((n, n), dtype=np.float64)
        seen = np.eye(n, dtype=bool)
        for s, d, val in edges:
            u, v = node_idx[s], node_idx[d]
            if u != v:
               mat[u, v] = val
               seen[u, v] = True

        has_any_bidirectional = any(
            seen[u, v] and seen[v, u] for u in range(n) for v in range(u + 1, n)
        )
        for u in range(n):
            for v in range(n):
               if u == v or seen[u, v]:
                   continue
               if seen[v, u] and not has_any_bidirectional:
                   mat[u, v] = mat[v, u]
                   seen[u, v] = True
               else:
                   raise ValueError(
                       f"Incomplete edge-list CSV {path}: missing directed latency "
                       f"from '{node_order[u]}' to '{node_order[v]}'"
                   )

        np.fill_diagonal(mat, 0.0)
        return tuple(node_order), mat

    # Format 3: Pure numeric N x N Square Matrix CSV (no header)
    if all(_is_finite_number(c) for c in rows[0]) and len(rows) == len(rows[0]):
        n = len(rows[0])
        if n < 2:
            raise ValueError(f"Numeric matrix CSV {path} must be at least 2x2")
        mat = np.zeros((n, n), dtype=np.float64)
        for i, r in enumerate(rows):
            if len(r) != n:
               raise ValueError(
                   f"Numeric CSV {path} is not square: header/row 0 has {n} columns, "
                   f"row {i + 1} has {len(r)} columns"
               )
            for j in range(n):
               mat[i, j] = _parse_latency(r[j], f"{path}:row{i + 1}")
        np.fill_diagonal(mat, 0.0)
        names = tuple(f"node-{i}" for i in range(n))
        return names, mat

    # Format 2: Header-only Square Matrix CSV (row 0 has N column names, followed by N rows of N numbers)
    if (
        len(rows) >= 3
        and len(rows) - 1 == len(rows[0])
        and all(len(r) == len(rows[0]) and all(_is_finite_number(c) for c in r) for r in rows[1:])
    ):
        col_names = rows[0]
        n = len(col_names)
        _validate_unique_names(col_names, path)
        mat = np.zeros((n, n), dtype=np.float64)
        for i, r in enumerate(rows[1:]):
            for j in range(n):
               mat[i, j] = _parse_latency(r[j], f"{path}:row{i + 2}")
        np.fill_diagonal(mat, 0.0)
        return tuple(col_names), mat

    # Format 1: Labeled Square Matrix CSV (header row + row labels in column 0)
    num_data_rows = len(rows) - 1
    if num_data_rows < 2:
        raise ValueError(f"Labeled matrix CSV {path} must contain at least 2 data rows")

    if len(rows[0]) == num_data_rows + 1:
        col_names = rows[0][1:]
    elif len(rows[0]) == num_data_rows and all(len(r) == num_data_rows + 1 for r in rows[1:]):
        # R `write.table` style header omitting top-left corner cell
        col_names = rows[0]
    else:
        raise ValueError(
            f"Malformed matrix CSV {path}: header has {len(rows[0])} cells "
            f"for {num_data_rows} data rows"
        )

    n = len(col_names)
    _validate_unique_names(col_names, path)
    col_idx = {name: idx for idx, name in enumerate(col_names)}

    seen_row_labels: set[str] = set()
    mat = np.zeros((n, n), dtype=np.float64)
    for i, r in enumerate(rows[1:], start=2):
        if len(r) != n + 1:
            raise ValueError(
               f"Row {i} in {path} has {len(r)} columns, expected {n + 1} (label + {n} values)"
            )
        r_label = r[0]
        if r_label not in col_idx:
            raise ValueError(
               f"Row label '{r_label}' on row {i} in {path} does not match any header column {col_names}"
            )
        if r_label in seen_row_labels:
            raise ValueError(f"Duplicate row label '{r_label}' on row {i} in {path}")
        seen_row_labels.add(r_label)

        u = col_idx[r_label]
        for j in range(n):
            mat[u, j] = _parse_latency(r[j + 1], f"{path}:row{i}")

    np.fill_diagonal(mat, 0.0)
    return tuple(col_names), mat

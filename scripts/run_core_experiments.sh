#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-${ROOT_DIR}/results}"

if [[ -x "${ROOT_DIR}/.venv/bin/python" ]]; then
    PY="${ROOT_DIR}/.venv/bin/python"
else
    PY="python3"
fi

export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

echo "=================================================================="
echo " Running GeoCoCo Core Artifact Reproduction Suite (SIGMOD 2026)"
echo " Output directory: ${OUT_DIR}"
echo "=================================================================="

"${PY}" -m geococo.cli benchmark all --output-dir "${OUT_DIR}"

echo ""
echo "=================================================================="
echo " All GeoCoCo experiments finished! Artifacts generated in ${OUT_DIR}:"
ls -lh "${OUT_DIR}"
echo "=================================================================="

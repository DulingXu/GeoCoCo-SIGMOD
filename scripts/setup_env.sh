#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"

echo "[GeoCoCo] Setting up virtual environment at ${VENV_DIR} ..."
if python3 -m venv "${VENV_DIR}" 2>/dev/null; then
    echo "[GeoCoCo] Created standard Python venv."
else
    echo "[GeoCoCo] Standard ensurepip unavailable; bootstrapping pip in --without-pip venv ..."
    rm -rf "${VENV_DIR}"
    python3 -m venv --without-pip "${VENV_DIR}"
    curl -sSL https://bootstrap.pypa.io/get-pip.py | "${VENV_DIR}/bin/python"
fi

"${VENV_DIR}/bin/pip" install --upgrade pip -q
"${VENV_DIR}/bin/pip" install -e "${ROOT_DIR}[dev]" -q
echo "[GeoCoCo] Environment ready! Activate with: source .venv/bin/activate"

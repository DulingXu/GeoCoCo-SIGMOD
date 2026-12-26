#!/usr/bin/env bash
# Optional Linux `tc netem` helper for multi-VM / container NIC WAN emulation (§6.1 & §6.5).
# Note: Default single-machine benchmarks use GeoCoCo's built-in user-space WAN shaper
# and do NOT require root or `tc netem`. Use this script only on dedicated testbed VMs/containers.

set -euo pipefail

ACTION="${1:-status}"
IFACE="${2:-eth0}"
DELAY_MS="${3:-80}"
JITTER_MS="${4:-10}"
LOSS_PCT="${5:-0}"
RATE_MBIT="${6:-50}"

case "${ACTION}" in
  apply)
    echo "[tc-netem] Applying delay=${DELAY_MS}ms±${JITTER_MS}ms, loss=${LOSS_PCT}%, rate=${RATE_MBIT}mbit on ${IFACE}"
    sudo tc qdisc replace dev "${IFACE}" root netem delay "${DELAY_MS}ms" "${JITTER_MS}ms" distribution normal loss "${LOSS_PCT}%" rate "${RATE_MBIT}mbit"
    ;;
  clear)
    echo "[tc-netem] Removing root qdisc from ${IFACE}"
    sudo tc qdisc del dev "${IFACE}" root 2>/dev/null || true
    ;;
  status)
    tc qdisc show dev "${IFACE}"
    ;;
  *)
    echo "Usage: $0 {apply|clear|status} [iface] [delay_ms] [jitter_ms] [loss_pct] [rate_mbit]"
    exit 1
    ;;
esac

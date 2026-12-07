#!/usr/bin/env bash
# run_rtl.sh — convenience wrapper: VCS compile + GEMM simulation of chip_ws_std.
# Fail fast on errors, unset variables and pipe failures.
set -euo pipefail
# Resolve the systolicarray128 directory from this script's location.
WS128_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Hand over to the pinned reproduction driver's "rtl" command, forwarding all arguments.
exec python3 "$WS128_DIR/ae/reproduce.py" rtl "$@"

#!/usr/bin/env bash
# Closed-loop eval of the no-leak model (P0-4): same 10 scenarios x 10 seeds,
# same control parameters as zeroshot10 / stub10 / mlp10_fair.
# Assumes the no-leak lora server is running on :8765 (--policy lora default url).
set -euo pipefail
cd "$(dirname "$0")/.."

run() {
  local R="$1" LEAD="$2"
  echo "===== noleak: R=$R lead=$LEAD ====="
  ./scripts/run_py.sh -u run_benchmark.py \
    --configs e1 --seeds 10 --gaps 20 --leads "$LEAD" \
    --policy lora --bias 0.5 --lead-factor 0.75 \
    --controller pure --sep-gate 2.5 --gate-bias -1.5 --attack-dv 6 \
    --pp-yaw-damp 0.2 --off-cap 4.5 --racing-off-in 1.0 \
    --corner-radius "$R" \
    --out "results/noleak10_r${R}_${LEAD}" \
    2>&1 | grep -E "success="
}

run 208 constant
run 208 variable
run 208 defensive
run 151 constant
run 151 variable
run 151 defensive
run 188 constant
run 188 defensive
run 83 constant
run 138 variable

echo "ALL NOLEAK SCENES DONE"

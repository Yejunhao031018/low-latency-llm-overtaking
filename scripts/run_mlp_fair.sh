#!/usr/bin/env bash
# Complete the fair MLP closed-loop baseline (same 10 scenarios x 10 seeds as
# stub10 / zeroshot10). Uses the 13-dim fair MLP (dataset/sft_mlp_fair13).
set -euo pipefail
cd "$(dirname "$0")/.."

run() {
  local R="$1" LEAD="$2"
  echo "===== MLP fair: R=$R lead=$LEAD ====="
  ./scripts/run_py.sh -u run_benchmark.py \
    --configs e1 --seeds 10 --gaps 20 --leads "$LEAD" \
    --policy mlp --bias 0.5 --lead-factor 0.75 \
    --controller pure --sep-gate 2.5 --gate-bias -1.5 --attack-dv 6 \
    --pp-yaw-damp 0.2 --off-cap 4.5 --racing-off-in 1.0 \
    --corner-radius "$R" \
    --out "results/mlp10_fair_r${R}_${LEAD}" \
    2>&1 | grep -E "success="
}

run 138 variable
run 151 constant
run 151 defensive
run 151 variable
run 188 constant
run 188 defensive
run 208 constant

echo "ALL MLP FAIR SCENES DONE"

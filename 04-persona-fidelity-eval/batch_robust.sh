#!/usr/bin/env bash
# Resumable robustness batch (Project 4 session 3): skips any cell whose
# parquet already exists, so it can be relaunched after interruption.
#   bash batch_robust.sh
set -e
cd "$(dirname "$0")"
[ -n "${TOGETHER_API_KEY:-}" ] || {
  echo "TOGETHER_API_KEY is not set in the current shell"
  exit 1
}

run() { # level k n seed concurrency model model_short
  local n_label=$3; [ "$3" = 0 ] && n_label=all
  local f="results/synthetic_L$1_k$2_api_$7_n${n_label}_s$4.parquet"
  if [ -f "$f" ]; then echo "skip (exists): $f"; return 0; fi
  echo "=== L$1 k$2 n=$3 seed $4 ($7) ==="
  uv run python run_silicon_sample.py --backend api --level "$1" --k "$2" \
    --n "$3" --seed "$4" --concurrency "$5" --model "$6"
}

QW="Qwen/Qwen2.5-7B-Instruct-Turbo";           QWS="qwen2.5-7b"
LL="meta-llama/Llama-3.3-70B-Instruct-Turbo";  LLS="llama-3.3-70b"

# batch A: seeds 1-2, all 7 cells, n=300, qwen
for seed in 1 2; do
  for cell in "1 0" "2 3" "2 6" "2 10" "3 3" "3 6" "3 10"; do
    set -- $cell; run "$1" "$2" 300 "$seed" 16 "$QW" "$QWS"
  done
done
# batch B: 70B cross-check, L1 + L2k10, n=300, s0
run 1 0  300 0 8 "$LL" "$LLS"
run 2 10 300 0 8 "$LL" "$LLS"
# batch C: full sample, L1 + L2k10, s0, qwen
run 1 0  0 0 24 "$QW" "$QWS"
run 2 10 0 0 24 "$QW" "$QWS"
echo "ROBUST BATCH DONE"

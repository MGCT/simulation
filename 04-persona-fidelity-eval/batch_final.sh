#!/usr/bin/env bash
# Final batch (session 5): every writeup-load-bearing cell on the verified v2
# codebook wordings (suffix v2w). Resumable: skips cells whose parquet exists.
#   bash batch_final.sh
set -e
cd "$(dirname "$0")"
[ -n "${TOGETHER_API_KEY:-}" ] || {
  echo "TOGETHER_API_KEY is not set in the current shell"
  exit 1
}

run() { # level k n seed concurrency model model_short
  local n_label=$3; [ "$3" = 0 ] && n_label=all
  local f="results/synthetic_L$1_k$2_api_$7_n${n_label}_s$4_v2w.parquet"
  if [ -f "$f" ]; then echo "skip (exists): $f"; return 0; fi
  echo "=== L$1 k$2 n=$3 seed $4 ($7, v2w) ==="
  uv run python run_silicon_sample.py --backend api --level "$1" --k "$2" \
    --n "$3" --seed "$4" --concurrency "$5" --model "$6" --suffix v2w
}

QW="Qwen/Qwen2.5-7B-Instruct-Turbo";           QWS="qwen2.5-7b"
LL="meta-llama/Llama-3.3-70B-Instruct-Turbo";  LLS="llama-3.3-70b"

# A: headline full-sample cells, v2 wordings (also the v1->v2 delta check)
run 1 0  0 0 24 "$QW" "$QWS"
run 2 10 0 0 24 "$QW" "$QWS"
# B: 3-seed 70B block + matched qwen n300 comparators, all v2
for seed in 0 1 2; do
  run 1 0  300 "$seed" 8  "$LL" "$LLS"
  run 2 10 300 "$seed" 8  "$LL" "$LLS"
  run 1 0  300 "$seed" 16 "$QW" "$QWS"
  run 2 10 300 "$seed" 16 "$QW" "$QWS"
done
echo "FINAL BATCH DONE"

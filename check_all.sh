#!/usr/bin/env bash
# Run every offline check in the repository. No API keys, no paid calls.
#
#   ./check_all.sh            Python validators + Small World build and tests
#   ./check_all.sh python     Python validators only
#   ./check_all.sh results    regenerate every results page and fail if any
#                             number in report/*results.json differs from the
#                             committed one by more than 0.002
#
# Requires uv (Python projects) and Node.js 22.12+ with npm (Small World).
set -euo pipefail
cd "$(dirname "$0")"

mode="${1:-all}"
failed=()

run() {
  local label="$1"; shift
  echo
  echo "=== $label"
  if "$@"; then
    echo "--- ok: $label"
  else
    echo "--- FAILED: $label"
    failed+=("$label")
  fi
}

py() { uv run --locked --project "$1" python "$1/$2"; }

if [[ "$mode" == "all" || "$mode" == "python" ]]; then
  run "01 warm-up models"        py 01-opinion-dynamics validate_warmups.py
  run "01 LLM harness (mocks)"   py 01-opinion-dynamics validate_harness.py
  run "01 model comparison"      py 01-opinion-dynamics validate_model_comparison.py
  run "02 toy DPO"               py 02-dpo-finetune validate_dpo.py
  run "03 partial pooling"       py 03-bayesian-calibration validate_calibration.py
  run "03 full Bayes (HMC)"      py 03-bayesian-calibration validate_mcmc.py
  run "04 distortion metrics"    py 04-persona-fidelity-eval validate_metrics.py
  run "04 synthetic baselines"   py 04-persona-fidelity-eval validate_baselines.py
  run "06 evaluation harness"    py 06-behavior-finetune eval_harness.py
  run "06 small-model training"  py 06-behavior-finetune validate_training.py
fi

if [[ "$mode" == "all" ]]; then
  run "07 Small World (build, node tests, UI tests)" \
    bash -c "cd 07-simulation-world && npm ci --no-audit --no-fund && npm run check"
fi

if [[ "$mode" == "results" ]]; then
  for project in 01-opinion-dynamics 02-dpo-finetune 03-bayesian-calibration 04-persona-fidelity-eval 06-behavior-finetune; do
    run "$project results" py "$project" make_results.py
  done
  run "03-bayesian-calibration full-Bayes results" py 03-bayesian-calibration make_mcmc_results.py
  run "04-persona-fidelity-eval baselines results" py 04-persona-fidelity-eval make_baselines_results.py
  run "results JSON files match committed numbers (tolerance 0.002)" \
    python3 tools/compare_results.py */report/*results.json
fi

echo
if ((${#failed[@]})); then
  echo "FAILED (${#failed[@]}): ${failed[*]}"
  exit 1
fi
echo "All checks passed."

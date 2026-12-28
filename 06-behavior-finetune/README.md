# 06 · Behaviour-prediction fine-tune (harness and small-model stand-in)

The goal is to fine-tune a small language model on SOCSCI210 (Kolluri et
al., EMNLP 2025) and reproduce two findings at hobby scale. Built so far:
the Phase 0 distributional evaluation harness, and a CPU-only stand-in that
trains small NumPy models (multinomial logistic regression, a small MLP,
linear regression) on simulated behavioural data under different
objectives. **No language model has been fine-tuned**; that needs a GPU
and is not started.

- **Results:** [RESULTS.md](RESULTS.md). Every reasonable model's best
  guess is accurate (0.79) but three times the sampling floor in
  distributional distance (W1 0.13 against 0.041); one sample per person
  reaches the floor and gives up about 0.08 accuracy, exactly as the true
  probabilities do. A distribution-only objective trains distributions, not
  individuals; temperature scaling fixed an over-confident network's
  cross-entropy but made its sampled distributions worse; on an unseen
  condition the flexible MLP transferred worse than logistic regression.
  Simulated data only.
- **Harness self-test:** `eval_harness.py` on synthetic data: a mean
  predictor scores accuracy 0.820 but Wasserstein 0.180, a
  distribution-matched sampler 0.746 and 0.000 (floor 0.015, uniform 0.098).
- **Design:** [SPEC.md](SPEC.md). `data_prep.py` is a stub for the released
  dataset.

```console
uv run --locked --project 06-behavior-finetune python 06-behavior-finetune/eval_harness.py        # harness self-test
uv run --locked --project 06-behavior-finetune python 06-behavior-finetune/validate_training.py   # 11 checks, under 1 s
uv run --locked --project 06-behavior-finetune python 06-behavior-finetune/make_results.py        # results page, ~20 s on 8 cores
```

| File | Role |
| --- | --- |
| `eval_harness.py` | Distributional evaluation (W1 with bootstrap floor, accuracy) and its self-test |
| `behavior_sim.py` | Simulated studies with known response distributions |
| `small_models.py` | NumPy models, objectives, temperature scaling, read-outs and vectorised scoring |
| `experiment.py` | Trains every model on one dataset and scores it on both held-out designs |
| `validate_training.py` | Known-answer checks |
| `make_results.py`, `report/` | Results page generator and its outputs |

To build the rest: download a SOCSCI210 subsample, run the base model as a
prompting baseline (free with local weights), then SFT on a GPU as in the
spec's Part B, and place it on the same frontier chart.

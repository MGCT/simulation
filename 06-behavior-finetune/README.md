# 06 · Behaviour-prediction fine-tune (evaluation harness only)

The goal is to fine-tune a small model on SOCSCI210 (Kolluri et al., EMNLP
2025) and reproduce two findings at hobby scale. Only the Phase 0
distributional evaluation harness is built; fine-tuning is sequenced after
Project 2's GPU run and is not started.

- **What runs:** `eval_harness.py` computes per-cell Wasserstein distance
  (standardised, with a bootstrap floor and a uniform-guess ceiling) and
  per-participant accuracy. Its self-test on synthetic data reproduces the
  accuracy-versus-distribution tension: a mean predictor scores accuracy
  0.820 but Wasserstein 0.180, while a distribution-matched sampler scores
  0.746 and 0.000 (floor 0.015, uniform 0.098). Synthetic data only.
- **Design:** [SPEC.md](SPEC.md). `data_prep.py` is a stub for the released
  dataset.

```console
uv run --locked --project 06-behavior-finetune python 06-behavior-finetune/eval_harness.py
```

To build the rest: download a SOCSCI210 subsample, run the base model as a
prompting baseline (free with local weights), then SFT on a GPU as in the
spec's Part B.

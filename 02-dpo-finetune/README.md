# 02 · DPO fine-tuning (offline toy version)

The spec plans a LoRA DPO fine-tune of a 1.5B instruct model on a free
Colab GPU. That needs model downloads, a GPU and a paid judge, so it is not
built here. Instead, `toy_dpo.py` implements the DPO loss by hand on a
tabular policy with simulated quality, length and a judge, which is enough
to see beta's role and length hacking directly.

- **Results:** [RESULTS.md](RESULTS.md). Lower beta moves the policy
  further; a length-biased judge adds about 0.5 sd of length and overstates
  the gain by up to 7 points; with only 4 pairs per prompt, beta stops
  acting as a tether. Toy policy only, no language model.
- **Design for the real fine-tune:** [SPEC.md](SPEC.md).

## Run

From the repository root:

```console
uv sync --project 02-dpo-finetune --locked
uv run --locked --project 02-dpo-finetune python 02-dpo-finetune/validate_dpo.py   # 12 checks, ~1 s
uv run --locked --project 02-dpo-finetune python 02-dpo-finetune/make_results.py   # results page, ~3 s
```

## What it would take to build the real version

A Colab T4 (free) or similar GPU, TRL + PEFT, Qwen2.5-1.5B-Instruct, a
5-10k pair subsample of a public preference dataset, and a judge model for
win rates (a few dollars of API credit). Phases 1-4 of the spec describe
the run; the toy's length-controlled evaluation and beta sweep carry over
unchanged.

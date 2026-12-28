# 04 · Persona fidelity evaluation

A harness for measuring how synthetic survey respondents differ from real
ones: marginal shift and Wasserstein distance (with a bootstrap floor),
preservation of the item-by-item correlation structure, and recovery of
demographic regression coefficients.

- **Results:** [RESULTS.md](RESULTS.md). Each metric responds to its own
  injected distortion; a demographics-only predictor collapses correlation
  structure by construction. Simulated respondents only, no LLM output.
- **Baselines:** [BASELINES.md](BASELINES.md). Four non-LLM generators of
  synthetic respondents scored on simulated populations with known
  structure. Marginal metrics miss structure collapse; the structure slope
  misses an over-confident "stereotype" generator (1.12) that the
  correlation-matrix error (1.07) and the gradient size ratio (2.60)
  catch; a Gaussian copula fitted in seconds is the reference an LLM
  respondent should approach.
- **Design and background:** [SPEC.md](SPEC.md).

## Run

From the repository root:

```console
uv sync --project 04-persona-fidelity-eval --locked
uv run --locked --project 04-persona-fidelity-eval python 04-persona-fidelity-eval/make_results.py     # results page (~6 s)
uv run --locked --project 04-persona-fidelity-eval python 04-persona-fidelity-eval/validate_metrics.py  # 8 checks
uv run --locked --project 04-persona-fidelity-eval python 04-persona-fidelity-eval/validate_baselines.py          # 11 checks, ~1 s
uv run --locked --project 04-persona-fidelity-eval python 04-persona-fidelity-eval/make_baselines_results.py      # baselines page, ~5 s
```

The GSS-based experiment needs a locally obtained GSS 2022 file (not
redistributed here): `build_extract.py` creates the ignored Parquet extract,
then `run_silicon_sample.py --backend mock` runs the pipeline offline, and
`--backend api` makes paid calls.

## Files

| File | Role |
| --- | --- |
| `metrics.py` | The distortion metrics |
| `validate_metrics.py` | Split-half floor and injected-distortion checks |
| `items_meta.csv` | GSS item wordings and response codes (credited to NORC) |
| `build_extract.py`, `data_gss.py` | GSS extract builder and loader |
| `conditioning.py`, `run_silicon_sample.py`, `llm.py` | Prompt construction and the synthetic-sample runner |
| `analyze_conditions.py`, `sanity_real.py`, `batch_*.sh` | Analysis and batch helpers for local runs |
| `make_results.py`, `report/` | Results page generator and its outputs |
| `baselines.py` | Simulated populations and the non-LLM synthetic-respondent generators |
| `validate_baselines.py` | Known-answer checks for the generators |
| `make_baselines_results.py` | Baselines page generator (`report/baselines_*`) |

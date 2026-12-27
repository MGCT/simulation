# 04 · Persona fidelity evaluation

A harness for measuring how synthetic survey respondents differ from real
ones: marginal shift and Wasserstein distance (with a bootstrap floor),
preservation of the item-by-item correlation structure, and recovery of
demographic regression coefficients.

- **Results:** [RESULTS.md](RESULTS.md). Each metric responds to its own
  injected distortion; a demographics-only predictor collapses correlation
  structure by construction. Simulated respondents only, no LLM output.
- **Design and background:** [SPEC.md](SPEC.md).

## Run

From the repository root:

```console
uv sync --project 04-persona-fidelity-eval --locked
uv run --locked --project 04-persona-fidelity-eval python 04-persona-fidelity-eval/make_results.py     # results page (~6 s)
uv run --locked --project 04-persona-fidelity-eval python 04-persona-fidelity-eval/validate_metrics.py  # 8 checks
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

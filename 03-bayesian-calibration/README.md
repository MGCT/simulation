# 03 · Calibrated individual prediction (offline version)

Predict a person's 1-5 rating for something they have not rated, with
uncertainty that is honest. Built here as a small, fully offline version: a
simulated sparse panel with known parameters, an ordered-logit model with
complete, no and partial pooling, and calibration checks including split
conformal prediction.

- **Results:** [RESULTS.md](RESULTS.md). Partial pooling has the lowest
  ranked probability score in all five simulated panels and is calibrated;
  no pooling is overconfident (71% achieved coverage for 80% sets) until
  wrapped in conformal prediction. Simulated data only.
- **Design and background:** [SPEC.md](SPEC.md). The full PyMC/Bambi
  workflow and the real-data phases in the spec are not built.

## Run

From the repository root:

```console
uv sync --project 03-bayesian-calibration --locked
uv run --locked --project 03-bayesian-calibration python 03-bayesian-calibration/validate_calibration.py  # 14 checks, ~5 s
uv run --locked --project 03-bayesian-calibration python 03-bayesian-calibration/make_results.py          # results page, ~25 s
```

## Files

| File | Role |
| --- | --- |
| `pooling.py` | Panel simulator, ordered-logit estimators, RPS, coverage and conformal sets |
| `validate_calibration.py` | Known-answer checks |
| `make_results.py`, `report/` | Results page generator and its outputs |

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
- **Full Bayes:** [MCMC_RESULTS.md](MCMC_RESULTS.md). A NumPy Hamiltonian
  Monte Carlo sampler with R-hat and effective-sample-size diagnostics,
  compared with the cheap estimator. With 500 respondents they agree
  (ranked probability score 0.1690 against 0.1689); with 20 respondents the
  cheap estimator's 80% prediction sets cover only 60% (full Bayes 72%), and
  with rarely rated, extreme contexts it can put a context effect at 13.7
  when the truth is 4.4.
- **Design and background:** [SPEC.md](SPEC.md). The spec's PyMC/Bambi
  stack is replaced by the small sampler above; LOO model comparison,
  posterior predictive plots and the real-data phases are not built.

## Run

From the repository root:

```console
uv sync --project 03-bayesian-calibration --locked
uv run --locked --project 03-bayesian-calibration python 03-bayesian-calibration/validate_calibration.py  # 14 checks, ~5 s
uv run --locked --project 03-bayesian-calibration python 03-bayesian-calibration/make_results.py          # results page, ~25 s
uv run --locked --project 03-bayesian-calibration python 03-bayesian-calibration/validate_mcmc.py        # 19 checks, ~4 s
uv run --locked --project 03-bayesian-calibration python 03-bayesian-calibration/make_mcmc_results.py    # full-Bayes page, ~35 s on 8 cores
```

## Files

| File | Role |
| --- | --- |
| `pooling.py` | Panel simulator, ordered-logit estimators, RPS, coverage and conformal sets |
| `validate_calibration.py` | Known-answer checks |
| `make_results.py`, `report/` | Results page generator and its outputs |
| `hmc.py` | Hamiltonian Monte Carlo sampler, R-hat and ESS |
| `full_bayes.py` | Hierarchical ordinal model (log posterior and gradient), posterior predictions, analytic-gradient empirical Bayes |
| `validate_mcmc.py` | Known-answer checks for the sampler, diagnostics and model |
| `make_mcmc_results.py` | Full-Bayes comparison page generator (`report/mcmc_*`) |

# Project 3 — Calibrated Individual Prediction (Hierarchical Bayes)

status: 🟢 offline version built on simulated panels, including full Bayes with a NumPy HMC sampler (README.md, RESULTS.md, MCMC_RESULTS.md); LOO comparison, posterior predictive plots and the real-data phases below are not built
created: 2026-07-16
depends on: nothing for the offline version; a public repeated-ratings dataset for the real-data phases
pairs with: Project 1 (this is the "real humans" side of the same question)

---

## The one-sentence goal

Build a model that predicts an individual respondent's 5-point rating —
including for items or contexts they haven't rated — and reports uncertainty that is
**calibrated** (a stated 90% interval contains the truth ~90% of the time),
then verify that claim honestly on held-out data.

This is the problem of predicting a specific person's response to a question
they have never been asked, and estimating confidence in that prediction, done
at learning scale on a well-understood dataset.

## Relation to hierarchical Bayes conjoint

Hierarchical Bayes conjoint analysis (for example CBC/HB) uses exactly this
machinery: each respondent's part-worth utilities are drawn from a population
distribution, so respondents with sparse choice data borrow strength from the
sample. This project builds the same machine with an ordinal likelihood instead
of a choice likelihood, which also makes it a way to understand what HB conjoint
is doing under the hood.

---

## Part A — Background theory (read this to learn, before building)

### A1. Partial pooling — the central idea

You want a per-respondent quantity (their "rating tendency") from only a
handful of observations per respondent. Three estimators:

- **Complete pooling:** ignore who said what; everyone gets the grand mean.
  Underfits — throws away real individual differences.
- **No pooling:** estimate each respondent from their own rows only. With 3–10
  rows per person, noise dominates — someone who happened to log two great
  evenings looks like an enthusiast forever.
- **Partial pooling:** model each respondent's intercept as drawn from a
  population distribution, `α_i ~ Normal(μ, σ_α)`. The posterior for `α_i`
  becomes a precision-weighted compromise between that person's data and the
  population mean. Sparse respondents get pulled ("shrunk") toward the group;
  data-rich respondents keep their own estimate. The amount of shrinkage is
  learned from the data (via `σ_α`), not hand-tuned.

Partial pooling beats both extremes on out-of-sample prediction — this is the
James–Stein shrinkage result done properly, and it is *the* tool for
individual-level prediction from sparse per-individual data.

**Canonical teaching case:** Gelman & Hill's radon example — ~900 houses across
85 Minnesota counties, some counties with 1–2 houses. Partial pooling of county
intercepts gives sensible estimates even where data is nearly absent. Direct
analogy: county → respondent, house measurement → one rating, county-level
uranium predictor → demographics.

### A2. Crossed effects — how "predict an unanswered question" works

The target data is a repeated-ratings panel: each respondent gives several
5-point ratings, each tagged with what was rated (an item) and the setting
(a context). That gives structure on both axes: the respondent AND the
item/context. Some items or contexts draw systematically higher ratings
regardless of who's rating. So the model is a **crossed random effects**
model:

```
latent rating η = α_respondent + β_item + γ_context + (demographics × coefficients)
```

Predicting person *i* on an item/context combination they've never rated is
then just `α_i + β_item + γ_context`, with uncertainty propagated from all
the posteriors. This is the same shape as recommender-system matrix
factorisation (user effect + item effect) — naming that connection demystifies
"predicting unanswered questions" entirely.

### A3. Ordinal outcomes — why not treat 1–5 as a number

Five-point ratings are ordered categories, not measurements. Treating them as
continuous assumes equal spacing between categories, predicts impossible values
(3.7, or 5.4), and mishandles floor/ceiling effects — a respondent averaging
4.8 has almost all their mass on "Very Positive", which a Normal likelihood
cannot express. Liddell & Kruschke (2018, "Analyzing ordinal data with metric
models: What could possibly go wrong?") documents real sign-flipping errors
from the metric shortcut.

The fix is the **cumulative (ordered logit) model**: posit a latent continuous
rating `η` and K−1 ordered cutpoints `c_1 < … < c_4` that slice it into the
5 categories:

```
P(Y ≤ k) = logistic(c_k − η)
```

All the hierarchical machinery from A1/A2 lives inside `η`; the cutpoints are
shared. So "hierarchical ordinal model" = ordered-logit likelihood bolted onto
the varying-intercepts linear predictor — two separable ideas you can learn one
at a time. (Bonus loop-closer: the graded-response IRT model used in
psychometrics/adaptive testing *is* this model.)

### A4. Bayesian workflow — the process discipline

From Gelman et al. 2020 ("Bayesian Workflow", arXiv:2011.01808), the minimum loop:

1. **Prior predictive check** — simulate ratings from the priors *before*
   fitting; make sure they're not absurd (all mass on category 1, say).
   Especially important for cutpoint priors.
2. **Fit, then check computation** — see diagnostics checklist in Part C.
3. **Posterior predictive check** — simulate replicated datasets from the
   fitted model; compare rating distributions per item, per context, per
   respondent-activity-level against observed. `arviz.plot_ppc` is one line.
4. **Model comparison via PSIS-LOO-CV** (Vehtari, Gelman & Gabry 2017) —
   approximate leave-one-out predictive performance from a single MCMC fit;
   `arviz.compare` ranks models. The Pareto-k̂ diagnostic flags observations
   where the approximation fails — these are often interesting outlier
   respondents in their own right.

### A5. Calibration — the actual point of the project

"Calibrated uncertainty" = stated probabilities match observed frequencies.
Exact definitions:

- **Interval coverage:** a 90% prediction interval is calibrated if ~90% of
  held-out true values land inside it. Test at several nominal levels
  (50/80/90/95%) and plot nominal vs empirical coverage.
- **Reliability diagram:** bin predictions by stated probability (e.g. of
  "rating ≥ 4"), plot observed frequency per bin against the diagonal.
- **Brier score:** `BS = (1/N) Σ_n Σ_k (p_nk − y_nk)²` over one-hot outcomes.
  A *proper* scoring rule — rewards calibration and sharpness jointly.
- **ECE (expected calibration error):** bin-weighted average gap between
  confidence and accuracy. Popular but binning-sensitive and not a proper
  score — treat it as a summary of the reliability diagram, not a target.
- **Ranked probability score (RPS):** the discrete-ordinal version of CRPS.
  Respects category order — predicting "5" when truth is "1" costs more than
  predicting "2". **This is the best single headline metric for this project.**
  Python: `scoringrules` or `properscoring`.

**Conformal prediction** is the distribution-free complement: split conformal
holds out a calibration set, computes nonconformity scores, and returns
prediction *sets* (e.g. {4, 5}) with a finite-sample marginal coverage
guarantee — no assumption that the model is correct, only exchangeability.
The pedagogical payoff of doing both: Bayesian intervals are calibrated *only
if the model is right*; conformal sets are guaranteed marginally regardless.
Comparing them on the same holdout is the most instructive single experiment
in the project. Tooling: **MAPIE** (v1.x API — `SplitConformalClassifier`;
note the API was reworked at v1.0 in 2025, older tutorials show the dead
`MapieRegressor` interface).

### A6. Active learning — "which question should we ask this person next?"

Two ideas, one right:

- **Uncertainty sampling:** ask whatever has the widest predictive interval
  for this respondent. Cheap but flawed — it conflates *aleatoric* uncertainty
  (the context is inherently noisy/divisive) with *epistemic* uncertainty (we
  don't know this respondent yet). Asking maximally noisy questions teaches
  you nothing.
- **BALD / expected information gain** (Houlsby et al. 2011): choose the
  question maximising mutual information between the answer and the
  respondent's parameters. Trivially computable from MCMC draws: for each
  candidate context, compute predictive category probabilities per posterior
  draw, then `H(mean of p) − mean of H(p)`. The first term is total
  uncertainty; subtracting mean per-draw entropy removes the aleatoric part.
  This is the same logic as computerised adaptive testing item selection.

### A7. MRP — the survey-world capstone

**Multilevel regression and poststratification** (Gelman & Little 1997) is why
pollsters care about this exact model class. (1) Fit a multilevel model on
demographic/geographic cells — partial pooling makes tiny cells estimable
("18–24 women in a small region", n=3). (2) **Poststratify**: reweight the
model's cell predictions by known population cell frequencies (census) to get
population estimates. This is how YouGov produced constituency-level UK
election estimates from a national sample, and how the famous Xbox-panel study
(Wang, Rothschild, Goel & Gelman) recovered accurate 2012 US election
forecasts from a wildly unrepresentative sample. For a ratings panel, the same
fitted model that predicts individuals can, with a poststratification table,
answer "what would the whole target population say?" — one model, two
products.

---

## Part B — The build, in phases

### Phase 0 — Data (half a day)
- Offline version (built): a simulated crossed panel with known parameters,
  `pooling.simulate_panel`, so every estimate can be checked against truth.
- Real-data extension: a public repeated-ratings dataset with 1–5 ratings and
  some respondent demographics (for example MovieLens 100K: user × film
  ratings plus age, gender and occupation). Check its licence first.
- EDA: rows per respondent (the sparsity histogram is the motivation slide for
  partial pooling), ratings per item/context, overall category balance.
- **Holdout design (do this now, not later):** two splits —
  (a) *random rows* held out (tests interpolation), and
  (b) *last-k rows per respondent* held out (tests the realistic "predict this
  person's next response" task). Plus a small set of *entirely held-out
  respondents* (tests cold-start: model falls back to demographics + item).

### Phase 1 — Learn partial pooling on the canonical example (1–2 sessions)
- Work through the PyMC radon notebook ("A Primer on Bayesian Methods for
  Multilevel Modeling") end to end. Reproduce the complete-pooling /
  no-pooling / partial-pooling comparison plot yourself.
- Deliverable: a short note in your own words on shrinkage and the
  non-centered parameterisation (see gotchas).

### Phase 2 — First real-data model, deliberately wrong (1 session)
- Bambi one-liner, Normal likelihood (knowingly wrong — this is the baseline):
  ```python
  bmb.Model("rating ~ 1 + (1|respondent) + (1|item) + (1|context)", df)
  ```
- Look at what it does at the floor/ceiling. Document the failure — this is
  the Liddell & Kruschke lesson made concrete on real data.

### Phase 3 — The real model: hierarchical ordinal (2–3 sessions)
- Swap to `family="cumulative"` in Bambi; same formula.
- Prior predictive check → fit → diagnostics → posterior predictive check.
- Add demographics as population-level effects if extracted.
- Compare models with `arviz.compare` (LOO): respondent-only vs + item vs
  + context vs + demographics. Which structure actually earns its keep?

### Phase 4 — Calibration evaluation (2 sessions) ← the heart of the project
- On both holdout splits: coverage table (50/80/90/95%), reliability diagram,
  RPS and Brier vs two dumb baselines (grand-mean predictor; per-respondent
  empirical mean with no pooling).
- Conformal wrapper via MAPIE on the same predictions; compare Bayesian
  credible sets vs conformal sets — size and coverage.
- **Success criterion:** hierarchical model beats both baselines on RPS *and*
  empirical coverage within ±5pts of nominal at 80% and 90% on the
  last-k-per-respondent split.

### Phase 5 — Extensions (pick any, each ~1 session)
- **BALD question-selection:** for a sparse respondent, rank candidate
  item×context cells by expected information gain; show the ranking
  differs from naive uncertainty sampling.
- **MRP demo:** invent a plausible poststratification table (or use real
  census demographics) and produce a population-level estimate with uncertainty.
- **Cold-start report:** how good is prediction for entirely unseen
  respondents, and how fast does it improve as their first 1, 2, 3 responses
  arrive? (This curve *is* the value story of partial pooling.)
- **SBC** (simulation-based calibration) if you want to validate the inference
  itself, not just the model.

---

## Part C — Tooling decisions (made for you)

- **Stack: Bambi → PyMC → (NumPyro only if slow).** Bambi (v0.18+, needs
  Python ≥3.12) gives R-style formulas over PyMC with sensible auto-priors —
  the fastest on-ramp, and the formula syntax mirrors the mixed-models mental
  model. Drop to raw PyMC when you need custom bits (Dirichlet cutpoint
  priors, BALD over draws). PyMC is on 6.x (2026) with Numba as default
  backend; use `pm.sample(nuts_sampler="nutpie")` for the fast Rust sampler.
- **Diagnostics: ArviZ, non-negotiable checklist** — R-hat < 1.01 everywhere;
  bulk *and* tail ESS in the hundreds; **zero divergences**. Divergences in
  hierarchical models almost always mean funnel geometry → the fix is the
  **non-centered parameterisation** (Bambi/PyMC handle it, but understand it —
  it's *the* classic hierarchical gotcha).
- **Compute: laptop CPU is fine.** A crossed varying-intercepts ordinal model
  at 1k–5k respondents / 20k–100k rows fits in minutes to a few tens of
  minutes with nutpie; worst case ~1–2h. Use variational (ADVI/Pathfinder) for
  fast iteration but **never for the final answer** — VI systematically
  underestimates posterior variance, which is fatal in a calibration project.
- **Scoring: `scoringrules`** for RPS/CRPS, **MAPIE ≥1.0** for conformal.

## Part D — Reading list (in order of use)

1. Statistical Rethinking 2nd ed. (McElreath), ch. 12–13 + free lectures — https://xcelab.net/rm/ — best-taught path to multilevel + ordinal; PyMC port at https://github.com/pymc-devs/pymc-resources
2. PyMC radon notebook — https://www.pymc.io/projects/examples/en/latest/case_studies/multilevel_modeling.html — Phase 1 material
3. PyMC ordinal regression notebook — https://www.pymc.io/projects/examples/en/latest/generalized_linear_models/GLM-ordinal-regression.html — Phase 3 material
4. Bambi example gallery — https://bambinos.github.io/bambi/notebooks/ — the on-ramp
5. Gelman et al., "Bayesian Workflow" — https://arxiv.org/abs/2011.01808 — the process paper
6. Vehtari et al., PSIS-LOO — https://arxiv.org/abs/1507.04544 — model comparison
7. Angelopoulos & Bates, "Gentle Introduction to Conformal Prediction" — https://arxiv.org/abs/2107.07511 + https://mapie.readthedocs.io/
8. Houlsby et al., BALD — https://arxiv.org/abs/1112.5745 — Phase 5 active learning
9. MRP case studies — https://bookdown.org/jl5522/MRP-case-studies/ — Phase 5 capstone
10. Liddell & Kruschke 2018 — "Analyzing ordinal data with metric models" — the why-not-OLS citation

## Effort estimate

~8–12 working sessions total. Phases 0–4 are the core (~6–8 sessions);
Phase 5 items are independent add-ons. The output is paper-shaped by design:
motivation → model → validation → honest limitations.

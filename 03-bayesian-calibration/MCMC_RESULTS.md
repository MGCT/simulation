# Project 3 results, part 2: full Bayes against empirical Bayes

**Question.** The first results page ([RESULTS.md](RESULTS.md)) used a cheap
estimator: global parameters (cutpoints, context effects, the population
spread sigma) fixed at their best-fitting values, then each person's effect
integrated on a grid. That is *empirical Bayes*. Full Bayes instead puts a
prior on the global parameters and averages over their uncertainty too.
Does that change predictions or uncertainty, and if so, where?

**Provenance.** Simulated panels with known parameters only. No real
respondents. The sampler is written for this project in NumPy
(`hmc.py`), with its convergence diagnostics; nothing here is language-model
output.

Reproduce (about 35 seconds with 8 cores, two minutes with 4):

```console
uv run --locked --project 03-bayesian-calibration python 03-bayesian-calibration/make_mcmc_results.py
```

On the same platform the numbers reproduce to the last printed digit. On a
different platform (another maths library) the same seeds give different,
equally valid chains, because a Hamiltonian trajectory amplifies last-digit
round-off; the headline numbers then agree within Monte Carlo error, and
`tools/compare_results.py` checks this file with that looser tolerance
(0.02, or 5% of the value) and skips per-chain diagnostics. The one runaway
empirical Bayes estimate described under rare contexts below is compared
within 25%: it has no finite optimum, so it stops wherever the optimiser
does (a worst error of 9.3 on one machine was 8.8 on another).

## Terms used below

- **MCMC / HMC.** Markov chain Monte Carlo draws samples whose distribution
  is the posterior. Hamiltonian Monte Carlo (HMC) uses the gradient of the
  log posterior to make long moves, which matters with hundreds of
  parameters (here one per respondent).
- **R-hat.** Compares several independent chains; near 1.00 means they agree.
  The usual bar is below 1.01 (rank-normalised version, Vehtari et al. 2021).
- **Effective sample size (ESS).** How many independent draws the correlated
  chain is worth. Bulk ESS is for the centre of the distribution, tail ESS
  for its 5% and 95% quantiles.
- **Coverage.** The share of true values inside the stated intervals. An 80%
  interval should hold the truth 80% of the time.

## The model

Same likelihood as before (ordered logit, eta = person effect + context
effect, four cutpoints). Full Bayes adds priors and treats the context
effects as a second random effect:

    person effect alpha_i ~ Normal(0, sigma),  context effect beta_j ~ Normal(0, tau) (sum to zero)
    sigma, tau ~ HalfNormal(2),   cutpoints ~ Normal(0, 3)

A third variant, "full Bayes, near-fixed contexts", fixes tau at 5, so
context effects are barely pooled, like the empirical-Bayes fit. Comparing
the three separates two changes: integrating over the global parameters,
and pooling the context effects.

Sampler settings: 4 chains, 500 warm-up and 1000 kept draws each, step size
and a diagonal metric adapted during warm-up (`hmc.py` docstring).

## A. The original 500-respondent panels: no practical difference

Same five panels, same split and held-out ratings as RESULTS.md.

| | Empirical Bayes | Full Bayes |
| --- | --- | --- |
| Ranked probability score (lower is better) | 0.1690 | 0.1689 |
| Coverage of 80% / 90% prediction sets | 0.810 / 0.907 | 0.817 / 0.911 |
| Coverage of 80% intervals for person effects (2,100 people) | 0.807 | 0.811 |
| Same, for the 102 people with an extreme true effect (above 2 sd) | 0.304 | 0.314 |
| sigma (truth 1.2), panel 0 | 1.193 (no interval) | 1.194, 90% interval 1.06 to 1.35 |

The largest per-panel difference in ranked probability score is 0.0004.
Full Bayes's 90% interval for sigma contains the truth in 5 of 5 panels.
Convergence: maximum R-hat 1.008, minimum bulk ESS 636 and tail ESS 988
over every person, context and global parameter, no divergent transitions.

**Honest reading: with 500 respondents the cheap estimator is as good as
full Bayes.** sigma is pinned down to within about ±0.14, so ignoring its
uncertainty costs nothing measurable. One shared weakness is not an
inference problem at all: both under-cover people with extreme effects
(about 31% coverage for stated 80%), because the prior pulls everyone
towards the middle. Intervals are calibrated on average over people, not
for each kind of person.

## B. Small panels: empirical Bayes is overconfident

Panels with 20, 40 and 80 respondents (15 contexts, ten seeds each). With
20 respondents sigma is poorly determined; empirical Bayes estimated it
below half the truth in 2 of 10 panels (1.2 true).

![Coverage by panel size](report/mcmc_small_panels.svg)

Coverage of stated 80% sets and intervals, pooled over ten panels per size:

| Respondents | Prediction sets: EB | Full Bayes | Near-fixed contexts | Person effects: EB | Full Bayes | Near-fixed contexts |
| --- | --- | --- | --- | --- | --- | --- |
| 20 | **0.598** | 0.722 | 0.637 | **0.635** | 0.753 | 0.782 |
| 40 | 0.729 | 0.786 | 0.744 | 0.777 | 0.797 | 0.829 |
| 80 | 0.763 | 0.796 | 0.766 | 0.770 | 0.793 | 0.809 |
| 500 (part A) | 0.810 | 0.817 | – | 0.807 | 0.811 | – |

With 20 respondents full Bayes also predicts better: ranked probability
score 0.182 against 0.199, log score 1.62 against 1.97. At 40 and 80
respondents the scores are within 0.003.

What the near-fixed variant shows:

- **Person-effect intervals** are repaired by integrating over sigma alone
  (0.635 → 0.782 at 20 respondents, even with contexts barely pooled).
- **Prediction sets** are mostly repaired by pooling the context effects
  (0.637 → 0.722); with only about 100 training ratings, 14 free context
  effects fitted without pooling overfit, and that is the main source of
  the overconfident predictions.

Full Bayes is not perfectly calibrated at 20 respondents either (0.72 for
80% sets). Bayesian intervals are calibrated on average over panels drawn
from the prior; these panels all have sigma = 1.2 and the HalfNormal(2)
prior is not the generating distribution, so some miss is expected.

Convergence: 60 small-panel fits; 56 reach R-hat below 1.01, the worst is
1.018 (20-respondent panels; doubling the draws for the worst one gave
1.016). No divergent transitions. Read the 20-respondent figures as
slightly less precise than the others.

## C. Rare, extreme contexts: wrong context effects, small prediction cost

300 respondents and 40 contexts whose popularity falls off as 1/rank, with
larger context effects (sd 1.5), so some contexts are rated a handful of
times and some sit near the end of the scale. Three seeds. Test ratings are
fresh draws from the true model, 50 per context, so rare contexts are
tested as thoroughly as common ones. The empirical-Bayes fit here uses an
analytic gradient (`full_bayes.fit_partial_analytic`, same estimator and
optimum as `pooling.fit_partial` to within 2e-6, checked in
`validate_mcmc.py`); the finite-difference version took minutes per panel.

![Rare contexts](report/mcmc_rare_contexts.svg)

| Training ratings of the context | Contexts | 80% set coverage: EB | Full Bayes | Context-effect RMSE: EB | Full Bayes | Worst context-effect error: EB | Full Bayes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 to 10 | 30 | 0.761 | 0.810 | 0.84 | 0.74 | 2.6 | 2.1 |
| 11 to 30 | 56 | 0.791 | 0.818 | 1.32 | 0.46 | **9.3** | 1.1 |
| 31 or more | 34 | 0.790 | 0.802 | 0.34 | 0.28 | 0.7 | 0.6 |

Empirical Bayes estimated one context's effect at 13.7 when the truth was
4.4: every rating of that context was at the top of the scale, so its best
fit runs off towards infinity. Full Bayes, which pools contexts, keeps it
finite. Yet the ranked probability scores are almost identical (for 11 to
30 ratings: 0.1495 EB, 0.1497 full Bayes), because predicting "almost
certainly 5" is nearly as good whether the context effect is 4 or 14. The
cheap estimator **misleads about the context** (its parameter) far more
than about the next rating. Full Bayes's 80% intervals for context effects
cover the truth 77% of the time; EB gives no interval at all. Convergence:
6 fits, maximum R-hat 1.012 (one fit above 1.01), no divergences.

## Checks and independent re-derivations

`validate_mcmc.py` runs 18 known-answer checks in about 4 seconds:

- **Diagnostics.** Independent draws give R-hat 1.000 and ESS close to the
  number of draws; for an AR(1) chain the estimated ESS agrees with the
  closed form N(1 − rho)/(1 + rho) (4,036 against 4,444); a shifted chain and
  a chain three times wider are both flagged.
- **Sampler.** Leapfrog energy error falls by 4.1 when the step halves
  (theory 4); a 50-dimensional Gaussian with scales from 0.01 to 10 and a
  correlated 2-d Gaussian are recovered.
- **Model.** The analytic gradient matches finite differences (relative
  error 3e-9); the likelihood matches `pooling.category_probs`; sampling the
  prior alone gives sigma a mean of 1.58 against the closed-form 1.596
  (Monte Carlo SE about 0.02); on a 120-respondent panel the posterior
  means match empirical Bayes (r = 0.9996), and the analytic-gradient
  empirical-Bayes fit reaches the same optimum as `pooling.fit_partial`
  (largest parameter difference 1.6e-6). The exact draws, and so the last
  digit of these checks, differ between machines; the thresholds are set
  with room for that.
- **Re-derivation of the person-effect coverage.** Instead of reading the
  intervals off the sampled person effects, each person's posterior is
  recomputed exactly on a grid for each of 200 draws of the global
  parameters and averaged ("Rao-Blackwellised"). In part A this gives 80%
  coverage 0.809 against 0.811 from the draws.
- **Replication of the small-panel result on fresh seeds.** The
  20-respondent comparison re-run on ten new panels (seeds 100 to 109):
  80% prediction sets cover 0.633 (EB) against 0.731 (full Bayes), person
  intervals 0.635 against 0.806, ranked probability score 0.199 against
  0.184. Same direction and similar size as the main seeds.

## What this does not show

- Real data. Every panel comes from the model family being fitted.
- The rest of the spec's Bayesian workflow (prior and posterior predictive
  plots, PSIS-LOO model comparison, simulation-based calibration) is not
  built. The prior-only check above is the smallest piece of it.
- A general claim about HMC: this sampler uses a fixed, jittered
  trajectory length rather than the No-U-Turn rule used by Stan and PyMC,
  and has only been tested on these targets.

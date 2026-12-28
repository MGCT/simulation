# Project 4 results: persona fidelity harness

**Question.** Can the distortion metrics tell the three documented failures of
synthetic survey respondents apart (positivity bias, collapsed correlation
structure, wrong demographic gradients), and what should the planned
conditioning-depth curve look like for a predictor that is well behaved by
construction?

**Provenance.** No GSS microdata and no language-model output are in this
repository, so **every number here comes from simulated respondents.** Part 2
uses a linear-regression stand-in, clearly not an LLM. These results are
about the *measurement harness*, not about any model.

Reproduce everything below (about 6 seconds):

```console
uv run --locked --project 04-persona-fidelity-eval python 04-persona-fidelity-eval/make_results.py
```

This rewrites `report/results.json` and both SVG charts with fixed seeds.

## The simulated population

Each respondent has two demographics (age, education) and one latent trait
that depends on them. Items are 1 to 5 ratings: trait times an item loading,
plus noise, cut into five categories. This gives a known correlation
structure and known demographic gradients. It is a cartoon of attitude data,
far simpler than the GSS items in `items_meta.csv`.

## 1. Does each metric respond to its own distortion?

**Method.** Split 4,000 simulated respondents into two halves of 2,000 with 12
items. Treat one half as "real" and the other as "synthetic". Inject one
distortion into the synthetic half at strength 0, 0.25, 0.5, 0.75 and 1:

- positivity: each answer moves up one step with probability = strength;
- structure collapse: for a share of respondents (= strength), each item is
  shuffled between them, keeping every item's distribution but breaking which
  answers go together within a person;
- demographic reversal: the education gradient is reversed on a share of
  items (= strength).

Five replicates per point. The bootstrap sampling floor for the Wasserstein
distance is 0.0065.

![Metric response to each injected distortion](report/metric_specificity.svg)

| Injected (strength 0 → 1) | Mean shift | W1 | Structure slope | Sign agreement |
| --- | --- | --- | --- | --- |
| Positivity | −0.01 → **0.92** | 0.010 → **0.230** | 0.92 → 0.88 (dips to 0.78) | 1.00 → 1.00 |
| Structure collapse | −0.01 → −0.01 | 0.010 → 0.010 | 0.92 → **0.01** | 1.00 → 0.47 at full strength only |
| Demographic reversal | −0.01 → −0.01 | 0.010 → 0.011 | 0.92 → 1.01 (wobbles 0.79 to 1.01) | 1.00 → **0.55** |

**Result.** Each distortion moves its own metric roughly in proportion to its
strength. The marginal metrics (shift, W1) are blind to structure collapse
and demographic reversal, which is the point: a synthetic panel can match
every item's distribution and still have the wrong joint structure.

**Cross-talk to know about.** Positivity also lowers the structure slope by
up to 0.14, because pushing answers against the top of a five-point scale
compresses variance. Shuffling *all* respondents also wipes out demographic
gradients (sign agreement 0.47), which is correct behaviour rather than a
metric flaw. Sign agreement bottoms out near 0.5 for demographic reversal
because only the education coefficients flip; the age coefficients stay
right.

**Limits.** Even with nothing injected the structure slope is 0.92, not 1.0:
with 12 items there are only 66 correlation pairs and the slope is noisy.
Five replicates per point.

## 2. Conditioning depth, with a statistical stand-in

**Method.** The spec's main experiment conditions an LLM on k of a person's
real answers and asks it to predict held-out items. Here a linear regression
plays that role: for 8 target items it is fitted on 3,000 training
respondents using the two demographics plus the person's first k answers from
a pool of 16 other items, then predicts 1,500 test respondents. Two output
modes:

- *samples an answer*: prediction plus a residual drawn from the training
  residuals, rounded to the scale;
- *single best guess*: the rounded prediction.

k = 0, 1, 2, 4, 8, 16; ten replicate populations; bands show min to max.

![Conditioning depth against distortion for the stand-in](report/conditioning_standin.svg)

| k | Structure slope (sampling) | W1 / floor (sampling) | W1 / floor (best guess) | Exact accuracy (sampling / best guess) |
| --- | --- | --- | --- | --- |
| 0 | 0.32 (0.07 to 0.49) | 1.6 | 21.9 | 0.28 / 0.39 |
| 2 | 0.54 (0.41 to 0.73) | 1.5 | 16.2 | 0.30 / 0.40 |
| 8 | 0.72 (0.59 to 0.89) | 1.5 | 13.2 | 0.32 / 0.43 |
| 16 | 0.77 (0.55 to 0.99) | 1.5 | 12.3 | 0.32 / 0.44 |

**Result.** A demographics-only predictor (k = 0) collapses the correlation
structure to a slope of about 0.3 even when its marginals are close to the
real ones. That is structural: if two items are linked only through
demographics in the predictor, most of the within-person co-variation is
gone. Each real answer added restores some of it, with diminishing returns
after about 8. The best-guess mode is more accurate per answer (0.39 to 0.44
versus 0.28 to 0.32) but its answer distributions are 12 to 22 times further
from the real ones than sampling noise, which is the variance collapse
described by Bisbee et al. (2024). Its structure slope is too unstable to
plot (it ranges from −0.5 to 2.7 across replicates at k = 0), because rounded
point predictions have almost no spread.

**What it shows.** Two things to expect before running any LLM: structure
collapse is the *default* for demographic conditioning, not a sign of a bad
model; and accuracy per answer and distributional fidelity pull in opposite
directions, so a synthetic panel must be judged on both.

**What it does not show.** How an LLM behaves at any k. The stand-in is
correctly specified for this simulated population, which a language model is
not; its sampled distributions are still 1.5 times the floor because a
linear model with resampled residuals does not reproduce the ordinal shape
exactly. Sign agreement is 1.0 everywhere because the stand-in is fitted on
the true demographic relationships.

## Baselines

[BASELINES.md](BASELINES.md) scores four non-LLM synthetic-respondent
generators (independent marginals, marginals within demographic cells, a
Gaussian copula and an over-confident stereotype) with these metrics, on
simulated populations with missing data, and shows which metric catches
which failure.

## Next step

Build the GSS extract locally (`build_extract.py`, data not redistributed),
run `run_silicon_sample.py` at k = 0 with one small model, and plot it on the
same axes as Part 2.

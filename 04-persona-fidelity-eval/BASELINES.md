# Project 4 results, part 2: non-LLM baselines for synthetic respondents

**Question.** Before any language model is asked to play survey
respondents, what scores do simple, non-LLM generators get on the harness,
and which metric catches which kind of failure? These are the floor and
the reference points a future LLM run would be compared with.

**Provenance.** Simulated "real" populations with known structure and four
statistical generators. **No survey microdata and no language-model
output.** Reproduce (a few seconds):

```console
uv run --locked --project 04-persona-fidelity-eval python 04-persona-fidelity-eval/make_baselines_results.py
```

## The simulated population

4,000 respondents per population, five populations (seeds 0 to 4). Each
has an age group and an education group (three levels each) and a gender.
Two correlated attitudes (correlation 0.3) depend on those demographics, so
subgroups differ. Twelve 1 to 5 items load on the attitudes, six on each,
with two cross-loadings and two reverse-keyed items. Item non-response is
15% for the lowest education group and 5% for the rest, and items q9 to
q11 are on a split ballot (asked of half the sample), as in the GSS.
Generators are fitted on a random half and asked to produce answers for
the demographics of the other half; the synthetic answers are then masked
wherever the matched real respondent did not answer, so both tables are
scored on the same questions.

## The generators

| Generator | What it keeps | What it throws away |
| --- | --- | --- |
| Independent item marginals | each item's answer distribution | everything else |
| Item marginals within demographic cells | each item's distribution in each of the 18 age × education × gender cells | links between items within a person, beyond those demographics create |
| Gaussian copula with demographic regression | demographic gradients, item correlations, each item's distribution | non-Gaussian dependence |
| Over-confident stereotype | the direction of every subgroup difference | the size of subgroup differences (doubled) and most within-cell variation (noise 0.25 sd) |

The stereotype generator is built to mimic what is reported for LLM
respondents: answers too uniform within a group and group differences too
large.

## Metrics

From `metrics.py`: W1 per item over the bootstrap floor (0.0073 here);
mean absolute shift of item means; **spread ratio** (synthetic over real
standard deviation per item, new in this phase); the correlation structure
slope, relative error of the whole correlation matrix (Frobenius) and
congruence of its first principal component; sign agreement of
demographic coefficients; and the **gradient size ratio**, the median of
synthetic over real coefficient for coefficients larger than 0.1.

## Results

![Which metric catches which generator](report/baselines_ladder.svg)

Mean over five populations (min to max in brackets for the decisive
cells). In the chart a cell is orange when it lies outside an
illustrative band (W1 / floor > 2, |shift| > 0.1, spread ratio outside
0.85 to 1.15, slope outside 0.8 to 1.2, matrix error > 0.3, PC1 < 0.9,
sign agreement < 0.9, gradient ratio outside 0.7 to 1.4). The bands are
judgement calls for reading the chart, not tests.

| Generator | W1 / floor | Spread ratio | Structure slope | Matrix error | PC1 congruence | Sign agreement | Gradient ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Real (other half) | 1.37 | 1.00 | 0.99 | 0.07 | 1.00 | 0.99 | 1.00 |
| Independent marginals | 1.90 | 1.00 | **0.00** | **0.78** | **0.23** | **0.43** | **−0.01** |
| Cell marginals | 1.63 | 1.00 | **0.15** (0.13 to 0.17) | **0.69** | **0.09** | 0.99 | 0.97 |
| Gaussian copula | 1.46 | 1.00 | 0.90 (0.87 to 0.94) | 0.11 | 1.00 | 0.99 | 0.93 |
| Stereotype | **7.49** (6.8 to 8.4) | **0.76** | 1.12 | **1.07** | **0.09** | 1.00 | **2.60** (2.4 to 2.9) |

Mean absolute shift is between 0.03 and 0.04 for every generator,
including the real half: none of these generators has a positivity bias,
so that metric is quiet throughout, as it should be.

**What each metric catches.**

- **Marginal metrics (W1, shift) are blind to structure.** Independent and
  cell marginals sit within 2 × floor on W1 while destroying the
  correlation structure. A synthetic panel can match every item and still
  be useless for anything that involves two questions at once.
- **The structure slope catches structure collapse but not the
  stereotype.** The stereotype generator's correlations are all produced by
  demographics, yet its slope is 1.12, close to 1: the pairwise
  correlations happen to land near the real ones. The whole-matrix error
  (1.07) and the first principal component (congruence 0.09) expose it.
  Report more than one structure metric.
- **Sign agreement misses exaggeration.** The stereotype gets every sign
  right (1.00) while doubling every subgroup difference; only the gradient
  size ratio (2.60) catches it. Cell marginals get both right by
  construction, which is why demographic alignment alone says little.
- **Spread ratio catches variance collapse directly** (0.76 for the
  stereotype, 1.00 for everything else) and W1 reacts strongly too (7.5 ×
  floor).
- **The copula is the reference to beat.** It is fitted on 2,000 people in
  seconds and comes within reach of the real half on every metric
  (slope 0.90 against 0.99, matrix error 0.11 against 0.07). A language
  model that conditions on demographics should be expected to beat cell
  marginals; to be worth its cost for anything beyond marginals it should
  approach the copula.

With this missingness design (non-response depends on education, which
the generators see), masking the synthetic answers makes little
difference to the structure: for one extra set of copula draws per
population, the structure slope is 0.91 masked and unmasked. The marginal
scores move more, for a mechanical reason: the copula maps each item onto
the training half's answer distribution by rank, so unmasked its marginals
are exactly the training marginals (W1 / floor 1.37, the same as the real
other half), and masking thins them non-randomly, giving 1.51 (mean
|shift| 0.033 against 0.028). Masking is kept so that the
comparison stays fair when non-response is less benign.

## Checks and independent re-derivations

`validate_baselines.py` runs 11 checks in under a second:

- the population has the designed non-response (14.8% against 5.2%), split
  ballot and education gradients;
- **closed form for cell marginals:** items drawn independently within
  cells must correlate exactly as much as their cell means co-vary across
  cells. On 80,000 synthetic respondents the generated correlations match
  that closed form to within 0.009 (they range from −0.14 to 0.13);
- **closed form for independent marginals:** every correlation must be
  zero; the largest of 66 is 0.010 in absolute value, and the structure
  slope above is −0.004;
- the copula reproduces each item's answer distribution to 0.0001 and
  keeps the structure (slope 0.90 on this population); the stereotype
  shows the designed spread and gradient distortions;
- masking reproduces the real missing pattern; the spread ratio equals 1
  and 0.5 on tables constructed to have those values; two real halves sit
  near the floor.

## What this does not show

- Real survey data. The populations are generated by a two-factor model;
  real attitudes have more factors, non-Gaussian dependence and
  non-response that depends on the attitude itself.
- How any language model scores. The stereotype is a hand-built imitation
  of a reported failure, not a measurement of one.

## Plugging in real data

No microdata is downloaded or committed. A loader only needs to return a
DataFrame with one row per respondent, integer item columns (NaN for not
asked or not answered), the columns `age_group` (0 to 2), `educ_group`
(0 to 2) and `female` (0/1), and the item list. Everything after
`simulate_population` in `make_baselines_results.py` then runs unchanged.
A language-model respondent is one more generator with the signature
`generate(train, target, items, rng) -> DataFrame`, indexed like `target`.

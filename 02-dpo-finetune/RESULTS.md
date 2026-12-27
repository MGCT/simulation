# Project 2 results: DPO on a toy policy

**Question.** What does Direct Preference Optimisation actually do to a
policy, how does beta control it, and what happens when the preference
judge likes long answers?

**Provenance.** A toy: a tabular policy over 6 candidate responses for each
of 300 prompts, with simulated quality, length and judge. **No language
model, no real preference data, no GPU.** The spec's fine-tune of a 1.5B
model is not built. What carries over is the DPO loss itself, written and
differentiated by hand, and the mechanisms it creates.

Reproduce (about 3 seconds):

```console
uv run --locked --project 02-dpo-finetune python 02-dpo-finetune/make_results.py
```

## Setup

Each response has a true quality and a length, independent of each other.
The reference policy is a softmax over random logits. A judge compares two
responses and prefers `a` with probability
`sigmoid(1.5 × quality gap + lam × length gap)`: `lam = 1` is a judge that
likes long answers, `lam = 0` is length-blind. Win rates are measured
against the reference policy by sampling one response from each.

## 1. Beta is the tether (infinite preference data)

With every pair available (the population loss), DPO's minimiser is
`pi(y) ∝ pi_ref(y) × exp(reward / beta)`; `validate_dpo.py` checks that
gradient training reaches it (correlation 1.000). Mean of 3 toy worlds:

![Win rate and length change against beta](report/beta_sweep.svg)

| beta | KL from reference | Win rate, biased judge | Win rate, quality only | Length change (biased judge) | Length change (length-blind judge) |
| --- | --- | --- | --- | --- | --- |
| 0.2 | 1.63 | 80.9% | 73.6% | +0.70 sd | +0.02 sd |
| 0.5 | 1.23 | 78.7% | 72.1% | +0.66 sd | +0.02 sd |
| 1 | 0.71 | 73.3% | 68.1% | +0.54 sd | +0.01 sd |
| 2 | 0.27 | 65.0% | 61.8% | +0.35 sd | +0.01 sd |
| 10 | 0.01 | 53.4% | 52.7% | +0.08 sd | +0.00 sd |

**Result.** Lower beta lets the policy move further (KL rises from 0.01 to
1.63 nats) and wins more often. With the length-biased judge, about half a
standard deviation of extra length comes along even though length has
nothing to do with quality, and the judge's own win rate overstates the
quality-only win rate by up to 7.3 points. Training with the length-blind
judge instead adds almost no length *and* gives a higher quality-only win
rate at beta = 0.2 (78.2% against 73.6%): rewarding length costs real
quality.

## 2. Beta is not a tether when data is finite

**Method.** 4 judge-labelled pairs per prompt (1,200 pairs), full-batch
Adam (learning rate 0.05) for 1,000 steps, one toy world. Held-out
accuracy is measured on a fresh 1,200 judge-labelled pairs.

![KL and held-out accuracy over training](report/finite_data.svg)

**Result.** At beta = 1 the policy reaches KL 0.56 after 50 steps and 1.28
after 1,000, overshooting the 0.71 that the same beta gives with unlimited
data. Beta = 0.1 ends at 1.41, so a tenfold change in beta changes the end
point little. Held-out accuracy stays between 61.3% and 62.3% from step 50
onwards, against 80% for the infinite-data optimum, while training loss
keeps falling (to 0.06 at beta = 1). About 6% of held-out pairs compare two
responses never seen in training; they count as ties, not wins.

**Why.** Each sampled pair is seen in one direction only, so the loss can
always be lowered further by widening that pair's logit gap; beta rescales
the gap but never stops the growth. This is the over-fitting argument in
Azar et al. (2023) that motivated IPO, and the reason practical DPO recipes
run a single epoch.

## What this shows

- The DPO loss, its gradient and its closed-form optimum, in about 50 lines.
- Beta controls distance from the reference only when preferences are
  well estimated; with sparse pairs, training length matters more.
- A length-biased judge makes a policy longer and makes its own evaluation
  look better than quality alone justifies. Report length next to any judge
  win rate.

## What it does not show

- Anything about a real language model. A tabular policy has no shared
  parameters, so there is no generalisation between prompts, no "both
  log-probabilities fall" pathology and no capability loss to measure.
- The judge, quality and length are invented; the size of the length effect
  follows directly from the chosen `lam`.

## Checks

`validate_dpo.py`: 12 checks in about 1 second, including finite-difference
gradient checks for both losses, convergence to the closed form, KL
monotone in beta, and the finite-data overshoot.

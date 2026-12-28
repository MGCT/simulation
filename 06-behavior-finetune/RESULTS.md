# Project 6 results: small trained models on the accuracy-versus-distribution frontier

**Question.** The evaluation harness showed, on a toy self-test, that
individual accuracy and distributional fidelity pull in opposite
directions. When real models are *trained* under different objectives,
where do they land, and how much of the outcome is the objective versus the
way a prediction is read out?

**Provenance and scope.** Everything here is a **small-model stand-in for
fine-tuning, not a fine-tuned language model.** The models are multinomial
logistic regressions, a one-hidden-layer network and a linear regression,
written in NumPy and trained on a CPU in seconds. The data are simulated
behavioural experiments with known response distributions
(`behavior_sim.py`). No language model, no API, no GPU. The lessons are
about objectives and read-outs; whether a 1.5B-parameter model behaves the
same way is the open question the spec's GPU run would answer.

Reproduce (about 20 seconds with 8 cores):

```console
uv run --locked --project 06-behavior-finetune python 06-behavior-finetune/make_results.py
```

## Setup

Six simulated studies, four conditions each, 500 participants per
condition. A participant's 1 to 7 response depends on the study, two
numeric attributes of the condition, four demographics and one interaction
(ideology × the first condition attribute) through an ordered-logit model
with large noise, so most of the spread within a cell is unpredictable.
Because the true response distribution of every participant is known, the
"true probabilities" row is the best any model could do.

Two held-out designs:

- **New participants**: a random 20% of every cell is the test set (60%
  train, 20% validation).
- **Unseen condition**: the last condition of every study is never seen in
  training; models must predict it from its attributes.

Metrics are the harness's (`eval_harness.py`): **accuracy** is 1 minus the
mean absolute error over the scale range, matched by participant; **W1**
is the Wasserstein distance between the predicted and true response
distributions of each cell, standardised to [0, 1]. Each model is read out
two ways: a **best guess** (the median of its predicted distribution, which
maximises expected accuracy) or **one sample** per participant. "±" is a
95% interval over five seeds (data, initialisation and sampling all change
with the seed).

The **sampling floor** is the W1 between the test responses and an
independent second draw from the true distributions: 0.041 for new
participants, 0.020 for the unseen condition (the condition design has
more test participants per cell). The harness's bootstrap floor is lower
(0.031 and 0.014) because a bootstrap resample shares data with the
original; the independent draw is the fairer bar for one sampled answer per
person.

## The frontier

![Accuracy against distributional fit](report/frontier.svg)

Each curve starts at the model's best guess (top right: accurate, wrong
distribution) and then samples at temperatures 0.25 to 1.5 (sharper to
flatter than the model's own probabilities). The curve points are exact
expectations over sampling, computed from the probabilities, so they carry
no sampling noise.

## New participants, seen conditions

| Model | Best guess: accuracy | W1 | One sample: accuracy | W1 | Test cross-entropy |
| --- | --- | --- | --- | --- | --- |
| True probabilities (best possible) | 0.796 ± 0.005 | 0.127 ± 0.008 | 0.717 ± 0.009 | 0.041 ± 0.004 | 1.746 |
| Logistic, cross-entropy | 0.793 ± 0.008 | 0.133 ± 0.016 | 0.717 ± 0.009 | 0.043 ± 0.006 | 1.773 |
| Logistic, half cross-entropy, half histogram | 0.793 ± 0.007 | 0.134 ± 0.016 | 0.714 ± 0.009 | 0.041 ± 0.002 | 1.772 |
| MLP, cross-entropy, early-stopped | 0.791 ± 0.007 | 0.132 ± 0.015 | 0.714 ± 0.011 | 0.043 ± 0.003 | 1.780 |
| MLP, no early stopping or weight decay | 0.775 ± 0.005 | 0.096 ± 0.008 | 0.713 ± 0.009 | 0.043 ± 0.004 | 2.004 |
| The same MLP after temperature scaling | 0.781 ± 0.005 | 0.150 ± 0.004 | 0.681 ± 0.008 | 0.060 ± 0.010 | 1.840 |
| Logistic, cell-histogram objective | 0.765 ± 0.011 | 0.185 ± 0.014 | 0.680 ± 0.009 | 0.046 ± 0.008 | 1.916 |
| Cell histogram (no individual information) | 0.763 ± 0.008 | 0.237 ± 0.008 | 0.677 ± 0.011 | 0.048 ± 0.009 | 1.868 |
| Linear regression, squared error | 0.792 ± 0.007 | 0.147 ± 0.012 | – | – | – |

**1. The read-out matters more than the objective.** Every reasonable model
sits close to the true-probability curve. Its best guess is accurate
(0.79) and about three times the sampling floor in W1 (0.13 against 0.041);
one sample per person sits at the floor (0.043) and gives up about 0.08 of
accuracy. Even the true probabilities pay exactly this price, so it is a
property of noisy behaviour, not a modelling failure: there is no model
that is both maximally accurate per person and distributionally faithful
when read out as one answer per person. The squared-error regression is the
extreme accuracy-first model (0.792, W1 0.147).

**2. Training on distributions alone trains distributions, not
individuals.** The cell-histogram objective only asks each cell's average
predicted distribution to match the observed histogram. Its samples match
the distribution (W1 0.046) but are no more accurate than the cell
histogram itself (0.680 against 0.677; true probabilities reach 0.717). Mixing
it half-and-half with cross-entropy changes nothing measurable (0.714 and
0.041 against 0.717 and 0.043): cross-entropy is already a proper scoring rule, so a
well-fitted model's average predictions already match the cell
distributions. This is a negative result worth knowing: adding a
distribution-matching term to an already calibrated objective bought
nothing here.

**3. Fixing calibration can hurt the distribution.** The MLP trained
without early stopping is over-confident (test cross-entropy 2.00 against
1.78). Temperature scaling, fitted on validation data (T = 2.50), repairs
much of the cross-entropy (1.84), but makes sampled distributions *worse*
(W1 0.060 against 0.043) and samples less accurate (0.681 against 0.713).
The over-fitted network's probabilities are sharp but point in noisy
directions; averaged over a cell they still match the distribution, while
flattening every one of them by the same factor makes the cell
distribution too wide. Calibration of individual probabilities and
fidelity of the aggregate distribution are different targets.

## Unseen condition in each study

| Model | Best guess: accuracy | W1 | One sample: accuracy | W1 | Test cross-entropy |
| --- | --- | --- | --- | --- | --- |
| True probabilities (best possible) | 0.797 ± 0.007 | 0.121 ± 0.011 | 0.716 ± 0.007 | 0.017 ± 0.005 | 1.750 |
| Logistic, cross-entropy | 0.782 ± 0.016 | 0.145 ± 0.037 | 0.705 ± 0.011 | 0.051 ± 0.023 | 1.875 |
| Logistic, half cross-entropy, half histogram | 0.783 ± 0.013 | 0.145 ± 0.034 | 0.708 ± 0.009 | 0.050 ± 0.021 | 1.865 |
| MLP, cross-entropy, early-stopped | 0.768 ± 0.030 | 0.167 ± 0.041 | 0.694 ± 0.022 | 0.074 ± 0.053 | 1.875 |
| MLP, no early stopping or weight decay | 0.736 ± 0.016 | 0.102 ± 0.032 | 0.694 ± 0.015 | 0.078 ± 0.033 | 2.485 |
| The same MLP after temperature scaling | 0.762 ± 0.011 | 0.157 ± 0.017 | 0.673 ± 0.012 | 0.067 ± 0.022 | 1.922 |
| Logistic, cell-histogram objective | 0.753 ± 0.023 | 0.212 ± 0.026 | 0.670 ± 0.015 | 0.059 ± 0.027 | 1.967 |
| Cell histogram (no individual information) | 0.740 ± 0.026 | 0.260 ± 0.026 | 0.657 ± 0.015 | 0.077 ± 0.047 | 1.927 |
| Linear regression, squared error | 0.775 ± 0.029 | 0.166 ± 0.036 | – | – | – |

**4. Generalising to a new condition is the hard part, and flexibility
does not help.** With the condition unseen, the best sampled W1 any model
reaches is 0.050, two and a half times the floor (0.020), and the intervals
widen because each seed has only six unseen conditions. The linear models,
whose condition effects are linear in the attributes as in the true model,
transfer best; the MLP, which could in principle learn the interaction,
transfers worse (W1 0.074 early-stopped, 0.078 over-fitted) with wide seed
to seed variation. This is the stand-in's version of the paper's finding that
generalisation across conditions is where training helps or fails, and a
warning that a held-out-participant score says little about it.

## Checks and independent re-derivations

`validate_training.py` runs 11 known-answer checks in under a second:

- the vectorised accuracy and W1 used here equal `eval_harness.py`'s own
  functions (which use scipy) to 1e-12;
- **re-derivation of sampled accuracy**: the exact expected accuracy
  computed from the probabilities equals the average over 200 sampled
  read-outs (0.7226 against 0.7227, standard error 0.0002); on the results
  above, the true-probability row gives 0.7167 exactly and 0.717 from
  one sample per person;
- the median read-out minimises expected absolute error (brute force over
  all seven answers);
- gradients of all three softmax objectives and of the MLP match finite
  differences;
- cross-entropy recovers a well-specified model's probabilities (mean
  error 0.007), temperature scaling recovers a known temperature of 2
  (2.04), and the histogram objective reproduces each cell's histogram.

## What this does not show

- Anything about language models. A fine-tuned LLM has a far richer input
  (text personas and conditions) and its own failure modes; these results
  set expectations for the metrics, not for the model.
- Real behaviour. The simulated studies are generated by an ordered-logit
  model close to the models being fitted, which is the friendliest case.
- A DPO arm. The spec's preference-optimisation comparison needs a
  generative model and is not attempted.

The next experiment is in the spec: SFT a small open model on a SOCSCI210
subsample (free Colab GPU) and place its best-guess and sampled read-outs
on the same axes, with the harness floor drawn on every chart.

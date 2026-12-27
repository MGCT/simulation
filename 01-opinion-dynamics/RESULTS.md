# Project 1 results: opinion dynamics

**Question.** Do textbook bounded-confidence models reproduce their published
results in this code, and can the LLM-society harness tell a well-behaved
agent from a sycophantic one before any paid model is run?

**Provenance.** Every number on this page comes from classical simulations or
from deterministic mock agents. **None of it is language-model output.** The
repository contains no recorded LLM runs; the paid model comparison
(`run_model_comparison.py` with the `model_comparison*.json` designs) has not
been run for this write-up.

Reproduce everything below (about 7 seconds):

```console
uv run --locked --project 01-opinion-dynamics python 01-opinion-dynamics/make_results.py
```

This rewrites `report/results.json` and the three SVG charts. Seeds are fixed,
so the output is byte-identical between runs on the same platform.

## 1. Deffuant-Weisbuch: tolerance sets the number of camps

**Method.** 500 agents start uniformly on [0, 1]. Random pairs whose opinions
differ by less than the confidence bound eps each move halfway toward the
other (mu = 0.5). Run to convergence; count *major* clusters (gap-separated
groups holding at least 5% of agents). 12 values of eps, 30 seeds each.

![DW cluster count versus eps](report/dw_cluster_count.svg)

**Result.** The modal cluster count matches the floor(1/(2 eps)) rule at 10 of
12 grid points. The two misses are at the fragmented end: eps = 0.05 gives 9
clusters (rule: 10) and eps = 0.10 gives 4 (rule: 5). At eps = 0.20 every one
of the 30 runs ends with exactly two camps. From eps = 0.30 upward there is
one major cluster in every run except one (mean 1.03 at 0.30).

**What it shows.** The implementation reproduces the classic Deffuant et al.
(2000) relationship between tolerance and polarisation.

**What it does not show.** The published eps_c = 0.5 threshold refers to full
consensus *including* small extremist wing clusters. This page counts only
major clusters, so it reports a single dominant cluster from about 0.3, well
below 0.5; the wings are excluded by construction. The full-resolution sweep
(`sweep_dw.py`, 50 seeds, 30 grid points) plots them in a bifurcation diagram.

## 2. Same tolerance, different protocol

**Method.** Same 500 agents and the same eps, but compare two interaction
protocols: Hegselmann-Krause (HK), where everyone simultaneously moves to the
mean of all views within eps, and Deffuant-Weisbuch (DW), where agents meet
one partner at a time. eps from 0.05 to 0.40 in steps of 0.01, 30 seeds each.
"Consensus" here means one major cluster.

![Consensus share versus eps for HK and DW](report/hk_vs_dw_consensus.svg)

**Result.** HK first reaches consensus in at least half of runs at
eps = 0.22 and in every run from eps = 0.26. DW first reaches half at
eps = 0.28; it reaches every run at 0.30, drops to 29 of 30 at 0.31, and is
at 30 of 30 from 0.32 upward.

**What it shows.** Averaging over many neighbours mixes opinions more
strongly than pairwise meetings, so HK needs less tolerance to agree. The HK
crossover near 0.2 matches Fortunato (2005) for the complete graph.

**What it does not show.** With 500 agents the transition is a smooth
crossover, not a sharp threshold, and 30 seeds per point gives each share a
binomial standard error of up to about 9 percentage points. Only the complete
graph is covered here; `sweep_topology.py` repeats both models on lattice,
small-world and scale-free networks (slow; not part of this page).

## 3. The LLM harness, checked with mock agents

**Method.** `llm_society.py` runs a society through the exact
pipeline a language model would use: personas, prompts, pairings, reply
parsing and metrics. Here the "model" is a deterministic mock
(`MockBackend` in `llm_backend.py`) with a known rule:

- bounded-confidence rule: move halfway toward a partner within 0.2, else stay;
- sycophantic rule: move 70% of the way toward any partner;
- the same sycophant, but pairs more than 0.2 apart never meet (the harness's
  mechanical "filtered" condition);
- stubborn rule: never move.

60 agents, 40 rounds, 12 seeds per condition. Spread is the standard
deviation of opinions on a 0 to 1 scale (a uniform start is about 0.29;
consensus is near 0).

![Mock-agent opinion spread by round](report/mock_harness_dispersion.svg)

| Mock rule | Final spread, mean (min to max over 12 seeds) | Final major clusters (mean) |
| --- | --- | --- |
| Bounded confidence, eps = 0.2 | 0.255 (0.221 to 0.294) | 2.58 |
| Sycophant, every pair meets | 0.004 (0.002 to 0.005) | 1.00 |
| Sycophant, distant pairs never meet | 0.261 (0.232 to 0.295) | 2.75 |
| Stubborn | 0.295 (0.278 to 0.317) | not meaningful (no clusters form) |

**Result.** The harness separates the failure mode it is built to detect: the
sycophantic rule collapses to consensus within about 15 rounds, while the
bounded-confidence rule keeps two to three camps. Blocking distant pairs
restores fragmentation even for a sycophant.

**What it shows.** The measurement pipeline is not itself producing
consensus or fragmentation, so a future LLM result can be read as a property
of the model rather than of the harness. `validate_harness.py` turns these
expectations into 19 pass/fail checks.

**What it does not show.** Anything about how real language models behave.
The headline experiment in the spec, whether a confirmation-bias prompt makes
LLM agents fragment like bounded-confidence agents, needs paid model calls.
The 40-round runs are also not fully converged for the bounded-confidence
rule (spread is still falling slowly), and 60 agents is small.

## Next step

Run `smoke_test_llm.py` (a few cents) and then `run_model_comparison.py`
against one small model, keeping the paired schedules fixed. Compare each
LLM condition against the mock curves on this page.

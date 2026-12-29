# Results index

Every result below runs offline, from fixed seeds, with no API calls and no
GPU. **None of these numbers is language-model output.** They come from
classical simulations, deterministic mock agents, simulated respondents,
toy policies and small models trained on a CPU; each page says which.

## What each project established, and what comes next

"Established" means shown on simulated data with a known answer. "Not
established offline" is what the simulated setting cannot tell us. The
next experiment is the single cheapest run that would test the main
offline conclusion on real data or a real model; costs are rough
estimates, so check current provider pricing before spending anything.

| Project | Established offline | Not established offline | Next experiment (rough cost) | Result that would change the conclusion |
| --- | --- | --- | --- | --- |
| [01 Opinion dynamics](01-opinion-dynamics/RESULTS.md) | Deffuant-Weisbuch cluster counts match floor(1/(2 eps)) at 10 of 12 tolerances; Hegselmann-Krause reaches consensus in every run from eps 0.26, Deffuant-Weisbuch only from 0.30. The LLM harness separates a sycophantic mock (final spread 0.004) from a bounded-confidence one (0.255). | Whether LLM agents behave like either mock. | The harness's smoke test, then the paired model comparison with one small model (a few dollars of API calls). | LLM agents ending near the bounded-confidence spread (about 0.25) rather than collapsing towards 0.004 would undercut the expected "LLM societies over-converge" failure. |
| [02 DPO (toy)](02-dpo-finetune/RESULTS.md) | Lower beta moves the policy further (KL 0.01 to 1.63); a length-biased judge adds length and overstates the win rate by up to 7.3 points; with 4 pairs per prompt beta stops acting as a tether. | Any of this in a real language model. | DPO on a 1.5B model with a length-controlled and an uncontrolled judge (free Colab GPU, or about ten dollars of GPU time). | No length growth under the uncontrolled judge, or a judge win-rate gain that survives length control, would mean the toy's mechanism does not dominate at real scale. |
| [03 Calibration](03-bayesian-calibration/RESULTS.md), [full Bayes](03-bayesian-calibration/MCMC_RESULTS.md) | Partial pooling predicts best (RPS 0.169 against 0.178) and is calibrated. Full Bayes (NumPy HMC) changes nothing with 500 respondents (RPS 0.1690 against 0.1689) but matters with 20: 80% prediction sets cover 0.598 with the cheap estimator, 0.722 with full Bayes. With rarely rated, extreme contexts the cheap estimator put one context effect at 13.7 (truth 4.4) while barely changing predictions. | Real ratings, whose response styles and drift the simulation lacks. | Fit both estimators to a public ratings set such as MovieLens 100K, last-rating-per-user holdout (free, CPU minutes; check the licence). | 80% sets missing by more than 5 points on real data would mean the model, not the inference, is the weak link. |
| [04 Persona fidelity](04-persona-fidelity-eval/RESULTS.md), [baselines](04-persona-fidelity-eval/BASELINES.md) | Each metric responds to its own injected distortion. Among non-LLM generators, marginal metrics miss structure collapse; the structure slope misses an over-confident stereotype generator (1.12) that the correlation-matrix error (1.07) and gradient size ratio (2.60) catch; a Gaussian copula reaches slope 0.90 against 0.99 for real data. | How any LLM respondent scores. | The GSS silicon sample at k = 0 with one small model (local GSS file; a few dollars of API calls), scored on the baseline ladder. | An LLM scoring better than the copula on structure and gradients would make LLM respondents worth their cost; scoring like the stereotype would confirm the reported failure. |
| 05 Interview twin | Nothing: not buildable offline. | Everything; it needs consenting participants and a two-week retest. | About 20 consenting participants, interview plus survey, retest after two weeks (participant time, ethics review). | Twin accuracy near the participants' own test-retest consistency would support interview-conditioned twins; far below it would not. |
| [06 Behaviour fine-tune](06-behavior-finetune/RESULTS.md) | With small CPU models (not an LLM): every reasonable model's best guess is accurate (0.793 for logistic regression) but far from the true distribution (W1 0.133); one sample per person reaches the sampling floor (0.043 against 0.041) at accuracy 0.717, as the true probabilities do. On an unseen condition the best sampled W1 is 0.050 against a floor of 0.020, and the MLP transfers worse (0.074). | Whether a fine-tuned language model sits on the same frontier. | SFT of a 1.5B model on a SOCSCI210 subsample with the condition split (free Colab GPU, a few sessions). | A fine-tuned model whose sampled read-out beats the logistic stand-in on unseen conditions (W1 below 0.050) would show that language adds information the small models lack. |
| [07 Small World](07-simulation-world/) | A playable teaching town with seven guided lessons; validated by tests and a browser check, not an experiment ([VALIDATION.md](07-simulation-world/VALIDATION.md)). Lesson 7 runs project 01's Deffuant-Weisbuch rule (susceptibility 0.5, random encounters) with six residents: at tolerance 0.15 the town ends in three or four camps and at 0.5 in one, in each of 40 seeds. That is an illustration of 01's direction, not a test of its floor(1/(2 eps)) rule. | Whether learners learn from it. | A small think-aloud session with a few learners using lesson 7 (no cost beyond time). | Learners unable to predict camp counts from tolerance after the lesson would mean the lesson does not teach what 01 shows. |

## Reproduce

```console
./check_all.sh python     # every validator (about 25 seconds after the first sync)
./check_all.sh results    # regenerate every report/*results.json and chart, then compare
```

`./check_all.sh results` fails if any number differs from the committed copy
by more than 0.002 (last-digit round-off differs between platforms). The
exception is 03's full-Bayes file: MCMC chains on another platform are
different but equally valid draws, so that file is compared within Monte
Carlo error (0.02, or 5% of the value) and per-chain diagnostics are not
compared; see its page. The
two parallel results scripts (03's full-Bayes page and 06) take about a
minute each with four cores. Each project's page also gives its single
command.

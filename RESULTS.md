# Results index

Every result below runs offline, from fixed seeds, in under a minute, with
no API calls. **None of these numbers is language-model output.** They come
from classical simulations, deterministic mock agents, simulated
respondents or toy policies; each page says which.

| Project | Headline | Main caveat | Page |
| --- | --- | --- | --- |
| 01 Opinion dynamics | Deffuant-Weisbuch cluster counts match floor(1/(2 eps)) at 10 of 12 tolerance values; Hegselmann-Krause reaches consensus at lower tolerance (all runs from eps 0.26) than Deffuant-Weisbuch (0.30 to 0.32). The LLM harness separates a sycophantic mock (spread 0.004) from a bounded-confidence one (0.255). | 30 seeds per point; consensus counts major clusters only; mock agents, not LLMs. | [01-opinion-dynamics/RESULTS.md](01-opinion-dynamics/RESULTS.md) |
| 02 DPO (toy) | Lower beta moves the policy further (KL 0.01 to 1.63); a length-biased judge adds about 0.5 sd of length and overstates the win rate by up to 7.3 points; with 4 pairs per prompt, beta stops acting as a tether. | Tabular toy policy with an invented judge; no language model. | [02-dpo-finetune/RESULTS.md](02-dpo-finetune/RESULTS.md) |
| 03 Calibration | Partial pooling has the lowest ranked probability score in 5 of 5 panels (0.169 vs 0.178) and is calibrated; no pooling covers 71% for stated 80% sets until wrapped in split conformal prediction (81%). | Simulated panels from the fitted model family; empirical Bayes, not MCMC. | [03-bayesian-calibration/RESULTS.md](03-bayesian-calibration/RESULTS.md) |
| 04 Persona fidelity | Each distortion metric responds to its own injected distortion, with documented cross-talk; a demographics-only predictor collapses correlation structure (slope 0.32) and recovers it with real answers (0.77 at k = 16). | Simulated respondents and a regression stand-in; no GSS data, no LLM. | [04-persona-fidelity-eval/RESULTS.md](04-persona-fidelity-eval/RESULTS.md) |
| 06 Behaviour fine-tune | Harness self-test: a mean predictor wins on accuracy (0.820 vs 0.746) and loses on distribution (W1 0.180 vs 0.000). | Synthetic self-test only; fine-tuning not started. | [06-behavior-finetune/README.md](06-behavior-finetune/README.md) |

Not covered: 05 (not built; needs consenting participants and a two-week
retest gap) and 07 (an interactive teaching world, validated by tests and a
browser check rather than an experiment; see its
[VALIDATION.md](07-simulation-world/VALIDATION.md)).

## Reproduce

```console
./check_all.sh results
```

regenerates every `report/results.json` and chart and fails if any number
differs from the committed copy by more than 0.002 (last-digit round-off
differs between platforms). Each project's page also
gives its single command.

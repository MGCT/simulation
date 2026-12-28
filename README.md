# Human Simulation Learning

A collection of small, reproducible projects for learning how computational
models represent human opinions, preferences and behaviour: classical
agent-based models, LLM-agent harnesses, survey-fidelity metrics,
calibrated individual prediction, preference optimisation and an
interactive simulated town.

Each project is self-contained, with its own dependencies, spec and checks.
Everything in the repository runs offline; experiments that would call a
paid model API are present as code and designs but have not been run for
the published results. See [RESULTS.md](RESULTS.md) for all results in one
place.

## Projects

| Project | What it is | Status | One-line finding |
| --- | --- | --- | --- |
| [01 Opinion dynamics](01-opinion-dynamics/) | DeGroot, Friedkin-Johnsen, Deffuant-Weisbuch and Hegselmann-Krause models; an LLM-society harness on the same protocol | Classical models and harness built and tested; paid LLM runs not done | Tolerance sets the number of camps as floor(1/(2 eps)); averaging over many neighbours reaches consensus at lower tolerance than pairwise meetings ([results](01-opinion-dynamics/RESULTS.md)) |
| [02 DPO fine-tune](02-dpo-finetune/) | Preference optimisation | Offline toy built (tabular policy); GPU fine-tune not built | A length-biased judge makes policies longer and overstates their gain; with few pairs, beta stops limiting drift ([results](02-dpo-finetune/RESULTS.md)) |
| [03 Calibrated prediction](03-bayesian-calibration/) | Partial pooling for sparse ordinal ratings, with coverage and conformal checks, and full Bayes with a NumPy HMC sampler | Built on simulated panels, including MCMC; real-data phase not built | Partial pooling predicts best and is calibrated; full Bayes changes nothing with 500 respondents but repairs overconfident intervals with 20 (80% sets cover 0.598 vs 0.722) ([results](03-bayesian-calibration/RESULTS.md), [full Bayes](03-bayesian-calibration/MCMC_RESULTS.md)) |
| [04 Persona fidelity](04-persona-fidelity-eval/) | Metrics for how synthetic survey respondents differ from real ones, and non-LLM baseline generators | Harness and baseline ladder built on simulated populations; GSS data and LLM runs not included | Marginal metrics miss structure collapse; sign agreement and the structure slope miss an exaggerating stereotype generator that the gradient size ratio (2.60) catches ([results](04-persona-fidelity-eval/RESULTS.md), [baselines](04-persona-fidelity-eval/BASELINES.md)) |
| [05 Interview twin](05-interview-twin/) | Interview-conditioned digital twins scored against test-retest consistency | Not built (needs consenting participants and a two-week retest gap) | — |
| [06 Behaviour fine-tune](06-behavior-finetune/) | Distributional evaluation for behaviour-prediction models, with small CPU-trained stand-in models | Harness and small NumPy models trained on simulated data; no language model fine-tuned | Best guesses are accurate but distributionally wrong (W1 0.133); one sample per person reaches the floor (0.043) at lower accuracy, as the true probabilities do ([results](06-behavior-finetune/RESULTS.md)) |
| [07 Small World](07-simulation-world/) | Browser-based isometric town: an open exploratory world and seven guided lessons (the seventh lets learners run project 01's bounded-confidence rule in the town), with an optional local model-policy server | Playable; 68 engine and 32 UI tests | Teaching tool rather than an experiment; see its [validation notes](07-simulation-world/VALIDATION.md) |

## Run everything

Requirements: [`uv`](https://docs.astral.sh/uv/) for the Python projects
(it installs Python 3.12+ as needed) and Node.js 22.12+ with npm for Small
World.

```console
./check_all.sh            # all Python validators, then Small World build + tests
./check_all.sh python     # Python validators only (about 25 seconds after first sync)
./check_all.sh results    # regenerate every results page and check the numbers match (tolerance 0.002)
```

| Check | Command | What it verifies |
| --- | --- | --- |
| 01 warm-ups | `uv run --locked --project 01-opinion-dynamics python 01-opinion-dynamics/validate_warmups.py` | DeGroot and Friedkin-Johnsen match analytic solutions (6 checks) |
| 01 harness | `uv run --locked --project 01-opinion-dynamics python 01-opinion-dynamics/validate_harness.py` | Prompting, parsing, scheduling, metrics and mock-agent controls (19 checks) |
| 01 comparison | `uv run --locked --project 01-opinion-dynamics python 01-opinion-dynamics/validate_model_comparison.py` | Paired schedules, scale reversal, solo controls and group protocols (24 checks) |
| 02 toy DPO | `uv run --locked --project 02-dpo-finetune python 02-dpo-finetune/validate_dpo.py` | Gradients, closed-form optimum, beta and length effects (12 checks) |
| 03 calibration | `uv run --locked --project 03-bayesian-calibration python 03-bayesian-calibration/validate_calibration.py` | Scoring code, parameter recovery and estimator ordering (14 checks) |
| 03 full Bayes | `uv run --locked --project 03-bayesian-calibration python 03-bayesian-calibration/validate_mcmc.py` | HMC sampler, R-hat and ESS against known answers; model gradient, posterior and empirical-Bayes optimum (19 checks) |
| 04 metrics | `uv run --locked --project 04-persona-fidelity-eval python 04-persona-fidelity-eval/validate_metrics.py` | Split-half floor and injected-distortion detection (8 checks) |
| 04 baselines | `uv run --locked --project 04-persona-fidelity-eval python 04-persona-fidelity-eval/validate_baselines.py` | Simulated population design and closed forms for the generators (11 checks) |
| 06 harness | `uv run --locked --project 06-behavior-finetune python 06-behavior-finetune/eval_harness.py` | Reproduces the accuracy-versus-distribution trade-off |
| 06 training | `uv run --locked --project 06-behavior-finetune python 06-behavior-finetune/validate_training.py` | Scoring matches the harness; gradients, temperature scaling and objectives recover known answers (11 checks) |
| 07 Small World | `cd 07-simulation-world && npm ci && npm run check` | Production build, 68 Node tests and 32 UI tests |

CI runs the same commands on every pull request.

To play with Small World:

```console
cd 07-simulation-world
npm ci
npm run dev
```

## API credentials and paid experiments

No API key is stored in the repository and none is needed for anything
above. Networked experiments (01's model comparison, 04's silicon sample,
07's optional model policy) use an OpenAI-compatible endpoint and read the
key from an environment variable, usually `TOGETHER_API_KEY`; see
`.env.example`. Run the cheap diagnostic before any larger experiment:

```console
uv run --locked --project 01-opinion-dynamics python 01-opinion-dynamics/smoke_test_llm.py --model MODEL_ID --n 12 --rounds 5
```

This makes paid API calls. Review the model, call count and provider
pricing first. Raw outputs of such runs are written to ignored `results/`
and `figures/` directories; the committed `report/` directories contain only
the offline results described in [RESULTS.md](RESULTS.md).

## Data

Raw datasets are deliberately not committed. Project 4 expects a locally
obtained GSS 2022 Stata file at
`04-persona-fidelity-eval/data/2022/GSS2022.dta`; `build_extract.py` creates
the ignored Parquet extract. Check the data provider's access and licence
terms before downloading or redistributing any source data. Project 5 would
hold interview transcripts and survey responses; those paths are ignored and
must never be committed.

## Publication notes

- Model and provider identifiers are configuration, not endorsements.
- The repository has no open-source licence yet. Public visibility alone
  does not grant reuse rights.

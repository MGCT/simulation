# Human Simulation Learning

Small, reproducible research projects for learning how computational models
represent human opinions, preferences, and behaviour. The repository currently
contains classical agent-based models, LLM-agent experiment harnesses, and
distributional evaluation tools.

This public version intentionally contains source code, project specifications,
safe model configuration, and validation scripts only. Draft articles, private
notes, participant data, third-party datasets, API credentials, and generated
results are excluded.

## Projects

| Directory | What it contains | Status |
| --- | --- | --- |
| `01-opinion-dynamics` | DeGroot, Friedkin-Johnsen, Deffuant-Weisbuch, and Hegselmann-Krause models; LLM society harness; experiment analysis | Working implementation |
| `02-dpo-finetune` | Design for a small-model DPO learning project | Specification |
| `03-bayesian-calibration` | Design for calibrated individual prediction on private data | Specification; data not included |
| `04-persona-fidelity-eval` | Metrics and experiment harness for evaluating synthetic survey respondents | Working implementation; GSS data not included |
| `05-interview-twin` | Privacy-conscious interview, survey, and test-retest scoring prototype | Early prototype; participant data never tracked |
| `06-behavior-finetune` | Distributional evaluation harness for a future SOCSCI210 fine-tuning project | Evaluation harness implemented |
| `07-simulation-world` | Exploratory world with resources, commitments, rumours and scheduled interventions; six guided lessons; paired experiments, CLI and optional lesson model policy | Local playable implementation; see its validation notes |

Each Python project keeps its own `pyproject.toml` and, where implemented, `uv.lock`.
This makes dependencies and experiments independent while keeping the learning
programme in one repository.

## Requirements

For the exploratory world and guided lessons, see [Small World setup](07-simulation-world/README.md) and the [current handoff](07-simulation-world/HANDOFF.md).
It runs independently with Node.js and npm:

```console
cd 07-simulation-world
npm ci
npm run dev
```

The research projects below use Python:

- Python 3.12 or newer
- [`uv`](https://docs.astral.sh/uv/) for locked environments

Create an environment for a project from the repository root:

```console
uv sync --project 01-opinion-dynamics --locked
```

Repeat with `04-persona-fidelity-eval` or `06-behavior-finetune` when working
on those projects.

## Validation and tests

The tests are executable validation scripts rather than a single pytest suite.
All of the following are deterministic, offline, and make no paid API calls.

| Command | What it verifies |
| --- | --- |
| `uv run --project 01-opinion-dynamics python 01-opinion-dynamics/validate_warmups.py` | DeGroot and Friedkin-Johnsen simulations match analytic solutions |
| `uv run --project 01-opinion-dynamics python 01-opinion-dynamics/validate_harness.py` | Prompting, parsing, scheduling, metrics, and mock-agent controls behave as intended |
| `uv run --project 01-opinion-dynamics python 01-opinion-dynamics/validate_model_comparison.py` | Paired schedules, scale reversal, solo controls, group protocols, and reference trajectories |
| `uv run --project 04-persona-fidelity-eval python 04-persona-fidelity-eval/validate_metrics.py` | Metrics have a low split-half floor and detect deliberately injected distortions |
| `uv run --project 06-behavior-finetune python 06-behavior-finetune/eval_harness.py` | The evaluation reproduces the accuracy-versus-distribution trade-off |

For a syntax-only check across the repository:

```console
python -m compileall -q 01-opinion-dynamics 04-persona-fidelity-eval 05-interview-twin 06-behavior-finetune
```

## API credentials and paid experiments

No API key is stored in the repository. Networked experiments use an
OpenAI-compatible endpoint and read the key from an environment variable,
usually `TOGETHER_API_KEY`. Copy `.env.example` only as a reference; the code
expects the variable to be set in the current shell.

PowerShell:

```powershell
$env:TOGETHER_API_KEY = "your-key"
```

POSIX shells:

```bash
export TOGETHER_API_KEY="your-key"
```

Run the cheap diagnostic before any larger experiment:

```console
uv run --project 01-opinion-dynamics python 01-opinion-dynamics/smoke_test_llm.py --model MODEL_ID --n 12 --rounds 5
```

This command makes paid API calls. Review the selected model, call count, and
provider pricing first. Generated outputs are written to ignored `results/`
and `figures/` directories.

## Data

Raw datasets are deliberately not committed. Project 4 expects a locally
obtained GSS 2022 Stata file at
`04-persona-fidelity-eval/data/2022/GSS2022.dta`; run `build_extract.py` to
create the ignored Parquet extract. Check the data provider's current access
and licence terms before downloading or redistributing any source data.

Project 5 can contain interview transcripts and survey responses. Those paths
are explicitly ignored, but contributors should still use encrypted local
storage and inspect `git status` before every commit.

## Publication notes

- Model and provider identifiers are configuration, not endorsements.
- Experiment results are not included in this initial public release.
- The repository currently has no open-source licence. Public visibility alone
  does not grant reuse rights; add a licence only after choosing the intended
  terms.

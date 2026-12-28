# 01 · Opinion dynamics

Classical opinion-dynamics models (DeGroot, Friedkin-Johnsen,
Deffuant-Weisbuch, Hegselmann-Krause) implemented in NumPy and checked
against known answers, plus a harness that runs the same pairwise protocol
with language-model agents.

- **Results:** [RESULTS.md](RESULTS.md). The tolerance-versus-camps rule and
  the HK/DW consensus thresholds reproduce; the LLM harness separates a
  sycophantic mock agent from a bounded-confidence one. No LLM output is
  included.
- **Design and background:** [SPEC.md](SPEC.md).
- **Try it by hand:** lesson 7 of [Small World](../07-simulation-world/) runs the
  Deffuant-Weisbuch rule with six town residents, so you can change the
  tolerance and watch camps form. It illustrates the direction of the result
  above; six residents cannot test the floor(1/(2 eps)) rule.

## Run

From the repository root:

```console
uv sync --project 01-opinion-dynamics --locked
uv run --locked --project 01-opinion-dynamics python 01-opinion-dynamics/make_results.py      # results page (~7 s)
uv run --locked --project 01-opinion-dynamics python 01-opinion-dynamics/validate_warmups.py   # 6 checks
uv run --locked --project 01-opinion-dynamics python 01-opinion-dynamics/validate_harness.py   # 19 checks
uv run --locked --project 01-opinion-dynamics python 01-opinion-dynamics/validate_model_comparison.py  # 24 checks
```

Full-resolution sweeps write PNGs to the ignored `figures/` directory:
`sweep_dw.py` (about a minute), `sweep_hk.py` and `sweep_topology.py` (several
minutes each).

## Files

| File | Role |
| --- | --- |
| `models.py`, `metrics.py` | Classical models and outcome metrics |
| `sweep_*.py` | Parameter sweeps with known-answer spot checks |
| `llm_backend.py`, `llm_society.py` | Prompting, parsing and the society runner; `MockBackend` for offline checks |
| `run_model_comparison.py`, `model_comparison*.json` | Paired multi-model experiment designs (paid API; not run here) |
| `smoke_test_llm.py`, `preflight_model_config.py` | Cheap checks before a paid run |
| `make_results.py`, `report/` | Results page generator and its outputs |

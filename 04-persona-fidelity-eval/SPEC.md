# Project 4 — Persona Fidelity: a Distributional Evaluation Harness for Synthetic Respondents

status: 🟢 working implementation — metrics, GSS extract, silicon-sample runner and conditioning analysis; GSS data and results not included
created: 2026-08-02
depends on: Project 1 (reuses `llm_backend.py`, `llm_society.py`, and the grid harness)
pairs with: the writeup of Project 1 (this project produces its "limitations, tested" section)

---

## The one-sentence goal

Build a small, reusable evaluation harness that measures the three documented
distortions of LLM synthetic respondents — positivity bias, collapsed
correlational structure, and demographic misalignment — then use it to test
the one intervention the literature says should help: conditioning on
response history instead of demographic personas.

This is the cheapest project in the track (no training, modest API spend) and
the one with the clearest claim to originality: papers report these
distortions; almost nobody ships a *harness* you can point at your own
synthetic panel.

## Why this project, why now

The literature on synthetic respondents converges on one
methodological point: synthetic-respondent errors are invisible at the
single-answer level and live in the *joint structure* — which answers
co-occur within a person, how spread the distribution is, whether
demographic–attitude links survive. Project 1 already built an LLM society on
demographic personas; this project measures exactly what that conditioning
choice cost, on ground-truth data where the right answer is known.

---

## Part A — Background: the three distortions, made operational

Each distortion from the taste paper (arXiv:2606.30085) becomes one concrete
metric in the harness. That translation *is* the learning content.

### A1. Positivity bias → marginal calibration

Per item, compare synthetic vs real "agree/like/participate" rates.
Metrics: mean signed shift per item (the bias), plus Wasserstein distance per
item's full response distribution (the EMNLP paper's metric, §4 of the
summary — bootstrap the real data to get the noise floor before claiming any
gap is real).

### A2. Collapsed correlational structure → inter-item structure preservation

The real signal in taste/attitude surveys is which answers co-occur *within a
person*. Operationalize:
- Compute the item×item polychoric (or Spearman, simpler) correlation matrix
  for real respondents and for synthetic respondents.
- Report: (a) Frobenius/elementwise comparison of the two matrices,
  (b) congruence of the first 2–3 principal components (does the "omnivore
  axis" survive?), (c) a scatter of real vs synthetic pairwise correlations —
  the collapse shows up as the cloud flattening toward zero (or toward a
  stylized caricature).

### A3. Demographic misalignment → coefficient recovery

Regress each attitude item on demographics (age, education, gender, …) in
real data and in synthetic data; compare coefficients. The paper's finding
was *direction-inconsistent* distortion, so report per-coefficient sign
agreement and magnitude ratio, not one summary number.

### A4. The intervention under test: conditioning depth

Three conditioning levels per simulated respondent, straight from the
conditioning-data hierarchy (summary §6.1):
1. **Demographics only** (Project 1's current setup — the floor).
2. **Demographics + k of the person's real answers to *other* items**,
   presented as raw Q/A dialogue history (the SOEP paper's winning format).
   Sweep k ∈ {0, 5, 15, 40} to reproduce the diminishing-returns curve.
3. **Persona paragraph summarizing those same k answers** — the summary-vs-raw
   contrast that papers 3 and 5b disagree about (summary §5). Same
   information, different format: this isolates the format effect.

Held-out design: predicted items are always disjoint from conditioning items.

## Part B — Data (decision needed, one of)

- **Default: GSS cross-section extract** (gssdataexplorer.norc.org; free).
  Pick ~40–60 attitude items with decent inter-item correlation (confidence
  in institutions, tolerance items, gender-role items) + demographics.
  Subsample ~300–500 real respondents; 300 × 60 items × 3 conditions × 1
  sample each is ~54k short completions — a few dollars with a small model,
  tens with a frontier model. Run both; the model contrast is free insight.
- **Alternative: OpinionQA / ATP waves** (Pew, via the OpinionQA release) if
  GSS licensing friction bites.
- **Out of scope:** SPPA itself (restricted access) — we're reproducing the
  *phenomenon*, not the paper.

**Attribution.** The question wordings in `items_meta.csv` are taken from the
General Social Survey (GSS), conducted by NORC at the University of Chicago.
They are reproduced here for research and teaching use, with credit to the GSS
and NORC; no respondent-level GSS data is included in this repository.

## Part C — The build, in phases

### Phase 0 — Data + harness skeleton (1 session)
Download, select items, build the respondent table. Define the
conditioning/held-out item split. Write the metric functions (A1–A3) against
*real vs real split-half* data first — the metrics must read ≈0 distortion on
a self-comparison before they're trusted on synthetic data.

### Phase 1 — Silicon sample at level 1 (1–2 sessions)
Demographic-persona conditioning, full item battery, 1 sample per
respondent×item (add repeats later if variance demands). Run the three
distortion metrics. Expected result: reproduce all three distortions.
Deliverable: the three headline figures (bias per item; correlation-scatter
collapse; coefficient recovery).

### Phase 2 — The conditioning sweep (1–2 sessions)
Levels 2–3, k-sweep. The money chart: **x = conditioning depth k, three
lines = the three distortion metrics**, raw-history vs summary as solid vs
dashed. This chart answers the question the whole project exists for: does
richer conditioning fix marginal bias only, or does it restore *structure*?

### Phase 3 — Point it at Project 1 (1 session)
Project 1's agents have no ground-truth humans, but two harness metrics still
apply: positivity/extremity of expressed opinions vs the calibrated
distributions Project 1 seeds, and inter-agent opinion-structure before vs
after interaction. Write the "limitations, tested" section of the Project 1
writeup from this.

### Phase 4 — Write-up (1 session)
Structure: distortion catalogue → harness → replication at level 1 → what
conditioning depth buys → implications for synthetic-panel claims. This is
the most publishable/bloggable artifact in the track — practitioners
currently take "synthetic respondents work" on vendor slides.

## Part D — Validation criteria ("how I know it worked")

- Metrics pass the split-half sanity check on real data (≈0 distortion).
- Phase 1 reproduces at least 2 of the 3 published distortions with the
  expected sign (if it doesn't, that's a finding — investigate model choice
  before doubting the papers).
- The k-sweep produces a stable, interpretable curve (bootstrap CIs over
  respondents, not a single noisy line).
- One decision-relevant sentence at the end: "at what conditioning depth, if
  any, would I trust this synthetic panel for {means / segmentation /
  driver analysis}?" — three different answers expected.

## Part E — Reading list

1. Argyle et al. 2023, "Out of One, Many" — the original silicon-sampling method being stress-tested
2. Bisbee et al. 2024, "Synthetic Replacements for Human Survey Data?" (Political Analysis) — the earlier distortion catalogue, worth contrasting
3. Santurkar et al. 2023, OpinionQA — steerability metrics + candidate data
4. EMNLP SOCRATES paper §3.2 — the Wasserstein-with-bootstrap-floor recipe to copy exactly

## Effort & cost estimate

~5–7 sessions. API cost $10–40 depending on model mix. No GPU. Highest
insight-per-hour in the track; recommended **next project** after Project 1's
writeup.

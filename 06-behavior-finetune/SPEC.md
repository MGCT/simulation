# Project 6 — Fine-Tuning a Small Model for Human Behavior Prediction (SOCSCI210)

status: 🟡 Phase 0 evaluation harness and a CPU small-model stand-in (NumPy models trained on simulated behaviour data; RESULTS.md) implemented; language-model fine-tuning not started (deliberately sequenced after Project 2)
created: 2026-08-02
depends on: Project 2 (all TRL/LoRA/Colab tooling and eval habits carry over)
source paper: Kolluri et al., EMNLP 2025 (ACL Anthology 2025.emnlp-main.1530); data/models/code at stanfordhci.github.io/socrates

---

## The one-sentence goal

Point Project 2's fine-tuning machinery at real human behavioral data: SFT a
small model on a slice of SOCSCI210 and reproduce the paper's two headline
phenomena at hobby scale — (1) fine-tuning improves *distributional
alignment* on unseen conditions dramatically more than on unseen studies, and
(2) SFT and DPO optimize different objectives (distributions vs individuals).

Project 2 teaches post-training mechanics on generic preference data; this
project makes it *about human simulation*, converting the track's two
threads (simulation + post-training) into one artifact. It is also the
hands-on companion to the EMNLP paper the way Project 2 is to the DPO paper.

## Part A — Background: what transfers from Project 2 and what's new

**Transfers unchanged:** Colab + TRL + PEFT/QLoRA stack, 1 epoch discipline,
evals-before-training habit, the judge/eval harness instincts.

**New ideas this project exists to teach:**

1. **The task format.** Each training row is
   `(persona demographics, condition text, outcome question) → response`,
   where the response is an ordinal/binary answer — not a free-text
   completion. Fine-tuning for a *token that encodes a number* is a
   different regime from tuning chat style: loss mass sits on 1–2 tokens,
   so data volume and label distribution matter more than sequence quality.
2. **Distributional evaluation.** Per (condition, outcome) cell: Wasserstein
   distance between predicted and true response distributions, standardized
   to [0,1], with a bootstrap "empirical best" floor and a uniform-guess
   ceiling. Build this exactly as §3.2 of the paper — it's ~50 lines and is
   the piece of infrastructure this project leaves behind (shared with
   Project 4).
3. **The accuracy–distribution tension.** A model that always predicts the
   cell mean scores well on accuracy and terribly on distribution; honest
   spread costs per-item accuracy. Seeing both metrics move in opposite
   directions on your own run is the lesson.
4. **Sampling as part of the model.** Getting a *distribution* out of the
   fine-tuned model means sampling at t≈1 across the cell's personas —
   temperature and sampling strategy become modeling choices, not
   inference details.

## Part B — Scaling the paper down (decisions made)

- **Model:** Qwen2.5-1.5B-Instruct (same as Project 2 primary) — the paper
  used 8B/14B; expect smaller gains, same phenomena. Stretch: 7–8B on Colab
  Pro to compare against the released SOCRATES-LLaMA-8B directly.
- **Data:** subsample SOCSCI210 (it's released) to ~100–200k responses from
  ~40–60 train studies + 10 held-out studies. Keep the paper's splits
  reproducible from a seed.
- **Runs (in order):**
  1. Baseline prompting eval of the base model on held-out studies (free).
  2. **SFT** on the subsample → the unseen-study eval (expect modest gains
     at this scale).
  3. **The condition-split run** — pick 5–8 held-out-condition studies,
     train on 75% of conditions, eval on the rest. This is where the paper
     saw +71%; it's the run most likely to give a satisfying result at
     small scale, and it models the real use case (pilot data → screen new
     interventions).
  4. Optional **DPO arm** with contrastive persona pairs (paper §4) to
     reproduce the SFT-vs-DPO objective split.
- **Skip:** reasoning-trace augmentation (needs oracle generation spend;
  the paper found it mixed), demographic-parity analysis unless time allows.

## Part C — The build, in phases

### Phase 0 — Data + eval harness (1–2 sessions)
Download SOCSCI210; explore 3–4 studies end to end by hand (what a persona,
condition, outcome actually look like — this doubles as social-science
literacy). Build the Wasserstein harness with bootstrap floor; validate it on
real-vs-real resamples before any model touches it.

### Phase 1 — Prompting baselines (1 session)
Base model + one frontier model via API on the held-out studies: direct,
and 5-shot. This is the bar to beat and the sanity anchor against Table 2.

### Phase 2 — SFT run (1–2 sessions)
QLoRA SFT, 1 epoch, on the study-level split. Report accuracy + Wasserstein
vs Phase 1, with the floor/ceiling bounds on every chart.

### Phase 3 — Condition-generalization run (1–2 sessions)
The 75/25 condition split. Headline figure: alignment on held-out conditions,
base vs SFT, per study. Success looks like large relative gains even where
Phase 2's unseen-study gains were modest.

### Phase 4 — Optional DPO arm + write-up (1–2 sessions)
If run: show the objective split (DPO best accuracy, SFT best distribution)
in one two-panel chart. Write-up angle: "I reproduced the shape of the
SOCRATES results for ~$15 — what fine-tuning does and doesn't buy for
simulated experiments," closing with the Project 3 connection (this is the
LLM answer to the question hierarchical Bayes answers with pooling).

## Part D — Validation criteria

- Eval harness reproduces the paper's bounds behavior (empirical-best ≪
  uniform-guess) on real data before training.
- Phase 1 baseline lands within shouting distance of the paper's GPT-4o/base
  numbers on comparable metrics (order-of-magnitude sanity, not equality).
- Phase 3 shows condition-generalization gains clearly exceeding Phase 2's
  unseen-study gains — the paper's central practical claim, reproduced.
- Every claimed improvement is reported with the bootstrap floor visible.

## Part E — Reading list

1. EMNLP paper §3–5 + Appx A/D (data construction, prompt templates) — the blueprint
2. stanfordhci.github.io/socrates — data, models, finetuning code (read their code *after* building the harness yourself)
3. Project 2 SPEC Parts A–B — the mechanics prerequisite
4. Santurkar et al. 2023 (OpinionQA) + Suh et al. 2025 (SubPOP) — the distribution-matching lineage

## Effort & cost estimate

~6–8 sessions after Project 2 exists (roughly half of it data/eval work, not
training). Compute: free T4 feasible for 1.5B; ~$10–20 Colab Pro makes it
pleasant. The paper's released models mean every result can be sanity-checked
against a known-good reference — rare luxury; use it.

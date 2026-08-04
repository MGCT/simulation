# Project 2 — DPO Fine-Tune of a Small Open-Weight Model

status: 🔴 not started
created: 2026-07-16
depends on: nothing technical; pairs naturally with writing *Inside the Model* Part 5 (RLHF/DPO)
runs on: Google Colab (free T4 is enough) — avoids the Windows/bitsandbytes friction entirely

---

## The one-sentence goal

Take a small instruct model (1–3B), fine-tune it with DPO (LoRA) on a few
thousand public preference pairs, and honestly evaluate whether it got better
— including catching yourself if the "improvement" is just verbosity.

This is the "published work in post-training/RLHF... you can train models,
write evals" skill from the Listen JD, at learning scale. The point is not to
produce a good model — it's to have *done* post-training rather than read
about it, and to experience its failure modes firsthand.

## Two corrections to earlier assumptions

1. **You don't need your own data.** Public preference datasets exist at
   exactly the right scale (see Part C).
2. **You don't need an SFT stage.** Starting from an *instruct* checkpoint
   means the SFT work is pre-done — DPO adjusts relative preferences on an
   already-competent model. (Running DPO on a raw base model produces
   incoherence; this is itself one of the lessons.)

---

## Part A — Background theory (read this to learn, before building)

### A1. The classic RLHF pipeline (what DPO replaced)

From InstructGPT (Ouyang et al. 2022) and Anthropic's HH work (Bai et al.
2022), three stages:

1. **SFT** — supervised fine-tune a pretrained model on (prompt → good
   response) demonstrations → π_SFT.
2. **Reward model** — collect preference pairs (same prompt; response A
   preferred over B) and train a scalar reward `r(x, y)` with the
   **Bradley–Terry** objective:
   `P(y_w ≻ y_l) = σ(r(x, y_w) − r(x, y_l))`
   — maximise the log-sigmoid of the reward gap between chosen and rejected.
3. **PPO with a KL penalty** — RL-optimise the policy to maximise
   `r(x, y) − β·KL(π ‖ π_ref)`. The KL term stops the policy drifting from
   the reference into reward-hacked gibberish.

Pain points: three or four models in memory at once, PPO instability, heavy
hyperparameter sensitivity, an online generation loop. These motivated DPO.

### A2. DPO (Rafailov et al. 2023) — the collapse into one loss

**Core insight:** the KL-constrained RLHF objective has a closed-form optimal
policy, and you can invert it — the reward is expressible purely in terms of
the policy and the reference:

```
r(x, y) = β · log[ π_θ(y|x) / π_ref(y|x) ] + const
```

Substitute this **implicit reward** into the Bradley–Terry loss and the
reward-model + RL loop collapses into a single supervised loss over
preference pairs:

```
L_DPO = −E log σ( β·[ log π_θ(y_w|x)/π_ref(y_w|x) − log π_θ(y_l|x)/π_ref(y_l|x) ] )
```

In words: for each pair, measure how much the policy has raised the log-prob
of the *chosen* response relative to the frozen reference, minus how much it
raised the *rejected* one; push that margin up through a logistic loss. The
gradient upweights chosen tokens and downweights rejected ones, with bigger
updates where the implicit reward is currently most wrong. Hence the paper's
title: *your language model is secretly a reward model*.

**β (beta)** = the strength of the KL tether to the reference. Low β
(0.01–0.05) lets the policy move far (more preference gain, more degradation
risk); high β (0.3–0.5) is conservative. **Default 0.1** — and sweeping it is
the single most instructive cheap experiment in this project.

**What's removed:** no separate reward model, no PPO/value function, no online
generation. And with LoRA there's a free lunch: the reference model is just
the base model with adapters disabled — one model in memory, not two.

### A3. Variants (one line each, so the landscape isn't a mystery)

- **IPO** (Azar 2023) — squared loss on the margin instead of log-sigmoid;
  resists overfitting when labels are near-deterministic.
- **KTO** (Ethayarajh 2024) — prospect-theory utility on *unpaired*
  thumbs-up/down data; no pairs needed (Qwen3 used it on telemetry).
- **ORPO** (Hong 2024) — merges SFT + preference into one stage; **no
  reference model at all** (used in Gemma 2 post-training).
- **SimPO** (Meng 2024) — reference-free, *length-normalised* implicit
  reward; directly counters DPO's length bias.

Production labs blend these; DPO remains the pedagogical and practical
baseline.

### A4. Failure modes — the honest part, and half the learning

- **Length hacking:** longer responses accumulate more log-prob terms; DPO
  reliably makes models wordier. This is a miniature of Goodhart's law /
  reward hacking, experienced firsthand. Mitigation: length-controlled
  evaluation (see Part D) and length-filtered pairs.
- **Overfitting on clean labels:** margins keep climbing while quality falls;
  watch for chosen *and* rejected log-probs falling together (the
  "both-go-down" pathology, addressed by DPO-Positive).
- **Diversity decline:** sustained preference pressure narrows the output
  distribution — repetitive phrasing, temperature-insensitivity.
- **Offline mismatch:** DPO is offline; if the dataset's responses look
  nothing like what your reference model would produce, the implicit reward
  is poorly calibrated.
- **One epoch only.** DPO overfits fast; every serious recipe runs 1 epoch.

---

## Part B — The build, in phases

### Phase 0 — Environment (half a session)
- Google Colab, free T4 (16 GB) is sufficient. Colab Pro (~$10/mo, A100)
  makes the 3B stretch run ~4–6× faster but is optional.
- Stack: **TRL** (`DPOTrainer` + `DPOConfig`), **PEFT** for LoRA,
  4-bit QLoRA via the `quantization_config` argument. Optionally **Unsloth**
  (~2× faster, ~70% less VRAM, wraps the same TRL API — its maintained DPO
  Zephyr Colab notebook is a good skeleton).
- ⚠️ **TRL crossed v1.0 in early 2026 with breaking changes** vs the
  2023–24 tutorials Google will serve you: constructor args moved into
  `DPOConfig`, `tokenizer=` became `processing_class=`. Pin `trl` and trust
  the current docs over old blog code.

### Phase 1 — Baseline characterisation (1 session)
- Model: **Qwen2.5-1.5B-Instruct** (Apache 2.0) or Llama-3.2-1B-Instruct.
- Build the eval harness *first*: a fixed set of ~50–100 held-out prompts +
  a 10-prompt qualitative "vibes sheet". Generate and store baseline outputs
  at fixed sampling settings. (Evals-before-training is the habit worth
  forming; you already believe this from the Harnessing AI series.)

### Phase 2 — First DPO run (1–2 sessions)
- Data: **`HuggingFaceH4/ultrafeedback_binarized`**, subsample 5–10k pairs
  (or `Intel/orca_dpo_pairs` whole, ~13k, for a faster first loop). Hold out
  ~5% of pairs for eval.
- LoRA config: r=16, alpha=16–32, dropout 0.05, target modules = **all
  linear layers** (`q,k,v,o,gate,up,down_proj` — attention-only targeting is
  outdated advice).
- Training: lr 5e-6–5e-5 (LoRA scale), cosine schedule, ~10% warmup,
  **1 epoch**, effective batch 8–32 via gradient accumulation, max length
  1024. β = 0.1.
- Expected wall-clock: **1B on T4 ≈ 45–90 min** for 5–10k pairs (Unsloth
  roughly halves it). Note DPO needs ~2× SFT's activation memory (chosen +
  rejected both forward-passed).
- Watch during training (TRL logs these): `rewards/accuracies` should climb
  from ~0.5 toward 0.7–0.9; `rewards/margins` should grow steadily.
  Exploding margins + flat held-out accuracy = overfitting.

### Phase 3 — Honest evaluation (1–2 sessions) ← where the real learning is
- **Headline metric: judge win-rate vs the starting checkpoint.** Same
  prompts, identical sampling, GPT/Claude as pairwise judge, **randomise A/B
  position** (position bias is real).
- **Length-control it:** report win-rate alongside mean response lengths. If
  the DPO model wins mainly by being longer, say so — that's the
  reward-hacking lesson made visible, and finding it is a success, not a
  failure.
- Held-out pair accuracy (implicit reward gets the pair right).
- Optional alignment-tax check: a small MMLU slice via lm-evaluation-harness
  to confirm capabilities didn't regress.
- **Calibrate expectations: 55–65% win-rate over the base is a genuine
  success** at 5k pairs on a 1B model. Don't expect miracles; do expect to
  *see* the mechanism.

### Phase 4 — The β sweep (1 session, the best experiment)
Rerun with β ∈ {0.05, 0.1, 0.3} and compare win-rate, margins, and output
character. This makes the KL-tether concept physical: watch the model get
braver and then worse as β drops.

### Phase 5 — Write-up (1 session)
Methods, training curves, win-rate table with length columns, β-sweep chart,
what surprised you. This *is* the hands-on companion to Inside the Model
Part 5 — draft them together; each sharpens the other.

### Stretch options
- 3B model run (T4: 2–4h; A100: ~30–45 min).
- Try ORPO or KTO on the same data and compare (one flag in TRL).
- Generate your own preference pairs with an LLM judge on a domain you care
  about (market-research question answering?) — Phil Schmid's 2025 recipe
  covers on-policy pair generation.

---

## Part C — Datasets (comparison, decision made)

| Dataset | Size | Notes |
|---|---|---|
| **HuggingFaceH4/ultrafeedback_binarized** ← default | ~62k pairs | The standard; GPT-4-judged; powered Zephyr and most open recipes. Use the H4/argilla cleaned versions (early versions had label bugs). |
| **Intel/orca_dpo_pairs** ← fast first loop | ~13k pairs | Small, clean, distillation-style; mlabonne's `distilabel-intel-orca-dpo-pairs` is the better variant. |
| Anthropic/hh-rlhf | ~161k | Historic (Bai 2022), human-labelled, noisy by modern standards, awkward raw-transcript format. Know it; don't train on it first. |
| stanfordnlp/SHP | ~385k | Natural Reddit preferences; noisy, domain-skewed. |
| nvidia/HelpSteer2 | ~10k prompts | High-quality Likert ratings; more for reward-model work. |

TRL dataset format: rows of `prompt` / `chosen` / `rejected` (string or
chat-message list; TRL auto-applies the chat template).

## Part D — Model choice (decision made)

**Primary: Qwen2.5-1.5B-Instruct** (Apache 2.0, strong per-param, no licence
friction). **Alternate: Llama-3.2-1B-Instruct** (most tutorial coverage;
community licence fine for individuals). **Stretch: 3B** of either family.
Avoid Qwen3's hybrid thinking mode for a first DPO — extra complexity.

## Part E — Reading list (in order of use)

1. DPO paper (Rafailov et al. 2023) — https://arxiv.org/abs/2305.18290 — §3–4 with the plain-notation gloss in Part A
2. TRL DPOTrainer docs — https://huggingface.co/docs/trl/main/en/dpo_trainer — current API, dataset formats, logged metrics, selectable loss variants
3. Phil Schmid, "How to align open LLMs in 2025 with DPO & synthetic data" — https://www.philschmid.de/rl-with-llms-in-2025-dpo — best end-to-end walkthrough
4. Unsloth notebooks index — https://unsloth.ai/docs/get-started/unsloth-notebooks — the DPO Zephyr Colab; free-tier execution path
5. HF alignment-handbook (Zephyr recipe) — https://github.com/huggingface/alignment-handbook — the reference recipe with exact hyperparameters
6. HF blog, "Preference Tuning LLMs" — https://huggingface.co/blog/pref-tuning — DPO vs IPO vs KTO with β sweeps
7. HF blog, "Fine-tune Llama 2 with DPO" — https://huggingface.co/blog/dpo-trl — clearest explanation of the reward metrics + LoRA-as-reference trick
8. HF smol-course — https://github.com/huggingface/smol-course — free course with DPO/ORPO modules on SmolLM2, built for exactly this learner profile
9. InstructGPT — https://arxiv.org/abs/2203.02155 — and Anthropic HH — https://arxiv.org/abs/2204.05862 — the pipeline DPO collapsed

## Effort & cost estimate

~6–8 working sessions. **$0 on free Colab** (with session-timeout annoyance)
or ~$10–15 on Colab Pro; a few dollars of API credit for the judge evals.
Deliverable is paper-shaped and doubles as the evidence base for Inside the
Model Part 5.

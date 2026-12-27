# Project 5 — Interview-Based Digital Twin at n=5 (a Miniature of the 1,000-People Study)

status: ⚪ not built — scoring functions and stubs only; needs consenting participants, a two-week retest gap and paid model calls (see README.md); participant data never tracked
created: 2026-08-02
depends on: nothing technical; benefits from Project 4's metrics existing first
source paper: Park et al. 2024, "Generative Agent Simulations of 1,000 People" (arXiv:2411.10109)

---

## The one-sentence goal

Replicate the 1,000-people pipeline end to end at n≈5 (self + volunteers):
AI-led interview → transcript-conditioned agent → held-out survey battery →
**test–retest-normalized accuracy** against demographic and persona-paragraph
baselines — to learn the method by owning every step, not to get significance.

n=5 gives zero statistical power and that's fine. The learning target is the
*pipeline*: interviewing protocol, agent construction, and above all the
normalization-by-self-consistency measurement idea, which you can't
internalize by reading. It also produces the single most vivid demo in the
track: "here is an agent of *me*, and here is exactly how right and wrong
it is."

## Why this design is defensible at n=5

The paper's key quantities are all *within-person*: each agent is scored
against its own source human, normalized by that human's own two-week
consistency. n=5 gives you 5 honest case studies with per-person confidence
from item counts (~100+ items each), not a population estimate. The
conditioning comparison (interview vs demographic vs persona) is
within-person too — paired, so surprisingly informative even tiny.

---

## Part A — Background: what the paper actually did (checklist to copy)

1. **Interview:** 2-hour semi-structured voice interview, American Voices
   Project protocol — life story, work, relationships, health, politics,
   values. AI interviewer generates adaptive follow-ups within a topic-time
   budget. Avg transcript ~6.5k words.
2. **Agent:** no architecture — full transcript in the system prompt,
   "answer as this person." Multi-step tasks get short memory summaries of
   prior stimuli/responses appended.
3. **Battery:** GSS core (177 items), BFI-44, five economic games, five
   experiment replications. Taken twice by humans, two weeks apart.
4. **Metric:** normalized accuracy = agent accuracy ÷ participant's own
   retest accuracy (0.85 achieved on GSS; baselines 0.70–0.71).
5. **Baselines:** demographic attributes; self-written persona paragraph.

### Scaling decisions for n=5

- **Interview:** 45–60 min, not 2h (the paper's ablation found 20% of the
  transcript retains most value — cite it as the license to shorten).
  Voice via a realtime API, or text chat if that's a build too far;
  the interviewer prompt + AVP-derived protocol is the real work.
- **Battery:** ~60 GSS items (reuse Project 4's item set → shared analysis
  code) + BFI-44 → ~104 items. Two sittings, 10–14 days apart. That's
  30–40 min per sitting per person — the actual bottleneck; recruit
  accordingly (partner, friends, family; informed consent; you're
  storing an interview about their life — see Part D).
- **Skip:** economic games and experiment replications (need incentives and
  power). Note them as what got cut and why.

## Part B — The build, in phases

### Phase 0 — Interviewer + protocol (1–2 sessions)
Adapt a public semi-structured life-interview protocol into ~10 topic blocks
with time budgets. Build the AI interviewer (system prompt with protocol +
"one adaptive follow-up per answer, then move on" + time tracking). Pilot on
yourself; iterate until transcripts read like the paper's description.

### Phase 1 — Battery instrument (1 session)
Item bank as data (question text, response options, category tags for the
leakage rule below); a minimal self-administration web page or even a Google
Form; storage keyed by person × item × sitting.

### Phase 2 — Data collection (elapsed ~3 weeks, low effort)
Interview each participant; sitting 1 within days; sitting 2 at +10–14 days.
Also collect: demographics card, and a self-written persona paragraph
(the paper's exact baseline inputs).

### Phase 3 — Agents + prediction (1–2 sessions)
Three agents per person (transcript / demographics / persona paragraph), one
frontier + one small model. Predict every battery item. Temperature 0 first;
then 5 samples at t=1 for a distribution-vs-point comparison (ties to
Project 3's calibration lens). Stretch: add a fourth arm conditioned on an
LLM-written summary of the interview, to test summary versus raw transcript.

### Phase 4 — Analysis (1–2 sessions)
Per person: retest consistency; raw + normalized accuracy per condition;
BFI profile radar (predicted vs sitting-1 vs sitting-2). Per item-category:
where do twins fail — is it the low-retest-consistency items (as the paper's
normalization predicts) or specific domains (politics easy, inner life hard)?
The write-up centerpiece: **5 small multiples, one per person**, interview
vs baselines, with the person's own retest bar as the ceiling line.

### Phase 5 — Write-up (1 session)
The n=5 caveat up front, then the case studies. Natural essay: "I built a
digital twin of myself; here's what it got right, and what that says about
the 85% number."

## Part C — Validation criteria

- Transcripts: ≥4k words each, all protocol blocks covered.
- Retest consistency lands near the paper's ~0.8 (if your participants are
  at 0.95 or 0.6, investigate the instrument before the agents).
- Directional result: interview ≥ persona/demographic normalized accuracy
  for most participants (paired, within-person).
- No-leakage rule enforced in code: conditioning content and predicted items
  never share provenance (the interview protocol must not contain battery
  items — check by embedding-similarity sweep, catches paraphrases).

## Part D — Ethics & privacy (non-optional, do first)

Written consent covering: what's recorded, where transcripts live (local,
encrypted at rest), that an LLM provider processes them (name it; use a
zero-retention API tier), right to deletion, and that results identifying
them are shared only with their sign-off (default: pseudonyms even at n=5).
You are building the most privacy-sensitive artifact in this repo; the
paper's own two-tier access system exists for this reason.

## Part E — Reading list

1. The 1,000-people paper, main text + SM2 (interviewer) + SM3 (agent prompt) — the blueprint
2. American Voices Project methodology page — protocol source
3. BFI-44 instrument (free for research use) — the personality battery

## Effort & cost estimate

~7–9 working sessions + ~3 weeks elapsed for the retest gap. API cost
small ($5–20). The scheduling of humans, not the code, is the critical path —
start recruitment the same week the interviewer is piloted.

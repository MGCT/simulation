# Project 1 — Opinion Dynamics + LLM Persona Agents

status: Phases 1-3 complete (classical models validated and LLM harness built).
The paired comparison harness is implemented; larger crossed comparisons and
format-sensitivity experiments remain.
created: 2026-07-16
depends on: nothing — fully self-contained, no real-world data needed
pairs with: Project 3 (this is the "synthetic humans" side of the same question)

---

## The one-sentence goal

Replicate the canonical results of classical opinion-dynamics models
(consensus vs polarization vs fragmentation), then swap the mathematical
agents for LLM personas running the *same interaction protocol* — and measure
where the LLM society reproduces the classical dynamics and where it breaks.

This is the "can we simulate cohorts of synthetic humans deliberating,
reaching consensus, or splitting into camps?" problem from current research.
The design turns the literature's known LLM failure modes into the
experiment's dependent variables — so the project produces a real finding
either way.

## Why this is the right first project

- Zero data acquisition; total cost is hobby-scale (~$10–20 for the full LLM
  experiment grid).
- Phase 1 is pure NumPy — the theory is learnable by implementing it.
- Phase 2 develops practical multi-agent orchestration skills.
- The headline finding from the literature is a "harness > model" result:
  Stanford's Generative Agents ablations showed believability comes from the
  memory/reflection architecture, not the base model. Strong educational
  case study.

---

## Part A — Background theory (read this to learn, before building)

### A1. DeGroot (1974) — the consensus baseline

Each agent *i* holds a continuous opinion `x_i(t)` and updates by weighted
averaging over neighbours:

```
x_i(t+1) = Σ_j w_ij · x_j(t)        (weights non-negative, rows sum to 1)
```

Matrix form: `x(t+1) = W·x(t)`, so `x(t) = Wᵗ·x(0)` — Markov-chain theory in
disguise. If the influence graph is strongly connected and aperiodic (one
self-loop suffices), **all agents converge to the same opinion**. The
consensus value is `Σ_i π_i·x_i(0)` where π is W's stationary distribution —
i.e. each agent's pull on the consensus is their eigenvector centrality.

What it captures well: information pooling, influence centrality, convergence
speed (second eigenvalue of W). Its defining failure: **it always produces
consensus** — it cannot generate the persistent disagreement real opinion data
shows. That failure motivates everything below.

### A2. Friedkin–Johnsen (1990) — stubbornness

Agents anchor partially to their initial opinion:

```
x_i(t+1) = λ_i · Σ_j w_ij·x_j(t) + (1 − λ_i) · x_i(0)
```

`λ_i ∈ [0,1]` is susceptibility; `1 − λ_i` is stubbornness; λ=1 everywhere
recovers DeGroot. Key result: with any stubbornness in a connected network,
dynamics converge to a **unique equilibrium with persistent disagreement**.
FJ was validated experimentally on real human groups and underlies most
modern polarization-minimisation work.

### A3. Deffuant–Weisbuch (2000) — pairwise bounded confidence

Opinions in [0,1], initialised uniformly. Each step, pick a random **pair**
(i, j). If they're close enough — `|x_i − x_j| < ε` — both compromise:

```
x_i ← x_i + μ(x_j − x_i)      x_j ← x_j + μ(x_i − x_j)
```

Otherwise nothing happens (they're too far apart to hear each other — this is
the "bounded confidence" idea, a formalised echo chamber). ε is the
substantive parameter; μ ∈ (0, 0.5] mostly affects speed only.

**Canonical results you will replicate:**
- **The 1/(2ε) rule:** final cluster count ≈ ⌊1/(2ε)⌋. ε=0.5 → consensus;
  ε=0.2 → 2 camps (polarization); ε=0.1 → ~5 clusters (fragmentation).
- **Consensus threshold ε_c = 0.5**, shown by Fortunato (2004) to be
  universal across network topologies.
- The signature figures: cluster count vs ε, and the "bifurcation diagram"
  of final opinion positions vs ε (with the small extremist "wing" clusters
  at intermediate ε).

### A4. Hegselmann–Krause (2002) — synchronous bounded confidence

Same ε idea, but everyone updates simultaneously by averaging over **all**
neighbours within ε (including themselves):

```
x_i(t+1) = mean of { x_j(t) : |x_j(t) − x_i(t)| ≤ ε }
```

No μ. Converges in finite time to frozen clusters separated by more than ε.

**Canonical results you will replicate:**
- Cluster count falls with ε but **non-monotonically** — there's a documented
  "consensus strikes back" re-entrant region (Lorenz, JASSS 2006). Larger ε
  can occasionally produce *more* clusters.
- **Fortunato (2005) consensus threshold:** ε_c ≈ **0.2** on dense graphs
  (complete graph), ε_c = 0.5 on sparse graphs (lattices). Replicating
  ε_c ≈ 0.2 on a complete graph is the perfect validation exercise.
- Practical: results are noisy near thresholds — run 50–100 seeds per ε and
  plot the *distribution* of cluster counts, never a single run.

### A5. Voter model & majority rule (baselines, one paragraph each)

**Voter model:** binary opinions; a random agent copies a random neighbour.
Known results: probability opinion A wins = its initial share; consensus
always reached on finite graphs (time ~N log N in 2D). **Majority rule
(Galam):** random odd-sized groups adopt their local majority; small
*committed* minorities ("zealots") can flip outcomes. Both are minimal
baselines, implemented in NDlib if you want a cross-check.

### A6. LLM social simulation — what's known (2023–2026)

**The optimistic pole — Argyle et al. 2023, "Out of One, Many":** GPT-3
conditioned on real sociodemographic backstories reproduced subgroup response
distributions from ANES surveys ("algorithmic fidelity"). The founding claim
of silicon sampling.

**The counter-evidence (essential reading for a measurement person):**
- Santurkar et al. 2023: LLM opinion distributions skew young/liberal/WEIRD;
  RLHF *amplifies* the skew.
- **Bisbee et al. 2024** (the key negative result): synthetic distributions
  show **variance collapse** — systematically narrower than human ones, with
  altered covariate associations and instability across prompt wording.
  Aggregate means can match while everything a researcher actually models
  (heterogeneity, correlations) is wrong.
- Cheng et al. 2023: persona-conditioned minority simulations drift into
  caricature.
- Brand, Israeli & Ngwe (HBS): GPT willingness-to-pay estimates are realistic
  in aggregate and match a human conjoint — but between-segment heterogeneity
  is not captured. Same verdict from the friendly direction.

**Verdict to carry into the build:** LLM personas are usable for piloting
instruments and directional aggregate reads in well-covered domains; not
currently valid for subgroup heterogeneity or distributional claims — and
heterogeneity is exactly what opinion dynamics is made of.

**LLM agents doing opinion dynamics specifically:**
- **Chuang et al. 2024** (the direct template — code on GitHub): LLM agent
  networks have a strong inherent pull toward *factually accurate* positions,
  converging to scientific consensus regardless of assigned initial opinions
  — they fail to reproduce human-like resistance and polarization out of the
  box. **Inducing confirmation bias via prompting restores classical
  fragmentation.** This is the most important calibration fact: the real
  experiment is *what prompt scaffolding makes LLM agents behave like
  bounded-confidence agents at all*.
- Cisneros-Velarde 2024/25: intrinsic consensus-seeking bias; **response
  format matters a lot** — free-text final opinions stay diverse,
  multiple-choice collapses to consensus; giving agents memory of their own
  past opinions creates an emergent FJ-style self-anchor.
- Multi-agent debate literature: sycophancy rates above 70% in some
  model/task pairs; teams discard correct reasoning for premature consensus.
- Törnberg & Larooij: platform mechanics alone (post/repost/follow) generate
  affective polarization in generative social simulation; Törnberg's review
  argues **validation is the central unsolved challenge** for LLM-ABM — which
  is exactly what this project's classical-replication-first design answers.

**Failure-mode list (these become your measured outcomes):**
1. truth/consensus attractor, 2. sycophantic herding → too-fast convergence,
3. variance collapse, 4. persona caricature, 5. format sensitivity (MC vs
free text), 6. prompt/model-version instability.

---

## Part B — The build, in phases

### Phase 1 — Classical replication in NumPy (2–3 sessions)
Hand-roll DW and HK in ~50 lines of NumPy each (no framework — the learning
is in the implementation). DeGroot and FJ as warm-ups (they're 5 lines).
- **Validation targets (known answers — this is your test suite):**
  - DeGroot: consensus always; consensus value = centrality-weighted mean.
  - FJ: persistent disagreement whenever any λ_i < 1.
  - DW: cluster count ≈ ⌊1/(2ε)⌋; consensus for ε > 0.5.
  - HK on complete graph: ε_c ≈ 0.2; non-monotonic cluster counts near
    thresholds.
- 50–100 seeds per ε point; produce the two signature figures (cluster count
  vs ε; bifurcation diagram).
- Optional cross-check against NDlib's built-in DW ("algorithmic bias" model
  with γ=0) and HK implementations.

### Phase 2 — Network topology sweep (1 session)
Rerun DW/HK on NetworkX graphs: complete, 2D grid, Watts–Strogatz small-world
(vary rewiring p), Barabási–Albert scale-free. Verify Fortunato's
topology-dependence claims (DW threshold universal; HK threshold depends on
whether average degree diverges).

### Phase 3 — LLM persona agents, same protocol (2–3 sessions)
Swap the numeric update rule for an LLM call, keeping the DW **pairwise**
interaction protocol (crucial for cost — see Part C — and for classical
comparability):
- Each agent = persona (assigned initial stance on a debatable-but-not-factual
  topic, e.g. "four-day work week", plus light demographic colour) + a short
  memory of its own previous statements.
- One "interaction" = show agent i the paired agent j's current statement; ask
  for an updated position. Elicit **both** a free-text statement and a 0–100
  numeric self-rating (the numeric track is what you can compare to the
  classical model; the format-sensitivity literature says collect both).
- Run the same ε-style sweep by varying how the pairing/exposure works, or
  simply run unconstrained and measure the dynamics.
- Small cheap model for the grid (Haiku 4.5 / Gemini Flash class); one
  frontier-model condition at the end (model choice is itself a known
  result-changing variable).

### Phase 4 — Measure the divergences (1–2 sessions) ← the finding
For each condition, compute the same metrics as Phase 1 (variance over time,
final cluster count, bimodality coefficient, time-to-convergence) and test
the literature's predictions on your own data:
- Do LLM agents over-converge vs matched classical runs? (predicted: yes)
- Does variance collapse relative to the classical model? (predicted: yes)
- Does a **confirmation-bias system prompt** ("you tend to discount views far
  from your own") restore bounded-confidence-like fragmentation? (predicted:
  yes — this is the Chuang result, and replicating it is the headline)
- Does multiple-choice elicitation collapse to consensus faster than
  free-text? (predicted: yes — Cisneros-Velarde)

### Phase 5 — Write-up (1 session)
Short paper-shaped note: methods, the classical validation figures, the
LLM-vs-classical comparison figures, honest limitations. Working thesis:
"the harness determines whether synthetic societies behave like human ones."
The classical and mock-agent parts are written up in RESULTS.md.

---

## Part C — Practical decisions (made for you)

- **Phase 1 stack: plain NumPy + Matplotlib.** Mesa is optional here — the
  models are too simple to need it. If you want Mesa for Phase 3's scheduling
  and batch runs, note it's now on **3.x** with a substantially changed API
  (AgentSet replaces schedulers; Python 3.12+; most online tutorials still
  show dead Mesa 2 syntax).
- **Graphs: NetworkX** (`watts_strogatz_graph`, `barabasi_albert_graph`, etc.).
- **Cross-check library: NDlib** (v5.x) has Voter, majority-rule, Deffuant and
  HK built in.
- **Metrics:** opinion variance; bimodality coefficient ((skew²+1)/kurtosis);
  cluster count (opinions within ε of each other, or DBSCAN on final
  opinions); optionally Esteban–Ray polarization index.
- **Cost math (why pairwise matters):** per agent-turn ≈ 300–500 persona
  tokens + 800–2,000 context + 100–200 output. N=20 agents × T=10 rounds ≈
  200 calls ≈ 500K input / 30K output tokens ≈ **$0.25–0.70 per run** on a
  small model → a 10-seed × 3-condition grid is ~$10–20. The trap to avoid:
  "share the full transcript with everyone" makes context grow linearly per
  round → quadratic total cost. Pairwise DW-style interaction avoids it *and*
  mirrors the classical model.

## Part D — Reading list (in order of use)

1. Starnini et al. 2026, "Opinion dynamics: statistical physics and beyond" — https://arxiv.org/pdf/2507.11521 — the comprehensive current review; skim first, return often
2. Deffuant et al. 2000 — https://hal.science/hal-02579286/ — Phase 1 primary source
3. Hegselmann & Krause 2002 (JASSS) + Lorenz 2006 corrective — https://jasss.soc.surrey.ac.uk/9/1/8.html
4. Fortunato 2004/2005 consensus thresholds — https://arxiv.org/abs/cond-mat/0408648 — the numbers to replicate
5. Park et al. 2023, "Generative Agents" — https://3dvar.com/Park2023Generative.pdf — harness > model, with ablations
6. Argyle et al. 2023 — https://arxiv.org/abs/2209.06899 — read paired with Bisbee et al. 2024 (variance collapse) — https://www.cambridge.org/core/journals/political-analysis/article/synthetic-replacements-for-human-survey-data-the-perils-of-large-language-models/B92267DC26195C7F36E63EA04A47D2FE
7. **Chuang et al. 2024** — https://arxiv.org/abs/2311.09618 + code https://github.com/yunshiuan/llm-agent-opinion-dynamics — the direct template for Phases 3–4
8. Cisneros-Velarde — https://arxiv.org/abs/2406.15492 — format sensitivity + emergent self-anchoring
9. Brand, Israeli & Ngwe (HBS WP 23-062) — GPT for market research — the MR-native bridge

## Effort estimate

~7–10 working sessions. Phase 1 alone is a complete, satisfying mini-project
with publishable-quality figures; each later phase adds a layer. Total LLM
spend ≤ $25.

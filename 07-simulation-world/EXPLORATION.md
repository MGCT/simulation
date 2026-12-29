# Small World: Explore

Explore is an ongoing simulation console in the same application as the seven guided lessons. Open `#explore` for the exploratory world and `#learn` for the original learning app. Each mode has its own state and browser storage. The residents, neighbourhood artwork and map interactions are shared; the exploration engine has separate daily dynamics and a versioned save format.

## Start

```powershell
npm ci
npm run dev
```

Open the printed local URL. Explore is the default view. The world starts paused, with six fictional residents at 08:00. One exploration turn is one hour. This version uses a deterministic rule policy and does not call a language model or require an API key. The optional model adapter in Learn does not control Explore.

## Explore a changing world

- Follow ongoing work, food consumption, rest, encounters, sharing and commitments.
- Adjust food production and demand, social activity, cooperation, trust in reports, verification and retrieved memory depth.
- Inspect a resident's resources, relationships and evidence. Global cooperation and verification settings combine with individual dispositions.
- Close locations, change the shared food supply, introduce a false report to a resident and later publish a correction.
- Schedule changes at a future hour. A dial change can ramp gradually over a chosen duration.
- Save a checkpoint before changing conditions, advance the world, and compare the unchanged checkpoint branch at the same elapsed hour.
- Export worlds to preserve the full recorded event history. Browser storage is limited; heed save errors and archive long runs.

The global controls specify mechanics in this rule policy. They are not calibrated measurements of personality or human behaviour. Adding model decisions will require a separate policy contract and empirical checks of how instructions affect behaviour.

Work produces abstract food units at daytime work locations; this is a deliberately simple shared economy. Residents consume food hourly, draw on a shared store, and can transfer their own inventory. Hunger affects energy, but this version does not simulate births or deaths. Promises have deadlines; fulfilled and broken deliveries change relationships. Social encounters require residents to share a location before movement that hour.

Memory retrieval ranks the complete private archive before selecting the configured count. A depth of zero disables historical recall without erasing the stored observations or the inspector's belief history. During a gradual memory-depth change, the effective retrieval count is rounded down; endpoints must be whole numbers. Reflection is a deterministic, source-linked summary with rule-defined consequences, not model training.

Saving is explicit. Switching to Learn pauses Explore and retains its in-memory world, but use **Save world** or **Export JSON** before closing the application. Changing seed or restoring a checkpoint replaces the active in-memory branch. A checkpoint also captures its existing intervention schedule: the comparison baseline keeps that schedule, while changes made afterward belong to the exploratory branch.

## Suggested first experiment

1. Start a world with seed 42 and let it run for one day.
2. Save a checkpoint.
3. Schedule food production to decline gradually over the next day.
4. Advance several days while watching hunger, sharing, commitments and isolation.
5. Compare against the unchanged branch. Change the seed and repeat.

For an information experiment, introduce a rumour, let it spread, then publish a correction. Compare different retrieval depths and verification settings. The resident's private evidence and claim status are separate from evaluator ground truth. A correction becoming available does not imply every resident immediately observes it.

## Repeated experiments from the terminal

```powershell
npm run explore:experiment -- --seeds 42,73,101 --turns 168
npm run explore:experiment -- --seeds 42,73,101 --turns 168 --out comparison.json
```

The default experiment ramps food production down to 0.4, starting at hour 24. A custom plan can schedule multiple interventions:

```json
{
  "seeds": [42, 73, 101],
  "turns": 168,
  "interventions": [
    { "turn": 24, "intervention": { "kind": "dial", "field": "resourceRate", "value": 0.4, "duration": 24 } },
    { "turn": 96, "intervention": { "kind": "resource", "amount": 20 } }
  ]
}
```

Run `npm run explore:experiment -- --plan scenario.json --out comparison.json`. A plan overrides command-line seeds and duration. Output files are created exclusively: an existing file is never overwritten. Runs support up to 100 distinct seeds, 2,400 hours and 100 interventions. Start with a few seeds and short runs because complete histories cost memory and time.

Reports include per-seed baseline/treatment outcomes, paired differences and mean differences. Both branches use the same rule policy and initial seed. Scheduling interventions does not prescribe future endogenous encounters; once actions diverge, interaction histories can diverge too. Across-seed variability describes this simulation, not a confidence interval for human behaviour.

## Research connections and boundaries

The design responds to [Emergence World: A Platform for Evaluating Long-Horizon Multi-Agent Autonomy](https://arxiv.org/pdf/2606.08367) and [Emergence World: Adversarial Stress-Testing of Long-Horizon Multi-Agent Systems](https://arxiv.org/html/2609.17320v1): persistent consequences, controlled stress events, evidence provenance and comparisons of whole trajectories. It is an independent implementation, not a reproduction of their agent framework, prompts or experiments.

This first version makes a bounded set of mechanisms explicit. It does not implement free-form model dialogue, autonomous code generation, model mixing, a financial market, political institutions or human-calibrated personalities. Structured rumours and food commitments are observable simulation actions. Residents' descriptions are not access to hidden reasoning, and an interesting sequence of actions does not establish cognition or human realism.

The original lesson engine remains in `src/engine.ts`. Exploration types, transitions, interface and experiments live under `src/exploration/`. New policies should preserve validated transitions, private observation boundaries, versioned provenance and matching policies in paired comparisons.

## Verification

Run `npm run check` to build the application and run all engine, provider and UI tests. The exploration suites cover seeded reproducibility, state integrity, interventions and ramps, import validation, paired comparisons and console interactions. See `VALIDATION.md` for validation history and limits.

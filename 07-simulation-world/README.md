# Small World

A simulation lab with two separate modes: an ongoing exploratory world and seven guided lessons in the same isometric neighbourhood. Follow residents, inspect their evidence, change conditions, and compare futures from a checkpoint.

Current status and restart instructions: [HANDOFF.md](HANDOFF.md).

## Explore and Learn

The app opens in **Explore** (`#explore`): an ongoing rule-driven world with food production and demand, recurring activity, sharing, commitments, sourced rumours, corrections, and scheduled interventions. Dials can change immediately or ramp over time. Its saves and checkpoints are separate from the lesson app. See [EXPLORATION.md](EXPLORATION.md) for mechanics, experiments, limits and the multi-seed command-line runner.

Choose **Learn** (`#learn`) in the top navigation for the seven lessons described below. Its optional language-model mode remains available there; Explore currently uses a seeded local rule policy and makes no API calls.

## Run the town

Requires Node.js 22.12+ and npm. From this directory:

```powershell
npm ci
npm run dev
```

Open the local address printed by Vite, normally **http://127.0.0.1:5173**, and choose **Learn** to follow these instructions. If PowerShell blocks the npm script shim, use `npm.cmd` in place of `npm`.

The default simulation is fully local and uses a seeded rule policy. No API key is needed. The app starts paused, at 08:00, with Ada planning a community dinner for 20:00 (turn 24).

1. Press **Step** to advance 30 minutes, or **Play** to run automatically. Choose 1×, 2× or 4× playback.
2. Click a resident on the map or in the inspector to explore their goals, plans, relationships, stored memories and last decision.
3. Open **World controls** to change social activity, opinion updating, retrieval depth, encounter mode, reflection or the café’s opening status. The resident inspector also has a personal sociability slider.
4. Use **Save checkpoint**, change a control, advance some turns, and select **Compare**. The unchanged baseline advances by the same number of turns.
5. Read each **Lesson guide**, try its experiment, and record your prediction and observations in the notebook. Mark a lesson explored after its minimum turn count.

Selecting a lesson starts a fresh town with the same seed. Export a world before switching if you want to keep it. The current world, checkpoint, notebook and lesson progress save in this browser. Settings includes portable JSON export/import, a seed editor, and the session replay slider.

Keyboard: Space toggles playback when focus is outside a control; Enter/Space selects focused map residents and buildings; Escape closes dialogs. Dialogs keep Tab focus inside them. A compact layout supports narrow screens, with the inspector below the map.

## The seven lessons

| Lesson | Mechanism | Tangible experiment |
| --- | --- | --- |
| 1. A society from simple rules | State, clock, local policies | Observe encounters and energy over eight turns. |
| 2. Where we meet matters | Space and encounter rules | Close the café and compare an unchanged branch. |
| 3. The things we remember | Storage versus retrieval | Compare zero and six retrieved memories without deleting stored observations. |
| 4. Inside a decision | Policy proposals and engine validation | Trace supplied evidence to a committed action. |
| 5. A little more than memory | Grounded summaries and changing plans | Enable reflection, inspect its sources, and compare with it off. |
| 6. One town, two futures | Paired experiments | Change one control, compare equal turn counts, then repeat with new seeds. |
| 7. How far we listen | Bounded confidence, as in project 01 | Lower the confidence bound from 0.5 to 0.15 from a checkpoint, run 36 turns and compare camp counts. |

All lessons expose the same complete town. Lessons 1–4 start with six retrieved memories and reflection off; 5–6 start with eight and reflection on. This lets you learn one mechanism at a time while retaining a playable scenario.

Lesson 7 ties the town to [project 01](../01-opinion-dynamics/RESULTS.md). It starts with random encounters, susceptibility 0.5, confidence bound 0.5, six retrieved memories and reflection off, and adds an **Opinion camps** chart of each resident's opinion per turn. The town's opinion rule is project 01's Deffuant-Weisbuch update; the parameters map as follows:

| Project 01 | Lesson 7 | Notes |
| --- | --- | --- |
| Tolerance eps: a pair interacts if \|x_i − x_j\| < eps | Confidence bound (0–1, starts at 0.5) | The town uses ≤; the two differ only when a gap equals the bound exactly. |
| Convergence parameter mu = 0.5 | Susceptibility 0.5 (range 0–0.5) | Each partner moves this share of the gap; 0.5 meets in the middle. |
| Complete graph: any pair can meet | Encounters: Random pairs | Same place restricts meetings to co-located residents, a network 01's results page does not cover. |
| Rounds of N/2 simultaneous disjoint random pairs | Up to three disjoint pairs per turn, updated from the same pre-turn snapshot | Residents talk when energy and sociability allow, never in turns 21–24, and choose the least familiar free neighbour. |
| 500 agents, uniform random start on [0, 1] | Six residents, evenly spaced from 0.15 to 0.85 | In a design trial with six uniform random starts, bound 0.5 left two camps in 17 of 40 seeds, which would hide the trend. |
| Major cluster: gap-separated group (gap 0.02) holding ≥ 5% of agents | Camp: gap-separated group (gap 0.02) | 5% of six residents is under one person, so every group counts. |
| Run to convergence | Read after 36 turns | In seeds 1–40 the counts at turn 36 equal those at turn 72 (and, in a one-off check, at turn 200). |

At bound 0.15 seeds 1–40 end in three or four camps and at 0.5 in one; `npx tsx scripts/opinion-camps.ts` prints the full table. This illustrates the direction of project 01's result; six residents cannot test its floor(1/(2 eps)) rule (at 0.2 they end in three or four camps, not two). The lesson's guide says so.

## Terminal mode

```powershell
npm run cli
npm run cli -- --seed 42 --lesson 6 --turns 24
npm run cli -- --seed 42 --lesson 7 --turns 36
```

Interactive commands:

```text
guide
step 8
inspect ada
memories ben
checkpoint
set memoryDepth 0
set ben.sociability 0.2
set reflection true
set encounterMode random
close cafe
step 12
compare
restore
save my-world.json
load my-world.json
lesson 5
reset 73
quit
```

Location IDs: `cafe`, `square`, `workshop`, `library`, `garden`, `homes`. Global fields also include `susceptibility`, `confidenceBound`, and the three retrieval weights. Per-resident fields are `sociability`, `opinion` (0–1), and `energy` (0–100). Save commands refuse to overwrite existing files. The CLI uses the offline policy; optional model mode is available through the visual app/server.

## Optional language-model decisions

This is a **hybrid action policy**, not a full reproduction of the paper. A hosted model chooses a resident’s move, talk, work or rest action. The engine validates and resolves actions, handles invitations, opinion updates and dinner attendance, and generates the event text. A model’s optional intent text is not accepted as an observed fact or actual dialogue. Offline reflection is a deterministic summary of cited observations; it is not neural-network training or open-ended LLM reflection.

The adapter supports an OpenAI-compatible chat-completions endpoint with JSON-object responses and token usage. Its default base URL is Together’s API. Choose a model your provider currently offers and your account can access; no particular model ID is hard-coded.

Copy `.env.example` to `.env` inside this directory and set:

```dotenv
SIM_LLM_BASE_URL=https://api.together.xyz/v1
SIM_LLM_MODEL=your-provider-model-id
SIM_LLM_API_KEY=your-api-key
SIM_LLM_MAX_CALLS=120
```

`TOGETHER_API_KEY` is accepted as an alternative to `SIM_LLM_API_KEY`. The server also accepts loopback HTTP endpoints for a compatible local provider; a non-empty key is currently required. Never put credentials into a `VITE_*` variable.

In a second terminal:

```powershell
npm run server
```

Keep `npm run dev` running. Open Settings again and choose **Language model** when the connection is configured. This makes potentially paid calls. Each turn needs up to six decisions, with a session default ceiling of 120 calls, at most two concurrent requests, 256 output tokens per request, and a 30-second per-request timeout. Three batches mean a full failed turn may take up to about 90 seconds. Provider failures pause playback and leave the last committed world intact. Retrying the identical snapshot reuses successful decisions from the failed attempt; there are no automatic provider retries. Restarting the server resets the session call counter.

Keys remain in the local server process. Only a resident’s own evidence, public places/closure notices and nearby public identities are supplied. Historical events require that resident to have been a recorded witness. The server binds to `127.0.0.1:4174`; Vite proxies `/api` from the app. Do not deploy this development setup as a public service.

Model behaviour and billing were tested with mocked provider responses. No live paid inference was performed during implementation. The comparison baseline always uses the rule policy; the UI warns when comparing it with a model-driven branch.

## Model rules and limits

- A turn reads a frozen pre-action snapshot. Moving to a location does not permit another primary action there in the same turn.
- Each resident performs one primary action per turn. External-policy talks require reciprocal proposals. Invalid proposals become an explicit rejected-action/rest event.
- Local conversations require co-location. Random encounters intentionally abstract away distance and are labelled as such.
- Opinions move synchronously toward each other when their distance is within the confidence bound. Susceptibility ranges from 0 to 0.5. The pair mean is conserved by this symmetric rule.
- Personal sociability multiplied by global sociability influences autonomous conversation initiation. These controls act mechanically in rule mode; the model policy chooses from legal actions itself.
- Stored observations and retrieved context are separate. Ranking uses weighted recency, importance and tag/text relevance across all retained memories, then takes the configured top count. No-history mode supplies zero historical memories. A resident can have heard an invitation but fail to retrieve it for action.
- The invitation is initially private to Ada. It propagates through recorded encounters. Attendance requires recalled dinner information, an eligible action, adequate energy and an open venue at turn 24. Residents who learn about a café closure can use the square fallback.
- The dinner is a one-off teaching scenario. The sandbox continues with routines after it; subsequent days do not schedule new dinners automatically.
- Places form an abstract travel network: any open place can be reached in one 30-minute move. SVG movement interpolates between locations; it is not sidewalk pathfinding.
- Reflection is an evidence-linked synthesis of up to three observations. The rule policy uses resulting tags during retrieval and planning. It does not guarantee improvement or introduce learned personality traits.
- Seeds reproduce the rule engine. Hosted models are not guaranteed deterministic. Replaying a saved state is distinct from asking a provider to generate the same response again.

Retention is bounded for long sessions: 256 memories per resident, 1,200 world events, 1,000 metric samples (lesson 7 adds the six opinions to each sample), and 80 browser-session snapshots. Memory eviction removes reflections whose raw evidence has expired. Typical 100-turn lessons retain raw evidence and decision links; older exported references can outlive their retained targets. The conversation/reflection counters cover the retained event window. Save before a long run if you need its early history.

## Source layout

```text
src/types.ts                    Shared world contract and places
src/WorkspaceApp.tsx             Navigation between Explore and Learn
src/exploration/                 Exploratory engine, console and batch experiments
src/engine.ts                   Pure seeded transitions and save validation
src/components/IsometricWorld.tsx  Code-native SVG town
src/App.tsx                     Lessons, inspector, controls, save/compare
src/lessons.ts                  Seven built-in guides and experiments
src/cli.ts                      Interactive/headless terminal entry point
src/llm-policy.ts               Private observation builder and provider adapter
src/server.ts                   Optional local HTTP server
tests/engine.test.ts             Simulation invariants and regressions
tests/policy.test.ts             Mocked provider/server tests
tests/ui.test.tsx                App interaction tests in a simulated DOM
tests/opinion-lesson*.test.ts*   Lesson 7 engine and interface tests
tests/interface-ui.test.tsx      Interface text, lesson list and notice layout
scripts/opinion-camps.ts         Lesson 7 camp counts across seeds and bounds
```

## Validation

```powershell
npm run check
node scripts/render-artwork.mjs
```

`check` compiles production assets and runs the engine/provider and React interface suites. The artwork command renders three standalone SVG/PNG views into ignored `.local/` for inspection; it does not launch a browser. See [VALIDATION.md](VALIDATION.md) for the implementation review and verification limits.

## Background and further development

The architecture is inspired by Park et al., [Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/html/2304.03442v2). See also the [authors’ implementation](https://github.com/joonspk-research/generative_agents). This project uses original SVG artwork and an independent TypeScript engine, rather than copying the Smallville map or assets.

The next research extensions are open-ended grounded dialogue, model-generated reflections, hierarchical planning, multiple scenario definitions, and multi-seed experiment reports. Add these as explicit mechanisms with controls and provenance. This world is an educational model; its behaviour has not been calibrated against people.

# Small World handoff

Paused at a working first exploratory release on 20 September 2026.

## Current state

- **Explore** is the default mode: six residents, recurring daily activity, a shared food economy, commitments, private evidence, rumours and corrections, adjustable controls and scheduled ramps.
- **Learn** has seven guided lessons and its optional model adapter. Lesson 7 (added 28 December 2026) lets learners run project 01's bounded-confidence rule in the town. Exploration currently uses seeded rules and makes no model calls.
- Checkpoints support equal-duration comparisons using matching rule policies. JSON export/import preserves the recorded history; the command-line experiment runner compares multiple seeds.
- Mode switching pauses Explore and retains its in-memory state. Saves are explicit; use Save world or Export JSON before closing the browser.

## Restart

From this directory, run:

```powershell
npm ci
npm run dev
```

Open the URL printed by Vite, normally `http://127.0.0.1:5173`. Choose Explore or Learn in the top navigation. No background service needs to keep running between sessions.

To validate or run a small batch experiment:

```powershell
npm run check
npm run explore:experiment -- --seeds 42,73,101 --turns 168
```

## Where to resume

1. Check the interface in Safari, Firefox and a real phone. A headless Chromium check at 1440px and 390px was done on 24 December 2026; see VALIDATION.md for what remains unchecked.
2. Add an explicit exploratory model-policy interface with private observations, structured actions, validated transitions, recorded responses and bounded call budgets. Keep paired comparisons on matching policies. The existing Learn adapter is a reference, not an Explore integration.
3. Extend structured communication and commitments, then test a small public/private voting experiment or additional scenarios. These are future work, not implemented capabilities.

Keep the current reproducible rule policy as a baseline. Larger populations, model mixing, free-form dialogue, autonomous tool creation and human calibration remain future work.

See [EXPLORATION.md](EXPLORATION.md) for mechanics and experiment instructions, [README.md](README.md) for the learning mode and optional provider setup, and [VALIDATION.md](VALIDATION.md) for verification evidence and limits.

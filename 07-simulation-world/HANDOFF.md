# Small World handoff

Paused at a working first exploratory release on 20 September 2026.

## Current state

- **Explore** is the default mode: six residents, recurring daily activity, a shared food economy, commitments, private evidence, rumours and corrections, adjustable controls and scheduled ramps.
- **Learn** retains the six guided lessons and its optional model adapter. Exploration currently uses seeded rules and makes no model calls.
- Checkpoints support equal-duration comparisons using matching rule policies. JSON export/import preserves the recorded history; the command-line experiment runner compares multiple seeds.
- Mode switching pauses Explore and retains its in-memory state. Saves are explicit; use Save world or Export JSON before closing the browser.

The two Herdr worker sessions were reviewed and their panes closed at closeout. The engine worker completed its API, provenance checks and tests. The console worker completed its interface and tests; its two reported test failures were fixed and the parent verified the combined suite. Both workers were idle with implementation edits stopped and no outstanding implementation tasks. Their work is integrated into this directory, not held in separate branches or worktrees.

## Restart

From this directory, run:

```powershell
npm ci
npm run dev
```

Open the URL printed by Vite, normally `http://127.0.0.1:5173`. Choose Explore or Learn in the top navigation. Previous development-server URLs are not permanent services. No server or agent pane needs to remain running while the project is paused.

To validate or run a small batch experiment:

```powershell
npm run check
npm run explore:experiment -- --seeds 42,73,101 --turns 168
```

## Where to resume

1. Perform desktop and narrow-screen browser visual acceptance. Production compilation and simulated-DOM interaction tests pass, but live visual verification was unavailable during implementation.
2. Add an explicit exploratory model-policy interface with private observations, structured actions, validated transitions, recorded responses and bounded call budgets. Keep paired comparisons on matching policies. The existing Learn adapter is a reference, not an Explore integration.
3. Extend structured communication and commitments, then test a small public/private voting experiment or additional scenarios. These are future work, not implemented capabilities.

Keep the current reproducible rule policy as a baseline. Larger populations, model mixing, free-form dialogue, autonomous tool creation and human calibration remain future work.

See [EXPLORATION.md](EXPLORATION.md) for mechanics and experiment instructions, [README.md](README.md) for the learning mode and optional provider setup, and [VALIDATION.md](VALIDATION.md) for verification evidence and limits.

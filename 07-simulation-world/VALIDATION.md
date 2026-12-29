# Validation

## How to re-run

From this directory:

```console
npm ci
npm run check
npm run explore:experiment -- --seeds 42,73,101 --turns 168
```

`npm run check` runs the TypeScript build and production bundle, the Node engine/provider/experiment tests (`npm test`) and the React interaction tests (`npm run test:ui`). Everything is deterministic and offline; no model calls are made.

## Latest result — 20 September 2026

Production build passed, all 61 Node tests passed and all 27 UI tests passed (88 total). Coverage includes the original lessons and provider tests as well as exploratory routines, resource accounting, commitments, local claim propagation, correction provenance, archive-wide retrieval, scheduled ramps, import validation, paired comparisons, storage failures, and pausing/retaining Explore when switching modes.

The command-line shortage experiment ran three paired seeds (42, 73, 101) for 168 hours. Lower production increased hunger and broken commitments in each pair. Separate rumour runs injected a report at hour 0 and a correction at hour 48, continued to hour 168, and successfully round-tripped their saved histories. Believer counts before/after correction were 3/0, 4/0 and 1/0. These are deterministic simulation checks, not calibrated behavioural findings.

## Original learning app — 14 September 2026

At the time, the engine/provider/experiment suite passed 38 tests and the React interface suite passed 7 tests (45 total); TypeScript and the production build passed. Automated coverage includes deterministic replay, immutable transitions, private memory, synchronous opinion updates, source-grounded reflection, closure/attendance rules, exact retrieval controls, individual parameters, bounded retention, input validation, mocked provider failures/budgets/timeouts, and React lesson/control/persistence flows. These tests are included in the current 88.

The dependency audit reported zero vulnerabilities. Runtime fonts are bundled locally, so the offline interface does not fetch Google Fonts. The CLI was exercised with a complete 24-turn scenario. Static SVG artwork was rendered separately and inspected; that does not verify the browser layout.

### Corrections made during integration

- Retrieval depth originally truncated storage. It now ranks all retained memories and selects the requested number; zero does not erase history.
- Removed a second hidden decision-context cap. The inspector must describe the actual evidence supplied.
- Historical provider context is limited to recorded witnesses, preventing a newly arrived resident from learning earlier private conversations.
- World controls align with engine ranges; invalid values and corrupted saves are rejected.
- The town journal omits internal JSON decision-audit records while retaining them in saved engine history.
- Added portable saves, session replay, equal-length checkpoint comparisons, individual sociability, notebook persistence and dialog keyboard containment.
- Upgraded the test runner after the dependency audit reported an advisory in its mocking package.

## Browser check — 24 December 2026

The interface was loaded in a real browser for the first time: Chrome Headless Shell (Chromium, Playwright build 1259) driven by Playwright against `npm run dev`, at 1440×900 and 390×844 CSS pixels. Explore (after six steps) and each of the six Learn lessons were screenshotted at both widths. An automated pass checked console errors, horizontal overflow, clipped text, text contrast against WCAG AA, heading order, unlabelled controls and keyboard focus outlines. A second pass in Explore created a checkpoint, closed a location, advanced, ran a comparison and opened the More menu and every control section.

Found and fixed: at 390px the Learn map's decorative caption overlapped the "Select a resident" hint and its compass sat behind the zoom controls; the Learn toast wrapped into a narrow column; several Learn text colours were below AA (lowest 3.6:1); the Learn sidebar used an h2 before the page h1. Explore was redesigned around the map and playback (one Controls drawer with collapsible sections, rarely used actions under Advanced and a More menu, collapsible event feed) with an 11px minimum text size. After the changes: no console errors or warnings, no horizontal overflow and no AA contrast failures in Explore or Learn apart from a decorative "/" separator. Production build, 61 Node tests and 27 UI tests pass.

## Browser check — 27 December 2026

Desktop Google Chrome (not headless shell) driven by Playwright against `vite` and the optional policy server (`src/server.ts`, no provider configured), at 1280×800 and 390×844. Flows exercised at both widths: step, checkpoint, lower food production, advance 24 hours, compare (food fell by 6.1 units against the baseline), Escape to close, play and pause, select a resident on the map, switch to Learn, step, open and close Settings, and switch back.

Found and fixed: the page requested a missing `/favicon.ico` (404 in the console; an inline SVG icon is now declared); the event feed read "All 1 are retained" on a fresh world; Learn settings told users to start the server even when it was already running without a model (the two cases now show different guidance, and a stray space before a full stop was removed). Explore had no first-run explanation of what the world is or what to try; a dismissible "New here?" card now gives three concrete steps and points to Learn, and stays dismissed once closed. After the changes: no console errors or failed requests, no horizontal overflow at either width. Production build, 61 Node tests and 29 UI tests pass.

## Not checked

- Only Chromium was used, headless. Safari, Firefox, real mobile devices, touch input, zoomed text and tablet widths (roughly 600–1100px) were not checked visually.
- No screen reader was used. Heading order, labels and focus were checked programmatically, and map residents rely on their own SVG focus rings.
- Learn still uses 7–9px uppercase labels; they pass contrast but are small. Its layout was checked, not redesigned.
- Long sessions (hundreds of events, many claims and schedules) were not checked visually.
- The optional provider path was tested with mock responses only. No live model calls, billing checks, external deployment or human-fidelity validation were performed. Explore makes no model calls.

## Implementation limits

Fixed six-resident population; abstract food economy; explicit rule policy; structured claims and commitments; no model-generated dialogue or political institutions. Complete events and memories remain in the active world up to documented engine limits, while browser saves are explicit and storage-limited. The interface caps imports at 10 MB and warns on failed saves. See [EXPLORATION.md](EXPLORATION.md) for mechanics and [HANDOFF.md](HANDOFF.md) for restart instructions and next steps.

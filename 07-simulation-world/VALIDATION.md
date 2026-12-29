# Validation

## How to re-run

From this directory:

```console
npm ci
npm run check
npm run explore:experiment -- --seeds 42,73,101 --turns 168
npx tsx scripts/opinion-camps.ts      # lesson 7 camp counts, seeds 1-40 (about 10 seconds)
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

## Lesson 7 (bounded confidence) — 28 December 2026

Lesson 7 lets a learner run project 01's Deffuant-Weisbuch rule in the town. The opinion update itself was already in the engine (pairs within the confidence bound each move by the susceptibility share of their gap, from the same pre-turn snapshot); the lesson sets project 01's parameters (susceptibility 0.5 = mu, random encounters = complete graph) and adds a per-turn record of the six opinions, a camp count using project 01's gap rule (0.02) and a small chart. The README maps each parameter and lists where the town differs from project 01.

What was checked, and how:

- **Lessons 1–6 are unchanged.** Before any edit, the JSON of 60-turn histories was hashed for lessons 1–6 and seeds 0, 42, 73, 101 and 871 (30 runs). After the change all 30 digests are identical. The recorded opinions are written only for lesson 7, so lesson 1–6 metrics and saves keep their shape. A new test pins the combined digest for seeds 42, 73 and 101. One existing assertion changed: the settings test used `createWorld(1, 7)` as its out-of-range lesson and now uses 8.
- **The rule matches project 01.** Engine tests drive reciprocal talks directly: a pair 0.12 apart under a 0.15 bound meets at the midpoint; a pair 0.5 apart does not move; susceptibility 0.25 moves each partner a quarter of the gap.
- **Determinism and storage.** Lesson 7 replays identically across batch splits and JSON save/restore; a different seed gives a different history. Saves with a missing, short, out-of-range or inconsistent opinion record are rejected, as is an opinion record on a lesson 1–6 save. After 1,005 turns the metrics window still holds exactly 1,000 samples.
- **The promised outcome.** For seeds 42, 73, 101, 7 and 2026 (named in the tests): bound 0.5 ends in one camp, bound 0.15 in three or four, 36 more turns change nothing, bound 0.1 leaves every opinion where it started (the starting gap is 0.14), and camps never increase as the bound rises through 0.1, 0.15, 0.2, 0.25, 0.3 and 0.5. Over seeds 1–40 (`scripts/opinion-camps.ts`), mean camps after 36 turns are 6.00, 3.40, 3.40, 2.50, 1.93, 1.57, 1.48 and 1.00 for bounds 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40 and 0.50; counts at turn 36 equal those at turn 72, and a one-off run to turn 200 agreed.
- **Why the evenly spaced start.** A design trial with six uniform random starting opinions (as in project 01's 500-agent runs) left two camps at bound 0.5 in 17 of 40 seeds, so a single seed often hid the trend. The lesson keeps the town's existing start (0.15 to 0.85 in steps of 0.14) and says so in its guide. With that start and susceptibility 0.5, every gap is a multiple of 0.07 divided by a power of two, so among the slider's 0.05 steps only 0.35 and 0.70 can equal a gap exactly; the town's ≤ test (project 01 uses <) then decides it, the same way every run.
- **Interface.** Vitest tests select lesson 7, check its starting controls and readout, run the guide's experiment for seed 42 (three camps at 0.15 against one in the Compare baseline), check the guide's limits note and project 01 link, the 36-turn gate on Mark as explored, notes in the guide and notebook, and progress out of seven lessons after a remount. The CLI was run with `--lesson 7 --turns 36` and interactively (checkpoint, `set confidenceBound 0.15`, `step 36`, `compare`, `guide`).
- **Browser.** Chrome Headless Shell (Playwright build 1259) against `vite` at 1440×900 and 390×844: the lesson's start, guide (top, limits, link), mid-run and end of the 0.15 experiment, Compare and notebook, plus a 0.25 run at turns 6 and 36. No console errors, warnings or failed requests; no horizontal overflow; the readout's text contrast is 6.8:1 or better at 10–12px.

After the changes: production build, 68 Node tests and 32 UI tests pass.

Not established by this lesson: anything about whether learners understand bounded confidence better after using it; anything about project 01's floor(1/(2 eps)) rule, which needs many more agents than six; anything about people or language-model agents.

## Interface polish — 29 December 2026

Chrome Headless Shell (Playwright build 1259) against `vite`, without the optional policy server. Before and after each change, Learn was screenshotted at 1440×900 and 390×844, and the sidebar was also measured at 1280×800, 1366×768, 1280×720 and 1000×768 with lesson 7 restored from a reload. An automated pass over Explore and Learn at 1440×900, 1280×720 and 390×844 (Learn with its guide, notebook, settings and Compare open; Explore with every section and the More menu open) checked horizontal overflow, clipped text, tap targets under 24px, keyboard focus outlines over the first 60 tab stops and text contrast against WCAG AA. Every string literal and JSX text in `src` was listed with the TypeScript parser and searched for stray `?` and mojibake.

Found and fixed:

- **Mis-encoded text.** The storage warning read "Storage full ? export your world" and the Compare small print "0?0.5". They now use an em dash and an en dash, as elsewhere in the app. No other cases were found. The Explore intro still said the Learn tab has six lessons; it says seven.
- **Notices covering text.** A notice floated over the bottom of the screen for 4.5 seconds, on top of the end of the lesson guide (on a phone, its last lines) and of the town journal. With a dialog open, the notice is now laid out below the dialog, which shrinks to make room: at 390×844 the guide ends at y = 776 and the notice starts at 788; at 1440×900, 819 and 831. Without a dialog the notice still floats at the bottom, and the page ends with 72px of room for it, so the journal and the last controls can be scrolled clear (at 1440×900 the journal now ends at 782 and the notice starts at 836). The notice keeps `role="status"`.
- **Sidebar past the first screen.** With lesson 7 active at 1440×900, the lesson list ran to y = 946 and the closing card started at 1,335, below the fold; on a phone, the active lesson sat off-screen in the lesson strip. The sidebar is now a sticky panel the height of the first screen: the lesson list scrolls inside it, the card stays at its foot, and the current lesson is scrolled into view (without moving the page) when it changes or the page loads. Spacing is slightly tighter. All seven lessons fit without scrolling at 1440×900; at 1280×800, 1366×768 and 1280×720, 6, 5 and 5 lessons show at once, the card stays on screen and the current lesson is always in view. On screens 820px tall or less, the course and card taglines are dropped to make room. The active lesson now has `aria-current`.
- **Smaller defects.** On the phone, the 1×/2×/4× speed buttons (18–20 × 22px, side by side), the journal filters (22px tall), "How this world works" (15px tall) and the World controls heading (17px tall) are now at least 28px (32px for the heading). The notice's dismiss button is 24px square (was 26 × 16). Lesson focus rings are drawn inside the button so the scrolling list cannot clip them. The narrower-width sizes for the sidebar title still targeted an `h2` replaced earlier, so the title wrapped to three lines at tablet widths; they now apply. "Deterministic · free · ready now" under the selected policy in Settings was 4.2:1 and is now 5.0:1.

After the changes: no horizontal overflow in either mode at any of the three sizes; no AA contrast failures apart from the decorative "/" and disabled buttons; every HTML control showed a focus outline. Opening Learn's Settings without the policy server logs one failed `/api/status` request (the Vite proxy answers 500), as before; nothing else was logged. Five UI tests were added (`tests/interface-ui.test.tsx`): the corrected strings and the Explore lesson count; the lesson list scrolling to the current lesson, with layout values supplied because jsdom has none; and the notice sitting outside and after an open dialog. The engine, lessons and seeded outcomes were not changed; the lesson 1–6 digest test passes unchanged.

After the changes: production build, 68 Node tests and 37 UI tests pass.

Listed, not changed (larger, or a matter of taste):

- Without a dialog, a notice can still cover whatever is at the bottom of the screen mid-scroll for its 4.5 seconds. Removing that entirely would mean an in-page notice line, as Explore has.
- At 1440×900 the lesson list fits with no spare height; a few pixels more text height (another browser or font) would bring back a short scroll. On shorter screens nothing marks that the list scrolls beyond its thin scrollbar.
- When the page is scrolled down, the sticky sidebar leaves a band of up to 125px below the card, because its height matches the first screen.
- The storage-full warning is hidden below 1021px wide, along with the "saved locally" status, so phone and tablet users are not told that saving failed.
- Map residents are about 18–24 × 26–39px on the phone, and Explore's range inputs use the browser's default thumb on a 5px track.
- Compare shows an empty "Your interventions since the checkpoint" heading when nothing changed.
- On the map, a resident standing at Hobbs Café can cover part of its label.

## Not checked

- Only Chromium was used, headless. Safari, Firefox, real mobile devices, touch input, zoomed text and tablet widths (roughly 600–1100px) were not checked visually.
- No screen reader was used. Heading order, labels and focus were checked programmatically, and map residents rely on their own SVG focus rings.
- Learn still uses 7–9px uppercase labels; they pass contrast but are small. Its layout was checked, not redesigned.
- Long sessions (hundreds of events, many claims and schedules) were not checked visually.
- The optional provider path was tested with mock responses only. No live model calls, billing checks, external deployment or human-fidelity validation were performed. Explore makes no model calls.

## Implementation limits

Fixed six-resident population; abstract food economy; explicit rule policy; structured claims and commitments; no model-generated dialogue or political institutions. Complete events and memories remain in the active world up to documented engine limits, while browser saves are explicit and storage-limited. The interface caps imports at 10 MB and warns on failed saves. See [EXPLORATION.md](EXPLORATION.md) for mechanics and [HANDOFF.md](HANDOFF.md) for restart instructions and next steps.

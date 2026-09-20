# Implementation review

## Closeout — 20 September 2026

Re-ran `npm run check` before publication: production build passed, all 61 Node tests passed, and all 27 UI tests passed (88 total). Reviewed both Herdr worker session handoffs: all changes were integrated, both workers were idle, and their panes were closed. Removed the one-off local diagnostic script; generated artwork and installed dependencies remain local and ignored. The development server was already stopped. See [HANDOFF.md](HANDOFF.md) for restart instructions and the remaining visual acceptance/model-policy work.

## Exploration mode — 17 September 2026

Built with two background Herdr Codex panes for the exploration engine and console; the parent implemented mode integration, paired experiment helpers, the command-line runner, documentation and final verification.

`npm run check` passed: TypeScript and the production build, 61 Node tests, and 27 React interaction tests across three suites (88 tests total). This includes the original lessons and provider tests as well as exploratory routines, resource accounting, commitments, local claim propagation, correction provenance, archive-wide retrieval, scheduled ramps, import validation, paired comparisons, storage failures, and pausing/retaining Explore when switching modes.

The command-line shortage experiment ran three paired seeds (42, 73, 101) for 168 hours. Lower production increased hunger and broken commitments in each pair. Separate rumour runs injected a report at hour 0 and a correction at hour 48, continued to hour 168, and successfully round-tripped their saved histories. Believer counts before/after correction were 3/0, 4/0 and 1/0. These are deterministic simulation checks, not calibrated behavioural findings.

The local development server returned HTTP 200. Browser discovery returned no available browsers; the installed native computer-use runtime reported its native pipe unavailable. No full browser visual acceptance was performed. Interaction tests exercise a simulated DOM, not actual desktop/mobile rendering. No model calls or external deployment were performed for Explore.

Implementation limits: fixed six-resident population; abstract food economy; explicit rule policy; structured claims and commitments; no model-generated dialogue or political institutions. Complete events and memories remain in the active world up to documented engine limits, while browser saves are explicit and storage-limited. The interface caps imports at 10 MB and warns on failed saves. See [EXPLORATION.md](EXPLORATION.md).

## Original learning app

14 September 2026. Coordinated through three Herdr Codex panes: town renderer, simulation engine, and optional provider/server. The parent agent built and reviewed their integration, the lesson interface and CLI.

## Corrections made during integration

- Retrieval depth originally truncated storage. It now ranks all retained memories and selects the requested number; zero does not erase history.
- Removed a second hidden decision-context cap. The inspector must describe the actual evidence supplied.
- Historical provider context is limited to recorded witnesses, preventing a newly arrived resident from learning earlier private conversations.
- World controls align with engine ranges; invalid values and corrupted saves are rejected.
- The town journal omits internal JSON decision-audit records while retaining them in saved engine history.
- Added portable saves, session replay, equal-length checkpoint comparisons, individual sociability, notebook persistence and dialog keyboard containment.
- Upgraded the test runner after the dependency audit reported an advisory in its mocking package.

## Checks

The engine/provider/experiment suite passed 38 tests; the React interface suite passed 7 tests (45 total). TypeScript and the production build passed. Automated coverage includes deterministic replay, immutable transitions, private memory, synchronous opinion updates, source-grounded reflection, closure/attendance rules, exact retrieval controls, individual parameters, bounded retention, input validation, mocked provider failures/budgets/timeouts, and React lesson/control/persistence flows.

The dependency audit reports zero vulnerabilities. Runtime fonts are bundled locally, so the offline interface does not fetch Google Fonts. Morning, afternoon and night town artwork renders are available under ignored `.local/`.

The CLI was exercised with a complete 24-turn scenario. Static SVG artwork was rendered separately and visually inspected. These are distinct checks: rendering the SVG does not verify the whole browser layout or browser-specific behaviour.

## Verification limits

The browser connector exposed no browser. Windows Computer Use then stopped the local browser review because automatic URL verification could not confidently identify the active URL. No alternate browser automation was used to work around that restriction. Consequently, full desktop/mobile browser visual acceptance remains unverified.

The optional provider path was tested with mock responses only. No live model calls, billing checks, external deployment or human-fidelity validation were performed. The default rule-driven game and lesson flows do not require those services.

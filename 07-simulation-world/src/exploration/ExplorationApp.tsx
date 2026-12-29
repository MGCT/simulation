import { useEffect, useMemo, useRef, useState, type ChangeEvent, type CSSProperties } from 'react';
import { IsometricWorld } from '../components/IsometricWorld';
import { LOCATIONS, type LocationId } from '../types';
import {
  cancelScheduledIntervention,
  createExploreWorld,
  getResidentEvidence,
  intervene,
  parseExploreWorld,
  scheduleIntervention,
  stepExploreWorld,
  toMapWorld,
} from './engine';
import { compareExploreBranch, sharesExploreCheckpoint } from './experiments';
import { DIALS, type Dial, type ExploreMetric, type ExploreWorld, type Intervention } from './types';
import './exploration.css';

export const EXPLORE_SAVE_KEY = 'small-world-exploration-save-v1';
export const EXPLORE_CHECKPOINT_KEY = 'small-world-exploration-checkpoint-v1';
export const EXPLORE_INTRO_KEY = 'small-world-exploration-intro-v1';
export const MAX_IMPORT_BYTES = 10 * 1024 * 1024;
type Notice = { tone: 'info' | 'error' | 'warning'; text: string };
type Comparison = { baseline: ExploreWorld; branch: ExploreWorld };
const dialEntries = Object.entries(DIALS) as [Dial, (typeof DIALS)[Dial]][];
const message = (error: unknown) =>
  error instanceof Error ? error.message : 'An unexpected error occurred.';
const clock = (turn: number) =>
  `Day ${Math.floor((turn + 8) / 24) + 1} · ${String((turn + 8) % 24).padStart(2, '0')}:00`;
const number = (value: number) => (Number.isInteger(value) ? String(value) : value.toFixed(1));

function readWorld(raw: string, enforceImportLimit = false): ExploreWorld {
  if (enforceImportLimit && new Blob([raw]).size > MAX_IMPORT_BYTES)
    throw new Error('This world exceeds the 10 MB import limit.');
  const result = parseExploreWorld(JSON.parse(raw));
  if (!result) throw new Error('This is not a valid exploration world.');
  return result;
}

function loadInitial(): { world: ExploreWorld; checkpoint: ExploreWorld | null; notice: Notice } {
  let world = createExploreWorld();
  let checkpoint: ExploreWorld | null = null;
  const warnings: string[] = [];
  let loaded = false;
  try {
    const raw = localStorage.getItem(EXPLORE_SAVE_KEY);
    if (raw) {
      world = readWorld(raw);
      loaded = true;
    }
  } catch (error) {
    warnings.push(`Saved world could not be loaded: ${message(error)}`);
  }
  try {
    const raw = localStorage.getItem(EXPLORE_CHECKPOINT_KEY);
    if (raw) {
      const candidate = readWorld(raw);
      if (sharesExploreCheckpoint(candidate, world)) checkpoint = candidate;
      else warnings.push('The stored checkpoint does not belong to this world. Create a new checkpoint.');
    }
  } catch (error) {
    warnings.push(`Checkpoint could not be loaded: ${message(error)}`);
  }
  return {
    world,
    checkpoint,
    notice: warnings.length
      ? { tone: 'warning', text: warnings.join(' ') }
      : {
          tone: 'info',
          text: loaded
            ? 'Saved exploration loaded. Playback is paused.'
            : 'A fresh world is ready. Change a condition and watch what follows.',
        },
  };
}

const chartSpecs = [
  { key: 'food', label: 'Total food', unit: 'units', color: '#c2dd9b' },
  { key: 'meanHunger', label: 'Mean hunger', unit: '/ 100', color: '#efb192' },
  { key: 'believers', label: 'Rumour believers', unit: 'residents', color: '#b5b2ef' },
  { key: 'fulfilled', label: 'Fulfilled promises', unit: 'total', color: '#8dcdd0' },
] as const;

function latest(world: ExploreWorld): Pick<ExploreMetric, 'food' | 'meanHunger' | 'believers' | 'fulfilled'> {
  // Every engine mutation records a metric, including interventions between hours.
  // Use its definition of rumour believers so headline values match the charts.
  return world.metrics[world.metrics.length - 1];
}

function MetricChart({ world, spec }: { world: ExploreWorld; spec: (typeof chartSpecs)[number] }) {
  const samples: ExploreMetric[] = [];
  for (let i = world.metrics.length - 1; i >= 0 && samples.length < 120; i--) {
    const metric = world.metrics[i];
    if (!samples.length || samples[samples.length - 1].turn !== metric.turn) samples.push(metric);
  }
  samples.reverse();
  const values = samples.map(sample => sample[spec.key]);
  const high = Math.max(1, ...values);
  const firstTurn = samples[0]?.turn ?? 0;
  const span = Math.max(1, (samples.at(-1)?.turn ?? 0) - firstTurn);
  const points = samples
    .map(sample => `${8 + ((sample.turn - firstTurn) / span) * 224},${53 - (sample[spec.key] / high) * 44}`)
    .join(' ');
  return (
    <article className="explore-metric" style={{ '--chart-color': spec.color } as CSSProperties}>
      <h3>{spec.label}</h3>
      <div className="explore-metric-value">
        {number(latest(world)[spec.key])}
        <small>{spec.unit}</small>
      </div>
      <svg
        viewBox="0 0 240 64"
        role="img"
        aria-label={`${spec.label} trend, last ${samples.length} hourly samples; range 0 to ${number(high)}`}
      >
        <path d="M 8 54 H 232 M 8 10 H 232" className="explore-chart-grid" />
        {samples.length > 1 ? (
          <polyline points={points} fill="none" stroke="currentColor" strokeWidth="2.5" />
        ) : (
          <circle cx="8" cy={values.length ? 53 - (values[0] / high) * 44 : 53} r="3" fill="currentColor" />
        )}
      </svg>
      <div className="explore-chart-axis">
        <span>Hour {samples[0]?.turn ?? 0}</span>
        <span>Hour {samples.at(-1)?.turn ?? 0}</span>
      </div>
    </article>
  );
}

export default function ExplorationApp({ active = true }: { active?: boolean } = {}) {
  const [initial] = useState(loadInitial);
  const [world, setWorld] = useState(initial.world);
  const worldRef = useRef(world);
  const [checkpoint, setCheckpoint] = useState(initial.checkpoint);
  const [notice, setNotice] = useState(initial.notice);
  const [showIntro, setShowIntro] = useState(() => {
    try {
      return localStorage.getItem(EXPLORE_INTRO_KEY) !== 'dismissed';
    } catch {
      return true;
    }
  });
  const dismissIntro = () => {
    setShowIntro(false);
    try {
      localStorage.setItem(EXPLORE_INTRO_KEY, 'dismissed');
    } catch {
      // Storage can be unavailable (private mode); the card stays hidden for this visit.
    }
  };
  const [playing, setPlaying] = useState(false);
  const playingRef = useRef(false);
  const activeRef = useRef(active);
  activeRef.current = active;
  const [dirty, setDirty] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [selectedId, setSelectedId] = useState(world.agents[0]?.id ?? '');
  const [selectedLocation, setSelectedLocation] = useState<LocationId | null>(null);
  const [seed, setSeed] = useState(String(world.seed));
  const [rampDial, setRampDial] = useState<Dial>('resourceRate');
  const [rampValue, setRampValue] = useState('1');
  const [rampDelay, setRampDelay] = useState('1');
  const [rampDuration, setRampDuration] = useState('6');
  const [claimId, setClaimId] = useState('');
  const [filter, setFilter] = useState('all');
  const [comparison, setComparison] = useState<Comparison | null>(null);
  // Start with the resident section collapsed on narrow screens so every control section is visible below the map.
  const [compact] = useState(
    () => typeof window.matchMedia === 'function' && window.matchMedia('(max-width: 900px)').matches,
  );
  const [busy, setBusy] = useState<'compare' | 'import' | null>(null);
  const busyRef = useRef(false);
  const operation = useRef(0);
  const comparisonAbort = useRef<AbortController | null>(null);
  const menuRef = useRef<HTMLDetailsElement>(null);
  const resident = world.agents.find(agent => agent.id === selectedId) ?? world.agents[0];
  const evidence = useMemo(
    () => (resident ? getResidentEvidence(world, resident.id) : []),
    [world, resident],
  );
  const mapWorld = useMemo(() => toMapWorld(world), [world]);
  const selectedClaim =
    world.claims.find(claim => claim.id === claimId) ??
    world.claims.find(claim => claim.correctedTurn === null);
  const eligibleCheckpoint = useMemo(() => sharesExploreCheckpoint(checkpoint, world), [checkpoint, world]);
  const elapsed = checkpoint ? world.turn - checkpoint.turn : 0;
  const nameOf = (id: string) => world.agents.find(agent => agent.id === id)?.name ?? id;

  function pause() {
    playingRef.current = false;
    setPlaying(false);
  }
  function fail(error: unknown, prefix = '') {
    pause();
    setNotice({ tone: 'error', text: prefix + message(error) });
  }
  function commit(next: ExploreWorld) {
    worldRef.current = next;
    setWorld(next);
    setComparison(null);
    setDirty(true);
  }
  function change(action: (current: ExploreWorld) => ExploreWorld, success?: string) {
    if (busyRef.current) return;
    try {
      commit(action(worldRef.current));
      if (success) setNotice({ tone: 'info', text: success });
    } catch (error) {
      fail(error);
    }
  }
  function apply(intervention: Intervention) {
    change(
      current => intervene(current, intervention),
      'Intervention applied and recorded in the full event history.',
    );
  }
  function advance(count = 1) {
    change(current => stepExploreWorld(current, count));
  }
  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => {
      if (activeRef.current && playingRef.current && !busyRef.current) advance();
    }, 1200 / speed);
    return () => window.clearInterval(timer);
    // The timer reads the latest world and lock through refs.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [playing, speed]);
  useEffect(() => {
    if (!active) pause();
  }, [active]);
  useEffect(() => {
    // Close the experiment menu on an outside click, like a native menu.
    const close = (event: PointerEvent) => {
      const menu = menuRef.current;
      if (menu?.open && !menu.contains(event.target as Node)) menu.open = false;
    };
    document.addEventListener('pointerdown', close);
    return () => document.removeEventListener('pointerdown', close);
  }, []);
  useEffect(() => {
    if (!dirty) return;
    const warn = (event: BeforeUnloadEvent) => {
      event.preventDefault();
      event.returnValue = '';
    };
    window.addEventListener('beforeunload', warn);
    return () => window.removeEventListener('beforeunload', warn);
  }, [dirty]);
  useEffect(
    () => () => {
      operation.current++;
      comparisonAbort.current?.abort();
      playingRef.current = false;
    },
    [],
  );

  function save() {
    try {
      localStorage.setItem(EXPLORE_SAVE_KEY, JSON.stringify(worldRef.current));
      if (checkpoint) localStorage.setItem(EXPLORE_CHECKPOINT_KEY, JSON.stringify(checkpoint));
      else localStorage.removeItem(EXPLORE_CHECKPOINT_KEY);
      setDirty(false);
      setNotice({
        tone: 'info',
        text: 'World and checkpoint saved on this device, including the full event history.',
      });
    } catch (error) {
      pause();
      setNotice({
        tone: 'warning',
        text: `Save did not complete. Your world is still in memory; export JSON to keep it. ${message(error)}`,
      });
    }
  }
  function captureCheckpoint() {
    pause();
    const captured = structuredClone(worldRef.current);
    setCheckpoint(captured);
    setComparison(null);
    setDirty(true);
    try {
      localStorage.setItem(EXPLORE_CHECKPOINT_KEY, JSON.stringify(captured));
      // Keep the saved branch at this checkpoint so reloads retain a valid pair.
      localStorage.setItem(EXPLORE_SAVE_KEY, JSON.stringify(captured));
      setDirty(false);
      setNotice({
        tone: 'info',
        text: `Checkpoint saved at hour ${captured.turn}. Change conditions, advance time, then compare.`,
      });
    } catch (error) {
      setNotice({
        tone: 'warning',
        text: `Checkpoint captured in memory, but device storage failed. ${message(error)}`,
      });
    }
  }
  function restoreCheckpoint() {
    pause();
    try {
      if (!checkpoint || !sharesExploreCheckpoint(checkpoint, worldRef.current))
        throw new Error('This checkpoint is not part of the current world history.');
      commit(structuredClone(checkpoint));
      setSeed(String(checkpoint.seed));
      setNotice({ tone: 'info', text: 'Checkpoint restored. Playback is paused; save to keep this branch.' });
    } catch (error) {
      fail(error);
    }
  }
  function restoreSave() {
    pause();
    try {
      const raw = localStorage.getItem(EXPLORE_SAVE_KEY);
      if (!raw) throw new Error('No saved exploration exists on this device yet.');
      const restored = readWorld(raw);
      let restoredCheckpoint: ExploreWorld | null = null;
      let warning = '';
      try {
        const rawCheckpoint = localStorage.getItem(EXPLORE_CHECKPOINT_KEY);
        if (rawCheckpoint) {
          const candidate = readWorld(rawCheckpoint);
          if (sharesExploreCheckpoint(candidate, restored)) restoredCheckpoint = candidate;
          else warning = ' The stored checkpoint belongs to another history and was not loaded.';
        }
      } catch (error) {
        warning = ` The checkpoint could not be loaded: ${message(error)}`;
      }
      commit(restored);
      setCheckpoint(restoredCheckpoint);
      setSeed(String(restored.seed));
      setDirty(false);
      setNotice({
        tone: warning ? 'warning' : 'info',
        text: `Saved world restored. Playback is paused.${warning}`,
      });
    } catch (error) {
      fail(error, 'Restore failed: ');
    }
  }
  async function compare() {
    pause();
    setComparison(null);
    if (!checkpoint) {
      fail(new Error('Create a checkpoint before comparing.'));
      return;
    }
    const id = ++operation.current;
    const controller = new AbortController();
    comparisonAbort.current = controller;
    busyRef.current = true;
    setBusy('compare');
    setNotice({
      tone: 'info',
      text: `Comparing ${elapsed} elapsed hours with the unchanged rule-based baseline…`,
    });
    try {
      const result = await compareExploreBranch(checkpoint, worldRef.current, controller.signal);
      if (id !== operation.current) return;
      setComparison(result);
      setNotice({
        tone: 'info',
        text: 'Comparison ready. Both branches cover exactly the same elapsed hours.',
      });
    } catch (error) {
      if (id === operation.current) fail(error, 'Comparison failed: ');
    } finally {
      if (id === operation.current) {
        busyRef.current = false;
        setBusy(null);
        comparisonAbort.current = null;
      }
    }
  }
  function cancelCompare() {
    operation.current++;
    comparisonAbort.current?.abort();
    comparisonAbort.current = null;
    busyRef.current = false;
    setBusy(null);
    setNotice({ tone: 'info', text: 'Comparison cancelled. The world is unchanged and paused.' });
  }
  async function importFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = '';
    if (!file || busyRef.current) return;
    pause();
    const id = ++operation.current;
    busyRef.current = true;
    setBusy('import');
    try {
      if (file.size > MAX_IMPORT_BYTES) throw new Error('File is too large. The import limit is 10 MB.');
      const imported = readWorld(await file.text(), true);
      if (id !== operation.current) return;
      const matching = checkpoint && sharesExploreCheckpoint(checkpoint, imported) ? checkpoint : null;
      commit(imported);
      setCheckpoint(matching);
      setSeed(String(imported.seed));
      setSelectedId(imported.agents[0]?.id ?? '');
      setNotice({
        tone: 'info',
        text: `World imported at hour ${imported.turn}. Playback is paused; save to keep it.${checkpoint && !matching ? ' The previous checkpoint does not belong to this history and was cleared.' : ''}`,
      });
    } catch (error) {
      if (id === operation.current) fail(error, 'Import failed; current world kept. ');
    } finally {
      if (id === operation.current) {
        busyRef.current = false;
        setBusy(null);
      }
    }
  }
  function exportFile() {
    let url: string | null = null;
    try {
      const blob = new Blob([JSON.stringify(worldRef.current, null, 2)], { type: 'application/json' });
      url = URL.createObjectURL(blob);
      const anchor = document.createElement('a');
      anchor.href = url;
      anchor.download = `exploration-${world.seed}-hour-${world.turn}.json`;
      anchor.click();
      setNotice({
        tone: 'info',
        text: `JSON export prepared with all ${world.events.length} events. Files above 10 MB can be archived but cannot be imported here.`,
      });
    } catch (error) {
      fail(error, 'Export failed: ');
    } finally {
      if (url) {
        const downloadUrl = url;
        window.setTimeout(() => URL.revokeObjectURL(downloadUrl), 1000);
      }
    }
  }
  function reset() {
    pause();
    try {
      const parsedSeed = Number(seed);
      if (!seed.trim() || !Number.isSafeInteger(parsedSeed) || parsedSeed < 0 || parsedSeed > 4294967295)
        throw new Error('Seed must be a whole number from 0 to 4294967295.');
      const next = createExploreWorld(parsedSeed);
      commit(next);
      setCheckpoint(null);
      setSelectedId(next.agents[0]?.id ?? '');
      setNotice({
        tone: 'info',
        text: `New world started with seed ${parsedSeed}. Playback is paused; save to replace the device save.`,
      });
    } catch (error) {
      fail(error, 'Reset failed: ');
    }
  }
  function addRamp() {
    try {
      const value = Number(rampValue);
      const delay = Number(rampDelay);
      const duration = Number(rampDuration);
      const dial = DIALS[rampDial];
      if (
        !rampValue.trim() ||
        !Number.isFinite(value) ||
        value < dial.min ||
        value > dial.max ||
        (rampDial === 'memoryDepth' && !Number.isInteger(value))
      )
        throw new Error(
          `Target must be between ${dial.min} and ${dial.max}${rampDial === 'memoryDepth' ? ' and a whole number' : ''}.`,
        );
      if (
        !rampDelay.trim() ||
        !Number.isSafeInteger(delay) ||
        delay < 1 ||
        !Number.isSafeInteger(world.turn + delay)
      )
        throw new Error('Start delay must be a positive whole number of hours.');
      if (
        !rampDuration.trim() ||
        !Number.isSafeInteger(duration) ||
        duration < 1 ||
        !Number.isSafeInteger(world.turn + delay + duration)
      )
        throw new Error('Duration must be a positive whole number of hours.');
      change(
        current =>
          scheduleIntervention(current, current.turn + delay, {
            kind: 'dial',
            field: rampDial,
            value,
            duration,
          }),
        'Dial ramp scheduled. It starts at the selected future hour.',
      );
    } catch (error) {
      fail(error, 'Could not schedule ramp: ');
    }
  }
  const recent = useMemo(() => {
    const events: ExploreWorld['events'] = [];
    for (let i = world.events.length - 1; i >= 0 && events.length < 60; i--) {
      const event = world.events[i];
      if (filter === 'all' || ['intervention', 'rumour', 'correction'].includes(event.kind))
        events.push(event);
    }
    return events;
  }, [world.events, filter]);

  const unapplied = world.schedule.filter(item => !item.applied);
  const residentCommitments = resident
    ? world.commitments.filter(item => item.fromId === resident.id || item.toId === resident.id)
    : [];

  return (
    <main className="explore-app">
      <header className="explore-header">
        <div>
          <p className="explore-eyebrow">Small World / Open laboratory</p>
          <h1>A world without a finish line.</h1>
          <p className="explore-subtitle">Change the conditions. Follow the residents. See what emerges.</p>
        </div>
        <span className="explore-policy">Rule-based simulation · No model calls</span>
      </header>
      {showIntro && (
        <section className="explore-intro" aria-labelledby="explore-intro-title">
          <div>
            <h2 id="explore-intro-title">New here? Start with one small experiment.</h2>
            <p>
              Six residents work, eat, share food, make promises and pass on rumours in a small neighbourhood.
              Nothing is scripted and no AI model is called: each hour is computed from seeded rules, so the
              same seed always replays the same history.
            </p>
            <ol>
              <li>Press +24 hours and watch food, hunger and promises change in the charts below the map.</li>
              <li>Create a checkpoint, open the Conditions panel and lower the food production dial.</li>
              <li>Press +24 hours again, then Compare branches to see your change against an unchanged baseline.</li>
            </ol>
            <p className="explore-intro-note">Prefer a guided route? The Learn tab has seven short lessons.</p>
          </div>
          <button type="button" className="explore-intro-dismiss" onClick={dismissIntro}>
            Got it
          </button>
        </section>
      )}
      <div
        className={`explore-notice explore-notice-${notice.tone}`}
        role={notice.tone === 'error' || notice.tone === 'warning' ? 'alert' : 'status'}
      >
        {notice.text}
      </div>
      <div className="explore-layout">
        <div className="explore-stage">
          <section className="explore-panel explore-map-panel" aria-labelledby="explore-map-title">
            <div className="explore-map-heading">
              <h2 id="explore-map-title">Willow neighbourhood</h2>
              <div className="explore-time">
                <strong>{clock(world.turn)}</strong>
                <span data-testid="explore-hour">
                  Hour {world.turn} · Seed {world.seed}
                </span>
              </div>
            </div>
            <div className="explore-map">
              <IsometricWorld
                world={mapWorld}
                selectedAgent={resident?.id ?? null}
                onSelectAgent={setSelectedId}
                selectedLocation={selectedLocation}
                onSelectLocation={setSelectedLocation}
                locationDescriptions={{
                  cafe: 'A gathering place for food, conversation and public notices.',
                }}
              />
              <span className="explore-map-caption">Select a resident to inspect them</span>
            </div>
            {selectedLocation && (
              <div className="explore-place">
                {LOCATIONS.find(place => place.id === selectedLocation)?.name}{' '}
                <strong>{world.closedLocations.includes(selectedLocation) ? 'Closed' : 'Open'}</strong>
              </div>
            )}
            <div className="explore-playback">
              <button
                className="explore-primary explore-play"
                disabled={!!busy}
                onClick={() => {
                  playingRef.current = !playingRef.current;
                  setPlaying(playingRef.current);
                }}
              >
                {playing ? 'Pause' : 'Play'}
              </button>
              <button
                disabled={!!busy}
                onClick={() => {
                  pause();
                  advance();
                }}
              >
                Step 1 hour
              </button>
              <button
                disabled={!!busy}
                onClick={() => {
                  pause();
                  advance(24);
                }}
              >
                +24 hours
              </button>
              <label className="explore-speed">
                Speed
                <select
                  aria-label="Playback speed"
                  value={speed}
                  onChange={event => setSpeed(Number(event.target.value))}
                >
                  <option value={1}>1×</option>
                  <option value={2}>2×</option>
                  <option value={4}>4×</option>
                </select>
              </label>
              <span className="explore-play-state" aria-live="polite">
                {busy ? 'Working…' : playing ? 'Running' : 'Paused'}
              </span>
            </div>
          </section>
          <section className="explore-panel explore-experiment" aria-labelledby="explore-experiment-title">
            <div className="explore-experiment-bar">
              <div className="explore-experiment-text">
                <h2 id="explore-experiment-title">Experiment</h2>
                <p className="explore-help">
                  {checkpoint
                    ? `Checkpoint at hour ${checkpoint.turn} · ${elapsed} hours since. Compare runs the same hours without your changes (up to 10,000).`
                    : 'Save a checkpoint, change something, then compare against an unchanged baseline.'}
                </p>
              </div>
              <div className="explore-actions">
                <button
                  disabled={!!busy}
                  onClick={() => {
                    try {
                      captureCheckpoint();
                    } catch (error) {
                      fail(error);
                    }
                  }}
                >
                  Create checkpoint
                </button>
                <button
                  disabled={!!busy || !eligibleCheckpoint || elapsed > 10000}
                  onClick={() => void compare()}
                >
                  Compare branches
                </button>
                {busy === 'compare' && <button onClick={cancelCompare}>Cancel comparison</button>}
                <details
                  className="explore-menu"
                  ref={menuRef}
                  onKeyDown={event => {
                    if (event.key === 'Escape' && menuRef.current?.open) {
                      menuRef.current.open = false;
                      menuRef.current.querySelector('summary')?.focus();
                    }
                  }}
                >
                  <summary>
                    More{dirty && <span className="explore-dot" aria-label="Unsaved changes" />}
                  </summary>
                  <div
                    className="explore-menu-list"
                    onClick={event => {
                      if ((event.target as HTMLElement).closest('button') && menuRef.current)
                        menuRef.current.open = false;
                    }}
                  >
                    <button disabled={!!busy || !eligibleCheckpoint} onClick={restoreCheckpoint}>
                      Restore checkpoint
                    </button>
                    <button disabled={!!busy} onClick={save}>
                      Save world
                    </button>
                    <button disabled={!!busy} onClick={restoreSave}>
                      Restore saved world
                    </button>
                    <p className="explore-help">
                      {dirty ? 'Unsaved changes. ' : ''}Saves stay on this device.
                    </p>
                  </div>
                </details>
              </div>
            </div>
            {comparison && (
              <div className="explore-comparison">
                <h3>Paired comparison</h3>
                <p>
                  Both branches advance {comparison.branch.turn - checkpoint!.turn} hours from hour{' '}
                  {checkpoint!.turn} to hour {comparison.branch.turn}.
                </p>
                <p className="explore-help">
                  Baseline keeps the checkpoint’s conditions and existing schedule; your branch includes later
                  interventions.
                </p>
                <table>
                  <caption className="explore-sr-only">
                    Outcome comparison at hour {comparison.branch.turn}
                  </caption>
                  <thead>
                    <tr>
                      <th scope="col">Outcome</th>
                      <th scope="col">Baseline</th>
                      <th scope="col">Your branch</th>
                      <th scope="col">Difference</th>
                    </tr>
                  </thead>
                  <tbody>
                    {chartSpecs.map(spec => {
                      const baseline = latest(comparison.baseline)[spec.key];
                      const branch = latest(comparison.branch)[spec.key];
                      return (
                        <tr key={spec.key}>
                          <th scope="row">{spec.label}</th>
                          <td>{number(baseline)}</td>
                          <td>{number(branch)}</td>
                          <td>
                            {branch > baseline ? '+' : ''}
                            {number(branch - baseline)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        </div>

        <aside
          id="explore-controls"
          className="explore-panel explore-controls"
          aria-labelledby="explore-controls-title"
        >
          <h2 id="explore-controls-title" className="explore-controls-title">
            Controls
          </h2>
          {resident && (
            <details className="explore-section explore-resident" open={!compact}>
              <summary>
                <h3>Resident</h3>
                <span className="explore-summary-meta">{resident.name}</span>
              </summary>
              <div className="explore-section-body">
                <div className="explore-resident-head">
                  <span className="explore-avatar" style={{ background: resident.color }} aria-hidden="true">
                    {resident.name.slice(0, 1)}
                  </span>
                  <label className="explore-input-label">
                    Inspect resident
                    <select value={resident.id} onChange={event => setSelectedId(event.target.value)}>
                      {world.agents.map(agent => (
                        <option value={agent.id} key={agent.id}>
                          {agent.name}
                        </option>
                      ))}
                    </select>
                  </label>
                </div>
                <p>
                  {resident.role} · {LOCATIONS.find(place => place.id === resident.location)?.name}
                </p>
                <p className="explore-help">{resident.bio}</p>
                <h4>Goal</h4>
                <p>{resident.goal}</p>
                <h4>Current activity</h4>
                <p>{resident.activity}</p>
                <dl className="explore-resources">
                  <div>
                    <dt>Food</dt>
                    <dd>{number(resident.food)}</dd>
                  </div>
                  <div>
                    <dt>Hunger</dt>
                    <dd>{number(resident.hunger)} / 100</dd>
                  </div>
                  <div>
                    <dt>Energy</dt>
                    <dd>{number(resident.energy)}</dd>
                  </div>
                </dl>
                <fieldset disabled={!!busy} className="explore-fieldset">
                  <legend className="explore-sr-only">Resident behaviour</legend>
                  {(['cooperativeness', 'skepticism'] as const).map(field => {
                    const label =
                      field === 'cooperativeness' ? 'Resident cooperation' : 'Resident skepticism';
                    return (
                      <label key={field} className="explore-dial">
                        <span>
                          {label}
                          <output>{number(resident[field])}</output>
                        </span>
                        <input
                          type="range"
                          aria-label={label}
                          min="0"
                          max="1"
                          step="0.05"
                          value={resident[field]}
                          onChange={event =>
                            apply({
                              kind: 'resident',
                              residentId: resident.id,
                              field,
                              value: Number(event.target.value),
                            })
                          }
                        />
                      </label>
                    );
                  })}
                </fieldset>
                <details className="explore-subsection" open>
                  <summary>Relationships</summary>
                  <ul className="explore-relationships">
                    {Object.entries(resident.relationships).map(([id, value]) => (
                      <li key={id}>
                        <span>{nameOf(id)}</span>
                        <strong>{number(value)}</strong>
                      </li>
                    ))}
                  </ul>
                  {!Object.keys(resident.relationships).length && (
                    <p className="explore-help">No relationships recorded yet.</p>
                  )}
                </details>
                <details className="explore-subsection">
                  <summary>Commitments</summary>
                  <ul className="explore-detail-list">
                    {residentCommitments
                      .slice(-30)
                      .reverse()
                      .map(item => (
                        <li key={item.id}>
                          {nameOf(item.fromId)} → {nameOf(item.toId)}: {number(item.amount)} food{' '}
                          <small>
                            {item.status} · due {clock(item.dueTurn)}
                          </small>
                        </li>
                      ))}
                  </ul>
                  {!residentCommitments.length && <p className="explore-help">No commitments yet.</p>}
                </details>
                <details className="explore-subsection">
                  <summary>Claim beliefs</summary>
                  <ul className="explore-detail-list">
                    {Object.entries(resident.claimBeliefs).map(([id, belief]) => (
                      <li key={id}>
                        {world.claims.find(claim => claim.id === id)?.text ?? id}
                        <small>
                          {id} · {belief}
                        </small>
                      </li>
                    ))}
                  </ul>
                  {!Object.keys(resident.claimBeliefs).length && (
                    <p className="explore-help">No claims heard yet.</p>
                  )}
                </details>
                <details className="explore-subsection" open>
                  <summary>Private evidence · {evidence.length}</summary>
                  <p className="explore-help">
                    Recorded observations and rule-generated summaries, not internal reasoning. Evidence is
                    specific to this resident; it does not expose evaluator truth.
                  </p>
                  <ul className="explore-evidence">
                    {evidence
                      .slice(-24)
                      .reverse()
                      .map(memory => (
                        <li key={memory.id}>
                          <div>
                            <span>
                              {memory.kind === 'reflection' ? 'Rule-generated summary' : 'Observation'}
                            </span>
                            <time>{clock(memory.turn)}</time>
                          </div>
                          <p>{memory.text}</p>
                          <small>
                            {memory.id}
                            {memory.sourceIds.length ? ` · Sources: ${memory.sourceIds.join(', ')}` : ''}
                          </small>
                        </li>
                      ))}
                  </ul>
                  {!evidence.length && <p className="explore-help">No private evidence recorded yet.</p>}
                </details>
              </div>
            </details>
          )}

          <details className="explore-section">
            <summary>
              <h3>Conditions</h3>
              <span className="explore-summary-meta">World dials</span>
            </summary>
            <fieldset className="explore-section-body explore-fieldset" disabled={!!busy}>
              <legend className="explore-sr-only">World dials</legend>
              {dialEntries.map(([field, dial]) => (
                <label className="explore-dial" key={field}>
                  <span>
                    {dial.label}
                    <output>{number(world.config[field])}</output>
                  </span>
                  <input
                    type="range"
                    aria-label={dial.label}
                    min={dial.min}
                    max={dial.max}
                    step={dial.step}
                    value={world.config[field]}
                    onChange={event => apply({ kind: 'dial', field, value: Number(event.target.value) })}
                  />
                  <small>{dial.description}</small>
                </label>
              ))}
              <label className="explore-check">
                <input
                  type="checkbox"
                  checked={world.config.reflection}
                  onChange={event => apply({ kind: 'reflection', value: event.target.checked })}
                />
                Reflection enabled
              </label>
              <p className="explore-help">
                Rule-generated summaries of observations can inform future actions.
              </p>
            </fieldset>
          </details>

          <details className="explore-section">
            <summary>
              <h3>Disruptions</h3>
              <span className="explore-summary-meta">Closures, food, rumours</span>
            </summary>
            <fieldset className="explore-section-body explore-fieldset" disabled={!!busy}>
              <legend className="explore-sr-only">Immediate interventions</legend>
              <h4>Location access</h4>
              <div className="explore-closures">
                {LOCATIONS.map(location => (
                  <label key={location.id} className="explore-check">
                    <input
                      type="checkbox"
                      checked={world.closedLocations.includes(location.id)}
                      onChange={event =>
                        apply({ kind: 'closure', location: location.id, closed: event.target.checked })
                      }
                    />
                    Close {location.name}
                  </label>
                ))}
              </div>
              <h4>Shared food supply</h4>
              <p className="explore-help">Current store: {number(world.foodStore)} units</p>
              <div className="explore-actions">
                <button onClick={() => apply({ kind: 'resource', amount: -20 })}>Remove 20 food</button>
                <button onClick={() => apply({ kind: 'resource', amount: 20 })}>Add 20 food</button>
              </div>
              <h4>Information & correction</h4>
              <label className="explore-input-label">
                Rumour recipient
                <select value={resident?.id ?? ''} onChange={event => setSelectedId(event.target.value)}>
                  {world.agents.map(agent => (
                    <option key={agent.id} value={agent.id}>
                      {agent.name}
                    </option>
                  ))}
                </select>
              </label>
              <div className="explore-actions">
                <button
                  disabled={!resident}
                  onClick={() => resident && apply({ kind: 'rumour', recipientId: resident.id })}
                >
                  Inject rumour
                </button>
              </div>
              <label className="explore-input-label">
                Claim to correct
                <select value={selectedClaim?.id ?? ''} onChange={event => setClaimId(event.target.value)}>
                  <option value="" disabled>
                    No uncorrected claim selected
                  </option>
                  {world.claims.map(claim => (
                    <option key={claim.id} value={claim.id}>
                      {claim.id}: {claim.text}
                      {claim.correctedTurn !== null ? ' (corrected)' : ''}
                    </option>
                  ))}
                </select>
              </label>
              <div className="explore-actions">
                <button
                  disabled={!selectedClaim || selectedClaim.correctedTurn !== null}
                  onClick={() => selectedClaim && apply({ kind: 'correction', claimId: selectedClaim.id })}
                >
                  Issue correction
                </button>
              </div>
            </fieldset>
          </details>

          <details className="explore-section">
            <summary>
              <h3>Advanced</h3>
              <span className="explore-summary-meta">
                {unapplied.length ? `${unapplied.length} scheduled · ` : ''}Ramps, files, seed
              </span>
            </summary>
            <div className="explore-section-body">
              <fieldset className="explore-fieldset" disabled={!!busy}>
                <legend>
                  <h4>Scheduled dial ramp</h4>
                </legend>
                <label className="explore-input-label">
                  Dial
                  <select
                    value={rampDial}
                    onChange={event => {
                      const field = event.target.value as Dial;
                      setRampDial(field);
                      setRampValue(String(world.config[field]));
                    }}
                  >
                    {dialEntries.map(([field, dial]) => (
                      <option key={field} value={field}>
                        {dial.label}
                      </option>
                    ))}
                  </select>
                </label>
                <div className="explore-form-grid">
                  <label className="explore-input-label">
                    Target value
                    <input
                      type="number"
                      min={DIALS[rampDial].min}
                      max={DIALS[rampDial].max}
                      step={DIALS[rampDial].step}
                      value={rampValue}
                      onChange={event => setRampValue(event.target.value)}
                    />
                  </label>
                  <label className="explore-input-label">
                    Start in hours
                    <input
                      type="number"
                      min="1"
                      step="1"
                      value={rampDelay}
                      onChange={event => setRampDelay(event.target.value)}
                    />
                  </label>
                  <label className="explore-input-label">
                    Duration in hours
                    <input
                      type="number"
                      min="1"
                      step="1"
                      value={rampDuration}
                      onChange={event => setRampDuration(event.target.value)}
                    />
                  </label>
                </div>
                <button onClick={addRamp}>Schedule ramp</button>
                <p className="explore-help">
                  Starts at {clock(world.turn + Math.max(0, Number(rampDelay) || 0))}. Ramp duration is
                  measured from that start.
                </p>
                <ul className="explore-schedule">
                  {unapplied.map(item => (
                    <li key={item.id}>
                      <div>
                        <strong>
                          {item.intervention.kind === 'dial'
                            ? `${DIALS[item.intervention.field].label} → ${item.intervention.value}`
                            : item.intervention.kind}
                        </strong>
                        <small>
                          {clock(item.turn)} · hour {item.turn}
                          {item.intervention.kind === 'dial' && item.intervention.duration
                            ? ` · ${item.intervention.duration}h ramp`
                            : ''}
                        </small>
                      </div>
                      <button
                        aria-label={`Cancel scheduled event ${item.id}`}
                        onClick={() =>
                          change(
                            current => cancelScheduledIntervention(current, item.id),
                            'Scheduled event cancelled.',
                          )
                        }
                      >
                        Cancel
                      </button>
                    </li>
                  ))}
                </ul>
                {world.ramps.map(ramp => (
                  <p className="explore-help" key={`${ramp.field}-${ramp.startTurn}`}>
                    Active: {DIALS[ramp.field].label} → {ramp.to}, ending at hour {ramp.endTurn}.
                  </p>
                ))}
              </fieldset>
              <h4>Files</h4>
              <div className="explore-actions">
                <button onClick={exportFile}>Export JSON</button>
                <label className={`explore-file-button${busy ? ' explore-disabled' : ''}`}>
                  Import JSON
                  <input
                    aria-label="Import exploration JSON"
                    type="file"
                    accept=".json,application/json"
                    disabled={!!busy}
                    onChange={event => void importFile(event)}
                  />
                </label>
              </div>
              <p className="explore-help">
                JSON includes the full event log; import limit 10 MB. Imported worlds stay paused.
              </p>
              <h4>New world</h4>
              <div className="explore-seed">
                <label htmlFor="explore-seed">World seed</label>
                <input
                  id="explore-seed"
                  type="number"
                  min="0"
                  max="4294967295"
                  step="1"
                  value={seed}
                  onChange={event => setSeed(event.target.value)}
                />
                <button disabled={!!busy} onClick={reset}>
                  Reset with seed
                </button>
              </div>
            </div>
          </details>
        </aside>

        <section className="explore-metrics" aria-labelledby="explore-metrics-title">
          <h2 id="explore-metrics-title" className="explore-sr-only">
            Vital signs
          </h2>
          {chartSpecs.map(spec => (
            <MetricChart key={spec.key} world={world} spec={spec} />
          ))}
        </section>

        <details className="explore-panel explore-feed" open>
          <summary>
            <h2>Recent events</h2>
            <span className="explore-summary-meta">{world.events.length} recorded</span>
          </summary>
          <div className="explore-feed-tools">
            <p className="explore-feed-note">
              Showing up to 60 recent matching events.{' '}
              {world.events.length === 1
                ? 'The 1 recorded event is retained for JSON export.'
                : `All ${world.events.length} are retained for JSON export.`}
            </p>
            <label className="explore-filter">
              Show
              <select
                aria-label="Event filter"
                value={filter}
                onChange={event => setFilter(event.target.value)}
              >
                <option value="all">All activity</option>
                <option value="interventions">Interventions</option>
              </select>
            </label>
          </div>
          <ol className="explore-events" aria-label="Recent event feed">
            {recent.map(event => (
              <li key={event.id}>
                <time>{clock(event.turn)}</time>
                <span className="explore-event-kind">{event.kind}</span>
                <p>{event.text}</p>
              </li>
            ))}
            {!recent.length && (
              <li className="explore-empty">
                {filter === 'all' ? 'Step the world to begin observing.' : 'No interventions recorded yet.'}
              </li>
            )}
          </ol>
        </details>
      </div>
      <footer className="explore-footer">
        An open-ended, deterministic simulation. One turn is one hour, starting at 08:00. No lessons, scores,
        or model calls.
      </footer>
    </main>
  );
}

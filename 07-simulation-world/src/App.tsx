import { useEffect, useRef, useState } from 'react';
import {
  ArrowDownToLine,
  ArrowRight,
  BookOpen,
  Check,
  ChevronDown,
  ChevronRight,
  CircleHelp,
  Clock3,
  Coffee,
  GitBranch,
  Globe2,
  Layers3,
  Maximize2,
  MessageCircle,
  Minus,
  Moon,
  Pause,
  Play,
  Plus,
  RotateCcw,
  Settings2,
  SkipForward,
  Sparkles,
  Sprout,
  Sun,
  Terminal,
  Upload,
  Users,
  X,
} from 'lucide-react';
import {
  createWorld,
  OPINION_LESSON,
  opinionCamps,
  parseWorld,
  retrieveMemories,
  setLocationClosed,
  stepWorld,
  summarize,
  updateAgent,
  updateConfig,
} from './engine';
import { LOCATIONS, type Agent, type Config, type LocationId, type Metrics, type World, type WorldEvent } from './types';
import { LESSONS } from './lessons';
import { clockTime, exportJson, readLocal, restoreWorld, SAVE_KEY, writeLocal } from './storage';
import { IsometricWorld } from './components/IsometricWorld';
import { sharesCheckpoint } from './experiments';

type Panel = 'guide' | 'compare' | 'notebook' | 'settings' | null;
type PolicyStatus = {
  configured: boolean;
  model: string | null;
  calls: number;
  maxCalls: number;
  inputTokens: number;
  outputTokens: number;
};
const EVENT_LABELS: Record<string, string> = {
  move: 'Movement',
  talk: 'Conversation',
  invite: 'Invitation',
  work: 'Work',
  rest: 'Rest',
  reflect: 'Reflection',
  plan: 'Planning',
  intervention: 'Your intervention',
  attend: 'Dinner',
};

function Trend({ values, color = '#b7d998' }: { values: number[]; color?: string }) {
  const max = 0.5,
    min = 0;
  const points = values
    .map(
      (v, i) =>
        `${8 + (i / Math.max(1, values.length - 1)) * 244},${56 - ((v - min) / Math.max(0.01, max - min)) * 43}`,
    )
    .join(' ');
  return (
    <svg className="trend" viewBox="0 0 260 65" role="img" aria-label="Metric trend over turns">
      <path d="M8 56H252" stroke="#374147" strokeDasharray="3 5" />
      <polyline points={points} stroke={color} fill="none" strokeWidth="2.2" strokeLinejoin="round" />
    </svg>
  );
}

/** Lesson 7 readout: each resident's opinion over the retained turns, and the camp count now. */
function OpinionCamps({
  agents,
  history,
  bound,
}: {
  agents: Agent[];
  history: Metrics[];
  bound: number;
}) {
  const samples = history.filter(m => m.opinions);
  const camps = opinionCamps(agents.map(a => a.opinion));
  const first = samples[0]?.turn ?? 0,
    last = samples.at(-1)?.turn ?? 0;
  const x = (turn: number) => ((turn - first) / Math.max(1, last - first)) * 300;
  const y = (opinion: number) => 2 + (1 - opinion) * 96;
  const label = `${camps} ${camps === 1 ? 'camp' : 'camps'}`;
  return (
    <section className="opinion-camps" aria-label="Opinion camps">
      <div className="section-bar">
        <h2>
          <Users size={16} /> Opinion camps
        </h2>
        <span className="camp-count" data-testid="camp-count">
          <strong>{label}</strong> · bound {bound.toFixed(2)}
        </span>
      </div>
      <div className="camp-plot">
        <span className="camp-axis" aria-hidden="true">
          <span>100%</span>
          <span>50%</span>
          <span>0%</span>
        </span>
        <svg
          className="camp-chart"
          viewBox="0 0 300 100"
          preserveAspectRatio="none"
          role="img"
          aria-label={`Each resident's support for community dinners from turn ${first} to ${last}. ${label} now.`}
        >
          {[0, 0.5, 1].map(v => (
            <path
              key={v}
              d={`M0 ${y(v)}H300`}
              stroke="#2f3a3d"
              strokeDasharray={v === 0.5 ? '3 5' : undefined}
              vectorEffect="non-scaling-stroke"
            />
          ))}
          {agents.map((a, i) => (
            <polyline
              key={a.id}
              points={samples.map(m => `${x(m.turn)},${y(m.opinions![i])}`).join(' ')}
              stroke={a.color}
              fill="none"
              strokeWidth="2"
              strokeLinejoin="round"
              vectorEffect="non-scaling-stroke"
            />
          ))}
        </svg>
        <span className="camp-turns" aria-hidden="true">
          <span>Turn {first}</span>
          <span>Turn {last}</span>
        </span>
      </div>
      <p className="camp-note">
        One line per resident: support for community dinners. Lines that join share a view. A camp is a
        group whose views sit within 2 points of each other, the rule project 01 uses.
      </p>
    </section>
  );
}

export default function App() {
  const [world, setWorld] = useState<World>(restoreWorld);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [selectedAgent, selectAgent] = useState<string | null>('ada');
  const [selectedLocation, selectLocation] = useState<LocationId | null>(null);
  const [inspectorTab, setInspectorTab] = useState<'overview' | 'memories' | 'decision'>('overview');
  const [panel, setPanel] = useState<Panel>(null);
  const [controlsOpen, setControlsOpen] = useState(false);
  const [journalFilter, setJournalFilter] = useState('all');
  const [checkpoint, setCheckpoint] = useState<World | null>(() => {
    try {
      const v = readLocal<unknown>('small-world-checkpoint', null);
      return v ? parseWorld(v) : null;
    } catch {
      return null;
    }
  });
  const [completed, setCompleted] = useState<number[]>(() => {
    const stored = readLocal<unknown>('small-world-completed', []);
    return Array.isArray(stored)
      ? stored.filter(
          (n): n is number => typeof n === 'number' && Number.isInteger(n) && n >= 1 && n <= LESSONS.length,
        )
      : [];
  });
  const [notes, setNotes] = useState<Record<string, string>>(() => readLocal('small-world-notes', {}));
  const [seedInput, setSeedInput] = useState(String(world.seed));
  const [toast, setToast] = useState('');
  const [zoom, setZoom] = useState(1);
  const [policy, setPolicy] = useState<'rules' | 'llm'>('rules');
  const [policyStatus, setPolicyStatus] = useState<PolicyStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [savedLocally, setSavedLocally] = useState(true);
  const [timeline, setTimeline] = useState<World[]>([world]);
  const [timelineIndex, setTimelineIndex] = useState(0);
  const [baseline, setBaseline] = useState<World | null>(null);
  const [compareBusy, setCompareBusy] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const lessonNavRef = useRef<HTMLElement>(null);
  const advanceRef = useRef<() => void>(() => {});
  const worldRef = useRef(world);
  const busyRef = useRef(false);
  const lesson = LESSONS[world.lesson - 1] || LESSONS[0];
  const agent = world.agents.find(a => a.id === selectedAgent) || world.agents[0];
  const location = LOCATIONS.find(l => l.id === selectedLocation);
  const metrics = summarize(world);
  const day = Math.floor((world.turn * 30 + 480) / 1440) + 1;
  const hour = Math.floor(((world.turn * 30 + 480) % 1440) / 60);
  const dark = hour >= 19 || hour < 6;
  const currentMemories = retrieveMemories(agent, world, 'dinner conversation plans');
  const events = world.events
    .filter(
      e =>
        !e.text.startsWith('Decision audit') &&
        (journalFilter === 'all' ||
          (journalFilter === 'social'
            ? ['talk', 'invite', 'attend'].includes(e.kind)
            : e.kind === 'reflect')),
    )
    .slice(-40)
    .reverse();

  useEffect(() => {
    worldRef.current = world;
    setSavedLocally(writeLocal(SAVE_KEY, world));
  }, [world]);
  useEffect(() => {
    if (!panel) return;
    setPlaying(false);
    const previouslyFocused = document.activeElement as HTMLElement | null;
    const focusTrap = (event: KeyboardEvent) => {
      if (event.key !== 'Tab') return;
      const modal = document.querySelector('[role="dialog"]');
      const elements = Array.from(
        modal?.querySelectorAll<HTMLElement>(
          'button:not(:disabled), a[href], input:not(:disabled):not([type="hidden"]), textarea, select:not(:disabled)',
        ) || [],
      );
      const first = elements[0],
        last = elements.at(-1);
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last?.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first?.focus();
      }
    };
    document.addEventListener('keydown', focusTrap);
    return () => {
      document.removeEventListener('keydown', focusTrap);
      previouslyFocused?.focus();
    };
  }, [panel]);
  useEffect(() => {
    // Keep the current lesson in view inside the scrolling lesson list, without moving the page.
    const nav = lessonNavRef.current;
    const active = nav?.querySelector<HTMLElement>('.lesson-link.active');
    if (!nav || !active) return;
    const fit = (start: number, size: number, scrolled: number, view: number) =>
      start < scrolled ? start : start + size > scrolled + view ? start + size - view : scrolled;
    nav.scrollTop = fit(active.offsetTop, active.offsetHeight, nav.scrollTop, nav.clientHeight);
    nav.scrollLeft = fit(active.offsetLeft, active.offsetWidth, nav.scrollLeft, nav.clientWidth);
  }, [lesson.id]);
  useEffect(() => {
    if (!toast) return;
    const id = setTimeout(() => setToast(''), 4500);
    return () => clearTimeout(id);
  }, [toast]);
  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => advanceRef.current(), 1500 / speed);
    return () => clearInterval(id);
  }, [playing, speed]);
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement;
      if (['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName) || target.isContentEditable) return;
      if (e.code === 'Space' && !panel && target.tagName !== 'BUTTON') {
        e.preventDefault();
        setPlaying(p => !p);
      }
      if (e.key === 'Escape') setPanel(null);
    };
    window.addEventListener('keydown', handler);
    return () => window.removeEventListener('keydown', handler);
  }, [panel]);
  useEffect(() => {
    if (panel !== 'settings') return;
    let cancelled = false;
    fetch('/api/status')
      .then(r => (r.ok ? r.json() : null))
      .then(v => {
        if (!cancelled) setPolicyStatus(v);
      })
      .catch(() => {
        if (!cancelled) setPolicyStatus(null);
      });
    return () => {
      cancelled = true;
    };
  }, [panel]);

  function commit(next: World) {
    worldRef.current = next;
    setWorld(next);
    setTimeline(old => {
      const history = [...old.slice(0, timelineIndex + 1), next].slice(-80);
      setTimelineIndex(history.length - 1);
      return history;
    });
  }
  async function advance() {
    if (busyRef.current) return;
    if (policy === 'rules') {
      try {
        commit(stepWorld(worldRef.current));
      } catch (error) {
        setPlaying(false);
        setToast(error instanceof Error ? error.message : 'This turn could not be completed.');
      }
      return;
    }
    busyRef.current = true;
    setBusy(true);
    try {
      const response = await fetch('/api/step', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ world: worldRef.current }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || 'The model could not complete this turn.');
      commit(parseWorld(data.world));
    } catch (error) {
      setPlaying(false);
      setToast(error instanceof Error ? error.message : 'Model turn failed. World unchanged.');
    } finally {
      busyRef.current = false;
      setBusy(false);
    }
  }
  advanceRef.current = () => {
    void advance();
  };
  function patch(p: Partial<Config>) {
    if (busyRef.current) return;
    setPlaying(false);
    commit(updateConfig(world, p));
  }
  function startLesson(id: number) {
    if (busyRef.current) return;
    const fresh = createWorld(world.seed, id);
    setPlaying(false);
    setWorld(fresh);
    worldRef.current = fresh;
    setTimeline([fresh]);
    setTimelineIndex(0);
    setBaseline(null);
    setCheckpoint(null);
    writeLocal('small-world-checkpoint', null);
    selectLocation(null);
    selectAgent('ada');
    setToast(`Lesson ${id} · A fresh town, using seed ${world.seed}`);
  }
  function saveCheckpoint() {
    setCheckpoint(structuredClone(world));
    writeLocal('small-world-checkpoint', world);
    setBaseline(null);
    setToast(`Checkpoint saved at turn ${world.turn}. Change a control, then compare.`);
  }
  function restoreCheckpoint() {
    if (!checkpoint || busyRef.current) return;
    setPanel(null);
    const w = structuredClone(checkpoint);
    setPlaying(false);
    setWorld(w);
    worldRef.current = w;
    setTimeline([w]);
    setTimelineIndex(0);
    setToast('Returned to your checkpoint.');
  }
  function openCompare() {
    setPlaying(false);
    setPanel('compare');
    setBaseline(null);
    if (!sharesCheckpoint(checkpoint, world)) return;
    setCompareBusy(true);
    setTimeout(() => {
      try {
        setBaseline(stepWorld(checkpoint, world.turn - checkpoint.turn));
      } catch {
        setToast('Could not compute this comparison.');
      } finally {
        setCompareBusy(false);
      }
    }, 30);
  }
  function freshSeed() {
    const n = Number(seedInput);
    if (!Number.isInteger(n) || n < 0 || n > 2147483647) {
      setToast('Choose a whole-number seed from 0 to 2147483647.');
      return;
    }
    const w = createWorld(n, world.lesson);
    setWorld(w);
    worldRef.current = w;
    setTimeline([w]);
    setTimelineIndex(0);
    setPlaying(false);
    setCheckpoint(null);
    writeLocal('small-world-checkpoint', null);
    setToast(`New world created with seed ${n}.`);
  }
  async function importRun(file?: File) {
    if (!file) return;
    try {
      if (file.size > 15_000_000) throw new Error('That save is too large (maximum 15 MB).');
      const next = parseWorld(JSON.parse(await file.text()));
      setPlaying(false);
      setWorld(next);
      worldRef.current = next;
      setSeedInput(String(next.seed));
      setTimeline([next]);
      setTimelineIndex(0);
      setCheckpoint(null);
      writeLocal('small-world-checkpoint', null);
      setToast('World imported. Ready to continue.');
    } catch (e) {
      setToast(e instanceof Error ? e.message : 'Invalid world file.');
    }
  }
  const disabled = busy;
  // Notices float above the page; with a dialog open they sit below it instead, so they never cover it.
  const notice = toast ? (
    <div className="toast" role="status">
      <Check size={16} />
      {toast}
      <button aria-label="Dismiss notification" onClick={() => setToast('')}>
        <X size={14} />
      </button>
    </div>
  ) : null;

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#" onClick={e => e.preventDefault()} aria-label="Small World home">
          <span className="brand-mark">
            <Layers3 size={24} />
          </span>
          <span>
            small<span className="brand-light">world</span>
            <span className="brand-dot">.</span>
          </span>
          <span className="lab-tag">LEARNING LAB</span>
        </a>
        <div className="top-links">
          <span className="local-status">
            <i /> {savedLocally ? 'World saved locally' : 'Storage full — export your world'}
          </span>
          <button
            className="icon-button"
            title="Notebook"
            aria-label="Open notebook"
            onClick={() => setPanel('notebook')}
          >
            <BookOpen size={18} />
          </button>
          <button
            className="icon-button"
            title="Settings"
            aria-label="Open settings"
            onClick={() => {
              setPlaying(false);
              setPanel('settings');
            }}
          >
            <Settings2 size={18} />
          </button>
          <span className="avatar-you">YOU</span>
        </div>
      </header>

      <aside className="lesson-sidebar">
        <div className="sidebar-panel">
          <div className="course-heading">
            <span className="eyebrow">YOUR FIELD GUIDE</span>
            <strong className="course-title">
              Little town.
              <br />
              Big questions.
            </strong>
            <p>Learn by changing the world.</p>
          </div>
          <div className="course-progress">
            <span>
              {completed.length} of {LESSONS.length} explored
            </span>
            <span>{Math.round((completed.length / LESSONS.length) * 100)}%</span>
            <div>
              <i style={{ width: `${(completed.length / LESSONS.length) * 100}%` }} />
            </div>
          </div>
          <nav className="lesson-nav" aria-label="Lessons" ref={lessonNavRef}>
            {LESSONS.map(l => (
              <button
                key={l.id}
                disabled={disabled}
                className={`lesson-link ${l.id === lesson.id ? 'active' : ''}`}
                aria-current={l.id === lesson.id ? 'page' : undefined}
                onClick={() => startLesson(l.id)}
              >
                <span className={`lesson-number ${completed.includes(l.id) ? 'done' : ''}`}>
                  {completed.includes(l.id) ? <Check size={15} /> : `0${l.id}`}
                </span>
                <span>
                  <strong>{l.title}</strong>
                  <small>{l.short}</small>
                </span>
                {l.id === lesson.id && <ChevronRight size={14} />}
              </button>
            ))}
          </nav>
          <div className="sidebar-bottom">
            <span className="tiny-town">
              <Sprout size={24} />
            </span>
            <strong>A world you can understand.</strong>
            <p>
              Six residents. Shared places.
              <br />A new story every run.
            </p>
            <a href="https://arxiv.org/html/2304.03442v2" target="_blank" rel="noreferrer">
              Inspired by Generative Agents <ArrowRight size={13} />
            </a>
          </div>
        </div>
      </aside>

      <main className="main-workspace">
        <section className="world-heading">
          <div>
            <div className="eyebrow">
              LESSON 0{lesson.id} <span>/</span> SMALLVILLE SANDBOX
            </div>
            <h1>{lesson.title}</h1>
          </div>
          <button className="subtle-button guide-button" onClick={() => setPanel('guide')}>
            <BookOpen size={15} /> Lesson guide <ArrowRight size={14} />
          </button>
        </section>
        <section className="map-card" aria-label="Simulation world">
          <div className="map-toolbar">
            <div className="town-label">
              <Globe2 size={15} />
              <strong>Willowbrook</strong>
              <span className="map-separator" />
              <span>6 residents</span>
            </div>
            <div className="weather">
              {dark ? <Moon size={16} /> : <Sun size={16} />}
              <strong>Day {day}</strong>
              <span className="clock" data-testid="clock">
                {clockTime(world.turn)}
              </span>
            </div>
          </div>
          <div className={`world-stage ${dark ? 'night' : ''}`}>
            <div className="world-micro-label">
              <span className={`status-dot ${playing ? 'running' : ''}`} />
              {busy ? 'RESIDENTS ARE THINKING' : playing ? 'WORLD IS RUNNING' : 'PAUSED · YOUR MOVE'}
            </div>
            <div className="map-art" style={{ transform: `scale(${zoom})` }}>
              <IsometricWorld
                world={world}
                selectedAgent={selectedAgent}
                onSelectAgent={id => {
                  selectAgent(id);
                  selectLocation(null);
                }}
                selectedLocation={selectedLocation}
                onSelectLocation={id => selectLocation(id)}
              />
            </div>
            <div className="map-hint">
              <span className="hint-dot" /> Select a resident to see their world
            </div>
            <div className="zoom-controls">
              <button
                aria-label="Zoom out"
                onClick={() => setZoom(z => Math.max(0.7, +(z - 0.1).toFixed(1)))}
              >
                <Minus size={15} />
              </button>
              <button aria-label="Reset zoom" onClick={() => setZoom(1)}>
                <Maximize2 size={14} />
              </button>
              <button aria-label="Zoom in" onClick={() => setZoom(z => Math.min(1.4, +(z + 0.1).toFixed(1)))}>
                <Plus size={15} />
              </button>
            </div>
          </div>
          <div className="playback">
            <div className="playback-left">
              <button
                className="play-button"
                aria-label={playing ? 'Pause simulation' : 'Play simulation'}
                disabled={disabled}
                onClick={() => setPlaying(p => !p)}
              >
                {playing ? <Pause size={16} fill="currentColor" /> : <Play size={16} fill="currentColor" />}
                <span>{playing ? 'Pause' : 'Play'}</span>
              </button>
              <button
                className="step-button"
                disabled={disabled}
                onClick={() => {
                  setPlaying(false);
                  void advance();
                }}
              >
                <SkipForward size={16} /> Step
              </button>
              <div className="speed-selector">
                {[1, 2, 4].map(s => (
                  <button
                    key={s}
                    className={speed === s ? 'active' : ''}
                    onClick={() => setSpeed(s)}
                    aria-label={`${s} times speed`}
                  >
                    {s}×
                  </button>
                ))}
              </div>
            </div>
            <span className="turn-count" data-testid="turn-count">
              TURN <strong>{world.turn.toString().padStart(3, '0')}</strong>
            </span>
            <button
              className="icon-button reset-button"
              aria-label="Reset current lesson"
              disabled={disabled}
              title="Reset this lesson"
              onClick={() => startLesson(world.lesson)}
            >
              <RotateCcw size={16} />
            </button>
          </div>
        </section>

        <section className="experiment-strip">
          <span className="experiment-icon">
            <Sparkles size={19} />
          </span>
          <div>
            <span className="eyebrow">TRY THIS</span>
            <p>{lesson.task}</p>
          </div>
          <button onClick={() => setPanel('guide')} aria-label="Read this experiment">
            <ArrowRight size={18} />
          </button>
        </section>
        {world.lesson === OPINION_LESSON && (
          <OpinionCamps agents={world.agents} history={world.metrics} bound={world.config.confidenceBound} />
        )}
        <section className="journal-card">
          <div className="section-bar">
            <h2>
              <Terminal size={16} /> The town journal <span className="live-pill">LIVE</span>
            </h2>
            <div className="journal-filters">
              {[
                ['all', 'All events'],
                ['social', 'Social'],
                ['reflect', 'Reflections'],
              ].map(([id, label]) => (
                <button
                  key={id}
                  onClick={() => setJournalFilter(id)}
                  className={journalFilter === id ? 'active' : ''}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>
          <div className="journal-events" role="log" aria-label="Town events">
            {events.length ? (
              events.map((e: WorldEvent) => (
                <button
                  className={`journal-event event-${e.kind}`}
                  key={e.id}
                  onClick={() => {
                    if (e.agentIds[0]) {
                      selectAgent(e.agentIds[0]);
                      selectLocation(null);
                    }
                  }}
                >
                  <time>{clockTime(e.turn)}</time>
                  <span className="event-pin" />
                  <span>{e.text}</span>
                  <small>{EVENT_LABELS[e.kind]}</small>
                </button>
              ))
            ) : (
              <div className="empty-state">
                <MessageCircle size={22} />
                <p>
                  {journalFilter === 'reflect'
                    ? 'Reflections appear when enabled residents have enough experience.'
                    : 'The town is waking up. Advance a turn to see what happens.'}
                </p>
              </div>
            )}
          </div>
        </section>
        <footer className="workspace-footer">
          <span>
            <i className="policy-dot" />
            {policy === 'rules'
              ? 'Rule-based agents · no API calls'
              : 'Language-model agents · local connection'}
          </span>
          <button onClick={() => setPanel('guide')}>
            <CircleHelp size={13} /> How this world works
          </button>
        </footer>
      </main>

      <aside className="inspector">
        <div className="inspector-heading">
          <span className="eyebrow">{location ? 'PLACE INSPECTOR' : 'RESIDENT INSPECTOR'}</span>
          {location && (
            <button
              className="icon-button"
              aria-label="Back to resident"
              onClick={() => selectLocation(null)}
            >
              <X size={15} />
            </button>
          )}
        </div>
        {location ? (
          <div className="location-inspector">
            <span
              className="location-icon"
              style={{ background: location.color + '22', color: location.color }}
            >
              <Coffee size={30} />
            </span>
            <h2>{location.name}</h2>
            <p>{location.description}</p>
            <span className={`place-status ${world.closedLocations.includes(location.id) ? 'closed' : ''}`}>
              {world.closedLocations.includes(location.id)
                ? 'Closed to visitors'
                : 'Open to the neighbourhood'}
            </span>
            <h3>Here right now</h3>
            {world.agents
              .filter(a => a.location === location.id)
              .map(a => (
                <button
                  className="resident-row"
                  key={a.id}
                  onClick={() => {
                    selectAgent(a.id);
                    selectLocation(null);
                  }}
                >
                  <span style={{ background: a.color }} />
                  {a.name}
                  <small>{a.activity}</small>
                </button>
              ))}
            {world.agents.every(a => a.location !== location.id) && (
              <p className="muted">A quiet moment. Nobody here yet.</p>
            )}
            <button
              className="wide-button"
              disabled={disabled}
              onClick={() => {
                setPlaying(false);
                commit(setLocationClosed(world, location.id, !world.closedLocations.includes(location.id)));
              }}
            >
              {world.closedLocations.includes(location.id) ? 'Reopen this place' : 'Close this place'}
            </button>
          </div>
        ) : (
          <>
            <div className="resident-profile">
              <div className="portrait" style={{ '--resident-color': agent.color } as React.CSSProperties}>
                <span className="portrait-hair" />
                <span className="portrait-head" />
                <span className="portrait-body" />
                <span className="portrait-dot" />
              </div>
              <div>
                <h2>{agent.name}</h2>
                <p>{agent.role}</p>
                <span className="resident-location">
                  {LOCATIONS.find(l => l.id === agent.location)?.name}
                </span>
              </div>
            </div>
            <div className="resident-switcher">
              {world.agents.map(a => (
                <button
                  key={a.id}
                  className={a.id === agent.id ? 'active' : ''}
                  style={{ '--resident-color': a.color } as React.CSSProperties}
                  title={`Inspect ${a.name}`}
                  aria-label={`Inspect ${a.name}`}
                  onClick={() => selectAgent(a.id)}
                >
                  {a.name.charAt(0)}
                </button>
              ))}
            </div>
            <div className="inspector-tabs">
              {(['overview', 'memories', 'decision'] as const).map(tab => (
                <button
                  key={tab}
                  className={inspectorTab === tab ? 'active' : ''}
                  onClick={() => setInspectorTab(tab)}
                >
                  {tab.charAt(0).toUpperCase() + tab.slice(1)}
                </button>
              ))}
            </div>
            <div className="inspector-content">
              {inspectorTab === 'overview' && (
                <>
                  <div className="activity-card">
                    <span className="eyebrow">RIGHT NOW</span>
                    <p>
                      <span className="activity-dot" />
                      {agent.activity}
                    </p>
                  </div>
                  <p className="agent-bio">{agent.bio}</p>
                  <div className="agent-stat">
                    <span>Energy</span>
                    <strong>{Math.round(agent.energy)}%</strong>
                    <div>
                      <i style={{ width: `${agent.energy}%` }} />
                    </div>
                  </div>
                  <div className="agent-stat opinion">
                    <span>Support for community dinners</span>
                    <strong>{Math.round(agent.opinion * 100)}%</strong>
                    <div>
                      <i style={{ width: `${agent.opinion * 100}%`, background: agent.color }} />
                    </div>
                  </div>
                  <Slider
                    label="Personal sociability"
                    value={agent.sociability}
                    min={0}
                    max={1}
                    step={0.05}
                    disabled={disabled}
                    onChange={v => {
                      setPlaying(false);
                      commit(updateAgent(world, agent.id, { sociability: v }));
                    }}
                  />
                  <div className="goal-block">
                    <span className="eyebrow">A LITTLE AMBITION</span>
                    <p>{agent.goal}</p>
                  </div>
                  <div className="plan-block">
                    <span className="eyebrow">WHAT’S NEXT</span>
                    {agent.plan.length ? (
                      agent.plan.slice(0, 3).map((p, i) => (
                        <p key={i}>
                          <span>{i + 1}</span>
                          {p}
                        </p>
                      ))
                    ) : (
                      <p>Taking the day as it comes.</p>
                    )}
                  </div>
                  <div className="relationships">
                    <span className="eyebrow">CONNECTIONS</span>
                    {Object.entries(agent.relationships)
                      .sort((a, b) => b[1] - a[1])
                      .slice(0, 3)
                      .map(([id, value]) => (
                        <div key={id}>
                          <span>{world.agents.find(a => a.id === id)?.name || id}</span>
                          <div>
                            <i
                              style={{
                                width: `${Math.min(100, Math.max(0, value > 1 ? value : value * 100))}%`,
                              }}
                            />
                          </div>
                        </div>
                      ))}
                  </div>
                </>
              )}
              {inspectorTab === 'memories' && (
                <>
                  <p className="tab-intro">
                    {agent.memories.length} stored · {currentMemories.length} retrieved for a dinner query.
                    Selected evidence can differ by decision.
                  </p>
                  <div className="memory-list">
                    {[...agent.memories].reverse().map(m => (
                      <div
                        key={m.id}
                        className={`memory-item ${m.kind === 'reflection' ? 'reflection-memory' : ''}`}
                      >
                        <div>
                          <span>{m.kind === 'reflection' ? 'REFLECTION' : `TURN ${m.turn}`}</span>
                          {currentMemories.some(r => r.memory.id === m.id) && <small>Retrieved</small>}
                        </div>
                        <p>{m.text}</p>
                        <small className="memory-id">
                          {m.id}
                          {m.sourceIds.length ? ` · sources: ${m.sourceIds.join(', ')}` : ''}
                        </small>
                      </div>
                    ))}
                  </div>
                </>
              )}
              {inspectorTab === 'decision' && (
                <>
                  {agent.lastDecision ? (
                    <>
                      <div className="decision-kind">
                        <span className="eyebrow">TURN {agent.lastDecision.turn}</span>
                        <h3>{EVENT_LABELS[agent.lastDecision.action]}</h3>
                        <p>{agent.lastDecision.text}</p>
                      </div>
                      <h3 className="small-heading">Evidence supplied</h3>
                      {agent.lastDecision.memoryIds.length ? (
                        agent.lastDecision.memoryIds.map(id => (
                          <div className="evidence" key={id}>
                            <span>{id}</span>
                            <p>
                              {agent.memories.find(m => m.id === id)?.text || 'Source record not available.'}
                            </p>
                            <small>
                              Retrieval score{' '}
                              {agent.lastDecision?.scores.find(s => s.id === id)?.score.toFixed(2) ?? '—'}
                            </small>
                          </div>
                        ))
                      ) : (
                        <p className="muted">No historical memories supplied for this decision.</p>
                      )}
                      <p className="decision-note">
                        This is the recorded policy decision and its evidence, not access to a model’s
                        internal reasoning.
                      </p>
                    </>
                  ) : (
                    <div className="empty-state">
                      <Layers3 size={24} />
                      <p>Advance a turn to inspect the first decision.</p>
                    </div>
                  )}
                </>
              )}
            </div>
          </>
        )}
        <div className="world-controls">
          <button
            className="control-heading"
            onClick={() => setControlsOpen(!controlsOpen)}
            aria-expanded={controlsOpen}
          >
            <span>
              <Settings2 size={16} /> World controls
            </span>
            <ChevronDown size={16} className={controlsOpen ? 'rotated' : ''} />
          </button>
          {controlsOpen && (
            <div className="control-body">
              <Slider
                label="Sociability"
                value={world.config.sociability}
                min={0}
                max={1}
                step={0.05}
                onChange={v => patch({ sociability: v })}
                disabled={disabled}
              />
              <Slider
                label="Susceptibility"
                value={world.config.susceptibility}
                min={0}
                max={0.5}
                step={0.05}
                onChange={v => patch({ susceptibility: v })}
                disabled={disabled}
              />
              <Slider
                label="Confidence bound"
                value={world.config.confidenceBound}
                min={0}
                max={1}
                step={0.05}
                onChange={v => patch({ confidenceBound: v })}
                disabled={disabled}
              />
              <Slider
                label="Retrieved memories"
                value={world.config.memoryDepth}
                min={0}
                max={12}
                step={1}
                onChange={v => patch({ memoryDepth: v })}
                disabled={disabled}
              />
              <label className="select-control">
                Encounters
                <select
                  value={world.config.encounterMode}
                  disabled={disabled}
                  onChange={e => patch({ encounterMode: e.target.value as Config['encounterMode'] })}
                >
                  <option value="local">Same place</option>
                  <option value="random">Random pairs</option>
                </select>
              </label>
              <label className="toggle-control">
                <span>Reflection</span>
                <input
                  type="checkbox"
                  checked={world.config.reflection}
                  disabled={disabled}
                  onChange={e => patch({ reflection: e.target.checked })}
                />
              </label>
              <label className="toggle-control">
                <span>Café open</span>
                <input
                  type="checkbox"
                  checked={!world.closedLocations.includes('cafe')}
                  disabled={disabled}
                  onChange={e => {
                    setPlaying(false);
                    commit(setLocationClosed(world, 'cafe', !e.target.checked));
                  }}
                />
              </label>
              <p className="control-note">Changes apply at the next turn. Every intervention is recorded.</p>
            </div>
          )}
        </div>
        <div className="checkpoint-actions">
          <button disabled={disabled} onClick={saveCheckpoint}>
            <GitBranch size={15} /> Save checkpoint
          </button>
          <button disabled={disabled} onClick={openCompare}>
            <Layers3 size={15} /> Compare
          </button>
        </div>
        <div className="town-vitals">
          <div>
            <span>HEARD ABOUT DINNER</span>
            <strong>
              {metrics.informed}
              <small>/ 6</small>
            </strong>
            <div className="people-dots">
              {world.agents.map(a => (
                <i key={a.id} style={{ background: a.knowsDinner ? a.color : '#303b3e' }} />
              ))}
            </div>
          </div>
          <div>
            <span>CONVERSATIONS</span>
            <strong>{metrics.conversations}</strong>
            <MessageCircle size={20} />
          </div>
        </div>
      </aside>

      {!panel && notice}
      {panel && (
        <div
          className="modal-backdrop"
          onMouseDown={e => {
            if (e.target === e.currentTarget) setPanel(null);
          }}
        >
          <section
            className={`modal modal-${panel}`}
            role="dialog"
            aria-modal="true"
            aria-labelledby="modal-title"
          >
            <button
              className="modal-close icon-button"
              aria-label="Close dialog"
              onClick={() => setPanel(null)}
              autoFocus
            >
              <X size={20} />
            </button>
            {panel === 'guide' && (
              <>
                <span className="eyebrow">FIELD GUIDE / LESSON 0{lesson.id}</span>
                <h2 id="modal-title">{lesson.question}</h2>
                <p className="modal-lead">{lesson.concept}</p>
                <div className="guide-task">
                  <Sparkles size={21} />
                  <strong>{lesson.task}</strong>
                </div>
                <ol className="lesson-steps">
                  {lesson.steps.map(s => (
                    <li key={s}>{s}</li>
                  ))}
                </ol>
                <div className="learn-box">
                  <span className="eyebrow">WHAT TO TAKE AWAY</span>
                  <p>{lesson.learn}</p>
                </div>
                {lesson.limits && (
                  <div className="learn-box limits-box">
                    <span className="eyebrow">WHAT THIS TOWN DOES NOT SHOW</span>
                    <p>{lesson.limits}</p>
                  </div>
                )}
                <label className="notebook-label">
                  Think it through<span>{lesson.check}</span>
                  <textarea
                    placeholder="Your prediction, what happened, and what surprised you…"
                    value={notes[lesson.id] || ''}
                    onChange={e => {
                      const n = { ...notes, [lesson.id]: e.target.value };
                      setNotes(n);
                      writeLocal('small-world-notes', n);
                    }}
                  />
                </label>
                <div className="modal-actions">
                  <a href={lesson.source} target="_blank" rel="noreferrer">
                    {lesson.sourceLabel ?? 'Read the paper'} <ArrowRight size={14} />
                  </a>
                  <button
                    className="primary-button"
                    disabled={world.turn < lesson.targetTurns || completed.includes(lesson.id)}
                    onClick={() => {
                      const next = [...completed, lesson.id];
                      setCompleted(next);
                      writeLocal('small-world-completed', next);
                      setToast('Lesson marked explored. Your notes are saved.');
                    }}
                  >
                    {completed.includes(lesson.id)
                      ? 'Lesson explored'
                      : world.turn < lesson.targetTurns
                        ? `Explore ${lesson.targetTurns - world.turn} more turns`
                        : 'Mark as explored'}
                    <Check size={15} />
                  </button>
                </div>
                <p className="fine-print">
                  Opening another lesson creates a fresh town. Export a world to keep it.
                </p>
              </>
            )}
            {panel === 'compare' && (
              <>
                <span className="eyebrow">A CONTROLLED LITTLE EXPERIMENT</span>
                <h2 id="modal-title">One town. Two futures.</h2>
                {sharesCheckpoint(checkpoint, world) ? (
                  <>
                    <p className="modal-lead">
                      Shared past: turn {checkpoint.turn}. Both branches advance{' '}
                      {world.turn - checkpoint.turn} turns. The baseline keeps the checkpoint’s original
                      controls.
                    </p>
                    {policy === 'llm' && (
                      <p className="warning-note">
                        The baseline uses the rule policy. This is not a controlled comparison of the same
                        language model.
                      </p>
                    )}
                    {compareBusy ? (
                      <p>Advancing the baseline…</p>
                    ) : (
                      baseline && (
                        <>
                          <div className="comparison-columns">
                            <div>
                              <span className="eyebrow">UNCHANGED BASELINE</span>
                              <h3>Let it be.</h3>
                              <Trend values={baseline.metrics.map(m => m.dispersion)} color="#91b8cc" />
                            </div>
                            <div>
                              <span className="eyebrow">YOUR BRANCH</span>
                              <h3>What if?</h3>
                              <Trend values={world.metrics.map(m => m.dispersion)} />
                            </div>
                          </div>
                          <div className="comparison-table">
                            <div>
                              <span>Measure</span>
                              <span>Baseline</span>
                              <span>Your branch</span>
                            </div>
                            {(
                              [
                                ['Heard about dinner', 'informed'],
                                ['Attended dinner', 'attended'],
                                ['Conversations', 'conversations'],
                                ['Reflections', 'reflections'],
                                ['Opinion dispersion', 'dispersion'],
                              ] as const
                            ).map(([label, key]) => (
                              <div key={key}>
                                <span>{label}</span>
                                <strong>
                                  {key === 'dispersion'
                                    ? summarize(baseline)[key].toFixed(3)
                                    : summarize(baseline)[key]}
                                </strong>
                                <strong>
                                  {key === 'dispersion' ? metrics[key].toFixed(3) : metrics[key]}
                                </strong>
                              </div>
                            ))}
                            {world.lesson === OPINION_LESSON && (
                              <div>
                                <span>Opinion camps</span>
                                <strong>{opinionCamps(baseline.agents.map(a => a.opinion))}</strong>
                                <strong>{opinionCamps(world.agents.map(a => a.opinion))}</strong>
                              </div>
                            )}
                          </div>
                          <h3 className="small-heading">Your interventions since the checkpoint</h3>
                          <ul className="interventions">
                            {world.events
                              .filter(
                                e =>
                                  e.kind === 'intervention' &&
                                  !checkpoint.events.some(p => p.id === e.id && p.text === e.text),
                              )
                              .map(e => (
                                <li key={e.id}>{e.text}</li>
                              ))}
                          </ul>
                          <p className="fine-print">
                            Both charts use the same 0–0.5 scale. Dispersion is the standard deviation of
                            opinions. Lower means more agreement, not necessarily better behaviour. One seed
                            is an example, not a general finding.
                          </p>
                        </>
                      )
                    )}
                    <div className="modal-actions">
                      <button className="subtle-button" onClick={restoreCheckpoint}>
                        Return to checkpoint
                      </button>
                      <button
                        className="primary-button"
                        onClick={() =>
                          exportJson(
                            { checkpoint, baseline, branch: world },
                            `small-world-comparison-${world.seed}.json`,
                          )
                        }
                      >
                        Export comparison
                        <ArrowDownToLine size={15} />
                      </button>
                    </div>
                  </>
                ) : (
                  <div className="empty-state large">
                    <GitBranch size={35} />
                    <p>
                      Save a checkpoint first. Then change one control, advance the town, and come back to
                      compare.
                    </p>
                    <button
                      className="primary-button"
                      onClick={() => {
                        saveCheckpoint();
                        setPanel(null);
                      }}
                    >
                      Save checkpoint
                    </button>
                  </div>
                )}
              </>
            )}
            {panel === 'notebook' && (
              <>
                <span className="eyebrow">YOUR LAB NOTEBOOK</span>
                <h2 id="modal-title">Keep the questions.</h2>
                <p className="modal-lead">
                  A prediction, an observation, an uncertainty. Your notes stay in this browser.
                </p>
                <div className="notebook-lessons">
                  {LESSONS.map(l => (
                    <label className="notebook-label" key={l.id}>
                      0{l.id} · {l.title}
                      <textarea
                        placeholder={l.check}
                        value={notes[l.id] || ''}
                        onChange={e => {
                          const n = { ...notes, [l.id]: e.target.value };
                          setNotes(n);
                          writeLocal('small-world-notes', n);
                        }}
                      />
                    </label>
                  ))}
                </div>
                <button
                  className="primary-button"
                  onClick={() => exportJson({ notes, completed }, 'small-world-notebook.json')}
                >
                  Export notebook
                  <ArrowDownToLine size={15} />
                </button>
              </>
            )}
            {panel === 'settings' && (
              <>
                <span className="eyebrow">WORLD SETTINGS</span>
                <h2 id="modal-title">Your experiment, your rules.</h2>
                <div className="settings-section">
                  <h3>World seed</h3>
                  <p>Same seed, settings and rule policy → the same history.</p>
                  <div className="seed-form">
                    <input
                      aria-label="World seed"
                      type="number"
                      min="0"
                      max="2147483647"
                      value={seedInput}
                      onChange={e => setSeedInput(e.target.value)}
                    />
                    <button className="subtle-button" disabled={disabled} onClick={freshSeed}>
                      Create fresh world
                    </button>
                  </div>
                </div>
                <div className="settings-section">
                  <h3>Decision policy</h3>
                  <div className="policy-options">
                    <button
                      className={policy === 'rules' ? 'active' : ''}
                      disabled={disabled}
                      onClick={() => setPolicy('rules')}
                    >
                      <Sprout size={20} />
                      <strong>Rule-based</strong>
                      <span>Deterministic · free · ready now</span>
                    </button>
                    <button
                      className={policy === 'llm' ? 'active' : ''}
                      disabled={!policyStatus?.configured || disabled}
                      onClick={() => setPolicy('llm')}
                    >
                      <Sparkles size={20} />
                      <strong>Language model</strong>
                      <span>
                        {policyStatus?.configured ? policyStatus.model : 'Local connection required'}
                      </span>
                    </button>
                  </div>
                  {!policyStatus ? (
                    <p className="fine-print">
                      To connect a model, configure the server’s .env file and run <code>npm run server</code>.
                      Credentials stay on your computer. See the project README for setup.
                    </p>
                  ) : !policyStatus.configured ? (
                    <p className="fine-print">
                      The local server is running, but no model is configured. Set a model and API key in its
                      .env file, then restart <code>npm run server</code>. See the project README for setup.
                    </p>
                  ) : (
                    <p className="fine-print">
                      {policyStatus.calls} / {policyStatus.maxCalls} model calls used in this server session.
                      Model turns can cost money. The server stops at the call limit.
                    </p>
                  )}
                </div>
                <div className="settings-section">
                  <h3>Memory scoring</h3>
                  <Slider
                    label="Recency weight"
                    value={world.config.recencyWeight}
                    min={0}
                    max={1}
                    step={0.1}
                    onChange={v => patch({ recencyWeight: v })}
                  />
                  <Slider
                    label="Importance weight"
                    value={world.config.importanceWeight}
                    min={0}
                    max={1}
                    step={0.1}
                    onChange={v => patch({ importanceWeight: v })}
                  />
                  <Slider
                    label="Relevance weight"
                    value={world.config.relevanceWeight}
                    min={0}
                    max={1}
                    step={0.1}
                    onChange={v => patch({ relevanceWeight: v })}
                  />
                </div>
                <div className="settings-section">
                  <h3>Save and replay</h3>
                  <p>
                    The current world saves automatically in this browser. Export it for a portable
                    checkpoint.
                  </p>
                  <div className="save-buttons">
                    <button
                      className="subtle-button"
                      onClick={() => exportJson(world, `small-world-${world.seed}-turn-${world.turn}.json`)}
                    >
                      <ArrowDownToLine size={15} /> Export world
                    </button>
                    <button
                      className="subtle-button"
                      disabled={disabled}
                      onClick={() => fileRef.current?.click()}
                    >
                      <Upload size={15} /> Import world
                    </button>
                    <input
                      ref={fileRef}
                      type="file"
                      hidden
                      accept="application/json,.json"
                      onChange={e => {
                        void importRun(e.target.files?.[0]);
                        e.target.value = '';
                      }}
                    />
                  </div>
                  <label className="timeline-control">
                    Revisit this session: turn {world.turn}
                    <input
                      aria-label="Replay timeline"
                      type="range"
                      min="0"
                      max={Math.max(0, timeline.length - 1)}
                      value={timelineIndex}
                      disabled={disabled || timeline.length < 2}
                      onChange={e => {
                        const i = Number(e.target.value);
                        setPlaying(false);
                        setTimelineIndex(i);
                        setWorld(timeline[i]);
                        worldRef.current = timeline[i];
                      }}
                    />
                  </label>
                  <p className="fine-print">
                    Step from an earlier turn to branch. The last 80 snapshots are available until reload;
                    exported worlds preserve the retained event history (latest 1,200 events).
                  </p>
                </div>
              </>
            )}
          </section>
          {notice}
        </div>
      )}
    </div>
  );
}

function Slider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  disabled = false,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
  disabled?: boolean;
}) {
  return (
    <label className="slider-control">
      <span>
        {label}
        <strong>{step === 1 ? value : value.toFixed(2)}</strong>
      </span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        disabled={disabled}
        onChange={e => onChange(Number(e.target.value))}
      />
    </label>
  );
}

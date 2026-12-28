import type { Agent, Config, Decision, EventKind, LocationId, Memory, Metrics, World, WorldEvent } from './types';

/** This engine is an offline, seeded rule system. It does not impersonate an LLM. */
export interface PolicyAction {
  agentId: string;
  kind: 'move' | 'talk' | 'rest' | 'work';
  targetLocation?: LocationId;
  targetAgentId?: string;
  /** Untrusted policy narration; never used as an observed fact or invitation. */
  text?: string;
}

const LOCATIONS: LocationId[] = ['cafe', 'square', 'workshop', 'library', 'garden', 'homes'];
const KINDS: EventKind[] = ['move', 'talk', 'invite', 'work', 'rest', 'reflect', 'plan', 'intervention', 'attend'];
// Independent retention windows, unrelated to retrieval depth: 256 records per
// resident, 1,200 world events and 1,000 metrics samples. Typical 100-turn lessons
// retain every raw observation, reflection source and decision-inspector link.
// Beyond the memory window, FIFO eviction also removes reflections whose raw
// sources were evicted. Historical audit/event IDs remain stable, but their old
// targets may have aged out; observations retain their own text after event eviction.
const MAX_MEMORIES = 256;
const MAX_EVENTS = 1200;
const MAX_METRICS = 1000;
const MAX_TURN = 1_000_000;
/** Lessons 1-6 are the original guides; lesson 7 ties the town to project 01. */
export const LESSON_COUNT = 7;
export const OPINION_LESSON = 7;
/** Project 01's cluster rule: sorted opinions split where neighbours are more than 0.02 apart. */
export const CAMP_GAP = 0.02;
const IDS = ['ada', 'ben', 'cara', 'dev', 'eli', 'fran'];
const JOBS: LocationId[] = ['cafe', 'workshop', 'library', 'garden', 'square', 'homes'];
const LIMITS = {
  sociability: [0, 1], susceptibility: [0, 0.5], confidenceBound: [0, 1],
  memoryDepth: [0, 100], recencyWeight: [0, 1], importanceWeight: [0, 1], relevanceWeight: [0, 1],
} as const;

export const DEFAULT_CONFIG: Config = Object.freeze({
  sociability: 0.85, susceptibility: 0.2, confidenceBound: 0.5, memoryDepth: 6,
  reflection: true, encounterMode: 'local', recencyWeight: 0.2, importanceWeight: 0.3, relevanceWeight: 0.5,
});

const clamp = (n: number, min: number, max: number) => Math.max(min, Math.min(max, n));

/**
 * Count opinion camps with project 01's rule (metrics.clusters, gap 0.02). Project 01
 * also drops groups under 5% of agents; with six residents every group is above that.
 */
export function opinionCamps(opinions: readonly number[], gap = CAMP_GAP): number {
  if (!opinions.length) return 0;
  const sorted = [...opinions].sort((a, b) => a - b);
  let camps = 1;
  for (let i = 1; i < sorted.length; i++) if (sorted[i] - sorted[i - 1] > gap) camps++;
  return camps;
}
function integer(value: unknown, label: string, min: number, max: number): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < min || value > max) {
    throw new RangeError(`${label} must be an integer between ${min} and ${max}`);
  }
  return value;
}
function configWith(base: Config, patch: Partial<Config>): Config {
  if (!patch || typeof patch !== 'object' || Array.isArray(patch)) throw new TypeError('Invalid config');
  const result = { ...base };
  for (const [key, value] of Object.entries(patch)) {
    if (Object.hasOwn(LIMITS, key)) {
      if (typeof value !== 'number' || !Number.isFinite(value)) throw new TypeError(`Invalid ${key}`);
      const field = key as keyof typeof LIMITS;
      const [min, max] = LIMITS[field];
      result[field] = clamp(field === 'memoryDepth' ? Math.floor(value) : value, min, max);
    } else if (key === 'reflection' && typeof value === 'boolean') result.reflection = value;
    else if (key === 'encounterMode' && (value === 'local' || value === 'random')) result.encounterMode = value;
    else throw new TypeError(`Invalid config field: ${key}`);
  }
  return result;
}

function random(world: World): number {
  // LCG state, including zero, survives JSON save/restore exactly.
  world.rng = (Math.imul(world.rng, 1664525) + 1013904223) >>> 0;
  return world.rng / 4294967296;
}
function event(world: World, kind: EventKind, text: string, agents: string[], location: LocationId | null): WorldEvent {
  const last = world.events.at(-1);
  const serial = last ? Number(last.id.split(':')[2]) + 1 : 1;
  if (!Number.isSafeInteger(serial) || serial > Number.MAX_SAFE_INTEGER - 10) throw new RangeError('Event ID limit reached');
  const result: WorldEvent = { id: `e:${world.turn}:${serial}`, turn: world.turn, kind, text, agentIds: agents, location };
  world.events.push(result);
  if (world.events.length > MAX_EVENTS) world.events.splice(0, world.events.length - MAX_EVENTS);
  return result;
}
function remember(world: World, agent: Agent, source: WorldEvent, tags: string[], importance = 0.4,
  sources = [source.id], kind: Memory['kind'] = 'observation'): void {
  agent.memories.push({ id: `m:${agent.id}:${source.id}`, turn: world.turn, text: source.text,
    importance, tags: [...new Set(tags)], sourceIds: sources, kind });
  if (agent.memories.length > MAX_MEMORIES) {
    agent.memories = agent.memories.slice(-MAX_MEMORIES);
    const rawIds = new Set(agent.memories.filter(m => m.kind === 'observation').map(m => m.id));
    agent.memories = agent.memories.filter(m => m.kind === 'observation' || m.sourceIds.every(id => rawIds.has(id)));
  }
  agent.knowsDinner = agent.memories.some(m => m.tags.includes('dinner'));
}
function decide(world: World, agent: Agent, action: EventKind, text: string, recalled: ReturnType<typeof retrieveMemories>): void {
  agent.activity = text;
  agent.lastDecision = { turn: world.turn, action, text, memoryIds: recalled.map(r => r.memory.id),
    scores: recalled.map(r => ({ id: r.memory.id, score: r.score })) };
}

export function createWorld(seed = 42, lesson = 6): World {
  integer(seed, 'seed', -Number.MAX_SAFE_INTEGER, Number.MAX_SAFE_INTEGER);
  integer(lesson, 'lesson', 1, LESSON_COUNT);
  // Each lesson keeps the entire town and its routines. Only the mechanism under study changes.
  // Lesson 7 mirrors project 01's Deffuant-Weisbuch setup: anyone can meet anyone
  // (random encounters) and a listening pair meets in the middle (mu = susceptibility = 0.5).
  const config: Config = lesson === OPINION_LESSON
    ? { ...DEFAULT_CONFIG, memoryDepth: 6, reflection: false, encounterMode: 'random', susceptibility: 0.5, confidenceBound: 0.5 }
    : { ...DEFAULT_CONFIG, memoryDepth: lesson >= 5 ? 8 : 6, reflection: lesson >= 5, encounterMode: 'local' };
  const names = ['Ada', 'Ben', 'Cara', 'Dev', 'Eli', 'Fran'];
  const roles = ['organiser', 'maker', 'librarian', 'gardener', 'designer', 'teacher'];
  const colors = ['#dc805a', '#578dad', '#b19950', '#709d6d', '#9d7aa7', '#c77788'];
  const bios = ['Brings neighbours together over food.', 'Builds useful things and likes practical ideas.',
    'Shares books and listens carefully.', 'Tends the garden and values quiet breaks.',
    'Sketches public spaces and seeks new perspectives.', 'Teaches neighbours and makes time for people.'];
  const world: World = { version: 1, seed: seed >>> 0, rng: seed >>> 0, turn: 0, lesson, config,
    agents: [], events: [], closedLocations: [], metrics: [] };
  world.agents = IDS.map((id, i) => {
    const opinion = 0.15 + i * 0.14;
    return { id, name: names[i], role: roles[i], color: colors[i], bio: bios[i],
      location: JOBS[i], opinion, initialOpinion: opinion, energy: 78 + Math.floor(random(world) * 16),
      sociability: [0.98, 0.85, 0.65, 0.7, 0.92, 0.9][i], goal: i === 0 ? 'Invite neighbours to dinner at the cafe at 20:00.' : `Spend time at the ${JOBS[i]} and meet a neighbour.`,
      activity: 'Starting the day at 08:00.', knowsDinner: false, attended: false, memories: [],
      relationships: Object.fromEntries(IDS.filter(other => other !== id).map(other => [other, 0])),
      plan: [`Morning: ${JOBS[i]}`, 'Take a social break', 'Return home to rest'], lastDecision: null };
  });
  const setup = event(world, 'plan', 'Ada plans a neighbours’ dinner at the cafe at 20:00 (turn 24).', ['ada'], 'cafe');
  remember(world, world.agents[0], setup, ['dinner', 'cafe', '20:00'], 1);
  world.metrics.push(summarize(world));
  return world;
}

/** Score the entire private store, then return the top k. Depth never changes storage. */
export function retrieveMemories(agent: Agent, world: World, query = ''): { memory: Memory; score: number }[] {
  if (typeof query !== 'string') throw new TypeError('query must be text');
  const terms = [...new Set(query.toLowerCase().match(/[a-z0-9]+/g) ?? [])];
  const depth = world.config.memoryDepth;
  if (depth === 0) return [];
  return agent.memories.map(memory => {
    const words = new Set(`${memory.text} ${memory.tags.join(' ')}`.toLowerCase().match(/[a-z0-9]+/g) ?? []);
    const relevance = terms.length ? terms.filter(term => words.has(term)).length / terms.length : 0;
    const recency = 1 / (1 + Math.max(0, world.turn - memory.turn) / 6);
    return { memory, score: world.config.recencyWeight * recency + world.config.importanceWeight * memory.importance
      + world.config.relevanceWeight * relevance };
  }).sort((a, b) => b.score - a.score || b.memory.turn - a.memory.turn || (a.memory.id < b.memory.id ? -1 : a.memory.id > b.memory.id ? 1 : 0)).slice(0, depth);
}

/**
 * Conversations/reflections are totals within the retained, bounded event window.
 * Only the opinion lesson also records every resident's opinion per turn (canonical
 * resident order), so lessons 1-6 keep their original metrics and saves.
 */
export function summarize(world: World): Metrics {
  const mean = world.agents.reduce((s, a) => s + a.opinion, 0) / world.agents.length;
  const metrics: Metrics = { turn: world.turn, informed: world.agents.filter(a => a.knowsDinner).length,
    attended: world.agents.filter(a => a.attended).length,
    conversations: world.events.filter(e => e.kind === 'talk' || e.kind === 'invite').length,
    reflections: world.events.filter(e => e.kind === 'reflect').length,
    dispersion: Math.sqrt(world.agents.reduce((s, a) => s + (a.opinion - mean) ** 2, 0) / world.agents.length),
    meanEnergy: world.agents.reduce((s, a) => s + a.energy, 0) / world.agents.length };
  if (world.lesson === OPINION_LESSON) metrics.opinions = world.agents.map(a => a.opinion);
  return metrics;
}
function refreshMetrics(world: World): void {
  if (world.metrics.at(-1)?.turn === world.turn) world.metrics.pop();
  world.metrics.push(summarize(world));
  if (world.metrics.length > MAX_METRICS) world.metrics.splice(0, world.metrics.length - MAX_METRICS);
}

export function updateConfig(world: World, patch: Partial<Config>): World {
  const config = configWith(world.config, patch);
  const next = parseWorld(world);
  next.config = config;
  event(next, 'intervention', `Settings changed: ${Object.keys(patch).map(k => `${k}=${config[k as keyof Config]}`).join(', ') || 'no changes'}.`, [], null);
  refreshMetrics(next);
  return next;
}

/** Individual controls change current state, preserving initial opinion and stored history. */
export function updateAgent(world: World, id: string, patch: Partial<Pick<Agent, 'sociability' | 'opinion' | 'energy'>>): World {
  if (!IDS.includes(id)) throw new TypeError('Unknown resident');
  const changes = record(patch, 'resident patch');
  const validated: Partial<Pick<Agent, 'sociability' | 'opinion' | 'energy'>> = {};
  for (const [field, value] of Object.entries(changes)) {
    if (!['sociability', 'opinion', 'energy'].includes(field)) throw new TypeError(`Invalid resident field: ${field}`);
    if (typeof value !== 'number' || !Number.isFinite(value)) throw new TypeError(`Invalid resident ${field}`);
    validated[field as keyof typeof validated] = clamp(value, 0, field === 'energy' ? 100 : 1);
  }
  const next = parseWorld(world);
  const agent = next.agents.find(a => a.id === id)!;
  Object.assign(agent, validated);
  event(next, 'intervention', `${agent.name} changed: ${Object.entries(validated).map(([key, value]) => `${key}=${value}`).join(', ') || 'no changes'}.`, [id], agent.location);
  refreshMetrics(next);
  return next;
}

export function setLocationClosed(world: World, id: LocationId, closed: boolean): World {
  if (!LOCATIONS.includes(id) || typeof closed !== 'boolean') throw new TypeError('Invalid location intervention');
  const next = parseWorld(world);
  if (closed && !next.closedLocations.includes(id)) next.closedLocations.push(id);
  if (!closed) next.closedLocations = next.closedLocations.filter(l => l !== id);
  // The dashboard's global intervention log is not a resident's knowledge.
  const witnesses = next.agents.filter(a => a.location === id);
  const source = event(next, 'intervention', `${id} is now ${closed ? 'closed' : 'open'}.`, witnesses.map(a => a.id), id);
  for (const a of witnesses) remember(next, a, source, [id, closed ? 'closed' : 'open'], 0.95);
  refreshMetrics(next);
  return next;
}

type Recall = ReturnType<typeof retrieveMemories>;
type Intent = { kind: EventKind; destination?: LocationId; partner?: string; reason?: string };
const has = (recall: Recall, tag: string) => recall.some(r => r.memory.tags.includes(tag));
function knowsClosed(recall: Recall, id: LocationId): boolean {
  const news = recall.filter(r => r.memory.tags.includes(id) && (r.memory.tags.includes('closed') || r.memory.tags.includes('open')))
    .sort((a, b) => b.memory.turn - a.memory.turn || Number(b.memory.id.split(':').at(-1)) - Number(a.memory.id.split(':').at(-1)));
  return !!news[0]?.memory.tags.includes('closed');
}
function canAttend(world: World, agent: Agent, recalled: Recall): boolean {
  const venue = knowsClosed(recalled, 'cafe') ? 'square' : 'cafe';
  return world.turn === 24 && has(recalled, 'dinner') && agent.energy >= 20
    && agent.location === venue && !world.closedLocations.includes(venue);
}
function routine(world: World, agent: Agent, recalled: Recall): Intent {
  const index = IDS.indexOf(agent.id);
  if (world.closedLocations.includes(agent.location)) {
    return { kind: 'move', destination: LOCATIONS.find(l => !world.closedLocations.includes(l) && (l === 'square'))
      ?? LOCATIONS.find(l => !world.closedLocations.includes(l)), reason: 'Leave a closed location.' };
  }
  if (agent.energy < (world.turn === 24 ? 20 : 25)) return { kind: 'rest', reason: 'Recharge before doing more.' };
  if (world.turn >= 21 && world.turn <= 24 && has(recalled, 'dinner')) {
    const venue = knowsClosed(recalled, 'cafe') ? 'square' : 'cafe';
    if (canAttend(world, agent, recalled)) {
      return { kind: 'attend', reason: venue === 'square' ? 'Recall dinner and join the fallback meeting in the square.' : 'Recall the invitation and join dinner at 20:00.' };
    }
    if (agent.location !== venue) return { kind: 'move', destination: venue, reason: 'Follow the remembered dinner invitation.' };
    return { kind: 'work', reason: 'Help prepare the remembered dinner.' };
  }
  if (world.turn > 24 && world.turn < 30 && agent.location !== 'homes') return { kind: 'move', destination: 'homes', reason: 'Head home after the evening.' };
  if (world.turn > 24 && world.turn < 30) return { kind: 'rest', reason: 'Rest at home.' };
  // Staggered work / cafe / square / home cycles keep encounters spatially plausible.
  const phase = (world.turn + index * 2) % 20;
  let destination: LocationId = phase < 7 ? JOBS[index] : phase < 12 ? 'cafe' : phase < 17 ? 'square' : 'homes';
  if (world.turn <= 5 && [0, 1, 4, 5].includes(index)) destination = 'cafe';
  if (knowsClosed(recalled, destination)) destination = 'square';
  if (destination !== agent.location) return { kind: 'move', destination, reason: 'Follow a daily routine and make time for neighbours.' };
  if (world.config.reflection && world.turn % 7 === index % 7 && agent.memories.filter(m => m.kind === 'observation').length >= 3
    && !agent.memories.some(m => m.kind === 'reflection' && world.turn - m.turn < 7)) return { kind: 'reflect' };
  return { kind: destination === 'homes' ? 'rest' : 'work' };
}

function eligible(world: World, a: Agent, b: Agent): boolean {
  return a.id !== b.id && a.energy >= 12 && b.energy >= 12
    && !world.closedLocations.includes(a.location) && !world.closedLocations.includes(b.location)
    && (world.config.encounterMode === 'random' || a.location === b.location);
}
function converse(world: World, a: Agent, b: Agent, before: Agent[], recall: Map<string, Recall>): void {
  const oldA = before.find(x => x.id === a.id)!;
  const oldB = before.find(x => x.id === b.id)!;
  const ra = recall.get(a.id)!;
  const rb = recall.get(b.id)!;
  const host = has(ra, 'dinner') ? a : has(rb, 'dinner') ? b : undefined;
  const listener = host?.id === a.id ? b : a;
  const closure = knowsClosed(ra, 'cafe') || knowsClosed(rb, 'cafe');
  const invitation = !!host && world.turn <= 24;
  const topic = ['a shared tool shelf', 'more trees in the square', 'a neighbourhood reading evening', 'a weekend craft class'][world.turn % 4];
  let text = invitation
    ? `${host.name} tells ${listener.name}: “Come to dinner at the cafe at 20:00, turn 24.${closure ? ' The cafe is closed; let’s meet in the square instead.' : ' Bring an idea for the neighbourhood!'}” ${listener.name} agrees to try to come.`
    : `${a.name} and ${b.name} discuss ${topic}. ${a.name} shares a suggestion; ${b.name} responds with a practical example.${closure ? ' They also share the news that the cafe is closed.' : ''}`;
  const attendees = [oldA, oldB].filter(resident => canAttend(world, resident, recall.get(resident.id)!));
  if (attendees.length) text += ` ${attendees.map(resident => resident.name).join(' and ')} attend the remembered dinner while talking.`;
  const abstract = world.config.encounterMode === 'random';
  const source = event(world, invitation ? 'invite' : 'talk', `${abstract ? '[Abstract random encounter experiment] ' : ''}${text}`,
    [a.id, b.id], abstract ? null : oldA.location);
  const tags = ['conversation', ...(invitation ? ['dinner', 'cafe', '20:00'] : []), ...(closure ? ['cafe', 'closed'] : [])];
  for (const resident of [a, b]) {
    decide(world, resident, source.kind, source.text, recall.get(resident.id)!);
    const attends = attendees.some(a => a.id === resident.id);
    if (attends) resident.attended = true;
    remember(world, resident, source, [...tags, ...(attends ? ['attend'] : [])], invitation ? 0.95 : 0.6);
    resident.energy = clamp(resident.energy - 3, 0, 100);
    const other = resident.id === a.id ? b : a;
    resident.relationships[other.id] = clamp(resident.relationships[other.id] + (resident.sociability * 0.08), -1, 1);
  }
  // Both updates use the same pre-turn snapshot; the pair's mean is conserved.
  const gap = oldB.opinion - oldA.opinion;
  if (Math.abs(gap) <= world.config.confidenceBound) {
    a.opinion = oldA.opinion + world.config.susceptibility * gap;
    b.opinion = oldB.opinion - world.config.susceptibility * gap;
  }
}

function commitSingle(world: World, agent: Agent, intent: Intent, recalled: Recall): void {
  let { kind } = intent;
  let text = intent.reason ?? '';
  let tags: string[] = [kind, agent.location];
  if (kind === 'work' && canAttend(world, agent, recalled)) {
    kind = 'attend';
    text = 'Help with and attend the remembered dinner at 20:00.';
  }
  if (kind === 'move') {
    const destination = intent.destination;
    if (!destination || world.closedLocations.includes(destination)) {
      kind = 'rest';
      text = destination ? `${agent.name} finds ${destination} closed and pauses to reconsider.` : `${agent.name} rests because no open destination is available.`;
      tags = destination ? [destination, 'closed'] : ['rest'];
      agent.energy = clamp(agent.energy + 8, 0, 100);
    } else {
      text = `${agent.name} moves from ${agent.location} to ${destination}. ${text}`;
      agent.location = destination;
      agent.energy = clamp(agent.energy - 4, 0, 100);
      tags = ['move', destination];
    }
  } else if (kind === 'reflect') {
    const sources = recalled.filter(r => r.memory.kind === 'observation').slice(0, 3);
    if (sources.length < 2) { kind = 'rest'; text = 'Rest: too few observations for a grounded reflection.'; }
    else {
      text = `${agent.name} reflects on observed experiences: ${sources.map(r => r.memory.text).join(' ')} Together these are reminders for the next plan.`;
      const source = event(world, 'reflect', text, [agent.id], agent.location);
      decide(world, agent, 'reflect', text, recalled);
      remember(world, agent, source, [...new Set(['reflection', ...sources.flatMap(r => r.memory.tags)])], 0.85,
        sources.map(r => r.memory.id), 'reflection');
      agent.energy = clamp(agent.energy - 1, 0, 100);
      return;
    }
  }
  if (kind === 'rest') {
    text ||= `${agent.name} takes a quiet break to recharge.`;
    if (intent.kind !== 'move') agent.energy = clamp(agent.energy + 12, 0, 100);
  } else if (kind === 'work') {
    text = `${agent.name} ${text || `works on a small ${agent.role} project at the ${agent.location}.`}`;
    agent.energy = clamp(agent.energy - 2, 0, 100);
  } else if (kind === 'attend') {
    agent.attended = true;
    text = `${agent.name}: ${text}`;
    tags = ['dinner', 'attend', agent.location];
    agent.energy = clamp(agent.energy - 5, 0, 100);
  }
  const source = event(world, kind, text, [agent.id], agent.location);
  decide(world, agent, kind, text, recalled);
  remember(world, agent, source, tags, kind === 'attend' ? 1 : tags.includes('closed') ? 0.95 : 0.3);
}

function advance(world: World, actions?: PolicyAction[]): World {
  if (world.turn >= MAX_TURN) throw new RangeError('Maximum simulation turn reached');
  world.turn++;
  const before = world.agents.map(a => structuredClone(a));
  // Recall and all action eligibility are frozen before anyone acts or passes on news.
  const recall = new Map(before.map(a => [a.id, retrieveMemories(a, world, 'dinner cafe closed square neighbour')]));
  const intents = new Map<string, Intent>();
  for (const a of before) {
    const memories = recall.get(a.id)!;
    if (world.turn <= 24 && has(memories, 'dinner')) {
      const venue = knowsClosed(memories, 'cafe') ? 'square' : 'cafe';
      world.agents.find(x => x.id === a.id)!.plan = [`Recall dinner at turn 24`, `Meet at ${venue}`, 'Rest if energy is low'];
      world.agents.find(x => x.id === a.id)!.goal = `Meet neighbours at ${venue} for dinner at 20:00.`;
    }
    intents.set(a.id, routine(world, a, memories));
  }
  if (actions !== undefined) {
    for (const a of before) {
      const proposals = actions.filter(p => p && typeof p === 'object' && p.agentId === a.id);
      const p = proposals[0];
      let reason = proposals.length !== 1 ? 'missing or duplicate proposal' : '';
      if (!reason && (!p || !['move', 'talk', 'rest', 'work'].includes(p.kind))) reason = 'unsupported action';
      if (!reason && p.text !== undefined && (typeof p.text !== 'string' || p.text.length > 1000)) reason = 'invalid narration';
      if (!reason && p.kind === 'move' && (!LOCATIONS.includes(p.targetLocation!) || world.closedLocations.includes(p.targetLocation!) || p.targetLocation === a.location)) reason = 'destination is invalid, closed, or unchanged';
      if (!reason && p.kind === 'work' && world.closedLocations.includes(a.location)) reason = 'workplace is closed';
      if (!reason && p.kind === 'talk') {
        const other = before.find(b => b.id === p.targetAgentId);
        if (!other || !eligible(world, a, other)) reason = 'partner is not eligible';
      }
      intents.set(a.id, reason ? { kind: 'rest', reason: `Policy proposal rejected (${reason}); ${a.name} rests.` }
        : { kind: p.kind, destination: p.targetLocation, partner: p.targetAgentId, reason: `External policy chose ${p.kind}.` });
    }
  }
  const done = new Set<string>();
  for (const a of before) {
    if (done.has(a.id)) continue;
    const intent = intents.get(a.id)!;
    let partner: Agent | undefined;
    if (actions !== undefined && intent.kind === 'talk') {
      partner = before.find(b => b.id === intent.partner && !done.has(b.id)
        && intents.get(b.id)?.kind === 'talk' && intents.get(b.id)?.partner === a.id);
      if (!partner) { intent.kind = 'rest'; intent.reason = 'Policy conversation rejected: partner must propose the reciprocal talk and be free; resting.'; }
    } else if (actions === undefined && !['attend', 'reflect'].includes(intent.kind)
      && a.energy >= 25 && !(world.turn >= 21 && world.turn <= 24) && random(world) < world.config.sociability * a.sociability) {
      const candidates = before.filter(b => !done.has(b.id) && eligible(world, a, b)
        && b.energy >= 25 && !['attend', 'reflect'].includes(intents.get(b.id)!.kind));
      // Seek a less familiar neighbour using only the initiator's directed relationships.
      // Other residents' private recall must not guide partner selection.
      candidates.sort((b, c) => a.relationships[b.id] - a.relationships[c.id]);
      partner = candidates[0];
    }
    const resident = world.agents.find(b => b.id === a.id)!;
    if (partner) {
      converse(world, resident, world.agents.find(b => b.id === partner.id)!, before, recall);
      done.add(partner.id);
    } else commitSingle(world, resident, intent, recall.get(a.id)!);
    done.add(a.id);
  }
  // Observer-facing audit history is never copied into any resident's memory.
  // The public types store only lastDecision, so bounded events preserve earlier scores.
  const audit = world.agents.map(a => ({ agentId: a.id, action: a.lastDecision!.action,
    memoryIds: a.lastDecision!.memoryIds, scores: a.lastDecision!.scores }));
  event(world, 'plan', `Decision audit (${actions === undefined ? 'offline rules' : 'external proposals'}): ${JSON.stringify(audit)}`, [], null);
  refreshMetrics(world);
  return world;
}

export function stepWorld(world: World, count = 1): World {
  integer(count, 'count', 0, 1000);
  if (world.turn + count > MAX_TURN) throw new RangeError('Maximum simulation turn reached');
  const next = parseWorld(world);
  for (let i = 0; i < count; i++) advance(next);
  return next;
}

/**
 * One committed turn. Missing/duplicate/illegal proposals become a logged rest.
 * Talks require reciprocal proposals: both residents spend their one primary action.
 * Work at the remembered dinner venue at turn 24 means helping with/attending
 * dinner; eligible talk participants also attend. Rest and movement remain as proposed.
 * Unknown resident IDs and a malformed outer actions array throw before any commit.
 * Policy text is not evidence: only engine-verified actions enter private memory.
 */
export function stepWorldWithActions(world: World, actions: PolicyAction[]): World {
  if (!Array.isArray(actions) || actions.length > 12) throw new TypeError('Expected at most 12 policy proposals');
  for (const p of actions) {
    if (!p || typeof p !== 'object' || !IDS.includes(p.agentId)) throw new TypeError('Unknown policy resident');
  }
  return advance(parseWorld(world), actions);
}

// Save validation deliberately reconstructs every field. It rejects malformed,
// oversized, non-finite and inconsistent data without executing saved policy text.
function record(value: unknown, label: string): Record<string, unknown> {
  if (!value || typeof value !== 'object' || Array.isArray(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) throw new TypeError(`Invalid ${label}`);
  const descriptors = Object.getOwnPropertyDescriptors(value);
  if (Object.values(descriptors).some(d => !Object.hasOwn(d, 'value'))) throw new TypeError(`Accessors are not valid ${label}`);
  return value as Record<string, unknown>;
}
function str(value: unknown, label: string, max = 2000): string {
  if (typeof value !== 'string' || value.length > max) throw new TypeError(`Invalid ${label}`);
  return value;
}
function num(value: unknown, label: string, min = 0, max = 1): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < min || value > max) throw new TypeError(`Invalid ${label}`);
  return value;
}
function bool(value: unknown, label: string): boolean {
  if (typeof value !== 'boolean') throw new TypeError(`Invalid ${label}`);
  return value;
}
function list(value: unknown, label: string, max: number): unknown[] {
  if (!Array.isArray(value) || value.length > max || Object.keys(value).length !== value.length) throw new TypeError(`Invalid ${label}`);
  for (let i = 0; i < value.length; i++) {
    if (!Object.hasOwn(Object.getOwnPropertyDescriptor(value, String(i)) ?? {}, 'value')) throw new TypeError(`Invalid ${label}`);
  }
  return value;
}
function member<T extends string>(value: unknown, values: readonly T[], label: string): T {
  if (typeof value !== 'string' || !values.includes(value as T)) throw new TypeError(`Invalid ${label}`);
  return value as T;
}
function unique<T>(values: T[], label: string): T[] {
  if (new Set(values).size !== values.length) throw new TypeError(`Duplicate ${label}`);
  return values;
}
function sourceId(value: unknown, owner: string, turn: number): string {
  const id = str(value, 'source ID', 100);
  const match = /^(?:m:([a-z]+):)?e:(\d+):(\d+)$/.exec(id);
  if (!match || (match[1] && match[1] !== owner)) throw new TypeError('Invalid/private source ID');
  integer(Number(match[2]), 'source turn', 0, turn);
  integer(Number(match[3]), 'source serial', 1, Number.MAX_SAFE_INTEGER - 10);
  return id;
}

export function parseWorld(value: unknown): World {
  const v = record(value, 'world');
  if (v.version !== 1) throw new TypeError('Unsupported save version');
  const turn = integer(v.turn, 'turn', 0, MAX_TURN);
  const rawConfig = record(v.config, 'config');
  if (Object.keys(rawConfig).length !== Object.keys(DEFAULT_CONFIG).length) throw new TypeError('Incomplete config');
  const config = configWith(DEFAULT_CONFIG, rawConfig);
  for (const key of Object.keys(LIMITS) as (keyof typeof LIMITS)[]) {
    if (config[key] !== rawConfig[key]) throw new TypeError(`Out-of-range saved ${key}`);
  }
  const events = list(v.events, 'events', MAX_EVENTS).map(item => {
    const e = record(item, 'event');
    const et = integer(e.turn, 'event turn', 0, turn);
    const id = sourceId(e.id, '', et);
    if (!id.startsWith(`e:${et}:`)) throw new TypeError('Invalid event ID');
    return { id, turn: et, kind: member(e.kind, KINDS, 'event kind'), text: str(e.text, 'event text', 100_000),
      agentIds: unique(list(e.agentIds, 'event agents', 6).map(a => member(a, IDS, 'resident')), 'event agent'),
      location: e.location === null ? null : member(e.location, LOCATIONS, 'event location') };
  });
  unique(events.map(e => e.id), 'event');
  for (let i = 1; i < events.length; i++) {
    if (events[i].turn < events[i - 1].turn || Number(events[i].id.split(':')[2]) <= Number(events[i - 1].id.split(':')[2])) throw new TypeError('Events out of order');
  }
  if (!events.length) throw new TypeError('Missing event history');
  const eventMap = new Map(events.map(e => [e.id, e]));
  const agents: Agent[] = list(v.agents, 'agents', 6).map(item => {
    const a = record(item, 'agent');
    const id = member(a.id, IDS, 'agent ID');
    const memories: Memory[] = list(a.memories, 'memories', MAX_MEMORIES).map(item => {
      const m = record(item, 'memory');
      const mt = integer(m.turn, 'memory turn', 0, turn);
      const mid = sourceId(m.id, id, mt);
      if (!mid.startsWith(`m:${id}:e:${mt}:`)) throw new TypeError('Invalid memory ID');
      const kind = member(m.kind, ['observation', 'reflection'] as const, 'memory kind');
      const sourceIds = unique(list(m.sourceIds, 'sources', 4).map(s => sourceId(s, id, mt)), 'source');
      if (!sourceIds.length || sourceIds.includes(mid)) throw new TypeError('Ungrounded memory');
      if (kind === 'observation' && (sourceIds.length !== 1 || sourceIds[0] !== mid.slice(id.length + 3))) throw new TypeError('Invalid observation provenance');
      if (kind === 'reflection' && (sourceIds.length < 2 || sourceIds.some(s => !s.startsWith(`m:${id}:`) || Number(s.split(':').at(-1)) >= Number(mid.split(':').at(-1))))) throw new TypeError('Invalid reflection provenance');
      for (const sid of sourceIds) {
        const witness = eventMap.get(sid.startsWith('m:') ? sid.split(':').slice(2).join(':') : sid);
        if (witness && !witness.agentIds.includes(id)) throw new TypeError('Private memory belongs to another witness');
      }
      const text = str(m.text, 'memory text', 8000);
      const ownEvent = eventMap.get(mid.split(':').slice(2).join(':'));
      if (ownEvent && (!ownEvent.agentIds.includes(id) || ownEvent.text !== text || (kind === 'reflection') !== (ownEvent.kind === 'reflect'))) throw new TypeError('Memory does not match its event');
      return { id: mid, turn: mt, kind, text, sourceIds, importance: num(m.importance, 'importance'),
        tags: unique(list(m.tags, 'tags', 20).map(t => str(t, 'tag', 80)), 'tag') };
    });
    unique(memories.map(m => m.id), 'memory');
    const rawIds = new Set(memories.filter(m => m.kind === 'observation').map(m => m.id));
    for (const m of memories) {
      if (m.kind === 'reflection' && m.sourceIds.some(id => !rawIds.has(id))) throw new TypeError('Missing raw reflection source');
    }
    for (let i = 1; i < memories.length; i++) if (Number(memories[i].id.split(':').at(-1)) <= Number(memories[i - 1].id.split(':').at(-1))) throw new TypeError('Memories out of order');
    const relationshipsRaw = record(a.relationships, 'relationships');
    if (Object.keys(relationshipsRaw).length !== 5) throw new TypeError('Incomplete relationships');
    const relationships: Record<string, number> = {};
    for (const other of IDS.filter(other => other !== id)) relationships[other] = num(relationshipsRaw[other], 'relationship', -1, 1);
    let lastDecision: Decision | null = null;
    if (a.lastDecision !== null) {
      const d = record(a.lastDecision, 'decision');
      const dt = integer(d.turn, 'decision turn', turn, turn);
      const memoryIds = unique(list(d.memoryIds, 'decision memories', LIMITS.memoryDepth[1]).map(s => sourceId(s, id, dt)), 'decision memory');
      if (memoryIds.some(s => !s.startsWith(`m:${id}:`))) throw new TypeError('Invalid decision memory');
      const scores = list(d.scores, 'scores', LIMITS.memoryDepth[1]).map(s => { const r = record(s, 'score'); return { id: sourceId(r.id, id, dt), score: num(r.score, 'score', 0, 3) }; });
      if (scores.length !== memoryIds.length || scores.some((s, i) => s.id !== memoryIds[i])) throw new TypeError('Decision scores mismatch');
      lastDecision = { turn: dt, action: member(d.action, KINDS, 'decision action'), text: str(d.text, 'decision text', 8000), memoryIds, scores };
    } else if (turn !== 0) throw new TypeError('Missing committed decision');
    const knowsDinner = bool(a.knowsDinner, 'knowsDinner');
    if (knowsDinner !== memories.some(m => m.tags.includes('dinner'))) throw new TypeError('Inconsistent dinner knowledge');
    const attended = bool(a.attended, 'attended');
    if (attended && turn < 24) throw new TypeError('Attendance before dinner');
    return { id, name: str(a.name, 'name', 80), role: str(a.role, 'role', 80), color: str(a.color, 'color', 80),
      bio: str(a.bio, 'bio'), location: member(a.location, LOCATIONS, 'location'), opinion: num(a.opinion, 'opinion'),
      initialOpinion: num(a.initialOpinion, 'initialOpinion'), energy: num(a.energy, 'energy', 0, 100), sociability: num(a.sociability, 'sociability'),
      goal: str(a.goal, 'goal'), activity: str(a.activity, 'activity', 8000), knowsDinner, attended, memories, relationships,
      plan: list(a.plan, 'plan', 12).map(p => str(p, 'plan entry')), lastDecision };
  });
  if (agents.length !== 6 || unique(agents.map(a => a.id), 'agent').length !== 6) throw new TypeError('Expected six residents');
  // Canonical order makes policy conflict resolution independent of object/array order in a save.
  agents.sort((a, b) => IDS.indexOf(a.id) - IDS.indexOf(b.id));
  const lesson = integer(v.lesson, 'lesson', 1, LESSON_COUNT);
  const metrics: Metrics[] = list(v.metrics, 'metrics', MAX_METRICS).map(item => {
    const m = record(item, 'metrics');
    const result: Metrics = { turn: integer(m.turn, 'metrics turn', 0, turn), informed: integer(m.informed, 'informed', 0, 6),
      attended: integer(m.attended, 'attended', 0, 6), conversations: integer(m.conversations, 'conversations', 0, MAX_EVENTS),
      reflections: integer(m.reflections, 'reflections', 0, MAX_EVENTS), dispersion: num(m.dispersion, 'dispersion'), meanEnergy: num(m.meanEnergy, 'meanEnergy', 0, 100) };
    if (lesson === OPINION_LESSON) {
      const opinions = list(m.opinions, 'recorded opinions', 6).map(o => num(o, 'recorded opinion'));
      if (opinions.length !== 6) throw new TypeError('Expected six recorded opinions');
      result.opinions = opinions;
    } else if (Object.hasOwn(m, 'opinions')) throw new TypeError('Recorded opinions belong to the opinion lesson only');
    return result;
  });
  if (!metrics.length || metrics.at(-1)!.turn !== turn) throw new TypeError('Missing current metrics');
  for (let i = 1; i < metrics.length; i++) if (metrics[i].turn !== metrics[i - 1].turn + 1) throw new TypeError('Metrics out of order');
  const world: World = { version: 1, seed: integer(v.seed, 'seed', 0, 0xffffffff), rng: integer(v.rng, 'rng', 0, 0xffffffff), turn,
    lesson, config, agents, events,
    closedLocations: unique(list(v.closedLocations, 'closedLocations', 6).map(l => member(l, LOCATIONS, 'closed location')), 'closed location'), metrics };
  const current = summarize(world);
  const last = metrics.at(-1)!;
  const scalar = (['turn', 'informed', 'attended', 'conversations', 'reflections', 'dispersion', 'meanEnergy'] as const);
  if (scalar.some(k => Math.abs(current[k] - last[k]) > 1e-9)
    || (current.opinions ?? []).some((o, i) => Math.abs(o - last.opinions![i]) > 1e-9)) throw new TypeError('Current metrics do not match world');
  return world;
}

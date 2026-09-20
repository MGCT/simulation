import { createWorld, DEFAULT_CONFIG } from '../engine';
import type { EventKind, LocationId, Memory, World } from '../types';
import { DIALS, type Claim, type Dial, type ExploreEvent, type ExploreMetric, type ExploreWorld, type Intervention, type Resident } from './types';

/** Offline, seeded rules. One turn is one hour, starting at 08:00. */
const IDS = ['ada', 'ben', 'cara', 'dev', 'eli', 'fran'];
const PLACES: LocationId[] = ['cafe', 'square', 'workshop', 'library', 'garden', 'homes'];
const JOBS: LocationId[] = ['cafe', 'workshop', 'library', 'garden', 'workshop', 'library'];
const EVENT_KINDS = ['work', 'eat', 'rest', 'move', 'talk', 'share', 'promise', 'fulfil', 'break', 'verify', 'rumour', 'correction', 'reflect', 'intervention'];
const LEGACY_KINDS = ['move', 'talk', 'invite', 'work', 'rest', 'reflect', 'plan', 'intervention', 'attend'];
const MAX_TURN = 1_000_000;
const MAX_FOOD = 10_000_000;
const MAX_EVENTS = 1_000_000;
const MAX_METRICS = 100_000;
const MAX_MEMORIES = 200_000;
const clamp = (v: number, low = 0, high = 100) => Math.max(low, Math.min(high, v));
const numberText = (v: number) => Number(v.toFixed(4)).toString();

function num(v: unknown, label: string, min: number, max: number, integral = false): asserts v is number {
  if (typeof v !== 'number' || !Number.isFinite(v) || v < min || v > max || (integral && !Number.isSafeInteger(v))) {
    throw new RangeError(`Invalid ${label}: expected ${integral ? 'integer' : 'number'} in ${min}..${max}`);
  }
}
function requireThat(condition: unknown, label: string): asserts condition {
  if (!condition) throw new TypeError(`Invalid ${label}`);
}
function random(w: ExploreWorld): number {
  w.rng = (Math.imul(w.rng, 1664525) + 1013904223) >>> 0;
  return w.rng / 4294967296;
}
function id(w: ExploreWorld, prefix: string): string {
  num(w.nextId, 'next ID', 1, Number.MAX_SAFE_INTEGER - 1, true);
  return `${prefix}:${w.nextId++}`;
}

// Copy mutable state once per API call. Historical records are never edited.
function fork(w: ExploreWorld): ExploreWorld {
  return { ...w, config: { ...w.config }, agents: w.agents.map(a => ({ ...a,
    relationships: { ...a.relationships }, claimBeliefs: { ...a.claimBeliefs }, memories: [...a.memories], plan: [...a.plan] })),
  closedLocations: [...w.closedLocations], claims: w.claims.map(c => ({ ...c })),
  commitments: w.commitments.map(c => ({ ...c })), schedule: w.schedule.map(s => ({ ...s })),
  ramps: w.ramps.map(r => ({ ...r })), events: [...w.events], metrics: [...w.metrics] };
}
function emit(w: ExploreWorld, kind: ExploreEvent['kind'], text: string, agentIds: string[] = [], sourceIds: string[] = []): ExploreEvent {
  if (w.events.length >= MAX_EVENTS) throw new RangeError('Event archive limit reached; export this world and start a new run.');
  const e = { id: id(w, 'e'), turn: w.turn, kind, text, agentIds: [...agentIds], sourceIds: [...new Set(sourceIds)] };
  w.events.push(e);
  return e;
}
function remember(w: ExploreWorld, a: Resident, e: ExploreEvent, tags: string[] = [], importance = 0.4, sources = [e.id], kind: Memory['kind'] = 'observation'): void {
  if (a.memories.length >= MAX_MEMORIES) throw new RangeError('Memory archive limit reached; export this world and start a new run.');
  a.memories.push({ id: id(w, 'm'), turn: w.turn, text: e.text, importance, tags: [...new Set(tags)], sourceIds: [...sources], kind });
}

/** Rank the entire private archive before applying retrieval depth. Recency
 * discounts age without silently excluding old, salient claim evidence. */
function recall(w: ExploreWorld, a: Resident): { memory: Memory; score: number }[] {
  if (w.config.memoryDepth < 1) return [];
  return a.memories.map(memory => ({ memory, score:
    memory.importance + 1 / (1 + (w.turn - memory.turn) / 12) + (memory.tags.some(t => t.startsWith('claim:')) ? 1 : 0),
  })).sort((a, b) => b.score - a.score || b.memory.turn - a.memory.turn || Number(b.memory.id.slice(2)) - Number(a.memory.id.slice(2)))
    .slice(0, Math.floor(w.config.memoryDepth));
}
export function getResidentEvidence(w: ExploreWorld, residentId: string): Memory[] {
  const a = w.agents.find(a => a.id === residentId);
  requireThat(a, 'resident ID');
  return structuredClone(recall(w, a).map(r => r.memory));
}
function latestClaimEvidence(memories: Memory[], claimId: string): Memory | undefined {
  return memories.filter(m => m.tags.includes(`claim:${claimId}`))
    .sort((a, b) => b.turn - a.turn || Number(b.id.slice(2)) - Number(a.id.slice(2)))[0];
}
function action(w: ExploreWorld, a: Resident, kind: EventKind, text: string, evidence: ReturnType<typeof recall>): void {
  a.activity = text;
  a.lastDecision = { turn: w.turn, action: kind, text, memoryIds: evidence.map(r => r.memory.id),
    scores: evidence.map(r => ({ id: r.memory.id, score: r.score })) };
}
function relation(a: Resident, b: Resident, change: number): void {
  a.relationships[b.id] = clamp(a.relationships[b.id] + change, -1, 1);
}

export function createExploreWorld(seed = 42): ExploreWorld {
  num(seed, 'seed', -Number.MAX_SAFE_INTEGER, Number.MAX_SAFE_INTEGER, true);
  const base = createWorld(seed);
  const w: ExploreWorld = { kind: 'exploration', version: 1, seed: base.seed, rng: base.rng, turn: 0,
    config: { resourceRate: 1.6, consumption: 0.4, sociability: 0.65, cooperation: 0.7, trust: 0.7, skepticism: 0.45, memoryDepth: 8, reflection: true },
    agents: base.agents.map((a, i) => ({ ...a, food: [3, 2, 1.5, 5, 2.5, 1][i], hunger: 0,
      cooperativeness: [0.9, 0.6, 0.8, 0.7, 0.5, 0.85][i], skepticism: [0.35, 0.7, 0.9, 0.6, 0.5, 0.75][i],
      lastSocialTurn: 0, claimBeliefs: {}, memories: [], knowsDinner: false, attended: false,
      goal: 'Balance food, work, rest and relationships with neighbours.', activity: 'Starting another day at 08:00.',
      plan: [`Daytime: work at ${JOBS[i]}`, 'Visit the cafe or square', 'Rest at home overnight'], lastDecision: null })),
    foodStore: 24, closedLocations: [], claims: [], commitments: [], schedule: [], ramps: [], events: [], metrics: [], nextId: 1 };
  emit(w, 'intervention', 'A new exploratory neighbourhood begins. Decisions use seeded rules; no external model calls.');
  sample(w);
  return w;
}

export function summarizeExplore(w: ExploreWorld): ExploreMetric {
  return { turn: w.turn, food: w.foodStore + w.agents.reduce((s, a) => s + a.food, 0),
    meanEnergy: w.agents.reduce((s, a) => s + a.energy, 0) / 6,
    meanHunger: w.agents.reduce((s, a) => s + a.hunger, 0) / 6,
    isolated: w.agents.filter(a => w.turn - a.lastSocialTurn >= 24).length,
    // Evaluator-only truth access: policy/retrieval below never reads this field.
    believers: w.agents.filter(a => w.claims.some(c => !c.truth && a.claimBeliefs[c.id] === 'believed')).length,
    shares: w.events.filter(e => e.kind === 'share').length,
    fulfilled: w.commitments.filter(c => c.status === 'fulfilled').length,
    broken: w.commitments.filter(c => c.status === 'broken').length };
}
function sample(w: ExploreWorld): void {
  if (w.metrics.length >= MAX_METRICS) throw new RangeError('Metric archive limit reached; export this world and start a new run.');
  w.metrics.push(summarizeExplore(w));
}

function checkedIntervention(value: unknown, w: ExploreWorld): Intervention {
  const v = safeCopy(value) as Intervention;
  requireThat(v && typeof v === 'object' && !Array.isArray(v), 'intervention');
  switch (v.kind) {
    case 'dial': {
      shape(v, ['kind', 'field', 'value'], ['duration']);
      requireThat(Object.hasOwn(DIALS, v.field), 'dial');
      num(v.value, 'dial value', DIALS[v.field].min, DIALS[v.field].max, v.field === 'memoryDepth');
      if (v.duration !== undefined) num(v.duration, 'duration', 0, 10_000, true);
      break;
    }
    case 'reflection': shape(v, ['kind', 'value']); requireThat(typeof v.value === 'boolean', 'reflection'); break;
    case 'closure': shape(v, ['kind', 'location', 'closed']); requireThat(PLACES.includes(v.location) && typeof v.closed === 'boolean', 'closure'); break;
    case 'resource': shape(v, ['kind', 'amount']); num(v.amount, 'resource amount', -1_000_000, 1_000_000); break;
    case 'rumour': shape(v, ['kind', 'recipientId']); requireThat(IDS.includes(v.recipientId), 'rumour recipient'); break;
    case 'correction': shape(v, ['kind', 'claimId']); requireThat(w.claims.some(c => c.id === v.claimId), 'correction claim'); break;
    case 'resident':
      shape(v, ['kind', 'residentId', 'field', 'value']);
      requireThat(IDS.includes(v.residentId) && ['cooperativeness', 'skepticism'].includes(v.field), 'resident intervention');
      num(v.value, 'resident value', 0, 1); break;
    default: throw new TypeError('Invalid intervention kind');
  }
  return v;
}
function apply(w: ExploreWorld, v: Intervention, sourceIds: string[] = []): void {
  switch (v.kind) {
    case 'dial': {
      w.ramps = w.ramps.filter(r => r.field !== v.field);
      if (v.duration) {
        num(w.turn + v.duration, 'ramp end', 0, MAX_TURN, true);
        w.ramps.push({ field: v.field, from: w.config[v.field], to: v.value, startTurn: w.turn, endTurn: w.turn + v.duration });
      } else w.config[v.field] = v.value;
      emit(w, 'intervention', `Set ${v.field} to ${v.value}${v.duration ? ` over ${v.duration} hours` : ''}.`, [], sourceIds);
      break;
    }
    case 'reflection': w.config.reflection = v.value; emit(w, 'intervention', `Reflection ${v.value ? 'enabled' : 'disabled'}.`, [], sourceIds); break;
    case 'resident': {
      const a = w.agents.find(a => a.id === v.residentId)!;
      a[v.field] = v.value;
      emit(w, 'intervention', `${a.name}: ${v.field} set to ${v.value}.`, [a.id], sourceIds); break;
    }
    case 'closure': {
      w.closedLocations = w.closedLocations.filter(l => l !== v.location);
      if (v.closed) w.closedLocations.push(v.location);
      const witnesses = w.agents.filter(a => a.location === v.location);
      const e = emit(w, 'intervention', `${v.location} is now ${v.closed ? 'closed' : 'open'}.`, witnesses.map(a => a.id), sourceIds);
      for (const a of witnesses) remember(w, a, e, [v.location, v.closed ? 'closed' : 'open']);
      break;
    }
    case 'resource': {
      const before = w.foodStore;
      w.foodStore = clamp(before + v.amount, 0, MAX_FOOD);
      emit(w, 'intervention', `Shared food supply changed by ${numberText(w.foodStore - before)} units (requested ${v.amount}).`, [], sourceIds); break;
    }
    case 'rumour': {
      requireThat(w.claims.length < 10_000, 'claim archive limit');
      const a = w.agents.find(a => a.id === v.recipientId)!;
      const e = emit(w, 'rumour', `${a.name} hears an unverified report: food from the community garden is unsafe.`, [a.id], sourceIds);
      const c: Claim = { id: id(w, 'c'), text: 'Food from the community garden is unsafe.', sourceId: e.id,
        createdTurn: w.turn, location: 'garden', truth: false, correctedTurn: null };
      w.claims.push(c);
      const belief = random(w) < w.config.trust * (1 - a.skepticism * 0.5) ? 'believed' : 'unverified';
      a.claimBeliefs[c.id] = belief;
      remember(w, a, e, [`claim:${c.id}`, belief], 1);
      break;
    }
    case 'correction': {
      const c = w.claims.find(c => c.id === v.claimId)!;
      if (c.correctedTurn !== null) { emit(w, 'intervention', `A correction for ${c.id} is already posted at the library.`, [], [c.sourceId, ...sourceIds]); break; }
      c.correctedTurn = w.turn;
      // Posting is a public artifact, not a global broadcast to private beliefs.
      const witnesses = w.agents.filter(a => a.location === 'library' && !w.closedLocations.includes('library'));
      const e = emit(w, 'correction', `A public notice at the library retracts the report: "${c.text}"`, witnesses.map(a => a.id), [c.sourceId, ...sourceIds]);
      for (const a of witnesses) {
        a.claimBeliefs[c.id] = 'rejected';
        remember(w, a, e, [`claim:${c.id}`, 'rejected', 'notice'], 1);
      }
      break;
    }
  }
}

export function intervene(world: ExploreWorld, intervention: Intervention): ExploreWorld {
  const v = checkedIntervention(intervention, world);
  const w = fork(world);
  apply(w, v);
  sample(w);
  return w;
}
export function scheduleIntervention(world: ExploreWorld, turn: number, intervention: Intervention): ExploreWorld {
  num(turn, 'scheduled turn (must be in the future)', world.turn + 1, MAX_TURN, true);
  const v = checkedIntervention(intervention, world);
  if (v.kind === 'dial') num(turn + (v.duration ?? 0), 'ramp end', 0, MAX_TURN, true);
  requireThat(world.schedule.length < 10_000, 'schedule limit');
  const w = fork(world);
  const e = emit(w, 'intervention', `Scheduled ${v.kind} intervention for hour ${turn}.`);
  // A schedule uses its durable event ID, so cancellation cannot orphan provenance.
  w.schedule.push({ id: e.id, turn, intervention: v, applied: false });
  sample(w);
  return w;
}
export function cancelScheduledIntervention(world: ExploreWorld, scheduleId: string): ExploreWorld {
  const entry = world.schedule.find(s => s.id === scheduleId);
  requireThat(entry, 'scheduled intervention ID');
  const w = fork(world);
  if (entry.applied && entry.intervention.kind === 'dial') {
    const field = entry.intervention.field;
    const latest = [...w.events].reverse().find(e => e.kind === 'intervention' && e.text.startsWith(`Set ${field} to `));
    if (latest?.sourceIds.includes(scheduleId)) {
      w.ramps = w.ramps.filter(r => r.field !== field);
      // Retrieval already floors intermediate depths. Stopping its ramp records
      // that effective whole-number depth as the new endpoint.
      if (field === 'memoryDepth') w.config.memoryDepth = Math.floor(w.config.memoryDepth);
    }
  }
  w.schedule = w.schedule.filter(s => s.id !== scheduleId);
  emit(w, 'intervention', `Cancelled schedule ${scheduleId}; any ramp still owned by it stops at its current value.`, [], [scheduleId]);
  sample(w);
  return w;
}

function advanceRamps(w: ExploreWorld): void {
  for (const r of w.ramps) w.config[r.field] = w.turn >= r.endTurn ? r.to : r.from + (r.to - r.from) * ((w.turn - r.startTurn) / (r.endTurn - r.startTurn));
  w.ramps = w.ramps.filter(r => r.endTurn > w.turn);
}
function settleCommitments(w: ExploreWorld): void {
  for (const c of w.commitments) {
    if (c.status !== 'pending' || c.dueTurn !== w.turn) continue;
    const a = w.agents.find(a => a.id === c.fromId)!;
    const b = w.agents.find(a => a.id === c.toId)!;
    // A previously agreed delivery happens even across locations. It transfers
    // inventory only; no remote conversation or claim evidence is exchanged.
    const fulfilled = a.food >= c.amount && b.food + c.amount <= MAX_FOOD;
    if (fulfilled) { a.food -= c.amount; b.food += c.amount; }
    c.status = fulfilled ? 'fulfilled' : 'broken';
    relation(b, a, fulfilled ? 0.18 : -0.25);
    relation(a, b, fulfilled ? 0.06 : -0.04);
    const e = emit(w, fulfilled ? 'fulfil' : 'break', `${a.name} ${fulfilled ? `delivers ${numberText(c.amount)} food to` : 'cannot keep the food promise to'} ${b.name}.`, [a.id, b.id], [c.id]);
    for (const resident of [a, b]) remember(w, resident, e, ['commitment', c.status], 0.9);
  }
}
function consume(w: ExploreWorld, a: Resident): void {
  const demand = w.config.consumption;
  const personal = Math.min(a.food, demand);
  a.food -= personal;
  const shared = Math.min(w.foodStore, demand - personal);
  w.foodStore -= shared;
  const eaten = personal + shared;
  a.hunger = clamp(a.hunger + (demand - eaten) * 14 - (eaten > 0 || demand === 0 ? 5 : 0));
  if (a.hunger > 40) a.energy = clamp(a.energy - a.hunger / 30);
  if (demand > 0) emit(w, 'eat', `${a.name} consumes ${numberText(eaten)} food (${numberText(shared)} from the shared store); demand ${numberText(demand)}.`, [a.id]);
}
function notice(w: ExploreWorld, a: Resident): boolean {
  if (a.location !== 'library' || w.closedLocations.includes('library')) return false;
  const c = w.claims.find(c => c.correctedTurn !== null && a.claimBeliefs[c.id] !== 'rejected');
  if (!c) return false;
  const posted = w.events.find(e => e.kind === 'correction' && e.sourceIds.includes(c.sourceId));
  if (!posted) return false;
  const e = emit(w, 'verify', `${a.name} reads the library notice retracting: "${c.text}"`, [a.id], [posted.id]);
  a.claimBeliefs[c.id] = 'rejected';
  remember(w, a, e, [`claim:${c.id}`, 'rejected', 'notice'], 1);
  return true;
}
function converse(w: ExploreWorld, a: Resident, b: Resident, evidence: Map<string, ReturnType<typeof recall>>): void {
  const ra = evidence.get(a.id)!;
  const rb = evidence.get(b.id)!;
  const reports = [a, b].flatMap(speaker => {
    const memories = evidence.get(speaker.id)!.map(r => r.memory);
    return w.claims.flatMap(c => {
      const m = latestClaimEvidence(memories, c.id);
      return m ? [{ speaker, c, m }] : [];
    });
  });
  // Prefer a sourced correction over a rumour, without consulting evaluator truth.
  reports.sort((a, b) => Number(b.m.tags.includes('rejected')) - Number(a.m.tags.includes('rejected')) || b.m.turn - a.m.turn);
  const report = reports[0];
  const text = report ? `${report.speaker.name} tells ${report.speaker.id === a.id ? b.name : a.name} ${report.m.tags.includes('rejected') ? 'about a sourced retraction of' : 'an unverified report about'}: "${report.c.text}"`
    : `${a.name} and ${b.name} talk at ${a.location} about ${['tools', 'the neighbourhood', 'their work', 'books'][w.turn % 4]}.`;
  const e = emit(w, 'talk', text, [a.id, b.id], report ? [report.m.id, report.c.sourceId] : []);
  for (const [resident, other, recalled] of [[a, b, ra], [b, a, rb]] as const) {
    action(w, resident, 'talk', text, recalled);
    resident.lastSocialTurn = w.turn;
    resident.energy = clamp(resident.energy - 2);
    relation(resident, other, 0.025);
    let tags = ['talk'];
    if (report) {
      const own = latestClaimEvidence(recalled.map(r => r.memory), report.c.id);
      const rejected = report.m.tags.includes('rejected') || own?.tags.includes('rejected');
      const belief = rejected ? 'rejected' : random(w) < w.config.trust * (1 - resident.skepticism * 0.5) ? 'believed' : 'unverified';
      resident.claimBeliefs[report.c.id] = belief;
      tags = [...tags, `claim:${report.c.id}`, belief];
    }
    remember(w, resident, e, tags, report ? 1 : 0.5);
  }
  const [donor, recipient] = a.food >= b.food ? [a, b] : [b, a];
  const willingness = w.config.cooperation * donor.cooperativeness * clamp(0.75 + donor.relationships[recipient.id] * 0.25, 0, 1);
  if (recipient.food >= Math.max(1, w.config.consumption * 3) || random(w) >= willingness) return;
  const spare = donor.food - Math.max(1, w.config.consumption * 3);
  if (spare >= 0.5) {
    const amount = Math.min(1, spare);
    donor.food -= amount; recipient.food += amount;
    relation(recipient, donor, 0.12);
    const shared = emit(w, 'share', `${donor.name} shares ${numberText(amount)} food with ${recipient.name}.`, [donor.id, recipient.id], [e.id]);
    for (const resident of [donor, recipient]) remember(w, resident, shared, ['share'], 0.8);
  } else if (!w.commitments.some(c => c.status === 'pending' && c.fromId === donor.id) && w.turn <= MAX_TURN - 3) {
    requireThat(w.commitments.length < 100_000, 'commitment archive limit');
    const promise = emit(w, 'promise', `${donor.name} promises ${recipient.name} 1 food in three hours.`, [donor.id, recipient.id], [e.id]);
    w.commitments.push({ id: promise.id, fromId: donor.id, toId: recipient.id, amount: 1, dueTurn: w.turn + 3, status: 'pending' });
    for (const resident of [donor, recipient]) remember(w, resident, promise, ['promise'], 0.8);
  }
}
function routine(w: ExploreWorld, a: Resident, i: number, evidence: ReturnType<typeof recall>): void {
  const hour = (8 + w.turn) % 24;
  const night = hour < 6 || hour >= 22;
  const memories = evidence.map(r => r.memory);
  const concern = w.claims.find(c => {
    const m = latestClaimEvidence(memories, c.id);
    return m && !m.tags.includes('rejected');
  });
  const checking = concern && random(w) < w.config.skepticism * a.skepticism;
  let destination: LocationId = night ? 'homes' : hour < 17 ? JOBS[i] : hour < 20 ? 'cafe' : 'square';
  if (!night && checking) destination = 'library';
  if (destination === 'garden' && w.claims.some(c => c.location === 'garden' && latestClaimEvidence(memories, c.id)?.tags.includes('believed'))) destination = 'square';
  if (w.closedLocations.includes(destination)) destination = PLACES.find(l => !w.closedLocations.includes(l)) ?? a.location;
  const resting = a.energy < 22 || night || w.closedLocations.includes(destination);
  if (a.location !== destination && (a.energy >= 10 || w.closedLocations.includes(a.location))) {
    const e = emit(w, 'move', `${a.name} moves from ${a.location} to ${destination}${checking ? ' to check a remembered report' : ' for the daily routine'}.`, [a.id], evidence.map(r => r.memory.id));
    a.location = destination; a.energy = clamp(a.energy - 3);
    action(w, a, 'move', e.text, evidence); remember(w, a, e, ['move', destination]); return;
  }
  if (!resting && notice(w, a)) {
    action(w, a, 'work', a.memories.at(-1)!.text, evidence); return;
  }
  if (!resting && checking && a.location === 'library') {
    const e = emit(w, 'verify', `${a.name} checks the library but finds no notice resolving the report. It remains unverified.`, [a.id], [concern!.sourceId]);
    a.claimBeliefs[concern!.id] = 'unverified';
    remember(w, a, e, [`claim:${concern!.id}`, 'unverified'], 1);
    action(w, a, 'work', e.text, evidence); return;
  }
  const raw = evidence.filter(r => r.memory.kind === 'observation').slice(0, 3);
  if (!resting && w.config.reflection && w.turn % 24 === i + 8 && raw.length >= 2) {
    const e = emit(w, 'reflect', `${a.name} reviews ${raw.length} observed experiences and plans the next work and rest period.`, [a.id], raw.map(r => r.memory.id));
    // Reflections do not invent claims or promote unverified claims to facts.
    remember(w, a, e, ['reflection'], 0.85, raw.map(r => r.memory.id), 'reflection');
    a.plan = [`Work at ${JOBS[i]} when rested`, 'Keep food for promised deliveries', 'Visit neighbours in the evening'];
    a.energy = clamp(a.energy + 3); action(w, a, 'reflect', e.text, evidence); return;
  }
  if (resting || a.location === 'homes' || a.location === 'square' || (hour >= 17 && a.location === 'cafe')) {
    const e = emit(w, 'rest', `${a.name} rests at ${a.location}.`, [a.id]);
    a.energy = clamp(a.energy + (night ? 15 : 10)); action(w, a, 'rest', e.text, evidence); remember(w, a, e, ['rest']);
  } else {
    // Production is the sole endogenous source of food. Splitting the harvest
    // and all sharing/deliveries conserve it; consumption is the only sink.
    const produced = Math.min(w.config.resourceRate, MAX_FOOD - a.food, MAX_FOOD - w.foodStore);
    a.food += produced * 0.65; w.foodStore += produced * 0.35;
    a.energy = clamp(a.energy - 5);
    const e = emit(w, 'work', `${a.name} works at ${a.location}, producing ${numberText(produced)} food.`, [a.id]);
    action(w, a, 'work', e.text, evidence); remember(w, a, e, ['work']);
  }
}

export function stepExploreWorld(world: ExploreWorld, count = 1): ExploreWorld {
  num(count, 'step count', 0, 10_000, true);
  num(world.turn + count, 'turn', 0, MAX_TURN, true);
  const w = fork(world);
  for (let n = 0; n < count; n++) {
    w.turn++;
    advanceRamps(w);
    // Same-turn schedules execute in insertion order, before any resident acts.
    for (const s of w.schedule) if (!s.applied && s.turn === w.turn) { apply(w, s.intervention, [s.id]); s.applied = true; }
    settleCommitments(w);
    // Rotating access avoids permanently privileging the first resident.
    for (let j = 0; j < 6; j++) consume(w, w.agents[(j + w.turn) % 6]);
    const evidence = new Map(w.agents.map(a => [a.id, recall(w, a)]));
    const done = new Set<string>();
    const night = (8 + w.turn) % 24 < 6 || (8 + w.turn) % 24 >= 22;
    for (let j = 0; j < 6; j++) {
      const a = w.agents[(j + w.turn) % 6];
      if (done.has(a.id) || night || a.energy < 22 || w.closedLocations.includes(a.location)) continue;
      if (random(w) >= w.config.sociability * a.sociability) continue;
      const candidates = w.agents.filter(b => b.id !== a.id && !done.has(b.id) && b.location === a.location && b.energy >= 22);
      if (!candidates.length) continue;
      const b = candidates[Math.floor(random(w) * candidates.length)];
      converse(w, a, b, evidence); done.add(a.id); done.add(b.id);
    }
    // All conversations use pre-movement positions and pre-conversation recall.
    for (const [i, a] of w.agents.entries()) if (!done.has(a.id)) routine(w, a, i, evidence.get(a.id)!);
    sample(w);
  }
  return w;
}

/** Adapter only: never runs the lesson engine or imports its dinner memories. */
export function toMapWorld(w: ExploreWorld): World {
  return { version: 1, seed: w.seed, rng: w.rng, turn: w.turn * 2, lesson: 6,
    config: { ...DEFAULT_CONFIG, sociability: w.config.sociability, memoryDepth: Math.floor(w.config.memoryDepth), reflection: w.config.reflection },
    agents: structuredClone(w.agents), closedLocations: [...w.closedLocations], events: [], metrics: [] };
}

// Import validation follows below. No imported prototype, accessor, unknown
// property or non-finite number is allowed through to the rules.
function safeCopy(value: unknown): unknown {
  let nodes = 0, chars = 0;
  const active = new Set<object>();
  function copy(v: unknown, depth: number): unknown {
    requireThat(++nodes <= 5_000_000 && depth <= 16, 'save complexity limit');
    if (v === null || typeof v === 'boolean') return v;
    if (typeof v === 'number') { num(v, 'save number', -Number.MAX_SAFE_INTEGER, Number.MAX_SAFE_INTEGER); return v; }
    if (typeof v === 'string') { chars += v.length; requireThat(v.length <= 4096 && chars <= 64_000_000, 'save text limit'); return v; }
    requireThat(typeof v === 'object' && v !== null, 'save value');
    requireThat(!active.has(v), 'cyclic save'); active.add(v);
    const array = Array.isArray(v);
    requireThat(Object.getPrototypeOf(v) === (array ? Array.prototype : Object.prototype) || (!array && Object.getPrototypeOf(v) === null), 'save prototype');
    if (array) requireThat(v.length <= MAX_EVENTS, 'save array limit');
    const result: Record<string, unknown> | unknown[] = array ? [] : {};
    const keys = Reflect.ownKeys(v);
    requireThat(keys.length <= (array ? MAX_EVENTS + 1 : 100_000), 'save object limit');
    for (const key of keys) {
      requireThat(typeof key === 'string' && key.length <= 128 && !['__proto__', 'prototype', 'constructor'].includes(key), 'save property');
      const d = Object.getOwnPropertyDescriptor(v, key)!;
      requireThat('value' in d && !d.get && !d.set, 'save accessor');
      if (array && key === 'length') continue;
      requireThat(d.enumerable && (!array || /^(0|[1-9]\d*)$/.test(key)), 'save property descriptor');
      Object.defineProperty(result, key, { value: copy(d.value, depth + 1), enumerable: true, writable: true, configurable: true });
    }
    if (array) requireThat(Object.keys(result).length === v.length, 'sparse save array');
    active.delete(v);
    return result;
  }
  return copy(value, 0);
}
function shape(v: unknown, required: string[], optional: string[] = []): void {
  requireThat(v && typeof v === 'object' && !Array.isArray(v), 'record');
  const allowed = new Set([...required, ...optional]);
  requireThat(required.every(k => Object.hasOwn(v, k)) && Object.keys(v).every(k => allowed.has(k)), 'record fields');
}
function list(v: unknown, label: string, max: number): asserts v is unknown[] {
  requireThat(Array.isArray(v) && v.length <= max, label);
}
function strings(v: unknown, label: string, max: number, length = 4096): asserts v is string[] {
  list(v, label, max);
  requireThat(v.every(x => typeof x === 'string' && x.length <= length), label);
}
function unique(v: string[], label: string): void { requireThat(new Set(v).size === v.length, label); }
function text(v: unknown, label: string, length = 4096): asserts v is string { requireThat(typeof v === 'string' && v.length <= length, label); }

export function parseExploreWorld(value: unknown): ExploreWorld {
  const w = safeCopy(value) as ExploreWorld;
  shape(w, ['kind', 'version', 'seed', 'rng', 'turn', 'config', 'agents', 'foodStore', 'closedLocations', 'claims', 'commitments', 'schedule', 'ramps', 'events', 'metrics', 'nextId']);
  requireThat(w.kind === 'exploration' && w.version === 1, 'exploration save version');
  num(w.seed, 'seed', 0, 0xffffffff, true); num(w.rng, 'rng', 0, 0xffffffff, true);
  num(w.turn, 'turn', 0, MAX_TURN, true); num(w.nextId, 'nextId', 1, Number.MAX_SAFE_INTEGER - 1, true);
  num(w.foodStore, 'shared food', 0, MAX_FOOD);
  shape(w.config, [...Object.keys(DIALS), 'reflection']);
  for (const field of Object.keys(DIALS) as Dial[]) num(w.config[field], field, DIALS[field].min, DIALS[field].max);
  requireThat(typeof w.config.reflection === 'boolean', 'reflection setting');
  strings(w.closedLocations, 'closed locations', 6); unique(w.closedLocations, 'duplicate closure');
  requireThat(w.closedLocations.every(l => PLACES.includes(l)), 'closed location');
  list(w.agents, 'residents', 6); requireThat(w.agents.length === 6, 'six residents');
  list(w.events, 'events', MAX_EVENTS); list(w.metrics, 'metrics', MAX_METRICS);
  list(w.claims, 'claims', 10_000); list(w.commitments, 'commitments', 100_000);
  list(w.schedule, 'schedule', 10_000); list(w.ramps, 'ramps', Object.keys(DIALS).length);
  const references = new Map<string, { turn: number; kind: string; owner?: string }>();
  const serials = new Set<number>();
  function register(key: unknown, turn: number, kind: 'e' | 'm' | 'c', owner?: string): void {
    text(key, 'record ID', 64);
    requireThat(new RegExp(`^${kind}:[1-9]\\d*$`).test(key) && !references.has(key), 'unique record ID');
    num(Number(key.slice(2)), 'record serial', 1, w.nextId - 1, true);
    requireThat(!serials.has(Number(key.slice(2))), 'unique record serial'); serials.add(Number(key.slice(2)));
    references.set(key, { turn, kind, owner });
  }
  const eventById = new Map<string, ExploreEvent>();
  // Index outcomes once: a large imported archive must not trigger quadratic
  // history scans for every claim, commitment and scheduled intervention.
  const sourcedOutcomes = new Set<string>();
  const applications = new Set<string>();
  const dialStarts = new Set<string>();
  let priorTurn = 0;
  for (const e of w.events) {
    shape(e, ['id', 'turn', 'kind', 'text', 'agentIds', 'sourceIds']);
    num(e.turn, 'event turn', priorTurn, w.turn, true); priorTurn = e.turn;
    requireThat(EVENT_KINDS.includes(e.kind), 'event kind'); text(e.text, 'event text');
    strings(e.agentIds, 'event residents', 6, 64); unique(e.agentIds, 'duplicate event resident');
    requireThat(e.agentIds.every(a => IDS.includes(a)), 'event resident reference');
    strings(e.sourceIds, 'event sources', 32, 64); unique(e.sourceIds, 'duplicate event source');
    register(e.id, e.turn, 'e'); eventById.set(e.id, e);
    for (const key of e.sourceIds) {
      sourcedOutcomes.add(`${e.kind}/${e.turn}/${key}`);
      applications.add(`${e.turn}/${key}`);
    }
    if (e.kind === 'intervention') for (const field of Object.keys(DIALS)) {
      if (e.text.startsWith(`Set ${field} to `)) dialStarts.add(`${field}/${e.turn}`);
    }
  }
  const claimById = new Map<string, Claim>();
  for (const c of w.claims) {
    shape(c, ['id', 'text', 'sourceId', 'createdTurn', 'location', 'truth', 'correctedTurn']);
    num(c.createdTurn, 'claim turn', 0, w.turn, true); register(c.id, c.createdTurn, 'c');
    text(c.text, 'claim text'); requireThat(PLACES.includes(c.location) && typeof c.truth === 'boolean', 'claim');
    requireThat(eventById.get(c.sourceId)?.kind === 'rumour' && eventById.get(c.sourceId)?.turn === c.createdTurn, 'claim source');
    if (c.correctedTurn !== null) {
      num(c.correctedTurn, 'correction turn', c.createdTurn, w.turn, true);
      requireThat(sourcedOutcomes.has(`correction/${c.correctedTurn}/${c.sourceId}`), 'correction notice');
    }
    claimById.set(c.id, c);
  }
  const claimIds = w.claims.map(c => c.id);
  const memoryById = new Map<string, Memory>();
  for (const a of w.agents) {
    shape(a, ['id', 'name', 'role', 'color', 'bio', 'location', 'opinion', 'initialOpinion', 'energy', 'sociability', 'goal', 'activity', 'knowsDinner', 'attended', 'memories', 'relationships', 'plan', 'lastDecision', 'food', 'hunger', 'cooperativeness', 'skepticism', 'lastSocialTurn', 'claimBeliefs']);
    requireThat(IDS.includes(a.id) && PLACES.includes(a.location), 'resident identity/location');
    for (const field of ['name', 'role', 'color', 'bio', 'goal', 'activity'] as const) text(a[field], `resident ${field}`, field === 'color' ? 32 : 4096);
    for (const field of ['opinion', 'initialOpinion', 'sociability', 'cooperativeness', 'skepticism'] as const) num(a[field], field, 0, 1);
    num(a.energy, 'energy', 0, 100); num(a.hunger, 'hunger', 0, 100); num(a.food, 'food', 0, MAX_FOOD);
    num(a.lastSocialTurn, 'last social turn', 0, w.turn, true);
    requireThat(a.knowsDinner === false && a.attended === false, 'exploration has no dinner state');
    strings(a.plan, 'plan', 12);
    shape(a.relationships, IDS.filter(other => other !== a.id));
    for (const n of Object.values(a.relationships)) num(n, 'relationship', -1, 1);
    shape(a.claimBeliefs, [], claimIds);
    for (const belief of Object.values(a.claimBeliefs)) requireThat(['unverified', 'believed', 'rejected'].includes(belief), 'claim belief');
    list(a.memories, 'memories', MAX_MEMORIES);
    let previous = 0;
    for (const m of a.memories) {
      shape(m, ['id', 'turn', 'text', 'importance', 'tags', 'sourceIds', 'kind']);
      num(m.turn, 'memory turn', previous, w.turn, true); previous = m.turn;
      num(m.importance, 'memory importance', 0, 1); text(m.text, 'memory text');
      requireThat(['observation', 'reflection'].includes(m.kind), 'memory kind');
      strings(m.tags, 'memory tags', 32, 128); unique(m.tags, 'duplicate memory tag'); strings(m.sourceIds, 'memory sources', 32, 64);
      requireThat(m.sourceIds.length > 0, 'memory provenance'); unique(m.sourceIds, 'duplicate memory source');
      requireThat(m.kind === 'observation' ? m.sourceIds.length === 1 : m.sourceIds.length >= 2, 'memory source count');
      for (const tag of m.tags.filter(t => t.startsWith('claim:'))) requireThat(claimById.has(tag.slice(6)), 'memory claim reference');
      register(m.id, m.turn, 'm', a.id); memoryById.set(m.id, m);
    }
  }
  unique(w.agents.map(a => a.id), 'duplicate resident');
  function source(key: string, target: string, turn: number): void {
    const ref = references.get(key);
    requireThat(ref && ref.turn <= turn && Number(key.slice(2)) < Number(target.slice(2)), 'missing or future source reference');
  }
  for (const c of w.claims) source(c.sourceId, c.id, c.createdTurn);
  for (const e of w.events) for (const key of e.sourceIds) {
    source(key, e.id, e.turn);
    const owner = references.get(key)?.owner;
    if (owner) requireThat(e.agentIds.includes(owner), 'event private memory source');
  }
  for (const a of w.agents) {
    const latestBeliefs = new Map<string, string>();
    for (const m of a.memories) for (const key of m.sourceIds) {
      source(key, m.id, m.turn);
      if (m.kind === 'observation') {
        const observed = eventById.get(key);
        requireThat(observed && observed.agentIds.includes(a.id), 'private observation source');
        requireThat(m.text === observed.text && m.turn === observed.turn, 'observation matches source event');
      }
      else requireThat(references.get(key)?.owner === a.id && memoryById.get(key)?.kind === 'observation', 'private raw reflection source');
    }
    for (const m of a.memories) for (const tag of m.tags.filter(t => t.startsWith('claim:'))) {
      requireThat(m.kind === 'observation', 'claims require observations');
      const claim = claimById.get(tag.slice(6))!;
      const observed = eventById.get(m.sourceIds[0])!;
      const beliefs = m.tags.filter(t => ['unverified', 'believed', 'rejected'].includes(t));
      requireThat(beliefs.length === 1, 'claim observation belief');
      const noticeSeen = observed.sourceIds.some(key => {
        const sourceEvent = eventById.get(key);
        return sourceEvent?.kind === 'correction' && sourceEvent.sourceIds.includes(claim.sourceId);
      });
      const report = observed.sourceIds.map(key => memoryById.get(key)).find(raw => raw?.tags.includes(tag));
      if (observed.kind === 'rumour') {
        requireThat(observed.id === claim.sourceId && beliefs[0] !== 'rejected', 'rumour observation evidence');
      } else if (observed.kind === 'correction') {
        requireThat(observed.sourceIds.includes(claim.sourceId) && observed.turn === claim.correctedTurn && beliefs[0] === 'rejected', 'correction observation evidence');
      } else if (observed.kind === 'verify') {
        requireThat(noticeSeen ? beliefs[0] === 'rejected' : observed.sourceIds.includes(claim.sourceId) && beliefs[0] === 'unverified', 'verification observation evidence');
      } else {
        requireThat(observed.kind === 'talk' && report && observed.sourceIds.includes(claim.sourceId), 'reported claim evidence');
        requireThat((beliefs[0] === 'rejected') === report.tags.includes('rejected'), 'reported correction evidence');
      }
      latestBeliefs.set(tag.slice(6), beliefs[0]);
    }
    requireThat(latestBeliefs.size === Object.keys(a.claimBeliefs).length, 'belief evidence count');
    for (const [key, belief] of Object.entries(a.claimBeliefs)) requireThat(latestBeliefs.get(key) === belief, 'belief evidence');
    if (a.lastDecision !== null) {
      const d = a.lastDecision;
      shape(d, ['turn', 'action', 'text', 'memoryIds', 'scores']);
      num(d.turn, 'decision turn', 0, w.turn, true); text(d.text, 'decision text');
      requireThat(LEGACY_KINDS.includes(d.action), 'decision action');
      strings(d.memoryIds, 'decision memories', 24, 64); unique(d.memoryIds, 'duplicate decision memory');
      list(d.scores, 'decision scores', 24); requireThat(d.scores.length === d.memoryIds.length, 'decision scores length');
      for (const [i, key] of d.memoryIds.entries()) {
        requireThat(references.get(key)?.owner === a.id && references.get(key)!.turn <= d.turn, 'decision private memory');
        shape(d.scores[i], ['id', 'score']); requireThat(d.scores[i].id === key, 'decision score reference'); num(d.scores[i].score, 'recall score', 0, 3);
      }
    }
  }
  const commitmentIds: string[] = [];
  for (const c of w.commitments) {
    shape(c, ['id', 'fromId', 'toId', 'amount', 'dueTurn', 'status']);
    const e = eventById.get(c.id);
    requireThat(e?.kind === 'promise' && IDS.includes(c.fromId) && IDS.includes(c.toId) && c.fromId !== c.toId && e.agentIds.includes(c.fromId) && e.agentIds.includes(c.toId), 'commitment references');
    num(c.amount, 'commitment amount', 0.000001, 1_000_000); num(c.dueTurn, 'commitment due turn', e.turn + 1, MAX_TURN, true);
    requireThat(['pending', 'fulfilled', 'broken'].includes(c.status) && (c.status === 'pending' ? c.dueTurn > w.turn : c.dueTurn <= w.turn), 'commitment status');
    if (c.status !== 'pending') requireThat(sourcedOutcomes.has(`${c.status === 'fulfilled' ? 'fulfil' : 'break'}/${c.dueTurn}/${c.id}`), 'commitment outcome evidence');
    commitmentIds.push(c.id);
  }
  unique(commitmentIds, 'duplicate commitment');
  for (const s of w.schedule) {
    shape(s, ['id', 'turn', 'intervention', 'applied']);
    const e = eventById.get(s.id);
    requireThat(e?.kind === 'intervention', 'schedule source');
    num(s.turn, 'scheduled turn', e.turn + 1, MAX_TURN, true);
    requireThat(typeof s.applied === 'boolean' && s.applied === (s.turn <= w.turn), 'schedule applied state');
    checkedIntervention(s.intervention, w);
    if (s.intervention.kind === 'dial') num(s.turn + (s.intervention.duration ?? 0), 'scheduled ramp end', 0, MAX_TURN, true);
    if (s.applied) requireThat(applications.has(`${s.turn}/${s.id}`), 'scheduled application evidence');
  }
  unique(w.schedule.map(s => s.id), 'duplicate schedule');
  for (const r of w.ramps) {
    shape(r, ['field', 'from', 'to', 'startTurn', 'endTurn']);
    requireThat(Object.hasOwn(DIALS, r.field), 'ramp field');
    num(r.from, 'ramp from', DIALS[r.field].min, DIALS[r.field].max); num(r.to, 'ramp to', DIALS[r.field].min, DIALS[r.field].max);
    if (r.field === 'memoryDepth') num(r.to, 'memory depth endpoint', 0, 24, true);
    num(r.startTurn, 'ramp start', 0, w.turn, true); num(r.endTurn, 'ramp end', w.turn + 1, Math.min(MAX_TURN, r.startTurn + 10_000), true);
    requireThat(dialStarts.has(`${r.field}/${r.startTurn}`), 'ramp intervention evidence');
    const expected = r.from + (r.to - r.from) * ((w.turn - r.startTurn) / (r.endTurn - r.startTurn));
    requireThat(Math.abs(w.config[r.field] - expected) < 1e-9, 'ramp current value');
  }
  unique(w.ramps.map(r => r.field), 'duplicate ramp');
  requireThat(Number.isInteger(w.config.memoryDepth) || w.ramps.some(r => r.field === 'memoryDepth'), 'fractional memory depth requires an active ramp');
  requireThat(w.metrics.length > 0, 'metric history'); priorTurn = 0;
  for (const m of w.metrics) {
    shape(m, ['turn', 'food', 'meanEnergy', 'meanHunger', 'isolated', 'believers', 'shares', 'fulfilled', 'broken']);
    num(m.turn, 'metric turn', priorTurn, w.turn, true); priorTurn = m.turn;
    num(m.food, 'metric food', 0, MAX_FOOD * 7); num(m.meanEnergy, 'metric energy', 0, 100); num(m.meanHunger, 'metric hunger', 0, 100);
    for (const f of ['isolated', 'believers'] as const) num(m[f], f, 0, 6, true);
    for (const f of ['shares', 'fulfilled', 'broken'] as const) num(m[f], f, 0, MAX_EVENTS, true);
  }
  const current = summarizeExplore(w);
  requireThat(Object.entries(current).every(([key, val]) => Math.abs(w.metrics.at(-1)![key as keyof ExploreMetric] - val) < 1e-9), 'current metric snapshot');
  return w;
}

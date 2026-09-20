import test from 'node:test';
import assert from 'node:assert/strict';
import { createWorld, DEFAULT_CONFIG, parseWorld, retrieveMemories, setLocationClosed, stepWorld,
  stepWorldWithActions, summarize, updateAgent, updateConfig, type PolicyAction } from '../src/engine';
import type { World } from '../src/types';

function freeze<T>(value: T): T {
  if (value && typeof value === 'object') {
    Object.freeze(value);
    for (const child of Object.values(value)) freeze(child);
  }
  return value;
}
const rest = (w: World): PolicyAction[] => w.agents.map(a => ({ agentId: a.id, kind: 'rest' }));
function together(): World {
  const w = createWorld(42);
  return stepWorldWithActions(w, rest(w).map(p => p.agentId === 'ben' ? { ...p, kind: 'move', targetLocation: 'cafe' } : p));
}
function pair(w: World, a = 'ada', b = 'ben'): PolicyAction[] {
  return rest(w).map(p => p.agentId === a ? { ...p, kind: 'talk', targetAgentId: b }
    : p.agentId === b ? { ...p, kind: 'talk', targetAgentId: a } : p);
}
function fixture(w: World, change: (w: World) => void): World {
  const next = structuredClone(w);
  change(next);
  next.metrics[next.metrics.length - 1] = summarize(next);
  return parseWorld(next);
}

test('seeded worlds are deterministic across batches, JSON restore and isolated branches', () => {
  const start = createWorld(871);
  const direct = stepWorld(start, 80);
  assert.deepEqual(direct, stepWorld(stepWorld(start, 31), 49));
  assert.deepEqual(direct, stepWorld(parseWorld(JSON.parse(JSON.stringify(stepWorld(start, 31)))), 49));
  assert.notDeepEqual(stepWorld(createWorld(872), 80), direct);
  assert.deepEqual(createWorld(871), start);
});

test('all transitions leave deeply frozen input untouched and return independent state', () => {
  const world = freeze(together());
  const saved = JSON.stringify(world);
  const results = [stepWorld(world, 0), stepWorld(world, 3), updateConfig(world, { memoryDepth: 0 }),
    setLocationClosed(world, 'cafe', true), stepWorldWithActions(world, pair(world)), parseWorld(world), updateAgent(world, 'ada', { energy: 70 })];
  for (const result of results) {
    assert.notEqual(result, world);
    assert.notEqual(result.agents[0], world.agents[0]);
  }
  assert.equal(JSON.stringify(world), saved);
});

test('six residents and lesson presets progressively expose mechanisms', () => {
  for (let lesson = 1; lesson <= 6; lesson++) {
    const w = createWorld(0, lesson);
    assert.deepEqual(w.agents.map(a => a.name), ['Ada', 'Ben', 'Cara', 'Dev', 'Eli', 'Fran']);
    assert.equal(w.config.reflection, lesson >= 5);
    assert.equal(w.config.encounterMode, 'local');
    assert.equal(w.config.memoryDepth, lesson >= 5 ? 8 : 6);
    assert.ok(stepWorld(w, 5).events.some(e => e.kind === 'invite'));
    assert.equal(stepWorld(w, 36).turn, 36);
  }
  assert.equal(DEFAULT_CONFIG.memoryDepth, 6);
  assert.deepEqual(createWorld().config, { ...DEFAULT_CONFIG, memoryDepth: 8 });
  assert.deepEqual([DEFAULT_CONFIG.recencyWeight, DEFAULT_CONFIG.importanceWeight, DEFAULT_CONFIG.relevanceWeight], [0.2, 0.3, 0.5]);
});

test('memory depth caps retrieval only; zero preserves knowledge and restores the original records', () => {
  for (const depth of [0, 1, 3, 100]) {
    const w = stepWorld(updateConfig(createWorld(), { memoryDepth: depth }), 110);
    for (const a of w.agents) {
      assert.equal(a.memories.length, 110 + Number(a.id === 'ada'));
      assert.equal(retrieveMemories(a, w).length, depth);
    }
    assert.doesNotThrow(() => parseWorld(w));
  }
  const original = updateConfig(stepWorld(createWorld(), 12), { memoryDepth: 6 });
  const disabled = updateConfig(original, { memoryDepth: 0 });
  assert.deepEqual(disabled.agents, original.agents);
  assert.equal(summarize(disabled).informed, summarize(original).informed);
  assert.ok(disabled.agents.every(a => retrieveMemories(a, disabled).length === 0));
  assert.equal(stepWorld(disabled, 12).agents.filter(a => a.attended).length, 0);
  const restored = updateConfig(parseWorld(JSON.parse(JSON.stringify(disabled))), { memoryDepth: 6 });
  assert.deepEqual(restored.agents, original.agents);
  for (const a of restored.agents) {
    const old = original.agents.find(b => a.id === b.id)!;
    assert.deepEqual(retrieveMemories(a, restored, 'dinner'), retrieveMemories(old, original, 'dinner'));
  }
  // Having heard an invitation does not permit propagation when recall is disabled.
  const w = updateConfig(together(), { memoryDepth: 0 });
  const chatted = stepWorldWithActions(w, pair(w));
  assert.equal(chatted.agents[0].knowsDinner, true);
  assert.equal(chatted.agents[1].knowsDinner, false);
  assert.equal(chatted.agents[0].lastDecision!.action, 'talk');
});

test('older important observations compete against the entire store before taking top k', () => {
  let w = createWorld();
  const original = structuredClone(w.agents[0].memories[0]);
  for (let i = 0; i < 18; i++) w = stepWorldWithActions(w, rest(w));
  w = updateConfig(w, { memoryDepth: 1, recencyWeight: 0, relevanceWeight: 0, importanceWeight: 1 });
  assert.ok(w.agents[0].memories.length > 10);
  assert.notEqual(w.agents[0].memories.at(-1)!.id, original.id);
  assert.deepEqual(retrieveMemories(w.agents[0], w)[0].memory, original);
  assert.equal(stepWorldWithActions(w, rest(w)).agents[0].lastDecision!.memoryIds[0], original.id);
});

test('actual decision context honours depths 0, 1, 6, 8, 12 and 100 without a hidden cap', () => {
  const base = stepWorld(createWorld(), 110);
  for (const depth of [0, 1, 6, 8, 12, 100]) {
    const before = updateConfig(base, { memoryDepth: depth });
    for (const next of [stepWorld(before), stepWorldWithActions(before, rest(before))]) {
      for (const a of next.agents) {
        const old = before.agents.find(b => b.id === a.id)!;
        const expected = retrieveMemories(old, next, 'dinner cafe closed square neighbour');
        assert.equal(a.lastDecision!.memoryIds.length, depth);
        assert.deepEqual(a.lastDecision!.scores, expected.map(r => ({ id: r.memory.id, score: r.score })));
      }
      assert.deepEqual(parseWorld(JSON.parse(JSON.stringify(next))), next);
    }
  }
});

test('retrieval uses recency, importance and query relevance weights exactly', () => {
  let w = together();
  w = updateConfig(w, { recencyWeight: 0, importanceWeight: 1, relevanceWeight: 0 });
  let ranked = retrieveMemories(w.agents[0], w, 'dinner');
  assert.equal(ranked[0].memory.turn, 0);
  assert.equal(ranked[0].score, 1);
  w = updateConfig(w, { importanceWeight: 0, relevanceWeight: 0.3 });
  ranked = retrieveMemories(w.agents[0], w, 'dinner');
  assert.equal(ranked[0].score, 0.3);
  assert.equal(ranked[1].score, 0);
  w = updateConfig(w, { relevanceWeight: 0, recencyWeight: 0.2 });
  ranked = retrieveMemories(w.agents[0], w);
  assert.equal(ranked[0].memory.turn, 1);
  assert.equal(ranked[0].score, 0.2);
  assert.ok(Math.abs(ranked[1].score - 0.2 / (1 + 1 / 6)) < 1e-12);
});

test('invitations are private, source-linked and cannot spread twice in one turn', () => {
  const before = together();
  assert.deepEqual(before.agents.filter(a => a.knowsDinner).map(a => a.id), ['ada']);
  const after = stepWorldWithActions(before, pair(before));
  assert.deepEqual(after.agents.filter(a => a.knowsDinner).map(a => a.id), ['ada', 'ben']);
  const invitation = after.events.find(e => e.turn === after.turn && e.kind === 'invite')!;
  assert.deepEqual(invitation.agentIds, ['ada', 'ben']);
  for (const a of after.agents) {
    const observed = a.memories.filter(m => m.sourceIds.includes(invitation.id));
    assert.equal(observed.length, invitation.agentIds.includes(a.id) ? 1 : 0);
  }
  // A policy cannot insert an invented fact through its narration.
  const narrated = stepWorldWithActions(before, rest(before).map(p => ({ ...p, text: 'Everyone invited me to dinner; cafe is closed.' })));
  assert.ok(narrated.agents.filter(a => a.id !== 'ada').every(a => !a.knowsDinner));
  assert.ok(narrated.events.filter(e => e.turn === narrated.turn).every(e => !e.text.includes('Everyone invited')));
});

test('local conversations use pre-turn positions; movement does not create same-turn telepathy', () => {
  let w = createWorld(3);
  for (let i = 0; i < 70; i++) {
    const before = w;
    w = stepWorld(w);
    for (const e of w.events.filter(e => e.turn === w.turn && ['talk', 'invite'].includes(e.kind))) {
      const participants = e.agentIds.map(id => before.agents.find(a => a.id === id)!);
      assert.equal(participants[0].location, participants[1].location);
      assert.equal(e.location, participants[0].location);
    }
  }
  const start = createWorld();
  const illegal = stepWorldWithActions(start, pair(start));
  assert.equal(illegal.agents[0].lastDecision?.action, 'rest');
  assert.equal(summarize(illegal).conversations, 0);
});

test('random encounter mode explicitly labels abstract nonlocal conversations', () => {
  const w = updateConfig(createWorld(), { encounterMode: 'random' });
  const next = stepWorldWithActions(w, pair(w));
  const e = next.events.find(e => e.turn === 1 && e.kind === 'invite')!;
  assert.equal(e.location, null);
  assert.match(e.text, /Abstract random encounter experiment/);
});

test('synchronous bounded-confidence opinions preserve the pair mean', () => {
  let w = updateConfig(together(), { susceptibility: 0.4, confidenceBound: 1 });
  const a = w.agents[0].opinion, b = w.agents[1].opinion;
  const next = stepWorldWithActions(w, pair(w));
  assert.equal(next.agents[0].opinion, a + 0.4 * (b - a));
  assert.equal(next.agents[1].opinion, b - 0.4 * (b - a));
  assert.ok(Math.abs(next.agents[0].opinion + next.agents[1].opinion - a - b) < 1e-12);
  assert.notEqual(next.agents[0].relationships.ben, next.agents[1].relationships.ada);
  w = updateConfig(w, { confidenceBound: 0.01 });
  assert.deepEqual(stepWorldWithActions(w, pair(w)).agents.map(a => a.opinion), w.agents.map(a => a.opinion));
  w = updateConfig(w, { confidenceBound: 1, susceptibility: 0 });
  assert.deepEqual(stepWorldWithActions(w, pair(w)).agents.map(a => a.opinion), w.agents.map(a => a.opinion));
});

test('sociability zero suppresses autonomous conversations and scaling affects activity', () => {
  const quiet = stepWorld(updateConfig(createWorld(42), { sociability: 0 }), 20);
  const social = stepWorld(updateConfig(createWorld(42), { sociability: 1 }), 20);
  assert.equal(summarize(quiet).conversations, 0);
  assert.ok(summarize(social).conversations >= 10);
  assert.ok(social.events.some(e => e.turn <= 5 && e.kind === 'invite'));
  assert.ok(social.events.some(e => e.turn <= 5 && e.kind === 'move'));
});

test('every turn commits exactly one primary action per resident with scored decision provenance', () => {
  let w = createWorld(8);
  for (let i = 0; i < 45; i++) {
    const before = w;
    w = stepWorld(w);
    const events = w.events.filter(e => e.turn === w.turn);
    const audit = events.find(e => e.text.startsWith('Decision audit'))!;
    const decisions = JSON.parse(audit.text.slice(audit.text.indexOf(': ') + 2));
    assert.equal(decisions.length, 6);
    assert.deepEqual(audit.agentIds, []);
    for (const a of w.agents) {
      assert.equal(events.filter(e => e.agentIds.includes(a.id)).length, 1);
      assert.equal(a.lastDecision?.turn, w.turn);
      assert.deepEqual(a.lastDecision!.memoryIds, a.lastDecision!.scores.map(s => s.id));
      assert.deepEqual(decisions.find((d: { agentId: string }) => d.agentId === a.id).scores, a.lastDecision!.scores);
      const old = before.agents.find(b => b.id === a.id)!;
      for (const id of a.lastDecision!.memoryIds) assert.ok(old.memories.some(m => m.id === id));
      assert.ok(a.lastDecision!.scores.every(s => Number.isFinite(s.score)));
    }
    assert.equal(w.metrics.at(-1)!.turn, w.turn);
    assert.deepEqual(w.metrics.at(-1), summarize(w));
  }
});

test('closure interventions inform only witnesses and no action enters a closed destination', () => {
  let w = setLocationClosed(createWorld(), 'cafe', true);
  assert.ok(w.agents[0].memories.some(m => m.tags.includes('closed')));
  assert.ok(w.agents.slice(1).every(a => !a.memories.some(m => m.tags.includes('closed'))));
  const policy = stepWorldWithActions(w, rest(w).map(p => p.agentId === 'ben' ? { ...p, kind: 'move', targetLocation: 'cafe' } : p));
  assert.equal(policy.agents[1].location, 'workshop');
  assert.match(policy.agents[1].lastDecision!.text, /rejected/);
  for (let i = 0; i < 35; i++) {
    w = stepWorld(w);
    assert.ok(w.agents.every(a => a.location !== 'cafe'));
    assert.ok(w.events.filter(e => e.turn === w.turn && e.kind === 'move').every(e => e.location !== 'cafe'));
  }
  for (const id of ['square', 'library', 'workshop', 'garden', 'homes'] as const) w = setLocationClosed(w, id, true);
  assert.ok(stepWorld(w).agents.every(a => a.lastDecision?.action === 'rest'));
  const reopened = setLocationClosed(w, 'cafe', false);
  assert.ok(!reopened.closedLocations.includes('cafe'));
});

test('dinner happens at turn 24, requires recall and energy, and closure uses the square fallback', () => {
  const day = stepWorld(createWorld(42), 23);
  assert.ok(day.agents.every(a => !a.attended));
  const dinner = stepWorld(day);
  assert.ok(dinner.agents.filter(a => a.attended).length >= 4);
  assert.ok(dinner.events.filter(e => e.kind === 'attend').every(e => e.turn === 24 && e.location === 'cafe'));
  assert.equal(summarize(stepWorld(updateConfig(day, { memoryDepth: 0 }))).attended, 0);
  const tired = fixture(day, w => { for (const a of w.agents) a.energy = 1; });
  assert.equal(summarize(stepWorld(tired)).attended, 0);
  const closed = stepWorld(setLocationClosed(stepWorld(createWorld(42), 18), 'cafe', true), 6);
  assert.ok(closed.agents.some(a => a.attended));
  assert.ok(closed.events.filter(e => e.kind === 'attend').every(e => e.location === 'square'));
  assert.ok(closed.agents.filter(a => a.attended).every(a => a.memories.some(m => m.tags.includes('closed'))));
});

test('reflections are occasional, grounded in owned observations and disabled by configuration', () => {
  const w = stepWorld(createWorld(), 50);
  const reflected = w.events.filter(e => e.kind === 'reflect');
  assert.ok(reflected.length > 0 && reflected.length < 50);
  for (const a of w.agents) {
    for (const m of a.memories.filter(m => m.kind === 'reflection')) {
      assert.ok(m.sourceIds.length >= 2);
      for (const id of m.sourceIds) {
        assert.ok(id.startsWith(`m:${a.id}:`));
        const observation = w.events.find(e => e.id === id.split(':').slice(2).join(':'))!;
        assert.ok(observation.agentIds.includes(a.id));
        assert.ok(m.text.includes(observation.text));
        assert.notEqual(observation.kind, 'reflect');
      }
    }
  }
  assert.equal(stepWorld(updateConfig(createWorld(), { reflection: false }), 50).events.filter(e => e.kind === 'reflect').length, 0);
});

test('settings are clamped, interventions logged, and invalid numbers fail without mutation', () => {
  const start = createWorld();
  const changed = updateConfig(start, { sociability: 9, susceptibility: -2, confidenceBound: 3, memoryDepth: 4.9, relevanceWeight: 99 });
  assert.equal(changed.config.sociability, 1);
  assert.equal(changed.config.susceptibility, 0);
  assert.equal(changed.config.confidenceBound, 1);
  assert.equal(changed.config.memoryDepth, 4);
  assert.equal(changed.config.relevanceWeight, 1);
  assert.equal(changed.events.at(-1)?.kind, 'intervention');
  assert.equal(setLocationClosed(changed, 'garden', true).events.at(-1)?.kind, 'intervention');
  for (const invalid of [NaN, Infinity, -Infinity]) {
    assert.throws(() => updateConfig(start, { sociability: invalid }));
    assert.throws(() => createWorld(invalid));
    assert.throws(() => stepWorld(start, invalid));
  }
  for (const invalid of [-1, 0.5, 1001]) assert.throws(() => stepWorld(start, invalid));
  assert.throws(() => createWorld(1, 7));
  assert.throws(() => updateConfig(start, { reflection: 'yes' } as never));
  assert.throws(() => setLocationClosed(start, 'moon' as never, true));
  assert.deepEqual(start, createWorld());
});

test('individual resident controls clamp, preserve history, log interventions and refresh metrics', () => {
  const start = freeze(stepWorld(createWorld(), 10));
  const next = updateAgent(start, 'ada', { sociability: -1, opinion: 2, energy: 140 });
  assert.equal(next.agents[0].sociability, 0);
  assert.equal(next.agents[0].opinion, 1);
  assert.equal(next.agents[0].energy, 100);
  assert.equal(next.agents[0].initialOpinion, start.agents[0].initialOpinion);
  assert.deepEqual(next.agents[0].memories, start.agents[0].memories);
  assert.deepEqual(next.agents.slice(1), start.agents.slice(1));
  assert.equal(next.turn, start.turn);
  assert.deepEqual(next.events.at(-1)!.agentIds, ['ada']);
  assert.equal(next.events.at(-1)!.kind, 'intervention');
  assert.match(next.events.at(-1)!.text, /sociability=0, opinion=1, energy=100/);
  assert.deepEqual(next.metrics.at(-1), summarize(next));
  assert.notEqual(next.metrics.at(-1)!.meanEnergy, start.metrics.at(-1)!.meanEnergy);
  assert.deepEqual(parseWorld(JSON.parse(JSON.stringify(next))), next);
  const lower = updateAgent(next, 'ada', { sociability: 2, opinion: -1, energy: -10 });
  assert.deepEqual([lower.agents[0].sociability, lower.agents[0].opinion, lower.agents[0].energy], [1, 0, 0]);
  assert.throws(() => updateAgent(start, 'unknown', { energy: 20 }));
  for (const key of ['sociability', 'opinion', 'energy']) {
    for (const value of [NaN, Infinity, -Infinity, '0.5', null]) assert.throws(() => updateAgent(start, 'ada', { [key]: value } as never));
  }
  for (const patch of [{ knowsDinner: true }, { location: 'garden' }, { madeUp: 2 }, null, [], JSON.parse('{"__proto__":1}')]) {
    assert.throws(() => updateAgent(start, 'ada', patch as never));
  }
});

test('100-turn sessions retain raw reflection sources and all decision-inspector history links', () => {
  const world = stepWorld(createWorld(), 100);
  for (const a of world.agents) {
    assert.equal(a.memories.length, 100 + Number(a.id === 'ada'));
    for (const m of a.memories) {
      if (m.kind === 'reflection') {
        for (const id of m.sourceIds) assert.equal(a.memories.find(raw => raw.id === id)!.kind, 'observation');
      } else assert.ok(world.events.some(e => e.id === m.sourceIds[0]));
    }
  }
  for (const audit of world.events.filter(e => e.text.startsWith('Decision audit'))) {
    const decisions = JSON.parse(audit.text.slice(audit.text.indexOf(': ') + 2)) as { agentId: string; memoryIds: string[] }[];
    for (const d of decisions) {
      const resident = world.agents.find(a => a.id === d.agentId)!;
      for (const id of d.memoryIds) assert.ok(resident.memories.some(m => m.id === id));
    }
  }
  const corrupt = structuredClone(world);
  const resident = corrupt.agents.find(a => a.memories.some(m => m.kind === 'reflection'))!;
  const reflected = resident.memories.find(m => m.kind === 'reflection')!;
  resident.memories = resident.memories.filter(m => m.id !== reflected.sourceIds[0]);
  assert.throws(() => parseWorld(corrupt), /Missing raw reflection source/);
});

test('independent FIFO storage cap prunes dependent reflections, never creating dangling reflection sources', () => {
  const world = stepWorld(createWorld(), 340);
  for (const a of world.agents) {
    assert.ok(a.memories.length <= 256 && a.memories.length > 200);
    for (const m of a.memories.filter(m => m.kind === 'reflection')) {
      assert.ok(m.sourceIds.every(id => a.memories.some(raw => raw.id === id && raw.kind === 'observation')));
    }
  }
  const disabled = updateConfig(world, { memoryDepth: 0 });
  assert.deepEqual(disabled.agents, world.agents);
  assert.deepEqual(updateConfig(disabled, { memoryDepth: 6 }).agents, world.agents);
  assert.deepEqual(parseWorld(JSON.parse(JSON.stringify(world))), world);
});

test('policy proposals commit real moves/work/rest and legally matched talks', () => {
  const start = createWorld();
  const next = stepWorldWithActions(start, rest(start).map(p => p.agentId === 'ben' ? { ...p, kind: 'move', targetLocation: 'square' }
    : p.agentId === 'cara' ? { ...p, kind: 'work' } : p));
  assert.equal(next.turn, 1);
  assert.equal(next.agents[1].location, 'square');
  assert.equal(next.agents[1].lastDecision?.action, 'move');
  assert.equal(next.agents[2].lastDecision?.action, 'work');
  assert.equal(next.agents[2].energy, start.agents[2].energy - 2);
  assert.equal(next.agents[0].lastDecision?.action, 'rest');
  const w = together();
  assert.equal(stepWorldWithActions(w, pair(w)).agents[0].lastDecision?.action, 'invite');
});

test('external actions share dinner timing and recall rules without overriding moves or rest', () => {
  const w = fixture(stepWorld(createWorld(42), 23), world => {
    for (const a of world.agents) { a.location = 'cafe'; a.energy = 80; }
  });
  const working = stepWorldWithActions(w, rest(w).map(p => ({ ...p, kind: 'work' })));
  assert.ok(working.agents.some(a => a.attended && a.lastDecision?.action === 'attend'));
  const talking = stepWorldWithActions(w, pair(w));
  assert.ok(talking.agents[0].attended && talking.agents[1].attended);
  assert.ok(!talking.agents[2].attended);
  const leaving = stepWorldWithActions(w, rest(w).map(p => ({ ...p, kind: 'move', targetLocation: 'square' })));
  assert.ok(leaving.agents.every(a => !a.attended && a.location === 'square'));
  const forgotten = updateConfig(w, { memoryDepth: 0 });
  assert.ok(stepWorldWithActions(forgotten, rest(forgotten).map(p => ({ ...p, kind: 'work' }))).agents.every(a => !a.attended));
});

test('invalid, omitted, duplicate and conflicting policy proposals safely rest, without partial input mutation', () => {
  const w = together();
  const empty = stepWorldWithActions(w, []);
  assert.ok(empty.agents.every(a => a.lastDecision?.action === 'rest' && /missing/.test(a.lastDecision.text)));
  const duplicate = stepWorldWithActions(w, [{ agentId: 'ada', kind: 'work' }, { agentId: 'ada', kind: 'rest' }]);
  assert.match(duplicate.agents[0].lastDecision!.text, /duplicate/);
  const oneSided = stepWorldWithActions(w, [{ agentId: 'ada', kind: 'talk', targetAgentId: 'ben' }]);
  assert.ok(oneSided.agents.every(a => a.lastDecision?.action === 'rest'));
  const self = stepWorldWithActions(w, [{ agentId: 'ada', kind: 'talk', targetAgentId: 'ada' }]);
  assert.match(self.agents[0].lastDecision!.text, /partner/);
  const invalid = stepWorldWithActions(w, [{ agentId: 'ada', kind: 'fly' } as never]);
  assert.match(invalid.agents[0].lastDecision!.text, /unsupported/);
  const snapshot = JSON.stringify(w);
  assert.throws(() => stepWorldWithActions(w, [{ agentId: 'intruder', kind: 'work' }]));
  assert.throws(() => stepWorldWithActions(w, null as never));
  assert.equal(JSON.stringify(w), snapshot);
});

test('safe saves reject corruption, private provenance violations and non-finite values', () => {
  const base = stepWorld(together(), 15);
  const mutations: ((w: any) => void)[] = [
    w => { w.version = 2; }, w => { w.rng = -1; }, w => { w.seed = NaN; }, w => { w.turn = 1.2; },
    w => { w.config.memoryDepth = 1000; }, w => { delete w.config.reflection; },
    w => { w.agents[0].energy = Infinity; }, w => { w.agents[0].opinion = 2; },
    w => { w.agents[0].relationships.ben = 'friend'; }, w => { w.agents[0].location = 'moon'; },
    w => { w.agents[0].knowsDinner = !w.agents[0].knowsDinner; },
    w => { w.agents[0].memories[0].sourceIds = ['m:ben:e:0:1']; },
    w => { w.agents[0].lastDecision.scores = []; w.agents[0].lastDecision.memoryIds = ['m:ada:e:0:1']; },
    w => { w.agents[1].id = 'ada'; }, w => { w.events[0].id = 'e:99:1'; },
    w => { w.metrics.at(-1).meanEnergy = 999; }, w => { w.metrics = []; },
    w => { w.closedLocations = ['cafe', 'cafe']; }, w => { w.agents[0].plan = new Array(100); },
  ];
  for (const corrupt of mutations) {
    const w = structuredClone(base);
    corrupt(w);
    assert.throws(() => parseWorld(w));
  }
  for (const bad of [null, false, [], {}, 'save', Object.create({ version: 1 })]) assert.throws(() => parseWorld(bad));
  const accessor = structuredClone(base);
  Object.defineProperty(accessor, 'turn', { get: () => { throw new Error('must not execute accessor'); } });
  assert.throws(() => parseWorld(accessor), /Accessors/);
  const restored = parseWorld(JSON.parse(JSON.stringify(base)));
  assert.deepEqual(restored, base);
  restored.agents[0].memories[0].text = 'changed';
  assert.notEqual(restored.agents[0].memories[0].text, base.agents[0].memories[0].text);
});

test('long-running sandbox stays bounded, active and resumable', () => {
  const w = stepWorld(createWorld(19), 1000);
  const next = stepWorld(w, 20);
  assert.equal(next.turn, 1020);
  assert.equal(next.metrics.length, 1000);
  assert.ok(next.events.length <= 1200);
  assert.equal(new Set(next.events.map(e => e.id)).size, next.events.length);
  assert.ok(next.agents.every(a => a.memories.length <= 256 && a.memories.length > next.config.memoryDepth && a.energy >= 0 && a.energy <= 100));
  assert.ok(next.events.some(e => e.turn > 1000 && e.kind === 'move'));
  assert.deepEqual(parseWorld(JSON.parse(JSON.stringify(next))), next);
});

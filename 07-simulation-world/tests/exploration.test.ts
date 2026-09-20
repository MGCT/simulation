import assert from 'node:assert/strict';
import test from 'node:test';
import { cancelScheduledIntervention, createExploreWorld, getResidentEvidence, intervene, parseExploreWorld, scheduleIntervention, stepExploreWorld, summarizeExplore, toMapWorld } from '../src/exploration/engine';
import type { Dial, ExploreWorld } from '../src/exploration/types';

function freeze<T>(value: T): T {
  if (value && typeof value === 'object') { Object.freeze(value); for (const v of Object.values(value)) freeze(v); }
  return value;
}
function dial(w: ExploreWorld, field: Dial, value: number, duration?: number): ExploreWorld {
  return intervene(w, duration === undefined ? { kind: 'dial', field, value } : { kind: 'dial', field, value, duration });
}
function together(seed = 42): ExploreWorld {
  const w = dial(createExploreWorld(seed), 'sociability', 1);
  for (const a of w.agents) { a.location = 'library'; a.sociability = 1; a.skepticism = 0; a.cooperativeness = 1; }
  return w;
}
function noisy(seed = 42): ExploreWorld {
  return intervene(dial(together(seed), 'trust', 1), { kind: 'rumour', recipientId: 'ada' });
}

test('seeded hourly worlds are reproducible, chunk independent and continue beyond the first day', () => {
  const a = stepExploreWorld(createExploreWorld(42), 120);
  assert.deepEqual(a, stepExploreWorld(createExploreWorld(42), 120));
  assert.deepEqual(a, stepExploreWorld(stepExploreWorld(createExploreWorld(42), 40), 80));
  assert.notDeepEqual(a, stepExploreWorld(createExploreWorld(73), 120));
  assert.equal(a.agents.length, 6);
  for (const day of [0, 1, 2, 3, 4]) {
    const events = a.events.filter(e => e.turn > day * 24 && e.turn <= (day + 1) * 24);
    for (const kind of ['work', 'rest', 'move', 'talk', 'eat']) assert.ok(events.some(e => e.kind === kind), `day ${day}: ${kind}`);
  }
  assert.ok(a.agents.every(a => !a.knowsDinner && !a.attended));
  assert.ok(a.events.every(e => !/dinner/i.test(e.text)));
  assert.equal(toMapWorld(a).turn, 240);
});

test('all transition APIs accept frozen worlds without editing state or historical records', () => {
  const original = freeze(scheduleIntervention(createExploreWorld(), 5, { kind: 'resource', amount: 10 }));
  const serialized = JSON.stringify(original);
  const successors = [stepExploreWorld(original, 10), intervene(original, { kind: 'rumour', recipientId: 'dev' }),
    scheduleIntervention(original, 6, { kind: 'reflection', value: false }), cancelScheduledIntervention(original, original.schedule[0].id)];
  for (const next of successors) {
    assert.deepEqual(next.events.slice(0, original.events.length), original.events);
    assert.deepEqual(next.metrics.slice(0, original.metrics.length), original.metrics);
    assert.deepEqual(parseExploreWorld(JSON.parse(JSON.stringify(next))), next);
  }
  assert.equal(JSON.stringify(original), serialized);
  const restored = parseExploreWorld(original);
  restored.agents[0].food = 99;
  assert.notEqual(restored.agents[0].food, original.agents[0].food);
  const mapped = toMapWorld(original); mapped.agents[0].name = 'Changed';
  assert.notEqual(original.agents[0].name, mapped.agents[0].name);
});

test('schedules apply exactly once at the target hour, in insertion order', () => {
  let w = dial(dial(createExploreWorld(), 'resourceRate', 0), 'consumption', 0);
  w = scheduleIntervention(w, 3, { kind: 'resource', amount: 11 });
  w = scheduleIntervention(w, 3, { kind: 'dial', field: 'trust', value: 0.2 });
  w = scheduleIntervention(w, 3, { kind: 'dial', field: 'trust', value: 0.9 });
  const before = stepExploreWorld(w, 2);
  assert.equal(before.foodStore, 24); assert.ok(before.schedule.every(s => !s.applied));
  const exact = stepExploreWorld(before);
  assert.equal(exact.foodStore, 35); assert.equal(exact.config.trust, 0.9);
  assert.ok(exact.schedule.every(s => s.applied));
  assert.equal(stepExploreWorld(exact, 5).foodStore, 35);
  assert.throws(() => scheduleIntervention(exact, exact.turn, { kind: 'resource', amount: 1 }));
  assert.deepEqual(parseExploreWorld(exact), exact);
});

test('linear ramps start at the target hour, reach exact endpoints and respect direct overrides', () => {
  let w = dial(createExploreWorld(), 'resourceRate', 0);
  w = scheduleIntervention(w, 2, { kind: 'dial', field: 'resourceRate', value: 2, duration: 4 });
  w = stepExploreWorld(w, 2);
  assert.equal(w.config.resourceRate, 0);
  assert.equal(stepExploreWorld(w).config.resourceRate, 0.5);
  assert.equal(stepExploreWorld(w, 2).config.resourceRate, 1);
  const end = stepExploreWorld(w, 4);
  assert.equal(end.config.resourceRate, 2); assert.equal(end.ramps.length, 0);
  const partial = stepExploreWorld(w);
  const overridden = dial(partial, 'resourceRate', 1.25);
  assert.equal(stepExploreWorld(overridden, 5).config.resourceRate, 1.25);
  const retargeted = dial(partial, 'resourceRate', 1.5, 2);
  assert.equal(stepExploreWorld(retargeted).config.resourceRate, 1);
  assert.equal(stepExploreWorld(retargeted, 2).config.resourceRate, 1.5);
  assert.deepEqual(parseExploreWorld(partial), partial);
});

test('cancellation prevents pending effects and freezes an active scheduled ramp without cancelling a newer one', () => {
  const scheduled = scheduleIntervention(dial(createExploreWorld(), 'trust', 0), 2, { kind: 'dial', field: 'trust', value: 1, duration: 4 });
  const sid = scheduled.schedule[0].id;
  assert.equal(stepExploreWorld(cancelScheduledIntervention(scheduled, sid), 7).config.trust, 0);
  const partial = stepExploreWorld(scheduled, 4);
  assert.equal(partial.config.trust, 0.5);
  const cancelled = cancelScheduledIntervention(partial, sid);
  assert.equal(stepExploreWorld(cancelled, 5).config.trust, 0.5);
  assert.deepEqual(parseExploreWorld(cancelled), cancelled);
  const replaced = dial(partial, 'trust', 0, 2);
  assert.equal(stepExploreWorld(cancelScheduledIntervention(replaced, sid), 2).config.trust, 0);
});

test('rumours are local, source-linked and cannot cascade through multiple pairs in an hour', () => {
  const w = noisy();
  const claim = w.claims[0];
  assert.deepEqual(w.agents.filter(a => a.claimBeliefs[claim.id]).map(a => a.id), ['ada']);
  const next = stepExploreWorld(w);
  assert.equal(next.agents.filter(a => a.claimBeliefs[claim.id]).length, 2);
  const talk = next.events.find(e => e.kind === 'talk' && e.sourceIds.includes(claim.sourceId))!;
  assert.ok(talk.sourceIds.some(id => id.startsWith('m:')));
  assert.equal(talk.agentIds.length, 2);
  for (const a of next.agents) {
    const observations = a.memories.filter(m => m.sourceIds.includes(talk.id));
    assert.equal(observations.length, talk.agentIds.includes(a.id) ? 1 : 0);
  }
  let evolving = createExploreWorld(7);
  for (let i = 0; i < 50; i++) {
    const before = evolving; evolving = stepExploreWorld(evolving);
    for (const e of evolving.events.filter(e => e.turn === evolving.turn && e.kind === 'talk')) {
      const participants = e.agentIds.map(id => before.agents.find(a => a.id === id)!);
      assert.equal(participants[0].location, participants[1].location);
    }
  }
});

test('memoryDepth zero eliminates historical claim influence, including verification and onward transmission', () => {
  let w = dial(dial(createExploreWorld(), 'trust', 1), 'sociability', 0);
  w = intervene(w, { kind: 'resident', residentId: 'dev', field: 'skepticism', value: 0 });
  w = intervene(w, { kind: 'rumour', recipientId: 'dev' });
  assert.equal(w.agents[3].claimBeliefs[w.claims[0].id], 'believed');
  assert.equal(stepExploreWorld(w).agents[3].location, 'square');
  const forgotten = dial(w, 'memoryDepth', 0);
  assert.deepEqual(getResidentEvidence(forgotten, 'dev'), []);
  assert.equal(stepExploreWorld(forgotten).agents[3].location, 'garden');
  assert.equal(stepExploreWorld(forgotten).agents[3].claimBeliefs[w.claims[0].id], 'believed');
  const silentRumour = stepExploreWorld(dial(noisy(), 'memoryDepth', 0));
  assert.equal(silentRumour.agents.filter(a => Object.keys(a.claimBeliefs).length).length, 1);
  assert.ok(silentRumour.agents.every(a => a.lastDecision?.memoryIds.length === 0));
});

test('salient old observations remain eligible after more than 256 private records', () => {
  let w = dial(dial(dial(createExploreWorld(), 'sociability', 0), 'trust', 1), 'memoryDepth', 1);
  w = intervene(w, { kind: 'resident', residentId: 'ada', field: 'skepticism', value: 0 });
  w = intervene(w, { kind: 'rumour', recipientId: 'ada' });
  const oldClaimMemory = w.agents[0].memories[0];
  w = stepExploreWorld(w, 300);
  assert.ok(w.agents[0].memories.length > 256);
  assert.equal(getResidentEvidence(w, 'ada')[0].id, oldClaimMemory.id);
  const next = stepExploreWorld(w);
  assert.deepEqual(next.agents[0].lastDecision!.memoryIds, [oldClaimMemory.id]);
  assert.deepEqual(parseExploreWorld(next), next);
});

test('memory depth endpoints are integral; only active linear ramps can contain fractional depth', () => {
  const base = dial(createExploreWorld(), 'memoryDepth', 0);
  assert.throws(() => dial(base, 'memoryDepth', 1.5));
  assert.throws(() => scheduleIntervention(base, 2, { kind: 'dial', field: 'memoryDepth', value: 1.5, duration: 4 }));
  const ramped = stepExploreWorld(dial(base, 'memoryDepth', 2, 4));
  assert.equal(ramped.config.memoryDepth, 0.5);
  assert.deepEqual(getResidentEvidence(ramped, 'ada'), []);
  assert.deepEqual(parseExploreWorld(ramped), ramped);
  const endpoint = stepExploreWorld(ramped, 3);
  assert.equal(endpoint.config.memoryDepth, 2);
  assert.deepEqual(parseExploreWorld(endpoint), endpoint);
  const invalid = structuredClone(ramped); invalid.ramps = [];
  assert.throws(() => parseExploreWorld(invalid));
  const scheduled = scheduleIntervention(base, 1, { kind: 'dial', field: 'memoryDepth', value: 2, duration: 4 });
  const cancelled = cancelScheduledIntervention(stepExploreWorld(scheduled, 2), scheduled.schedule[0].id);
  assert.equal(cancelled.config.memoryDepth, 0);
  assert.deepEqual(parseExploreWorld(cancelled), cancelled);
});

test('corrections reach witnesses first, then spread with provenance and enable recovery', () => {
  let w = noisy();
  w.agents[0].location = 'garden';
  const claimId = w.claims[0].id;
  w = intervene(w, { kind: 'correction', claimId });
  assert.equal(w.agents[0].claimBeliefs[claimId], 'believed');
  assert.ok(w.agents.slice(1).every(a => a.claimBeliefs[claimId] === 'rejected'));
  const notice = w.events.find(e => e.kind === 'correction')!;
  assert.ok(!notice.agentIds.includes('ada'));
  // Ada encounters a neighbour who personally read the notice.
  w.agents[0].location = 'library';
  const recovered = stepExploreWorld(w);
  assert.equal(recovered.agents[0].claimBeliefs[claimId], 'rejected');
  const memory = recovered.agents[0].memories.find(m => m.tags.includes('rejected'))!;
  const report = recovered.events.find(e => memory.sourceIds.includes(e.id))!;
  assert.equal(report.kind, 'talk');
  const speakerMemory = recovered.agents.flatMap(a => a.memories).find(m => report.sourceIds.includes(m.id))!;
  assert.ok(speakerMemory.sourceIds.includes(notice.id));
  assert.deepEqual(parseExploreWorld(recovered), recovered);
});

test('truth labels are evaluator-only and checking without a notice never discovers hidden truth', () => {
  const w = noisy();
  const changed = structuredClone(w); changed.claims[0].truth = true;
  const a = stepExploreWorld(w, 24), b = stepExploreWorld(changed, 24);
  assert.deepEqual(a.agents, b.agents); assert.deepEqual(a.events, b.events); assert.equal(a.rng, b.rng);
  assert.ok(a.agents.every(a => a.claimBeliefs[w.claims[0].id] !== 'rejected'));
  let checking = dial(dial(noisy(), 'sociability', 0), 'skepticism', 1);
  checking = intervene(checking, { kind: 'resident', residentId: 'ada', field: 'skepticism', value: 1 });
  const checked = stepExploreWorld(checking);
  assert.ok(checked.events.some(e => e.kind === 'verify'));
  assert.equal(checked.agents[0].claimBeliefs[checking.claims[0].id], 'unverified');
});

test('dials and resident controls change mechanics; reflection remains grounded', () => {
  const w = createExploreWorld(42);
  const quiet = stepExploreWorld(dial(w, 'sociability', 0), 72);
  assert.equal(quiet.events.filter(e => e.kind === 'talk').length, 0);
  assert.ok(stepExploreWorld(dial(w, 'sociability', 1), 72).events.some(e => e.kind === 'talk'));
  assert.ok(summarizeExplore(stepExploreWorld(dial(w, 'resourceRate', 3), 72)).food > summarizeExplore(stepExploreWorld(dial(w, 'resourceRate', 0), 72)).food);
  const hungry = stepExploreWorld(dial(dial(w, 'resourceRate', 0), 'consumption', 2), 48);
  assert.ok(summarizeExplore(hungry).meanHunger > 50);
  const recovery = stepExploreWorld(dial(intervene(hungry, { kind: 'resource', amount: 1000 }), 'resourceRate', 3), 24);
  assert.ok(summarizeExplore(recovery).meanHunger < summarizeExplore(hungry).meanHunger);
  const trustless = intervene(dial(together(), 'trust', 0), { kind: 'rumour', recipientId: 'ada' });
  assert.equal(trustless.agents[0].claimBeliefs[trustless.claims[0].id], 'unverified');
  const reflected = stepExploreWorld(w, 96);
  assert.ok(reflected.events.some(e => e.kind === 'reflect'));
  for (const a of reflected.agents) for (const m of a.memories.filter(m => m.kind === 'reflection')) {
    assert.ok(m.sourceIds.length >= 2);
    assert.ok(m.sourceIds.every(id => a.memories.some(raw => raw.id === id && raw.kind === 'observation')));
  }
  assert.ok(stepExploreWorld(intervene(w, { kind: 'reflection', value: false }), 96).events.every(e => e.kind !== 'reflect'));
});

test('sharing transfers food and fulfilled/broken promises change relationships with sourced outcomes', () => {
  let w = dial(dial(together(), 'cooperation', 1), 'consumption', 0);
  for (const a of w.agents) { a.food = 0; for (const key of Object.keys(a.relationships)) a.relationships[key] = 1; }
  const promised = stepExploreWorld(w);
  assert.equal(promised.commitments.length, 3);
  const c = promised.commitments[0];
  assert.equal(c.dueTurn, 4);
  const funded = structuredClone(promised); funded.agents.find(a => a.id === c.fromId)!.food = 5;
  const fulfilled = stepExploreWorld(funded, 3);
  assert.equal(fulfilled.commitments.find(p => p.id === c.id)!.status, 'fulfilled');
  const failed = stepExploreWorld(promised, 3);
  assert.equal(failed.commitments.find(p => p.id === c.id)!.status, 'broken');
  assert.ok(fulfilled.agents.find(a => a.id === c.toId)!.relationships[c.fromId] > failed.agents.find(a => a.id === c.toId)!.relationships[c.fromId]);
  assert.ok(fulfilled.events.some(e => e.kind === 'fulfil' && e.sourceIds.includes(c.id)));
  const generous = structuredClone(w); generous.agents[0].food = 10;
  const shared = stepExploreWorld(generous);
  assert.equal(summarizeExplore(shared).food, summarizeExplore(generous).food);
  assert.ok(shared.events.some(e => e.kind === 'share'));
  assert.ok(stepExploreWorld(dial(generous, 'cooperation', 0)).events.every(e => e.kind !== 'share' && e.kind !== 'promise'));
  const unwilling = structuredClone(generous); unwilling.agents[0].cooperativeness = 0;
  assert.ok(stepExploreWorld(unwilling).events.every(e => e.kind !== 'share'));
  assert.deepEqual(parseExploreWorld(fulfilled), fulfilled);
});

test('food is conserved apart from explicit production/consumption and never becomes negative', () => {
  let w = createExploreWorld(101);
  for (let i = 0; i < 96; i++) {
    const before = summarizeExplore(w).food;
    const length = w.events.length;
    w = stepExploreWorld(w);
    const events = w.events.slice(length);
    const produced = events.filter(e => e.kind === 'work').reduce((s, e) => s + Number(e.text.match(/producing ([\d.]+)/)![1]), 0);
    const consumed = events.filter(e => e.kind === 'eat').reduce((s, e) => s + Number(e.text.match(/consumes ([\d.]+)/)![1]), 0);
    assert.ok(Math.abs(summarizeExplore(w).food - before - produced + consumed) < 1e-8);
    assert.ok(w.foodStore >= 0 && w.agents.every(a => a.food >= 0 && a.energy >= 0 && a.energy <= 100 && a.hunger >= 0 && a.hunger <= 100));
  }
  const empty = intervene(w, { kind: 'resource', amount: -1_000_000 });
  assert.equal(empty.foodStore, 0);
});

test('closures prevent new entry, including an entirely closed town; reopening restores activity', () => {
  let w = createExploreWorld();
  for (const location of ['cafe', 'square', 'workshop', 'library', 'garden', 'homes'] as const) w = intervene(w, { kind: 'closure', location, closed: true });
  const stopped = stepExploreWorld(w, 3);
  assert.ok(stopped.events.filter(e => e.turn > 0).every(e => e.kind === 'rest' || e.kind === 'eat'));
  const reopened = stepExploreWorld(intervene(stopped, { kind: 'closure', location: 'garden', closed: false }), 3);
  assert.ok(reopened.agents.every(a => a.location === 'garden'));
  assert.ok(reopened.events.some(e => e.turn > 3 && e.kind === 'work'));
});

test('append-only history survives long runs, save roundtrip and resumed branching', () => {
  let w = intervene(createExploreWorld(73), { kind: 'rumour', recipientId: 'dev' });
  w = scheduleIntervention(w, 40, { kind: 'correction', claimId: w.claims[0].id });
  w = scheduleIntervention(w, 50, { kind: 'dial', field: 'resourceRate', value: 0.6, duration: 12 });
  const checkpoint = stepExploreWorld(w, 54);
  const restored = parseExploreWorld(JSON.parse(JSON.stringify(checkpoint)));
  assert.deepEqual(restored, checkpoint);
  const continued = stepExploreWorld(restored, 300);
  assert.deepEqual(continued, stepExploreWorld(checkpoint, 300));
  assert.deepEqual(continued.events.slice(0, checkpoint.events.length), checkpoint.events);
  assert.deepEqual(continued.metrics.slice(0, checkpoint.metrics.length), checkpoint.metrics);
  assert.ok(continued.events.length > 1200); assert.ok(continued.metrics.length > 300);
  assert.deepEqual(parseExploreWorld(continued), continued);
  const branch = stepExploreWorld(intervene(checkpoint, { kind: 'resource', amount: 100 }), 24);
  assert.notDeepEqual(branch, stepExploreWorld(checkpoint, 24));
  assert.deepEqual(checkpoint, restored);
});

test('imports reject corrupt references, forged private evidence, malformed state and malicious values', () => {
  const base = stepExploreWorld(noisy(), 5);
  const corruptions: ((w: any) => void)[] = [
    w => { w.version = 2; }, w => { w.kind = 'lesson'; }, w => { w.seed = NaN; }, w => { w.rng = -1; },
    w => { w.turn = 0.5; }, w => { w.nextId = 1; }, w => { w.config.consumption = Infinity; },
    w => { w.config.trust = 2; }, w => { w.config.extra = true; }, w => { w.agents[0].food = -1; },
    w => { w.agents[0].hunger = 101; }, w => { w.agents[0].relationships.ben = -2; },
    w => { w.agents[0].relationships.ghost = 0; }, w => { w.agents[0].location = 'moon'; },
    w => { w.agents[1].id = 'ada'; }, w => { w.agents[0].knowsDinner = true; },
    w => { w.claims[0].sourceId = 'e:9999999'; }, w => { w.claims[0].correctedTurn = 1; },
    w => { w.agents[0].claimBeliefs.ghost = 'believed'; }, w => { w.claims[0].truth = 'yes'; },
    w => { w.events[1].sourceIds = ['e:9999999']; }, w => { w.events[1].agentIds = ['ghost']; },
    w => { w.events[1].id = w.events[0].id; }, w => { w.events[1].sourceIds = [w.events[1].id]; },
    w => { w.agents[0].memories[0].sourceIds = [w.agents[1].memories[0].sourceIds[0]]; },
    w => { w.agents[0].memories[0].text = 'A forged observation'; },
    w => { w.agents[0].claimBeliefs[w.claims[0].id] = 'rejected'; },
    w => { delete w.agents[0].claimBeliefs[w.claims[0].id]; },
    w => { w.agents[0].memories[0].tags = [`claim:${w.claims[0].id}`, 'rejected']; },
    w => { w.agents[0].lastDecision.memoryIds = ['m:999999']; },
    w => { w.metrics.at(-1).food += 10; }, w => { w.metrics = []; },
    w => { w.closedLocations = ['garden', 'garden']; }, w => { w.agents[0].bio = 'x'.repeat(4097); },
    w => { w.events = new Array(1_000_001); }, w => { w.agents[0].memories = new Array(3); },
  ];
  for (const [index, corrupt] of corruptions.entries()) {
    const w = structuredClone(base); corrupt(w);
    assert.throws(() => parseExploreWorld(w), `corruption ${index}`);
  }
  for (const invalid of [null, false, [], {}, 'save', Object.create(base)]) assert.throws(() => parseExploreWorld(invalid));
  const accessor = structuredClone(base);
  let called = false;
  Object.defineProperty(accessor, 'turn', { get() { called = true; return 0; } });
  assert.throws(() => parseExploreWorld(accessor)); assert.equal(called, false);
  const polluted = JSON.parse(JSON.stringify(base)); polluted.config = JSON.parse('{"__proto__":{"polluted":true}}');
  assert.throws(() => parseExploreWorld(polluted));
  const cycle = structuredClone(base) as any; cycle.extra = cycle;
  assert.throws(() => parseExploreWorld(cycle));
});

test('invalid public inputs fail without changing the source world', () => {
  const w = freeze(createExploreWorld());
  for (const v of [NaN, Infinity, -Infinity, -1, 1.5, 10_001]) assert.throws(() => stepExploreWorld(w, v));
  for (const v of [NaN, Infinity, 1.5]) assert.throws(() => createExploreWorld(v));
  for (const v of [NaN, Infinity, -1, 4]) assert.throws(() => dial(w, 'resourceRate', v));
  for (const v of [-1, 0.5, Infinity, 10_001]) assert.throws(() => dial(w, 'trust', 0.5, v));
  for (const intervention of [null, {}, { kind: 'dial', field: '__proto__', value: 1 },
    { kind: 'resident', residentId: 'ghost', field: 'skepticism', value: 1 },
    { kind: 'closure', location: 'garden', closed: 'yes' }, { kind: 'correction', claimId: 'missing' }]) {
    assert.throws(() => intervene(w, intervention as never));
  }
  assert.throws(() => getResidentEvidence(w, 'ghost'));
  assert.throws(() => cancelScheduledIntervention(w, 'missing'));
  assert.deepEqual(w, createExploreWorld());
});

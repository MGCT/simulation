import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { createWorld, DEFAULT_CONFIG, LESSON_COUNT, OPINION_LESSON, opinionCamps, parseWorld, stepWorld,
  stepWorldWithActions, summarize, updateAgent, updateConfig, type PolicyAction } from '../src/engine';
import { LESSONS } from '../src/lessons';
import type { World } from '../src/types';

// Seeds used for the lesson's promised outcome. Over seeds 1-40 the same pattern holds
// (VALIDATION.md); these five are the ones the guide and docs name.
const SEEDS = [42, 73, 101, 7, 2026];
const camps = (w: World) => opinionCamps(w.agents.map(a => a.opinion));
const run = (seed: number, bound: number, turns = 36) => {
  const start = createWorld(seed, OPINION_LESSON);
  return stepWorld(bound === start.config.confidenceBound ? start : updateConfig(start, { confidenceBound: bound }), turns);
};
function talk(w: World, a: string, b: string): PolicyAction[] {
  return w.agents.map(r => r.id === a ? { agentId: a, kind: 'talk', targetAgentId: b }
    : r.id === b ? { agentId: b, kind: 'talk', targetAgentId: a } : { agentId: r.id, kind: 'rest' });
}

test('lesson 7 starts from project 01 settings and is the only lesson that records opinions', () => {
  assert.equal(LESSON_COUNT, 7);
  assert.equal(LESSONS.length, LESSON_COUNT);
  const w = createWorld(42, OPINION_LESSON);
  assert.deepEqual(w.config, { ...DEFAULT_CONFIG, memoryDepth: 6, reflection: false, encounterMode: 'random',
    susceptibility: 0.5, confidenceBound: 0.5 });
  assert.deepEqual(w.metrics[0].opinions, w.agents.map(a => a.opinion));
  assert.deepEqual(w.agents.map(a => a.opinion), createWorld(42, 1).agents.map(a => a.opinion));
  for (let lesson = 1; lesson <= 6; lesson++) {
    assert.ok(stepWorld(createWorld(42, lesson), 3).metrics.every(m => !Object.hasOwn(m, 'opinions')));
  }
  assert.throws(() => createWorld(42, 8), RangeError);
  assert.throws(() => createWorld(42, 0), RangeError);
});

test('lessons 1-6 replay exactly as before the opinion lesson was added', () => {
  // Digest of 60-turn histories for lessons 1-6 and seeds 42, 73 and 101, recorded on the
  // engine before lesson 7 existed. If a deliberate change to lessons 1-6 alters it,
  // say why in the commit and record the new digest.
  const digest = createHash('sha256');
  for (let lesson = 1; lesson <= 6; lesson++) {
    for (const seed of [42, 73, 101]) digest.update(JSON.stringify(stepWorld(createWorld(seed, lesson), 60)));
  }
  assert.equal(digest.digest('hex'), '273d6a537325bb103f900f928d1e81bed56292c97964f8cac3b44c303cc595cc');
});

test('opinion camps use project 01 cluster rule: split where sorted neighbours are more than 0.02 apart', () => {
  assert.equal(opinionCamps([]), 0);
  assert.equal(opinionCamps([0.5]), 1);
  assert.equal(opinionCamps([0.1, 0.11, 0.5, 0.51, 0.9]), 3);
  assert.equal(opinionCamps([0.9, 0.1, 0.5]), 3);
  assert.equal(opinionCamps([0.25, 0.75, 0.25, 0.25, 0.75, 0.75]), 2);
  assert.equal(opinionCamps([0.1, 0.13]), 2);
});

test('a talking pair within the bound meets in the middle; a pair beyond it does not move', () => {
  let w = updateConfig(createWorld(42, OPINION_LESSON), { confidenceBound: 0.15 });
  w = updateAgent(updateAgent(w, 'ada', { opinion: 0.3 }), 'ben', { opinion: 0.42 });
  w = updateAgent(updateAgent(w, 'cara', { opinion: 0.1 }), 'dev', { opinion: 0.6 });
  // Random encounters: anyone can meet anyone, whatever their location.
  assert.notEqual(w.agents[0].location, w.agents[1].location);
  const met = stepWorldWithActions(w, talk(w, 'ada', 'ben'));
  assert.ok(Math.abs(met.agents[0].opinion - 0.36) < 1e-12 && Math.abs(met.agents[1].opinion - 0.36) < 1e-12);
  const apart = stepWorldWithActions(w, talk(w, 'cara', 'dev'));
  assert.deepEqual([apart.agents[2].opinion, apart.agents[3].opinion], [0.1, 0.6]);
  assert.ok(apart.events.some(e => e.kind === 'talk' && e.agentIds.includes('cara')));
  // Lower susceptibility moves each partner by that share of the gap.
  const slow = stepWorldWithActions(updateConfig(w, { susceptibility: 0.25 }), talk(w, 'ada', 'ben'));
  assert.ok(Math.abs(slow.agents[0].opinion - 0.33) < 1e-12 && Math.abs(slow.agents[1].opinion - 0.39) < 1e-12);
  assert.deepEqual(met.metrics.at(-1)!.opinions, met.agents.map(a => a.opinion));
});

test('lesson 7 is deterministic for a seed and its recorded opinions survive save and restore', () => {
  const start = updateConfig(createWorld(2026, OPINION_LESSON), { confidenceBound: 0.25 });
  const direct = stepWorld(start, 36);
  assert.deepEqual(direct, stepWorld(stepWorld(start, 10), 26));
  assert.deepEqual(direct, stepWorld(parseWorld(JSON.parse(JSON.stringify(stepWorld(start, 10)))), 26));
  assert.notDeepEqual(stepWorld(updateConfig(createWorld(2027, OPINION_LESSON), { confidenceBound: 0.25 }), 36), direct);
  assert.equal(direct.metrics.length, 37);
  assert.ok(direct.metrics.every(m => m.opinions?.length === 6));
  const tamper = (change: (w: World) => void) => { const copy = structuredClone(direct); change(copy); return () => parseWorld(copy); };
  assert.throws(tamper(w => { w.metrics[3].opinions = w.metrics[3].opinions!.slice(0, 5); }), TypeError);
  assert.throws(tamper(w => { w.metrics[3].opinions![0] = 1.5; }), TypeError);
  assert.throws(tamper(w => { delete w.metrics[3].opinions; }), TypeError);
  assert.throws(tamper(w => { w.metrics.at(-1)!.opinions![0] += 0.1; }), /Current metrics/);
  const other = structuredClone(stepWorld(createWorld(42, 1), 2));
  other.metrics[1].opinions = other.agents.map(a => a.opinion);
  assert.throws(() => parseWorld(other), /opinion lesson only/);
});

test('recorded opinions stay within the bounded metrics window', () => {
  const long = stepWorld(stepWorld(createWorld(7, OPINION_LESSON), 1000), 5);
  assert.equal(long.metrics.length, 1000);
  assert.equal(long.metrics[0].turn, 6);
  assert.ok(long.metrics.every(m => m.opinions?.length === 6));
  assert.doesNotThrow(() => parseWorld(long));
});

test(`the lesson experiment: a narrow bound leaves several camps, a wide one gives one (seeds ${SEEDS.join(', ')})`, () => {
  for (const seed of SEEDS) {
    const wide = run(seed, 0.5);
    const narrow = run(seed, 0.15);
    assert.equal(camps(wide), 1, `seed ${seed}: one camp at 0.5`);
    assert.ok(camps(narrow) >= 3 && camps(narrow) <= 4, `seed ${seed}: three or four camps at 0.15`);
    // Settled by the lesson's 36 turns: another 36 turns change nothing.
    assert.equal(camps(stepWorld(narrow, 36)), camps(narrow));
    assert.equal(camps(stepWorld(wide, 36)), 1);
    // Below the 0.14 starting gap nobody is close enough to listen.
    assert.deepEqual(run(seed, 0.1).agents.map(a => a.opinion), createWorld(seed, OPINION_LESSON).agents.map(a => a.opinion));
    // More tolerance never leaves more camps, across the bounds the guide suggests.
    const counts = [0.1, 0.15, 0.2, 0.25, 0.3, 0.5].map(bound => camps(run(seed, bound)));
    assert.ok(counts.every((c, i) => i === 0 || c <= counts[i - 1]), `seed ${seed}: ${counts.join(', ')}`);
    // Project 01's example tolerance: two camps for 500 agents, three or four for six residents.
    assert.ok([3, 4].includes(camps(run(seed, 0.2))), `seed ${seed}: 0.2`);
    // The pair rule conserves the mean opinion, so the single camp sits on the starting mean.
    const mean = (xs: number[]) => xs.reduce((s, o) => s + o, 0) / xs.length;
    const startMean = mean(summarize(createWorld(seed, OPINION_LESSON)).opinions!);
    assert.ok(Math.abs(mean(wide.agents.map(a => a.opinion)) - startMean) < 1e-9);
    assert.ok(wide.agents.every(a => Math.abs(a.opinion - startMean) < 1e-3));
  }
});

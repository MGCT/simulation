import test from 'node:test';
import assert from 'node:assert/strict';
import { createExploreWorld, intervene, stepExploreWorld } from '../src/exploration/engine';
import { compareExploreBranch, runExploreExperiment, sharesExploreCheckpoint } from '../src/exploration/experiments';

test('paired rule worlds produce zero differences without an intervention', async () => {
  const report = await runExploreExperiment({ seeds: [42, 73], turns: 24, interventions: [] });
  assert.equal(report.policy, 'seeded-rules');
  assert.equal(report.pairs.length, 2);
  assert.ok(report.pairs.every(pair => Object.values(pair.delta).every(value => value === 0)));
});

test('comparison follows the unchanged checkpoint policy for the same elapsed time', async () => {
  const checkpoint = stepExploreWorld(createExploreWorld(42), 5);
  const branch = stepExploreWorld(intervene(checkpoint, { kind: 'dial', field: 'resourceRate', value: 0 }), 13);
  const comparison = await compareExploreBranch(checkpoint, branch);
  assert.deepEqual(comparison.baseline, stepExploreWorld(checkpoint, 13));
  assert.deepEqual(comparison.branch, branch);
  assert.notEqual(comparison.branch, branch);
  assert.equal(comparison.baseline.turn, branch.turn);
});

test('matching seed alone cannot attach a different history to a checkpoint', async () => {
  const checkpoint = stepExploreWorld(createExploreWorld(42), 3);
  const other = stepExploreWorld(intervene(createExploreWorld(42), { kind: 'resource', amount: 10 }), 5);
  assert.equal(sharesExploreCheckpoint(checkpoint, other), false);
  await assert.rejects(compareExploreBranch(checkpoint, other), /checkpoint history/);
});

test('comparison cancellation leaves its source world unchanged', async () => {
  const checkpoint = createExploreWorld(42);
  const branch = stepExploreWorld(checkpoint, 3);
  const saved = structuredClone(branch);
  const controller = new AbortController();
  controller.abort();
  await assert.rejects(compareExploreBranch(checkpoint, branch, controller.signal), /cancelled/);
  assert.deepEqual(branch, saved);
});

test('experiment input rejects duplicate seeds and interventions outside the horizon', async () => {
  await assert.rejects(runExploreExperiment({ seeds: [42, 42], turns: 24, interventions: [] }), /distinct seeds/);
  await assert.rejects(runExploreExperiment({ seeds: [42], turns: 0, interventions: [] }), /hours/);
  await assert.rejects(runExploreExperiment({ seeds: [42], turns: 12, interventions: [{ turn: 13, intervention: { kind: 'resource', amount: -5 } }] }), /inside the run/);
});

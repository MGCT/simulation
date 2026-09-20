import { createExploreWorld, scheduleIntervention, stepExploreWorld, summarizeExplore } from './engine';
import type { ExploreMetric, ExploreWorld, Intervention } from './types';

export const MAX_EXPERIMENT_TURNS = 2_400;
export const MAX_COMPARISON_TURNS = 10_000;

/** Check the recorded past, not just a matching seed or turn number. */
export function sharesExploreCheckpoint(checkpoint: ExploreWorld | null, branch: ExploreWorld): boolean {
  if (!checkpoint || checkpoint.seed !== branch.seed || checkpoint.turn > branch.turn
    || checkpoint.events.length > branch.events.length) return false;
  return checkpoint.events.every((event, index) => JSON.stringify(event) === JSON.stringify(branch.events[index]));
}

export async function compareExploreBranch(checkpoint: ExploreWorld, branch: ExploreWorld, signal?: AbortSignal) {
  if (!sharesExploreCheckpoint(checkpoint, branch)) throw new Error('This world does not share the checkpoint history. Save a new checkpoint.');
  const elapsed = branch.turn - checkpoint.turn;
  if (elapsed > MAX_COMPARISON_TURNS) throw new Error('Compare within 10,000 hours of a checkpoint.');
  let baseline = structuredClone(checkpoint);
  for (let remaining = elapsed; remaining > 0;) {
    if (signal?.aborted) throw new Error('Comparison cancelled.');
    const chunk = Math.min(12, remaining);
    baseline = stepExploreWorld(baseline, chunk);
    remaining -= chunk;
    await new Promise<void>(resolve => setTimeout(resolve, 0));
  }
  if (signal?.aborted) throw new Error('Comparison cancelled.');
  return { baseline, branch: structuredClone(branch) };
}

export interface ExperimentPlan {
  seeds: number[];
  turns: number;
  interventions: { turn: number; intervention: Intervention }[];
}
export interface ExperimentPair {
  seed: number;
  baseline: ExploreMetric;
  intervention: ExploreMetric;
  delta: Record<Exclude<keyof ExploreMetric, 'turn'>, number>;
}
export const MEASURES = ['food', 'meanEnergy', 'meanHunger', 'isolated', 'believers', 'shares', 'fulfilled', 'broken'] as const;

/** Paired seeds describe this rule system; they are not replications of human behaviour. */
export async function runExploreExperiment(plan: ExperimentPlan, onPair?: (pair: ExperimentPair) => void) {
  if (!Number.isInteger(plan.turns) || plan.turns < 1 || plan.turns > MAX_EXPERIMENT_TURNS) throw new Error('Choose 1–2,400 hours per run.');
  if (!Array.isArray(plan.seeds) || plan.seeds.length < 1 || plan.seeds.length > 100
    || new Set(plan.seeds).size !== plan.seeds.length
    || plan.seeds.some(seed => !Number.isInteger(seed) || seed < 0 || seed > 4_294_967_295)) throw new Error('Choose 1–100 distinct seeds from 0 to 4294967295.');
  if (!Array.isArray(plan.interventions) || plan.interventions.length > 100) throw new Error('At most 100 interventions are supported.');
  for (const entry of plan.interventions) {
    if (!Number.isInteger(entry.turn) || entry.turn < 1 || entry.turn > plan.turns) throw new Error('Schedule interventions inside the run, starting at hour 1.');
  }
  const pairs: ExperimentPair[] = [];
  for (const seed of plan.seeds) {
    let baseline = createExploreWorld(seed);
    let branch = createExploreWorld(seed);
    for (const entry of plan.interventions) branch = scheduleIntervention(branch, entry.turn, entry.intervention);
    for (let remaining = plan.turns; remaining > 0;) {
      const chunk = Math.min(12, remaining);
      baseline = stepExploreWorld(baseline, chunk);
      branch = stepExploreWorld(branch, chunk);
      remaining -= chunk;
      await new Promise<void>(resolve => setTimeout(resolve, 0));
    }
    const control = summarizeExplore(baseline);
    const treatment = summarizeExplore(branch);
    const delta = Object.fromEntries(MEASURES.map(key => [key, treatment[key] - control[key]])) as ExperimentPair['delta'];
    const pair = { seed, baseline: control, intervention: treatment, delta };
    pairs.push(pair);
    onPair?.(pair);
  }
  const meanDelta = Object.fromEntries(MEASURES.map(key => [key, pairs.reduce((sum, pair) => sum + pair.delta[key], 0) / pairs.length]));
  return { kind: 'exploration-experiment' as const, version: 1, policy: 'seeded-rules' as const, plan, pairs, meanDelta,
    interpretation: 'Paired differences across deterministic rule worlds. After an intervention, endogenous encounters may diverge. These results are not estimates of human behaviour or language-model performance.' };
}

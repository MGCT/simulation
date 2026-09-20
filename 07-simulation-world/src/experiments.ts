import type { World } from './types';
/** A matching seed is insufficient after rewinding and intervening before a checkpoint. */
export function sharesCheckpoint(checkpoint: World | null, branch: World): checkpoint is World {
  if (!checkpoint || checkpoint.seed !== branch.seed || checkpoint.lesson !== branch.lesson || checkpoint.turn > branch.turn) return false;
  const branchEvents = new Map(branch.events.map(event => [event.id, event]));
  return checkpoint.events.every(event => JSON.stringify(branchEvents.get(event.id)) === JSON.stringify(event));
}

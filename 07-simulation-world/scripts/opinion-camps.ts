// Lesson 7 sweep: camps after the lesson's 36 turns, for each confidence bound and seed.
// Usage: npx tsx scripts/opinion-camps.ts [firstSeed lastSeed]   (default seeds 1-40)
import { createWorld, OPINION_LESSON, opinionCamps, stepWorld, updateConfig } from '../src/engine';

const [first, last] = [Number(process.argv[2] ?? 1), Number(process.argv[3] ?? 40)];
const bounds = [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5];
console.log(`Seeds ${first}-${last}; camps after 36 turns (and whether 72 turns gives the same count)`);
for (const bound of bounds) {
  const tally = new Map<number, number>();
  let settled = true;
  for (let seed = first; seed <= last; seed++) {
    const start = updateConfig(createWorld(seed, OPINION_LESSON), { confidenceBound: bound });
    const lesson = stepWorld(start, 36);
    const camps = opinionCamps(lesson.agents.map(a => a.opinion));
    settled &&= opinionCamps(stepWorld(lesson, 36).agents.map(a => a.opinion)) === camps;
    tally.set(camps, (tally.get(camps) ?? 0) + 1);
  }
  const counts = [...tally].sort((a, b) => a[0] - b[0]).map(([c, n]) => `${c} ${c === 1 ? 'camp' : 'camps'} x${n}`).join(', ');
  const mean = [...tally].reduce((s, [c, n]) => s + c * n, 0) / (last - first + 1);
  console.log(`bound ${bound.toFixed(2)}: mean ${mean.toFixed(2)}  (${counts})  settled by 36: ${settled ? 'yes' : 'no'}`);
}

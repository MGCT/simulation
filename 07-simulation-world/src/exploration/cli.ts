import { readFile, stat, writeFile } from 'node:fs/promises';
import { parseArgs } from 'node:util';
import { runExploreExperiment, type ExperimentPlan } from './experiments';

async function main() {
  const { values } = parseArgs({ options: {
    seeds: { type: 'string', default: '42,73,101' },
    turns: { type: 'string', default: '168' },
    plan: { type: 'string' },
    out: { type: 'string' },
    help: { type: 'boolean' },
  } });
  if (values.help) {
    console.log('npm run explore:experiment -- --seeds 42,73,101 --turns 168 [--plan scenario.json] [--out report.json]\nA plan is {"seeds":[42],"turns":168,"interventions":[{"turn":24,"intervention":{"kind":"dial","field":"resourceRate","value":0.4,"duration":24}}]}.\nWith no plan, food production ramps down beginning at hour 24 (or hour 1 for short runs). Plan files override seeds/turns. Output files are never overwritten. No model/API calls.');
    return;
  }
  const turns = Number(values.turns);
  let plan: ExperimentPlan = {
    seeds: values.seeds!.split(',').map(Number), turns,
    interventions: [{ turn: turns > 24 ? 24 : 1, intervention: { kind: 'dial', field: 'resourceRate', value: 0.4, duration: 24 } }],
  };
  if (values.plan) {
    if ((await stat(values.plan)).size > 1_000_000) throw new Error('Scenario file exceeds 1 MB.');
    const content = await readFile(values.plan, 'utf8');
    if (content.length > 1_000_000) throw new Error('Scenario file exceeds 1 MB.');
    const value: unknown = JSON.parse(content);
    if (!value || typeof value !== 'object') throw new Error('Scenario must be a plan object.');
    plan = value as ExperimentPlan;
  }
  const report = await runExploreExperiment(plan);
  if (values.out) {
    await writeFile(values.out, JSON.stringify(report, null, 2), { encoding: 'utf8', flag: 'wx' });
    console.log(`Saved ${values.out}`);
  } else console.log(JSON.stringify(report, null, 2));
}
main().catch(error => { console.error(error instanceof Error ? error.message : String(error)); process.exitCode = 1; });

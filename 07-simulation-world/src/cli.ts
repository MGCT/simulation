import { createInterface } from 'node:readline/promises';
import { stdin, stdout } from 'node:process';
import { readFile, writeFile } from 'node:fs/promises';
import { createWorld, OPINION_LESSON, opinionCamps, parseWorld, retrieveMemories, setLocationClosed, stepWorld, summarize, updateAgent, updateConfig } from './engine';
import { LOCATIONS, type Config, type LocationId, type World } from './types';
import { LESSONS } from './lessons';
import { sharesCheckpoint } from './experiments';

const args = process.argv.slice(2);
const arg = (name: string, fallback: string) => { const index = args.indexOf(name); return index < 0 ? fallback : args[index + 1] ?? fallback; };
let world = createWorld(Number(arg('--seed','42')), Number(arg('--lesson','1')));
let checkpoint: World | null = null;
function display() {
  const m = summarize(world);
  const mins = (480 + world.turn * 30) % 1440;
  console.log(`\nSMALL WORLD   |   Lesson ${world.lesson}: ${LESSONS[world.lesson-1].title}`);
  console.log(`Turn ${world.turn}   ${Math.floor(mins/60).toString().padStart(2,'0')}:${(mins%60).toString().padStart(2,'0')}   Seed ${world.seed}   Offline rule policy`);
  console.table(world.agents.map(a=>({resident:a.name,place:a.location,energy:Math.round(a.energy),opinion:Math.round(a.opinion*100),dinner:a.knowsDinner?'heard':'unknown',attended:a.attended})));
  console.log(`Conversations ${m.conversations}  |  Reflections ${m.reflections}  |  Dispersion ${m.dispersion.toFixed(3)}`);
  if (world.lesson === OPINION_LESSON) console.log(`Opinion camps ${opinionCamps(world.agents.map(a=>a.opinion))}  |  Confidence bound ${world.config.confidenceBound}  |  Susceptibility ${world.config.susceptibility}  |  Encounters ${world.config.encounterMode}`);
}
/** Summary row for compare; the opinion lesson shows camps instead of the raw opinion trace. */
function row(w: World) { const { opinions, ...m } = summarize(w); return opinions ? { ...m, camps: opinionCamps(opinions) } : m; }
function showNew(previousTurn: number) { for (const e of world.events.filter(e=>e.turn>previousTurn&&!e.text.startsWith('Decision audit'))) console.log(`  [${e.turn}] ${e.text}`); }
const HELP = `\nstep [n]                  Advance n turns (default 1, maximum 1000)
inspect <name>             Show private state and latest decision
memories <name>            Show ranked memories for a dinner query
set <parameter> <value>    Change global config (e.g. memoryDepth 0)
set <name>.<trait> <value> Change resident sociability, opinion or energy
close <place> / open <place>  Change a location (cafe, square, ...)
checkpoint / restore      Save or return to an in-memory checkpoint
compare                   Run an unchanged baseline for the same turn count
save <path.json>          Export a validated portable world
load <path.json>          Load a world and continue it
lesson <1..7>             Start a lesson with this seed
guide                     Read the current learning experiment
reset [seed]              Restart the current lesson
status / help / quit\n`;

async function command(line: string): Promise<boolean> {
  const [verb, ...parts] = line.trim().split(/\s+/); const value = parts.join(' ');
  const person = () => { const a=world.agents.find(a=>a.id===parts[0]?.toLowerCase()); if(!a)throw new Error('Choose ada, ben, cara, dev, eli or fran.'); return a; };
  switch(verb.toLowerCase()) {
    case 'step': {const old=world.turn;world=stepWorld(world,parts[0]?Number(parts[0]):1);showNew(old);display();break;}
    case 'inspect': console.log(JSON.stringify(person(),null,2));break;
    case 'memories': console.table(retrieveMemories(person(),world,'dinner cafe closed square neighbour').map(r=>({score:r.score.toFixed(3),id:r.memory.id,memory:r.memory.text})));break;
    case 'set': {const key=parts[0],raw=parts[1];if(!key||raw===undefined)throw new Error('Usage: set memoryDepth 6');if(key.includes('.')){const [id,trait]=key.split('.');world=updateAgent(world,id,{[trait]:Number(raw)});}else{const v=raw==='true'?true:raw==='false'?false:key==='encounterMode'?raw:Number(raw);world=updateConfig(world,{[key]:v} as Partial<Config>);}console.log(world.events.at(-1)?.text);break;}
    case 'close':case 'open': {if(!LOCATIONS.some(l=>l.id===parts[0]))throw new Error('Places: '+LOCATIONS.map(l=>l.id).join(', '));world=setLocationClosed(world,parts[0] as LocationId,verb==='close');console.log(world.events.at(-1)?.text);break;}
    case 'checkpoint': checkpoint=structuredClone(world);console.log(`Checkpoint at turn ${world.turn}.`);break;
    case 'restore':if(!checkpoint)throw new Error('Create a checkpoint first.');world=structuredClone(checkpoint);display();break;
    case 'compare':if(!sharesCheckpoint(checkpoint,world))throw new Error('Create a checkpoint, change one control, and advance.');console.table({baseline:row(stepWorld(checkpoint,world.turn-checkpoint.turn)),branch:row(world)});break;
    case 'save':if(!value)throw new Error('Supply a file path.');await writeFile(value,JSON.stringify(parseWorld(world),null,2),{encoding:'utf8',flag:'wx'});console.log(`Saved ${value}. Existing files are not overwritten.`);break;
    case 'load':world=parseWorld(JSON.parse(await readFile(value,'utf8')));checkpoint=null;display();break;
    case 'lesson':world=createWorld(world.seed,Number(parts[0]));checkpoint=null;display();break;
    case 'reset':world=createWorld(parts[0]?Number(parts[0]):world.seed,world.lesson);checkpoint=null;display();break;
    case 'guide':{const l=LESSONS[world.lesson-1];console.log(`\n${l.question}\n\n${l.concept}\n\n${l.task}\n${l.steps.map((s,i)=>`${i+1}. ${s}`).join('\n')}\n\nReflect: ${l.check}\n`);if(l.limits)console.log(`Take-away: ${l.learn}\n\nWhat this town does not show: ${l.limits}\n\n${l.sourceLabel ?? 'Source'}: ${l.source}\n`);break;}
    case 'status':display();break;
    case 'help':console.log(HELP);break;
    case 'quit':case 'exit':return false;
    case '':break;
    default:throw new Error('Unknown command. Type help.');
  }
  return true;
}

if (args.includes('--turns')) {
  world=stepWorld(world,Number(arg('--turns','24')));
  const output=arg('--output','');
  if(output)await writeFile(output,JSON.stringify(world,null,2),{encoding:'utf8',flag:'wx'});
  display();
} else {
  display();console.log(HELP);
  const rl=createInterface({input:stdin,output:stdout,terminal:stdin.isTTY===true});
  rl.setPrompt('world > ');rl.prompt();
  for await (const line of rl) {try{if(!await command(line)){rl.close();break;}}catch(e){console.error(e instanceof Error?e.message:String(e));}rl.prompt();}
}

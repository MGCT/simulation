export interface Lesson {
  id: number;
  title: string;
  short: string;
  question: string;
  concept: string;
  task: string;
  steps: string[];
  learn: string;
  check: string;
  source: string;
  targetTurns: number;
}
export const LESSONS: Lesson[] = [
  {
    id: 1,
    title: 'A society from simple rules',
    short: 'Local rules, collective patterns',
    question: 'How does a town emerge from six individual choices?',
    concept:
      'Each resident follows a small set of rules: rest when tired, move between places, and sometimes talk. The engine reads everyone’s state before applying their actions together. No one writes the town’s story in advance.',
    task: 'Let the town run for 8 turns. Watch two residents meet.',
    steps: [
      'Press Play, or advance one turn at a time.',
      'Select a resident and follow their activity and energy.',
      'After 8 turns, look at the journal. Which local rule caused a larger pattern?',
    ],
    learn:
      'An agent-based model is a state, an interaction rule, and a clock. Even without a language model, those parts produce a history.',
    check: 'If you change the order of the residents in the code, should the outcome change? Why?',
    source: 'https://arxiv.org/html/2304.03442v2',
    targetTurns: 8,
  },
  {
    id: 2,
    title: 'Where we meet matters',
    short: 'Space, encounters & influence',
    question: 'Can closing one café change an entire social network?',
    concept:
      'Space determines who can meet. In local mode, only residents in the same place can talk. The random-pair experiment removes that spatial restriction deliberately, so you can compare two interaction rules.',
    task: 'Save a checkpoint, close the café, and compare 12 turns.',
    steps: [
      'Run a few turns, then choose Save checkpoint.',
      'Open World controls and close Hobbs Café.',
      'Advance 12 turns, then open Compare to see an unchanged branch from the checkpoint.',
    ],
    learn:
      'A meeting rule is part of the simulation, not just scenery. Different exposure patterns can change how information and opinions spread.',
    check: 'Did the closure change who met, what they believed, or both?',
    source: 'https://arxiv.org/html/2304.03442v2',
    targetTurns: 12,
  },
  {
    id: 3,
    title: 'The things we remember',
    short: 'Memory & selective retrieval',
    question: 'What happens when an important promise is forgotten?',
    concept:
      'Residents store observations, but retrieve only a limited set for a decision. Scores combine recency, importance and relevance. A stored memory can exist without being selected. Zero retrieved memories really means zero historical context.',
    task: 'Compare a resident with 0 and 6 retrieved memories.',
    steps: [
      'Select Ada and open her Memories tab.',
      'Change Retrieved memories in World controls; try 0, then 6.',
      'Advance a turn and inspect which memories were used for the latest decision.',
    ],
    learn:
      'Storage and retrieval are separate. A missed commitment might come from missing evidence, a poor retrieval score, or a policy that did not act on it.',
    check: 'Was the dinner invitation forgotten, or merely not retrieved?',
    source: 'https://arxiv.org/html/2304.03442v2',
    targetTurns: 10,
  },
  {
    id: 4,
    title: 'Inside a decision',
    short: 'Policies, actions & evidence',
    question: 'Who decides what happens: the resident or the world?',
    concept:
      'A policy proposes an action. The world validates it. Residents cannot move to a closed building or make somebody else accept an invitation. The default rule policy is reproducible; an optional language-model policy uses the same action boundary.',
    task: 'Trace a decision from evidence to a committed action.',
    steps: [
      'Select a resident after advancing a turn.',
      'Open Decision and examine the action and retrieved memory IDs.',
      'Compare the decision with the journal. In Settings, inspect the optional model connection.',
    ],
    learn:
      'A fluent explanation is not proof. Inspect the supplied evidence, proposed action and actual world event separately.',
    check: 'Which behaviour came from a hard rule and which from the policy?',
    source: 'https://arxiv.org/html/2304.03442v2',
    targetTurns: 8,
  },
  {
    id: 5,
    title: 'A little more than memory',
    short: 'Reflection, plans & change',
    question: 'Can experience change what someone does next?',
    concept:
      'Reflection creates a higher-level interpretation of earlier experiences, with links to its sources. Plans give residents continuity. Their schedules can be interrupted by a closure, a conversation or low energy.',
    task: 'Enable reflection and find an insight grounded in experience.',
    steps: [
      'Turn Reflection on in World controls.',
      'Advance at least 12 turns, then find a reflection in the journal.',
      'Select its resident and follow the source memories. Compare with reflection off from a checkpoint.',
    ],
    learn:
      'Here, development means changing memories, relationships and plans. The rule policy models this explicitly; it does not train neural-network weights.',
    check: 'Did reflection change a plan, or only describe what already happened?',
    source: 'https://arxiv.org/html/2304.03442v2',
    targetTurns: 12,
  },
  {
    id: 6,
    title: 'One town, two futures',
    short: 'Experiments & honest comparisons',
    question: 'How can you tell whether your intervention mattered?',
    concept:
      'A checkpoint gives two worlds the same past. The baseline continues with its original controls, while your branch changes one mechanism. Compare whole runs, including surprising outcomes, and repeat with different seeds.',
    task: 'Run a paired experiment and write down what it cannot prove.',
    steps: [
      'Save a checkpoint. Change one control and advance 16 turns.',
      'Open Compare: the baseline runs for exactly the same number of turns.',
      'Export your run, then repeat with a new seed. Record a conclusion in your notebook.',
    ],
    learn:
      'Coherent software, believable characters and evidence about real people are three separate achievements. This small town is a learning experiment, not a validated forecast of human behaviour.',
    check: 'Would the same result occur with other seeds or a different policy?',
    source: 'https://arxiv.org/html/2304.03442v2',
    targetTurns: 16,
  },
];

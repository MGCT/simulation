export type LocationId = 'cafe' | 'square' | 'workshop' | 'library' | 'garden' | 'homes';
export type EventKind = 'move' | 'talk' | 'invite' | 'work' | 'rest' | 'reflect' | 'plan' | 'intervention' | 'attend';
export interface Memory { id: string; turn: number; text: string; importance: number; tags: string[]; sourceIds: string[]; kind: 'observation' | 'reflection'; }
export interface Decision { turn: number; action: EventKind; text: string; memoryIds: string[]; scores: { id: string; score: number }[]; }
export interface Agent { id: string; name: string; role: string; color: string; bio: string; location: LocationId; opinion: number; initialOpinion: number; energy: number; sociability: number; goal: string; activity: string; knowsDinner: boolean; attended: boolean; memories: Memory[]; relationships: Record<string, number>; plan: string[]; lastDecision: Decision | null; }
export interface WorldEvent { id: string; turn: number; kind: EventKind; text: string; agentIds: string[]; location: LocationId | null; }
export interface Config { sociability: number; susceptibility: number; confidenceBound: number; memoryDepth: number; reflection: boolean; encounterMode: 'local' | 'random'; recencyWeight: number; importanceWeight: number; relevanceWeight: number; }
export interface Metrics { turn: number; informed: number; attended: number; conversations: number; reflections: number; dispersion: number; meanEnergy: number; /** Lesson 7 only: each resident's opinion, in canonical resident order. */ opinions?: number[]; }
export interface World { version: 1; seed: number; rng: number; turn: number; lesson: number; config: Config; agents: Agent[]; events: WorldEvent[]; closedLocations: LocationId[]; metrics: Metrics[]; }
export interface Location { id: LocationId; name: string; description: string; x: number; y: number; color: string; }
export const LOCATIONS: Location[] = [
  { id: 'cafe', name: 'Hobbs Café', description: 'Coffee, chance encounters, and tonight’s dinner.', x: 3, y: 3, color: '#e89b66' },
  { id: 'library', name: 'The Reading Room', description: 'A quiet place to think and find common ground.', x: 7, y: 2, color: '#d6bd75' },
  { id: 'workshop', name: 'Maker’s Workshop', description: 'Projects, deadlines, and a little creative friction.', x: 2, y: 7, color: '#7fa7bb' },
  { id: 'square', name: 'Town Square', description: 'The neighbourhood’s shared meeting place.', x: 5, y: 5, color: '#b3c0a2' },
  { id: 'garden', name: 'Community Garden', description: 'Time to recharge and conversations that grow.', x: 8, y: 6, color: '#91b878' },
  { id: 'homes', name: 'Willow Houses', description: 'A place to rest before another day.', x: 5, y: 9, color: '#c5a2c1' },
];

import type { Agent, LocationId } from '../types';

/** Exploratory dynamics have their own save contract; lesson saves stay separate. */
export interface ExploreConfig {
  resourceRate: number; // food produced per work action, 0..3
  consumption: number; // food needed per resident per turn, 0..2
  sociability: number; // 0..1
  cooperation: number; // scales willingness to share, 0..1
  trust: number; // weight of peer reports, 0..1
  skepticism: number; // probability of checking a rumour, 0..1
  memoryDepth: number; // retrieved observations, 0..24
  reflection: boolean;
}
export type Dial = Exclude<keyof ExploreConfig, 'reflection'>;
export interface Resident extends Agent {
  food: number;
  hunger: number; // 0..100
  cooperativeness: number;
  skepticism: number;
  lastSocialTurn: number;
  claimBeliefs: Record<string, 'unverified' | 'believed' | 'rejected'>;
}
export interface Claim {
  id: string;
  text: string;
  sourceId: string;
  createdTurn: number;
  location: LocationId;
  truth: boolean; // evaluator only, not resident evidence
  correctedTurn: number | null;
}
export interface Commitment {
  id: string;
  fromId: string;
  toId: string;
  amount: number;
  dueTurn: number;
  status: 'pending' | 'fulfilled' | 'broken';
}
export type Intervention =
  | { kind: 'dial'; field: Dial; value: number; duration?: number }
  | { kind: 'reflection'; value: boolean }
  | { kind: 'closure'; location: LocationId; closed: boolean }
  | { kind: 'resource'; amount: number }
  | { kind: 'rumour'; recipientId: string }
  | { kind: 'correction'; claimId: string }
  | { kind: 'resident'; residentId: string; field: 'cooperativeness' | 'skepticism'; value: number };
export interface ScheduledIntervention {
  id: string;
  turn: number;
  intervention: Intervention;
  applied: boolean;
}
export interface Ramp {
  field: Dial;
  from: number;
  to: number;
  startTurn: number;
  endTurn: number;
}
export interface ExploreEvent {
  id: string;
  turn: number;
  kind: 'work' | 'eat' | 'rest' | 'move' | 'talk' | 'share' | 'promise' | 'fulfil' | 'break' | 'verify' | 'rumour' | 'correction' | 'reflect' | 'intervention';
  text: string;
  agentIds: string[];
  sourceIds: string[];
}
export interface ExploreMetric {
  turn: number;
  food: number;
  meanEnergy: number;
  meanHunger: number;
  isolated: number;
  believers: number;
  shares: number;
  fulfilled: number;
  broken: number;
}
export interface ExploreWorld {
  kind: 'exploration';
  version: 1;
  seed: number;
  rng: number;
  turn: number;
  config: ExploreConfig;
  agents: Resident[];
  foodStore: number;
  closedLocations: LocationId[];
  claims: Claim[];
  commitments: Commitment[];
  schedule: ScheduledIntervention[];
  ramps: Ramp[];
  events: ExploreEvent[]; // complete append-only event history; export for archiving
  metrics: ExploreMetric[];
  nextId: number;
}

export const DIALS: Record<Dial, { label: string; min: number; max: number; step: number; description: string }> = {
  resourceRate: { label: 'Food production', min: 0, max: 3, step: 0.1, description: 'Food produced by each work action.' },
  consumption: { label: 'Food demand', min: 0, max: 2, step: 0.1, description: 'Food needed by each resident each hour.' },
  sociability: { label: 'Social activity', min: 0, max: 1, step: 0.05, description: 'Likelihood of seeking a conversation.' },
  cooperation: { label: 'Cooperation', min: 0, max: 1, step: 0.05, description: 'Willingness to share food and make commitments.' },
  trust: { label: 'Trust in reports', min: 0, max: 1, step: 0.05, description: 'Likelihood of accepting an unverified peer report.' },
  skepticism: { label: 'Verification', min: 0, max: 1, step: 0.05, description: 'Likelihood of checking a claim against a public notice.' },
  memoryDepth: { label: 'Retrieved memories', min: 0, max: 24, step: 1, description: 'Past observations available to the next decision.' },
};

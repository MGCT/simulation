import { createWorld, parseWorld } from './engine';
import type { World } from './types';
export const SAVE_KEY = 'small-world-lab-v1';
export function restoreWorld(): World {
  try { const raw = localStorage.getItem(SAVE_KEY); if (raw) return parseWorld(JSON.parse(raw)); } catch { /* recover using a fresh world */ }
  return createWorld(42, 1);
}
export function readLocal<T>(key: string, fallback: T): T { try { return JSON.parse(localStorage.getItem(key) || 'null') ?? fallback; } catch { return fallback; } }
export function writeLocal(key: string, value: unknown): boolean { try { localStorage.setItem(key, JSON.stringify(value)); return true; } catch { return false; } }
export function clockTime(turn: number): string { const mins = (8 * 60 + turn * 30) % 1440; return `${Math.floor(mins / 60).toString().padStart(2, '0')}:${(mins % 60).toString().padStart(2, '0')}`; }
export function exportJson(value: unknown, name: string) { const url = URL.createObjectURL(new Blob([JSON.stringify(value, null, 2)], {type: 'application/json'})); const anchor = document.createElement('a'); anchor.href = url; anchor.download = name; anchor.click(); setTimeout(() => URL.revokeObjectURL(url), 1000); }

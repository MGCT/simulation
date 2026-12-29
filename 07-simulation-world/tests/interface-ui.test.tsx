import React from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import App from '../src/App';
import ExplorationApp from '../src/exploration/ExplorationApp';
import { LESSONS } from '../src/lessons';

const WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'];
const step = () => fireEvent.click(screen.getByRole('button', { name: /^Step$/ }));

beforeEach(() => {
  localStorage.clear();
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('Offline test')));
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('interface text', () => {
  it('shows a dash, not a stray question mark, in the storage warning', () => {
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new DOMException('full', 'QuotaExceededError');
    });
    render(<App />);
    step();
    expect(screen.getByText('Storage full — export your world')).toBeTruthy();
  });

  it('writes the Compare scale as a range', async () => {
    render(<App />);
    fireEvent.click(screen.getByRole('button', { name: /Save checkpoint/ }));
    step();
    fireEvent.click(screen.getByRole('button', { name: /^Compare$/ }));
    expect(await screen.findByText(/Both charts use the same 0–0\.5 scale\./)).toBeTruthy();
  });

  it('keeps the Explore intro in step with the number of lessons', () => {
    render(<ExplorationApp />);
    expect(screen.getByText(`Prefer a guided route? The Learn tab has ${WORDS[LESSONS.length]} short lessons.`)).toBeTruthy();
  });
});

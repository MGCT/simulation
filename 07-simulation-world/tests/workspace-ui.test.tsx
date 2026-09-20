import React from 'react';
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react';
import WorkspaceApp from '../src/WorkspaceApp';

beforeEach(() => {
  localStorage.clear();
  window.location.hash = '#explore';
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('Offline test')));
});
afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.useRealTimers(); });

it('switching modes retains the exploratory state and pauses its playback', async () => {
  vi.useFakeTimers();
  render(<WorkspaceApp />);
  fireEvent.click(screen.getByRole('button', { name: 'Step 1 hour' }));
  expect(screen.getByTestId('explore-hour').textContent).toContain('Hour 1');
  fireEvent.click(screen.getByRole('button', { name: 'Play' }));
  await act(async () => {
    window.location.hash = '#learn';
    window.dispatchEvent(new HashChangeEvent('hashchange'));
  });
  expect(screen.getByRole('heading', { level: 1 }).textContent).toContain('A society');
  await act(async () => { vi.advanceTimersByTime(5_000); });
  await act(async () => {
    window.location.hash = '#explore';
    window.dispatchEvent(new HashChangeEvent('hashchange'));
  });
  expect(screen.getByTestId('explore-hour').textContent).toContain('Hour 1');
  expect(screen.getByRole('button', { name: 'Play' })).toBeTruthy();
});

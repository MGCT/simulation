import React from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import App from '../src/App';
import { parseWorld } from '../src/engine';
import { SAVE_KEY } from '../src/storage';

const saved = () => parseWorld(JSON.parse(localStorage.getItem(SAVE_KEY)!));
const openLesson7 = () =>
  fireEvent.click(within(screen.getByRole('navigation', { name: 'Lessons' })).getByRole('button', { name: /How far we listen/ }));
const step = (n: number) => { for (let i = 0; i < n; i++) fireEvent.click(screen.getByRole('button', { name: /^Step$/ })); };
beforeEach(() => { localStorage.clear(); vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('Offline test'))); });
afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

describe('lesson 7: tolerance and opinion camps', () => {
  it('starts a fresh town with project 01 settings and shows the camps readout only in this lesson', () => {
    render(<App />);
    expect(screen.queryByRole('region', { name: 'Opinion camps' })).toBeNull();
    openLesson7();
    expect(screen.getByRole('heading', { level: 1 }).textContent).toBe('How far we listen');
    expect(saved().lesson).toBe(7);
    expect(saved().turn).toBe(0);
    expect(saved().config).toMatchObject({ encounterMode: 'random', susceptibility: 0.5, confidenceBound: 0.5, reflection: false });
    const readout = screen.getByRole('region', { name: 'Opinion camps' });
    expect(within(readout).getByTestId('camp-count').textContent).toBe('6 camps · bound 0.50');
    expect(readout.querySelectorAll('polyline')).toHaveLength(6);
    expect(screen.getByText('0 of 7 explored')).toBeTruthy();
  });

  it('runs the experiment: a narrower bound leaves three camps where the baseline reaches one', async () => {
    render(<App />);
    openLesson7();
    fireEvent.click(screen.getByRole('button', { name: 'Save checkpoint' }));
    fireEvent.click(screen.getByRole('button', { name: 'World controls' }));
    fireEvent.change(screen.getByRole('slider', { name: /Confidence bound/ }), { target: { value: '0.15' } });
    expect(saved().config.confidenceBound).toBe(0.15);
    step(36);
    expect(saved().turn).toBe(36);
    const readout = screen.getByRole('region', { name: 'Opinion camps' });
    expect(within(readout).getByTestId('camp-count').textContent).toBe('3 camps · bound 0.15');
    expect(within(readout).getByText('Turn 36')).toBeTruthy();
    const points = readout.querySelector('polyline')!.getAttribute('points')!.split(' ');
    expect(points).toHaveLength(37);
    expect(within(readout).getByRole('img').getAttribute('aria-label')).toContain('from turn 0 to 36. 3 camps now.');
    fireEvent.click(screen.getByRole('button', { name: /^Compare$/ }));
    await waitFor(() => expect(screen.getByText('Opinion camps', { selector: '.comparison-table span' })).toBeTruthy());
    const row = screen.getByText('Opinion camps', { selector: '.comparison-table span' }).parentElement!;
    expect(Array.from(row.querySelectorAll('strong')).map(s => s.textContent)).toEqual(['1', '3']);
    expect(screen.getByText(/Both branches advance 36 turns/)).toBeTruthy();
  });

  it('the guide states the limits, links to project 01 and saves notes to the notebook', () => {
    const { unmount } = render(<App />);
    openLesson7();
    fireEvent.click(screen.getByRole('button', { name: /Lesson guide/ }));
    const guide = screen.getByRole('dialog');
    expect(within(guide).getByText('WHAT THIS TOWN DOES NOT SHOW')).toBeTruthy();
    expect(within(guide).getByText(/illustration, not a replication/)).toBeTruthy();
    expect(within(guide).getByText(/at 10 of 12 tolerances/)).toBeTruthy();
    const link = within(guide).getByRole('link', { name: /Read project 01’s results/ });
    expect(link.getAttribute('href')).toMatch(/01-opinion-dynamics\/RESULTS\.md$/);
    const mark = within(guide).getByRole('button', { name: /Explore 36 more turns/ }) as HTMLButtonElement;
    expect(mark.disabled).toBe(true);
    fireEvent.change(within(guide).getByRole('textbox'), { target: { value: 'Predicted 1 camp at 0.5 and 3 at 0.15.' } });
    fireEvent.click(screen.getByRole('button', { name: 'Close dialog' }));
    step(36);
    fireEvent.click(screen.getByRole('button', { name: /Lesson guide/ }));
    fireEvent.click(screen.getByRole('button', { name: 'Mark as explored' }));
    expect(JSON.parse(localStorage.getItem('small-world-completed')!)).toEqual([7]);
    fireEvent.click(screen.getByRole('button', { name: 'Close dialog' }));
    unmount();
    render(<App />);
    expect(saved().lesson).toBe(7);
    expect(screen.getByText('1 of 7 explored')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Open notebook' }));
    const notebook = screen.getByRole('dialog');
    const entry = within(notebook).getByLabelText(/07 · How far we listen/) as HTMLTextAreaElement;
    expect(entry.value).toBe('Predicted 1 camp at 0.5 and 3 at 0.15.');
    expect(entry.placeholder).toContain('500 agents always ended in exactly two camps');
  });
});

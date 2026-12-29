import React from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import ExplorationApp, { EXPLORE_CHECKPOINT_KEY, EXPLORE_INTRO_KEY, EXPLORE_SAVE_KEY, MAX_IMPORT_BYTES } from '../src/exploration/ExplorationApp';
import * as engine from '../src/exploration/engine';
import * as experiments from '../src/exploration/experiments';
import { createWorld } from '../src/engine';
import { SAVE_KEY } from '../src/storage';
import type { ExploreWorld } from '../src/exploration/types';

const button = (name: string) => screen.getByRole('button', { name });
const click = (name: string) => fireEvent.click(button(name));
const saved = () => engine.parseExploreWorld(JSON.parse(localStorage.getItem(EXPLORE_SAVE_KEY)!));
const hour = () => Number(screen.getByTestId('explore-hour').textContent?.match(/Hour (\d+)/)?.[1]);
const fileWithText = (text: string) => {
  const file = new File([text], 'world.json', { type: 'application/json' });
  Object.defineProperty(file, 'text', { value: vi.fn().mockResolvedValue(text), configurable: true });
  return file;
};
const importFile = async (file: File) => {
  fireEvent.change(screen.getByLabelText('Import exploration JSON'), { target: { files: [file] } });
  await waitFor(() => expect((button('Save world') as HTMLButtonElement).disabled).toBe(false));
};
const readBlob = (blob: Blob) => new Promise<string>((resolve, reject) => {
  const reader = new FileReader(); reader.onload = () => resolve(String(reader.result)); reader.onerror = reject; reader.readAsText(blob);
});

beforeEach(() => {
  localStorage.clear();
  vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new Error('No network requests are permitted in exploration UI tests.')));
});
afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals(); vi.useRealTimers(); });

describe('exploration interface', () => {
  it('renders an hourly rule world, reuses the map, and never calls a model', () => {
    render(<ExplorationApp />);
    expect(screen.getByRole('heading', { level: 1 }).textContent).toContain('without a finish line');
    expect(screen.getByText('Rule-based simulation · No model calls')).toBeTruthy();
    expect(screen.getByText('Day 1 · 08:00', { selector: 'strong' })).toBeTruthy();
    expect(screen.queryByRole('navigation', { name: 'Lessons' })).toBeNull();
    expect(screen.getByText(/A gathering place for food, conversation and public notices/)).toBeTruthy();
    click('Step 1 hour'); expect(hour()).toBe(1);
    expect(screen.getByText('Day 1 · 09:00', { selector: 'strong' })).toBeTruthy();
    click('+24 hours'); expect(hour()).toBe(25);
    click('Save world'); expect(saved().turn).toBe(25);
    expect(fetch).not.toHaveBeenCalled();
    expect(screen.getAllByRole('img', { name: /trend, last/ })).toHaveLength(4);
  });

  it('shows a first-run guide that stays dismissed across remounts', () => {
    const { unmount } = render(<ExplorationApp />);
    expect(screen.getByRole('heading', { name: /New here\? Start with one small experiment/ })).toBeTruthy();
    expect(screen.getByText(/The 1 recorded event is retained/)).toBeTruthy();
    click('Got it');
    expect(screen.queryByRole('heading', { name: /New here\?/ })).toBeNull();
    expect(localStorage.getItem(EXPLORE_INTRO_KEY)).toBe('dismissed');
    unmount(); render(<ExplorationApp />);
    expect(screen.queryByRole('heading', { name: /New here\?/ })).toBeNull();
    click('Step 1 hour');
    expect(screen.getByText(/All \d+ are retained for JSON export/)).toBeTruthy();
  });

  it('isolates lesson storage and persists both world and checkpoint across remounts', () => {
    const lesson = JSON.stringify(createWorld(17, 2));
    localStorage.setItem(SAVE_KEY, lesson);
    localStorage.setItem('small-world-notes', '{"1":"keep these notes"}');
    localStorage.setItem('small-world-completed', '[1,2]');
    const { unmount } = render(<ExplorationApp />);
    click('Step 1 hour'); click('Create checkpoint'); click('Step 1 hour'); click('Save world');
    expect(saved().turn).toBe(2);
    expect(JSON.parse(localStorage.getItem(EXPLORE_CHECKPOINT_KEY)!).turn).toBe(1);
    unmount(); render(<ExplorationApp />);
    expect(hour()).toBe(2);
    expect((button('Compare branches') as HTMLButtonElement).disabled).toBe(false);
    click('Restore checkpoint'); expect(hour()).toBe(1);
    expect(localStorage.getItem(SAVE_KEY)).toBe(lesson);
    expect(localStorage.getItem('small-world-notes')).toBe('{"1":"keep these notes"}');
    expect(localStorage.getItem('small-world-completed')).toBe('[1,2]');
  });

  it('plays at the selected speed and pauses when hidden without discarding changes', async () => {
    vi.useFakeTimers();
    const { rerender } = render(<ExplorationApp />);
    fireEvent.change(screen.getByLabelText('Playback speed'), { target: { value: '2' } });
    click('Play');
    await act(async () => { vi.advanceTimersByTime(1200); });
    expect(hour()).toBe(2);
    rerender(<ExplorationApp active={false} />);
    await act(async () => { vi.advanceTimersByTime(3000); });
    expect(hour()).toBe(2); expect(button('Play')).toBeTruthy();
    rerender(<ExplorationApp active />);
    await act(async () => { vi.advanceTimersByTime(3000); });
    expect(hour()).toBe(2);
    click('Play'); await act(async () => { vi.advanceTimersByTime(600); });
    click('Pause'); expect(hour()).toBe(3);
    await act(async () => { vi.advanceTimersByTime(3000); }); expect(hour()).toBe(3);
  });

  it('applies world dials, reflection, access changes, resource shocks, and event filtering', () => {
    render(<ExplorationApp />);
    fireEvent.change(screen.getByRole('slider', { name: 'Food production' }), { target: { value: '2.5' } });
    fireEvent.change(screen.getByRole('slider', { name: 'Retrieved memories' }), { target: { value: '0' } });
    const originalReflection = (screen.getByLabelText('Reflection enabled') as HTMLInputElement).checked;
    fireEvent.click(screen.getByLabelText('Reflection enabled'));
    fireEvent.click(screen.getByRole('checkbox', { name: /Close Community Garden/ }));
    click('Save world'); const beforeShock = saved().foodStore;
    click('Add 20 food'); click('Save world'); expect(saved().foodStore).toBe(beforeShock + 20);
    click('Remove 20 food'); click('Save world');
    expect(saved().foodStore).toBe(beforeShock);
    expect(saved().config.resourceRate).toBe(2.5);
    expect(saved().config.memoryDepth).toBe(0);
    expect(saved().config.reflection).toBe(!originalReflection);
    expect(saved().closedLocations).toContain('garden');
    click('Step 1 hour');
    fireEvent.change(screen.getByLabelText('Event filter'), { target: { value: 'interventions' } });
    const feed = screen.getByRole('list', { name: 'Recent event feed' });
    expect(within(feed).getAllByText('intervention').length).toBeGreaterThan(0);
    expect(within(feed).queryByText('eat', { exact: true })).toBeNull();
  });

  it('schedules arbitrary future ramps, cancels events, and rejects invalid scheduling input', () => {
    render(<ExplorationApp />);
    fireEvent.change(screen.getByLabelText('Dial', { exact: true }), { target: { value: 'cooperation' } });
    fireEvent.change(screen.getByLabelText('Target value'), { target: { value: '0.9' } });
    fireEvent.change(screen.getByLabelText('Start in hours'), { target: { value: '7' } });
    fireEvent.change(screen.getByLabelText('Duration in hours'), { target: { value: '12' } });
    click('Schedule ramp'); click('Save world');
    const scheduled = saved().schedule.find(item => !item.applied)!;
    expect(scheduled.turn).toBe(7);
    expect(scheduled.intervention).toEqual({ kind: 'dial', field: 'cooperation', value: 0.9, duration: 12 });
    fireEvent.click(screen.getByRole('button', { name: `Cancel scheduled event ${scheduled.id}` }));
    click('Save world'); expect(saved().schedule.some(item => item.id === scheduled.id && !item.applied)).toBe(false);
    fireEvent.change(screen.getByLabelText('Start in hours'), { target: { value: '0' } });
    click('Schedule ramp'); expect(screen.getByRole('alert').textContent).toContain('positive whole number');
  });

  it('targets a resident, adjusts behaviour, injects a rumour, and corrects the selected claim ID', () => {
    render(<ExplorationApp />);
    const target = engine.createExploreWorld().agents[1];
    fireEvent.change(screen.getByLabelText('Inspect resident'), { target: { value: target.id } });
    fireEvent.change(screen.getByRole('slider', { name: 'Resident cooperation' }), { target: { value: '0.85' } });
    fireEvent.change(screen.getByRole('slider', { name: 'Resident skepticism' }), { target: { value: '0.95' } });
    click('Inject rumour'); click('Save world');
    let world = saved(); const resident = world.agents.find(agent => agent.id === target.id)!;
    expect(resident.cooperativeness).toBe(0.85); expect(resident.skepticism).toBe(0.95);
    expect(world.claims).toHaveLength(1);
    expect(resident.claimBeliefs[world.claims[0].id]).toBeTruthy();
    const correction = vi.spyOn(engine, 'intervene');
    fireEvent.change(screen.getByLabelText('Claim to correct'), { target: { value: world.claims[0].id } });
    click('Issue correction');
    expect(correction.mock.calls.at(-1)?.[1]).toEqual({ kind: 'correction', claimId: world.claims[0].id });
    click('Save world'); world = saved(); expect(world.claims[0].correctedTurn).not.toBeNull();
    expect((button('Issue correction') as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByText(/Recorded observations and rule-generated summaries, not internal reasoning/)).toBeTruthy();
    expect(screen.getByText('Relationships', { selector: 'summary' })).toBeTruthy();
    expect(screen.getByText('Commitments', { selector: 'summary' })).toBeTruthy();
  });

  it('compares exact elapsed hours from a changed checkpoint configuration and restores it', async () => {
    const compare = vi.spyOn(experiments, 'compareExploreBranch');
    render(<ExplorationApp />);
    fireEvent.change(screen.getByLabelText('Food production', { selector: 'input' }), { target: { value: '2.3' } });
    click('Step 1 hour'); click('Create checkpoint');
    fireEvent.change(screen.getByLabelText('Food production', { selector: 'input' }), { target: { value: '0.1' } });
    for (let i = 0; i < 3; i++) click('Step 1 hour');
    click('Play'); click('Compare branches');
    await waitFor(() => expect(screen.getByRole('heading', { name: 'Paired comparison' })).toBeTruthy());
    expect(screen.getByText('Both branches advance 3 hours from hour 1 to hour 4.')).toBeTruthy();
    expect(compare.mock.calls[0][0].config.resourceRate).toBe(2.3);
    expect(compare.mock.calls[0][1].config.resourceRate).toBe(0.1);
    expect(button('Play')).toBeTruthy();
    const result = await compare.mock.results[0].value;
    expect(result.baseline.turn).toBe(4); expect(result.branch.turn).toBe(4);
    expect(result.baseline).toEqual(engine.stepExploreWorld(compare.mock.calls[0][0], 3));
    expect(screen.getByRole('table').textContent).toContain('Mean hunger');
    click('Restore checkpoint'); expect(hour()).toBe(1);
    expect((screen.getByLabelText('Food production', { selector: 'input' }) as HTMLInputElement).value).toBe('2.3');
    expect(screen.queryByRole('heading', { name: 'Paired comparison' })).toBeNull();
  });

  it('ignores checkpoints with matching seeds but different historical content', () => {
    const checkpoint = engine.stepExploreWorld(engine.createExploreWorld(), 1);
    const branch = engine.stepExploreWorld(checkpoint, 2);
    checkpoint.events[0] = { ...checkpoint.events[0], text: 'A different recorded observation.' };
    localStorage.setItem(EXPLORE_SAVE_KEY, JSON.stringify(branch));
    localStorage.setItem(EXPLORE_CHECKPOINT_KEY, JSON.stringify(checkpoint));
    render(<ExplorationApp />);
    expect(hour()).toBe(3);
    expect(screen.getByRole('alert').textContent).toContain('does not belong');
    expect((button('Compare branches') as HTMLButtonElement).disabled).toBe(true);
  });

  it('cancels an in-flight comparison, keeps the world paused, and ignores late results', async () => {
    let finish!: (value: { baseline: ExploreWorld; branch: ExploreWorld }) => void;
    const compare = vi.spyOn(experiments, 'compareExploreBranch').mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    render(<ExplorationApp />); click('Create checkpoint'); click('Step 1 hour'); click('Compare branches');
    expect((button('Step 1 hour') as HTMLButtonElement).disabled).toBe(true);
    click('Cancel comparison');
    expect(compare.mock.calls[0][2]?.aborted).toBe(true);
    await act(async () => { finish({ baseline: engine.createExploreWorld(), branch: engine.createExploreWorld() }); });
    expect(screen.queryByRole('heading', { name: 'Paired comparison' })).toBeNull();
    expect(hour()).toBe(1); expect(button('Play')).toBeTruthy();
  });

  it('surfaces comparison failures without changing the branch', async () => {
    vi.spyOn(experiments, 'compareExploreBranch').mockRejectedValue(new Error('Checkpoint configuration mismatch.'));
    render(<ExplorationApp />); click('Create checkpoint'); click('Step 1 hour'); click('Compare branches');
    await waitFor(() => expect(screen.getByRole('alert').textContent).toContain('Checkpoint configuration mismatch'));
    expect(hour()).toBe(1); expect(button('Play')).toBeTruthy();
    expect((button('Step 1 hour') as HTMLButtonElement).disabled).toBe(false);
  });

  it('rejects malformed, incompatible, and oversized imports while preserving and pausing the world', async () => {
    render(<ExplorationApp />); click('Step 1 hour'); click('Create checkpoint'); click('Play');
    await importFile(fileWithText('{ not json'));
    expect(screen.getByRole('alert').textContent).toContain('Import failed; current world kept');
    expect(hour()).toBe(1); expect(button('Play')).toBeTruthy();
    await importFile(fileWithText(JSON.stringify(createWorld(7, 1))));
    expect(screen.getByRole('alert').textContent).toContain('Import failed'); expect(hour()).toBe(1);
    const oversized = fileWithText('{}'); Object.defineProperty(oversized, 'size', { value: MAX_IMPORT_BYTES + 1 });
    await importFile(oversized);
    expect(screen.getByRole('alert').textContent).toContain('10 MB');
    expect(oversized.text).not.toHaveBeenCalled();
    expect((button('Restore checkpoint') as HTMLButtonElement).disabled).toBe(false);
    expect(hour()).toBe(1);
  });

  it('handles unreadable files and keeps editing locked while an import is pending', async () => {
    let rejectRead!: (error: Error) => void;
    const file = fileWithText('{}');
    Object.defineProperty(file, 'text', { value: vi.fn(() => new Promise<string>((_, reject) => { rejectRead = reject; })), configurable: true });
    render(<ExplorationApp />);
    fireEvent.change(screen.getByLabelText('Import exploration JSON'), { target: { files: [file] } });
    expect((button('Step 1 hour') as HTMLButtonElement).disabled).toBe(true);
    await act(async () => { rejectRead(new Error('File could not be read.')); });
    expect(screen.getByRole('alert').textContent).toContain('File could not be read');
    expect(hour()).toBe(0);
  });

  it('imports a valid full world paused and clears a checkpoint from another branch', async () => {
    render(<ExplorationApp />); click('Step 1 hour'); click('Create checkpoint'); click('Play');
    const imported = engine.stepExploreWorld(engine.createExploreWorld(87), 6);
    await importFile(fileWithText(JSON.stringify(imported)));
    expect(hour()).toBe(6); expect(button('Play')).toBeTruthy();
    expect((screen.getByLabelText('World seed') as HTMLInputElement).value).toBe('87');
    expect((button('Restore checkpoint') as HTMLButtonElement).disabled).toBe(true);
    click('Save world'); expect(saved()).toEqual(imported);
    expect(localStorage.getItem(EXPLORE_CHECKPOINT_KEY)).toBeNull();
  });

  it('exports every event rather than the truncated display feed', async () => {
    render(<ExplorationApp />); click('+24 hours'); click('Save world');
    const current = saved(); expect(current.events.length).toBeGreaterThan(60);
    const createObjectURL = vi.fn(() => 'blob:test-world');
    vi.stubGlobal('URL', { createObjectURL, revokeObjectURL: vi.fn() });
    const anchor = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => undefined);
    click('Export JSON'); expect(anchor).toHaveBeenCalledOnce();
    const blob = (createObjectURL.mock.calls as unknown as [Blob][])[0][0];
    const exported = engine.parseExploreWorld(JSON.parse(await readBlob(blob)));
    expect(exported.events).toEqual(current.events);
    expect(exported).toEqual(current);
    expect(within(screen.getByRole('list', { name: 'Recent event feed' })).getAllByRole('listitem')).toHaveLength(60);
  });

  it('warns on failed saves and checkpoint storage failures without claiming success', () => {
    render(<ExplorationApp />); click('Step 1 hour');
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => { throw new Error('Storage quota exceeded.'); });
    click('Play'); click('Save world');
    expect(screen.getByRole('alert').textContent).toContain('Save did not complete');
    expect(screen.getByRole('alert').textContent).toContain('Storage quota exceeded');
    expect(button('Play')).toBeTruthy(); expect(hour()).toBe(1);
    click('Create checkpoint');
    expect(screen.getByRole('alert').textContent).toContain('captured in memory, but device storage failed');
    expect((button('Restore checkpoint') as HTMLButtonElement).disabled).toBe(false);
  });

  it('recovers from corrupt stored worlds and reports blocked storage', () => {
    localStorage.setItem(EXPLORE_SAVE_KEY, '{"kind":"lesson"}');
    const { unmount } = render(<ExplorationApp />);
    expect(hour()).toBe(0); expect(screen.getByRole('alert').textContent).toContain('could not be loaded');
    unmount();
    vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => { throw new Error('Storage blocked.'); });
    render(<ExplorationApp />);
    expect(hour()).toBe(0); expect(screen.getByRole('alert').textContent).toContain('Storage blocked');
  });

  it('restores and resets while paused, validates the seed, and preserves the prior device save', () => {
    render(<ExplorationApp />);
    click('Restore saved world'); expect(screen.getByRole('alert').textContent).toContain('No saved exploration');
    click('Step 1 hour'); click('Save world'); click('Step 1 hour'); click('Play'); click('Restore saved world');
    expect(hour()).toBe(1); expect(button('Play')).toBeTruthy();
    fireEvent.change(screen.getByLabelText('World seed'), { target: { value: '-1' } });
    click('Play'); click('Reset with seed'); expect(hour()).toBe(1); expect(button('Play')).toBeTruthy();
    expect(screen.getByRole('alert').textContent).toContain('Seed must be a whole number');
    fireEvent.change(screen.getByLabelText('World seed'), { target: { value: '123' } });
    click('Play'); click('Reset with seed'); expect(hour()).toBe(0); expect(button('Play')).toBeTruthy();
    expect(screen.getByTestId('explore-hour').textContent).toContain('Seed 123'); expect(saved().turn).toBe(1);
  });

  it('pauses autoplay on engine errors and retains the last committed state', async () => {
    vi.useFakeTimers(); render(<ExplorationApp />); click('Step 1 hour');
    const step = vi.spyOn(engine, 'stepExploreWorld').mockImplementation(() => { throw new Error('Simulation stopped safely.'); });
    click('Play'); await act(async () => { vi.advanceTimersByTime(5000); });
    expect(step).toHaveBeenCalledOnce();
    expect(hour()).toBe(1); expect(button('Play')).toBeTruthy();
    expect(screen.getByRole('alert').textContent).toContain('Simulation stopped safely');
  });

  it('warns before leaving only while changes are unsaved', () => {
    render(<ExplorationApp />);
    const leave = () => { const event = new Event('beforeunload', { cancelable: true }); window.dispatchEvent(event); return event.defaultPrevented; };
    expect(leave()).toBe(false);
    click('Step 1 hour'); expect(leave()).toBe(true);
    click('Save world'); expect(leave()).toBe(false);
    click('Add 20 food'); expect(leave()).toBe(true);
    click('Restore saved world'); expect(leave()).toBe(false);
  });
});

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

describe('lesson list', () => {
  it('scrolls the list, not the page, so the current lesson stays in view', () => {
    // jsdom has no layout: give each lesson a 60px row every 64px in a list 200px tall.
    const row = (el: HTMLElement) => [...(el.parentElement?.children ?? [])].indexOf(el);
    vi.spyOn(HTMLElement.prototype, 'offsetTop', 'get').mockImplementation(function (this: HTMLElement) {
      return this.classList.contains('lesson-link') ? row(this) * 64 : 0;
    });
    vi.spyOn(HTMLElement.prototype, 'offsetHeight', 'get').mockImplementation(function (this: HTMLElement) {
      return this.classList.contains('lesson-link') ? 60 : 0;
    });
    vi.spyOn(Element.prototype, 'clientHeight', 'get').mockImplementation(function (this: Element) {
      return this.classList.contains('lesson-nav') ? 200 : 0;
    });
    const scrollTo = vi.spyOn(window, 'scrollTo').mockImplementation(() => {});
    const { unmount } = render(<App />);
    const nav = screen.getByRole('navigation', { name: 'Lessons' });
    expect(nav.scrollTop).toBe(0);
    fireEvent.click(screen.getByRole('button', { name: /How far we listen/ }));
    expect(screen.getByRole('button', { name: /How far we listen/ }).getAttribute('aria-current')).toBe('page');
    expect(nav.scrollTop).toBe(6 * 64 + 60 - 200);
    fireEvent.click(screen.getByRole('button', { name: /A society from simple rules/ }));
    expect(nav.scrollTop).toBe(0);
    // A reload restores the saved lesson and scrolls to it again.
    fireEvent.click(screen.getByRole('button', { name: /How far we listen/ }));
    unmount();
    render(<App />);
    expect(screen.getByRole('navigation', { name: 'Lessons' }).scrollTop).toBe(6 * 64 + 60 - 200);
    expect(scrollTo).not.toHaveBeenCalled();
  });
});

describe('notices', () => {
  it('sit below an open dialog instead of over it, and stay announced', () => {
    render(<App />);
    fireEvent.click(screen.getByRole('button', { name: /How far we listen/ }));
    const floating = screen.getByRole('status');
    expect(floating.textContent).toContain('Lesson 7');
    expect(floating.closest('.modal-backdrop')).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: /Lesson guide/ }));
    const dialog = screen.getByRole('dialog');
    const notice = screen.getByRole('status');
    expect(notice.textContent).toContain('Lesson 7');
    expect(dialog.contains(notice)).toBe(false);
    expect(dialog.nextElementSibling).toBe(notice);

    fireEvent.click(screen.getByRole('button', { name: 'Dismiss notification' }));
    expect(screen.queryByRole('status')).toBeNull();
    expect(screen.getByRole('dialog')).toBeTruthy();
  });
});

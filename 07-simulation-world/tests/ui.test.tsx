import React from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import App from '../src/App';
import { parseWorld } from '../src/engine';
import { SAVE_KEY } from '../src/storage';

const saved = () => parseWorld(JSON.parse(localStorage.getItem(SAVE_KEY)!));
beforeEach(()=>{localStorage.clear();vi.stubGlobal('fetch',vi.fn().mockRejectedValue(new Error('Offline test')));});
afterEach(()=>{cleanup();vi.unstubAllGlobals();vi.useRealTimers();});

describe('complete lesson interface',()=>{
  it('opens a real world, steps it, inspects residents, and restores the persisted turn',()=>{
    const {unmount}=render(<App/>);
    expect(screen.getByRole('heading',{level:1}).textContent).toContain('A society');
    fireEvent.click(screen.getByRole('button',{name:/^Step$/}));
    expect(saved().turn).toBe(1);
    expect(screen.getByTestId('turn-count').textContent).toContain('001');
    expect(screen.queryByText(/Decision audit \(/)).toBeNull();
    fireEvent.click(screen.getByRole('button',{name:/^Inspect Ben$/}));
    fireEvent.click(screen.getByRole('button',{name:/^Decision$/}));
    expect(screen.getByText('Evidence supplied')).toBeTruthy();
    unmount();render(<App/>);expect(saved().turn).toBe(1);
  });
  it('steps repeatedly using autoplay, pauses, and branches from the replay timeline',async()=>{
    vi.useFakeTimers();render(<App/>);
    fireEvent.click(screen.getByRole('button',{name:'Play simulation'}));
    for(let i=0;i<4;i++)await act(async()=>{vi.advanceTimersByTime(1501);});
    fireEvent.click(screen.getByRole('button',{name:'Pause simulation'}));
    expect(saved().turn).toBe(4);
    fireEvent.click(screen.getByRole('button',{name:'Open settings'}));
    fireEvent.change(screen.getByRole('slider',{name:'Replay timeline'}),{target:{value:'1'}});
    expect(saved().turn).toBe(1);
    fireEvent.click(screen.getByRole('button',{name:'Close dialog'}));
    fireEvent.click(screen.getByRole('button',{name:/^Step$/}));
    expect(saved().turn).toBe(2);
  });
  it('changes retrieval depth without deleting memories and records world interventions',()=>{
    render(<App/>);for(let i=0;i<6;i++)fireEvent.click(screen.getByRole('button',{name:/^Step$/}));
    const count=saved().agents[0].memories.length;
    fireEvent.click(screen.getByRole('button',{name:'World controls'}));
    fireEvent.change(screen.getByRole('slider',{name:/Retrieved memories/}),{target:{value:'0'}});
    expect(saved().config.memoryDepth).toBe(0);expect(saved().agents[0].memories.length).toBe(count);
    fireEvent.click(screen.getByRole('checkbox',{name:'Café open'}));
    expect(saved().closedLocations).toContain('cafe');
    expect(saved().events.some(e=>e.kind==='intervention'&&e.text.includes('closed'))).toBe(true);
  });
  it('compares equal-length branches and can return to the saved checkpoint',async()=>{
    render(<App/>);
    fireEvent.click(screen.getByRole('button',{name:'Save checkpoint'}));
    fireEvent.click(screen.getByRole('button',{name:'World controls'}));
    fireEvent.change(screen.getByRole('slider',{name:/^Sociability/}),{target:{value:'0'}});
    for(let i=0;i<3;i++)fireEvent.click(screen.getByRole('button',{name:/^Step$/}));
    fireEvent.click(screen.getByRole('button',{name:/^Compare$/}));
    await waitFor(()=>expect(screen.getByText('Opinion dispersion')).toBeTruthy());
    expect(screen.getByText(/Both branches advance 3 turns/)).toBeTruthy();
    fireEvent.click(screen.getByRole('button',{name:'Return to checkpoint'}));
    expect(saved().turn).toBe(0);expect(saved().config.sociability).not.toBe(0);
  });
  it('saves lesson notes, records progress, and switches to a fresh lesson',()=>{
    render(<App/>);for(let i=0;i<8;i++)fireEvent.click(screen.getByRole('button',{name:/^Step$/}));
    fireEvent.click(screen.getByRole('button',{name:/Lesson guide/}));
    fireEvent.change(screen.getByRole('textbox'),{target:{value:'I predicted no encounters, but the cafe connected residents.'}});
    fireEvent.click(screen.getByRole('button',{name:'Mark as explored'}));
    expect(JSON.parse(localStorage.getItem('small-world-completed')!)).toEqual([1]);
    fireEvent.click(screen.getByRole('button',{name:'Close dialog'}));
    fireEvent.click(within(screen.getByRole('navigation',{name:'Lessons'})).getByRole('button',{name:/Where we meet/}));
    expect(saved().lesson).toBe(2);expect(saved().turn).toBe(0);
    expect(localStorage.getItem('small-world-notes')).toContain('cafe connected');
  });
  it('settings distinguish an unreachable server from a running server without a model',async()=>{
    render(<App/>);
    fireEvent.click(screen.getByRole('button',{name:'Open settings'}));
    await waitFor(()=>expect(screen.getByText(/To connect a model, configure/)).toBeTruthy());
    fireEvent.click(screen.getByRole('button',{name:'Close dialog'}));
    vi.stubGlobal('fetch',vi.fn().mockResolvedValue({ok:true,json:async()=>({configured:false,model:null,calls:0,maxCalls:120,inputTokens:0,outputTokens:0})}));
    fireEvent.click(screen.getByRole('button',{name:'Open settings'}));
    await waitFor(()=>expect(screen.getByText(/local server is running, but no model is configured/)).toBeTruthy());
    expect((screen.getByRole('button',{name:/Language model/}) as HTMLButtonElement).disabled).toBe(true);
  });
  it('failed model decisions leave the committed world unchanged',async()=>{
    const fetchMock=vi.fn().mockResolvedValueOnce({ok:true,json:async()=>({configured:true,model:'test-model',calls:0,maxCalls:120,inputTokens:0,outputTokens:0})}).mockResolvedValueOnce({ok:false,json:async()=>({error:'Provider rejected the request.'})});
    vi.stubGlobal('fetch',fetchMock);render(<App/>);
    fireEvent.click(screen.getByRole('button',{name:'Open settings'}));
    const modelButton=screen.getByRole('button',{name:/Language model/});
    await waitFor(()=>expect((modelButton as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(modelButton);fireEvent.click(screen.getByRole('button',{name:'Close dialog'}));
    fireEvent.click(screen.getByRole('button',{name:/^Step$/}));
    await waitFor(()=>expect(screen.getByRole('status').textContent).toContain('Provider rejected'));
    expect(saved().turn).toBe(0);
  });
  it('renders safe default state when the stored save is corrupted',()=>{
    localStorage.setItem(SAVE_KEY,'{"version":999}');render(<App/>);expect(saved().version).toBe(1);expect(saved().turn).toBe(0);
  });
});

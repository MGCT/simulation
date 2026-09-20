import { useEffect, useState } from 'react';
import App from './App';
import ExplorationApp from './exploration/ExplorationApp';
import './workspace.css';

const currentMode = () => window.location.hash === '#learn' ? 'learn' : 'explore';
export default function WorkspaceApp() {
  const [mode, setMode] = useState(currentMode);
  useEffect(() => {
    const change = () => setMode(currentMode());
    window.addEventListener('hashchange', change);
    return () => window.removeEventListener('hashchange', change);
  }, []);
  return <>
    <nav className="workspace-modes" aria-label="World mode">
      <span>SMALL WORLD</span>
      <a href="#explore" aria-current={mode === 'explore' ? 'page' : undefined}>Explore</a>
      <a href="#learn" aria-current={mode === 'learn' ? 'page' : undefined}>Learn</a>
      <small>Separate worlds. A shared neighbourhood.</small>
    </nav>
    <div hidden={mode !== 'explore'}><ExplorationApp active={mode === 'explore'} /></div>
    {mode === 'learn' && <App />}
  </>;
}

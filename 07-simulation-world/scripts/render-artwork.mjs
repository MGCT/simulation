// Static SVG asset QA only. Does not launch or control a browser.
import { createServer } from 'vite';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { Resvg } from '@resvg/resvg-js';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
const server = await createServer({server:{middlewareMode:true},appType:'custom'});
try {
  const { IsometricWorld } = await server.ssrLoadModule('/src/components/IsometricWorld.tsx');
  const { createWorld, stepWorld } = await server.ssrLoadModule('/src/engine.ts');
  const css = (await readFile('src/components/world.css','utf8')).replaceAll('var(--map-label)','#e9e9d9').replaceAll('var(--map-pill)','#263b35').replaceAll('var(--map-accent)','#f0d19b');
  await mkdir('.local',{recursive:true});
  for(const [label,turn] of [['morning',0],['afternoon',12],['night',24]]) {
    const world=stepWorld(createWorld(42,6),turn);
    const html=renderToStaticMarkup(React.createElement(IsometricWorld,{world,selectedAgent:'ada',selectedLocation:null,onSelectAgent:()=>{},onSelectLocation:()=>{}}));
    let svg=html.slice(html.indexOf('<svg'),html.lastIndexOf('</svg>')+6);
    if (label === 'night') svg=svg.replace('sw-world-svg', 'sw-world-svg sw-world--night');
    svg=svg.replace('<svg ', '<svg width="1400" height="1022" ');
    svg=svg.replace(/style="transform:translate\(([-\d.]+)px,\s*([-\d.]+)px\);([^\"]*)"/g, 'transform="translate($1 $2)" style="$3"');
    svg=svg.replace(/(<svg[^>]*>)/, `$1<style>${css}</style><rect width="1000" height="730" fill="#1b292c"/>`);
    await writeFile(`.local/town-${label}.svg`,svg);
    await writeFile(`.local/town-${label}.png`,new Resvg(svg,{font:{defaultFontFamily:'Segoe UI'}}).render().asPng());
    console.log(`Rendered .local/town-${label}.png`);
  }
} finally { await server.close(); }

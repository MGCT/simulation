import { useId, type CSSProperties, type KeyboardEvent } from 'react';
import { LOCATIONS, type World, type LocationId } from '../types';
import './world.css';

type Point = [number, number];
type WorldProps = {
  world: World;
  selectedAgent: string | null;
  onSelectAgent: (id: string) => void;
  selectedLocation: LocationId | null;
  onSelectLocation: (id: LocationId) => void;
  locationDescriptions?: Partial<Record<LocationId, string>>;
};

// All architecture shares this ground plane; z is height above the island.
const project = (x: number, y: number, z = 0): Point => [500 + (x - y) * 39, 94 + (x + y) * 23 - z];
const points = (vertices: Point[]) => vertices.map(p => p.join(',')).join(' ');
const tile = (x: number, y: number, w: number, d: number, z = 0) =>
  points([project(x, y, z), project(x + w, y, z), project(x + w, y + d, z), project(x, y + d, z)]);
const activate = (event: KeyboardEvent<SVGGElement>, callback: () => void) => {
  if (event.key === 'Enter' || event.key === ' ') {
    event.preventDefault();
    callback();
  }
};

function Block({
  x,
  y,
  w,
  d,
  h,
  z = 0,
  top,
  left,
  right,
}: {
  x: number;
  y: number;
  w: number;
  d: number;
  h: number;
  z?: number;
  top: string;
  left: string;
  right: string;
}) {
  return (
    <g>
      <polygon
        points={points([
          project(x, y + d, z),
          project(x + w, y + d, z),
          project(x + w, y + d, z + h),
          project(x, y + d, z + h),
        ])}
        fill={left}
      />
      <polygon
        points={points([
          project(x + w, y, z),
          project(x + w, y + d, z),
          project(x + w, y + d, z + h),
          project(x + w, y, z + h),
        ])}
        fill={right}
      />
      <polygon points={tile(x, y, w, d, z + h)} fill={top} />
    </g>
  );
}

function Roof({
  x,
  y,
  w,
  d,
  h,
  color = '#e8aa8c',
}: {
  x: number;
  y: number;
  w: number;
  d: number;
  h: number;
  color?: string;
}) {
  const ridge = 25;
  return (
    <g strokeLinejoin="round">
      <polygon
        points={points([
          project(x, y, h),
          project(x + w / 2, y, h + ridge),
          project(x + w / 2, y + d, h + ridge),
          project(x, y + d, h),
        ])}
        fill={color}
        stroke="#f7c7a7"
        strokeWidth="2"
      />
      <polygon
        points={points([
          project(x + w / 2, y, h + ridge),
          project(x + w, y, h),
          project(x + w, y + d, h),
          project(x + w / 2, y + d, h + ridge),
        ])}
        fill="#ca866f"
        stroke="#e6a284"
        strokeWidth="2"
      />
      <polygon
        points={points([
          project(x, y + d, h),
          project(x + w / 2, y + d, h + ridge),
          project(x + w, y + d, h),
        ])}
        fill="#f6d0ac"
      />
      {[0.22, 0.44, 0.66, 0.88].map(t => (
        <g key={t} stroke="#a96f5f" strokeOpacity=".34" strokeWidth="1">
          <path
            d={`M ${project(x, y + d * t, h)} L ${project(x + w / 2, y + d * t, h + ridge)} L ${project(x + w, y + d * t, h)}`}
            fill="none"
          />
        </g>
      ))}
      {[0.25, 0.5, 0.75].map(t => (
        <path
          key={t}
          d={`M ${project(x + (w * t) / 2, y, h + ridge * t)} L ${project(x + (w * t) / 2, y + d, h + ridge * t)}`}
          stroke="#fff1ce"
          strokeOpacity=".25"
        />
      ))}
      <path
        d={`M ${project(x + w / 2, y, h + ridge)} L ${project(x + w / 2, y + d, h + ridge)}`}
        stroke="#ffd6b5"
        strokeWidth="3"
      />
    </g>
  );
}

function Window({
  x,
  y,
  z = 28,
  side = 'front',
  lit = false,
}: {
  x: number;
  y: number;
  z?: number;
  side?: 'front' | 'side';
  lit?: boolean;
}) {
  const [px, py] = project(x, y, z);
  return (
    <g transform={`translate(${px} ${py}) skewY(${side === 'front' ? 30.5 : -30.5})`}>
      <rect x="-10" y="-15" width="20" height="25" rx="1.5" fill="#f3e6ca" />
      <rect x="-7" y="-12" width="14" height="19" rx="1" fill={lit ? '#f8d48f' : '#547f88'} />
      <path d="M 0 -12 V 7 M -7 -3 H 7" stroke="#f1e3c7" strokeWidth="1.7" />
      <path d="M -12 11 H 12" stroke="#fff1d7" strokeWidth="3" />
    </g>
  );
}

function Door({ x, y, color = '#56726d' }: { x: number; y: number; color?: string }) {
  const [px, py] = project(x, y);
  return (
    <g transform={`translate(${px} ${py}) skewY(30.5)`}>
      <rect x="-10" y="-33" width="20" height="33" rx="2" fill="#f0dfc0" />
      <rect x="-7" y="-30" width="14" height="30" rx="1" fill={color} />
      <rect x="-4" y="-27" width="8" height="12" fill="#acccd0" opacity=".7" />
      <circle cx="4" cy="-11" r="1.4" fill="#f7d49d" />
    </g>
  );
}

function Tree({ x, y, size = 1, variant = 0 }: { x: number; y: number; size?: number; variant?: number }) {
  const [px, py] = project(x, y);
  return (
    <g transform={`translate(${px} ${py}) scale(${size})`} className="sw-tree">
      <ellipse cx="9" cy="2" rx="22" ry="9" fill="#304942" opacity=".18" />
      <path
        d="M 0 0 V -35 M 0 -18 L -9 -29 M 0 -25 L 10 -36"
        fill="none"
        stroke="#80715a"
        strokeWidth="5"
        strokeLinecap="round"
      />
      <path
        d="M -22 -32 C -31 -48 -17 -63 -7 -64 C -6 -79 15 -77 20 -61 C 39 -51 31 -31 20 -28 C 9 -18 -12 -22 -22 -32"
        fill={variant ? '#90a982' : '#739984'}
      />
      <ellipse cx="-7" cy="-53" rx="16" ry="18" fill={variant ? '#aabc91' : '#91ae8d'} />
      <path
        d="M -17 -45 Q -25 -57 -10 -65"
        stroke="#c5d1a4"
        strokeWidth="3"
        opacity=".4"
        fill="none"
        strokeLinecap="round"
      />
    </g>
  );
}

function Flowers({ x, y, w = 0.9 }: { x: number; y: number; w?: number }) {
  return (
    <g>
      <Block x={x} y={y} w={w} d={0.32} h={5} top="#698271" left="#ac9978" right="#8c8267" />
      {Array.from({ length: 7 }, (_, i) => {
        const [px, py] = project(x + 0.08 + (i * (w - 0.1)) / 7, y + (i % 2 ? 0.1 : 0.25), 9);
        return (
          <g key={i}>
            <path d={`M ${px} ${py + 4} v -6`} stroke="#486d56" strokeWidth="1.5" />
            <circle cx={px} cy={py - 3} r="2.6" fill={['#f3cf8f', '#eeb3a4', '#d7c4e3'][i % 3]} />
          </g>
        );
      })}
    </g>
  );
}

function Lamp({ x, y }: { x: number; y: number }) {
  const [px, py] = project(x, y);
  return (
    <g transform={`translate(${px} ${py})`}>
      <ellipse rx="6" ry="3" fill="#53625b" opacity=".4" />
      <path d="M 0 0 V -40 Q 0 -46 7 -46" fill="none" stroke="#465b58" strokeWidth="3" />
      <circle className="sw-lamp-halo" cx="8" cy="-41" r="15" fill="#f8d798" />
      <path d="M 3 -46 H 13 L 11 -36 H 5 Z" fill="#f9dda4" stroke="#52615a" strokeWidth="1.7" />
      <path d="M 2 -47 H 14" stroke="#52615a" strokeWidth="3" strokeLinecap="round" />
    </g>
  );
}

function Bench({ x, y }: { x: number; y: number }) {
  return (
    <g>
      {[0.1, 0.8].map(v => (
        <path
          key={v}
          d={`M ${project(x + v, y + 0.08, 10)} L ${project(x + v, y + 0.08)} M ${project(x + v, y + 0.4, 10)} L ${project(x + v, y + 0.4)}`}
          stroke="#586358"
          strokeWidth="3"
        />
      ))}
      <Block x={x} y={y} w={1} d={0.42} h={3} z={10} top="#d9b289" left="#b58b65" right="#9f7e60" />
      <polygon
        points={points([project(x, y, 15), project(x + 1, y, 15), project(x + 1, y, 26), project(x, y, 26)])}
        fill="#d4aa7f"
        stroke="#b48b66"
        strokeWidth="1"
      />
      <path d={`M ${project(x, y, 20)} L ${project(x + 1, y, 20)}`} stroke="#efcca1" />
    </g>
  );
}

function Building({ id, x, y, night }: { id: LocationId; x: number; y: number; night: boolean }) {
  const bx = x - 0.9;
  const by = y - 0.9;
  if (id === 'square') {
    const [cx, cy] = project(x, y);
    return (
      <g>
        <polygon
          points={tile(x - 1.15, y - 1.15, 2.3, 2.3, 1)}
          fill="#d6cbb0"
          stroke="#ede0c2"
          strokeWidth="2"
        />
        <ellipse cx={cx} cy={cy + 8} rx="48" ry="25" fill="#6a8177" opacity=".18" />
        <ellipse cx={cx} cy={cy + 2} rx="40" ry="22" fill="#a69d88" />
        <ellipse cx={cx} cy={cy - 3} rx="40" ry="22" fill="#e9debf" />
        <ellipse cx={cx} cy={cy - 3} rx="33" ry="16" fill="#7ba7a5" />
        <ellipse
          className="sw-water-ripple"
          cx={cx}
          cy={cy - 3}
          rx="26"
          ry="12"
          fill="none"
          stroke="#c6e2cd"
          strokeWidth="1.4"
        />
        <path
          d={`M ${cx - 7} ${cy - 4} L ${cx - 5} ${cy - 32} H ${cx + 5} L ${cx + 7} ${cy - 4}`}
          fill="#e0d6b7"
        />
        <ellipse cx={cx} cy={cy - 32} rx="20" ry="9" fill="#f1e4c5" />
        <ellipse cx={cx} cy={cy - 34} rx="15" ry="5" fill="#9ec4bd" />
        <path
          d={`M ${cx} ${cy - 34} v -14 M ${cx - 14} ${cy - 30} q -4 17 -3 22 M ${cx + 14} ${cy - 30} q 4 17 3 22`}
          stroke="#cae6d9"
          strokeWidth="2.5"
          fill="none"
          strokeLinecap="round"
        />
        <circle cx={cx} cy={cy - 49} r="3" fill="#e4f4df" />
        <Bench x={x - 1.25} y={y + 1.3} />
        <Flowers x={x + 0.3} y={y - 1.45} />
      </g>
    );
  }
  if (id === 'garden')
    return (
      <g>
        <polygon
          points={tile(bx - 0.4, by - 0.4, 3.1, 2.7)}
          fill="#a6b08a"
          stroke="#d0c4a1"
          strokeWidth="3"
        />
        {[0, 1, 2].map(i => (
          <g key={i}>
            <Block
              x={bx + i * 0.8}
              y={by + 1.05}
              w={0.57}
              d={1.05}
              h={6}
              top="#766c52"
              left="#bc9771"
              right="#987956"
            />
            {[0, 1, 2, 3].map(j => {
              const [px, py] = project(bx + i * 0.8 + 0.28, by + 1.18 + j * 0.23, 8);
              return (
                <g key={j} transform={`translate(${px} ${py})`}>
                  <path
                    d="M 0 0 Q -12 -12 -3 -10 Q 0 -20 3 -10 Q 14 -11 0 0"
                    fill={i === 1 ? '#9bab6e' : '#658568'}
                  />
                  <circle cy="-5" r="2" fill={i === 1 ? '#e9b07d' : '#b4c696'} />
                </g>
              );
            })}
          </g>
        ))}
        <Block
          x={bx + 0.1}
          y={by - 0.4}
          w={1.45}
          d={0.9}
          h={33}
          top="#c0d9cb"
          left="#9bbeb3"
          right="#80a89f"
        />
        <Roof x={bx + 0.03} y={by - 0.47} w={1.59} d={1.04} h={34} color="#c6ddd0" />
        {[0.2, 0.6, 1].map(v => (
          <path
            key={v}
            d={`M ${project(bx + v, by + 0.5, 2)} L ${project(bx + v, by + 0.5, 33)}`}
            stroke="#e6ebce"
            strokeWidth="2"
          />
        ))}
        <Door x={bx + 0.85} y={by + 0.51} color="#769c8d" />
        <Flowers x={bx + 1.9} y={by - 0.3} w={0.65} />
        <Block
          x={bx + 2.25}
          y={by + 0.45}
          w={0.34}
          d={0.34}
          h={14}
          top="#a7b8b4"
          left="#779691"
          right="#617f7a"
        />
      </g>
    );

  if (id === 'homes')
    return (
      <g>
        <polygon points={tile(bx - 0.3, by - 0.5, 2.9, 2.2)} fill="#b7b694" />
        {[0, 1].map(i => (
          <g key={i}>
            <Block
              x={bx + i * 1.35}
              y={by - i * 0.15}
              w={1.1}
              d={1.35}
              h={52 + i * 7}
              top="#dbcbd3"
              left={i ? '#c4bed4' : '#dfb4ac'}
              right={i ? '#a39bb9' : '#b99390'}
            />
            <Window x={bx + i * 1.35 + 0.54} y={by - i * 0.15 + 1.36} z={39} lit={night} />
            <Door x={bx + i * 1.35 + 0.6} y={by - i * 0.15 + 1.37} color={i ? '#78768e' : '#8d716f'} />
            <Window x={bx + i * 1.35 + 1.11} y={by - i * 0.15 + 0.5} z={29} side="side" lit={night} />
            <Roof
              x={bx + i * 1.35 - 0.1}
              y={by - i * 0.15 - 0.1}
              w={1.3}
              d={1.55}
              h={54 + i * 7}
              color={i ? '#b1b4c2' : '#e3ad95'}
            />
            <Block
              x={bx + i * 1.35 + 0.65}
              y={by + 0.15}
              w={0.22}
              d={0.22}
              h={22}
              z={67 + i * 7}
              top="#f1d3b5"
              left="#bf9280"
              right="#a7796a"
            />
          </g>
        ))}
        <Flowers x={bx - 0.1} y={by + 1.6} w={1.1} />
        <Flowers x={bx + 1.5} y={by + 1.45} />
      </g>
    );

  const isCafe = id === 'cafe';
  const isLibrary = id === 'library';
  const w = isLibrary ? 2.2 : 1.9;
  const d = 1.65;
  const h = isLibrary ? 73 : isCafe ? 57 : 56;
  return (
    <g>
      <polygon points={tile(bx - 0.2, by - 0.2, w + 0.8, d + 0.65)} fill="#c5baa0" />
      <polygon
        points={points([
          project(bx, by + d),
          project(bx + w, by),
          project(bx + w + 0.7, by + 0.3),
          project(bx + w + 0.7, by + d + 0.5),
          project(bx + 0.7, by + d + 0.5),
        ])}
        fill="#3c554a"
        opacity=".15"
      />
      <Block
        x={bx}
        y={by}
        w={w}
        d={d}
        h={h}
        top="#edcfad"
        left={isCafe ? '#e8c7a3' : isLibrary ? '#dfd4b4' : '#a9c6cd'}
        right={isCafe ? '#cda685' : isLibrary ? '#bdb598' : '#7ca1ad'}
      />
      <Block
        x={bx - 0.04}
        y={by - 0.04}
        w={w + 0.08}
        d={d + 0.08}
        h={4}
        z={h - 7}
        top="#f0dfc1"
        left="#f3ddbe"
        right="#ccb798"
      />
      <Door
        x={bx + (isLibrary ? 1.1 : 1.25)}
        y={by + d + 0.01}
        color={isCafe ? '#7e8e78' : isLibrary ? '#887e69' : '#587a84'}
      />
      <Window x={bx + 0.43} y={by + d + 0.02} z={29} lit={night} />
      <Window x={bx + w + 0.01} y={by + 0.5} z={29} side="side" lit={night} />
      <Window x={bx + w + 0.01} y={by + 1.18} z={29} side="side" lit={night} />
      {isLibrary && (
        <>
          <Window x={bx + 0.5} y={by + d + 0.02} z={58} lit={night} />
          <Window x={bx + 1.6} y={by + d + 0.02} z={58} lit={night} />
        </>
      )}
      <Roof
        x={bx - 0.12}
        y={by - 0.12}
        w={w + 0.24}
        d={d + 0.24}
        h={h + 1}
        color={isLibrary ? '#d8b591' : isCafe ? '#efb194' : '#d9a38b'}
      />
      <Block
        x={bx + 1.15}
        y={by + 0.2}
        w={0.28}
        d={0.3}
        h={23}
        z={h + 13}
        top="#f5d4b5"
        left="#c5917c"
        right="#a87363"
      />
      {isCafe && (
        <g>
          {Array.from({ length: 7 }, (_, i) => (
            <g key={i}>
              <polygon
                points={points([
                  project(bx + i * 0.255, by + d, 36),
                  project(bx + (i + 1) * 0.255, by + d, 36),
                  project(bx + (i + 1) * 0.255, by + d + 0.48, 30),
                  project(bx + i * 0.255, by + d + 0.48, 30),
                ])}
                fill={i % 2 ? '#f8ead0' : '#c97f70'}
              />
              <polygon
                points={points([
                  project(bx + i * 0.255, by + d + 0.48, 30),
                  project(bx + (i + 1) * 0.255, by + d + 0.48, 30),
                  project(bx + (i + 1) * 0.255, by + d + 0.48, 24),
                  project(bx + i * 0.255, by + d + 0.48, 24),
                ])}
                fill={i % 2 ? '#ebdec6' : '#b87466'}
              />
            </g>
          ))}
          {[0, 1].map(i => {
            const [px, py] = project(bx + w + 0.58, by + 0.45 + i * 0.85);
            return (
              <g key={i} transform={`translate(${px} ${py})`}>
                <path d="M 0 0 V -14 M -12 -8 V 0 M 12 5 V -3" stroke="#677568" strokeWidth="2.4" />
                <ellipse cy="-15" rx="15" ry="7" fill="#e8d1ac" />
                <ellipse cx="-12" cy="-9" rx="6" ry="3" fill="#c79b77" />
                <ellipse cx="12" cy="-3" rx="6" ry="3" fill="#c79b77" />
                <rect x="-2" y="-22" width="5" height="6" rx="1" fill="#f9edd8" />
              </g>
            );
          })}
        </g>
      )}
      {isLibrary && (
        <g transform={`translate(${project(bx + 1.1, by + d, h + 8).join(' ')})`}>
          <circle r="9" fill="#faf0d7" stroke="#9e8d73" strokeWidth="2" />
          <path d="M 0 -5 V 0 L 4 2" fill="none" stroke="#7a7462" strokeWidth="1.4" />
        </g>
      )}
      {!isCafe && !isLibrary && (
        <g>
          <Block
            x={bx + w + 0.15}
            y={by + 1.5}
            w={0.35}
            d={0.4}
            h={17}
            top="#dcc09a"
            left="#b1906e"
            right="#947459"
          />
          <Block
            x={bx + w + 0.45}
            y={by + 1.15}
            w={0.3}
            d={0.32}
            h={11}
            top="#d9b78c"
            left="#b1906e"
            right="#947459"
          />
          <g
            transform={`translate(${project(bx + 0.95, by + d, h + 10).join(' ')})`}
            stroke="#8a7360"
            fill="none"
            strokeWidth="2"
          >
            <circle r="7" />
            <path d="M -10 0 H 10 M 0 -10 V 10 M -7 -7 L 7 7 M 7 -7 L -7 7" />
          </g>
        </g>
      )}
      <Flowers x={bx + 0.08} y={by + d + 0.62} w={0.8} />
    </g>
  );
}

const agentOffsets: Point[] = [
  [-28, 45],
  [4, 62],
  [38, 43],
  [-59, 27],
  [66, 27],
  [5, 27],
];

function ResidentLabel({ name }: { name: string }) {
  const width = name.length * 7 + 24;
  return (
    <g className="sw-agent-name" transform="translate(0 -62)">
      <rect x={-width / 2} y="-13" width={width} height="25" rx="8" />
      <text y="4">{name}</text>
      <path d="M -4 12 L 0 16 L 4 12" />
    </g>
  );
}

export function IsometricWorld({
  world,
  selectedAgent,
  onSelectAgent,
  selectedLocation,
  onSelectLocation,
  locationDescriptions,
}: WorldProps) {
  const uid = useId().replace(/:/g, '');
  const hour = ((480 + world.turn * 30) % 1440) / 60;
  const night = hour >= 19 || hour < 6;
  const orderedLocations = [...LOCATIONS].sort((a, b) => a.x + a.y - b.x - b.y);
  const residentLayout = world.agents
    .map((agent, index) => {
      const location = LOCATIONS.find(place => place.id === agent.location) ?? LOCATIONS[0];
      const slot = world.agents
        .filter(person => person.location === agent.location)
        .findIndex(person => person.id === agent.id);
      const [ox, oy] = agentOffsets[slot % agentOffsets.length];
      const [px, py] = project(location.x, location.y);
      return {
        agent,
        index,
        location,
        y: py + oy,
        style: {
          transform: `translate(${px + ox}px, ${py + oy}px)`,
          '--resident-color': agent.color,
        } as CSSProperties,
      };
    })
    .sort((a, b) => a.y - b.y);
  // Sort upright scenery together so foreground trees and lamps occlude correctly.
  const scenery = [
    ...[
      [0.9, 1.1, 1.1],
      [2, 0.7, 0.75],
      [5.9, 0.65, 0.85],
      [9.4, 1.3, 1.1],
      [10.1, 2.6, 0.85],
      [0.7, 5.9, 1],
      [0.8, 9.4, 1.1],
      [2.1, 10.1, 0.8],
      [9.7, 8.8, 1.1],
      [10.3, 7.5, 0.7],
      [7.8, 10.2, 1],
    ].map(([x, y, size], i) => ({
      key: `tree-${i}`,
      depth: x + y,
      node: <Tree x={x} y={y} size={size} variant={i % 2} />,
    })),
    ...orderedLocations.map(location => ({
      key: location.id,
      depth: location.x + location.y,
      node: <Building id={location.id} x={location.x} y={location.y} night={night} />,
    })),
    ...[
      [3.9, 4.1],
      [6.1, 3.9],
      [3.9, 7.8],
      [7.9, 4.05],
      [5.8, 10.1],
    ].map(([x, y], i) => ({ key: `lamp-${i}`, depth: x + y, node: <Lamp x={x} y={y} /> })),
    { key: 'bench-north', depth: 7.4, node: <Bench x={6.4} y={1} /> },
    { key: 'bench-south', depth: 18.4, node: <Bench x={8.9} y={9.5} /> },
    { key: 'flowers-north', depth: 3.7, node: <Flowers x={3} y={0.7} w={1.1} /> },
    { key: 'flowers-east', depth: 16.2, node: <Flowers x={10.3} y={5.9} w={0.4} /> },
  ].sort((a, b) => a.depth - b.depth);
  return (
    <div className={`sw-world${night ? ' sw-world--night' : ''}`}>
      <svg
        className="sw-world-svg"
        viewBox="0 0 1000 730"
        xmlns="http://www.w3.org/2000/svg"
        role="group"
        aria-labelledby={`${uid}-title ${uid}-description`}
      >
        <title id={`${uid}-title`}>Small World — the neighbourhood</title>
        <desc id={`${uid}-description`}>
          An isometric town with six places and {world.agents.length} residents. Select a building or resident
          with a click, Enter, or Space. It is {night ? 'evening' : 'daytime'}, turn {world.turn}.
        </desc>
        <defs>
          <radialGradient id={`${uid}-ambient`}>
            <stop offset="0" stopColor={night ? '#758ba4' : '#c4bb9e'} stopOpacity=".1" />
            <stop offset="1" stopColor="#172522" stopOpacity="0" />
          </radialGradient>
          <linearGradient id={`${uid}-grass`} x1="0" y1="0" x2="0.7" y2="1">
            <stop stopColor="#b2bc93" />
            <stop offset="1" stopColor="#8ea584" />
          </linearGradient>
          <linearGradient id={`${uid}-earth`} x2="0" y2="1">
            <stop stopColor="#647d69" />
            <stop offset="1" stopColor="#435b50" />
          </linearGradient>
          <filter id={`${uid}-shadow`} x="-30%" y="-50%" width="160%" height="210%">
            <feGaussianBlur stdDeviation="17" />
          </filter>
          <pattern
            id={`${uid}-pavers`}
            width="25"
            height="14"
            patternUnits="userSpaceOnUse"
            patternTransform="matrix(1 .59 -1 .59 0 0)"
          >
            <rect width="25" height="14" fill="#d4c9ad" />
            <path
              d="M 0 0 H 25 V 14 M 12.5 0 V 14"
              fill="none"
              stroke="#bbae93"
              strokeWidth=".65"
              opacity=".65"
            />
          </pattern>
        </defs>

        <ellipse cx="500" cy="354" rx="482" ry="320" fill={`url(#${uid}-ambient)`} aria-hidden="true" />
        <polygon
          points={tile(0, 0, 11, 11, -37)}
          fill="#071613"
          opacity=".55"
          filter={`url(#${uid}-shadow)`}
          aria-hidden="true"
        />
        <g className="sw-town" aria-hidden="true">
          <Block
            x={0}
            y={0}
            w={11}
            d={11}
            h={24}
            z={-24}
            top={`url(#${uid}-grass)`}
            left={`url(#${uid}-earth)`}
            right="#587361"
          />
          <path
            d={`M ${project(0, 11, -7)} L ${project(11, 11, -7)} L ${project(11, 0, -7)}`}
            fill="none"
            stroke="#b4bc91"
            strokeOpacity=".35"
            strokeWidth="2"
          />
          <polygon
            points={tile(0.12, 0.12, 10.76, 10.76, 0.5)}
            fill="none"
            stroke="#cbd0a4"
            strokeOpacity=".45"
            strokeWidth="2"
          />
          <polygon points={tile(0, 4.45, 11, 1.1, 1)} fill="#e7d8b8" />
          <polygon points={tile(4.45, 0, 1.1, 11, 1)} fill="#e7d8b8" />
          <polygon points={tile(0, 4.57, 11, 0.86, 1.2)} fill={`url(#${uid}-pavers)`} />
          <polygon points={tile(4.57, 0, 0.86, 11, 1.2)} fill={`url(#${uid}-pavers)`} />
          <polygon points={tile(1, 8.05, 9.2, 0.37, 0.7)} fill="#c7bea0" />
          <polygon points={tile(8.5, 1, 0.35, 9, 0.7)} fill="#c7bea0" />
          {Array.from({ length: 58 }, (_, i) => {
            const x = 0.35 + ((i * 31) % 101) / 10;
            const y = 0.35 + ((i * 47) % 101) / 10;
            if ((x > 4.3 && x < 5.7) || (y > 4.3 && y < 5.7)) return null;
            const [px, py] = project(x, y);
            return (
              <path
                key={i}
                d={`M ${px - 3} ${py} l 2 -3 m 2 4 l 2 -3`}
                stroke="#d1d4a8"
                strokeOpacity=".5"
                fill="none"
                strokeWidth="1"
              />
            );
          })}
          {scenery.map(item => (
            <g key={item.key}>{item.node}</g>
          ))}
          <g transform={`translate(${project(6.25, 7.1).join(' ')})`}>
            <path d="M 0 0 V -32" stroke="#796f59" strokeWidth="3" />
            <path d="M -14 -33 H 17 L 22 -28 L 17 -23 H -14 Z" fill="#ede1bf" />
            <path d="M -18 -21 H 13 V -11 H -18 L -23 -16 Z" fill="#809989" />
            <path d="M -7 -28 H 11 M -10 -16 H 7" stroke="#6f7c68" strokeWidth="1.5" />
          </g>
        </g>

        <g className="sw-location-controls">
          {LOCATIONS.map(location => {
            const [px, py] = project(location.x, location.y);
            const selected = selectedLocation === location.id;
            const closed = world.closedLocations.includes(location.id);
            const labelWidth = Math.max(100, location.name.length * 6.3 + 28);
            const hitTop = location.id === 'square' ? 53 : location.id === 'garden' ? 76 : 112;
            const description = locationDescriptions?.[location.id] ?? location.description;
            return (
              <g
                key={location.id}
                className={`sw-location${selected ? ' is-selected' : ''}`}
                role="button"
                tabIndex={0}
                aria-label={`${location.name}${closed ? ', closed' : ''}. ${description}`}
                aria-pressed={selected}
                onClick={() => onSelectLocation(location.id)}
                onKeyDown={event => activate(event, () => onSelectLocation(location.id))}
              >
                <title>{`${location.name} · ${description}${closed ? ' Currently closed.' : ''}`}</title>
                <polygon
                  className="sw-building-hit"
                  points={points([
                    [px, py - hitTop],
                    [px + 91, py - hitTop * 0.4],
                    [px + 91, py + 31],
                    [px, py + 69],
                    [px - 86, py + 20],
                    [px - 86, py - hitTop * 0.45],
                  ])}
                />
                <polygon
                  className="sw-location-ring"
                  points={tile(location.x - 1.22, location.y - 1.22, 2.6, 2.6, 2)}
                />
                <g className="sw-place-label" transform={`translate(${px} ${py + 86})`}>
                  <rect x={-labelWidth / 2} y="-13" width={labelWidth} height="26" rx="13" />
                  <circle cx={-labelWidth / 2 + 13} cy="0" r="3" fill={closed ? '#e5a18c' : location.color} />
                  <text x="5" y="4">
                    {location.name}
                  </text>
                </g>
                {closed && (
                  <g className="sw-closed-marker" transform={`translate(${px + 38} ${py - 73})`}>
                    <rect x="-31" y="-11" width="62" height="22" rx="5" />
                    <text y="3.5">CLOSED</text>
                  </g>
                )}
              </g>
            );
          })}
        </g>

        <g className="sw-residents">
          {residentLayout.map(({ agent, index, location, style }) => {
            const selected = selectedAgent === agent.id;
            return (
              <g
                key={agent.id}
                style={style}
                className={`sw-resident${selected ? ' is-selected' : ''}`}
                role="button"
                tabIndex={0}
                aria-label={`${agent.name}, ${agent.role}, at ${location.name}. ${agent.activity}`}
                aria-pressed={selected}
                onClick={() => onSelectAgent(agent.id)}
                onKeyDown={event => activate(event, () => onSelectAgent(agent.id))}
              >
                <title>{`${agent.name} · ${agent.activity}`}</title>
                <ellipse className="sw-person-shadow" cy="2" rx="13" ry="6" fill="#33483f" opacity=".28" />
                <ellipse className="sw-person-ring" cy="1" rx="17" ry="9" />
                <g className="sw-person-body">
                  <path
                    d="M -5 -10 L -6 -1 M 4 -10 L 6 -1"
                    stroke="#394a4d"
                    strokeWidth="5"
                    strokeLinecap="round"
                  />
                  <path
                    d="M -9 -23 L -12 -13 M 8 -23 L 11 -14"
                    stroke={['#e8bb99', '#b78162', '#d49d78'][index % 3]}
                    strokeWidth="4"
                    strokeLinecap="round"
                  />
                  <path d="M -6 -27 Q 0 -30 6 -27 L 9 -12 Q 0 -8 -9 -12 Z" fill={agent.color} />
                  <path
                    d="M -5 -25 L -3 -14"
                    stroke="#fff"
                    strokeOpacity=".25"
                    strokeWidth="2"
                    strokeLinecap="round"
                  />
                  <rect
                    x="-2.5"
                    y="-33"
                    width="5"
                    height="7"
                    rx="2"
                    fill={['#e8bb99', '#b78162', '#d49d78'][index % 3]}
                  />
                  <circle cy="-37" r="7.5" fill={['#efc6a4', '#c18d6b', '#dfab85'][index % 3]} />
                  <path
                    d={
                      index % 2
                        ? 'M -7 -35 Q -11 -47 0 -46 Q 10 -45 7 -35 L 4 -40 Q -3 -38 -5 -41 Z'
                        : 'M -7 -36 Q -10 -46 0 -46 Q 9 -46 8 -38 Q 2 -43 -5 -40 Z'
                    }
                    fill={['#665548', '#403e3c', '#a67e55'][index % 3]}
                  />
                  <circle cx="3" cy="-36" r=".85" fill="#4e453e" />
                  {agent.knowsDinner && (
                    <g transform="translate(13 -39)">
                      <circle r="5" fill="#e7cf8b" stroke="#f3e2b2" strokeWidth="1.5" />
                      <path d="M -2 0 L -.5 1.5 L 2 -2" fill="none" stroke="#776b48" strokeWidth="1.2" />
                    </g>
                  )}
                </g>
                <rect className="sw-person-hit" x="-22" y="-53" width="44" height="65" rx="15" />
                {!selected && <ResidentLabel name={agent.name} />}
              </g>
            );
          })}
        </g>
        {/* Keep the selected name above every resident without lifting their body out of depth order. */}
        <g className="sw-selected-labels" aria-hidden="true">
          {residentLayout.map(({ agent, style }) => (
            <g
              key={agent.id}
              className={`sw-resident-label${agent.id === selectedAgent ? ' is-selected' : ''}`}
              style={style}
            >
              <ResidentLabel name={agent.name} />
            </g>
          ))}
        </g>
        <g className="sw-map-compass" transform="translate(853 586)" aria-hidden="true">
          <path d="M 0 -26 L 0 26 M -24 0 H 24" stroke="currentColor" strokeOpacity=".28" />
          <path d="M 0 -23 L -5 -9 L 0 -12 L 5 -9 Z" fill="currentColor" />
          <text y="-34">N</text>
          <text x="-36" y="4">
            W
          </text>
          <text x="36" y="4">
            E
          </text>
          <text y="44">S</text>
        </g>
        <g className="sw-map-caption" transform="translate(500 665)" aria-hidden="true">
          <path d="M -102 -4 H -67 M 67 -4 H 102" stroke="currentColor" strokeOpacity=".3" />
          <text>ONE LITTLE WORLD</text>
          <text className="sw-map-subcaption" y="23">
            Six places. A thousand possible stories.
          </text>
        </g>
      </svg>
    </div>
  );
}

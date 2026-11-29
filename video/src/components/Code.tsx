import type React from 'react';
import {interpolate, useCurrentFrame} from 'remotion';
import {C, FONT, MONO} from '../theme';

const PY = new RegExp(
  [
    '(?<comment>#.*$)',
    '(?<str>f?"[^"]*"|\'[^\']*\')',
    '(?<kw>\\b(?:def|for|in|if|elif|else|not|return|and|or|import|from|None|True|False)\\b)',
    '(?<fn>\\b[a-z_][a-z0-9_]*(?=\\())',
    '(?<num>\\b\\d+\\b)',
  ].join('|'),
  'g',
);
const PY_COLOR: Record<string, string> = {
  comment: '#6B7A99',
  str: '#C9E6A6',
  kw: C.pink,
  fn: C.blue,
  num: C.amber,
};

const highlight = (line: string): React.ReactNode[] => {
  const out: React.ReactNode[] = [];
  let last = 0;
  for (const m of line.matchAll(PY)) {
    const idx = m.index ?? 0;
    if (idx > last) out.push(line.slice(last, idx));
    const group = Object.entries(m.groups ?? {}).find(([, v]) => v !== undefined)?.[0] ?? 'str';
    out.push(
      <span key={idx} style={{color: PY_COLOR[group], fontStyle: group === 'comment' ? 'italic' : undefined}}>
        {m[0]}
      </span>,
    );
    last = idx + m[0].length;
  }
  if (last < line.length) out.push(line.slice(last));
  return out;
};

/** A code excerpt; `spotlights` light up line ranges from a given frame. */
export const Code: React.FC<{
  code: string;
  file: string;
  width: number;
  fontSize?: number;
  at?: number;
  spotlights?: {lines: [number, number]; from: number; color?: string}[];
}> = ({code, file, width, fontSize = 20, at = 0, spotlights = []}) => {
  const frame = useCurrentFrame();
  const lines = code.replace(/\n$/, '').split('\n');
  const lh = Math.round(fontSize * 1.55);
  return (
    <div
      style={{
        width,
        borderRadius: 18,
        overflow: 'hidden',
        backgroundColor: '#0A101E',
        border: `1px solid ${C.border}`,
        boxShadow: '0 30px 80px rgba(0,0,0,0.5)',
        opacity: interpolate(frame, [at, at + 12], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'}),
      }}
    >
      <div
        style={{
          height: 50,
          display: 'flex',
          alignItems: 'center',
          padding: '0 24px',
          backgroundColor: '#111A2E',
          borderBottom: `1px solid ${C.border}`,
          fontFamily: FONT,
          fontSize: 18,
          color: C.muted,
        }}
      >
        {file}
      </div>
      <div style={{padding: '16px 0', fontFamily: MONO, fontSize, lineHeight: `${lh}px`, color: '#D5DCEA'}}>
        {lines.map((line, i) => {
          const n = i + 1;
          const spot = spotlights.filter((s) => n >= s.lines[0] && n <= s.lines[1] && frame >= s.from).pop();
          const glow = spot
            ? interpolate(frame, [spot.from, spot.from + 10], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'})
            : 0;
          const anySpot = spotlights.some((s) => frame >= s.from);
          return (
            <div
              key={i}
              style={{
                display: 'flex',
                whiteSpace: 'pre',
                paddingRight: 20,
                backgroundColor: spot ? `${spot.color ?? C.teal}${Math.round(glow * 34).toString(16).padStart(2, '0')}` : undefined,
                boxShadow: spot ? `inset 4px 0 0 ${spot.color ?? C.teal}` : undefined,
                opacity: anySpot && !spot ? 0.55 : 1,
              }}
            >
              <span style={{width: 56, textAlign: 'right', paddingRight: 18, color: C.dim}}>{n}</span>
              <span>{highlight(line)}</span>
            </div>
          );
        })}
      </div>
    </div>
  );
};

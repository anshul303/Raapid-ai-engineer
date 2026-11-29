import type React from 'react';
import {interpolate, useCurrentFrame, useVideoConfig} from 'remotion';
import {C, FONT, MONO} from '../theme';

export type Capture = {
  command: string;
  captured_at: string;
  total: number;
  lines: {t: number; text: string}[];
};

const TOKEN = new RegExp(
  [
    '(?<pass>\\[PASS\\]|\\d+ passed|accepted: True)',
    '(?<fail>\\[FAIL\\]|accepted: False)',
    '(?<refused>refused_[a-z_]+)',
    '(?<error>error_[a-z_]+)',
    '(?<answered>\\bpartially_answered\\b|\\banswered\\b)',
    '(?<chunk>\\[[a-z_0-9]+::\\d+\\])',
    '(?<key>E11\\.22|E66\\.01|N18\\.9|NWH-200217|"eligible": false|"eligible": true)',
    '(?<label>^(?:Q:|answer:|citations:|tool calls:|usage:|missing_information:|fed back to the model for repair:))',
    '(?<str>"[^"]*")',
  ].join('|'),
  'g',
);

const TOKEN_COLOR: Record<string, string> = {
  pass: C.green,
  fail: C.red,
  refused: C.amber,
  error: C.red,
  answered: C.green,
  chunk: C.teal,
  key: C.violet,
  label: C.blue,
  str: '#C9E6A6',
};

const colorize = (text: string): React.ReactNode[] => {
  const out: React.ReactNode[] = [];
  let last = 0;
  for (const m of text.matchAll(TOKEN)) {
    const idx = m.index ?? 0;
    if (idx > last) out.push(text.slice(last, idx));
    const group = Object.entries(m.groups ?? {}).find(([, v]) => v !== undefined)?.[0] ?? 'str';
    out.push(
      <span
        key={idx}
        style={{
          color: TOKEN_COLOR[group],
          fontWeight: group === 'key' || group === 'pass' || group === 'fail' ? 700 : undefined,
        }}
      >
        {m[0]}
      </span>,
    );
    last = idx + m[0].length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
};

/** When each line of a replayed capture appears, relative to the terminal's `at`. */
export const replayTiming = (capture: Capture, command: string, fps: number, speed = 1) => {
  const typeFrames = Math.min(Math.max(Math.round(command.length * 0.5), 14), 40);
  const enter = typeFrames + 8;
  const appear: number[] = [];
  for (const [i, line] of capture.lines.entries()) {
    const t = enter + Math.round((line.t * fps) / speed);
    appear.push(i === 0 ? t : Math.max(t, appear[i - 1] + 2));
  }
  return {typeFrames, enter, appear};
};

/**
 * Replays a captured run: types the command, then prints each output line at
 * the time it was actually printed (bursts are staggered by two frames so
 * they read as streaming). Content is generated from the capture, so it is
 * not editable line by line in Studio.
 */
export const Terminal: React.FC<{
  capture: Capture;
  command: string;
  at: number;
  width: number;
  height: number;
  fontSize?: number;
  label?: string;
  speed?: number;
  waitingLabel?: string;
  style?: React.CSSProperties;
}> = ({capture, command, at, width, height, fontSize = 20, label, speed = 1, waitingLabel, style}) => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  const local = frame - at;

  const lineHeight = Math.round(fontSize * 1.45);
  const padX = 28;
  const headerH = 50;
  const cols = Math.floor((width - padX * 2) / (fontSize * 0.6));
  const maxRows = Math.floor((height - headerH - 36) / lineHeight);

  const {enter, typeFrames, appear} = replayTiming(capture, command, fps, speed);
  const done = appear.length ? appear[appear.length - 1] : enter;

  const rowsOf = (s: string) => Math.max(1, Math.ceil(s.length / cols));
  const cmdRows = rowsOf(`$ ${command}`);
  const rowsAt = (f: number) =>
    cmdRows + capture.lines.reduce((n, l, i) => (appear[i] <= f ? n + rowsOf(l.text) : n), 0);
  // Smooth scroll: average the target over the last few frames.
  const scrollRows =
    [0, 1, 2, 3, 4, 5].reduce((sum, k) => sum + Math.max(0, rowsAt(local - k) - maxRows), 0) / 6;

  const typed = command.slice(0, Math.round(interpolate(local, [0, typeFrames], [0, command.length], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  })));
  const typing = local < enter;
  const lastShown = appear.filter((a) => a <= local).length;
  const waiting = Boolean(waitingLabel) && local >= enter && local < done && appear[lastShown] - local > 10;
  const blink = Math.floor(frame / 15) % 2 === 0;

  return (
    <div
      style={{
        width,
        height,
        borderRadius: 18,
        overflow: 'hidden',
        backgroundColor: '#0A101E',
        border: `1px solid ${C.border}`,
        boxShadow: '0 30px 80px rgba(0,0,0,0.5)',
        opacity: interpolate(local, [-12, 0], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'}),
        ...style,
      }}
    >
      <div
        style={{
          height: headerH,
          display: 'flex',
          alignItems: 'center',
          gap: 10,
          padding: '0 22px',
          backgroundColor: '#111A2E',
          borderBottom: `1px solid ${C.border}`,
        }}
      >
        {['#FF5F57', '#FEBC2E', '#28C840'].map((c) => (
          <div key={c} style={{width: 14, height: 14, borderRadius: 7, backgroundColor: c}} />
        ))}
        <div style={{flex: 1}} />
        {label ? (
          <div style={{fontFamily: FONT, fontSize: 18, color: C.muted, display: 'flex', alignItems: 'center', gap: 10}}>
            <span style={{width: 10, height: 10, borderRadius: 5, backgroundColor: C.red, opacity: blink ? 1 : 0.35}} />
            {label}
          </div>
        ) : null}
      </div>
      <div style={{position: 'relative', height: height - headerH, overflow: 'hidden'}}>
        <div
          style={{
            position: 'absolute',
            left: padX,
            right: padX,
            top: 18,
            translate: `0px ${-scrollRows * lineHeight}px`,
            fontFamily: MONO,
            fontSize,
            lineHeight: `${lineHeight}px`,
            color: '#D5DCEA',
            whiteSpace: 'pre-wrap',
            wordBreak: 'break-all',
          }}
        >
          <div>
            <span style={{color: C.teal}}>$ </span>
            <span style={{color: C.text}}>{typed}</span>
            {typing && blink ? <span style={{backgroundColor: C.text}}> </span> : null}
          </div>
          {capture.lines.map((l, i) =>
            appear[i] <= local ? <div key={i}>{l.text === '' ? ' ' : colorize(l.text)}</div> : null,
          )}
          {waiting ? (
            <div style={{color: C.dim}}>
              {'⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏'[Math.floor(frame / 3) % 10]} {waitingLabel}
            </div>
          ) : null}
        </div>
      </div>
    </div>
  );
};

import {Audio} from '@remotion/media';
import type React from 'react';
import {AbsoluteFill, Easing, interpolate, Sequence, staticFile, useCurrentFrame, useVideoConfig} from 'remotion';
import {C, FONT, MONO, PAD_X} from '../theme';
import {captionWindows, LEAD, narrationFor, sceneOrder, type SceneId} from '../timing';

const ease = Easing.bezier(0.16, 1, 0.3, 1);

/** Fade + rise in at `at` (scene frame). */
export const Reveal: React.FC<{
  at: number;
  children: React.ReactNode;
  dy?: number;
  dur?: number;
  style?: React.CSSProperties;
}> = ({at, children, dy = 24, dur = 18, style}) => {
  const frame = useCurrentFrame();
  return (
    <div
      style={{
        opacity: interpolate(frame, [at, at + dur], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: ease}),
        translate: `0px ${interpolate(frame, [at, at + dur], [dy, 0], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: ease})}px`,
        ...style,
      }}
    >
      {children}
    </div>
  );
};

const Background: React.FC = () => {
  const frame = useCurrentFrame();
  return (
    <AbsoluteFill style={{backgroundColor: C.bg, overflow: 'hidden'}}>
      <AbsoluteFill
        style={{
          backgroundImage:
            'linear-gradient(rgba(96,165,250,0.05) 1px, transparent 1px), linear-gradient(90deg, rgba(96,165,250,0.05) 1px, transparent 1px)',
          backgroundSize: '64px 64px',
          backgroundPosition: `${frame * 0.15}px ${frame * 0.1}px`,
        }}
      />
      <div
        style={{
          position: 'absolute',
          width: 1400,
          height: 1400,
          left: -500,
          top: -700,
          borderRadius: '50%',
          background: 'radial-gradient(circle, rgba(45,212,191,0.10), transparent 65%)',
        }}
      />
      <div
        style={{
          position: 'absolute',
          width: 1300,
          height: 1300,
          right: -500,
          bottom: -700,
          borderRadius: '50%',
          background: 'radial-gradient(circle, rgba(167,139,250,0.09), transparent 65%)',
        }}
      />
    </AbsoluteFill>
  );
};

const Header: React.FC<{id: SceneId; title: string}> = ({id, title}) => {
  const index = sceneOrder.indexOf(id);
  const {chapter} = narrationFor(id);
  return (
    <div style={{position: 'absolute', left: PAD_X, top: 86, right: PAD_X}}>
      <Reveal at={2} dy={12}>
        <div style={{fontFamily: MONO, fontSize: 24, letterSpacing: 3, color: C.teal, textTransform: 'uppercase'}}>
          {String(index).padStart(2, '0')} · {chapter}
        </div>
      </Reveal>
      <Reveal at={6} dy={16}>
        <div style={{fontFamily: FONT, fontSize: 64, fontWeight: 700, color: C.text, marginTop: 14, letterSpacing: -1}}>
          {title}
        </div>
      </Reveal>
    </div>
  );
};

const Captions: React.FC<{id: SceneId}> = ({id}) => {
  const frame = useCurrentFrame();
  const windows = captionWindows(id);
  const current = windows.find((w) => frame >= w.start && frame < w.end + 6) ?? null;
  if (!current) return null;
  const opacity = interpolate(frame, [current.start, current.start + 6], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  return (
    <div
      style={{
        position: 'absolute',
        left: 0,
        right: 0,
        bottom: 46,
        display: 'flex',
        justifyContent: 'center',
      }}
    >
      <div
        style={{
          opacity,
          maxWidth: 1560,
          fontFamily: FONT,
          fontSize: 32,
          lineHeight: 1.35,
          color: C.text,
          textAlign: 'center',
          padding: '12px 28px',
          borderRadius: 14,
          backgroundColor: 'rgba(7,11,22,0.78)',
          border: `1px solid ${C.border}`,
        }}
      >
        {current.text}
      </div>
    </div>
  );
};

/** Background, chapter header, captions and the scene's voiceover. */
export const SceneShell: React.FC<{
  id: SceneId;
  title?: string;
  children: React.ReactNode;
  captions?: boolean;
}> = ({id, title, children, captions = true}) => {
  const {fps} = useVideoConfig();
  return (
    <AbsoluteFill style={{fontFamily: FONT, color: C.text}}>
      <Background />
      {title ? <Header id={id} title={title} /> : null}
      {children}
      {captions ? <Captions id={id} /> : null}
      <Sequence from={Math.round(LEAD * fps)} name={`Voiceover · ${id}`} layout="none">
        <Audio src={staticFile(`vo/${id}.m4a`)} />
      </Sequence>
    </AbsoluteFill>
  );
};

export const Panel: React.FC<{children: React.ReactNode; style?: React.CSSProperties; accent?: string}> = ({
  children,
  style,
  accent,
}) => (
  <div
    style={{
      backgroundColor: C.panel,
      border: `1px solid ${accent ?? C.border}`,
      borderRadius: 18,
      boxShadow: accent ? `0 0 40px ${accent}22` : '0 20px 60px rgba(0,0,0,0.35)',
      ...style,
    }}
  >
    {children}
  </div>
);

export const Chip: React.FC<{children: React.ReactNode; color?: string; mono?: boolean; size?: number}> = ({
  children,
  color = C.teal,
  mono = true,
  size = 24,
}) => (
  <span
    style={{
      display: 'inline-block',
      fontFamily: mono ? MONO : FONT,
      fontSize: size,
      color,
      padding: '6px 16px',
      borderRadius: 10,
      backgroundColor: `${color}18`,
      border: `1px solid ${color}55`,
      whiteSpace: 'nowrap',
    }}
  >
    {children}
  </span>
);

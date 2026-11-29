import type React from 'react';
import {Easing, interpolate, useCurrentFrame} from 'remotion';
import {Chip, Panel, Reveal, SceneShell} from '../components/Shell';
import {C, FONT, MONO, PAD_X} from '../theme';
import {cue} from '../timing';

export const TitleScene: React.FC = () => {
  const frame = useCurrentFrame();
  return (
    <SceneShell id="title" captions={false}>
      <div
        style={{
          position: 'absolute',
          inset: 0,
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'center',
          padding: `0 ${PAD_X + 60}px`,
        }}
      >
        <Reveal at={4} dy={10}>
          <div style={{fontFamily: MONO, fontSize: 28, letterSpacing: 4, color: C.teal}}>
            RAAPID · APPLIED AI ENGINEER TAKE-HOME
          </div>
        </Reveal>
        <Reveal at={10} dy={30} dur={24}>
          <div
            style={{
              fontSize: 116,
              fontWeight: 800,
              letterSpacing: -3,
              lineHeight: 1.02,
              marginTop: 28,
              backgroundImage: `linear-gradient(90deg, ${C.text} 0%, ${C.text} 55%, ${C.teal} 100%)`,
              WebkitBackgroundClip: 'text',
              color: 'transparent',
            }}
          >
            Grounded answers
            <br />
            from clinical documents
          </div>
        </Reveal>
        <div
          style={{
            height: 4,
            marginTop: 40,
            borderRadius: 2,
            backgroundColor: C.teal,
            width: interpolate(frame, [30, 70], [0, 520], {
              extrapolateLeft: 'clamp',
              extrapolateRight: 'clamp',
              easing: Easing.bezier(0.16, 1, 0.3, 1),
            }),
          }}
        />
        <Reveal at={40}>
          <div style={{fontSize: 44, color: C.muted, marginTop: 36}}>…without inventing facts.</div>
        </Reveal>
        <Reveal at={70}>
          <div style={{display: 'flex', gap: 16, marginTop: 56}}>
            <Chip color={C.blue}>Python · FastAPI</Chip>
            <Chip color={C.violet}>OpenAI Responses API</Chip>
            <Chip color={C.teal}>hand-written guardrails</Chip>
            <Chip color={C.amber}>synthetic data only</Chip>
          </div>
        </Reveal>
      </div>
    </SceneShell>
  );
};

const DocCard: React.FC<{at: number; title: string; body: string; color: string}> = ({at, title, body, color}) => (
  <Reveal at={at}>
    <Panel style={{padding: '30px 36px', display: 'flex', gap: 26, alignItems: 'center'}}>
      <div style={{width: 64, height: 80, borderRadius: 10, border: `2px solid ${color}`, position: 'relative', flexShrink: 0}}>
        {[18, 32, 46, 60].map((y) => (
          <div key={y} style={{position: 'absolute', left: 12, right: 12, top: y, height: 3, borderRadius: 2, backgroundColor: `${color}88`}} />
        ))}
      </div>
      <div>
        <div style={{fontSize: 38, fontWeight: 700}}>{title}</div>
        <div style={{fontSize: 26, color: C.muted, marginTop: 6}}>{body}</div>
      </div>
    </Panel>
  </Reveal>
);

export const ProblemScene: React.FC = () => (
  <SceneShell id="problem" title="Answer only from the source">
    <div style={{position: 'absolute', left: PAD_X, top: 270, width: 700, display: 'flex', flexDirection: 'column', gap: 22}}>
      <DocCard at={cue('problem', 'chart notes')} title="Chart notes" body="5 synthetic progress notes" color={C.blue} />
      <DocCard at={cue('problem', 'coding guidelines')} title="Coding guidelines" body="HCC documentation rules (MEAT)" color={C.violet} />
      <DocCard at={cue('problem', 'payer policies')} title="Payer policies" body="Oxygen & telehealth coverage" color={C.teal} />
    </div>
    <div style={{position: 'absolute', left: 920, right: PAD_X, top: 280}}>
      <Reveal at={cue('problem', "It's never stating")}>
        <div style={{fontSize: 60, fontWeight: 700, lineHeight: 1.15, letterSpacing: -1}}>
          Never state a fact that
          <br />
          <span style={{color: C.teal}}>isn&apos;t in the source.</span>
        </div>
      </Reveal>
      <Reveal at={cue('problem', 'how does this fail')}>
        <div style={{fontSize: 40, color: C.muted, marginTop: 44, lineHeight: 1.35}}>
          Every design choice asks:
          <br />
          <span style={{color: C.amber}}>how does this fail — and what catches it?</span>
        </div>
      </Reveal>
      <Reveal at={cue('problem', 'Retrieval, grounding')}>
        <div style={{display: 'flex', flexWrap: 'wrap', gap: 14, marginTop: 48}}>
          <Chip>retrieval</Chip>
          <Chip>grounding</Chip>
          <Chip>retries</Chip>
          <Chip>guardrails</Chip>
          <Chip color={C.muted} mono={false}>hand-written, not a framework chain</Chip>
        </div>
      </Reveal>
    </div>
  </SceneShell>
);

export const OutroScene: React.FC = () => (
  <SceneShell id="outro" captions={false}>
    <div style={{position: 'absolute', inset: 0, display: 'flex', flexDirection: 'column', justifyContent: 'center', padding: `0 ${PAD_X + 60}px`}}>
      <Reveal at={cue('outro', 'Grounded by design')}>
        <div style={{fontSize: 92, fontWeight: 800, letterSpacing: -2}}>Grounded by design.</div>
      </Reveal>
      <Reveal at={cue('outro', 'measured by evals')}>
        <div style={{fontSize: 92, fontWeight: 800, letterSpacing: -2, color: C.teal}}>Measured by evals.</div>
      </Reveal>
      <Reveal at={cue('outro', 'and honest')}>
        <div style={{fontSize: 56, fontWeight: 600, color: C.muted, marginTop: 18}}>Honest about what it can&apos;t prove yet.</div>
      </Reveal>
      <Reveal at={cue('outro', 'Thanks')}>
        <div style={{display: 'flex', gap: 16, marginTop: 70, fontFamily: FONT}}>
          <Chip color={C.blue}>README.md</Chip>
          <Chip color={C.blue}>ARCHITECTURE.md</Chip>
          <Chip color={C.blue}>TASK2.md</Chip>
          <Chip color={C.blue}>docs/APPENDIX.md</Chip>
        </div>
      </Reveal>
    </div>
  </SceneShell>
);

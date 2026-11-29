import type React from 'react';
import {Easing, interpolate, useCurrentFrame} from 'remotion';
import {Panel, Reveal, SceneShell} from '../components/Shell';
import {C, MONO, PAD_X} from '../theme';
import {cue} from '../timing';

const Stat: React.FC<{at: number; value: string; label: string; color: string}> = ({at, value, label, color}) => (
  <Reveal at={at} style={{flex: 1}}>
    <Panel style={{padding: '30px 30px', height: 220, boxSizing: 'border-box'}}>
      <div style={{fontFamily: MONO, fontSize: 52, fontWeight: 700, color, letterSpacing: -1, whiteSpace: 'nowrap'}}>{value}</div>
      <div style={{fontSize: 26, color: C.muted, marginTop: 14, lineHeight: 1.3}}>{label}</div>
    </Panel>
  </Reveal>
);

const Counter: React.FC<{at: number; to: number; prefix?: string; suffix?: string}> = ({at, to, prefix = '', suffix = ''}) => {
  const frame = useCurrentFrame();
  const v = interpolate(frame, [at, at + 40], [0, to], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: Easing.bezier(0.16, 1, 0.3, 1),
  });
  return (
    <span>
      {prefix}
      {Math.round(v).toLocaleString('en-US')}
      {suffix}
    </span>
  );
};

export const CostScene: React.FC = () => {
  const monthly = cue('cost', 'Fifty thousand');
  return (
    <SceneShell id="cost" title="Cost, latency and scale">
      <div style={{position: 'absolute', left: PAD_X, right: PAD_X, top: 272, display: 'flex', gap: 24}}>
        <Stat at={cue('cost', 'twenty-five hundred')} value="2.5k / 440" label="input / output tokens per model-backed query" color={C.blue} />
        <Stat at={cue('cost', 'five hundredths')} value="$0.0005" label="per query on gpt-6-luna" color={C.teal} />
        <Stat at={cue('cost', 'a median under')} value="2.9 s" label="median latency (p50)" color={C.violet} />
        <Stat at={cue('cost', 'Refusals before the model')} value="$0" label="pre-LLM refusals: no model call" color={C.amber} />
      </div>
      <Reveal at={monthly} style={{position: 'absolute', left: PAD_X, right: PAD_X, top: 530}}>
        <Panel accent={C.teal} style={{padding: '30px 40px', display: 'flex', alignItems: 'center', gap: 40}}>
          <div style={{fontFamily: MONO, fontSize: 74, fontWeight: 700, color: C.teal}}>
            <Counter at={monthly} to={26} prefix="≈ $" />
          </div>
          <div style={{fontSize: 32, lineHeight: 1.35}}>
            a month in tokens for <b><Counter at={monthly} to={50000} /></b> charts
            <div style={{fontSize: 25, color: C.muted, marginTop: 6}}>stateless queries → scale out horizontally; batch embeddings offline</div>
          </div>
        </Panel>
      </Reveal>
      <Reveal at={cue('cost', 'The real cost')} style={{position: 'absolute', left: PAD_X, right: PAD_X, top: 748}}>
        <div style={{fontSize: 40, fontWeight: 700, textAlign: 'center'}}>
          The real cost is <span style={{color: C.amber}}>human review</span>, not tokens.
        </div>
      </Reveal>
    </SceneShell>
  );
};

const Gate: React.FC<{at: number; children: React.ReactNode}> = ({at, children}) => {
  const frame = useCurrentFrame();
  const on = frame >= at + 10;
  return (
    <Reveal at={at} dy={12}>
      <div style={{display: 'flex', gap: 18, alignItems: 'center', fontSize: 30}}>
        <div
          style={{
            width: 34,
            height: 34,
            borderRadius: 9,
            border: `2px solid ${on ? C.amber : C.border}`,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            color: C.amber,
            fontSize: 22,
            flexShrink: 0,
          }}
        >
          {on ? '!' : ''}
        </div>
        <span>{children}</span>
      </div>
    </Reveal>
  );
};

export const DeployScene: React.FC = () => {
  const frame = useCurrentFrame();
  const stampAt = cue('deploy', 'No.');
  return (
    <SceneShell id="deploy" title="The deployment call">
      <div style={{position: 'absolute', left: PAD_X, top: 290, width: 560}}>
        <Reveal at={cue('deploy', 'Would I deploy')}>
          <div style={{fontSize: 48, fontWeight: 700, color: C.muted}}>Deploy as-is?</div>
        </Reveal>
        <div
          style={{
            marginTop: 30,
            display: 'inline-block',
            fontFamily: MONO,
            fontSize: 150,
            fontWeight: 700,
            color: C.red,
            border: `8px solid ${C.red}`,
            borderRadius: 24,
            padding: '0 40px',
            rotate: '-6deg',
            opacity: interpolate(frame, [stampAt, stampAt + 6], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'}),
            scale: interpolate(frame, [stampAt, stampAt + 10], [1.6, 1], {
              extrapolateLeft: 'clamp',
              extrapolateRight: 'clamp',
              easing: Easing.bezier(0.2, 1.4, 0.4, 1),
            }),
          }}
        >
          NO
        </div>
        <Reveal at={stampAt + 20}>
          <div style={{fontSize: 28, color: C.muted, marginTop: 40, lineHeight: 1.4}}>
            A strong demo, not a clinical system. Internal pilot on synthetic data behind access control: fine.
          </div>
        </Reveal>
      </div>
      <div style={{position: 'absolute', left: 820, right: PAD_X, top: 300}}>
        <Reveal at={cue('deploy', 'Before real data')}>
          <div style={{fontFamily: MONO, fontSize: 22, color: C.amber, letterSpacing: 2, marginBottom: 28}}>GATING REAL DATA</div>
        </Reveal>
        <div style={{display: 'flex', flexDirection: 'column', gap: 26}}>
          <Gate at={cue('deploy', 'BAA-covered')}>BAA-covered environment, encryption, audit logs</Gate>
          <Gate at={cue('deploy', 'clinical embeddings')}>clinical embeddings + chart-ID scoping</Gate>
          <Gate at={cue('deploy', 'authentication')}>authentication, roles, rate limiting</Gate>
          <Gate at={cue('deploy', 'coder-adjudicated')}>coder-adjudicated precision, recall, hallucination rate</Gate>
          <Gate at={cue('deploy', 'sign-off step')}>human sign-off enforced in code</Gate>
        </div>
        <Reveal at={cue('deploy', 'Both eval sets')}>
          <Panel accent={C.teal} style={{padding: '18px 26px', marginTop: 34}}>
            <div style={{fontSize: 27}}>
              <span style={{color: C.teal, fontWeight: 700}}>CI release gate:</span> main + held-out eval on every prompt, model or index change
            </div>
          </Panel>
        </Reveal>
      </div>
    </SceneShell>
  );
};

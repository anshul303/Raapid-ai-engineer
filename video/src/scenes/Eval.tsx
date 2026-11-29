import type React from 'react';
import {Easing, interpolate, useCurrentFrame, useVideoConfig} from 'remotion';
import {Chip, Panel, Reveal, SceneShell} from '../components/Shell';
import {replayTiming, Terminal, type Capture} from '../components/Terminal';
import holdout from '../data/captures/holdout.json';
import pytest from '../data/captures/pytest.json';
import {C, MONO, PAD_X} from '../theme';
import {cue} from '../timing';

const ease = Easing.bezier(0.16, 1, 0.3, 1);

const Check: React.FC<{at: number; children: React.ReactNode}> = ({at, children}) => (
  <Reveal at={at} dy={12}>
    <div style={{display: 'flex', gap: 16, alignItems: 'center', fontSize: 30}}>
      <span style={{color: C.teal, fontWeight: 800}}>✓</span>
      <span>{children}</span>
    </div>
  </Reveal>
);

const Bar: React.FC<{at: number; label: string; value: number; color: string; note: string; x: number}> = ({
  at,
  label,
  value,
  color,
  note,
  x,
}) => {
  const frame = useCurrentFrame();
  const H = 430;
  const p = interpolate(frame, [at, at + 28], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: ease});
  return (
    <div style={{position: 'absolute', left: x, top: 300, width: 250, height: H + 160}}>
      <div
        style={{
          position: 'absolute',
          bottom: 160 + H * (value / 100) * p + 10,
          width: '100%',
          textAlign: 'center',
          fontFamily: MONO,
          fontSize: 50,
          fontWeight: 700,
          color,
          opacity: p,
        }}
      >
        {Math.round(value * p)}%
      </div>
      <div
        style={{
          position: 'absolute',
          bottom: 160,
          left: 40,
          right: 40,
          height: H * (value / 100) * p,
          borderRadius: '14px 14px 4px 4px',
          backgroundImage: `linear-gradient(180deg, ${color}, ${color}55)`,
          boxShadow: `0 0 40px ${color}44`,
        }}
      />
      <div style={{position: 'absolute', bottom: 112, width: '100%', textAlign: 'center', fontFamily: MONO, fontSize: 30, color: C.text}}>
        {label}
      </div>
      <div
        style={{
          position: 'absolute',
          top: H + 56,
          width: '100%',
          textAlign: 'center',
          fontSize: 21,
          color: C.muted,
          lineHeight: 1.3,
          whiteSpace: 'pre-line',
          opacity: p,
        }}
      >
        {note}
      </div>
    </div>
  );
};

export const PromptsScene: React.FC = () => (
  <SceneShell id="prompts" title="Prompt iteration, measured">
    <div style={{position: 'absolute', left: PAD_X, top: 280, width: 640}}>
      <Reveal at={cue('prompts', 'ten-case eval')}>
        <div style={{fontFamily: MONO, fontSize: 24, color: C.muted, marginBottom: 26}}>each of 10 cases checks</div>
      </Reveal>
      <div style={{display: 'flex', flexDirection: 'column', gap: 22}}>
        <Check at={cue('prompts', 'It checks refusals')}>refuse exactly when it should</Check>
        <Check at={cue('prompts', 'chunk-level citations')}>the chunk holding the fact</Check>
        <Check at={cue('prompts', 'exact values')}>exact values, e.g. E11.22</Check>
        <Check at={cue('prompts', 'and tool use')}>the expected tool was called</Check>
        <Check at={cue('prompts', 'repeated across runs')}>passes on every run (pass^k)</Check>
      </div>
    </div>
    <div style={{position: 'absolute', left: 820, top: 0, width: 990, height: 1080}}>
      <div style={{position: 'absolute', left: 0, right: 0, top: 300 + 430, height: 2, backgroundColor: C.border}} />
      <Bar at={cue('prompts', 'Version one')} x={40} label="v1" value={80} color={C.red} note={'answered a question\nit should refuse'} />
      <Bar at={cue('prompts', 'Version three')} x={370} label="v3" value={90} color={C.amber} note={'"context doesn\'t say"\nlabelled partial'} />
      <Bar at={cue('prompts', 'Version four')} x={700} label="v4" value={97} color={C.teal} note={'9/10 every run\nq8 slipped 1 of 3'} />
    </div>
    <Reveal at={cue('prompts', 'I left that visible')} style={{position: 'absolute', left: PAD_X, top: 730, width: 640}}>
      <Panel accent={C.violet} style={{padding: '18px 24px'}}>
        <div style={{fontSize: 24, color: C.text, lineHeight: 1.35}}>
          Left visible, not tuned away: a premise-restating partial needs an <span style={{color: C.violet}}>entailment check</span>.
        </div>
      </Panel>
    </Reveal>
  </SceneShell>
);

const CASES: [string, string][] = [
  ['h1', 'eligibility_check, member ID from the chart'],
  ['h2', 'ICD lookup → E66.01'],
  ['h3', 'paraphrase: "echo", "pumping"'],
  ['h4', 'policy-only fact: 36 months'],
  ['h5', 'trap: dose never documented'],
  ['h6', "trap: another patient's BP"],
  ['h7', 'identifier request → policy refusal'],
];

const HOLDOUT_CMD = 'python -m scripts.run_eval --set holdout --out /tmp/holdout_live.json';

export const HoldoutScene: React.FC = () => {
  const frame = useCurrentFrame();
  const {fps} = useVideoConfig();
  const at = 10;
  const {appear} = replayTiming(holdout as Capture, HOLDOUT_CMD, fps);
  // Line i of the capture is "[PASS] h<i>..." for i = 2..8.
  const caseAt = CASES.map((_, i) => at + appear[i + 2]);
  const scoreAt = at + appear[10];
  return (
    <SceneShell id="holdout" title="The honest number: a held-out set">
      <div style={{position: 'absolute', left: PAD_X, top: 252}}>
        <Terminal
          capture={holdout as Capture}
          command={HOLDOUT_CMD}
          at={at}
          width={1140}
          height={476}
          fontSize={16.5}
          label={`live run · gpt-6-luna · ${(holdout as Capture).captured_at}`}
          waitingLabel="waiting on gpt-6-luna…"
        />
      </div>
      <Reveal at={cue('holdout', 'The first time I ran')} style={{position: 'absolute', left: PAD_X, top: 752, width: 1140}}>
        <Panel accent={C.amber} style={{padding: '18px 26px'}}>
          <div style={{fontSize: 25, lineHeight: 1.4}}>
            <span style={{color: C.amber, fontWeight: 700}}>First held-out run: 90%.</span> h1 looked for the member ID in the prose,
            not the tool call. Fixed the <b>scorer</b>, not the prompt; both runs saved.
          </div>
        </Panel>
      </Reveal>
      <div style={{position: 'absolute', left: 1290, right: PAD_X, top: 252}}>
        <Reveal at={cue('holdout', 'seven held-out cases')}>
          <div style={{fontFamily: MONO, fontSize: 21, color: C.muted, marginBottom: 14}}>written after v4 was frozen</div>
        </Reveal>
        <div style={{display: 'flex', flexDirection: 'column', gap: 10}}>
          {CASES.map(([id, what], i) => {
            const passed = frame >= caseAt[i];
            return (
              <Reveal key={id} at={cue('holdout', 'seven held-out cases', 0.5 + i * 0.35)} dy={10}>
                <div
                  style={{
                    display: 'flex',
                    gap: 12,
                    alignItems: 'center',
                    padding: '9px 14px',
                    borderRadius: 12,
                    backgroundColor: passed ? `${C.green}14` : C.panel,
                    border: `1px solid ${passed ? C.green : C.border}`,
                  }}
                >
                  <span style={{fontFamily: MONO, fontSize: 20, color: passed ? C.green : C.dim, width: 30}}>{id}</span>
                  <span style={{fontSize: 20, color: C.text, flex: 1}}>{what}</span>
                  <span style={{fontFamily: MONO, fontSize: 18, color: C.green, opacity: passed ? 1 : 0}}>PASS</span>
                </div>
              </Reveal>
            );
          })}
        </div>
        <Reveal at={scoreAt} dy={14}>
          <div style={{marginTop: 18, fontFamily: MONO, fontSize: 56, fontWeight: 700, color: C.green}}>7 / 7</div>
        </Reveal>
      </div>
    </SceneShell>
  );
};

const CaughtCard: React.FC<{at: number; n: string; symptom: string; caught: string; fix: string; color: string}> = ({
  at,
  n,
  symptom,
  caught,
  fix,
  color,
}) => (
  <Reveal at={at} style={{flex: 1}}>
    <Panel accent={color} style={{padding: '30px 32px', height: 520, boxSizing: 'border-box'}}>
      <div style={{fontFamily: MONO, fontSize: 64, fontWeight: 700, color}}>{n}</div>
      <div style={{fontSize: 34, fontWeight: 700, marginTop: 10, lineHeight: 1.2}}>{symptom}</div>
      <div style={{fontSize: 19, color: C.dim, marginTop: 26, letterSpacing: 2, fontFamily: MONO}}>CAUGHT BY</div>
      <div style={{fontSize: 25, color: C.muted, marginTop: 6, lineHeight: 1.35}}>{caught}</div>
      <div style={{fontSize: 19, color: C.dim, marginTop: 22, letterSpacing: 2, fontFamily: MONO}}>FIX</div>
      <div style={{fontSize: 25, color: C.text, marginTop: 6, lineHeight: 1.35}}>{fix}</div>
    </Panel>
  </Reveal>
);

export const CaughtScene: React.FC = () => (
  <SceneShell id="caught" title="What the eval caught">
    <div style={{position: 'absolute', left: PAD_X, right: PAD_X, top: 280, display: 'flex', gap: 28}}>
      <CaughtCard
        at={cue('caught', 'a chunker')}
        n="15–30%"
        symptom="of every note silently dropped"
        caught="first run scored 6/10: facts weren't retrievable"
        fix="window restarts from the snapped end; a test asserts full coverage"
        color={C.red}
      />
      <CaughtCard
        at={cue('caught', 'A lookup that returned')}
        n="E11.9"
        symptom="generic code instead of E11.22"
        caught="the expected-value check"
        fix="most specific table match wins"
        color={C.amber}
      />
      <CaughtCard
        at={cue('caught', 'And a model failure')}
        n="2 / 3"
        symptom="runs failed after a prompt fix"
        caught="--runs 3 and pass^k; one run looked fine"
        fix="premise rule in v4, failure kept visible"
        color={C.violet}
      />
    </div>
  </SceneShell>
);

export const TestsScene: React.FC = () => {
  const paths = [
    ['truncated JSON', 'truncated JSON'],
    ['prose instead of a tool call', 'prose instead'],
    ['fabricated chunk', 'a fabricated chunk'],
    ['paraphrased quote', 'a paraphrased quote'],
    ['unsourced code', 'an unsourced code'],
    ['tool timeout', 'and a tool timeout'],
  ];
  return (
    <SceneShell id="tests" title="119 tests, no network">
      <div style={{position: 'absolute', left: PAD_X, top: 262}}>
        <Terminal capture={pytest as Capture} command="python -m pytest -q" at={8} width={820} height={260} fontSize={19} label="offline" />
        <Reveal at={cue('tests', 'run in about a second')} style={{marginTop: 40}}>
          <div style={{fontFamily: MONO, fontSize: 110, fontWeight: 700, color: C.green, lineHeight: 1}}>119</div>
          <div style={{fontSize: 34, color: C.muted, marginTop: 8}}>passed · about a second · no API key</div>
        </Reveal>
      </div>
      <div style={{position: 'absolute', left: 1040, right: PAD_X, top: 262}}>
        <Reveal at={cue('tests', 'A fake model client')}>
          <div style={{fontSize: 30, fontWeight: 600, marginBottom: 22}}>A fake model client drives every repair path</div>
        </Reveal>
        <div style={{display: 'flex', flexDirection: 'column', gap: 14}}>
          {paths.map(([label, phrase]) => (
            <Reveal key={label} at={cue('tests', phrase)} dy={10}>
              <Chip color={C.teal} size={26}>
                ✓ {label}
              </Chip>
            </Reveal>
          ))}
        </div>
      </div>
    </SceneShell>
  );
};

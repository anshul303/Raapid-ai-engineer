import type React from 'react';
import {Easing, interpolate, useCurrentFrame} from 'remotion';
import {Reveal, SceneShell} from '../components/Shell';
import {C, MONO} from '../theme';
import {cue} from '../timing';

const W = 240;
const GAP = 52;
const X0 = 110;
const ROW_TOP = 380;
const ROW_H = 270;
const EXIT_TOP = 728;
const x = (i: number) => X0 + i * (W + GAP);

type NodeSpec = {title: string; lines: string[]; at: number; until: number; color?: string};

const Node: React.FC<{i: number; spec: NodeSpec; children?: React.ReactNode}> = ({i, spec, children}) => {
  const frame = useCurrentFrame();
  const active = frame >= spec.at && frame < spec.until;
  const color = spec.color ?? C.blue;
  return (
    <div
      style={{
        position: 'absolute',
        left: x(i),
        top: ROW_TOP,
        width: W,
        height: ROW_H,
        opacity: interpolate(frame, [spec.at, spec.at + 14], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'}),
        scale: interpolate(frame, [spec.at, spec.at + 18], [0.9, 1], {
          extrapolateLeft: 'clamp',
          extrapolateRight: 'clamp',
          easing: Easing.bezier(0.16, 1, 0.3, 1),
        }),
        borderRadius: 18,
        backgroundColor: active ? '#15203A' : C.panel,
        border: `2px solid ${active ? color : C.border}`,
        boxShadow: active ? `0 0 46px ${color}55` : 'none',
        padding: '22px 20px',
        boxSizing: 'border-box',
      }}
    >
      <div style={{fontSize: 25, fontWeight: 700, lineHeight: 1.15, color: C.text}}>{spec.title}</div>
      <div style={{marginTop: 12, display: 'flex', flexDirection: 'column', gap: 6}}>
        {spec.lines.map((l) => (
          <div key={l} style={{fontSize: 19, color: C.muted, lineHeight: 1.3}}>
            {l}
          </div>
        ))}
      </div>
      {children}
    </div>
  );
};

const Exit: React.FC<{i: number; status: string; note: string; at: number; color: string}> = ({i, status, note, at, color}) => {
  const frame = useCurrentFrame();
  const p = interpolate(frame, [at, at + 16], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  return (
    <>
      <div
        style={{
          position: 'absolute',
          left: x(i) + W / 2 - 1,
          top: ROW_TOP + ROW_H,
          width: 2,
          height: (EXIT_TOP - ROW_TOP - ROW_H) * p,
          backgroundColor: color,
        }}
      />
      <div
        style={{
          position: 'absolute',
          left: x(i) - 20,
          top: EXIT_TOP,
          width: W + 40,
          padding: '14px 6px',
          boxSizing: 'border-box',
          borderRadius: 14,
          textAlign: 'center',
          backgroundColor: `${color}14`,
          border: `1.5px solid ${color}`,
          opacity: interpolate(frame, [at + 8, at + 20], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'}),
        }}
      >
        <div style={{fontFamily: MONO, fontSize: 16, color, whiteSpace: 'nowrap'}}>{status}</div>
        <div style={{fontSize: 17, color: C.muted, marginTop: 6}}>{note}</div>
      </div>
    </>
  );
};

const Link: React.FC<{i: number; at: number}> = ({i, at}) => {
  const frame = useCurrentFrame();
  const p = interpolate(frame, [at - 10, at], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  const y = ROW_TOP + ROW_H / 2;
  const left = x(i) + W;
  return (
    <div style={{position: 'absolute', left, top: y - 1, width: (GAP - 8) * p, height: 2, backgroundColor: C.dim}}>
      <div
        style={{
          position: 'absolute',
          right: -8,
          top: -6,
          width: 0,
          height: 0,
          borderTop: '7px solid transparent',
          borderBottom: '7px solid transparent',
          borderLeft: `9px solid ${C.dim}`,
          opacity: p,
        }}
      />
    </div>
  );
};

const Tool: React.FC<{label: string; color: string}> = ({label, color}) => (
  <div
    style={{
      fontFamily: MONO,
      fontSize: 16,
      color,
      padding: '5px 8px',
      borderRadius: 8,
      border: `1px solid ${color}66`,
      backgroundColor: `${color}12`,
      textAlign: 'center',
    }}
  >
    {label}
  </div>
);

export const ArchitectureScene: React.FC = () => {
  const frame = useCurrentFrame();
  const t = {
    guard: cue('architecture', 'First, a guard'),
    guardExit: cue('architecture', 'is refused before'),
    retriever: cue('architecture', 'Next, an in-memory'),
    retrieverExit: cue('architecture', 'If nothing clears'),
    agent: cue('architecture', 'Otherwise the chunks'),
    tools: cue('architecture', 'three real Python tools'),
    submit: cue('architecture', 'must answer through'),
    gate: cue('architecture', 'Then a deterministic gate'),
    response: cue('architecture', 'every claim is grounded'),
    repair: cue('architecture', 'A failure goes back'),
    errors: cue('architecture', 'Every exit is a typed status'),
    human: cue('architecture', 'And the last step is human'),
  };
  const nodes: NodeSpec[] = [
    {title: 'Identifier guard', lines: ['SSN · address · DOB', 'phone · email', 'in code, before retrieval'], at: t.guard, until: t.retriever},
    {title: 'TF-IDF retriever', lines: ['in-memory', 'patient-scoped', 'top-6 · ≤3 per doc'], at: t.retriever, until: t.agent},
    {title: 'Agent loop', lines: ['gpt-6-luna'], at: t.agent, until: t.gate},
    {title: 'Answer gate', lines: ['parse → Pydantic', '→ grounding', 'quotes · codes · numbers'], at: t.gate, until: t.response},
    {title: 'QueryResponse', lines: ['validated JSON', 'citations · status', 'confidence · gaps'], at: t.response, until: t.human, color: C.green},
    {title: 'Coder signs off', lines: ['outputs are', 'suggestions only'], at: t.human, until: 99999, color: C.green},
  ];
  const repairP = interpolate(frame, [t.repair, t.repair + 20], [0, 1], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'});
  const midA = x(2) + W / 2;
  const midG = x(3) + W / 2;
  return (
    <SceneShell id="architecture" title="One request, left to right">
      <Reveal at={8} style={{position: 'absolute', left: 110, top: 318}}>
        <div style={{fontFamily: MONO, fontSize: 20, color: C.muted}}>query →</div>
      </Reveal>
      {nodes.map((n, i) => (i > 0 ? <Link key={`l${i}`} i={i - 1} at={n.at} /> : null))}
      <Node i={0} spec={nodes[0]} />
      <Node i={1} spec={nodes[1]} />
      <Node i={2} spec={nodes[2]}>
        <div style={{display: 'flex', flexDirection: 'column', gap: 6, marginTop: 10}}>
          <Reveal at={t.tools} dy={8} dur={12}>
            <div style={{display: 'flex', flexDirection: 'column', gap: 6}}>
              <Tool label="icd10_lookup" color={C.blue} />
              <Tool label="eligibility_check" color={C.blue} />
              <Tool label="calculator" color={C.blue} />
            </div>
          </Reveal>
          <Reveal at={t.submit} dy={8} dur={12}>
            <Tool label="submit_answer" color={C.green} />
          </Reveal>
        </div>
      </Node>
      <Node i={3} spec={nodes[3]} />
      <Node i={4} spec={nodes[4]} />
      <Node i={5} spec={nodes[5]} />

      {/* Repair loop: gate -> agent, drawn above the row */}
      <svg style={{position: 'absolute', left: 0, top: 0, width: 1920, height: 1080, pointerEvents: 'none'}}>
        <path
          d={`M ${midG} ${ROW_TOP} V ${ROW_TOP - 40} H ${midA} V ${ROW_TOP - 4}`}
          fill="none"
          stroke={C.violet}
          strokeWidth={2.5}
          strokeDasharray={400}
          strokeDashoffset={400 * (1 - repairP)}
        />
        <path
          d={`M ${midA - 8} ${ROW_TOP - 14} L ${midA} ${ROW_TOP - 2} L ${midA + 8} ${ROW_TOP - 14}`}
          fill="none"
          stroke={C.violet}
          strokeWidth={2.5}
          opacity={repairP}
        />
      </svg>
      <div
        style={{
          position: 'absolute',
          left: midA,
          width: midG - midA,
          top: ROW_TOP - 78,
          textAlign: 'center',
          fontFamily: MONO,
          fontSize: 19,
          color: C.violet,
          opacity: repairP,
        }}
      >
        repair ≤ 2×
      </div>

      <Exit i={0} status="refused_out_of_scope" note="nothing read" at={t.guardExit} color={C.amber} />
      <Exit i={1} status="refused_insufficient_context" note="no LLM call" at={t.retrieverExit} color={C.amber} />
      <Exit i={2} status="error_llm_unavailable" note="after backoff" at={t.errors} color={C.red} />
      <Exit i={3} status="error_invalid_output" note="never a bad record" at={t.errors + 8} color={C.red} />
    </SceneShell>
  );
};

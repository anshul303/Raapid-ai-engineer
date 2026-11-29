import type React from 'react';
import {useCurrentFrame} from 'remotion';
import {Panel, Reveal, SceneShell} from '../components/Shell';
import chunkData from '../data/chunks_policy.json';
import {C, MONO, PAD_X} from '../theme';
import {cue} from '../timing';

const COLORS = [C.teal, C.violet, C.pink];

type Seg = {text: string; covers: number[]};

// Split the document at every chunk edge, recording which chunks cover each piece.
const segments = (): Seg[] => {
  const {text, chunks} = chunkData;
  const edges = Array.from(new Set([0, text.length, ...chunks.flatMap((c) => [c.start, c.end])])).sort((a, b) => a - b);
  const out: Seg[] = [];
  for (let k = 0; k < edges.length - 1; k++) {
    const [a, b] = [edges[k], edges[k + 1]];
    out.push({
      text: text.slice(a, b),
      covers: chunks.map((c, i) => (c.start <= a && b <= c.end ? i : -1)).filter((i) => i >= 0),
    });
  }
  return out;
};

const Fact: React.FC<{at: number; big: string; small: string; color: string}> = ({at, big, small, color}) => (
  <Reveal at={at}>
    <Panel style={{padding: '22px 28px'}}>
      <div style={{fontFamily: MONO, fontSize: 34, fontWeight: 700, color}}>{big}</div>
      <div style={{fontSize: 24, color: C.muted, marginTop: 6}}>{small}</div>
    </Panel>
  </Reveal>
);

export const ChunkingScene: React.FC = () => {
  const frame = useCurrentFrame();
  const chunkAt = [
    cue('chunking', 'Each chunk is a window'),
    cue('chunking', 'Each chunk is a window', 1.2),
    cue('chunking', 'Each chunk is a window', 2.4),
  ];
  const overlapAt = cue('chunking', 'you can see the overlap');
  const pulse = frame >= overlapAt ? 0.26 + 0.1 * Math.sin((frame - overlapAt) / 5) : 0;

  return (
    <SceneShell id="chunking" title="Small, overlapping, boundary-snapped chunks">
      <div style={{position: 'absolute', left: PAD_X, top: 262, width: 1080}}>
        <Panel style={{padding: '22px 30px'}}>
          <div style={{display: 'flex', justifyContent: 'space-between', fontSize: 20, color: C.muted, marginBottom: 12}}>
            <span style={{fontFamily: MONO}}>{chunkData.document_id}.txt</span>
            <span style={{display: 'flex', gap: 18}}>
              {chunkData.chunks.map((c, i) => (
                <span key={c.id} style={{color: COLORS[i], opacity: frame >= chunkAt[i] ? 1 : 0.25, fontFamily: MONO}}>
                  ::{i} {c.end - c.start}ch
                </span>
              ))}
              <span style={{color: C.amber, opacity: frame >= overlapAt ? 1 : 0.25, fontFamily: MONO}}>overlap</span>
            </span>
          </div>
          <div style={{fontFamily: MONO, fontSize: 16.5, lineHeight: 1.5, color: C.dim, whiteSpace: 'pre-wrap'}}>
            {segments().map((s, k) => {
              const shown = s.covers.filter((i) => frame >= chunkAt[i]);
              const overlap = s.covers.length > 1 && frame >= overlapAt;
              const color = overlap ? C.amber : shown.length ? COLORS[shown[shown.length - 1]] : undefined;
              const alpha = overlap ? pulse : shown.length ? 0.2 : 0;
              return (
                <span
                  key={k}
                  style={{
                    color: overlap ? '#FDE7B0' : shown.length ? C.text : C.dim,
                    backgroundColor: color ? `${color}${Math.round(alpha * 255).toString(16).padStart(2, '0')}` : undefined,
                    borderBottom: overlap ? `2px solid ${C.amber}` : undefined,
                  }}
                >
                  {s.text}
                </span>
              );
            })}
          </div>
        </Panel>
      </div>
      <div style={{position: 'absolute', left: 1240, right: PAD_X, top: 262, display: 'flex', flexDirection: 'column', gap: 18}}>
        <Fact at={chunkAt[0]} big="≤ 600 chars" small="window per chunk" color={C.teal} />
        <Fact at={cue('chunking', 'a hundred and twenty')} big="120 chars" small="overlap (20%)" color={C.amber} />
        <Fact at={cue('chunking', 'snapped back')} big="¶ → . → word" small="edges snap to boundaries" color={C.violet} />
        <Fact at={cue('chunking', 'Small chunks keep')} big="~1 fact / chunk" small="keeps TF-IDF precise" color={C.blue} />
        <Fact at={cue('chunking', 'for documents bigger')} big="k × chunk" small="prompt size, not doc length" color={C.green} />
      </div>
    </SceneShell>
  );
};

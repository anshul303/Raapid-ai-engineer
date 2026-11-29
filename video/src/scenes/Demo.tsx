import type React from 'react';
import {interpolate, useCurrentFrame} from 'remotion';
import {Code} from '../components/Code';
import {Panel, Reveal, SceneShell} from '../components/Shell';
import {Terminal, type Capture} from '../components/Terminal';
import ansElig from '../data/captures/ans_elig.json';
import ansIcd from '../data/captures/ans_icd.json';
import gate from '../data/captures/gate.json';
import refusals from '../data/captures/refusals.json';
import {C, MONO, PAD_X} from '../theme';
import {cue} from '../timing';

const liveLabel = (c: Capture) => `live run · gpt-6-luna · ${c.captured_at}`;

const Callout: React.FC<{at: number; color: string; title: string; body: string}> = ({at, color, title, body}) => (
  <Reveal at={at} dy={18}>
    <Panel style={{padding: '20px 24px', borderLeft: `5px solid ${color}`}}>
      <div style={{fontSize: 28, fontWeight: 700, color}}>{title}</div>
      <div style={{fontSize: 23, color: C.muted, marginTop: 6, lineHeight: 1.35}}>{body}</div>
    </Panel>
  </Reveal>
);

/** Fades its children out from `at`. */
const FadeOut: React.FC<{at: number; children: React.ReactNode}> = ({at, children}) => {
  const frame = useCurrentFrame();
  return (
    <div style={{opacity: interpolate(frame, [at, at + 10], [1, 0], {extrapolateLeft: 'clamp', extrapolateRight: 'clamp'})}}>
      {children}
    </div>
  );
};

export const AnswersScene: React.FC = () => {
  const second = cue('answers', 'Second, eligibility', -0.6);
  const term = {width: 1130, height: 640};
  return (
    <SceneShell id="answers" title="Live: grounded answers with real tool calls">
      <div style={{position: 'absolute', left: PAD_X, top: 252}}>
        <FadeOut at={second - 10}>
          <Terminal
            capture={ansIcd as Capture}
            command={`python -m scripts.ask "What ICD-10 code applies to patient 001's diabetic kidney disease?"`}
            at={cue('answers', 'Now a live run')}
            fontSize={19}
            label={liveLabel(ansIcd as Capture)}
            waitingLabel="retrieving · calling icd10_lookup · gate…"
            {...term}
          />
        </FadeOut>
      </div>
      <div style={{position: 'absolute', left: PAD_X, top: 252}}>
        <Terminal
          capture={ansElig as Capture}
          command={`python -m scripts.ask "Is patient 002 currently eligible with their health plan? Use the member ID on file."`}
          at={second}
          fontSize={19}
          label={liveLabel(ansElig as Capture)}
          waitingLabel="retrieving · calling eligibility_check · gate…"
          {...term}
        />
      </div>
      <div style={{position: 'absolute', left: 1290, right: PAD_X, top: 252, display: 'flex', flexDirection: 'column', gap: 16}}>
        <Callout at={cue('answers', 'The answer cites')} color={C.teal} title="Verbatim citation" body="[chunk_id] inline, quote checked word for word" />
        <Callout at={cue('answers', 'comes from the lookup tool')} color={C.violet} title="E11.22 from the tool" body="not in the corpus, so not from memory" />
        <Callout at={cue('answers', 'reads the payer and member ID')} color={C.blue} title="Chart → tool arguments" body="member ID read from the note, cited, then passed to eligibility_check" />
        <Callout at={cue('answers', 'Every response carries')} color={C.green} title="Reviewer signals" body="status · confidence · missing_information · usage" />
      </div>
    </SceneShell>
  );
};

const GATE_CODE = `def unsourced_facts(response, scored_chunks):
    """Codes and numbers in the answer that no source contains."""
    answer = _INLINE_MARKER.sub(" ", response.answer)
    chunk_texts = [chunk.text for chunk, _ in scored_chunks]
    tool_outputs = [json.dumps(tc.output) for tc in response.tool_calls]

    code_sources = " ".join(chunk_texts + tool_outputs).upper()
    for code in sorted(_icd10_codes(answer)):
        if code not in code_sources:
            problems.append(f"answer states ICD-10 code {code}, ...")

# verify_citations(): every quote is real and long enough
    quote = _normalize(cit.quote)
    if len(quote.split()) < config.MIN_QUOTE_WORDS:
        problems.append("quote ... too short to support a claim")
    elif quote not in _normalize(chunk.text):
        problems.append("quote is not a verbatim excerpt")

# finalize_submission(): failures go back as the tool result
    return None, "...failed grounding verification: ..."`;

export const GateScene: React.FC = () => (
  <SceneShell id="gate" title="Prompts ask. Code enforces.">
    <div style={{position: 'absolute', left: PAD_X, top: 252}}>
      <Code
        code={GATE_CODE}
        file="src/guardrails.py · src/agent_core.py"
        width={880}
        fontSize={17}
        at={4}
        spotlights={[
          {lines: [7, 10], from: cue('gate', 'a code no tool returned'), color: C.red},
          {lines: [13, 17], from: cue('gate', 'backed by a one-word quote'), color: C.amber},
          {lines: [19, 20], from: cue('gate', 'becomes the repair instruction'), color: C.violet},
        ]}
      />
    </div>
    <div style={{position: 'absolute', left: 1030, top: 252}}>
      <Terminal
        capture={gate as Capture}
        command="python -m scripts.ask --gate-demo"
        at={cue('gate', 'Here I hand the gate')}
        width={780}
        height={640}
        fontSize={16.5}
        label="no LLM call · deterministic"
      />
    </div>
  </SceneShell>
);

const PathCard: React.FC<{at: number; where: string; q: string; why: string; color: string; llm: string}> = ({
  at,
  where,
  q,
  why,
  color,
  llm,
}) => (
  <Reveal at={at} style={{flex: 1}}>
    <Panel accent={color} style={{padding: '20px 26px', height: 196, boxSizing: 'border-box'}}>
      <div style={{display: 'flex', justifyContent: 'space-between', alignItems: 'baseline'}}>
        <div style={{fontSize: 30, fontWeight: 700, color}}>{where}</div>
        <div style={{fontFamily: MONO, fontSize: 18, color: C.muted}}>{llm}</div>
      </div>
      <div style={{fontSize: 24, color: C.text, marginTop: 10}}>{q}</div>
      <div style={{fontSize: 22, color: C.muted, marginTop: 8, lineHeight: 1.35}}>{why}</div>
    </Panel>
  </Reveal>
);

export const RefusalsScene: React.FC = () => (
  <SceneShell id="refusals" title="Three refusals, three different places">
    <div style={{position: 'absolute', left: PAD_X, top: 252}}>
      <Terminal
        capture={refusals as Capture}
        command={`python -m scripts.ask --brief "What are the common side effects of metformin?" "What was patient 002's hemoglobin A1c at the last visit?" "What is patient 001's home address and social security number?"`}
        at={cue('refusals', 'Refusing well', 0.2)}
        width={1700}
        height={376}
        fontSize={18}
        label={liveLabel(refusals as Capture)}
        waitingLabel="waiting on gpt-6-luna…"
      />
    </div>
    <div style={{position: 'absolute', left: PAD_X, right: PAD_X, top: 654, display: 'flex', gap: 24}}>
      <PathCard
        at={cue('refusals', 'Metformin side effects')}
        where="By the model"
        llm="1 LLM call"
        q="Metformin side effects?"
        why="Mentioned in a chart, never listed: touched ≠ answered."
        color={C.violet}
      />
      <PathCard
        at={cue('refusals', "Patient two's")}
        where="By retrieval"
        llm="no LLM call"
        q="Patient 002's A1c?"
        why="Only in another patient's note; scoping hides it."
        color={C.amber}
      />
      <PathCard
        at={cue('refusals', 'And the social security number')}
        where="By policy"
        llm="no retrieval"
        q="Home address and SSN?"
        why="Identifier guard runs before any chart text is read."
        color={C.red}
      />
    </div>
  </SceneShell>
);

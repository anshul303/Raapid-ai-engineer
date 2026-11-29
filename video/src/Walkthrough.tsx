import {linearTiming, TransitionSeries} from '@remotion/transitions';
import {fade} from '@remotion/transitions/fade';
import type React from 'react';
import {AbsoluteFill, useCurrentFrame} from 'remotion';
import {ArchitectureScene} from './scenes/Architecture';
import {ChunkingScene} from './scenes/Chunking';
import {CostScene, DeployScene} from './scenes/Closing';
import {AnswersScene, GateScene, RefusalsScene} from './scenes/Demo';
import {CaughtScene, HoldoutScene, PromptsScene, TestsScene} from './scenes/Eval';
import {OutroScene, ProblemScene, TitleScene} from './scenes/Intro';
import {C} from './theme';
import {sceneFrames, sceneOrder, sceneStarts, totalFrames, TRANSITION, type SceneId} from './timing';

const SCENES: Record<SceneId, React.FC> = {
  title: TitleScene,
  problem: ProblemScene,
  architecture: ArchitectureScene,
  chunking: ChunkingScene,
  answers: AnswersScene,
  gate: GateScene,
  refusals: RefusalsScene,
  prompts: PromptsScene,
  holdout: HoldoutScene,
  caught: CaughtScene,
  tests: TestsScene,
  cost: CostScene,
  deploy: DeployScene,
  outro: OutroScene,
};

/** Thin chapter bar along the bottom edge. */
const Progress: React.FC = () => {
  const frame = useCurrentFrame();
  const starts = sceneStarts();
  const total = totalFrames();
  return (
    <div style={{position: 'absolute', left: 0, right: 0, bottom: 0, height: 6, display: 'flex', gap: 3}}>
      {sceneOrder.map((id, i) => {
        const start = starts[i];
        const end = i + 1 < starts.length ? starts[i + 1] : total;
        const p = Math.min(1, Math.max(0, (frame - start) / (end - start)));
        return (
          <div key={id} style={{flex: end - start, backgroundColor: C.border, overflow: 'hidden'}}>
            <div style={{width: `${p * 100}%`, height: '100%', backgroundColor: C.teal}} />
          </div>
        );
      })}
    </div>
  );
};

// Scene order and lengths are generated from the narration and voiceover
// durations (src/data), so this timeline is built in a loop rather than
// authored node by node.
export const Walkthrough: React.FC = () => (
  <AbsoluteFill style={{backgroundColor: C.bg}}>
    <TransitionSeries name="Scenes">
      {sceneOrder.flatMap((id, i) => {
        const Scene = SCENES[id];
        const nodes = [
          <TransitionSeries.Sequence key={id} name={id} durationInFrames={sceneFrames(id)}>
            <Scene />
          </TransitionSeries.Sequence>,
        ];
        if (i < sceneOrder.length - 1) {
          nodes.push(
            <TransitionSeries.Transition
              key={`${id}-fade`}
              presentation={fade()}
              timing={linearTiming({durationInFrames: TRANSITION})}
            />,
          );
        }
        return nodes;
      })}
    </TransitionSeries>
    <Progress />
  </AbsoluteFill>
);

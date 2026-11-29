import {Composition, Folder} from 'remotion';
import {ArchitectureScene} from './scenes/Architecture';
import {ChunkingScene} from './scenes/Chunking';
import {AnswersScene, GateScene, RefusalsScene} from './scenes/Demo';
import {HoldoutScene} from './scenes/Eval';
import {sceneFrames, totalFrames} from './timing';
import {Walkthrough} from './Walkthrough';

export const RemotionRoot: React.FC = () => (
  <>
    <Composition
      id="Walkthrough"
      component={Walkthrough}
      durationInFrames={totalFrames()}
      fps={30}
      width={1920}
      height={1080}
    />
    <Folder name="Scenes">
      <Composition id="Architecture" component={ArchitectureScene} durationInFrames={sceneFrames('architecture')} fps={30} width={1920} height={1080} />
      <Composition id="Chunking" component={ChunkingScene} durationInFrames={sceneFrames('chunking')} fps={30} width={1920} height={1080} />
      <Composition id="Answers" component={AnswersScene} durationInFrames={sceneFrames('answers')} fps={30} width={1920} height={1080} />
      <Composition id="Gate" component={GateScene} durationInFrames={sceneFrames('gate')} fps={30} width={1920} height={1080} />
      <Composition id="Refusals" component={RefusalsScene} durationInFrames={sceneFrames('refusals')} fps={30} width={1920} height={1080} />
      <Composition id="Holdout" component={HoldoutScene} durationInFrames={sceneFrames('holdout')} fps={30} width={1920} height={1080} />
    </Folder>
  </>
);

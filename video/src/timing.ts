import narration from './data/narration.json';
import voDurations from './data/vo-durations.json';

// Scene lengths come from the voiceover (scripts/voiceover.mjs writes
// vo-durations.json), so re-recording the narration re-times the video.
export const FPS = 30;
export const LEAD = 0.5; // seconds of picture before the voice starts
export const TAIL = 1.0; // seconds after it ends
export const TRANSITION = 15; // frames of crossfade between scenes

export type SceneId =
  | 'title'
  | 'problem'
  | 'architecture'
  | 'chunking'
  | 'answers'
  | 'gate'
  | 'refusals'
  | 'prompts'
  | 'holdout'
  | 'caught'
  | 'tests'
  | 'cost'
  | 'deploy'
  | 'outro';

type Narration = {id: string; chapter: string; text: string};
const SCENES = narration as Narration[];
const DUR = voDurations as Record<string, number>;

// Visual minimums where the picture needs longer than the voice.
const MIN_SECONDS: Partial<Record<SceneId, number>> = {
  holdout: 30,
};

export const sceneOrder = SCENES.map((s) => s.id as SceneId);

export const narrationFor = (id: SceneId): Narration => {
  const n = SCENES.find((s) => s.id === id);
  if (!n) throw new Error(`no narration for ${id}`);
  return n;
};

export const voSeconds = (id: SceneId): number => DUR[id] ?? 5;

export const sceneFrames = (id: SceneId): number =>
  Math.ceil(Math.max(voSeconds(id) + LEAD + TAIL, MIN_SECONDS[id] ?? 0) * FPS);

export const totalFrames = (): number =>
  sceneOrder.reduce((sum, id) => sum + sceneFrames(id), 0) - TRANSITION * (sceneOrder.length - 1);

export const sceneStarts = (): number[] => {
  const starts: number[] = [];
  let t = 0;
  for (const id of sceneOrder) {
    starts.push(t);
    t += sceneFrames(id) - TRANSITION;
  }
  return starts;
};

/**
 * Frame (within the scene) at which `phrase` is spoken, estimated from its
 * character position in the narration. Speech rate is close to uniform, so
 * this keeps reveals in step with the voice without word-level timestamps.
 */
export const cue = (id: SceneId, phrase: string, offsetSeconds = 0): number => {
  const {text} = narrationFor(id);
  const idx = text.indexOf(phrase);
  if (idx === -1) throw new Error(`cue "${phrase}" not found in ${id}`);
  return Math.round((LEAD + voSeconds(id) * (idx / text.length) + offsetSeconds) * FPS);
};

const MAX_CAPTION = 96;

// Long sentences are split at the clause boundary nearest their middle, so
// a caption stays on one line without leaving a two-word fragment.
const splitLong = (sentence: string): string[] => {
  if (sentence.length <= MAX_CAPTION) return [sentence];
  const cuts = [...sentence.matchAll(/[,:;]\s+/g)]
    .map((m) => (m.index ?? 0) + m[0].length)
    .filter((c) => c >= 25 && sentence.trimEnd().length - c >= 25);
  if (!cuts.length) return [sentence];
  const mid = sentence.length / 2;
  const cut = cuts.reduce((best, c) => (Math.abs(c - mid) < Math.abs(best - mid) ? c : best));
  return [...splitLong(sentence.slice(0, cut)), ...splitLong(sentence.slice(cut))];
};

/** Caption windows: each sentence gets time proportional to its length. */
export const captionWindows = (id: SceneId) => {
  const {text} = narrationFor(id);
  const sentences = (text.match(/.+?[.!?]+["']?(?=\s|$)\s*/g) ?? [text]).flatMap(splitLong);
  const total = sentences.reduce((n, s) => n + s.length, 0);
  let acc = 0;
  return sentences.map((s) => {
    const start = LEAD + voSeconds(id) * (acc / total);
    acc += s.length;
    const end = LEAD + voSeconds(id) * (acc / total);
    return {text: s.trim(), start: Math.round(start * FPS), end: Math.round(end * FPS)};
  });
};

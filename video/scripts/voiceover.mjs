// Generates a scratch voiceover per scene with the macOS `say` voice, and
// writes src/data/vo-durations.json, which sets each scene's length.
//
// To use your own voice instead: record one file per scene id (e.g.
// public/vo/architecture.m4a), then run `node scripts/voiceover.mjs --measure`
// to re-read the durations. Scene lengths follow the audio either way.
//
//   node scripts/voiceover.mjs            # synthesize + measure
//   node scripts/voiceover.mjs --measure  # only measure existing files
//   VOICE=Daniel RATE=175 node scripts/voiceover.mjs
import {execFileSync} from 'node:child_process';
import {existsSync, mkdirSync, readFileSync, rmSync, writeFileSync} from 'node:fs';
import path from 'node:path';

const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..');
const narration = JSON.parse(readFileSync(path.join(root, 'src/data/narration.json'), 'utf8'));
const outDir = path.join(root, 'public/vo');
mkdirSync(outDir, {recursive: true});

const voice = process.env.VOICE ?? 'Samantha';
const rate = process.env.RATE ?? '178';
const measureOnly = process.argv.includes('--measure');

// Captions show the written form; the synthetic voice needs a few spelled out.
const SPOKEN = [
  [/E11\.22/g, 'E eleven point two two'],
  [/TF-IDF/g, 'T F I D F'],
  [/\bA1c\b/g, 'A one C'],
  [/\bBAA\b/g, 'B A A'],
  [/\bJSON\b/g, 'jason'],
  [/\bCI\b/g, 'C I'],
  [/\bID\b/g, 'I D'],
  [/RAAPID/g, 'Rapid'],
];
const spoken = (text) => SPOKEN.reduce((t, [re, s]) => t.replace(re, s), text);

const durations = {};
for (const scene of narration) {
  const file = path.join(outDir, `${scene.id}.m4a`);
  if (!measureOnly) {
    const aiff = path.join(outDir, `${scene.id}.aiff`);
    execFileSync('say', ['-v', voice, '-r', rate, '-o', aiff, spoken(scene.text)]);
    execFileSync('afconvert', ['-f', 'm4af', '-d', 'aac', aiff, file]);
    rmSync(aiff);
  }
  if (!existsSync(file)) throw new Error(`missing ${file}`);
  const info = execFileSync('afinfo', [file], {encoding: 'utf8'});
  const seconds = Number(/estimated duration: ([\d.]+)/.exec(info)[1]);
  durations[scene.id] = Math.round(seconds * 100) / 100;
  console.log(`${scene.id.padEnd(14)} ${seconds.toFixed(1)}s`);
}
writeFileSync(path.join(root, 'src/data/vo-durations.json'), JSON.stringify(durations, null, 2) + '\n');
const total = Object.values(durations).reduce((a, b) => a + b, 0);
console.log(`total narration ${(total / 60).toFixed(1)} min`);

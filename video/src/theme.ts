import {loadFont as loadInter} from '@remotion/google-fonts/Inter';
import {loadFont as loadMono} from '@remotion/google-fonts/JetBrainsMono';

const inter = loadInter('normal', {weights: ['400', '500', '600', '700', '800'], subsets: ['latin']});
const mono = loadMono('normal', {weights: ['400', '500', '700'], subsets: ['latin']});

export const FONT = inter.fontFamily;
export const MONO = mono.fontFamily;

export const C = {
  bg: '#070B16',
  panel: '#0E1526',
  panelHi: '#131C31',
  border: '#22304D',
  text: '#E8ECF4',
  muted: '#93A0B8',
  dim: '#5D6A84',
  teal: '#2DD4BF',
  blue: '#60A5FA',
  violet: '#A78BFA',
  amber: '#FBBF24',
  red: '#F87171',
  green: '#34D399',
  pink: '#F472B6',
};

// Safe area for 1920x1080.
export const PAD_X = 110;
export const CONTENT_TOP = 250;
export const CONTENT_BOTTOM = 900;

import type { PianoKeyDef } from '../types/piano';

/**
 * Exact 25-key compact A4 piano geometry (F3–F5, MIDI 53..77) derived from
 * HACKA_2/piano_geometry.py (`pian_a4_compact.pdf`).
 *
 * Physical A4 sheet reference (mm):
 *   PAGE: 297 x 210, DOT_MARGIN: 16 -> 4-dot CANVAS: 265 x 178
 *   WHITE_KEY: 16.8 x 118.0 (15 white keys = 252.0 mm wide)
 *   BLACK_KEY: 12.0 x 73.0 (10 black keys centered on white-key boundaries)
 */

export const MIDI_MIN = 53; // F3
export const MIDI_MAX = 77; // F5
export const WHITE_KEY_COUNT = 15;

export const BLACK_TO_WHITE_W_RATIO = 12.0 / 16.8; // 0.7142857...
export const BLACK_TO_WHITE_H_RATIO = 73.0 / 118.0; // 0.6186440...

/** Canonical 4-dot normalized A4 canvas metrics from HACKA_2/piano_geometry.py. */
export const A4_CANVAS_W_MM = 265.0;
export const A4_CANVAS_H_MM = 178.0;
export const A4_PIANO_BOUNDS = {
  u0: 6.5 / A4_CANVAS_W_MM,
  v0: 30.0 / A4_CANVAS_H_MM,
  u1: 258.5 / A4_CANVAS_W_MM,
  v1: 148.0 / A4_CANVAS_H_MM,
} as const;

const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'] as const;
const WHITE_SEMITONES = [0, 2, 4, 5, 7, 9, 11] as const;
const BLACK_AFTER_SCALE_DEG = new Set<number>([0, 1, 3, 4, 5]); // C, D, F, G, A

/**
 * Ergonomic 2-row QWERTY mapping covering all 25 keys (F3–F5) with zero conflict
 * with Space (Play/Pause) or R (Restart):
 *   Lower register F3–E4: white keys Z X C V B N M, black keys S D F H J
 *   Upper register F4–F5: white keys T Y U I O P [ ], black keys 6 7 8 0 -
 */
const MIDI_TO_PC_KEY: Record<number, string> = {
  53: 'z', // F3
  54: 's', // F#3
  55: 'x', // G3
  56: 'd', // G#3
  57: 'c', // A3
  58: 'f', // A#3
  59: 'v', // B3
  60: 'b', // C4 (Middle C)
  61: 'h', // C#4
  62: 'n', // D4
  63: 'j', // D#4
  64: 'm', // E4
  65: 't', // F4
  66: '6', // F#4
  67: 'y', // G4
  68: '7', // G#4
  69: 'u', // A4
  70: '8', // A#4
  71: 'i', // B4
  72: 'o', // C5
  73: '0', // C#5
  74: 'p', // D5
  75: '-', // D#5
  76: '[', // E5
  77: ']', // F5
};

/** Format any MIDI note number as scientific pitch notation (e.g. 60 -> "C4"). */
export function midiToNoteName(midi: number): string {
  const safeMidi = Math.round(midi);
  const semitone = ((safeMidi % 12) + 12) % 12;
  const octave = Math.floor(safeMidi / 12) - 1;
  return `${NOTE_NAMES[semitone]}${octave}`;
}

function buildCompactA4Keys(): PianoKeyDef[] {
  const startWhiteIdx = 3; // F is index 3 in C-D-E-F-G-A-B
  const startOctave = 3;
  const whiteWidthNorm = 1 / WHITE_KEY_COUNT;
  const blackWidthNorm = whiteWidthNorm * BLACK_TO_WHITE_W_RATIO;
  const halfBlackW = blackWidthNorm / 2;

  const keys: PianoKeyDef[] = [];

  for (let i = 0; i < WHITE_KEY_COUNT; i++) {
    const wAbs = startWhiteIdx + i;
    const octave = startOctave + Math.floor(wAbs / 7);
    const scaleDeg = wAbs % 7;
    const semitone = WHITE_SEMITONES[scaleDeg];
    const midi = 12 * (octave + 1) + semitone;

    const x0 = i * whiteWidthNorm;
    const x1 = x0 + whiteWidthNorm;
    const pcKeyLower = MIDI_TO_PC_KEY[midi];

    keys.push({
      midi,
      noteName: midiToNoteName(midi),
      octave,
      isBlack: false,
      whiteIndex: i,
      xNorm: x0,
      widthNorm: whiteWidthNorm,
      heightNorm: 1,
      pcKey: pcKeyLower ? pcKeyLower.toUpperCase() : undefined,
    });

    // Black key centered on the boundary x1 between white key i and i+1
    if (i < WHITE_KEY_COUNT - 1 && BLACK_AFTER_SCALE_DEG.has(scaleDeg)) {
      const blackMidi = midi + 1;
      const blackPcLower = MIDI_TO_PC_KEY[blackMidi];
      keys.push({
        midi: blackMidi,
        noteName: midiToNoteName(blackMidi),
        octave,
        isBlack: true,
        whiteIndex: i,
        xNorm: x1 - halfBlackW,
        widthNorm: blackWidthNorm,
        heightNorm: BLACK_TO_WHITE_H_RATIO,
        pcKey: blackPcLower ? blackPcLower.toUpperCase() : undefined,
      });
    }
  }

  keys.sort((a, b) => a.midi - b.midi);
  return keys;
}

export const PIANO_KEYS: PianoKeyDef[] = buildCompactA4Keys();

export const WHITE_KEYS: PianoKeyDef[] = PIANO_KEYS.filter((k) => !k.isBlack);

export const BLACK_KEYS: PianoKeyDef[] = PIANO_KEYS.filter((k) => k.isBlack);

export const KEY_BY_MIDI: Record<number, PianoKeyDef> = Object.fromEntries(
  PIANO_KEYS.map((k) => [k.midi, k])
);

export const PC_KEY_TO_MIDI: Record<string, number> = Object.fromEntries(
  Object.entries(MIDI_TO_PC_KEY).map(([midi, key]) => [key.toLowerCase(), Number(midi)])
);

/**
 * Convert a MIDI note (53..77) to its canonical contact center (u, v) in
 * normalized [0, 1] x [0, 1] 4-dot A4 sheet coordinates (matching HACKA_2).
 */
export function midiToA4Point(midi: number): { u: number; v: number } {
  const key = KEY_BY_MIDI[midi];
  if (!key) {
    return { u: 0.5, v: 0.5 };
  }
  const boardW = A4_PIANO_BOUNDS.u1 - A4_PIANO_BOUNDS.u0;
  const boardH = A4_PIANO_BOUNDS.v1 - A4_PIANO_BOUNDS.v0;
  const u = A4_PIANO_BOUNDS.u0 + (key.xNorm + key.widthNorm * 0.5) * boardW;
  const v = key.isBlack
    ? A4_PIANO_BOUNDS.v0 + boardH * BLACK_TO_WHITE_H_RATIO * 0.55
    : A4_PIANO_BOUNDS.v0 + boardH * (BLACK_TO_WHITE_H_RATIO + (1 - BLACK_TO_WHITE_H_RATIO) * 0.52);
  return { u, v };
}

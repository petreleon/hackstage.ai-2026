import type { Hand, Song, SongNote } from '../types/piano';
import { MIDI_MAX, MIDI_MIN } from './pianoLayout';

// Compact A4 Piano Pitch Constants (F3 = 53 .. F5 = 77)
const F3 = 53;
const Fs3 = 54;
const Gb3 = 54;
const G3 = 55;
const Gs3 = 56;
const Ab3 = 56;
const A3 = 57;
const Bb3 = 58;
const B3 = 59;

const C4 = 60;
const Cs4 = 61;
const Db4 = 61;
const D4 = 62;
const Eb4 = 63;
const E4 = 64;
const F4 = 65;
const Fs4 = 66;
const Gb4 = 66;
const G4 = 67;
const Gs4 = 68;
const Ab4 = 68;
const A4 = 69;
const Bb4 = 70;
const B4 = 71;

const C5 = 72;
const Cs5 = 73;
const Db5 = 73;
const D5 = 74;
const Ds5 = 75;
const Eb5 = 75;
const E5 = 76;
const F5 = 77;

interface RawNoteInput {
  midi: number;
  time: number;
  duration: number;
  velocity: number;
  hand: Hand;
  finger?: number;
  lyric?: string;
}

function clampToCompactRange(midi: number): number {
  let m = Math.round(midi);
  while (m < MIDI_MIN) m += 12;
  while (m > MIDI_MAX) m -= 12;
  return Math.max(MIDI_MIN, Math.min(MIDI_MAX, m));
}

function finalizeSong(
  meta: Omit<Song, 'notes' | 'duration'>,
  rawNotes: RawNoteInput[]
): Song {
  const sanitized = rawNotes
    .map((n) => ({
      ...n,
      midi: clampToCompactRange(n.midi),
      time: Number(Math.max(0, n.time).toFixed(4)),
      duration: Number(Math.max(0.06, n.duration).toFixed(4)),
      velocity: Number(Math.max(0.25, Math.min(1, n.velocity)).toFixed(3)),
    }))
    .sort((a, b) => a.time - b.time || a.midi - b.midi);

  // Guarantee zero same-pitch overlaps so Synthesia bars and Web Audio never collide
  const clean: SongNote[] = [];
  const lastByMidi = new Map<number, SongNote>();

  for (const item of sanitized) {
    const prev = lastByMidi.get(item.midi);
    if (prev) {
      const gap = item.time - prev.time;
      if (gap < 0.03) {
        if (item.lyric && !prev.lyric) {
          prev.lyric = item.lyric;
        }
        continue;
      }
      const maxDur = gap - 0.03;
      if (prev.duration > maxDur) {
        prev.duration = Number(Math.max(0.05, maxDur).toFixed(4));
      }
    }

    const note: SongNote = {
      id: `${meta.id}-n-${clean.length}`,
      midi: item.midi,
      time: item.time,
      duration: item.duration,
      velocity: item.velocity,
      hand: item.hand,
      ...(item.finger !== undefined ? { finger: item.finger } : {}),
      ...(item.lyric !== undefined ? { lyric: item.lyric } : {}),
    };
    clean.push(note);
    lastByMidi.set(note.midi, note);
  }

  const lastEnd = clean.reduce((max, n) => Math.max(max, n.time + n.duration), 2);
  return {
    ...meta,
    duration: Number((lastEnd + 1.2).toFixed(2)),
    notes: clean,
  };
}

// ============================================================================
// 1. HACKA_2 Guided Song — "O să strig în gura mare" (Alex Stamate)
// Faithfully adapted from HACKA_2/piano_demo.py (`GUIDED_SONG_PHRASES` L591-620)
// Progression: C -> D -> Em -> Bm -> C -> D -> Em -> B5
// ============================================================================
function buildHacka2GuidedSong(): Song {
  const notes: RawNoteInput[] = [];
  const leadIn = 1.0;

  // Exact HACKA_2 guided steps: (rootMidi, chordMidis, segStart, segEnd, lyric, lhBass, rhVoicing, rhFinger)
  interface Hacka2Step {
    root: number;
    chordName: string;
    start: number;
    end: number;
    lyric?: string;
    lhBass: number;
    rhTop: number[];
    rhFingers: number[];
  }

  const steps: Hacka2Step[] = [
    {
      root: C4,
      chordName: 'C',
      start: 0.0,
      end: 1.1,
      lyric: 'O să strig în gura mare,',
      lhBass: G3,
      rhTop: [E4, G4],
      rhFingers: [2, 4],
    },
    {
      root: D4,
      chordName: 'D',
      start: 1.1,
      end: 2.14,
      lhBass: A3,
      rhTop: [Fs4, A4],
      rhFingers: [2, 4],
    },
    {
      root: E4,
      chordName: 'Em',
      start: 2.14,
      end: 3.12,
      lyric: 'ești un nesimțit!',
      lhBass: B3,
      rhTop: [G4, B4],
      rhFingers: [2, 4],
    },
    {
      root: B3,
      chordName: 'Bm',
      start: 3.12,
      end: 4.04,
      lhBass: Fs3,
      rhTop: [D4, Fs4],
      rhFingers: [2, 4],
    },
    {
      root: C4,
      chordName: 'C',
      start: 4.04,
      end: 5.1,
      lyric: 'Alex Stamate',
      lhBass: G3,
      rhTop: [E4, G4],
      rhFingers: [2, 4],
    },
    {
      root: D4,
      chordName: 'D',
      start: 5.1,
      end: 6.07,
      lhBass: A3,
      rhTop: [Fs4, A4],
      rhFingers: [2, 4],
    },
    {
      root: E4,
      chordName: 'Em',
      start: 6.07,
      end: 7.28,
      lyric: 'e tipul care m-a rănit!',
      lhBass: B3,
      rhTop: [G4, B4],
      rhFingers: [2, 4],
    },
    {
      root: B3,
      chordName: 'B5',
      start: 7.28,
      end: 9.8,
      lhBass: Fs3,
      rhTop: [Fs4, B4],
      rhFingers: [2, 5],
    },
  ];

  // Chorus 1: Clean, faithful HACKA_2 Follow-the-Glow chord voicing & timings
  for (const st of steps) {
    const t0 = leadIn + st.start;
    const span = st.end - st.start;
    const holdDur = Math.max(0.55, span - 0.1);

    // Exact HACKA_2 guided root key in Left Hand + gentle lower 5th pulse
    notes.push({
      midi: st.root,
      time: t0,
      duration: holdDur * 0.55,
      velocity: 0.84,
      hand: 'left',
      finger: 1,
    });
    notes.push({
      midi: st.lhBass,
      time: t0 + span * 0.5,
      duration: Math.max(0.32, span * 0.44),
      velocity: 0.66,
      hand: 'left',
      finger: 4,
    });

    // Right Hand chord dyad + lyric marker on the first beat of each phrase
    st.rhTop.forEach((pitch, i) => {
      notes.push({
        midi: pitch,
        time: t0,
        duration: holdDur * 0.88,
        velocity: i === st.rhTop.length - 1 ? 0.88 : 0.76,
        hand: 'right',
        finger: st.rhFingers[i],
        lyric: i === st.rhTop.length - 1 ? st.lyric : undefined,
      });
    });

    // Gentle melodic echo pickup near end of bar
    const topNote = st.rhTop[st.rhTop.length - 1];
    if (span >= 0.92 && st.chordName !== 'B5') {
      notes.push({
        midi: topNote + (st.chordName === 'Em' ? 2 : 0),
        time: t0 + span * 0.74,
        duration: Math.max(0.18, span * 0.22),
        velocity: 0.7,
        hand: 'right',
        finger: 5,
      });
    }
  }

  // Chorus 2: Expressive Synthesia climax (flowing broken chords + singing upper melody)
  const c2Base = leadIn + 10.2;
  const beat = 60 / 112; // ~0.5357s per quarter beat

  const chorus2Bars: Array<{
    lhArp: [number, number, number, number];
    rhMel: Array<{ offsetBeats: number; midi: number; durBeats: number; finger: number; lyric?: string }>;
  }> = [
    {
      // C major
      lhArp: [G3, C4, E4, C4],
      rhMel: [
        { offsetBeats: 0, midi: G4, durBeats: 1, finger: 2, lyric: 'O să strig în gura mare,' },
        { offsetBeats: 1, midi: C5, durBeats: 1.5, finger: 4 },
        { offsetBeats: 2.5, midi: B4, durBeats: 0.5, finger: 3 },
        { offsetBeats: 3, midi: G4, durBeats: 1, finger: 2 },
      ],
    },
    {
      // D major
      lhArp: [A3, D4, Fs4, D4],
      rhMel: [
        { offsetBeats: 0, midi: A4, durBeats: 1, finger: 2 },
        { offsetBeats: 1, midi: D5, durBeats: 1.5, finger: 5 },
        { offsetBeats: 2.5, midi: Cs5, durBeats: 0.5, finger: 4 },
        { offsetBeats: 3, midi: A4, durBeats: 1, finger: 2 },
      ],
    },
    {
      // Em
      lhArp: [B3, E4, G4, E4],
      rhMel: [
        { offsetBeats: 0, midi: B4, durBeats: 1, finger: 2, lyric: 'ești un nesimțit!' },
        { offsetBeats: 1, midi: E5, durBeats: 1.5, finger: 5 },
        { offsetBeats: 2.5, midi: D5, durBeats: 0.5, finger: 4 },
        { offsetBeats: 3, midi: B4, durBeats: 1, finger: 2 },
      ],
    },
    {
      // Bm
      lhArp: [Fs3, B3, D4, B3],
      rhMel: [
        { offsetBeats: 0, midi: Fs4, durBeats: 1, finger: 1 },
        { offsetBeats: 1, midi: B4, durBeats: 1.5, finger: 4 },
        { offsetBeats: 2.5, midi: A4, durBeats: 0.5, finger: 3 },
        { offsetBeats: 3, midi: Fs4, durBeats: 1, finger: 1 },
      ],
    },
    {
      // C major
      lhArp: [G3, C4, E4, C4],
      rhMel: [
        { offsetBeats: 0, midi: G4, durBeats: 1.5, finger: 2, lyric: 'Alex Stamate' },
        { offsetBeats: 1.5, midi: C5, durBeats: 1, finger: 4 },
        { offsetBeats: 2.5, midi: B4, durBeats: 0.5, finger: 3 },
        { offsetBeats: 3, midi: C5, durBeats: 1, finger: 4 },
      ],
    },
    {
      // D major
      lhArp: [A3, D4, Fs4, D4],
      rhMel: [
        { offsetBeats: 0, midi: A4, durBeats: 1.5, finger: 2 },
        { offsetBeats: 1.5, midi: D5, durBeats: 1, finger: 5 },
        { offsetBeats: 2.5, midi: Cs5, durBeats: 0.5, finger: 4 },
        { offsetBeats: 3, midi: D5, durBeats: 1, finger: 5 },
      ],
    },
    {
      // Em
      lhArp: [B3, E4, G4, E4],
      rhMel: [
        { offsetBeats: 0, midi: E5, durBeats: 1.5, finger: 5, lyric: 'e tipul care m-a rănit!' },
        { offsetBeats: 1.5, midi: D5, durBeats: 1, finger: 4 },
        { offsetBeats: 2.5, midi: B4, durBeats: 0.5, finger: 2 },
        { offsetBeats: 3, midi: G4, durBeats: 1, finger: 1 },
      ],
    },
    {
      // B5 Finale
      lhArp: [Fs3, B3, Fs4, B3],
      rhMel: [
        { offsetBeats: 0, midi: B4, durBeats: 3.6, finger: 4 },
        { offsetBeats: 0, midi: Fs4, durBeats: 3.6, finger: 2 },
      ],
    },
  ];

  chorus2Bars.forEach((bar, barIdx) => {
    const barStart = c2Base + barIdx * 4 * beat;
    if (barIdx < chorus2Bars.length - 1) {
      bar.lhArp.forEach((p, idx) => {
        notes.push({
          midi: p,
          time: barStart + idx * beat,
          duration: beat * 0.88,
          velocity: idx === 0 ? 0.78 : 0.64,
          hand: 'left',
          finger: idx === 0 ? 5 : idx === 1 ? 3 : idx === 2 ? 1 : 3,
        });
      });
    } else {
      // Sustained final B5 chord in LH
      notes.push({ midi: Fs3, time: barStart, duration: beat * 3.6, velocity: 0.78, hand: 'left', finger: 5 });
      notes.push({ midi: B3, time: barStart, duration: beat * 3.6, velocity: 0.8, hand: 'left', finger: 1 });
    }

    for (const m of bar.rhMel) {
      notes.push({
        midi: m.midi,
        time: barStart + m.offsetBeats * beat,
        duration: m.durBeats * beat * 0.92,
        velocity: 0.88,
        hand: 'right',
        finger: m.finger,
        lyric: m.lyric,
      });
    }
  });

  return finalizeSong(
    {
      id: 'hacka2-alex-stamate',
      title: 'O să strig în gura mare (HACKA_2)',
      artist: 'Alex Stamate · HACKA_2 Guided',
      difficulty: 'Beginner',
      bpm: 112,
      timeSignature: [4, 4],
      description:
        'Faithful adaptation of HACKA_2 Follow-the-Glow guided progression (C → D → Em → Bm → C → D → Em → B5) with all 4 Romanian lyric phrases and a two-hand Synthesia arrangement for the compact A4 F3–F5 piano.',
      source: 'hacka2',
    },
    notes
  );
}

// ============================================================================
// 2. Ode to Joy — Ludwig van Beethoven (C Major, F3–F5)
// ============================================================================
function buildOdeToJoy(): Song {
  const bpm = 116;
  const b = 60 / bpm;
  const leadIn = 1.0;
  const notes: RawNoteInput[] = [];

  // RH melody: [midi, durBeats, finger]
  const rhSeq: Array<[number, number, number]> = [
    // Phrase 1 (bars 1-4)
    [E4, 1, 3], [E4, 1, 3], [F4, 1, 4], [G4, 1, 5],
    [G4, 1, 5], [F4, 1, 4], [E4, 1, 3], [D4, 1, 2],
    [C4, 1, 1], [C4, 1, 1], [D4, 1, 2], [E4, 1, 3],
    [E4, 1.5, 3], [D4, 0.5, 2], [D4, 2, 2],
    // Phrase 2 (bars 5-8)
    [E4, 1, 3], [E4, 1, 3], [F4, 1, 4], [G4, 1, 5],
    [G4, 1, 5], [F4, 1, 4], [E4, 1, 3], [D4, 1, 2],
    [C4, 1, 1], [C4, 1, 1], [D4, 1, 2], [E4, 1, 3],
    [D4, 1.5, 2], [C4, 0.5, 1], [C4, 2, 1],
    // Bridge (bars 9-12)
    [D4, 1, 2], [D4, 1, 2], [E4, 1, 3], [C4, 1, 1],
    [D4, 1, 2], [E4, 0.5, 3], [F4, 0.5, 4], [E4, 1, 3], [C4, 1, 1],
    [D4, 1, 2], [E4, 0.5, 3], [F4, 0.5, 4], [E4, 1, 3], [D4, 1, 2],
    [C4, 1, 1], [D4, 1, 2], [G3, 2, 1],
    // Finale an octave brighter (bars 13-16)
    [E5, 1, 3], [E5, 1, 3], [F5, 1, 4], [E5, 1, 3],
    [D5, 1, 2], [C5, 1, 1], [D5, 1, 2], [E5, 1, 3],
    [C5, 1, 1], [C5, 1, 1], [D5, 1, 2], [E5, 1, 3],
    [D5, 1.5, 2], [C5, 0.5, 1], [C5, 2, 1],
  ];

  let cursor = 0;
  for (const [midi, dur, finger] of rhSeq) {
    notes.push({
      midi,
      time: leadIn + cursor * b,
      duration: dur * b * 0.9,
      velocity: dur >= 1.5 ? 0.88 : 0.82,
      hand: 'right',
      finger,
    });
    cursor += dur;
  }

  // LH accompaniment (2-beat chords/roots strictly in F3..C4, avoiding collisions with RH)
  const lhBars: Array<Array<[number, number, number, number]>> = [
    // bars 1-4
    [[G3, 0, 2, 4], [G3, 2, 2, 4]],
    [[G3, 0, 2, 4], [G3, 2, 2, 4]],
    [[G3, 0, 2, 4], [G3, 2, 2, 4]],
    [[G3, 0, 2, 4], [G3, 2, 2, 4]],
    // bars 5-8
    [[G3, 0, 2, 4], [G3, 2, 2, 4]],
    [[A3, 0, 2, 3], [G3, 2, 2, 4]],
    [[G3, 0, 2, 4], [F3, 2, 2, 5]],
    [[G3, 0, 2, 4], [G3, 2, 2, 4]],
    // bars 9-12 (Bridge)
    [[G3, 0, 2, 4], [G3, 2, 2, 4]],
    [[G3, 0, 2, 4], [A3, 2, 2, 3]],
    [[G3, 0, 2, 4], [F3, 2, 2, 5]],
    [[A3, 0, 2, 3], [F3, 2, 2, 5]],
    // bars 13-16 (Full warm Alberti bass under C5-F5 melody!)
    [[C4, 0, 1, 1], [G3, 1, 1, 4], [C4, 2, 1, 1], [G3, 3, 1, 4]],
    [[G3, 0, 1, 4], [B3, 1, 1, 2], [C4, 2, 1, 1], [G3, 3, 1, 4]],
    [[A3, 0, 1, 3], [C4, 1, 1, 1], [F3, 2, 1, 5], [A3, 3, 1, 3]],
    [[G3, 0, 1, 4], [B3, 1, 1, 2], [C4, 2, 2, 1]],
  ];

  lhBars.forEach((bar, barIdx) => {
    for (const [midi, offset, dur, finger] of bar) {
      notes.push({
        midi,
        time: leadIn + (barIdx * 4 + offset) * b,
        duration: dur * b * 0.88,
        velocity: 0.65,
        hand: 'left',
        finger,
      });
    }
  });

  return finalizeSong(
    {
      id: 'ode-to-joy',
      title: 'Ode to Joy (Symphony No. 9)',
      artist: 'Ludwig van Beethoven',
      difficulty: 'Beginner',
      bpm,
      timeSignature: [4, 4],
      description:
        'Beethoven’s joyful anthem arranged in C Major with clear right-hand fingerings and a warm bass foundation tailored for two-hand A4 practice.',
      source: 'builtin',
    },
    notes
  );
}

// ============================================================================
// 3. Für Elise (Main Theme) — Ludwig van Beethoven (A Minor, A3–E5!)
// ============================================================================
function buildFurElise(): Song {
  const bpm = 126; // eighth-note pulse felt gracefully (~0.238s per 16th-pair -> use 8th = 0.28s)
  const eighth = 0.27;
  const leadIn = 1.0;
  const notes: RawNoteInput[] = [];

  type Step = { step: number; midi: number; dur: number; hand: Hand; finger: number; vel?: number };
  const seq: Step[] = [];

  const addATheme = (offset: number, resolveToC: boolean) => {
    // Pickup: E5 D#5
    seq.push({ step: offset + 0, midi: E5, dur: 0.95, hand: 'right', finger: 5 });
    seq.push({ step: offset + 1, midi: Ds5, dur: 0.95, hand: 'right', finger: 4 });
    // Bar 1: E5 D#5 E5 B4 D5 C5
    seq.push({ step: offset + 2, midi: E5, dur: 0.95, hand: 'right', finger: 5 });
    seq.push({ step: offset + 3, midi: Ds5, dur: 0.95, hand: 'right', finger: 4 });
    seq.push({ step: offset + 4, midi: E5, dur: 0.95, hand: 'right', finger: 5 });
    seq.push({ step: offset + 5, midi: B4, dur: 0.95, hand: 'right', finger: 2 });
    seq.push({ step: offset + 6, midi: D5, dur: 0.95, hand: 'right', finger: 4 });
    seq.push({ step: offset + 7, midi: C5, dur: 0.95, hand: 'right', finger: 3 });

    // Bar 2: A4 (LH: A3 E4 A4->C4) + RH pickup C4 E4 A4
    seq.push({ step: offset + 8, midi: A4, dur: 2.2, hand: 'right', finger: 1, vel: 0.86 });
    seq.push({ step: offset + 8, midi: A3, dur: 2.4, hand: 'left', finger: 5, vel: 0.72 });
    seq.push({ step: offset + 9, midi: C4, dur: 1.8, hand: 'left', finger: 3, vel: 0.64 });
    seq.push({ step: offset + 10, midi: E4, dur: 1.4, hand: 'left', finger: 1, vel: 0.64 });
    seq.push({ step: offset + 11, midi: C4, dur: 0.95, hand: 'right', finger: 1 });
    seq.push({ step: offset + 12, midi: E4, dur: 0.95, hand: 'right', finger: 2 });
    seq.push({ step: offset + 13, midi: A4, dur: 0.95, hand: 'right', finger: 4 });

    // Bar 3: B4 (LH: Gs3 B3 E4) + RH pickup E4 G#4 B4
    seq.push({ step: offset + 14, midi: B4, dur: 2.2, hand: 'right', finger: 5, vel: 0.86 });
    seq.push({ step: offset + 14, midi: Gs3, dur: 2.4, hand: 'left', finger: 5, vel: 0.72 });
    seq.push({ step: offset + 15, midi: B3, dur: 1.8, hand: 'left', finger: 3, vel: 0.64 });
    seq.push({ step: offset + 16, midi: E4, dur: 1.4, hand: 'left', finger: 1, vel: 0.64 });
    seq.push({ step: offset + 17, midi: E4, dur: 0.95, hand: 'right', finger: 1 });
    seq.push({ step: offset + 18, midi: Gs4, dur: 0.95, hand: 'right', finger: 2 });
    seq.push({ step: offset + 19, midi: B4, dur: 0.95, hand: 'right', finger: 4 });

    // Bar 4: C5 (LH: A3 C4 E4) + RH pickup E4 E5 D#5
    seq.push({ step: offset + 20, midi: C5, dur: 2.2, hand: 'right', finger: 5, vel: 0.88 });
    seq.push({ step: offset + 20, midi: A3, dur: 2.4, hand: 'left', finger: 5, vel: 0.72 });
    seq.push({ step: offset + 21, midi: C4, dur: 1.8, hand: 'left', finger: 3, vel: 0.64 });
    seq.push({ step: offset + 22, midi: E4, dur: 1.4, hand: 'left', finger: 1, vel: 0.64 });
    seq.push({ step: offset + 23, midi: E4, dur: 0.95, hand: 'right', finger: 1 });
    seq.push({ step: offset + 24, midi: E5, dur: 0.95, hand: 'right', finger: 5 });
    seq.push({ step: offset + 25, midi: Ds5, dur: 0.95, hand: 'right', finger: 4 });

    // Bar 5: E5 D#5 E5 B4 D5 C5
    seq.push({ step: offset + 26, midi: E5, dur: 0.95, hand: 'right', finger: 5 });
    seq.push({ step: offset + 27, midi: Ds5, dur: 0.95, hand: 'right', finger: 4 });
    seq.push({ step: offset + 28, midi: E5, dur: 0.95, hand: 'right', finger: 5 });
    seq.push({ step: offset + 29, midi: B4, dur: 0.95, hand: 'right', finger: 2 });
    seq.push({ step: offset + 30, midi: D5, dur: 0.95, hand: 'right', finger: 4 });
    seq.push({ step: offset + 31, midi: C5, dur: 0.95, hand: 'right', finger: 3 });

    // Bar 6: A4 + pickup C4 E4 A4
    seq.push({ step: offset + 32, midi: A4, dur: 2.2, hand: 'right', finger: 1, vel: 0.86 });
    seq.push({ step: offset + 32, midi: A3, dur: 2.4, hand: 'left', finger: 5, vel: 0.72 });
    seq.push({ step: offset + 33, midi: C4, dur: 1.8, hand: 'left', finger: 3, vel: 0.64 });
    seq.push({ step: offset + 34, midi: E4, dur: 1.4, hand: 'left', finger: 1, vel: 0.64 });
    seq.push({ step: offset + 35, midi: C4, dur: 0.95, hand: 'right', finger: 1 });
    seq.push({ step: offset + 36, midi: E4, dur: 0.95, hand: 'right', finger: 2 });
    seq.push({ step: offset + 37, midi: A4, dur: 0.95, hand: 'right', finger: 4 });

    // Bar 7: B4 + pickup E4 C5 B4
    seq.push({ step: offset + 38, midi: B4, dur: 2.2, hand: 'right', finger: 5, vel: 0.86 });
    seq.push({ step: offset + 38, midi: Gs3, dur: 2.4, hand: 'left', finger: 5, vel: 0.72 });
    seq.push({ step: offset + 39, midi: B3, dur: 1.8, hand: 'left', finger: 3, vel: 0.64 });
    seq.push({ step: offset + 40, midi: E4, dur: 1.4, hand: 'left', finger: 1, vel: 0.64 });
    seq.push({ step: offset + 41, midi: E4, dur: 0.95, hand: 'right', finger: 1 });
    seq.push({ step: offset + 42, midi: C5, dur: 0.95, hand: 'right', finger: 4 });
    seq.push({ step: offset + 43, midi: B4, dur: 0.95, hand: 'right', finger: 3 });

    // Bar 8: Resolution A4
    seq.push({ step: offset + 44, midi: A4, dur: resolveToC ? 2.4 : 4.2, hand: 'right', finger: 2, vel: 0.88 });
    seq.push({ step: offset + 44, midi: A3, dur: resolveToC ? 2.4 : 4.2, hand: 'left', finger: 5, vel: 0.74 });
    seq.push({ step: offset + 45, midi: C4, dur: resolveToC ? 1.8 : 3.6, hand: 'left', finger: 3, vel: 0.64 });
    seq.push({ step: offset + 46, midi: E4, dur: resolveToC ? 1.4 : 3.0, hand: 'left', finger: 1, vel: 0.64 });
  };

  // First A section (steps 0..46)
  addATheme(0, true);

  // Brief bright C-major B section (steps 47..72)
  const bOff = 47;
  seq.push({ step: bOff + 0, midi: B4, dur: 0.95, hand: 'right', finger: 2 });
  seq.push({ step: bOff + 1, midi: C5, dur: 0.95, hand: 'right', finger: 3 });
  seq.push({ step: bOff + 2, midi: D5, dur: 0.95, hand: 'right', finger: 4 });
  // E5 (C chord)
  seq.push({ step: bOff + 3, midi: E5, dur: 2.6, hand: 'right', finger: 5, vel: 0.88 });
  seq.push({ step: bOff + 3, midi: G3, dur: 2.6, hand: 'left', finger: 5, vel: 0.7 });
  seq.push({ step: bOff + 4, midi: C4, dur: 2.0, hand: 'left', finger: 2, vel: 0.64 });
  seq.push({ step: bOff + 5, midi: E4, dur: 1.5, hand: 'left', finger: 1, vel: 0.64 });
  seq.push({ step: bOff + 6, midi: G4, dur: 0.95, hand: 'right', finger: 1 });
  seq.push({ step: bOff + 7, midi: F5, dur: 0.95, hand: 'right', finger: 5 });
  seq.push({ step: bOff + 8, midi: E5, dur: 0.95, hand: 'right', finger: 4 });
  // D5 (G chord)
  seq.push({ step: bOff + 9, midi: D5, dur: 2.6, hand: 'right', finger: 3, vel: 0.86 });
  seq.push({ step: bOff + 9, midi: G3, dur: 2.6, hand: 'left', finger: 5, vel: 0.7 });
  seq.push({ step: bOff + 10, midi: B3, dur: 2.0, hand: 'left', finger: 3, vel: 0.64 });
  seq.push({ step: bOff + 11, midi: D4, dur: 1.5, hand: 'left', finger: 1, vel: 0.64 });
  seq.push({ step: bOff + 12, midi: F4, dur: 0.95, hand: 'right', finger: 1 });
  seq.push({ step: bOff + 13, midi: E5, dur: 0.95, hand: 'right', finger: 5 });
  seq.push({ step: bOff + 14, midi: D5, dur: 0.95, hand: 'right', finger: 4 });
  // C5 (Am chord)
  seq.push({ step: bOff + 15, midi: C5, dur: 2.6, hand: 'right', finger: 3, vel: 0.86 });
  seq.push({ step: bOff + 15, midi: A3, dur: 2.6, hand: 'left', finger: 5, vel: 0.7 });
  seq.push({ step: bOff + 16, midi: C4, dur: 2.0, hand: 'left', finger: 3, vel: 0.64 });
  seq.push({ step: bOff + 17, midi: E4, dur: 1.5, hand: 'left', finger: 1, vel: 0.64 });
  seq.push({ step: bOff + 18, midi: E4, dur: 0.95, hand: 'right', finger: 1 });
  seq.push({ step: bOff + 19, midi: D5, dur: 0.95, hand: 'right', finger: 5 });
  seq.push({ step: bOff + 20, midi: C5, dur: 0.95, hand: 'right', finger: 4 });
  // B4 (E7 lead back)
  seq.push({ step: bOff + 21, midi: B4, dur: 2.6, hand: 'right', finger: 3, vel: 0.84 });
  seq.push({ step: bOff + 21, midi: Gs3, dur: 2.6, hand: 'left', finger: 5, vel: 0.7 });
  seq.push({ step: bOff + 22, midi: B3, dur: 2.0, hand: 'left', finger: 3, vel: 0.64 });
  seq.push({ step: bOff + 23, midi: E4, dur: 1.5, hand: 'left', finger: 1, vel: 0.64 });

  // Return to iconic A section finale
  addATheme(bOff + 25, false);

  for (const s of seq) {
    notes.push({
      midi: s.midi,
      time: leadIn + s.step * eighth,
      duration: s.dur * eighth,
      velocity: s.vel ?? 0.8,
      hand: s.hand,
      finger: s.finger,
    });
  }

  return finalizeSong(
    {
      id: 'fur-elise',
      title: 'Für Elise (Main Theme)',
      artist: 'Ludwig van Beethoven',
      difficulty: 'Intermediate',
      bpm,
      timeSignature: [3, 8],
      description:
        'Beethoven’s beloved Bagatelle in A Minor—fits naturally across the compact F3–F5 keyboard with authentic right-hand chromatic turns and left-hand arpeggios.',
      source: 'builtin',
    },
    notes
  );
}

// ============================================================================
// 4. Canon in D (Compact Arrangement) — Johann Pachelbel (D Major, F#3–E5)
// ============================================================================
function buildCanonInD(): Song {
  const bpm = 76;
  const b = 60 / bpm; // ~0.789s per quarter beat
  const leadIn = 1.0;
  const notes: RawNoteInput[] = [];

  // 8-chord ground bass progression (2 beats per chord = 16 beats per cycle)
  const bassCycle: Array<[number, number]> = [
    [D4, A3], // D
    [A3, Cs4], // A
    [B3, Fs3], // Bm
    [Fs3, A3], // F#m
    [G3, B3], // G
    [Fs3, A3], // D/F#
    [G3, B3], // G
    [A3, Cs4], // A
  ];

  // Cycle 1: Singing cantabile half-note melody
  const rhCycle1: Array<[number, number]> = [
    [Fs4, 2], [E4, 2], [D4, 2], [Cs4, 2],
    [B3, 2], [A3, 2], [B3, 2], [Cs4, 2],
  ];

  // Cycle 2: Flowing quarter-note variation (higher octave up to E5)
  const rhCycle2: Array<[number, number, number]> = [
    [D5, 1, 4], [A4, 1, 1], [Cs5, 1, 3], [E5, 1, 5],
    [D5, 1, 4], [B4, 1, 2], [A4, 1, 1], [Cs5, 1, 3],
    [B4, 1, 2], [G4, 1, 1], [A4, 1, 2], [D5, 1, 5],
    [B4, 1, 3], [G4, 1, 1], [A4, 1, 2], [E5, 1, 5],
  ];

  // Cycle 3: Iconic eighth-note Synthesia cascade!
  const rhCycle3: Array<[number, number]> = [
    [D5, 4], [Cs5, 3], [D5, 4], [A4, 1],
    [E5, 5], [D5, 4], [Cs5, 3], [A4, 1],
    [D5, 4], [B4, 2], [Cs5, 3], [D5, 4],
    [A4, 1], [B4, 2], [Cs5, 3], [A4, 1],
    [B4, 2], [G4, 1], [A4, 2], [B4, 3],
    [A4, 2], [Fs4, 1], [G4, 2], [A4, 3],
    [B4, 3], [G4, 1], [A4, 2], [B4, 3],
    [Cs5, 4], [A4, 1], [B4, 2], [Cs5, 3],
  ];

  const addBassCycle = (startBeat: number, eighthArp: boolean) => {
    bassCycle.forEach(([root, third], idx) => {
      const tBeat = startBeat + idx * 2;
      if (!eighthArp) {
        notes.push({
          midi: root,
          time: leadIn + tBeat * b,
          duration: 1.85 * b,
          velocity: 0.7,
          hand: 'left',
          finger: root <= A3 ? 5 : 2,
        });
      } else {
        notes.push({
          midi: root,
          time: leadIn + tBeat * b,
          duration: 0.92 * b,
          velocity: 0.72,
          hand: 'left',
          finger: 5,
        });
        notes.push({
          midi: third,
          time: leadIn + (tBeat + 1) * b,
          duration: 0.92 * b,
          velocity: 0.62,
          hand: 'left',
          finger: 2,
        });
      }
    });
  };

  // Cycle 1 (beats 0..16)
  addBassCycle(0, false);
  rhCycle1.forEach(([midi, finger], idx) => {
    notes.push({
      midi: midi + 12 <= E5 ? midi + 12 : midi, // lift singing theme cleanly above LH!
      time: leadIn + idx * 2 * b,
      duration: 1.85 * b,
      velocity: 0.82,
      hand: 'right',
      finger,
    });
  });

  // Cycle 2 (beats 16..32)
  addBassCycle(16, true);
  rhCycle2.forEach(([midi, dur, finger], idx) => {
    notes.push({
      midi,
      time: leadIn + (16 + idx) * b,
      duration: dur * b * 0.9,
      velocity: 0.84,
      hand: 'right',
      finger,
    });
  });

  // Cycle 3 (beats 32..48)
  addBassCycle(32, true);
  rhCycle3.forEach(([midi, finger], idx) => {
    notes.push({
      midi,
      time: leadIn + (32 + idx * 0.5) * b,
      duration: 0.46 * b,
      velocity: idx % 4 === 0 ? 0.88 : 0.78,
      hand: 'right',
      finger,
    });
  });

  // Final D-major resolution chord (beat 48..52)
  notes.push({ midi: Fs3, time: leadIn + 48 * b, duration: 3.4 * b, velocity: 0.74, hand: 'left', finger: 5 });
  notes.push({ midi: A3, time: leadIn + 48 * b, duration: 3.4 * b, velocity: 0.7, hand: 'left', finger: 3 });
  notes.push({ midi: D4, time: leadIn + 48 * b, duration: 3.4 * b, velocity: 0.76, hand: 'left', finger: 1 });
  notes.push({ midi: Fs4, time: leadIn + 48 * b, duration: 3.4 * b, velocity: 0.82, hand: 'right', finger: 2 });
  notes.push({ midi: D5, time: leadIn + 48 * b, duration: 3.4 * b, velocity: 0.88, hand: 'right', finger: 5 });

  return finalizeSong(
    {
      id: 'canon-in-d',
      title: 'Canon in D (Compact)',
      artist: 'Johann Pachelbel',
      difficulty: 'Intermediate',
      bpm,
      timeSignature: [4, 4],
      description:
        'Pachelbel’s timeless D-Major ground bass building across three graceful variations from singing half-notes to an eighth-note Synthesia cascade.',
      source: 'builtin',
    },
    notes
  );
}

// ============================================================================
// 5. Clair de Lune (Opening) — Claude Debussy (Original Db Major, F3–F5!)
// Literally spans exact lowest note F3 (53) to highest note F5 (77)!
// ============================================================================
function buildClairDeLune(): Song {
  const bpm = 64;
  const b = 60 / bpm; // dotted-quarter / slow beat ~0.9375s
  const leadIn = 1.0;
  const notes: RawNoteInput[] = [];

  const pushChord = (
    beatPos: number,
    durBeats: number,
    pitches: number[],
    hand: Hand,
    vel: number,
    fingers: number[]
  ) => {
    pitches.forEach((midi, idx) => {
      notes.push({
        midi,
        time: leadIn + beatPos * b,
        duration: durBeats * b * 0.94,
        velocity: vel,
        hand,
        finger: fingers[idx],
      });
    });
  };

  // Bar 1: Lush F3+Ab3 foundation, iconic high Db5+F5 moonlight entrance
  pushChord(0, 3, [F3, Ab3], 'left', 0.56, [5, 3]);
  pushChord(1, 2, [Db5, F5], 'right', 0.72, [2, 5]);

  // Bar 2: Dreamy descending sigh Db5->C5->Db5->C5->Bb4
  pushChord(3, 3, [F3, Ab3], 'left', 0.54, [5, 3]);
  pushChord(3, 1.5, [Ab4, C5], 'right', 0.68, [1, 4]);
  pushChord(4.5, 0.5, [Bb4, Db5], 'right', 0.72, [2, 5]);
  pushChord(5.0, 0.5, [Ab4, C5], 'right', 0.66, [1, 4]);
  pushChord(5.5, 0.5, [Gb4, Bb4], 'right', 0.64, [1, 3]);

  // Bar 3: Warm Gb3+Bb3 shift
  pushChord(6, 3, [Gb3, Bb3], 'left', 0.56, [5, 2]);
  pushChord(6, 1.5, [Gb4, Bb4], 'right', 0.68, [1, 3]);
  pushChord(7.5, 0.5, [Ab4, C5], 'right', 0.72, [2, 4]);
  pushChord(8.0, 0.5, [Gb4, Bb4], 'right', 0.66, [1, 3]);
  pushChord(8.5, 0.5, [F4, Ab4], 'right', 0.64, [1, 3]);

  // Bar 4: F3+Ab3 floating descent
  pushChord(9, 3, [F3, Ab3], 'left', 0.54, [5, 3]);
  pushChord(9, 1.5, [F4, Ab4], 'right', 0.68, [1, 3]);
  pushChord(10.5, 0.5, [Gb4, Bb4], 'right', 0.7, [2, 4]);
  pushChord(11.0, 0.5, [F4, Ab4], 'right', 0.64, [1, 3]);
  pushChord(11.5, 0.5, [Eb4, Gb4], 'right', 0.62, [1, 3]);

  // Bar 5: Eb-minor7 warmth -> Ab7 color
  pushChord(12, 1.5, [Gb3, Bb3], 'left', 0.56, [5, 2]);
  pushChord(13.5, 1.5, [Ab3, C4], 'left', 0.56, [4, 2]);
  pushChord(12, 1.5, [Eb4, Gb4], 'right', 0.66, [1, 3]);
  pushChord(13.5, 0.5, [F4, Ab4], 'right', 0.7, [2, 4]);
  pushChord(14.0, 0.5, [Eb4, Gb4], 'right', 0.64, [1, 3]);
  pushChord(14.5, 0.5, [Db4, F4], 'right', 0.62, [1, 3]);

  // Bar 6: Tender moonlight echo climbing back up
  pushChord(15, 3, [F3, Ab3, Db4], 'left', 0.56, [5, 3, 1]);
  pushChord(15, 1.0, [F4, Ab4], 'right', 0.68, [1, 3]);
  pushChord(16, 1.0, [Ab4, Db5], 'right', 0.74, [2, 4]);
  pushChord(17, 1.0, [Db5, F5], 'right', 0.78, [2, 5]);

  // Bar 7: Gentle cadence Gb -> Ab7
  pushChord(18, 1.5, [Gb3, Bb3], 'left', 0.58, [5, 2]);
  pushChord(19.5, 1.5, [Ab3, C4], 'left', 0.58, [4, 2]);
  pushChord(18, 1.0, [Bb4, Eb5], 'right', 0.76, [2, 5]);
  pushChord(19, 0.5, [Ab4, Db5], 'right', 0.72, [1, 4]);
  pushChord(19.5, 1.0, [Gb4, C5], 'right', 0.7, [1, 4]);
  pushChord(20.5, 0.5, [F4, Bb4], 'right', 0.66, [1, 3]);

  // Bar 8: Serene Db Major resolution
  pushChord(21, 3.6, [F3, Ab3, Db4], 'left', 0.6, [5, 3, 1]);
  pushChord(21, 3.6, [F4, Ab4, Db5], 'right', 0.74, [1, 2, 5]);

  return finalizeSong(
    {
      id: 'clair-de-lune',
      title: 'Clair de Lune (Opening)',
      artist: 'Claude Debussy',
      difficulty: 'Intermediate',
      bpm,
      timeSignature: [3, 4],
      description:
        'Debussy’s impressionist masterpiece in its original Db Major key—spanning from exact F3 to F5 and lighting up the black keys in shimmering harmonic thirds.',
      source: 'builtin',
    },
    notes
  );
}

// ============================================================================
// 6. Midnight Pop Groove — Two-Hand Syncopated Arpeggios (Am–F–C–G)
// ============================================================================
function buildPopChordGroove(): Song {
  const bpm = 108;
  const b = 60 / bpm;
  const leadIn = 1.0;
  const notes: RawNoteInput[] = [];

  // 4-bar progression repeated twice with escalating right-hand energy
  const chords: Array<{
    lh: [number, number, number];
    rhArp: number[];
    rhLead: Array<[number, number, number, number]>; // [beatOffset, midi, durBeats, finger]
  }> = [
    {
      // Am
      lh: [A3, C4, E4],
      rhArp: [A4, C5, E5, C5],
      rhLead: [
        [0, E5, 0.75, 5],
        [0.75, D5, 0.75, 4],
        [1.5, C5, 1.0, 3],
        [2.5, A4, 0.5, 1],
        [3.0, C5, 0.5, 3],
        [3.5, D5, 0.5, 4],
      ],
    },
    {
      // F
      lh: [F3, A3, C4],
      rhArp: [F4, A4, C5, A4],
      rhLead: [
        [0, C5, 0.75, 4],
        [0.75, A4, 0.75, 2],
        [1.5, F4, 1.0, 1],
        [2.5, A4, 0.5, 2],
        [3.0, C5, 0.5, 4],
        [3.5, E5, 0.5, 5],
      ],
    },
    {
      // C
      lh: [G3, C4, E4],
      rhArp: [G4, C5, E5, C5],
      rhLead: [
        [0, E5, 0.75, 5],
        [0.75, D5, 0.75, 4],
        [1.5, C5, 1.0, 3],
        [2.5, G4, 0.5, 1],
        [3.0, A4, 0.5, 2],
        [3.5, C5, 0.5, 3],
      ],
    },
    {
      // G
      lh: [G3, B3, D4],
      rhArp: [G4, B4, D5, B4],
      rhLead: [
        [0, D5, 0.75, 4],
        [0.75, B4, 0.75, 2],
        [1.5, G4, 1.0, 1],
        [2.5, B4, 0.5, 2],
        [3.0, D5, 0.5, 4],
        [3.5, C5, 0.5, 3],
      ],
    },
  ];

  // Pass 1 (bars 0..3): Driving LH 8th pulse + sparkling RH arpeggios
  chords.forEach((ch, barIdx) => {
    const barStart = barIdx * 4;
    // LH syncopated root-fifth-octave groove
    const lhPattern: Array<[number, number, number]> = [
      [0, ch.lh[0], 5],
      [0.5, ch.lh[1], 3],
      [1.0, ch.lh[2], 1],
      [1.5, ch.lh[1], 3],
      [2.0, ch.lh[0], 5],
      [2.5, ch.lh[2], 1],
      [3.0, ch.lh[1], 3],
      [3.5, ch.lh[2], 1],
    ];
    for (const [off, midi, finger] of lhPattern) {
      notes.push({
        midi,
        time: leadIn + (barStart + off) * b,
        duration: 0.44 * b,
        velocity: off % 2 === 0 ? 0.78 : 0.64,
        hand: 'left',
        finger,
      });
    }

    // RH shimmering 8th-note arpeggios
    for (let i = 0; i < 8; i++) {
      const midi = ch.rhArp[i % ch.rhArp.length];
      notes.push({
        midi,
        time: leadIn + (barStart + i * 0.5) * b,
        duration: 0.45 * b,
        velocity: i % 2 === 0 ? 0.84 : 0.74,
        hand: 'right',
        finger: [1, 3, 5, 3][i % 4],
      });
    }
  });

  // Pass 2 (bars 4..7): Syncopated pop lead + energetic LH pulse
  chords.forEach((ch, barIdx) => {
    const barStart = (4 + barIdx) * 4;
    const lhHits: Array<[number, number, number, number]> = [
      [0, ch.lh[0], 0.9, 5],
      [0, ch.lh[2], 0.9, 1],
      [1.0, ch.lh[1], 0.45, 3],
      [1.5, ch.lh[2], 0.45, 1],
      [2.0, ch.lh[0], 0.9, 5],
      [2.0, ch.lh[1], 0.9, 3],
      [3.0, ch.lh[2], 0.45, 1],
      [3.5, ch.lh[1], 0.45, 3],
    ];
    for (const [off, midi, dur, finger] of lhHits) {
      notes.push({
        midi,
        time: leadIn + (barStart + off) * b,
        duration: dur * b,
        velocity: off % 2 === 0 ? 0.8 : 0.66,
        hand: 'left',
        finger,
      });
    }

    for (const [off, midi, dur, finger] of ch.rhLead) {
      notes.push({
        midi,
        time: leadIn + (barStart + off) * b,
        duration: dur * b * 0.9,
        velocity: off === 0 || off === 1.5 ? 0.92 : 0.84,
        hand: 'right',
        finger,
      });
    }
  });

  // Final Am9 resolution chord (bar 8)
  const endStart = 32;
  notes.push({ midi: A3, time: leadIn + endStart * b, duration: 3.2 * b, velocity: 0.82, hand: 'left', finger: 5 });
  notes.push({ midi: C4, time: leadIn + endStart * b, duration: 3.2 * b, velocity: 0.74, hand: 'left', finger: 3 });
  notes.push({ midi: E4, time: leadIn + endStart * b, duration: 3.2 * b, velocity: 0.76, hand: 'left', finger: 1 });
  notes.push({ midi: B4, time: leadIn + endStart * b, duration: 3.2 * b, velocity: 0.84, hand: 'right', finger: 2 });
  notes.push({ midi: E5, time: leadIn + endStart * b, duration: 3.2 * b, velocity: 0.9, hand: 'right', finger: 5 });

  return finalizeSong(
    {
      id: 'pop-chord-groove',
      title: 'Midnight Pop Groove',
      artist: 'PaperSynthesia Studio',
      difficulty: 'Advanced',
      bpm,
      timeSignature: [4, 4],
      description:
        'High-energy Am–F–C–G two-hand groove combining flowing arpeggio waterfalls with syncopated pop melodies—built for Rhythm Mode combos.',
      source: 'builtin',
    },
    notes
  );
}

/** Built-in curated Synthesia song library (every note strictly in F3–F5 / MIDI 53..77). */
export const BUILTIN_SONGS: Song[] = [
  buildHacka2GuidedSong(),
  buildOdeToJoy(),
  buildFurElise(),
  buildCanonInD(),
  buildClairDeLune(),
  buildPopChordGroove(),
];

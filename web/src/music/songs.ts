import type { Hand, Song, SongNote } from '../types/piano';
import { MIDI_MAX, MIDI_MIN } from './pianoLayout';

// Compact A4 Piano Pitch Constants used by the built-in guided song (F3 = 53 .. F5 = 77)
const B3 = 59;
const C4 = 60;
const D4 = 62;
const E4 = 64;

interface RawNoteInput {
  midi: number;
  time: number;
  duration: number;
  velocity: number;
  hand: Hand;
  finger?: number;
  lyric?: string;
  chordName?: string;
  chordMidis?: number[];
  segStartSec?: number;
  segEndSec?: number;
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
      ...(item.chordName !== undefined ? { chordName: item.chordName } : {}),
      ...(item.chordMidis !== undefined ? { chordMidis: [...item.chordMidis] } : {}),
      ...(item.segStartSec !== undefined ? { segStartSec: item.segStartSec } : {}),
      ...(item.segEndSec !== undefined ? { segEndSec: item.segEndSec } : {}),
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

export const DEFAULT_COMPLETION_YOUTUBE_ID = 'SScnajQ3b8g';

// ============================================================================
// 1. HACKA_2 Guided Song — "O să strig în gura mare" (Alex Stamate)
// Matched verbatim to ~/code/piano-tests/piano_demo.py `GUIDED_SONG_PHRASES`:
//   8 steps: C4(C) -> D4(D) -> E4(Em) -> B3(Bm) -> C4(C) -> D4(D) -> E4(Em) -> B3(B5)
// ============================================================================
function buildHacka2GuidedSong(): Song {
  const notes: RawNoteInput[] = [
    {
      midi: C4,
      time: 1.2,
      duration: 0.98,
      velocity: 0.86,
      hand: 'right',
      finger: 2,
      lyric: 'O să strig în gura mare,',
      chordName: 'C',
      chordMidis: [60, 64, 67],
      segStartSec: 0.0,
      segEndSec: 1.1,
    },
    {
      midi: D4,
      time: 2.3,
      duration: 0.92,
      velocity: 0.86,
      hand: 'right',
      finger: 3,
      lyric: 'O să strig în gura mare,',
      chordName: 'D',
      chordMidis: [62, 66, 69],
      segStartSec: 1.1,
      segEndSec: 2.14,
    },
    {
      midi: E4,
      time: 3.34,
      duration: 0.88,
      velocity: 0.88,
      hand: 'right',
      finger: 4,
      lyric: 'ești un nesimțit!',
      chordName: 'Em',
      chordMidis: [64, 67, 71],
      segStartSec: 2.14,
      segEndSec: 3.12,
    },
    {
      midi: B3,
      time: 4.32,
      duration: 0.82,
      velocity: 0.84,
      hand: 'right',
      finger: 1,
      lyric: 'ești un nesimțit!',
      chordName: 'Bm',
      chordMidis: [59, 62, 66],
      segStartSec: 3.12,
      segEndSec: 4.04,
    },
    {
      midi: C4,
      time: 5.24,
      duration: 0.94,
      velocity: 0.86,
      hand: 'right',
      finger: 2,
      lyric: 'Alex Stamate',
      chordName: 'C',
      chordMidis: [60, 64, 67],
      segStartSec: 4.04,
      segEndSec: 5.1,
    },
    {
      midi: D4,
      time: 6.3,
      duration: 0.86,
      velocity: 0.86,
      hand: 'right',
      finger: 3,
      lyric: 'Alex Stamate',
      chordName: 'D',
      chordMidis: [62, 66, 69],
      segStartSec: 5.1,
      segEndSec: 6.07,
    },
    {
      midi: E4,
      time: 7.27,
      duration: 1.08,
      velocity: 0.88,
      hand: 'right',
      finger: 4,
      lyric: 'e tipul care m-a rănit!',
      chordName: 'Em',
      chordMidis: [64, 67, 71],
      segStartSec: 6.07,
      segEndSec: 7.28,
    },
    {
      midi: B3,
      time: 8.48,
      duration: 2.6,
      velocity: 0.86,
      hand: 'right',
      finger: 1,
      lyric: 'e tipul care m-a rănit!',
      chordName: 'B5',
      chordMidis: [59, 66, 71],
      segStartSec: 7.28,
      segEndSec: 12.0,
    },
  ];

  return finalizeSong(
    {
      id: 'hacka2-alex-stamate',
      title: 'O să strig în gura mare (HACKA_2)',
      artist: 'Alex Stamate · HACKA_2 Guided',
      difficulty: 'Beginner',
      bpm: 112,
      timeSignature: [4, 4],
      description:
        'Single-note guided demo from ~/code/piano-tests (8 steps: C4(C) → D4(D) → E4(Em) → B3(Bm) → C4(C) → D4(D) → E4(Em) → B3(B5)) with full chord & backing accompaniment.',
      source: 'hacka2',
      youtubeVideoId: DEFAULT_COMPLETION_YOUTUBE_ID,
      backingInstUrl: '/song_assets/alex_stamate_inst.wav',
      backingVoxUrl: '/song_assets/alex_stamate_vocals.wav',
    },
    notes
  );
}

/** Built-in Synthesia song library (strictly F3–F5 / MIDI 53..77). */
export const BUILTIN_SONGS: Song[] = [buildHacka2GuidedSong()];

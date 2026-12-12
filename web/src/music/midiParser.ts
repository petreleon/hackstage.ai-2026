import type { Hand, Song, SongNote } from '../types/piano';
import { MIDI_MAX, MIDI_MIN } from './pianoLayout';

interface TempoEvent {
  tick: number;
  microsecondsPerQuarter: number;
}

interface RawMidiNote {
  trackIndex: number;
  channel: number;
  rawMidi: number;
  startTick: number;
  endTick: number;
  velocity: number;
}

interface ParsedTrack {
  index: number;
  name: string;
  notes: RawMidiNote[];
}

class BinaryReader {
  private readonly view: DataView;
  private readonly bytes: Uint8Array;
  private offset: number;
  private readonly limit: number;

  constructor(buffer: ArrayBuffer, start = 0, length?: number) {
    this.view = new DataView(buffer);
    this.bytes = new Uint8Array(buffer);
    this.offset = start;
    this.limit = length !== undefined ? Math.min(buffer.byteLength, start + length) : buffer.byteLength;
  }

  get pos(): number {
    return this.offset;
  }

  get remaining(): number {
    return Math.max(0, this.limit - this.offset);
  }

  readUint8(): number {
    if (this.offset >= this.limit) {
      throw new Error('Unexpected end of MIDI data');
    }
    return this.bytes[this.offset++];
  }

  readUint16(): number {
    if (this.offset + 2 > this.limit) {
      throw new Error('Unexpected end of MIDI header');
    }
    const val = this.view.getUint16(this.offset, false);
    this.offset += 2;
    return val;
  }

  readUint32(): number {
    if (this.offset + 4 > this.limit) {
      throw new Error('Unexpected end of MIDI chunk header');
    }
    const val = this.view.getUint32(this.offset, false);
    this.offset += 4;
    return val;
  }

  readString(length: number): string {
    const safeLen = Math.min(length, this.remaining);
    let out = '';
    for (let i = 0; i < safeLen; i++) {
      out += String.fromCharCode(this.bytes[this.offset + i]);
    }
    this.offset += safeLen;
    return out;
  }

  readBytes(length: number): Uint8Array {
    const safeLen = Math.min(length, this.remaining);
    const slice = this.bytes.subarray(this.offset, this.offset + safeLen);
    this.offset += safeLen;
    return slice;
  }

  skip(length: number): void {
    this.offset = Math.min(this.limit, this.offset + Math.max(0, length));
  }

  readVLQ(): number {
    let value = 0;
    for (let i = 0; i < 4; i++) {
      if (this.remaining <= 0) {
        return value;
      }
      const b = this.readUint8();
      value = (value << 7) | (b & 0x7f);
      if ((b & 0x80) === 0) {
        return value;
      }
    }
    return value;
  }
}

/**
 * Octave-fold any MIDI pitch cleanly into the compact A4 F3–F5 range (MIDI 53..77).
 */
export function foldMidiToCompactRange(midi: number): number {
  let m = Math.round(midi);
  while (m < MIDI_MIN) {
    m += 12;
  }
  while (m > MIDI_MAX) {
    m -= 12;
  }
  return Math.max(MIDI_MIN, Math.min(MIDI_MAX, m));
}

function decodeTextBytes(bytes: Uint8Array): string {
  try {
    return new TextDecoder('utf-8', { fatal: false }).decode(bytes).replace(/\0/g, '').trim();
  } catch {
    let out = '';
    for (let i = 0; i < bytes.length; i++) {
      if (bytes[i] >= 32) {
        out += String.fromCharCode(bytes[i]);
      }
    }
    return out.trim();
  }
}

function inferHandFromTrackName(name: string): Hand | null {
  const lower = name.toLowerCase();
  if (/(^|[\s_-])(left|lh|bass|accomp|chords?)($|[\s_-])/.test(lower)) {
    return 'left';
  }
  if (/(^|[\s_-])(right|rh|melody|treble|lead|soprano)($|[\s_-])/.test(lower)) {
    return 'right';
  }
  return null;
}

function cleanTitleFromFileName(fileName: string): string {
  const base = fileName
    .replace(/^.*[\\/]/, '')
    .replace(/\.(mid|midi)$/i, '')
    .replace(/[_-]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  if (!base) {
    return 'Imported MIDI Song';
  }
  return base.replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function buildTickToSecondsConverter(
  tempoEvents: TempoEvent[],
  ticksPerQuarter: number
): (tick: number) => number {
  const sorted = [...tempoEvents].sort((a, b) => a.tick - b.tick);
  // Deduplicate identical ticks (keep last tempo change at same tick)
  const merged: TempoEvent[] = [];
  for (const ev of sorted) {
    if (merged.length > 0 && merged[merged.length - 1].tick === ev.tick) {
      merged[merged.length - 1] = ev;
    } else {
      merged.push(ev);
    }
  }
  if (merged.length === 0 || merged[0].tick > 0) {
    merged.unshift({ tick: 0, microsecondsPerQuarter: 500_000 });
  }

  interface TempoSegment {
    startTick: number;
    startSec: number;
    secPerTick: number;
  }

  const segments: TempoSegment[] = [];
  let accSec = 0;
  for (let i = 0; i < merged.length; i++) {
    const cur = merged[i];
    const secPerTick = cur.microsecondsPerQuarter / 1_000_000 / ticksPerQuarter;
    segments.push({
      startTick: cur.tick,
      startSec: accSec,
      secPerTick,
    });
    if (i + 1 < merged.length) {
      const deltaTicks = merged[i + 1].tick - cur.tick;
      accSec += deltaTicks * secPerTick;
    }
  }

  return (tick: number): number => {
    let lo = 0;
    let hi = segments.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (segments[mid].startTick <= tick) {
        lo = mid;
      } else {
        hi = mid - 1;
      }
    }
    const seg = segments[lo];
    return seg.startSec + (tick - seg.startTick) * seg.secPerTick;
  };
}

/**
 * Dependency-free Standard MIDI File (SMF format 0 & 1) parser.
 * Converts tracks, tempo maps, and note events into a playable F3–F5 Song.
 */
export function parseMidiFile(buffer: ArrayBuffer, fileName: string): Song {
  if (!buffer || buffer.byteLength < 14) {
    throw new Error('Invalid MIDI file: file is too small.');
  }

  const reader = new BinaryReader(buffer);
  const headerId = reader.readString(4);
  if (headerId !== 'MThd') {
    throw new Error('Invalid MIDI file: missing MThd header.');
  }

  const headerLength = reader.readUint32();
  const format = reader.readUint16();
  const trackCount = reader.readUint16();
  const division = reader.readUint16();

  if (headerLength > 6) {
    reader.skip(headerLength - 6);
  }

  if (format !== 0 && format !== 1 && format !== 2) {
    throw new Error(`Unsupported MIDI format: ${format}`);
  }

  let ticksPerQuarter = 480;
  if ((division & 0x8000) === 0) {
    ticksPerQuarter = Math.max(1, division);
  } else {
    // SMPTE time code fallback: frames per second * ticks per frame
    const fpsByte = (division >> 8) & 0xff;
    const fps = Math.abs(fpsByte > 127 ? fpsByte - 256 : fpsByte) || 25;
    const ticksPerFrame = division & 0xff || 40;
    ticksPerQuarter = Math.max(1, Math.round((fps * ticksPerFrame) / 2));
  }

  const tempoEvents: TempoEvent[] = [];
  let timeSignature: [number, number] = [4, 4];
  let hasTimeSignature = false;
  const parsedTracks: ParsedTrack[] = [];

  for (let t = 0; t < trackCount && reader.remaining >= 8; t++) {
    const chunkId = reader.readString(4);
    const chunkLen = reader.readUint32();
    const chunkStart = reader.pos;

    if (chunkId !== 'MTrk') {
      reader.skip(chunkLen);
      continue;
    }

    const trk = new BinaryReader(buffer, chunkStart, chunkLen);
    reader.skip(chunkLen);

    let absTick = 0;
    let runningStatus = 0;
    let trackName = '';
    const notes: RawMidiNote[] = [];
    const activeNotes = new Map<string, Array<{ startTick: number; velocity: number }>>();

    while (trk.remaining > 0) {
      const delta = trk.readVLQ();
      absTick += delta;
      if (trk.remaining <= 0) {
        break;
      }

      let statusByte = trk.readUint8();
      let firstDataByte: number | null = null;

      if (statusByte < 0x80) {
        // Running status: reuse previous status byte
        if (runningStatus === 0) {
          break;
        }
        firstDataByte = statusByte;
        statusByte = runningStatus;
      } else if (statusByte < 0xf0) {
        runningStatus = statusByte;
      } else {
        // System common / meta events clear running status in SMF
        runningStatus = 0;
      }

      if (statusByte === 0xff) {
        if (trk.remaining <= 0) break;
        const metaType = trk.readUint8();
        const metaLen = trk.readVLQ();
        const data = trk.readBytes(metaLen);

        if (metaType === 0x2f) {
          // End of Track
          break;
        } else if (metaType === 0x51 && data.length >= 3) {
          const usPerQuarter = (data[0] << 16) | (data[1] << 8) | data[2];
          if (usPerQuarter > 0) {
            tempoEvents.push({ tick: absTick, microsecondsPerQuarter: usPerQuarter });
          }
        } else if (metaType === 0x58 && data.length >= 2 && !hasTimeSignature) {
          const num = Math.max(1, data[0]);
          const den = Math.pow(2, Math.min(5, data[1]));
          timeSignature = [num, den];
          hasTimeSignature = true;
        } else if (metaType === 0x03 && !trackName) {
          trackName = decodeTextBytes(data);
        }
        continue;
      }

      if (statusByte === 0xf0 || statusByte === 0xf7) {
        const sysexLen = trk.readVLQ();
        trk.skip(sysexLen);
        continue;
      }

      const eventType = statusByte & 0xf0;
      const channel = statusByte & 0x0f;

      const readParam = (): number => {
        if (firstDataByte !== null) {
          const v = firstDataByte;
          firstDataByte = null;
          return v;
        }
        return trk.remaining > 0 ? trk.readUint8() : 0;
      };

      if (eventType === 0x80 || eventType === 0x90) {
        const pitch = readParam();
        const vel = readParam();
        // Skip GM percussion channel (channel 10 -> index 9)
        if (channel === 9) {
          continue;
        }

        const key = `${channel}:${pitch}`;
        if (eventType === 0x90 && vel > 0) {
          const queue = activeNotes.get(key) ?? [];
          queue.push({ startTick: absTick, velocity: vel / 127 });
          activeNotes.set(key, queue);
        } else {
          const queue = activeNotes.get(key);
          if (queue && queue.length > 0) {
            const started = queue.shift()!;
            notes.push({
              trackIndex: t,
              channel,
              rawMidi: pitch,
              startTick: started.startTick,
              endTick: Math.max(started.startTick + 1, absTick),
              velocity: started.velocity,
            });
          }
        }
      } else if (eventType === 0xa0 || eventType === 0xb0 || eventType === 0xe0) {
        readParam();
        readParam();
      } else if (eventType === 0xc0 || eventType === 0xd0) {
        readParam();
      }
    }

    // Close any hanging notes cleanly at the end of the track
    for (const [key, queue] of activeNotes.entries()) {
      const [chStr, pitchStr] = key.split(':');
      const ch = Number(chStr);
      const pitch = Number(pitchStr);
      for (const started of queue) {
        notes.push({
          trackIndex: t,
          channel: ch,
          rawMidi: pitch,
          startTick: started.startTick,
          endTick: Math.max(started.startTick + Math.round(ticksPerQuarter * 0.5), absTick),
          velocity: started.velocity,
        });
      }
    }

    if (notes.length > 0) {
      parsedTracks.push({
        index: t,
        name: trackName,
        notes,
      });
    }
  }

  if (parsedTracks.length === 0) {
    throw new Error('No playable piano notes found in this MIDI file.');
  }

  // Decide hand assignment per track when appropriate, else split around Middle C (MIDI 60)
  const trackHandMap = new Map<number, Hand>();
  for (const track of parsedTracks) {
    const hinted = inferHandFromTrackName(track.name);
    if (hinted) {
      trackHandMap.set(track.index, hinted);
    }
  }

  // Standard 2-track piano MIDI (e.g. Track 1 = RH, Track 2 = LH)
  if (parsedTracks.length === 2 && trackHandMap.size === 0) {
    const avg0 =
      parsedTracks[0].notes.reduce((sum, n) => sum + n.rawMidi, 0) / parsedTracks[0].notes.length;
    const avg1 =
      parsedTracks[1].notes.reduce((sum, n) => sum + n.rawMidi, 0) / parsedTracks[1].notes.length;
    if (Math.abs(avg0 - avg1) >= 4) {
      if (avg0 >= avg1) {
        trackHandMap.set(parsedTracks[0].index, 'right');
        trackHandMap.set(parsedTracks[1].index, 'left');
      } else {
        trackHandMap.set(parsedTracks[0].index, 'left');
        trackHandMap.set(parsedTracks[1].index, 'right');
      }
    }
  }

  const tickToSec = buildTickToSecondsConverter(tempoEvents, ticksPerQuarter);
  const allRawNotes = parsedTracks.flatMap((tr) => tr.notes);
  allRawNotes.sort((a, b) => a.startTick - b.startTick || a.rawMidi - b.rawMidi);

  const firstStartSec = tickToSec(allRawNotes[0].startTick);
  const leadInSec = 1.0;

  const songId = `midi-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 6)}`;
  const converted: SongNote[] = allRawNotes.map((n, idx) => {
    const startSec = Math.max(0, tickToSec(n.startTick) - firstStartSec + leadInSec);
    const endSec = Math.max(startSec + 0.08, tickToSec(n.endTick) - firstStartSec + leadInSec);
    const duration = Math.min(4.5, Math.max(0.08, endSec - startSec));
    const hand: Hand = trackHandMap.get(n.trackIndex) ?? (n.rawMidi < 60 ? 'left' : 'right');
    return {
      id: `${songId}-n-${idx}`,
      midi: foldMidiToCompactRange(n.rawMidi),
      time: Number(startSec.toFixed(4)),
      duration: Number(duration.toFixed(4)),
      velocity: Number(Math.max(0.2, Math.min(1, n.velocity)).toFixed(3)),
      hand,
    };
  });

  // De-overlap identical folded MIDI pitches while preserving musical rhythm
  const deduped: SongNote[] = [];
  const lastByMidi = new Map<number, SongNote>();

  for (const note of converted) {
    const prev = lastByMidi.get(note.midi);
    if (prev) {
      if (note.time - prev.time < 0.035) {
        // Near-simultaneous duplicate caused by octave folding: keep higher velocity
        if (note.velocity > prev.velocity) {
          prev.velocity = note.velocity;
          prev.duration = Math.max(prev.duration, note.duration);
        }
        continue;
      }
      const maxDur = note.time - prev.time - 0.025;
      if (prev.duration > maxDur) {
        prev.duration = Number(Math.max(0.05, maxDur).toFixed(4));
      }
    }
    deduped.push(note);
    lastByMidi.set(note.midi, note);
  }

  const maxEnd = deduped.reduce((acc, n) => Math.max(acc, n.time + n.duration), 1);
  const duration = Number((maxEnd + 1.0).toFixed(2));

  const initialTempoUs =
    tempoEvents.length > 0
      ? [...tempoEvents].sort((a, b) => a.tick - b.tick)[0].microsecondsPerQuarter
      : 500_000;
  const bpm = Math.max(40, Math.min(240, Math.round(60_000_000 / initialTempoUs)));

  const notesPerSec = deduped.length / Math.max(1, maxEnd - leadInSec);
  const difficulty: Song['difficulty'] =
    notesPerSec >= 4.2 ? 'Advanced' : notesPerSec >= 2.1 ? 'Intermediate' : 'Beginner';

  const namedTrack = parsedTracks.find((tr) => tr.name.length >= 2)?.name;
  const title = cleanTitleFromFileName(fileName) || namedTrack || 'Imported MIDI';

  return {
    id: songId,
    title,
    artist: 'Imported MIDI',
    difficulty,
    bpm,
    duration,
    timeSignature,
    description: `Imported from ${fileName} and octave-folded to the compact A4 F3–F5 range (${deduped.length} notes).`,
    source: 'midi',
    notes: deduped,
  };
}

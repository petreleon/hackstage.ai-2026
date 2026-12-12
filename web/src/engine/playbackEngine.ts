import { pianoSynth } from '../audio/pianoSynth';
import type {
  Hand,
  HitFeedback,
  PlayMode,
  PlaybackSnapshot,
  ScoreStats,
  Song,
  SongNote,
} from '../types/piano';

export interface PlaybackEngineCallbacks {
  onAutoNoteOn?: (note: SongNote) => void;
  onAutoNoteOff?: (note: SongNote) => void;
  onHitFeedback?: (fb: HitFeedback) => void;
  onSongComplete?: (stats: ScoreStats) => void;
  onMetronomeTick?: (accent: boolean) => void;
}

const PERFECT_WINDOW_SEC = 0.095;
const GOOD_WINDOW_SEC = 0.21;
const PRACTICE_CHORD_TOLERANCE_SEC = 0.045;
const PRACTICE_EARLY_HIT_WINDOW_SEC = 0.22;

function createEmptyStats(): ScoreStats {
  return {
    score: 0,
    streak: 0,
    maxStreak: 0,
    perfect: 0,
    good: 0,
    miss: 0,
    totalHit: 0,
    accuracy: 100,
  };
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

/**
 * High-precision Synthesia playback, Practice (Wait), Rhythm grading, and Freeplay engine.
 * Driven from requestAnimationFrame via `update(dtSec)`.
 */
export class PlaybackEngine {
  public onAutoNoteOn?: (note: SongNote) => void;
  public onAutoNoteOff?: (note: SongNote) => void;
  public onHitFeedback?: (fb: HitFeedback) => void;
  public onSongComplete?: (stats: ScoreStats) => void;
  public onMetronomeTick?: (accent: boolean) => void;

  private song: Song | null = null;
  private playMode: PlayMode = 'watch';
  private isPlaying = false;
  private currentTime = 0;
  private tempoScale = 1.0;
  private loopStart: number | null = null;
  private loopEnd: number | null = null;
  private activeHands: { left: boolean; right: boolean } = { left: true, right: true };
  private metronomeEnabled = false;

  private isWaitingForInput = false;
  private waitingMidis: number[] = [];
  private waitingNoteIds: string[] = [];
  private stats: ScoreStats = createEmptyStats();

  // Internal per-note tracking sets
  private triggeredAutoIds = new Set<string>();
  private activeAutoNotes = new Map<string, SongNote>();
  private judgedNoteIds = new Set<string>();
  private satisfiedPracticeIds = new Set<string>();

  private lastBeatIndex = -1;
  private feedbackCounter = 1;
  private completedCurrentRun = false;

  constructor(initialSong?: Song, callbacks?: PlaybackEngineCallbacks) {
    if (callbacks) {
      this.setCallbacks(callbacks);
    }
    if (initialSong) {
      this.setSong(initialSong);
    }
  }

  setCallbacks(callbacks: PlaybackEngineCallbacks): void {
    this.onAutoNoteOn = callbacks.onAutoNoteOn;
    this.onAutoNoteOff = callbacks.onAutoNoteOff;
    this.onHitFeedback = callbacks.onHitFeedback;
    this.onSongComplete = callbacks.onSongComplete;
    this.onMetronomeTick = callbacks.onMetronomeTick;
  }

  setSong(song: Song): void {
    this.releaseAllAutoNotes();
    this.song = song;
    this.isPlaying = false;
    this.currentTime = 0;
    this.loopStart = null;
    this.loopEnd = null;
    this.resetProgressState(0);
  }

  getSong(): Song | null {
    return this.song;
  }

  setPlayMode(mode: PlayMode): void {
    if (this.playMode === mode) {
      return;
    }
    this.releaseAllAutoNotes();
    this.playMode = mode;
    this.isWaitingForInput = false;
    this.waitingMidis = [];
    this.waitingNoteIds = [];

    if (mode === 'freeplay') {
      this.isPlaying = false;
    } else {
      // Mark past notes up to currentTime cleanly so switching mid-song never floods events
      this.syncPassedSetsForSeek(this.currentTime);
    }
  }

  setPlaying(playing: boolean): void {
    if (this.playMode === 'freeplay') {
      this.isPlaying = false;
      return;
    }
    if (!this.song) {
      this.isPlaying = false;
      return;
    }

    if (playing && this.currentTime >= this.song.duration - 0.05) {
      this.restart();
      this.isPlaying = true;
      return;
    }

    if (!playing) {
      this.releaseAllAutoNotes();
    }
    this.isPlaying = playing;
    this.lastBeatIndex = this.computeBeatIndex(this.currentTime);
  }

  seek(timeSec: number): void {
    const maxTime = this.song ? this.song.duration : 0;
    const clamped = clamp(timeSec, 0, maxTime);
    this.releaseAllAutoNotes();
    this.currentTime = clamped;
    this.isWaitingForInput = false;
    this.waitingMidis = [];
    this.waitingNoteIds = [];
    this.completedCurrentRun = false;
    this.syncPassedSetsForSeek(clamped);
    this.lastBeatIndex = this.computeBeatIndex(clamped);
  }

  restart(): void {
    this.releaseAllAutoNotes();
    this.currentTime = 0;
    this.resetProgressState(0);
  }

  setTempoScale(scale: number): void {
    this.tempoScale = clamp(scale, 0.25, 2.0);
  }

  setLoop(start: number | null, end: number | null): void {
    if (start !== null && end !== null && end > start + 0.25) {
      this.loopStart = Math.max(0, start);
      this.loopEnd = this.song ? Math.min(this.song.duration, end) : end;
    } else if (start !== null && end === null) {
      this.loopStart = Math.max(0, start);
      this.loopEnd = null;
    } else {
      this.loopStart = null;
      this.loopEnd = null;
    }
  }

  setActiveHands(hands: { left: boolean; right: boolean }): void {
    this.activeHands = { left: Boolean(hands.left), right: Boolean(hands.right) };

    // Release auto notes whose hand state changed
    for (const [id, note] of Array.from(this.activeAutoNotes.entries())) {
      if (!this.shouldAutoPlayNote(note)) {
        this.activeAutoNotes.delete(id);
        this.onAutoNoteOff?.(note);
      }
    }

    // Re-evaluate waiting notes in practice mode if user muted the waiting hand
    if (this.playMode === 'practice' && this.isWaitingForInput && this.song) {
      const remaining = this.waitingNoteIds.filter((id) => {
        const note = this.song!.notes.find((n) => n.id === id);
        return (
          note !== undefined &&
          this.isUserControlledHand(note.hand) &&
          !this.satisfiedPracticeIds.has(id)
        );
      });
      this.waitingNoteIds = remaining;
      this.waitingMidis = this.extractUniqueMidis(remaining);
      if (this.waitingNoteIds.length === 0) {
        this.isWaitingForInput = false;
      }
    }
  }

  setMetronome(enabled: boolean): void {
    this.metronomeEnabled = Boolean(enabled);
    this.lastBeatIndex = this.computeBeatIndex(this.currentTime);
  }

  update(dtSec: number): void {
    if (!this.song || !this.isPlaying || this.playMode === 'freeplay') {
      return;
    }

    const safeDt = clamp(dtSec, 0, 0.1);
    if (safeDt <= 0) {
      return;
    }

    const songDt = safeDt * this.tempoScale;
    const prevTime = this.currentTime;
    const candidateTime = prevTime + songDt;

    // Practice (Wait) Mode: freeze cleanly at the hit line until required active-hand keys are pressed
    if (this.playMode === 'practice') {
      if (this.isWaitingForInput) {
        this.releaseExpiredAutoNotes(this.currentTime);
        return;
      }

      const nextGroup = this.findNextPracticeWaitGroup(prevTime, candidateTime);
      if (nextGroup) {
        const targetTime = Math.max(prevTime, nextGroup.groupTime);
        this.currentTime = targetTime;
        this.processAutoNotes(prevTime, targetTime);
        this.processMetronome(targetTime);
        this.waitingNoteIds = nextGroup.notes.map((n) => n.id);
        this.waitingMidis = this.extractUniqueMidis(this.waitingNoteIds);
        this.isWaitingForInput = this.waitingNoteIds.length > 0;
        return;
      }
    }

    // Advance playback clock
    this.currentTime = candidateTime;

    // Trigger and release auto-played notes (Watch: enabled hands; Practice/Rhythm: disabled hands)
    this.processAutoNotes(prevTime, this.currentTime);

    // Rhythm mode: mark unhit active-hand notes past the late window as 'miss'
    if (this.playMode === 'rhythm') {
      this.processRhythmMisses(this.currentTime);
    }

    // Metronome click on beat crossings
    this.processMetronome(this.currentTime);

    // Handle A-B loop repeat
    if (
      this.loopStart !== null &&
      this.loopEnd !== null &&
      this.loopEnd > this.loopStart + 0.25 &&
      this.currentTime >= this.loopEnd
    ) {
      this.seek(this.loopStart);
      return;
    }

    // Handle end of song
    if (this.currentTime >= this.song.duration) {
      this.currentTime = this.song.duration;
      this.releaseAllAutoNotes();
      this.isPlaying = false;
      this.isWaitingForInput = false;
      this.waitingMidis = [];
      this.waitingNoteIds = [];
      if (!this.completedCurrentRun) {
        this.completedCurrentRun = true;
        this.onSongComplete?.({ ...this.stats });
      }
    }
  }

  handleUserNoteOn(midi: number, _velocity = 0.85): void {
    if (!this.song || this.playMode === 'watch' || this.playMode === 'freeplay') {
      return;
    }

    if (this.playMode === 'practice') {
      this.handlePracticeNoteOn(midi);
      return;
    }

    if (this.playMode === 'rhythm') {
      this.handleRhythmNoteOn(midi);
    }
  }

  handleUserNoteOff(_midi: number): void {
    // Reserved for future hold-duration grading; Practice & Rhythm advance on note onset
  }

  getSnapshot(): PlaybackSnapshot {
    return {
      currentTime: this.currentTime,
      isPlaying: this.isPlaying,
      isWaitingForInput: this.isWaitingForInput,
      waitingMidis: [...this.waitingMidis],
      tempoScale: this.tempoScale,
      loopStart: this.loopStart,
      loopEnd: this.loopEnd,
      playMode: this.playMode,
      activeHands: { ...this.activeHands },
      stats: { ...this.stats },
    };
  }

  /**
   * Optional Follow-the-Glow helper returning upcoming active-hand notes within `windowSec`.
   */
  getUpcomingMidis(windowSec = 0.45): Record<number, Hand> {
    const out: Record<number, Hand> = {};
    if (!this.song || this.playMode === 'freeplay') {
      return out;
    }
    const t0 = this.currentTime - 0.02;
    const t1 = this.currentTime + Math.max(0.05, windowSec);
    for (const note of this.song.notes) {
      if (note.time > t1) {
        break;
      }
      if (note.time < t0) {
        continue;
      }
      if (!this.activeHands[note.hand]) {
        continue;
      }
      if (this.playMode === 'practice' && this.satisfiedPracticeIds.has(note.id)) {
        continue;
      }
      if (out[note.midi] === undefined) {
        out[note.midi] = note.hand;
      }
    }
    return out;
  }

  /**
   * Returns the most recent lyric cue at or just before `currentTime` (used by HACKA_2 song).
   */
  getActiveLyric(): string | null {
    if (!this.song) {
      return null;
    }
    let active: string | null = null;
    for (const note of this.song.notes) {
      if (note.time > this.currentTime + 0.08) {
        break;
      }
      if (note.lyric) {
        active = note.lyric;
      }
    }
    return active;
  }

  // --------------------------------------------------------------------------
  // Internal helpers
  // --------------------------------------------------------------------------

  private isUserControlledHand(hand: Hand): boolean {
    return this.activeHands[hand];
  }

  private shouldAutoPlayNote(note: SongNote): boolean {
    if (this.playMode === 'watch') {
      return this.activeHands[note.hand];
    }
    if (this.playMode === 'practice' || this.playMode === 'rhythm') {
      // Auto-play the accompaniment hand that the user has toggled OFF
      return !this.activeHands[note.hand];
    }
    return false;
  }

  private resetProgressState(atTime: number): void {
    this.isWaitingForInput = false;
    this.waitingMidis = [];
    this.waitingNoteIds = [];
    this.stats = createEmptyStats();
    this.completedCurrentRun = false;
    this.triggeredAutoIds.clear();
    this.activeAutoNotes.clear();
    this.judgedNoteIds.clear();
    this.satisfiedPracticeIds.clear();
    this.syncPassedSetsForSeek(atTime);
    this.lastBeatIndex = this.computeBeatIndex(atTime);
  }

  private syncPassedSetsForSeek(atTime: number): void {
    this.triggeredAutoIds.clear();
    this.judgedNoteIds.clear();
    this.satisfiedPracticeIds.clear();
    if (!this.song) {
      return;
    }
    const cutoff = atTime - 0.015;
    for (const note of this.song.notes) {
      if (note.time < cutoff) {
        this.triggeredAutoIds.add(note.id);
        this.judgedNoteIds.add(note.id);
        this.satisfiedPracticeIds.add(note.id);
      }
    }
  }

  private processAutoNotes(_prevTime: number, nowTime: number): void {
    if (!this.song) {
      return;
    }
    for (const note of this.song.notes) {
      if (note.time > nowTime) {
        break;
      }
      if (this.triggeredAutoIds.has(note.id)) {
        continue;
      }
      if (this.shouldAutoPlayNote(note)) {
        this.triggeredAutoIds.add(note.id);
        this.activeAutoNotes.set(note.id, note);
        this.onAutoNoteOn?.(note);
      }
    }
    this.releaseExpiredAutoNotes(nowTime);
  }

  private releaseExpiredAutoNotes(nowTime: number): void {
    for (const [id, note] of Array.from(this.activeAutoNotes.entries())) {
      if (note.time + note.duration <= nowTime) {
        this.activeAutoNotes.delete(id);
        this.onAutoNoteOff?.(note);
      }
    }
  }

  private releaseAllAutoNotes(): void {
    for (const note of this.activeAutoNotes.values()) {
      this.onAutoNoteOff?.(note);
    }
    this.activeAutoNotes.clear();
  }

  private findNextPracticeWaitGroup(
    prevTime: number,
    nextTime: number
  ): { groupTime: number; notes: SongNote[] } | null {
    if (!this.song) {
      return null;
    }
    let first: SongNote | null = null;
    for (const note of this.song.notes) {
      if (note.time > nextTime) {
        break;
      }
      if (!this.isUserControlledHand(note.hand)) {
        continue;
      }
      if (this.satisfiedPracticeIds.has(note.id)) {
        continue;
      }
      if (note.time >= prevTime - 0.05) {
        first = note;
        break;
      }
    }

    if (!first) {
      return null;
    }

    const groupTime = first.time;
    const groupNotes: SongNote[] = [];
    for (const note of this.song.notes) {
      if (note.time > groupTime + PRACTICE_CHORD_TOLERANCE_SEC) {
        break;
      }
      if (
        note.time >= groupTime - 0.005 &&
        this.isUserControlledHand(note.hand) &&
        !this.satisfiedPracticeIds.has(note.id)
      ) {
        groupNotes.push(note);
      }
    }

    return groupNotes.length > 0 ? { groupTime, notes: groupNotes } : null;
  }

  private handlePracticeNoteOn(midi: number): void {
    if (!this.song) {
      return;
    }

    if (this.isWaitingForInput && this.waitingNoteIds.length > 0) {
      const matchedIds: string[] = [];
      for (const id of this.waitingNoteIds) {
        const note = this.song.notes.find((n) => n.id === id);
        if (note && note.midi === midi && !this.satisfiedPracticeIds.has(id)) {
          matchedIds.push(id);
        }
      }
      if (matchedIds.length > 0) {
        for (const id of matchedIds) {
          this.satisfiedPracticeIds.add(id);
        }
        this.recordHit('perfect', midi);

        this.waitingNoteIds = this.waitingNoteIds.filter((id) => !this.satisfiedPracticeIds.has(id));
        this.waitingMidis = this.extractUniqueMidis(this.waitingNoteIds);
        if (this.waitingNoteIds.length === 0) {
          this.isWaitingForInput = false;
        }
      }
      return;
    }

    // Allow fluent slightly-early hits right before a note reaches the strike line
    if (this.isPlaying) {
      const earlyLimit = this.currentTime + PRACTICE_EARLY_HIT_WINDOW_SEC * Math.max(0.75, this.tempoScale);
      for (const note of this.song.notes) {
        if (note.time > earlyLimit) {
          break;
        }
        if (
          note.time >= this.currentTime - 0.04 &&
          note.midi === midi &&
          this.isUserControlledHand(note.hand) &&
          !this.satisfiedPracticeIds.has(note.id)
        ) {
          this.satisfiedPracticeIds.add(note.id);
          this.recordHit('perfect', midi);
          return;
        }
      }
    }
  }

  private handleRhythmNoteOn(midi: number): void {
    if (!this.song || !this.isPlaying) {
      return;
    }
    const scale = Math.max(0.5, this.tempoScale);
    let bestNote: SongNote | null = null;
    let bestDeltaSec = Infinity;

    for (const note of this.song.notes) {
      if (!this.isUserControlledHand(note.hand)) {
        continue;
      }
      if (this.judgedNoteIds.has(note.id)) {
        continue;
      }
      if (note.midi !== midi) {
        continue;
      }
      const deltaSec = Math.abs(note.time - this.currentTime) / scale;
      if (deltaSec <= GOOD_WINDOW_SEC && deltaSec < bestDeltaSec) {
        bestDeltaSec = deltaSec;
        bestNote = note;
      }
    }

    if (!bestNote) {
      return;
    }

    this.judgedNoteIds.add(bestNote.id);
    const kind: HitFeedback['kind'] = bestDeltaSec <= PERFECT_WINDOW_SEC ? 'perfect' : 'good';
    this.recordHit(kind, midi);
  }

  private processRhythmMisses(nowTime: number): void {
    if (!this.song) {
      return;
    }
    const scale = Math.max(0.5, this.tempoScale);
    const missCutoff = nowTime - GOOD_WINDOW_SEC * scale;

    for (const note of this.song.notes) {
      if (note.time >= missCutoff) {
        break;
      }
      if (!this.isUserControlledHand(note.hand)) {
        continue;
      }
      if (this.judgedNoteIds.has(note.id)) {
        continue;
      }
      this.judgedNoteIds.add(note.id);
      this.recordMiss(note.midi);
    }
  }

  private recordHit(kind: 'perfect' | 'good', midi: number): void {
    this.stats.streak += 1;
    if (this.stats.streak > this.stats.maxStreak) {
      this.stats.maxStreak = this.stats.streak;
    }
    this.stats.totalHit += 1;
    const multiplier = 1 + Math.min(3, Math.floor(this.stats.streak / 10)) * 0.25;
    if (kind === 'perfect') {
      this.stats.perfect += 1;
      this.stats.score += Math.round(100 * multiplier);
    } else {
      this.stats.good += 1;
      this.stats.score += Math.round(60 * multiplier);
    }
    this.recomputeAccuracy();
    this.emitHitFeedback(midi, kind);
  }

  private recordMiss(midi: number): void {
    this.stats.miss += 1;
    this.stats.streak = 0;
    this.recomputeAccuracy();
    this.emitHitFeedback(midi, 'miss');
  }

  private recomputeAccuracy(): void {
    const judged = this.stats.perfect + this.stats.good + this.stats.miss;
    if (judged === 0) {
      this.stats.accuracy = 100;
      return;
    }
    this.stats.accuracy = Math.round(((this.stats.perfect + this.stats.good) / judged) * 100);
  }

  private emitHitFeedback(midi: number, kind: HitFeedback['kind']): void {
    const fb: HitFeedback = {
      id: this.feedbackCounter++,
      midi,
      kind,
      timestamp: typeof performance !== 'undefined' ? performance.now() : Date.now(),
    };
    this.onHitFeedback?.(fb);
  }

  private computeBeatIndex(timeSec: number): number {
    if (!this.song || this.song.bpm <= 0) {
      return -1;
    }
    return Math.floor((timeSec * this.song.bpm) / 60);
  }

  private processMetronome(nowTime: number): void {
    if (!this.metronomeEnabled || !this.song) {
      return;
    }
    const beatIndex = this.computeBeatIndex(nowTime);
    if (beatIndex > this.lastBeatIndex && beatIndex >= 0) {
      this.lastBeatIndex = beatIndex;
      const beatsPerMeasure = Math.max(1, this.song.timeSignature[0]);
      const accent = beatIndex % beatsPerMeasure === 0;
      if (this.onMetronomeTick) {
        this.onMetronomeTick(accent);
      } else {
        pianoSynth.playMetronomeTick(accent);
      }
    }
  }

  private extractUniqueMidis(noteIds: string[]): number[] {
    if (!this.song) {
      return [];
    }
    const set = new Set<number>();
    for (const id of noteIds) {
      const note = this.song.notes.find((n) => n.id === id);
      if (note) {
        set.add(note.midi);
      }
    }
    return Array.from(set).sort((a, b) => a - b);
  }
}

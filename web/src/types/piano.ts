/**
 * Shared TypeScript contracts for PaperSynthesia (Compact A4 F3–F5).
 * Aligned with HACKA_2's 25-key compact A4 sheet geometry and Web Audio / Synthesia engine.
 */

export type Hand = 'left' | 'right';

export type PlayMode = 'practice';

export type TimbreId = 'grand' | 'warm' | 'bright';

export type PaperLockState = 'DISCONNECTED' | 'SEARCHING' | 'HOLD' | 'LOCKED';

export type PaperBendSim = 'none' | 'arch' | 'crease' | 'wave';

export type PaperSourceMode = 'browser' | 'camera' | 'video' | 'sim';

/** Individually tracked polygon for one of the 25 A4 piano keys (supports bent/curved sheets). */
export interface TrackedKeyPolygon {
  midi: number;
  noteName: string;
  isBlack: boolean;
  /** Four polygon corners [x, y] in normalized camera frame coordinates [0..1] (TL, TR, BR, BL). */
  quadNorm: Array<[number, number]>;
  /** Per-key tracking confidence in [0, 1]. */
  confidence: number;
  /** True when the key is currently occluded by a hand/finger and held via temporal prediction. */
  occluded: boolean;
  /** Displacement in pixels from the flat-homography reference position. */
  deviationPx: number;
}

/** Normalized keyboard key geometry for exact 1:1 waterfall <-> keyboard alignment. */
export interface PianoKeyDef {
  midi: number;
  noteName: string;
  octave: number;
  isBlack: boolean;
  /** Zero-based index among the 15 white keys (for black keys, the immediately preceding white key index). */
  whiteIndex: number;
  /** Left edge in keyboard-normalized [0, 1] horizontal coordinates. */
  xNorm: number;
  /** Key width in keyboard-normalized [0, 1] horizontal coordinates. */
  widthNorm: number;
  /** Key height relative to white-key height (1.0 for white keys, 73/118 for black keys). */
  heightNorm: number;
  /** Optional display label for the ergonomic PC keyboard shortcut (e.g. "Z", "S", "T"). */
  pcKey?: string;
}

/** Single scheduled note event in a song arrangement. */
export interface SongNote {
  id: string;
  midi: number;
  /** Note onset time in seconds from song start. */
  time: number;
  /** Note duration in seconds. */
  duration: number;
  /** Normalized MIDI velocity in (0, 1]. */
  velocity: number;
  hand: Hand;
  /** Suggested piano finger number (1 = thumb .. 5 = pinky). */
  finger?: number;
  /** Optional syllable or lyric cue displayed on the stage. */
  lyric?: string;
  /** Optional guided accompaniment chord label (e.g., "C", "Em"). */
  chordName?: string;
  /** Accompanying chord MIDI pitches triggered on practice match. */
  chordMidis?: number[];
  /** Optional Wait-for-You backing stem segment bounds in seconds. */
  segStartSec?: number;
  segEndSec?: number;
}

/** Complete playable song arrangement constrained to F3–F5 (MIDI 53..77). */
export interface Song {
  id: string;
  title: string;
  artist: string;
  difficulty: 'Beginner' | 'Intermediate' | 'Advanced';
  bpm: number;
  duration: number;
  timeSignature: [number, number];
  description: string;
  source?: 'hacka2' | 'builtin' | 'midi';
  youtubeVideoId?: string;
  backingInstUrl?: string;
  backingVoxUrl?: string;
  notes: SongNote[];
}

/** Live depressed key state used by the waterfall stage and piano keyboard. */
export interface ActiveKeyState {
  midi: number;
  velocity: number;
  source: 'user' | 'auto' | 'paper' | 'midi';
  hand?: Hand;
  startedAt: number;
}

/** Cumulative performance metrics for Practice and Rhythm modes. */
export interface ScoreStats {
  score: number;
  streak: number;
  maxStreak: number;
  perfect: number;
  good: number;
  miss: number;
  totalHit: number;
  /** Accuracy percentage in [0, 100]. */
  accuracy: number;
}

/** Transient hit-judgment event rendered at the Synthesia strike line. */
export interface HitFeedback {
  id: number;
  midi: number;
  kind: 'perfect' | 'good' | 'miss';
  timestamp: number;
}

/** Normalized [0, 1] x [0, 1] fingertip contact telemetry from HACKA_2 A4 sheet tracking. */
export interface PaperFingerOverlay {
  id: number;
  /** Horizontal normalized 4-dot sheet coordinate [0, 1]. */
  u: number;
  /** Vertical normalized 4-dot sheet coordinate [0, 1]. */
  v: number;
  /** Optional horizontal camera frame normalized coordinate [0, 1]. */
  xNorm?: number;
  /** Optional vertical camera frame normalized coordinate [0, 1]. */
  yNorm?: number;
  pressed: boolean;
  midi?: number;
  /** Contact-shadow model press probability in [0, 1]. */
  shadowProb?: number;
  /** Local contact-shadow core opacity/intensity in [0, 1]. */
  shadowIntensity?: number;
}

/** Connection and optical tracking telemetry for the A4 Paper Piano bridge. */
export interface PaperStatus {
  state: PaperLockState;
  fps: number;
  dotsVisible: number;
  calibrated: boolean;
  darkModeBoost: boolean;
  wsUrl: string;
  simulated: boolean;
  activeFingers: PaperFingerOverlay[];
  /** Number of individual keys currently locked (out of totalKeys, typically 25). */
  keysLocked?: number;
  /** Total expected keys on the compact A4 sheet (25). */
  totalKeys?: number;
  /** Root-mean-square per-key deviation in pixels from a flat planar homography. */
  bendRmsPx?: number;
  /** Maximum per-key deviation in pixels from a flat planar homography. */
  bendMaxPx?: number;
  /** True when non-planar sheet bending/creasing is detected. */
  isBent?: boolean;
  /** Live MJPEG stream URL from the Python vision backend (null when offline/simulated). */
  videoUrl?: string | null;
  /** Active video/tracking input source mode. */
  sourceMode?: PaperSourceMode;
  /** Active synthetic bend deformation test mode. */
  bendSim?: PaperBendSim;
  /** Individual polygons for each detected key (up to 25). */
  trackedKeys?: TrackedKeyPolygon[];
  /** Loaded BentContactShadowNet model name/version string (null if unavailable). */
  shadowModel?: string | null;
  /** True when BentContactShadowNet TFLite model is active. */
  shadowModelLoaded?: boolean;
  /** Average per-finger contact-shadow inference latency in milliseconds. */
  shadowLatencyMs?: number;
  /** True while the Python backend is actively recording raw_cam.mp4, overlay_cam.mp4, and events.jsonl. */
  recording?: boolean;
  /** Elapsed recording duration in seconds while recording is active. */
  recordingDurationSec?: number;
  /** Total frames written during the active recording session. */
  recordingFrames?: number;
  /** Relative path of the active recording directory (null when idle). */
  recordingDir?: string | null;
  /** Relative path of the most recently completed recording directory (null if none yet). */
  lastRecordingDir?: string | null;
  /** Active vision engine backend ('browser' = client LiteRT WASM, 'ws' = Python WS, 'sim' = demo simulator). */
  engineMode?: 'browser' | 'ws' | 'sim';
  /** Active camera facing mode when running in Browser AI mode. */
  cameraFacing?: 'environment' | 'user';
  /** True while Browser AI LiteRT WASM models or camera stream are initializing. */
  browserLoading?: boolean;
  /** Non-fatal error string if Browser AI camera or model loading fails. */
  browserError?: string | null;
}

/** Immutable snapshot of PlaybackEngine state synchronized into React UI. */
export interface PlaybackSnapshot {
  currentTime: number;
  isPlaying: boolean;
  isWaitingForInput: boolean;
  waitingMidis: number[];
  tempoScale: number;
  loopStart: number | null;
  loopEnd: number | null;
  playMode: PlayMode;
  activeHands: { left: boolean; right: boolean };
  stats: ScoreStats;
}

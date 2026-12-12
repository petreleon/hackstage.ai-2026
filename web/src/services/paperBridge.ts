import {
  A4_CANVAS_H_MM,
  A4_CANVAS_W_MM,
  A4_PIANO_BOUNDS,
  MIDI_MAX,
  MIDI_MIN,
  PIANO_KEYS,
  midiToA4Point,
} from '../music/pianoLayout';
import type {
  PaperBendSim,
  PaperFingerOverlay,
  PaperLockState,
  PaperSourceMode,
  PaperStatus,
  TrackedKeyPolygon,
} from '../types/piano';

export type PaperCommandAction =
  | 'set_dark_boost'
  | 'reset_keys'
  | 'calibrate_c4'
  | 'set_bend_sim'
  | 'set_source'
  | 'start_recording'
  | 'stop_recording'
  | 'shutdown';

export interface PaperBridgeCallbacks {
  onNoteOn?: (midi: number, velocity: number, source: 'paper' | 'midi') => void;
  onNoteOff?: (midi: number, source: 'paper' | 'midi') => void;
  onStatusChange?: (status: PaperStatus) => void;
  onMidiDevicesChange?: (deviceNames: string[]) => void;
}

export function getDefaultPaperWsUrl(): string {
  if (typeof window !== 'undefined' && window.location.hostname) {
    return `ws://${window.location.hostname}:8765`;
  }
  return 'ws://localhost:8765';
}

export const DEFAULT_PAPER_WS_URL = getDefaultPaperWsUrl();

/**
 * Rewrite localhost/127.0.0.1 backend URLs (such as MJPEG videoUrl or /shutdown)
 * to match the current LAN hostname when accessed from an iPhone/iPad over Wi-Fi.
 */
export function resolveLanUrl(rawUrl: string | null | undefined): string | null {
  if (!rawUrl) return null;
  if (typeof window === 'undefined') return rawUrl;
  const pageHost = window.location.hostname;
  if (!pageHost || pageHost === 'localhost' || pageHost === '127.0.0.1' || pageHost === '::1') {
    return rawUrl;
  }
  try {
    const parsed = new URL(rawUrl);
    if (parsed.hostname === 'localhost' || parsed.hostname === '127.0.0.1') {
      parsed.hostname = pageHost;
      return parsed.toString();
    }
    return rawUrl;
  } catch {
    return rawUrl;
  }
}

// Canonical A4 landscape reference page dimensions (matches HACKA_2/piano_geometry.py)
const PAGE_W_MM = 297.0;
const PAGE_H_MM = 210.0;
const DOT_MARGIN_MM = 16.0;
const REF_FRAME_W_PX = 1280.0;
const REF_FRAME_H_PX = 720.0;

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function clampVelocity(raw: unknown): number {
  const n = typeof raw === 'number' && Number.isFinite(raw) ? raw : 0.8;
  if (n > 1) return Math.max(0.1, Math.min(1, n / 127));
  return Math.max(0.1, Math.min(1, n));
}

function normalizeLockState(raw: unknown): PaperLockState {
  if (raw === 'LOCKED' || raw === 'HOLD' || raw === 'SEARCHING' || raw === 'DISCONNECTED') {
    return raw;
  }
  return 'SEARCHING';
}

function normalizeBendSim(raw: unknown): PaperBendSim {
  if (raw === 'none' || raw === 'arch' || raw === 'crease' || raw === 'wave') {
    return raw;
  }
  return 'none';
}

function normalizeSourceMode(raw: unknown): PaperSourceMode | undefined {
  if (raw === 'camera' || raw === 'video' || raw === 'sim') {
    return raw;
  }
  if (raw === 'recording') {
    return 'video';
  }
  return undefined;
}

/**
 * Convert 4-dot sheet normalized coordinate (u, v) in [0, 1]^2 to simulated A4 camera
 * frame normalized coordinates [0, 1]^2 (with sheet filling the frame cleanly).
 */
function a4UVToSimFrameNorm(u: number, v: number): [number, number] {
  const xMm = DOT_MARGIN_MM + u * A4_CANVAS_W_MM;
  const yMm = DOT_MARGIN_MM + v * A4_CANVAS_H_MM;
  return [xMm / PAGE_W_MM, yMm / PAGE_H_MM];
}

/**
 * Apply realistic non-planar bent-paper displacement to a normalized [0, 1]^2 point
 * for the offline Demo Simulator ('arch' | 'crease' | 'wave').
 */
export function deformSimFramePoint(
  x: number,
  y: number,
  bendSim: PaperBendSim
): [number, number] {
  if (bendSim === 'none') {
    return [x, y];
  }

  // Normalized horizontal position across the keyboard [0..1]
  const boardX0 = (DOT_MARGIN_MM + A4_PIANO_BOUNDS.u0 * A4_CANVAS_W_MM) / PAGE_W_MM;
  const boardX1 = (DOT_MARGIN_MM + A4_PIANO_BOUNDS.u1 * A4_CANVAS_W_MM) / PAGE_W_MM;
  const t = clamp01((x - boardX0) / Math.max(1e-4, boardX1 - boardX0));
  const yCentered = y - 0.5;

  if (bendSim === 'arch') {
    // Smooth convex arch lifting the center of the A4 sheet upward with mild foreshortening
    const arch = Math.sin(Math.PI * t);
    const dx = -0.012 * Math.sin(2 * Math.PI * t) * (1 - 0.3 * Math.abs(yCentered));
    const dy = -0.072 * arch * (1 - 0.18 * yCentered);
    return [clamp01(x + dx), clamp01(y + dy)];
  }

  if (bendSim === 'crease') {
    // Distinct central fold crease near C4/D4 (t ≈ 0.48)
    const foldCenter = 0.48;
    const dist = Math.abs(t - foldCenter) / 0.52;
    const tent = Math.max(0, 1 - dist);
    const side = t < foldCenter ? -1 : 1;
    const dx = -side * 0.014 * tent;
    const dy = -0.068 * tent + 0.012 * (yCentered * side);
    return [clamp01(x + dx), clamp01(y + dy)];
  }

  // 'wave': gentle sinusoidal S-ripple across the sheet
  const wave = Math.sin(2 * Math.PI * t);
  const dx = 0.01 * Math.cos(2 * Math.PI * t);
  const dy = 0.052 * wave + 0.014 * Math.sin(Math.PI * t) * yCentered;
  return [clamp01(x + dx), clamp01(y + dy)];
}

/**
 * Generate all 25 individual TrackedKeyPolygon entries for Simulator mode,
 * with realistic per-key corner deformation and pixel deviation metrics.
 */
export function buildSimulatedTrackedKeys(bendSim: PaperBendSim): {
  trackedKeys: TrackedKeyPolygon[];
  bendRmsPx: number;
  bendMaxPx: number;
  isBent: boolean;
} {
  const boardW = A4_PIANO_BOUNDS.u1 - A4_PIANO_BOUNDS.u0;
  const boardH = A4_PIANO_BOUNDS.v1 - A4_PIANO_BOUNDS.v0;

  let sqSum = 0;
  let maxDev = 0;

  const trackedKeys: TrackedKeyPolygon[] = PIANO_KEYS.map((k) => {
    const u0 = A4_PIANO_BOUNDS.u0 + k.xNorm * boardW;
    const u1 = A4_PIANO_BOUNDS.u0 + (k.xNorm + k.widthNorm) * boardW;
    const v0 = A4_PIANO_BOUNDS.v0;
    const v1 = A4_PIANO_BOUNDS.v0 + k.heightNorm * boardH;

    const flatCorners: Array<[number, number]> = [
      a4UVToSimFrameNorm(u0, v0),
      a4UVToSimFrameNorm(u1, v0),
      a4UVToSimFrameNorm(u1, v1),
      a4UVToSimFrameNorm(u0, v1),
    ];

    const bentCorners: Array<[number, number]> = flatCorners.map(([fx, fy]) =>
      deformSimFramePoint(fx, fy, bendSim)
    );

    let keySq = 0;
    for (let i = 0; i < 4; i++) {
      const dxPx = (bentCorners[i][0] - flatCorners[i][0]) * REF_FRAME_W_PX;
      const dyPx = (bentCorners[i][1] - flatCorners[i][1]) * REF_FRAME_H_PX;
      keySq += dxPx * dxPx + dyPx * dyPx;
    }
    const deviationPx = Number(Math.sqrt(keySq / 4).toFixed(1));
    sqSum += deviationPx * deviationPx;
    if (deviationPx > maxDev) maxDev = deviationPx;

    return {
      midi: k.midi,
      noteName: k.noteName,
      isBlack: k.isBlack,
      quadNorm: bentCorners,
      confidence: bendSim === 'none' ? 0.99 : Number((0.94 + (k.isBlack ? 0.03 : 0.01)).toFixed(2)),
      occluded: false,
      deviationPx,
    };
  });

  const bendRmsPx = Number(Math.sqrt(sqSum / Math.max(1, trackedKeys.length)).toFixed(1));
  const bendMaxPx = Number(maxDev.toFixed(1));
  const isBent = bendMaxPx >= 4.5 || bendRmsPx >= 2.5;

  return { trackedKeys, bendRmsPx, bendMaxPx, isBent };
}

export function createInitialSimulatedStatus(wsUrl = DEFAULT_PAPER_WS_URL): PaperStatus {
  const sim = buildSimulatedTrackedKeys('none');
  return {
    state: 'LOCKED',
    fps: 30,
    dotsVisible: 4,
    calibrated: true,
    darkModeBoost: false,
    wsUrl,
    simulated: true,
    activeFingers: [],
    keysLocked: sim.trackedKeys.length,
    totalKeys: 25,
    bendRmsPx: sim.bendRmsPx,
    bendMaxPx: sim.bendMaxPx,
    isBent: sim.isBent,
    videoUrl: null,
    sourceMode: 'sim',
    bendSim: 'none',
    trackedKeys: sim.trackedKeys,
    shadowModel: 'BentContactShadowNet (sim)',
    shadowModelLoaded: true,
    shadowLatencyMs: 0.18,
    recording: false,
    recordingDurationSec: 0,
    recordingFrames: 0,
    recordingDir: null,
    lastRecordingDir: null,
  };
}

interface RawTrackedKey {
  midi?: number;
  noteName?: string;
  note_name?: string;
  isBlack?: boolean;
  is_black?: boolean;
  quadNorm?: unknown;
  quad_norm?: unknown;
  confidence?: number;
  occluded?: boolean;
  deviationPx?: number;
  deviation_px?: number;
}

interface RawFinger {
  id?: number;
  u?: number;
  v?: number;
  xNorm?: number;
  x_norm?: number;
  yNorm?: number;
  y_norm?: number;
  pressed?: boolean;
  midi?: number;
  shadowProb?: number;
  shadow_prob?: number;
  shadowIntensity?: number;
  shadow_intensity?: number;
}

interface RawPaperMessage {
  type?: string;
  event?: string;
  midi?: number;
  velocity?: number;
  state?: string;
  fps?: number;
  dotsVisible?: number;
  dots_visible?: number;
  keysLocked?: number;
  keys_locked?: number;
  totalKeys?: number;
  total_keys?: number;
  bendRmsPx?: number;
  bend_rms_px?: number;
  bendMaxPx?: number;
  bend_max_px?: number;
  isBent?: boolean;
  is_bent?: boolean;
  calibrated?: boolean;
  darkModeBoost?: boolean;
  dark_mode_boost?: boolean;
  videoUrl?: string | null;
  video_url?: string | null;
  sourceMode?: string;
  source_mode?: string;
  bendSim?: string;
  bend_sim?: string;
  shadowModel?: string | null;
  shadow_model?: string | null;
  shadowModelLoaded?: boolean;
  shadow_model_loaded?: boolean;
  shadowLatencyMs?: number;
  shadow_latency_ms?: number;
  recording?: boolean;
  recordingDurationSec?: number;
  recording_duration_sec?: number;
  recordingFrames?: number;
  recording_frames?: number;
  recordingDir?: string | null;
  recording_dir?: string | null;
  lastRecordingDir?: string | null;
  last_recording_dir?: string | null;
  activeFingers?: RawFinger[];
  active_fingers?: RawFinger[];
  keys?: RawTrackedKey[];
  trackedKeys?: RawTrackedKey[];
  tracked_keys?: RawTrackedKey[];
}

function parseQuadNorm(raw: unknown): Array<[number, number]> | null {
  if (!Array.isArray(raw) || raw.length !== 4) return null;
  const pts: Array<[number, number]> = [];
  for (let i = 0; i < 4; i++) {
    const p = raw[i];
    if (!Array.isArray(p) || p.length < 2) return null;
    const x = Number(p[0]);
    const y = Number(p[1]);
    if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
    pts.push([clamp01(x), clamp01(y)]);
  }
  return pts;
}

export class PaperPianoBridge {
  private callbacks: PaperBridgeCallbacks;
  private ws: WebSocket | null = null;
  private status: PaperStatus;
  private simFingers = new Map<number, PaperFingerOverlay>();
  private simFingerId = 1;
  private simTimer: number | null = null;
  private connectTimeoutTimer: number | null = null;
  private reconnectTimer: number | null = null;
  private autoReconnectUrl: string | null = null;
  private midiAccess: MIDIAccess | null = null;
  private midiInputs = new Set<MIDIInput>();
  private disposed = false;

  constructor(callbacks: PaperBridgeCallbacks = {}, initialUrl = DEFAULT_PAPER_WS_URL) {
    this.callbacks = callbacks;
    this.status = {
      state: 'DISCONNECTED',
      fps: 0,
      dotsVisible: 0,
      calibrated: false,
      darkModeBoost: false,
      wsUrl: initialUrl,
      simulated: false,
      activeFingers: [],
      keysLocked: 0,
      totalKeys: 25,
      bendRmsPx: 0,
      bendMaxPx: 0,
      isBent: false,
      videoUrl: null,
      sourceMode: 'camera',
      bendSim: 'none',
      trackedKeys: [],
      shadowModel: null,
      shadowModelLoaded: false,
      shadowLatencyMs: 0,
      recording: false,
      recordingDurationSec: 0,
      recordingFrames: 0,
      recordingDir: null,
      lastRecordingDir: null,
    };
  }

  public getStatus(): PaperStatus {
    return {
      ...this.status,
      activeFingers: [...this.status.activeFingers],
      trackedKeys: this.status.trackedKeys ? [...this.status.trackedKeys] : [],
    };
  }

  public setCallbacks(callbacks: PaperBridgeCallbacks): void {
    this.disposed = false;
    this.callbacks = callbacks;
  }

  private emitStatus(): void {
    if (this.disposed) return;
    this.callbacks.onStatusChange?.(this.getStatus());
  }

  public connect(url?: string): void {
    this.openSocket(url, { fallbackToSim: false, autoReconnect: true });
  }

  /**
   * Auto-connect to the local Python vision backend on startup.
   * - If the backend connects within ~1.5s, stays in Live Camera mode and auto-reconnects
   *   gently every 2s if the backend restarts later.
   * - If no local Python backend is running initially, falls back silently to Simulator mode.
   */
  public connectOrFallbackToSim(url?: string): void {
    this.openSocket(url, { fallbackToSim: true, autoReconnect: true });
  }

  private openSocket(
    url: string | undefined,
    opts: { fallbackToSim: boolean; autoReconnect: boolean }
  ): void {
    if (this.disposed) return;
    const targetUrl = (url ?? this.status.wsUrl).trim() || DEFAULT_PAPER_WS_URL;

    this.clearTimersInternal();
    this.stopSimulationInternal();
    this.closeSocketInternal();
    this.autoReconnectUrl = opts.autoReconnect ? targetUrl : null;

    this.status = {
      ...this.status,
      wsUrl: targetUrl,
      simulated: false,
      state: 'SEARCHING',
      fps: 0,
      dotsVisible: 0,
      keysLocked: 0,
      totalKeys: 25,
      bendRmsPx: 0,
      bendMaxPx: 0,
      isBent: false,
      videoUrl: null,
      sourceMode: 'camera',
      activeFingers: [],
      trackedKeys: [],
      shadowModel: null,
      shadowModelLoaded: false,
      shadowLatencyMs: 0,
      recording: false,
      recordingDurationSec: 0,
      recordingFrames: 0,
      recordingDir: null,
    };
    this.emitStatus();

    if (typeof WebSocket === 'undefined') {
      if (opts.fallbackToSim) {
        this.setSimulated(true);
      } else {
        this.status = { ...this.status, state: 'DISCONNECTED' };
        this.emitStatus();
      }
      return;
    }

    let openedOnce = false;
    let settledFailure = false;

    const handleDisconnect = () => {
      if (settledFailure || this.disposed) return;
      settledFailure = true;
      this.clearConnectTimeoutInternal();
      this.closeSocketInternal();

      if (!openedOnce && opts.fallbackToSim) {
        this.autoReconnectUrl = null;
        this.setSimulated(true);
        return;
      }

      if (!this.status.simulated) {
        this.status = {
          ...this.status,
          state: 'DISCONNECTED',
          fps: 0,
          dotsVisible: 0,
          keysLocked: 0,
          videoUrl: null,
          activeFingers: [],
          trackedKeys: [],
          shadowModel: null,
          shadowModelLoaded: false,
          shadowLatencyMs: 0,
        };
        this.emitStatus();

        if (openedOnce && this.autoReconnectUrl && typeof window !== 'undefined') {
          const retryUrl = this.autoReconnectUrl;
          this.clearReconnectTimerInternal();
          this.reconnectTimer = window.setTimeout(() => {
            this.reconnectTimer = null;
            if (!this.disposed && !this.status.simulated && this.autoReconnectUrl === retryUrl) {
              this.openSocket(retryUrl, { fallbackToSim: false, autoReconnect: true });
            }
          }, 2000);
        }
      }
    };

    try {
      const socket = new WebSocket(targetUrl);
      this.ws = socket;

      if (opts.fallbackToSim && typeof window !== 'undefined') {
        this.connectTimeoutTimer = window.setTimeout(() => {
          this.connectTimeoutTimer = null;
          if (!openedOnce && this.ws === socket && !this.disposed) {
            handleDisconnect();
          }
        }, 1500);
      }

      socket.onopen = () => {
        if (this.ws !== socket || this.disposed) return;
        openedOnce = true;
        this.clearConnectTimeoutInternal();
        this.status = {
          ...this.status,
          state: 'SEARCHING',
        };
        this.emitStatus();
      };

      socket.onmessage = (event: MessageEvent) => {
        if (this.ws !== socket || this.disposed) return;
        if (typeof event.data !== 'string') return;
        try {
          const parsed = JSON.parse(event.data) as RawPaperMessage;
          this.handleIncomingMessage(parsed);
        } catch {
          // Ignore malformed telemetry packets silently
        }
      };

      socket.onerror = () => {
        if (this.ws !== socket || this.disposed) return;
        handleDisconnect();
      };

      socket.onclose = () => {
        if (this.ws !== socket || this.disposed) return;
        this.ws = null;
        handleDisconnect();
      };
    } catch {
      this.ws = null;
      handleDisconnect();
    }
  }

  public disconnect(): void {
    this.autoReconnectUrl = null;
    this.clearTimersInternal();
    this.closeSocketInternal();
    this.stopSimulationInternal();
    this.status = {
      ...this.status,
      state: 'DISCONNECTED',
      simulated: false,
      fps: 0,
      dotsVisible: 0,
      keysLocked: 0,
      bendRmsPx: 0,
      bendMaxPx: 0,
      isBent: false,
      videoUrl: null,
      activeFingers: [],
      trackedKeys: [],
      shadowModel: null,
      shadowModelLoaded: false,
      shadowLatencyMs: 0,
      recording: false,
      recordingDurationSec: 0,
      recordingFrames: 0,
      recordingDir: null,
    };
    this.emitStatus();
  }

  private deriveHttpShutdownUrl(): string | null {
    const resolvedVideo = resolveLanUrl(this.status.videoUrl);
    if (resolvedVideo) {
      try {
        const parsed = new URL(resolvedVideo);
        return `${parsed.origin}/shutdown`;
      } catch {
        // Fall through to WS URL derivation
      }
    }
    try {
      const fallbackUrl = getDefaultPaperWsUrl();
      const wsParsed = new URL(this.status.wsUrl || fallbackUrl);
      const proto = wsParsed.protocol === 'wss:' ? 'https:' : 'http:';
      const wsPort = wsParsed.port ? Number(wsParsed.port) : 8765;
      const httpPort = Number.isFinite(wsPort) && wsPort > 0 ? wsPort + 1 : 8766;
      const host =
        (wsParsed.hostname === 'localhost' || wsParsed.hostname === '127.0.0.1') &&
        typeof window !== 'undefined' &&
        window.location.hostname
          ? window.location.hostname
          : wsParsed.hostname;
      return `${proto}//${host}:${httpPort}/shutdown`;
    } catch {
      const host =
        typeof window !== 'undefined' && window.location.hostname
          ? window.location.hostname
          : 'localhost';
      return `http://${host}:8766/shutdown`;
    }
  }

  /**
   * Cleanly shut down the local Python camera/CV backend:
   * sends WS action="shutdown" if open, disables auto-reconnect, closes WS,
   * and fires a best-effort HTTP POST /shutdown so the camera & recordings close cleanly.
   */
  public shutdownBackend(): void {
    this.autoReconnectUrl = null;
    this.clearTimersInternal();

    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      try {
        this.ws.send(JSON.stringify({ type: 'command', action: 'shutdown' }));
      } catch {
        // Best-effort WS shutdown
      }
    }

    const httpShutdownUrl = this.deriveHttpShutdownUrl();
    if (httpShutdownUrl && typeof fetch === 'function') {
      try {
        void fetch(httpShutdownUrl, { method: 'POST', keepalive: true }).catch(() => {});
      } catch {
        // Ignore network errors if backend is already down
      }
    }

    this.closeSocketInternal();
    this.stopSimulationInternal();
    this.status = {
      ...this.status,
      state: 'DISCONNECTED',
      simulated: false,
      fps: 0,
      dotsVisible: 0,
      keysLocked: 0,
      videoUrl: null,
      activeFingers: [],
      trackedKeys: [],
      recording: false,
      recordingDurationSec: 0,
      recordingFrames: 0,
      recordingDir: null,
    };
    this.emitStatus();
  }

  public setWsUrl(url: string): void {
    this.status = { ...this.status, wsUrl: url };
    this.emitStatus();
  }

  public setSimulated(enabled: boolean): void {
    if (this.disposed) return;
    if (enabled) {
      this.autoReconnectUrl = null;
      this.clearTimersInternal();
      this.closeSocketInternal();
      this.simFingers.clear();
      const bendSim = this.status.bendSim ?? 'none';
      const sim = buildSimulatedTrackedKeys(bendSim);
      this.status = {
        ...this.status,
        simulated: true,
        state: 'LOCKED',
        fps: 30,
        dotsVisible: 4,
        calibrated: true,
        darkModeBoost: this.status.darkModeBoost ?? false,
        keysLocked: sim.trackedKeys.length,
        totalKeys: 25,
        bendRmsPx: sim.bendRmsPx,
        bendMaxPx: sim.bendMaxPx,
        isBent: sim.isBent,
        videoUrl: null,
        sourceMode: 'sim',
        bendSim,
        activeFingers: [],
        trackedKeys: sim.trackedKeys,
        shadowModel: 'BentContactShadowNet (sim)',
        shadowModelLoaded: true,
        shadowLatencyMs: 0.18,
      };
      this.emitStatus();

      if (this.simTimer === null && typeof window !== 'undefined') {
        this.simTimer = window.setInterval(() => {
          if (!this.status.simulated || this.disposed) return;
          const jitterFps = 29 + (Math.random() > 0.35 ? 1 : 0);
          if (jitterFps !== this.status.fps) {
            this.status = { ...this.status, fps: jitterFps };
            this.emitStatus();
          }
        }, 1200);
      }
    } else {
      this.stopSimulationInternal();
      this.status = {
        ...this.status,
        simulated: false,
        state: this.ws && this.ws.readyState === WebSocket.OPEN ? 'SEARCHING' : 'DISCONNECTED',
        fps: 0,
        dotsVisible: 0,
        keysLocked: 0,
        bendRmsPx: 0,
        bendMaxPx: 0,
        isBent: false,
        videoUrl: null,
        activeFingers: [],
        trackedKeys: [],
        shadowModel: null,
        shadowModelLoaded: false,
        shadowLatencyMs: 0,
      };
      this.emitStatus();
    }
  }

  public setDarkModeBoost(enabled: boolean): void {
    this.sendCommand('set_dark_boost', enabled);
  }

  /**
   * Send a control command to the Python WebSocket backend (when connected)
   * or apply locally in Demo Simulator mode.
   */
  public sendCommand(action: PaperCommandAction, value?: unknown): void {
    if (this.disposed) return;

    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      try {
        this.ws.send(
          JSON.stringify({
            type: 'command',
            action,
            ...(value !== undefined ? { value } : {}),
          })
        );
      } catch {
        // Ignore transient send errors
      }

      // Immediate responsive UI feedback while backend applies the command
      if (action === 'set_dark_boost' && typeof value === 'boolean') {
        this.status = { ...this.status, darkModeBoost: value };
        this.emitStatus();
      } else if (action === 'set_bend_sim') {
        const nextBend = normalizeBendSim(value);
        this.status = { ...this.status, bendSim: nextBend };
        this.emitStatus();
      } else if (action === 'set_source') {
        const nextSrc = normalizeSourceMode(value);
        if (nextSrc) {
          this.status = { ...this.status, sourceMode: nextSrc };
          this.emitStatus();
        }
      }
      return;
    }

    // Local handling when in Simulator mode (or offline HUD tweaks)
    if (action === 'set_dark_boost' && typeof value === 'boolean') {
      this.status = { ...this.status, darkModeBoost: value };
      this.emitStatus();
      return;
    }

    if (action === 'set_bend_sim') {
      const nextBend = normalizeBendSim(value);
      if (this.status.simulated) {
        const sim = buildSimulatedTrackedKeys(nextBend);
        // Re-project currently mirrored fingertips onto the deformed key polygons
        for (const [midi, finger] of this.simFingers.entries()) {
          const [fx, fy] = a4UVToSimFrameNorm(finger.u, finger.v);
          const [bx, by] = deformSimFramePoint(fx, fy, nextBend);
          this.simFingers.set(midi, { ...finger, xNorm: bx, yNorm: by });
        }
        this.status = {
          ...this.status,
          bendSim: nextBend,
          keysLocked: sim.trackedKeys.length,
          totalKeys: 25,
          bendRmsPx: sim.bendRmsPx,
          bendMaxPx: sim.bendMaxPx,
          isBent: sim.isBent,
          trackedKeys: sim.trackedKeys,
          activeFingers: Array.from(this.simFingers.values()),
        };
      } else {
        this.status = { ...this.status, bendSim: nextBend };
      }
      this.emitStatus();
      return;
    }

    if (action === 'reset_keys' && this.status.simulated) {
      const sim = buildSimulatedTrackedKeys(this.status.bendSim ?? 'none');
      this.status = {
        ...this.status,
        keysLocked: sim.trackedKeys.length,
        trackedKeys: sim.trackedKeys,
      };
      this.emitStatus();
      return;
    }

    if (action === 'calibrate_c4' && this.status.simulated) {
      this.status = { ...this.status, calibrated: true };
      this.emitStatus();
    }
  }

  /**
   * Mirror a played key onto the simulated A4 paper sheet as a glowing fingertip dot
   * (with both 4-dot A4 u/v and bent camera-frame xNorm/yNorm coordinates).
   */
  public mirrorNoteOn(midi: number): void {
    if (!this.status.simulated || this.disposed) return;
    if (midi < MIDI_MIN || midi > MIDI_MAX) return;
    const { u, v } = midiToA4Point(midi);
    const [fx, fy] = a4UVToSimFrameNorm(u, v);
    const [xNorm, yNorm] = deformSimFramePoint(fx, fy, this.status.bendSim ?? 'none');
    const existing = this.simFingers.get(midi);
    const seed = ((midi * 37) % 100) / 100;
    const shadowProb = Number((0.89 + seed * 0.08).toFixed(2));
    const shadowIntensity = Number((0.72 + seed * 0.18).toFixed(2));
    this.simFingers.set(midi, {
      id: existing?.id ?? this.simFingerId++,
      u,
      v,
      xNorm,
      yNorm,
      pressed: true,
      midi,
      shadowProb,
      shadowIntensity,
    });
    this.status = {
      ...this.status,
      activeFingers: Array.from(this.simFingers.values()),
    };
    this.emitStatus();
  }

  public mirrorNoteOff(midi: number): void {
    if (!this.status.simulated || this.disposed) return;
    if (!this.simFingers.has(midi)) return;
    this.simFingers.delete(midi);
    this.status = {
      ...this.status,
      activeFingers: Array.from(this.simFingers.values()),
    };
    this.emitStatus();
  }

  public clearMirroredNotes(): void {
    if (!this.status.simulated || this.simFingers.size === 0) return;
    this.simFingers.clear();
    this.status = { ...this.status, activeFingers: [] };
    this.emitStatus();
  }

  private handleIncomingMessage(msg: RawPaperMessage): void {
    const kind = msg.type ?? msg.event;
    if (kind === 'note_on' && typeof msg.midi === 'number') {
      if (msg.midi >= MIDI_MIN && msg.midi <= MIDI_MAX) {
        this.callbacks.onNoteOn?.(msg.midi, clampVelocity(msg.velocity), 'paper');
      }
      return;
    }

    if (kind === 'note_off' && typeof msg.midi === 'number') {
      if (msg.midi >= MIDI_MIN && msg.midi <= MIDI_MAX) {
        this.callbacks.onNoteOff?.(msg.midi, 'paper');
      }
      return;
    }

    if (kind === 'status' || typeof msg.state === 'string') {
      const rawFingers = msg.activeFingers ?? msg.active_fingers;
      const fingers: PaperFingerOverlay[] = Array.isArray(rawFingers)
        ? rawFingers.map((f, idx) => {
            const xVal = f.xNorm ?? f.x_norm;
            const yVal = f.yNorm ?? f.y_norm;
            const probVal = f.shadowProb ?? f.shadow_prob;
            const intensityVal = f.shadowIntensity ?? f.shadow_intensity;
            return {
              id: typeof f.id === 'number' ? f.id : idx + 1,
              u: typeof f.u === 'number' ? clamp01(f.u) : 0.5,
              v: typeof f.v === 'number' ? clamp01(f.v) : 0.7,
              xNorm: typeof xVal === 'number' && Number.isFinite(xVal) ? clamp01(xVal) : undefined,
              yNorm: typeof yVal === 'number' && Number.isFinite(yVal) ? clamp01(yVal) : undefined,
              pressed: Boolean(f.pressed),
              midi: typeof f.midi === 'number' ? f.midi : undefined,
              shadowProb:
                typeof probVal === 'number' && Number.isFinite(probVal)
                  ? clamp01(probVal)
                  : undefined,
              shadowIntensity:
                typeof intensityVal === 'number' && Number.isFinite(intensityVal)
                  ? clamp01(intensityVal)
                  : undefined,
            };
          })
        : this.status.activeFingers;

      const rawKeys = msg.keys ?? msg.trackedKeys ?? msg.tracked_keys;
      let trackedKeys = this.status.trackedKeys ?? [];
      if (Array.isArray(rawKeys)) {
        const parsed: TrackedKeyPolygon[] = [];
        for (const rk of rawKeys) {
          if (typeof rk.midi !== 'number') continue;
          const quad = parseQuadNorm(rk.quadNorm ?? rk.quad_norm);
          if (!quad) continue;
          parsed.push({
            midi: rk.midi,
            noteName: typeof rk.noteName === 'string'
              ? rk.noteName
              : typeof rk.note_name === 'string'
                ? rk.note_name
                : String(rk.midi),
            isBlack: Boolean(rk.isBlack ?? rk.is_black),
            quadNorm: quad,
            confidence: typeof rk.confidence === 'number' ? clamp01(rk.confidence) : 1,
            occluded: Boolean(rk.occluded),
            deviationPx:
              typeof rk.deviationPx === 'number'
                ? rk.deviationPx
                : typeof rk.deviation_px === 'number'
                  ? rk.deviation_px
                  : 0,
          });
        }
        trackedKeys = parsed;
      }

      const keysLockedRaw = msg.keysLocked ?? msg.keys_locked;
      const totalKeysRaw = msg.totalKeys ?? msg.total_keys;
      const bendRmsRaw = msg.bendRmsPx ?? msg.bend_rms_px;
      const bendMaxRaw = msg.bendMaxPx ?? msg.bend_max_px;
      const isBentRaw = msg.isBent ?? msg.is_bent;
      const videoUrlRaw = msg.videoUrl !== undefined ? msg.videoUrl : msg.video_url;
      const sourceModeRaw = normalizeSourceMode(msg.sourceMode ?? msg.source_mode);
      const bendSimRaw = msg.bendSim ?? msg.bend_sim;
      const shadowModelRaw = msg.shadowModel !== undefined ? msg.shadowModel : msg.shadow_model;
      const shadowLoadedRaw =
        msg.shadowModelLoaded !== undefined ? msg.shadowModelLoaded : msg.shadow_model_loaded;
      const shadowLatencyRaw =
        msg.shadowLatencyMs !== undefined ? msg.shadowLatencyMs : msg.shadow_latency_ms;
      const recordingDurRaw =
        msg.recordingDurationSec !== undefined
          ? msg.recordingDurationSec
          : msg.recording_duration_sec;
      const recordingFramesRaw =
        msg.recordingFrames !== undefined ? msg.recordingFrames : msg.recording_frames;
      const recordingDirRaw =
        msg.recordingDir !== undefined ? msg.recordingDir : msg.recording_dir;
      const lastRecordingDirRaw =
        msg.lastRecordingDir !== undefined ? msg.lastRecordingDir : msg.last_recording_dir;

      this.status = {
        ...this.status,
        simulated: false,
        state: normalizeLockState(msg.state ?? this.status.state),
        fps: typeof msg.fps === 'number' ? Math.round(msg.fps) : this.status.fps,
        dotsVisible:
          typeof msg.dotsVisible === 'number'
            ? msg.dotsVisible
            : typeof msg.dots_visible === 'number'
              ? msg.dots_visible
              : this.status.dotsVisible,
        keysLocked:
          typeof keysLockedRaw === 'number'
            ? keysLockedRaw
            : trackedKeys.length > 0
              ? trackedKeys.length
              : this.status.keysLocked ?? 0,
        totalKeys: typeof totalKeysRaw === 'number' ? totalKeysRaw : this.status.totalKeys ?? 25,
        bendRmsPx: typeof bendRmsRaw === 'number' ? bendRmsRaw : this.status.bendRmsPx ?? 0,
        bendMaxPx: typeof bendMaxRaw === 'number' ? bendMaxRaw : this.status.bendMaxPx ?? 0,
        isBent: typeof isBentRaw === 'boolean' ? isBentRaw : this.status.isBent ?? false,
        calibrated: typeof msg.calibrated === 'boolean' ? msg.calibrated : this.status.calibrated,
        darkModeBoost:
          typeof msg.darkModeBoost === 'boolean'
            ? msg.darkModeBoost
            : typeof msg.dark_mode_boost === 'boolean'
              ? msg.dark_mode_boost
              : this.status.darkModeBoost,
        videoUrl:
          videoUrlRaw !== undefined ? resolveLanUrl(videoUrlRaw) : this.status.videoUrl ?? null,
        sourceMode: sourceModeRaw ?? this.status.sourceMode ?? 'camera',
        bendSim: bendSimRaw !== undefined ? normalizeBendSim(bendSimRaw) : this.status.bendSim ?? 'none',
        shadowModel:
          shadowModelRaw !== undefined ? shadowModelRaw : this.status.shadowModel ?? null,
        shadowModelLoaded:
          typeof shadowLoadedRaw === 'boolean'
            ? shadowLoadedRaw
            : this.status.shadowModelLoaded ?? false,
        shadowLatencyMs:
          typeof shadowLatencyRaw === 'number' && Number.isFinite(shadowLatencyRaw)
            ? shadowLatencyRaw
            : this.status.shadowLatencyMs ?? 0,
        recording:
          typeof msg.recording === 'boolean' ? msg.recording : this.status.recording ?? false,
        recordingDurationSec:
          typeof recordingDurRaw === 'number' && Number.isFinite(recordingDurRaw)
            ? recordingDurRaw
            : this.status.recordingDurationSec ?? 0,
        recordingFrames:
          typeof recordingFramesRaw === 'number' && Number.isFinite(recordingFramesRaw)
            ? recordingFramesRaw
            : this.status.recordingFrames ?? 0,
        recordingDir:
          recordingDirRaw !== undefined ? recordingDirRaw : this.status.recordingDir ?? null,
        lastRecordingDir:
          lastRecordingDirRaw !== undefined
            ? lastRecordingDirRaw
            : this.status.lastRecordingDir ?? null,
        activeFingers: fingers,
        trackedKeys,
      };
      this.emitStatus();
    }
  }

  public async initWebMidi(): Promise<string[]> {
    if (this.disposed) return [];
    if (typeof navigator === 'undefined' || typeof navigator.requestMIDIAccess !== 'function') {
      return [];
    }

    try {
      const access = await navigator.requestMIDIAccess({ sysex: false });
      if (this.disposed) return [];
      this.midiAccess = access;
      access.onstatechange = () => {
        this.bindMidiInputs();
      };
      return this.bindMidiInputs();
    } catch {
      return [];
    }
  }

  private bindMidiInputs(): string[] {
    if (!this.midiAccess || this.disposed) return [];

    for (const prev of this.midiInputs) {
      prev.onmidimessage = null;
    }
    this.midiInputs.clear();

    const names: string[] = [];
    this.midiAccess.inputs.forEach((input) => {
      if (input.state === 'connected') {
        names.push(input.name || 'MIDI Keyboard');
        input.onmidimessage = (event: MIDIMessageEvent) => {
          this.handleMidiMessage(event.data);
        };
        this.midiInputs.add(input);
      }
    });

    this.callbacks.onMidiDevicesChange?.(names);
    return names;
  }

  private handleMidiMessage(data: Uint8Array | null): void {
    if (!data || data.length < 2 || this.disposed) return;
    const statusByte = data[0] & 0xf0;
    const rawMidi = data[1];
    const velocityByte = data.length > 2 ? data[2] : 0;

    // Fold out-of-range MIDI notes by octaves into compact A4 F3..F5 range
    let midi = rawMidi;
    while (midi < MIDI_MIN) midi += 12;
    while (midi > MIDI_MAX) midi -= 12;

    if (statusByte === 0x90 && velocityByte > 0) {
      const velocity = Math.max(0.15, Math.min(1, velocityByte / 127));
      this.callbacks.onNoteOn?.(midi, velocity, 'midi');
    } else if (statusByte === 0x80 || (statusByte === 0x90 && velocityByte === 0)) {
      this.callbacks.onNoteOff?.(midi, 'midi');
    }
  }

  private clearConnectTimeoutInternal(): void {
    if (this.connectTimeoutTimer !== null && typeof window !== 'undefined') {
      window.clearTimeout(this.connectTimeoutTimer);
      this.connectTimeoutTimer = null;
    }
  }

  private clearReconnectTimerInternal(): void {
    if (this.reconnectTimer !== null && typeof window !== 'undefined') {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  private clearTimersInternal(): void {
    this.clearConnectTimeoutInternal();
    this.clearReconnectTimerInternal();
  }

  private stopSimulationInternal(): void {
    if (this.simTimer !== null && typeof window !== 'undefined') {
      window.clearInterval(this.simTimer);
      this.simTimer = null;
    }
    this.simFingers.clear();
  }

  private closeSocketInternal(): void {
    if (this.ws) {
      const s = this.ws;
      this.ws = null;
      s.onopen = null;
      s.onmessage = null;
      s.onerror = null;
      s.onclose = null;
      try {
        s.close();
      } catch {
        // ignore close errors
      }
    }
  }

  public dispose(): void {
    this.disposed = true;
    this.autoReconnectUrl = null;
    this.clearTimersInternal();
    this.closeSocketInternal();
    this.stopSimulationInternal();
    for (const input of this.midiInputs) {
      input.onmidimessage = null;
    }
    this.midiInputs.clear();
    if (this.midiAccess) {
      this.midiAccess.onstatechange = null;
      this.midiAccess = null;
    }
  }
}

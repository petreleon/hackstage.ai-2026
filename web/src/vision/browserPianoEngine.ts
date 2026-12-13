import { MIDI_MAX, MIDI_MIN } from '../music/pianoLayout';
import type {
  Hand,
  PaperFingerOverlay,
  PaperLockState,
  PaperStatus,
} from '../types/piano';
import {
  applyHomography,
  buildRectificationMatrix,
  invert3x3,
  mul3x3,
  warpPerspectiveRgbFloat01,
  type Mat3,
} from './homography';
import {
  BentContactShadowBrowser,
  FingerStabilizerBrowser,
  SheetFingerNetV72Browser,
  applyNeuralStationaryLock,
  deterministicStabilizerPredict,
  ensureLiteRtLoaded,
  type FingerAnchorState,
  type StabilizerObservation,
} from './litertModels';
import {
  BLACK_TO_WHITE_H_RATIO,
  ClientIndividualKeyTracker,
  ClientPageTracker,
  NUM_WHITE_KEYS,
  PIANO_U0,
  PIANO_U1,
  PIANO_V0,
  PIANO_V1,
  type ClientKeysResult,
} from './pageAndKeyTracker';

export interface BrowserPianoEngineCallbacks {
  onStatus: (status: PaperStatus) => void;
  onNoteOn: (midi: number, velocity: number, hand: Hand, fingerId?: number) => void;
  onNoteOff: (midi: number, fingerId?: number) => void;
}

export interface BrowserVisionTestNoteEvent {
  type: 'on' | 'off';
  midi: number;
  velocity?: number;
  fingerId?: number;
  t: number;
}

export interface PaperBrowserVisionTestApi {
  attachVideoUrl: (url: string) => Promise<void>;
  getLastStatus: () => PaperStatus | null;
  getEmittedNotes: () => BrowserVisionTestNoteEvent[];
  getFrameCount: () => number;
  stop: () => void;
}

declare global {
  interface Window {
    __paperBrowserVisionTest?: PaperBrowserVisionTestApi;
  }
}

interface SlotContactState {
  pressed: boolean;
  midi: number | null;
  lastSeenMs: number;
  emaProb: number;
  prevTipUv: { u: number; v: number } | null;
  prevTipMs: number;
  speedKwPerSec: number;
  onsetFrames: number;
  releaseFrames: number;
  history: StabilizerObservation[];
  anchor: FingerAnchorState;
  pressAnchorUv: { u: number; v: number } | null;
  pendingSlideMidi: number | null;
  pendingSlideFrames: number;
}

const RECT_W = 256;
const RECT_H = 192;
const RECT_U_MIN = -0.15;
const RECT_U_MAX = 1.15;
const RECT_V_MIN = -0.22;
const RECT_V_MAX = 1.22;
const MAX_WORK_WIDTH = 480;
const TARGET_FRAME_INTERVAL_MS = 32; // ~30 Hz inference loop
const SLOT_RELEASE_GRACE_MS = 120;
const HYSTERESIS_BAND = 0.14;
const STAB_HISTORY_LEN = 8;
const SHADOW_ANCHOR_MAX_DIST_KW = 0.24;
const KEY_SLIDE_ANCHOR_MIN_DU_KW = 0.28;

const WHITE_W_U = (PIANO_U1 - PIANO_U0) / NUM_WHITE_KEYS;
const WHITE_W_V = 16.8 / 178.0;
const BLACK_V1 = PIANO_V0 + (PIANO_V1 - PIANO_V0) * BLACK_TO_WHITE_H_RATIO;
const WB_MAX_SAMPLES = 2048;

const WHITE_INDEX_BY_MIDI = new Map<number, number>([
  [53, 0], [55, 1], [57, 2], [59, 3], [60, 4], [62, 5], [64, 6], [65, 7],
  [67, 8], [69, 9], [71, 10], [72, 11], [74, 12], [76, 13], [77, 14],
]);

const S_RECT_TO_NORM = (() => {
  const sNormToRect = buildRectificationMatrix(
    RECT_U_MIN,
    RECT_U_MAX,
    RECT_V_MIN,
    RECT_V_MAX,
    RECT_W,
    RECT_H
  );
  return invert3x3(sNormToRect);
})();

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

function clamp01(v: number): number {
  if (!Number.isFinite(v)) return 0;
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function quantileF32(buf: Float32Array, len: number, q: number, scratch: Float32Array): number {
  if (len <= 0) return 0;
  const n = Math.min(len, scratch.length);
  for (let i = 0; i < n; i++) scratch[i] = buf[i];
  const view = scratch.subarray(0, n);
  view.sort();
  const idx = Math.min(n - 1, Math.max(0, Math.round(q * (n - 1))));
  return view[idx];
}

function formatRecTimestamp(): string {
  const d = new Date();
  const pad = (n: number) => n.toString().padStart(2, '0');
  return `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}_${pad(
    d.getHours()
  )}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
}

function pickRecorderMimeType(): string | undefined {
  if (typeof MediaRecorder === 'undefined' || typeof MediaRecorder.isTypeSupported !== 'function') {
    return undefined;
  }
  const candidates = [
    'video/webm;codecs=vp9',
    'video/webm;codecs=vp8',
    'video/webm',
    'video/mp4',
  ];
  for (const mime of candidates) {
    if (MediaRecorder.isTypeSupported(mime)) {
      return mime;
    }
  }
  return undefined;
}

async function persistLocalRecording(
  session: string,
  file: string,
  body: Blob | string
): Promise<boolean> {
  if (typeof fetch !== 'function') return false;
  try {
    const res = await fetch(
      `/__recordings/save?session=${encodeURIComponent(session)}&file=${encodeURIComponent(file)}`,
      {
        method: 'POST',
        body,
      }
    );
    return res.ok;
  } catch {
    return false;
  }
}

export class BrowserPianoEngine {
  private callbacks: BrowserPianoEngineCallbacks;
  private pageTracker = new ClientPageTracker();
  private keyTracker = new ClientIndividualKeyTracker();
  private fingerNet: SheetFingerNetV72Browser | null = null;
  private shadowNet: BentContactShadowBrowser | null = null;
  private stabilizerNet: FingerStabilizerBrowser | null = null;
  private modelsLoadingPromise: Promise<void> | null = null;

  private workCanvas: HTMLCanvasElement | null = null;
  private workCtx: CanvasRenderingContext2D | null = null;
  private rectRgbBuf = new Float32Array(RECT_W * RECT_H * 3);
  private paperWbGains: [number, number, number] | null = null;
  private wbR = new Float32Array(WB_MAX_SAMPLES);
  private wbG = new Float32Array(WB_MAX_SAMPLES);
  private wbB = new Float32Array(WB_MAX_SAMPLES);
  private wbLuma = new Float32Array(WB_MAX_SAMPLES);
  private wbSat = new Float32Array(WB_MAX_SAMPLES);
  private wbLowR = new Float32Array(WB_MAX_SAMPLES);
  private wbLowG = new Float32Array(WB_MAX_SAMPLES);
  private wbLowB = new Float32Array(WB_MAX_SAMPLES);
  private wbSortScratch = new Float32Array(WB_MAX_SAMPLES);

  private videoEl: HTMLVideoElement | null = null;
  private hiddenTestVideoEl: HTMLVideoElement | null = null;
  private mediaStream: MediaStream | null = null;
  private facingMode: 'environment' | 'user' = 'environment';
  private darkModeBoost = false;

  private running = false;
  private runToken = 0;
  private rafId: number | null = null;
  private lastInferMs = 0;
  private fpsWindowStartMs = 0;
  private fpsFrameCounter = 0;
  private measuredFps = 0;
  private totalFrames = 0;

  private slotStates = new Map<number, SlotContactState>();
  private lastStatus: PaperStatus;
  private testNoteLog: BrowserVisionTestNoteEvent[] = [];

  // Client-side MediaRecorder state
  private mediaRecorder: MediaRecorder | null = null;
  private recordedChunks: Blob[] = [];
  private recEvents: string[] = [];
  private recStartMs = 0;
  private recFrames = 0;
  private activeRecSession: string | null = null;
  private activeRecName: string | null = null;
  private lastRecName: string | null = null;
  private didAutoStartRecording = false;
  private lastShadowWarnMs = 0;
  private disposed = false;

  constructor(callbacks: BrowserPianoEngineCallbacks) {
    this.callbacks = callbacks;
    this.lastStatus = this.buildBaseStatus({
      state: 'DISCONNECTED',
      browserLoading: false,
      browserError: null,
    });
    this.installTestApi();
  }

  public isRunning(): boolean {
    return this.running;
  }

  public getStatus(): PaperStatus {
    return {
      ...this.lastStatus,
      activeFingers: [...this.lastStatus.activeFingers],
      trackedKeys: this.lastStatus.trackedKeys ? [...this.lastStatus.trackedKeys] : [],
    };
  }

  public getCameraFacing(): 'environment' | 'user' {
    return this.facingMode;
  }

  private installTestApi(): void {
    if (typeof window === 'undefined') return;
    window.__paperBrowserVisionTest = {
      attachVideoUrl: async (url: string) => {
        await this.attachHiddenVideoUrl(url);
      },
      getLastStatus: () => this.getStatus(),
      getEmittedNotes: () => [...this.testNoteLog],
      getFrameCount: () => this.totalFrames,
      stop: () => {
        this.stop();
      },
    };
  }

  private async attachHiddenVideoUrl(url: string): Promise<void> {
    if (typeof document === 'undefined') return;
    this.stopInternal(false);
    this.testNoteLog = [];
    this.totalFrames = 0;

    // Prefer the visible HUD <video> element if mounted so screenshots show video behind the 25-key overlay
    const visibleHudVideo = document.querySelector<HTMLVideoElement>(
      'video[data-browser-ai-video="true"]'
    );
    let vid: HTMLVideoElement;
    if (visibleHudVideo) {
      vid = visibleHudVideo;
      vid.srcObject = null;
      vid.muted = true;
      vid.playsInline = true;
      vid.loop = true;
      vid.crossOrigin = 'anonymous';
      vid.src = url;
      this.hiddenTestVideoEl = null;
    } else {
      vid = document.createElement('video');
      vid.muted = true;
      vid.playsInline = true;
      vid.loop = true;
      vid.crossOrigin = 'anonymous';
      vid.src = url;
      vid.style.position = 'fixed';
      vid.style.width = '1px';
      vid.style.height = '1px';
      vid.style.opacity = '0.001';
      vid.style.pointerEvents = 'none';
      vid.style.left = '-9999px';
      document.body.appendChild(vid);
      this.hiddenTestVideoEl = vid;
    }

    await new Promise<void>((resolve, reject) => {
      const onLoaded = () => {
        cleanup();
        resolve();
      };
      const onError = () => {
        cleanup();
        reject(new Error(`Failed to load test video URL: ${url}`));
      };
      const cleanup = () => {
        vid.removeEventListener('loadeddata', onLoaded);
        vid.removeEventListener('error', onError);
      };
      vid.addEventListener('loadeddata', onLoaded);
      vid.addEventListener('error', onError);
      vid.load();
    });

    await this.startVideoElement(vid);
    if (this.disposed) return;
    await vid.play().catch(() => {
      // Allow frame stepping even if autoplay requires user interaction
    });
  }

  private async ensureModelsLoaded(): Promise<void> {
    if (this.fingerNet && this.shadowNet) return;
    if (!this.modelsLoadingPromise) {
      this.modelsLoadingPromise = (async () => {
        await ensureLiteRtLoaded();
        const [fNet, sNet, stabNet] = await Promise.all([
          SheetFingerNetV72Browser.load(),
          BentContactShadowBrowser.load(),
          FingerStabilizerBrowser.loadOptional(),
        ]);
        if (this.disposed) {
          fNet.dispose();
          sNet.dispose();
          stabNet?.dispose();
          return;
        }
        this.fingerNet = fNet;
        this.shadowNet = sNet;
        this.stabilizerNet = stabNet;
      })().catch((err) => {
        this.modelsLoadingPromise = null;
        throw err;
      });
    }
    await this.modelsLoadingPromise;
  }

  private ensureWorkCanvas(srcW: number, srcH: number): { w: number; h: number } | null {
    if (typeof document === 'undefined' || srcW <= 0 || srcH <= 0) return null;
    const scale = srcW > MAX_WORK_WIDTH ? MAX_WORK_WIDTH / srcW : 1;
    const targetW = Math.max(64, Math.round((srcW * scale) / 2) * 2);
    const targetH = Math.max(64, Math.round((srcH * scale) / 2) * 2);

    if (!this.workCanvas) {
      this.workCanvas = document.createElement('canvas');
      this.workCtx = this.workCanvas.getContext('2d', { willReadFrequently: true });
    }
    if (!this.workCtx) return null;

    if (this.workCanvas.width !== targetW || this.workCanvas.height !== targetH) {
      this.workCanvas.width = targetW;
      this.workCanvas.height = targetH;
    }
    return { w: targetW, h: targetH };
  }

  public async startCamera(
    videoEl: HTMLVideoElement,
    facingMode: 'environment' | 'user' = this.facingMode
  ): Promise<void> {
    if (this.disposed) return;
    const token = ++this.runToken;
    this.didAutoStartRecording = false;
    this.stopInternal(false);
    this.facingMode = facingMode;
    this.videoEl = videoEl;

    this.emitStatus(
      this.buildBaseStatus({
        state: 'SEARCHING',
        browserLoading: true,
        browserError: null,
      })
    );

    if (
      typeof navigator === 'undefined' ||
      !navigator.mediaDevices ||
      typeof navigator.mediaDevices.getUserMedia !== 'function'
    ) {
      this.emitStatus(
        this.buildBaseStatus({
          state: 'DISCONNECTED',
          browserLoading: false,
          browserError: 'Camera API unavailable in this browser context.',
        })
      );
      return;
    }

    try {
      const [, stream] = await Promise.all([
        this.ensureModelsLoaded(),
        navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: facingMode },
            width: { ideal: 1280 },
            height: { ideal: 720 },
            frameRate: { ideal: 30 },
          },
          audio: false,
        }),
      ]);

      if (this.disposed || token !== this.runToken) {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }

      this.mediaStream = stream;
      videoEl.srcObject = stream;
      videoEl.muted = true;
      videoEl.playsInline = true;
      await videoEl.play().catch(() => {
        // Ignore muted autoplay race
      });

      this.beginLoop(token);
    } catch (err) {
      if (this.disposed || token !== this.runToken) return;
      const msg =
        err instanceof Error && err.message
          ? err.message
          : 'Could not start browser camera or LiteRT models.';
      this.emitStatus(
        this.buildBaseStatus({
          state: 'DISCONNECTED',
          browserLoading: false,
          browserError: msg,
        })
      );
    }
  }

  public async startVideoElement(videoEl: HTMLVideoElement): Promise<void> {
    if (this.disposed) return;
    const token = ++this.runToken;
    this.didAutoStartRecording = false;
    this.stopInternal(false, videoEl);
    this.videoEl = videoEl;

    this.emitStatus(
      this.buildBaseStatus({
        state: 'SEARCHING',
        browserLoading: true,
        browserError: null,
      })
    );

    try {
      await this.ensureModelsLoaded();
      if (this.disposed || token !== this.runToken) return;
      this.beginLoop(token);
    } catch (err) {
      if (this.disposed || token !== this.runToken) return;
      const msg = err instanceof Error ? err.message : 'Failed to load LiteRT WASM models.';
      this.emitStatus(
        this.buildBaseStatus({
          state: 'DISCONNECTED',
          browserLoading: false,
          browserError: msg,
        })
      );
    }
  }

  public async setFacing(facing: 'environment' | 'user'): Promise<void> {
    this.facingMode = facing;
    if (this.running && this.videoEl && this.mediaStream) {
      await this.startCamera(this.videoEl, facing);
    } else {
      this.emitStatus({ ...this.lastStatus, cameraFacing: facing });
    }
  }

  public setDarkBoost(enabled: boolean): void {
    this.darkModeBoost = Boolean(enabled);
    this.emitStatus({ ...this.lastStatus, darkModeBoost: this.darkModeBoost });
  }

  public resetKeys(): void {
    this.releaseAllActiveSlots();
    this.paperWbGains = null;
    this.pageTracker.reset();
    this.keyTracker.reset();
    this.fingerNet?.reset();
    this.emitStatus({
      ...this.lastStatus,
      state: this.running ? 'SEARCHING' : 'DISCONNECTED',
      keysLocked: 0,
      dotsVisible: 0,
      isBent: false,
      bendRmsPx: 0,
      bendMaxPx: 0,
      trackedKeys: [],
      activeFingers: [],
      shadowLatencyMs: 0,
    });
  }

  public startRecording(): boolean {
    if (!this.running || this.mediaRecorder || typeof MediaRecorder === 'undefined') {
      return false;
    }

    let stream: MediaStream | null = null;
    const v = this.videoEl as (HTMLVideoElement & {
      captureStream?: () => MediaStream;
      mozCaptureStream?: () => MediaStream;
    }) | null;

    if (this.mediaStream) {
      stream = this.mediaStream;
    } else if (v && typeof v.captureStream === 'function') {
      stream = v.captureStream();
    } else if (v && typeof v.mozCaptureStream === 'function') {
      stream = v.mozCaptureStream();
    } else if (this.workCanvas && typeof this.workCanvas.captureStream === 'function') {
      stream = this.workCanvas.captureStream(25);
    }

    if (!stream) return false;

    try {
      const mimeType = pickRecorderMimeType();
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);

      const ext = mimeType && mimeType.includes('mp4') ? 'mp4' : 'webm';
      const sessionId = `browser_session_${formatRecTimestamp()}`;
      const videoFile = `raw_cam.${ext}`;
      const filename = `papersynthesia-browser-rec-${formatRecTimestamp()}.${ext}`;

      this.recordedChunks = [];
      this.recEvents = [];
      this.recStartMs = performance.now();
      this.recFrames = 0;
      this.activeRecSession = sessionId;
      this.activeRecName = `recordings/${sessionId}`;
      this.mediaRecorder = recorder;

      recorder.ondataavailable = (ev: BlobEvent) => {
        if (ev.data && ev.data.size > 0) {
          this.recordedChunks.push(ev.data);
        }
      };

      recorder.onstop = () => {
        const chunks = this.recordedChunks;
        const events = this.recEvents;
        const recSession = this.activeRecSession ?? sessionId;
        this.recordedChunks = [];
        this.recEvents = [];
        this.activeRecSession = null;
        this.activeRecName = null;
        this.mediaRecorder = null;

        void (async () => {
          let savedLabel = `recordings/${recSession}`;
          if (chunks.length > 0) {
            const blob = new Blob(chunks, { type: mimeType ?? 'video/webm' });
            const savedLocal = await persistLocalRecording(recSession, videoFile, blob);
            if (savedLocal) {
              if (events.length > 0) {
                await persistLocalRecording(recSession, 'events.jsonl', `${events.join('\n')}\n`);
              }
            } else if (typeof document !== 'undefined' && typeof URL !== 'undefined') {
              const blobUrl = URL.createObjectURL(blob);
              const a = document.createElement('a');
              a.href = blobUrl;
              a.download = filename;
              a.style.display = 'none';
              document.body.appendChild(a);
              a.click();
              if (typeof window !== 'undefined') {
                window.setTimeout(() => {
                  a.remove();
                  URL.revokeObjectURL(blobUrl);
                }, 1500);
              } else {
                a.remove();
                URL.revokeObjectURL(blobUrl);
              }
              savedLabel = filename;
            }
            this.lastRecName = savedLabel;
          }

          this.emitStatus({
            ...this.lastStatus,
            recording: false,
            recordingDurationSec: 0,
            recordingFrames: 0,
            recordingDir: null,
            lastRecordingDir: this.lastRecName,
          });
        })();
      };

      recorder.start(250);
      this.emitStatus({
        ...this.lastStatus,
        recording: true,
        recordingDurationSec: 0,
        recordingFrames: 0,
        recordingDir: this.activeRecName,
      });
      return true;
    } catch {
      this.mediaRecorder = null;
      this.activeRecName = null;
      return false;
    }
  }

  public stopRecording(): void {
    const rec = this.mediaRecorder;
    if (!rec) return;
    try {
      if (rec.state !== 'inactive') {
        rec.stop();
      } else {
        this.mediaRecorder = null;
        this.activeRecName = null;
      }
    } catch {
      this.mediaRecorder = null;
      this.activeRecName = null;
    }
  }

  public stop(): void {
    this.runToken += 1;
    this.stopInternal(true);
  }

  public dispose(): void {
    this.disposed = true;
    this.stop();
    this.fingerNet?.dispose();
    this.fingerNet = null;
    this.shadowNet?.dispose();
    this.shadowNet = null;
    this.stabilizerNet?.dispose();
    this.stabilizerNet = null;
    this.modelsLoadingPromise = null;
  }

  private stopInternal(emitDisconnected: boolean, preserveVideoEl?: HTMLVideoElement): void {
    this.running = false;
    if (this.rafId !== null && typeof window !== 'undefined') {
      window.cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.stopRecording();
    this.releaseAllActiveSlots();

    if (this.mediaStream) {
      this.mediaStream.getTracks().forEach((t) => t.stop());
      this.mediaStream = null;
    }
    if (this.videoEl && this.videoEl !== preserveVideoEl) {
      if (this.videoEl.srcObject) {
        this.videoEl.srcObject = null;
      }
      if (this.videoEl.hasAttribute('src')) {
        this.videoEl.pause();
        this.videoEl.removeAttribute('src');
        this.videoEl.load();
      }
    }
    if (this.hiddenTestVideoEl && this.hiddenTestVideoEl !== preserveVideoEl) {
      this.hiddenTestVideoEl.pause();
      this.hiddenTestVideoEl.remove();
      this.hiddenTestVideoEl = null;
    }
    if (this.videoEl !== preserveVideoEl) {
      this.videoEl = null;
    }
    this.measuredFps = 0;

    if (emitDisconnected && !this.disposed) {
      this.emitStatus(
        this.buildBaseStatus({
          state: 'DISCONNECTED',
          browserLoading: false,
          browserError: null,
        })
      );
    }
  }

  private beginLoop(token: number): void {
    this.running = true;
    this.lastInferMs = 0;
    this.fpsWindowStartMs = performance.now();
    this.fpsFrameCounter = 0;
    this.measuredFps = 0;
    this.pageTracker.reset();
    this.keyTracker.reset();
    this.fingerNet?.reset();
    this.paperWbGains = null;
    this.releaseAllActiveSlots();

    this.emitStatus(
      this.buildBaseStatus({
        state: 'SEARCHING',
        browserLoading: false,
        browserError: null,
        shadowModel: this.shadowNet?.version
          ? `${this.shadowNet.version} (Browser)`
          : null,
        shadowModelLoaded: Boolean(this.shadowNet),
      })
    );

    this.scheduleNextFrame(token);
    if (
      typeof __APP_AUTO_RECORD__ !== 'undefined' &&
      __APP_AUTO_RECORD__ &&
      !this.didAutoStartRecording
    ) {
      this.didAutoStartRecording = true;
      this.startRecording();
    }
  }

  private scheduleNextFrame(token: number): void {
    if (!this.running || this.disposed || token !== this.runToken || typeof window === 'undefined') {
      return;
    }
    this.rafId = window.requestAnimationFrame((nowMs) => {
      this.rafId = null;
      void this.tickFrame(token, nowMs);
    });
  }

  private async tickFrame(token: number, nowMs: number): Promise<void> {
    if (!this.running || this.disposed || token !== this.runToken) return;

    const video = this.videoEl;
    if (
      !video ||
      video.readyState < 2 ||
      video.videoWidth <= 0 ||
      video.videoHeight <= 0 ||
      nowMs - this.lastInferMs < TARGET_FRAME_INTERVAL_MS
    ) {
      this.scheduleNextFrame(token);
      return;
    }

    this.lastInferMs = nowMs;

    try {
      const dims = this.ensureWorkCanvas(video.videoWidth, video.videoHeight);
      if (!dims || !this.workCtx) {
        return;
      }

      const { w, h } = dims;
      this.workCtx.filter = this.darkModeBoost ? 'brightness(1.35) contrast(1.12)' : 'none';
      this.workCtx.drawImage(video, 0, 0, w, h);
      this.workCtx.filter = 'none';
      const imgData = this.workCtx.getImageData(0, 0, w, h);
      const rgba = imgData.data;

      // 1. Page 4-dot fiducial homography
      const page = this.pageTracker.update(rgba, w, h);

      // 2. Individual 25-key bent-paper polygon tracking
      const keysRes: ClientKeysResult = this.keyTracker.update(rgba, w, h, page.H_normToCam);

      // 3. SheetFingerNetV72 + BentContactShadowNet LiteRT WASM inference
      const activeFingers: PaperFingerOverlay[] = [];
      let totalShadowMs = 0;
      let shadowCount = 0;
      let frameBrowserError: string | null = null;
      const seenSlots = new Set<number>();

      const hasLiveKeys = keysRes.keysLocked >= 16 && keysRes.sourceMode !== 'held';
      const activeHNormToCam: Mat3 | null =
        page.H_normToCam ?? (hasLiveKeys ? keysRes.H_normToCam ?? null : null);

      const canRunAi =
        Boolean(this.fingerNet && this.shadowNet && S_RECT_TO_NORM) &&
        activeHNormToCam !== null &&
        (page.status !== 'SEARCHING' || hasLiveKeys);

      if (canRunAi && activeHNormToCam && this.fingerNet && this.shadowNet && S_RECT_TO_NORM) {
        const H_dstToSrc = mul3x3(activeHNormToCam, S_RECT_TO_NORM);
        warpPerspectiveRgbFloat01(rgba, w, h, H_dstToSrc, RECT_W, RECT_H, this.rectRgbBuf);
        this.applyPaperWhiteBalanceToRectRgb(this.rectRgbBuf, keysRes);

        const detections = await this.fingerNet.predictFromRectifiedRgb(
          this.rectRgbBuf,
          activeHNormToCam
        );

        if (!this.running || this.disposed || token !== this.runToken) return;

        for (const det of detections) {
          const tipUvValid = Number.isFinite(det.tipUv.u) && Number.isFinite(det.tipUv.v);
          if (
            !tipUvValid ||
            !det.tipPx ||
            !Number.isFinite(det.tipPx.x) ||
            !Number.isFinite(det.tipPx.y)
          ) {
            continue;
          }
          seenSlots.add(det.slotId);

          const rawDipU = Number.isFinite(det.dipUv?.u) ? det.dipUv.u : det.tipUv.u;
          const rawDipV = Number.isFinite(det.dipUv?.v) ? det.dipUv.v : det.tipUv.v;
          const existingSlot = this.slotStates.get(det.slotId);

          // Use stabilized anchor for shadow-crop extraction while held still so the 64x64 crop does not wobble
          let queryTipPx = det.tipPx;
          let queryDipPx = det.dipPx;
          if (
            existingSlot &&
            existingSlot.anchor.initialized &&
            existingSlot.anchor.stationaryProb >= 0.65
          ) {
            const anchorDistKw = Math.hypot(
              (det.tipUv.u - existingSlot.anchor.stabU) / WHITE_W_U,
              (det.tipUv.v - existingSlot.anchor.stabV) / WHITE_W_V
            );
            if (anchorDistKw < SHADOW_ANCHOR_MAX_DIST_KW) {
              const projTip = applyHomography(
                activeHNormToCam,
                existingSlot.anchor.stabU,
                existingSlot.anchor.stabV
              );
              const projDip = applyHomography(
                activeHNormToCam,
                existingSlot.anchor.stabDipU,
                existingSlot.anchor.stabDipV
              );
              if (
                Number.isFinite(projTip.x) &&
                Number.isFinite(projTip.y) &&
                Number.isFinite(projDip.x) &&
                Number.isFinite(projDip.y) &&
                (projTip.x !== 0 || projTip.y !== 0)
              ) {
                queryTipPx = projTip;
                queryDipPx = projDip;
              }
            }
          }

          const queryHit = this.keyTracker.mapPointPx(queryTipPx.x, queryTipPx.y, keysRes);
          let keyQuadPx: Array<[number, number]> | null = null;
          if (queryHit) {
            const matchedPoly = keysRes.keysByMidi.get(queryHit.midi);
            if (matchedPoly && matchedPoly.quadNorm.length === 4) {
              keyQuadPx = matchedPoly.quadNorm.map(([nx, ny]) => [nx * w, ny * h]);
            }
          }

          let shadowPred;
          try {
            shadowPred = await this.shadowNet.predict(
              rgba,
              w,
              h,
              queryTipPx,
              queryDipPx,
              keyQuadPx,
              det.fingerScalePx
            );
          } catch (shadowErr) {
            const errMsg =
              shadowErr instanceof Error && shadowErr.message
                ? shadowErr.message
                : 'BentContactShadow inference failed';
            frameBrowserError = errMsg;
            if (nowMs - this.lastShadowWarnMs >= 5000) {
              this.lastShadowWarnMs = nowMs;
              console.warn('[BrowserPianoEngine] shadowNet.predict failed:', shadowErr);
            }
            continue;
          }
          if (!this.running || this.disposed || token !== this.runToken) return;

          if (Number.isFinite(shadowPred.latencyMs)) {
            totalShadowMs += shadowPred.latencyMs;
            shadowCount += 1;
          }

          const rawProb = clamp01(shadowPred.prob);
          const intensity = clamp01(shadowPred.shadowIntensity);

          // Match per-key threshold to the exact calibration (white vs black) used by shadowPred
          const basePressThresh = clamp(
            shadowPred.threshold ??
              this.shadowNet.getThreshold(queryHit?.isBlack ?? shadowPred.isDarkKey),
            0.15,
            0.92
          );

          const dtMs = existingSlot ? Math.max(8, nowMs - existingSlot.prevTipMs) : 33;
          const dtSec = clamp(dtMs / 1000.0, 0.008, 0.25);
          const obs: StabilizerObservation = {
            u: det.tipUv.u,
            v: det.tipUv.v,
            dipU: rawDipU,
            dipV: rawDipV,
            score: clamp01(det.score),
            shadowProb: rawProb,
            dtSec,
          };

          let slot = existingSlot;
          if (!slot) {
            slot = {
              pressed: false,
              midi: null,
              lastSeenMs: nowMs,
              emaProb: rawProb,
              prevTipUv: { u: det.tipUv.u, v: det.tipUv.v },
              prevTipMs: nowMs,
              speedKwPerSec: 0,
              onsetFrames: 0,
              releaseFrames: 0,
              history: [obs],
              anchor: {
                initialized: false,
                stabU: det.tipUv.u,
                stabV: det.tipUv.v,
                stabDipU: rawDipU,
                stabDipV: rawDipV,
                stationaryProb: 0.6,
              },
              pressAnchorUv: null,
              pendingSlideMidi: null,
              pendingSlideFrames: 0,
            };
            this.slotStates.set(det.slotId, slot);
          } else {
            slot.history.push(obs);
            if (slot.history.length > STAB_HISTORY_LEN) {
              slot.history.shift();
            }
          }

          const stabPred = this.stabilizerNet
            ? await this.stabilizerNet.predict(slot.history)
            : deterministicStabilizerPredict(slot.history);
          if (!this.running || this.disposed || token !== this.runToken) return;

          const lock = applyNeuralStationaryLock(
            slot.anchor,
            det.tipUv.u,
            det.tipUv.v,
            rawDipU,
            rawDipV,
            stabPred.corrUKw,
            stabPred.corrVKw,
            stabPred.stationaryProb,
            stabPred.contactProb,
            rawProb
          );

          const projStabPx = applyHomography(activeHNormToCam, lock.stabU, lock.stabV);
          const stabTipPx =
            Number.isFinite(projStabPx.x) &&
            Number.isFinite(projStabPx.y) &&
            (projStabPx.x !== 0 || projStabPx.y !== 0)
              ? projStabPx
              : det.tipPx;

          const hit = this.keyTracker.mapPointPx(stabTipPx.x, stabTipPx.y, keysRes);
          let midi = hit && hit.midi >= MIDI_MIN && hit.midi <= MIDI_MAX ? hit.midi : undefined;

          if (existingSlot) {
            if (slot.prevTipUv) {
              const duKw = (lock.stabU - slot.prevTipUv.u) / WHITE_W_U;
              const dvKw = (lock.stabV - slot.prevTipUv.v) / WHITE_W_V;
              const rawSpeed = Math.hypot(duKw, 0.6 * dvKw) / dtSec;
              if (Number.isFinite(rawSpeed)) {
                const instSpeed = Math.min(25.0, rawSpeed);
                slot.speedKwPerSec = 0.55 * instSpeed + 0.45 * slot.speedKwPerSec;
              }
            }
            const fusedProb = lock.fusedShadowProb;
            const tauMs = fusedProb >= slot.emaProb ? 38.0 : 48.0;
            let alpha = 1.0 - Math.exp(-dtMs / tauMs);
            if (rawProb >= basePressThresh + 0.14) {
              alpha = Math.max(alpha, 0.72);
            }
            slot.emaProb = clamp01(alpha * fusedProb + (1.0 - alpha) * slot.emaProb);
          } else {
            slot.emaProb = clamp01(lock.fusedShadowProb);
          }
          slot.prevTipUv = { u: lock.stabU, v: lock.stabV };
          slot.prevTipMs = nowMs;
          slot.lastSeenMs = nowMs;

          // Speed-damped press/release hysteresis + brief onset/release debounce
          const speedBoost =
            slot.speedKwPerSec > 2.2
              ? Math.min(0.24, (slot.speedKwPerSec - 2.2) * 0.045)
              : 0.0;
          const effPressThresh = Math.min(0.94, basePressThresh + speedBoost);
          const effReleaseThresh = Math.max(0.12, basePressThresh - HYSTERESIS_BAND);

          const wasPressed = slot.pressed;
          const prevMidi = slot.midi;

          // Key-boundary hysteresis while holding a key pressed (blocks 2px border wobble flips)
          if (wasPressed && prevMidi !== null && midi !== undefined && midi !== prevMidi) {
            const distAnchorU = slot.pressAnchorUv
              ? Math.abs(lock.stabU - slot.pressAnchorUv.u) / WHITE_W_U
              : 1.0;
            if (slot.pendingSlideMidi === midi) {
              slot.pendingSlideFrames += 1;
            } else {
              slot.pendingSlideMidi = midi;
              slot.pendingSlideFrames = 1;
            }
            const allowSlide =
              lock.stationaryProb < 0.65 &&
              (distAnchorU >= KEY_SLIDE_ANCHOR_MIN_DU_KW || slot.pendingSlideFrames >= 2);
            if (!allowSlide) {
              midi = prevMidi;
            }
          } else {
            slot.pendingSlideMidi = null;
            slot.pendingSlideFrames = 0;
          }

          let nextPressed = wasPressed;

          if (!wasPressed) {
            if (!det.isCoasted && midi !== undefined && slot.emaProb >= effPressThresh) {
              slot.onsetFrames += 1;
              const strongTap =
                rawProb >= Math.min(0.95, effPressThresh + 0.14) && slot.speedKwPerSec < 3.0;
              const onsetNeeded = strongTap ? 1 : 2;
              if (slot.onsetFrames >= onsetNeeded) {
                nextPressed = true;
                slot.releaseFrames = 0;
              }
            } else {
              slot.onsetFrames = 0;
            }
          } else {
            slot.onsetFrames = 0;
            if (midi === undefined || slot.emaProb < effReleaseThresh) {
              slot.releaseFrames += 1;
              const decisiveLift = midi !== undefined && rawProb < effReleaseThresh - 0.12;
              const releaseNeeded = decisiveLift ? 1 : 2;
              if (slot.releaseFrames >= releaseNeeded) {
                nextPressed = false;
              }
            } else {
              slot.releaseFrames = 0;
            }
          }

          if (nextPressed && midi !== undefined) {
            if (!wasPressed) {
              const vel = Math.max(0.35, Math.min(0.98, 0.45 + 0.55 * slot.emaProb));
              const hand: Hand = midi < 60 ? 'left' : 'right';
              slot.pressed = true;
              slot.midi = midi;
              slot.pressAnchorUv = { u: lock.stabU, v: lock.stabV };
              slot.pendingSlideMidi = null;
              slot.pendingSlideFrames = 0;
              this.emitNoteOn(midi, vel, hand, det.slotId);
            } else if (prevMidi !== null && prevMidi !== midi) {
              // Finger slid intentionally to a neighboring key while staying pressed
              this.emitNoteOff(prevMidi, det.slotId);
              const vel = Math.max(0.35, Math.min(0.98, 0.45 + 0.55 * slot.emaProb));
              const hand: Hand = midi < 60 ? 'left' : 'right';
              slot.midi = midi;
              slot.pressAnchorUv = { u: lock.stabU, v: lock.stabV };
              slot.pendingSlideMidi = null;
              slot.pendingSlideFrames = 0;
              this.emitNoteOn(midi, vel, hand, det.slotId);
            }
          } else if (wasPressed && !nextPressed) {
            if (prevMidi !== null) {
              this.emitNoteOff(prevMidi, det.slotId);
            }
            slot.pressed = false;
            slot.midi = null;
            slot.pressAnchorUv = null;
            slot.pendingSlideMidi = null;
            slot.pendingSlideFrames = 0;
          }

          activeFingers.push({
            id: det.slotId,
            u: clamp01(lock.stabU),
            v: clamp01(lock.stabV),
            xNorm: clamp01(stabTipPx.x / w),
            yNorm: clamp01(stabTipPx.y / h),
            pressed: slot.pressed,
            midi,
            shadowProb: Number(slot.emaProb.toFixed(3)),
            shadowIntensity: Number(intensity.toFixed(3)),
          });
        }
      }

      // Release stale finger slots cleanly after brief dropout grace window
      for (const [slotId, slot] of Array.from(this.slotStates.entries())) {
        if (!seenSlots.has(slotId) && nowMs - slot.lastSeenMs > SLOT_RELEASE_GRACE_MS) {
          if (slot.pressed && slot.midi !== null) {
            this.emitNoteOff(slot.midi, slotId);
          }
          this.slotStates.delete(slotId);
        }
      }

      // Update FPS counter & recording telemetry
      this.totalFrames += 1;
      this.fpsFrameCounter += 1;
      const elapsedFpsMs = nowMs - this.fpsWindowStartMs;
      if (elapsedFpsMs >= 500) {
        this.measuredFps = Math.round((this.fpsFrameCounter * 1000) / elapsedFpsMs);
        this.fpsFrameCounter = 0;
        this.fpsWindowStartMs = nowMs;
      }

      let lockState: PaperLockState = 'SEARCHING';
      if (
        page.status === '4/4' ||
        page.status === '3/4' ||
        page.status === '2/4' ||
        hasLiveKeys
      ) {
        lockState = 'LOCKED';
      } else if (
        page.status === 'HOLD' ||
        (keysRes.sourceMode === 'held' && keysRes.keysLocked >= 16)
      ) {
        lockState = 'HOLD';
      }

      const isRecording = Boolean(this.mediaRecorder && this.mediaRecorder.state === 'recording');
      if (isRecording) {
        this.recFrames += 1;
        if (this.recEvents.length < 18000) {
          this.recEvents.push(
            JSON.stringify({
              frame: this.totalFrames,
              t_s: Number((Math.max(0, nowMs - this.recStartMs) / 1000).toFixed(4)),
              page_status: lockState,
              keys_locked: keysRes.keysLocked,
              bend_max_px: Number(keysRes.bendMaxPx.toFixed(2)),
              is_bent: keysRes.isBent,
              active_midis: activeFingers
                .filter((f) => f.pressed && f.midi !== undefined)
                .map((f) => f.midi),
              fingers: activeFingers.map((f) => ({
                id: f.id,
                u: f.u,
                v: f.v,
                xNorm: f.xNorm,
                yNorm: f.yNorm,
                pressed: f.pressed,
                midi: f.midi,
                shadow_prob: f.shadowProb,
              })),
            })
          );
        }
      }
      const recDurationSec = isRecording
        ? Number((Math.max(0, nowMs - this.recStartMs) / 1000).toFixed(1))
        : 0;

      const avgShadowLatencyMs =
        shadowCount > 0
          ? Number((totalShadowMs / shadowCount).toFixed(2))
          : this.lastStatus.shadowLatencyMs ?? 0;

      this.emitStatus({
        state: lockState,
        fps: this.measuredFps,
        dotsVisible: page.visibleCount,
        calibrated: true,
        darkModeBoost: this.darkModeBoost,
        wsUrl: this.lastStatus.wsUrl,
        simulated: false,
        activeFingers,
        keysLocked: keysRes.keysLocked,
        totalKeys: keysRes.totalKeys || 25,
        bendRmsPx: Number(keysRes.bendRmsPx.toFixed(1)),
        bendMaxPx: Number(keysRes.bendMaxPx.toFixed(1)),
        isBent: keysRes.isBent,
        videoUrl: null,
        sourceMode: 'browser',
        engineMode: 'browser',
        cameraFacing: this.facingMode,
        browserLoading: false,
        browserError: frameBrowserError,
        bendSim: 'none',
        trackedKeys: keysRes.keys,
        shadowModel: this.shadowNet?.version
          ? `${this.shadowNet.version} (Browser)`
          : null,
        shadowModelLoaded: Boolean(this.shadowNet),
        shadowLatencyMs: avgShadowLatencyMs,
        recording: isRecording,
        recordingDurationSec: recDurationSec,
        recordingFrames: isRecording ? this.recFrames : 0,
        recordingDir: isRecording ? this.activeRecName : null,
        lastRecordingDir: this.lastRecName,
      });
    } catch (err) {
      if (this.running && !this.disposed && token === this.runToken) {
        const msg = err instanceof Error ? err.message : 'Browser AI frame error';
        this.emitStatus({ ...this.lastStatus, browserError: msg });
      }
    } finally {
      this.scheduleNextFrame(token);
    }
  }

  private applyPaperWhiteBalanceToRectRgb(buf: Float32Array, keysRes: ClientKeysResult): void {
    const uSpan = RECT_U_MAX - RECT_U_MIN;
    const vSpan = RECT_V_MAX - RECT_V_MIN;
    const toRx = (u: number): number =>
      clamp(Math.round(((u - RECT_U_MIN) / uSpan) * RECT_W), 0, RECT_W - 1);
    const toRy = (v: number): number =>
      clamp(Math.round(((v - RECT_V_MIN) / vSpan) * RECT_H), 0, RECT_H - 1);

    let nSamp = 0;
    const addSample = (rx: number, ry: number): void => {
      if (nSamp >= WB_MAX_SAMPLES) return;
      const off = (ry * RECT_W + rx) * 3;
      const r = buf[off];
      const g = buf[off + 1];
      const b = buf[off + 2];
      if (!Number.isFinite(r) || !Number.isFinite(g) || !Number.isFinite(b)) return;
      const y = 0.299 * r + 0.587 * g + 0.114 * b;
      this.wbR[nSamp] = r;
      this.wbG[nSamp] = g;
      this.wbB[nSamp] = b;
      this.wbLuma[nSamp] = y;
      nSamp++;
    };

    // Primary: sample unoccluded white-key lower aprons when key tracker is locked
    const ryApron0 = toRy(BLACK_V1 + 0.04);
    const ryApron1 = toRy(PIANO_V1 - 0.02);
    for (const k of keysRes.keys) {
      if (k.isBlack || k.occluded || k.confidence < 0.65) continue;
      const wIdx = WHITE_INDEX_BY_MIDI.get(k.midi);
      if (wIdx === undefined) continue;
      const u0 = PIANO_U0 + wIdx * WHITE_W_U;
      const rx0 = toRx(u0 + 0.28 * WHITE_W_U);
      const rx1 = toRx(u0 + 0.72 * WHITE_W_U);
      for (let ry = ryApron0; ry <= ryApron1; ry += 3) {
        for (let rx = rx0; rx <= rx1; rx += 3) {
          addSample(rx, ry);
        }
      }
    }

    // Fallback: sample full rectified lower white-key apron & top/bottom A4 paper margins
    if (nSamp < 24) {
      const rxMin = toRx(PIANO_U0 + 0.04);
      const rxMax = toRx(PIANO_U1 - 0.04);
      for (let ry = ryApron0; ry <= ryApron1; ry += 4) {
        for (let rx = rxMin; rx <= rxMax; rx += 5) {
          addSample(rx, ry);
        }
      }
      const rxMargin0 = toRx(0.06);
      const rxMargin1 = toRx(0.94);
      const bands: ReadonlyArray<[number, number]> = [
        [toRy(0.03), toRy(0.13)],
        [toRy(0.87), toRy(0.96)],
      ];
      for (const [my0, my1] of bands) {
        for (let ry = my0; ry <= my1; ry += 3) {
          for (let rx = rxMargin0; rx <= rxMargin1; rx += 6) {
            addSample(rx, ry);
          }
        }
      }
    }

    if (nSamp >= 16) {
      const p85 = quantileF32(this.wbLuma, nSamp, 0.85, this.wbSortScratch);
      if (p85 >= 24.0 / 255.0) {
        let brightThresh = Math.max(18.0 / 255.0, 0.55 * p85);
        let nBright = 0;
        for (let i = 0; i < nSamp; i++) {
          if (this.wbLuma[i] >= brightThresh && this.wbLuma[i] < 248.0 / 255.0) nBright++;
        }
        if (nBright < 10) {
          brightThresh = Math.max(14.0 / 255.0, 0.40 * p85);
          nBright = 0;
          for (let i = 0; i < nSamp; i++) {
            if (this.wbLuma[i] >= brightThresh && this.wbLuma[i] < 248.0 / 255.0) nBright++;
          }
        }

        if (nBright >= 8) {
          let k = 0;
          for (let i = 0; i < nSamp; i++) {
            const y = this.wbLuma[i];
            if (y >= brightThresh && y < 248.0 / 255.0) {
              const r = this.wbR[i];
              const g = this.wbG[i];
              const b = this.wbB[i];
              const cMax = Math.max(r, g, b);
              const cMin = Math.min(r, g, b);
              this.wbSat[k] = (cMax - cMin) / Math.max(cMax, 20.0 / 255.0);
              this.wbLowR[k] = r;
              this.wbLowG[k] = g;
              this.wbLowB[k] = b;
              k++;
            }
          }
          const satCut = Math.min(0.40, quantileF32(this.wbSat, k, 0.65, this.wbSortScratch) + 0.06);
          let nLow = 0;
          for (let i = 0; i < k; i++) {
            if (this.wbSat[i] <= satCut) {
              this.wbR[nLow] = this.wbLowR[i];
              this.wbG[nLow] = this.wbLowG[i];
              this.wbB[nLow] = this.wbLowB[i];
              nLow++;
            }
          }
          const useN = nLow >= 10 ? nLow : k;
          const useR = nLow >= 10 ? this.wbR : this.wbLowR;
          const useG = nLow >= 10 ? this.wbG : this.wbLowG;
          const useB = nLow >= 10 ? this.wbB : this.wbLowB;

          const medR = quantileF32(useR, useN, 0.5, this.wbSortScratch);
          const medG = quantileF32(useG, useN, 0.5, this.wbSortScratch);
          const medB = quantileF32(useB, useN, 0.5, this.wbSortScratch);

          if (Math.min(medR, medG, medB) >= 15.0 / 255.0) {
            const meanC = (medR + medG + medB) / 3.0;
            const gr = clamp(meanC / medR, 0.65, 1.55);
            const gg = clamp(meanC / medG, 0.65, 1.55);
            const gb = clamp(meanC / medB, 0.65, 1.55);
            if (!this.paperWbGains) {
              this.paperWbGains = [gr, gg, gb];
            } else {
              this.paperWbGains = [
                0.22 * gr + 0.78 * this.paperWbGains[0],
                0.22 * gg + 0.78 * this.paperWbGains[1],
                0.22 * gb + 0.78 * this.paperWbGains[2],
              ];
            }
          }
        }
      }
    }

    if (!this.paperWbGains) return;
    const [gr, gg, gb] = this.paperWbGains;
    const maxG = Math.max(gr, gg, gb);
    const minG = Math.min(gr, gg, gb);
    if (maxG / Math.max(minG, 1e-4) <= 1.10) return;

    const total = RECT_W * RECT_H * 3;
    for (let i = 0; i < total; i += 3) {
      buf[i] = clamp01(buf[i] * gr);
      buf[i + 1] = clamp01(buf[i + 1] * gg);
      buf[i + 2] = clamp01(buf[i + 2] * gb);
    }
  }

  private emitNoteOn(midi: number, velocity: number, hand: Hand, fingerId: number): void {
    this.testNoteLog.push({ type: 'on', midi, velocity, fingerId, t: performance.now() });
    if (this.testNoteLog.length > 500) {
      this.testNoteLog.splice(0, this.testNoteLog.length - 500);
    }
    this.callbacks.onNoteOn(midi, velocity, hand, fingerId);
  }

  private emitNoteOff(midi: number, fingerId: number): void {
    this.testNoteLog.push({ type: 'off', midi, fingerId, t: performance.now() });
    if (this.testNoteLog.length > 500) {
      this.testNoteLog.splice(0, this.testNoteLog.length - 500);
    }
    this.callbacks.onNoteOff(midi, fingerId);
  }

  private releaseAllActiveSlots(): void {
    for (const [slotId, slot] of Array.from(this.slotStates.entries())) {
      if (slot.pressed && slot.midi !== null) {
        this.emitNoteOff(slot.midi, slotId);
      }
    }
    this.slotStates.clear();
  }

  private buildBaseStatus(overrides: Partial<PaperStatus>): PaperStatus {
    return {
      state: 'DISCONNECTED',
      fps: 0,
      dotsVisible: 0,
      calibrated: true,
      darkModeBoost: this.darkModeBoost,
      wsUrl: this.lastStatus?.wsUrl ?? 'ws://localhost:8765',
      simulated: false,
      activeFingers: [],
      keysLocked: 0,
      totalKeys: 25,
      bendRmsPx: 0,
      bendMaxPx: 0,
      isBent: false,
      videoUrl: null,
      sourceMode: 'browser',
      engineMode: 'browser',
      cameraFacing: this.facingMode,
      browserLoading: false,
      browserError: null,
      bendSim: 'none',
      trackedKeys: [],
      shadowModel: this.shadowNet?.version
        ? `${this.shadowNet.version} (Browser)`
        : null,
      shadowModelLoaded: Boolean(this.shadowNet),
      shadowLatencyMs: 0,
      recording: false,
      recordingDurationSec: 0,
      recordingFrames: 0,
      recordingDir: null,
      lastRecordingDir: this.lastRecName,
      ...overrides,
    };
  }

  private emitStatus(status: PaperStatus): void {
    this.lastStatus = status;
    if (!this.disposed) {
      this.callbacks.onStatus(this.getStatus());
    }
  }
}

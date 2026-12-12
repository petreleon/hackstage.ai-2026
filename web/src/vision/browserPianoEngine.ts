import { MIDI_MAX, MIDI_MIN } from '../music/pianoLayout';
import type {
  Hand,
  PaperFingerOverlay,
  PaperLockState,
  PaperStatus,
} from '../types/piano';
import {
  buildRectificationMatrix,
  invert3x3,
  mul3x3,
  warpPerspectiveRgbFloat01,
} from './homography';
import {
  BentContactShadowBrowser,
  SheetFingerNetV72Browser,
  ensureLiteRtLoaded,
} from './litertModels';
import {
  ClientIndividualKeyTracker,
  ClientPageTracker,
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
}

const RECT_W = 256;
const RECT_H = 192;
const RECT_U_MIN = -0.15;
const RECT_U_MAX = 1.15;
const RECT_V_MIN = -0.22;
const RECT_V_MAX = 1.22;
const MAX_WORK_WIDTH = 720;
const TARGET_FRAME_INTERVAL_MS = 32; // ~30 Hz inference loop
const SLOT_RELEASE_GRACE_MS = 120;
const HYSTERESIS_BAND = 0.14;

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

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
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

export class BrowserPianoEngine {
  private callbacks: BrowserPianoEngineCallbacks;
  private pageTracker = new ClientPageTracker();
  private keyTracker = new ClientIndividualKeyTracker();
  private fingerNet: SheetFingerNetV72Browser | null = null;
  private shadowNet: BentContactShadowBrowser | null = null;
  private modelsLoadingPromise: Promise<void> | null = null;

  private workCanvas: HTMLCanvasElement | null = null;
  private workCtx: CanvasRenderingContext2D | null = null;
  private rectRgbBuf = new Float32Array(RECT_W * RECT_H * 3);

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
  private recStartMs = 0;
  private recFrames = 0;
  private activeRecName: string | null = null;
  private lastRecName: string | null = null;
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
    await vid.play().catch(() => {
      // Allow frame stepping even if autoplay requires user interaction
    });
  }

  private async ensureModelsLoaded(): Promise<void> {
    if (this.fingerNet && this.shadowNet) return;
    if (!this.modelsLoadingPromise) {
      this.modelsLoadingPromise = (async () => {
        await ensureLiteRtLoaded();
        const [fNet, sNet] = await Promise.all([
          SheetFingerNetV72Browser.load(),
          BentContactShadowBrowser.load(),
        ]);
        if (this.disposed) {
          fNet.dispose();
          sNet.dispose();
          return;
        }
        this.fingerNet = fNet;
        this.shadowNet = sNet;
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
      const filename = `papersynthesia-browser-rec-${formatRecTimestamp()}.${ext}`;

      this.recordedChunks = [];
      this.recStartMs = performance.now();
      this.recFrames = 0;
      this.activeRecName = filename;
      this.mediaRecorder = recorder;

      recorder.ondataavailable = (ev: BlobEvent) => {
        if (ev.data && ev.data.size > 0) {
          this.recordedChunks.push(ev.data);
        }
      };

      recorder.onstop = () => {
        const chunks = this.recordedChunks;
        this.recordedChunks = [];
        const savedName = this.activeRecName ?? 'papersynthesia-browser-rec.webm';
        this.activeRecName = null;
        this.mediaRecorder = null;

        if (chunks.length > 0 && typeof document !== 'undefined' && typeof URL !== 'undefined') {
          const blob = new Blob(chunks, { type: mimeType ?? 'video/webm' });
          const blobUrl = URL.createObjectURL(blob);
          const a = document.createElement('a');
          a.href = blobUrl;
          a.download = savedName;
          a.style.display = 'none';
          document.body.appendChild(a);
          a.click();
          window.setTimeout(() => {
            a.remove();
            URL.revokeObjectURL(blobUrl);
          }, 1500);
          this.lastRecName = savedName;
        }

        this.emitStatus({
          ...this.lastStatus,
          recording: false,
          recordingDurationSec: 0,
          recordingFrames: 0,
          recordingDir: null,
          lastRecordingDir: this.lastRecName,
        });
      };

      recorder.start(250);
      this.emitStatus({
        ...this.lastStatus,
        recording: true,
        recordingDurationSec: 0,
        recordingFrames: 0,
        recordingDir: filename,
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
    this.releaseAllActiveSlots();

    this.emitStatus(
      this.buildBaseStatus({
        state: 'SEARCHING',
        browserLoading: false,
        browserError: null,
        shadowModel: this.shadowNet?.version
          ? `${this.shadowNet.version} (Browser)`
          : 'BentContactShadowNet-v2.2 (Browser)',
        shadowModelLoaded: Boolean(this.shadowNet),
      })
    );

    this.scheduleNextFrame(token);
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
      const seenSlots = new Set<number>();

      const canRunAi =
        Boolean(this.fingerNet && this.shadowNet && S_RECT_TO_NORM) &&
        page.hasHomography &&
        page.H_camToNorm !== null &&
        page.H_normToCam !== null &&
        (page.status !== 'SEARCHING' || keysRes.keysLocked >= 16);

      if (canRunAi && page.H_normToCam && this.fingerNet && this.shadowNet && S_RECT_TO_NORM) {
        const H_dstToSrc = mul3x3(page.H_normToCam, S_RECT_TO_NORM);
        warpPerspectiveRgbFloat01(rgba, w, h, H_dstToSrc, RECT_W, RECT_H, this.rectRgbBuf);

        const detections = await this.fingerNet.predictFromRectifiedRgb(
          this.rectRgbBuf,
          page.H_normToCam
        );

        if (!this.running || this.disposed || token !== this.runToken) return;

        const pressThresh = this.shadowNet.threshold || 0.5;
        const releaseThresh = Math.max(0.15, pressThresh - HYSTERESIS_BAND);

        for (const det of detections) {
          seenSlots.add(det.slotId);
          const hit = this.keyTracker.mapPointPx(det.tipPx.x, det.tipPx.y, keysRes);

          let keyQuadPx: Array<[number, number]> | null = null;
          if (hit) {
            const matchedPoly = keysRes.keysByMidi.get(hit.midi);
            if (matchedPoly && matchedPoly.quadNorm.length === 4) {
              keyQuadPx = matchedPoly.quadNorm.map(([nx, ny]) => [nx * w, ny * h]);
            }
          }

          const shadowPred = await this.shadowNet.predict(
            rgba,
            w,
            h,
            det.tipPx,
            det.dipPx,
            keyQuadPx,
            det.fingerScalePx
          );
          if (!this.running || this.disposed || token !== this.runToken) return;

          totalShadowMs += shadowPred.latencyMs;
          shadowCount += 1;

          const prob = clamp01(shadowPred.prob);
          const intensity = clamp01(shadowPred.shadowIntensity);
          const midi = hit && hit.midi >= MIDI_MIN && hit.midi <= MIDI_MAX ? hit.midi : undefined;

          let slot = this.slotStates.get(det.slotId);
          if (!slot) {
            slot = { pressed: false, midi: null, lastSeenMs: nowMs };
            this.slotStates.set(det.slotId, slot);
          }
          slot.lastSeenMs = nowMs;

          const wasPressed = slot.pressed;
          const prevMidi = slot.midi;
          let nextPressed = wasPressed;

          if (!wasPressed && prob >= pressThresh && midi !== undefined) {
            nextPressed = true;
          } else if (wasPressed && (prob < releaseThresh || midi === undefined)) {
            nextPressed = false;
          }

          if (nextPressed && midi !== undefined) {
            if (!wasPressed) {
              const vel = Math.max(0.35, Math.min(0.98, 0.45 + 0.55 * prob));
              const hand: Hand = midi < 60 ? 'left' : 'right';
              slot.pressed = true;
              slot.midi = midi;
              this.emitNoteOn(midi, vel, hand, det.slotId);
            } else if (prevMidi !== null && prevMidi !== midi) {
              // Finger slid to a neighboring key while staying pressed
              this.emitNoteOff(prevMidi, det.slotId);
              const vel = Math.max(0.35, Math.min(0.98, 0.45 + 0.55 * prob));
              const hand: Hand = midi < 60 ? 'left' : 'right';
              slot.midi = midi;
              this.emitNoteOn(midi, vel, hand, det.slotId);
            }
          } else if (wasPressed) {
            if (prevMidi !== null) {
              this.emitNoteOff(prevMidi, det.slotId);
            }
            slot.pressed = false;
            slot.midi = null;
          }

          activeFingers.push({
            id: det.slotId,
            u: clamp01(det.tipUv.u),
            v: clamp01(det.tipUv.v),
            xNorm: clamp01(det.tipPx.x / w),
            yNorm: clamp01(det.tipPx.y / h),
            pressed: slot.pressed,
            midi,
            shadowProb: Number(prob.toFixed(3)),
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

      const isRecording = Boolean(this.mediaRecorder && this.mediaRecorder.state === 'recording');
      if (isRecording) {
        this.recFrames += 1;
      }
      const recDurationSec = isRecording
        ? Number(((nowMs - this.recStartMs) / 1000).toFixed(1))
        : 0;

      let lockState: PaperLockState = 'SEARCHING';
      if (
        page.status === '4/4' ||
        page.status === '3/4' ||
        page.status === '2/4' ||
        keysRes.keysLocked >= 16
      ) {
        lockState = 'LOCKED';
      } else if (page.status === 'HOLD') {
        lockState = 'HOLD';
      }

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
        browserError: null,
        bendSim: 'none',
        trackedKeys: keysRes.keys,
        shadowModel: this.shadowNet?.version
          ? `${this.shadowNet.version} (Browser)`
          : 'BentContactShadowNet-v2.2 (Browser)',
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
        : 'BentContactShadowNet-v2.2 (Browser)',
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

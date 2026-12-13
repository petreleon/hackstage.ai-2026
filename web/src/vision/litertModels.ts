/**
 * Browser LiteRT.js (`@litertjs/core`, WASM XNNPACK) runtime wrappers for:
 *   1. `SheetFingerNetV72Browser`: rectified 256x192x3 RGB -> 96x128x9 stride-2
 *      fingertip + phalanx detector with 3x3 peak NMS, `soft_3x3_decode`,
 *      white-key spacing suppression, and persistent `slotId` tracking.
 *   2. `BentContactShadowBrowser`: 64x64x8 contact-shadow crop + 6 physics
 *      scalars -> calibrated contact probability & shadow intensity.
 *
 * All LiteRT WASM `Tensor` handles are explicitly deleted in `finally` blocks
 * to guarantee zero WASM heap leaks during continuous 30 FPS inference.
 */

import {
  getGlobalLiteRtPromise,
  loadAndCompile,
  loadLiteRt,
  Tensor,
  type CompiledModel,
  type TensorDetails,
} from '@litertjs/core';
import { extractBentContactShadowCrop } from './contactShadowFeatures';

export interface BrowserFingerDetection {
  slotId: number;
  score: number;
  tipPx: { x: number; y: number };
  dipPx: { x: number; y: number };
  tipUv: { u: number; v: number };
  dipUv: { u: number; v: number };
  fingerScalePx: number;
  isCoasted?: boolean;
}

export interface StabilizerObservation {
  u: number;
  v: number;
  dipU: number;
  dipV: number;
  score: number;
  shadowProb: number;
  dtSec: number;
}

export interface StabilizerPrediction {
  corrUKw: number;
  corrVKw: number;
  stationaryProb: number;
  contactProb: number;
  latencyMs: number;
  usedModel: boolean;
}

export interface FingerAnchorState {
  initialized: boolean;
  stabU: number;
  stabV: number;
  stabDipU: number;
  stabDipV: number;
  stationaryProb: number;
}

export interface ShadowPrediction {
  prob: number;
  rawLogit: number;
  shadowIntensity: number;
  penumbraSharpness: number;
  threshold: number;
  isDarkKey: boolean;
  latencyMs: number;
}

// Canonical compact A4 piano geometry matching backend/individual_key_tracker.py
const WHITE_KEY_W_U = 252.0 / 265.0 / 15.0; // ~0.063396
const WHITE_KEY_W_V = 16.8 / 178.0; // ~0.094382

const DEFAULT_LITERT_WASM_URL = '/litert-wasm/';
const DEFAULT_SFN_MODEL_URL = '/models/sheet_finger_net.tflite';
const DEFAULT_SFN_META_URL = '/models/sheet_finger_net_meta.json';
const DEFAULT_SHADOW_MODEL_URL = '/models/bent_contact_shadow.tflite';
const DEFAULT_SHADOW_META_URL = '/models/bent_contact_shadow_meta.json';
const DEFAULT_STAB_MODEL_URL = '/models/finger_stabilizer.tflite';
const DEFAULT_STAB_META_URL = '/models/finger_stabilizer_meta.json';

const STAB_WINDOW_LEN = 8;
const STAB_NUM_FEATURES = 10;
const STAB_MAX_CORR_KW = 1.5;

let liteRtInitPromise: Promise<void> | null = null;

/**
 * Load the LiteRT.js WASM runtime once (safe for concurrent callers).
 */
export async function ensureLiteRtLoaded(): Promise<void> {
  if (liteRtInitPromise) return liteRtInitPromise;

  const existing = getGlobalLiteRtPromise();
  if (existing) {
    liteRtInitPromise = existing.then(() => undefined).catch((err) => {
      liteRtInitPromise = null;
      throw err;
    });
    return liteRtInitPromise;
  }

  liteRtInitPromise = loadLiteRt(DEFAULT_LITERT_WASM_URL)
    .then(() => undefined)
    .catch((err) => {
      liteRtInitPromise = null;
      throw err;
    });
  return liteRtInitPromise;
}

function sigmoid(x: number): number {
  if (!Number.isFinite(x)) return x === Infinity ? 1.0 : 0.0;
  const xc = x < -30 ? -30 : x > 30 ? 30 : x;
  return 1.0 / (1.0 + Math.exp(-xc));
}

function clamp(v: number, lo: number, hi: number): number {
  if (Number.isNaN(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

function parseFinite(
  val: unknown,
  fallback: number,
  lo?: number,
  hi?: number,
): number {
  if (typeof val !== 'number' || !Number.isFinite(val)) return fallback;
  if (lo !== undefined && val < lo) return fallback;
  if (hi !== undefined && val > hi) return fallback;
  return val;
}

function shapeProduct(shape: Int32Array | readonly number[]): number {
  let prod = 1;
  for (let i = 0; i < shape.length; i++) {
    prod *= shape[i] > 0 ? shape[i] : 1;
  }
  return prod;
}

function projectHomography(H: Float64Array, u: number, v: number): { x: number; y: number } {
  const w = H[6] * u + H[7] * v + H[8];
  const safeW = Math.abs(w) < 1e-12 ? (w < 0 ? -1e-12 : 1e-12) : w;
  return {
    x: (H[0] * u + H[1] * v + H[2]) / safeW,
    y: (H[3] * u + H[4] * v + H[5]) / safeW,
  };
}

function safeDeleteTensor(t: Tensor | null | undefined): void {
  if (t && !t.deleted) {
    try {
      t.delete();
    } catch {
      // Ignore already-deleted WASM handle
    }
  }
}

async function fetchJsonOptional<T>(url: string): Promise<Partial<T>> {
  try {
    const res = await fetch(url);
    if (!res.ok) return {};
    return (await res.json()) as Partial<T>;
  } catch {
    return {};
  }
}

// ---------------------------------------------------------------------------
// SheetFingerNetV72Browser (256x192x3 -> 96x128x9)
// ---------------------------------------------------------------------------
interface SheetFingerNetMeta {
  model_version: string;
  rect_w: number;
  rect_h: number;
  grid_w: number;
  grid_h: number;
  u_min: number;
  u_max: number;
  v_min: number;
  v_max: number;
  soft_3x3_decode: boolean;
  calibrated_threshold: number;
  output_channels: number;
}

interface FingerTrackSlot {
  slotId: number;
  u: number;
  v: number;
  dipU: number;
  dipV: number;
  lastScore: number;
  fingerScalePx: number;
  missed: number;
}

export class SheetFingerNetV72Browser {
  readonly version: string;

  private readonly model: CompiledModel;
  private readonly rectW: number;
  private readonly rectH: number;
  private readonly gridW: number;
  private readonly gridH: number;
  private readonly outChannels: number;
  private readonly uMin: number;
  private readonly uSpan: number;
  private readonly vMin: number;
  private readonly vSpan: number;
  private readonly soft3x3Decode: boolean;
  private readonly scoreThreshold: number;

  private readonly probsBuf: Float32Array;
  private tracks: FingerTrackSlot[] = [];
  private disposed = false;

  private constructor(model: CompiledModel, meta: Partial<SheetFingerNetMeta>) {
    this.model = model;
    this.version = meta.model_version ?? '7.2.0-stride2-soft3x3-dotlock';

    const inDetails = model.getInputDetails();
    const outDetails = model.getOutputDetails();

    const inShape = inDetails[0]?.shape;
    const outShape = outDetails[0]?.shape;

    this.rectH = inShape && inShape.length === 4 && inShape[1] > 0 ? inShape[1] : (meta.rect_h ?? 192);
    this.rectW = inShape && inShape.length === 4 && inShape[2] > 0 ? inShape[2] : (meta.rect_w ?? 256);
    this.gridH = outShape && outShape.length === 4 && outShape[1] > 0 ? outShape[1] : (meta.grid_h ?? 96);
    this.gridW = outShape && outShape.length === 4 && outShape[2] > 0 ? outShape[2] : (meta.grid_w ?? 128);
    this.outChannels =
      outShape && outShape.length === 4 && outShape[3] > 0 ? outShape[3] : (meta.output_channels ?? 9);
    if (this.outChannels < 5) {
      throw new Error(`SheetFingerNetV72Browser expected >= 5 output channels, got ${this.outChannels}`);
    }

    this.uMin = meta.u_min ?? -0.15;
    const uMax = meta.u_max ?? 1.15;
    const rawUSpan = uMax - this.uMin;
    this.uSpan = Number.isFinite(rawUSpan) && rawUSpan > 1e-6 ? rawUSpan : 1.3;

    this.vMin = meta.v_min ?? -0.22;
    const vMax = meta.v_max ?? 1.22;
    const rawVSpan = vMax - this.vMin;
    this.vSpan = Number.isFinite(rawVSpan) && rawVSpan > 1e-6 ? rawVSpan : 1.44;

    this.soft3x3Decode = meta.soft_3x3_decode ?? true;
    this.scoreThreshold = meta.calibrated_threshold ?? 0.5;
    this.probsBuf = new Float32Array(this.gridH * this.gridW);
  }

  static async load(
    modelUrl: string = DEFAULT_SFN_MODEL_URL,
    metaUrl: string = DEFAULT_SFN_META_URL,
  ): Promise<SheetFingerNetV72Browser> {
    await ensureLiteRtLoaded();
    const [model, meta] = await Promise.all([
      loadAndCompile(modelUrl, { accelerator: 'wasm' }),
      fetchJsonOptional<SheetFingerNetMeta>(metaUrl),
    ]);
    return new SheetFingerNetV72Browser(model, meta);
  }

  reset(): void {
    this.tracks = [];
  }

  async predictFromRectifiedRgb(
    rectRgbFloat01: Float32Array,
    H_normToCam: Float64Array,
  ): Promise<BrowserFingerDetection[]> {
    if (this.disposed) return [];

    const expectedLen = this.rectH * this.rectW * 3;
    if (rectRgbFloat01.length < expectedLen) {
      throw new Error(
        `SheetFingerNetV72Browser expected ${expectedLen} floats (${this.rectH}x${this.rectW}x3), got ${rectRgbFloat01.length}`,
      );
    }

    let tIn: Tensor | null = null;
    let outs: Tensor[] = [];
    let gridData: Float32Array;

    try {
      const inputSlice =
        rectRgbFloat01.length === expectedLen
          ? rectRgbFloat01
          : rectRgbFloat01.subarray(0, expectedLen);
      tIn = new Tensor(inputSlice, [1, this.rectH, this.rectW, 3]);
      outs = await this.model.run([tIn]);
      if (this.disposed || outs.length === 0 || !outs[0]) {
        return [];
      }
      const rawOut = await outs[0].data();
      gridData = rawOut instanceof Float32Array ? rawOut : new Float32Array(rawOut as ArrayLike<number>);
    } finally {
      safeDeleteTensor(tIn);
      for (let i = 0; i < outs.length; i++) safeDeleteTensor(outs[i]);
    }

    if (this.disposed) return [];
    return this.decodeGrid(gridData, H_normToCam);
  }

  private decodeGrid(grid: Float32Array, H_normToCam: Float64Array): BrowserFingerDetection[] {
    const H = this.gridH;
    const W = this.gridW;
    const C = this.outChannels;
    const totalCells = H * W;
    if (grid.length < totalCells * C) {
      this.ageUnmatchedTracks(new Set());
      return [];
    }
    const probs = this.probsBuf;

    // 1. Compute calibrated peak probabilities from ch0 logits
    for (let i = 0; i < totalCells; i++) {
      probs[i] = sigmoid(grid[i * C]);
    }

    // 2. 3x3 local peak NMS above threshold (> 0.50)
    const peakIndices: number[] = [];
    const thresh = this.scoreThreshold;
    for (let y = 0; y < H; y++) {
      const y0 = y > 0 ? y - 1 : 0;
      const y1 = y < H - 1 ? y + 1 : H - 1;
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        const p = probs[idx];
        if (p <= thresh) continue;

        const x0 = x > 0 ? x - 1 : 0;
        const x1 = x < W - 1 ? x + 1 : W - 1;
        let isMax = true;
        for (let ny = y0; ny <= y1 && isMax; ny++) {
          const rowOff = ny * W;
          for (let nx = x0; nx <= x1; nx++) {
            if (probs[rowOff + nx] > p) {
              isMax = false;
              break;
            }
          }
        }
        if (isMax) peakIndices.push(idx);
      }
    }

    if (peakIndices.length === 0) {
      const matchedEmpty = new Set<number>();
      this.ageUnmatchedTracks(matchedEmpty);
      const coasted: BrowserFingerDetection[] = [];
      this.appendCoastedDetections(matchedEmpty, H_normToCam, coasted);
      return coasted;
    }

    peakIndices.sort((a, b) => probs[b] - probs[a]);

    const strideX = this.rectW / W;
    const strideY = this.rectH / H;
    const invRectW = this.uSpan / this.rectW;
    const invRectH = this.vSpan / this.rectH;
    const minDistKw = 0.55;
    const minDistRectPx = 6.0;
    const maxTips = 10;

    interface RawDet {
      score: number;
      tipRectX: number;
      tipRectY: number;
      tipUv: { u: number; v: number };
      dipUv: { u: number; v: number };
      dipPx: { x: number; y: number };
      tipPx: { x: number; y: number };
      fingerScalePx: number;
    }

    const accepted: RawDet[] = [];

    for (let k = 0; k < peakIndices.length; k++) {
      const idx = peakIndices[k];
      const gy = (idx / W) | 0;
      const gx = idx - gy * W;
      const score = probs[idx];

      let tipRx = 0;
      let tipRy = 0;
      let dipDu = 0;
      let dipDv = 0;

      if (this.soft3x3Decode) {
        const y0 = Math.max(0, gy - 1);
        const y1 = Math.min(H - 1, gy + 1);
        const x0 = Math.max(0, gx - 1);
        const x1 = Math.min(W - 1, gx + 1);

        let maxLogit = -Infinity;
        for (let ny = y0; ny <= y1; ny++) {
          for (let nx = x0; nx <= x1; nx++) {
            const rawL = grid[(ny * W + nx) * C];
            const lv = Number.isFinite(rawL) ? 2.0 * rawL : -60.0;
            if (lv > maxLogit) maxLogit = lv;
          }
        }

        let wSum = 0;
        const weights: number[] = [];
        const coords: Array<[number, number]> = [];
        for (let ny = y0; ny <= y1; ny++) {
          for (let nx = x0; nx <= x1; nx++) {
            const rawL = grid[(ny * W + nx) * C];
            const lv = Number.isFinite(rawL) ? 2.0 * rawL : -60.0;
            const w = Math.exp(lv - maxLogit);
            weights.push(w);
            coords.push([nx, ny]);
            wSum += w;
          }
        }
        const invW = 1.0 / Math.max(wSum, 1e-12);
        for (let i = 0; i < weights.length; i++) {
          const wij = weights[i] * invW;
          const [nx, ny] = coords[i];
          const base = (ny * W + nx) * C;
          const rawDx = grid[base + 1];
          const rawDy = grid[base + 2];
          const rawDu = grid[base + 3];
          const rawDv = grid[base + 4];
          const dx = clamp(Number.isFinite(rawDx) ? rawDx : 0, -1.1, 2.1);
          const dy = clamp(Number.isFinite(rawDy) ? rawDy : 0, -1.1, 2.1);
          tipRx += wij * (nx + dx) * strideX;
          tipRy += wij * (ny + dy) * strideY;
          dipDu += wij * (Number.isFinite(rawDu) ? rawDu : 0);
          dipDv += wij * (Number.isFinite(rawDv) ? rawDv : 0);
        }
      } else {
        const base = idx * C;
        const rawDx = grid[base + 1];
        const rawDy = grid[base + 2];
        const rawDu = grid[base + 3];
        const rawDv = grid[base + 4];
        const dx = clamp(Number.isFinite(rawDx) ? rawDx : 0, -0.5, 1.5);
        const dy = clamp(Number.isFinite(rawDy) ? rawDy : 0, -0.5, 1.5);
        tipRx = (gx + dx) * strideX;
        tipRy = (gy + dy) * strideY;
        dipDu = Number.isFinite(rawDu) ? rawDu : 0;
        dipDv = Number.isFinite(rawDv) ? rawDv : 0;
      }

      // Rectified pixels -> canonical sheet (u, v) matching H_RECT_TO_NORM
      const tipU = this.uMin + (tipRx + 0.5) * invRectW;
      const tipV = this.vMin + (tipRy + 0.5) * invRectH;

      // Minimum inter-fingertip spacing >= 0.55 white keys
      let tooClose = false;
      for (let j = 0; j < accepted.length; j++) {
        const prev = accepted[j];
        const distKw = Math.hypot(
          (tipU - prev.tipUv.u) / WHITE_KEY_W_U,
          (tipV - prev.tipUv.v) / WHITE_KEY_W_V,
        );
        if (distKw < minDistKw) {
          tooClose = true;
          break;
        }
        if (Math.hypot(tipRx - prev.tipRectX, tipRy - prev.tipRectY) < minDistRectPx) {
          tooClose = true;
          break;
        }
      }
      if (tooClose) continue;

      const dipU = tipU + dipDu;
      const dipV = tipV + dipDv;

      const tipPx = projectHomography(H_normToCam, tipU, tipV);
      const dipPx = projectHomography(H_normToCam, dipU, dipV);
      if (
        !Number.isFinite(tipPx.x) ||
        !Number.isFinite(tipPx.y) ||
        !Number.isFinite(dipPx.x) ||
        !Number.isFinite(dipPx.y)
      ) {
        continue;
      }

      const fingerScalePx = clamp(Math.hypot(tipPx.x - dipPx.x, tipPx.y - dipPx.y), 12.0, 48.0);
      accepted.push({
        score,
        tipRectX: tipRx,
        tipRectY: tipRy,
        tipUv: { u: tipU, v: tipV },
        dipUv: { u: dipU, v: dipV },
        tipPx,
        dipPx,
        fingerScalePx,
      });

      if (accepted.length >= maxTips) break;
    }

    // 3. Persistent slotId association (tighter 1.35 * WHITE_KEY_W_U radius to prevent adjacent-finger swaps)
    const maxMatchDist = 1.35 * WHITE_KEY_W_U;
    const pairs: Array<{ ti: number; di: number; dist: number }> = [];
    for (let ti = 0; ti < this.tracks.length; ti++) {
      const tr = this.tracks[ti];
      for (let di = 0; di < accepted.length; di++) {
        const det = accepted[di];
        const dist = Math.hypot(det.tipUv.u - tr.u, det.tipUv.v - tr.v);
        if (dist <= maxMatchDist) {
          pairs.push({ ti, di, dist });
        }
      }
    }
    pairs.sort((a, b) => a.dist - b.dist);

    const matchedTracks = new Set<number>();
    const detSlotIds = new Int32Array(accepted.length).fill(-1);
    for (let i = 0; i < pairs.length; i++) {
      const { ti, di } = pairs[i];
      if (matchedTracks.has(ti) || detSlotIds[di] >= 0) continue;
      matchedTracks.add(ti);
      const tr = this.tracks[ti];
      const det = accepted[di];
      tr.u = det.tipUv.u;
      tr.v = det.tipUv.v;
      tr.dipU = det.dipUv.u;
      tr.dipV = det.dipUv.v;
      tr.lastScore = det.score;
      tr.fingerScalePx = det.fingerScalePx;
      tr.missed = 0;
      detSlotIds[di] = tr.slotId;
    }

    const coastedMatchedIds = new Set<number>();
    for (const ti of matchedTracks) {
      coastedMatchedIds.add(this.tracks[ti].slotId);
    }
    this.ageUnmatchedTracks(matchedTracks);

    // Allocate free compact slot IDs (1..10, then ascending) for newly appeared detections
    const usedIds = new Set<number>(this.tracks.map((t) => t.slotId));
    const allocSlotId = (): number => {
      let id = 1;
      while (usedIds.has(id)) id++;
      usedIds.add(id);
      return id;
    };

    const results: BrowserFingerDetection[] = [];
    for (let di = 0; di < accepted.length; di++) {
      const det = accepted[di];
      let slotId = detSlotIds[di];
      if (slotId < 0) {
        slotId = allocSlotId();
        this.tracks.push({
          slotId,
          u: det.tipUv.u,
          v: det.tipUv.v,
          dipU: det.dipUv.u,
          dipV: det.dipUv.v,
          lastScore: det.score,
          fingerScalePx: det.fingerScalePx,
          missed: 0,
        });
      }
      results.push({
        slotId,
        score: det.score,
        tipPx: det.tipPx,
        dipPx: det.dipPx,
        tipUv: det.tipUv,
        dipUv: det.dipUv,
        fingerScalePx: det.fingerScalePx,
        isCoasted: false,
      });
    }

    this.appendCoastedDetections(coastedMatchedIds, H_normToCam, results);
    return results;
  }

  private appendCoastedDetections(
    matchedSlotIds: Set<number>,
    H_normToCam: Float64Array,
    out: BrowserFingerDetection[],
  ): void {
    for (let i = 0; i < this.tracks.length; i++) {
      const tr = this.tracks[i];
      if (matchedSlotIds.has(tr.slotId)) continue;
      if (tr.missed !== 1 || tr.lastScore < 0.55) continue;
      const tipPx = projectHomography(H_normToCam, tr.u, tr.v);
      const dipPx = projectHomography(H_normToCam, tr.dipU, tr.dipV);
      if (
        !Number.isFinite(tipPx.x) ||
        !Number.isFinite(tipPx.y) ||
        !Number.isFinite(dipPx.x) ||
        !Number.isFinite(dipPx.y)
      ) {
        continue;
      }
      out.push({
        slotId: tr.slotId,
        score: tr.lastScore * Math.pow(0.75, tr.missed),
        tipPx,
        dipPx,
        tipUv: { u: tr.u, v: tr.v },
        dipUv: { u: tr.dipU, v: tr.dipV },
        fingerScalePx: tr.fingerScalePx,
        isCoasted: true,
      });
    }
  }

  private ageUnmatchedTracks(matchedTrackIndices: Set<number>): void {
    const kept: FingerTrackSlot[] = [];
    for (let i = 0; i < this.tracks.length; i++) {
      const tr = this.tracks[i];
      if (matchedTrackIndices.has(i)) {
        kept.push(tr);
      } else {
        tr.missed += 1;
        if (tr.missed <= 10) kept.push(tr);
      }
    }
    this.tracks = kept;
  }

  dispose(): void {
    if (!this.disposed) {
      this.disposed = true;
      if (!this.model.deleted) {
        this.model.delete();
      }
    }
  }
}

// ---------------------------------------------------------------------------
// BentContactShadowBrowser (64x64x8 + 6 -> contact_logit + 16x16x1 mask)
// ---------------------------------------------------------------------------
interface BentContactShadowMeta {
  version: string;
  temperature: number;
  logit_bias: number;
  threshold: number;
  temperature_white: number;
  logit_bias_white: number;
  threshold_white: number;
  temperature_black: number;
  logit_bias_black: number;
  threshold_black: number;
  dark_key_phys_threshold: number;
}

export class BentContactShadowBrowser {
  readonly version: string;
  readonly threshold: number;
  readonly temperature: number;
  readonly logitBias: number;
  readonly temperatureWhite: number;
  readonly logitBiasWhite: number;
  readonly thresholdWhite: number;
  readonly temperatureBlack: number;
  readonly logitBiasBlack: number;
  readonly thresholdBlack: number;
  readonly darkKeyPhysThreshold: number;

  private readonly model: CompiledModel;
  private readonly cropInputPos: number;
  private readonly physInputPos: number;
  private readonly logitOutputPos: number;
  private readonly maskOutputPos: number;
  private readonly cropBuf = new Float32Array(64 * 64 * 8);
  private readonly physBuf = new Float32Array(6);
  private disposed = false;

  private constructor(model: CompiledModel, meta: Partial<BentContactShadowMeta>) {
    this.model = model;
    this.version = typeof meta.version === 'string' && meta.version.length > 0
      ? meta.version
      : 'BentContactShadowNet-v1.0';
    this.temperature = parseFinite(meta.temperature, 1.0, 0.1, 10.0);
    this.logitBias = parseFinite(meta.logit_bias, 0.0);
    this.threshold = parseFinite(meta.threshold, 0.5, 0.01, 0.99);
    this.darkKeyPhysThreshold = parseFinite(meta.dark_key_phys_threshold, 0.5, 0.0, 1.0);

    // Backwards-compatible per-key-type Platt calibration (falls back cleanly to global v2.2 params)
    this.temperatureWhite = parseFinite(meta.temperature_white, this.temperature, 0.1, 10.0);
    this.logitBiasWhite = parseFinite(meta.logit_bias_white, this.logitBias);
    this.thresholdWhite = parseFinite(meta.threshold_white, this.threshold, 0.01, 0.99);
    this.temperatureBlack = parseFinite(meta.temperature_black, this.temperature, 0.1, 10.0);
    this.logitBiasBlack = parseFinite(meta.logit_bias_black, this.logitBias);
    this.thresholdBlack = parseFinite(meta.threshold_black, this.threshold, 0.01, 0.99);

    const inDetails: readonly TensorDetails[] = model.getInputDetails();
    let cropPos = -1;
    let physPos = -1;
    for (let i = 0; i < inDetails.length; i++) {
      const shp = inDetails[i].shape;
      if (shp.length === 4 && shp[1] === 64 && shp[2] === 64 && shp[3] === 8) {
        cropPos = i;
      } else if (shp.length === 2 && shp[1] === 6) {
        physPos = i;
      }
    }
    if (cropPos < 0 || physPos < 0 || cropPos === physPos) {
      throw new Error(
        `BentContactShadowBrowser unexpected input tensors: ${inDetails
          .map((d) => `${d.name}[${Array.from(d.shape).join(',')}]`)
          .join(', ')}`,
      );
    }
    this.cropInputPos = cropPos;
    this.physInputPos = physPos;

    const outDetails: readonly TensorDetails[] = model.getOutputDetails();
    let logitPos = -1;
    let maskPos = -1;
    for (let i = 0; i < outDetails.length; i++) {
      const nElems = shapeProduct(outDetails[i].shape);
      if (nElems === 1) {
        logitPos = i;
      } else if (nElems === 256) {
        maskPos = i;
      }
    }
    if (logitPos < 0) {
      throw new Error(
        `BentContactShadowBrowser missing scalar contact_logit output: ${outDetails
          .map((d) => `${d.name}[${Array.from(d.shape).join(',')}]`)
          .join(', ')}`,
      );
    }
    this.logitOutputPos = logitPos;
    this.maskOutputPos = maskPos;
  }

  getThreshold(isDarkKey?: boolean): number {
    if (isDarkKey === undefined) return this.threshold;
    return isDarkKey ? this.thresholdBlack : this.thresholdWhite;
  }

  static async load(
    modelUrl: string = DEFAULT_SHADOW_MODEL_URL,
    metaUrl: string = DEFAULT_SHADOW_META_URL,
  ): Promise<BentContactShadowBrowser> {
    await ensureLiteRtLoaded();
    const [model, meta] = await Promise.all([
      loadAndCompile(modelUrl, { accelerator: 'wasm' }),
      fetchJsonOptional<BentContactShadowMeta>(metaUrl),
    ]);
    return new BentContactShadowBrowser(model, meta);
  }

  async predict(
    rgba: Uint8ClampedArray,
    width: number,
    height: number,
    tipPx: { x: number; y: number },
    dipPx?: { x: number; y: number } | null,
    keyQuadPx?: ReadonlyArray<[number, number]> | null,
    fingerScalePx?: number | null,
  ): Promise<ShadowPrediction> {
    const invalidTip =
      !tipPx || !Number.isFinite(tipPx.x) || !Number.isFinite(tipPx.y);
    const invalidDip =
      dipPx !== undefined &&
      dipPx !== null &&
      (!Number.isFinite(dipPx.x) || !Number.isFinite(dipPx.y));
    const invalidFrame =
      !rgba ||
      !Number.isFinite(width) ||
      !Number.isFinite(height) ||
      width <= 0 ||
      height <= 0 ||
      rgba.length < width * height * 4;

    if (this.disposed || invalidFrame || invalidTip || invalidDip) {
      return {
        prob: 0,
        rawLogit: -10,
        shadowIntensity: 0,
        penumbraSharpness: 0,
        threshold: this.threshold,
        isDarkKey: false,
        latencyMs: 0,
      };
    }

    const t0 = performance.now();
    const { crop, phys } = extractBentContactShadowCrop(
      rgba,
      width,
      height,
      tipPx,
      dipPx,
      keyQuadPx,
      fingerScalePx,
      this.cropBuf,
      this.physBuf,
    );

    let allFinite = true;
    for (let i = 0; i < crop.length; i++) {
      if (!Number.isFinite(crop[i])) {
        allFinite = false;
        break;
      }
    }
    if (allFinite) {
      for (let i = 0; i < phys.length; i++) {
        if (!Number.isFinite(phys[i])) {
          allFinite = false;
          break;
        }
      }
    }
    if (!allFinite) {
      return {
        prob: 0,
        rawLogit: -10,
        shadowIntensity: 0,
        penumbraSharpness: 0,
        threshold: this.threshold,
        isDarkKey: false,
        latencyMs: performance.now() - t0,
      };
    }

    const isDarkKey = Number.isFinite(phys[5]) && phys[5] >= this.darkKeyPhysThreshold;
    const temp = isDarkKey ? this.temperatureBlack : this.temperatureWhite;
    const bias = isDarkKey ? this.logitBiasBlack : this.logitBiasWhite;
    const thr = isDarkKey ? this.thresholdBlack : this.thresholdWhite;
    const coreOpacity = clamp(phys[0], 0, 1);
    const penumbraSharpness = clamp(phys[1], 0, 1);

    let tCrop: Tensor | null = null;
    let tPhys: Tensor | null = null;
    let outs: Tensor[] = [];
    let rawLogit = -10;
    let maskPeak = 0;

    try {
      tCrop = new Tensor(crop, [1, 64, 64, 8]);
      tPhys = new Tensor(phys, [1, 6]);

      const inputs: Tensor[] = new Array(2);
      inputs[this.cropInputPos] = tCrop;
      inputs[this.physInputPos] = tPhys;

      outs = await this.model.run(inputs);
      if (this.disposed) {
        return {
          prob: 0,
          rawLogit: -10,
          shadowIntensity: 0,
          penumbraSharpness: 0,
          threshold: thr,
          isDarkKey,
          latencyMs: 0,
        };
      }

      const logitTensor = outs[this.logitOutputPos];
      if (logitTensor) {
        const logitRaw = await logitTensor.data();
        const candidate = logitRaw.length > 0 ? Number(logitRaw[0]) : -10;
        rawLogit = Number.isFinite(candidate) ? candidate : -10;
      }

      if (this.maskOutputPos >= 0 && outs[this.maskOutputPos]) {
        const maskRaw = await outs[this.maskOutputPos].data();
        let peak = 0;
        for (let i = 0; i < maskRaw.length; i++) {
          const v = Number(maskRaw[i]);
          if (Number.isFinite(v) && v > peak) peak = v;
        }
        maskPeak = clamp(peak, 0, 1);
      }
    } finally {
      safeDeleteTensor(tCrop);
      safeDeleteTensor(tPhys);
      for (let i = 0; i < outs.length; i++) safeDeleteTensor(outs[i]);
    }

    const prob = sigmoid((rawLogit + bias) / temp);
    const shadowIntensity = clamp(0.55 * maskPeak + 0.45 * coreOpacity, 0, 1);
    const latencyMs = performance.now() - t0;

    return {
      prob,
      rawLogit,
      shadowIntensity,
      penumbraSharpness,
      threshold: thr,
      isDarkKey,
      latencyMs,
    };
  }

  dispose(): void {
    if (!this.disposed) {
      this.disposed = true;
      if (!this.model.deleted) {
        this.model.delete();
      }
    }
  }
}

// ---------------------------------------------------------------------------
// FingerStabilizerBrowser ([1, 8, 10] -> [1, 4]) + Neural Stationary Anchor Lock
// ---------------------------------------------------------------------------
interface FingerStabilizerMeta {
  model_version: string;
  max_corr_kw: number;
}

/**
 * Update per-slot stabilized UV + fused contact probability with a neural-gated
 * stationary anchor lock (identical law to `backend/finger_stabilizer_inference.py`).
 */
export function applyNeuralStationaryLock(
  state: FingerAnchorState,
  rawU: number,
  rawV: number,
  rawDipU: number,
  rawDipV: number,
  corrUKw: number,
  corrVKw: number,
  stationaryProb: number,
  contactProb: number,
  rawShadowProb: number,
): {
  stabU: number;
  stabV: number;
  stabDipU: number;
  stabDipV: number;
  stationaryProb: number;
  fusedShadowProb: number;
} {
  const ru = Number.isFinite(rawU) ? rawU : 0.5;
  const rv = Number.isFinite(rawV) ? rawV : 0.5;
  const rdu = Number.isFinite(rawDipU) ? rawDipU : ru;
  const rdv = Number.isFinite(rawDipV) ? rawDipV : rv;
  const cu = clamp(Number.isFinite(corrUKw) ? corrUKw : 0, -STAB_MAX_CORR_KW, STAB_MAX_CORR_KW);
  const cv = clamp(Number.isFinite(corrVKw) ? corrVKw : 0, -STAB_MAX_CORR_KW, STAB_MAX_CORR_KW);
  const pStill = clamp(Number.isFinite(stationaryProb) ? stationaryProb : 0, 0, 1);
  const cProb = clamp(Number.isFinite(contactProb) ? contactProb : 0, 0, 1);
  const rSh = clamp(Number.isFinite(rawShadowProb) ? rawShadowProb : 0, 0, 1);

  const uNn = ru + cu * WHITE_KEY_W_U;
  const vNn = rv + cv * WHITE_KEY_W_V;

  if (!state.initialized) {
    state.initialized = true;
    state.stabU = uNn;
    state.stabV = vNn;
    state.stabDipU = rdu;
    state.stabDipV = rdv;
  } else {
    const distKw = Math.hypot(
      (uNn - state.stabU) / WHITE_KEY_W_U,
      (vNn - state.stabV) / WHITE_KEY_W_V,
    );
    let alpha: number;
    if (pStill >= 0.70 && distKw < 0.020) {
      alpha = 0.0;
    } else if (pStill >= 0.65 && distKw < 0.22) {
      alpha = 0.24;
    } else if (pStill >= 0.45 && distKw < 0.38) {
      alpha = clamp(0.25 + 0.45 * (1.0 - pStill) + 0.30 * distKw, 0.22, 0.78);
    } else {
      alpha = clamp(0.80 + 0.18 * (1.0 - pStill), 0.80, 0.99);
    }

    state.stabU += alpha * (uNn - state.stabU);
    state.stabV += alpha * (vNn - state.stabV);
    const dipAlpha = alpha === 0.0 ? 0.04 : alpha;
    state.stabDipU += dipAlpha * (rdu - state.stabDipU);
    state.stabDipV += dipAlpha * (rdv - state.stabDipV);
  }

  state.stationaryProb = pStill;
  const nnWeight = pStill >= 0.65 ? 0.55 : 0.35;
  const fusedShadowProb = clamp((1.0 - nnWeight) * rSh + nnWeight * cProb, 0, 1);

  return {
    stabU: state.stabU,
    stabV: state.stabV,
    stabDipU: state.stabDipU,
    stabDipV: state.stabDipV,
    stationaryProb: pStill,
    fusedShadowProb,
  };
}

/** Deterministic fallback prediction when optional stabilizer model is unavailable. */
export function deterministicStabilizerPredict(
  history: readonly StabilizerObservation[],
): StabilizerPrediction {
  const n = history.length;
  if (n <= 0) {
    return { corrUKw: 0, corrVKw: 0, stationaryProb: 0.5, contactProb: 0, latencyMs: 0, usedModel: false };
  }
  const last = history[n - 1];
  if (n === 1) {
    return {
      corrUKw: 0,
      corrVKw: 0,
      stationaryProb: 0.6,
      contactProb: clamp(Number.isFinite(last.shadowProb) ? last.shadowProb : 0, 0, 1),
      latencyMs: 0,
      usedModel: false,
    };
  }
  const kStart = Math.max(0, n - 5);
  const us: number[] = [];
  const vs: number[] = [];
  const shs: number[] = [];
  for (let i = kStart; i < n; i++) {
    us.push(Number.isFinite(history[i].u) ? history[i].u : last.u);
    vs.push(Number.isFinite(history[i].v) ? history[i].v : last.v);
    shs.push(clamp(Number.isFinite(history[i].shadowProb) ? history[i].shadowProb : 0, 0, 1));
  }
  us.sort((a, b) => a - b);
  vs.sort((a, b) => a - b);
  shs.sort((a, b) => a - b);
  const mid = (us.length / 2) | 0;
  const medU = us[mid];
  const medV = vs[mid];
  const medSh = shs[(shs.length / 2) | 0];
  const dispKw = Math.hypot((last.u - medU) / WHITE_KEY_W_U, (last.v - medV) / WHITE_KEY_W_V);
  const pStill = sigmoid((0.20 - dispKw) * 16.0);
  return {
    corrUKw: clamp((medU - last.u) / WHITE_KEY_W_U, -STAB_MAX_CORR_KW, STAB_MAX_CORR_KW) * pStill,
    corrVKw: clamp((medV - last.v) / WHITE_KEY_W_V, -STAB_MAX_CORR_KW, STAB_MAX_CORR_KW) * pStill,
    stationaryProb: pStill,
    contactProb: medSh,
    latencyMs: 0,
    usedModel: false,
  };
}

export class FingerStabilizerBrowser {
  readonly version: string;
  readonly maxCorrKw: number;

  private readonly model: CompiledModel;
  private readonly winBuf = new Float32Array(STAB_WINDOW_LEN * STAB_NUM_FEATURES);
  private lastPredictWarnMs = 0;
  private disposed = false;

  private constructor(model: CompiledModel, meta: Partial<FingerStabilizerMeta>) {
    this.model = model;
    this.version = typeof meta.model_version === 'string' && meta.model_version.length > 0
      ? meta.model_version
      : 'FingerStabilizerNet-v1.0';
    this.maxCorrKw = parseFinite(meta.max_corr_kw, STAB_MAX_CORR_KW, 0.2, 3.0);
  }

  static async loadOptional(
    modelUrl: string = DEFAULT_STAB_MODEL_URL,
    metaUrl: string = DEFAULT_STAB_META_URL,
  ): Promise<FingerStabilizerBrowser | null> {
    try {
      await ensureLiteRtLoaded();
      const [model, meta] = await Promise.all([
        loadAndCompile(modelUrl, { accelerator: 'wasm' }),
        fetchJsonOptional<FingerStabilizerMeta>(metaUrl),
      ]);
      const inDetails = model.getInputDetails();
      const outDetails = model.getOutputDetails();
      const inShape = inDetails[0]?.shape;
      const outShape = outDetails[0]?.shape;
      if (
        !inShape ||
        inShape.length !== 3 ||
        inShape[1] !== STAB_WINDOW_LEN ||
        inShape[2] !== STAB_NUM_FEATURES ||
        !outShape ||
        outShape.length !== 2 ||
        outShape[1] !== 4
      ) {
        model.delete();
        return null;
      }
      return new FingerStabilizerBrowser(model, meta);
    } catch {
      return null;
    }
  }

  private buildFeatureWindow(history: readonly StabilizerObservation[]): Float32Array {
    this.winBuf.fill(0);
    const n = history.length;
    if (n <= 0) return this.winBuf;

    const start = n > STAB_WINDOW_LEN ? n - STAB_WINDOW_LEN : 0;
    const m = n - start;
    const pad = STAB_WINDOW_LEN - m;
    const last = history[n - 1];
    const lastU = Number.isFinite(last.u) ? last.u : 0;
    const lastV = Number.isFinite(last.v) ? last.v : 0;

    for (let k = 0; k < STAB_WINDOW_LEN; k++) {
      const isPad = k < pad;
      const cur = isPad ? history[start] : history[start + (k - pad)];
      const prev = k === 0 || (k - 1) < pad ? history[start] : history[start + (k - 1 - pad)];

      const curU = Number.isFinite(cur.u) ? cur.u : 0;
      const curV = Number.isFinite(cur.v) ? cur.v : 0;
      const prevU = Number.isFinite(prev.u) ? prev.u : curU;
      const prevV = Number.isFinite(prev.v) ? prev.v : curV;
      const dipU = Number.isFinite(cur.dipU) ? cur.dipU : curU;
      const dipV = Number.isFinite(cur.dipV) ? cur.dipV : curV;
      const rawDt = Number.isFinite(cur.dtSec) && cur.dtSec > 0 ? cur.dtSec : 0.033;
      const dt = clamp(rawDt, 0.008, 0.25);

      const relU = clamp((curU - lastU) / WHITE_KEY_W_U, -4.0, 4.0);
      const relV = clamp((curV - lastV) / WHITE_KEY_W_V, -4.0, 4.0);
      const velU = k === 0 || isPad ? 0.0 : clamp(((curU - prevU) / WHITE_KEY_W_U) / dt, -25.0, 25.0) / 10.0;
      const velV = k === 0 || isPad ? 0.0 : clamp(((curV - prevV) / WHITE_KEY_W_V) / dt, -25.0, 25.0) / 10.0;
      const speed = clamp(Math.hypot(velU, 0.7 * velV), 0.0, 3.5);
      const detScore = clamp(Number.isFinite(cur.score) ? cur.score : 0, 0.0, 1.0);
      const shadowProb = clamp(Number.isFinite(cur.shadowProb) ? cur.shadowProb : 0, 0.0, 1.0);
      const dipDu = clamp((curU - dipU) / WHITE_KEY_W_U, -2.5, 2.5);
      const dipDv = clamp((curV - dipV) / WHITE_KEY_W_V, -2.5, 2.5);
      const dtNorm = isPad ? 0.0 : clamp(dt / 0.05, 0.1, 4.0);

      const base = k * STAB_NUM_FEATURES;
      this.winBuf[base + 0] = Number.isFinite(relU) ? relU : 0;
      this.winBuf[base + 1] = Number.isFinite(relV) ? relV : 0;
      this.winBuf[base + 2] = Number.isFinite(velU) ? velU : 0;
      this.winBuf[base + 3] = Number.isFinite(velV) ? velV : 0;
      this.winBuf[base + 4] = Number.isFinite(speed) ? speed : 0;
      this.winBuf[base + 5] = Number.isFinite(detScore) ? detScore : 0;
      this.winBuf[base + 6] = Number.isFinite(shadowProb) ? shadowProb : 0;
      this.winBuf[base + 7] = Number.isFinite(dipDu) ? dipDu : 0;
      this.winBuf[base + 8] = Number.isFinite(dipDv) ? dipDv : 0;
      this.winBuf[base + 9] = Number.isFinite(dtNorm) ? dtNorm : 0;
    }

    return this.winBuf;
  }

  async predict(history: readonly StabilizerObservation[]): Promise<StabilizerPrediction> {
    if (this.disposed || history.length === 0) {
      return deterministicStabilizerPredict(history);
    }

    const t0 = performance.now();
    const feats = this.buildFeatureWindow(history);

    let tIn: Tensor | null = null;
    let outs: Tensor[] = [];
    try {
      tIn = new Tensor(feats, [1, STAB_WINDOW_LEN, STAB_NUM_FEATURES]);
      outs = await this.model.run([tIn]);
      if (this.disposed || outs.length === 0 || !outs[0]) {
        return deterministicStabilizerPredict(history);
      }
      const rawOut = await outs[0].data();
      if (rawOut.length < 4) {
        return deterministicStabilizerPredict(history);
      }
      const r0 = Number(rawOut[0]);
      const r1 = Number(rawOut[1]);
      const r2 = Number(rawOut[2]);
      const r3 = Number(rawOut[3]);
      if (!Number.isFinite(r0) || !Number.isFinite(r1) || !Number.isFinite(r2) || !Number.isFinite(r3)) {
        return deterministicStabilizerPredict(history);
      }
      return {
        corrUKw: clamp(r0 * this.maxCorrKw, -this.maxCorrKw, this.maxCorrKw),
        corrVKw: clamp(r1 * this.maxCorrKw, -this.maxCorrKw, this.maxCorrKw),
        stationaryProb: sigmoid(r2),
        contactProb: sigmoid(r3),
        latencyMs: performance.now() - t0,
        usedModel: true,
      };
    } catch (err) {
      const now = typeof performance !== 'undefined' ? performance.now() : Date.now();
      if (now - this.lastPredictWarnMs >= 5000) {
        this.lastPredictWarnMs = now;
        console.warn('[FingerStabilizerBrowser] predict failed, using deterministic fallback:', err);
      }
      return deterministicStabilizerPredict(history);
    } finally {
      safeDeleteTensor(tIn);
      for (let i = 0; i < outs.length; i++) safeDeleteTensor(outs[i]);
    }
  }

  dispose(): void {
    if (!this.disposed) {
      this.disposed = true;
      if (!this.model.deleted) {
        this.model.delete();
      }
    }
  }
}

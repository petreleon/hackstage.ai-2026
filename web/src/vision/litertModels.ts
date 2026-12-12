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
  fingerScalePx: number;
}

export interface ShadowPrediction {
  prob: number;
  rawLogit: number;
  shadowIntensity: number;
  penumbraSharpness: number;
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
  const xc = x < -30 ? -30 : x > 30 ? 30 : x;
  return 1.0 / (1.0 + Math.exp(-xc));
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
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

    this.uMin = meta.u_min ?? -0.15;
    const uMax = meta.u_max ?? 1.15;
    this.uSpan = uMax - this.uMin;

    this.vMin = meta.v_min ?? -0.22;
    const vMax = meta.v_max ?? 1.22;
    this.vSpan = vMax - this.vMin;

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
      const rawOut = await outs[0].data();
      gridData = rawOut instanceof Float32Array ? rawOut : new Float32Array(rawOut as ArrayLike<number>);
    } finally {
      safeDeleteTensor(tIn);
      for (let i = 0; i < outs.length; i++) safeDeleteTensor(outs[i]);
    }

    return this.decodeGrid(gridData, H_normToCam);
  }

  private decodeGrid(grid: Float32Array, H_normToCam: Float64Array): BrowserFingerDetection[] {
    const H = this.gridH;
    const W = this.gridW;
    const C = this.outChannels;
    const totalCells = H * W;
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
      this.ageUnmatchedTracks(new Set());
      return [];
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
            const lv = 2.0 * grid[(ny * W + nx) * C];
            if (lv > maxLogit) maxLogit = lv;
          }
        }

        let wSum = 0;
        const weights: number[] = [];
        const coords: Array<[number, number]> = [];
        for (let ny = y0; ny <= y1; ny++) {
          for (let nx = x0; nx <= x1; nx++) {
            const w = Math.exp(2.0 * grid[(ny * W + nx) * C] - maxLogit);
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
          const dx = clamp(grid[base + 1], -1.1, 2.1);
          const dy = clamp(grid[base + 2], -1.1, 2.1);
          tipRx += wij * (nx + dx) * strideX;
          tipRy += wij * (ny + dy) * strideY;
          dipDu += wij * grid[base + 3];
          dipDv += wij * grid[base + 4];
        }
      } else {
        const base = idx * C;
        const dx = clamp(grid[base + 1], -0.5, 1.5);
        const dy = clamp(grid[base + 2], -0.5, 1.5);
        tipRx = (gx + dx) * strideX;
        tipRy = (gy + dy) * strideY;
        dipDu = grid[base + 3];
        dipDv = grid[base + 4];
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
        tipPx,
        dipPx,
        fingerScalePx,
      });

      if (accepted.length >= maxTips) break;
    }

    // 3. Persistent slotId association (greedy min-distance matching in sheet UV space)
    const maxMatchDist = 2.4 * WHITE_KEY_W_U;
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
      tr.u = accepted[di].tipUv.u;
      tr.v = accepted[di].tipUv.v;
      tr.missed = 0;
      detSlotIds[di] = tr.slotId;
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
      let slotId = detSlotIds[di];
      if (slotId < 0) {
        slotId = allocSlotId();
        this.tracks.push({
          slotId,
          u: accepted[di].tipUv.u,
          v: accepted[di].tipUv.v,
          missed: 0,
        });
      }
      results.push({
        slotId,
        score: accepted[di].score,
        tipPx: accepted[di].tipPx,
        dipPx: accepted[di].dipPx,
        tipUv: accepted[di].tipUv,
        fingerScalePx: accepted[di].fingerScalePx,
      });
    }

    return results;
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
}

export class BentContactShadowBrowser {
  readonly version: string;
  readonly threshold: number;
  readonly temperature: number;
  readonly logitBias: number;

  private readonly model: CompiledModel;
  private readonly cropInputPos: number;
  private readonly physInputPos: number;
  private readonly logitOutputPos: number;
  private readonly maskOutputPos: number;
  private disposed = false;

  private constructor(model: CompiledModel, meta: Partial<BentContactShadowMeta>) {
    this.model = model;
    this.version = meta.version ?? 'BentContactShadowNet-v2.2-colab-a100';
    const temp = meta.temperature ?? 0.85;
    this.temperature = temp >= 0.1 && temp <= 10.0 ? temp : 0.85;
    this.logitBias = meta.logit_bias ?? 0.2;
    this.threshold = meta.threshold ?? 0.5;

    const inDetails: readonly TensorDetails[] = model.getInputDetails();
    let cropPos = -1;
    let physPos = -1;
    for (let i = 0; i < inDetails.length; i++) {
      const shp = inDetails[i].shape;
      if (shp.length === 4) {
        cropPos = i;
      } else if (shp.length === 2) {
        physPos = i;
      }
    }
    if (cropPos < 0 || physPos < 0) {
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
    if (this.disposed) {
      return {
        prob: 0,
        rawLogit: -10,
        shadowIntensity: 0,
        penumbraSharpness: 0,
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
    );

    let tCrop: Tensor | null = null;
    let tPhys: Tensor | null = null;
    let outs: Tensor[] = [];
    let rawLogit = 0;
    let maskPeak = 0;

    try {
      tCrop = new Tensor(crop, [1, 64, 64, 8]);
      tPhys = new Tensor(phys, [1, 6]);

      const inputs: Tensor[] = new Array(2);
      inputs[this.cropInputPos] = tCrop;
      inputs[this.physInputPos] = tPhys;

      outs = await this.model.run(inputs);

      const logitRaw = await outs[this.logitOutputPos].data();
      rawLogit = Number(logitRaw[0]);

      if (this.maskOutputPos >= 0 && outs[this.maskOutputPos]) {
        const maskRaw = await outs[this.maskOutputPos].data();
        let peak = 0;
        for (let i = 0; i < maskRaw.length; i++) {
          const v = Number(maskRaw[i]);
          if (v > peak) peak = v;
        }
        maskPeak = clamp(peak, 0, 1);
      }
    } finally {
      safeDeleteTensor(tCrop);
      safeDeleteTensor(tPhys);
      for (let i = 0; i < outs.length; i++) safeDeleteTensor(outs[i]);
    }

    const prob = sigmoid((rawLogit + this.logitBias) / this.temperature);
    const coreOpacity = clamp(phys[0], 0, 1);
    const penumbraSharpness = clamp(phys[1], 0, 1);
    const shadowIntensity = clamp(0.55 * maskPeak + 0.45 * coreOpacity, 0, 1);
    const latencyMs = performance.now() - t0;

    return {
      prob,
      rawLogit,
      shadowIntensity,
      penumbraSharpness,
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

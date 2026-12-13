/**
 * Pure TypeScript in-browser A4 Paper Piano localizer (ClientPageTracker) and
 * individual 25-key deformable bent-sheet tracker (ClientIndividualKeyTracker).
 *
 * Zero external dependencies — runs directly on HTML5 Canvas RGBA buffers at 30+ FPS
 * in Chrome & iOS Safari with orientation-invariant 4/3/2-dot tracking, 1D 3-2-3-2
 * black-key comb verification, per-key subpixel quad fitting, curved rail tracking,
 * and strict non-paper false-lock rejection.
 */

import type { TrackedKeyPolygon } from '../types/piano';
import {
  applyHomography,
  buildRectificationMatrix,
  computeHomography,
  computeHomographyFromPoints,
  computeHomographyRansac,
  hasConsistentCheirality,
  invert3x3,
  mul3x3,
  warpPerspectiveGray,
  type Mat3,
  type Pt2,
} from './homography';

// ---------------------------------------------------------------------------
// Exported Contracts
// ---------------------------------------------------------------------------
export type RawPageStatus = '4/4' | '3/4' | '2/4' | 'HOLD' | 'SEARCHING';

export interface ClientPageResult {
  status: RawPageStatus;
  hasHomography: boolean;
  visibleCount: number;
  cornersPx: [Pt2, Pt2, Pt2, Pt2] | null;
  H_normToCam: Mat3 | null;
  H_camToNorm: Mat3 | null;
}

export interface ClientKeysResult {
  keysLocked: number;
  totalKeys: number;
  bendRmsPx: number;
  bendMaxPx: number;
  isBent: boolean;
  sourceMode: 'homography_refined' | 'contour_fallback' | 'held' | 'none';
  processingMs: number;
  keys: TrackedKeyPolygon[];
  keysByMidi: Map<number, TrackedKeyPolygon>;
  H_normToCam?: Mat3 | null;
}

export interface ClientKeyHit {
  midi: number;
  noteName: string;
  isBlack: boolean;
  uLocal: number;
  vLocal: number;
  confidence: number;
}

// ---------------------------------------------------------------------------
// Exact Compact A4 F3–F5 Sheet Geometry (matches pianoLayout.ts & HACKA_2)
// ---------------------------------------------------------------------------
export const PAGE_W_MM = 297.0;
export const PAGE_H_MM = 210.0;
export const DOT_MARGIN_MM = 16.0;
export const CANVAS_W_MM = PAGE_W_MM - 2.0 * DOT_MARGIN_MM; // 265.0
export const CANVAS_H_MM = PAGE_H_MM - 2.0 * DOT_MARGIN_MM; // 178.0

export const NUM_WHITE_KEYS = 15;
export const PIANO_U0 = 6.5 / CANVAS_W_MM;
export const PIANO_U1 = 258.5 / CANVAS_W_MM;
export const PIANO_V0 = 30.0 / CANVAS_H_MM;
export const PIANO_V1 = 148.0 / CANVAS_H_MM;

export const BLACK_TO_WHITE_W_RATIO = 12.0 / 16.8;
export const BLACK_TO_WHITE_H_RATIO = 73.0 / 118.0;

const WHITE_W_U = (PIANO_U1 - PIANO_U0) / NUM_WHITE_KEYS;
const BLACK_W_U = WHITE_W_U * BLACK_TO_WHITE_W_RATIO;
const BLACK_V1 = PIANO_V0 + (PIANO_V1 - PIANO_V0) * BLACK_TO_WHITE_H_RATIO;

interface WhiteSpec {
  midi: number;
  noteName: string;
  whiteIndex: number;
}

interface BlackSpec {
  midi: number;
  noteName: string;
  stationJ: number;
  whiteIndex: number;
}

const WHITE_SPECS: ReadonlyArray<WhiteSpec> = [
  { midi: 53, noteName: 'F3', whiteIndex: 0 },
  { midi: 55, noteName: 'G3', whiteIndex: 1 },
  { midi: 57, noteName: 'A3', whiteIndex: 2 },
  { midi: 59, noteName: 'B3', whiteIndex: 3 },
  { midi: 60, noteName: 'C4', whiteIndex: 4 },
  { midi: 62, noteName: 'D4', whiteIndex: 5 },
  { midi: 64, noteName: 'E4', whiteIndex: 6 },
  { midi: 65, noteName: 'F4', whiteIndex: 7 },
  { midi: 67, noteName: 'G4', whiteIndex: 8 },
  { midi: 69, noteName: 'A4', whiteIndex: 9 },
  { midi: 71, noteName: 'B4', whiteIndex: 10 },
  { midi: 72, noteName: 'C5', whiteIndex: 11 },
  { midi: 74, noteName: 'D5', whiteIndex: 12 },
  { midi: 76, noteName: 'E5', whiteIndex: 13 },
  { midi: 77, noteName: 'F5', whiteIndex: 14 },
];

const BLACK_SPECS: ReadonlyArray<BlackSpec> = [
  { midi: 54, noteName: 'F#3', stationJ: 1, whiteIndex: 0 },
  { midi: 56, noteName: 'G#3', stationJ: 2, whiteIndex: 1 },
  { midi: 58, noteName: 'A#3', stationJ: 3, whiteIndex: 2 },
  { midi: 61, noteName: 'C#4', stationJ: 5, whiteIndex: 4 },
  { midi: 63, noteName: 'D#4', stationJ: 6, whiteIndex: 5 },
  { midi: 66, noteName: 'F#4', stationJ: 8, whiteIndex: 7 },
  { midi: 68, noteName: 'G#4', stationJ: 9, whiteIndex: 8 },
  { midi: 70, noteName: 'A#4', stationJ: 10, whiteIndex: 9 },
  { midi: 73, noteName: 'C#5', stationJ: 12, whiteIndex: 11 },
  { midi: 75, noteName: 'D#5', stationJ: 13, whiteIndex: 12 },
];

const BLACK_BY_STATION = new Map<number, number>(
  BLACK_SPECS.map((s, idx) => [s.stationJ, idx]),
);

const META_BY_MIDI = new Map<number, { noteName: string; isBlack: boolean; whiteIndex: number }>();
for (const w of WHITE_SPECS) {
  META_BY_MIDI.set(w.midi, { noteName: w.noteName, isBlack: false, whiteIndex: w.whiteIndex });
}
for (const b of BLACK_SPECS) {
  META_BY_MIDI.set(b.midi, { noteName: b.noteName, isBlack: true, whiteIndex: b.whiteIndex });
}

type Quad4 = [Pt2, Pt2, Pt2, Pt2];

const CANONICAL_NORM_4: ReadonlyArray<Pt2> = [
  { x: 0, y: 0 },
  { x: 1, y: 0 },
  { x: 1, y: 1 },
  { x: 0, y: 1 },
];

const CANONICAL_KEY_QUADS_NORM = new Map<number, Quad4>();
for (const w of WHITE_SPECS) {
  const u0 = PIANO_U0 + w.whiteIndex * WHITE_W_U;
  const u1 = u0 + WHITE_W_U;
  CANONICAL_KEY_QUADS_NORM.set(w.midi, [
    { x: u0, y: PIANO_V0 },
    { x: u1, y: PIANO_V0 },
    { x: u1, y: PIANO_V1 },
    { x: u0, y: PIANO_V1 },
  ]);
}
for (const b of BLACK_SPECS) {
  const uc = PIANO_U0 + b.stationJ * WHITE_W_U;
  const halfB = 0.5 * BLACK_W_U;
  CANONICAL_KEY_QUADS_NORM.set(b.midi, [
    { x: uc - halfB, y: PIANO_V0 },
    { x: uc + halfB, y: PIANO_V0 },
    { x: uc + halfB, y: BLACK_V1 },
    { x: uc - halfB, y: BLACK_V1 },
  ]);
}

// ---------------------------------------------------------------------------
// Precomputed 132x89 1D 3-2-3-2 Black-Key Comb Templates (for Page & Fallback Validation)
// ---------------------------------------------------------------------------
const COMB_W = 132;
const COMB_H = 89;
const COMB_COL_START = 5;
const COMB_COL_END = 127; // exclusive
const COMB_LEN = COMB_COL_END - COMB_COL_START;
const COMB_SHIFTS = [-4, -3, -2, -1, 0, 1, 2, 3, 4];

const COMB_TEMPLATES: Float64Array[] = (() => {
  const out: Float64Array[] = [];
  const halfBW = 0.5 * BLACK_W_U * COMB_W;
  for (const dx of COMB_SHIFTS) {
    const t = new Float64Array(COMB_LEN);
    for (const b of BLACK_SPECS) {
      const cx = (PIANO_U0 + b.stationJ * WHITE_W_U) * COMB_W + dx;
      const a = Math.max(0, Math.round(cx - halfBW) - COMB_COL_START);
      const e = Math.min(COMB_LEN, Math.round(cx + halfBW) - COMB_COL_START);
      for (let i = a; i < e; i++) t[i] = 1.0;
    }
    let mean = 0;
    for (let i = 0; i < COMB_LEN; i++) mean += t[i];
    mean /= COMB_LEN;
    let normSq = 0;
    for (let i = 0; i < COMB_LEN; i++) {
      t[i] -= mean;
      normSq += t[i] * t[i];
    }
    const inv = normSq > 1e-9 ? 1.0 / Math.sqrt(normSq) : 0;
    for (let i = 0; i < COMB_LEN; i++) t[i] *= inv;
    out.push(t);
  }
  return out;
})();

const S_COMB_RECT_TO_NORM = invert3x3(buildRectificationMatrix(0, 1, 0, 1, COMB_W, COMB_H))!;

// ---------------------------------------------------------------------------
// Shared Low-Level Geometry & Image Utilities
// ---------------------------------------------------------------------------
function dist2(a: Pt2, b: Pt2): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  return dx * dx + dy * dy;
}

function hypotPt(a: Pt2, b: Pt2): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function quadArea(q: ReadonlyArray<Pt2>): number {
  let s = 0;
  for (let i = 0; i < 4; i++) {
    const j = (i + 1) & 3;
    s += q[i].x * q[j].y - q[j].x * q[i].y;
  }
  return 0.5 * Math.abs(s);
}

function isStrictlyConvexQuad(q: ReadonlyArray<Pt2>, minArea = 16): boolean {
  if (q.length < 4) return false;
  for (let i = 0; i < 4; i++) {
    if (!Number.isFinite(q[i].x) || !Number.isFinite(q[i].y)) return false;
  }
  let pos = 0;
  let neg = 0;
  for (let i = 0; i < 4; i++) {
    const p0 = q[i];
    const p1 = q[(i + 1) & 3];
    const p2 = q[(i + 2) & 3];
    const cross = (p1.x - p0.x) * (p2.y - p1.y) - (p1.y - p0.y) * (p2.x - p1.x);
    if (!Number.isFinite(cross)) return false;
    if (cross > 1e-3) pos++;
    else if (cross < -1e-3) neg++;
    else return false;
  }
  if (pos > 0 && neg > 0) return false;
  return quadArea(q) >= minArea;
}

function pointInConvexQuad(q: ReadonlyArray<Pt2>, px: number, py: number): boolean {
  if (q.length < 4 || !Number.isFinite(px) || !Number.isFinite(py)) return false;
  let pos = 0;
  let neg = 0;
  for (let i = 0; i < 4; i++) {
    const a = q[i];
    const b = q[(i + 1) & 3];
    const cross = (b.x - a.x) * (py - a.y) - (b.y - a.y) * (px - a.x);
    if (!Number.isFinite(cross)) return false;
    if (cross > 1e-6) pos++;
    else if (cross < -1e-6) neg++;
    if (pos > 0 && neg > 0) return false;
  }
  return pos > 0 || neg > 0;
}

function pointToSegmentDist(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  const dx = bx - ax;
  const dy = by - ay;
  const l2 = dx * dx + dy * dy;
  if (l2 < 1e-9) return Math.hypot(px - ax, py - ay);
  let t = ((px - ax) * dx + (py - ay) * dy) / l2;
  if (t < 0) t = 0;
  else if (t > 1) t = 1;
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}

function pointToQuadDist(q: ReadonlyArray<Pt2>, px: number, py: number): number {
  if (pointInConvexQuad(q, px, py)) return 0;
  let best = Infinity;
  for (let i = 0; i < 4; i++) {
    const a = q[i];
    const b = q[(i + 1) & 3];
    const d = pointToSegmentDist(px, py, a.x, a.y, b.x, b.y);
    if (d < best) best = d;
  }
  return best;
}

function quadBilinearUv(q: ReadonlyArray<Pt2>, px: number, py: number): { u: number; v: number } {
  if (!Number.isFinite(px) || !Number.isFinite(py)) return { u: 0.5, v: 0.5 };
  const tl = q[0], tr = q[1], br = q[2], bl = q[3];
  let u = 0.5;
  let v = 0.5;
  for (let it = 0; it < 4; it++) {
    const fx =
      (1 - u) * (1 - v) * tl.x + u * (1 - v) * tr.x + u * v * br.x + (1 - u) * v * bl.x - px;
    const fy =
      (1 - u) * (1 - v) * tl.y + u * (1 - v) * tr.y + u * v * br.y + (1 - u) * v * bl.y - py;
    const dux = (1 - v) * (tr.x - tl.x) + v * (br.x - bl.x);
    const duy = (1 - v) * (tr.y - tl.y) + v * (br.y - bl.y);
    const dvx = (1 - u) * (bl.x - tl.x) + u * (br.x - tr.x);
    const dvy = (1 - u) * (bl.y - tl.y) + u * (br.y - tr.y);
    const det = dux * dvy - duy * dvx;
    if (!Number.isFinite(det) || Math.abs(det) < 1e-8) break;
    const su = (fx * dvy - fy * dvx) / det;
    const sv = (dux * fy - duy * fx) / det;
    if (!Number.isFinite(su) || !Number.isFinite(sv)) break;
    u -= su;
    v -= sv;
    if (Math.abs(su) < 1e-4 && Math.abs(sv) < 1e-4) break;
  }
  if (!Number.isFinite(u) || !Number.isFinite(v)) return { u: 0.5, v: 0.5 };
  return { u, v };
}

function quadRmsError(q1: Quad4, q2: Quad4): number {
  let sum = 0;
  for (let i = 0; i < 4; i++) {
    const dx = q1[i].x - q2[i].x;
    const dy = q1[i].y - q2[i].y;
    sum += dx * dx + dy * dy;
  }
  return Math.sqrt(sum * 0.25);
}

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

function medianOf(arr: number[]): number {
  if (arr.length === 0) return 0;
  const copy = arr.slice().sort((a, b) => a - b);
  return copy[copy.length >> 1];
}

function percentileOf(arr: number[], q: number): number {
  if (arr.length === 0) return 0;
  const copy = arr.slice().sort((a, b) => a - b);
  const idx = Math.min(copy.length - 1, Math.max(0, Math.round(q * (copy.length - 1))));
  return copy[idx];
}

function insertionSortF32(buf: Float32Array, len: number): void {
  for (let i = 1; i < len; i++) {
    const v = buf[i];
    let j = i - 1;
    while (j >= 0 && buf[j] > v) {
      buf[j + 1] = buf[j];
      j--;
    }
    buf[j + 1] = v;
  }
}

function insertionSortF64(buf: Float64Array, len: number): void {
  for (let i = 1; i < len; i++) {
    const v = buf[i];
    let j = i - 1;
    while (j >= 0 && buf[j] > v) {
      buf[j + 1] = buf[j];
      j--;
    }
    buf[j + 1] = v;
  }
}

const _combColBuf = new Float64Array(COMB_LEN);
const _combDarkBuf = new Float64Array(COMB_LEN);
const _combSortColBuf = new Float64Array(COMB_LEN);
const _combApronScratch = new Float64Array(512);

function percentileFromTyped(buf: Float64Array, len: number, q: number, scratch: Float64Array): number {
  if (len <= 0) return 0;
  const n = Math.min(len, scratch.length);
  for (let i = 0; i < n; i++) scratch[i] = buf[i];
  const view = scratch.subarray(0, n);
  view.sort();
  const idx = Math.min(n - 1, Math.max(0, Math.round(q * (n - 1))));
  return view[idx];
}

/**
 * Evaluate 1D 3-2-3-2 black-key comb correlation on a 132x89 warped grayscale sheet
 * in BOTH 0-degree and 180-degree orientations.
 */
function scoreComb132x89(
  warpGray: Uint8Array,
): { score: number; score0: number; flipped: boolean; contrast: number } {
  const col = _combColBuf;
  const dark = _combDarkBuf;
  const evalOrientation = (flip: boolean): { score: number; contrast: number } => {
    const y0 = flip ? COMB_H - 46 : 21;
    const y1 = flip ? COMB_H - 21 : 46;
    const rows = y1 - y0;

    // 1. Average vertical band across black keys
    let minCol = 255;
    for (let ci = 0; ci < COMB_LEN; ci++) {
      const x = flip ? COMB_W - 1 - (COMB_COL_START + ci) : COMB_COL_START + ci;
      let sum = 0;
      for (let y = y0; y < y1; y++) {
        sum += warpGray[y * COMB_W + x];
      }
      const m = sum / rows;
      col[ci] = m;
      if (m < minCol) minCol = m;
    }

    // 2. White-key apron brightness check (prevents dark clutter/blinds from matching!)
    const ay0 = flip ? COMB_H - 72 : 59;
    const ay1 = flip ? COMB_H - 59 : 72;
    let apLen = 0;
    for (let y = ay0; y < ay1; y += 2) {
      const rowOff = y * COMB_W;
      for (let x = 10; x < COMB_W - 10; x += 3) {
        if (apLen < _combApronScratch.length) {
          _combApronScratch[apLen++] = warpGray[rowOff + x];
        }
      }
    }
    const apView = _combApronScratch.subarray(0, apLen);
    apView.sort();
    const apronP75 = apLen > 0 ? apView[Math.min(apLen - 1, Math.max(0, Math.round(0.75 * (apLen - 1))))] : 0;
    const contrast = apronP75 - minCol;
    if (apronP75 < 72 || contrast < 26) {
      return { score: 0, contrast };
    }

    // 3. Local column envelope (window radius 14 cols) -> darkness signal
    let pRef = percentileFromTyped(col, COMB_LEN, 0.85, _combSortColBuf);
    if (apronP75 > pRef) pRef = 0.5 * (pRef + apronP75);
    let meanD = 0;
    for (let ci = 0; ci < COMB_LEN; ci++) {
      let localMax = pRef;
      const a = ci - 14 < 0 ? 0 : ci - 14;
      const b = ci + 14 >= COMB_LEN ? COMB_LEN - 1 : ci + 14;
      for (let j = a; j <= b; j++) {
        if (col[j] > localMax) localMax = col[j];
      }
      const d = localMax > col[ci] ? localMax - col[ci] : 0;
      dark[ci] = d;
      meanD += d;
    }
    meanD /= COMB_LEN;

    let normSq = 0;
    for (let ci = 0; ci < COMB_LEN; ci++) {
      const z = dark[ci] - meanD;
      dark[ci] = z;
      normSq += z * z;
    }
    if (normSq < 1e-3) return { score: 0, contrast };
    const invNorm = 1.0 / Math.sqrt(normSq);

    let bestCorr = -1;
    for (let t = 0; t < COMB_TEMPLATES.length; t++) {
      const tmpl = COMB_TEMPLATES[t];
      let dot = 0;
      for (let ci = 0; ci < COMB_LEN; ci++) {
        dot += dark[ci] * tmpl[ci];
      }
      const c = dot * invNorm;
      if (c > bestCorr) bestCorr = c;
    }
    return { score: bestCorr, contrast };
  };

  const s0 = evalOrientation(false);
  const s180 = evalOrientation(true);
  if (s180.score > s0.score + 0.03) {
    return { score: s180.score, score0: s0.score, flipped: true, contrast: s180.contrast };
  }
  return { score: s0.score, score0: s0.score, flipped: false, contrast: s0.contrast };
}

/** Downscale RGBA buffer to grayscale of dimensions (outW, outH). */
function downscaleRgbaToGray(
  rgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  outW: number,
  outH: number,
  outGray: Uint8Array,
): void {
  const sx = srcW / outW;
  const sy = srcH / outH;
  for (let y = 0; y < outH; y++) {
    const srcY = Math.min(srcH - 1, Math.floor((y + 0.5) * sy));
    const rowOff = srcY * srcW;
    const dstOff = y * outW;
    for (let x = 0; x < outW; x++) {
      const srcX = Math.min(srcW - 1, Math.floor((x + 0.5) * sx));
      const idx = (rowOff + srcX) << 2;
      outGray[dstOff + x] = (77 * rgba[idx] + 150 * rgba[idx + 1] + 29 * rgba[idx + 2] + 128) >> 8;
    }
  }
}

/** Warp a single-channel Uint8 grayscale image via bilinear homography H_dstToSrc into outGray. */
function warpGrayFromGray(
  srcGray: Uint8Array,
  srcW: number,
  srcH: number,
  H_dstToSrc: Mat3,
  outW: number,
  outH: number,
  outGray: Uint8Array,
): void {
  const h0 = H_dstToSrc[0], h1 = H_dstToSrc[1], h2 = H_dstToSrc[2];
  const h3 = H_dstToSrc[3], h4 = H_dstToSrc[4], h5 = H_dstToSrc[5];
  const h6 = H_dstToSrc[6], h7 = H_dstToSrc[7], h8 = H_dstToSrc[8];
  const maxX = srcW - 1;
  const maxY = srcH - 1;

  let oi = 0;
  for (let y = 0; y < outH; y++) {
    let px = h1 * y + h2;
    let py = h4 * y + h5;
    let pw = h7 * y + h8;
    for (let x = 0; x < outW; x++) {
      if (!Number.isFinite(pw) || Math.abs(pw) < 1e-9) {
        outGray[oi++] = 240;
      } else {
        const invW = 1.0 / pw;
        const sx = px * invW;
        const sy = py * invW;
        if (!(sx >= 0 && sx <= maxX && sy >= 0 && sy <= maxY)) {
          outGray[oi++] = 240;
        } else {
          const x0 = sx | 0;
          const y0 = sy | 0;
          const x1 = x0 < maxX ? x0 + 1 : maxX;
          const y1 = y0 < maxY ? y0 + 1 : maxY;
          const fx = sx - x0;
          const fy = sy - y0;
          const omx = 1 - fx;
          const omy = 1 - fy;
          const r0 = y0 * srcW;
          const r1 = y1 * srcW;
          const val =
            srcGray[r0 + x0] * omx * omy +
            srcGray[r0 + x1] * fx * omy +
            srcGray[r1 + x0] * omx * fy +
            srcGray[r1 + x1] * fx * fy;
          outGray[oi++] = (val + 0.5) | 0;
        }
      }
      px += h0;
      py += h3;
      pw += h6;
    }
  }
}

// ---------------------------------------------------------------------------
// ClientPageTracker (4-dot / 3-dot / 2-dot + 132x89 3-2-3-2 Comb Validator)
// ---------------------------------------------------------------------------
interface DotBlob {
  x: number;
  y: number;
  area: number;
  bw: number;
  bh: number;
  contrast: number;
  score: number;
}

export class ClientPageTracker {
  private prevCornersFull: Quad4 | null = null;
  private prevHNormToCam: Mat3 | null = null;
  private prevHCamToNorm: Mat3 | null = null;
  private holdCount = 0;
  private acqCooldown = 0;
  private lastW = 0;
  private lastH = 0;

  // Reusable downscaled buffers
  private dsW = 0;
  private dsH = 0;
  private dsGray = new Uint8Array(0);
  private sat = new Int32Array(0);
  private darkBin = new Uint8Array(0);
  private visited = new Uint8Array(0);
  private bfsQueue = new Int32Array(0);
  private combGray = new Uint8Array(COMB_W * COMB_H);
  private ringScratch = new Float64Array(8);

  public reset(): void {
    this.prevCornersFull = null;
    this.prevHNormToCam = null;
    this.prevHCamToNorm = null;
    this.holdCount = 0;
    this.acqCooldown = 0;
    this.lastW = 0;
    this.lastH = 0;
  }

  private ensureBuffers(dw: number, dh: number): void {
    if (this.dsW === dw && this.dsH === dh) return;
    this.dsW = dw;
    this.dsH = dh;
    const n = dw * dh;
    this.dsGray = new Uint8Array(n);
    this.sat = new Int32Array((dw + 1) * (dh + 1));
    this.darkBin = new Uint8Array(n);
    this.visited = new Uint8Array(n);
    this.bfsQueue = new Int32Array(n);
  }

  private extractDotCandidates(dw: number, dh: number): DotBlob[] {
    const gray = this.dsGray;
    const sat = this.sat;
    const sw = dw + 1;

    // 1. Build 2D summed-area table (O(dw * dh))
    sat.fill(0, 0, sw);
    for (let y = 0; y < dh; y++) {
      let rowSum = 0;
      const gRow = y * dw;
      const sRow = (y + 1) * sw;
      const sPrev = y * sw;
      sat[sRow] = 0;
      for (let x = 0; x < dw; x++) {
        rowSum += gray[gRow + x];
        sat[sRow + x + 1] = sat[sPrev + x + 1] + rowSum;
      }
    }

    // 2. Local adaptive dark thresholding via integral image (tight radius stays inside paper margin!)
    const rad = Math.max(5, Math.round(0.018 * dw));
    const bin = this.darkBin;
    for (let y = 0; y < dh; y++) {
      const y0 = y - rad < 0 ? 0 : y - rad;
      const y1 = y + rad >= dh ? dh - 1 : y + rad;
      const sTop = y0 * sw;
      const sBot = (y1 + 1) * sw;
      const gRow = y * dw;
      for (let x = 0; x < dw; x++) {
        const x0 = x - rad < 0 ? 0 : x - rad;
        const x1 = x + rad >= dw ? dw - 1 : x + rad;
        const boxSum = sat[sBot + x1 + 1] - sat[sBot + x0] - sat[sTop + x1 + 1] + sat[sTop + x0];
        const count = (x1 - x0 + 1) * (y1 - y0 + 1);
        const localMean = boxSum / count;
        const g = gray[gRow + x];
        const diff = localMean - g;
        bin[gRow + x] = g < 210 && diff > Math.max(13, 0.11 * localMean) ? 1 : 0;
      }
    }

    // 3. Connected components (4-connected BFS) + fiducial dot shape & bright halo filter
    const vis = this.visited;
    vis.fill(0);
    const q = this.bfsQueue;
    const frameArea = dw * dh;
    const minArea = Math.max(6, Math.round(0.00004 * frameArea));
    const maxArea = Math.max(80, Math.round(0.0085 * frameArea));
    const blobs: DotBlob[] = [];
    const ringOffsets: ReadonlyArray<[number, number]> = [
      [1, 0],
      [-1, 0],
      [0, 1],
      [0, -1],
      [0.707, 0.707],
      [-0.707, 0.707],
      [0.707, -0.707],
      [-0.707, -0.707],
    ];

    for (let y = 1; y < dh - 1; y++) {
      const rowOff = y * dw;
      for (let x = 1; x < dw - 1; x++) {
        const idx0 = rowOff + x;
        if (bin[idx0] === 0 || vis[idx0] !== 0) continue;

        let head = 0;
        let tail = 0;
        q[tail++] = idx0;
        vis[idx0] = 1;

        let sumX = 0;
        let sumY = 0;
        let sumG = 0;
        let minX = x;
        let maxX = x;
        let minY = y;
        let maxY = y;

        while (head < tail) {
          const cur = q[head++];
          const cy = (cur / dw) | 0;
          const cx = cur - cy * dw;
          sumX += cx;
          sumY += cy;
          sumG += gray[cur];
          if (cx < minX) minX = cx;
          if (cx > maxX) maxX = cx;
          if (cy < minY) minY = cy;
          if (cy > maxY) maxY = cy;

          if (cx > 0) {
            const ni = cur - 1;
            if (bin[ni] !== 0 && vis[ni] === 0) {
              vis[ni] = 1;
              q[tail++] = ni;
            }
          }
          if (cx + 1 < dw) {
            const ni = cur + 1;
            if (bin[ni] !== 0 && vis[ni] === 0) {
              vis[ni] = 1;
              q[tail++] = ni;
            }
          }
          if (cy > 0) {
            const ni = cur - dw;
            if (bin[ni] !== 0 && vis[ni] === 0) {
              vis[ni] = 1;
              q[tail++] = ni;
            }
          }
          if (cy + 1 < dh) {
            const ni = cur + dw;
            if (bin[ni] !== 0 && vis[ni] === 0) {
              vis[ni] = 1;
              q[tail++] = ni;
            }
          }
        }

        const area = tail;
        if (area < minArea || area > maxArea) continue;
        const bw = maxX - minX + 1;
        const bh = maxY - minY + 1;
        const maxDim = bw > bh ? bw : bh;
        const minDim = bw < bh ? bw : bh;
        if (minDim < 2 || maxDim / minDim > 3.2) continue;
        const fill = area / (bw * bh);
        if (fill < 0.40 || fill > 0.96) continue;

        const cx = sumX / area;
        const cy = sumY / area;
        const coreMean = sumG / area;

        // Elliptical bright white-paper halo check (hugs foreshortened oblique corner dots snugly!)
        const ringRx = 0.75 * bw + 1.8;
        const ringRy = 0.75 * bh + 1.8;
        const ringSamples = this.ringScratch;
        let ringLen = 0;
        for (let k = 0; k < ringOffsets.length; k++) {
          const rx = Math.round(cx + ringOffsets[k][0] * ringRx);
          const ry = Math.round(cy + ringOffsets[k][1] * ringRy);
          if (rx >= 0 && rx < dw && ry >= 0 && ry < dh) {
            ringSamples[ringLen++] = gray[ry * dw + rx];
          }
        }
        if (ringLen < 5) continue;
        insertionSortF64(ringSamples, ringLen);
        const ringBright = ringSamples[Math.min(ringLen - 1, Math.max(0, Math.round(0.70 * (ringLen - 1))))];
        const contrast = ringBright - coreMean;
        if (ringBright < 86 || contrast < 18) continue;

        const circScore = 1.0 - Math.abs(fill - 0.785) * 1.4 - Math.abs(maxDim / minDim - 1.0) * 0.25;
        // Strongly prioritize dark dots sitting on genuinely bright white paper over dark desk/laptop clutter!
        const paperBoost = (ringBright / 180.0) * (ringBright / 180.0);
        blobs.push({
          x: cx,
          y: cy,
          area,
          bw,
          bh,
          contrast,
          score: Math.max(0.1, circScore) * contrast * paperBoost,
        });
      }
    }

    blobs.sort((a, b) => b.score - a.score);
    return blobs.slice(0, 28);
  }

  private evaluateQuadComb(
    quadDs: Quad4,
    dw: number,
    dh: number,
  ): { score: number; score0: number; flipped: boolean; orientedQuad: Quad4; contrast: number } | null {
    // Reject mirrored / counter-clockwise quads (must stay clockwise in y-down image coords)
    if (
      (quadDs[1].x - quadDs[0].x) * (quadDs[2].y - quadDs[1].y) -
        (quadDs[1].y - quadDs[0].y) * (quadDs[2].x - quadDs[1].x) <=
      1e-3
    ) {
      return null;
    }
    const H_n2d = computeHomography(CANONICAL_NORM_4, quadDs);
    if (!H_n2d) return null;
    const H_combToDs = mul3x3(H_n2d, S_COMB_RECT_TO_NORM);
    warpGrayFromGray(this.dsGray, dw, dh, H_combToDs, COMB_W, COMB_H, this.combGray);
    const res = scoreComb132x89(this.combGray);
    if (res.score <= 0) return null;
    const orientedQuad: Quad4 = res.flipped
      ? [quadDs[2], quadDs[3], quadDs[0], quadDs[1]]
      : [quadDs[0], quadDs[1], quadDs[2], quadDs[3]];
    return { score: res.score, score0: res.score0, flipped: res.flipped, orientedQuad, contrast: res.contrast };
  }

  /** Try fast frame-to-frame 4/4, 3/4 (affine), or 2/4 (similarity) tracking from previous corners. */
  private tryFastTrack(
    blobs: DotBlob[],
    dw: number,
    dh: number,
    scaleX: number,
    scaleY: number,
  ): { status: RawPageStatus; visibleCount: number; quadDs: Quad4 } | null {
    if (!this.prevCornersFull) return null;
    const prevDs: Quad4 = [
      { x: this.prevCornersFull[0].x * scaleX, y: this.prevCornersFull[0].y * scaleY },
      { x: this.prevCornersFull[1].x * scaleX, y: this.prevCornersFull[1].y * scaleY },
      { x: this.prevCornersFull[2].x * scaleX, y: this.prevCornersFull[2].y * scaleY },
      { x: this.prevCornersFull[3].x * scaleX, y: this.prevCornersFull[3].y * scaleY },
    ];
    const diag = Math.max(40, hypotPt(prevDs[0], prevDs[2]));
    const maxDist = Math.max(20, 0.11 * diag);
    const maxDist2 = maxDist * maxDist;

    const matched: Array<DotBlob | null> = [null, null, null, null];
    const used = new Set<number>();
    for (let ci = 0; ci < 4; ci++) {
      let bestBi = -1;
      let bestD2 = maxDist2;
      for (let bi = 0; bi < blobs.length; bi++) {
        if (used.has(bi)) continue;
        const d2 = dist2(prevDs[ci], blobs[bi]);
        if (d2 < bestD2) {
          bestD2 = d2;
          bestBi = bi;
        }
      }
      if (bestBi >= 0) {
        matched[ci] = blobs[bestBi];
        used.add(bestBi);
      }
    }

    const visIdx: number[] = [];
    for (let i = 0; i < 4; i++) {
      if (matched[i] !== null) visIdx.push(i);
    }
    if (visIdx.length < 2) return null;

    let candQuad: Quad4;
    let status: RawPageStatus;
    if (visIdx.length === 4) {
      candQuad = [
        { x: matched[0]!.x, y: matched[0]!.y },
        { x: matched[1]!.x, y: matched[1]!.y },
        { x: matched[2]!.x, y: matched[2]!.y },
        { x: matched[3]!.x, y: matched[3]!.y },
      ];
      status = '4/4';
    } else if (visIdx.length === 3) {
      // Exact 3-point affine transform from previous 3 corners -> current 3 corners!
      const [i0, i1, i2] = visIdx;
      const miss = 6 - i0 - i1 - i2;
      const p0 = prevDs[i0], p1 = prevDs[i1], p2 = prevDs[i2];
      const q0 = matched[i0]!, q1 = matched[i1]!, q2 = matched[i2]!;
      const det = (p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x);
      if (Math.abs(det) < 1e-4) return null;
      const pm = prevDs[miss];
      const a = ((pm.x - p0.x) * (p2.y - p0.y) - (pm.y - p0.y) * (p2.x - p0.x)) / det;
      const b = ((p1.x - p0.x) * (pm.y - p0.y) - (p1.y - p0.y) * (pm.x - p0.x)) / det;
      const rec: Pt2 = {
        x: q0.x + a * (q1.x - q0.x) + b * (q2.x - q0.x),
        y: q0.y + a * (q1.y - q0.y) + b * (q2.y - q0.y),
      };
      const arr: Pt2[] = [
        matched[0] ? { x: matched[0].x, y: matched[0].y } : rec,
        matched[1] ? { x: matched[1].x, y: matched[1].y } : rec,
        matched[2] ? { x: matched[2].x, y: matched[2].y } : rec,
        matched[3] ? { x: matched[3].x, y: matched[3].y } : rec,
      ];
      candQuad = [arr[0], arr[1], arr[2], arr[3]];
      status = '3/4';
    } else {
      // 2/4 similarity recovery (rotation + uniform scale + translation)
      const [i0, i1] = visIdx;
      const p0 = prevDs[i0], p1 = prevDs[i1];
      const q0 = matched[i0]!, q1 = matched[i1]!;
      const vpx = p1.x - p0.x;
      const vpy = p1.y - p0.y;
      const lp2 = vpx * vpx + vpy * vpy;
      if (lp2 < 64) return null;
      const vqx = q1.x - q0.x;
      const vqy = q1.y - q0.y;
      const lq2 = vqx * vqx + vqy * vqy;
      const scaleRatio = Math.sqrt(lq2 / lp2);
      if (scaleRatio < 0.72 || scaleRatio > 1.38) return null;
      const c = (vpx * vqx + vpy * vqy) / lp2;
      const s = (vpx * vqy - vpy * vqx) / lp2;
      const recPt = (p: Pt2): Pt2 => ({
        x: q0.x + c * (p.x - p0.x) - s * (p.y - p0.y),
        y: q0.y + s * (p.x - p0.x) + c * (p.y - p0.y),
      });
      candQuad = [
        matched[0] ? { x: matched[0].x, y: matched[0].y } : recPt(prevDs[0]),
        matched[1] ? { x: matched[1].x, y: matched[1].y } : recPt(prevDs[1]),
        matched[2] ? { x: matched[2].x, y: matched[2].y } : recPt(prevDs[2]),
        matched[3] ? { x: matched[3].x, y: matched[3].y } : recPt(prevDs[3]),
      ];
      status = '2/4';
    }

    if (!isStrictlyConvexQuad(candQuad, 0.03 * dw * dh)) return null;
    const comb = this.evaluateQuadComb(candQuad, dw, dh);
    if (!comb) return null;
    // Steady-state comb threshold: non-flipped 0-deg orientation must pass minScore!
    const minScore = status === '4/4' ? 0.30 : status === '3/4' ? 0.32 : 0.36;
    if (comb.flipped || comb.score0 < minScore) return null;

    return { status, visibleCount: visIdx.length, quadDs: candQuad };
  }

  /** Full 4-dot acquisition search over top candidate blobs + 132x89 comb verification. */
  private tryFullAcquire(
    blobs: DotBlob[],
    dw: number,
    dh: number,
  ): Quad4 | null {
    const n = Math.min(blobs.length, 16);
    if (n < 4) return null;

    const minArea = 0.03 * dw * dh;
    const candidates: Array<{ quad: Quad4; geomScore: number }> = [];

    for (let i = 0; i < n - 3; i++) {
      const bi = blobs[i];
      for (let j = i + 1; j < n - 2; j++) {
        const bj = blobs[j];
        for (let k = j + 1; k < n - 1; k++) {
          const bk = blobs[k];
          for (let l = k + 1; l < n; l++) {
            const bl = blobs[l];
            const aMin = Math.min(bi.area, bj.area, bk.area, bl.area);
            const aMax = Math.max(bi.area, bj.area, bk.area, bl.area);
            // All 4 fiducial dots on one A4 sheet have comparable apparent size (even under perspective)
            if (aMax > 6.5 * Math.max(1, aMin)) continue;

            // Fast zero-alloc cyclic sort around topmost-left anchor point (avoids 4x Math.atan2)
            let p0: Pt2 = bi;
            let p1: Pt2 = bj;
            let p2: Pt2 = bk;
            let p3: Pt2 = bl;
            if (p1.y < p0.y || (p1.y === p0.y && p1.x < p0.x)) { const t = p0; p0 = p1; p1 = t; }
            if (p2.y < p0.y || (p2.y === p0.y && p2.x < p0.x)) { const t = p0; p0 = p2; p2 = t; }
            if (p3.y < p0.y || (p3.y === p0.y && p3.x < p0.x)) { const t = p0; p0 = p3; p3 = t; }
            if ((p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x) < 0) { const t = p1; p1 = p2; p2 = t; }
            if ((p2.x - p0.x) * (p3.y - p0.y) - (p2.y - p0.y) * (p3.x - p0.x) < 0) { const t = p2; p2 = p3; p3 = t; }
            if ((p1.x - p0.x) * (p2.y - p0.y) - (p1.y - p0.y) * (p2.x - p0.x) < 0) { const t = p1; p1 = p2; p2 = t; }
            const q0: Quad4 = [p0, p1, p2, p3];
            if (!isStrictlyConvexQuad(q0, minArea)) continue;

            // Check both edge pairings so landscape sheet works at any 0/90/180/270 camera angle
            for (let rot = 0; rot < 2; rot++) {
              const q: Quad4 =
                rot === 0 ? q0 : [q0[1], q0[2], q0[3], q0[0]];
              const eTop = hypotPt(q[0], q[1]);
              const eBot = hypotPt(q[3], q[2]);
              const eLeft = hypotPt(q[0], q[3]);
              const eRight = hypotPt(q[1], q[2]);
              const avgW = 0.5 * (eTop + eBot);
              const avgH = 0.5 * (eLeft + eRight);
              if (avgH < 18 || avgW < 30) continue;
              const aspect = avgW / avgH;
              // Allow oblique foreshortening (up to 3.6x apparent W/H on low-angle desk cams)
              if (aspect < 0.75 || aspect > 3.60) continue;
              const wRatio = Math.max(eTop, eBot) / Math.max(1, Math.min(eTop, eBot));
              const hRatio = Math.max(eLeft, eRight) / Math.max(1, Math.min(eLeft, eRight));
              if (wRatio > 2.10 || hRatio > 2.10) continue;

              const aspectFit = 1.0 / (1.0 + 0.45 * Math.abs(aspect - 1.65));
              // Fast O(1) paper-interior brightness check (checks both 0-deg and 180-deg white apron midpoints!)
              const topMx = 0.5 * (q[0].x + q[1].x);
              const topMy = 0.5 * (q[0].y + q[1].y);
              const botMx = 0.5 * (q[2].x + q[3].x);
              const botMy = 0.5 * (q[2].y + q[3].y);
              const ax1 = clamp(Math.round(0.28 * topMx + 0.72 * botMx), 0, dw - 1);
              const ay1 = clamp(Math.round(0.28 * topMy + 0.72 * botMy), 0, dh - 1);
              const ax2 = clamp(Math.round(0.72 * topMx + 0.28 * botMx), 0, dw - 1);
              const ay2 = clamp(Math.round(0.72 * topMy + 0.28 * botMy), 0, dh - 1);
              const apronPeak = Math.max(this.dsGray[ay1 * dw + ax1], this.dsGray[ay2 * dw + ax2]);
              if (apronPeak < 95) continue;

              // Prefer quads whose top/bottom edges are nearly parallel (true planar trapezoid)
              const dotScore = bi.score + bj.score + bk.score + bl.score;
              candidates.push({
                quad: q,
                geomScore: aspectFit * dotScore * (apronPeak / 180.0),
              });
            }
          }
        }
      }
    }

    if (candidates.length === 0) return null;
    candidates.sort((a, b) => b.geomScore - a.geomScore);

    let bestScore = 0.52; // Strict acquisition threshold -> zero false locks on faces/clutter!
    let bestQuad: Quad4 | null = null;
    const maxEval = Math.min(candidates.length, 28);
    for (let i = 0; i < maxEval; i++) {
      const comb = this.evaluateQuadComb(candidates[i].quad, dw, dh);
      if (comb && comb.contrast >= 40 && comb.score > bestScore) {
        bestScore = comb.score;
        bestQuad = comb.orientedQuad;
        if (bestScore >= 0.74) break; // Unmistakable A4 piano lock
      }
    }
    return bestQuad;
  }

  public update(rgba: Uint8ClampedArray, width: number, height: number): ClientPageResult {
    if (
      !rgba ||
      !Number.isFinite(width) ||
      !Number.isFinite(height) ||
      width <= 0 ||
      height <= 0 ||
      rgba.length < width * height * 4
    ) {
      this.prevCornersFull = null;
      this.prevHNormToCam = null;
      this.prevHCamToNorm = null;
      return {
        status: 'SEARCHING',
        hasHomography: false,
        visibleCount: 0,
        cornersPx: null,
        H_normToCam: null,
        H_camToNorm: null,
      };
    }

    if (this.lastW !== width || this.lastH !== height) {
      this.reset();
      this.lastW = width;
      this.lastH = height;
    }

    const scale = width > 440 ? 440 / width : 1.0;
    const dw = Math.max(64, Math.round(width * scale));
    const dh = Math.max(48, Math.round(height * scale));
    const invSx = width / dw;
    const invSy = height / dh;

    this.ensureBuffers(dw, dh);
    downscaleRgbaToGray(rgba, width, height, dw, dh, this.dsGray);
    const blobs = this.extractDotCandidates(dw, dh);

    let tracked = this.tryFastTrack(blobs, dw, dh, dw / width, dh / height);
    if (tracked) {
      this.acqCooldown = 0;
    } else if (this.acqCooldown > 0) {
      this.acqCooldown--;
    } else {
      const acquired = this.tryFullAcquire(blobs, dw, dh);
      if (acquired) {
        tracked = { status: '4/4', visibleCount: 4, quadDs: acquired };
        this.acqCooldown = 0;
      } else {
        this.acqCooldown = 1;
      }
    }

    if (tracked) {
      const rawFull: Quad4 = [
        { x: tracked.quadDs[0].x * invSx, y: tracked.quadDs[0].y * invSy },
        { x: tracked.quadDs[1].x * invSx, y: tracked.quadDs[1].y * invSy },
        { x: tracked.quadDs[2].x * invSx, y: tracked.quadDs[2].y * invSy },
        { x: tracked.quadDs[3].x * invSx, y: tracked.quadDs[3].y * invSy },
      ];

      // Responsive corner smoothing with stationary deadzone (eliminates 440px quantization shimmer)
      let smoothFull = rawFull;
      if (this.prevCornersFull) {
        let maxShift = 0;
        for (let i = 0; i < 4; i++) {
          const d = hypotPt(rawFull[i], this.prevCornersFull[i]);
          if (d > maxShift) maxShift = d;
        }
        if (maxShift < 0.45) {
          smoothFull = this.prevCornersFull;
        } else if (maxShift < 25.0) {
          const alpha =
            maxShift < 1.2
              ? 0.12
              : clamp(0.18 + 0.045 * (maxShift - 1.2), 0.18, 0.90);
          const blend = (idx: number): Pt2 => ({
            x: (1 - alpha) * this.prevCornersFull![idx].x + alpha * rawFull[idx].x,
            y: (1 - alpha) * this.prevCornersFull![idx].y + alpha * rawFull[idx].y,
          });
          smoothFull = [blend(0), blend(1), blend(2), blend(3)];
        }
      }

      const H_n2c = computeHomography(CANONICAL_NORM_4, smoothFull);
      const H_c2n = H_n2c ? invert3x3(H_n2c) : null;
      if (H_n2c && H_c2n) {
        this.prevCornersFull = smoothFull;
        this.prevHNormToCam = H_n2c;
        this.prevHCamToNorm = H_c2n;
        this.holdCount = 0;
        return {
          status: tracked.status,
          hasHomography: true,
          visibleCount: tracked.visibleCount,
          cornersPx: smoothFull,
          H_normToCam: H_n2c,
          H_camToNorm: H_c2n,
        };
      }
    }

    // Short HOLD grace period (up to 8 frames) when temporarily occluded
    if (this.prevCornersFull && this.prevHNormToCam && this.prevHCamToNorm && this.holdCount < 8) {
      this.holdCount++;
      return {
        status: 'HOLD',
        hasHomography: true,
        visibleCount: 0,
        cornersPx: this.prevCornersFull,
        H_normToCam: this.prevHNormToCam,
        H_camToNorm: this.prevHCamToNorm,
      };
    }

    this.prevCornersFull = null;
    this.prevHNormToCam = null;
    this.prevHCamToNorm = null;
    return {
      status: 'SEARCHING',
      hasHomography: false,
      visibleCount: 0,
      cornersPx: null,
      H_normToCam: null,
      H_camToNorm: null,
    };
  }
}

// ---------------------------------------------------------------------------
// ClientIndividualKeyTracker (25-key Bent-Paper Deformable Mesh Tracker)
// ---------------------------------------------------------------------------
const RECT_W = 384;
const RECT_H = 256;
const RECT_U_MIN = -0.10;
const RECT_U_MAX = 1.10;
const RECT_V_MIN = -0.18;
const RECT_V_MAX = 1.18;

const S_NORM_TO_RECT = buildRectificationMatrix(
  RECT_U_MIN,
  RECT_U_MAX,
  RECT_V_MIN,
  RECT_V_MAX,
  RECT_W,
  RECT_H,
);
const S_RECT_TO_NORM = invert3x3(S_NORM_TO_RECT)!;

const RECT_X0 = ((PIANO_U0 - RECT_U_MIN) / (RECT_U_MAX - RECT_U_MIN)) * RECT_W;
const RECT_X1 = ((PIANO_U1 - RECT_U_MIN) / (RECT_U_MAX - RECT_U_MIN)) * RECT_W;
const RECT_Y0 = ((PIANO_V0 - RECT_V_MIN) / (RECT_V_MAX - RECT_V_MIN)) * RECT_H;
const RECT_Y1 = ((PIANO_V1 - RECT_V_MIN) / (RECT_V_MAX - RECT_V_MIN)) * RECT_H;
const RECT_WHITE_W = (RECT_X1 - RECT_X0) / NUM_WHITE_KEYS;
const RECT_WHITE_H = RECT_Y1 - RECT_Y0;
const RECT_BLACK_W = RECT_WHITE_W * BLACK_TO_WHITE_W_RATIO;
const RECT_BLACK_H = RECT_WHITE_H * BLACK_TO_WHITE_H_RATIO;
const RECT_BLACK_Y1 = RECT_Y0 + RECT_BLACK_H;

// Precomputed bilinear upsample tables for 96x64 -> 384x256 paper envelope
const ENV_W = RECT_W >> 2;
const ENV_H = RECT_H >> 2;
const ENV_X0 = new Int32Array(RECT_W);
const ENV_X1 = new Int32Array(RECT_W);
const ENV_WX = new Float32Array(RECT_W);
const ENV_Y0 = new Int32Array(RECT_H);
const ENV_Y1 = new Int32Array(RECT_H);
const ENV_WY = new Float32Array(RECT_H);
for (let x = 0; x < RECT_W; x++) {
  const fx = (x + 0.5) * 0.25 - 0.5;
  const x0 = fx < 0 ? 0 : fx >= ENV_W - 1 ? ENV_W - 1 : Math.floor(fx);
  ENV_X0[x] = x0;
  ENV_X1[x] = x0 + 1 < ENV_W ? x0 + 1 : ENV_W - 1;
  ENV_WX[x] = fx < 0 ? 0 : fx >= ENV_W - 1 ? 1 : fx - x0;
}
for (let y = 0; y < RECT_H; y++) {
  const fy = (y + 0.5) * 0.25 - 0.5;
  const y0 = fy < 0 ? 0 : fy >= ENV_H - 1 ? ENV_H - 1 : Math.floor(fy);
  ENV_Y0[y] = y0;
  ENV_Y1[y] = y0 + 1 < ENV_H ? y0 + 1 : ENV_H - 1;
  ENV_WY[y] = fy < 0 ? 0 : fy >= ENV_H - 1 ? 1 : fy - y0;
}

const FB_TARGET_ST = [1, 2, 3, 5, 6, 8, 9, 10, 12, 13];
const FB_TARGET_MASK = FB_TARGET_ST.reduce((m, s) => m | (1 << s), 0);
const FB_GAP_MASK = (1 << 4) | (1 << 7) | (1 << 11);
const FB_ST_PAIRS: ReadonlyArray<[number, number]> = (() => {
  const pairs: Array<[number, number]> = [];
  for (let ti = 0; ti < FB_TARGET_ST.length - 1; ti++) {
    for (let tk = ti + 1; tk < FB_TARGET_ST.length; tk++) {
      if (FB_TARGET_ST[tk] - FB_TARGET_ST[ti] >= 5) {
        pairs.push([FB_TARGET_ST[ti], FB_TARGET_ST[tk] - FB_TARGET_ST[ti]]);
      }
    }
  }
  return pairs;
})();

/** Fit a robust 2D line (point, unit_dir) to small N (3..8) edge points via 2x2 closed-form IRLS. */
function fitRobustLine(pts: Pt2[]): { p: Pt2; d: Pt2 } | null {
  const n = pts.length;
  if (n < 2) return null;
  const ws = new Float64Array(n).fill(1.0);
  let mx = 0, my = 0, dx = 1, dy = 0;

  for (let it = 0; it < 2; it++) {
    let wSum = 0;
    mx = 0;
    my = 0;
    for (let i = 0; i < n; i++) {
      const w = ws[i];
      wSum += w;
      mx += pts[i].x * w;
      my += pts[i].y * w;
    }
    if (wSum < 1e-6) return null;
    mx /= wSum;
    my /= wSum;

    let cxx = 0, cyy = 0, cxy = 0;
    for (let i = 0; i < n; i++) {
      const w = ws[i];
      const cx = pts[i].x - mx;
      const cy = pts[i].y - my;
      cxx += w * cx * cx;
      cyy += w * cy * cy;
      cxy += w * cx * cy;
    }
    const tr = cxx + cyy;
    const disc = Math.hypot(cxx - cyy, 2 * cxy);
    const lam1 = 0.5 * (tr + disc);
    let vx = 1, vy = 0;
    if (Math.abs(cxy) > 1e-10) {
      vx = lam1 - cyy;
      vy = cxy;
    } else if (cxx >= cyy) {
      vx = 1;
      vy = 0;
    } else {
      vx = 0;
      vy = 1;
    }
    const nrm = Math.hypot(vx, vy);
    if (nrm < 1e-9) return null;
    dx = vx / nrm;
    dy = vy / nrm;

    if (it === 0 && n >= 4) {
      const res: number[] = new Array(n);
      for (let i = 0; i < n; i++) {
        res[i] = Math.abs(-dy * (pts[i].x - mx) + dx * (pts[i].y - my));
      }
      const mad = Math.max(0.35, medianOf(res) * 1.4826);
      const thr = 1.8 * mad;
      for (let i = 0; i < n; i++) {
        ws[i] = res[i] <= thr ? 1.0 : thr / Math.max(res[i], 1e-6);
      }
    }
  }
  return { p: { x: mx, y: my }, d: { x: dx, y: dy } };
}

function intersectLines(a: { p: Pt2; d: Pt2 }, b: { p: Pt2; d: Pt2 }): Pt2 | null {
  const det = a.d.x * b.d.y - a.d.y * b.d.x;
  if (Math.abs(det) < 1e-6) return null;
  const dx = b.p.x - a.p.x;
  const dy = b.p.y - a.p.y;
  const t = (dx * b.d.y - dy * b.d.x) / det;
  return { x: a.p.x + t * a.d.x, y: a.p.y + t * a.d.y };
}

function parabolicPeak(arr: Float32Array, idx: number, len: number): number {
  if (idx <= 0 || idx >= len - 1) return idx;
  const y0 = arr[idx - 1];
  const y1 = arr[idx];
  const y2 = arr[idx + 1];
  const denom = y0 - 2 * y1 + y2;
  if (Math.abs(denom) < 1e-6) return idx;
  const delta = clamp((0.5 * (y0 - y2)) / denom, -0.5, 0.5);
  return idx + delta;
}

function sampleBilinearF32(img: Float32Array, w: number, h: number, x: number, y: number): number {
  const xc = clamp(x, 0, w - 1.0001);
  const yc = clamp(y, 0, h - 1.0001);
  const x0 = xc | 0;
  const y0 = yc | 0;
  const fx = xc - x0;
  const fy = yc - y0;
  const r0 = y0 * w + x0;
  const r1 = r0 + w;
  return (
    (1 - fx) * (1 - fy) * img[r0] +
    fx * (1 - fy) * img[r0 + 1] +
    (1 - fx) * fy * img[r1] +
    fx * fy * img[r1 + 1]
  );
}

/** Fast separable box blur on Float32Array. */
function separableBoxBlur(
  src: Float32Array,
  dst: Float32Array,
  tmp: Float32Array,
  w: number,
  h: number,
  rad: number,
): void {
  const win = 2 * rad + 1;
  const inv = 1.0 / win;
  // Horizontal pass
  for (let y = 0; y < h; y++) {
    const off = y * w;
    let acc = 0;
    for (let dx = -rad; dx <= rad; dx++) {
      acc += src[off + clamp(dx, 0, w - 1)];
    }
    tmp[off] = acc * inv;
    for (let x = 1; x < w; x++) {
      const addX = x + rad < w ? x + rad : w - 1;
      const remX = x - rad - 1 >= 0 ? x - rad - 1 : 0;
      acc += src[off + addX] - src[off + remX];
      tmp[off + x] = acc * inv;
    }
  }
  // Vertical pass
  for (let x = 0; x < w; x++) {
    let acc = 0;
    for (let dy = -rad; dy <= rad; dy++) {
      acc += tmp[clamp(dy, 0, h - 1) * w + x];
    }
    dst[x] = acc * inv;
    for (let y = 1; y < h; y++) {
      const addY = y + rad < h ? y + rad : h - 1;
      const remY = y - rad - 1 >= 0 ? y - rad - 1 : 0;
      acc += tmp[addY * w + x] - tmp[remY * w + x];
      dst[y * w + x] = acc * inv;
    }
  }
}

export class ClientIndividualKeyTracker {
  private readonly deadzonePx = 0.40;
  private readonly bendMaxThreshPx = 4.5;
  private readonly bendRmsThreshPx = 2.5;
  private readonly blackMagneticRatio = 0.08;
  private readonly borderSnapRatio = 0.35;

  private prevQuadsPx = new Map<number, Quad4>();
  private prevUnoccludedPx = new Map<number, Quad4>();
  private prevResult: ClientKeysResult | null = null;
  private holdFrames = 0;
  private fallbackCooldown = 0;
  private lastW = 0;
  private lastH = 0;

  // Preallocated rectified buffers (384 x 256)
  private rectGray = new Uint8Array(RECT_W * RECT_H);
  private rectRgba = new Uint8ClampedArray(RECT_W * RECT_H * 4);
  private paperBg = new Float32Array(RECT_W * RECT_H);
  private darkness = new Float32Array(RECT_W * RECT_H);
  private skinMask = new Uint8Array(RECT_W * RECT_H);

  // Small envelope buffers (96 x 64)
  private readonly envW = RECT_W >> 2;
  private readonly envH = RECT_H >> 2;
  private envSmall = new Float32Array((RECT_W >> 2) * (RECT_H >> 2));
  private envTmp = new Float32Array((RECT_W >> 2) * (RECT_H >> 2));
  private envOut = new Float32Array((RECT_W >> 2) * (RECT_H >> 2));

  // Half-res skin mask buffers (192 x 128) & 1/8-res paper WB buffers (48 x 32)
  private readonly halfW = RECT_W >> 1;
  private readonly halfH = RECT_H >> 1;
  private readonly skinSmallW = (RECT_W >> 1) >> 2; // 48
  private readonly skinSmallH = (RECT_H >> 1) >> 2; // 32
  private skinHalfRaw = new Uint8Array((RECT_W >> 1) * (RECT_H >> 1));
  private skinHalfTmp = new Uint8Array((RECT_W >> 1) * (RECT_H >> 1));
  private skinHalfOut = new Uint8Array((RECT_W >> 1) * (RECT_H >> 1));
  private skinWPaper = new Float32Array(48 * 32);
  private skinRW = new Float32Array(48 * 32);
  private skinGW = new Float32Array(48 * 32);
  private skinBW = new Float32Array(48 * 32);
  private skinWDen = new Float32Array(48 * 32);
  private skinPR = new Float32Array(48 * 32);
  private skinPG = new Float32Array(48 * 32);
  private skinPB = new Float32Array(48 * 32);
  private skinBlurTmp = new Float32Array(48 * 32);
  private skinGraySamples = new Float64Array(48 * 32);
  private skinGr = new Float32Array(48 * 32);
  private skinGg = new Float32Array(48 * 32);
  private skinGb = new Float32Array(48 * 32);
  private skinABg = new Float32Array(48 * 32);
  private skinBBg = new Float32Array(48 * 32);

  // Reusable ROI / ridge scratch buffers (zero per-key / per-frame GC churn)
  private roiCap = 0;
  private roiBin = new Uint8Array(0);
  private roiTmpE = new Uint8Array(0);
  private roiEro = new Uint8Array(0);
  private roiClean = new Uint8Array(0);
  private roiVis = new Uint8Array(0);
  private roiQueue = new Int32Array(0);
  private hist64 = new Int32Array(64);
  private subpixProf = new Float32Array(32);
  private borderProf = new Float32Array(64);
  private borderValid = new Uint8Array(64);
  private borderProfS = new Float32Array(64);
  private divProf = new Float32Array(64);
  private divValid = new Uint8Array(64);
  private smallSortBuf = new Float32Array(64);
  private ridgeValidBuf = new Float32Array(64);
  private fbMatchIdx = new Int32Array(20);
  private fbBestIdx = new Int32Array(20);

  // Reusable fallback buffers
  private fbW = 0;
  private fbH = 0;
  private fbGray = new Uint8Array(0);
  private fbSat = new Int32Array(0);
  private fbBin = new Uint8Array(0);
  private fbBinE = new Uint8Array(0);
  private fbBinClean = new Uint8Array(0);
  private fbVis = new Uint8Array(0);
  private fbQueue = new Int32Array(0);

  // Comb buffer for strict contour fallback validation
  private fbCombGray = new Uint8Array(COMB_W * COMB_H);

  private ensureRoiScratch(need: number): void {
    if (this.roiCap >= need) return;
    this.roiCap = need;
    this.roiBin = new Uint8Array(need);
    this.roiTmpE = new Uint8Array(need);
    this.roiEro = new Uint8Array(need);
    this.roiClean = new Uint8Array(need);
    this.roiVis = new Uint8Array(need);
    this.roiQueue = new Int32Array(need);
  }

  private ensureFbScratch(sw: number, sh: number): void {
    if (this.fbW === sw && this.fbH === sh) return;
    this.fbW = sw;
    this.fbH = sh;
    const n = sw * sh;
    this.fbGray = new Uint8Array(n);
    this.fbSat = new Int32Array((sw + 1) * (sh + 1));
    this.fbBin = new Uint8Array(n);
    this.fbBinE = new Uint8Array(n);
    this.fbBinClean = new Uint8Array(n);
    this.fbVis = new Uint8Array(n);
    this.fbQueue = new Int32Array(n);
  }

  public reset(): void {
    this.prevQuadsPx.clear();
    this.prevUnoccludedPx.clear();
    this.prevResult = null;
    this.holdFrames = 0;
    this.fallbackCooldown = 0;
    this.lastW = 0;
    this.lastH = 0;
  }

  /** Build local white-paper envelope and normalized darkness in [0, 1] on 384x256 buffer. */
  private computeNormalizedDarkness(): void {
    const ew = this.envW;
    const eh = this.envH;
    const small = this.envSmall;
    const tmp = this.envTmp;
    const out = this.envOut;

    // 4x4 max-pool downscale directly captures bright paper envelope around black keys
    for (let ey = 0; ey < eh; ey++) {
      const sy0 = ey << 2;
      for (let ex = 0; ex < ew; ex++) {
        const sx0 = ex << 2;
        let m = 0;
        for (let dy = 0; dy < 4; dy++) {
          const rowOff = (sy0 + dy) * RECT_W + sx0;
          for (let dx = 0; dx < 4; dx++) {
            const v = this.rectGray[rowOff + dx];
            if (v > m) m = v;
          }
        }
        small[ey * ew + ex] = m;
      }
    }

    // Separable 1D dilation (radius 5 at 1/4 scale = 44px effective paper span > 15px black key)
    const r = 5;
    for (let y = 0; y < eh; y++) {
      const off = y * ew;
      for (let x = 0; x < ew; x++) {
        let m = 0;
        const a = x - r < 0 ? 0 : x - r;
        const b = x + r >= ew ? ew - 1 : x + r;
        for (let k = a; k <= b; k++) {
          const v = small[off + k];
          if (v > m) m = v;
        }
        tmp[off + x] = m;
      }
    }
    for (let y = 0; y < eh; y++) {
      const a = y - r < 0 ? 0 : y - r;
      const b = y + r >= eh ? eh - 1 : y + r;
      for (let x = 0; x < ew; x++) {
        let m = 0;
        for (let k = a; k <= b; k++) {
          const v = tmp[k * ew + x];
          if (v > m) m = v;
        }
        small[y * ew + x] = m;
      }
    }

    // Smooth paper envelope with radius-2 box blur
    separableBoxBlur(small, out, tmp, ew, eh, 2);

    // Bilinear upsample paper envelope using precomputed lookup tables
    const rectGray = this.rectGray;
    const paperBg = this.paperBg;
    const darkness = this.darkness;
    for (let y = 0; y < RECT_H; y++) {
      const wy = ENV_WY[y];
      const omy = 1 - wy;
      const r0 = ENV_Y0[y] * ew;
      const r1 = ENV_Y1[y] * ew;
      const rowOff = y * RECT_W;
      for (let x = 0; x < RECT_W; x++) {
        const x0 = ENV_X0[x];
        const x1 = ENV_X1[x];
        const wx = ENV_WX[x];
        let bg =
          (out[r0 + x0] * (1 - wx) + out[r0 + x1] * wx) * omy +
          (out[r1 + x0] * (1 - wx) + out[r1 + x1] * wx) * wy;
        if (bg < 45.0) bg = 45.0;
        const idx = rowOff + x;
        paperBg[idx] = bg;
        const d = (bg - rectGray[idx]) / bg;
        darkness[idx] = d > 0 ? (d < 1 ? d : 1) : 0;
      }
    }
  }

  /** Fast half-res lighting-invariant paper-relative skin/hand/sleeve mask on 384x256 buffer. */
  private computeSkinMask(): void {
    const hw = this.halfW;
    const hh = this.halfH;
    const sw = this.skinSmallW; // 48
    const sh = this.skinSmallH; // 32

    // 1. Local bright-paper RGB field at 48x32 (handles cool-blue stage lighting + spotlights!)
    const wPaper = this.skinWPaper;
    const rW = this.skinRW;
    const gW = this.skinGW;
    const bW = this.skinBW;
    const wDen = this.skinWDen;
    const pR = this.skinPR;
    const pG = this.skinPG;
    const pB = this.skinPB;
    const tmp = this.skinBlurTmp;
    const graySamples = this.skinGraySamples;

    let gsLen = 0;
    for (let sy = 0; sy < sh; sy++) {
      const ry = sy << 3;
      for (let sx = 0; sx < sw; sx++) {
        const rx = sx << 3;
        graySamples[gsLen++] = this.rectGray[ry * RECT_W + rx];
      }
    }
    const p65 = percentileFromTyped(graySamples, gsLen, 0.65, this.skinGraySamples);
    const gFloor = Math.max(55, p65 * 0.65);
    const gSpan = Math.max(45, p65 * 0.45);

    for (let sy = 0; sy < sh; sy++) {
      const ry = (sy << 3) + 4;
      for (let sx = 0; sx < sw; sx++) {
        const rx = (sx << 3) + 4;
        const gi = ry * RECT_W + rx;
        const ri = gi << 2;
        const w = clamp((this.rectGray[gi] - gFloor) / gSpan, 0.04, 1.0);
        const idx = sy * sw + sx;
        wPaper[idx] = w;
        rW[idx] = this.rectRgba[ri] * w;
        gW[idx] = this.rectRgba[ri + 1] * w;
        bW[idx] = this.rectRgba[ri + 2] * w;
      }
    }

    separableBoxBlur(wPaper, wDen, tmp, sw, sh, 4);
    separableBoxBlur(rW, pR, tmp, sw, sh, 4);
    separableBoxBlur(gW, pG, tmp, sw, sh, 4);
    separableBoxBlur(bW, pB, tmp, sw, sh, 4);

    // 2. Precompute per-48x32-cell WB gains & paper opponent baselines (16x fewer divisions!)
    const cellN = sw * sh;
    const sGr = this.skinGr;
    const sGg = this.skinGg;
    const sGb = this.skinGb;
    const sABg = this.skinABg;
    const sBBg = this.skinBBg;
    for (let sIdx = 0; sIdx < cellN; sIdx++) {
      const wd = wDen[sIdx] > 1e-4 ? wDen[sIdx] : 1e-4;
      const pr = pR[sIdx] / wd > 28 ? pR[sIdx] / wd : 28;
      const pg = pG[sIdx] / wd > 28 ? pG[sIdx] / wd : 28;
      const pb = pB[sIdx] / wd > 28 ? pB[sIdx] / wd : 28;
      const pm = (pr + pg + pb) * (1.0 / 3.0);
      const gr = clamp(pm / pr, 0.60, 1.65);
      const gg = clamp(pm / pg, 0.60, 1.65);
      const gb = clamp(pm / pb, 0.60, 1.65);
      sGr[sIdx] = gr;
      sGg[sIdx] = gg;
      sGb[sIdx] = gb;
      const prWb = pr * gr < 255 ? pr * gr : 255;
      const pgWb = pg * gg < 255 ? pg * gg : 255;
      const pbWb = pb * gb < 255 ? pb * gb : 255;
      sABg[sIdx] = prWb - pgWb;
      sBBg[sIdx] = 0.5 * (prWb + pgWb) - pbWb;
    }

    // 3. Local WB + warm-skin + paper-relative opponent chroma mask at half-res (192x128)
    const raw = this.skinHalfRaw;
    const rectRgba = this.rectRgba;
    for (let hy = 0; hy < hh; hy++) {
      const sy = hy >> 2 < sh ? hy >> 2 : sh - 1;
      const sRow = sy * sw;
      const ryOff = (hy << 1) * RECT_W;
      const hOff = hy * hw;
      for (let hx = 0; hx < hw; hx++) {
        const sx = hx >> 2 < sw ? hx >> 2 : sw - 1;
        const sIdx = sRow + sx;
        const ri = (ryOff + (hx << 1)) << 2;
        const r = Math.min(255, rectRgba[ri] * sGr[sIdx]);
        const g = Math.min(255, rectRgba[ri + 1] * sGg[sIdx]);
        const b = Math.min(255, rectRgba[ri + 2] * sGb[sIdx]);

        const rgbSum = r + g + b > 30 ? r + g + b : 30;
        const rb = r - b;
        const warmWb = rb * 100 > 9 * rgbSum && rb >= 15 && r > 62;

        // YCrCb skin check on white-balanced pixel
        const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
        const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
        const ycrcbSkin = cr > 138 && cb < 124 && r > 62;

        // Paper-relative opponent chroma (catches blue-lit hands & colored sleeves, skips paper & black keys)
        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        const aOpp = (r - g) - sABg[sIdx];
        const bOpp = 0.5 * (r + g) - b - sBBg[sIdx];
        const cDistSq = aOpp * aOpp + bOpp * bOpp;
        const chromaHand =
          (aOpp >= 14 && cDistSq >= 400 && lum >= 52) ||
          (cDistSq >= 1156 && lum >= 48 && lum <= 232);

        raw[hOff + hx] = warmWb || ycrcbSkin || chromaHand ? 1 : 0;
      }
    }

    // 4. 3x3 morphological open (erode) + separable 5x5 dilation at half-res (192x128)
    const tBuf = this.skinHalfTmp;
    const outH = this.skinHalfOut;
    tBuf.fill(0);
    for (let y = 1; y < hh - 1; y++) {
      const off = y * hw;
      for (let x = 1; x < hw - 1; x++) {
        const i = off + x;
        tBuf[i] = raw[i] & raw[i - 1] & raw[i + 1] & raw[i - hw] & raw[i + hw];
      }
    }
    // Horizontal 5-tap dilation into raw
    for (let y = 0; y < hh; y++) {
      const off = y * hw;
      for (let x = 0; x < hw; x++) {
        const x0 = x - 2 < 0 ? 0 : x - 2;
        const x1 = x + 2 >= hw ? hw - 1 : x + 2;
        let hit = 0;
        for (let xx = x0; xx <= x1; xx++) {
          if (tBuf[off + xx] !== 0) { hit = 1; break; }
        }
        raw[off + x] = hit;
      }
    }
    // Vertical 5-tap dilation into outH
    for (let y = 0; y < hh; y++) {
      const y0 = y - 2 < 0 ? 0 : y - 2;
      const y1 = y + 2 >= hh ? hh - 1 : y + 2;
      const off = y * hw;
      for (let x = 0; x < hw; x++) {
        let hit = 0;
        for (let yy = y0; yy <= y1; yy++) {
          if (raw[yy * hw + x] !== 0) { hit = 1; break; }
        }
        outH[off + x] = hit;
      }
    }

    // Nearest-neighbor upscale to 384x256
    for (let y = 0; y < RECT_H; y++) {
      const hRow = (y >> 1) * hw;
      const dRow = y * RECT_W;
      for (let x = 0; x < RECT_W; x++) {
        this.skinMask[dRow + x] = outH[hRow + (x >> 1)];
      }
    }
  }

  /** Subpixel 4-sided 50%-contrast crossing refinement on one black key's quad. */
  private refineBlackKeySubpixel(initQuad: Quad4): Quad4 {
    const center: Pt2 = {
      x: 0.25 * (initQuad[0].x + initQuad[1].x + initQuad[2].x + initQuad[3].x),
      y: 0.25 * (initQuad[0].y + initQuad[1].y + initQuad[2].y + initQuad[3].y),
    };
    const specs: ReadonlyArray<{
      name: 'top' | 'right' | 'bot' | 'left';
      pa: Pt2;
      pb: Pt2;
      ts: ReadonlyArray<number>;
      pIn: number;
      pOut: number;
    }> = [
      { name: 'top', pa: initQuad[0], pb: initQuad[1], ts: [0.20, 0.35, 0.50, 0.65, 0.80], pIn: 5, pOut: 6 },
      { name: 'right', pa: initQuad[1], pb: initQuad[2], ts: [0.16, 0.32, 0.48, 0.64, 0.82], pIn: 5, pOut: 6 },
      // Skip middle 40%-60% of bottom edge where the vertical white-key divider exits!
      { name: 'bot', pa: initQuad[2], pb: initQuad[3], ts: [0.15, 0.26, 0.35, 0.65, 0.74, 0.85], pIn: 5, pOut: 6 },
      { name: 'left', pa: initQuad[3], pb: initQuad[0], ts: [0.16, 0.32, 0.48, 0.64, 0.82], pIn: 5, pOut: 6 },
    ];

    const lines: Partial<Record<'top' | 'right' | 'bot' | 'left', { p: Pt2; d: Pt2 }>> = {};

    for (const sp of specs) {
      const ex = sp.pb.x - sp.pa.x;
      const ey = sp.pb.y - sp.pa.y;
      const elen = Math.hypot(ex, ey);
      if (elen < 4) continue;
      const tx = ex / elen;
      const ty = ey / elen;
      let nx = ty;
      let ny = -tx;
      const midX = 0.5 * (sp.pa.x + sp.pb.x);
      const midY = 0.5 * (sp.pa.y + sp.pb.y);
      if (nx * (midX - center.x) + ny * (midY - center.y) < 0) {
        nx = -nx;
        ny = -ny;
      }

      const nSteps = sp.pIn + sp.pOut + 1;
      if (this.subpixProf.length < nSteps) this.subpixProf = new Float32Array(nSteps);
      const prof = this.subpixProf;
      const edgePts: Pt2[] = [];

      for (let ti = 0; ti < sp.ts.length; ti++) {
        const t = sp.ts[ti];
        const bx = sp.pa.x + t * ex;
        const by = sp.pa.y + t * ey;
        let hitSkin = false;
        for (let s = 0; s < nSteps; s++) {
          const off = -sp.pIn + s;
          const sx = bx + off * nx;
          const sy = by + off * ny;
          const xi = clamp(Math.round(sx), 0, RECT_W - 1);
          const yi = clamp(Math.round(sy), 0, RECT_H - 1);
          if (this.skinMask[yi * RECT_W + xi] !== 0) {
            hitSkin = true;
            break;
          }
          prof[s] = sampleBilinearF32(this.darkness, RECT_W, RECT_H, sx, sy);
        }
        if (hitSkin) continue;

        let innerI = 0;
        let hi = -1;
        for (let s = 0; s <= sp.pIn; s++) {
          if (prof[s] > hi) {
            hi = prof[s];
            innerI = s;
          }
        }
        let lo = 1;
        for (let s = sp.pIn + 2; s < nSteps; s++) {
          if (prof[s] < lo) lo = prof[s];
        }
        if (hi - lo < 0.16 || hi < 0.22) continue;
        const thresh = 0.5 * (hi + lo);
        for (let s = innerI; s < nSteps - 1; s++) {
          const v0 = prof[s];
          const v1 = prof[s + 1];
          if (v0 >= thresh && v1 < thresh) {
            const frac = Math.abs(v0 - v1) > 1e-6 ? clamp((v0 - thresh) / (v0 - v1), 0, 1) : 0.5;
            const sHit = -sp.pIn + s + frac;
            edgePts.push({ x: bx + sHit * nx, y: by + sHit * ny });
            break;
          }
        }
      }

      if (edgePts.length >= 3) {
        const fit = fitRobustLine(edgePts);
        if (fit) lines[sp.name] = fit;
      }
      if (!lines[sp.name]) {
        lines[sp.name] = { p: { x: midX, y: midY }, d: { x: tx, y: ty } };
      }
    }

    if (!lines.top || !lines.right || !lines.bot || !lines.left) return initQuad;
    const tl = intersectLines(lines.top, lines.left);
    const tr = intersectLines(lines.top, lines.right);
    const br = intersectLines(lines.bot, lines.right);
    const bl = intersectLines(lines.bot, lines.left);
    if (!tl || !tr || !br || !bl) return initQuad;
    const refined: Quad4 = [tl, tr, br, bl];
    for (let i = 0; i < 4; i++) {
      const d = hypotPt(refined[i], initQuad[i]);
      if (!Number.isFinite(d) || d > 6.5) return initQuad;
    }
    return refined;
  }

  /** Detect a single black key independently inside a generous local ROI on 384x256 buffer. */
  private detectSingleBlackKey(
    cxPrior: number,
    cyPrior: number,
    padX: number,
    padY: number,
    claimed: Pt2[],
  ): { quad: Quad4 | null; conf: number; occluded: boolean } {
    const x0 = Math.max(0, Math.floor(cxPrior - 0.5 * RECT_BLACK_W - padX));
    const x1 = Math.min(RECT_W, Math.ceil(cxPrior + 0.5 * RECT_BLACK_W + padX));
    const y0 = Math.max(0, Math.floor(cyPrior - 0.5 * RECT_BLACK_H - padY));
    const y1 = Math.min(RECT_H, Math.ceil(cyPrior + 0.5 * RECT_BLACK_H + padY));
    const rw = x1 - x0;
    const rh = y1 - y0;
    if (rw < 10 || rh < 24) return { quad: null, conf: 0, occluded: false };

    // Skin check right over expected key footprint
    const kx0 = Math.max(x0, Math.round(cxPrior - 0.55 * RECT_BLACK_W));
    const kx1 = Math.min(x1, Math.round(cxPrior + 0.55 * RECT_BLACK_W));
    const ky0 = Math.max(y0, Math.round(cyPrior - 0.55 * RECT_BLACK_H));
    const ky1 = Math.min(y1, Math.round(cyPrior + 0.55 * RECT_BLACK_H));
    if (kx1 > kx0 && ky1 > ky0) {
      let skinCnt = 0;
      const tot = (kx1 - kx0) * (ky1 - ky0);
      for (let y = ky0; y < ky1; y++) {
        const off = y * RECT_W;
        for (let x = kx0; x < kx1; x++) {
          if (this.skinMask[off + x] !== 0) skinCnt++;
        }
      }
      if (skinCnt / tot > 0.14) return { quad: null, conf: 0, occluded: true };
    }

    // Collect valid darkness values into 64-bin histogram (O(N), zero sorting!) for p95 adaptive threshold
    const hist = this.hist64;
    hist.fill(0);
    let validCnt = 0;
    let histCnt = 0;
    const roiTot = rw * rh;
    const skinMask = this.skinMask;
    const paperBg = this.paperBg;
    const darkness = this.darkness;
    for (let y = y0; y < y1; y++) {
      const off = y * RECT_W;
      for (let x = x0; x < x1; x++) {
        const idx = off + x;
        if (skinMask[idx] === 0 && paperBg[idx] >= 50) {
          validCnt++;
          if (((x + y) & 1) === 0) {
            const d = darkness[idx];
            const b = d <= 0 ? 0 : d >= 0.9999 ? 63 : (d * 64) | 0;
            hist[b]++;
            histCnt++;
          }
        }
      }
    }
    if (validCnt / roiTot < 0.35 || histCnt < 16) {
      return { quad: null, conf: 0, occluded: true };
    }
    const targetRank = Math.floor(0.95 * (histCnt - 1));
    let accHist = 0;
    let p95Bin = 63;
    for (let b = 0; b < 64; b++) {
      accHist += hist[b];
      if (accHist > targetRank) {
        p95Bin = b;
        break;
      }
    }
    const p95 = (p95Bin + 0.5) / 64.0;
    if (p95 < 0.24) return { quad: null, conf: 0, occluded: false };

    const thresh = Math.max(0.22, 0.48 * p95);
    const roiSize = rw * rh;
    this.ensureRoiScratch(roiSize);
    const bin = this.roiBin;
    for (let y = 0; y < rh; y++) {
      const off = (y0 + y) * RECT_W + x0;
      const bo = y * rw;
      for (let x = 0; x < rw; x++) {
        const idx = off + x;
        bin[bo + x] =
          skinMask[idx] === 0 && paperBg[idx] >= 50 && darkness[idx] >= thresh
            ? 1
            : 0;
      }
    }

    // Separable 3x3 morphological open (erode + sparse 3x3 dilate) detaches divider stems & top border
    const tmpE = this.roiTmpE;
    const ero = this.roiEro;
    const clean = this.roiClean;
    tmpE.fill(0, 0, roiSize);
    ero.fill(0, 0, roiSize);
    clean.fill(0, 0, roiSize);
    for (let y = 0; y < rh; y++) {
      const bo = y * rw;
      for (let x = 1; x < rw - 1; x++) {
        tmpE[bo + x] = bin[bo + x - 1] & bin[bo + x] & bin[bo + x + 1];
      }
    }
    for (let y = 1; y < rh - 1; y++) {
      const bo = y * rw;
      for (let x = 1; x < rw - 1; x++) {
        if ((tmpE[bo - rw + x] & tmpE[bo + x] & tmpE[bo + rw + x]) !== 0) {
          ero[bo + x] = 1;
          clean[bo - rw + x - 1] = 1;
          clean[bo - rw + x] = 1;
          clean[bo - rw + x + 1] = 1;
          clean[bo + x - 1] = 1;
          clean[bo + x] = 1;
          clean[bo + x + 1] = 1;
          clean[bo + rw + x - 1] = 1;
          clean[bo + rw + x] = 1;
          clean[bo + rw + x + 1] = 1;
        }
      }
    }

    // Connected components inside ROI
    const vis = this.roiVis;
    vis.fill(0, 0, roiSize);
    const q = this.roiQueue;
    const expArea = RECT_BLACK_W * RECT_BLACK_H;
    let bestCost = Infinity;
    let bestQuad: Quad4 | null = null;
    let bestConf = 0;

    for (let y = 0; y < rh; y++) {
      for (let x = 0; x < rw; x++) {
        const i0 = y * rw + x;
        if (clean[i0] === 0 || vis[i0] !== 0) continue;
        let head = 0;
        let tail = 0;
        q[tail++] = i0;
        vis[i0] = 1;

        let sumX = 0, sumY = 0;
        let minX = x, maxX = x, minY = y, maxY = y;
        let sumXX = 0, sumYY = 0, sumXY = 0;
        let compSkin = 0;

        while (head < tail) {
          const cur = q[head++];
          const cy = (cur / rw) | 0;
          const cx = cur - cy * rw;
          sumX += cx;
          sumY += cy;
          sumXX += cx * cx;
          sumYY += cy * cy;
          sumXY += cx * cy;
          if (skinMask[(y0 + cy) * RECT_W + x0 + cx] !== 0) compSkin++;
          if (cx < minX) minX = cx;
          if (cx > maxX) maxX = cx;
          if (cy < minY) minY = cy;
          if (cy > maxY) maxY = cy;

          if (cx > 0 && clean[cur - 1] && !vis[cur - 1]) {
            vis[cur - 1] = 1;
            q[tail++] = cur - 1;
          }
          if (cx + 1 < rw && clean[cur + 1] && !vis[cur + 1]) {
            vis[cur + 1] = 1;
            q[tail++] = cur + 1;
          }
          if (cy > 0 && clean[cur - rw] && !vis[cur - rw]) {
            vis[cur - rw] = 1;
            q[tail++] = cur - rw;
          }
          if (cy + 1 < rh && clean[cur + rw] && !vis[cur + rw]) {
            vis[cur + rw] = 1;
            q[tail++] = cur + rw;
          }
        }

        const area = tail;
        if (area < 0.38 * expArea || area > 1.85 * expArea) continue;
        const bw = maxX - minX + 1;
        const bh = maxY - minY + 1;
        if (bw < 0.50 * RECT_BLACK_W || bw > 2.25 * RECT_BLACK_W) continue;
        if (bh < 0.55 * RECT_BLACK_H || bh > 1.48 * RECT_BLACK_H) continue;

        const ccx = x0 + sumX / area;
        const ccy = y0 + sumY / area;

        // Avoid claiming a neighbor black key
        let dup = false;
        for (let ci = 0; ci < claimed.length; ci++) {
          if (
            Math.abs(ccx - claimed[ci].x) < 0.48 * RECT_WHITE_W &&
            Math.abs(ccy - claimed[ci].y) < 0.50 * RECT_BLACK_H
          ) {
            dup = true;
            break;
          }
        }
        if (dup) continue;

        // Oriented bounding box from PCA principal axis of component pixels
        const mx = sumX / area;
        const my = sumY / area;
        const cxx = sumXX / area - mx * mx;
        const cyy = sumYY / area - my * my;
        const cxy = sumXY / area - mx * my;
        const disc = Math.hypot(cxx - cyy, 2 * cxy);
        const lam1 = 0.5 * (cxx + cyy + disc);
        let vx = 0, vy = 1;
        if (Math.abs(cxy) > 1e-6) {
          vx = lam1 - cyy;
          vy = cxy;
        } else if (cxx > cyy) {
          vx = 1;
          vy = 0;
        }
        const nrm = Math.hypot(vx, vy) || 1;
        vx /= nrm;
        vy /= nrm;
        if (vy < 0) {
          vx = -vx;
          vy = -vy;
        }
        // Perpendicular u-axis pointing right (ux > 0)
        let ux = vy;
        let uy = -vx;
        if (ux < 0) {
          ux = -ux;
          uy = -uy;
        }

        let uMin = Infinity, uMax = -Infinity, vMin = Infinity, vMax = -Infinity;
        for (let qi = 0; qi < tail; qi++) {
          const cur = q[qi];
          const cy = (cur / rw) | 0;
          const py = cy - my;
          const px = cur - cy * rw - mx;
          const pu = px * ux + py * uy;
          const pv = px * vx + py * vy;
          if (pu < uMin) uMin = pu;
          if (pu > uMax) uMax = pu;
          if (pv < vMin) vMin = pv;
          if (pv > vMax) vMax = pv;
        }

        const shortS = uMax - uMin + 1;
        const longS = vMax - vMin + 1;
        if (shortS < 0.55 * RECT_BLACK_W || shortS > 1.45 * RECT_BLACK_W) continue;
        if (longS < 0.62 * RECT_BLACK_H || longS > 1.38 * RECT_BLACK_H) continue;
        const solidity = area / Math.max(1, shortS * longS);
        if (solidity < 0.66) continue;

        // Reject if component bounding box itself is heavily touched by skin
        if (compSkin / area > 0.08) continue;

        const dxN = Math.abs(ccx - cxPrior) / RECT_WHITE_W;
        const dyN = Math.abs(ccy - cyPrior) / RECT_BLACK_H;
        if (dxN > 0.62) continue;

        const sizePen = Math.abs(shortS / RECT_BLACK_W - 1) + Math.abs(longS / RECT_BLACK_H - 1);
        const cost = 1.6 * dxN + 0.65 * dyN + 0.5 * sizePen + (1 - solidity);
        if (cost < bestCost) {
          bestCost = cost;
          const pt = (uVal: number, vVal: number): Pt2 => ({
            x: ccx + uVal * ux + vVal * vx,
            y: ccy + uVal * uy + vVal * vy,
          });
          bestQuad = [
            pt(uMin, vMin),
            pt(uMax, vMin),
            pt(uMax, vMax),
            pt(uMin, vMax),
          ];
          bestConf = clamp(0.55 + 0.45 * solidity - 0.15 * sizePen, 0.35, 1.0);
        }
      }
    }

    if (!bestQuad) return { quad: null, conf: 0, occluded: false };
    const refined = this.refineBlackKeySubpixel(bestQuad);
    return { quad: refined, conf: bestConf, occluded: false };
  }

  /** Slope-aligned horizontal border ridge measurement (35th-percentile rejects note labels). */
  private measureHorizontalBorderY(
    xCenter: number,
    yPrior: number,
    slope: number,
    halfWinX: number,
    searchY: number,
    clampSide: number,
  ): { y: number | null; conf: number } {
    const sl = clamp(slope, -0.45, 0.45);
    const dxStart = clampSide > 0 ? 1 : clampSide < 0 ? -halfWinX * 2 : -halfWinX;
    const dxEnd = clampSide > 0 ? halfWinX * 2 : clampSide < 0 ? -1 : halfWinX;
    const ny = 2 * searchY + 1;
    if (this.borderProf.length < ny) {
      this.borderProf = new Float32Array(ny);
      this.borderValid = new Uint8Array(ny);
      this.borderProfS = new Float32Array(ny);
      this.ridgeValidBuf = new Float32Array(ny);
    }
    const prof = this.borderProf;
    const valid = this.borderValid;
    valid.fill(0, 0, ny);
    const rowLenNeed = dxEnd - dxStart + 1;
    if (this.smallSortBuf.length < rowLenNeed) {
      this.smallSortBuf = new Float32Array(rowLenNeed);
    }
    const rowVals = this.smallSortBuf;

    let validCount = 0;
    for (let yi = 0; yi < ny; yi++) {
      const dy = -searchY + yi;
      let rvLen = 0;
      let totalX = 0;
      for (let dx = dxStart; dx <= dxEnd; dx++) {
        const xi = Math.round(xCenter + dx);
        if (xi < 1 || xi >= RECT_W - 1) continue;
        totalX++;
        const yy = Math.round(yPrior + dy + dx * sl);
        if (yy < 1 || yy >= RECT_H - 1) continue;
        const idx = yy * RECT_W + xi;
        if (this.skinMask[idx] === 0) {
          rowVals[rvLen++] = this.darkness[idx];
        }
      }
      if (totalX >= 4 && rvLen >= Math.max(3, Math.floor(0.55 * totalX))) {
        insertionSortF32(rowVals, rvLen);
        prof[yi] = rowVals[Math.floor(rvLen * 0.35)];
        valid[yi] = 1;
        validCount++;
      }
    }

    if (validCount < 6) return { y: null, conf: 0 };

    const profS = this.borderProfS;
    const validVals = this.ridgeValidBuf;
    let vvLen = 0;
    for (let i = 0; i < ny; i++) {
      const l = i > 0 ? prof[i - 1] : prof[i];
      const r = i + 1 < ny ? prof[i + 1] : prof[i];
      profS[i] = 0.22 * l + 0.56 * prof[i] + 0.22 * r;
      if (valid[i]) validVals[vvLen++] = profS[i];
    }
    insertionSortF32(validVals, vvLen);
    const bg = validVals[Math.min(vvLen - 1, Math.max(0, Math.round(0.30 * (vvLen - 1))))];

    let bestI = -1;
    let bestScore = -1;
    for (let i = 0; i < ny; i++) {
      if (!valid[i]) continue;
      const dy = Math.abs(-searchY + i);
      const sc = profS[i] - bg - 0.0008 * dy;
      if (sc > bestScore) {
        bestScore = sc;
        bestI = i;
      }
    }
    if (bestI < 0) return { y: null, conf: 0 };
    const prom = profS[bestI] - bg;
    if (prom < 0.065) return { y: null, conf: 0 };

    const sub = parabolicPeak(profS, bestI, ny);
    return { y: yPrior - searchY + sub, conf: clamp(prom / 0.22, 0.35, 1.0) };
  }

  /** Tilted median vertical divider ridge measurement along segment pTop -> pBot. */
  private measureTiltedDividerX(
    pTop: Pt2,
    pBot: Pt2,
    tStart: number,
    tEnd: number,
    searchX: number,
  ): { dx: number | null; conf: number } {
    const nSamp = 14;
    const baseXs: number[] = [];
    const yis: number[] = [];
    for (let i = 0; i < nSamp; i++) {
      const t = tStart + (i / (nSamp - 1)) * (tEnd - tStart);
      const yi = Math.round(pTop.y + t * (pBot.y - pTop.y));
      if (yi >= 1 && yi < RECT_H - 1) {
        baseXs.push(pTop.x + t * (pBot.x - pTop.x));
        yis.push(yi);
      }
    }
    if (yis.length < 5) return { dx: null, conf: 0 };

    const nx = 2 * searchX + 1;
    if (this.divProf.length < nx) {
      this.divProf = new Float32Array(nx);
      this.divValid = new Uint8Array(nx);
    }
    if (this.ridgeValidBuf.length < nx) {
      this.ridgeValidBuf = new Float32Array(nx);
    }
    if (this.smallSortBuf.length < yis.length) {
      this.smallSortBuf = new Float32Array(yis.length);
    }
    const prof = this.divProf;
    const valid = this.divValid;
    valid.fill(0, 0, nx);
    const colVals = this.smallSortBuf;
    const validVals = this.ridgeValidBuf;
    let vvLen = 0;

    for (let ci = 0; ci < nx; ci++) {
      const dx = -searchX + ci;
      let cvLen = 0;
      for (let k = 0; k < yis.length; k++) {
        const xi = Math.round(baseXs[k] + dx);
        if (xi < 1 || xi >= RECT_W - 1) continue;
        const idx = yis[k] * RECT_W + xi;
        if (this.skinMask[idx] === 0) {
          colVals[cvLen++] = this.darkness[idx];
        }
      }
      if (cvLen >= Math.max(4, Math.floor(0.55 * yis.length))) {
        insertionSortF32(colVals, cvLen);
        const med = colVals[cvLen >> 1];
        prof[ci] = med;
        valid[ci] = 1;
        validVals[vvLen++] = med;
      }
    }

    if (vvLen < 6) return { dx: null, conf: 0 };
    insertionSortF32(validVals, vvLen);
    const bg = validVals[Math.min(vvLen - 1, Math.max(0, Math.round(0.30 * (vvLen - 1))))];

    let bestI = -1;
    let bestScore = -1;
    for (let i = 0; i < nx; i++) {
      if (!valid[i]) continue;
      const sc = prof[i] - bg - 0.0012 * Math.abs(-searchX + i);
      if (sc > bestScore) {
        bestScore = sc;
        bestI = i;
      }
    }
    if (bestI < 0) return { dx: null, conf: 0 };
    const prom = prof[bestI] - bg;
    if (prom < 0.055) return { dx: null, conf: 0 };

    const sub = parabolicPeak(prof, bestI, nx);
    return { dx: -searchX + sub, conf: clamp(prom / 0.20, 0.35, 1.0) };
  }

  /** Stage 2: Build piecewise curved top/bottom rails + 16 independent white-key divider stations. */
  private buildPiecewiseRails(
    bkQuads: Array<Quad4 | null>,
    bkConfs: number[],
  ): { topPts: Pt2[]; botPts: Pt2[]; stConf: number[]; stOcc: boolean[] } {
    const nSt = NUM_WHITE_KEYS + 1; // 16
    const topPts: Pt2[] = new Array(nSt);
    const botPts: Pt2[] = new Array(nSt);
    const stConf = new Array<number>(nSt).fill(0);
    const stOcc = new Array<boolean>(nSt).fill(false);
    const isAnchor = new Array<boolean>(nSt).fill(false);
    const downVecs = new Map<number, Pt2>();
    const topSlopes = new Map<number, number>();
    const bkBotMids = new Map<number, Pt2>();
    const anchorJs: number[] = [];

    const hRatioInv = 1.0 / BLACK_TO_WHITE_H_RATIO;
    for (let bIdx = 0; bIdx < BLACK_SPECS.length; bIdx++) {
      const q = bkQuads[bIdx];
      if (!q) continue;
      const j = BLACK_SPECS[bIdx].stationJ;
      const tMid: Pt2 = { x: 0.5 * (q[0].x + q[1].x), y: 0.5 * (q[0].y + q[1].y) };
      const bMid: Pt2 = { x: 0.5 * (q[2].x + q[3].x), y: 0.5 * (q[2].y + q[3].y) };
      const dVec: Pt2 = { x: (bMid.x - tMid.x) * hRatioInv, y: (bMid.y - tMid.y) * hRatioInv };
      topPts[j] = tMid;
      botPts[j] = { x: tMid.x + dVec.x, y: tMid.y + dVec.y };
      stConf[j] = bkConfs[bIdx];
      isAnchor[j] = true;
      downVecs.set(j, dVec);
      topSlopes.set(j, (q[1].y - q[0].y) / Math.max(1, Math.abs(q[1].x - q[0].x)));
      bkBotMids.set(j, bMid);
      anchorJs.push(j);
    }

    const predictStation = (j: number): { t: Pt2; d: Pt2; sl: number } => {
      if (anchorJs.length === 0) {
        return {
          t: { x: RECT_X0 + j * RECT_WHITE_W, y: RECT_Y0 },
          d: { x: 0, y: RECT_WHITE_H },
          sl: 0,
        };
      }
      const leftA = anchorJs.filter((a) => a < j);
      const rightA = anchorJs.filter((a) => a > j);
      if (leftA.length > 0 && rightA.length > 0) {
        const jl = leftA[leftA.length - 1];
        const jr = rightA[0];
        const frac = (j - jl) / (jr - jl);
        let tPred: Pt2 = {
          x: (1 - frac) * topPts[jl].x + frac * topPts[jr].x,
          y: (1 - frac) * topPts[jl].y + frac * topPts[jr].y,
        };
        const dl = downVecs.get(jl)!;
        const dr = downVecs.get(jr)!;
        const dPred: Pt2 = {
          x: (1 - frac) * dl.x + frac * dr.x,
          y: (1 - frac) * dl.y + frac * dr.y,
        };
        // Tangent-intersection enhancement for sharp V-creases (e.g. between B3 and C4)
        if (leftA.length >= 2 && rightA.length >= 2) {
          const jl0 = leftA[leftA.length - 2];
          const jr1 = rightA[1];
          const vly = (topPts[jl].y - topPts[jl0].y) / (jl - jl0);
          const vry = (topPts[jr1].y - topPts[jr].y) / (jr1 - jr);
          const pLy = topPts[jl].y + vly * (j - jl);
          const pRy = topPts[jr].y + vry * (j - jr);
          if (Math.abs(pLy - pRy) < 10.0 && Math.abs(vly - vry) > 0.9) {
            tPred = { x: tPred.x, y: 0.5 * (pLy + pRy) };
          }
        }
        const sl = (topPts[jr].y - topPts[jl].y) / Math.max(1, Math.abs(topPts[jr].x - topPts[jl].x));
        return { t: tPred, d: dPred, sl };
      }

      if (rightA.length > 0) {
        if (rightA.length >= 2) {
          const j0 = rightA[0], j1 = rightA[1];
          const sx = (topPts[j1].x - topPts[j0].x) / (j1 - j0);
          const sy = (topPts[j1].y - topPts[j0].y) / (j1 - j0);
          const d0 = downVecs.get(j0)!, d1 = downVecs.get(j1)!;
          return {
            t: { x: topPts[j0].x + sx * (j - j0), y: topPts[j0].y + sy * (j - j0) },
            d: {
              x: d0.x + clamp(((d1.x - d0.x) / (j1 - j0)) * (j - j0), -12, 12),
              y: d0.y + clamp(((d1.y - d0.y) / (j1 - j0)) * (j - j0), -12, 12),
            },
            sl: sy / Math.max(1, Math.abs(sx)),
          };
        }
        const j0 = rightA[0];
        return {
          t: { x: topPts[j0].x + (j - j0) * RECT_WHITE_W, y: topPts[j0].y },
          d: { ...downVecs.get(j0)! },
          sl: topSlopes.get(j0) ?? 0,
        };
      }

      if (leftA.length >= 2) {
        const j0 = leftA[leftA.length - 2], j1 = leftA[leftA.length - 1];
        const sx = (topPts[j1].x - topPts[j0].x) / (j1 - j0);
        const sy = (topPts[j1].y - topPts[j0].y) / (j1 - j0);
        const d0 = downVecs.get(j0)!, d1 = downVecs.get(j1)!;
        return {
          t: { x: topPts[j1].x + sx * (j - j1), y: topPts[j1].y + sy * (j - j1) },
          d: {
            x: d1.x + clamp(((d1.x - d0.x) / (j1 - j0)) * (j - j1), -12, 12),
            y: d1.y + clamp(((d1.y - d0.y) / (j1 - j0)) * (j - j1), -12, 12),
          },
          sl: sy / Math.max(1, Math.abs(sx)),
        };
      }
      const j0 = leftA[leftA.length - 1];
      return {
        t: { x: topPts[j0].x + (j - j0) * RECT_WHITE_W, y: topPts[j0].y },
        d: { ...downVecs.get(j0)! },
        sl: topSlopes.get(j0) ?? 0,
      };
    };

    // Refine non-black-key top rail & upper vertical dividers
    for (let j = 0; j < nSt; j++) {
      if (isAnchor[j]) continue;
      const pred = predictStation(j);
      topPts[j] = { ...pred.t };
      botPts[j] = { x: pred.t.x + pred.d.x, y: pred.t.y + pred.d.y };
      downVecs.set(j, pred.d);

      const txI = clamp(Math.round(pred.t.x), 0, RECT_W - 1);
      const tyI = clamp(Math.round(pred.t.y), 0, RECT_H - 1);
      if (this.skinMask[tyI * RECT_W + txI] !== 0) {
        stOcc[j] = true;
        stConf[j] = 0.45;
        continue;
      }

      const clampSide = j === 0 ? 1 : j === nSt - 1 ? -1 : 0;
      const topM = this.measureHorizontalBorderY(pred.t.x, pred.t.y, pred.sl, 6, 9, clampSide);
      if (topM.y !== null && Math.abs(topM.y - pred.t.y) <= 6.5) {
        const dy = topM.y - pred.t.y;
        topPts[j].y = topM.y;
        botPts[j].y += dy;
        stConf[j] = Math.max(stConf[j], topM.conf);
      }

      if (!BLACK_BY_STATION.has(j)) {
        const divU = this.measureTiltedDividerX(topPts[j], botPts[j], 0.10, 0.56, 7);
        if (divU.dx !== null && Math.abs(divU.dx) <= 6.5) {
          topPts[j].x += divU.dx;
          botPts[j].x += divU.dx;
          stConf[j] = Math.max(stConf[j], divU.conf);
        }
      }
      if (stConf[j] < 0.30) stConf[j] = anchorJs.length >= 4 ? 0.55 : 0.35;
    }

    // Measure bottom rail y_bot[j] across all 16 stations
    const botYMeas = new Array<number>(nSt).fill(Number.NaN);
    const botYConf = new Array<number>(nSt).fill(0);
    const measJs: number[] = [];
    for (let j = 0; j < nSt; j++) {
      const clampSide = j === 0 ? 1 : j === nSt - 1 ? -1 : 0;
      const jl = Math.max(0, j - 1);
      const jr = Math.min(nSt - 1, j + 1);
      const slB = (botPts[jr].y - botPts[jl].y) / Math.max(1, Math.abs(botPts[jr].x - botPts[jl].x));
      const bm = this.measureHorizontalBorderY(botPts[j].x, botPts[j].y, slB, 7, 14, clampSide);
      if (bm.y !== null) {
        const hCand = bm.y - topPts[j].y;
        if (hCand >= 0.62 * RECT_WHITE_H && hCand <= 1.45 * RECT_WHITE_H) {
          botYMeas[j] = bm.y;
          botYConf[j] = bm.conf;
          measJs.push(j);
        }
      }
    }

    if (measJs.length >= 4) {
      // Reject isolated 1-station shadow/hand spikes (> 6.5px off neighbor interp AND > 6.0px off prior)
      for (let k = 0; k < measJs.length; k++) {
        const j = measJs[k];
        if (k > 0 && k < measJs.length - 1) {
          const jl = measJs[k - 1];
          const jr = measJs[k + 1];
          const t = (j - jl) / (jr - jl);
          const yInterp = (1 - t) * botYMeas[jl] + t * botYMeas[jr];
          const errNb = Math.abs(botYMeas[j] - yInterp);
          const errPr = Math.abs(botYMeas[j] - botPts[j].y);
          if (errNb > 6.5 && errPr > 6.0 && botYConf[j] < 0.78) {
            botYMeas[j] = Number.NaN;
            botYConf[j] = 0;
          }
        }
      }
      const validMeasJs = measJs.filter((j) => !Number.isNaN(botYMeas[j]));
      if (validMeasJs.length > 0) {
        const resB = validMeasJs.map((j) => botYMeas[j] - botPts[j].y);
        for (let j = 0; j < nSt; j++) {
          if (!Number.isNaN(botYMeas[j])) {
            const wM = botYConf[j] >= 0.55 ? 0.88 : 0.70;
            botPts[j].y = wM * botYMeas[j] + (1 - wM) * botPts[j].y;
            stConf[j] = Math.max(stConf[j], 0.5 * (stConf[j] + botYConf[j]));
          } else {
            // Linear interpolation of vertical residual from nearest measured stations
            let rInterp = resB[0];
            if (j >= validMeasJs[validMeasJs.length - 1]) {
              rInterp = resB[resB.length - 1];
            } else if (j > validMeasJs[0]) {
              for (let k = 0; k < validMeasJs.length - 1; k++) {
                if (j >= validMeasJs[k] && j <= validMeasJs[k + 1]) {
                  const f = (j - validMeasJs[k]) / (validMeasJs[k + 1] - validMeasJs[k]);
                  rInterp = (1 - f) * resB[k] + f * resB[k + 1];
                  break;
                }
              }
            }
            botPts[j].y += rInterp;
          }
        }
      }
    }

    // Measure lower white-key dividers x_bot[j] across all 16 stations
    for (let j = 0; j < nSt; j++) {
      const bkMid = bkBotMids.get(j);
      const pTop = bkMid ?? topPts[j];
      const t0 = bkMid ? 0.14 : 0.66;
      const t1 = bkMid ? 0.84 : 0.91;
      const divB = this.measureTiltedDividerX(pTop, botPts[j], t0, t1, 7);
      if (divB.dx !== null && Math.abs(divB.dx) <= 6.5) {
        botPts[j].x += bkMid ? clamp(divB.dx * 1.45, -7.5, 7.5) : divB.dx;
        stConf[j] = Math.max(stConf[j], divB.conf);
      }
    }

    // Suppress isolated 1-station horizontal divider spikes in botPts[j].x - topPts[j].x
    const leanLim = 3.8;
    const leanX = new Array<number>(nSt);
    const leanClean = new Array<number>(nSt);
    for (let j = 0; j < nSt; j++) {
      leanX[j] = botPts[j].x - topPts[j].x;
      leanClean[j] = leanX[j];
    }
    for (let j = 1; j < nSt - 1; j++) {
      const leanRef = 0.5 * (leanX[j - 1] + leanX[j + 1]);
      const errLx = leanX[j] - leanRef;
      if (Math.abs(errLx) > leanLim) {
        const sgn = errLx >= 0 ? 1 : -1;
        leanClean[j] = leanRef + sgn * (leanLim + 0.2 * (Math.abs(errLx) - leanLim));
      }
    }
    for (let j = 1; j < nSt - 1; j++) {
      botPts[j].x = topPts[j].x + leanClean[j];
    }

    // 2-pass crease-preserving tangent-extrapolated Huber rail spike filter
    const smoothRailY = (pts: Pt2[], delta: number): void => {
      for (let pass = 0; pass < 2; pass++) {
        const prevY = pts.map((p) => p.y);
        // Clamp outer endpoints (j=0 and j=15) first so corner spikes cannot pull j=1 or j=14
        const y0Ext = 2 * prevY[1] - prevY[2];
        const e0 = prevY[0] - y0Ext;
        if (Math.abs(e0) > delta * 1.15) {
          const clamped0 = y0Ext + Math.sign(e0) * (delta * 1.15 + 0.2 * (Math.abs(e0) - delta * 1.15));
          pts[0].y = clamped0;
          prevY[0] = clamped0;
        }
        const y15Ext = 2 * prevY[nSt - 2] - prevY[nSt - 3];
        const e15 = prevY[nSt - 1] - y15Ext;
        if (Math.abs(e15) > delta * 1.15) {
          const clamped15 =
            y15Ext + Math.sign(e15) * (delta * 1.15 + 0.2 * (Math.abs(e15) - delta * 1.15));
          pts[nSt - 1].y = clamped15;
          prevY[nSt - 1] = clamped15;
        }
        for (let j = 1; j < nSt - 1; j++) {
          let yRef = 0.5 * (prevY[j - 1] + prevY[j + 1]);
          if (j >= 2 && j <= nSt - 3) {
            const yL = 2 * prevY[j - 1] - prevY[j - 2];
            const yR = 2 * prevY[j + 1] - prevY[j + 2];
            if (Math.abs(yL - yR) <= 4.8) yRef = 0.5 * (yL + yR);
          }
          const err = prevY[j] - yRef;
          const lim = delta * (isAnchor[j] ? 1.25 : 0.85);
          if (Math.abs(err) > lim) {
            const sgn = err >= 0 ? 1 : -1;
            pts[j].y = yRef + sgn * (lim + 0.18 * (Math.abs(err) - lim));
          }
        }
      }
    };

    smoothRailY(topPts, 2.0);
    smoothRailY(botPts, 2.3);

    // Strictly increasing x ordering along rails
    const minGap = 0.42 * RECT_WHITE_W;
    for (const arr of [topPts, botPts]) {
      for (let j = 1; j < nSt; j++) {
        if (arr[j].x < arr[j - 1].x + minGap) {
          arr[j].x = arr[j - 1].x + minGap;
        }
      }
    }

    return { topPts, botPts, stConf, stOcc };
  }

  /** Strict comb-validated 3-2-3-2 black-key connected-component fallback when H_normToCam is null. */
  private estimateFallbackHomography(
    rgba: Uint8ClampedArray,
    width: number,
    height: number,
  ): Mat3 | null {
    const scale = width > 320 ? 320 / width : 1.0;
    const sw = Math.max(80, Math.round(width * scale));
    const sh = Math.max(60, Math.round(height * scale));
    this.ensureFbScratch(sw, sh);
    const gray = this.fbGray;
    downscaleRgbaToGray(rgba, width, height, sw, sh, gray);

    // Fast integral-image adaptive dark bar extraction
    const sat = this.fbSat;
    const sw1 = sw + 1;
    sat.fill(0, 0, sw1);
    for (let y = 0; y < sh; y++) {
      let rs = 0;
      const gOff = y * sw;
      const sOff = (y + 1) * sw1;
      const sPrv = y * sw1;
      sat[sOff] = 0;
      for (let x = 0; x < sw; x++) {
        rs += gray[gOff + x];
        sat[sOff + x + 1] = sat[sPrv + x + 1] + rs;
      }
    }

    const rad = Math.max(10, Math.round(0.045 * sw));
    const bin = this.fbBin;
    for (let y = 0; y < sh; y++) {
      const y0 = y - rad < 0 ? 0 : y - rad;
      const y1 = y + rad >= sh ? sh - 1 : y + rad;
      const sT = y0 * sw1;
      const sB = (y1 + 1) * sw1;
      const off = y * sw;
      for (let x = 0; x < sw; x++) {
        const x0 = x - rad < 0 ? 0 : x - rad;
        const x1 = x + rad >= sw ? sw - 1 : x + rad;
        const mean = (sat[sB + x1 + 1] - sat[sB + x0] - sat[sT + x1 + 1] + sat[sT + x0]) /
          ((x1 - x0 + 1) * (y1 - y0 + 1));
        const g = gray[off + x];
        bin[off + x] = mean >= 85 && mean - g >= Math.max(38, 0.34 * mean) ? 1 : 0;
      }
    }

    // Fast 3x3 morphological open detaches thin borders/dividers from black-key bars
    const binE = this.fbBinE;
    const binClean = this.fbBinClean;
    binE.fill(0);
    binClean.fill(0);
    for (let y = 1; y < sh - 1; y++) {
      const off = y * sw;
      for (let x = 1; x < sw - 1; x++) {
        binE[off + x] =
          bin[off - sw + x] & bin[off + x - 1] & bin[off + x] & bin[off + x + 1] & bin[off + sw + x];
      }
    }
    for (let y = 1; y < sh - 1; y++) {
      const off = y * sw;
      for (let x = 1; x < sw - 1; x++) {
        binClean[off + x] =
          binE[off - sw + x] | binE[off + x - 1] | binE[off + x] | binE[off + x + 1] | binE[off + sw + x];
      }
    }

    interface BarCand {
      cx: number;
      cy: number;
      shortS: number;
      longS: number;
      theta: number;
      vx: number;
      vy: number;
      endA: Pt2;
      endB: Pt2;
    }
    const vis = this.fbVis;
    vis.fill(0);
    const q = this.fbQueue;
    const frameArea = sw * sh;
    const cands: BarCand[] = [];

    for (let y = 1; y < sh - 1; y++) {
      for (let x = 1; x < sw - 1; x++) {
        const i0 = y * sw + x;
        if (!binClean[i0] || vis[i0]) continue;
        let head = 0, tail = 0;
        q[tail++] = i0;
        vis[i0] = 1;
        let sumX = 0, sumY = 0, sumXX = 0, sumYY = 0, sumXY = 0;
        while (head < tail) {
          const cur = q[head++];
          const cy = (cur / sw) | 0;
          const cx = cur - cy * sw;
          sumX += cx; sumY += cy;
          sumXX += cx * cx; sumYY += cy * cy; sumXY += cx * cy;
          if (cx > 0 && binClean[cur - 1] && !vis[cur - 1]) { vis[cur - 1] = 1; q[tail++] = cur - 1; }
          if (cx + 1 < sw && binClean[cur + 1] && !vis[cur + 1]) { vis[cur + 1] = 1; q[tail++] = cur + 1; }
          if (cy > 0 && binClean[cur - sw] && !vis[cur - sw]) { vis[cur - sw] = 1; q[tail++] = cur - sw; }
          if (cy + 1 < sh && binClean[cur + sw] && !vis[cur + sw]) { vis[cur + sw] = 1; q[tail++] = cur + sw; }
        }
        const area = tail;
        if (area < 0.00045 * frameArea || area > 0.032 * frameArea) continue;
        const mx = sumX / area;
        const my = sumY / area;
        const cxx = sumXX / area - mx * mx;
        const cyy = sumYY / area - my * my;
        const cxy = sumXY / area - mx * my;
        const disc = Math.hypot(cxx - cyy, 2 * cxy);
        const lam1 = 0.5 * (cxx + cyy + disc);
        let vx = Math.abs(cxy) > 1e-6 ? lam1 - cyy : cxx >= cyy ? 1 : 0;
        let vy = Math.abs(cxy) > 1e-6 ? cxy : cxx >= cyy ? 0 : 1;
        const nrm = Math.hypot(vx, vy) || 1;
        vx /= nrm; vy /= nrm;
        if (vy < 0 || (Math.abs(vy) < 1e-6 && vx < 0)) { vx = -vx; vy = -vy; }
        const ux = -vy;
        const uy = vx;

        let uMin = Infinity, uMax = -Infinity, vMin = Infinity, vMax = -Infinity;
        for (let qi = 0; qi < tail; qi++) {
          const cur = q[qi];
          const py = ((cur / sw) | 0) - my;
          const px = cur - ((cur / sw) | 0) * sw - mx;
          const pu = px * ux + py * uy;
          const pv = px * vx + py * vy;
          if (pu < uMin) uMin = pu; if (pu > uMax) uMax = pu;
          if (pv < vMin) vMin = pv; if (pv > vMax) vMax = pv;
        }
        const shortS = uMax - uMin + 1;
        const longS = vMax - vMin + 1;
        if (shortS < 2.8 || longS < 10.0) continue;
        const aspect = longS / shortS;
        if (aspect < 2.5 || aspect > 9.2) continue;
        if (area / (shortS * longS) < 0.72) continue;

        // Flanking white-paper contrast check on both sides of candidate bar
        const sideOff = 0.85 * shortS;
        const lx = clamp(Math.round(mx - sideOff * ux), 0, sw - 1);
        const ly = clamp(Math.round(my - sideOff * uy), 0, sh - 1);
        const rx = clamp(Math.round(mx + sideOff * ux), 0, sw - 1);
        const ry = clamp(Math.round(my + sideOff * uy), 0, sh - 1);
        const ci = clamp(Math.round(mx), 0, sw - 1);
        const ri = clamp(Math.round(my), 0, sh - 1);
        const flankG = 0.5 * (gray[ly * sw + lx] + gray[ry * sw + rx]);
        const inkG = gray[ri * sw + ci];
        if (flankG < 90 || flankG - inkG < 48) continue;

        cands.push({
          cx: mx,
          cy: my,
          shortS,
          longS,
          theta: Math.atan2(vy, vx),
          vx,
          vy,
          endA: { x: mx + vMin * vx, y: my + vMin * vy },
          endB: { x: mx + vMax * vx, y: my + vMax * vy },
        });
      }
    }

    if (cands.length < 6) return null;

    // Largest consistent orientation + size + band cluster
    let bestCluster: BarCand[] = [];
    for (const seed of cands) {
      const cl: BarCand[] = [];
      for (const c of cands) {
        let dth = Math.abs(c.theta - seed.theta);
        dth = Math.min(dth, Math.PI - dth);
        if (dth > (18 * Math.PI) / 180) continue;
        if (c.longS < 0.68 * seed.longS || c.longS > 1.42 * seed.longS) continue;
        if (c.shortS < 0.62 * seed.shortS || c.shortS > 1.52 * seed.shortS) continue;
        const along = Math.abs((c.cx - seed.cx) * seed.vx + (c.cy - seed.cy) * seed.vy);
        if (along > 0.58 * seed.longS) continue;
        cl.push(c);
      }
      if (cl.length > bestCluster.length) bestCluster = cl;
    }
    if (bestCluster.length < 6) return null;

    let mvx = 0, mvy = 0;
    for (const c of bestCluster) { mvx += c.vx; mvy += c.vy; }
    const mn = Math.hypot(mvx, mvy) || 1;
    mvx /= mn; mvy /= mn;
    let uax = mvy, uay = -mvx;
    if (uax * mvy - uay * mvx < 0) { uax = -uax; uay = -uay; }

    let projs = bestCluster
      .map((c) => {
        const pu = c.cx * uax + c.cy * uay;
        const dot = (c.endB.x - c.endA.x) * mvx + (c.endB.y - c.endA.y) * mvy;
        return {
          pu,
          ea: dot >= 0 ? c.endA : c.endB,
          eb: dot >= 0 ? c.endB : c.endA,
          shortS: c.shortS,
          longS: c.longS,
        };
      });
    if (projs.length > 16) {
      projs.sort((a, b) => b.longS - a.longS);
      projs = projs.slice(0, 16);
    }
    projs.sort((a, b) => a.pu - b.pu);

    const targetMask = FB_TARGET_MASK;
    const gapMask = FB_GAP_MASK;
    const stPairs = FB_ST_PAIRS;

    let bestScore = -1;
    let bestCount = 0;
    let bestFlip = false;
    let bestOrd = projs;
    const matchIdx = this.fbMatchIdx;
    const bestIdx = this.fbBestIdx;
    const medBw = medianOf(projs.map((p) => p.shortS));
    const wwMin = (medBw / BLACK_TO_WHITE_W_RATIO) * 0.72;
    const wwMax = (medBw / BLACK_TO_WHITE_W_RATIO) * 1.48;

    for (const flip of [false, true]) {
      const ord = flip ? projs.slice().reverse() : projs;
      const xs = ord.map((p) => (flip ? -p.pu : p.pu));
      const nb = xs.length;
      for (let i = 0; i < nb - 1; i++) {
        for (let k = i + 1; k < nb; k++) {
          const dxPx = xs[k] - xs[i];
          if (dxPx < wwMin * 4.5) continue;
          for (let pi = 0; pi < stPairs.length; pi++) {
            const [tiSt, ds] = stPairs[pi];
            const ww = dxPx / ds;
            if (ww < wwMin || ww > wwMax) continue;
            const x0 = xs[i] - tiSt * ww;
            const invWw = 1.0 / ww;
            let used = 0;
            let mCnt = 0;
            let mMin = 99;
            let mMax = -1;
            let nL = 0;
            let nR = 0;
            let errSum = 0;
            let gapHit = false;
            for (let bi = 0; bi < nb; bi++) {
              if (mCnt + (nb - bi) < 6) break;
              const sEst = (xs[bi] - x0) * invWw;
              if (sEst < 0.5 || sEst > 13.5) continue;
              const sInt = Math.floor(sEst + 0.5);
              const err = Math.abs(sEst - sInt);
              const bit = 1 << sInt;
              if ((gapMask & bit) !== 0 && err <= 0.28) {
                gapHit = true;
                break;
              }
              if (err <= 0.22 && (targetMask & bit) !== 0 && (used & bit) === 0) {
                used |= bit;
                matchIdx[mCnt * 2] = sInt;
                matchIdx[mCnt * 2 + 1] = bi;
                mCnt++;
                if (sInt < mMin) mMin = sInt;
                if (sInt > mMax) mMax = sInt;
                if (sInt <= 6) nL++;
                else if (sInt >= 8) nR++;
                errSum += err;
              }
            }
            if (gapHit || mCnt < 6 || mMax - mMin < 7 || nL < 2 || nR < 2) continue;
            const meanErr = errSum / mCnt;
            if (meanErr > 0.16) continue;
            const sc = mCnt * 3.0 + 0.25 * (mMax - mMin) - 3.5 * meanErr;
            if (sc > bestScore) {
              bestScore = sc;
              bestCount = mCnt;
              bestFlip = flip;
              bestOrd = ord;
              for (let mi = 0; mi < mCnt * 2; mi++) {
                bestIdx[mi] = matchIdx[mi];
              }
            }
          }
        }
      }
    }

    if (bestCount < 6) return null;
    const bestPairs: Array<{ st: number; top: Pt2; bot: Pt2 }> = [];
    for (let mi = 0; mi < bestCount; mi++) {
      const st = bestIdx[mi * 2];
      const bi = bestIdx[mi * 2 + 1];
      bestPairs.push({
        st,
        top: bestFlip ? bestOrd[bi].eb : bestOrd[bi].ea,
        bot: bestFlip ? bestOrd[bi].ea : bestOrd[bi].eb,
      });
    }
    const invSx = width / sw;
    const invSy = height / sh;
    const srcUv: Pt2[] = [];
    const dstPx: Pt2[] = [];
    for (const p of bestPairs) {
      const uc = PIANO_U0 + p.st * WHITE_W_U;
      srcUv.push({ x: uc, y: PIANO_V0 });
      dstPx.push({ x: p.top.x * invSx, y: p.top.y * invSy });
      srcUv.push({ x: uc, y: BLACK_V1 });
      dstPx.push({ x: p.bot.x * invSx, y: p.bot.y * invSy });
    }
    const ransac = computeHomographyRansac(srcUv, dstPx, 5.5, 32);
    if (!ransac || ransac.inliers < 10) return null;
    const H = ransac.H;

    // Cheirality + projective-depth ratio guard on projected keyboard corners
    const kbdUv: Quad4 = [
      { x: PIANO_U0, y: PIANO_V0 },
      { x: PIANO_U1, y: PIANO_V0 },
      { x: PIANO_U1, y: PIANO_V1 },
      { x: PIANO_U0, y: PIANO_V1 },
    ];
    let minW = Infinity;
    let maxW = -Infinity;
    for (let i = 0; i < 4; i++) {
      const wVal = H[6] * kbdUv[i].x + H[7] * kbdUv[i].y + H[8];
      if (!Number.isFinite(wVal)) return null;
      if (wVal < minW) minW = wVal;
      if (wVal > maxW) maxW = wVal;
    }
    if (minW <= 1e-4 || minW / Math.max(maxW, 1e-6) < 0.28) return null;

    // Validate projected keyboard convexity, frame bounds, and 132x89 comb correlation!
    const kbdPx: Quad4 = [
      applyHomography(H, PIANO_U0, PIANO_V0),
      applyHomography(H, PIANO_U1, PIANO_V0),
      applyHomography(H, PIANO_U1, PIANO_V1),
      applyHomography(H, PIANO_U0, PIANO_V1),
    ];
    if (!isStrictlyConvexQuad(kbdPx, 4500)) return null;
    const minX = Math.min(kbdPx[0].x, kbdPx[1].x, kbdPx[2].x, kbdPx[3].x);
    const maxX = Math.max(kbdPx[0].x, kbdPx[1].x, kbdPx[2].x, kbdPx[3].x);
    const minY = Math.min(kbdPx[0].y, kbdPx[1].y, kbdPx[2].y, kbdPx[3].y);
    const maxY = Math.max(kbdPx[0].y, kbdPx[1].y, kbdPx[2].y, kbdPx[3].y);
    if (minX < -0.25 * width || maxX > 1.25 * width || minY < -0.25 * height || maxY > 1.25 * height) {
      return null;
    }
    const avgW = 0.5 * (hypotPt(kbdPx[0], kbdPx[1]) + hypotPt(kbdPx[3], kbdPx[2]));
    const avgH = 0.5 * (hypotPt(kbdPx[0], kbdPx[3]) + hypotPt(kbdPx[1], kbdPx[2]));
    const asp = avgW / Math.max(1, avgH);
    if (avgW < 110 || avgH < 40 || asp < 1.05 || asp > 4.6) return null;

    // Strict 132x89 comb correlation check so faces/blinds/rooms NEVER pass!
    const H_combToCam = mul3x3(H, S_COMB_RECT_TO_NORM);
    const { gray: combG } = warpPerspectiveGray(
      rgba,
      width,
      height,
      H_combToCam,
      COMB_W,
      COMB_H,
      this.fbCombGray,
    );
    const comb = scoreComb132x89(combG);
    if (comb.score < 0.52 || comb.contrast < 48 || comb.flipped) return null;

    return H;
  }

  private buildHeldOrNoneResult(t0: number): ClientKeysResult {
    this.holdFrames++;
    const ms = Math.round((performance.now() - t0) * 1000) / 1000;
    if (this.prevResult && this.holdFrames <= 6) {
      const decay = Math.max(0.35, Math.pow(0.93, this.holdFrames));
      const keys: TrackedKeyPolygon[] = [];
      const keysByMidi = new Map<number, TrackedKeyPolygon>();
      let locked = 0;
      for (const k of this.prevResult.keys) {
        const conf = Math.round(k.confidence * decay * 10000) / 10000;
        if (conf >= 0.40) locked++;
        const hk: TrackedKeyPolygon = {
          midi: k.midi,
          noteName: k.noteName,
          isBlack: k.isBlack,
          quadNorm: k.quadNorm.map(([x, y]) => [x, y] as [number, number]),
          confidence: conf,
          occluded: true,
          deviationPx: k.deviationPx,
        };
        keys.push(hk);
        keysByMidi.set(hk.midi, hk);
      }
      return {
        keysLocked: locked,
        totalKeys: 25,
        bendRmsPx: this.prevResult.bendRmsPx,
        bendMaxPx: this.prevResult.bendMaxPx,
        isBent: this.prevResult.isBent,
        sourceMode: 'held',
        processingMs: ms,
        keys,
        keysByMidi,
        H_normToCam: null,
      };
    }

    this.prevResult = null;
    this.prevQuadsPx.clear();
    this.prevUnoccludedPx.clear();
    return {
      keysLocked: 0,
      totalKeys: 25,
      bendRmsPx: 0,
      bendMaxPx: 0,
      isBent: false,
      sourceMode: 'none',
      processingMs: ms,
      keys: [],
      keysByMidi: new Map(),
      H_normToCam: null,
    };
  }

  public update(
    rgba: Uint8ClampedArray,
    width: number,
    height: number,
    H_normToCam: Mat3 | null,
  ): ClientKeysResult {
    const t0 = performance.now();
    if (
      !rgba ||
      !Number.isFinite(width) ||
      !Number.isFinite(height) ||
      width <= 0 ||
      height <= 0 ||
      rgba.length < width * height * 4
    ) {
      return this.buildHeldOrNoneResult(t0);
    }

    if (this.lastW !== width || this.lastH !== height) {
      this.reset();
      this.lastW = width;
      this.lastH = height;
    }

    let sourceMode: 'homography_refined' | 'contour_fallback' = 'homography_refined';
    let H_use: Mat3 | null =
      H_normToCam && H_normToCam.length === 9 && invert3x3(H_normToCam) ? H_normToCam : null;
    if (!H_use) {
      if (this.fallbackCooldown > 0) {
        this.fallbackCooldown--;
        return this.buildHeldOrNoneResult(t0);
      }
      const H_fb = this.estimateFallbackHomography(rgba, width, height);
      if (!H_fb) {
        this.fallbackCooldown = 2;
        return this.buildHeldOrNoneResult(t0);
      }
      H_use = H_fb;
      sourceMode = 'contour_fallback';
    } else {
      this.fallbackCooldown = 0;
    }

    const H_rectToCam = mul3x3(H_use, S_RECT_TO_NORM);

    // 1. Warp padded sheet into 384x256 rectified buffer + darkness + skin mask
    warpPerspectiveGray(
      rgba,
      width,
      height,
      H_rectToCam,
      RECT_W,
      RECT_H,
      this.rectGray,
      this.rectRgba,
    );
    this.computeNormalizedDarkness();
    this.computeSkinMask();

    // 2. Stage 1: Detect all 10 black keys independently (2-pass with neighbor rescue)
    const bkQuads: Array<Quad4 | null> = new Array(BLACK_SPECS.length).fill(null);
    const bkConfs = new Array<number>(BLACK_SPECS.length).fill(0);
    const bkOcc = new Array<boolean>(BLACK_SPECS.length).fill(false);
    const claimed: Pt2[] = [];

    const cyCanon = 0.5 * (RECT_Y0 + RECT_BLACK_Y1);
    const padX = 0.46 * RECT_WHITE_W;
    const padY = 0.50 * RECT_BLACK_H;

    for (let bi = 0; bi < BLACK_SPECS.length; bi++) {
      const cxC = RECT_X0 + BLACK_SPECS[bi].stationJ * RECT_WHITE_W;
      const d = this.detectSingleBlackKey(cxC, cyCanon, padX, padY, claimed);
      bkQuads[bi] = d.quad;
      bkConfs[bi] = d.conf;
      bkOcc[bi] = d.occluded;
      if (d.quad) {
        claimed.push({
          x: 0.25 * (d.quad[0].x + d.quad[1].x + d.quad[2].x + d.quad[3].x),
          y: 0.25 * (d.quad[0].y + d.quad[1].y + d.quad[2].y + d.quad[3].y),
        });
      }
    }

    // Pass 2: neighbor-extrapolated rescue for extreme corner bends
    const detIdx: number[] = [];
    for (let bi = 0; bi < BLACK_SPECS.length; bi++) {
      if (bkQuads[bi]) detIdx.push(bi);
    }
    if (detIdx.length >= 2 && detIdx.length < BLACK_SPECS.length) {
      for (let bi = 0; bi < BLACK_SPECS.length; bi++) {
        if (bkQuads[bi] || bkOcc[bi]) continue;
        const stJ = BLACK_SPECS[bi].stationJ;
        const near = detIdx
          .slice()
          .sort((a, b) => Math.abs(BLACK_SPECS[a].stationJ - stJ) - Math.abs(BLACK_SPECS[b].stationJ - stJ))
          .slice(0, 2);
        const q0 = bkQuads[near[0]]!;
        const q1 = bkQuads[near[1]]!;
        const s0 = BLACK_SPECS[near[0]].stationJ;
        const s1 = BLACK_SPECS[near[1]].stationJ;
        const c0x = 0.25 * (q0[0].x + q0[1].x + q0[2].x + q0[3].x);
        const c0y = 0.25 * (q0[0].y + q0[1].y + q0[2].y + q0[3].y);
        const c1x = 0.25 * (q1[0].x + q1[1].x + q1[2].x + q1[3].x);
        const c1y = 0.25 * (q1[0].y + q1[1].y + q1[2].y + q1[3].y);
        const f = s1 !== s0 ? (stJ - s0) / (s1 - s0) : 0;
        const d = this.detectSingleBlackKey(
          c0x + f * (c1x - c0x),
          c0y + f * (c1y - c0y),
          0.42 * RECT_WHITE_W,
          0.35 * RECT_BLACK_H,
          claimed,
        );
        if (d.quad) {
          bkQuads[bi] = d.quad;
          bkConfs[bi] = d.conf;
          detIdx.push(bi);
          claimed.push({
            x: 0.25 * (d.quad[0].x + d.quad[1].x + d.quad[2].x + d.quad[3].x),
            y: 0.25 * (d.quad[0].y + d.quad[1].y + d.quad[2].y + d.quad[3].y),
          });
        } else if (d.occluded) {
          bkOcc[bi] = true;
        }
      }
    }

    // Enforce monotonic left-to-right centers across detected black keys (prevents crossed quads)
    let lastBi = -1;
    for (let bi = 0; bi < BLACK_SPECS.length; bi++) {
      const qr = bkQuads[bi];
      if (!qr) continue;
      if (lastBi >= 0) {
        const ql = bkQuads[lastBi]!;
        const cxl = 0.25 * (ql[0].x + ql[1].x + ql[2].x + ql[3].x);
        const cxr = 0.25 * (qr[0].x + qr[1].x + qr[2].x + qr[3].x);
        if (cxr <= cxl + 3.0) {
          if (bkConfs[lastBi] < bkConfs[bi]) {
            bkQuads[lastBi] = null;
            bkConfs[lastBi] = 0;
            lastBi = bi;
          } else {
            bkQuads[bi] = null;
            bkConfs[bi] = 0;
          }
          continue;
        }
      }
      lastBi = bi;
    }

    // Strict post-rectification gate (blocks rooms/faces on both contour_fallback and stale homography_refined)
    const nBkDetected = bkQuads.filter((q) => q !== null).length;
    if (nBkDetected === 0 || ((!this.prevResult || this.prevResult.keysLocked < 16) && nBkDetected < 3)) {
      return this.buildHeldOrNoneResult(t0);
    }
    if (sourceMode === 'contour_fallback') {
      const nLeft = bkQuads.slice(0, 5).filter((q) => q !== null).length;
      const nRight = bkQuads.slice(5).filter((q) => q !== null).length;
      if (nBkDetected < 6 || nLeft < 2 || nRight < 2) {
        this.fallbackCooldown = 2;
        return this.buildHeldOrNoneResult(t0);
      }
      // Consistent black-key dimensions & smooth top-rail progression
      const bkWidths: number[] = [];
      const bkHeights: number[] = [];
      const bkTopYs: Array<[number, number]> = [];
      for (let bi = 0; bi < BLACK_SPECS.length; bi++) {
        const q = bkQuads[bi];
        if (!q) continue;
        bkWidths.push(0.5 * (hypotPt(q[0], q[1]) + hypotPt(q[3], q[2])));
        bkHeights.push(0.5 * (hypotPt(q[0], q[3]) + hypotPt(q[1], q[2])));
        bkTopYs.push([BLACK_SPECS[bi].stationJ, 0.5 * (q[0].y + q[1].y)]);
      }
      const medW = medianOf(bkWidths);
      const medH = medianOf(bkHeights);
      if (medW < 5.5 || medH < 26.0) {
        this.fallbackCooldown = 2;
        return this.buildHeldOrNoneResult(t0);
      }
      const stdW = Math.sqrt(bkWidths.reduce((s, v) => s + (v - medW) * (v - medW), 0) / bkWidths.length);
      const stdH = Math.sqrt(bkHeights.reduce((s, v) => s + (v - medH) * (v - medH), 0) / bkHeights.length);
      if (stdW / medW > 0.25 || stdH / medH > 0.25) {
        this.fallbackCooldown = 2;
        return this.buildHeldOrNoneResult(t0);
      }
      for (let i = 0; i < bkTopYs.length - 1; i++) {
        const ds = Math.max(1, bkTopYs[i + 1][0] - bkTopYs[i][0]);
        if (Math.abs(bkTopYs[i + 1][1] - bkTopYs[i][1]) / ds > 13.0) {
          this.fallbackCooldown = 2;
          return this.buildHeldOrNoneResult(t0);
        }
      }
      // Skin ratio check inside keyboard box (< 15%)
      let skinCnt = 0;
      const kx0 = Math.max(0, Math.round(RECT_X0));
      const kx1 = Math.min(RECT_W, Math.round(RECT_X1));
      const ky0 = Math.max(0, Math.round(RECT_Y0));
      const ky1 = Math.min(RECT_H, Math.round(RECT_Y1));
      for (let y = ky0; y < ky1; y++) {
        const off = y * RECT_W;
        for (let x = kx0; x < kx1; x++) {
          if (this.skinMask[off + x] !== 0) skinCnt++;
        }
      }
      if (skinCnt / Math.max(1, (kx1 - kx0) * (ky1 - ky0)) >= 0.15) {
        this.fallbackCooldown = 2;
        return this.buildHeldOrNoneResult(t0);
      }
    }

    // 3. Stage 2: Piecewise curved rails + 16 independent white-key stations
    const { topPts, botPts, stConf, stOcc } = this.buildPiecewiseRails(bkQuads, bkConfs);

    // 4. Flat-plane prior quads & raw detected quads projected back to camera pixels
    const priorQuadsPx = new Map<number, Quad4>();
    const rawQuadsPx = new Map<number, Quad4 | null>();
    const rawConfs = new Map<number, number>();
    const rawOcc = new Map<number, boolean>();

    const projQuad = (q: Quad4, H: Mat3): Quad4 => [
      applyHomography(H, q[0].x, q[0].y),
      applyHomography(H, q[1].x, q[1].y),
      applyHomography(H, q[2].x, q[2].y),
      applyHomography(H, q[3].x, q[3].y),
    ];

    for (let midi = 53; midi <= 77; midi++) {
      priorQuadsPx.set(midi, projQuad(CANONICAL_KEY_QUADS_NORM.get(midi)!, H_use));
    }

    for (let bi = 0; bi < BLACK_SPECS.length; bi++) {
      const midi = BLACK_SPECS[bi].midi;
      const qR = bkQuads[bi];
      rawOcc.set(midi, bkOcc[bi]);
      if (qR) {
        rawQuadsPx.set(midi, projQuad(qR, H_rectToCam));
        rawConfs.set(midi, bkConfs[bi]);
      } else {
        rawQuadsPx.set(midi, null);
        rawConfs.set(midi, 0);
      }
    }

    for (const w of WHITE_SPECS) {
      const i = w.whiteIndex;
      const qW: Quad4 = [topPts[i], topPts[i + 1], botPts[i + 1], botPts[i]];
      const cxLow = clamp(
        Math.round(0.5 * (0.35 * qW[0].x + 0.65 * qW[3].x + 0.35 * qW[1].x + 0.65 * qW[2].x)),
        0,
        RECT_W - 1,
      );
      const cyLow = clamp(
        Math.round(0.5 * (0.35 * qW[0].y + 0.65 * qW[3].y + 0.35 * qW[1].y + 0.65 * qW[2].y)),
        0,
        RECT_H - 1,
      );
      const wSkin = this.skinMask[cyLow * RECT_W + cxLow] !== 0 || (stOcc[i] && stOcc[i + 1]);
      const cW = 0.5 * (stConf[i] + stConf[i + 1]);
      rawOcc.set(w.midi, wSkin);
      if (nBkDetected >= 2) {
        rawQuadsPx.set(w.midi, projQuad(qW, H_rectToCam));
        rawConfs.set(w.midi, wSkin ? Math.max(0.35, cW * 0.7) : cW);
      } else {
        rawQuadsPx.set(w.midi, null);
        rawConfs.set(w.midi, 0);
      }
    }

    if (sourceMode === 'contour_fallback') {
      let maxDev = 0;
      let hasAnyQuad = false;
      for (let m = 53; m <= 77; m++) {
        const q = rawQuadsPx.get(m);
        if (!q) continue;
        hasAnyQuad = true;
        if (!isStrictlyConvexQuad(q, 20)) {
          this.fallbackCooldown = 2;
          return this.buildHeldOrNoneResult(t0);
        }
        for (let i = 0; i < 4; i++) {
          if (
            q[i].x < -0.20 * width ||
            q[i].x > 1.20 * width ||
            q[i].y < -0.20 * height ||
            q[i].y > 1.20 * height
          ) {
            this.fallbackCooldown = 2;
            return this.buildHeldOrNoneResult(t0);
          }
        }
        const d = quadRmsError(q, priorQuadsPx.get(m)!);
        if (d > maxDev) maxDev = d;
      }
      if (!hasAnyQuad || maxDev > 45.0) {
        this.fallbackCooldown = 2;
        return this.buildHeldOrNoneResult(t0);
      }
    }

    // 5. Stage 3: IDW Occlusion Recovery + Fast Temporal Smoothing (deadzone=0.40, alpha=0.58..0.95, snap>45)
    const anchors: Array<{ c: Pt2; dev: Pt2; mot: Pt2 | null }> = [];
    for (let m = 53; m <= 77; m++) {
      const q = rawQuadsPx.get(m);
      if (!q || rawOcc.get(m) || (rawConfs.get(m) ?? 0) < 0.45) continue;
      const pr = priorQuadsPx.get(m)!;
      const cPr: Pt2 = {
        x: 0.25 * (pr[0].x + pr[1].x + pr[2].x + pr[3].x),
        y: 0.25 * (pr[0].y + pr[1].y + pr[2].y + pr[3].y),
      };
      const cQ: Pt2 = {
        x: 0.25 * (q[0].x + q[1].x + q[2].x + q[3].x),
        y: 0.25 * (q[0].y + q[1].y + q[2].y + q[3].y),
      };
      const prevU = this.prevUnoccludedPx.get(m);
      let mot: Pt2 | null = null;
      if (prevU) {
        mot = {
          x: cQ.x - 0.25 * (prevU[0].x + prevU[1].x + prevU[2].x + prevU[3].x),
          y: cQ.y - 0.25 * (prevU[0].y + prevU[1].y + prevU[2].y + prevU[3].y),
        };
      }
      anchors.push({ c: cPr, dev: { x: cQ.x - cPr.x, y: cQ.y - cPr.y }, mot });
    }

    const w0 = priorQuadsPx.get(53)!;
    const localKw = Math.max(8, hypotPt(w0[0], w0[1]));
    const eps = (0.35 * localKw) * (0.35 * localKw);

    const finalQuadsPx = new Map<number, Quad4>();
    const finalConfs = new Map<number, number>();
    const finalOcc = new Map<number, boolean>();

    for (let m = 53; m <= 77; m++) {
      const qRaw = rawQuadsPx.get(m) ?? null;
      const pr = priorQuadsPx.get(m)!;
      let occ = rawOcc.get(m) ?? false;
      let conf = rawConfs.get(m) ?? 0;
      let qEst: Quad4;

      if (qRaw && !occ && conf >= 0.40) {
        qEst = qRaw;
        this.prevUnoccludedPx.set(m, [
          { ...qRaw[0] },
          { ...qRaw[1] },
          { ...qRaw[2] },
          { ...qRaw[3] },
        ]);
      } else {
        const cPr: Pt2 = {
          x: 0.25 * (pr[0].x + pr[1].x + pr[2].x + pr[3].x),
          y: 0.25 * (pr[0].y + pr[1].y + pr[2].y + pr[3].y),
        };
        let dxDev = 0, dyDev = 0, wDev = 0;
        let dxMot = 0, dyMot = 0, wMot = 0;
        for (const a of anchors) {
          const w = 1.0 / (dist2(cPr, a.c) + eps);
          dxDev += w * a.dev.x;
          dyDev += w * a.dev.y;
          wDev += w;
          if (a.mot) {
            dxMot += w * a.mot.x;
            dyMot += w * a.mot.y;
            wMot += w;
          }
        }
        if (wDev > 1e-9) {
          dxDev /= wDev;
          dyDev /= wDev;
        }
        const qBent: Quad4 = [
          { x: pr[0].x + dxDev, y: pr[0].y + dyDev },
          { x: pr[1].x + dxDev, y: pr[1].y + dyDev },
          { x: pr[2].x + dxDev, y: pr[2].y + dyDev },
          { x: pr[3].x + dxDev, y: pr[3].y + dyDev },
        ];
        const prevQ = this.prevQuadsPx.get(m);
        if (prevQ) {
          if (wMot > 1e-9) {
            dxMot /= wMot;
            dyMot /= wMot;
          }
          qEst = [
            { x: 0.72 * (prevQ[0].x + dxMot) + 0.28 * qBent[0].x, y: 0.72 * (prevQ[0].y + dyMot) + 0.28 * qBent[0].y },
            { x: 0.72 * (prevQ[1].x + dxMot) + 0.28 * qBent[1].x, y: 0.72 * (prevQ[1].y + dyMot) + 0.28 * qBent[1].y },
            { x: 0.72 * (prevQ[2].x + dxMot) + 0.28 * qBent[2].x, y: 0.72 * (prevQ[2].y + dyMot) + 0.28 * qBent[2].y },
            { x: 0.72 * (prevQ[3].x + dxMot) + 0.28 * qBent[3].x, y: 0.72 * (prevQ[3].y + dyMot) + 0.28 * qBent[3].y },
          ];
          conf = occ ? Math.max(0.48, conf * 0.85) : 0.55;
        } else {
          qEst = qBent;
          conf = wDev > 1e-9 ? 0.50 : 0.30;
        }
        occ = occ || qRaw === null;
      }

      const prevQ = this.prevQuadsPx.get(m);
      let qSmooth: Quad4;
      if (prevQ) {
        let maxDisp = 0;
        for (let i = 0; i < 4; i++) {
          const d = hypotPt(qEst[i], prevQ[i]);
          if (d > maxDisp) maxDisp = d;
        }
        if (maxDisp > 45.0) {
          qSmooth = qEst;
        } else if (maxDisp < this.deadzonePx) {
          qSmooth = [
            { x: 0.75 * prevQ[0].x + 0.25 * qEst[0].x, y: 0.75 * prevQ[0].y + 0.25 * qEst[0].y },
            { x: 0.75 * prevQ[1].x + 0.25 * qEst[1].x, y: 0.75 * prevQ[1].y + 0.25 * qEst[1].y },
            { x: 0.75 * prevQ[2].x + 0.25 * qEst[2].x, y: 0.75 * prevQ[2].y + 0.25 * qEst[2].y },
            { x: 0.75 * prevQ[3].x + 0.25 * qEst[3].x, y: 0.75 * prevQ[3].y + 0.25 * qEst[3].y },
          ];
        } else {
          const t = Math.min(1.0, (maxDisp - this.deadzonePx) / 3.2);
          const alpha = 0.58 + 0.37 * t;
          const oma = 1.0 - alpha;
          qSmooth = [
            { x: oma * prevQ[0].x + alpha * qEst[0].x, y: oma * prevQ[0].y + alpha * qEst[0].y },
            { x: oma * prevQ[1].x + alpha * qEst[1].x, y: oma * prevQ[1].y + alpha * qEst[1].y },
            { x: oma * prevQ[2].x + alpha * qEst[2].x, y: oma * prevQ[2].y + alpha * qEst[2].y },
            { x: oma * prevQ[3].x + alpha * qEst[3].x, y: oma * prevQ[3].y + alpha * qEst[3].y },
          ];
        }
      } else {
        qSmooth = qEst;
      }

      this.prevQuadsPx.set(m, [
        { ...qSmooth[0] },
        { ...qSmooth[1] },
        { ...qSmooth[2] },
        { ...qSmooth[3] },
      ]);
      finalQuadsPx.set(m, qSmooth);
      finalConfs.set(m, clamp(conf, 0, 1));
      finalOcc.set(m, occ);
    }

    // 6. Compute bend metrics (separating rigid planar drift from true non-planar bending)
    const priorDevs = new Map<number, number>();
    const unoccHi: number[] = [];
    const unoccHiBks: number[] = [];
    for (let m = 53; m <= 77; m++) {
      priorDevs.set(m, quadRmsError(finalQuadsPx.get(m)!, priorQuadsPx.get(m)!));
      if (!finalOcc.get(m) && (finalConfs.get(m) ?? 0) >= 0.72) {
        unoccHi.push(m);
        if (META_BY_MIDI.get(m)!.isBlack) unoccHiBks.push(m);
      }
    }

    const planeDevs = new Map<number, number>(priorDevs);
    let isNonPlanar = false;
    if (unoccHi.length >= 5) {
      const srcP: Pt2[] = [];
      const dstP: Pt2[] = [];
      for (const m of unoccHi) {
        const cn = CANONICAL_KEY_QUADS_NORM.get(m)!;
        const fq = finalQuadsPx.get(m)!;
        for (let i = 0; i < 4; i++) {
          srcP.push(cn[i]);
          dstP.push(fq[i]);
        }
      }
      const H_plane = computeHomographyFromPoints(srcP, dstP);
      if (H_plane && hasConsistentCheirality(H_plane, CANONICAL_NORM_4)) {
        for (let m = 53; m <= 77; m++) {
          const pq = projQuad(CANONICAL_KEY_QUADS_NORM.get(m)!, H_plane);
          planeDevs.set(m, quadRmsError(finalQuadsPx.get(m)!, pq));
        }
        if (unoccHi.length >= 8 && unoccHiBks.length >= 6) {
          const bkVals = unoccHiBks.map((m) => planeDevs.get(m)!);
          let sq = 0;
          let hiCnt = 0;
          let bkMax = 0;
          for (const v of bkVals) {
            sq += v * v;
            if (v >= 2.5) hiCnt++;
            if (v > bkMax) bkMax = v;
          }
          const bkRms = Math.sqrt(sq / bkVals.length);
          const bkP90 = percentileOf(bkVals, 0.90);
          isNonPlanar = bkRms >= 2.55 || (bkRms >= 1.95 && bkP90 >= 2.75 && bkMax >= 3.45 && hiCnt >= 2);
        }
      }
    }

    let isBent = false;
    if (unoccHi.length >= 8 && unoccHiBks.length >= 6) {
      const prVals = unoccHi.map((m) => priorDevs.get(m)!);
      let sq = 0;
      let hiCnt = 0;
      for (const v of prVals) {
        sq += v * v;
        if (v >= 5.2) hiCnt++;
      }
      const prRms = Math.sqrt(sq / prVals.length);
      const prP90 = percentileOf(prVals, 0.90);
      const priorTriggers =
        prRms >= Math.max(3.1, this.bendRmsThreshPx) ||
        (prP90 >= Math.max(6.2, this.bendMaxThreshPx) && hiCnt >= 3);
      isBent = priorTriggers && isNonPlanar;
    }

    const activeDevs = isBent ? priorDevs : planeDevs;
    const evalMidis = unoccHi.length >= 4 ? unoccHi : [];
    let bendRmsPx = 0;
    let bendMaxPx = 0;
    if (evalMidis.length > 0) {
      const vals = evalMidis.map((m) => activeDevs.get(m)!);
      let sq = 0;
      for (const v of vals) sq += v * v;
      bendRmsPx = Math.sqrt(sq / vals.length);
      bendMaxPx = isBent ? percentileOf(vals, 0.95) : percentileOf(vals, 0.90);
    }

    // 7. Build output TrackedKeyPolygon[] ordered MIDI 53..77
    const invW = 1.0 / Math.max(1, width);
    const invH = 1.0 / Math.max(1, height);
    const keys: TrackedKeyPolygon[] = [];
    const keysByMidi = new Map<number, TrackedKeyPolygon>();
    let keysLocked = 0;

    for (let m = 53; m <= 77; m++) {
      const meta = META_BY_MIDI.get(m)!;
      const qPx = finalQuadsPx.get(m)!;
      const conf = finalConfs.get(m)!;
      const occ = finalOcc.get(m)!;
      const devPx = activeDevs.get(m)!;
      if (conf >= 0.40) keysLocked++;

      const kp: TrackedKeyPolygon = {
        midi: m,
        noteName: meta.noteName,
        isBlack: meta.isBlack,
        quadNorm: [
          [Math.round(qPx[0].x * invW * 1e5) / 1e5, Math.round(qPx[0].y * invH * 1e5) / 1e5],
          [Math.round(qPx[1].x * invW * 1e5) / 1e5, Math.round(qPx[1].y * invH * 1e5) / 1e5],
          [Math.round(qPx[2].x * invW * 1e5) / 1e5, Math.round(qPx[2].y * invH * 1e5) / 1e5],
          [Math.round(qPx[3].x * invW * 1e5) / 1e5, Math.round(qPx[3].y * invH * 1e5) / 1e5],
        ],
        confidence: Math.round(conf * 10000) / 10000,
        occluded: occ,
        deviationPx: Math.round(devPx * 1000) / 1000,
      };
      keys.push(kp);
      keysByMidi.set(m, kp);
    }

    const result: ClientKeysResult = {
      keysLocked,
      totalKeys: 25,
      bendRmsPx: Math.round(bendRmsPx * 1000) / 1000,
      bendMaxPx: Math.round(bendMaxPx * 1000) / 1000,
      isBent,
      sourceMode,
      processingMs: Math.round((performance.now() - t0) * 1000) / 1000,
      keys,
      keysByMidi,
      H_normToCam: H_use,
    };
    this.prevResult = result;
    this.holdFrames = 0;
    this.fallbackCooldown = 0;
    return result;
  }

  /**
   * Hit-test a camera pixel coordinate (x, y) directly against the 25 individual polygons
   * (checking black keys before white keys, with bilinear local (uLocal, vLocal)).
   */
  public mapPointPx(x: number, y: number, res: ClientKeysResult): ClientKeyHit | null {
    if (!res.keys.length || this.lastW <= 0 || this.lastH <= 0 || !Number.isFinite(x) || !Number.isFinite(y)) {
      return null;
    }
    const fw = this.lastW;
    const fh = this.lastH;

    const toQuadPx = (k: TrackedKeyPolygon): Quad4 => [
      { x: k.quadNorm[0][0] * fw, y: k.quadNorm[0][1] * fh },
      { x: k.quadNorm[1][0] * fw, y: k.quadNorm[1][1] * fh },
      { x: k.quadNorm[2][0] * fw, y: k.quadNorm[2][1] * fh },
      { x: k.quadNorm[3][0] * fw, y: k.quadNorm[3][1] * fh },
    ];

    const blackKeys: Array<{ k: TrackedKeyPolygon; q: Quad4 }> = [];
    const whiteKeys: Array<{ k: TrackedKeyPolygon; q: Quad4 }> = [];
    for (const k of res.keys) {
      if (k.quadNorm.length < 4) continue;
      const q = toQuadPx(k);
      if (k.isBlack) blackKeys.push({ k, q });
      else whiteKeys.push({ k, q });
    }

    // 1. Strict inside check on all 10 black keys first
    for (const { k, q } of blackKeys) {
      if (pointInConvexQuad(q, x, y)) {
        const uv = quadBilinearUv(q, x, y);
        return {
          midi: k.midi,
          noteName: k.noteName,
          isBlack: true,
          uLocal: clamp(uv.u, 0, 1),
          vLocal: clamp(uv.v, 0, 1),
          confidence: k.confidence,
        };
      }
    }

    // 2. Small lateral magnetic capture margin (~8% of black-key width, excluding below lip)
    let bestMag: { k: TrackedKeyPolygon; uv: { u: number; v: number }; d: number } | null = null;
    for (const { k, q } of blackKeys) {
      const bkW = Math.max(4, 0.5 * (hypotPt(q[0], q[1]) + hypotPt(q[2], q[3])));
      const d = pointToQuadDist(q, x, y);
      if (d <= this.blackMagneticRatio * bkW && (!bestMag || d < bestMag.d)) {
        const uv = quadBilinearUv(q, x, y);
        if (uv.v >= -0.10 && uv.v <= 1.02) {
          bestMag = { k, uv, d };
        }
      }
    }
    if (bestMag) {
      return {
        midi: bestMag.k.midi,
        noteName: bestMag.k.noteName,
        isBlack: true,
        uLocal: clamp(bestMag.uv.u, 0, 1),
        vLocal: clamp(bestMag.uv.v, 0, 1),
        confidence: Math.round(bestMag.k.confidence * 0.92 * 10000) / 10000,
      };
    }

    // 3. Strict inside check on all 15 white keys
    for (const { k, q } of whiteKeys) {
      if (pointInConvexQuad(q, x, y)) {
        const uv = quadBilinearUv(q, x, y);
        return {
          midi: k.midi,
          noteName: k.noteName,
          isBlack: false,
          uLocal: clamp(uv.u, 0, 1),
          vLocal: clamp(uv.v, 0, 1),
          confidence: k.confidence,
        };
      }
    }

    // 4. Nearest-key border snap fallback within 0.35 white-key widths (excluding far above/below rails)
    let bestSnap: { k: TrackedKeyPolygon; q: Quad4; d: number; limit: number; uv: { u: number; v: number } } | null = null;
    for (const list of [blackKeys, whiteKeys]) {
      for (const item of list) {
        const kw = hypotPt(item.q[0], item.q[1]);
        const wEq = item.k.isBlack ? kw / BLACK_TO_WHITE_W_RATIO : kw;
        const limit = this.borderSnapRatio * Math.max(6, wEq);
        const d = pointToQuadDist(item.q, x, y);
        if (d <= limit && (!bestSnap || d < bestSnap.d)) {
          const uv = quadBilinearUv(item.q, x, y);
          if (uv.v >= -0.20 && uv.v <= 1.15) {
            bestSnap = { k: item.k, q: item.q, d, limit, uv };
          }
        }
      }
    }
    if (bestSnap) {
      const uv = bestSnap.uv;
      const decay = Math.max(0.25, 1.0 - 0.65 * (bestSnap.d / Math.max(bestSnap.limit, 1e-3)));
      return {
        midi: bestSnap.k.midi,
        noteName: bestSnap.k.noteName,
        isBlack: bestSnap.k.isBlack,
        uLocal: clamp(uv.u, 0, 1),
        vLocal: clamp(uv.v, 0, 1),
        confidence: Math.round(bestSnap.k.confidence * decay * 10000) / 10000,
      };
    }

    return null;
  }
}

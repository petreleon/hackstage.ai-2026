/**
 * Pure TypeScript port of `backend/contact_shadow_features.py`.
 *
 * Extracts bent-paper-invariant 64x64x8 contact-shadow features and 6 physics
 * scalars directly from browser RGBA canvas pixel buffers with zero external
 * dependencies:
 *   - Rotation- & scale-normalized 64x64 canonical + 2.2x zoomed fingertip ROIs
 *   - Inverted DIP->TIP orientation guard against the individual key polygon axis
 *   - 16x16 paper-anchored white balance ([0.65..1.55]) + CIE Lab blue-light-safe
 *     skin masking
 *   - 2-pass MAD-trimmed 2nd-order local curved paper illumination model I_quad(x, y)
 *   - Fine-grained shadow opacity, multi-scale DoG + Sobel penumbra sharpness,
 *     2.2x zoomed contact core & seam gradient, and fingertip geometric prior
 */

export interface CropResult {
  crop: Float32Array; // 64 * 64 * 8 NHWC in [0, 1]
  phys: Float32Array; // length 6
}

const CROP_SIZE = 64;
const CROP_PIXELS = CROP_SIZE * CROP_SIZE; // 4096
const CROP_CHANNELS = 8;
const PHYS_DIM = 6;
const FIT_SIZE = 16;
const FIT_PIXELS = FIT_SIZE * FIT_SIZE; // 256

const CANON_X_MIN = -2.2;
const CANON_X_MAX = 2.2;
const CANON_Y_MIN = -2.65;
const CANON_Y_MAX = 1.75;
const CANON_SPAN = 4.4;

const ZOOM_X_MIN = -1.0;
const ZOOM_X_MAX = 1.0;
const ZOOM_Y_MIN = -1.3;
const ZOOM_Y_MAX = 0.7;
const ZOOM_SPAN = 2.0;

const MIN_FINGER_SCALE_PX = 6.0;
const DEFAULT_FINGER_SCALE_PX = 22.0;
const MIN_I_QUAD = 12.0;

const RIDGE_DIAG = [1e-6, 1e-4, 1e-4, 2e-4, 2e-4, 2e-4] as const;

// Separable Gaussian kernels matching OpenCV GaussianBlur((3,3), 0.75) and ((9,9), 2.40)
function makeGaussianKernel1D(ksize: number, sigma: number): Float32Array {
  const half = (ksize - 1) >> 1;
  const k = new Float32Array(ksize);
  let sum = 0;
  const inv2s2 = 1.0 / (2.0 * sigma * sigma);
  for (let i = 0; i < ksize; i++) {
    const d = i - half;
    const v = Math.exp(-d * d * inv2s2);
    k[i] = v;
    sum += v;
  }
  for (let i = 0; i < ksize; i++) {
    k[i] /= sum;
  }
  return k;
}

const GAUSS_K3 = makeGaussianKernel1D(3, 0.75);
const GAUSS_K9 = makeGaussianKernel1D(9, 2.4);

// ---------------------------------------------------------------------------
// Precomputed Spatial Grids, Polynomial Bases & Physics Region Indices
// ---------------------------------------------------------------------------
function shaftDist(u: number, v: number): number {
  const vc = v < -0.25 ? -0.25 : v > 2.0 ? 2.0 : v;
  const dv = v - vc;
  return Math.hypot(u, dv);
}

const _BASIS_16_F64 = new Float64Array(FIT_PIXELS * 6);
const _OUTER_PAPER_MASK_16 = new Uint8Array(FIT_PIXELS);

const _XC_64 = new Float32Array(CROP_PIXELS);
const _YC_64 = new Float32Array(CROP_PIXELS);
const _X2C_64 = new Float32Array(CROP_PIXELS);
const _XYC_64 = new Float32Array(CROP_PIXELS);
const _Y2C_64 = new Float32Array(CROP_PIXELS);

const _XZ_64 = new Float32Array(CROP_PIXELS);
const _YZ_64 = new Float32Array(CROP_PIXELS);
const _X2Z_64 = new Float32Array(CROP_PIXELS);
const _XYZ_64 = new Float32Array(CROP_PIXELS);
const _Y2Z_64 = new Float32Array(CROP_PIXELS);

const _FINGER_GEOM_PRIOR_64 = new Float32Array(CROP_PIXELS);

const _ZOOM_CORE_IDX: number[] = [];
const _ZOOM_PERIM_IDX: number[] = [];
const _ZOOM_GAP_IDX: number[] = [];
const _ZOOM_NEAR_SEAM_IDX: number[] = [];
const _ZOOM_FAR_SEAM_IDX: number[] = [];
const _CANON_OUTER_RING_IDX: number[] = [];
const _CANON_CORE_IDX: number[] = [];

// Initialize 16x16 fit grid
for (let r = 0; r < FIT_SIZE; r++) {
  const v = CANON_Y_MIN + ((r + 0.5) / FIT_SIZE) * (CANON_Y_MAX - CANON_Y_MIN);
  for (let c = 0; c < FIT_SIZE; c++) {
    const u = CANON_X_MIN + ((c + 0.5) / FIT_SIZE) * (CANON_X_MAX - CANON_X_MIN);
    const idx = r * FIT_SIZE + c;
    const x = u / 2.2;
    const y = (v + 0.45) / 2.2;
    const base = idx * 6;
    _BASIS_16_F64[base + 0] = 1.0;
    _BASIS_16_F64[base + 1] = x;
    _BASIS_16_F64[base + 2] = y;
    _BASIS_16_F64[base + 3] = x * x;
    _BASIS_16_F64[base + 4] = x * y;
    _BASIS_16_F64[base + 5] = y * y;
    _OUTER_PAPER_MASK_16[idx] = shaftDist(u, v) >= 0.92 ? 1 : 0;
  }
}

// Initialize 64x64 canonical & zoom grids
for (let r = 0; r < CROP_SIZE; r++) {
  const vc = CANON_Y_MIN + ((r + 0.5) / CROP_SIZE) * (CANON_Y_MAX - CANON_Y_MIN);
  const vz = ZOOM_Y_MIN + ((r + 0.5) / CROP_SIZE) * (ZOOM_Y_MAX - ZOOM_Y_MIN);
  for (let c = 0; c < CROP_SIZE; c++) {
    const uc = CANON_X_MIN + ((c + 0.5) / CROP_SIZE) * (CANON_X_MAX - CANON_X_MIN);
    const uz = ZOOM_X_MIN + ((c + 0.5) / CROP_SIZE) * (ZOOM_X_MAX - ZOOM_X_MIN);
    const idx = r * CROP_SIZE + c;

    const xc = uc / 2.2;
    const yc = (vc + 0.45) / 2.2;
    _XC_64[idx] = xc;
    _YC_64[idx] = yc;
    _X2C_64[idx] = xc * xc;
    _XYC_64[idx] = xc * yc;
    _Y2C_64[idx] = yc * yc;

    const xz = uz / 2.2;
    const yz = (vz + 0.45) / 2.2;
    _XZ_64[idx] = xz;
    _YZ_64[idx] = yz;
    _X2Z_64[idx] = xz * xz;
    _XYZ_64[idx] = xz * yz;
    _Y2Z_64[idx] = yz * yz;

    const rTip = Math.hypot(uc, vc);
    const dShaft = shaftDist(uc, vc);
    const prior =
      0.65 * Math.exp(-Math.pow(rTip / 0.55, 2)) +
      0.35 * Math.exp(-Math.pow(dShaft / 0.55, 2));
    _FINGER_GEOM_PRIOR_64[idx] = prior < 0 ? 0 : prior > 1 ? 1 : prior;

    if (dShaft >= 1.15 && dShaft <= 2.05) _CANON_OUTER_RING_IDX.push(idx);
    if (rTip <= 0.65 && vc <= 0.15) _CANON_CORE_IDX.push(idx);

    if (uz >= -0.55 && uz <= 0.55 && vz >= -0.68 && vz <= 0.08) _ZOOM_CORE_IDX.push(idx);
    const rzSeam = Math.hypot(uz, vz + 0.25);
    if (rzSeam >= 0.14 && rzSeam <= 0.88) _ZOOM_PERIM_IDX.push(idx);
    if (uz >= -0.42 && uz <= 0.42 && vz >= -0.38 && vz <= 0.06) _ZOOM_GAP_IDX.push(idx);
    if (uz >= -0.45 && uz <= 0.45 && vz >= -0.45 && vz <= -0.05) _ZOOM_NEAR_SEAM_IDX.push(idx);
    if (uz >= -0.55 && uz <= 0.55 && vz >= -1.15 && vz <= -0.65) _ZOOM_FAR_SEAM_IDX.push(idx);
  }
}

const ZOOM_CORE_INDICES = Int32Array.from(_ZOOM_CORE_IDX);
const ZOOM_PERIM_INDICES = Int32Array.from(_ZOOM_PERIM_IDX);
const ZOOM_GAP_INDICES = Int32Array.from(_ZOOM_GAP_IDX);
const ZOOM_NEAR_SEAM_INDICES = Int32Array.from(_ZOOM_NEAR_SEAM_IDX);
const ZOOM_FAR_SEAM_INDICES = Int32Array.from(_ZOOM_FAR_SEAM_IDX);
const CANON_OUTER_RING_INDICES = Int32Array.from(_CANON_OUTER_RING_IDX);
const CANON_CORE_INDICES = Int32Array.from(_CANON_CORE_IDX);

// Reusable scratch buffers to keep per-finger GC pressure near zero
const _canonB = new Float32Array(CROP_PIXELS);
const _canonG = new Float32Array(CROP_PIXELS);
const _canonR = new Float32Array(CROP_PIXELS);
const _zoomB = new Float32Array(CROP_PIXELS);
const _zoomG = new Float32Array(CROP_PIXELS);
const _zoomR = new Float32Array(CROP_PIXELS);

const _smallB = new Float32Array(FIT_PIXELS);
const _smallG = new Float32Array(FIT_PIXELS);
const _smallR = new Float32Array(FIT_PIXELS);
const _smallY = new Float64Array(FIT_PIXELS);

const _grayC = new Float32Array(CROP_PIXELS);
const _grayZ = new Float32Array(CROP_PIXELS);
const _iQuadC = new Float32Array(CROP_PIXELS);
const _iQuadZ = new Float32Array(CROP_PIXELS);
const _lumRelC = new Float32Array(CROP_PIXELS);
const _lumRelZ = new Float32Array(CROP_PIXELS);
const _shadowOp = new Float32Array(CROP_PIXELS);
const _coreZoom = new Float32Array(CROP_PIXELS);
const _penSharp = new Float32Array(CROP_PIXELS);
const _seamGrad = new Float32Array(CROP_PIXELS);

const _blurTmp = new Float32Array(CROP_PIXELS);
const _blurFine = new Float32Array(CROP_PIXELS);
const _blurCoarse = new Float32Array(CROP_PIXELS);

const _perimScratch = new Float32Array(ZOOM_PERIM_INDICES.length);
const _fitValsScratch = new Float64Array(FIT_PIXELS);
const _fitMaskCand = new Uint8Array(FIT_PIXELS);
const _fitMaskPaper = new Uint8Array(FIT_PIXELS);
const _fitInliers = new Uint8Array(FIT_PIXELS);
const _fitSkin = new Uint8Array(FIT_PIXELS);

const _fitResids = new Float64Array(FIT_PIXELS);
const _fitAta = new Float64Array(36);
const _fitAty = new Float64Array(6);

// ---------------------------------------------------------------------------
// Math & Color Helpers
// ---------------------------------------------------------------------------
function clamp(v: number, lo: number, hi: number): number {
  if (Number.isNaN(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

function quantileFloat64(arr: Float64Array, len: number, q: number): number {
  if (len <= 0) return 0;
  const copy = new Float64Array(len);
  for (let i = 0; i < len; i++) copy[i] = arr[i];
  copy.sort();
  const idx = clamp(Math.round(q * (len - 1)), 0, len - 1);
  return copy[idx];
}

function quantileFloat32(arr: Float32Array, len: number, q: number): number {
  if (len <= 0) return 0;
  const copy = new Float32Array(len);
  for (let i = 0; i < len; i++) copy[i] = arr[i];
  copy.sort();
  const idx = clamp(Math.round(q * (len - 1)), 0, len - 1);
  return copy[idx];
}

/**
 * Convert single sRGB pixel (0..255) to OpenCV 8-bit CIE Lab (D65) [L, a, b] in [0..255]
 * where neutral gray sits at a=128, b=128.
 */
function bgr255ToOpenCvLab(
  b255: number,
  g255: number,
  r255: number,
): [number, number, number] {
  const rs = clamp(r255, 0, 255) / 255.0;
  const gs = clamp(g255, 0, 255) / 255.0;
  const bs = clamp(b255, 0, 255) / 255.0;

  const rl = rs <= 0.04045 ? rs / 12.92 : Math.pow((rs + 0.055) / 1.055, 2.4);
  const gl = gs <= 0.04045 ? gs / 12.92 : Math.pow((gs + 0.055) / 1.055, 2.4);
  const bl = bs <= 0.04045 ? bs / 12.92 : Math.pow((bs + 0.055) / 1.055, 2.4);

  // D65 sRGB -> XYZ normalized by white point (Xn=0.950456, Yn=1.0, Zn=1.088754)
  const xn = (0.412453 * rl + 0.35758 * gl + 0.180423 * bl) / 0.950456;
  const yn = 0.212671 * rl + 0.71516 * gl + 0.072169 * bl;
  const zn = (0.019334 * rl + 0.119193 * gl + 0.950227 * bl) / 1.088754;

  const eps = 0.008856;
  const fx = xn > eps ? Math.cbrt(xn) : 7.787 * xn + 16.0 / 116.0;
  const fy = yn > eps ? Math.cbrt(yn) : 7.787 * yn + 16.0 / 116.0;
  const fz = zn > eps ? Math.cbrt(zn) : 7.787 * zn + 16.0 / 116.0;

  const L = yn > eps ? 116.0 * fy - 16.0 : 903.3 * yn;
  const a = 500.0 * (fx - fy);
  const b = 200.0 * (fy - fz);

  const lU8 = clamp(Math.round((L * 255.0) / 100.0), 0, 255);
  const aU8 = clamp(Math.round(a + 128.0), 0, 255);
  const bU8 = clamp(Math.round(b + 128.0), 0, 255);
  return [lU8, aU8, bU8];
}

/**
 * Solve 6x6 symmetric positive-definite linear system A*x = b via partial-pivoted
 * Gaussian elimination. Returns null if singular.
 */
function solve6x6(A: Float64Array, b: Float64Array): Float64Array | null {
  const M = new Float64Array(6 * 7);
  for (let i = 0; i < 6; i++) {
    for (let j = 0; j < 6; j++) {
      M[i * 7 + j] = A[i * 6 + j];
    }
    M[i * 7 + 6] = b[i];
  }

  for (let col = 0; col < 6; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(M[col * 7 + col]);
    for (let row = col + 1; row < 6; row++) {
      const av = Math.abs(M[row * 7 + col]);
      if (av > maxAbs) {
        maxAbs = av;
        pivotRow = row;
      }
    }
    if (maxAbs < 1e-12) return null;

    if (pivotRow !== col) {
      for (let k = col; k < 7; k++) {
        const tmp = M[col * 7 + k];
        M[col * 7 + k] = M[pivotRow * 7 + k];
        M[pivotRow * 7 + k] = tmp;
      }
    }

    const diag = M[col * 7 + col];
    for (let row = col + 1; row < 6; row++) {
      const factor = M[row * 7 + col] / diag;
      if (factor === 0) continue;
      for (let k = col; k < 7; k++) {
        M[row * 7 + k] -= factor * M[col * 7 + k];
      }
    }
  }

  const x = new Float64Array(6);
  for (let i = 5; i >= 0; i--) {
    let s = M[i * 7 + 6];
    for (let j = i + 1; j < 6; j++) {
      s -= M[i * 7 + j] * x[j];
    }
    x[i] = s / M[i * 7 + i];
    if (!Number.isFinite(x[i])) return null;
  }
  return x;
}

// ---------------------------------------------------------------------------
// Basis Resolution, Bilinear Affine Cropper & Surface Fit
// ---------------------------------------------------------------------------
interface BasisAndScale {
  tipX: number;
  tipY: number;
  exX: number;
  exY: number;
  eyX: number;
  eyY: number;
  scalePx: number;
}

function resolveBasisAndScale(
  tipPx: { x: number; y: number },
  dipPx?: { x: number; y: number } | null,
  keyQuadPx?: ReadonlyArray<[number, number]> | null,
  fingerScalePx?: number | null,
): BasisAndScale {
  let keyAxisX = 0;
  let keyAxisY = 0;
  let hasKeyAxis = false;
  let keyWidthPx = 0;

  if (keyQuadPx && keyQuadPx.length >= 4) {
    const tl = keyQuadPx[0];
    const tr = keyQuadPx[1];
    const br = keyQuadPx[2];
    const bl = keyQuadPx[3];
    if (
      tl &&
      tr &&
      br &&
      bl &&
      tl.length >= 2 &&
      tr.length >= 2 &&
      br.length >= 2 &&
      bl.length >= 2 &&
      Number.isFinite(tl[0]) &&
      Number.isFinite(tl[1]) &&
      Number.isFinite(tr[0]) &&
      Number.isFinite(tr[1]) &&
      Number.isFinite(br[0]) &&
      Number.isFinite(br[1]) &&
      Number.isFinite(bl[0]) &&
      Number.isFinite(bl[1])
    ) {
      const wTop = Math.hypot(tr[0] - tl[0], tr[1] - tl[1]);
      const wBot = Math.hypot(br[0] - bl[0], br[1] - bl[1]);
      keyWidthPx = 0.5 * (wTop + wBot);
      // Upward along the key: player-side front (BL/BR, v=1) -> black-key rail (TL/TR, v=0)
      const vUpX = 0.5 * (tl[0] - bl[0] + (tr[0] - br[0]));
      const vUpY = 0.5 * (tl[1] - bl[1] + (tr[1] - br[1]));
      const nUp = Math.hypot(vUpX, vUpY);
      if (nUp > 1e-3) {
        keyAxisX = vUpX / nUp;
        keyAxisY = vUpY / nUp;
        hasKeyAxis = true;
      }
    }
  }

  let dUpX = 0;
  let dUpY = -1;
  let hasDUp = false;
  let dTipDip = 0;

  if (dipPx && Number.isFinite(dipPx.x) && Number.isFinite(dipPx.y)) {
    const vx = tipPx.x - dipPx.x;
    const vy = tipPx.y - dipPx.y;
    dTipDip = Math.hypot(vx, vy);
    if (dTipDip > 2.5) {
      const candX = vx / dTipDip;
      const candY = vy / dTipDip;
      // Guard against inverted DIP->TIP vectors pointing away from the black-key rail
      if (hasKeyAxis && candX * keyAxisX + candY * keyAxisY < -0.25) {
        dUpX = keyAxisX;
        dUpY = keyAxisY;
      } else {
        dUpX = candX;
        dUpY = candY;
      }
      hasDUp = true;
    }
  }

  if (!hasDUp) {
    if (hasKeyAxis) {
      dUpX = keyAxisX;
      dUpY = keyAxisY;
    } else {
      dUpX = 0;
      dUpY = -1;
    }
  }

  let scalePx: number;
  if (fingerScalePx != null && Number.isFinite(fingerScalePx)) {
    scalePx = Math.max(fingerScalePx, MIN_FINGER_SCALE_PX);
  } else if (dTipDip > 1e-3) {
    const floorK = keyWidthPx > 6.0 ? 0.36 * keyWidthPx : 0.0;
    scalePx = Math.max(dTipDip, floorK, 10.0);
  } else if (keyWidthPx > 6.0) {
    scalePx = Math.max(0.42 * keyWidthPx, 12.0);
  } else {
    scalePx = DEFAULT_FINGER_SCALE_PX;
  }

  // Canonical -Y is d_up => canonical +Y is -d_up; right-handed basis (det = +1)
  const eyX = -dUpX;
  const eyY = -dUpY;
  const exX = eyY;
  const exY = -eyX;
  return {
    tipX: tipPx.x,
    tipY: tipPx.y,
    exX,
    exY,
    eyX,
    eyY,
    scalePx,
  };
}

function warpAffineBgr(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  basis: BasisAndScale,
  xMin: number,
  yMin: number,
  span: number,
  outB: Float32Array,
  outG: Float32Array,
  outR: Float32Array,
): void {
  const step = (span * basis.scalePx) / CROP_SIZE;
  const u0 = xMin + (0.5 * span) / CROP_SIZE;
  const v0 = yMin + (0.5 * span) / CROP_SIZE;
  const origX = basis.tipX + u0 * basis.scalePx * basis.exX + v0 * basis.scalePx * basis.eyX;
  const origY = basis.tipY + u0 * basis.scalePx * basis.exY + v0 * basis.scalePx * basis.eyY;

  const m00 = step * basis.exX;
  const m01 = step * basis.eyX;
  const m10 = step * basis.exY;
  const m11 = step * basis.eyY;

  const maxX = width - 1;
  const maxY = height - 1;

  for (let row = 0; row < CROP_SIZE; row++) {
    let sx = origX + row * m01;
    let sy = origY + row * m11;
    const rowOff = row * CROP_SIZE;
    for (let col = 0; col < CROP_SIZE; col++) {
      const cx = !(sx >= 0) ? 0 : sx > maxX ? maxX : sx;
      const cy = !(sy >= 0) ? 0 : sy > maxY ? maxY : sy;
      const x0 = cx | 0;
      const y0 = cy | 0;
      const x1 = x0 < maxX ? x0 + 1 : maxX;
      const y1 = y0 < maxY ? y0 + 1 : maxY;
      const fx = cx - x0;
      const fy = cy - y0;
      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      const i00 = (y0 * width + x0) << 2;
      const i10 = (y0 * width + x1) << 2;
      const i01 = (y1 * width + x0) << 2;
      const i11 = (y1 * width + x1) << 2;

      const dst = rowOff + col;
      // RGBA -> B, G, R
      outR[dst] =
        w00 * rgba[i00] + w10 * rgba[i10] + w01 * rgba[i01] + w11 * rgba[i11];
      outG[dst] =
        w00 * rgba[i00 + 1] +
        w10 * rgba[i10 + 1] +
        w01 * rgba[i01 + 1] +
        w11 * rgba[i11 + 1];
      outB[dst] =
        w00 * rgba[i00 + 2] +
        w10 * rgba[i10 + 2] +
        w01 * rgba[i01 + 2] +
        w11 * rgba[i11 + 2];

      sx += m00;
      sy += m10;
    }
  }
}

function downsample64To16Area(
  srcB: Float32Array,
  srcG: Float32Array,
  srcR: Float32Array,
  dstB: Float32Array,
  dstG: Float32Array,
  dstR: Float32Array,
): void {
  const inv16 = 1.0 / 16.0;
  for (let sr = 0; sr < FIT_SIZE; sr++) {
    const r0 = sr << 2;
    for (let sc = 0; sc < FIT_SIZE; sc++) {
      const c0 = sc << 2;
      let sb = 0;
      let sg = 0;
      let srSum = 0;
      for (let dr = 0; dr < 4; dr++) {
        const base = (r0 + dr) * CROP_SIZE + c0;
        sb += srcB[base] + srcB[base + 1] + srcB[base + 2] + srcB[base + 3];
        sg += srcG[base] + srcG[base + 1] + srcG[base + 2] + srcG[base + 3];
        srSum += srcR[base] + srcR[base + 1] + srcR[base + 2] + srcR[base + 3];
      }
      const dstIdx = sr * FIT_SIZE + sc;
      dstB[dstIdx] = sb * inv16;
      dstG[dstIdx] = sg * inv16;
      dstR[dstIdx] = srSum * inv16;
    }
  }
}

function estimatePaperWbGains(
  smallB: Float32Array,
  smallG: Float32Array,
  smallR: Float32Array,
): { gainB: number; gainG: number; gainR: number; paperA: number; paperB: number } {
  let nOut = 0;
  for (let i = 0; i < FIT_PIXELS; i++) {
    const y = 0.114 * smallB[i] + 0.587 * smallG[i] + 0.299 * smallR[i];
    _smallY[i] = y;
    if (_OUTER_PAPER_MASK_16[i]) {
      _fitValsScratch[nOut++] = y;
    }
  }
  const p85 = nOut > 0 ? quantileFloat64(_fitValsScratch, nOut, 0.85) : 0;
  if (p85 < 24.0) {
    return { gainB: 1, gainG: 1, gainR: 1, paperA: 128, paperB: 128 };
  }

  let brightThresh = Math.max(18.0, 0.55 * p85);
  let nBright = 0;
  for (let i = 0; i < FIT_PIXELS; i++) {
    if (_OUTER_PAPER_MASK_16[i] && _smallY[i] >= brightThresh) nBright++;
  }
  if (nBright < 10) {
    brightThresh = Math.max(14.0, 0.4 * p85);
    nBright = 0;
    for (let i = 0; i < FIT_PIXELS; i++) {
      if (_OUTER_PAPER_MASK_16[i] && _smallY[i] >= brightThresh) nBright++;
    }
  }
  if (nBright < 8) {
    return { gainB: 1, gainG: 1, gainR: 1, paperA: 128, paperB: 128 };
  }

  const bb = new Float64Array(nBright);
  const gb = new Float64Array(nBright);
  const rb = new Float64Array(nBright);
  const sat = new Float64Array(nBright);
  let k = 0;
  for (let i = 0; i < FIT_PIXELS; i++) {
    if (_OUTER_PAPER_MASK_16[i] && _smallY[i] >= brightThresh) {
      const b = smallB[i];
      const g = smallG[i];
      const r = smallR[i];
      bb[k] = b;
      gb[k] = g;
      rb[k] = r;
      const cMax = Math.max(b, g, r);
      const cMin = Math.min(b, g, r);
      sat[k] = (cMax - cMin) / Math.max(cMax, 20.0);
      k++;
    }
  }

  const satCut = Math.min(0.4, quantileFloat64(sat, nBright, 0.65) + 0.06);
  let nLow = 0;
  for (let i = 0; i < nBright; i++) {
    if (sat[i] <= satCut) nLow++;
  }

  let medB: number;
  let medG: number;
  let medR: number;
  if (nLow >= 10) {
    const lb = new Float64Array(nLow);
    const lg = new Float64Array(nLow);
    const lr = new Float64Array(nLow);
    let m = 0;
    for (let i = 0; i < nBright; i++) {
      if (sat[i] <= satCut) {
        lb[m] = bb[i];
        lg[m] = gb[i];
        lr[m] = rb[i];
        m++;
      }
    }
    medB = quantileFloat64(lb, nLow, 0.5);
    medG = quantileFloat64(lg, nLow, 0.5);
    medR = quantileFloat64(lr, nLow, 0.5);
  } else {
    medB = quantileFloat64(bb, nBright, 0.5);
    medG = quantileFloat64(gb, nBright, 0.5);
    medR = quantileFloat64(rb, nBright, 0.5);
  }

  if (Math.min(medB, medG, medR) < 15.0) {
    return { gainB: 1, gainG: 1, gainR: 1, paperA: 128, paperB: 128 };
  }

  const meanC = (medB + medG + medR) / 3.0;
  const gainB = clamp(meanC / medB, 0.65, 1.55);
  const gainG = clamp(meanC / medG, 0.65, 1.55);
  const gainR = clamp(meanC / medR, 0.65, 1.55);

  const [, paperA, paperB] = bgr255ToOpenCvLab(
    clamp(medB * gainB, 0, 255),
    clamp(medG * gainG, 0, 255),
    clamp(medR * gainR, 0, 255),
  );
  return { gainB, gainG, gainR, paperA, paperB };
}

function fitCurvedPaperSurface(
  smallB: Float32Array,
  smallG: Float32Array,
  smallR: Float32Array,
  paperA: number,
  paperB: number,
): { darkInkFrac: number; paperP85: number } {
  let nCand = 0;
  for (let i = 0; i < FIT_PIXELS; i++) {
    const b = smallB[i];
    const g = smallG[i];
    const r = smallR[i];
    _smallY[i] = 0.114 * b + 0.587 * g + 0.299 * r;

    // Blue-light-safe paper-relative skin mask (warm WB cue + Lab chroma distance)
    const rgbSum = Math.max(r + g + b, 30.0);
    const rb = r - b;
    const rg = r - g;
    const warmSkin = rb > 0.11 * rgbSum && rb >= 14.0 && rg >= 4.0 && r > 52.0;

    let isSkin = warmSkin;
    if (!isSkin) {
      const [lU8, aU8, bU8] = bgr255ToOpenCvLab(b, g, r);
      if (lU8 >= 48) {
        const da = aU8 - paperA;
        const db = bU8 - paperB;
        const chromaDist = Math.hypot(da, db);
        isSkin =
          (chromaDist >= 12.5 && da >= 3.5) ||
          (chromaDist >= 16.5 && db >= 2.0 && da >= -1.0);
      }
    }
    _fitSkin[i] = isSkin ? 1 : 0;
    const cFlag = _OUTER_PAPER_MASK_16[i] && !isSkin ? 1 : 0;
    _fitMaskCand[i] = cFlag;
    if (cFlag) nCand++;
  }

  if (nCand < 18) {
    nCand = 0;
    for (let i = 0; i < FIT_PIXELS; i++) {
      const cFlag = _OUTER_PAPER_MASK_16[i];
      _fitMaskCand[i] = cFlag;
      if (cFlag) nCand++;
    }
  }

  let kCand = 0;
  for (let i = 0; i < FIT_PIXELS; i++) {
    if (_fitMaskCand[i]) _fitValsScratch[kCand++] = _smallY[i];
  }
  const p85 = Math.max(
    kCand > 0 ? quantileFloat64(_fitValsScratch, kCand, 0.85) : MIN_I_QUAD,
    MIN_I_QUAD,
  );

  const inkThresh = Math.max(10.0, 0.44 * p85);
  let nDark = 0;
  let nPaper = 0;
  for (let i = 0; i < FIT_PIXELS; i++) {
    if (_fitMaskCand[i]) {
      if (_smallY[i] < inkThresh) {
        nDark++;
        _fitMaskPaper[i] = 0;
      } else {
        _fitMaskPaper[i] = 1;
        nPaper++;
      }
    } else {
      _fitMaskPaper[i] = 0;
    }
  }
  const darkInkFrac = nDark / Math.max(nCand, 1);

  if (nPaper < 12) {
    const fb = Math.max(
      kCand > 0 ? quantileFloat64(_fitValsScratch, kCand, 0.9) : p85,
      MIN_I_QUAD,
    );
    _iQuadC.fill(fb);
    _iQuadZ.fill(fb);
    return { darkInkFrac, paperP85: p85 };
  }

  const solveForMask = (mask: Uint8Array): Float64Array | null => {
    _fitAta.fill(0);
    _fitAty.fill(0);
    for (let d = 0; d < 6; d++) _fitAta[d * 6 + d] = RIDGE_DIAG[d];
    for (let i = 0; i < FIT_PIXELS; i++) {
      if (!mask[i]) continue;
      const base = i * 6;
      const yv = _smallY[i];
      for (let r = 0; r < 6; r++) {
        const ar = _BASIS_16_F64[base + r];
        _fitAty[r] += ar * yv;
        for (let c = r; c < 6; c++) {
          _fitAta[r * 6 + c] += ar * _BASIS_16_F64[base + c];
        }
      }
    }
    for (let r = 0; r < 6; r++) {
      for (let c = 0; c < r; c++) {
        _fitAta[r * 6 + c] = _fitAta[c * 6 + r];
      }
    }
    return solve6x6(_fitAta, _fitAty);
  };

  let coef = solveForMask(_fitMaskPaper);
  if (coef) {
    // Pass 2: Asymmetric MAD-trimmed robust refit
    let nRes = 0;
    for (let i = 0; i < FIT_PIXELS; i++) {
      if (!_fitMaskPaper[i]) continue;
      const base = i * 6;
      const pred =
        coef[0] * _BASIS_16_F64[base + 0] +
        coef[1] * _BASIS_16_F64[base + 1] +
        coef[2] * _BASIS_16_F64[base + 2] +
        coef[3] * _BASIS_16_F64[base + 3] +
        coef[4] * _BASIS_16_F64[base + 4] +
        coef[5] * _BASIS_16_F64[base + 5];
      const r = _smallY[i] - pred;
      _fitResids[i] = r;
      _fitValsScratch[nRes++] = Math.abs(r);
    }
    const mad = 1.4826 * quantileFloat64(_fitValsScratch, nRes, 0.5) + 1.5;
    const negBound = -Math.max(5.0, 1.8 * mad);
    const posBound = Math.max(8.0, 2.6 * mad);
    let nIn = 0;
    for (let i = 0; i < FIT_PIXELS; i++) {
      if (_fitMaskPaper[i] && _fitResids[i] >= negBound && _fitResids[i] <= posBound) {
        _fitInliers[i] = 1;
        nIn++;
      } else {
        _fitInliers[i] = 0;
      }
    }
    if (nIn >= 12) {
      const refit = solveForMask(_fitInliers);
      if (refit) coef = refit;
    }
  }

  const c0 = coef ? coef[0] : p85;
  const c1 = coef ? coef[1] : 0;
  const c2 = coef ? coef[2] : 0;
  const c3 = coef ? coef[3] : 0;
  const c4 = coef ? coef[4] : 0;
  const c5 = coef ? coef[5] : 0;

  const floorV = Math.max(MIN_I_QUAD, 0.35 * p85);
  const ceilV = Math.min(255.0, Math.max(p85 * 1.45, floorV + 15.0));

  for (let i = 0; i < CROP_PIXELS; i++) {
    const vc =
      c0 + c1 * _XC_64[i] + c2 * _YC_64[i] + c3 * _X2C_64[i] + c4 * _XYC_64[i] + c5 * _Y2C_64[i];
    _iQuadC[i] = vc < floorV ? floorV : vc > ceilV ? ceilV : vc;

    const vz =
      c0 + c1 * _XZ_64[i] + c2 * _YZ_64[i] + c3 * _X2Z_64[i] + c4 * _XYZ_64[i] + c5 * _Y2Z_64[i];
    _iQuadZ[i] = vz < floorV ? floorV : vz > ceilV ? ceilV : vz;
  }

  return { darkInkFrac, paperP85: p85 };
}

function gaussianBlurSeparable64(
  src: Float32Array,
  kernel: Float32Array,
  dst: Float32Array,
): void {
  const klen = kernel.length;
  const half = (klen - 1) >> 1;

  // Horizontal pass -> _blurTmp (BORDER_REFLECT_101 matching cv2.GaussianBlur)
  for (let r = 0; r < CROP_SIZE; r++) {
    const rowOff = r * CROP_SIZE;
    for (let c = 0; c < CROP_SIZE; c++) {
      let sum = 0;
      for (let k = 0; k < klen; k++) {
        let cc = c + k - half;
        if (cc < 0) cc = -cc;
        else if (cc >= CROP_SIZE) cc = 2 * CROP_SIZE - 2 - cc;
        sum += src[rowOff + cc] * kernel[k];
      }
      _blurTmp[rowOff + c] = sum;
    }
  }

  // Vertical pass -> dst (BORDER_REFLECT_101 matching cv2.GaussianBlur)
  for (let r = 0; r < CROP_SIZE; r++) {
    const rowOff = r * CROP_SIZE;
    for (let c = 0; c < CROP_SIZE; c++) {
      let sum = 0;
      for (let k = 0; k < klen; k++) {
        let rr = r + k - half;
        if (rr < 0) rr = -rr;
        else if (rr >= CROP_SIZE) rr = 2 * CROP_SIZE - 2 - rr;
        sum += _blurTmp[rr * CROP_SIZE + c] * kernel[k];
      }
      dst[rowOff + c] = sum;
    }
  }
}

function computePenumbraSharpness(opacity: Float32Array, out: Float32Array): void {
  gaussianBlurSeparable64(opacity, GAUSS_K3, _blurFine);
  gaussianBlurSeparable64(opacity, GAUSS_K9, _blurCoarse);

  for (let r = 0; r < CROP_SIZE; r++) {
    const rm1 = r > 0 ? r - 1 : 0;
    const rp1 = r < CROP_SIZE - 1 ? r + 1 : CROP_SIZE - 1;
    const offM = rm1 * CROP_SIZE;
    const off0 = r * CROP_SIZE;
    const offP = rp1 * CROP_SIZE;

    for (let c = 0; c < CROP_SIZE; c++) {
      const cm1 = c > 0 ? c - 1 : 0;
      const cp1 = c < CROP_SIZE - 1 ? c + 1 : CROP_SIZE - 1;

      const tl = _blurFine[offM + cm1];
      const tc = _blurFine[offM + c];
      const tr = _blurFine[offM + cp1];
      const ml = _blurFine[off0 + cm1];
      const mr = _blurFine[off0 + cp1];
      const bl = _blurFine[offP + cm1];
      const bc = _blurFine[offP + c];
      const br = _blurFine[offP + cp1];

      const gx = -tl + tr - 2 * ml + 2 * mr - bl + br;
      const gy = -tl - 2 * tc - tr + bl + 2 * bc + br;

      const idx = off0 + c;
      const dog = Math.abs(_blurFine[idx] - _blurCoarse[idx]);
      const gradMag = Math.hypot(gx, gy) * 0.25;
      const sharp = 2.4 * dog + 1.4 * gradMag;
      out[idx] = sharp < 0 ? 0 : sharp > 1 ? 1 : sharp;
    }
  }
}

function estimateDarkKeyContext(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  keyQuadPx: ReadonlyArray<[number, number]> | null | undefined,
  darkInkFrac: number,
  paperP85: number,
): number {
  let score = clamp(darkInkFrac * 1.8, 0, 1);
  if (!keyQuadPx || keyQuadPx.length < 4) return score;

  const tl = keyQuadPx[0];
  const tr = keyQuadPx[1];
  const br = keyQuadPx[2];
  const bl = keyQuadPx[3];
  if (
    !tl ||
    !tr ||
    !br ||
    !bl ||
    tl.length < 2 ||
    tr.length < 2 ||
    br.length < 2 ||
    bl.length < 2 ||
    !Number.isFinite(tl[0]) ||
    !Number.isFinite(tl[1]) ||
    !Number.isFinite(tr[0]) ||
    !Number.isFinite(tr[1]) ||
    !Number.isFinite(br[0]) ||
    !Number.isFinite(br[1]) ||
    !Number.isFinite(bl[0]) ||
    !Number.isFinite(bl[1])
  ) {
    return score;
  }

  const topMidX = 0.5 * (tl[0] + tr[0]);
  const topMidY = 0.5 * (tl[1] + tr[1]);
  const botMidX = 0.5 * (bl[0] + br[0]);
  const botMidY = 0.5 * (bl[1] + br[1]);

  const lumas: number[] = [];
  const alphas = [0.18, 0.32, 0.48];
  for (let i = 0; i < alphas.length; i++) {
    const a = alphas[i];
    const xi = Math.round((1 - a) * topMidX + a * botMidX);
    const yi = Math.round((1 - a) * topMidY + a * botMidY);
    if (xi >= 0 && xi < width && yi >= 0 && yi < height) {
      const off = (yi * width + xi) << 2;
      const luma = 0.299 * rgba[off] + 0.587 * rgba[off + 1] + 0.114 * rgba[off + 2];
      lumas.push(luma);
    }
  }
  if (lumas.length > 0) {
    lumas.sort((a, b) => a - b);
    const medLuma =
      lumas.length % 2 === 1
        ? lumas[lumas.length >> 1]
        : 0.5 * (lumas[(lumas.length >> 1) - 1] + lumas[lumas.length >> 1]);
    const keyDark = clamp(1.0 - medLuma / Math.max(paperP85 * 0.72, 18.0), 0, 1);
    if (keyDark > score) score = keyDark;
  }
  return clamp(score, 0, 1);
}

function meanOverIndices(arr: Float32Array, indices: Int32Array): number {
  let s = 0;
  const n = indices.length;
  for (let i = 0; i < n; i++) s += arr[indices[i]];
  return n > 0 ? s / n : 0;
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------
export function extractBentContactShadowCrop(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  tipPx: { x: number; y: number },
  dipPx?: { x: number; y: number } | null,
  keyQuadPx?: ReadonlyArray<[number, number]> | null,
  fingerScalePx?: number | null,
  outCrop?: Float32Array,
  outPhys?: Float32Array,
): CropResult {
  const crop =
    outCrop && outCrop.length >= CROP_PIXELS * CROP_CHANNELS
      ? outCrop
      : new Float32Array(CROP_PIXELS * CROP_CHANNELS);
  const phys =
    outPhys && outPhys.length >= PHYS_DIM ? outPhys : new Float32Array(PHYS_DIM);

  if (
    !rgba ||
    !Number.isFinite(width) ||
    !Number.isFinite(height) ||
    width <= 0 ||
    height <= 0 ||
    rgba.length < width * height * 4 ||
    !tipPx ||
    !Number.isFinite(tipPx.x) ||
    !Number.isFinite(tipPx.y)
  ) {
    crop.fill(0);
    for (let i = 0; i < CROP_PIXELS; i++) {
      crop[(i << 3) + 7] = _FINGER_GEOM_PRIOR_64[i];
    }
    phys.fill(0);
    return { crop, phys };
  }

  const basis = resolveBasisAndScale(tipPx, dipPx, keyQuadPx, fingerScalePx);

  // 1. Sample 64x64 canonical and 2.2x zoomed BGR patches from RGBA buffer
  warpAffineBgr(
    rgba,
    width,
    height,
    basis,
    CANON_X_MIN,
    CANON_Y_MIN,
    CANON_SPAN,
    _canonB,
    _canonG,
    _canonR,
  );
  warpAffineBgr(
    rgba,
    width,
    height,
    basis,
    ZOOM_X_MIN,
    ZOOM_Y_MIN,
    ZOOM_SPAN,
    _zoomB,
    _zoomG,
    _zoomR,
  );

  // 2. Paper-anchored local white balance (neutralizes cool-blue LED / color casts)
  downsample64To16Area(_canonB, _canonG, _canonR, _smallB, _smallG, _smallR);
  const { gainB, gainG, gainR, paperA, paperB } = estimatePaperWbGains(_smallB, _smallG, _smallR);

  for (let i = 0; i < FIT_PIXELS; i++) {
    _smallB[i] = clamp(_smallB[i] * gainB, 0, 255);
    _smallG[i] = clamp(_smallG[i] * gainG, 0, 255);
    _smallR[i] = clamp(_smallR[i] * gainR, 0, 255);
  }
  for (let i = 0; i < CROP_PIXELS; i++) {
    const bc = clamp(_canonB[i] * gainB, 0, 255);
    const gc = clamp(_canonG[i] * gainG, 0, 255);
    const rc = clamp(_canonR[i] * gainR, 0, 255);
    _canonB[i] = bc;
    _canonG[i] = gc;
    _canonR[i] = rc;
    _grayC[i] = 0.114 * bc + 0.587 * gc + 0.299 * rc;

    const bz = clamp(_zoomB[i] * gainB, 0, 255);
    const gz = clamp(_zoomG[i] * gainG, 0, 255);
    const rz = clamp(_zoomR[i] * gainR, 0, 255);
    _grayZ[i] = 0.114 * bz + 0.587 * gz + 0.299 * rz;
  }

  // 3. Fit local curved 2nd-order paper illumination model I_quad(x, y)
  const { darkInkFrac, paperP85 } = fitCurvedPaperSurface(_smallB, _smallG, _smallR, paperA, paperB);

  for (let i = 0; i < CROP_PIXELS; i++) {
    const invC = 1.0 / Math.max(_iQuadC[i], MIN_I_QUAD);
    const invZ = 1.0 / Math.max(_iQuadZ[i], MIN_I_QUAD);
    const lrc = _grayC[i] * invC;
    const lrz = _grayZ[i] * invZ;
    _lumRelC[i] = lrc;
    _lumRelZ[i] = lrz;
    _shadowOp[i] = clamp(1.0 - lrc, 0, 1);
    _coreZoom[i] = clamp(1.0 - lrz, 0, 1);
  }

  computePenumbraSharpness(_shadowOp, _penSharp);
  computePenumbraSharpness(_coreZoom, _seamGrad);

  // 4. Pack 64x64x8 NHWC float32 tensor in [0, 1]
  for (let i = 0; i < CROP_PIXELS; i++) {
    const invC = 1.0 / Math.max(_iQuadC[i], MIN_I_QUAD);
    const base = i << 3;
    crop[base + 0] = clamp(_canonR[i] * invC, 0, 1);
    crop[base + 1] = clamp(_canonG[i] * invC, 0, 1);
    crop[base + 2] = clamp(_canonB[i] * invC, 0, 1);
    crop[base + 3] = _shadowOp[i];
    crop[base + 4] = _penSharp[i];
    crop[base + 5] = _coreZoom[i];
    crop[base + 6] = _seamGrad[i];
    crop[base + 7] = _FINGER_GEOM_PRIOR_64[i];
  }

  // 5. Pack 6 contact-shadow physics scalars
  const coreOpacity = meanOverIndices(_coreZoom, ZOOM_CORE_INDICES);
  const penumbraSharpMean = meanOverIndices(_seamGrad, ZOOM_PERIM_INDICES);
  const gapLuminance = clamp(meanOverIndices(_lumRelZ, ZOOM_GAP_INDICES), 0, 1.2) / 1.2;
  const ringContrast = clamp(
    meanOverIndices(_lumRelC, CANON_OUTER_RING_INDICES) -
      meanOverIndices(_lumRelC, CANON_CORE_INDICES),
    -1,
    1,
  );

  const nearOp = meanOverIndices(_coreZoom, ZOOM_NEAR_SEAM_INDICES);
  const farOp = meanOverIndices(_coreZoom, ZOOM_FAR_SEAM_INDICES);
  for (let i = 0; i < ZOOM_PERIM_INDICES.length; i++) {
    _perimScratch[i] = _seamGrad[ZOOM_PERIM_INDICES[i]];
  }
  const perimP85 = quantileFloat32(_perimScratch, ZOOM_PERIM_INDICES.length, 0.85);
  const seamGradient = clamp(0.55 * perimP85 + 0.45 * Math.max(0, nearOp - farOp), 0, 1);
  const isDarkKey = estimateDarkKeyContext(rgba, width, height, keyQuadPx, darkInkFrac, paperP85);

  phys[0] = coreOpacity;
  phys[1] = penumbraSharpMean;
  phys[2] = gapLuminance;
  phys[3] = ringContrast;
  phys[4] = seamGradient;
  phys[5] = isDarkKey;

  return { crop, phys };
}

/**
 * Zero-dependency Float64 3x3 homography math and fast bilinear perspective warping
 * for 100% in-browser PaperSynthesia computer vision.
 */

export type Mat3 = Float64Array; // length 9, row-major [h0,h1,h2, h3,h4,h5, h6,h7,h8]

export interface Pt2 {
  x: number;
  y: number;
}

/** Multiply two row-major 3x3 matrices: C = A * B. */
export function mul3x3(A: Mat3, B: Mat3): Mat3 {
  const C = new Float64Array(9);
  const a0 = A[0], a1 = A[1], a2 = A[2];
  const a3 = A[3], a4 = A[4], a5 = A[5];
  const a6 = A[6], a7 = A[7], a8 = A[8];

  const b0 = B[0], b1 = B[1], b2 = B[2];
  const b3 = B[3], b4 = B[4], b5 = B[5];
  const b6 = B[6], b7 = B[7], b8 = B[8];

  C[0] = a0 * b0 + a1 * b3 + a2 * b6;
  C[1] = a0 * b1 + a1 * b4 + a2 * b7;
  C[2] = a0 * b2 + a1 * b5 + a2 * b8;

  C[3] = a3 * b0 + a4 * b3 + a5 * b6;
  C[4] = a3 * b1 + a4 * b4 + a5 * b7;
  C[5] = a3 * b2 + a4 * b5 + a5 * b8;

  C[6] = a6 * b0 + a7 * b3 + a8 * b6;
  C[7] = a6 * b1 + a7 * b4 + a8 * b7;
  C[8] = a6 * b2 + a7 * b5 + a8 * b8;
  return C;
}

/** Determinant of a row-major 3x3 matrix. */
function det3x3(H: Mat3): number {
  return (
    H[0] * (H[4] * H[8] - H[5] * H[7]) -
    H[1] * (H[3] * H[8] - H[5] * H[6]) +
    H[2] * (H[3] * H[7] - H[4] * H[6])
  );
}

/** Invert a row-major 3x3 matrix using cofactors; returns null if singular. */
export function invert3x3(H: Mat3): Mat3 | null {
  for (let idx = 0; idx < 9; idx++) {
    if (!Number.isFinite(H[idx])) return null;
  }
  const a = H[0], b = H[1], c = H[2];
  const d = H[3], e = H[4], f = H[5];
  const g = H[6], h = H[7], i = H[8];

  const c00 = e * i - f * h;
  const c01 = -(d * i - f * g);
  const c02 = d * h - e * g;

  const det = a * c00 + b * c01 + c * c02;
  if (!Number.isFinite(det) || Math.abs(det) < 1e-12) {
    return null;
  }

  const invDet = 1.0 / det;
  const inv = new Float64Array(9);
  inv[0] = c00 * invDet;
  inv[1] = -(b * i - c * h) * invDet;
  inv[2] = (b * f - c * e) * invDet;

  inv[3] = c01 * invDet;
  inv[4] = (a * i - c * g) * invDet;
  inv[5] = -(a * f - c * d) * invDet;

  inv[6] = c02 * invDet;
  inv[7] = -(a * h - b * g) * invDet;
  inv[8] = (a * e - b * d) * invDet;
  return inv;
}

/** Project a 2D point (x, y) through row-major homography H. */
export function applyHomography(H: Mat3, x: number, y: number): Pt2 {
  if (!Number.isFinite(x) || !Number.isFinite(y)) {
    return { x: 0, y: 0 };
  }
  const w = H[6] * x + H[7] * y + H[8];
  if (!Number.isFinite(w) || Math.abs(w) <= 1e-12) {
    return { x: 0, y: 0 };
  }
  const invW = 1.0 / w;
  const px = (H[0] * x + H[1] * y + H[2]) * invW;
  const py = (H[3] * x + H[4] * y + H[5]) * invW;
  if (!Number.isFinite(px) || !Number.isFinite(py)) {
    return { x: 0, y: 0 };
  }
  return { x: px, y: py };
}

/** Check that H is finite, non-singular, and maps all `pts` with consistent projective depth sign. */
export function hasConsistentCheirality(H: Mat3, pts: ReadonlyArray<Pt2>): boolean {
  for (let i = 0; i < 9; i++) {
    if (!Number.isFinite(H[i])) return false;
  }
  if (Math.abs(det3x3(H)) < 1e-12) return false;
  let pos = 0;
  let neg = 0;
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    if (!Number.isFinite(p.x) || !Number.isFinite(p.y)) return false;
    const w = H[6] * p.x + H[7] * p.y + H[8];
    if (!Number.isFinite(w) || Math.abs(w) <= 1e-7) return false;
    if (w > 0) pos++;
    else neg++;
    if (pos > 0 && neg > 0) return false;
  }
  return pos > 0 || neg > 0;
}

/** Build rectification matrix S mapping normalized sheet (u, v) -> rectified pixel (rx, ry). */
export function buildRectificationMatrix(
  uMin: number,
  uMax: number,
  vMin: number,
  vMax: number,
  outW: number,
  outH: number,
): Mat3 {
  const sx = outW / (uMax - uMin);
  const sy = outH / (vMax - vMin);
  const S = new Float64Array(9);
  S[0] = sx;
  S[2] = -uMin * sx;
  S[4] = sy;
  S[5] = -vMin * sy;
  S[8] = 1.0;
  return S;
}

/** Solve an 8x8 linear system M * x = rhs via Gaussian elimination with partial pivoting. */
function solve8x8(M: Float64Array, rhs: Float64Array): Float64Array | null {
  const n = 8;
  // Augmented copy [M | rhs]
  const aug = new Float64Array(n * (n + 1));
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      aug[r * 9 + c] = M[r * n + c];
    }
    aug[r * 9 + n] = rhs[r];
  }

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let pivotAbs = Math.abs(aug[col * 9 + col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(aug[r * 9 + col]);
      if (v > pivotAbs) {
        pivotAbs = v;
        pivotRow = r;
      }
    }
    if (!Number.isFinite(pivotAbs) || pivotAbs < 1e-12) {
      return null;
    }
    if (pivotRow !== col) {
      for (let c = col; c <= n; c++) {
        const tmp = aug[col * 9 + c];
        aug[col * 9 + c] = aug[pivotRow * 9 + c];
        aug[pivotRow * 9 + c] = tmp;
      }
    }
    const diag = aug[col * 9 + col];
    const invDiag = 1.0 / diag;
    for (let c = col; c <= n; c++) {
      aug[col * 9 + c] *= invDiag;
    }
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = aug[r * 9 + col];
      if (factor === 0) continue;
      for (let c = col; c <= n; c++) {
        aug[r * 9 + c] -= factor * aug[col * 9 + c];
      }
    }
  }

  const sol = new Float64Array(n);
  for (let r = 0; r < n; r++) {
    const val = aug[r * 9 + n];
    if (!Number.isFinite(val)) return null;
    sol[r] = val;
  }
  return sol;
}

/** Compute Hartley isotropic normalization matrix T and normalized points (mean=0, mean dist=sqrt(2)). */
function normalizePoints(
  pts: ReadonlyArray<Pt2>,
): { T: Mat3; norm: Pt2[]; meanDist: number } | null {
  const n = pts.length;
  if (n < 4) return null;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    const px = pts[i].x;
    const py = pts[i].y;
    if (!Number.isFinite(px) || !Number.isFinite(py)) return null;
    mx += px;
    my += py;
  }
  mx /= n;
  my /= n;

  let distSum = 0;
  for (let i = 0; i < n; i++) {
    distSum += Math.hypot(pts[i].x - mx, pts[i].y - my);
  }
  const meanDist = distSum / n;
  if (!Number.isFinite(meanDist) || meanDist < 1e-9) {
    return null;
  }

  const scale = Math.SQRT2 / meanDist;
  const T = new Float64Array(9);
  T[0] = scale;
  T[2] = -scale * mx;
  T[4] = scale;
  T[5] = -scale * my;
  T[8] = 1.0;

  const norm: Pt2[] = new Array(n);
  for (let i = 0; i < n; i++) {
    norm[i] = {
      x: (pts[i].x - mx) * scale,
      y: (pts[i].y - my) * scale,
    };
  }
  return { T, norm, meanDist };
}

/** Finalize denormalized homography H, guarding finiteness, scale, invertibility, and cheirality. */
function finalizeHomography(
  Hnorm: Mat3,
  Tsrc: Mat3,
  TdstInv: Mat3,
  srcPts: ReadonlyArray<Pt2>,
): Mat3 | null {
  const H = mul3x3(mul3x3(TdstInv, Hnorm), Tsrc);
  for (let i = 0; i < 9; i++) {
    if (!Number.isFinite(H[i])) return null;
  }
  const s = H[8];
  if (Math.abs(s) > 1e-12) {
    const invS = 1.0 / s;
    for (let i = 0; i < 9; i++) H[i] *= invS;
  } else {
    let maxAbs = 0;
    for (let i = 0; i < 9; i++) {
      const a = Math.abs(H[i]);
      if (a > maxAbs) maxAbs = a;
    }
    if (maxAbs < 1e-12) return null;
    const invM = 1.0 / maxAbs;
    for (let i = 0; i < 9; i++) H[i] *= invM;
  }
  if (!invert3x3(H)) return null;
  if (!hasConsistentCheirality(H, srcPts)) return null;
  return H;
}

/**
 * Compute exact 3x3 homography mapping 4 source points -> 4 destination points
 * using Hartley-normalized DLT and 8x8 partial-pivoting Gaussian elimination.
 */
export function computeHomography(
  src4: ReadonlyArray<Pt2>,
  dst4: ReadonlyArray<Pt2>,
): Mat3 | null {
  if (src4.length !== 4 || dst4.length !== 4) {
    return computeHomographyFromPoints(src4, dst4);
  }
  const ns = normalizePoints(src4);
  const nd = normalizePoints(dst4);
  if (!ns || !nd) return null;

  const A = new Float64Array(64);
  const b = new Float64Array(8);
  for (let i = 0; i < 4; i++) {
    const x = ns.norm[i].x;
    const y = ns.norm[i].y;
    const u = nd.norm[i].x;
    const v = nd.norm[i].y;

    const r0 = (2 * i) * 8;
    A[r0 + 0] = x;
    A[r0 + 1] = y;
    A[r0 + 2] = 1;
    A[r0 + 6] = -u * x;
    A[r0 + 7] = -u * y;
    b[2 * i] = u;

    const r1 = (2 * i + 1) * 8;
    A[r1 + 3] = x;
    A[r1 + 4] = y;
    A[r1 + 5] = 1;
    A[r1 + 6] = -v * x;
    A[r1 + 7] = -v * y;
    b[2 * i + 1] = v;
  }

  const h = solve8x8(A, b);
  if (!h) return null;

  const Hnorm = new Float64Array([
    h[0], h[1], h[2],
    h[3], h[4], h[5],
    h[6], h[7], 1.0,
  ]);
  const TdstInv = invert3x3(nd.T);
  if (!TdstInv) return null;
  const H = finalizeHomography(Hnorm, ns.T, TdstInv, src4);
  if (!H) return null;

  // Reject ill-conditioned / collinear 4-point solutions with excessive reprojection error
  const maxErr = 0.05 * Math.max(1.0, nd.meanDist);
  for (let i = 0; i < 4; i++) {
    const p = applyHomography(H, src4[i].x, src4[i].y);
    if (Math.hypot(p.x - dst4[i].x, p.y - dst4[i].y) > maxErr) {
      return null;
    }
  }
  return H;
}

/**
 * Compute least-squares 3x3 homography from N >= 4 point correspondences
 * using Hartley normalization and normal equations (A^T A h = A^T b).
 */
export function computeHomographyFromPoints(
  srcPts: ReadonlyArray<Pt2>,
  dstPts: ReadonlyArray<Pt2>,
): Mat3 | null {
  const n = Math.min(srcPts.length, dstPts.length);
  if (n < 4) return null;
  if (n === 4) {
    return computeHomography(srcPts.slice(0, 4), dstPts.slice(0, 4));
  }

  const sSlice = srcPts.length === n ? srcPts : srcPts.slice(0, n);
  const dSlice = dstPts.length === n ? dstPts : dstPts.slice(0, n);
  const ns = normalizePoints(sSlice);
  const nd = normalizePoints(dSlice);
  if (!ns || !nd) return null;

  // Accumulate 8x8 symmetric normal equations AtA and 8x1 Atb
  const AtA = new Float64Array(64);
  const Atb = new Float64Array(8);
  const row0 = new Float64Array(8);
  const row1 = new Float64Array(8);

  for (let i = 0; i < n; i++) {
    const x = ns.norm[i].x;
    const y = ns.norm[i].y;
    const u = nd.norm[i].x;
    const v = nd.norm[i].y;

    row0[0] = x; row0[1] = y; row0[2] = 1;
    row0[3] = 0; row0[4] = 0; row0[5] = 0;
    row0[6] = -u * x; row0[7] = -u * y;

    row1[0] = 0; row1[1] = 0; row1[2] = 0;
    row1[3] = x; row1[4] = y; row1[5] = 1;
    row1[6] = -v * x; row1[7] = -v * y;

    for (let r = 0; r < 8; r++) {
      const r0v = row0[r];
      const r1v = row1[r];
      Atb[r] += r0v * u + r1v * v;
      const base = r * 8;
      if (r0v !== 0) {
        for (let c = r; c < 8; c++) {
          AtA[base + c] += r0v * row0[c];
        }
      }
      if (r1v !== 0) {
        for (let c = r; c < 8; c++) {
          AtA[base + c] += r1v * row1[c];
        }
      }
    }
  }

  // Mirror upper triangle to lower triangle (no 1e-10 floor so rank-deficient collinear inputs fail cleanly)
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < r; c++) {
      AtA[r * 8 + c] = AtA[c * 8 + r];
    }
  }

  const h = solve8x8(AtA, Atb);
  if (!h) return null;

  const Hnorm = new Float64Array([
    h[0], h[1], h[2],
    h[3], h[4], h[5],
    h[6], h[7], 1.0,
  ]);
  const TdstInv = invert3x3(nd.T);
  if (!TdstInv) return null;
  return finalizeHomography(Hnorm, ns.T, TdstInv, sSlice);
}

/**
 * Deterministic RANSAC 3x3 homography estimator for N >= 4 correspondences.
 * Rejects outlier endpoints (e.g. finger-occluded black keys) before LSQ refit.
 */
export function computeHomographyRansac(
  srcPts: ReadonlyArray<Pt2>,
  dstPts: ReadonlyArray<Pt2>,
  reprojThresh = 5.5,
  maxIters = 72,
): { H: Mat3; inliers: number } | null {
  const n = Math.min(srcPts.length, dstPts.length);
  if (n < 4) return null;
  if (n === 4) {
    const H4 = computeHomography(srcPts.slice(0, 4), dstPts.slice(0, 4));
    return H4 ? { H: H4, inliers: 4 } : null;
  }

  const thresh2 = reprojThresh * reprojThresh;
  let bestCount = -1;
  let bestErrSum = Infinity;
  let bestMask: Uint8Array | null = null;
  let bestH: Mat3 | null = null;

  // Deterministic LCG PRNG for repeatable RANSAC draws
  let seed = 0x51a7b3d9 ^ (n * 2654435761);
  const nextInt = (bound: number): number => {
    seed = (Math.imul(seed, 1664525) + 1013904223) | 0;
    return (seed >>> 0) % bound;
  };

  const s4: Pt2[] = new Array(4);
  const d4: Pt2[] = new Array(4);
  const idx = new Int32Array(4);
  const mask = new Uint8Array(n);

  for (let it = 0; it < maxIters; it++) {
    // Pick 4 distinct indices
    let okPick = true;
    for (let k = 0; k < 4; k++) {
      let cand = nextInt(n);
      let tries = 0;
      while (tries < 12) {
        let dup = false;
        for (let p = 0; p < k; p++) {
          if (idx[p] === cand) {
            dup = true;
            break;
          }
        }
        if (!dup) break;
        cand = (cand + 1) % n;
        tries++;
      }
      for (let p = 0; p < k; p++) {
        if (idx[p] === cand) okPick = false;
      }
      idx[k] = cand;
      s4[k] = srcPts[cand];
      d4[k] = dstPts[cand];
    }
    if (!okPick) continue;

    const Hcand = computeHomography(s4, d4);
    if (!Hcand) continue;

    const wRef = Hcand[6] * s4[0].x + Hcand[7] * s4[0].y + Hcand[8];
    const sampleSign = wRef >= 0 ? 1 : -1;

    let cnt = 0;
    let errSum = 0;
    for (let i = 0; i < n; i++) {
      const sx = srcPts[i].x;
      const sy = srcPts[i].y;
      const w = Hcand[6] * sx + Hcand[7] * sy + Hcand[8];
      if (!Number.isFinite(w) || Math.abs(w) <= 1e-7 || (w > 0 ? 1 : -1) !== sampleSign) {
        mask[i] = 0;
        continue;
      }
      const invW = 1.0 / w;
      const px = (Hcand[0] * sx + Hcand[1] * sy + Hcand[2]) * invW;
      const py = (Hcand[3] * sx + Hcand[4] * sy + Hcand[5]) * invW;
      const dx = px - dstPts[i].x;
      const dy = py - dstPts[i].y;
      const e2 = dx * dx + dy * dy;
      if (Number.isFinite(e2) && e2 <= thresh2) {
        mask[i] = 1;
        cnt++;
        errSum += e2;
      } else {
        mask[i] = 0;
      }
    }

    if (cnt > bestCount || (cnt === bestCount && errSum < bestErrSum)) {
      bestCount = cnt;
      bestErrSum = errSum;
      bestH = Hcand;
      if (!bestMask) bestMask = new Uint8Array(n);
      bestMask.set(mask);
      if (bestCount === n && errSum < 1.0 * n) break;
    }
  }

  if (!bestH || !bestMask || bestCount < 4) {
    return null;
  }

  const inlSrc: Pt2[] = [];
  const inlDst: Pt2[] = [];
  for (let i = 0; i < n; i++) {
    if (bestMask[i]) {
      inlSrc.push(srcPts[i]);
      inlDst.push(dstPts[i]);
    }
  }
  const Hrefit = computeHomographyFromPoints(inlSrc, inlDst);
  if (!Hrefit) {
    return { H: bestH, inliers: bestCount };
  }
  return { H: Hrefit, inliers: inlSrc.length };
}

/**
 * Warp RGBA image via bilinear perspective mapping into Float32 RGB in [0, 1] (outW * outH * 3).
 * Out-of-bounds pixels receive constant (0, 0, 0).
 */
export function warpPerspectiveRgbFloat01(
  srcRgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  H_dstToSrc: Mat3,
  outW: number,
  outH: number,
  outRgb?: Float32Array,
): Float32Array {
  const needed = outW * outH * 3;
  const out = outRgb && outRgb.length >= needed ? outRgb : new Float32Array(needed);
  if (
    !Number.isFinite(srcW) ||
    !Number.isFinite(srcH) ||
    !Number.isFinite(outW) ||
    !Number.isFinite(outH) ||
    srcW <= 0 ||
    srcH <= 0 ||
    outW <= 0 ||
    outH <= 0 ||
    srcRgba.length < srcW * srcH * 4
  ) {
    out.fill(0, 0, Math.max(0, needed));
    return out;
  }

  const h0 = H_dstToSrc[0], h1 = H_dstToSrc[1], h2 = H_dstToSrc[2];
  const h3 = H_dstToSrc[3], h4 = H_dstToSrc[4], h5 = H_dstToSrc[5];
  const h6 = H_dstToSrc[6], h7 = H_dstToSrc[7], h8 = H_dstToSrc[8];

  const maxX = srcW - 1;
  const maxY = srcH - 1;
  const inv255 = 1.0 / 255.0;

  let oi = 0;
  for (let y = 0; y < outH; y++) {
    let px = h1 * y + h2;
    let py = h4 * y + h5;
    let pw = h7 * y + h8;

    for (let x = 0; x < outW; x++) {
      if (!Number.isFinite(pw) || Math.abs(pw) < 1e-9) {
        out[oi] = 0;
        out[oi + 1] = 0;
        out[oi + 2] = 0;
      } else {
        const invW = 1.0 / pw;
        const sx = px * invW;
        const sy = py * invW;
        if (!(sx >= 0 && sx <= maxX && sy >= 0 && sy <= maxY)) {
          out[oi] = 0;
          out[oi + 1] = 0;
          out[oi + 2] = 0;
        } else {
          const x0 = sx | 0;
          const y0 = sy | 0;
          const x1 = x0 < maxX ? x0 + 1 : maxX;
          const y1 = y0 < maxY ? y0 + 1 : maxY;
          const fx = sx - x0;
          const fy = sy - y0;
          const omx = 1.0 - fx;
          const omy = 1.0 - fy;
          const w00 = omx * omy;
          const w10 = fx * omy;
          const w01 = omx * fy;
          const w11 = fx * fy;

          const i00 = (y0 * srcW + x0) << 2;
          const i10 = (y0 * srcW + x1) << 2;
          const i01 = (y1 * srcW + x0) << 2;
          const i11 = (y1 * srcW + x1) << 2;

          out[oi] =
            (srcRgba[i00] * w00 + srcRgba[i10] * w10 + srcRgba[i01] * w01 + srcRgba[i11] * w11) *
            inv255;
          out[oi + 1] =
            (srcRgba[i00 + 1] * w00 +
              srcRgba[i10 + 1] * w10 +
              srcRgba[i01 + 1] * w01 +
              srcRgba[i11 + 1] * w11) *
            inv255;
          out[oi + 2] =
            (srcRgba[i00 + 2] * w00 +
              srcRgba[i10 + 2] * w10 +
              srcRgba[i01 + 2] * w01 +
              srcRgba[i11 + 2] * w11) *
            inv255;
        }
      }
      oi += 3;
      px += h0;
      py += h3;
      pw += h6;
    }
  }
  return out;
}

/**
 * Warp RGBA image via bilinear perspective mapping into both Uint8 grayscale and Uint8Clamped RGBA.
 * Out-of-bounds pixels receive constant light-paper value (240, 240, 240) so borders never look like dark ink.
 */
export function warpPerspectiveGray(
  srcRgba: Uint8ClampedArray,
  srcW: number,
  srcH: number,
  H_dstToSrc: Mat3,
  outW: number,
  outH: number,
  outGray?: Uint8Array,
  outRgba?: Uint8ClampedArray,
): { gray: Uint8Array; rgba: Uint8ClampedArray } {
  const nPix = outW * outH;
  const gray = outGray && outGray.length >= nPix ? outGray : new Uint8Array(nPix);
  const rgba =
    outRgba && outRgba.length >= nPix * 4 ? outRgba : new Uint8ClampedArray(nPix * 4);
  if (
    !Number.isFinite(srcW) ||
    !Number.isFinite(srcH) ||
    !Number.isFinite(outW) ||
    !Number.isFinite(outH) ||
    srcW <= 0 ||
    srcH <= 0 ||
    outW <= 0 ||
    outH <= 0 ||
    srcRgba.length < srcW * srcH * 4
  ) {
    gray.fill(240, 0, Math.max(0, nPix));
    for (let i = 0; i < nPix * 4; i += 4) {
      rgba[i] = 240;
      rgba[i + 1] = 240;
      rgba[i + 2] = 240;
      rgba[i + 3] = 255;
    }
    return { gray, rgba };
  }

  const h0 = H_dstToSrc[0], h1 = H_dstToSrc[1], h2 = H_dstToSrc[2];
  const h3 = H_dstToSrc[3], h4 = H_dstToSrc[4], h5 = H_dstToSrc[5];
  const h6 = H_dstToSrc[6], h7 = H_dstToSrc[7], h8 = H_dstToSrc[8];

  const maxX = srcW - 1;
  const maxY = srcH - 1;

  let gi = 0;
  let ri = 0;
  for (let y = 0; y < outH; y++) {
    let px = h1 * y + h2;
    let py = h4 * y + h5;
    let pw = h7 * y + h8;

    for (let x = 0; x < outW; x++) {
      if (!Number.isFinite(pw) || Math.abs(pw) < 1e-9) {
        gray[gi] = 240;
        rgba[ri] = 240;
        rgba[ri + 1] = 240;
        rgba[ri + 2] = 240;
        rgba[ri + 3] = 255;
      } else {
        const invW = 1.0 / pw;
        const sx = px * invW;
        const sy = py * invW;
        if (!(sx >= 0 && sx <= maxX && sy >= 0 && sy <= maxY)) {
          gray[gi] = 240;
          rgba[ri] = 240;
          rgba[ri + 1] = 240;
          rgba[ri + 2] = 240;
          rgba[ri + 3] = 255;
        } else {
          const x0 = sx | 0;
          const y0 = sy | 0;
          const x1 = x0 < maxX ? x0 + 1 : maxX;
          const y1 = y0 < maxY ? y0 + 1 : maxY;
          const fx = sx - x0;
          const fy = sy - y0;
          const omx = 1.0 - fx;
          const omy = 1.0 - fy;
          const w00 = omx * omy;
          const w10 = fx * omy;
          const w01 = omx * fy;
          const w11 = fx * fy;

          const i00 = (y0 * srcW + x0) << 2;
          const i10 = (y0 * srcW + x1) << 2;
          const i01 = (y1 * srcW + x0) << 2;
          const i11 = (y1 * srcW + x1) << 2;

          const r =
            (srcRgba[i00] * w00 + srcRgba[i10] * w10 + srcRgba[i01] * w01 + srcRgba[i11] * w11 + 0.5) |
            0;
          const g =
            (srcRgba[i00 + 1] * w00 +
              srcRgba[i10 + 1] * w10 +
              srcRgba[i01 + 1] * w01 +
              srcRgba[i11 + 1] * w11 +
              0.5) |
            0;
          const b =
            (srcRgba[i00 + 2] * w00 +
              srcRgba[i10 + 2] * w10 +
              srcRgba[i01 + 2] * w01 +
              srcRgba[i11 + 2] * w11 +
              0.5) |
            0;

          rgba[ri] = r;
          rgba[ri + 1] = g;
          rgba[ri + 2] = b;
          rgba[ri + 3] = 255;
          gray[gi] = (77 * r + 150 * g + 29 * b + 128) >> 8;
        }
      }
      gi += 1;
      ri += 4;
      px += h0;
      py += h3;
      pw += h6;
    }
  }
  return { gray, rgba };
}

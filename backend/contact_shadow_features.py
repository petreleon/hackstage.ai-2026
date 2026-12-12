"""Bent-paper contact-shadow & fine-grained penumbra feature extractor.

Pure `numpy` + `cv2` implementation targeting < 0.4 ms/finger on CPU.
Designed to remain invariant to arched, bowed, V-creased, or S-waved A4 paper
lighting gradients by fitting a local curved 2nd-order paper illumination model:

    I_quad(x, y) = a + b*x + c*y + d*x^2 + e*x*y + f*y^2

using robust MAD-trimmed least squares over non-skin, non-black-ink outer paper
pixels around each fingertip ROI.

Outputs from `extract_bent_contact_shadow_crop(...)`:
  1. `crop_64x64x8_f32`: `(64, 64, 8)` float32 tensor in `[0, 1]`:
       ch0: r_norm              - R / I_quad
       ch1: g_norm              - G / I_quad
       ch2: b_norm              - B / I_quad
       ch3: shadow_opacity      - clip(1 - gray / I_quad, 0, 1) (FSD-inspired fine opacity)
       ch4: penumbra_sharpness  - edge hardness / multi-scale DoG + Sobel of shadow_opacity
       ch5: contact_core_zoom   - 2.2x zoomed shadow_opacity centered on fingertip-pad seam
       ch6: contact_seam_grad   - 2.2x zoomed seam sharpness / gradient (0mm contact vs air gap)
       ch7: finger_geom_prior   - scale-free 2D fingertip pad & distal shaft geometric prior
  2. `phys_6_f32`: `(6,)` float32 vector:
       [core_opacity, penumbra_sharpness_mean, gap_luminance,
        ring_contrast, seam_gradient, is_dark_key_context]
  3. `pseudo_shadow_mask_16x16_f32`: `(16, 16, 1)` float32 soft `[0..1]` local contact-shadow
       target map centered on the shadow core directly under the fingertip pad.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple, Union

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Public Constants & Schema
# ---------------------------------------------------------------------------
CROP_SIZE: int = 64
CROP_CHANNELS: int = 8
PHYS_DIM: int = 6
MASK_SIZE: int = 16

CHANNEL_NAMES: Tuple[str, ...] = (
    "r_norm",
    "g_norm",
    "b_norm",
    "shadow_opacity",
    "penumbra_sharpness",
    "contact_core_zoom",
    "contact_seam_grad",
    "finger_geom_prior",
)

PHYS_FEATURE_NAMES: Tuple[str, ...] = (
    "core_opacity",
    "penumbra_sharpness_mean",
    "gap_luminance",
    "ring_contrast",
    "seam_gradient",
    "is_dark_key_context",
)

# Canonical crop span in units of `finger_scale_px` around TIP=(0, 0)
CANON_X_MIN: float = -2.20
CANON_X_MAX: float = 2.20
CANON_Y_MIN: float = -2.65
CANON_Y_MAX: float = 1.75
CANON_SPAN: float = 4.40

# 2.2x zoomed fingertip-pad seam span (4.40 / 2.00 = 2.2x)
ZOOM_X_MIN: float = -1.00
ZOOM_X_MAX: float = 1.00
ZOOM_Y_MIN: float = -1.30
ZOOM_Y_MAX: float = 0.70
ZOOM_SPAN: float = 2.00

MIN_FINGER_SCALE_PX: float = 6.0
DEFAULT_FINGER_SCALE_PX: float = 22.0
MIN_I_QUAD: float = 12.0

Point2D = Union[Tuple[float, float], Sequence[float], np.ndarray]

# ---------------------------------------------------------------------------
# Precomputed Spatial Grids, Quadratic Bases & Masks (Zero Per-Call Overhead)
# ---------------------------------------------------------------------------
_FIT_SIZE: int = 16  # 16x16 = 256 samples for <0.05 ms robust quadratic surface fit
_EYE6_REG: np.ndarray = np.diag([1e-6, 1e-4, 1e-4, 2e-4, 2e-4, 2e-4]).astype(np.float64)


def _make_grid(n: int, x_min: float, x_max: float, y_min: float, y_max: float) -> Tuple[np.ndarray, np.ndarray]:
    xs = x_min + ((np.arange(n, dtype=np.float32) + 0.5) / float(n)) * (x_max - x_min)
    ys = y_min + ((np.arange(n, dtype=np.float32) + 0.5) / float(n)) * (y_max - y_min)
    return np.meshgrid(xs, ys)


def _quad_basis(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Build normalized quadratic basis [1, x, y, x^2, xy, y^2] with x, y scaled to ~[-1, 1]."""
    x = (u / 2.20).astype(np.float64).ravel()
    y = ((v + 0.45) / 2.20).astype(np.float64).ravel()
    return np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])


_U_64, _V_64 = _make_grid(CROP_SIZE, CANON_X_MIN, CANON_X_MAX, CANON_Y_MIN, CANON_Y_MAX)
_UZ_64, _VZ_64 = _make_grid(CROP_SIZE, ZOOM_X_MIN, ZOOM_X_MAX, ZOOM_Y_MIN, ZOOM_Y_MAX)
_U_16, _V_16 = _make_grid(_FIT_SIZE, CANON_X_MIN, CANON_X_MAX, CANON_Y_MIN, CANON_Y_MAX)

_BASIS_16_F64: np.ndarray = _quad_basis(_U_16, _V_16)  # (256, 6)

# Precomputed 2D polynomial terms on 64x64 canonical & zoom grids (avoids macOS Accelerate matmul FPE warnings & faster!)
def _poly_terms_2d(u: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = (u / 2.20).astype(np.float32)
    y = ((v + 0.45) / 2.20).astype(np.float32)
    return x, y, (x * x).astype(np.float32), (x * y).astype(np.float32), (y * y).astype(np.float32)


_XC_64, _YC_64, _X2C_64, _XYC_64, _Y2C_64 = _poly_terms_2d(_U_64, _V_64)
_XZ_64, _YZ_64, _X2Z_64, _XYZ_64, _Y2Z_64 = _poly_terms_2d(_UZ_64, _VZ_64)

# Finger shaft capsule distance: distal pad at (0, -0.25) -> shaft at (0, +2.0)
def _shaft_dist(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    vc = np.clip(v, -0.25, 2.00)
    return np.sqrt(u * u + (v - vc) * (v - vc))


_SHAFT_DIST_16: np.ndarray = _shaft_dist(_U_16, _V_16)
_OUTER_PAPER_MASK_16: np.ndarray = (_SHAFT_DIST_16 >= 0.92).ravel()

# Channel 7: Scale-free geometric prior (fingertip pad disk + distal shaft)
_R_TIP_64: np.ndarray = np.sqrt(_U_64 * _U_64 + _V_64 * _V_64)
_SHAFT_DIST_64: np.ndarray = _shaft_dist(_U_64, _V_64)
_FINGER_GEOM_PRIOR_64: np.ndarray = np.clip(
    0.65 * np.exp(-(_R_TIP_64 / 0.55) ** 2)
    + 0.35 * np.exp(-(_SHAFT_DIST_64 / 0.55) ** 2),
    0.0,
    1.0,
).astype(np.float32)

# Soft spatial window for 16x16 pseudo contact-shadow supervision target (aligned with canonical crop)
_PSEUDO_WINDOW_64: np.ndarray = np.exp(
    -((_U_64 / 1.05) ** 2 + ((_V_64 + 0.30) / 0.95) ** 2)
).astype(np.float32)
# Suppress proximal finger interior in pseudo mask so target focuses strictly on paper shadow under/around tip
_PROXIMAL_SKIN_SUPPRESS_64: np.ndarray = (
    1.0 - 0.85 * np.exp(-((_U_64 / 0.42) ** 2 + (np.maximum(_V_64 - 0.15, 0.0) / 0.90) ** 2))
).astype(np.float32)
_PSEUDO_WEIGHT_64: np.ndarray = (_PSEUDO_WINDOW_64 * _PROXIMAL_SKIN_SUPPRESS_64).astype(np.float32)

# Precomputed physics scalar regions (on 64x64 zoom & canonical grids)
# 1. Core contact crescent immediately under/distal to fingertip pad (zoom grid)
_ZOOM_CORE_MASK: np.ndarray = (
    (_UZ_64 >= -0.55) & (_UZ_64 <= 0.55) & (_VZ_64 >= -0.68) & (_VZ_64 <= 0.08)
)
# 2. Penumbra perimeter ring around fingertip contact zone (zoom grid)
_RZ_SEAM: np.ndarray = np.sqrt(_UZ_64 * _UZ_64 + (_VZ_64 + 0.25) ** 2)
_ZOOM_PERIM_MASK: np.ndarray = (_RZ_SEAM >= 0.14) & (_RZ_SEAM <= 0.88)
# 3. Thin air-gap band right at fingertip distal boundary (zoom grid)
_ZOOM_GAP_MASK: np.ndarray = (
    (_UZ_64 >= -0.42) & (_UZ_64 <= 0.42) & (_VZ_64 >= -0.38) & (_VZ_64 <= 0.06)
)
# 4. Distal seam profile strip (for directional seam contrast)
_ZOOM_NEAR_SEAM_MASK: np.ndarray = (
    (_UZ_64 >= -0.45) & (_UZ_64 <= 0.45) & (_VZ_64 >= -0.45) & (_VZ_64 <= -0.05)
)
_ZOOM_FAR_SEAM_MASK: np.ndarray = (
    (_UZ_64 >= -0.55) & (_UZ_64 <= 0.55) & (_VZ_64 >= -1.15) & (_VZ_64 <= -0.65)
)
# 5. Outer ring vs core on canonical grid
_CANON_OUTER_RING_MASK: np.ndarray = (_SHAFT_DIST_64 >= 1.15) & (_SHAFT_DIST_64 <= 2.05)
_CANON_CORE_MASK: np.ndarray = (_R_TIP_64 <= 0.65) & (_V_64 <= 0.15)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------
def _as_pt2(pt: Point2D) -> np.ndarray:
    if pt is None:
        return np.empty(0, dtype=np.float64)
    try:
        arr = np.asarray(pt, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return np.empty(0, dtype=np.float64)
    return arr[:2]


def _parse_quad4(key_quad_px: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Validate and return `(4, 2)` float64 quad if finite, else None."""
    if key_quad_px is None:
        return None
    try:
        q_arr = np.asarray(key_quad_px, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if q_arr.ndim == 2 and q_arr.shape[0] >= 4 and q_arr.shape[1] >= 2:
        q = q_arr[:4, :2]
    elif q_arr.ndim == 1 and q_arr.size >= 8 and q_arr.size % 2 == 0:
        q = q_arr.reshape(-1, 2)[:4]
    else:
        return None
    if not np.all(np.isfinite(q)):
        return None
    return q


def _resolve_basis_and_scale(
    tip_px: Point2D,
    dip_px: Optional[Point2D] = None,
    key_quad_px: Optional[np.ndarray] = None,
    finger_scale_px: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Resolve fingertip center, orthonormal image-plane basis (e_x, e_y), and `s_finger_px`.

    Canonical `-Y` in the crop points along `d_up` (from DIP -> TIP, or along the
    individual bent key's local vertical axis if `dip_px` is omitted).
    """
    p_tip = _as_pt2(tip_px)
    if p_tip.size < 2 or not np.all(np.isfinite(p_tip)):
        p_tip = np.array([0.0, 0.0], dtype=np.float64)

    key_axis: Optional[np.ndarray] = None
    key_width_px: float = 0.0
    q = _parse_quad4(key_quad_px)
    if q is not None:
        tl, tr, br, bl = q[0], q[1], q[2], q[3]
        w_top = float(np.linalg.norm(tr - tl))
        w_bot = float(np.linalg.norm(br - bl))
        key_width_px = 0.5 * (w_top + w_bot)
        # Upward along the key (bottom rail -> top rail) matches playing finger direction
        v_up = 0.5 * ((tl - bl) + (tr - br))
        n_up = float(np.linalg.norm(v_up))
        if n_up > 1e-3:
            key_axis = v_up / n_up

    d_up: Optional[np.ndarray] = None
    d_tip_dip: float = 0.0
    if dip_px is not None:
        p_dip = _as_pt2(dip_px)
        if p_dip.size >= 2 and np.all(np.isfinite(p_dip)):
            vec = p_tip - p_dip
            d_tip_dip = float(np.linalg.norm(vec))
            if d_tip_dip > 2.5:
                cand_up = vec / d_tip_dip
                # Guard against inverted DIP->TIP vectors (e.g., knuckles mistaken for tips
                # on low-oblique front cameras) pointing away from the black-key rail.
                if key_axis is not None and float(np.dot(cand_up, key_axis)) < -0.25:
                    d_up = key_axis
                else:
                    d_up = cand_up

    if d_up is None:
        d_up = key_axis if key_axis is not None else np.array([0.0, -1.0], dtype=np.float64)

    fs_val = float("nan")
    if finger_scale_px is not None and not isinstance(finger_scale_px, bool):
        try:
            fs_val = float(finger_scale_px)
        except (TypeError, ValueError):
            fs_val = float("nan")
    if math.isfinite(fs_val):
        s_px = max(fs_val, MIN_FINGER_SCALE_PX)
    elif d_tip_dip > 1e-3:
        floor_k = 0.36 * key_width_px if key_width_px > 6.0 else 0.0
        s_px = max(d_tip_dip, floor_k, 10.0)
    elif key_width_px > 6.0:
        s_px = max(0.42 * key_width_px, 12.0)
    else:
        s_px = DEFAULT_FINGER_SCALE_PX

    # Canonical -Y is d_up => canonical +Y is -d_up; right-handed basis (det = +1)
    e_y = -d_up
    e_x = np.array([e_y[1], -e_y[0]], dtype=np.float64)
    return p_tip, e_x, e_y, s_px


def _build_inverse_affine(
    p_tip: np.ndarray,
    e_x: np.ndarray,
    e_y: np.ndarray,
    s_px: float,
    x_min: float,
    y_min: float,
    span: float,
    out_size: int = CROP_SIZE,
) -> np.ndarray:
    """Build 2x3 inverse affine matrix mapping crop (col, row) -> source (x, y)."""
    step = (span * s_px) / float(out_size)
    u0 = x_min + 0.5 * span / float(out_size)
    v0 = y_min + 0.5 * span / float(out_size)
    origin = p_tip + (u0 * s_px) * e_x + (v0 * s_px) * e_y
    m = np.empty((2, 3), dtype=np.float64)
    m[0, 0] = step * e_x[0]
    m[1, 0] = step * e_x[1]
    m[0, 1] = step * e_y[0]
    m[1, 1] = step * e_y[1]
    m[0, 2] = origin[0]
    m[1, 2] = origin[1]
    return m


def _fast_quantile(vals: np.ndarray, q: float) -> float:
    """Fast O(N) quantile via np.partition (3-4x faster than np.percentile on small 1D arrays)."""
    n = vals.size
    if n == 0:
        return 0.0
    k = min(n - 1, max(0, int(round(q * (n - 1)))))
    return float(np.partition(vals, k)[k])


def _estimate_paper_wb_gains(small_bgr_f32: np.ndarray) -> Tuple[np.ndarray, Tuple[float, float]]:
    """Estimate paper-anchored BGR white-balance gains & white-balanced paper Lab (a, b).

    Selects the brightest non-dark, low-saturation outer paper pixels inside the 16x16 ROI
    so cool-blue stage lighting (`B > R`) or warm tungsten casts normalize cleanly back to
    neutral white before `I_quad` fitting, skin masking, and `r_norm/g_norm/b_norm`.
    """
    b_s = small_bgr_f32[:, :, 0].ravel()
    g_s = small_bgr_f32[:, :, 1].ravel()
    r_s = small_bgr_f32[:, :, 2].ravel()
    y_s = 0.114 * b_s + 0.587 * g_s + 0.299 * r_s

    outer = _OUTER_PAPER_MASK_16
    y_out = y_s[outer]
    p85 = _fast_quantile(y_out, 0.85) if y_out.size > 0 else 0.0
    if p85 < 24.0:
        return np.ones(3, dtype=np.float32), (128.0, 128.0)

    bright_mask = outer & (y_s >= max(18.0, 0.55 * p85))
    n_bright = int(np.count_nonzero(bright_mask))
    if n_bright < 10:
        bright_mask = outer & (y_s >= max(14.0, 0.40 * p85))
        n_bright = int(np.count_nonzero(bright_mask))
    if n_bright < 8:
        return np.ones(3, dtype=np.float32), (128.0, 128.0)

    # Prefer low-saturation bright outer pixels (clean paper rather than skin/colored sleeves)
    bb = b_s[bright_mask]
    gb = g_s[bright_mask]
    rb = r_s[bright_mask]
    c_max = np.maximum(np.maximum(bb, gb), rb)
    c_min = np.minimum(np.minimum(bb, gb), rb)
    sat = (c_max - c_min) / np.maximum(c_max, 20.0)
    sat_cut = min(0.40, _fast_quantile(sat, 0.65) + 0.06)
    low_sat = sat <= sat_cut
    if int(np.count_nonzero(low_sat)) >= 10:
        bb, gb, rb = bb[low_sat], gb[low_sat], rb[low_sat]

    med_b = _fast_quantile(bb, 0.50)
    med_g = _fast_quantile(gb, 0.50)
    med_r = _fast_quantile(rb, 0.50)
    if min(med_b, med_g, med_r) < 15.0:
        return np.ones(3, dtype=np.float32), (128.0, 128.0)

    mean_c = (med_b + med_g + med_r) / 3.0
    gains = np.clip(
        np.array([mean_c / med_b, mean_c / med_g, mean_c / med_r], dtype=np.float32),
        0.65,
        1.55,
    )

    # Compute white-balanced paper reference (a_paper, b_paper) in OpenCV 8-bit Lab
    wb_med = np.clip(
        np.round(np.array([[[med_b * gains[0], med_g * gains[1], med_r * gains[2]]]], dtype=np.float32)),
        0.0,
        255.0,
    ).astype(np.uint8)
    paper_lab = cv2.cvtColor(wb_med, cv2.COLOR_BGR2LAB)[0, 0]
    return gains, (float(paper_lab[1]), float(paper_lab[2]))


def _detect_warm_skin_mask(
    b: np.ndarray,
    g: np.ndarray,
    r: np.ndarray,
    *,
    paper_ab: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """Blue-light-safe paper-relative skin mask on white-balanced float32 BGR channels in [0..255].

    Combines warm-skin chromaticity on the paper-white-balanced ROI with OpenCV Lab
    chroma distance from the local paper reference `(a_paper, b_paper)` so hands remain
    cleanly masked even under heavy cool-blue (`B > R`) stage illumination.
    """
    rgb_sum = np.maximum(r + g + b, 30.0)
    rb = r - b
    rg = r - g
    # 1. Warm chromaticity cue on white-balanced ROI (excludes neutral white/gray/black paper)
    warm_skin = (
        (rb > 0.11 * rgb_sum)
        & (rb >= 14.0)
        & (rg >= 4.0)
        & (r > 52.0)
    )

    # 2. Lab chroma distance from local white-balanced paper color
    pa, pb = paper_ab if paper_ab is not None else (128.0, 128.0)
    bgr_u8 = np.clip(np.stack([b, g, r], axis=-1), 0.0, 255.0).astype(np.uint8)
    lab = cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2LAB)
    l_ch = lab[:, :, 0]
    da = lab[:, :, 1].astype(np.float32) - float(pa)
    db = lab[:, :, 2].astype(np.float32) - float(pb)
    chroma_dist = np.sqrt(da * da + db * db)
    # Luminance gate (>= 48) prevents dark printed black keys from triggering on sensor chroma noise
    lab_skin = (l_ch >= 48) & (
        ((chroma_dist >= 12.5) & (da >= 3.5))
        | ((chroma_dist >= 16.5) & (db >= 2.0) & (da >= -1.0))
    )
    return warm_skin | lab_skin


def _fit_curved_paper_surface(
    small_bgr_wb_f32: np.ndarray,
    gray_64: np.ndarray,
    paper_ab: Tuple[float, float] = (128.0, 128.0),
) -> Tuple[np.ndarray, np.ndarray, float, float, np.ndarray]:
    """Fit 2nd-order local curved paper illumination surface `I_quad(x, y)` via robust LSQ.

    Uses a 16x16 white-balanced grid over non-skin, non-black-ink outer paper pixels so
    curved paper gradients (arches, bows, V-creases) are factored out in < 0.06 ms.

    Returns:
        (i_quad_canon_64, i_quad_zoom_64, dark_ink_frac, paper_ref_p85, skin_mask_16)
    """
    b_s = small_bgr_wb_f32[:, :, 0]
    g_s = small_bgr_wb_f32[:, :, 1]
    r_s = small_bgr_wb_f32[:, :, 2]
    y_s = (0.114 * b_s + 0.587 * g_s + 0.299 * r_s).ravel().astype(np.float64)

    skin_16 = _detect_warm_skin_mask(b_s, g_s, r_s, paper_ab=paper_ab)
    skin_s = skin_16.ravel()
    cand = _OUTER_PAPER_MASK_16 & (~skin_s)
    if int(np.count_nonzero(cand)) < 18:
        cand = _OUTER_PAPER_MASK_16

    cand_vals = y_s[cand]
    p85 = _fast_quantile(cand_vals, 0.85) if cand_vals.size > 0 else _fast_quantile(gray_64.ravel(), 0.85)
    if not math.isfinite(p85):
        p85 = MIN_I_QUAD
    p85 = max(p85, MIN_I_QUAD)

    # Exclude black printed keys / dividers (< 44% of local bright paper)
    ink_thresh = max(10.0, 0.44 * p85)
    dark_ink_mask = cand & (y_s < ink_thresh)
    n_cand = max(int(np.count_nonzero(cand)), 1)
    dark_ink_frac = float(np.count_nonzero(dark_ink_mask)) / float(n_cand)

    paper_mask = cand & (y_s >= ink_thresh)
    n_paper = int(np.count_nonzero(paper_mask))

    if n_paper < 12:
        # Finger is mostly surrounded by dark printed black-key ink or desk:
        # use high percentile of non-skin outer pixels as safe flat paper ceiling.
        fallback_val = max(_fast_quantile(cand_vals, 0.90) if cand_vals.size > 0 else p85, MIN_I_QUAD)
        i_canon = np.full((CROP_SIZE, CROP_SIZE), fallback_val, dtype=np.float32)
        i_zoom = np.full((CROP_SIZE, CROP_SIZE), fallback_val, dtype=np.float32)
        return i_canon, i_zoom, dark_ink_frac, p85, skin_16

    A = _BASIS_16_F64[paper_mask]
    yv = y_s[paper_mask]

    # Pass 1: regularized normal equations (6x6), using einsum to avoid macOS Accelerate FPE warnings
    try:
        ata = np.einsum("ni,nj->ij", A, A, optimize=False) + _EYE6_REG
        aty = np.einsum("ni,n->i", A, yv, optimize=False)
        coef = np.linalg.solve(ata, aty)
        if not np.all(np.isfinite(coef)):
            raise np.linalg.LinAlgError("Non-finite quadratic fit coefficients")
        # Pass 2: MAD-trimmed robust refit (rejects cast shadow patches on outer paper)
        pred = np.einsum("ni,i->n", A, coef, optimize=False)
        resid = yv - pred
        # Asymmetric trim: reject dark cast-shadow outliers aggressively, keep lit paper
        abs_r = np.abs(resid)
        mad = float(1.4826 * np.median(abs_r)) + 1.5
        inliers = (resid >= -max(5.0, 1.8 * mad)) & (resid <= max(8.0, 2.6 * mad))
        if int(np.count_nonzero(inliers)) >= 12:
            Ai = A[inliers]
            yi = yv[inliers]
            ata_i = np.einsum("ni,nj->ij", Ai, Ai, optimize=False) + _EYE6_REG
            aty_i = np.einsum("ni,n->i", Ai, yi, optimize=False)
            coef_refit = np.linalg.solve(ata_i, aty_i)
            if np.all(np.isfinite(coef_refit)):
                coef = coef_refit
    except np.linalg.LinAlgError:
        coef = np.array([p85, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    c0, c1, c2, c3, c4, c5 = (float(coef[0]), float(coef[1]), float(coef[2]),
                              float(coef[3]), float(coef[4]), float(coef[5]))
    floor_v = max(MIN_I_QUAD, 0.35 * p85)
    ceil_v = min(255.0, max(p85 * 1.45, floor_v + 15.0))

    i_canon = np.clip(
        c0 + c1 * _XC_64 + c2 * _YC_64 + c3 * _X2C_64 + c4 * _XYC_64 + c5 * _Y2C_64,
        floor_v,
        ceil_v,
    ).astype(np.float32)
    i_zoom = np.clip(
        c0 + c1 * _XZ_64 + c2 * _YZ_64 + c3 * _X2Z_64 + c4 * _XYZ_64 + c5 * _Y2Z_64,
        floor_v,
        ceil_v,
    ).astype(np.float32)
    return i_canon, i_zoom, dark_ink_frac, p85, skin_16


def _compute_penumbra_sharpness(opacity_map: np.ndarray) -> np.ndarray:
    """Compute fine-grained shadow-edge sharpness (DoG + Sobel magnitude) in [0, 1].

    0mm contact shadows exhibit crisp high-frequency penumbra boundaries directly at
    the fingertip-paper seam; hovering shadows exhibit soft, low-gradient blur.
    """
    blur_fine = cv2.GaussianBlur(opacity_map, (3, 3), 0.75)
    blur_coarse = cv2.GaussianBlur(opacity_map, (9, 9), 2.40)
    dog = np.abs(blur_fine - blur_coarse)
    gx = cv2.Sobel(blur_fine, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur_fine, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy) * 0.25
    sharp = 2.4 * dog + 1.4 * grad_mag
    return np.clip(sharp, 0.0, 1.0).astype(np.float32)


def _estimate_dark_key_context(
    frame_bgr: np.ndarray,
    key_quad_px: Optional[np.ndarray],
    dark_ink_frac: float,
    paper_ref_p85: float,
) -> float:
    """Return [0..1] estimate of whether the fingertip lies on/adjacent to a black key."""
    score = float(np.clip(dark_ink_frac * 1.8, 0.0, 1.0)) if math.isfinite(dark_ink_frac) else 0.0
    q = _parse_quad4(key_quad_px)
    if q is None:
        return score

    # Sample 3 interior points near the upper/middle key body (away from finger tip)
    h, w = frame_bgr.shape[:2]
    tl, tr, br, bl = q[0], q[1], q[2], q[3]
    top_mid = 0.5 * (tl + tr)
    bot_mid = 0.5 * (bl + br)
    luma_samples = []
    for alpha in (0.18, 0.32, 0.48):
        pt = (1.0 - alpha) * top_mid + alpha * bot_mid
        if not (math.isfinite(float(pt[0])) and math.isfinite(float(pt[1]))):
            continue
        xi = int(round(pt[0]))
        yi = int(round(pt[1]))
        if 0 <= xi < w and 0 <= yi < h:
            bgr = frame_bgr[yi, xi]
            luma = 0.114 * float(bgr[0]) + 0.587 * float(bgr[1]) + 0.299 * float(bgr[2])
            if math.isfinite(luma):
                luma_samples.append(luma)
    if luma_samples:
        med_luma = float(np.median(luma_samples))
        key_dark = float(np.clip(1.0 - med_luma / max(paper_ref_p85 * 0.72, 18.0), 0.0, 1.0))
        score = max(score, key_dark)
    return float(np.clip(score, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def extract_bent_contact_shadow_crop(
    frame_bgr: np.ndarray,
    tip_px: Point2D,
    dip_px: Optional[Point2D] = None,
    key_quad_px: Optional[np.ndarray] = None,
    finger_scale_px: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract bent-paper-invariant contact-shadow crop, physics features & pseudo shadow mask.

    Args:
        frame_bgr: Source BGR uint8 (or float32) camera frame `(H, W, 3)`.
        tip_px: Fingertip `(x, y)` pixel coordinates in `frame_bgr`.
        dip_px: Optional DIP joint `(x, y)` pixel coordinates for finger axis alignment.
        key_quad_px: Optional `(4, 2)` `[TL, TR, BR, BL]` individual bent-key polygon from
            `IndividualKeyTracker`, used for axis fallback, scale floor & dark-key context.
        finger_scale_px: Optional explicit distal phalanx scale in pixels.

    Returns:
        `(crop_64x64x8_f32, phys_6_f32, pseudo_shadow_mask_16x16_f32)` with shapes:
          - `crop_64x64x8_f32`: `(64, 64, 8)` float32 in `[0, 1]`
          - `phys_6_f32`: `(6,)` float32
          - `pseudo_shadow_mask_16x16_f32`: `(16, 16, 1)` float32 in `[0, 1]`
    """
    try:
        arr_bgr = np.asarray(frame_bgr)
    except Exception:
        arr_bgr = np.empty(0, dtype=np.uint8)
    p_tip_raw = _as_pt2(tip_px)
    if (
        arr_bgr.ndim != 3
        or arr_bgr.shape[0] <= 0
        or arr_bgr.shape[1] <= 0
        or arr_bgr.shape[2] < 3
        or not np.issubdtype(arr_bgr.dtype, np.number)
        or (np.issubdtype(arr_bgr.dtype, np.floating) and not np.any(np.isfinite(arr_bgr)))
        or p_tip_raw.size < 2
        or not np.all(np.isfinite(p_tip_raw[:2]))
    ):
        crop = np.zeros((CROP_SIZE, CROP_SIZE, CROP_CHANNELS), dtype=np.float32)
        crop[:, :, 7] = _FINGER_GEOM_PRIOR_64
        phys = np.zeros((PHYS_DIM,), dtype=np.float32)
        pseudo_shadow_mask = np.zeros((MASK_SIZE, MASK_SIZE, 1), dtype=np.float32)
        return crop, phys, pseudo_shadow_mask

    if arr_bgr.shape[2] > 3:
        arr_bgr = arr_bgr[:, :, :3]

    p_tip, e_x, e_y, s_px = _resolve_basis_and_scale(
        p_tip_raw[:2], dip_px=dip_px, key_quad_px=key_quad_px, finger_scale_px=finger_scale_px
    )

    m_canon = _build_inverse_affine(
        p_tip, e_x, e_y, s_px, CANON_X_MIN, CANON_Y_MIN, CANON_SPAN, CROP_SIZE
    )
    m_zoom = _build_inverse_affine(
        p_tip, e_x, e_y, s_px, ZOOM_X_MIN, ZOOM_Y_MIN, ZOOM_SPAN, CROP_SIZE
    )

    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    patch_canon_u8 = cv2.warpAffine(
        arr_bgr, m_canon, (CROP_SIZE, CROP_SIZE), flags=flags, borderMode=cv2.BORDER_REPLICATE
    )
    patch_zoom_u8 = cv2.warpAffine(
        arr_bgr, m_zoom, (CROP_SIZE, CROP_SIZE), flags=flags, borderMode=cv2.BORDER_REPLICATE
    )

    patch_canon_raw = patch_canon_u8.astype(np.float32)
    patch_zoom_raw = patch_zoom_u8.astype(np.float32)
    if not np.issubdtype(arr_bgr.dtype, np.integer):
        if not np.all(np.isfinite(patch_canon_raw)):
            patch_canon_raw = np.nan_to_num(patch_canon_raw, nan=0.0, posinf=255.0, neginf=0.0)
        if not np.all(np.isfinite(patch_zoom_raw)):
            patch_zoom_raw = np.nan_to_num(patch_zoom_raw, nan=0.0, posinf=255.0, neginf=0.0)

    # Paper-anchored local white balance (neutralizes blue stage LEDs / arbitrary color casts)
    small_bgr_raw = cv2.resize(patch_canon_raw, (_FIT_SIZE, _FIT_SIZE), interpolation=cv2.INTER_AREA)
    wb_gains, paper_ab = _estimate_paper_wb_gains(small_bgr_raw)
    small_bgr_wb = np.clip(small_bgr_raw * wb_gains[None, None, :], 0.0, 255.0)
    patch_canon = np.clip(patch_canon_raw * wb_gains[None, None, :], 0.0, 255.0)
    patch_zoom = np.clip(patch_zoom_raw * wb_gains[None, None, :], 0.0, 255.0)

    b_c = patch_canon[:, :, 0]
    g_c = patch_canon[:, :, 1]
    r_c = patch_canon[:, :, 2]
    gray_c = 0.114 * b_c + 0.587 * g_c + 0.299 * r_c

    gray_z = (
        0.114 * patch_zoom[:, :, 0]
        + 0.587 * patch_zoom[:, :, 1]
        + 0.299 * patch_zoom[:, :, 2]
    )

    # Fit local curved 2nd-order paper illumination model I_quad(x, y) on white-balanced ROI
    i_quad_c, i_quad_z, dark_ink_frac, paper_p85, skin_16 = _fit_curved_paper_surface(
        small_bgr_wb, gray_c, paper_ab=paper_ab
    )
    inv_iq_c = 1.0 / np.maximum(i_quad_c, MIN_I_QUAD)
    inv_iq_z = 1.0 / np.maximum(i_quad_z, MIN_I_QUAD)

    # 8 channels in [0, 1] float32
    r_norm = np.clip(r_c * inv_iq_c, 0.0, 1.0)
    g_norm = np.clip(g_c * inv_iq_c, 0.0, 1.0)
    b_norm = np.clip(b_c * inv_iq_c, 0.0, 1.0)

    lum_rel_c = gray_c * inv_iq_c
    lum_rel_z = gray_z * inv_iq_z

    shadow_opacity = np.clip(1.0 - lum_rel_c, 0.0, 1.0)
    penumbra_sharpness = _compute_penumbra_sharpness(shadow_opacity)

    contact_core_zoom = np.clip(1.0 - lum_rel_z, 0.0, 1.0)
    contact_seam_grad = _compute_penumbra_sharpness(contact_core_zoom)

    crop = np.empty((CROP_SIZE, CROP_SIZE, CROP_CHANNELS), dtype=np.float32)
    crop[:, :, 0] = r_norm
    crop[:, :, 1] = g_norm
    crop[:, :, 2] = b_norm
    crop[:, :, 3] = shadow_opacity
    crop[:, :, 4] = penumbra_sharpness
    crop[:, :, 5] = contact_core_zoom
    crop[:, :, 6] = contact_seam_grad
    crop[:, :, 7] = _FINGER_GEOM_PRIOR_64

    # 6 physics contact-shadow scalars
    core_opacity = float(np.mean(contact_core_zoom[_ZOOM_CORE_MASK]))
    penumbra_sharp_mean = float(np.mean(contact_seam_grad[_ZOOM_PERIM_MASK]))
    gap_luminance = float(np.clip(np.mean(lum_rel_z[_ZOOM_GAP_MASK]), 0.0, 1.2) / 1.2)
    ring_contrast = float(
        np.clip(
            float(np.mean(lum_rel_c[_CANON_OUTER_RING_MASK]))
            - float(np.mean(lum_rel_c[_CANON_CORE_MASK])),
            -1.0,
            1.0,
        )
    )
    # Directional seam gradient: sharp dark contact core right at tip vs brighter paper distally
    near_op = float(np.mean(contact_core_zoom[_ZOOM_NEAR_SEAM_MASK]))
    far_op = float(np.mean(contact_core_zoom[_ZOOM_FAR_SEAM_MASK]))
    seam_gradient = float(
        np.clip(
            0.55 * _fast_quantile(contact_seam_grad[_ZOOM_PERIM_MASK], 0.85)
            + 0.45 * max(0.0, near_op - far_op),
            0.0,
            1.0,
        )
    )
    is_dark_key = _estimate_dark_key_context(arr_bgr, key_quad_px, dark_ink_frac, paper_p85)

    phys = np.array(
        [
            core_opacity,
            penumbra_sharp_mean,
            gap_luminance,
            ring_contrast,
            seam_gradient,
            is_dark_key,
        ],
        dtype=np.float32,
    )

    # Soft 16x16 contact-shadow pseudo-mask aligned with canonical crop (reuses 16x16 blue-light-safe skin mask)
    raw_mask_16 = cv2.resize(
        shadow_opacity * _PSEUDO_WEIGHT_64, (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_AREA
    )
    non_skin_soft_16 = 1.0 - 0.85 * skin_16.astype(np.float32)
    mask_16 = np.clip((raw_mask_16 * non_skin_soft_16 - 0.06) / 0.44, 0.0, 1.0).astype(np.float32)
    pseudo_shadow_mask = mask_16[:, :, np.newaxis]

    return crop, phys, pseudo_shadow_mask


if __name__ == "__main__":
    import time

    # Quick synthetic curved-lighting latency & invariance smoke check
    h, w = 720, 1280
    yy, xx = np.meshgrid(np.linspace(-1, 1, h, dtype=np.float32), np.linspace(-1, 1, w, dtype=np.float32), indexing="ij")
    # Strong curved arch shading across the frame
    paper = np.clip(215.0 * (1.0 - 0.30 * xx * xx - 0.15 * yy + 0.10 * xx * yy), 40, 250)
    frame = np.stack([paper, paper, paper], axis=-1).astype(np.uint8)
    # Draw synthetic fingertip + sharp contact shadow
    cv2.circle(frame, (640, 355), 14, (85, 85, 85), -1)
    cv2.circle(frame, (640, 370), 12, (145, 165, 210), -1)

    # Warm up
    crop, phys, mask = extract_bent_contact_shadow_crop(frame, (640.0, 365.0), (640.0, 392.0))
    n_runs = 400
    t0 = time.perf_counter()
    for _ in range(n_runs):
        crop, phys, mask = extract_bent_contact_shadow_crop(frame, (640.0, 365.0), (640.0, 392.0))
    ms = (time.perf_counter() - t0) * 1000.0 / n_runs
    print(f"crop={crop.shape} {crop.dtype} range=[{crop.min():.3f}, {crop.max():.3f}]")
    print(f"phys={phys.shape} {phys.dtype} vals={np.round(phys, 3)}")
    print(f"mask={mask.shape} {mask.dtype} range=[{mask.min():.3f}, {mask.max():.3f}]")
    print(f"latency={ms:.3f} ms/finger (target < 0.400 ms)")

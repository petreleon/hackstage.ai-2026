"""Individual per-key computer vision detector and deformable mesh tracker for bent A4 paper pianos.

Tracks EVERY SINGLE ONE of the 25 keys on the compact A4 F3-F5 printout
(15 white keys: F3..F5, 10 black keys: F#3..D#5) independently so that when the
printed sheet is bent, arched, bowed, V-creased/folded, or curled at the corners,
each key retains its own accurate 4-corner polygon and exact hit-testing.

Pipeline summary (designed for >30 FPS, ~3-8 ms/frame on CPU):
  1. Skin & hand exclusion mask (hand boxes + paper-relative warm RGB/YCrCb).
  2. Orientation-invariant padded rectified working buffer (or 3-2-3-2 black-key
     contour fallback when fiducial homography H_norm_to_px is unavailable).
  3. Local illumination normalization via paper-envelope estimation (immune to
     shading across arches, domes, and sharp V-fold creases).
  4. Stage 1: Independent per-black-key detection (10 keys) with generous local
     ROI search, connected-component validation, minAreaRect initialization, and
     4-sided subpixel edge fitting (no global planar constraint).
  5. Stage 2: Piecewise curved top & bottom rails + 16 independent tilted white-key
     divider ridges (producing 15 individually conformed white-key quads that
     follow arches, sharp V-creases, and S-waves accurately).
  6. Stage 3: Occlusion hold + Inverse-Distance Weighted (IDW) neighbor
     deformation + deadzone/EMA per-corner temporal smoothing.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Canonical A4 Compact Piano Geometry (matches pian_a4_compact.tex & HACKA_2)
# ---------------------------------------------------------------------------
PAGE_W_MM = 297.0
PAGE_H_MM = 210.0
DOT_MARGIN_MM = 16.0
CANVAS_W_MM = PAGE_W_MM - 2.0 * DOT_MARGIN_MM  # 265.0
CANVAS_H_MM = PAGE_H_MM - 2.0 * DOT_MARGIN_MM  # 178.0

NUM_WHITE_KEYS = 15
WHITE_KEY_W_MM = 16.8
WHITE_KEY_H_MM = 118.0
BLACK_KEY_W_MM = 12.0
BLACK_KEY_H_MM = 73.0

PIANO_W_MM = NUM_WHITE_KEYS * WHITE_KEY_W_MM  # 252.0
PIANO_H_MM = WHITE_KEY_H_MM  # 118.0
PIANO_X0_MM = (CANVAS_W_MM - PIANO_W_MM) / 2.0  # 6.5
PIANO_X1_MM = PIANO_X0_MM + PIANO_W_MM  # 258.5
PIANO_Y0_MM = (CANVAS_H_MM - PIANO_H_MM) / 2.0  # 30.0
PIANO_Y1_MM = PIANO_Y0_MM + PIANO_H_MM  # 148.0

PIANO_U0 = PIANO_X0_MM / CANVAS_W_MM
PIANO_U1 = PIANO_X1_MM / CANVAS_W_MM
PIANO_V0 = PIANO_Y0_MM / CANVAS_H_MM
PIANO_V1 = PIANO_Y1_MM / CANVAS_H_MM

BLACK_TO_WHITE_W_RATIO = BLACK_KEY_W_MM / WHITE_KEY_W_MM  # 12.0 / 16.8 = 0.714286
BLACK_TO_WHITE_H_RATIO = BLACK_KEY_H_MM / WHITE_KEY_H_MM  # 73.0 / 118.0 = 0.618644

WHITE_W_U = (PIANO_U1 - PIANO_U0) / float(NUM_WHITE_KEYS)
BLACK_W_U = WHITE_W_U * BLACK_TO_WHITE_W_RATIO
BLACK_V1 = PIANO_V0 + (PIANO_V1 - PIANO_V0) * BLACK_TO_WHITE_H_RATIO

# 15 white keys: F3 (53) .. F5 (77)
WHITE_SPECS: Tuple[Tuple[int, str, int], ...] = (
    (53, "F3", 0),
    (55, "G3", 1),
    (57, "A3", 2),
    (59, "B3", 3),
    (60, "C4", 4),
    (62, "D4", 5),
    (64, "E4", 6),
    (65, "F4", 7),
    (67, "G4", 8),
    (69, "A4", 9),
    (71, "B4", 10),
    (72, "C5", 11),
    (74, "D5", 12),
    (76, "E5", 13),
    (77, "F5", 14),
)

# 10 black keys: (midi, note_name, divider_station_j, left_white_index)
# Follows the exact 3-2-3-2 group rhythm of F3-F5!
BLACK_SPECS: Tuple[Tuple[int, str, int, int], ...] = (
    (54, "F#3", 1, 0),
    (56, "G#3", 2, 1),
    (58, "A#3", 3, 2),
    (61, "C#4", 5, 4),
    (63, "D#4", 6, 5),
    (66, "F#4", 8, 7),
    (68, "G#4", 9, 8),
    (70, "A#4", 10, 9),
    (73, "C#5", 12, 11),
    (75, "D#5", 13, 12),
)

BLACK_DIVIDER_STATIONS: Tuple[int, ...] = tuple(s[2] for s in BLACK_SPECS)
BLACK_BY_STATION: Dict[int, int] = {s[2]: idx for idx, s in enumerate(BLACK_SPECS)}

# Canonical rectified working buffer covering u in [-0.10, 1.10], v in [-0.18, 1.18]
_RECT_W = 560
_RECT_H = 380
_RECT_U_MIN = -0.10
_RECT_U_MAX = 1.10
_RECT_V_MIN = -0.18
_RECT_V_MAX = 1.18

_S_NORM_TO_RECT = np.array(
    [
        [_RECT_W / (_RECT_U_MAX - _RECT_U_MIN), 0.0, -_RECT_U_MIN * _RECT_W / (_RECT_U_MAX - _RECT_U_MIN)],
        [0.0, _RECT_H / (_RECT_V_MAX - _RECT_V_MIN), -_RECT_V_MIN * _RECT_H / (_RECT_V_MAX - _RECT_V_MIN)],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
_S_RECT_TO_NORM = np.linalg.inv(_S_NORM_TO_RECT)

_SKIN_OPEN_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_SKIN_DILATE_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_SKIN_DILATE_K_HALF = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_BK_OPEN_K = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
_BG_DILATE_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))


@dataclass
class TrackedKeyPolygon:
    """Single tracked piano key with its own independent 4-corner polygon."""

    midi: int
    note_name: str
    is_black: bool
    white_index: int
    quad_px: np.ndarray  # shape (4, 2) float32 [TL, TR, BR, BL]
    quad_norm: List[List[float]]  # 4 [x, y] pairs in [0..1] camera frame coords
    confidence: float
    occluded: bool
    deviation_px: float


@dataclass
class IndividualKeysResult:
    """Frame-level output containing all 25 individually tracked key polygons."""

    keys: List[TrackedKeyPolygon]
    keys_by_midi: Dict[int, TrackedKeyPolygon]
    keys_locked: int
    total_keys: int
    bend_rms_px: float
    bend_max_px: float
    is_bent: bool
    source_mode: str  # 'homography_refined' | 'contour_fallback' | 'held' | 'none'
    processing_ms: float


@dataclass
class IndividualKeyHit:
    """Result of hit-testing a camera pixel point against the 25 individual polygons."""

    midi: int
    note_name: str
    is_black: bool
    u_local: float
    v_local: float
    distance_px: float
    confidence: float


def build_canonical_key_quads_norm() -> Dict[int, np.ndarray]:
    """Return canonical [TL, TR, BR, BL] quads in normalized [0,1]^2 4-dot space for MIDI 53..77."""
    quads: Dict[int, np.ndarray] = {}
    for midi, _name, w_idx in WHITE_SPECS:
        u0 = PIANO_U0 + w_idx * WHITE_W_U
        u1 = u0 + WHITE_W_U
        quads[midi] = np.array(
            [[u0, PIANO_V0], [u1, PIANO_V0], [u1, PIANO_V1], [u0, PIANO_V1]],
            dtype=np.float32,
        )
    half_bw = 0.5 * BLACK_W_U
    for midi, _name, station_j, _w_idx in BLACK_SPECS:
        uc = PIANO_U0 + station_j * WHITE_W_U
        u0 = uc - half_bw
        u1 = uc + half_bw
        quads[midi] = np.array(
            [[u0, PIANO_V0], [u1, PIANO_V0], [u1, BLACK_V1], [u0, BLACK_V1]],
            dtype=np.float32,
        )
    return quads


_CANONICAL_QUADS_NORM: Dict[int, np.ndarray] = build_canonical_key_quads_norm()


def _uv_to_rect(u: float, v: float) -> Tuple[float, float]:
    rx = (u - _RECT_U_MIN) / (_RECT_U_MAX - _RECT_U_MIN) * _RECT_W
    ry = (v - _RECT_V_MIN) / (_RECT_V_MAX - _RECT_V_MIN) * _RECT_H
    return rx, ry


_RECT_X0, _RECT_Y0 = _uv_to_rect(PIANO_U0, PIANO_V0)
_RECT_X1, _RECT_Y1 = _uv_to_rect(PIANO_U1, PIANO_V1)
_RECT_WHITE_W = (_RECT_X1 - _RECT_X0) / float(NUM_WHITE_KEYS)
_RECT_WHITE_H = _RECT_Y1 - _RECT_Y0
_RECT_BLACK_W = _RECT_WHITE_W * BLACK_TO_WHITE_W_RATIO
_RECT_BLACK_H = _RECT_WHITE_H * BLACK_TO_WHITE_H_RATIO
_RECT_BLACK_Y1 = _RECT_Y0 + _RECT_BLACK_H


# ---------------------------------------------------------------------------
# Geometry & Subpixel Helper Functions
# ---------------------------------------------------------------------------
def _order_quad_tl_tr_br_bl(pts: np.ndarray) -> np.ndarray:
    """Order 4 2D points into [TL, TR, BR, BL] in rectified (x right, y down) space."""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    idx_y = np.argsort(pts[:, 1])
    top = pts[idx_y[:2]]
    bot = pts[idx_y[2:]]
    top = top[np.argsort(top[:, 0])]
    bot = bot[np.argsort(bot[:, 0])]
    return np.array([top[0], top[1], bot[1], bot[0]], dtype=np.float64)


def _intersect_lines(p1: np.ndarray, d1: np.ndarray, p2: np.ndarray, d2: np.ndarray) -> Optional[np.ndarray]:
    """Intersect line (p1 + t*d1) and (p2 + s*d2)."""
    det = float(d1[0] * d2[1] - d1[1] * d2[0])
    if abs(det) < 1e-6:
        return None
    diff = p2 - p1
    t = float(diff[0] * d2[1] - diff[1] * d2[0]) / det
    return p1 + t * d1


def _fit_robust_line(pts: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Fit a robust 2D line (point, unit_dir) to small N (3..8) points with zero NumPy overhead."""
    n = len(pts)
    if n < 2:
        return None
    xs = [float(pts[i, 0]) for i in range(n)]
    ys = [float(pts[i, 1]) for i in range(n)]
    ws = [1.0] * n
    mx = 0.0
    my = 0.0
    dx = 1.0
    dy = 0.0
    for it in range(2):
        w_sum = sum(ws)
        if w_sum < 1e-6:
            break
        mx = sum(x * w for x, w in zip(xs, ws)) / w_sum
        my = sum(y * w for y, w in zip(ys, ws)) / w_sum
        cxx = 0.0
        cyy = 0.0
        cxy = 0.0
        for x, y, w in zip(xs, ys, ws):
            cx = x - mx
            cy = y - my
            cxx += w * cx * cx
            cyy += w * cy * cy
            cxy += w * cx * cy
        tr = cxx + cyy
        disc = math.hypot(cxx - cyy, 2.0 * cxy)
        lam1 = 0.5 * (tr + disc)
        if abs(cxy) > 1e-10:
            vx, vy = lam1 - cyy, cxy
        elif cxx >= cyy:
            vx, vy = 1.0, 0.0
        else:
            vx, vy = 0.0, 1.0
        nrm = math.hypot(vx, vy)
        if nrm < 1e-9:
            return None
        dx, dy = vx / nrm, vy / nrm
        if it == 0 and n >= 4:
            res = [abs(-dy * (x - mx) + dx * (y - my)) for x, y in zip(xs, ys)]
            s_res = sorted(res)
            mad = max(0.35, s_res[n // 2] * 1.4826)
            thr = 1.8 * mad
            ws = [1.0 if r <= thr else thr / max(r, 1e-6) for r in res]
    return np.array([mx, my], dtype=np.float64), np.array([dx, dy], dtype=np.float64)


def _bilinear_sample(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Fast vectorized bilinear interpolation on a 2D float32 array."""
    h, w = img.shape[:2]
    max_x = float(w - 2)
    max_y = float(h - 2)
    xc = np.minimum(np.maximum(xs, 0.0), max_x)
    yc = np.minimum(np.maximum(ys, 0.0), max_y)
    x0 = xc.astype(np.int32)
    y0 = yc.astype(np.int32)
    fx = (xc - x0).astype(np.float32)
    fy = (yc - y0).astype(np.float32)
    omx = 1.0 - fx
    omy = 1.0 - fy
    return (
        omx * omy * img[y0, x0]
        + fx * omy * img[y0, x0 + 1]
        + omx * fy * img[y0 + 1, x0]
        + fx * fy * img[y0 + 1, x0 + 1]
    )


def _parabolic_peak(arr: np.ndarray, idx: int) -> float:
    """Subpixel 3-point parabolic interpolation around a local maximum at `idx`."""
    n = len(arr)
    if idx <= 0 or idx >= n - 1:
        return float(idx)
    y0 = float(arr[idx - 1])
    y1 = float(arr[idx])
    y2 = float(arr[idx + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-6:
        return float(idx)
    delta = 0.5 * (y0 - y2) / denom
    return float(idx) + max(-0.5, min(0.5, delta))


def _subpixel_falling_crossing(prof: np.ndarray, start_idx: int, thresh: float) -> Optional[float]:
    """Walk forward from `start_idx` (dark > thresh) until `prof` drops below `thresh`."""
    n = len(prof)
    for i in range(max(0, start_idx), n - 1):
        v0 = float(prof[i])
        v1 = float(prof[i + 1])
        if v0 >= thresh > v1:
            denom = v0 - v1
            frac = (v0 - thresh) / denom if abs(denom) > 1e-6 else 0.5
            return float(i) + max(0.0, min(1.0, frac))
    return None


def _compute_skin_mask_rect(
    rect_bgr: np.ndarray,
    rect_gray: np.ndarray,
    hand_boxes_px: Optional[Sequence[Tuple[int, int, int, int]]],
    H_px_to_rect: np.ndarray,
    in_frame_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute lighting-invariant skin/hand/sleeve exclusion mask (works under warm & cool-blue light).

    Runs color/WB/Lab/morphology at half resolution (~4x fewer pixels) and upscales via nearest
    neighbor before rasterizing full-res `hand_boxes_px` polygons.
    """
    h, w = rect_gray.shape[:2]
    hw, hh = max(16, w // 2), max(16, h // 2)
    bgr_h = cv2.resize(rect_bgr, (hw, hh), interpolation=cv2.INTER_AREA)
    gray_h = cv2.resize(rect_gray, (hw, hh), interpolation=cv2.INTER_AREA)

    # 1. Estimate smooth local white-paper BGR field at 1/4 half-res (= 1/8 full-res)
    sw, sh = max(8, hw // 4), max(8, hh // 4)
    bgr_s = cv2.resize(bgr_h, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)
    gray_s = cv2.resize(gray_h, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float32)

    if in_frame_mask is not None:
        in_frame_u8 = in_frame_mask.astype(np.uint8) * 255
        in_frame_s = cv2.resize(in_frame_u8, (sw, sh), interpolation=cv2.INTER_NEAREST) > 127
        in_frame_h = cv2.resize(in_frame_u8, (hw, hh), interpolation=cv2.INTER_NEAREST) > 127
    else:
        in_frame_s = None
        in_frame_h = None

    # Emphasize high-luminance in-frame paper pixels so dark keys & out-of-frame neutral borders
    # do not pull paper white balance away from stage lighting.
    if in_frame_s is not None and int(np.count_nonzero(in_frame_s)) >= 12:
        gs_flat = gray_s[in_frame_s].reshape(-1)
    else:
        gs_flat = gray_s.reshape(-1)
    k65 = min(gs_flat.size - 1, max(0, int(round(0.65 * (gs_flat.size - 1)))))
    p65 = float(np.partition(gs_flat, k65)[k65])
    w_paper = np.clip((gray_s - max(55.0, p65 * 0.65)) / max(45.0, p65 * 0.45), 0.04, 1.0).astype(
        np.float32
    )
    if in_frame_s is not None:
        w_paper = np.where(in_frame_s, w_paper, 0.0).astype(np.float32)
    w_den = np.maximum(cv2.GaussianBlur(w_paper, (11, 11), 0), 1e-4)
    p_bgr_s = np.empty_like(bgr_s)
    for c in range(3):
        p_bgr_s[:, :, c] = cv2.GaussianBlur(bgr_s[:, :, c] * w_paper, (11, 11), 0) / w_den

    p_mean_s = np.mean(p_bgr_s, axis=2, keepdims=True)
    gains_s = np.clip(p_mean_s / np.maximum(p_bgr_s, 28.0), 0.60, 1.65)
    gains_h = cv2.resize(gains_s, (hw, hh), interpolation=cv2.INTER_LINEAR)
    wb_bgr = np.clip(bgr_h.astype(np.float32) * gains_h, 0.0, 255.0).astype(np.uint8)

    # 2. Paper-relative warm skin cues on locally white-balanced half-res BGR + YCrCb
    b_ch = wb_bgr[:, :, 0].astype(np.int16)
    g_ch = wb_bgr[:, :, 1].astype(np.int16)
    r_ch = wb_bgr[:, :, 2].astype(np.int16)
    rgb_sum = np.maximum(r_ch + g_ch + b_ch, 30)
    rb_diff = r_ch - b_ch

    warm_wb = (rb_diff * 100 > 9 * rgb_sum) & (rb_diff >= 14) & (r_ch > 54)
    ycrcb = cv2.cvtColor(wb_bgr, cv2.COLOR_BGR2YCrCb)
    ycrcb_skin = (ycrcb[:, :, 1] > 138) & (ycrcb[:, :, 2] < 124) & (r_ch > 58)

    # 3. Local paper-relative Lab chroma distance (catches blue-lit skin & colored sleeves while
    #    ignoring dark printed black keys where L < 48 and smooth stage lighting gradients)
    wb_lab = cv2.cvtColor(wb_bgr, cv2.COLOR_BGR2Lab).astype(np.float32)
    lab_s = cv2.resize(wb_lab, (sw, sh), interpolation=cv2.INTER_AREA)
    a_bg_s = cv2.GaussianBlur(lab_s[:, :, 1] * w_paper, (11, 11), 0) / w_den
    b_bg_s = cv2.GaussianBlur(lab_s[:, :, 2] * w_paper, (11, 11), 0) / w_den
    a_bg = cv2.resize(a_bg_s, (hw, hh), interpolation=cv2.INTER_LINEAR)
    b_bg = cv2.resize(b_bg_s, (hw, hh), interpolation=cv2.INTER_LINEAR)

    da = wb_lab[:, :, 1] - a_bg
    db = wb_lab[:, :, 2] - b_bg
    cdist = np.hypot(da, db)
    L_ch = wb_lab[:, :, 0]
    lab_hand = (
        ((da >= 3.5) & (cdist >= 11.0) & (L_ch >= 48.0) & (L_ch <= 242.0))
        | ((da >= -1.0) & (db >= 2.5) & (cdist >= 16.5) & (L_ch >= 48.0) & (L_ch <= 240.0))
        | ((cdist >= 18.5) & (L_ch >= 48.0) & (L_ch <= 232.0))
    )

    raw_skin_bool = warm_wb | ycrcb_skin | lab_hand
    if in_frame_h is not None:
        raw_skin_bool = raw_skin_bool & in_frame_h
    raw_skin_h = raw_skin_bool.astype(np.uint8) * 255
    clean_skin_h = cv2.morphologyEx(raw_skin_h, cv2.MORPH_OPEN, _SKIN_OPEN_K)
    skin_u8_h = cv2.dilate(clean_skin_h, _SKIN_DILATE_K_HALF)
    skin_u8 = cv2.resize(skin_u8_h, (w, h), interpolation=cv2.INTER_NEAREST)

    if hand_boxes_px:
        H_arr = np.asarray(H_px_to_rect, dtype=np.float64)
        for box in hand_boxes_px:
            if len(box) < 4:
                continue
            x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            if not (math.isfinite(x0) and math.isfinite(y0) and math.isfinite(x1) and math.isfinite(y1)):
                continue
            if x1 <= x0 or y1 <= y0:
                continue
            corners = np.array(
                [[[x0, y0]], [[x1, y0]], [[x1, y1]], [[x0, y1]]], dtype=np.float32
            )
            ws = H_arr[2, 0] * corners[:, 0, 0] + H_arr[2, 1] * corners[:, 0, 1] + H_arr[2, 2]
            if float(np.min(ws)) <= 1e-4:
                continue
            mapped = cv2.perspectiveTransform(corners, H_arr).reshape(4, 2)
            if not np.all(np.isfinite(mapped)):
                continue
            if (
                float(mapped[:, 0].max()) < 0.0
                or float(mapped[:, 0].min()) >= float(w)
                or float(mapped[:, 1].max()) < 0.0
                or float(mapped[:, 1].min()) >= float(h)
            ):
                continue
            poly = np.round(np.clip(mapped, [-w, -h], [2 * w, 2 * h])).astype(np.int32)
            cv2.fillConvexPoly(skin_u8, poly, 255)

    return skin_u8 > 0


def _compute_normalized_darkness(rect_gray: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute local white-paper envelope and illumination-normalized darkness in [0, 1].

    Uses a 1/4-scale morphological max filter (paper envelope) so uneven lighting,
    desk-lamp falloff, and shadows across arches/V-creases are divided out cleanly
    while black keys (~21px wide) never drag down the paper estimate.
    """
    h, w = rect_gray.shape[:2]
    small = cv2.resize(rect_gray, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    env_small = cv2.dilate(small, _BG_DILATE_K)
    env_small = cv2.GaussianBlur(env_small, (5, 5), 0)
    paper_bg = cv2.resize(env_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    paper_bg = np.maximum(paper_bg, 45.0)
    gray_f = rect_gray.astype(np.float32)
    darkness = np.clip((paper_bg - gray_f) / paper_bg, 0.0, 1.0)
    return darkness, paper_bg


def _point_to_segment_dist_px(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx = bx - ax
    dy = by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _quad_bilinear_uv(quad: np.ndarray, px: float, py: float) -> Tuple[float, float]:
    """Invert bilinear interpolation inside quad [TL, TR, BR, BL] -> (u_local, v_local)."""
    if not (math.isfinite(px) and math.isfinite(py) and np.all(np.isfinite(quad))):
        return 0.5, 0.5
    tl, tr, br, bl = quad[0], quad[1], quad[2], quad[3]
    u, v = 0.5, 0.5
    for _ in range(6):
        f_x = (
            (1.0 - u) * (1.0 - v) * tl[0]
            + u * (1.0 - v) * tr[0]
            + u * v * br[0]
            + (1.0 - u) * v * bl[0]
            - px
        )
        f_y = (
            (1.0 - u) * (1.0 - v) * tl[1]
            + u * (1.0 - v) * tr[1]
            + u * v * br[1]
            + (1.0 - u) * v * bl[1]
            - py
        )
        du_x = (1.0 - v) * (tr[0] - tl[0]) + v * (br[0] - bl[0])
        du_y = (1.0 - v) * (tr[1] - tl[1]) + v * (br[1] - bl[1])
        dv_x = (1.0 - u) * (bl[0] - tl[0]) + u * (br[0] - tr[0])
        dv_y = (1.0 - u) * (bl[1] - tl[1]) + u * (br[1] - tr[1])
        det = du_x * dv_y - du_y * dv_x
        if not math.isfinite(det) or abs(det) < 1e-8:
            break
        step_u = max(-0.75, min(0.75, (f_x * dv_y - f_y * dv_x) / det))
        step_v = max(-0.75, min(0.75, (du_x * f_y - du_y * f_x) / det))
        if not (math.isfinite(step_u) and math.isfinite(step_v)):
            break
        u -= step_u
        v -= step_v
        if abs(step_u) < 1e-4 and abs(step_v) < 1e-4:
            break
    if not (math.isfinite(u) and math.isfinite(v)):
        return 0.5, 0.5
    return float(u), float(v)


def _point_in_convex_quad(quad: np.ndarray, px: float, py: float) -> bool:
    """Fast signed-area winding test for a 4-vertex polygon (handles CW or CCW)."""
    if not (math.isfinite(px) and math.isfinite(py)) or not np.all(np.isfinite(quad)):
        return False
    pos = 0
    neg = 0
    for i in range(4):
        ax, ay = float(quad[i, 0]), float(quad[i, 1])
        bx, by = float(quad[(i + 1) & 3, 0]), float(quad[(i + 1) & 3, 1])
        cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
        if not math.isfinite(cross):
            return False
        if cross > 1e-6:
            pos += 1
        elif cross < -1e-6:
            neg += 1
        if pos > 0 and neg > 0:
            return False
    return (pos > 0) or (neg > 0)


def _point_to_quad_distance(quad: np.ndarray, px: float, py: float) -> float:
    if _point_in_convex_quad(quad, px, py):
        return 0.0
    best = float("inf")
    for i in range(4):
        j = (i + 1) & 3
        d = _point_to_segment_dist_px(
            px,
            py,
            float(quad[i, 0]),
            float(quad[i, 1]),
            float(quad[j, 0]),
            float(quad[j, 1]),
        )
        if d < best:
            best = d
    return best


def _quad_rms_error(q1: np.ndarray, q2: np.ndarray) -> float:
    diff = np.asarray(q1, dtype=np.float64) - np.asarray(q2, dtype=np.float64)
    return float(math.sqrt(float(np.mean(np.sum(diff * diff, axis=1)))))


def _is_valid_convex_quad(quad: np.ndarray, min_area: float = 20.0) -> bool:
    """Verify 4 vertices form a strictly convex, non-self-intersecting quad with area >= min_area."""
    pts = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    if not np.all(np.isfinite(pts)):
        return False
    crosses = []
    for i in range(4):
        p0 = pts[i]
        p1 = pts[(i + 1) & 3]
        p2 = pts[(i + 2) & 3]
        e1 = p1 - p0
        e2 = p2 - p1
        crosses.append(float(e1[0] * e2[1] - e1[1] * e2[0]))
    if not (all(c > 1e-3 for c in crosses) or all(c < -1e-3 for c in crosses)):
        return False
    # Shoelace area
    x = pts[:, 0]
    y = pts[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    return area >= min_area


def _build_3232_comb_template() -> np.ndarray:
    """Build zero-mean unit-norm 1D compact 3-2-3-2 black-key template across [_RECT_X0.._RECT_X1]."""
    x0 = int(round(_RECT_X0))
    x1 = int(round(_RECT_X1))
    n = max(16, x1 - x0)
    tmpl = np.zeros(n, dtype=np.float64)
    half_bw = 0.5 * _RECT_BLACK_W
    for _midi, _name, st_j, _w_idx in BLACK_SPECS:
        cx = _RECT_X0 + st_j * _RECT_WHITE_W - x0
        a = max(0, int(round(cx - half_bw)))
        b = min(n, int(round(cx + half_bw)))
        tmpl[a:b] = 1.0
    tmpl -= float(tmpl.mean())
    nrm = float(np.linalg.norm(tmpl))
    if nrm > 1e-6:
        tmpl /= nrm
    return tmpl


_COMB_3232_TEMPLATE = _build_3232_comb_template()


# ---------------------------------------------------------------------------
# IndividualKeyTracker
# ---------------------------------------------------------------------------
class IndividualKeyTracker:
    """Tracks all 25 A4 paper piano keys independently under arbitrary sheet bending."""

    def __init__(
        self,
        *,
        temporal_smoothing: bool = True,
        deadzone_px: float = 0.40,
        bend_max_thresh_px: float = 4.5,
        bend_rms_thresh_px: float = 2.5,
        black_magnetic_ratio: float = 0.08,
        border_snap_ratio: float = 0.35,
    ) -> None:
        self.temporal_smoothing = bool(temporal_smoothing)
        self.deadzone_px = float(deadzone_px)
        self.bend_max_thresh_px = float(bend_max_thresh_px)
        self.bend_rms_thresh_px = float(bend_rms_thresh_px)
        self.black_magnetic_ratio = float(black_magnetic_ratio)
        self.border_snap_ratio = float(border_snap_ratio)

        self._prev_quads_px: Dict[int, np.ndarray] = {}
        self._prev_unoccluded_px: Dict[int, np.ndarray] = {}
        self._prev_result: Optional[IndividualKeysResult] = None
        self._prev_frame_shape: Optional[Tuple[int, int]] = None
        self._hold_frames: int = 0

    def reset(self) -> None:
        """Clear all temporal state and held key polygons."""
        self._prev_quads_px.clear()
        self._prev_unoccluded_px.clear()
        self._prev_result = None
        self._prev_frame_shape = None
        self._hold_frames = 0

    # ------------------------------------------------------------------
    # Contour Fallback (when H_norm_to_px is None, e.g., hidden dots)
    # ------------------------------------------------------------------
    def _estimate_homography_from_black_keys(
        self,
        frame_bgr: np.ndarray,
        hand_boxes_px: Optional[Sequence[Tuple[int, int, int, int]]],
    ) -> Optional[np.ndarray]:
        """Strictly detect 10-key 3-2-3-2 dark rectangular blob pattern on bright white A4 paper."""
        fh, fw = frame_bgr.shape[:2]
        scale = 0.5 if max(fh, fw) >= 800 else 1.0
        sw, sh = int(round(fw * scale)), int(round(fh * scale))
        small_bgr = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else frame_bgr
        small_gray = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2GRAY)

        # Skin exclusion in scaled camera coordinates
        H_id = np.array([[scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        skin_mask = _compute_skin_mask_rect(small_bgr, small_gray, hand_boxes_px, H_id)
        darkness, paper_bg = _compute_normalized_darkness(small_gray)

        # Require crisp dark ink on genuinely bright paper (>= 90 gray) away from skin
        bin_mask = ((darkness >= 0.36) & (paper_bg >= 90.0) & (~skin_mask)).astype(np.uint8) * 255
        bin_mask = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, _SKIN_OPEN_K)

        contours, _ = cv2.findContours(bin_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = float(sw * sh)
        candidates: List[Dict[str, object]] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 0.00045 * frame_area or area > 0.032 * frame_area:
                continue
            rect = cv2.minAreaRect(cnt)
            (cx, cy), (rw, rh), _ang = rect
            short_s = min(rw, rh)
            long_s = max(rw, rh)
            if short_s < 4.5 or long_s < 16.0:
                continue
            aspect = long_s / short_s
            if aspect < 2.5 or aspect > 9.2:
                continue
            rect_area = rw * rh
            if rect_area < 1.0 or (area / rect_area) < 0.72:
                continue
            ci, ri = int(np.clip(round(cx), 0, sw - 1)), int(np.clip(round(cy), 0, sh - 1))
            if float(darkness[ri, ci]) < 0.34:
                continue

            box = cv2.boxPoints(rect).astype(np.float64)
            e01 = box[1] - box[0]
            e12 = box[2] - box[1]
            if float(np.linalg.norm(e01)) >= float(np.linalg.norm(e12)):
                long_vec = e01 / max(float(np.linalg.norm(e01)), 1e-6)
                end_a = 0.5 * (box[0] + box[3])
                end_b = 0.5 * (box[1] + box[2])
            else:
                long_vec = e12 / max(float(np.linalg.norm(e12)), 1e-6)
                end_a = 0.5 * (box[0] + box[1])
                end_b = 0.5 * (box[2] + box[3])
            if long_vec[1] < 0 or (abs(long_vec[1]) < 1e-6 and long_vec[0] < 0):
                long_vec = -long_vec
                end_a, end_b = end_b, end_a

            # Per-blob paper-contrast guard: sample white paper flanking both sides of the bar!
            side_vec = np.array([-long_vec[1], long_vec[0]], dtype=np.float64)
            side_off = 0.85 * short_s
            p_l = np.array([cx, cy], dtype=np.float64) - side_off * side_vec
            p_r = np.array([cx, cy], dtype=np.float64) + side_off * side_vec
            lx, ly = int(np.clip(round(p_l[0]), 0, sw - 1)), int(np.clip(round(p_l[1]), 0, sh - 1))
            rx, ry = int(np.clip(round(p_r[0]), 0, sw - 1)), int(np.clip(round(p_r[1]), 0, sh - 1))
            if skin_mask[ly, lx] or skin_mask[ry, rx]:
                continue
            ink_g = float(small_gray[ri, ci])
            flank_g = 0.5 * (float(small_gray[ly, lx]) + float(small_gray[ry, rx]))
            if flank_g < 90.0 or (flank_g - ink_g) < 48.0:
                continue

            theta = math.atan2(long_vec[1], long_vec[0])  # [0, pi)
            candidates.append(
                {
                    "cx": cx,
                    "cy": cy,
                    "short": short_s,
                    "long": long_s,
                    "theta": theta,
                    "long_vec": long_vec,
                    "end_a": end_a,
                    "end_b": end_b,
                }
            )

        if len(candidates) < 6:
            return None

        # Find largest consistent orientation + tight size + band cluster
        best_cluster: List[Dict[str, object]] = []
        for seed in candidates:
            th0 = float(seed["theta"])  # type: ignore[arg-type]
            l0 = float(seed["long"])  # type: ignore[arg-type]
            s0 = float(seed["short"])  # type: ignore[arg-type]
            v_long = seed["long_vec"]  # type: ignore[assignment]
            c0 = np.array([seed["cx"], seed["cy"]], dtype=np.float64)
            cl: List[Dict[str, object]] = []
            for c in candidates:
                dth = abs(float(c["theta"]) - th0)  # type: ignore[arg-type]
                dth = min(dth, math.pi - dth)
                if dth > math.radians(18.0):
                    continue
                if not (0.68 * l0 <= float(c["long"]) <= 1.42 * l0):  # type: ignore[arg-type]
                    continue
                if not (0.62 * s0 <= float(c["short"]) <= 1.52 * s0):  # type: ignore[arg-type]
                    continue
                cc = np.array([c["cx"], c["cy"]], dtype=np.float64)
                along_long = abs(float(np.dot(cc - c0, v_long)))
                if along_long > 0.58 * l0:
                    continue
                cl.append(c)
            if len(cl) > len(best_cluster):
                best_cluster = cl

        if len(best_cluster) < 6:
            return None

        # Mean long axis and perpendicular keyboard u-axis
        mean_v = np.mean([c["long_vec"] for c in best_cluster], axis=0)
        mean_v = mean_v / max(float(np.linalg.norm(mean_v)), 1e-6)
        u_axis = np.array([mean_v[1], -mean_v[0]], dtype=np.float64)
        if u_axis[0] * mean_v[1] - u_axis[1] * mean_v[0] < 0:
            u_axis = -u_axis

        projs = []
        for c in best_cluster:
            pt = np.array([c["cx"], c["cy"]], dtype=np.float64)
            p_u = float(np.dot(pt, u_axis))
            ea = np.asarray(c["end_a"], dtype=np.float64)
            eb = np.asarray(c["end_b"], dtype=np.float64)
            if float(np.dot(eb - ea, mean_v)) < 0:
                ea, eb = eb, ea
            projs.append((p_u, ea, eb, float(c["short"]), float(c["long"])))
        projs.sort(key=lambda item: item[0])

        # Match against the 3-2-3-2 station indices in BOTH 0-deg and 180-deg orientations,
        # while REJECTING regular periodic stripes that also occupy white-only gaps (4, 7, 11)!
        # O(1) integer lookup eliminates inner-loop NumPy argmin dispatch (~15x faster!).
        target_st = BLACK_DIVIDER_STATIONS  # (1, 2, 3, 5, 6, 8, 9, 10, 12, 13)
        target_set = frozenset(target_st)
        gap_set = frozenset((4, 7, 11))
        st_pairs = [
            (float(target_st[ti]), float(target_st[tk] - target_st[ti]))
            for ti in range(len(target_st) - 1)
            for tk in range(ti + 1, len(target_st))
            if (target_st[tk] - target_st[ti]) >= 5
        ]
        best_score = -1.0
        best_pairs: List[Tuple[int, np.ndarray, np.ndarray]] = []

        for flip in (False, True):
            if not flip:
                xs_list = [float(p[0]) for p in projs]
                ordered = projs
            else:
                ordered = list(reversed(projs))
                xs_list = [float(-p[0]) for p in ordered]

            n_b = len(xs_list)
            med_bw = float(np.median([p[3] for p in ordered]))
            est_ww_min = med_bw / BLACK_TO_WHITE_W_RATIO * 0.72
            est_ww_max = med_bw / BLACK_TO_WHITE_W_RATIO * 1.48
            min_dx = est_ww_min * 4.5

            for i in range(n_b - 1):
                xi = xs_list[i]
                for k in range(i + 1, n_b):
                    dx_px = xs_list[k] - xi
                    if dx_px < min_dx:
                        continue
                    for ti_st, ds in st_pairs:
                        ww = dx_px / ds
                        if ww < est_ww_min or ww > est_ww_max:
                            continue
                        x0 = xi - ti_st * ww
                        inv_ww = 1.0 / ww
                        used_mask = 0
                        m_count = 0
                        m_min = 99
                        m_max = -1
                        n_left_g = 0
                        n_right_g = 0
                        err_sum = 0.0
                        gap_hit = False
                        matched_idx: List[Tuple[int, int]] = []
                        for bi in range(n_b):
                            s_est = (xs_list[bi] - x0) * inv_ww
                            if s_est < 0.5 or s_est > 13.5:
                                continue
                            s_int = int(s_est + 0.5)
                            err = abs(s_est - s_int)
                            if s_int in gap_set and err <= 0.28:
                                gap_hit = True
                                break
                            if err <= 0.22 and s_int in target_set:
                                bit = 1 << s_int
                                if not (used_mask & bit):
                                    used_mask |= bit
                                    m_count += 1
                                    if s_int < m_min:
                                        m_min = s_int
                                    if s_int > m_max:
                                        m_max = s_int
                                    if s_int <= 6:
                                        n_left_g += 1
                                    elif s_int >= 8:
                                        n_right_g += 1
                                    err_sum += err
                                    matched_idx.append((s_int, bi))
                        if gap_hit or m_count < 6:
                            continue
                        span = m_max - m_min
                        if span < 7 or n_left_g < 2 or n_right_g < 2:
                            continue
                        mean_err = err_sum / m_count
                        if mean_err > 0.16:
                            continue
                        score = m_count * 3.0 + 0.25 * span - 3.5 * mean_err
                        if score > best_score:
                            best_score = score
                            if flip:
                                best_pairs = [(st, ordered[bi][2], ordered[bi][1]) for st, bi in matched_idx]
                            else:
                                best_pairs = [(st, ordered[bi][1], ordered[bi][2]) for st, bi in matched_idx]

        if len(best_pairs) < 6:
            return None

        # Build homography correspondences from matched black-key top & bottom midpoints
        src_uv: List[List[float]] = []
        dst_px: List[List[float]] = []
        inv_scale = 1.0 / scale
        for station_j, pt_top, pt_bot in best_pairs:
            u_c = PIANO_U0 + station_j * WHITE_W_U
            src_uv.append([u_c, PIANO_V0])
            dst_px.append([float(pt_top[0] * inv_scale), float(pt_top[1] * inv_scale)])
            src_uv.append([u_c, BLACK_V1])
            dst_px.append([float(pt_bot[0] * inv_scale), float(pt_bot[1] * inv_scale)])

        src_arr = np.array(src_uv, dtype=np.float32)
        dst_arr = np.array(dst_px, dtype=np.float32)
        H, inliers = cv2.findHomography(src_arr, dst_arr, cv2.RANSAC, 5.5)
        if H is None or inliers is None or int(np.sum(inliers)) < 10 or not np.all(np.isfinite(H)):
            return None
        H64 = H.astype(np.float64)
        if abs(float(np.linalg.det(H64))) <= 1e-9:
            return None

        # Strict geometric plausibility check on projected keyboard bounding quad
        kbd_uv = np.array(
            [[PIANO_U0, PIANO_V0], [PIANO_U1, PIANO_V0], [PIANO_U1, PIANO_V1], [PIANO_U0, PIANO_V1]],
            dtype=np.float64,
        )
        ws = H64[2, 0] * kbd_uv[:, 0] + H64[2, 1] * kbd_uv[:, 1] + H64[2, 2]
        if float(np.min(ws)) <= 1e-4 or float(np.min(ws)) / max(float(np.max(ws)), 1e-6) < 0.28:
            return None
        kbd_px = cv2.perspectiveTransform(kbd_uv.astype(np.float32).reshape(-1, 1, 2), H64).reshape(4, 2)
        if not _is_valid_convex_quad(kbd_px, min_area=5500.0):
            return None
        if (
            float(kbd_px[:, 0].min()) < -0.25 * fw
            or float(kbd_px[:, 0].max()) > 1.25 * fw
            or float(kbd_px[:, 1].min()) < -0.25 * fh
            or float(kbd_px[:, 1].max()) > 1.25 * fh
        ):
            return None
        top_w = float(np.linalg.norm(kbd_px[1] - kbd_px[0]))
        bot_w = float(np.linalg.norm(kbd_px[2] - kbd_px[3]))
        left_h = float(np.linalg.norm(kbd_px[3] - kbd_px[0]))
        right_h = float(np.linalg.norm(kbd_px[2] - kbd_px[1]))
        avg_w = 0.5 * (top_w + bot_w)
        avg_h = 0.5 * (left_h + right_h)
        if avg_w < 140.0 or avg_h < 50.0:
            return None
        aspect_kbd = avg_w / max(avg_h, 1.0)
        if aspect_kbd < 1.05 or aspect_kbd > 4.6:
            return None
        return H64

    def _validate_contour_fallback_rect(
        self,
        rect_bgr: np.ndarray,
        rect_gray: np.ndarray,
        skin_mask: np.ndarray,
        in_frame_mask: np.ndarray,
        bk_quads: List[Optional[np.ndarray]],
    ) -> bool:
        """Strict photometric + 3-2-3-2 comb + skin/paper check on rectified fallback candidate."""
        detected = [(idx, q) for idx, q in enumerate(bk_quads) if q is not None]
        if len(detected) < 6:
            return False
        n_left = sum(1 for idx, _ in detected if idx < 5)
        n_right = sum(1 for idx, _ in detected if idx >= 5)
        if n_left < 2 or n_right < 2:
            return False

        # 1. Consistent black-key dimensions & smooth top-rail progression
        widths: List[float] = []
        heights: List[float] = []
        top_ys: List[Tuple[int, float]] = []
        ink_vals: List[float] = []
        for idx, q in detected:
            w_k = 0.5 * (float(np.linalg.norm(q[1] - q[0])) + float(np.linalg.norm(q[2] - q[3])))
            h_k = 0.5 * (float(np.linalg.norm(q[3] - q[0])) + float(np.linalg.norm(q[2] - q[1])))
            widths.append(w_k)
            heights.append(h_k)
            top_ys.append((BLACK_SPECS[idx][2], 0.5 * float(q[0, 1] + q[1, 1])))
            c = q.mean(axis=0)
            x0 = max(0, int(round(c[0] - 0.25 * w_k)))
            x1 = min(_RECT_W, int(round(c[0] + 0.25 * w_k)) + 1)
            y0 = max(0, int(round(c[1] - 0.25 * h_k)))
            y1 = min(_RECT_H, int(round(c[1] + 0.25 * h_k)) + 1)
            if x1 > x0 and y1 > y0:
                ink_vals.append(float(np.median(rect_gray[y0:y1, x0:x1])))

        med_w = float(np.median(widths))
        med_h = float(np.median(heights))
        if med_w < 8.0 or med_h < 40.0:
            return False
        if float(np.std(widths)) / med_w > 0.24 or float(np.std(heights)) / med_h > 0.24:
            return False
        # Top rail smoothness (per-station step <= 18 rectified px)
        for i in range(len(top_ys) - 1):
            ds = max(1, top_ys[i + 1][0] - top_ys[i][0])
            if abs(top_ys[i + 1][1] - top_ys[i][1]) / float(ds) > 18.0:
                return False

        # 2. Candidate keyboard bounding box must lie inside actual camera frame with low skin (< 15%)
        kx0 = max(0, int(round(_RECT_X0)))
        kx1 = min(_RECT_W, int(round(_RECT_X1)))
        ky0 = max(0, int(round(min(y for _, y in top_ys))))
        ky1 = min(_RECT_H, int(round(max(y for _, y in top_ys) + _RECT_WHITE_H)))
        if (kx1 - kx0) < 80 or (ky1 - ky0) < 60:
            return False
        kbd_in_frame = in_frame_mask[ky0:ky1, kx0:kx1]
        if float(np.mean(kbd_in_frame)) < 0.78:
            return False
        kbd_skin_frac = float(np.mean(skin_mask[ky0:ky1, kx0:kx1]))
        if kbd_skin_frac >= 0.15:
            return False

        # 3. White-paper apron & B-C/E-F white-gap contrast + neutral paper chroma
        ink_med = float(np.median(ink_vals)) if ink_vals else 255.0
        # Measure white apron strictly below each detected black key's actual bottom edge!
        apron_gray_samples: List[np.ndarray] = []
        apron_chroma_samples: List[np.ndarray] = []
        for _idx, q in detected:
            cx_k = float(q[:, 0].mean())
            by_k = 0.5 * float(q[2, 1] + q[3, 1])
            ax0 = max(0, int(round(cx_k - 0.6 * _RECT_WHITE_W)))
            ax1 = min(_RECT_W, int(round(cx_k + 0.6 * _RECT_WHITE_W)))
            ay0 = max(0, int(round(by_k + 12.0)))
            ay1 = min(_RECT_H, int(round(by_k + 0.48 * _RECT_BLACK_H)))
            if ax1 <= ax0 or ay1 <= ay0:
                continue
            ok = in_frame_mask[ay0:ay1, ax0:ax1] & (~skin_mask[ay0:ay1, ax0:ax1])
            if int(np.sum(ok)) < 25:
                continue
            apron_gray_samples.append(rect_gray[ay0:ay1, ax0:ax1][ok])
            patch_bgr = rect_bgr[ay0:ay1, ax0:ax1][ok].astype(np.int16)
            apron_chroma_samples.append(patch_bgr.max(axis=1) - patch_bgr.min(axis=1))

        if not apron_gray_samples:
            return False
        apron_all = np.concatenate(apron_gray_samples)
        apron_med = float(np.median(apron_all))
        chroma_med = float(np.median(np.concatenate(apron_chroma_samples)))
        if apron_med < 95.0 or (apron_med - ink_med) < 55.0 or chroma_med > 58.0:
            return False

        # White-only gaps at j=4 (B3|C4), j=7 (E4|F4), j=11 (B4|C5) must also be bright white paper!
        top_st = np.array([s for s, _ in top_ys], dtype=np.float64)
        top_y_arr = np.array([y for _, y in top_ys], dtype=np.float64)
        gap_samples: List[np.ndarray] = []
        for g_j in (4, 7, 11):
            gx = int(round(_RECT_X0 + g_j * _RECT_WHITE_W))
            gy_top = float(np.interp(float(g_j), top_st, top_y_arr))
            gx0, gx1 = max(0, gx - 5), min(_RECT_W, gx + 6)
            gy0 = max(0, int(round(gy_top + 0.22 * med_h)))
            gy1 = min(_RECT_H, int(round(gy_top + 0.78 * med_h)))
            if gx1 <= gx0 or gy1 <= gy0:
                continue
            ok = in_frame_mask[gy0:gy1, gx0:gx1] & (~skin_mask[gy0:gy1, gx0:gx1])
            if int(np.sum(ok)) >= 20:
                gap_samples.append(rect_gray[gy0:gy1, gx0:gx1][ok])
        if not gap_samples:
            return False
        gap_med = float(np.median(np.concatenate(gap_samples)))
        if gap_med < 95.0 or (gap_med - ink_med) < 55.0:
            return False

        # 4. Curve-aligned 1D black-key 3-2-3-2 comb correlation across the keyboard!
        n_cols = len(_COMB_3232_TEMPLATE)
        xs_cols = np.arange(kx0, kx0 + n_cols, dtype=np.float64)
        st_cols = (xs_cols - _RECT_X0) / _RECT_WHITE_W
        y_mid_cols = np.interp(st_cols, top_st, top_y_arr) + 0.45 * med_h
        band_offs = np.linspace(-0.20 * med_h, 0.20 * med_h, 9, dtype=np.float64)
        ys_band = np.clip(np.round(y_mid_cols[None, :] + band_offs[:, None]).astype(np.int32), 0, _RECT_H - 1)
        xs_band = np.broadcast_to(np.clip(xs_cols.astype(np.int32), 0, _RECT_W - 1)[None, :], ys_band.shape)
        col_gray = rect_gray[ys_band, xs_band].mean(axis=0).astype(np.float64)
        col_dark = np.clip(apron_med - col_gray, 0.0, None)
        col_z = col_dark - float(col_dark.mean())
        col_nrm = float(np.linalg.norm(col_z))
        if col_nrm < 1e-3:
            return False
        comb_corr = float(np.dot(col_z / col_nrm, _COMB_3232_TEMPLATE))
        if comb_corr < 0.55:
            return False

        return True

    # ------------------------------------------------------------------
    # Stage 1: Independent Per-Black-Key Detection & Subpixel Quad Fit
    # ------------------------------------------------------------------
    def _refine_black_key_quad_subpixel(
        self,
        darkness: np.ndarray,
        skin_mask: np.ndarray,
        init_quad: np.ndarray,
        ink_dark: float,
    ) -> np.ndarray:
        """Vectorized 4-sided subpixel edge refinement using bilinear 50%-contrast crossings."""
        h, w = darkness.shape[:2]
        tl, tr, br, bl = init_quad[0], init_quad[1], init_quad[2], init_quad[3]
        center = 0.25 * (tl + tr + br + bl)

        # Edges: (name, p_start, p_end, t_samples, probe_in_px, probe_out_px)
        edges_spec = (
            ("top", tl, tr, np.array([0.20, 0.35, 0.50, 0.65, 0.80]), 7.0, 8.0),
            ("right", tr, br, np.array([0.16, 0.30, 0.44, 0.58, 0.72, 0.86]), 6.0, 7.0),
            # Skip middle 40%-60% of bottom edge where the vertical divider stem exits!
            ("bot", br, bl, np.array([0.16, 0.26, 0.35, 0.65, 0.74, 0.84]), 7.0, 8.0),
            ("left", bl, tl, np.array([0.16, 0.30, 0.44, 0.58, 0.72, 0.86]), 6.0, 7.0),
        )

        fitted_lines: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for name, pa, pb, ts, p_in, p_out in edges_spec:
            edge_vec = pb - pa
            elen = float(np.linalg.norm(edge_vec))
            if elen < 5.0:
                continue
            t_dir = edge_vec / elen
            n_out = np.array([t_dir[1], -t_dir[0]], dtype=np.float64)
            mid_e = 0.5 * (pa + pb)
            if float(np.dot(n_out, mid_e - center)) < 0.0:
                n_out = -n_out

            n_steps = int(round(p_in + p_out)) + 1
            s_vals = np.linspace(-p_in, p_out, n_steps, dtype=np.float64)
            # Vectorized (M, n_steps) sample grid
            bases = pa[None, :] + ts[:, None] * edge_vec[None, :]  # (M, 2)
            xs_2d = bases[:, 0:1] + s_vals[None, :] * n_out[0]
            ys_2d = bases[:, 1:2] + s_vals[None, :] * n_out[1]
            xi_2d = np.clip(np.round(xs_2d).astype(np.int32), 0, w - 1)
            yi_2d = np.clip(np.round(ys_2d).astype(np.int32), 0, h - 1)

            skin_hit = skin_mask[yi_2d, xi_2d].any(axis=1)
            profs = _bilinear_sample(darkness, xs_2d, ys_2d)  # (M, n_steps)
            inner_end = max(2, int(round(p_in)))
            outer_start = min(n_steps - 2, inner_end + 3)

            edge_pts: List[np.ndarray] = []
            step_scale = (p_in + p_out) / max(n_steps - 1, 1)
            for mi in range(len(ts)):
                if skin_hit[mi]:
                    continue
                prof = profs[mi]
                inner_i = int(np.argmax(prof[:inner_end]))
                hi = float(prof[inner_i])
                lo = float(prof[outer_start:].min())
                if hi - lo < 0.16 or hi < 0.22:
                    continue
                thresh = 0.5 * (hi + lo)
                cross = _subpixel_falling_crossing(prof, inner_i, thresh)
                if cross is not None:
                    s_hit = -p_in + cross * step_scale
                    edge_pts.append(bases[mi] + s_hit * n_out)

            if len(edge_pts) >= 3:
                line = _fit_robust_line(np.array(edge_pts, dtype=np.float64))
                if line is not None:
                    fitted_lines[name] = line
            if name not in fitted_lines:
                fitted_lines[name] = (mid_e, t_dir)

        if len(fitted_lines) < 4:
            return init_quad

        c_tl = _intersect_lines(*fitted_lines["top"], *fitted_lines["left"])
        c_tr = _intersect_lines(*fitted_lines["top"], *fitted_lines["right"])
        c_br = _intersect_lines(*fitted_lines["bot"], *fitted_lines["right"])
        c_bl = _intersect_lines(*fitted_lines["bot"], *fitted_lines["left"])
        if c_tl is None or c_tr is None or c_br is None or c_bl is None:
            return init_quad

        refined = np.array([c_tl, c_tr, c_br, c_bl], dtype=np.float64)
        max_shift = float(np.linalg.norm(refined - init_quad, axis=1).max())
        if max_shift > 7.5:
            return init_quad
        return refined

    def _detect_single_black_key(
        self,
        darkness: np.ndarray,
        paper_bg: np.ndarray,
        skin_mask: np.ndarray,
        cx_prior: float,
        cy_prior: float,
        *,
        pad_x: float,
        pad_y: float,
        claimed_centers: Sequence[Tuple[float, float]],
    ) -> Tuple[Optional[np.ndarray], float, bool]:
        """Independently locate & fit a single black key's 4-corner quad in rectified space.

        Returns:
            (quad_rect_4x2 or None, confidence, is_occluded)
        """
        h, w = darkness.shape[:2]
        x0 = max(0, int(math.floor(cx_prior - 0.5 * _RECT_BLACK_W - pad_x)))
        x1 = min(w, int(math.ceil(cx_prior + 0.5 * _RECT_BLACK_W + pad_x)))
        y0 = max(0, int(math.floor(cy_prior - 0.5 * _RECT_BLACK_H - pad_y)))
        y1 = min(h, int(math.ceil(cy_prior + 0.5 * _RECT_BLACK_H + pad_y)))
        if (x1 - x0) < 12 or (y1 - y0) < 30:
            return None, 0.0, False

        roi_skin = skin_mask[y0:y1, x0:x1]
        # Check skin occlusion right over the expected key footprint
        kx0 = max(0, int(round(cx_prior - 0.55 * _RECT_BLACK_W)) - x0)
        kx1 = min(x1 - x0, int(round(cx_prior + 0.55 * _RECT_BLACK_W)) - x0)
        ky0 = max(0, int(round(cy_prior - 0.55 * _RECT_BLACK_H)) - y0)
        ky1 = min(y1 - y0, int(round(cy_prior + 0.55 * _RECT_BLACK_H)) - y0)
        if kx1 > kx0 and ky1 > ky0:
            skin_frac = float(np.mean(roi_skin[ky0:ky1, kx0:kx1]))
            if skin_frac > 0.14:
                return None, 0.0, True

        roi_dark = darkness[y0:y1, x0:x1]
        roi_bg = paper_bg[y0:y1, x0:x1]
        valid = (~roi_skin) & (roi_bg >= 50.0)
        if float(np.mean(valid)) < 0.35:
            return None, 0.0, True

        dark_vals = roi_dark[valid]
        dv = dark_vals[::2] if dark_vals.size > 256 else dark_vals
        k95 = min(dv.size - 1, max(0, int(round(0.95 * (dv.size - 1)))))
        p95 = float(np.partition(dv, k95)[k95])
        if p95 < 0.24:
            return None, 0.0, False

        thresh = max(0.22, 0.48 * p95)
        bin_roi = ((roi_dark >= thresh) & valid).astype(np.uint8) * 255
        # Horizontal open detaches the thin 1-2px vertical white-key divider stem!
        bin_clean = cv2.morphologyEx(bin_roi, cv2.MORPH_OPEN, _BK_OPEN_K)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bin_clean, connectivity=8)
        if num_labels <= 1:
            return None, 0.0, False

        exp_area = _RECT_BLACK_W * _RECT_BLACK_H
        best_label = -1
        best_cost = float("inf")
        best_quad: Optional[np.ndarray] = None
        best_conf = 0.0

        for lbl in range(1, num_labels):
            area = float(stats[lbl, cv2.CC_STAT_AREA])
            if area < 0.38 * exp_area or area > 1.85 * exp_area:
                continue
            bw = float(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = float(stats[lbl, cv2.CC_STAT_HEIGHT])
            if bw < 0.50 * _RECT_BLACK_W or bw > 2.20 * _RECT_BLACK_W:
                continue
            if bh < 0.55 * _RECT_BLACK_H or bh > 1.48 * _RECT_BLACK_H:
                continue

            ccx = x0 + float(centroids[lbl, 0])
            ccy = y0 + float(centroids[lbl, 1])

            # Avoid claiming an adjacent black key already claimed by a neighbor
            too_close_claimed = False
            for ox, oy in claimed_centers:
                if abs(ccx - ox) < 0.48 * _RECT_WHITE_W and abs(ccy - oy) < 0.50 * _RECT_BLACK_H:
                    too_close_claimed = True
                    break
            if too_close_claimed:
                continue

            # Extract exact contour for minAreaRect + solidity
            bx = int(stats[lbl, cv2.CC_STAT_LEFT])
            by = int(stats[lbl, cv2.CC_STAT_TOP])
            b_w = int(stats[lbl, cv2.CC_STAT_WIDTH])
            b_h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            sub = (labels[by : by + b_h, bx : bx + b_w] == lbl).astype(np.uint8)
            cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            cnt = max(cnts, key=cv2.contourArea)
            rect = cv2.minAreaRect(cnt)
            (_, _), (rw, rh), _ = rect
            short_s = min(rw, rh)
            long_s = max(rw, rh)
            if short_s < 0.55 * _RECT_BLACK_W or short_s > 1.45 * _RECT_BLACK_W:
                continue
            if long_s < 0.62 * _RECT_BLACK_H or long_s > 1.38 * _RECT_BLACK_H:
                continue
            solidity = area / max(rw * rh, 1.0)
            if solidity < 0.68:
                continue

            # Reject if component itself is touched heavily by skin
            skin_touch = float(np.mean(roi_skin[by : by + b_h, bx : bx + b_w][sub > 0]))
            if skin_touch > 0.05:
                continue

            dx_n = abs(ccx - cx_prior) / _RECT_WHITE_W
            dy_n = abs(ccy - cy_prior) / _RECT_BLACK_H
            if dx_n > 0.62:
                continue
            size_pen = abs(short_s / _RECT_BLACK_W - 1.0) + abs(long_s / _RECT_BLACK_H - 1.0)
            cost = 1.6 * dx_n + 0.65 * dy_n + 0.5 * size_pen + (1.0 - solidity)
            if cost < best_cost:
                best_cost = cost
                best_label = lbl
                box = cv2.boxPoints(rect).astype(np.float64)
                box[:, 0] += x0 + bx
                box[:, 1] += y0 + by
                best_quad = _order_quad_tl_tr_br_bl(box)
                best_conf = float(np.clip(0.55 + 0.45 * solidity - 0.15 * size_pen, 0.35, 1.0))

        if best_label < 0 or best_quad is None:
            return None, 0.0, False

        # Subpixel 4-edge refinement on this key's own independent quad
        # Estimate ink darkness inside the matched component
        comp_dark = float(np.median(roi_dark[labels == best_label]))
        refined_quad = self._refine_black_key_quad_subpixel(darkness, skin_mask, best_quad, comp_dark)
        return refined_quad, best_conf, False

    def _detect_all_black_keys(
        self,
        darkness: np.ndarray,
        paper_bg: np.ndarray,
        skin_mask: np.ndarray,
    ) -> Tuple[List[Optional[np.ndarray]], List[float], List[bool]]:
        """Detect all 10 black keys independently (2-pass: canonical ROI + neighbor-guided rescue)."""
        n_bk = len(BLACK_SPECS)
        quads: List[Optional[np.ndarray]] = [None] * n_bk
        confs: List[float] = [0.0] * n_bk
        occluded: List[bool] = [False] * n_bk
        claimed: List[Tuple[float, float]] = []

        cy_canon = 0.5 * (_RECT_Y0 + _RECT_BLACK_Y1)
        pad_x = 0.46 * _RECT_WHITE_W
        pad_y = 0.50 * _RECT_BLACK_H

        # Pass 1: independent detection around canonical prior for each of the 10 black keys
        for b_idx, (_midi, _name, station_j, _w_idx) in enumerate(BLACK_SPECS):
            cx_c = _RECT_X0 + station_j * _RECT_WHITE_W
            q, conf, occ = self._detect_single_black_key(
                darkness,
                paper_bg,
                skin_mask,
                cx_c,
                cy_canon,
                pad_x=pad_x,
                pad_y=pad_y,
                claimed_centers=claimed,
            )
            quads[b_idx] = q
            confs[b_idx] = conf
            occluded[b_idx] = occ
            if q is not None:
                c = q.mean(axis=0)
                claimed.append((float(c[0]), float(c[1])))

        # Pass 2: neighbor-extrapolated rescue for any non-occluded missed key (e.g. extreme corner curl)
        detected_idx = [i for i in range(n_bk) if quads[i] is not None]
        if 2 <= len(detected_idx) < n_bk:
            for b_idx in range(n_bk):
                if quads[b_idx] is not None or occluded[b_idx]:
                    continue
                st_j = BLACK_SPECS[b_idx][2]
                # Find 2 nearest detected black keys in station space
                nearest = sorted(detected_idx, key=lambda idx: abs(BLACK_SPECS[idx][2] - st_j))[:2]
                i0, i1 = nearest[0], nearest[1]
                s0, s1 = float(BLACK_SPECS[i0][2]), float(BLACK_SPECS[i1][2])
                c0 = quads[i0].mean(axis=0)  # type: ignore[union-attr]
                c1 = quads[i1].mean(axis=0)  # type: ignore[union-attr]
                if abs(s1 - s0) > 1e-3:
                    t = (float(st_j) - s0) / (s1 - s0)
                    pred_c = c0 + t * (c1 - c0)
                else:
                    pred_c = c0
                q, conf, occ = self._detect_single_black_key(
                    darkness,
                    paper_bg,
                    skin_mask,
                    float(pred_c[0]),
                    float(pred_c[1]),
                    pad_x=0.42 * _RECT_WHITE_W,
                    pad_y=0.35 * _RECT_BLACK_H,
                    claimed_centers=claimed,
                )
                if q is not None:
                    quads[b_idx] = q
                    confs[b_idx] = conf
                    occluded[b_idx] = False
                    c = q.mean(axis=0)
                    claimed.append((float(c[0]), float(c[1])))
                    detected_idx.append(b_idx)
                elif occ:
                    occluded[b_idx] = True

        # Sanity ordering guard: enforce monotonic left-to-right centers across detected black keys
        prev_idx: Optional[int] = None
        for idx in range(n_bk):
            if quads[idx] is None:
                continue
            if prev_idx is not None:
                cx_l = float(quads[prev_idx][:, 0].mean())  # type: ignore[index]
                cx_r = float(quads[idx][:, 0].mean())  # type: ignore[index]
                if cx_r <= cx_l + 4.0:
                    # Drop whichever has lower confidence
                    if confs[prev_idx] < confs[idx]:
                        quads[prev_idx] = None
                        confs[prev_idx] = 0.0
                        prev_idx = idx
                    else:
                        quads[idx] = None
                        confs[idx] = 0.0
                    continue
            prev_idx = idx

        return quads, confs, occluded

    # ------------------------------------------------------------------
    # Stage 2: Piecewise Top/Bottom Rails + 16 Independent White Dividers
    # ------------------------------------------------------------------
    def _measure_horizontal_border_y(
        self,
        darkness: np.ndarray,
        skin_mask: np.ndarray,
        x_center: float,
        y_prior: float,
        slope_dy_dx: float,
        *,
        half_win_x: int = 9,
        search_y: int = 20,
        clamp_x_side: int = 0,  # -1 = left half only, +1 = right half only, 0 = centered
    ) -> Tuple[Optional[float], float]:
        """Vectorized subpixel y measurement of a horizontal printed border ridge."""
        h, w = darkness.shape[:2]
        if clamp_x_side > 0:
            dx_offsets = np.arange(1, half_win_x * 2 + 1, dtype=np.float32)
        elif clamp_x_side < 0:
            dx_offsets = np.arange(-half_win_x * 2, 0, dtype=np.float32)
        else:
            dx_offsets = np.arange(-half_win_x, half_win_x + 1, dtype=np.float32)

        xs = np.round(x_center + dx_offsets).astype(np.int32)
        in_x = (xs >= 1) & (xs < w - 1)
        nx = int(in_x.sum())
        if nx < 5:
            return None, 0.0
        xs = xs[in_x]
        dy_tilt = dx_offsets[in_x] * float(np.clip(slope_dy_dx, -0.45, 0.45))

        y_offsets = np.arange(-search_y, search_y + 1, dtype=np.float32)
        ys_2d = np.round(y_prior + y_offsets[:, None] + dy_tilt[None, :]).astype(np.int32)
        in_y = (ys_2d >= 1) & (ys_2d < h - 1)
        ys_clip = np.clip(ys_2d, 0, h - 1)
        xs_2d = np.broadcast_to(xs[None, :], ys_2d.shape)

        ok_2d = in_y & (~skin_mask[ys_clip, xs_2d])
        ok_cnt = ok_2d.sum(axis=1)
        min_ok = max(4, int(0.55 * nx))
        valid_rows = ok_cnt >= min_ok
        if int(valid_rows.sum()) < 8:
            return None, 0.0

        # Vectorized 35th-percentile across horizontal window (replaces skin/invalid with +2.0 so
        # sorted valid values stay at indices [0 .. ok_cnt-1]!)
        vals = np.where(ok_2d, darkness[ys_clip, xs_2d], 2.0)
        vals.sort(axis=1)
        k_idx = np.clip((ok_cnt * 0.35).astype(np.int32), 0, nx - 1)
        prof = vals[np.arange(len(y_offsets)), k_idx]
        prof = np.where(valid_rows, prof, 0.0).astype(np.float32)

        prof_s = np.convolve(prof, np.array([0.22, 0.56, 0.22], dtype=np.float32), mode="same")
        valid_vals = np.sort(prof_s[valid_rows])
        bg = float(valid_vals[int(0.30 * (len(valid_vals) - 1))])
        scores = np.where(
            valid_rows,
            (prof_s - bg) - 0.0008 * np.abs(y_offsets),
            -1.0,
        )
        best_i = int(np.argmax(scores))
        prom = float(prof_s[best_i] - bg)
        if prom < 0.065:
            return None, 0.0

        sub_i = _parabolic_peak(prof_s, best_i)
        y_meas = y_prior + (-search_y + sub_i)
        conf = float(np.clip(prom / 0.22, 0.35, 1.0))
        return float(y_meas), conf

    def _measure_tilted_divider_x(
        self,
        darkness: np.ndarray,
        skin_mask: np.ndarray,
        p_top: np.ndarray,
        p_bot: np.ndarray,
        *,
        t_start: float,
        t_end: float,
        search_x: int = 10,
    ) -> Tuple[Optional[float], float]:
        """Vectorized horizontal shift measurement of a tilted vertical divider line."""
        h, w = darkness.shape[:2]
        ts = np.linspace(t_start, t_end, 18, dtype=np.float32)
        base_x = p_top[0] + ts * (p_bot[0] - p_top[0])
        base_y = p_top[1] + ts * (p_bot[1] - p_top[1])
        yi = np.round(base_y).astype(np.int32)
        in_y = (yi >= 1) & (yi < h - 1)
        ny = int(in_y.sum())
        if ny < 6:
            return None, 0.0
        base_x = base_x[in_y]
        yi = yi[in_y]

        dxs = np.arange(-search_x, search_x + 1, dtype=np.float32)
        xi_2d = np.round(dxs[:, None] + base_x[None, :]).astype(np.int32)
        in_x = (xi_2d >= 1) & (xi_2d < w - 1)
        xi_clip = np.clip(xi_2d, 0, w - 1)
        yi_2d = np.broadcast_to(yi[None, :], xi_2d.shape)

        ok_2d = in_x & (~skin_mask[yi_2d, xi_clip])
        ok_cnt = ok_2d.sum(axis=1)
        min_ok = max(5, int(0.55 * ny))
        valid_cols = ok_cnt >= min_ok
        if int(valid_cols.sum()) < 7:
            return None, 0.0

        # Vectorized median along the tilted divider segment
        vals = np.where(ok_2d, darkness[yi_2d, xi_clip], 2.0)
        vals.sort(axis=1)
        k_idx = np.clip((ok_cnt // 2).astype(np.int32), 0, ny - 1)
        prof = vals[np.arange(len(dxs)), k_idx]
        prof = np.where(valid_cols, prof, 0.0).astype(np.float32)

        valid_vals = np.sort(prof[valid_cols])
        bg = float(valid_vals[int(0.30 * (len(valid_vals) - 1))])
        scores = np.where(valid_cols, (prof - bg) - 0.0012 * np.abs(dxs), -1.0)
        best_i = int(np.argmax(scores))
        prom = float(prof[best_i] - bg)
        if prom < 0.055:
            return None, 0.0

        sub_i = _parabolic_peak(prof, best_i)
        dx_meas = -search_x + sub_i
        conf = float(np.clip(prom / 0.20, 0.35, 1.0))
        return float(dx_meas), conf

    def _build_piecewise_rails_and_white_keys(
        self,
        darkness: np.ndarray,
        skin_mask: np.ndarray,
        bk_quads: List[Optional[np.ndarray]],
        bk_confs: List[float],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Construct independent top_rail[0..15] & bot_rail[0..15] stations in rectified space.

        Returns:
            (top_pts (16,2), bot_pts (16,2), station_conf (16,), station_occ (16,))
        """
        n_st = NUM_WHITE_KEYS + 1  # 16 stations: j = 0..15
        top_pts = np.zeros((n_st, 2), dtype=np.float64)
        bot_pts = np.zeros((n_st, 2), dtype=np.float64)
        st_conf = np.zeros(n_st, dtype=np.float64)
        st_occ = np.zeros(n_st, dtype=bool)
        is_bk_anchor = np.zeros(n_st, dtype=bool)
        # Local down-axis vector (top -> full white bottom) and local top-rail slope per anchor
        down_vecs: Dict[int, np.ndarray] = {}
        top_slopes: Dict[int, float] = {}
        bk_bot_mids: Dict[int, np.ndarray] = {}

        h_ratio_inv = 1.0 / BLACK_TO_WHITE_H_RATIO  # 118.0 / 73.0 = 1.61644

        # 1. Populate direct black-key anchors (up to 10 stations)
        anchor_js: List[int] = []
        for b_idx, (_midi, _name, j, _w_idx) in enumerate(BLACK_SPECS):
            q = bk_quads[b_idx]
            if q is None:
                continue
            t_mid = 0.5 * (q[0] + q[1])
            b_mid = 0.5 * (q[2] + q[3])
            top_edge = q[1] - q[0]
            slope = float(top_edge[1] / max(abs(top_edge[0]), 1.0))
            d_vec = (b_mid - t_mid) * h_ratio_inv
            top_pts[j] = t_mid
            bot_pts[j] = t_mid + d_vec
            st_conf[j] = bk_confs[b_idx]
            is_bk_anchor[j] = True
            down_vecs[j] = d_vec
            top_slopes[j] = slope
            bk_bot_mids[j] = b_mid
            anchor_js.append(j)

        # Helper to predict top & down_vec at any non-anchor station j from nearest anchors
        def _predict_station_from_anchors(j: int) -> Tuple[np.ndarray, np.ndarray, float]:
            if not anchor_js:
                t_c = np.array([_RECT_X0 + j * _RECT_WHITE_W, _RECT_Y0], dtype=np.float64)
                d_c = np.array([0.0, _RECT_WHITE_H], dtype=np.float64)
                return t_c, d_c, 0.0

            left_a = [a for a in anchor_js if a < j]
            right_a = [a for a in anchor_js if a > j]

            if left_a and right_a:
                jl = left_a[-1]
                jr = right_a[0]
                t_frac = float(j - jl) / float(jr - jl)
                # Linear interpolation baseline
                t_lin = (1.0 - t_frac) * top_pts[jl] + t_frac * top_pts[jr]
                d_lin = (1.0 - t_frac) * down_vecs[jl] + t_frac * down_vecs[jr]

                # Tangent-intersection enhancement for sharp V-creases (e.g. between B3 and C4)!
                # If we have 2 anchors on the left and 2 on the right with diverging slopes,
                # extrapolate both sides to j and average / intersect!
                t_pred = t_lin
                if len(left_a) >= 2 and len(right_a) >= 2:
                    jl0, jl1 = left_a[-2], left_a[-1]
                    jr0, jr1 = right_a[0], right_a[1]
                    vl = (top_pts[jl1] - top_pts[jl0]) / float(jl1 - jl0)
                    vr = (top_pts[jr1] - top_pts[jr0]) / float(jr1 - jr0)
                    # Check if left and right slopes have a genuine kink
                    p_from_l = top_pts[jl1] + vl * float(j - jl1)
                    p_from_r = top_pts[jr0] + vr * float(j - jr0)
                    # Blend toward tangent intersection if they agree well near station j
                    if (
                        abs(p_from_l[1] - p_from_r[1]) < 14.0
                        and abs(p_from_l[0] - p_from_r[0]) < 14.0
                        and abs(vl[1] - vr[1]) > 1.2
                    ):
                        t_pred = 0.5 * (p_from_l + p_from_r)
                sl = float((top_pts[jr][1] - top_pts[jl][1]) / max(abs(top_pts[jr][0] - top_pts[jl][0]), 1.0))
                return t_pred, d_lin, sl

            if right_a:
                # Extrapolate leftward (e.g. j=0 from j=1,2)
                if len(right_a) >= 2:
                    j0, j1 = right_a[0], right_a[1]
                    step = (top_pts[j1] - top_pts[j0]) / float(j1 - j0)
                    t_pred = top_pts[j0] + step * float(j - j0)
                    d_step = (down_vecs[j1] - down_vecs[j0]) / float(j1 - j0)
                    d_pred = down_vecs[j0] + np.clip(d_step * float(j - j0), -18.0, 18.0)
                    sl = float(step[1] / max(abs(step[0]), 1.0))
                else:
                    j0 = right_a[0]
                    t_pred = top_pts[j0] + np.array([(j - j0) * _RECT_WHITE_W, 0.0], dtype=np.float64)
                    d_pred = down_vecs[j0].copy()
                    sl = top_slopes[j0]
                return t_pred, d_pred, sl

            # Extrapolate rightward (e.g. j=14,15 from j=12,13)
            if len(left_a) >= 2:
                j0, j1 = left_a[-2], left_a[-1]
                step = (top_pts[j1] - top_pts[j0]) / float(j1 - j0)
                t_pred = top_pts[j1] + step * float(j - j1)
                d_step = (down_vecs[j1] - down_vecs[j0]) / float(j1 - j0)
                d_pred = down_vecs[j1] + np.clip(d_step * float(j - j1), -18.0, 18.0)
                sl = float(step[1] / max(abs(step[0]), 1.0))
            else:
                j0 = left_a[-1]
                t_pred = top_pts[j0] + np.array([(j - j0) * _RECT_WHITE_W, 0.0], dtype=np.float64)
                d_pred = down_vecs[j0].copy()
                sl = top_slopes[j0]
            return t_pred, d_pred, sl

        # 2. Fill priors + visually refine TOP rail & UPPER dividers for all non-black-key stations
        station_slopes = np.zeros(n_st, dtype=np.float64)
        for j in range(n_st):
            if is_bk_anchor[j]:
                station_slopes[j] = top_slopes[j]
                continue
            t_pred, d_pred, sl = _predict_station_from_anchors(j)
            top_pts[j] = t_pred
            bot_pts[j] = t_pred + d_pred
            down_vecs[j] = d_pred
            station_slopes[j] = sl

            # Check if top area is skin-occluded
            tx_i = int(np.clip(round(t_pred[0]), 0, _RECT_W - 1))
            ty_i = int(np.clip(round(t_pred[1]), 0, _RECT_H - 1))
            if skin_mask[ty_i, tx_i]:
                st_occ[j] = True
                st_conf[j] = 0.45
                continue

            # Measure actual printed top horizontal border at station j
            clamp_side = +1 if j == 0 else (-1 if j == n_st - 1 else 0)
            y_top_m, c_top = self._measure_horizontal_border_y(
                darkness,
                skin_mask,
                float(t_pred[0]),
                float(t_pred[1]),
                sl,
                half_win_x=8,
                search_y=12,
                clamp_x_side=clamp_side,
            )
            if y_top_m is not None and abs(y_top_m - t_pred[1]) <= 8.5:
                dy_shift = y_top_m - t_pred[1]
                top_pts[j, 1] = y_top_m
                bot_pts[j, 1] += dy_shift
                st_conf[j] = max(st_conf[j], c_top)

            # Measure upper vertical divider (clean white area at j in {0, 4, 7, 11, 14, 15})
            if j not in BLACK_BY_STATION:
                dx_u, c_u = self._measure_tilted_divider_x(
                    darkness,
                    skin_mask,
                    top_pts[j],
                    bot_pts[j],
                    t_start=0.10,
                    t_end=0.56,
                    search_x=10,
                )
                if dx_u is not None and abs(dx_u) <= 9.5:
                    top_pts[j, 0] += dx_u
                    bot_pts[j, 0] += dx_u
                    st_conf[j] = max(st_conf[j], c_u)

            if st_conf[j] < 0.30:
                st_conf[j] = 0.55 if len(anchor_js) >= 4 else 0.35

        # 3. Visually measure BOTTOM rail y_bot[j] independently at ALL 16 stations!
        bot_y_meas = np.full(n_st, np.nan, dtype=np.float64)
        bot_y_conf = np.zeros(n_st, dtype=np.float64)
        for j in range(n_st):
            clamp_side = +1 if j == 0 else (-1 if j == n_st - 1 else 0)
            # Estimate local bottom slope from neighboring bot_pts priors
            jl = max(0, j - 1)
            jr = min(n_st - 1, j + 1)
            sl_b = float(
                (bot_pts[jr, 1] - bot_pts[jl, 1]) / max(abs(bot_pts[jr, 0] - bot_pts[jl, 0]), 1.0)
            )
            ym, cm = self._measure_horizontal_border_y(
                darkness,
                skin_mask,
                float(bot_pts[j, 0]),
                float(bot_pts[j, 1]),
                sl_b,
                half_win_x=10,
                search_y=20,
                clamp_x_side=clamp_side,
            )
            if ym is not None:
                # Verify bottom rail is physically below top rail by reasonable white-key height
                h_cand = ym - top_pts[j, 1]
                if 0.62 * _RECT_WHITE_H <= h_cand <= 1.45 * _RECT_WHITE_H:
                    bot_y_meas[j] = ym
                    bot_y_conf[j] = cm

        # Fill / gently de-glitch bottom rail y_bot[j] WITHOUT rounding off sharp V-creases!
        measured_bot_js = [j for j in range(n_st) if not math.isnan(bot_y_meas[j])]
        if len(measured_bot_js) >= 4:
            # First reject isolated 1-station glitches (>9px off from immediate neighbors AND off prior)
            for j in list(measured_bot_js):
                if math.isnan(bot_y_meas[j]):
                    continue
                prev_m = [k for k in range(j) if not math.isnan(bot_y_meas[k])]
                next_m = [k for k in range(j + 1, n_st) if not math.isnan(bot_y_meas[k])]
                y_interp: Optional[float] = None
                if prev_m and next_m:
                    jl, jr = prev_m[-1], next_m[0]
                    t = float(j - jl) / float(jr - jl)
                    y_interp = (1.0 - t) * bot_y_meas[jl] + t * bot_y_meas[jr]
                elif len(next_m) >= 2 and j == 0:
                    j0, j1 = next_m[0], next_m[1]
                    y_interp = bot_y_meas[j0] + (bot_y_meas[j1] - bot_y_meas[j0]) * float(j - j0) / float(j1 - j0)
                elif len(prev_m) >= 2 and j == n_st - 1:
                    j0, j1 = prev_m[-2], prev_m[-1]
                    y_interp = bot_y_meas[j1] + (bot_y_meas[j1] - bot_y_meas[j0]) * float(j - j1) / float(j1 - j0)
                if y_interp is not None:
                    err_nb = abs(bot_y_meas[j] - y_interp)
                    err_pr = abs(bot_y_meas[j] - bot_pts[j, 1])
                    if err_nb > 9.5 and err_pr > 8.5 and bot_y_conf[j] < 0.78:
                        bot_y_meas[j] = np.nan
                        bot_y_conf[j] = 0.0

            # Apply measured y_bot[j], and interpolate residual (y_meas - y_prior) for unmeasured stations
            valid_bot_js = [j for j in range(n_st) if not math.isnan(bot_y_meas[j])]
            if valid_bot_js:
                res_b = np.array([bot_y_meas[j] - bot_pts[j, 1] for j in valid_bot_js], dtype=np.float64)
                for j in range(n_st):
                    if not math.isnan(bot_y_meas[j]):
                        # Blend strongly toward direct measurement
                        w_m = 0.90 if bot_y_conf[j] >= 0.55 else 0.72
                        bot_pts[j, 1] = w_m * bot_y_meas[j] + (1.0 - w_m) * bot_pts[j, 1]
                        st_conf[j] = max(st_conf[j], 0.5 * (st_conf[j] + bot_y_conf[j]))
                    else:
                        # Interpolate vertical residual from nearest measured stations
                        r_interp = float(np.interp(float(j), valid_bot_js, res_b))
                        bot_pts[j, 1] += r_interp

        # 4. Visually measure LOWER white-key vertical dividers x_bot[j] for ALL 16 stations!
        for j in range(n_st):
            # For black-key stations, anchor the lower divider segment cleanly at the black key's bottom center
            if j in bk_bot_mids:
                p_seg_top = bk_bot_mids[j]
                t0, t1 = 0.14, 0.84
                search_x = 9
            else:
                p_seg_top = top_pts[j]
                t0, t1 = 0.66, 0.91
                search_x = 10

            dx_b, c_b = self._measure_tilted_divider_x(
                darkness,
                skin_mask,
                p_seg_top,
                bot_pts[j],
                t_start=t0,
                t_end=t1,
                search_x=search_x,
            )
            if dx_b is not None and abs(dx_b) <= 9.0:
                # Apply the measured horizontal shift to bot_pts[j, 0]
                if j in bk_bot_mids:
                    # Segment midpoint is at ~0.5 between bk_bot_mid and bot_pts[j]
                    # Scale shift cleanly so line from bk_bot_mid through measured midpoint hits bot rail
                    bot_pts[j, 0] += float(np.clip(dx_b * 1.45, -10.5, 10.5))
                else:
                    bot_pts[j, 0] += dx_b
                st_conf[j] = max(st_conf[j], c_b)

        # Suppress isolated 1-station horizontal divider spikes in bot_pts[:, 0] - top_pts[:, 0]
        lean_x = bot_pts[:, 0] - top_pts[:, 0]
        lean_clean = lean_x.copy()
        for j in range(1, n_st - 1):
            lean_ref = 0.5 * (lean_x[j - 1] + lean_x[j + 1])
            err_lx = lean_x[j] - lean_ref
            if abs(err_lx) > 5.5:
                lean_clean[j] = lean_ref + math.copysign(5.5 + 0.2 * (abs(err_lx) - 5.5), err_lx)
        bot_pts[:, 0] = top_pts[:, 0] + lean_clean

        # 5. Crease-preserving outlier-resistant Huber rail filter across all 16 stations!
        # Suppresses isolated 1-station shadow/hand V-spikes without rounding arches or V-creases.
        def _smooth_rail_spikes(rail_y: np.ndarray, is_anchor: np.ndarray, delta: float = 3.2) -> np.ndarray:
            out = rail_y.copy()
            # Two passes handle occasional adjacent corrupted stations cleanly
            for _ in range(2):
                prev = out.copy()
                # Clamp outer endpoints (j=0 and j=15) first so corner spikes cannot pull j=1 or j=14
                y0_ext = 2.0 * prev[1] - prev[2]
                if abs(prev[0] - y0_ext) > delta * 1.15:
                    err0 = prev[0] - y0_ext
                    clamped0 = y0_ext + math.copysign(
                        delta * 1.15 + 0.2 * (abs(err0) - delta * 1.15), err0
                    )
                    out[0] = clamped0
                    prev[0] = clamped0
                y15_ext = 2.0 * prev[n_st - 2] - prev[n_st - 3]
                if abs(prev[n_st - 1] - y15_ext) > delta * 1.15:
                    err15 = prev[n_st - 1] - y15_ext
                    clamped15 = y15_ext + math.copysign(
                        delta * 1.15 + 0.2 * (abs(err15) - delta * 1.15), err15
                    )
                    out[n_st - 1] = clamped15
                    prev[n_st - 1] = clamped15

                for j in range(1, n_st - 1):
                    y_lin = 0.5 * (prev[j - 1] + prev[j + 1])
                    y_ref = y_lin
                    # Tangent-extrapolation check preserves sharp V-creases and arches!
                    if 2 <= j <= n_st - 3:
                        y_l_ext = 2.0 * prev[j - 1] - prev[j - 2]
                        y_r_ext = 2.0 * prev[j + 1] - prev[j + 2]
                        if abs(y_l_ext - y_r_ext) <= 6.5:
                            y_ref = 0.5 * (y_l_ext + y_r_ext)
                    err = prev[j] - y_ref
                    lim = delta * (1.25 if is_anchor[j] else 0.85)
                    if abs(err) > lim:
                        # Huber shrinkage: pull outlier sharply toward tangent-consistent rail
                        sign = 1.0 if err > 0.0 else -1.0
                        shrunk = sign * (lim + 0.18 * (abs(err) - lim))
                        out[j] = y_ref + shrunk
            return out

        top_pts[:, 1] = _smooth_rail_spikes(top_pts[:, 1], is_bk_anchor, delta=2.8)
        bot_pts[:, 1] = _smooth_rail_spikes(bot_pts[:, 1], is_bk_anchor, delta=3.2)

        # Enforce strictly increasing x ordering along top and bottom rails (prevents inverted quads)
        min_gap = 0.42 * _RECT_WHITE_W
        for arr in (top_pts, bot_pts):
            for j in range(1, n_st):
                if arr[j, 0] < arr[j - 1, 0] + min_gap:
                    arr[j, 0] = arr[j - 1, 0] + min_gap

        return top_pts, bot_pts, st_conf, st_occ

    # ------------------------------------------------------------------
    # Stage 3: IDW Occlusion Recovery + Temporal Smoothing
    # ------------------------------------------------------------------
    def _recover_occluded_and_smooth(
        self,
        raw_quads_px: Dict[int, Optional[np.ndarray]],
        prior_quads_px: Dict[int, np.ndarray],
        raw_confs: Dict[int, float],
        raw_occ: Dict[int, bool],
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, float], Dict[int, bool]]:
        """Recover occluded/missed keys via neighbor IDW deformation, then apply deadzone/EMA."""
        # Collect local deformation vectors (curr - prior) and frame-to-frame motion (curr - prev)
        # from all unobstructed, confidently detected keys
        anchor_centers: List[np.ndarray] = []
        anchor_devs: List[np.ndarray] = []  # shape (4, 2) or mean shift (2,)
        anchor_motions: List[Optional[np.ndarray]] = []

        for midi, q in raw_quads_px.items():
            if q is None or raw_occ[midi] or raw_confs[midi] < 0.45:
                continue
            pr = prior_quads_px[midi]
            anchor_centers.append(pr.mean(axis=0))
            anchor_devs.append((q - pr).mean(axis=0))
            if midi in self._prev_unoccluded_px:
                anchor_motions.append((q - self._prev_unoccluded_px[midi]).mean(axis=0))
            else:
                anchor_motions.append(None)

        final_quads: Dict[int, np.ndarray] = {}
        final_confs: Dict[int, float] = {}
        final_occ: Dict[int, bool] = {}

        # Estimate typical white-key pixel width for IDW length scale
        w0 = prior_quads_px[53]
        local_kw_px = max(8.0, float(np.linalg.norm(w0[1] - w0[0])))
        eps = (0.35 * local_kw_px) ** 2

        for midi in range(53, 78):
            q_raw = raw_quads_px[midi]
            pr = prior_quads_px[midi]
            occ = bool(raw_occ[midi])
            conf = float(raw_confs[midi])

            if q_raw is not None and not occ and conf >= 0.40:
                q_est = q_raw.astype(np.float64)
                self._prev_unoccluded_px[midi] = q_est.copy()
            else:
                # Occluded or low-contrast key -> IDW from nearest unobstructed neighbors!
                c_pr = pr.mean(axis=0)
                idw_dev = np.zeros(2, dtype=np.float64)
                idw_mot = np.zeros(2, dtype=np.float64)
                w_dev_sum = 0.0
                w_mot_sum = 0.0
                for ac, ad, am in zip(anchor_centers, anchor_devs, anchor_motions):
                    d2 = float(np.sum((c_pr - ac) ** 2))
                    w = 1.0 / (d2 + eps)
                    idw_dev += w * ad
                    w_dev_sum += w
                    if am is not None:
                        idw_mot += w * am
                        w_mot_sum += w

                if w_dev_sum > 1e-9:
                    idw_dev /= w_dev_sum
                q_prior_bent = pr + idw_dev[None, :]

                if midi in self._prev_quads_px:
                    prev_q = self._prev_quads_px[midi]
                    if w_mot_sum > 1e-9:
                        idw_mot /= w_mot_sum
                        q_held = prev_q + idw_mot[None, :]
                    else:
                        q_held = prev_q
                    # Blend held+IDW-shifted quad with prior+IDW-bend to prevent long-term drift
                    q_est = 0.72 * q_held + 0.28 * q_prior_bent
                    conf = max(0.48, conf * 0.85) if occ else 0.55
                else:
                    q_est = q_prior_bent
                    conf = 0.50 if w_dev_sum > 1e-9 else 0.30
                occ = True if raw_occ[midi] else (q_raw is None)

            # Temporal deadzone + adaptive EMA smoothing per corner
            if self.temporal_smoothing and midi in self._prev_quads_px:
                prev_q = self._prev_quads_px[midi]
                max_disp = float(np.linalg.norm(q_est - prev_q, axis=1).max())
                if max_disp > 45.0:
                    # Rapid handheld camera pan/cut -> snap immediately
                    q_smooth = q_est
                elif max_disp < self.deadzone_px:
                    q_smooth = 0.75 * prev_q + 0.25 * q_est
                else:
                    t = min(1.0, (max_disp - self.deadzone_px) / 3.2)
                    alpha = 0.58 + 0.37 * t  # 0.58 .. 0.95
                    q_smooth = (1.0 - alpha) * prev_q + alpha * q_est
            else:
                q_smooth = q_est

            self._prev_quads_px[midi] = q_smooth.copy()
            final_quads[midi] = q_smooth.astype(np.float32)
            final_confs[midi] = float(np.clip(conf, 0.0, 1.0))
            final_occ[midi] = occ

        return final_quads, final_confs, final_occ

    # ------------------------------------------------------------------
    # Main Public Entry Point: update()
    # ------------------------------------------------------------------
    def update(
        self,
        frame_bgr: np.ndarray,
        H_norm_to_px: Optional[np.ndarray],
        hand_boxes_px: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> IndividualKeysResult:
        """Detect & track all 25 individual piano key polygons on `frame_bgr`."""
        t0 = time.perf_counter()
        if (
            frame_bgr is None
            or not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.ndim < 2
            or frame_bgr.shape[0] <= 0
            or frame_bgr.shape[1] <= 0
            or frame_bgr.size == 0
        ):
            return self._build_held_result(0, 0, t0)
        fh, fw = frame_bgr.shape[:2]
        if self._prev_frame_shape is not None and self._prev_frame_shape != (fh, fw):
            self.reset()
        self._prev_frame_shape = (fh, fw)

        source_mode = "homography_refined"
        H_use: Optional[np.ndarray] = None
        if H_norm_to_px is not None:
            H_arr = np.asarray(H_norm_to_px, dtype=np.float64)
            if H_arr.shape == (3, 3) and np.all(np.isfinite(H_arr)):
                if abs(float(np.linalg.det(H_arr))) > 1e-9:
                    H_use = H_arr

        if H_use is None:
            H_fb = self._estimate_homography_from_black_keys(frame_bgr, hand_boxes_px)
            if H_fb is not None:
                H_use = H_fb
                source_mode = "contour_fallback"
            else:
                return self._build_held_result(fw, fh, t0)

        try:
            H_px_to_norm = np.linalg.inv(H_use)
        except np.linalg.LinAlgError:
            return self._build_held_result(fw, fh, t0)

        H_px_to_rect = _S_NORM_TO_RECT @ H_px_to_norm
        H_rect_to_px = H_use @ _S_RECT_TO_NORM

        # Warp padded sheet region into canonical orientation-invariant rectified buffer
        rect_bgr = cv2.warpPerspective(
            frame_bgr,
            H_px_to_rect,
            (_RECT_W, _RECT_H),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(240, 240, 240),
        )
        rect_gray = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2GRAY)
        in_frame_u8 = cv2.warpPerspective(
            np.full((fh, fw), 255, dtype=np.uint8),
            H_px_to_rect,
            (_RECT_W, _RECT_H),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        in_frame_mask = in_frame_u8 > 127
        skin_mask = _compute_skin_mask_rect(
            rect_bgr, rect_gray, hand_boxes_px, H_px_to_rect, in_frame_mask=in_frame_mask
        )
        darkness, paper_bg = _compute_normalized_darkness(rect_gray)

        # Stage 1: Independent Per-Black-Key Detection (10 keys)
        bk_quads_rect, bk_confs, bk_occ = self._detect_all_black_keys(darkness, paper_bg, skin_mask)
        n_bk_detected = sum(1 for q in bk_quads_rect if q is not None)

        # Strict photometric + geometric validation for no-homography contour fallback
        if source_mode == "contour_fallback":
            if not self._validate_contour_fallback_rect(
                rect_bgr, rect_gray, skin_mask, in_frame_mask, bk_quads_rect
            ):
                return self._build_held_result(fw, fh, t0)

        # Stage 2: Piecewise Curved Top/Bottom Rails + 16 Independent White-Key Dividers
        top_pts, bot_pts, st_conf, st_occ = self._build_piecewise_rails_and_white_keys(
            darkness, skin_mask, bk_quads_rect, bk_confs
        )

        # Compute flat-plane homography prior quads in camera pixel space for all 25 keys
        all_prior_norm = np.vstack([_CANONICAL_QUADS_NORM[m] for m in range(53, 78)]).reshape(-1, 1, 2)
        all_prior_px = cv2.perspectiveTransform(all_prior_norm, H_use).reshape(25, 4, 2).astype(np.float64)
        if not np.all(np.isfinite(all_prior_px)):
            return self._build_held_result(fw, fh, t0)
        prior_quads_px: Dict[int, np.ndarray] = {53 + i: all_prior_px[i] for i in range(25)}

        # Assemble raw rectified quads -> project all detected quads back to camera pixels
        raw_quads_px: Dict[int, Optional[np.ndarray]] = {}
        raw_confs: Dict[int, float] = {}
        raw_occ: Dict[int, bool] = {}

        # Batch-project all available rectified quads in one perspectiveTransform call
        rect_pts_list: List[np.ndarray] = []
        rect_midis: List[int] = []

        # 10 black keys
        for b_idx, (midi, _name, station_j, _w_idx) in enumerate(BLACK_SPECS):
            q_rect = bk_quads_rect[b_idx]
            raw_occ[midi] = bool(bk_occ[b_idx])
            if q_rect is not None:
                rect_pts_list.append(q_rect.astype(np.float32))
                rect_midis.append(midi)
                raw_confs[midi] = float(bk_confs[b_idx])
            else:
                # If black key was occluded or missed, reconstruct local prior from its station!
                raw_quads_px[midi] = None
                raw_confs[midi] = 0.0

        # 15 white keys: quad w = [top[w], top[w+1], bot[w+1], bot[w]]
        for midi, _name, w_idx in WHITE_SPECS:
            q_w = np.array(
                [top_pts[w_idx], top_pts[w_idx + 1], bot_pts[w_idx + 1], bot_pts[w_idx]],
                dtype=np.float32,
            )
            # Check skin occlusion on lower white apron of white key w
            c_low = 0.5 * (0.35 * q_w[0] + 0.65 * q_w[3] + 0.35 * q_w[1] + 0.65 * q_w[2])
            cx_i = int(np.clip(round(float(c_low[0])), 0, _RECT_W - 1))
            cy_i = int(np.clip(round(float(c_low[1])), 0, _RECT_H - 1))
            w_skin = bool(skin_mask[cy_i, cx_i]) or bool(st_occ[w_idx] and st_occ[w_idx + 1])
            c_w = 0.5 * (float(st_conf[w_idx]) + float(st_conf[w_idx + 1]))
            raw_occ[midi] = w_skin
            if n_bk_detected >= 2:
                rect_pts_list.append(q_w)
                rect_midis.append(midi)
                raw_confs[midi] = c_w if not w_skin else max(0.35, c_w * 0.7)
            else:
                raw_quads_px[midi] = None
                raw_confs[midi] = 0.0

        if rect_pts_list:
            stacked = np.vstack(rect_pts_list).reshape(-1, 1, 2)
            mapped = cv2.perspectiveTransform(stacked, H_rect_to_px).reshape(len(rect_midis), 4, 2)
            for idx, midi in enumerate(rect_midis):
                q_m = mapped[idx].astype(np.float64)
                raw_quads_px[midi] = q_m if np.all(np.isfinite(q_m)) else None

        # Stage 3: Occlusion hold + Neighbor IDW + Temporal Smoothing
        if source_mode == "contour_fallback":
            # Verify raw fallback quads BEFORE polluting temporal smoothing state!
            raw_devs = [
                _quad_rms_error(q, prior_quads_px[m])
                for m, q in raw_quads_px.items()
                if q is not None
            ]
            if not raw_devs or max(raw_devs) > 45.0:
                return self._build_held_result(fw, fh, t0)
            for m, q in raw_quads_px.items():
                if q is None:
                    continue
                if not _is_valid_convex_quad(q, min_area=25.0):
                    return self._build_held_result(fw, fh, t0)
                if (
                    float(q[:, 0].min()) < -0.20 * fw
                    or float(q[:, 0].max()) > 1.20 * fw
                    or float(q[:, 1].min()) < -0.20 * fh
                    or float(q[:, 1].max()) > 1.20 * fh
                ):
                    return self._build_held_result(fw, fh, t0)

        final_quads_px, final_confs, final_occ = self._recover_occluded_and_smooth(
            raw_quads_px, prior_quads_px, raw_confs, raw_occ
        )

        # Build output dataclasses ordered MIDI 53..77
        meta_by_midi: Dict[int, Tuple[str, bool, int]] = {}
        for midi, name, w_idx in WHITE_SPECS:
            meta_by_midi[midi] = (name, False, w_idx)
        for midi, name, _st_j, w_idx in BLACK_SPECS:
            meta_by_midi[midi] = (name, True, w_idx)

        inv_w = 1.0 / max(float(fw), 1.0)
        inv_h = 1.0 / max(float(fh), 1.0)

        # Separate true non-planar paper bending from rigid/planar H_prior drift (e.g. 2/4 dots)
        # strictly over unoccluded, high-confidence keys!
        prior_devs_map: Dict[int, float] = {
            m: _quad_rms_error(final_quads_px[m], prior_quads_px[m]) for m in range(53, 78)
        }
        unocc_hi_midis = [
            m for m in range(53, 78) if (not final_occ[m]) and final_confs[m] >= 0.72
        ]
        unocc_hi_bks = [m for m in unocc_hi_midis if meta_by_midi[m][1]]

        plane_devs_map: Dict[int, float] = dict(prior_devs_map)
        is_non_planar = False
        # Resolution-aware scale floor (1.0 at <=720p ~920px keyboard width)
        kbd_span_px = float(
            np.linalg.norm(
                0.5 * (prior_quads_px[77][1] + prior_quads_px[77][2])
                - 0.5 * (prior_quads_px[53][0] + prior_quads_px[53][3])
            )
        )
        res_scale = max(1.0, kbd_span_px / 920.0) if math.isfinite(kbd_span_px) else 1.0

        if len(unocc_hi_midis) >= 5:
            src_plane = np.vstack([_CANONICAL_QUADS_NORM[m] for m in unocc_hi_midis]).astype(np.float32)
            dst_plane = np.vstack([final_quads_px[m] for m in unocc_hi_midis]).astype(np.float32)
            # Use RANSAC when enough keys are locked so 1-2 glitched white-key bottom rails
            # never tilt H_plane and cause false non-planarity on flat black keys.
            if len(unocc_hi_midis) >= 8:
                H_plane, plane_inliers = cv2.findHomography(src_plane, dst_plane, cv2.RANSAC, 4.0 * res_scale)
                if H_plane is None or plane_inliers is None or int(np.sum(plane_inliers)) < 16:
                    H_plane, _ = cv2.findHomography(src_plane, dst_plane, 0)
            else:
                H_plane, _ = cv2.findHomography(src_plane, dst_plane, 0)
            if H_plane is not None and np.all(np.isfinite(H_plane)) and abs(float(np.linalg.det(H_plane))) > 1e-9:
                all_plane_px = cv2.perspectiveTransform(all_prior_norm, H_plane).reshape(25, 4, 2)
                if np.all(np.isfinite(all_plane_px)):
                    for i in range(25):
                        m = 53 + i
                        plane_devs_map[m] = _quad_rms_error(final_quads_px[m], all_plane_px[i])
                    if len(unocc_hi_midis) >= 8 and len(unocc_hi_bks) >= 6:
                        # Evaluate planarity on the unoccluded high-confidence BLACK KEYS (solid ink rectangles
                        # immune to bottom-rail cast shadows and outer E5/F5 extrapolation)
                        bk_pl = np.array([plane_devs_map[m] for m in unocc_hi_bks], dtype=np.float64)
                        bk_rms = float(math.sqrt(float(np.mean(np.square(bk_pl)))))
                        bk_p90 = float(np.percentile(bk_pl, 90))
                        bk_max = float(bk_pl.max())
                        n_bk_hi = int(np.sum(bk_pl >= 2.6 * res_scale))
                        # Genuine bend pushes multiple black keys off any single flat plane
                        is_non_planar = bool(
                            (bk_rms >= 2.65 * res_scale)
                            or (
                                bk_rms >= 2.00 * res_scale
                                and bk_p90 >= 2.85 * res_scale
                                and bk_max >= 3.55 * res_scale
                                and n_bk_hi >= 2
                            )
                        )

        if len(unocc_hi_midis) >= 8 and len(unocc_hi_bks) >= 6:
            pr_ok = np.array([prior_devs_map[m] for m in unocc_hi_midis], dtype=np.float64)
            prior_rms = float(math.sqrt(float(np.mean(np.square(pr_ok)))))
            prior_p90 = float(np.percentile(pr_ok, 90))
            n_prior_hi = int(np.sum(pr_ok >= 5.5 * res_scale))
            prior_triggers = bool(
                (prior_rms >= max(3.2, self.bend_rms_thresh_px) * res_scale)
                or (prior_p90 >= max(6.5, self.bend_max_thresh_px) * res_scale and n_prior_hi >= 3)
            )
            is_bent = bool(prior_triggers and is_non_planar)
        else:
            is_bent = False

        # Report per-key deviation & frame bend metrics strictly over unoccluded high-confidence keys
        active_devs_map = prior_devs_map if is_bent else plane_devs_map
        eval_midis = unocc_hi_midis if len(unocc_hi_midis) >= 4 else []
        if eval_midis:
            eval_arr = np.array([active_devs_map[m] for m in eval_midis], dtype=np.float64)
            bend_rms_px = float(math.sqrt(float(np.mean(np.square(eval_arr)))))
            # Trimmed p95 suppresses single-key outlier spikes while preserving true bend amplitude
            bend_max_px = (
                float(np.percentile(eval_arr, 95)) if is_bent else float(np.percentile(eval_arr, 90))
            )
        else:
            bend_rms_px = 0.0
            bend_max_px = 0.0

        keys_out: List[TrackedKeyPolygon] = []
        keys_by_midi: Dict[int, TrackedKeyPolygon] = {}
        keys_locked = 0

        for midi in range(53, 78):
            name, is_black, w_idx = meta_by_midi[midi]
            q_px = final_quads_px[midi]
            conf = final_confs[midi]
            occ = final_occ[midi]
            dev_px = active_devs_map[midi]
            if conf >= 0.40:
                keys_locked += 1

            q_norm = [
                [round(float(q_px[i, 0]) * inv_w, 5), round(float(q_px[i, 1]) * inv_h, 5)]
                for i in range(4)
            ]
            kp = TrackedKeyPolygon(
                midi=midi,
                note_name=name,
                is_black=is_black,
                white_index=w_idx,
                quad_px=q_px,
                quad_norm=q_norm,
                confidence=round(conf, 4),
                occluded=occ,
                deviation_px=round(dev_px, 3),
            )
            keys_out.append(kp)
            keys_by_midi[midi] = kp

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        result = IndividualKeysResult(
            keys=keys_out,
            keys_by_midi=keys_by_midi,
            keys_locked=keys_locked,
            total_keys=25,
            bend_rms_px=round(bend_rms_px, 3),
            bend_max_px=round(bend_max_px, 3),
            is_bent=is_bent,
            source_mode=source_mode,
            processing_ms=round(elapsed_ms, 3),
        )
        self._prev_result = result
        self._hold_frames = 0
        return result

    def _build_held_result(self, fw: int, fh: int, t0: float) -> IndividualKeysResult:
        """Briefly hold previous valid polygons on short dropout; return source_mode='none' when unlocked."""
        self._hold_frames += 1
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if self._prev_result is not None and self._hold_frames <= 20:
            decay = max(0.35, 0.94 ** self._hold_frames)
            held_keys: List[TrackedKeyPolygon] = []
            held_map: Dict[int, TrackedKeyPolygon] = {}
            locked = 0
            for k in self._prev_result.keys:
                c = round(k.confidence * decay, 4)
                if c >= 0.40:
                    locked += 1
                hk = TrackedKeyPolygon(
                    midi=k.midi,
                    note_name=k.note_name,
                    is_black=k.is_black,
                    white_index=k.white_index,
                    quad_px=k.quad_px.copy(),
                    quad_norm=[list(pt) for pt in k.quad_norm],
                    confidence=c,
                    occluded=True,
                    deviation_px=k.deviation_px,
                )
                held_keys.append(hk)
                held_map[hk.midi] = hk
            return IndividualKeysResult(
                keys=held_keys,
                keys_by_midi=held_map,
                keys_locked=locked,
                total_keys=25,
                bend_rms_px=self._prev_result.bend_rms_px,
                bend_max_px=self._prev_result.bend_max_px,
                is_bent=self._prev_result.is_bent,
                source_mode="held",
                processing_ms=round(elapsed_ms, 3),
            )

        # No active paper lock (or hold expired): clear stale state cleanly -> SEARCHING / 0/25
        self._prev_result = None
        self._prev_quads_px.clear()
        self._prev_unoccluded_px.clear()
        return IndividualKeysResult(
            keys=[],
            keys_by_midi={},
            keys_locked=0,
            total_keys=25,
            bend_rms_px=0.0,
            bend_max_px=0.0,
            is_bent=False,
            source_mode="none",
            processing_ms=round(elapsed_ms, 3),
        )

    # ------------------------------------------------------------------
    # Per-Polygon Hit-Testing: map_point_px()
    # ------------------------------------------------------------------
    def map_point_px(
        self,
        x_px: float,
        y_px: float,
        result: Optional[IndividualKeysResult] = None,
    ) -> Optional[IndividualKeyHit]:
        """Hit-test camera pixel (x_px, y_px) directly against the 25 individual key polygons."""
        res = result if result is not None else self._prev_result
        if res is None or not res.keys:
            return None

        px, py = float(x_px), float(y_px)
        if not (math.isfinite(px) and math.isfinite(py)):
            return None
        black_keys = [k for k in res.keys if k.is_black]
        white_keys = [k for k in res.keys if not k.is_black]

        # 1. Strict inside check on all 10 black-key polygons first
        for bk in black_keys:
            if _point_in_convex_quad(bk.quad_px, px, py):
                u_loc, v_loc = _quad_bilinear_uv(bk.quad_px, px, py)
                return IndividualKeyHit(
                    midi=bk.midi,
                    note_name=bk.note_name,
                    is_black=True,
                    u_local=float(np.clip(u_loc, 0.0, 1.0)),
                    v_local=float(np.clip(v_loc, 0.0, 1.0)),
                    distance_px=0.0,
                    confidence=bk.confidence,
                )

        # 2. Small lateral magnetic capture margin (~8% of black-key width) on black keys
        best_mag_bk: Optional[TrackedKeyPolygon] = None
        best_mag_dist = float("inf")
        best_mag_uv = (0.5, 0.5)
        for bk in black_keys:
            q = bk.quad_px
            bk_w = max(4.0, 0.5 * (float(np.linalg.norm(q[1] - q[0])) + float(np.linalg.norm(q[2] - q[3]))))
            d = _point_to_quad_distance(q, px, py)
            if d <= self.black_magnetic_ratio * bk_w and d < best_mag_dist:
                u_loc, v_loc = _quad_bilinear_uv(q, px, py)
                # Only magnetically capture laterally/top, not below the black-key lip!
                if -0.10 <= v_loc <= 1.02:
                    best_mag_bk = bk
                    best_mag_dist = d
                    best_mag_uv = (u_loc, v_loc)
        if best_mag_bk is not None:
            return IndividualKeyHit(
                midi=best_mag_bk.midi,
                note_name=best_mag_bk.note_name,
                is_black=True,
                u_local=float(np.clip(best_mag_uv[0], 0.0, 1.0)),
                v_local=float(np.clip(best_mag_uv[1], 0.0, 1.0)),
                distance_px=round(best_mag_dist, 3),
                confidence=round(best_mag_bk.confidence * 0.92, 4),
            )

        # 3. Strict inside check on all 15 white-key polygons
        for wk in white_keys:
            if _point_in_convex_quad(wk.quad_px, px, py):
                u_loc, v_loc = _quad_bilinear_uv(wk.quad_px, px, py)
                return IndividualKeyHit(
                    midi=wk.midi,
                    note_name=wk.note_name,
                    is_black=False,
                    u_local=float(np.clip(u_loc, 0.0, 1.0)),
                    v_local=float(np.clip(v_loc, 0.0, 1.0)),
                    distance_px=0.0,
                    confidence=wk.confidence,
                )

        # 4. Nearest-key border fallback within 0.35 white-key widths (prefer black keys on ties)
        best_k: Optional[TrackedKeyPolygon] = None
        best_d = float("inf")
        best_limit = 0.0
        for k in (*black_keys, *white_keys):
            q = k.quad_px
            kw = float(np.linalg.norm(q[1] - q[0]))
            w_equiv = (kw / BLACK_TO_WHITE_W_RATIO) if k.is_black else kw
            limit = self.border_snap_ratio * max(6.0, w_equiv)
            d = _point_to_quad_distance(q, px, py)
            if d <= limit and (d + (0.25 if (best_k is not None and best_k.is_black and not k.is_black) else 0.0)) < best_d:
                best_k = k
                best_d = d
                best_limit = limit

        if best_k is not None:
            u_loc, v_loc = _quad_bilinear_uv(best_k.quad_px, px, py)
            decay = max(0.25, 1.0 - 0.65 * (best_d / max(best_limit, 1e-3)))
            return IndividualKeyHit(
                midi=best_k.midi,
                note_name=best_k.note_name,
                is_black=best_k.is_black,
                u_local=float(np.clip(u_loc, 0.0, 1.0)),
                v_local=float(np.clip(v_loc, 0.0, 1.0)),
                distance_px=round(best_d, 3),
                confidence=round(best_k.confidence * decay, 4),
            )

        return None

    # ------------------------------------------------------------------
    # Visualization Overlay: draw_overlay()
    # ------------------------------------------------------------------
    def draw_overlay(
        self,
        frame_bgr: np.ndarray,
        result: IndividualKeysResult,
        active_midis: Optional[Set[int]] = None,
        waiting_midis: Optional[Set[int]] = None,
    ) -> np.ndarray:
        """Render all 25 individual bent key polygons, labels, active glows, and bend badge."""
        active_set = active_midis if active_midis is not None else set()
        waiting_set = waiting_midis if waiting_midis is not None else set()
        out = frame_bgr.copy()
        if not result.keys:
            return out

        overlay = out.copy()
        white_keys = [k for k in result.keys if not k.is_black]
        black_keys = [k for k in result.keys if k.is_black]

        # Draw white keys first, then black keys on top
        for group in (white_keys, black_keys):
            for k in group:
                poly = np.round(k.quad_px).astype(np.int32).reshape(-1, 1, 2)
                is_active = k.midi in active_set
                is_waiting = k.midi in waiting_set

                if is_active:
                    fill_col = (210, 235, 45) if not k.is_black else (255, 195, 40)
                    cv2.fillConvexPoly(overlay, poly, fill_col)
                elif is_waiting:
                    cv2.fillConvexPoly(overlay, poly, (40, 175, 255))
                elif k.is_black:
                    cv2.fillConvexPoly(overlay, poly, (95, 45, 55))
                else:
                    cv2.fillConvexPoly(overlay, poly, (220, 200, 160))

        cv2.addWeighted(overlay, 0.28, out, 0.72, 0.0, out)

        # Crisp polygonal outlines and note labels
        for group in (white_keys, black_keys):
            for k in group:
                poly = np.round(k.quad_px).astype(np.int32).reshape(-1, 1, 2)
                if k.midi in active_set:
                    col = (235, 255, 60)
                    thick = 2
                elif k.midi in waiting_set:
                    col = (40, 190, 255)
                    thick = 2
                elif k.occluded:
                    col = (0, 180, 255)
                    thick = 1
                elif k.is_black:
                    col = (245, 125, 160)
                    thick = 2
                else:
                    col = (255, 210, 110)
                    thick = 1
                cv2.polylines(out, [poly], True, col, thick, cv2.LINE_AA)

                # Place tiny note label inside each key
                q = k.quad_px
                if k.is_black:
                    lbl_pt = 0.5 * (q[0] + q[2])
                    lbl_col = (255, 230, 245)
                else:
                    # Place in lower white apron (~80% down)
                    lbl_pt = 0.20 * (0.5 * (q[0] + q[1])) + 0.80 * (0.5 * (q[2] + q[3]))
                    lbl_col = (255, 240, 190)
                tx, ty = int(round(float(lbl_pt[0]) - 9)), int(round(float(lbl_pt[1]) + 4))
                cv2.putText(
                    out,
                    k.note_name,
                    (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.34,
                    lbl_col,
                    1,
                    cv2.LINE_AA,
                )

        # Compact status badge
        badge_col = (35, 145, 255) if result.is_bent else (80, 210, 110)
        bend_txt = f"BENT {result.bend_max_px:.1f}px" if result.is_bent else "FLAT"
        label = (
            f"KEYS {result.keys_locked}/{result.total_keys} | {bend_txt} "
            f"| {result.processing_ms:.1f}ms | {result.source_mode}"
        )
        cv2.rectangle(out, (12, 12), (470, 42), (18, 22, 30), -1)
        cv2.rectangle(out, (12, 12), (470, 42), badge_col, 1, cv2.LINE_AA)
        cv2.putText(
            out,
            label,
            (22, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (240, 245, 250),
            1,
            cv2.LINE_AA,
        )
        return out

"""Bent-paper geometric deformation helpers and verification benchmark for IndividualKeyTracker.

Provides:
  1. `apply_paper_bend_warp(frame_bgr, mode, strength=1.0)` — reusable, cached
     `cv2.remap` bend simulator ('none' | 'flat' | 'arch' | 'crease' | 'wave')
     used by both this benchmark and `piano_ws_server.py --simulate-bend`.
  2. High-res synthetic A4 compact piano generator matching `pian_a4_compact.tex`
     (4 corner fiducial dots, 10 black keys, 15 white keys, thin dividers & border).
  3. Head-to-head quantitative benchmark comparing Global Flat Homography vs
     `IndividualKeyTracker` on both synthetic A4 frames and real `HACKA_2`
     webcam recordings (`recordings/session_20261202_1815/raw_cam.mp4`).

Run:
    /Users/teoteo/Desktop/HACKA_2/.venv/bin/python backend/bent_paper_benchmark.py
"""

from __future__ import annotations

from collections import OrderedDict
import math
from pathlib import Path
import sys
import threading
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Allow running both as `python backend/bent_paper_benchmark.py` and `python -m backend.bent_paper_benchmark`
_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from backend.individual_key_tracker import (  # noqa: E402
    BLACK_SPECS,
    BLACK_TO_WHITE_H_RATIO,
    BLACK_TO_WHITE_W_RATIO,
    CANVAS_H_MM,
    CANVAS_W_MM,
    DOT_MARGIN_MM,
    NUM_WHITE_KEYS,
    PAGE_H_MM,
    PAGE_W_MM,
    PIANO_U0,
    PIANO_U1,
    PIANO_V0,
    PIANO_V1,
    WHITE_SPECS,
    WHITE_W_U,
    IndividualKeyTracker,
    build_canonical_key_quads_norm,
    _point_in_convex_quad,
)

# ---------------------------------------------------------------------------
# Cached Bent-Paper Forward & Inverse Displacement Fields
# ---------------------------------------------------------------------------
_REMAP_CACHE_MAX = 16
_REMAP_CACHE_LOCK = threading.Lock()
_REMAP_CACHE: "OrderedDict[Tuple[int, int, str, float], Tuple[np.ndarray, np.ndarray]]" = OrderedDict()


def _forward_displacement(
    xs: np.ndarray,
    ys: np.ndarray,
    w: int,
    h: int,
    mode: str,
    strength: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute physical paper bend forward displacement (dx, dy) in pixels.

    A point (x, y) on the flat sheet moves to (x + dx, y + dy) on the bent sheet.
    """
    m = mode.strip().lower()
    if m in ("none", "flat") or abs(strength) < 1e-6:
        return np.zeros_like(xs, dtype=np.float32), np.zeros_like(ys, dtype=np.float32)

    u = xs.astype(np.float32) / float(max(w, 1))
    v = ys.astype(np.float32) / float(max(h, 1))
    s = float(strength)
    scale_y = float(h) / 720.0
    scale_x = float(w) / 1280.0

    if m == "arch":
        # Cylindrical dome/arch: ~30px vertical bow across center + horizontal foreshortening
        env_u = np.sin(np.pi * np.clip(u, 0.0, 1.0))
        env_v = 0.85 + 0.15 * np.cos(np.pi * (v - 0.5))
        dy = (-30.0 * s * scale_y) * (np.power(np.maximum(env_u, 0.0), 1.35) * env_v)
        dx = (-13.0 * s * scale_x) * np.sin(2.0 * np.pi * u) * env_v
        return dx.astype(np.float32), dy.astype(np.float32)

    if m == "crease":
        # Sharp V-fold crease down the middle right between B3 and C4 (u_c = 0.368)
        u_c = 0.368
        span = 0.44
        tent = np.maximum(0.0, 1.0 - np.abs(u - u_c) / span)
        dy = (-28.0 * s * scale_y) * tent * (0.90 + 0.10 * np.cos(np.pi * (v - 0.5)))
        # Slight inward fold foreshortening on each slope toward the crease apex
        dx = (-11.0 * s * scale_x) * np.sign(u - u_c) * tent * (1.0 - tent)
        return dx.astype(np.float32), dy.astype(np.float32)

    if m == "wave":
        # Asymmetric S-wave curl + lifted right corner
        s_wave = np.sin(2.0 * np.pi * (u - 0.12)) * (0.78 + 0.22 * v)
        corner_u = np.maximum(0.0, (u - 0.55) / 0.45)
        corner_v = np.maximum(0.0, (1.0 - v) / 0.85)
        corner_lift = (corner_u * corner_u) * corner_v
        dy = (21.0 * s * scale_y) * s_wave - (26.0 * s * scale_y) * corner_lift
        dx = (9.5 * s * scale_x) * np.cos(2.0 * np.pi * u) * (v - 0.5)
        return dx.astype(np.float32), dy.astype(np.float32)

    raise ValueError(f"Unknown paper bend mode: {mode!r} (expected none|flat|arch|crease|wave)")


def warp_points_forward(
    pts_xy: np.ndarray,
    w: int,
    h: int,
    mode: str,
    strength: float = 1.0,
) -> np.ndarray:
    """Apply the exact forward paper-bend mapping to an (N, 2) array of pixel points."""
    pts = np.asarray(pts_xy, dtype=np.float32)
    orig_shape = pts.shape
    flat = pts.reshape(-1, 2)
    dx, dy = _forward_displacement(flat[:, 0], flat[:, 1], w, h, mode, strength)
    out = np.empty_like(flat, dtype=np.float32)
    out[:, 0] = flat[:, 0] + dx
    out[:, 1] = flat[:, 1] + dy
    return out.reshape(orig_shape)


def _get_inverse_remap(w: int, h: int, mode: str, strength: float) -> Tuple[np.ndarray, np.ndarray]:
    """Invert forward displacement via fixed-point iteration for exact `cv2.remap`."""
    key = (int(w), int(h), mode.strip().lower(), round(float(strength), 4))
    with _REMAP_CACHE_LOCK:
        cached = _REMAP_CACHE.get(key)
        if cached is not None:
            _REMAP_CACHE.move_to_end(key)
            return cached

    grid_x, grid_y = np.meshgrid(
        np.arange(w, dtype=np.float32),
        np.arange(h, dtype=np.float32),
    )
    src_x = grid_x.copy()
    src_y = grid_y.copy()
    # 5 fixed-point iterations converge to < 1e-4 px for smooth / piecewise-linear warps
    for _ in range(5):
        dx, dy = _forward_displacement(src_x, src_y, w, h, mode, strength)
        src_x = grid_x - dx
        src_y = grid_y - dy

    with _REMAP_CACHE_LOCK:
        _REMAP_CACHE[key] = (src_x, src_y)
        _REMAP_CACHE.move_to_end(key)
        while len(_REMAP_CACHE) > _REMAP_CACHE_MAX:
            _REMAP_CACHE.popitem(last=False)
    return src_x, src_y


def apply_paper_bend_warp(
    frame_bgr: np.ndarray,
    mode: str,
    strength: float = 1.0,
) -> np.ndarray:
    """Warp `frame_bgr` to simulate physical A4 paper bending ('none'|'flat'|'arch'|'crease'|'wave').

    Cached per (width, height, mode, strength) for < 1.5 ms live webcam/video streaming!
    """
    m = mode.strip().lower()
    if m in ("none", "flat") or abs(strength) < 1e-6:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    map_x, map_y = _get_inverse_remap(w, h, m, strength)
    warped = cv2.remap(
        frame_bgr,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped


# ---------------------------------------------------------------------------
# Synthetic High-Res A4 Compact Piano Frame Generator (matches pian_a4_compact.tex)
# ---------------------------------------------------------------------------
def synthesize_a4_piano_frame(
    width: int = 1280,
    height: int = 720,
    *,
    perspective_tilt: bool = True,
    add_lighting_gradient: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render a clean realistic 1280x720 A4 piano camera frame with known exact homography.

    Returns:
        (frame_bgr, H_norm_to_px, dot_centers_px_4x2)
    """
    # Render high-res A4 sheet (4 px/mm -> 1188 x 840) for crisp anti-aliased dividers
    ppm = 4.0
    sw = int(round(PAGE_W_MM * ppm))
    sh = int(round(PAGE_H_MM * ppm))
    sheet = np.full((sh, sw, 3), (236, 239, 242), dtype=np.uint8)

    def mm2px(x_mm: float, y_mm: float) -> Tuple[int, int]:
        return int(round(x_mm * ppm)), int(round(y_mm * ppm))

    # 1. Four black corner fiducial dots (radius 6mm at 16mm margin)
    dot_r = int(round(6.0 * ppm))
    dot_mm = [
        (DOT_MARGIN_MM, DOT_MARGIN_MM),
        (PAGE_W_MM - DOT_MARGIN_MM, DOT_MARGIN_MM),
        (PAGE_W_MM - DOT_MARGIN_MM, PAGE_H_MM - DOT_MARGIN_MM),
        (DOT_MARGIN_MM, PAGE_H_MM - DOT_MARGIN_MM),
    ]
    for dx_mm, dy_mm in dot_mm:
        cv2.circle(sheet, mm2px(dx_mm, dy_mm), dot_r, (20, 20, 22), -1, cv2.LINE_AA)

    # 2. Keyboard rectangle in page mm
    kx0 = DOT_MARGIN_MM + PIANO_U0 * CANVAS_W_MM
    kx1 = DOT_MARGIN_MM + PIANO_U1 * CANVAS_W_MM
    ky0 = DOT_MARGIN_MM + PIANO_V0 * CANVAS_H_MM
    ky1 = DOT_MARGIN_MM + PIANO_V1 * CANVAS_H_MM
    ww_mm = (kx1 - kx0) / float(NUM_WHITE_KEYS)
    bw_mm = ww_mm * BLACK_TO_WHITE_W_RATIO
    bh_mm = (ky1 - ky0) * BLACK_TO_WHITE_H_RATIO

    # White keyboard interior
    cv2.rectangle(sheet, mm2px(kx0, ky0), mm2px(kx1, ky1), (244, 246, 248), -1)

    # 14 interior vertical white-key dividers (0.95pt ≈ 0.34mm -> ~2px at 4px/mm)
    for j in range(1, NUM_WHITE_KEYS):
        x_j = kx0 + j * ww_mm
        cv2.line(sheet, mm2px(x_j, ky0), mm2px(x_j, ky1), (32, 34, 38), 2, cv2.LINE_AA)

    # Faint gray note labels near bottom (matching pian_a4_compact.tex black!35 at +6mm from bottom)
    for _midi, name, w_idx in WHITE_SPECS:
        lx = kx0 + (w_idx + 0.5) * ww_mm
        ly = ky1 - 7.0
        px_l, py_l = mm2px(lx, ly)
        cv2.putText(
            sheet,
            name,
            (px_l - 14, py_l),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (175, 178, 182),
            1,
            cv2.LINE_AA,
        )

    # 10 solid black keys
    for _midi, _name, st_j, _w_idx in BLACK_SPECS:
        bx0 = kx0 + st_j * ww_mm - 0.5 * bw_mm
        bx1 = bx0 + bw_mm
        by1 = ky0 + bh_mm
        cv2.rectangle(sheet, mm2px(bx0, ky0), mm2px(bx1, by1), (18, 20, 22), -1)

    # Outer keyboard border (1.6pt -> 3px)
    cv2.rectangle(sheet, mm2px(kx0, ky0), mm2px(kx1, ky1), (24, 26, 30), 3, cv2.LINE_AA)

    # Project sheet onto dark wooden desk canvas (1280 x 720)
    # Position dots so B3|C4 (u_norm=0.278) sits right at x/W = 0.368 for the V-crease test!
    desk = np.full((height, width, 3), (48, 54, 62), dtype=np.uint8)
    if perspective_tilt:
        dst_dots = np.array(
            [
                [215.0, 128.0],  # TL dot
                [1120.0, 122.0],  # TR dot
                [1146.0, 628.0],  # BR dot
                [188.0, 634.0],  # BL dot
            ],
            dtype=np.float32,
        )
    else:
        dst_dots = np.array(
            [
                [210.0, 125.0],
                [1135.0, 125.0],
                [1135.0, 630.0],
                [210.0, 630.0],
            ],
            dtype=np.float32,
        )

    src_dots_px = np.array([mm2px(x, y) for x, y in dot_mm], dtype=np.float32)
    H_sheet_to_cam = cv2.getPerspectiveTransform(src_dots_px, dst_dots)
    warped_sheet = cv2.warpPerspective(
        sheet, H_sheet_to_cam, (width, height), flags=cv2.INTER_AREA
    )
    sheet_mask = cv2.warpPerspective(
        np.full((sh, sw), 255, dtype=np.uint8), H_sheet_to_cam, (width, height)
    )
    frame = np.where(sheet_mask[:, :, None] > 127, warped_sheet, desk)

    if add_lighting_gradient:
        # Subtle realistic desk lamp gradient across the A4 paper
        gy, gx = np.meshgrid(
            np.linspace(0.92, 1.04, height, dtype=np.float32),
            np.linspace(1.06, 0.84, width, dtype=np.float32),
            indexing="ij",
        )
        shade = (gx * gy)[:, :, None]
        frame = np.clip(frame.astype(np.float32) * shade, 0, 255).astype(np.uint8)

    # Exact flat homography from [0, 1]^2 normalized 4-dot coords -> camera pixels
    canon_norm = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    H_norm_to_px = cv2.getPerspectiveTransform(canon_norm, dst_dots).astype(np.float64)
    return frame, H_norm_to_px, dst_dots


# ---------------------------------------------------------------------------
# Evaluation Metrics (Polygon IoU, Corner Error, Center-Hit Accuracy)
# ---------------------------------------------------------------------------
def _polygon_iou(q1: np.ndarray, q2: np.ndarray) -> float:
    """Compute exact rasterized IoU between two 4-vertex polygons in a tight local bounding box."""
    q1_a = np.asarray(q1, dtype=np.float64)
    q2_a = np.asarray(q2, dtype=np.float64)
    if q1_a.shape != (4, 2) or q2_a.shape != (4, 2):
        return 0.0
    if not (np.all(np.isfinite(q1_a)) and np.all(np.isfinite(q2_a))):
        return 0.0
    pts = np.vstack([q1_a, q2_a])
    x0 = int(math.floor(float(pts[:, 0].min()))) - 2
    y0 = int(math.floor(float(pts[:, 1].min()))) - 2
    x1 = int(math.ceil(float(pts[:, 0].max()))) + 2
    y1 = int(math.ceil(float(pts[:, 1].max()))) + 2
    bw = max(2, x1 - x0)
    bh = max(2, y1 - y0)
    if bw > 4096 or bh > 4096:
        return 0.0
    # 2x supersampled rasterization for subpixel IoU accuracy
    s = 2
    m1 = np.zeros((bh * s, bw * s), dtype=np.uint8)
    m2 = np.zeros((bh * s, bw * s), dtype=np.uint8)
    p1 = np.round((q1_a - np.array([[x0, y0]])) * s).astype(np.int32)
    p2 = np.round((q2_a - np.array([[x0, y0]])) * s).astype(np.int32)
    cv2.fillConvexPoly(m1, p1, 1)
    cv2.fillConvexPoly(m2, p2, 1)
    inter = int(np.count_nonzero(m1 & m2))
    union = int(np.count_nonzero(m1 | m2))
    return float(inter) / float(union) if union > 0 else 0.0


def _flat_homography_hit_midi(
    x_px: float,
    y_px: float,
    flat_quads: Dict[int, np.ndarray],
) -> Optional[int]:
    """Hit-test (x_px, y_px) against flat homography key polygons (black keys first, then white)."""
    for midi, _name, _st, _w in BLACK_SPECS:
        if _point_in_convex_quad(flat_quads[midi], x_px, y_px):
            return midi
    for midi, _name, _w in WHITE_SPECS:
        if _point_in_convex_quad(flat_quads[midi], x_px, y_px):
            return midi
    return None


def _evaluate_mode(
    base_frame: np.ndarray,
    base_H_norm_to_px: np.ndarray,
    base_dots_px: np.ndarray,
    mode: str,
    *,
    strength: float = 1.0,
    n_timing_runs: int = 5,
    drop_homography: bool = False,
) -> Dict[str, float]:
    """Evaluate Global Flat Homography vs IndividualKeyTracker on one bend mode."""
    h, w = base_frame.shape[:2]
    warped_frame = apply_paper_bend_warp(base_frame, mode, strength=strength)

    # Warped 4 corner dots -> Global Flat Homography (what a standard flat 4-dot tracker gets!)
    warped_dots = warp_points_forward(base_dots_px, w, h, mode, strength=strength)
    canon_norm = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    H_flat = cv2.getPerspectiveTransform(canon_norm, warped_dots.astype(np.float32)).astype(np.float64)

    canon_quads = build_canonical_key_quads_norm()
    gt_quads: Dict[int, np.ndarray] = {}
    gt_centers: Dict[int, Tuple[float, float]] = {}
    flat_quads: Dict[int, np.ndarray] = {}

    for midi in range(53, 78):
        q_norm = canon_quads[midi].reshape(-1, 1, 2)
        q_base_px = cv2.perspectiveTransform(q_norm, base_H_norm_to_px).reshape(4, 2)
        gt_quads[midi] = warp_points_forward(q_base_px, w, h, mode, strength=strength)
        flat_quads[midi] = cv2.perspectiveTransform(q_norm, H_flat).reshape(4, 2)

        # True hit center: geometric center for black keys, lower open apron center (v=0.80) for white keys
        is_black = midi in {s[0] for s in BLACK_SPECS}
        if is_black:
            c_norm = np.array([[[0.5 * (canon_quads[midi][0, 0] + canon_quads[midi][1, 0]),
                                 0.5 * (canon_quads[midi][0, 1] + canon_quads[midi][2, 1])]]], dtype=np.float32)
        else:
            u_mid = 0.5 * (canon_quads[midi][0, 0] + canon_quads[midi][1, 0])
            v_apron = PIANO_V0 + 0.80 * (PIANO_V1 - PIANO_V0)
            c_norm = np.array([[[u_mid, v_apron]]], dtype=np.float32)
        c_base_px = cv2.perspectiveTransform(c_norm, base_H_norm_to_px).reshape(2)
        c_warp = warp_points_forward(c_base_px, w, h, mode, strength=strength)
        gt_centers[midi] = (float(c_warp[0]), float(c_warp[1]))

    # Run IndividualKeyTracker (disable smoothing for single-frame accuracy measurement; measure latency over N runs)
    tracker = IndividualKeyTracker(temporal_smoothing=False)
    H_in = None if drop_homography else H_flat
    res = tracker.update(warped_frame, H_in)

    times_ms: List[float] = []
    for _ in range(n_timing_runs):
        t0 = time.perf_counter()
        res = tracker.update(warped_frame, H_in)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    avg_ms = float(np.mean(times_ms))

    flat_ious: List[float] = []
    flat_errs: List[float] = []
    flat_hits = 0
    flat_grid_hits = 0

    ind_ious: List[float] = []
    ind_errs: List[float] = []
    ind_hits = 0
    ind_grid_hits = 0
    total_grid_pts = 0

    black_midis = {s[0] for s in BLACK_SPECS}
    # Interior touch points per key (3x3 grid inside each key's playable area = 225 points total)
    grid_us = (0.20, 0.50, 0.80)
    grid_vs_bk = (0.18, 0.50, 0.84)
    grid_vs_wk = (0.68, 0.80, 0.92)

    for midi in range(53, 78):
        gt_q = gt_quads[midi]
        fl_q = flat_quads[midi]
        cx, cy = gt_centers[midi]

        flat_ious.append(_polygon_iou(fl_q, gt_q))
        flat_errs.append(float(np.linalg.norm(fl_q - gt_q, axis=1).mean()))
        if _flat_homography_hit_midi(cx, cy, flat_quads) == midi:
            flat_hits += 1

        if midi in res.keys_by_midi:
            in_q = res.keys_by_midi[midi].quad_px
            ind_ious.append(_polygon_iou(in_q, gt_q))
            ind_errs.append(float(np.linalg.norm(in_q - gt_q, axis=1).mean()))
        else:
            ind_ious.append(0.0)
            ind_errs.append(99.0)

        hit = tracker.map_point_px(cx, cy, res)
        if hit is not None and hit.midi == midi:
            ind_hits += 1

        # Dense 3x3 interior touch-grid test on true bent key surface
        q_norm = canon_quads[midi]
        u0_k, u1_k = float(q_norm[0, 0]), float(q_norm[1, 0])
        v0_k, v1_k = float(q_norm[0, 1]), float(q_norm[2, 1])
        v_list = grid_vs_bk if midi in black_midis else grid_vs_wk
        pts_uv = np.array(
            [[u0_k + gu * (u1_k - u0_k), v0_k + gv * (v1_k - v0_k)] for gu in grid_us for gv in v_list],
            dtype=np.float32,
        )
        pts_base = cv2.perspectiveTransform(pts_uv.reshape(-1, 1, 2), base_H_norm_to_px).reshape(-1, 2)
        pts_warp = warp_points_forward(pts_base, w, h, mode, strength=strength)
        for px_g, py_g in pts_warp:
            total_grid_pts += 1
            if _flat_homography_hit_midi(float(px_g), float(py_g), flat_quads) == midi:
                flat_grid_hits += 1
            gh = tracker.map_point_px(float(px_g), float(py_g), res)
            if gh is not None and gh.midi == midi:
                ind_grid_hits += 1

    return {
        "flat_iou": float(np.mean(flat_ious)),
        "flat_err_px": float(np.mean(flat_errs)),
        "flat_hits": float(flat_hits),
        "flat_grid_acc": 100.0 * flat_grid_hits / max(total_grid_pts, 1),
        "ind_iou": float(np.mean(ind_ious)),
        "ind_err_px": float(np.mean(ind_errs)),
        "ind_hits": float(ind_hits),
        "ind_grid_acc": 100.0 * ind_grid_hits / max(total_grid_pts, 1),
        "keys_locked": float(res.keys_locked),
        "bend_rms_px": float(res.bend_rms_px),
        "bend_max_px": float(res.bend_max_px),
        "is_bent": 1.0 if res.is_bent else 0.0,
        "ms": avg_ms,
    }


def _print_table(title: str, rows: List[Tuple[str, Dict[str, float]]]) -> None:
    print(f"\n=== {title} ===")
    hdr = (
        f"{'Mode':<16} | {'Flat IoU':>8} {'Ind IoU':>8} | "
        f"{'Flat Err':>8} {'Ind Err':>8} | "
        f"{'Center':>7} | {'FlatGrid':>8} {'IndGrid':>8} | "
        f"{'BendMax':>7} {'Bent?':>5} {'Latency':>8}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, m in rows:
        bent_str = "YES" if m["is_bent"] > 0.5 else "NO"
        print(
            f"{name:<16} | "
            f"{m['flat_iou']:8.3f} {m['ind_iou']:8.3f} | "
            f"{m['flat_err_px']:6.2f}px {m['ind_err_px']:6.2f}px | "
            f"{int(m['ind_hits']):>2d}/25   | "
            f"{m['flat_grid_acc']:7.1f}% {m['ind_grid_acc']:7.1f}% | "
            f"{m['bend_max_px']:5.1f}px {bent_str:>5} {m['ms']:6.2f}ms"
        )


def _synthesize_non_paper_negative_frames(width: int = 1280, height: int = 720) -> List[Tuple[str, np.ndarray]]:
    """Synthesize adversarial non-paper webcam scenes (people/faces, office, blinds, noise)."""
    rng = np.random.default_rng(42)
    frames: List[Tuple[str, np.ndarray]] = []

    # 1. People / faces / skin tones + dark vertical hair & clothing shadows in an office
    face_room = np.full((height, width, 3), (175, 180, 185), dtype=np.uint8)
    # Dark office monitor / chairs in background
    cv2.rectangle(face_room, (60, 80), (420, 420), (40, 44, 52), -1)
    cv2.rectangle(face_room, (860, 60), (1220, 380), (55, 58, 65), -1)
    # Two skin-toned faces/torsos with dark vertical hair & shirt stripes
    for cx in (460, 790):
        cv2.ellipse(face_room, (cx, 320), (115, 145), 0, 0, 360, (132, 162, 212), -1)
        cv2.ellipse(face_room, (cx, 600), (170, 150), 0, 0, 360, (52, 58, 68), -1)
        # Hair / shadow vertical bars near face
        for dx in (-95, -60, -25, 25, 60, 95):
            cv2.rectangle(face_room, (cx + dx - 10, 210), (cx + dx + 10, 370), (28, 30, 36), -1)
    frames.append(("people/faces", face_room))

    # 2. Evenly-spaced dark vertical blinds / radiator stripes on bright white wall
    blinds = np.full((height, width, 3), (232, 234, 236), dtype=np.uint8)
    for k in range(14):
        bx = 160 + k * 66
        cv2.rectangle(blinds, (bx, 140), (bx + 36, 400), (25, 26, 28), -1)
    frames.append(("window_blinds", blinds))

    # 3. Dark office bookshelf / clutter on medium warm background
    office = np.full((height, width, 3), (110, 128, 148), dtype=np.uint8)
    for _ in range(28):
        x0 = int(rng.integers(40, width - 100))
        y0 = int(rng.integers(60, height - 220))
        bw = int(rng.integers(18, 55))
        bh = int(rng.integers(110, 240))
        col = tuple(int(c) for c in rng.integers(15, 85, size=3))
        cv2.rectangle(office, (x0, y0), (x0 + bw, y0 + bh), col, -1)
    frames.append(("office_clutter", office))

    # 4. Dark low-light room with random texture/noise
    dark_noise = rng.integers(8, 52, size=(height, width, 3), dtype=np.uint8)
    frames.append(("dark_noise", dark_noise))

    return frames


def run_benchmark() -> int:
    # 1. Synthetic A4 Suite
    synth_frame, synth_H, synth_dots = synthesize_a4_piano_frame(1280, 720)
    synth_rows: List[Tuple[str, Dict[str, float]]] = []
    for mode in ("flat", "arch", "crease", "wave"):
        synth_rows.append((mode, _evaluate_mode(synth_frame, synth_H, synth_dots, mode)))
    # Also verify contour fallback (H_norm_to_px = None) on arched sheet!
    synth_rows.append(
        (
            "arch (no-H fb)",
            _evaluate_mode(synth_frame, synth_H, synth_dots, "arch", drop_homography=True),
        )
    )
    _print_table("Synthetic A4 Piano (1280x720, pian_a4_compact.tex geometry)", synth_rows)

    # 2. Occlusion Hold + IDW Test on Arched Sheet
    warped_arch = apply_paper_bend_warp(synth_frame, "arch", strength=1.0)
    warped_dots = warp_points_forward(synth_dots, 1280, 720, "arch", strength=1.0)
    canon_norm = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    H_arch = cv2.getPerspectiveTransform(canon_norm, warped_dots.astype(np.float32)).astype(np.float64)
    occ_tracker = IndividualKeyTracker(temporal_smoothing=True)
    res_clean = occ_tracker.update(warped_arch, H_arch)
    # Place a synthetic hand box covering C4..E4
    c4_q = res_clean.keys_by_midi[60].quad_px
    e4_q = res_clean.keys_by_midi[64].quad_px
    hand_box = (
        int(min(c4_q[:, 0].min(), e4_q[:, 0].min())) - 5,
        int(min(c4_q[:, 1].min(), e4_q[:, 1].min())) - 5,
        int(max(c4_q[:, 0].max(), e4_q[:, 0].max())) + 5,
        int(max(c4_q[:, 1].max(), e4_q[:, 1].max())) + 5,
    )
    ok_all = True
    res_occ = occ_tracker.update(warped_arch, H_arch, hand_boxes_px=[hand_box])
    occ_count = sum(1 for k in res_occ.keys if k.occluded)
    if 60 in res_occ.keys_by_midi:
        c4_drift = float(np.linalg.norm(res_occ.keys_by_midi[60].quad_px - c4_q, axis=1).mean())
    else:
        c4_drift = 99.0
        ok_all = False
    occ_ok = (res_occ.keys_locked == 25) and (occ_count >= 2) and (c4_drift < 8.0)
    if not occ_ok:
        ok_all = False
    print(
        f"\nOcclusion IDW Check (arch + hand over C4..E4): "
        f"keys_locked={res_occ.keys_locked}/25, occluded={occ_count}, "
        f"C4 drift={c4_drift:.2f}px | {'PASS' if occ_ok else 'FAIL'}"
    )

    # 3. Non-Paper False-Lock Rejection Suite (H_norm_to_px=None on faces/blinds/office/noise)
    print("\n=== Non-Paper False-Lock Rejection (H_norm_to_px=None) ===")
    for neg_name, neg_frame in _synthesize_non_paper_negative_frames(1280, 720):
        neg_tr = IndividualKeyTracker(temporal_smoothing=False)
        neg_res = neg_tr.update(neg_frame, None)
        passed = (
            neg_res.keys_locked == 0
            and len(neg_res.keys) == 0
            and (not neg_res.is_bent)
            and neg_res.source_mode == "none"
        )
        status = "PASS" if passed else "FAIL"
        print(
            f"  {neg_name:<16} | keys_locked={neg_res.keys_locked:>2d}/25 | "
            f"source_mode={neg_res.source_mode:<16} | is_bent={str(neg_res.is_bent):<5} | {status}"
        )
        if not passed:
            ok_all = False

    # 4. Real HACKA_2 Webcam Recording Suite (180-deg rotated real camera!)
    hacka2_dir = Path("/Users/teoteo/Desktop/HACKA_2")
    rec_path = hacka2_dir / "recordings" / "session_20261202_1815" / "raw_cam.mp4"
    real_rows: List[Tuple[str, Dict[str, float]]] = []
    if rec_path.exists() and (hacka2_dir / "page_tracker.py").exists():
        if str(hacka2_dir) not in sys.path:
            sys.path.insert(0, str(hacka2_dir))
        from page_tracker import PageTracker  # type: ignore[import-not-found]

        cap = cv2.VideoCapture(str(rec_path))
        pt = PageTracker()
        real_frame: Optional[np.ndarray] = None
        real_H: Optional[np.ndarray] = None
        real_dots: Optional[np.ndarray] = None
        for idx in range(60):
            ok, frm = cap.read()
            if not ok:
                break
            pr = pt.update(frm)
            # Wait until PageTracker EMA has settled (~frame 45) for clean flat reference
            if idx >= 45 and pr.H_norm_to_cam is not None and pr.corners_px is not None:
                real_frame = frm
                real_H = pr.H_norm_to_cam.astype(np.float64)
                real_dots = pr.corners_px.astype(np.float32)
                break
        cap.release()

        if real_frame is not None and real_H is not None and real_dots is not None:
            for mode in ("flat", "arch", "crease", "wave"):
                real_rows.append((mode, _evaluate_mode(real_frame, real_H, real_dots, mode)))
            real_rows.append(
                (
                    "arch (no-H fb)",
                    _evaluate_mode(real_frame, real_H, real_dots, "arch", drop_homography=True),
                )
            )
            _print_table(
                "Real HACKA_2 Webcam Recording (raw_cam.mp4, 1280x720, 180-deg rotated!)",
                real_rows,
            )
    else:
        print("\n[Note] Real HACKA_2 recording not found; skipped real-video suite.")

    # Verification assertions
    for suite_name, rows in (("synthetic", synth_rows), ("real", real_rows)):
        for mode_name, m in rows:
            if mode_name in ("flat", "arch", "crease", "wave", "arch (no-H fb)"):
                acc = m["ind_hits"] / 25.0
                if acc < 0.92:
                    print(f"[FAIL] {suite_name}/{mode_name}: hit accuracy {acc*100:.1f}% < 92%")
                    ok_all = False
                if mode_name != "flat" and m["ind_err_px"] >= m["flat_err_px"]:
                    print(
                        f"[FAIL] {suite_name}/{mode_name}: Ind err {m['ind_err_px']:.2f}px >= Flat err {m['flat_err_px']:.2f}px"
                    )
                    ok_all = False
                if mode_name != "flat" and m["is_bent"] < 0.5:
                    print(f"[FAIL] {suite_name}/{mode_name}: expected is_bent=True")
                    ok_all = False
                if mode_name == "flat" and m["is_bent"] > 0.5:
                    print(f"[FAIL] {suite_name}/{mode_name}: expected is_bent=False on flat sheet")
                    ok_all = False

    print("\nBENCHMARK RESULT:", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(run_benchmark())

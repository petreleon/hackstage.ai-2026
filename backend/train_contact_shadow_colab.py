#!/usr/bin/env python3
"""Google Colab A100 GPU trainer (v3.1) for BentContactShadowNet.

Trains `BentContactShadowNet v3.1` (dual-head FP32 + full-INT8 LiteRT) with strictly
session-disjoint multi-domain evaluation & anti-overfitting regularization:
  - Train pool:
      1. 6 real sessions in `/content/drive/MyDrive/piano_v8/real_train_v80.npz`
         (1504, 1730, 2013, 2156_v414, 1425_v51, blackkeys + arch/crease/wave warps)
      2. Live bent+flat demo session `recordings/session_20261212_163636/` (domain-balanced)
  - Strictly Unseen Held-Out Validation (ZERO training leakage):
      1. `session_20261202_1815` (warm overhead, flat + arch-bent)
      2. 100% of `recordings/session_20261212_145311/` (f=0..690, blue stage + black keys)

v3.1 Architecture & Training Upgrades:
  - Multi-scale (3x3 + 5x5) depthwise-separable residual blocks + SE channel attention
  - Physics-guided FiLM conditioning (`Multiply` + `Add`) inside Stage 2 & Stage 3 blocks
  - Focal / hover-weighted BCE + positive-gated Soft Dice & pos-weighted pixel BCE mask loss
  - Same-key-type MixUp (`Beta(0.35, 0.35)`), stage-LED (`B/R > 2.1x`) & backlit augs
  - Domain-balanced / worst-group weighting + Stage-2 hard-negative hover mining
  - Synchronized per-sample crop+mask 2D shift + balanced 0.25x4 multi-domain selection
  - Per-key-type Platt calibration (`*_white`, `*_black`, `T in [0.20, 2.8]`) alongside global keys
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
for _p in (str(REPO_ROOT), str(BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backend.bent_paper_benchmark import apply_paper_bend_warp, warp_points_forward  # noqa: E402
from backend.contact_shadow_features import (  # noqa: E402
    CHANNEL_NAMES,
    CROP_CHANNELS,
    CROP_SIZE,
    MASK_SIZE,
    PHYS_DIM,
    PHYS_FEATURE_NAMES,
    extract_bent_contact_shadow_crop,
)
from backend.individual_key_tracker import (  # noqa: E402
    BLACK_SPECS,
    IndividualKeyTracker,
    PIANO_U0,
    PIANO_V0,
    PIANO_V1,
    WHITE_SPECS,
    WHITE_W_U as IKT_WHITE_W_U,
    build_canonical_key_quads_norm,
)
from backend.train_contact_shadow_metal import (  # noqa: E402
    FINGER_LANDMARK_INDICES,
    _compute_finger_scale_px,
    _eval_exported_tflite,
    _sigmoid,
    build_augmented_dataset_v3,
    build_bent_contact_shadow_net_v3,
    compute_auroc,
    compute_binary_metrics,
    compute_binary_metrics_per_key,
    compute_domain_balanced_weights,
    compute_multidomain_selection_score,
    empty_dataset_dict,
    make_focal_contact_loss,
    make_mask_soft_dice_bce_loss,
    mine_hard_negative_hover_weights,
)

DEFAULT_NPZ_PATH = Path("/content/drive/MyDrive/piano_v8/real_train_v80.npz")
DEFAULT_LIVE_TRAIN_SESSION_DIR = REPO_ROOT / "recordings" / "session_20261212_163636"
DEFAULT_STAGE_SESSION_DIR = REPO_ROOT / "recordings" / "session_20261212_145311"
DEFAULT_DIFFUSE_VIDEO_PATH = REPO_ROOT / "recordings" / "browser_session_20261213_083634" / "raw_cam.webm"
DEFAULT_SFN_MODEL_PATH = REPO_ROOT / "web" / "public" / "models" / "sheet_finger_net.tflite"
DEFAULT_SFN_META_PATH = REPO_ROOT / "web" / "public" / "models" / "sheet_finger_net_meta.json"
DEFAULT_HAND_TASK_PATH = Path("/content/hand_landmarker.task")
DEFAULT_MODELS_DIR = BACKEND_DIR / "models"
DEFAULT_DRIVE_OUT_DIR = Path("/content/drive/MyDrive/piano_v8/bent_contact_shadow_a100")

DEFAULT_TRAIN_SESSIONS: Tuple[str, ...] = (
    "session_20261202_1504",
    "session_20261202_1730",
    "session_20261202_2013",
    "session_20261205_2156_v414",
    "session_20261206_1425_v51",
    "session_blackkeys",
)
DEFAULT_VAL_SESSIONS: Tuple[str, ...] = ("session_20261202_1815",)

MODEL_VERSION = "BentContactShadowNet-v3.2-diffuse-colab-a100"
UPSCALE_FACTOR = 3
SFN_RECT_W = 256
SFN_RECT_H = 192
SFN_U_MIN = -0.15
SFN_U_MAX = 1.15
SFN_V_MIN = -0.22
SFN_V_MAX = 1.22
SFN_CANON_NORM_FROM_RECT = np.linalg.inv(
    np.array(
        [
            [SFN_RECT_W / (SFN_U_MAX - SFN_U_MIN), 0.0, -SFN_U_MIN * SFN_RECT_W / (SFN_U_MAX - SFN_U_MIN)],
            [0.0, SFN_RECT_H / (SFN_V_MAX - SFN_V_MIN), -SFN_V_MIN * SFN_RECT_H / (SFN_V_MAX - SFN_V_MIN)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
)

_CANON_KEY_QUADS: Dict[int, np.ndarray] = build_canonical_key_quads_norm()
_BLACK_MIDIS: Set[int] = {int(s[0]) for s in BLACK_SPECS}
_WHITE_MIDIS: List[int] = [m for m in sorted(_CANON_KEY_QUADS.keys()) if m not in _BLACK_MIDIS]
_ORDERED_MIDIS: List[int] = [int(s[0]) for s in BLACK_SPECS] + _WHITE_MIDIS
_CANON_KEY_CENTERS: Dict[int, np.ndarray] = {
    m: np.mean(q, axis=0).astype(np.float32) for m, q in _CANON_KEY_QUADS.items()
}

_SKIN_OPEN_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_SKIN_CLOSE_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

# Audited visual ground truth for recordings/session_20261212_145311/
# (from docs/TRAINING_ARCHITECTURE_AND_FEEDBACK.md Section 2, Action 4)
_STAGE_PRESS_RANGES: Tuple[Tuple[int, int, Tuple[int, ...]], ...] = (
    (72, 81, (60,)),
    (95, 118, (60,)),
    (126, 140, (60,)),
    (143, 152, (60,)),
    (186, 221, (60,)),
    (226, 229, (60,)),
    (239, 261, (60,)),
    (266, 270, (60,)),
    (275, 277, (64,)),
    (278, 280, (65,)),
    (283, 311, (65,)),
    (312, 312, (64,)),
    (320, 327, (65,)),
    (348, 354, (60,)),
    (368, 368, (61, 62)),
    (390, 405, (64,)),
    (414, 432, (65,)),
    (456, 472, (67,)),
    (514, 514, (61, 62)),
    (541, 587, (73, 74)),
    (590, 621, (73, 74)),
)
_STAGE_HOVER_RANGES: Tuple[Tuple[int, int], ...] = (
    (0, 25),
    (42, 67),
    (83, 86),
    (154, 185),
    (357, 366),
    (372, 387),
    (406, 413),
    (435, 453),
    (475, 490),
    (502, 511),
    (517, 517),
)


def _detect_gpu_label() -> str:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        name = r.stdout.strip().splitlines()[0].strip() if r.stdout.strip() else ""
        if name:
            return name
    except Exception:
        pass
    return "NVIDIA GPU"


def _decode_bgr_320(jb: np.ndarray, offs: np.ndarray, idx: int) -> np.ndarray:
    buf = jb[int(offs[idx]) : int(offs[idx + 1])]
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to decode JPEG frame {idx}")
    return bgr


def _hit_key_norm(u: float, v: float) -> Optional[int]:
    """Hit-test normalized [0,1]^2 coordinate against canonical A4 keys (black keys first)."""
    pt = (float(u), float(v))
    for midi in _ORDERED_MIDIS:
        quad = _CANON_KEY_QUADS[midi]
        if cv2.pointPolygonTest(quad, pt, False) >= 0:
            return int(midi)
    return None


def _hit_key_px(keys_by_midi: Dict[int, np.ndarray], pt_xy: Tuple[float, float]) -> Optional[int]:
    """Hit-test image pixel coordinate against locked 25-key polygons (black keys first)."""
    pt = (float(pt_xy[0]), float(pt_xy[1]))
    for midi in _ORDERED_MIDIS:
        quad = keys_by_midi.get(midi)
        if quad is not None and cv2.pointPolygonTest(quad, pt, False) >= 0:
            return int(midi)
    return None


def _gray_world_wb_bgr(bgr: np.ndarray) -> np.ndarray:
    """Fast gray-world white balance for MediaPipe landmark detection under blue stage LEDs."""
    f = bgr.astype(np.float32)
    means = np.maximum(np.mean(f, axis=(0, 1)), 12.0)
    target = float(np.mean(means))
    gains = np.clip(target / means, 0.55, 1.85)
    return np.clip(f * gains[None, None, :], 0.0, 255.0).astype(np.uint8)


def detect_hand_fingertips_320(bgr_320: np.ndarray, bg_rgb_320: np.ndarray) -> List[Dict[str, Any]]:
    """Locate bottom-anchored skin+bg-diff fingertip peaks in 320x208 coordinates."""
    rgb = bgr_320[:, :, ::-1].astype(np.float32)
    bg_f = bg_rgb_320.astype(np.float32)
    diff = np.mean(np.abs(rgb - bg_f), axis=2)

    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    bl = rgb[:, :, 2]
    rgb_sum = np.maximum(r + g + bl, 30.0)

    skin = (
        (diff > 14.0)
        & ((r - bl) > 0.07 * rgb_sum)
        & ((r - bl) >= 8.0)
        & ((r - g) >= 1.5)
        & (r > 44.0)
    ).astype(np.uint8) * 255
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, _SKIN_OPEN_K)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, _SKIN_CLOSE_K)

    h, w = skin.shape
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats((skin > 0).astype(np.uint8), connectivity=8)
    keep = np.zeros_like(skin)
    for k in range(1, n_cc):
        area = int(stats[k, cv2.CC_STAT_AREA])
        y_bot = int(stats[k, cv2.CC_STAT_TOP]) + int(stats[k, cv2.CC_STAT_HEIGHT])
        if area >= 50 and y_bot >= int(h * 0.62):
            keep[labels == k] = 255

    y_top = np.full(w, float(h), dtype=np.float32)
    for x in range(w):
        ys = np.where(keep[:, x] > 0)[0]
        if len(ys) >= 4:
            y_top[x] = float(ys[0])

    candidates: List[Tuple[float, float, float, float, float, float]] = []
    for x in range(6, w - 6):
        y0 = float(y_top[x])
        if not (8.0 <= y0 < float(h - 8)):
            continue
        win = y_top[x - 6 : x + 7]
        if y0 > float(np.min(win)) + 0.5:
            continue

        y1 = min(h, int(y0) + 26)
        x0, x1 = max(0, x - 12), min(w, x + 13)
        sub = keep[int(y0) : y1, x0:x1]
        ys_s, xs_s = np.where(sub > 0)
        if len(ys_s) < 22 or int(ys_s.max()) < 8:
            continue

        top_m = ys_s <= 4
        tx = float(x0 + np.mean(xs_s[top_m])) if np.any(top_m) else float(x)
        ty = float(y0 + 4.0)

        bot_m = (ys_s >= 10) & (ys_s <= 20)
        if np.any(bot_m):
            dx_c = float(x0 + np.mean(xs_s[bot_m]))
            dy_c = float(y0 + np.mean(ys_s[bot_m]))
        else:
            dx_c, dy_c = tx, ty + 14.0

        s_px = float(np.clip(math.hypot(tx - dx_c, ty - dy_c), 11.0, 17.0))
        candidates.append((y0, tx, ty, dx_c, dy_c, s_px))

    candidates.sort(key=lambda c: c[0])
    tips: List[Dict[str, Any]] = []
    for _y0, tx, ty, dx_c, dy_c, s_px in candidates:
        if any(abs(tx - prev["tip_px"][0]) < 10.0 and abs(ty - prev["tip_px"][1]) < 16.0 for prev in tips):
            continue
        tips.append(
            {
                "tip_px": np.array([tx, ty], dtype=np.float32),
                "dip_px": np.array([dx_c, dy_c], dtype=np.float32),
                "s_px": s_px,
            }
        )
    return tips


# ---------------------------------------------------------------------------
# real_train_v80.npz Extraction
# ---------------------------------------------------------------------------
def _build_npz_sample_specs(
    npz_data: Any,
    session_names_filter: Sequence[str],
    *,
    split_tag: str,
) -> List[Dict[str, Any]]:
    """Build clean fingertip touch (y=1) vs hover/glide (y=0) specs from real_train_v80.npz."""
    target_set = set(session_names_filter)
    session_names = [str(s) for s in npz_data["session_names"]]
    session_idx = npz_data["session_idx"]
    labeled_mask = npz_data["labeled_mask"]
    pressed_vec = npz_data["pressed_keys_vec"]
    num_contacts = npz_data["num_contacts"]
    sample_weight = npz_data["sample_weight"]
    jb = npz_data["frames_jpeg_bytes"]
    offs = npz_data["frames_jpeg_offsets"]
    bg_rgb = npz_data["session_bg_rgb"]

    specs: List[Dict[str, Any]] = []
    pos_matched_by_s: Dict[str, int] = defaultdict(int)
    pos_tot_by_s: Dict[str, int] = defaultdict(int)
    neg_tips_frames_by_s: Dict[str, int] = defaultdict(int)
    neg_tot_by_s: Dict[str, int] = defaultdict(int)

    for i in range(len(labeled_mask)):
        if int(labeled_mask[i]) <= 0:
            continue
        si = int(session_idx[i])
        sname = session_names[si]
        if sname not in target_set:
            continue

        bgr_320 = _decode_bgr_320(jb, offs, i)
        h320, w320 = bgr_320.shape[:2]
        raw_tips = detect_hand_fingertips_320(bgr_320, bg_rgb[si])

        tips: List[Dict[str, Any]] = []
        for t in raw_tips:
            u = float(t["tip_px"][0]) / float(w320)
            v = float(t["tip_px"][1]) / float(h320)
            if not (-0.05 <= u <= 1.05 and -0.05 <= v <= 1.05):
                continue
            tips.append(
                {
                    "tip_px": t["tip_px"],
                    "dip_px": t["dip_px"],
                    "s_px": t["s_px"],
                    "u": u,
                    "v": v,
                    "hit_midi": _hit_key_norm(u, v),
                }
            )

        pressed_midis = [53 + k for k in range(25) if float(pressed_vec[i, k]) > 0.5]
        nc = int(num_contacts[i])
        frame_w = max(1.0, float(sample_weight[i]))

        if nc > 0 and pressed_midis:
            pos_tot_by_s[sname] += len(pressed_midis)
        elif nc == 0:
            neg_tot_by_s[sname] += 1
            if tips:
                neg_tips_frames_by_s[sname] += 1

        if not tips:
            continue

        pos_indices: Set[int] = set()
        if nc > 0 and pressed_midis:
            for m in pressed_midis:
                center = _CANON_KEY_CENTERS[m]
                best_ti: Optional[int] = None
                best_dist = float("inf")
                for ti, t in enumerate(tips):
                    if ti in pos_indices:
                        continue
                    dist = float(math.hypot(t["u"] - float(center[0]), t["v"] - float(center[1])))
                    if t["hit_midi"] == m or dist <= 0.08:
                        eff_dist = dist * (0.5 if t["hit_midi"] == m else 1.0)
                        if eff_dist < best_dist:
                            best_dist = eff_dist
                            best_ti = ti
                if best_ti is not None:
                    pos_indices.add(best_ti)
                    pos_matched_by_s[sname] += 1
                    t = tips[best_ti]
                    specs.append(
                        {
                            "frame": i,
                            "session": sname,
                            "tip_px": t["tip_px"],
                            "dip_px": t["dip_px"],
                            "s_px": t["s_px"],
                            "y": 1,
                            "midi": int(m),
                            "weight": frame_w,
                            "is_hover_trap": False,
                            "is_black_key": 1 if int(m) in _BLACK_MIDIS else 0,
                        }
                    )

        if nc == 0:
            for t in tips:
                on_key = t["hit_midi"] is not None
                specs.append(
                    {
                        "frame": i,
                        "session": sname,
                        "tip_px": t["tip_px"],
                        "dip_px": t["dip_px"],
                        "s_px": t["s_px"],
                        "y": 0,
                        "midi": t["hit_midi"],
                        "weight": 1.35 if on_key else 0.80,
                        "is_hover_trap": bool(on_key),
                        "is_black_key": 1 if (t["hit_midi"] in _BLACK_MIDIS) else 0,
                    }
                )
        elif pressed_midis:
            pressed_set = set(pressed_midis)
            for ti, t in enumerate(tips):
                if ti in pos_indices:
                    continue
                if t["hit_midi"] in pressed_set:
                    continue
                min_d = min(
                    math.hypot(t["u"] - float(_CANON_KEY_CENTERS[m][0]), t["v"] - float(_CANON_KEY_CENTERS[m][1]))
                    for m in pressed_midis
                )
                if min_d < 0.06:
                    continue
                on_key = t["hit_midi"] is not None
                specs.append(
                    {
                        "frame": i,
                        "session": sname,
                        "tip_px": t["tip_px"],
                        "dip_px": t["dip_px"],
                        "s_px": t["s_px"],
                        "y": 0,
                        "midi": t["hit_midi"],
                        "weight": 1.15,
                        "is_hover_trap": bool(on_key),
                        "is_black_key": 1 if (t["hit_midi"] in _BLACK_MIDIS) else 0,
                    }
                )

    print(f"[Coverage:{split_tag}] Per-session skin+bg fingertip match:")
    for sname in session_names_filter:
        pm, pt = pos_matched_by_s[sname], pos_tot_by_s[sname]
        nm, nt = neg_tips_frames_by_s[sname], neg_tot_by_s[sname]
        print(
            f"  {sname:28s}: pos_matched={pm:4d}/{pt:4d} ({pm/max(pt,1)*100:5.1f}%) | "
            f"neg_with_tips={nm:4d}/{nt:4d} ({nm/max(nt,1)*100:5.1f}%)"
        )
    return specs


def extract_npz_dataset_split(
    npz_data: Any,
    session_names: Sequence[str],
    cache_dir: Path,
    *,
    split_tag: str,
    bend_modes: Sequence[str] = ("none",),
    max_neg_ratio: float = 4.5,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Extract & cache `(crops, phys, masks, y, weights, is_bent, is_black_key, is_hover_trap)` from real_train_v80.npz."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key_str = f"npz:{split_tag}:{'_'.join(session_names)}:{'_'.join(bend_modes)}:r{max_neg_ratio}:v4_wb_stage"
    cache_file = cache_dir / f"dataset_{hashlib.sha1(key_str.encode()).hexdigest()[:12]}.npz"
    if cache_file.exists():
        d = np.load(cache_file)
        print(
            f"[Dataset:{split_tag}] Loaded cached {cache_file.name}: "
            f"N={len(d['y'])} (pos={int(d['y'].sum())}, neg={int((d['y'] == 0).sum())})"
        )
        return {k: d[k] for k in d.files}

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    specs = _build_npz_sample_specs(npz_data, session_names, split_tag=split_tag)
    if not specs:
        raise RuntimeError(f"No valid fingertip samples found for split={split_tag} ({session_names})")

    pos_specs = [s for s in specs if s["y"] == 1]
    neg_specs = [s for s in specs if s["y"] == 0]
    if max_neg_ratio > 0 and len(pos_specs) > 0:
        max_neg = int(round(len(pos_specs) * max_neg_ratio))
        if len(neg_specs) > max_neg:
            hard_neg = [s for s in neg_specs if s["is_hover_trap"]]
            easy_neg = [s for s in neg_specs if not s["is_hover_trap"]]
            if len(hard_neg) >= max_neg:
                idx = rng.choice(len(hard_neg), size=max_neg, replace=False)
                neg_specs = [hard_neg[i] for i in sorted(idx)]
            else:
                rem = max_neg - len(hard_neg)
                if len(easy_neg) > rem:
                    idx = rng.choice(len(easy_neg), size=rem, replace=False)
                    easy_neg = [easy_neg[i] for i in sorted(idx)]
                neg_specs = hard_neg + easy_neg

    chosen_specs = pos_specs + neg_specs
    by_frame: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for s in chosen_specs:
        by_frame[int(s["frame"])].append(s)

    jb = npz_data["frames_jpeg_bytes"]
    offs = npz_data["frames_jpeg_offsets"]

    crops_list: List[np.ndarray] = []
    phys_list: List[np.ndarray] = []
    masks_list: List[np.ndarray] = []
    y_list: List[int] = []
    w_list: List[float] = []
    bent_list: List[int] = []
    black_list: List[int] = []
    hover_list: List[int] = []

    for fi in sorted(by_frame.keys()):
        bgr_320 = _decode_bgr_320(jb, offs, fi)
        h0, w0 = bgr_320.shape[:2]
        frame = cv2.resize(
            bgr_320,
            (w0 * UPSCALE_FACTOR, h0 * UPSCALE_FACTOR),
            interpolation=cv2.INTER_CUBIC,
        )
        h, w = frame.shape[:2]
        scale_wh = np.array([float(w), float(h)], dtype=np.float32)

        for bm in bend_modes:
            if bm == "none":
                work_frame = frame
                is_bent = 0
            else:
                work_frame = apply_paper_bend_warp(frame, bm, strength=1.0)
                is_bent = 1

            for sp in by_frame[fi]:
                tip = sp["tip_px"].astype(np.float32) * float(UPSCALE_FACTOR)
                dip = sp["dip_px"].astype(np.float32) * float(UPSCALE_FACTOR)
                s_px = float(sp["s_px"]) * float(UPSCALE_FACTOR)

                midi_val = sp["midi"]
                kq = (
                    (_CANON_KEY_QUADS[int(midi_val)] * scale_wh).astype(np.float32)
                    if (midi_val is not None and int(midi_val) in _CANON_KEY_QUADS)
                    else None
                )

                if bm != "none":
                    pts = np.stack([tip, dip], axis=0)
                    pts_w = warp_points_forward(pts, w, h, bm, strength=1.0)
                    tip, dip = pts_w[0], pts_w[1]
                    if kq is not None:
                        kq = warp_points_forward(kq, w, h, bm, strength=1.0)

                if split_tag == "train":
                    jitter = rng.uniform(-0.14, 0.14, size=2).astype(np.float32) * s_px
                    tip = tip + jitter
                    dip = dip + jitter * 0.5
                    s_px = float(s_px * rng.uniform(0.88, 1.14))

                use_kq = kq if (split_tag != "train" or rng.random() > 0.25) else None
                crop, phys, pmask = extract_bent_contact_shadow_crop(
                    work_frame,
                    tip_px=tip,
                    dip_px=dip,
                    key_quad_px=use_kq,
                    finger_scale_px=s_px,
                )
                y_val = int(sp["y"])
                target_mask = pmask if y_val == 1 else np.zeros_like(pmask)

                crops_list.append(crop)
                phys_list.append(phys)
                masks_list.append(target_mask)
                y_list.append(y_val)
                w_list.append(float(sp["weight"]))
                bent_list.append(is_bent)
                black_list.append(int(sp.get("is_black_key", 0)))
                hover_list.append(1 if sp.get("is_hover_trap", False) else 0)

    if not y_list:
        print(f"[Dataset:{split_tag}] WARNING: 0 samples extracted")
        return empty_dataset_dict()

    out = {
        "crops": np.stack(crops_list, axis=0).astype(np.float32),
        "phys": np.stack(phys_list, axis=0).astype(np.float32),
        "masks": np.stack(masks_list, axis=0).astype(np.float32),
        "y": np.array(y_list, dtype=np.float32),
        "weights": np.array(w_list, dtype=np.float32),
        "is_bent": np.array(bent_list, dtype=np.int32),
        "is_black_key": np.array(black_list, dtype=np.int32),
        "is_hover_trap": np.array(hover_list, dtype=np.int32),
    }
    np.savez_compressed(cache_file, **out)
    print(
        f"[Dataset:{split_tag}] Extracted N={len(out['y'])} "
        f"(pos={int(out['y'].sum())}, neg={int((out['y'] == 0).sum())}, "
        f"black_pos={int(((out['y'] > 0.5) & (out['is_black_key'] == 1)).sum())}) "
        f"in {time.perf_counter() - t0:.1f}s"
    )
    return out


# ---------------------------------------------------------------------------
# Audited Stage Session Extraction (`recordings/session_20261212_145311/`)
# ---------------------------------------------------------------------------
def _invert_quads_180(keys_by_midi: Dict[int, Any], fw: int, fh: int) -> Dict[int, np.ndarray]:
    quads: Dict[int, np.ndarray] = {}
    for m, kp in keys_by_midi.items():
        q = np.asarray(kp.quad_px, dtype=np.float32).copy()
        q[:, 0] = float(fw - 1) - q[:, 0]
        q[:, 1] = float(fh - 1) - q[:, 1]
        quads[int(m)] = q
    return quads


def _track_stage_keys_per_frame(
    frames_bgr: Dict[int, np.ndarray],
) -> Dict[int, Dict[int, np.ndarray]]:
    """Track 25-key layout across all frames in rot180 space and invert back to camera space."""
    n_frames = len(frames_bgr)
    fh, fw = frames_bgr[0].shape[:2]

    init_tracker = IndividualKeyTracker()
    fi_init: Optional[int] = None
    init_res = None
    for fi in range(0, n_frames, 10):
        rot_fr = cv2.rotate(frames_bgr[fi], cv2.ROTATE_180)
        res = init_tracker.update(rot_fr, None)
        if res.keys_locked >= 20 and len(res.keys_by_midi) == 25:
            fi_init = fi
            init_res = res
            break

    if fi_init is None or init_res is None:
        raise RuntimeError("IndividualKeyTracker failed to lock stage sheet keys in rot180 scan")

    init_quads = _invert_quads_180(init_res.keys_by_midi, fw, fh)
    keys_by_midi_by_f: Dict[int, Dict[int, np.ndarray]] = {fi_init: init_quads}

    # Forward pass: fi_init .. n_frames - 1
    fwd_tracker = IndividualKeyTracker()
    last_quads = init_quads
    for fi in range(fi_init, n_frames):
        rot_fr = cv2.rotate(frames_bgr[fi], cv2.ROTATE_180)
        res = fwd_tracker.update(rot_fr, None)
        if res.keys_locked >= 20 and len(res.keys_by_midi) == 25:
            last_quads = _invert_quads_180(res.keys_by_midi, fw, fh)
        keys_by_midi_by_f[fi] = last_quads

    # Backward pass: fi_init .. 0 (seeded at fi_init so tracker locks immediately)
    bwd_tracker = IndividualKeyTracker()
    bwd_tracker.update(cv2.rotate(frames_bgr[fi_init], cv2.ROTATE_180), None)
    last_quads = init_quads
    for fi in range(fi_init - 1, -1, -1):
        rot_fr = cv2.rotate(frames_bgr[fi], cv2.ROTATE_180)
        res = bwd_tracker.update(rot_fr, None)
        if res.keys_locked >= 20 and len(res.keys_by_midi) == 25:
            last_quads = _invert_quads_180(res.keys_by_midi, fw, fh)
        keys_by_midi_by_f[fi] = last_quads

    for spot_f in (100, 550):
        if spot_f in keys_by_midi_by_f:
            q_s = keys_by_midi_by_f[spot_f]
            c_s = {m: np.mean(q_s[m], axis=0).round(1).tolist() for m in (60, 65, 73, 74)}
            print(f"[Stage] Tracked keys @ f={spot_f}: C4={c_s[60]} F4={c_s[65]} C#5={c_s[73]} D5={c_s[74]}")
    return keys_by_midi_by_f


def _build_stage_gt_maps() -> Tuple[Dict[int, Set[int]], Set[int]]:
    press_by_f: Dict[int, Set[int]] = defaultdict(set)
    for f0, f1, midis in _STAGE_PRESS_RANGES:
        for fi in range(f0, f1 + 1):
            press_by_f[fi].update(midis)
    hover_frames: Set[int] = set()
    for f0, f1 in _STAGE_HOVER_RANGES:
        for fi in range(f0, f1 + 1):
            hover_frames.add(fi)
    return press_by_f, hover_frames


def extract_live_events_session(
    live_dir: Path,
    cache_dir: Path,
    *,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Extract sustained-run touch & clean hover samples from live bent+flat session_20261212_163636."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key_str = f"live:{live_dir}:v6_live_163636"
    cache_file = cache_dir / f"live_{hashlib.sha1(key_str.encode()).hexdigest()[:12]}.npz"
    if cache_file.exists():
        d = np.load(cache_file)
        print(
            f"[LiveTrain] Loaded cached {cache_file.name}: "
            f"N={len(d['y'])} (pos={int(d['y'].sum())}, neg={int((d['y']==0).sum())})"
        )
        return {k: d[k] for k in d.files}

    video_path = live_dir / "raw_cam.mp4"
    events_path = live_dir / "events.jsonl"
    if not video_path.exists() or not events_path.exists():
        raise FileNotFoundError(f"Missing live recording assets in {live_dir}")

    events_by_f: Dict[int, Dict[str, Any]] = {}
    with events_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                ev = json.loads(line)
                events_by_f[int(ev.get("frame", len(events_by_f)))] = ev

    cap = cv2.VideoCapture(str(video_path))
    frames_bgr: Dict[int, np.ndarray] = {}
    fi = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames_bgr[fi] = fr
        fi += 1
    cap.release()
    if not frames_bgr:
        raise RuntimeError(f"Failed to read any frames from {video_path}")
    fh_px, fw_px = frames_bgr[0].shape[:2]

    keys_by_midi_by_f = _track_stage_keys_per_frame(frames_bgr)

    # Sustained-run filtering per finger ID (matches train_contact_shadow_metal.py)
    pressed_runs: Dict[int, List[List[int]]] = defaultdict(list)
    pressed_set_by_fid: Dict[int, Set[int]] = defaultdict(set)
    active_frame_set: Set[int] = set()
    finger_rec_by_ff: Dict[Tuple[int, int], Dict[str, Any]] = {}

    for idx_f in sorted(events_by_f.keys()):
        ev = events_by_f[idx_f]
        if ev.get("active_midis"):
            active_frame_set.add(idx_f)
        for fg in ev.get("fingers") or []:
            fid = int(fg.get("id", -1))
            if fid < 0 or not fg.get("tip_px"):
                continue
            finger_rec_by_ff[(idx_f, fid)] = fg
            if bool(fg.get("pressed", False)) and fg.get("midi") is not None:
                pressed_set_by_fid[fid].add(idx_f)
                runs = pressed_runs[fid]
                if runs and idx_f <= runs[-1][-1] + 2:
                    runs[-1].append(idx_f)
                else:
                    runs.append([idx_f])

    specs_by_f: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    seen_ff: Set[Tuple[int, int]] = set()

    for fid, runs in pressed_runs.items():
        for run in runs:
            if len(run) < 2:
                continue
            chosen = run[1:-1] if len(run) >= 4 else run
            for idx_f in chosen:
                if idx_f not in frames_bgr or (idx_f, fid) in seen_ff:
                    continue
                seen_ff.add((idx_f, fid))
                fg = finger_rec_by_ff[(idx_f, fid)]
                ev = events_by_f[idx_f]
                midi_v = int(fg["midi"])
                is_bent_f = bool(ev.get("is_bent", False))
                is_blk = 1 if midi_v in _BLACK_MIDIS else 0
                dip_raw = fg.get("dip_px")
                dip_arr = (
                    np.array(dip_raw, dtype=np.float32)
                    if (isinstance(dip_raw, (list, tuple)) and len(dip_raw) >= 2 and all(math.isfinite(float(v)) for v in dip_raw[:2]))
                    else None
                )
                specs_by_f[idx_f].append(
                    {
                        "tip_px": np.array(fg["tip_px"], dtype=np.float32),
                        "dip_px": dip_arr,
                        "y": 1,
                        "midi": midi_v,
                        "is_bent_src": is_bent_f,
                        "weight": 2.5 if (is_bent_f or is_blk) else 2.0,
                        "is_black_key": is_blk,
                        "is_hover_trap": 0,
                    }
                )

    for idx_f in sorted(events_by_f.keys()):
        if idx_f not in frames_bgr:
            continue
        ev = events_by_f[idx_f]
        is_empty_active = len(ev.get("active_midis") or []) == 0
        far_from_active = not any((idx_f + d) in active_frame_set for d in range(-4, 5))
        for fg in ev.get("fingers") or []:
            fid = int(fg.get("id", -1))
            if fid < 0 or (idx_f, fid) in seen_ff or not fg.get("tip_px"):
                continue
            sp_val = float(fg.get("shadow_prob", 0.0))
            if bool(fg.get("pressed", False)):
                continue
            pset = pressed_set_by_fid.get(fid, set())
            if any((idx_f + d) in pset for d in range(-3, 4)):
                continue
            if not (sp_val <= 0.35 or (is_empty_active and far_from_active)):
                continue
            seen_ff.add((idx_f, fid))
            midi_v = int(fg["midi"]) if fg.get("midi") is not None else None
            is_blk = 1 if (midi_v in _BLACK_MIDIS) else 0
            dip_raw = fg.get("dip_px")
            dip_arr = (
                np.array(dip_raw, dtype=np.float32)
                if (isinstance(dip_raw, (list, tuple)) and len(dip_raw) >= 2 and all(math.isfinite(float(v)) for v in dip_raw[:2]))
                else None
            )
            specs_by_f[idx_f].append(
                {
                    "tip_px": np.array(fg["tip_px"], dtype=np.float32),
                    "dip_px": dip_arr,
                    "y": 0,
                    "midi": midi_v,
                    "is_bent_src": bool(ev.get("is_bent", False)),
                    "weight": 1.5,
                    "is_black_key": is_blk,
                    "is_hover_trap": 1 if midi_v is not None else 0,
                }
            )

    rng = np.random.default_rng(seed)
    crops_l: List[np.ndarray] = []
    phys_l: List[np.ndarray] = []
    masks_l: List[np.ndarray] = []
    y_l: List[int] = []
    w_l: List[float] = []
    bent_l: List[int] = []
    black_l: List[int] = []
    hover_l: List[int] = []
    bent_pos_count = 0
    flat_pos_count = 0

    for idx_f in sorted(specs_by_f.keys()):
        fr = frames_bgr[idx_f]
        keys_by_midi = keys_by_midi_by_f[idx_f]
        ev = events_by_f[idx_f]
        is_bent_src = bool(ev.get("is_bent", False))
        # Do not double-warp already-bent frames; augment flat frames with arch/crease warps
        b_modes = ("none",) if is_bent_src else ("none", "arch", "crease")

        for bm in b_modes:
            if bm == "none":
                work_fr = fr
                is_bent_flag = 1 if is_bent_src else 0
            else:
                work_fr = apply_paper_bend_warp(fr, bm, strength=1.0)
                is_bent_flag = 1

            for sp in specs_by_f[idx_f]:
                tip = sp["tip_px"].astype(np.float32).copy()
                dip = sp["dip_px"].astype(np.float32).copy() if sp["dip_px"] is not None else None
                kq = keys_by_midi.get(int(sp["midi"])) if sp["midi"] is not None else None
                if kq is not None:
                    kq = kq.astype(np.float32).copy()

                if bm != "none":
                    tip = warp_points_forward(tip.reshape(1, 2), fw_px, fh_px, bm, strength=1.0)[0]
                    if dip is not None:
                        dip = warp_points_forward(dip.reshape(1, 2), fw_px, fh_px, bm, strength=1.0)[0]
                    if kq is not None:
                        kq = warp_points_forward(kq, fw_px, fh_px, bm, strength=1.0)

                s_est = 22.0
                if dip is not None:
                    s_est = max(float(np.linalg.norm(tip - dip)), 10.0)
                elif kq is not None:
                    kw = 0.5 * (
                        float(np.linalg.norm(kq[1] - kq[0]))
                        + float(np.linalg.norm(kq[2] - kq[3]))
                    )
                    s_est = max(0.42 * kw, 12.0)

                jit = rng.uniform(-0.12, 0.12, size=2).astype(np.float32) * s_est
                tip = tip + jit
                if dip is not None:
                    dip = dip + jit * 0.5

                use_kq = kq if rng.random() > 0.25 else None
                crop, phys, pmask = extract_bent_contact_shadow_crop(
                    work_fr,
                    tip_px=tip,
                    dip_px=dip,
                    key_quad_px=use_kq,
                    finger_scale_px=s_est if dip is not None else None,
                )
                y_val = int(sp["y"])
                if y_val == 1:
                    if is_bent_flag:
                        bent_pos_count += 1
                    else:
                        flat_pos_count += 1

                crops_l.append(crop)
                phys_l.append(phys)
                masks_l.append(pmask if y_val == 1 else np.zeros_like(pmask))
                y_l.append(y_val)
                w_l.append(float(sp["weight"]))
                bent_l.append(is_bent_flag)
                black_l.append(int(sp["is_black_key"]))
                hover_l.append(int(sp.get("is_hover_trap", 0)))

    if not y_l:
        print(f"[LiveTrain] WARNING: 0 samples extracted from {live_dir.name}")
        return empty_dataset_dict()

    out = {
        "crops": np.stack(crops_l, axis=0).astype(np.float32),
        "phys": np.stack(phys_l, axis=0).astype(np.float32),
        "masks": np.stack(masks_l, axis=0).astype(np.float32),
        "y": np.array(y_l, dtype=np.float32),
        "weights": np.array(w_l, dtype=np.float32),
        "is_bent": np.array(bent_l, dtype=np.int32),
        "is_black_key": np.array(black_l, dtype=np.int32),
        "is_hover_trap": np.array(hover_l, dtype=np.int32),
    }
    np.savez_compressed(cache_file, **out)
    print(
        f"[LiveTrain] Extracted {live_dir.name}: N={len(out['y'])} "
        f"(pos={int(out['y'].sum())} [bent={bent_pos_count}, flat={flat_pos_count}], "
        f"neg={int((out['y']==0).sum())})"
    )
    return out


def extract_stage_val_full(
    stage_dir: Path,
    hand_task_path: Path,
    cache_dir: Path,
    *,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Extract 100% of audited session_20261212_145311 (f=0..690) strictly as unseen val_stage_blue."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key_str = f"stage_full:{stage_dir}:v6_full_val_145311"
    cache_file = cache_dir / f"stage_{hashlib.sha1(key_str.encode()).hexdigest()[:12]}.npz"
    if cache_file.exists():
        d = np.load(cache_file)
        va = {k: d[k] for k in d.files}
        print(
            f"[StageValFull] Loaded cached {cache_file.name}: "
            f"N={len(va['y'])} (pos={int(va['y'].sum())}, neg={int((va['y']==0).sum())})"
        )
        return va

    video_path = stage_dir / "raw_cam.mp4"
    events_path = stage_dir / "events.jsonl"
    if not video_path.exists() or not events_path.exists():
        raise FileNotFoundError(f"Missing stage recording assets in {stage_dir}")
    if not hand_task_path.exists():
        raise FileNotFoundError(f"Missing MediaPipe hand_landmarker.task: {hand_task_path}")

    events_by_f: Dict[int, Dict[str, Any]] = {}
    with events_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                ev = json.loads(line)
                events_by_f[int(ev.get("frame", len(events_by_f)))] = ev

    cap = cv2.VideoCapture(str(video_path))
    frames_bgr: Dict[int, np.ndarray] = {}
    fi = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames_bgr[fi] = fr
        fi += 1
    cap.release()
    if not frames_bgr:
        raise RuntimeError(f"Failed to read any frames from {video_path}")
    fh_px, fw_px = frames_bgr[0].shape[:2]

    keys_by_midi_by_f = _track_stage_keys_per_frame(frames_bgr)
    press_by_f, hover_frames = _build_stage_gt_maps()

    # Run MediaPipe HandLandmarker on gray-world white-balanced 1280x720 frames
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(hand_task_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.20,
        min_hand_presence_confidence=0.20,
    )
    lm_det = vision.HandLandmarker.create_from_options(opts)

    pad_x = int(round(fw_px * 0.14))
    pad_y = int(round(fh_px * 0.14))
    mp_tips_by_f: Dict[int, List[Dict[str, Any]]] = {}
    target_frames = sorted(set(press_by_f.keys()) | hover_frames)
    mp_hits = 0

    for idx_f in target_frames:
        fr = frames_bgr.get(idx_f)
        if fr is None:
            continue
        keys_by_midi = keys_by_midi_by_f[idx_f]
        wb = _gray_world_wb_bgr(fr)
        padded = cv2.copyMakeBorder(wb, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
        ph, pw = padded.shape[:2]
        rgb_pad = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        res = lm_det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_pad))
        tips_f: List[Dict[str, Any]] = []
        if res.hand_landmarks:
            mp_hits += 1
            for lms in res.hand_landmarks:
                pts = np.array(
                    [[lm.x * pw - pad_x, lm.y * ph - pad_y] for lm in lms],
                    dtype=np.float32,
                )
                for fnum, (_m, _p, dip_i, tip_i) in FINGER_LANDMARK_INDICES.items():
                    tip_px = pts[tip_i]
                    dip_px = pts[dip_i]
                    if not (-20 <= tip_px[0] <= fw_px + 20 and -20 <= tip_px[1] <= fh_px + 20):
                        continue
                    s_px = _compute_finger_scale_px(pts, fnum)
                    hit_m = _hit_key_px(keys_by_midi, (float(tip_px[0]), float(tip_px[1])))
                    tips_f.append(
                        {
                            "tip_px": tip_px.copy(),
                            "dip_px": dip_px.copy(),
                            "s_px": float(s_px),
                            "hit_midi": hit_m,
                        }
                    )
        else:
            wb_rot = cv2.rotate(wb, cv2.ROTATE_180)
            padded_r = cv2.copyMakeBorder(wb_rot, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
            pr_h, pr_w = padded_r.shape[:2]
            res_r = lm_det.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(padded_r, cv2.COLOR_BGR2RGB))
            )
            if res_r.hand_landmarks:
                mp_hits += 1
                for lms in res_r.hand_landmarks:
                    pts = np.array(
                        [
                            [
                                float(fw_px - 1) - (lm.x * pr_w - pad_x),
                                float(fh_px - 1) - (lm.y * pr_h - pad_y),
                            ]
                            for lm in lms
                        ],
                        dtype=np.float32,
                    )
                    for fnum, (_m, _p, dip_i, tip_i) in FINGER_LANDMARK_INDICES.items():
                        tip_px = pts[tip_i]
                        dip_px = pts[dip_i]
                        if not (-20 <= tip_px[0] <= fw_px + 20 and -20 <= tip_px[1] <= fh_px + 20):
                            continue
                        s_px = _compute_finger_scale_px(pts, fnum)
                        hit_m = _hit_key_px(keys_by_midi, (float(tip_px[0]), float(tip_px[1])))
                        tips_f.append(
                            {
                                "tip_px": tip_px.copy(),
                                "dip_px": dip_px.copy(),
                                "s_px": float(s_px),
                                "hit_midi": hit_m,
                            }
                        )
        # Merge fallback tips from events.jsonl when MediaPipe misses them
        ev_fingers = (events_by_f.get(idx_f) or {}).get("fingers") or []
        for fg in ev_fingers:
            t_raw = fg.get("tip_px")
            if not t_raw or len(t_raw) < 2:
                continue
            tx, ty = float(t_raw[0]), float(t_raw[1])
            if any(math.hypot(tx - t["tip_px"][0], ty - t["tip_px"][1]) < 28.0 for t in tips_f):
                continue
            hit_m = _hit_key_px(keys_by_midi, (tx, ty))
            if hit_m is None and fg.get("midi") is not None:
                hit_m = int(fg["midi"])
            tips_f.append(
                {
                    "tip_px": np.array([tx, ty], dtype=np.float32),
                    "dip_px": None,
                    "s_px": None,
                    "hit_midi": hit_m,
                }
            )
        if tips_f:
            mp_tips_by_f[idx_f] = tips_f

    lm_det.close()
    print(f"[Stage] WB-MediaPipe + fallback detected hands on {len(mp_tips_by_f)}/{len(target_frames)} GT frames (MP raw hits={mp_hits})")

    rng = np.random.default_rng(seed)

    def _collect_split(f_min: int, f_max: int, bend_modes: Sequence[str], is_train: bool) -> Dict[str, np.ndarray]:
        crops_l: List[np.ndarray] = []
        phys_l: List[np.ndarray] = []
        masks_l: List[np.ndarray] = []
        y_l: List[int] = []
        w_l: List[float] = []
        bent_l: List[int] = []
        black_l: List[int] = []
        hover_l: List[int] = []

        for idx_f in target_frames:
            if not (f_min <= idx_f <= f_max):
                continue
            tips_f = mp_tips_by_f.get(idx_f)
            if not tips_f:
                continue
            fr = frames_bgr[idx_f]
            keys_by_midi = keys_by_midi_by_f[idx_f]
            centers_by_midi = {m: np.mean(q, axis=0).astype(np.float32) for m, q in keys_by_midi.items()}
            pressed_midis = sorted(press_by_f.get(idx_f, set()))
            is_hover_f = idx_f in hover_frames

            frame_specs: List[Dict[str, Any]] = []
            pos_idx_set: Set[int] = set()
            if pressed_midis:
                # Match every audited pressed MIDI on this frame greedily (supports multi-key chords)
                for m in pressed_midis:
                    c_xy = centers_by_midi[m]
                    best_ti: Optional[int] = None
                    best_eff = float("inf")
                    for ti, t in enumerate(tips_f):
                        if ti in pos_idx_set:
                            continue
                        d_px = float(math.hypot(t["tip_px"][0] - c_xy[0], t["tip_px"][1] - c_xy[1]))
                        if t["hit_midi"] == m or d_px <= 45.0:
                            eff = d_px * (0.5 if t["hit_midi"] == m else 1.0)
                            if eff < best_eff:
                                best_eff = eff
                                best_ti = ti
                    if best_ti is not None:
                        pos_idx_set.add(best_ti)
                        t = tips_f[best_ti]
                        is_blk = 1 if int(m) in _BLACK_MIDIS else 0
                        frame_specs.append(
                            {
                                "tip_px": t["tip_px"],
                                "dip_px": t["dip_px"],
                                "s_px": t["s_px"],
                                "y": 1,
                                "midi": int(m),
                                "weight": 3.5 if is_blk else 2.0,
                                "is_black_key": is_blk,
                                "is_hover_trap": 0,
                            }
                        )
                for ti, t in enumerate(tips_f):
                    if ti in pos_idx_set:
                        continue
                    min_d = min(
                        math.hypot(t["tip_px"][0] - centers_by_midi[m][0], t["tip_px"][1] - centers_by_midi[m][1])
                        for m in pressed_midis
                    )
                    if min_d >= 65.0 and t["hit_midi"] not in pressed_midis:
                        is_blk = 1 if (t["hit_midi"] in _BLACK_MIDIS) else 0
                        frame_specs.append(
                            {
                                "tip_px": t["tip_px"],
                                "dip_px": t["dip_px"],
                                "s_px": t["s_px"],
                                "y": 0,
                                "midi": t["hit_midi"],
                                "weight": 1.5,
                                "is_black_key": is_blk,
                                "is_hover_trap": 1 if t["hit_midi"] is not None else 0,
                            }
                        )
            elif is_hover_f:
                for t in tips_f:
                    if t["hit_midi"] is None:
                        continue
                    is_blk = 1 if (t["hit_midi"] in _BLACK_MIDIS) else 0
                    frame_specs.append(
                        {
                            "tip_px": t["tip_px"],
                            "dip_px": t["dip_px"],
                            "s_px": t["s_px"],
                            "y": 0,
                            "midi": t["hit_midi"],
                            "weight": 1.5,
                            "is_black_key": is_blk,
                            "is_hover_trap": 1,
                        }
                    )

            if not frame_specs:
                continue

            for bm in bend_modes:
                if bm == "none":
                    work_fr = fr
                    is_bent = 0
                else:
                    work_fr = apply_paper_bend_warp(fr, bm, strength=1.0)
                    is_bent = 1

                for sp in frame_specs:
                    tip = sp["tip_px"].astype(np.float32).copy()
                    dip = sp["dip_px"].astype(np.float32).copy() if sp["dip_px"] is not None else None
                    s_px = sp["s_px"]
                    kq = keys_by_midi.get(int(sp["midi"])) if sp["midi"] is not None else None
                    if kq is not None:
                        kq = kq.astype(np.float32).copy()

                    if bm != "none":
                        tip = warp_points_forward(tip.reshape(1, 2), fw_px, fh_px, bm, strength=1.0)[0]
                        if dip is not None:
                            dip = warp_points_forward(dip.reshape(1, 2), fw_px, fh_px, bm, strength=1.0)[0]
                        if kq is not None:
                            kq = warp_points_forward(kq, fw_px, fh_px, bm, strength=1.0)

                    if is_train:
                        scale_j = float(s_px) if s_px is not None else 22.0
                        jit = rng.uniform(-0.12, 0.12, size=2).astype(np.float32) * scale_j
                        tip = tip + jit
                        if dip is not None:
                            dip = dip + jit * 0.5
                        if s_px is not None:
                            s_px = float(s_px * rng.uniform(0.90, 1.12))

                    use_kq = kq if (not is_train or rng.random() > 0.25) else None
                    crop, phys, pmask = extract_bent_contact_shadow_crop(
                        work_fr,
                        tip_px=tip,
                        dip_px=dip,
                        key_quad_px=use_kq,
                        finger_scale_px=s_px,
                    )
                    y_val = int(sp["y"])
                    crops_l.append(crop)
                    phys_l.append(phys)
                    masks_l.append(pmask if y_val == 1 else np.zeros_like(pmask))
                    y_l.append(y_val)
                    w_l.append(float(sp["weight"]))
                    bent_l.append(is_bent)
                    black_l.append(int(sp["is_black_key"]))
                    hover_l.append(int(sp.get("is_hover_trap", 0)))

        if not y_l:
            return empty_dataset_dict()
        return {
            "crops": np.stack(crops_l, axis=0).astype(np.float32),
            "phys": np.stack(phys_l, axis=0).astype(np.float32),
            "masks": np.stack(masks_l, axis=0).astype(np.float32),
            "y": np.array(y_l, dtype=np.float32),
            "weights": np.array(w_l, dtype=np.float32),
            "is_bent": np.array(bent_l, dtype=np.int32),
            "is_black_key": np.array(black_l, dtype=np.int32),
            "is_hover_trap": np.array(hover_l, dtype=np.int32),
        }

    va = _collect_split(0, 690, ("none",), is_train=False)

    print(
        f"[StageValFull] Extracted unseen {stage_dir.name} (f=0..690): N={len(va['y'])} "
        f"(pos={int(va['y'].sum())}, neg={int((va['y']==0).sum())}, "
        f"black_pos={int(((va['y']>0.5)&(va['is_black_key']==1)).sum())})"
    )

    np.savez_compressed(cache_file, **va)
    return va


# ---------------------------------------------------------------------------
# Diffuse Room Lighting Extraction (desk lamp OFF, e.g. browser_session_083634)
# ---------------------------------------------------------------------------
def _recover_homography_from_keys(keys_res: Any) -> Optional[np.ndarray]:
    src_pts: List[List[float]] = []
    dst_pts: List[List[float]] = []
    keys_by_midi = getattr(keys_res, "keys_by_midi", {}) or {}
    for midi, _name, w_idx in WHITE_SPECS:
        k = keys_by_midi.get(midi)
        if k is None or getattr(k, "occluded", False) or getattr(k, "confidence", 0.0) < 0.45:
            continue
        q = getattr(k, "quad_px", None)
        if q is None or np.asarray(q).shape != (4, 2):
            continue
        u0 = PIANO_U0 + w_idx * IKT_WHITE_W_U
        u1 = u0 + IKT_WHITE_W_U
        src_pts.extend([[u0, PIANO_V0], [u1, PIANO_V0], [u1, PIANO_V1], [u0, PIANO_V1]])
        dst_pts.extend(np.asarray(q, dtype=np.float64).tolist())
    if len(src_pts) < 12:
        src_pts.clear()
        dst_pts.clear()
        for midi, _name, w_idx in WHITE_SPECS:
            k = keys_by_midi.get(midi)
            if k is None:
                continue
            q = getattr(k, "quad_px", None)
            if q is None or np.asarray(q).shape != (4, 2):
                continue
            u0 = PIANO_U0 + w_idx * IKT_WHITE_W_U
            u1 = u0 + IKT_WHITE_W_U
            src_pts.extend([[u0, PIANO_V0], [u1, PIANO_V0], [u1, PIANO_V1], [u0, PIANO_V1]])
            dst_pts.extend(np.asarray(q, dtype=np.float64).tolist())
    if len(src_pts) < 8:
        return None
    H, _ = cv2.findHomography(np.asarray(src_pts, dtype=np.float64), np.asarray(dst_pts, dtype=np.float64), method=0)
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)) or abs(float(np.linalg.det(H))) < 1e-9:
        return None
    return H.astype(np.float64)


class _SheetFingerNetRunner:
    """Minimal LiteRT runner for `sheet_finger_net.tflite` matching browser decode."""

    def __init__(self, model_path: Path, meta_path: Path) -> None:
        from ai_edge_litert.interpreter import Interpreter as LiteRTInterpreter  # type: ignore

        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.rect_w = int(meta.get("rect_w", SFN_RECT_W))
        self.rect_h = int(meta.get("rect_h", SFN_RECT_H))
        self.u_min = float(meta.get("u_min", SFN_U_MIN))
        self.u_span = float(meta.get("u_max", SFN_U_MAX)) - self.u_min
        self.v_min = float(meta.get("v_min", SFN_V_MIN))
        self.v_span = float(meta.get("v_max", SFN_V_MAX)) - self.v_min
        self.soft_3x3 = bool(meta.get("soft_3x3_decode", True))
        self.thresh = float(meta.get("calibrated_threshold", 0.5))

        self.interp = LiteRTInterpreter(model_path=str(model_path), num_threads=2)
        self.interp.allocate_tensors()
        self.in_idx = int(self.interp.get_input_details()[0]["index"])
        self.out_idx = int(self.interp.get_output_details()[0]["index"])

    def detect(self, frame_bgr: np.ndarray, H_norm_to_px: np.ndarray) -> List[Dict[str, Any]]:
        H_dst_to_src = H_norm_to_px @ SFN_CANON_NORM_FROM_RECT
        rect_bgr = cv2.warpPerspective(
            frame_bgr,
            H_dst_to_src,
            (self.rect_w, self.rect_h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(235, 235, 235),
        )
        rect_rgb = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        self.interp.set_tensor(self.in_idx, rect_rgb[None, :, :, :])
        self.interp.invoke()
        grid = np.asarray(self.interp.get_tensor(self.out_idx)[0], dtype=np.float32)
        logits = grid[:, :, 0]
        probs = _sigmoid(logits)

        H, W, _ = grid.shape
        padded = np.pad(probs, 1, mode="edge")
        is_max = np.ones_like(probs, dtype=bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                is_max &= probs >= padded[1 + dy : 1 + dy + H, 1 + dx : 1 + dx + W]
        ys, xs = np.where(is_max & (probs > self.thresh))
        if len(xs) == 0:
            return []

        order = np.argsort(-probs[ys, xs])
        stride_x = self.rect_w / float(W)
        stride_y = self.rect_h / float(H)
        inv_rw = self.u_span / float(self.rect_w)
        inv_rh = self.v_span / float(self.rect_h)
        accepted: List[Dict[str, Any]] = []
        for idx in order:
            gy, gx = int(ys[idx]), int(xs[idx])
            score = float(probs[gy, gx])
            if self.soft_3x3:
                y0, y1 = max(0, gy - 1), min(H - 1, gy + 1)
                x0, x1 = max(0, gx - 1), min(W - 1, gx + 1)
                sub = grid[y0 : y1 + 1, x0 : x1 + 1, :]
                lv = 2.0 * sub[:, :, 0]
                w = np.exp(lv - float(np.max(lv)))
                w /= max(float(np.sum(w)), 1e-12)
                ny_g, nx_g = np.meshgrid(np.arange(y0, y1 + 1), np.arange(x0, x1 + 1), indexing="ij")
                tip_rx = float(np.sum(w * (nx_g + np.clip(sub[:, :, 1], -1.1, 2.1)) * stride_x))
                tip_ry = float(np.sum(w * (ny_g + np.clip(sub[:, :, 2], -1.1, 2.1)) * stride_y))
                dip_du = float(np.sum(w * sub[:, :, 3]))
                dip_dv = float(np.sum(w * sub[:, :, 4]))
            else:
                tip_rx = (gx + float(np.clip(grid[gy, gx, 1], -0.5, 1.5))) * stride_x
                tip_ry = (gy + float(np.clip(grid[gy, gx, 2], -0.5, 1.5))) * stride_y
                dip_du = float(grid[gy, gx, 3])
                dip_dv = float(grid[gy, gx, 4])

            tip_u = self.u_min + (tip_rx + 0.5) * inv_rw
            tip_v = self.v_min + (tip_ry + 0.5) * inv_rh
            dip_u = tip_u + dip_du
            dip_v = tip_v + dip_dv
            if any(math.hypot(tip_rx - p["rx"], tip_ry - p["ry"]) < 6.0 for p in accepted):
                continue
            pts_uv = np.array([[[tip_u, tip_v]], [[dip_u, dip_v]]], dtype=np.float64)
            pts_px = cv2.perspectiveTransform(pts_uv, H_norm_to_px).reshape(2, 2)
            if not np.all(np.isfinite(pts_px)):
                continue
            tip_px = pts_px[0].astype(np.float32)
            dip_px = pts_px[1].astype(np.float32)
            fscale = float(np.clip(np.linalg.norm(tip_px - dip_px), 12.0, 48.0))
            accepted.append(
                {
                    "score": score,
                    "rx": tip_rx,
                    "ry": tip_ry,
                    "u": tip_u,
                    "v": tip_v,
                    "tip_px": tip_px,
                    "dip_px": dip_px,
                    "finger_scale_px": fscale,
                }
            )
            if len(accepted) >= 6:
                break
        return accepted


def extract_diffuse_session_splits(
    video_path: Path,
    sfn_model_path: Path,
    sfn_meta_path: Path,
    cache_dir: Path,
    *,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Extract time-disjoint train & held-out val diffuse-lighting crops from `raw_cam.webm`.

    Verified time windows on `browser_session_20261213_083634`:
      - Hover (finger airborne above keys, y=0):
          train: t in [16.45, 17.40]s | held-out val: t in [17.50, 18.60]s
      - Touch (finger pressing C4 midi=60, y=1):
          train: t in [19.80, 21.60]s | held-out val: t in [21.75, 23.80]s
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    key_str = f"diffuse:{video_path}:v32_time_split_480_720"
    cache_file = cache_dir / f"diffuse_{hashlib.sha1(key_str.encode()).hexdigest()[:12]}.npz"
    if cache_file.exists():
        d = np.load(cache_file)
        tr = {k[3:]: d[k] for k in d.files if k.startswith("tr_")}
        va = {k[3:]: d[k] for k in d.files if k.startswith("va_")}
        print(
            f"[Diffuse] Loaded cached {cache_file.name}: "
            f"train N={len(tr['y'])} (pos={int(tr['y'].sum())}, neg={int((tr['y']==0).sum())}) | "
            f"val N={len(va['y'])} (pos={int(va['y'].sum())}, neg={int((va['y']==0).sum())})"
        )
        return tr, va

    src_path = video_path
    if not src_path.exists():
        alt = Path("/tmp/rec_083634.webm")
        if alt.exists():
            src_path = alt
        else:
            raise FileNotFoundError(f"Diffuse video not found at {video_path} or {alt}")

    cap = cv2.VideoCapture(str(src_path))
    raw_frames: List[Tuple[int, float, np.ndarray]] = []
    fi = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t_s = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
        if t_s > 24.2:
            break
        if t_s >= 10.0:
            raw_frames.append((fi, t_s, fr))
        fi += 1
    cap.release()
    if not raw_frames:
        raise RuntimeError(f"No frames decoded from {src_path}")

    sfn = _SheetFingerNetRunner(sfn_model_path, sfn_meta_path)
    rng = np.random.default_rng(seed)

    def _collect_for_widths(widths: Sequence[int], is_train: bool) -> Dict[str, np.ndarray]:
        crops_l: List[np.ndarray] = []
        phys_l: List[np.ndarray] = []
        masks_l: List[np.ndarray] = []
        y_l: List[int] = []
        w_l: List[float] = []
        bent_l: List[int] = []
        black_l: List[int] = []
        hover_l: List[int] = []

        for width in widths:
            ikt = IndividualKeyTracker()
            last_H = None
            last_res = None
            for _fi, t_s, fr in raw_frames:
                h0, w0 = fr.shape[:2]
                nh = int(round(h0 * (float(width) / float(w0)) / 2.0) * 2)
                fr_s = cv2.resize(fr, (int(width), nh), interpolation=cv2.INTER_AREA)
                res = ikt.update(fr_s, None)
                H = _recover_homography_from_keys(res)
                if H is not None:
                    last_H = H
                    last_res = res

                if is_train:
                    is_hov = 16.45 <= t_s <= 17.40
                    is_tch = 19.80 <= t_s <= 21.60
                else:
                    is_hov = 17.50 <= t_s <= 18.60
                    is_tch = 21.75 <= t_s <= 23.80
                if not (is_hov or is_tch) or last_H is None or last_res is None:
                    continue

                dets = sfn.detect(fr_s, last_H)
                for d in dets:
                    if not (0.05 <= d["u"] <= 0.95 and 0.15 <= d["v"] <= 0.95):
                        continue
                    hit = ikt.map_point_px(float(d["tip_px"][0]), float(d["tip_px"][1]), last_res)
                    midi = int(hit.midi) if hit is not None else None
                    if is_tch and midi != 60:
                        continue
                    if is_hov and midi not in (60, 62, 64):
                        continue
                    kq = (
                        last_res.keys_by_midi[midi].quad_px.astype(np.float32)
                        if (midi is not None and midi in last_res.keys_by_midi and last_res.keys_by_midi[midi].quad_px is not None)
                        else None
                    )
                    y_val = 1 if is_tch else 0
                    b_modes = ("none", "arch") if is_train else ("none",)
                    n_jit = 2 if is_train else 1

                    for bm in b_modes:
                        if bm == "none":
                            work_fr = fr_s
                            is_bent = 0
                        else:
                            work_fr = apply_paper_bend_warp(fr_s, bm, strength=0.85)
                            is_bent = 1
                        fh_w, fw_w = work_fr.shape[:2]

                        for ji in range(n_jit):
                            tip = d["tip_px"].copy()
                            dip = d["dip_px"].copy()
                            s_px = float(d["finger_scale_px"])
                            kq_w = kq.copy() if kq is not None else None
                            if bm != "none":
                                tip = warp_points_forward(tip.reshape(1, 2), fw_w, fh_w, bm, strength=0.85)[0]
                                dip = warp_points_forward(dip.reshape(1, 2), fw_w, fh_w, bm, strength=0.85)[0]
                                if kq_w is not None:
                                    kq_w = warp_points_forward(kq_w, fw_w, fh_w, bm, strength=0.85)
                            if is_train and ji > 0:
                                jit = rng.uniform(-0.08, 0.08, size=2).astype(np.float32) * s_px
                                tip = tip + jit
                                dip = dip + jit * 0.5
                                s_px = float(s_px * rng.uniform(0.92, 1.09))
                            use_kq = kq_w if (not is_train or rng.random() > 0.20) else None
                            crop, phys, pmask = extract_bent_contact_shadow_crop(
                                work_fr,
                                tip_px=tip,
                                dip_px=dip,
                                key_quad_px=use_kq,
                                finger_scale_px=s_px,
                            )
                            crops_l.append(crop)
                            phys_l.append(phys)
                            masks_l.append(pmask if y_val == 1 else np.zeros_like(pmask))
                            y_l.append(y_val)
                            w_l.append(2.5 if y_val == 1 else 2.8)
                            bent_l.append(is_bent)
                            black_l.append(0)
                            hover_l.append(1 if y_val == 0 else 0)

        if not y_l:
            return empty_dataset_dict()
        return {
            "crops": np.stack(crops_l, axis=0).astype(np.float32),
            "phys": np.stack(phys_l, axis=0).astype(np.float32),
            "masks": np.stack(masks_l, axis=0).astype(np.float32),
            "y": np.array(y_l, dtype=np.float32),
            "weights": np.array(w_l, dtype=np.float32),
            "is_bent": np.array(bent_l, dtype=np.int32),
            "is_black_key": np.array(black_l, dtype=np.int32),
            "is_hover_trap": np.array(hover_l, dtype=np.int32),
        }

    tr = _collect_for_widths((480, 640, 720, 960), is_train=True)
    va = _collect_for_widths((480, 720), is_train=False)
    if len(tr["y"]) == 0 or len(va["y"]) == 0:
        raise RuntimeError(f"Empty diffuse split: train={len(tr['y'])}, val={len(va['y'])}")

    packed: Dict[str, np.ndarray] = {}
    for k, v in tr.items():
        packed[f"tr_{k}"] = v
    for k, v in va.items():
        packed[f"va_{k}"] = v
    np.savez_compressed(cache_file, **packed)
    print(
        f"[Diffuse] Extracted {src_path.name}: "
        f"train N={len(tr['y'])} (pos={int(tr['y'].sum())}, neg={int((tr['y']==0).sum())}) | "
        f"val N={len(va['y'])} (pos={int(va['y'].sum())}, neg={int((va['y']==0).sum())})"
    )
    return tr, va


# ---------------------------------------------------------------------------
# Helpers & v3.2 Main Training Loop (diffuse aug + static batch=1 export)
# ---------------------------------------------------------------------------
def _concat_splits(splits: Sequence[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    non_empty = [s for s in splits if len(s.get("y", [])) > 0]
    if not non_empty:
        return empty_dataset_dict()
    keys = non_empty[0].keys()
    return {k: np.concatenate([s[k] for s in non_empty], axis=0) for k in keys}


def build_diffuse_augmented_dataset_v32(
    tf: Any,
    data: Dict[str, np.ndarray],
    *,
    batch_size: int = 128,
    override_weights: Optional[np.ndarray] = None,
    source_domain: Optional[np.ndarray] = None,
    diffuse_aug_prob: float = 0.36,
    mixup_prob: float = 0.25,
) -> Any:
    """Wrap v3.1 augmentation with diffuse-ambient/no-lamp photometric aug + same-key MixUp."""
    ds = build_augmented_dataset_v3(
        tf,
        data,
        batch_size=batch_size,
        training=True,
        override_weights=override_weights,
        source_domain=source_domain,
        mixup_prob=0.0,
    )

    @tf.function
    def _diffuse_and_mixup(inputs: Dict[str, Any], targets: Dict[str, Any], sample_w: Dict[str, Any]):
        crop = inputs["crop"]
        p = inputs["phys"]
        y_lbl = targets["contact_logit"]
        m_tgt = targets["shadow_mask"]
        w_c = sample_w["contact_logit"]
        w_m = sample_w["shadow_mask"]
        B = tf.shape(crop)[0]

        # Diffuse-ambient / no-lamp photometric aug applied uniformly to BOTH touch & hover
        diff_on = tf.cast(tf.random.uniform([B]) < diffuse_aug_prob, tf.float32)
        d_4d = diff_on[:, None, None, None]
        d_3d = diff_on[:, None, None]
        d_1d = diff_on

        d_scale = tf.random.uniform([B, 1, 1], 0.34, 0.68)
        dp_scale = 0.38 + 0.34 * d_scale
        amb_lift = tf.random.uniform([B, 1, 1], 0.05, 0.16)

        rgb = crop[:, :, :, 0:3]
        sh_op = crop[:, :, :, 3]
        pen_sh = crop[:, :, :, 4]
        core_z = crop[:, :, :, 5]
        seam_g = crop[:, :, :, 6]
        geom = crop[:, :, :, 7]

        rgb_d = tf.clip_by_value(rgb + (1.0 - rgb) * amb_lift[:, :, :, None], 0.0, 1.0)
        sh_op_d = tf.clip_by_value(sh_op * d_scale + 0.02, 0.0, 1.0)
        core_z_d = tf.clip_by_value(core_z * d_scale + 0.02, 0.0, 1.0)
        pen_sh_d = tf.clip_by_value(pen_sh * dp_scale, 0.0, 1.0)
        seam_g_d = tf.clip_by_value(seam_g * dp_scale, 0.0, 1.0)

        rgb = rgb * (1.0 - d_4d) + rgb_d * d_4d
        sh_op = sh_op * (1.0 - d_3d) + sh_op_d * d_3d
        core_z = core_z * (1.0 - d_3d) + core_z_d * d_3d
        pen_sh = pen_sh * (1.0 - d_3d) + pen_sh_d * d_3d
        seam_g = seam_g * (1.0 - d_3d) + seam_g_d * d_3d
        crop = tf.stack(
            [rgb[:, :, :, 0], rgb[:, :, :, 1], rgb[:, :, :, 2], sh_op, pen_sh, core_z, seam_g, geom],
            axis=-1,
        )

        ds_1d = d_scale[:, 0, 0]
        dps_1d = dp_scale[:, 0, 0]
        p_d = tf.stack(
            [
                tf.clip_by_value(p[:, 0] * ds_1d + 0.015, 0.0, 1.0),
                tf.clip_by_value(p[:, 1] * dps_1d, 0.0, 1.0),
                tf.clip_by_value(p[:, 2] + (1.0 - p[:, 2]) * 0.14, 0.0, 1.0),
                tf.clip_by_value(p[:, 3] * ds_1d - 0.035, -1.0, 1.0),
                tf.clip_by_value(p[:, 4] * dps_1d, 0.0, 1.0),
                p[:, 5],
            ],
            axis=-1,
        )
        p = p * (1.0 - d_1d[:, None]) + p_d * d_1d[:, None]

        # Same-key-type MixUp (Beta(0.35, 0.35))
        if mixup_prob > 0.0:
            perm_idx = tf.random.shuffle(tf.range(B))
            g1 = tf.random.gamma([B, 1], alpha=0.35)
            g2 = tf.random.gamma([B, 1], alpha=0.35)
            lam_beta = g1 / tf.maximum(g1 + g2, 1e-6)
            use_mix = tf.random.uniform([B, 1]) < mixup_prob
            same_key = tf.abs(p[:, 5:6] - tf.gather(p[:, 5:6], perm_idx)) < 0.5
            lam = tf.where(tf.logical_and(use_mix, same_key), lam_beta, tf.ones_like(lam_beta))
            lam_4d = lam[:, :, None, None]
            lam_1d = lam[:, 0]
            crop = lam_4d * crop + (1.0 - lam_4d) * tf.gather(crop, perm_idx)
            p = lam * p + (1.0 - lam) * tf.gather(p, perm_idx)
            y_lbl = lam * y_lbl + (1.0 - lam) * tf.gather(y_lbl, perm_idx)
            m_tgt = lam_4d * m_tgt + (1.0 - lam_4d) * tf.gather(m_tgt, perm_idx)
            w_c = lam_1d * w_c + (1.0 - lam_1d) * tf.gather(w_c, perm_idx)
            w_m = lam_1d * w_m + (1.0 - lam_1d) * tf.gather(w_m, perm_idx)

        return (
            {"crop": crop, "phys": p},
            {"contact_logit": y_lbl, "shadow_mask": m_tgt},
            {"contact_logit": w_c, "shadow_mask": w_m},
        )

    return ds.map(_diffuse_and_mixup, num_parallel_calls=tf.data.AUTOTUNE)


def export_tflite_models(
    tf: Any,
    model: Any,
    rep_crops: np.ndarray,
    rep_phys: np.ndarray,
    fp32_path: Path,
    int8_path: Path,
) -> Dict[str, Any]:
    """Export static batch=1 FP32 and full-INT8 TFLite FlatBuffers via frozen concrete function."""
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2  # type: ignore

    fp32_path.parent.mkdir(parents=True, exist_ok=True)

    @tf.function(
        input_signature=[
            tf.TensorSpec(shape=[1, CROP_SIZE, CROP_SIZE, CROP_CHANNELS], dtype=tf.float32, name="crop"),
            tf.TensorSpec(shape=[1, PHYS_DIM], dtype=tf.float32, name="phys"),
        ]
    )
    def _serving_fn(crop: Any, phys: Any) -> Any:
        out = model({"crop": crop, "phys": phys}, training=False)
        return [out["contact_logit"], out["shadow_mask"]]

    concrete_fn = _serving_fn.get_concrete_function()
    frozen_fn = convert_variables_to_constants_v2(concrete_fn)

    # 1. FP32 TFLite
    conv_fp32 = tf.lite.TFLiteConverter.from_concrete_functions([frozen_fn])
    conv_fp32.optimizations = []
    conv_fp32.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    tflite_fp32 = conv_fp32.convert()
    fp32_path.write_bytes(tflite_fp32)

    # 2. Full INT8 Quantized TFLite (float32 I/O + int8 internal weights & activations)
    if len(rep_crops) == 0:
        raise ValueError("Representative dataset (rep_crops) must be non-empty for INT8 export")
    n_rep = min(240, len(rep_crops))
    rng = np.random.default_rng(123)
    rep_idx = rng.choice(len(rep_crops), size=n_rep, replace=False)

    def _rep_gen():
        for i in rep_idx:
            yield [
                rep_crops[i : i + 1].astype(np.float32),
                rep_phys[i : i + 1].astype(np.float32),
            ]

    conv_int8 = tf.lite.TFLiteConverter.from_concrete_functions([frozen_fn])
    conv_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_int8.representative_dataset = _rep_gen
    conv_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv_int8.inference_input_type = tf.float32
    conv_int8.inference_output_type = tf.float32
    try:
        tflite_int8 = conv_int8.convert()
        int8_mode = "full_int8_float_io"
    except Exception as exc:
        print(f"[Export] Full INT8 fallback ({exc}); using dynamic-range int8")
        conv_fb = tf.lite.TFLiteConverter.from_concrete_functions([frozen_fn])
        conv_fb.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_int8 = conv_fb.convert()
        int8_mode = "dynamic_range_int8"
    int8_path.write_bytes(tflite_int8)

    try:
        from ai_edge_litert.interpreter import Interpreter as _Interp  # type: ignore
    except Exception:
        _Interp = tf.lite.Interpreter

    def _verify_flatbuffer(path: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
        interp = _Interp(model_path=str(path), num_threads=1)
        interp.allocate_tensors()
        in_det = [
            {
                "name": d["name"],
                "shape": [int(x) for x in d["shape"]],
                "shape_signature": [int(x) for x in d["shape_signature"]],
                "dtype": str(d["dtype"]),
            }
            for d in interp.get_input_details()
        ]
        out_det = [
            {
                "name": d["name"],
                "shape": [int(x) for x in d["shape"]],
                "shape_signature": [int(x) for x in d["shape_signature"]],
                "dtype": str(d["dtype"]),
            }
            for d in interp.get_output_details()
        ]
        for d in in_det + out_det:
            if -1 in d["shape_signature"] or -1 in d["shape"]:
                raise RuntimeError(f"Dynamic -1 shape in {path.name}: {d}")
        ops = sorted({str(op.get("op_name", "")) for op in interp._get_ops_details()}) if hasattr(interp, "_get_ops_details") else []
        bad_ops = [op for op in ops if any(bad in op.upper() for bad in ("FLEX", "CUSTOM", "VAR_HANDLE", "READ_VARIABLE"))]
        if bad_ops:
            raise RuntimeError(f"Forbidden ops in {path.name}: {bad_ops}")
        for d in interp.get_input_details():
            interp.set_tensor(d["index"], np.zeros(d["shape"], dtype=np.float32))
        interp.invoke()
        return in_det, out_det, ops

    in_det, out_det, fp32_ops = _verify_flatbuffer(fp32_path)
    in_det_q, out_det_q, int8_ops = _verify_flatbuffer(int8_path)
    return {
        "fp32_bytes": len(tflite_fp32),
        "int8_bytes": len(tflite_int8),
        "int8_quant_mode": int8_mode,
        "inputs": in_det,
        "outputs": out_det,
        "int8_inputs": in_det_q,
        "int8_outputs": out_det_q,
        "fp32_ops": fp32_ops,
        "int8_ops": int8_ops,
    }


def fit_v32_calibration_and_thresholds(
    val_logits_1815: np.ndarray,
    val_y_1815: np.ndarray,
    val_dark_1815: np.ndarray,
    val_logits_stage: np.ndarray,
    val_y_stage: np.ndarray,
    val_dark_stage: np.ndarray,
    val_logits_diffuse: np.ndarray,
    val_y_diffuse: np.ndarray,
    val_dark_diffuse: np.ndarray,
) -> Dict[str, Any]:
    """Fit Platt calibration `(T >= 0.55, bias)` and thresholds balancing 1815, stage_blue, and diffuse."""
    logits = np.concatenate([val_logits_1815, val_logits_stage, val_logits_diffuse], axis=0).astype(np.float64)
    y = (np.concatenate([val_y_1815, val_y_stage, val_y_diffuse], axis=0) > 0.5).astype(np.float64)
    blk = np.concatenate([val_dark_1815, val_dark_stage, val_dark_diffuse], axis=0).astype(bool)

    n1 = len(val_y_1815)
    n2 = len(val_y_stage)
    n3 = len(val_y_diffuse)
    w_parts = [np.full(n1, 0.65 / max(n1, 1), dtype=np.float64)]
    if n2 > 0:
        w_parts.append(np.full(n2, 0.20 / float(n2), dtype=np.float64))
    if n3 > 0:
        w_parts.append(np.full(n3, 0.15 / float(n3), dtype=np.float64))
    w = np.concatenate(w_parts, axis=0)
    w /= max(float(np.mean(w)), 1e-9)

    def _fit_platt(mask: np.ndarray, prior_t: Optional[float] = None, prior_b: Optional[float] = None, l2_p: float = 0.01) -> Tuple[float, float]:
        l_s = logits[mask]
        y_s = y[mask]
        w_s = w[mask] / max(float(np.mean(w[mask])), 1e-9)
        best_t, best_b, best_obj = 0.85, 0.0, float("inf")
        t_ref = 0.85 if prior_t is None else prior_t
        b_ref = 0.0 if prior_b is None else prior_b
        for t_cand in np.linspace(0.55, 2.40, 75):
            for b_cand in np.linspace(-3.5, 4.0, 151):
                probs = np.clip(_sigmoid((l_s + b_cand) / t_cand), 1e-6, 1.0 - 1e-6)
                nll = -float(np.mean(w_s * (y_s * np.log(probs) + (1.0 - y_s) * np.log(1.0 - probs))))
                prior = l2_p * ((t_cand - t_ref) ** 2 + 0.15 * (b_cand - b_ref) ** 2)
                if nll + prior < best_obj:
                    best_obj = nll + prior
                    best_t = float(t_cand)
                    best_b = float(b_cand)
        return best_t, best_b

    g_T, g_bias = _fit_platt(np.ones(len(y), dtype=bool), l2_p=0.008)
    t_w, b_w = _fit_platt(~blk, prior_t=g_T, prior_b=g_bias, l2_p=0.010)
    if int(np.sum(blk)) >= 25 and int(np.sum(y[blk] > 0.5)) >= 5 and int(np.sum(y[blk] <= 0.5)) >= 5:
        t_b, b_b = _fit_platt(blk, prior_t=g_T, prior_b=g_bias, l2_p=0.025)
    else:
        t_b, b_b = g_T, g_bias

    probs_per_key = np.where(blk, _sigmoid((logits + b_b) / t_b), _sigmoid((logits + b_w) / t_w))
    probs_global = _sigmoid((logits + g_bias) / g_T)

    def _best_thr(probs_arr: np.ndarray, key_mask: Optional[np.ndarray]) -> float:
        m_all = np.ones(len(y), dtype=bool) if key_mask is None else key_mask
        m1 = m_all[:n1]
        m2 = m_all[n1 : n1 + n2]
        m3 = m_all[n1 + n2 :]
        best_thr, best_obj = 0.55, -1e9
        for thr in np.linspace(0.35, 0.72, 75):
            obj = 0.0
            if int(np.sum(m1)) >= 10:
                ma = compute_binary_metrics(y[:n1][m1], probs_arr[:n1][m1], float(thr))
                obj += 0.50 * ma["f1"] - 0.55 * max(0.0, ma["hover_fpr"] - 0.045)
            if n2 > 0 and int(np.sum(m2)) >= 10 and int(np.sum(y[n1 : n1 + n2][m2] > 0.5)) >= 3:
                mb = compute_binary_metrics(y[n1 : n1 + n2][m2], probs_arr[n1 : n1 + n2][m2], float(thr))
                obj += 0.25 * mb["f1"] - 0.30 * max(0.0, mb["hover_fpr"] - 0.090)
            if n3 > 0 and int(np.sum(m3)) >= 4 and int(np.sum(y[n1 + n2 :][m3] > 0.5)) >= 2:
                mc = compute_binary_metrics(y[n1 + n2 :][m3], probs_arr[n1 + n2 :][m3], float(thr))
                obj += 0.25 * mc["f1"] - 0.50 * max(0.0, mc["hover_fpr"] - 0.050)
            if obj > best_obj:
                best_obj = obj
                best_thr = float(thr)
        return best_thr

    g_thr = _best_thr(probs_global, None)
    thr_w = _best_thr(probs_per_key, ~blk)
    thr_b = _best_thr(probs_per_key, blk) if int(np.sum(blk)) >= 25 else g_thr

    return {
        "temperature": g_T,
        "logit_bias": g_bias,
        "threshold": g_thr,
        "temperature_white": t_w,
        "logit_bias_white": b_w,
        "threshold_white": thr_w,
        "temperature_black": t_b,
        "logit_bias_black": b_b,
        "threshold_black": thr_b,
        "probs_per_key": probs_per_key,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train BentContactShadowNet v3.2 (diffuse + static batch=1) on Colab A100")
    parser.add_argument("--npz-path", type=Path, default=DEFAULT_NPZ_PATH)
    parser.add_argument("--live-train-session-dir", type=Path, default=DEFAULT_LIVE_TRAIN_SESSION_DIR)
    parser.add_argument("--stage-session-dir", type=Path, default=DEFAULT_STAGE_SESSION_DIR)
    parser.add_argument("--diffuse-video-path", type=Path, default=DEFAULT_DIFFUSE_VIDEO_PATH)
    parser.add_argument("--sfn-model-path", type=Path, default=DEFAULT_SFN_MODEL_PATH)
    parser.add_argument("--sfn-meta-path", type=Path, default=DEFAULT_SFN_META_PATH)
    parser.add_argument("--hand-task-path", type=Path, default=DEFAULT_HAND_TASK_PATH)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--drive-out-dir", type=Path, default=DEFAULT_DRIVE_OUT_DIR)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "bent_contact_shadow_colab_v3_cache",
    )
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.0e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.perf_counter()

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    tf.keras.utils.set_random_seed(args.seed)
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        device_str = "/GPU:0"
        device_label = _detect_gpu_label()
        for g in gpus:
            try:
                tf.config.experimental.set_memory_growth(g, True)
            except Exception:
                pass
    else:
        device_str = "/CPU:0"
        device_label = "CPU (GPU unavailable)"

    print("=" * 72)
    print(f"[{MODEL_VERSION}] TensorFlow {tf.__version__} | Device: {device_label} ({device_str})")
    print(f"  NPZ dataset   : {args.npz_path}")
    print(f"  Live train    : {args.live_train_session_dir}")
    print(f"  Diffuse train : {args.diffuse_video_path}")
    print(f"  Unseen stage  : {args.stage_session_dir} (100% held-out)")
    print("=" * 72)

    npz_data = np.load(args.npz_path, allow_pickle=True)

    train_npz = extract_npz_dataset_split(
        npz_data,
        DEFAULT_TRAIN_SESSIONS,
        args.cache_dir,
        split_tag="train",
        bend_modes=("none", "arch", "crease", "wave"),
        max_neg_ratio=4.5,
        seed=args.seed,
    )
    val_1815_flat = extract_npz_dataset_split(
        npz_data,
        DEFAULT_VAL_SESSIONS,
        args.cache_dir,
        split_tag="val_flat",
        bend_modes=("none",),
        max_neg_ratio=0.0,
        seed=args.seed + 1,
    )
    val_1815_arch = extract_npz_dataset_split(
        npz_data,
        DEFAULT_VAL_SESSIONS,
        args.cache_dir,
        split_tag="val_arch",
        bend_modes=("arch",),
        max_neg_ratio=0.0,
        seed=args.seed + 2,
    )

    live_163636 = extract_live_events_session(
        args.live_train_session_dir,
        args.cache_dir,
        seed=args.seed + 3,
    )
    val_stage_blue = extract_stage_val_full(
        args.stage_session_dir,
        args.hand_task_path,
        args.cache_dir,
        seed=args.seed + 4,
    )
    diffuse_train, diffuse_val = extract_diffuse_session_splits(
        args.diffuse_video_path,
        args.sfn_model_path,
        args.sfn_meta_path,
        args.cache_dir,
        seed=args.seed + 5,
    )

    diff_rep = 4
    diffuse_train_rep = _concat_splits([diffuse_train] * diff_rep)
    train_data = _concat_splits([train_npz, live_163636, diffuse_train_rep])
    source_domain = np.concatenate(
        [
            np.zeros(len(train_npz["y"]), dtype=np.int32),
            np.ones(len(live_163636["y"]), dtype=np.int32),
            np.full(len(diffuse_train_rep["y"]), 2, dtype=np.int32),
        ],
        axis=0,
    )
    val_1815_all = _concat_splits([val_1815_flat, val_1815_arch])
    val_multi_all = _concat_splits([val_1815_flat, val_1815_arch, val_stage_blue, diffuse_val])
    if len(train_data["y"]) == 0 or len(val_1815_all["y"]) == 0:
        raise RuntimeError("Empty training or 1815 validation dataset")

    print(
        f"[Pool] Combined train N={len(train_data['y'])} "
        f"(pos={int(train_data['y'].sum())}, neg={int((train_data['y']==0).sum())}, diff_rep={len(diffuse_train_rep['y'])}) | "
        f"val_1815={len(val_1815_all['y'])}, val_stage={len(val_stage_blue['y'])}, val_diffuse={len(diffuse_val['y'])}"
    )

    base_train_w = compute_domain_balanced_weights(train_data, source_domain=source_domain)
    train_ds = build_diffuse_augmented_dataset_v32(
        tf,
        train_data,
        batch_size=args.batch_size,
        override_weights=base_train_w,
        source_domain=source_domain,
    )
    val_1815_ds = build_augmented_dataset_v3(tf, val_1815_all, batch_size=args.batch_size, training=False)
    has_stage_val = (
        len(val_stage_blue["y"]) >= 20
        and int((val_stage_blue["y"] > 0.5).sum()) >= 10
        and int((val_stage_blue["y"] <= 0.5).sum()) >= 10
    )
    val_stage_ds = (
        build_augmented_dataset_v3(tf, val_stage_blue, batch_size=args.batch_size, training=False)
        if len(val_stage_blue["y"]) > 0
        else None
    )
    has_diffuse_val = (
        len(diffuse_val["y"]) >= 6
        and int((diffuse_val["y"] > 0.5).sum()) >= 2
        and int((diffuse_val["y"] <= 0.5).sum()) >= 2
    )
    val_diffuse_ds = (
        build_augmented_dataset_v3(tf, diffuse_val, batch_size=args.batch_size, training=False)
        if len(diffuse_val["y"]) > 0
        else None
    )

    is_blk_1815 = (val_1815_all["is_black_key"] == 1) | (val_1815_all["phys"][:, 5] >= 0.5)
    is_blk_stage = (
        (val_stage_blue["is_black_key"] == 1) | (val_stage_blue["phys"][:, 5] >= 0.5)
        if len(val_stage_blue["y"]) > 0
        else np.zeros((0,), dtype=bool)
    )
    is_blk_diffuse = (
        (diffuse_val["is_black_key"] == 1) | (diffuse_val["phys"][:, 5] >= 0.5)
        if len(diffuse_val["y"]) > 0
        else np.zeros((0,), dtype=bool)
    )
    is_blk_multi = np.concatenate([is_blk_1815, is_blk_stage, is_blk_diffuse], axis=0)
    has_black_val = (
        int(np.sum(is_blk_multi)) >= 20
        and int(np.sum((val_multi_all["y"] > 0.5) & is_blk_multi)) >= 5
        and int(np.sum((val_multi_all["y"] <= 0.5) & is_blk_multi)) >= 5
    )

    with tf.device(device_str):
        model = build_bent_contact_shadow_net_v3(tf, l2_weight=1e-4)
        total_params = int(model.count_params())
        print(f"[Model] BentContactShadowNet v3.2 total_params = {total_params:,}")

        steps_per_epoch = max(1, math.ceil(len(train_data["y"]) / float(args.batch_size)))
        warmup_steps = steps_per_epoch * 2
        total_steps = steps_per_epoch * args.epochs
        cosine_sched = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=args.lr,
            decay_steps=max(1, total_steps - warmup_steps),
            alpha=0.03,
        )

        class _WarmupCosineSchedule(tf.keras.optimizers.schedules.LearningRateSchedule):
            def __call__(self, step):
                step_f = tf.cast(step, tf.float32)
                wu_f = tf.cast(max(1, warmup_steps), tf.float32)
                wu_lr = 1e-4 + (float(args.lr) - 1e-4) * (step_f / wu_f)
                dec_lr = cosine_sched(tf.maximum(0.0, step_f - wu_f))
                return tf.where(step_f < wu_f, wu_lr, dec_lr)

        optimizer = tf.keras.optimizers.AdamW(
            learning_rate=_WarmupCosineSchedule(),
            weight_decay=2e-4,
            clipnorm=1.0,
        )

        model.compile(
            optimizer=optimizer,
            loss={
                "contact_logit": make_focal_contact_loss(tf, gamma=1.5, label_smoothing=0.03),
                "shadow_mask": make_mask_soft_dice_bce_loss(tf),
            },
            loss_weights={"contact_logit": 1.0, "shadow_mask": 0.50},
            weighted_metrics={
                "contact_logit": [
                    tf.keras.metrics.AUC(curve="ROC", from_logits=True, name="auroc"),
                ]
            },
        )

        ema_decay = 0.985
        state: Dict[str, Any] = {
            "best_score": -1.0,
            "best_qualified": False,
            "best_weights": None,
            "best_epoch": 0,
            "ema_used": False,
            "ema_weights": None,
            "cur_epoch": 0,
            "t_ep": time.perf_counter(),
        }
        n_f = len(val_1815_flat["y"])

        def _eval_weights(
            w_list: Optional[List[np.ndarray]],
        ) -> Tuple[Dict[str, float], float, float, Optional[float], Optional[float], Optional[float], float]:
            if w_list is not None:
                model.set_weights(w_list)
            preds_1815 = model.predict(val_1815_ds, verbose=0)
            probs_1815 = _sigmoid(preds_1815["contact_logit"].ravel())
            m_1815 = compute_binary_metrics(val_1815_all["y"], probs_1815, threshold=0.5)
            auc_flat = compute_auroc(val_1815_flat["y"], probs_1815[:n_f])
            auc_arch = compute_auroc(val_1815_arch["y"], probs_1815[n_f:])
            auc_stage: Optional[float] = None
            probs_st = np.zeros((0,), dtype=np.float64)
            if val_stage_ds is not None and has_stage_val:
                preds_st = model.predict(val_stage_ds, verbose=0)
                probs_st = _sigmoid(preds_st["contact_logit"].ravel())
                auc_stage = compute_auroc(val_stage_blue["y"], probs_st)
            auc_diff: Optional[float] = None
            if val_diffuse_ds is not None and has_diffuse_val:
                preds_df = model.predict(val_diffuse_ds, verbose=0)
                probs_df = _sigmoid(preds_df["contact_logit"].ravel())
                auc_diff = compute_auroc(diffuse_val["y"], probs_df)
            auc_blk: Optional[float] = None
            if has_black_val:
                probs_comb = np.concatenate([probs_1815, probs_st], axis=0) if len(probs_st) > 0 else probs_1815
                y_comb = np.concatenate([val_1815_all["y"], val_stage_blue["y"]], axis=0) if len(probs_st) > 0 else val_1815_all["y"]
                blk_comb = np.concatenate([is_blk_1815, is_blk_stage], axis=0) if len(probs_st) > 0 else is_blk_1815
                auc_blk = compute_auroc(y_comb[blk_comb], probs_comb[blk_comb])
            base_score = compute_multidomain_selection_score(
                auc_flat=auc_flat,
                auc_arch=auc_arch,
                auc_black=auc_blk,
                auc_stage=auc_stage,
            )
            score = (0.82 * base_score + 0.18 * auc_diff) if auc_diff is not None else base_score
            return m_1815, auc_flat, auc_arch, auc_blk, auc_stage, auc_diff, score

        class _ValCallback(tf.keras.callbacks.Callback):
            def on_epoch_begin(self, epoch: int, logs: Any = None) -> None:
                state["t_ep"] = time.perf_counter()
                state["cur_epoch"] = epoch

            def on_train_batch_end(self, batch: int, logs: Any = None) -> None:
                if state["cur_epoch"] < 2:
                    return
                cur_w = self.model.get_weights()
                if state["ema_weights"] is None:
                    state["ema_weights"] = [w.copy() for w in cur_w]
                else:
                    for idx_w, w in enumerate(cur_w):
                        ew = state["ema_weights"][idx_w]
                        if np.issubdtype(w.dtype, np.floating):
                            ew *= ema_decay
                            ew += (1.0 - ema_decay) * w
                        else:
                            state["ema_weights"][idx_w] = w.copy()

            def on_epoch_end(self, epoch: int, logs: Any = None) -> None:
                ep = epoch + 1
                logs = logs or {}
                tr_loss = float(logs.get("loss", 0.0))
                raw_weights = [w.copy() for w in self.model.get_weights()]

                m_raw, flat_raw, arch_raw, blk_raw, st_raw, df_raw, score_raw = _eval_weights(None)
                qual_raw = (
                    (m_raw["auroc"] >= 0.975)
                    and ((st_raw is None) or st_raw >= 0.85)
                    and ((df_raw is None) or df_raw >= 0.90)
                )

                chosen_w = raw_weights
                chosen_m, chosen_flat, chosen_arch, chosen_blk, chosen_st, chosen_df = (
                    m_raw,
                    flat_raw,
                    arch_raw,
                    blk_raw,
                    st_raw,
                    df_raw,
                )
                chosen_score, chosen_qual, chosen_ema = score_raw, qual_raw, False

                if state["ema_weights"] is not None:
                    m_ema, flat_ema, arch_ema, blk_ema, st_ema, df_ema, score_ema = _eval_weights(state["ema_weights"])
                    qual_ema = (
                        (m_ema["auroc"] >= 0.975)
                        and ((st_ema is None) or st_ema >= 0.85)
                        and ((df_ema is None) or df_ema >= 0.90)
                    )
                    ema_wins = (qual_ema and not qual_raw) or (qual_ema == qual_raw and score_ema >= score_raw)
                    if ema_wins:
                        chosen_w = [w.copy() for w in state["ema_weights"]]
                        chosen_m, chosen_flat, chosen_arch, chosen_blk, chosen_st, chosen_df = (
                            m_ema,
                            flat_ema,
                            arch_ema,
                            blk_ema,
                            st_ema,
                            df_ema,
                        )
                        chosen_score, chosen_qual, chosen_ema = score_ema, qual_ema, True
                    self.model.set_weights(raw_weights)

                dt_ep = time.perf_counter() - state["t_ep"]
                marker = ""
                is_better = (
                    (chosen_qual and not state["best_qualified"])
                    or (chosen_qual == state["best_qualified"] and chosen_score > state["best_score"])
                )
                if is_better:
                    state["best_score"] = chosen_score
                    state["best_qualified"] = chosen_qual
                    state["best_weights"] = chosen_w
                    state["best_epoch"] = ep
                    state["ema_used"] = chosen_ema
                    marker = " *BEST(EMA)*" if chosen_ema else " *BEST*"
                st_str = f"{chosen_st:.4f}" if chosen_st is not None else "n/a"
                blk_str = f"{chosen_blk:.4f}" if chosen_blk is not None else "n/a"
                df_str = f"{chosen_df:.4f}" if chosen_df is not None else "n/a"
                if ep == 1 or ep % 2 == 0 or ep == args.epochs or marker:
                    print(
                        f"Epoch {ep:02d}/{args.epochs} ({dt_ep:4.2f}s) | loss={tr_loss:.4f} | "
                        f"score={chosen_score:.4f} (flat={chosen_flat:.4f}, arch={chosen_arch:.4f}, "
                        f"blk={blk_str}, stage={st_str}, diff={df_str}) | F1_1815={chosen_m['f1']:.4f} | "
                        f"FPR={chosen_m['hover_fpr']*100:.2f}%{marker}",
                        flush=True,
                    )

        t_train0 = time.perf_counter()
        epochs_phase1 = max(2, args.epochs // 2) if args.epochs > 4 else args.epochs
        model.fit(
            train_ds,
            epochs=epochs_phase1,
            verbose=0,
            shuffle=False,
            callbacks=[_ValCallback()],
        )
        if epochs_phase1 < args.epochs:
            mined_w = mine_hard_negative_hover_weights(
                tf, model, train_data, base_train_w, batch_size=max(128, args.batch_size)
            )
            train_ds_mined = build_diffuse_augmented_dataset_v32(
                tf,
                train_data,
                batch_size=args.batch_size,
                override_weights=mined_w,
                source_domain=source_domain,
            )
            model.fit(
                train_ds_mined,
                initial_epoch=epochs_phase1,
                epochs=args.epochs,
                verbose=0,
                shuffle=False,
                callbacks=[_ValCallback()],
            )
        train_elapsed = time.perf_counter() - t_train0
        best_epoch = int(state["best_epoch"])
        if state["best_weights"] is not None:
            model.set_weights(state["best_weights"])

    fp32_path = args.models_dir / "bent_contact_shadow.tflite"
    int8_path = args.models_dir / "bent_contact_shadow_int8.tflite"
    meta_path = args.models_dir / "bent_contact_shadow_meta.json"

    # Representative dataset strictly from training data (ZERO validation leakage!)
    rep_rng = np.random.default_rng(args.seed + 99)
    n_rep_npz = min(140, len(train_npz["crops"]))
    n_rep_live = min(55, len(live_163636["crops"]))
    n_rep_diff = min(45, len(diffuse_train["crops"]))
    sel_npz = rep_rng.choice(len(train_npz["crops"]), size=n_rep_npz, replace=False) if n_rep_npz > 0 else np.zeros((0,), dtype=np.int64)
    sel_live = rep_rng.choice(len(live_163636["crops"]), size=n_rep_live, replace=False) if n_rep_live > 0 else np.zeros((0,), dtype=np.int64)
    sel_diff = rep_rng.choice(len(diffuse_train["crops"]), size=n_rep_diff, replace=False) if n_rep_diff > 0 else np.zeros((0,), dtype=np.int64)
    rep_crops = np.concatenate([train_npz["crops"][sel_npz], live_163636["crops"][sel_live], diffuse_train["crops"][sel_diff]], axis=0)
    rep_phys = np.concatenate([train_npz["phys"][sel_npz], live_163636["phys"][sel_live], diffuse_train["phys"][sel_diff]], axis=0)
    export_info = export_tflite_models(tf, model, rep_crops, rep_phys, fp32_path, int8_path)

    # Post-export CPU LiteRT evaluation across all validation domains
    val_logits_1815, val_masks_1815 = _eval_exported_tflite(
        tf, fp32_path, val_1815_all["crops"], val_1815_all["phys"]
    )
    val_logits_1815_i8, _ = _eval_exported_tflite(
        tf, int8_path, val_1815_all["crops"], val_1815_all["phys"]
    )

    if len(val_stage_blue["y"]) > 0:
        val_logits_stage, val_masks_stage = _eval_exported_tflite(
            tf, fp32_path, val_stage_blue["crops"], val_stage_blue["phys"]
        )
        val_logits_stage_i8, _ = _eval_exported_tflite(
            tf, int8_path, val_stage_blue["crops"], val_stage_blue["phys"]
        )
    else:
        val_logits_stage = np.zeros((0,), dtype=np.float32)
        val_masks_stage = np.zeros((0, MASK_SIZE, MASK_SIZE, 1), dtype=np.float32)
        val_logits_stage_i8 = np.zeros((0,), dtype=np.float32)

    val_logits_diffuse, _ = _eval_exported_tflite(
        tf, fp32_path, diffuse_val["crops"], diffuse_val["phys"]
    )
    val_logits_diffuse_i8, _ = _eval_exported_tflite(
        tf, int8_path, diffuse_val["crops"], diffuse_val["phys"]
    )

    n_1815 = len(val_1815_all["y"])
    n_stage = len(val_stage_blue["y"])
    n_diff = len(diffuse_val["y"])

    dark_1815 = val_1815_all["phys"][:, 5] >= 0.5
    dark_stage = val_stage_blue["phys"][:, 5] >= 0.5 if n_stage > 0 else np.zeros((0,), dtype=bool)
    dark_diff = diffuse_val["phys"][:, 5] >= 0.5

    cal = fit_v32_calibration_and_thresholds(
        val_logits_1815, val_1815_all["y"], dark_1815,
        val_logits_stage, val_stage_blue["y"], dark_stage,
        val_logits_diffuse, diffuse_val["y"], dark_diff,
    )

    temp_T = float(cal["temperature"])
    logit_bias = float(cal["logit_bias"])
    opt_thr = float(cal["threshold"])
    t_white = float(cal["temperature_white"])
    b_white = float(cal["logit_bias_white"])
    thr_white = float(cal["threshold_white"])
    t_black = float(cal["temperature_black"])
    b_black = float(cal["logit_bias_black"])
    thr_black = float(cal["threshold_black"])

    n_f = len(val_1815_flat["y"])
    probs_multi = cal["probs_per_key"]
    probs_1815 = probs_multi[:n_1815]
    probs_stage = probs_multi[n_1815 : n_1815 + n_stage] if n_stage > 0 else np.zeros((0,), dtype=np.float64)
    probs_diff = probs_multi[n_1815 + n_stage :]

    probs_1815_i8 = np.where(
        dark_1815,
        _sigmoid((val_logits_1815_i8 + b_black) / t_black),
        _sigmoid((val_logits_1815_i8 + b_white) / t_white),
    )
    probs_stage_i8 = (
        np.where(
            dark_stage,
            _sigmoid((val_logits_stage_i8 + b_black) / t_black),
            _sigmoid((val_logits_stage_i8 + b_white) / t_white),
        )
        if n_stage > 0
        else np.zeros((0,), dtype=np.float64)
    )
    probs_diff_i8 = np.where(
        dark_diff,
        _sigmoid((val_logits_diffuse_i8 + b_black) / t_black),
        _sigmoid((val_logits_diffuse_i8 + b_white) / t_white),
    )

    m_cal_all = compute_binary_metrics_per_key(val_1815_all["y"], probs_1815, dark_1815, thr_white, thr_black)
    m_cal_flat = compute_binary_metrics_per_key(
        val_1815_flat["y"], probs_1815[:n_f], dark_1815[:n_f], thr_white, thr_black
    )
    m_cal_arch = compute_binary_metrics_per_key(
        val_1815_arch["y"], probs_1815[n_f:], dark_1815[n_f:], thr_white, thr_black
    )
    m_int8_flat = compute_binary_metrics_per_key(
        val_1815_flat["y"], probs_1815_i8[:n_f], dark_1815[:n_f], thr_white, thr_black
    )
    m_int8_arch = compute_binary_metrics_per_key(
        val_1815_arch["y"], probs_1815_i8[n_f:], dark_1815[n_f:], thr_white, thr_black
    )

    m_stage = (
        compute_binary_metrics_per_key(val_stage_blue["y"], probs_stage, dark_stage, thr_white, thr_black)
        if n_stage > 0
        else {}
    )
    m_stage_i8 = (
        compute_binary_metrics_per_key(val_stage_blue["y"], probs_stage_i8, dark_stage, thr_white, thr_black)
        if n_stage > 0
        else {}
    )
    m_diffuse = compute_binary_metrics_per_key(diffuse_val["y"], probs_diff, dark_diff, thr_white, thr_black)
    m_diffuse_i8 = compute_binary_metrics_per_key(diffuse_val["y"], probs_diff_i8, dark_diff, thr_white, thr_black)

    m_white = (
        compute_binary_metrics(val_multi_all["y"][~is_blk_multi], probs_multi[~is_blk_multi], thr_white)
        if int(np.sum(~is_blk_multi)) > 0
        else {}
    )
    m_black = (
        compute_binary_metrics(val_multi_all["y"][is_blk_multi], probs_multi[is_blk_multi], thr_black)
        if int(np.sum(is_blk_multi)) > 0
        else {}
    )

    pos_1815 = val_1815_all["y"] > 0.5
    neg_1815 = ~pos_1815
    pos_mask_peak = float(np.mean(np.max(val_masks_1815[pos_1815], axis=(1, 2, 3)))) if np.any(pos_1815) else 0.0
    neg_mask_peak = float(np.mean(np.max(val_masks_1815[neg_1815], axis=(1, 2, 3)))) if np.any(neg_1815) else 0.0

    print("-" * 72)
    print(
        f"[Calibration:LiteRT] Best epoch={best_epoch} | "
        f"Global(T={temp_T:.3f}, bias={logit_bias:.3f}, thr={opt_thr:.3f}) | "
        f"White(T={t_white:.3f}, bias={b_white:.3f}, thr={thr_white:.3f}) | "
        f"Black(T={t_black:.3f}, bias={b_black:.3f}, thr={thr_black:.3f})"
    )
    print(
        f"  Held-out 1815 ALL (FP32): AUROC={m_cal_all['auroc']:.4f} | F1={m_cal_all['f1']:.4f} | "
        f"Acc={m_cal_all['accuracy']*100:.2f}% | HoverFPR={m_cal_all['hover_fpr']*100:.2f}%"
    )
    print(
        f"  Held-out 1815 FLAT(FP32): AUROC={m_cal_flat['auroc']:.4f} | F1={m_cal_flat['f1']:.4f} | "
        f"Acc={m_cal_flat['accuracy']*100:.2f}% | HoverFPR={m_cal_flat['hover_fpr']*100:.2f}%"
    )
    print(
        f"  Held-out 1815 ARCH(FP32): AUROC={m_cal_arch['auroc']:.4f} | F1={m_cal_arch['f1']:.4f} | "
        f"Acc={m_cal_arch['accuracy']*100:.2f}% | HoverFPR={m_cal_arch['hover_fpr']*100:.2f}%"
    )
    print(
        f"  Held-out 1815 FLAT(INT8): AUROC={m_int8_flat['auroc']:.4f} | F1={m_int8_flat['f1']:.4f} | "
        f"Acc={m_int8_flat['accuracy']*100:.2f}% | HoverFPR={m_int8_flat['hover_fpr']*100:.2f}%"
    )
    print(
        f"  Held-out 1815 ARCH(INT8): AUROC={m_int8_arch['auroc']:.4f} | F1={m_int8_arch['f1']:.4f} | "
        f"Acc={m_int8_arch['accuracy']*100:.2f}% | HoverFPR={m_int8_arch['hover_fpr']*100:.2f}%"
    )
    if m_stage:
        print(
            f"  Stage Blue 145311 (FP32): AUROC={m_stage['auroc']:.4f} | F1={m_stage['f1']:.4f} | "
            f"Prec={m_stage['precision']:.4f} | Rec={m_stage['recall']:.4f} | FPR={m_stage['hover_fpr']*100:.2f}%"
        )
        print(
            f"  Stage Blue 145311 (INT8): AUROC={m_stage_i8['auroc']:.4f} | F1={m_stage_i8['f1']:.4f} | "
            f"Prec={m_stage_i8['precision']:.4f} | Rec={m_stage_i8['recall']:.4f} | FPR={m_stage_i8['hover_fpr']*100:.2f}%"
        )
    diff_pos_p = probs_diff[diffuse_val["y"] > 0.5]
    diff_neg_p = probs_diff[diffuse_val["y"] <= 0.5]
    print(
        f"  Diffuse Val 083634 (FP32): N={n_diff} | AUROC={m_diffuse['auroc']:.4f} | F1={m_diffuse['f1']:.4f} | "
        f"Rec={m_diffuse['recall']:.4f} | FPR={m_diffuse['hover_fpr']*100:.2f}% | "
        f"touch_prob=[{diff_pos_p.min():.3f}, {diff_pos_p.mean():.3f}, {diff_pos_p.max():.3f}] | "
        f"hover_prob=[{diff_neg_p.min():.3f}, {diff_neg_p.mean():.3f}, {diff_neg_p.max():.3f}]"
    )
    print(
        f"  Diffuse Val 083634 (INT8): N={n_diff} | AUROC={m_diffuse_i8['auroc']:.4f} | F1={m_diffuse_i8['f1']:.4f} | "
        f"Rec={m_diffuse_i8['recall']:.4f} | FPR={m_diffuse_i8['hover_fpr']*100:.2f}%"
    )
    if m_white:
        print(
            f"  White Keys (multi, FP32): N={int((~is_blk_multi).sum())} | AUROC={m_white['auroc']:.4f} | "
            f"F1={m_white['f1']:.4f} | FPR={m_white['hover_fpr']*100:.2f}%"
        )
    if m_black:
        print(
            f"  Black Keys (multi, FP32): N={int(is_blk_multi.sum())} | AUROC={m_black['auroc']:.4f} | "
            f"F1={m_black['f1']:.4f} | Rec={m_black['recall']:.4f} | FPR={m_black['hover_fpr']*100:.2f}%"
        )
    print(f"  Shadow mask peak (1815) : touch={pos_mask_peak:.3f} vs hover={neg_mask_peak:.3f}")
    print("-" * 72)

    def _round_metrics(m: Dict[str, float]) -> Dict[str, float]:
        if not m:
            return {}
        return {
            "auroc": round(m["auroc"], 4),
            "f1": round(m["f1"], 4),
            "precision": round(m["precision"], 4),
            "recall": round(m["recall"], 4),
            "hover_fpr": round(m["hover_fpr"], 4),
            "accuracy": round(m["accuracy"], 4),
        }

    meta: Dict[str, Any] = {
        "version": MODEL_VERSION,
        "architecture": "BentContactShadowNet-v3.2",
        "params": total_params,
        "device": device_label,
        "tf_device": device_str,
        "tf_version": tf.__version__,
        "trained_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "train_wall_seconds": round(train_elapsed, 2),
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
        "best_epoch": best_epoch,
        "ema_used": bool(state["ema_used"]),
        "epochs": args.epochs,
        "dataset_source": str(args.npz_path),
        "live_train_session_source": str(args.live_train_session_dir),
        "diffuse_train_source": str(args.diffuse_video_path),
        "stage_session_source": str(args.stage_session_dir),
        "train_sessions": list(DEFAULT_TRAIN_SESSIONS) + ["session_20261212_163636", "browser_session_20261213_083634_train_split"],
        "val_sessions": ["session_20261202_1815", "session_20261212_145311_full_unseen", "browser_session_20261213_083634_val_split"],
        "train_samples": int(len(train_data["y"])),
        "train_pos": int(train_data["y"].sum()),
        "train_neg": int((train_data["y"] == 0).sum()),
        "val_samples_flat": int(len(val_1815_flat["y"])),
        "val_samples_arch": int(len(val_1815_arch["y"])),
        "val_samples_stage_blue": int(len(val_stage_blue["y"])),
        "val_samples_diffuse": int(len(diffuse_val["y"])),
        "temperature": round(temp_T, 4),
        "logit_bias": round(logit_bias, 4),
        "threshold": round(opt_thr, 4),
        "temperature_white": round(t_white, 4),
        "logit_bias_white": round(b_white, 4),
        "threshold_white": round(thr_white, 4),
        "temperature_black": round(t_black, 4),
        "logit_bias_black": round(b_black, 4),
        "threshold_black": round(thr_black, 4),
        "dark_key_phys_threshold": 0.5,
        "channel_names": list(CHANNEL_NAMES),
        "phys_feature_names": list(PHYS_FEATURE_NAMES),
        "crop_shape": [CROP_SIZE, CROP_SIZE, CROP_CHANNELS],
        "phys_dim": PHYS_DIM,
        "shadow_mask_shape": [MASK_SIZE, MASK_SIZE, 1],
        "val_metrics": {
            "combined_flat_and_arch": _round_metrics(m_cal_all),
            "flat": _round_metrics(m_cal_flat),
            "bent_arch": _round_metrics(m_cal_arch),
            "int8_flat": _round_metrics(m_int8_flat),
            "int8_bent_arch": _round_metrics(m_int8_arch),
            "stage_blue": _round_metrics(m_stage),
            "stage_blue_int8": _round_metrics(m_stage_i8),
            "diffuse_val": _round_metrics(m_diffuse),
            "diffuse_val_int8": _round_metrics(m_diffuse_i8),
            "white_keys": _round_metrics(m_white),
            "black_keys": _round_metrics(m_black),
            "shadow_mask_peak_touch": round(pos_mask_peak, 4),
            "shadow_mask_peak_hover": round(neg_mask_peak, 4),
        },
        "export": export_info,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    web_models_dir = REPO_ROOT / "web" / "public" / "models"
    web_models_dir.mkdir(parents=True, exist_ok=True)
    for src in (fp32_path, int8_path, meta_path):
        shutil.copy2(src, web_models_dir / src.name)
    print(f"[Web] Copied artifacts to {web_models_dir}")

    if args.drive_out_dir is not None:
        args.drive_out_dir.mkdir(parents=True, exist_ok=True)
        for src in (fp32_path, int8_path, meta_path):
            shutil.copy2(src, args.drive_out_dir / src.name)
        print(f"[Drive] Saved artifacts to {args.drive_out_dir}")

    print(
        f"[Export] FP32={fp32_path.name} ({export_info['fp32_bytes']/1024:.1f} KiB) | "
        f"INT8={int8_path.name} ({export_info['int8_bytes']/1024:.1f} KiB, {export_info['int8_quant_mode']})"
    )
    print(f"[Export] Metadata written to {meta_path}")
    print(f"[Done] Total wall time: {time.perf_counter() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

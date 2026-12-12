#!/usr/bin/env python3
"""Google Colab A100 GPU trainer (v2.1) for BentContactShadowNet.

Trains `BentContactShadowNet` (dual-head FP32 + full-INT8 LiteRT) across:
  1. All 7 real recorded sessions in `/content/drive/MyDrive/piano_v8/real_train_v80.npz`
     - Train (6 sessions): 1504, 1730, 2013, 2156_v414, 1425_v51, blackkeys
       (+ arch/crease/wave bent-paper warps)
     - Held-out Val: session_20261202_1815 (flat + arch-bent)
  2. Audited blue-lit front-facing hackathon stage recording
     `recordings/session_20261212_145311/` (frames 0..405 train, 414..690 val_stage_blue)

Implements Actions 1–4 from `docs/TRAINING_ARCHITECTURE_AND_FEEDBACK.md`:
  - Paper-anchored white-balanced crop extraction (`backend/contact_shadow_features.py`)
  - Action 1: Cool-blue / stage-LED chromaticity & diagonal spotlight glare augmentation
  - Action 2: Front-facing / back-lit proximal-shadow contact augmentation
  - Action 3: Black-key oversampling (2.5x) + multi-domain calibration + white/black metrics
  - Action 4: Audited visual supervision from `recordings/session_20261212_145311/`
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
    build_canonical_key_quads_norm,
)
from backend.train_contact_shadow_metal import (  # noqa: E402
    FINGER_LANDMARK_INDICES,
    _compute_finger_scale_px,
    _eval_exported_tflite,
    _make_tf_spatial_grids,
    _sigmoid,
    build_augmented_dataset,
    build_bent_contact_shadow_net,
    compute_auroc,
    compute_binary_metrics,
    export_tflite_models,
)

DEFAULT_NPZ_PATH = Path("/content/drive/MyDrive/piano_v8/real_train_v80.npz")
DEFAULT_STAGE_SESSION_DIR = REPO_ROOT / "recordings" / "session_20261212_145311"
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

MODEL_VERSION = "BentContactShadowNet-v2.1-colab-a100"
UPSCALE_FACTOR = 3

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
    """Extract & cache `(crops, phys, masks, y, weights, is_bent, is_black_key)` from real_train_v80.npz."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key_str = f"npz:{split_tag}:{'_'.join(session_names)}:{'_'.join(bend_modes)}:r{max_neg_ratio}:v3_wb_stage"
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

    out = {
        "crops": np.stack(crops_list, axis=0).astype(np.float32),
        "phys": np.stack(phys_list, axis=0).astype(np.float32),
        "masks": np.stack(masks_list, axis=0).astype(np.float32),
        "y": np.array(y_list, dtype=np.float32),
        "weights": np.array(w_list, dtype=np.float32),
        "is_bent": np.array(bent_list, dtype=np.int32),
        "is_black_key": np.array(black_list, dtype=np.int32),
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


def extract_stage_session_splits(
    stage_dir: Path,
    hand_task_path: Path,
    cache_dir: Path,
    *,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """Extract stage_train (f=0..405) and stage_val (f=414..690) from audited session_20261212_145311."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key_str = f"stage:{stage_dir}:v4_clean_stage"
    cache_file = cache_dir / f"stage_{hashlib.sha1(key_str.encode()).hexdigest()[:12]}.npz"
    if cache_file.exists():
        d = np.load(cache_file)
        tr = {k[3:]: d[k] for k in d.files if k.startswith("tr_")}
        va = {k[3:]: d[k] for k in d.files if k.startswith("va_")}
        print(
            f"[Stage] Loaded cached {cache_file.name}: "
            f"train N={len(tr['y'])} (pos={int(tr['y'].sum())}, neg={int((tr['y']==0).sum())}) | "
            f"val N={len(va['y'])} (pos={int(va['y'].sum())}, neg={int((va['y']==0).sum())})"
        )
        return tr, va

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
                # Find closest fingertip matching any audited pressed MIDI on this frame
                best_pair: Optional[Tuple[int, int, float]] = None
                for m in pressed_midis:
                    c_xy = centers_by_midi[m]
                    for ti, t in enumerate(tips_f):
                        d_px = float(math.hypot(t["tip_px"][0] - c_xy[0], t["tip_px"][1] - c_xy[1]))
                        if t["hit_midi"] == m or d_px <= 45.0:
                            eff = d_px * (0.5 if t["hit_midi"] == m else 1.0)
                            if best_pair is None or eff < best_pair[2]:
                                best_pair = (ti, m, eff)
                if best_pair is not None:
                    ti, m, _ = best_pair
                    pos_idx_set.add(ti)
                    t = tips_f[ti]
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
                        }
                    )
                if idx_f <= 472:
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

        if not y_l:
            return {
                "crops": np.zeros((0, CROP_SIZE, CROP_SIZE, CROP_CHANNELS), dtype=np.float32),
                "phys": np.zeros((0, PHYS_DIM), dtype=np.float32),
                "masks": np.zeros((0, MASK_SIZE, MASK_SIZE, 1), dtype=np.float32),
                "y": np.zeros((0,), dtype=np.float32),
                "weights": np.zeros((0,), dtype=np.float32),
                "is_bent": np.zeros((0,), dtype=np.int32),
                "is_black_key": np.zeros((0,), dtype=np.int32),
            }
        return {
            "crops": np.stack(crops_l, axis=0).astype(np.float32),
            "phys": np.stack(phys_l, axis=0).astype(np.float32),
            "masks": np.stack(masks_l, axis=0).astype(np.float32),
            "y": np.array(y_l, dtype=np.float32),
            "weights": np.array(w_l, dtype=np.float32),
            "is_bent": np.array(bent_l, dtype=np.int32),
            "is_black_key": np.array(black_l, dtype=np.int32),
        }

    tr = _collect_split(0, 405, ("none", "arch", "crease"), is_train=True)
    va = _collect_split(406, 690, ("none",), is_train=False)

    print(
        f"[Stage] Extracted stage_train N={len(tr['y'])} "
        f"(pos={int(tr['y'].sum())}, neg={int((tr['y']==0).sum())}, "
        f"black_pos={int(((tr['y']>0.5)&(tr['is_black_key']==1)).sum())})"
    )
    print(
        f"[Stage] Extracted stage_val   N={len(va['y'])} "
        f"(pos={int(va['y'].sum())}, neg={int((va['y']==0).sum())}, "
        f"black_pos={int(((va['y']>0.5)&(va['is_black_key']==1)).sum())})"
    )

    packed = {f"tr_{k}": v for k, v in tr.items()}
    packed.update({f"va_{k}": v for k, v in va.items()})
    np.savez_compressed(cache_file, **packed)
    return tr, va


# ---------------------------------------------------------------------------
# Action 1, 2, 3 Augmentations & Multi-Domain Calibration
# ---------------------------------------------------------------------------
def build_augmented_dataset_v2(
    tf: Any,
    data: Dict[str, np.ndarray],
    *,
    batch_size: int = 128,
    training: bool = True,
) -> Any:
    """Create tf.data.Dataset with bent-paper, stage-LED chromaticity/glare, back-lit & black-key weighting."""
    if not training:
        return build_augmented_dataset(tf, data, batch_size=batch_size, training=False)

    crops = data["crops"]
    phys = data["phys"]
    masks = data["masks"]
    y = data["y"][:, None]
    weights = data["weights"].copy()

    # Action 3: Balance pos vs neg 50/50 FIRST, then boost black-key positives (1.35x)
    # so white-key positives keep full weight while black keys receive extra emphasis.
    is_blk = (phys[:, 5] > 0.35) | (data.get("is_black_key", np.zeros(len(y), dtype=np.int32)) == 1)
    pos_mask = data["y"] > 0.5
    neg_mask = ~pos_mask

    n_pos = max(float(np.sum(weights[pos_mask])), 1.0)
    n_neg = max(float(np.sum(weights[neg_mask])), 1.0)
    weights[pos_mask] *= (n_pos + n_neg) / (2.0 * n_pos)
    weights[neg_mask] *= (n_pos + n_neg) / (2.0 * n_neg)
    weights[pos_mask & is_blk] *= 1.35

    perm = np.random.default_rng(12345).permutation(len(crops))
    crops = crops[perm]
    phys = phys[perm]
    masks = masks[perm]
    y = y[perm]
    weights = weights[perm]

    ds = tf.data.Dataset.from_tensor_slices(
        (
            {"crop": crops, "phys": phys},
            {"contact_logit": y, "shadow_mask": masks},
            {"contact_logit": weights, "shadow_mask": weights},
        )
    )

    grids = _make_tf_spatial_grids(tf)
    xx = grids["xx"][None, :, :]
    yy = grids["yy"][None, :, :]
    xx2 = grids["xx2"][None, :, :]
    xy = grids["xy"][None, :, :]
    yy2 = grids["yy2"][None, :, :]
    core_c = grids["core_canon"][None, :, :]
    core_z_tpl = grids["core_zoom"][None, :, :]
    seam_ring_z = grids["seam_ring_zoom"][None, :, :]

    @tf.function
    def _augment_batch_v2(inputs: Dict[str, Any], targets: Dict[str, Any], sample_w: Dict[str, Any]):
        crop = inputs["crop"]
        p = inputs["phys"]
        y_lbl = targets["contact_logit"]
        m_tgt = targets["shadow_mask"]
        B = tf.shape(crop)[0]

        # 1. Horizontal mirror (50%)
        do_flip = tf.random.uniform([B, 1, 1, 1]) < 0.5
        crop = tf.where(do_flip, tf.reverse(crop, axis=[2]), crop)
        m_tgt = tf.where(do_flip, tf.reverse(m_tgt, axis=[2]), m_tgt)

        rgb = crop[:, :, :, 0:3]
        sh_op = crop[:, :, :, 3]
        pen_sh = crop[:, :, :, 4]
        core_z = crop[:, :, :, 5]
        seam_g = crop[:, :, :, 6]
        geom = crop[:, :, :, 7]

        # 2. Curved 2nd-order bent-paper residual lighting ramp (65%)
        ramp_on = tf.cast(tf.random.uniform([B, 1, 1]) < 0.65, tf.float32)
        c1 = tf.random.uniform([B, 1, 1], -0.10, 0.10)
        c2 = tf.random.uniform([B, 1, 1], -0.10, 0.10)
        c3 = tf.random.uniform([B, 1, 1], -0.12, 0.12)
        c4 = tf.random.uniform([B, 1, 1], -0.08, 0.08)
        c5 = tf.random.uniform([B, 1, 1], -0.12, 0.12)
        ramp = ramp_on * (c1 * xx + c2 * yy + c3 * xx2 + c4 * xy + c5 * yy2)
        rgb = tf.clip_by_value(rgb * (1.0 + ramp[:, :, :, None]), 0.0, 1.0)
        sh_op = tf.clip_by_value(sh_op - 0.50 * ramp, 0.0, 1.0)
        core_z = tf.clip_by_value(core_z - 0.28 * ramp, 0.0, 1.0)

        # Action 1: Cool-blue / stage-LED chromaticity & diagonal spotlight glare (40%)
        led_on = tf.cast(tf.random.uniform([B, 1, 1]) < 0.40, tf.float32)
        r_gain = tf.random.uniform([B, 1, 1, 1], 0.85, 1.15)
        g_gain = tf.random.uniform([B, 1, 1, 1], 0.92, 1.08)
        b_gain = tf.random.uniform([B, 1, 1, 1], 0.88, 1.25)
        rgb_led = tf.concat(
            [
                rgb[:, :, :, 0:1] * r_gain,
                rgb[:, :, :, 1:2] * g_gain,
                rgb[:, :, :, 2:3] * b_gain,
            ],
            axis=-1,
        )
        # Diagonal spotlight glare streak
        theta_g = tf.random.uniform([B, 1, 1], -math.pi, math.pi)
        offset_g = tf.random.uniform([B, 1, 1], -0.6, 0.6)
        width_g = tf.random.uniform([B, 1, 1], 0.18, 0.45)
        amp_g = tf.random.uniform([B, 1, 1], 0.05, 0.18)
        proj_g = xx * tf.cos(theta_g) + yy * tf.sin(theta_g) - offset_g
        glare = led_on * amp_g * tf.exp(-(proj_g * proj_g) / (width_g * width_g))
        rgb = tf.clip_by_value(
            rgb * (1.0 - led_on[:, :, :, None]) + rgb_led * led_on[:, :, :, None] + glare[:, :, :, None],
            0.0,
            1.0,
        )
        sh_op = tf.clip_by_value(sh_op - 0.30 * glare, 0.0, 1.0)
        core_z = tf.clip_by_value(core_z - 0.22 * glare, 0.0, 1.0)

        # 3. Dark-room exposure (0.25x - 1.4x) + shot noise (70%)
        dark_on = tf.cast(tf.random.uniform([B, 1, 1]) < 0.70, tf.float32)
        exp_gain = tf.random.uniform([B, 1, 1], 0.25, 1.40)
        gamma = tf.random.uniform([B, 1, 1], 0.80, 1.28)
        rgb_d = tf.clip_by_value(
            tf.pow(tf.clip_by_value(rgb, 1e-4, 1.0), gamma[:, :, :, None])
            * (0.72 + 0.28 * exp_gain[:, :, :, None]),
            0.0,
            1.0,
        )
        rgb = rgb * (1.0 - dark_on[:, :, :, None]) + rgb_d * dark_on[:, :, :, None]
        noise_std = dark_on * tf.clip_by_value(0.011 / tf.sqrt(exp_gain), 0.006, 0.038)
        rgb = tf.clip_by_value(rgb + tf.random.normal(tf.shape(rgb)) * noise_std[:, :, :, None], 0.0, 1.0)
        sh_op = tf.clip_by_value(sh_op + tf.random.normal(tf.shape(sh_op)) * (noise_std * 0.8), 0.0, 1.0)
        core_z = tf.clip_by_value(core_z + tf.random.normal(tf.shape(core_z)) * (noise_std * 0.8), 0.0, 1.0)
        pen_sh = tf.clip_by_value(pen_sh + tf.random.normal(tf.shape(pen_sh)) * (noise_std * 0.5), 0.0, 1.0)
        seam_g = tf.clip_by_value(seam_g + tf.random.normal(tf.shape(seam_g)) * (noise_std * 0.5), 0.0, 1.0)

        is_pos = tf.reshape(y_lbl[:, 0] > 0.5, [B])

        # 4. Synthetic hard-negative hover shadows on negatives (45%)
        hover_on = tf.cast(
            tf.logical_and(tf.logical_not(is_pos), tf.random.uniform([B]) < 0.45),
            tf.float32,
        )
        h_3d = hover_on[:, None, None]
        h_4d = hover_on[:, None, None, None]
        angle = tf.random.uniform([B, 1, 1], -math.pi, math.pi)
        shift_r = tf.random.uniform([B, 1, 1], 0.24, 0.62)
        dx = shift_r * tf.cos(angle)
        dy = shift_r * tf.sin(angle)
        sigma_h = tf.random.uniform([B, 1, 1], 0.24, 0.42)
        strength = tf.random.uniform([B, 1, 1], 0.22, 0.50)
        hover_c = strength * tf.exp(
            -(((xx - 0.65 * dx) ** 2 + (yy + 0.08 - 0.65 * dy) ** 2) / (sigma_h * sigma_h))
        )
        hover_z = strength * tf.exp(
            -(((xx - dx) ** 2 + (yy - 0.10 - dy) ** 2) / ((sigma_h * 1.45) ** 2))
        )
        sh_op_h = tf.clip_by_value(sh_op * (1.0 - 0.42 * core_c) + hover_c, 0.0, 1.0)
        core_z_h = tf.clip_by_value(core_z * (1.0 - 0.55 * core_z_tpl) + hover_z, 0.0, 1.0)
        rgb_h = tf.clip_by_value(rgb * (1.0 - 0.45 * hover_c[:, :, :, None]) + 0.18 * core_c[:, :, :, None], 0.0, 1.0)
        pen_sh_h = tf.clip_by_value(pen_sh * 0.55, 0.0, 1.0)
        seam_g_h = tf.clip_by_value(seam_g * 0.48, 0.0, 1.0)

        sh_op = sh_op * (1.0 - h_3d) + sh_op_h * h_3d
        core_z = core_z * (1.0 - h_3d) + core_z_h * h_3d
        rgb = rgb * (1.0 - h_4d) + rgb_h * h_4d
        pen_sh = pen_sh * (1.0 - h_3d) + pen_sh_h * h_3d
        seam_g = seam_g * (1.0 - h_3d) + seam_g_h * h_3d

        p_h = tf.stack(
            [
                tf.clip_by_value(p[:, 0] * 0.58, 0.0, 1.0),
                tf.clip_by_value(p[:, 1] * 0.55, 0.0, 1.0),
                tf.clip_by_value(p[:, 2] + 0.14, 0.0, 1.0),
                tf.clip_by_value(p[:, 3] - 0.10, -1.0, 1.0),
                tf.clip_by_value(p[:, 4] * 0.52, 0.0, 1.0),
                p[:, 5],
            ],
            axis=-1,
        )
        p = p * (1.0 - hover_on[:, None]) + p_h * hover_on[:, None]

        # 5. Synthetic 0mm sharp contact-shadow reinforcement on positives (35%)
        pos_on = tf.cast(
            tf.logical_and(is_pos, tf.random.uniform([B]) < 0.35),
            tf.float32,
        )
        boost = pos_on[:, None, None] * tf.random.uniform([B, 1, 1], 0.08, 0.22)
        sh_op = tf.clip_by_value(sh_op + boost * core_c, 0.0, 1.0)
        core_z = tf.clip_by_value(core_z + boost * 1.10 * core_z_tpl, 0.0, 1.0)
        pen_sh = tf.clip_by_value(pen_sh + boost * 0.80 * core_c, 0.0, 1.0)
        seam_g = tf.clip_by_value(seam_g + boost * 1.15 * seam_ring_z, 0.0, 1.0)
        rgb = tf.clip_by_value(rgb * (1.0 - 0.40 * boost[:, :, :, None] * core_c[:, :, :, None]), 0.0, 1.0)
        b_1d = boost[:, 0, 0]
        p = tf.stack(
            [
                tf.clip_by_value(p[:, 0] + b_1d * 0.55, 0.0, 1.0),
                tf.clip_by_value(p[:, 1] + b_1d * 0.45, 0.0, 1.0),
                tf.clip_by_value(p[:, 2] - b_1d * 0.42, 0.0, 1.0),
                tf.clip_by_value(p[:, 3] + b_1d * 0.38, -1.0, 1.0),
                tf.clip_by_value(p[:, 4] + b_1d * 0.55, 0.0, 1.0),
                p[:, 5],
            ],
            axis=-1,
        )

        # Action 2: Back-lit / proximal-shadow contact augmentation on positives (25%)
        backlit_on = tf.cast(
            tf.logical_and(is_pos, tf.random.uniform([B]) < 0.25),
            tf.float32,
        )
        bl_boost = backlit_on[:, None, None] * tf.random.uniform([B, 1, 1], 0.08, 0.18)
        prox_ring = tf.exp(-(((xx / 0.55) ** 2 + ((yy - 0.42) / 0.32) ** 2)))
        core_z = tf.clip_by_value(core_z * (1.0 - 0.35 * backlit_on[:, None, None]) + 0.55 * bl_boost * prox_ring, 0.0, 1.0)
        seam_g = tf.clip_by_value(seam_g + 0.70 * bl_boost * seam_ring_z, 0.0, 1.0)
        pen_sh = tf.clip_by_value(pen_sh + 0.45 * bl_boost * prox_ring, 0.0, 1.0)
        bl_1d = bl_boost[:, 0, 0]
        p = tf.stack(
            [
                p[:, 0],
                tf.clip_by_value(p[:, 1] + bl_1d * 0.25, 0.0, 1.0),
                tf.clip_by_value(p[:, 2] + bl_1d, 0.0, 1.0),
                tf.clip_by_value(p[:, 3] - bl_1d * 0.45, -1.0, 1.0),
                tf.clip_by_value(p[:, 4] + bl_1d * 0.45, 0.0, 1.0),
                p[:, 5],
            ],
            axis=-1,
        )

        p = p + tf.random.normal(tf.shape(p), stddev=0.012)

        crop_out = tf.stack(
            [rgb[:, :, :, 0], rgb[:, :, :, 1], rgb[:, :, :, 2], sh_op, pen_sh, core_z, seam_g, geom],
            axis=-1,
        )
        return (
            {"crop": crop_out, "phys": p},
            {"contact_logit": y_lbl, "shadow_mask": m_tgt},
            sample_w,
        )

    ds = ds.shuffle(len(crops), reshuffle_each_iteration=True)
    ds = ds.batch(batch_size, drop_remainder=False)
    ds = ds.map(_augment_batch_v2, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def fit_weighted_temperature_and_threshold(
    val_logits: np.ndarray,
    val_y: np.ndarray,
    val_weights: np.ndarray,
    *,
    n_1815: Optional[int] = None,
) -> Tuple[float, float, float, Dict[str, float]]:
    """Fit post-hoc Platt calibration `(T, logit_bias)` minimizing weighted NLL + HoverFPR-safe threshold."""
    logits = np.asarray(val_logits, dtype=np.float64).ravel()
    y = (np.asarray(val_y).ravel() > 0.5).astype(np.float64)
    w = np.asarray(val_weights, dtype=np.float64).ravel()
    w = w / max(float(np.mean(w)), 1e-9)

    best_T = 1.0
    best_bias = 0.0
    best_nll = float("inf")
    for T in np.linspace(0.45, 2.8, 48):
        for bias in np.linspace(-4.0, 4.5, 171):
            probs = np.clip(_sigmoid((logits + bias) / T), 1e-6, 1.0 - 1e-6)
            nll = -float(np.mean(w * (y * np.log(probs) + (1.0 - y) * np.log(1.0 - probs))))
            if nll < best_nll:
                best_nll = nll
                best_T = float(T)
                best_bias = float(bias)

    cal_probs = _sigmoid((logits + best_bias) / best_T)
    split_idx = int(n_1815) if (n_1815 is not None and 0 < int(n_1815) < len(y)) else len(y)
    has_stage = split_idx < len(y)

    best_thr = 0.5
    best_obj = -1e9
    best_metrics = compute_binary_metrics(y[:split_idx], cal_probs[:split_idx], 0.5)
    for thr in np.linspace(0.25, 0.75, 101):
        m_1815 = compute_binary_metrics(y[:split_idx], cal_probs[:split_idx], float(thr))
        if has_stage:
            m_stage = compute_binary_metrics(y[split_idx:], cal_probs[split_idx:], float(thr))
            obj = 0.70 * m_1815["f1"] + 0.30 * m_stage["f1"] - 0.60 * max(0.0, m_1815["hover_fpr"] - 0.045)
        else:
            obj = m_1815["f1"] - 0.60 * max(0.0, m_1815["hover_fpr"] - 0.045)
        if obj > best_obj:
            best_obj = obj
            best_thr = float(thr)
            best_metrics = m_1815

    return best_T, best_bias, best_thr, best_metrics


def _concat_splits(splits: Sequence[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    non_empty = [s for s in splits if len(s["y"]) > 0]
    keys = non_empty[0].keys()
    return {k: np.concatenate([s[k] for s in non_empty], axis=0) for k in keys}


def main() -> int:
    parser = argparse.ArgumentParser(description="Train BentContactShadowNet v2.1 on Colab A100")
    parser.add_argument("--npz-path", type=Path, default=DEFAULT_NPZ_PATH)
    parser.add_argument("--stage-session-dir", type=Path, default=DEFAULT_STAGE_SESSION_DIR)
    parser.add_argument("--hand-task-path", type=Path, default=DEFAULT_HAND_TASK_PATH)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--drive-out-dir", type=Path, default=DEFAULT_DRIVE_OUT_DIR)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "bent_contact_shadow_colab_v3_cache",
    )
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.2e-3)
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
    print(f"  Stage session : {args.stage_session_dir}")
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

    stage_train, val_stage_blue = extract_stage_session_splits(
        args.stage_session_dir,
        args.hand_task_path,
        args.cache_dir,
        seed=args.seed + 3,
    )

    train_data = _concat_splits([train_npz, stage_train, stage_train])
    val_1815_all = _concat_splits([val_1815_flat, val_1815_arch])
    val_multi_all = _concat_splits([val_1815_flat, val_1815_arch, val_stage_blue])

    print(
        f"[Pool] Combined train N={len(train_data['y'])} "
        f"(pos={int(train_data['y'].sum())}, neg={int((train_data['y']==0).sum())}) | "
        f"val_1815={len(val_1815_all['y'])}, val_stage_blue={len(val_stage_blue['y'])}"
    )

    train_ds = build_augmented_dataset_v2(tf, train_data, batch_size=args.batch_size, training=True)
    val_1815_ds = build_augmented_dataset_v2(tf, val_1815_all, batch_size=args.batch_size, training=False)
    has_stage_val = (
        len(val_stage_blue["y"]) >= 20
        and int((val_stage_blue["y"] > 0.5).sum()) >= 10
        and int((val_stage_blue["y"] <= 0.5).sum()) >= 10
    )
    val_stage_ds = (
        build_augmented_dataset_v2(tf, val_stage_blue, batch_size=args.batch_size, training=False)
        if len(val_stage_blue["y"]) > 0
        else None
    )

    with tf.device(device_str):
        model = build_bent_contact_shadow_net(tf)
        total_params = int(model.count_params())
        print(f"[Model] BentContactShadowNet total_params = {total_params:,}")

        steps_per_epoch = max(1, math.ceil(len(train_data["y"]) / float(args.batch_size)))
        lr_schedule = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=args.lr,
            decay_steps=steps_per_epoch * args.epochs,
            alpha=0.04,
        )
        optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule, clipnorm=1.0)

        def mask_bce_mse_loss(y_true: Any, y_pred: Any) -> Any:
            bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
            mse = tf.reduce_mean(tf.square(y_true - y_pred), axis=-1)
            return tf.reduce_mean(0.65 * bce + 1.50 * mse, axis=[1, 2])

        model.compile(
            optimizer=optimizer,
            loss={
                "contact_logit": tf.keras.losses.BinaryCrossentropy(from_logits=True),
                "shadow_mask": mask_bce_mse_loss,
            },
            loss_weights={"contact_logit": 1.0, "shadow_mask": 0.45},
            weighted_metrics={
                "contact_logit": [
                    tf.keras.metrics.AUC(curve="ROC", from_logits=True, name="auroc"),
                ]
            },
        )

        state: Dict[str, Any] = {
            "best_score": -1.0,
            "best_qualified": False,
            "best_weights": None,
            "best_epoch": 0,
            "t_ep": time.perf_counter(),
        }
        n_f = len(val_1815_flat["y"])

        class _ValCallback(tf.keras.callbacks.Callback):
            def on_epoch_begin(self, epoch: int, logs: Any = None) -> None:
                state["t_ep"] = time.perf_counter()

            def on_epoch_end(self, epoch: int, logs: Any = None) -> None:
                ep = epoch + 1
                logs = logs or {}
                tr_loss = float(logs.get("loss", 0.0))
                preds_1815 = self.model.predict(val_1815_ds, verbose=0)
                probs_1815 = _sigmoid(preds_1815["contact_logit"].ravel())
                m_1815 = compute_binary_metrics(val_1815_all["y"], probs_1815, threshold=0.5)
                auc_flat = compute_auroc(val_1815_flat["y"], probs_1815[:n_f])
                auc_arch = compute_auroc(val_1815_arch["y"], probs_1815[n_f:])

                auc_stage = 0.0
                if val_stage_ds is not None and has_stage_val:
                    preds_st = self.model.predict(val_stage_ds, verbose=0)
                    probs_st = _sigmoid(preds_st["contact_logit"].ravel())
                    auc_stage = compute_auroc(val_stage_blue["y"], probs_st)
                    score = 0.70 * m_1815["auroc"] + 0.30 * auc_stage
                    qualified = (m_1815["auroc"] >= 0.975) and (auc_stage >= 0.82)
                else:
                    score = m_1815["auroc"]
                    qualified = m_1815["auroc"] >= 0.975

                dt_ep = time.perf_counter() - state["t_ep"]
                marker = ""
                is_better = (
                    (qualified and not state["best_qualified"])
                    or (qualified == state["best_qualified"] and score > state["best_score"])
                )
                if is_better:
                    state["best_score"] = score
                    state["best_qualified"] = qualified
                    state["best_weights"] = self.model.get_weights()
                    state["best_epoch"] = ep
                    marker = " *BEST*"
                if ep == 1 or ep % 2 == 0 or ep == args.epochs or marker:
                    print(
                        f"Epoch {ep:02d}/{args.epochs} ({dt_ep:4.2f}s) | loss={tr_loss:.4f} | "
                        f"1815_AUROC={m_1815['auroc']:.4f} (flat={auc_flat:.4f}, arch={auc_arch:.4f}) | "
                        f"stage_AUROC={auc_stage:.4f} | F1_1815={m_1815['f1']:.4f} | "
                        f"FPR={m_1815['hover_fpr']*100:.2f}%{marker}",
                        flush=True,
                    )

        t_train0 = time.perf_counter()
        model.fit(
            train_ds,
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

    rep_crops = np.concatenate(
        [train_npz["crops"][:130], stage_train["crops"][:40], val_1815_flat["crops"][:50]],
        axis=0,
    )
    rep_phys = np.concatenate(
        [train_npz["phys"][:130], stage_train["phys"][:40], val_1815_flat["phys"][:50]],
        axis=0,
    )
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

    # Weighted multi-domain Platt calibration (1815 80% weight, stage_blue 20% weight)
    n_1815 = len(val_1815_all["y"])
    n_stage = len(val_stage_blue["y"])
    cal_logits = np.concatenate([val_logits_1815, val_logits_stage], axis=0)
    cal_y = np.concatenate([val_1815_all["y"], val_stage_blue["y"]], axis=0)
    if n_stage > 0:
        w_1815 = np.full(n_1815, 0.80 / float(n_1815), dtype=np.float64)
        w_st = np.full(n_stage, 0.20 / float(n_stage), dtype=np.float64)
        cal_w = np.concatenate([w_1815, w_st], axis=0)
    else:
        cal_w = np.ones(n_1815, dtype=np.float64)

    temp_T, logit_bias, opt_thr, _ = fit_weighted_temperature_and_threshold(
        cal_logits, cal_y, cal_w, n_1815=n_1815
    )

    n_f = len(val_1815_flat["y"])
    probs_1815 = _sigmoid((val_logits_1815 + logit_bias) / temp_T)
    probs_1815_i8 = _sigmoid((val_logits_1815_i8 + logit_bias) / temp_T)
    m_cal_all = compute_binary_metrics(val_1815_all["y"], probs_1815, opt_thr)
    m_cal_flat = compute_binary_metrics(val_1815_flat["y"], probs_1815[:n_f], opt_thr)
    m_cal_arch = compute_binary_metrics(val_1815_arch["y"], probs_1815[n_f:], opt_thr)
    m_int8_flat = compute_binary_metrics(val_1815_flat["y"], probs_1815_i8[:n_f], opt_thr)
    m_int8_arch = compute_binary_metrics(val_1815_arch["y"], probs_1815_i8[n_f:], opt_thr)

    probs_stage = _sigmoid((val_logits_stage + logit_bias) / temp_T) if n_stage > 0 else np.zeros((0,))
    probs_stage_i8 = _sigmoid((val_logits_stage_i8 + logit_bias) / temp_T) if n_stage > 0 else np.zeros((0,))
    m_stage = compute_binary_metrics(val_stage_blue["y"], probs_stage, opt_thr) if n_stage > 0 else {}
    m_stage_i8 = compute_binary_metrics(val_stage_blue["y"], probs_stage_i8, opt_thr) if n_stage > 0 else {}

    # White-key vs Black-key breakdown across combined validation pool
    probs_multi = np.concatenate([probs_1815, probs_stage], axis=0)
    is_blk_multi = (val_multi_all["is_black_key"] == 1) | (val_multi_all["phys"][:, 5] > 0.45)
    m_white = compute_binary_metrics(val_multi_all["y"][~is_blk_multi], probs_multi[~is_blk_multi], opt_thr)
    m_black = (
        compute_binary_metrics(val_multi_all["y"][is_blk_multi], probs_multi[is_blk_multi], opt_thr)
        if int(is_blk_multi.sum()) > 0
        else {}
    )

    pos_mask_peak = float(np.mean(np.max(val_masks_1815[val_1815_all["y"] > 0.5], axis=(1, 2, 3))))
    neg_mask_peak = float(np.mean(np.max(val_masks_1815[val_1815_all["y"] <= 0.5], axis=(1, 2, 3))))

    print("-" * 72)
    print(f"[Calibration:LiteRT] Best epoch={best_epoch}, T={temp_T:.3f}, bias={logit_bias:.3f}, thr={opt_thr:.3f}")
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
        "architecture": "BentContactShadowNet",
        "params": total_params,
        "device": device_label,
        "tf_device": device_str,
        "tf_version": tf.__version__,
        "trained_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "train_wall_seconds": round(train_elapsed, 2),
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
        "best_epoch": best_epoch,
        "epochs": args.epochs,
        "dataset_source": str(args.npz_path),
        "stage_session_source": str(args.stage_session_dir),
        "train_sessions": list(DEFAULT_TRAIN_SESSIONS) + ["session_20261212_145311_f0_405"],
        "val_sessions": list(DEFAULT_VAL_SESSIONS) + ["session_20261212_145311_f414_690"],
        "train_samples": int(len(train_data["y"])),
        "train_pos": int(train_data["y"].sum()),
        "train_neg": int((train_data["y"] == 0).sum()),
        "val_samples_flat": int(len(val_1815_flat["y"])),
        "val_samples_arch": int(len(val_1815_arch["y"])),
        "val_samples_stage_blue": int(len(val_stage_blue["y"])),
        "temperature": round(temp_T, 4),
        "logit_bias": round(logit_bias, 4),
        "threshold": round(opt_thr, 4),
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
            "white_keys": _round_metrics(m_white),
            "black_keys": _round_metrics(m_black),
            "shadow_mask_peak_touch": round(pos_mask_peak, 4),
            "shadow_mask_peak_hover": round(neg_mask_peak, 4),
        },
        "export": export_info,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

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

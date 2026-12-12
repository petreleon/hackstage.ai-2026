#!/usr/bin/env python3
"""Apple M4 Metal GPU trainer for BentContactShadowNet (dual-head FP32 + INT8 LiteRT).

Trains a bent-paper contact-shadow & fine-grained penumbra network natively on
Apple Silicon Metal GPU (`/GPU:0` via `tensorflow==2.18.0` + `tensorflow-metal==1.2.0`):

  - Dataset: Real webcam recordings from `/Users/teoteo/Desktop/HACKA_2/recordings/`
    (`raw_cam.mp4` + `events.jsonl`) with strict session-disjoint train/val split:
      * Train sessions: `session_20261202_1504`, `session_20261202_2013`
        (plus bent-paper `arch`/`crease`/`wave` warped training copies!)
      * Held-out Validation session (ZERO leakage): `session_20261202_1815`
        (the dedicated touch vs. mid-air hover-stop & glide trap benchmark,
        evaluated on BOTH flat AND synthetically `arch`-bent frames!)
  - Augmentations:
      * Curved 2nd-order lighting ramps (arched/creased paper gradients)
      * Synthetic hard-negative hover shadows (strong shadow shifted 4-10 px away
        from fingertip with a bright air gap so the model learns *contact* shadow)
      * Synthetic 0mm sharp contact-shadow reinforcement
      * Dark-room exposure (`0.25x-1.4x`), shot noise, spatial jitter, horizontal mirror
  - Architecture (`BentContactShadowNet`, ~165K params):
      * Inputs: `crop` `(64, 64, 8)` + `phys` `(6,)`
      * Dual outputs: `contact_logit` `(1,)` + `shadow_mask` `(16, 16, 1)`
  - Exports:
      * `backend/models/bent_contact_shadow.tflite` (FP32)
      * `backend/models/bent_contact_shadow_int8.tflite` (INT8)
      * `backend/models/bent_contact_shadow_meta.json`

Usage:
    /Users/teoteo/Desktop/Hacka_final/hackstage.ai-2026/.venv/bin/python \\
        backend/train_contact_shadow_metal.py
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

# Ensure backend package imports work regardless of CWD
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
from backend.individual_key_tracker import build_canonical_key_quads_norm  # noqa: E402

DEFAULT_RECORDINGS_DIR = Path("/Users/teoteo/Desktop/HACKA_2/recordings")
DEFAULT_HAND_TASK_PATH = Path("/Users/teoteo/Desktop/HACKA_2/pian_test_v7_v8/models/hand_landmarker.task")
DEFAULT_MODELS_DIR = BACKEND_DIR / "models"
DEFAULT_TRAIN_SESSIONS: Tuple[str, ...] = ("session_20261202_1504", "session_20261202_2013")
DEFAULT_VAL_SESSIONS: Tuple[str, ...] = ("session_20261202_1815",)

MODEL_VERSION = "BentContactShadowNet-v1.0-metal"

# MediaPipe 21-landmark indices: finger_num (1..5) -> (mcp, pip, dip, tip)
FINGER_LANDMARK_INDICES: Dict[int, Tuple[int, int, int, int]] = {
    1: (1, 2, 3, 4),
    2: (5, 6, 7, 8),
    3: (9, 10, 11, 12),
    4: (13, 14, 15, 16),
    5: (17, 18, 19, 20),
}

_CANON_NORM_CORNERS = np.array(
    [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32
)
_CANON_KEY_QUADS = build_canonical_key_quads_norm()


# ---------------------------------------------------------------------------
# Landmark Extraction (MediaPipe HandLandmarker VIDEO + Padded Rescue)
# ---------------------------------------------------------------------------
def extract_or_load_session_landmarks(
    session_name: str,
    video_path: Path,
    cache_dir: Path,
    hand_task_path: Path = DEFAULT_HAND_TASK_PATH,
) -> Dict[int, List[Tuple[str, np.ndarray]]]:
    """Run MediaPipe HandLandmarker (VIDEO + replicate-padded rescue) with disk caching."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    sig = hashlib.sha1(f"{session_name}:{video_path.stat().st_size}".encode("utf-8")).hexdigest()[:10]
    cache_path = cache_dir / f"{session_name}_{sig}_landmarks.npz"
    if cache_path.exists():
        data = np.load(cache_path, allow_pickle=True)
        hands_by_f: Dict[int, List[Tuple[str, np.ndarray]]] = {}
        for fi, hl, lm in zip(data["frame_idx"], data["hand_label"], data["landmarks_21"]):
            hands_by_f.setdefault(int(fi), []).append((str(hl), lm.astype(np.float32)))
        return hands_by_f

    if not hand_task_path.exists():
        raise FileNotFoundError(f"Missing MediaPipe HandLandmarker model: {hand_task_path}")

    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    t0 = time.perf_counter()
    vid_opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(hand_task_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )
    img_opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(hand_task_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )
    vid_lm = vision.HandLandmarker.create_from_options(vid_opts)
    img_lm = vision.HandLandmarker.create_from_options(img_opts)

    cap = cv2.VideoCapture(str(video_path))
    frame_indices: List[int] = []
    hand_labels: List[str] = []
    landmarks_list: List[np.ndarray] = []

    f_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = vid_lm.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), f_idx * 40 + 1
        )
        if not res.hand_landmarks:
            pad_x, pad_y = int(round(w * 0.14)), int(round(h * 0.14))
            padded = cv2.copyMakeBorder(frame, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
            res_p = img_lm.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(padded, cv2.COLOR_BGR2RGB))
            )
            if res_p.hand_landmarks:
                ph, pw = padded.shape[:2]
                for hi, lms in enumerate(res_p.hand_landmarks):
                    pts = np.array([[lm.x * pw - pad_x, lm.y * ph - pad_y] for lm in lms], dtype=np.float32)
                    lbl = res_p.handedness[hi][0].category_name if hi < len(res_p.handedness) else "Right"
                    frame_indices.append(f_idx)
                    hand_labels.append(lbl)
                    landmarks_list.append(pts)
        else:
            for hi, lms in enumerate(res.hand_landmarks):
                pts = np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float32)
                lbl = res.handedness[hi][0].category_name if hi < len(res.handedness) else "Right"
                frame_indices.append(f_idx)
                hand_labels.append(lbl)
                landmarks_list.append(pts)
        f_idx += 1

    cap.release()
    vid_lm.close()
    img_lm.close()

    lms_arr = np.stack(landmarks_list, axis=0) if landmarks_list else np.zeros((0, 21, 2), dtype=np.float32)
    np.savez_compressed(
        cache_path,
        frame_idx=np.array(frame_indices, dtype=np.int32),
        hand_label=np.array(hand_labels, dtype=object),
        landmarks_21=lms_arr,
    )
    print(
        f"[Landmarks] {session_name}: {f_idx} frames -> {len(landmarks_list)} hand detections "
        f"in {time.perf_counter() - t0:.1f}s (cached)"
    )

    hands_by_f = {}
    for fi, hl, lm in zip(frame_indices, hand_labels, landmarks_list):
        hands_by_f.setdefault(int(fi), []).append((str(hl), lm.astype(np.float32)))
    return hands_by_f


def _pick_hand_idx(hands: Sequence[Tuple[str, np.ndarray]], target_label: str) -> int:
    if len(hands) == 1:
        return 0
    t_low = target_label.strip().lower()
    for idx, (hl, _) in enumerate(hands):
        if hl.strip().lower() == t_low:
            return idx
    return 0


def _compute_finger_scale_px(lm: np.ndarray, fnum: int) -> float:
    mcp_i, pip_i, dip_i, tip_i = FINGER_LANDMARK_INDICES[fnum]
    d_td = float(np.linalg.norm(lm[tip_i] - lm[dip_i]))
    d_dp = float(np.linalg.norm(lm[dip_i] - lm[pip_i]))
    d_pm = float(np.linalg.norm(lm[pip_i] - lm[mcp_i]))
    return max(d_td, 0.55 * d_dp, 0.32 * d_pm, 8.0)


def _key_quad_from_corners(corners_px: Any, midi: Optional[int]) -> Optional[np.ndarray]:
    if corners_px is None or midi is None or int(midi) not in _CANON_KEY_QUADS:
        return None
    c = np.asarray(corners_px, dtype=np.float32)
    if c.shape != (4, 2) or not np.all(np.isfinite(c)):
        return None
    H = cv2.getPerspectiveTransform(_CANON_NORM_CORNERS, c)
    q_norm = _CANON_KEY_QUADS[int(midi)].reshape(-1, 1, 2)
    return cv2.perspectiveTransform(q_norm, H).reshape(4, 2).astype(np.float32)


def _build_session_sample_specs(
    session_name: str,
    session_dir: Path,
    hands_by_f: Dict[int, List[Tuple[str, np.ndarray]]],
    *,
    neg_stride: int = 2,
) -> List[Dict[str, Any]]:
    """Build clean touch (y=1) vs hover/glide (y=0) specs from `events.jsonl`."""
    events_path = session_dir / "events.jsonl"
    if not events_path.exists():
        return []

    events_by_f: Dict[int, Dict[str, Any]] = {}
    with events_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            events_by_f[int(ev.get("frame", len(events_by_f)))] = ev

    pressed_runs: Dict[Tuple[str, int], List[List[int]]] = defaultdict(list)
    pressed_set_by_hf: Dict[Tuple[str, int], Set[int]] = defaultdict(set)
    pressed_midi_by_hff: Dict[Tuple[str, int, int], Optional[int]] = {}

    for fi in sorted(events_by_f.keys()):
        ev = events_by_f[fi]
        if str(ev.get("page_status", "SEARCHING")) in ("SEARCHING", "HOLD"):
            continue
        for fg in ev.get("fingers") or []:
            hl = str(fg.get("hand", "Right"))
            fn = int(fg.get("num", 2))
            if fn not in FINGER_LANDMARK_INDICES:
                continue
            midi_val = fg.get("midi")
            if bool(fg.get("pressed", False)) and (fg.get("key") is not None or midi_val is not None):
                key_hf = (hl, fn)
                pressed_set_by_hf[key_hf].add(fi)
                pressed_midi_by_hff[(hl, fn, fi)] = int(midi_val) if midi_val is not None else None
                runs = pressed_runs[key_hf]
                if runs and fi <= runs[-1][-1] + 2:
                    runs[-1].append(fi)
                else:
                    runs.append([fi])

    specs: List[Dict[str, Any]] = []
    seen_keys: Set[Tuple[int, int, int]] = set()

    # 1. Sustained positive touches (len >= 2; skip very first/last edge frame if len >= 4)
    for (hl, fn), runs in pressed_runs.items():
        for run in runs:
            if len(run) < 2:
                continue
            chosen = run[1:-1] if len(run) >= 4 else run
            for fi in chosen:
                if fi not in hands_by_f:
                    continue
                hi = _pick_hand_idx(hands_by_f[fi], hl)
                k = (fi, hi, fn)
                if k in seen_keys:
                    continue
                seen_keys.add(k)
                ev = events_by_f[fi]
                specs.append(
                    {
                        "session": session_name,
                        "frame": fi,
                        "hand_idx": hi,
                        "fnum": fn,
                        "y": 1,
                        "midi": pressed_midi_by_hff.get((hl, fn, fi)),
                        "corners_px": ev.get("corners_px"),
                        "weight": 1.0,
                        "is_hover_trap": False,
                    }
                )

    # 2. Clean negative hovers / glides (>= 3 frames away from any pressed frame for same finger)
    for fi in sorted(events_by_f.keys()):
        if fi not in hands_by_f or (fi % max(1, neg_stride) != 0):
            continue
        ev = events_by_f[fi]
        st = str(ev.get("page_status", ""))
        if st in ("SEARCHING", "HOLD"):
            continue
        fingers = ev.get("fingers") or []
        for fg in fingers:
            hl = str(fg.get("hand", "Right"))
            fn = int(fg.get("num", 2))
            if fn not in FINGER_LANDMARK_INDICES:
                continue
            prob = float(fg.get("prob", 0.0))
            if bool(fg.get("pressed", False)) or prob >= 0.30:
                continue
            pset = pressed_set_by_hf.get((hl, fn), set())
            if any((fi + d) in pset for d in range(-3, 4)):
                continue
            hi = _pick_hand_idx(hands_by_f[fi], hl)
            k = (fi, hi, fn)
            if k in seen_keys:
                continue
            seen_keys.add(k)
            # Prioritize fingers positioned directly over keys (harder hover traps!)
            has_key = fg.get("key") is not None or fg.get("midi") is not None
            specs.append(
                {
                    "session": session_name,
                    "frame": fi,
                    "hand_idx": hi,
                    "fnum": fn,
                    "y": 0,
                    "midi": int(fg["midi"]) if fg.get("midi") is not None else None,
                    "corners_px": ev.get("corners_px"),
                    "weight": 1.25 if has_key else 0.75,
                    "is_hover_trap": bool(has_key),
                }
            )

    return specs


def extract_dataset_split(
    recordings_dir: Path,
    session_names: Sequence[str],
    cache_dir: Path,
    *,
    split_tag: str,
    bend_modes: Sequence[str] = ("none",),
    neg_stride: int = 2,
    max_neg_ratio: float = 4.5,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Extract & cache `(crops, phys, masks, y, weights, is_bent)` for given sessions."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key_str = f"{split_tag}:{'_'.join(session_names)}:{'_'.join(bend_modes)}:ns{neg_stride}:r{max_neg_ratio}:v2"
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

    crops_list: List[np.ndarray] = []
    phys_list: List[np.ndarray] = []
    masks_list: List[np.ndarray] = []
    y_list: List[int] = []
    w_list: List[float] = []
    bent_list: List[int] = []

    for sname in session_names:
        sdir = recordings_dir / sname
        vpath = sdir / "raw_cam.mp4"
        if not vpath.exists():
            print(f"[Dataset:{split_tag}] WARNING: missing {vpath}, skipping")
            continue
        hands_by_f = extract_or_load_session_landmarks(sname, vpath, cache_dir)
        specs = _build_session_sample_specs(sname, sdir, hands_by_f, neg_stride=neg_stride)
        if not specs:
            continue

        pos_specs = [s for s in specs if s["y"] == 1]
        neg_specs = [s for s in specs if s["y"] == 0]
        if max_neg_ratio > 0 and len(pos_specs) > 0:
            max_neg = int(round(len(pos_specs) * max_neg_ratio))
            if len(neg_specs) > max_neg:
                # Keep all hard hover-traps first, subsample easy off-key negatives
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

        max_f = max(by_frame.keys())
        cap = cv2.VideoCapture(str(vpath))
        fi = 0
        while fi <= max_f:
            ok, frame = cap.read()
            if not ok:
                break
            f_specs = by_frame.get(fi)
            if f_specs:
                h, w = frame.shape[:2]
                for bm in bend_modes:
                    if bm == "none":
                        work_frame = frame
                        is_bent = 0
                    else:
                        work_frame = apply_paper_bend_warp(frame, bm, strength=1.0)
                        is_bent = 1

                    for sp in f_specs:
                        hi = int(sp["hand_idx"])
                        fn = int(sp["fnum"])
                        lm = hands_by_f[fi][hi][1]
                        _, _, dip_i, tip_i = FINGER_LANDMARK_INDICES[fn]
                        s_px = _compute_finger_scale_px(lm, fn)
                        tip = lm[tip_i].copy()
                        dip = lm[dip_i].copy()
                        kq = _key_quad_from_corners(sp["corners_px"], sp["midi"])

                        if bm != "none":
                            pts = np.stack([tip, dip], axis=0)
                            pts_w = warp_points_forward(pts, w, h, bm, strength=1.0)
                            tip, dip = pts_w[0], pts_w[1]
                            if kq is not None:
                                kq = warp_points_forward(kq, w, h, bm, strength=1.0)

                        # Occasionally drop key_quad_px during training so inference works with or without it
                        use_kq = kq if (split_tag != "train" or rng.random() > 0.25) else None
                        crop, phys, pmask = extract_bent_contact_shadow_crop(
                            work_frame,
                            tip_px=tip,
                            dip_px=dip,
                            key_quad_px=use_kq,
                            finger_scale_px=s_px,
                        )
                        y_val = int(sp["y"])
                        # Target shadow mask is active ONLY on real contacts (zeros on hover/non-contact!)
                        target_mask = pmask if y_val == 1 else np.zeros_like(pmask)

                        crops_list.append(crop)
                        phys_list.append(phys)
                        masks_list.append(target_mask)
                        y_list.append(y_val)
                        w_list.append(float(sp["weight"]))
                        bent_list.append(is_bent)
            fi += 1
        cap.release()

    out = {
        "crops": np.stack(crops_list, axis=0).astype(np.float32),
        "phys": np.stack(phys_list, axis=0).astype(np.float32),
        "masks": np.stack(masks_list, axis=0).astype(np.float32),
        "y": np.array(y_list, dtype=np.float32),
        "weights": np.array(w_list, dtype=np.float32),
        "is_bent": np.array(bent_list, dtype=np.int32),
    }
    np.savez_compressed(cache_file, **out)
    print(
        f"[Dataset:{split_tag}] Extracted N={len(out['y'])} "
        f"(pos={int(out['y'].sum())}, neg={int((out['y'] == 0).sum())}) "
        f"in {time.perf_counter() - t0:.1f}s"
    )
    return out


# ---------------------------------------------------------------------------
# TensorFlow Metal GPU Pipeline, Physics Augmentations & BentContactShadowNet
# ---------------------------------------------------------------------------
def _make_tf_spatial_grids(tf: Any) -> Dict[str, Any]:
    xs = np.linspace(-1.0, 1.0, CROP_SIZE, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, CROP_SIZE, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    # Contact crescent directly at/distal to fingertip pad (u=0, v=-0.22 in canon -> y ~ -0.15)
    core_canon = np.exp(-((xx / 0.24) ** 2 + ((yy + 0.08) / 0.18) ** 2)).astype(np.float32)
    core_zoom = np.exp(-((xx / 0.42) ** 2 + ((yy - 0.10) / 0.30) ** 2)).astype(np.float32)
    seam_ring_zoom = np.exp(-((np.sqrt(xx * xx + (yy - 0.10) ** 2) - 0.34) / 0.14) ** 2).astype(np.float32)
    return {
        "xx": tf.constant(xx, dtype=tf.float32),
        "yy": tf.constant(yy, dtype=tf.float32),
        "xx2": tf.constant(xx * xx, dtype=tf.float32),
        "xy": tf.constant(xx * yy, dtype=tf.float32),
        "yy2": tf.constant(yy * yy, dtype=tf.float32),
        "core_canon": tf.constant(core_canon, dtype=tf.float32),
        "core_zoom": tf.constant(core_zoom, dtype=tf.float32),
        "seam_ring_zoom": tf.constant(seam_ring_zoom, dtype=tf.float32),
    }


def build_augmented_dataset(
    tf: Any,
    data: Dict[str, np.ndarray],
    *,
    batch_size: int = 128,
    training: bool = True,
) -> Any:
    """Create batch-vectorized `tf.data.Dataset` with bent-paper & contact-shadow physics augmentations."""
    crops = data["crops"]
    phys = data["phys"]
    masks = data["masks"]
    y = data["y"][:, None]  # (N, 1)
    weights = data["weights"].copy()

    if training:
        # Class-balance positive vs negative total weight
        pos_mask = data["y"] > 0.5
        neg_mask = ~pos_mask
        n_pos = max(float(np.sum(weights[pos_mask])), 1.0)
        n_neg = max(float(np.sum(weights[neg_mask])), 1.0)
        weights[pos_mask] *= (n_pos + n_neg) / (2.0 * n_pos)
        weights[neg_mask] *= (n_pos + n_neg) / (2.0 * n_neg)

    ds = tf.data.Dataset.from_tensor_slices(
        (
            {"crop": crops, "phys": phys},
            {"contact_logit": y, "shadow_mask": masks},
            {"contact_logit": weights, "shadow_mask": weights},
        )
    )
    if not training:
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    grids = _make_tf_spatial_grids(tf)
    xx = grids["xx"][None, :, :]  # (1, 64, 64)
    yy = grids["yy"][None, :, :]
    xx2 = grids["xx2"][None, :, :]
    xy = grids["xy"][None, :, :]
    yy2 = grids["yy2"][None, :, :]
    core_c = grids["core_canon"][None, :, :]
    core_z_tpl = grids["core_zoom"][None, :, :]
    seam_ring_z = grids["seam_ring_zoom"][None, :, :]

    @tf.function
    def _augment_batch(inputs: Dict[str, Any], targets: Dict[str, Any], sample_w: Dict[str, Any]):
        crop = inputs["crop"]  # (B, 64, 64, 8)
        p = inputs["phys"]  # (B, 6)
        y_lbl = targets["contact_logit"]  # (B, 1)
        m_tgt = targets["shadow_mask"]  # (B, 16, 16, 1)
        B = tf.shape(crop)[0]

        # 1. Vectorized horizontal mirror (50%)
        do_flip = tf.random.uniform([B, 1, 1, 1]) < 0.5
        crop = tf.where(do_flip, tf.reverse(crop, axis=[2]), crop)
        m_tgt = tf.where(do_flip, tf.reverse(m_tgt, axis=[2]), m_tgt)

        rgb = crop[:, :, :, 0:3]
        sh_op = crop[:, :, :, 3]
        pen_sh = crop[:, :, :, 4]
        core_z = crop[:, :, :, 5]
        seam_g = crop[:, :, :, 6]
        geom = crop[:, :, :, 7]

        # 2. Vectorized curved 2nd-order bent-paper residual lighting ramp (65%)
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

        # 3. Vectorized dark-room exposure (0.25x - 1.4x) + ISO shot/read noise (70%)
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

        # 4. Vectorized synthetic hard-negative hover shadows on negatives (45% of negatives):
        #    Strong cast shadow shifted 4-10 px away with a bright air gap at the 0mm seam!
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

        # 5. Vectorized synthetic 0mm sharp contact-shadow reinforcement on positives (35% of positives)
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

        # Mild physics jitter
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

    ds = ds.shuffle(min(len(crops), 4096), reshuffle_each_iteration=True)
    ds = ds.batch(batch_size, drop_remainder=False)
    ds = ds.map(_augment_batch, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


def _ds_block(
    layers: Any,
    x: Any,
    out_ch: int,
    *,
    stride: int = 1,
    expand: int = 2,
    name: str = "blk",
) -> Any:
    """Lightweight MobileNetV2-style inverted residual block (TFLite INT8 & Metal GPU friendly)."""
    in_ch = int(x.shape[-1])
    mid_ch = max(in_ch * expand, out_ch)
    shortcut = x

    if expand > 1:
        x = layers.Conv2D(mid_ch, 1, padding="same", use_bias=False, name=f"{name}_exp")(x)
        x = layers.BatchNormalization(name=f"{name}_exp_bn")(x)
        x = layers.ReLU(6.0, name=f"{name}_exp_act")(x)

    x = layers.DepthwiseConv2D(3, strides=stride, padding="same", use_bias=False, name=f"{name}_dw")(x)
    x = layers.BatchNormalization(name=f"{name}_dw_bn")(x)
    x = layers.ReLU(6.0, name=f"{name}_dw_act")(x)

    x = layers.Conv2D(out_ch, 1, padding="same", use_bias=False, name=f"{name}_pw")(x)
    x = layers.BatchNormalization(name=f"{name}_pw_bn")(x)

    if stride == 1 and in_ch == out_ch:
        x = layers.Add(name=f"{name}_add")([shortcut, x])
    return x


def build_bent_contact_shadow_net(tf: Any) -> Any:
    """Build `BentContactShadowNet` (~160K params, dual-head contact_logit + shadow_mask)."""
    layers = tf.keras.layers

    crop_in = tf.keras.Input(shape=(CROP_SIZE, CROP_SIZE, CROP_CHANNELS), dtype="float32", name="crop")
    phys_in = tf.keras.Input(shape=(PHYS_DIM,), dtype="float32", name="phys")

    # Stem: 64x64x8 -> 32x32x24
    x = layers.Conv2D(24, 3, strides=2, padding="same", use_bias=False, name="stem_conv")(crop_in)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.ReLU(6.0, name="stem_act")(x)

    # Stage 1: 32x32x24 -> 16x16x48 (aligned 1:1 with 16x16 shadow mask head)
    x = _ds_block(layers, x, 48, stride=2, expand=2, name="s1_down")
    f16 = _ds_block(layers, x, 48, stride=1, expand=2, name="s1_res")

    # Stage 2: 16x16x48 -> 8x8x80
    x = _ds_block(layers, f16, 80, stride=2, expand=2, name="s2_down")
    f8 = _ds_block(layers, x, 80, stride=1, expand=2, name="s2_res")

    # Stage 3: 8x8x80 -> 4x4x128
    x = _ds_block(layers, f8, 128, stride=2, expand=2, name="s3_down")
    f4 = _ds_block(layers, x, 128, stride=1, expand=2, name="s3_res")

    # Auxiliary Head 2: 16x16x1 soft contact-shadow segmentation mask (FPN fuse f16 + upsampled f8)
    f8_up = layers.Conv2D(32, 1, padding="same", use_bias=False, name="mask_f8_proj")(f8)
    f8_up = layers.BatchNormalization(name="mask_f8_bn")(f8_up)
    f8_up = layers.ReLU(6.0, name="mask_f8_act")(f8_up)
    f8_up = layers.UpSampling2D(size=(2, 2), interpolation="nearest", name="mask_f8_up")(f8_up)

    m_feat = layers.Concatenate(name="mask_fuse")([f16, f8_up])  # (16, 16, 80)
    m_feat = layers.DepthwiseConv2D(3, padding="same", use_bias=False, name="mask_dw")(m_feat)
    m_feat = layers.BatchNormalization(name="mask_dw_bn")(m_feat)
    m_feat = layers.ReLU(6.0, name="mask_dw_act")(m_feat)
    m_feat = layers.Conv2D(32, 1, padding="same", use_bias=False, name="mask_pw")(m_feat)
    m_feat = layers.BatchNormalization(name="mask_pw_bn")(m_feat)
    m_feat = layers.ReLU(6.0, name="mask_pw_act")(m_feat)
    shadow_mask = layers.Conv2D(1, 1, padding="same", activation="sigmoid", name="shadow_mask")(m_feat)

    # Primary Head 1: contact_logit (1,) fusing visual backbone + physics vector + shadow_mask summary
    vis_avg = layers.GlobalAveragePooling2D(name="vis_gap")(f4)
    vis_max = layers.GlobalMaxPooling2D(name="vis_gmp")(f4)
    vis = layers.Concatenate(name="vis_pool")([vis_avg, vis_max])  # (256,)
    vis = layers.Dropout(0.25, name="vis_drop")(vis)
    vis = layers.Dense(64, activation="relu", name="vis_fc")(vis)

    ph = layers.Dense(24, activation="relu", name="phys_fc1")(phys_in)
    ph = layers.Dense(24, activation="relu", name="phys_fc2")(ph)

    m_avg = layers.GlobalAveragePooling2D(name="mask_gap")(shadow_mask)
    m_max = layers.GlobalMaxPooling2D(name="mask_gmp")(shadow_mask)

    fused = layers.Concatenate(name="head_fuse")([vis, ph, m_avg, m_max])
    fused = layers.Dense(48, activation="relu", name="head_fc")(fused)
    fused = layers.Dropout(0.20, name="head_drop")(fused)
    contact_logit = layers.Dense(1, activation=None, name="contact_logit")(fused)

    return tf.keras.Model(
        inputs={"crop": crop_in, "phys": phys_in},
        outputs={"contact_logit": contact_logit, "shadow_mask": shadow_mask},
        name="BentContactShadowNet",
    )


# ---------------------------------------------------------------------------
# Metrics, Calibration & LiteRT Export
# ---------------------------------------------------------------------------
def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_c))


def compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = (np.asarray(y_true).ravel() > 0.5).astype(np.int32)
    s = np.asarray(scores, dtype=np.float64).ravel()
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s)
    y_sorted = y[order]
    s_sorted = s[order]
    # Average ranks for ties
    ranks = np.empty(len(s_sorted), dtype=np.float64)
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[i:j] = avg_r
        i = j
    rank_sum_pos = float(np.sum(ranks[y_sorted == 1]))
    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y = (np.asarray(y_true).ravel() > 0.5)
    p = np.asarray(probs, dtype=np.float64).ravel()
    pred = p >= threshold
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & (~y)))
    tn = int(np.sum((~pred) & (~y)))
    fn = int(np.sum((~pred) & y))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-9)
    fpr = fp / max(fp + tn, 1)
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    return {
        "auroc": compute_auroc(y, p),
        "f1": float(f1),
        "precision": float(prec),
        "recall": float(rec),
        "hover_fpr": float(fpr),
        "accuracy": float(acc),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def fit_temperature_and_threshold(
    val_logits: np.ndarray,
    val_y: np.ndarray,
) -> Tuple[float, float, float, Dict[str, float]]:
    """Fit post-hoc Platt calibration `(T, logit_bias)` (min NLL) and optimal F1 / low-hover-FPR threshold."""
    logits = np.asarray(val_logits, dtype=np.float64).ravel()
    y = (np.asarray(val_y).ravel() > 0.5).astype(np.float64)

    # 1. 2D grid search for (temperature T, logit_bias b) minimizing NLL on exported LiteRT logits
    best_T = 1.0
    best_bias = 0.0
    best_nll = float("inf")
    for T in np.linspace(0.45, 2.8, 48):
        for bias in np.linspace(-4.0, 2.0, 121):
            probs = np.clip(_sigmoid((logits + bias) / T), 1e-6, 1.0 - 1e-6)
            nll = -float(np.mean(y * np.log(probs) + (1.0 - y) * np.log(1.0 - probs)))
            if nll < best_nll:
                best_nll = nll
                best_T = float(T)
                best_bias = float(bias)

    cal_probs = _sigmoid((logits + best_bias) / best_T)

    # 2. Threshold sweep balancing high F1 and low Hover FPR
    best_thr = 0.5
    best_obj = -1.0
    best_metrics = compute_binary_metrics(y, cal_probs, 0.5)
    for thr in np.linspace(0.30, 0.75, 91):
        m = compute_binary_metrics(y, cal_probs, float(thr))
        obj = m["f1"] - 0.30 * max(0.0, m["hover_fpr"] - 0.04)
        if obj > best_obj:
            best_obj = obj
            best_thr = float(thr)
            best_metrics = m

    return best_T, best_bias, best_thr, best_metrics


def _eval_exported_tflite(
    tf: Any,
    model_path: Path,
    crops: np.ndarray,
    phys: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run exported TFLite FlatBuffer on CPU to get exact production logits & shadow masks."""
    try:
        from ai_edge_litert.interpreter import Interpreter as _Interp  # type: ignore
    except Exception:
        _Interp = tf.lite.Interpreter
    interp = _Interp(model_path=str(model_path))
    interp.allocate_tensors()
    in_d = interp.get_input_details()
    out_d = interp.get_output_details()
    crop_idx = [d["index"] for d in in_d if len(d["shape"]) == 4][0]
    phys_idx = [d["index"] for d in in_d if len(d["shape"]) == 2][0]
    logit_idx = [d["index"] for d in out_d if int(np.prod(d["shape"])) == 1][0]
    mask_idx = [d["index"] for d in out_d if int(np.prod(d["shape"])) == MASK_SIZE * MASK_SIZE][0]

    n = len(crops)
    logits = np.empty(n, dtype=np.float32)
    masks = np.empty((n, MASK_SIZE, MASK_SIZE, 1), dtype=np.float32)
    for i in range(n):
        interp.set_tensor(crop_idx, crops[i : i + 1].astype(np.float32))
        interp.set_tensor(phys_idx, phys[i : i + 1].astype(np.float32))
        interp.invoke()
        logits[i] = float(np.asarray(interp.get_tensor(logit_idx)).ravel()[0])
        masks[i] = np.asarray(interp.get_tensor(mask_idx), dtype=np.float32).reshape(MASK_SIZE, MASK_SIZE, 1)
    return logits, masks


def export_tflite_models(
    tf: Any,
    model: Any,
    rep_crops: np.ndarray,
    rep_phys: np.ndarray,
    fp32_path: Path,
    int8_path: Path,
) -> Dict[str, Any]:
    """Export both FP32 and full-INT8 TFLite FlatBuffers via Keras SavedModel (freezes all variables)."""
    fp32_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="bent_shadow_sm_") as tmp_dir:
        sm_dir = str(Path(tmp_dir) / "saved_model")
        # Keras 3 official export freezes BatchNorm/Dense variables cleanly into SavedModel constants
        model.export(sm_dir)

        # 1. FP32 TFLite
        conv_fp32 = tf.lite.TFLiteConverter.from_saved_model(sm_dir)
        tflite_fp32 = conv_fp32.convert()
        fp32_path.write_bytes(tflite_fp32)

        # 2. Full INT8 Quantized TFLite (float32 I/O + int8 internal weights & activations)
        n_rep = min(220, len(rep_crops))
        rng = np.random.default_rng(123)
        rep_idx = rng.choice(len(rep_crops), size=n_rep, replace=False)

        def _rep_gen():
            for i in rep_idx:
                yield {
                    "crop": rep_crops[i : i + 1].astype(np.float32),
                    "phys": rep_phys[i : i + 1].astype(np.float32),
                }

        conv_int8 = tf.lite.TFLiteConverter.from_saved_model(sm_dir)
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
            conv_fb = tf.lite.TFLiteConverter.from_saved_model(sm_dir)
            conv_fb.optimizations = [tf.lite.Optimize.DEFAULT]
            tflite_int8 = conv_fb.convert()
            int8_mode = "dynamic_range_int8"
        int8_path.write_bytes(tflite_int8)

    # Verify BOTH exported FlatBuffers execute cleanly with zero errors
    interp = tf.lite.Interpreter(model_path=str(fp32_path))
    interp.allocate_tensors()
    in_det = [
        {"name": d["name"], "shape": [int(x) for x in d["shape"]], "dtype": str(d["dtype"])}
        for d in interp.get_input_details()
    ]
    out_det = [
        {"name": d["name"], "shape": [int(x) for x in d["shape"]], "dtype": str(d["dtype"])}
        for d in interp.get_output_details()
    ]
    for d in interp.get_input_details():
        interp.set_tensor(d["index"], np.zeros(d["shape"], dtype=np.float32))
    interp.invoke()

    interp_q = tf.lite.Interpreter(model_path=str(int8_path))
    interp_q.allocate_tensors()
    for d in interp_q.get_input_details():
        interp_q.set_tensor(d["index"], np.zeros(d["shape"], dtype=np.float32))
    interp_q.invoke()

    return {
        "fp32_bytes": len(tflite_fp32),
        "int8_bytes": len(tflite_int8),
        "int8_quant_mode": int8_mode,
        "inputs": in_det,
        "outputs": out_det,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train BentContactShadowNet on Apple M4 Metal GPU")
    parser.add_argument("--recordings-dir", type=Path, default=DEFAULT_RECORDINGS_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "bent_contact_shadow_cache",
    )
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.8e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.perf_counter()

    # Configure TensorFlow + Apple M4 Metal GPU
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    tf.keras.utils.set_random_seed(args.seed)
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        device_str = "/GPU:0"
        device_label = "Apple M4 Metal GPU"
        for g in gpus:
            try:
                tf.config.experimental.set_memory_growth(g, True)
            except Exception:
                pass
    else:
        device_str = "/CPU:0"
        device_label = "CPU (Metal GPU unavailable)"

    print("=" * 72)
    print(f"[BentContactShadowNet] TensorFlow {tf.__version__} | Device: {device_label} ({device_str})")
    print(f"  Train sessions: {list(DEFAULT_TRAIN_SESSIONS)} (+ arch/crease bent warps)")
    print(f"  Val session   : {list(DEFAULT_VAL_SESSIONS)} (100% held-out, flat + arch-bent)")
    print("=" * 72)

    # 1. Extract & cache session-disjoint real datasets
    train_data = extract_dataset_split(
        args.recordings_dir,
        DEFAULT_TRAIN_SESSIONS,
        args.cache_dir,
        split_tag="train",
        bend_modes=("none", "arch", "crease"),
        neg_stride=2,
        max_neg_ratio=4.5,
        seed=args.seed,
    )
    val_flat = extract_dataset_split(
        args.recordings_dir,
        DEFAULT_VAL_SESSIONS,
        args.cache_dir,
        split_tag="val_flat",
        bend_modes=("none",),
        neg_stride=2,
        max_neg_ratio=0.0,  # Keep ALL clean negatives on held-out val for honest Hover FPR!
        seed=args.seed + 1,
    )
    val_arch = extract_dataset_split(
        args.recordings_dir,
        DEFAULT_VAL_SESSIONS,
        args.cache_dir,
        split_tag="val_arch",
        bend_modes=("arch",),
        neg_stride=2,
        max_neg_ratio=0.0,
        seed=args.seed + 2,
    )

    # Combined validation (flat + arch) for checkpoint selection & calibration
    val_all = {
        k: np.concatenate([val_flat[k], val_arch[k]], axis=0) for k in val_flat.keys()
    }

    # 2. Build tf.data pipelines & model on Apple M4 Metal GPU
    train_ds = build_augmented_dataset(tf, train_data, batch_size=args.batch_size, training=True)
    val_ds = build_augmented_dataset(tf, val_all, batch_size=args.batch_size, training=False)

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
        optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)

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

        # Single continuous model.fit() with a Metal-fast validation callback (avoids per-epoch graph rebuilds!)
        state: Dict[str, Any] = {"best_auroc": -1.0, "best_weights": None, "best_epoch": 0, "t_ep": time.perf_counter()}
        n_f = len(val_flat["y"])

        class _ValCallback(tf.keras.callbacks.Callback):
            def on_epoch_begin(self, epoch: int, logs: Any = None) -> None:
                state["t_ep"] = time.perf_counter()

            def on_epoch_end(self, epoch: int, logs: Any = None) -> None:
                ep = epoch + 1
                logs = logs or {}
                tr_loss = float(logs.get("loss", 0.0))
                tr_c_loss = float(logs.get("contact_logit_loss", 0.0))
                tr_m_loss = float(logs.get("shadow_mask_loss", 0.0))
                # Evaluate held-out 1815 (flat + arch)
                preds_all = self.model.predict(val_ds, verbose=0)
                v_logits = preds_all["contact_logit"].ravel()
                v_probs = _sigmoid(v_logits)
                m_all = compute_binary_metrics(val_all["y"], v_probs, threshold=0.5)
                auc_flat = compute_auroc(val_flat["y"], v_probs[:n_f])
                auc_arch = compute_auroc(val_arch["y"], v_probs[n_f:])
                dt_ep = time.perf_counter() - state["t_ep"]
                marker = ""
                if m_all["auroc"] > state["best_auroc"]:
                    state["best_auroc"] = m_all["auroc"]
                    state["best_weights"] = self.model.get_weights()
                    state["best_epoch"] = ep
                    marker = " *BEST*"
                if ep == 1 or ep % 2 == 0 or ep == args.epochs or marker:
                    print(
                        f"Epoch {ep:02d}/{args.epochs} ({dt_ep:4.2f}s) | "
                        f"loss={tr_loss:.4f} (cls={tr_c_loss:.4f}, msk={tr_m_loss:.4f}) | "
                        f"val_AUROC={m_all['auroc']:.4f} (flat={auc_flat:.4f}, arch={auc_arch:.4f}) | "
                        f"F1={m_all['f1']:.4f} | HoverFPR={m_all['hover_fpr']*100:.2f}%{marker}",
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

    # 3. Export FP32 & INT8 LiteRT models FIRST, then calibrate directly on exported CPU LiteRT logits!
    fp32_path = args.models_dir / "bent_contact_shadow.tflite"
    int8_path = args.models_dir / "bent_contact_shadow_int8.tflite"
    meta_path = args.models_dir / "bent_contact_shadow_meta.json"

    rep_crops = np.concatenate([train_data["crops"][:160], val_flat["crops"][:60]], axis=0)
    rep_phys = np.concatenate([train_data["phys"][:160], val_flat["phys"][:60]], axis=0)
    export_info = export_tflite_models(tf, model, rep_crops, rep_phys, fp32_path, int8_path)

    # 4. Post-export LiteRT Platt Calibration (T, logit_bias) & Threshold on Held-Out 1815
    val_logits_all, val_masks_all = _eval_exported_tflite(tf, fp32_path, val_all["crops"], val_all["phys"])
    val_logits_int8, _ = _eval_exported_tflite(tf, int8_path, val_all["crops"], val_all["phys"])
    n_f = len(val_flat["y"])

    temp_T, logit_bias, opt_thr, m_cal_all = fit_temperature_and_threshold(val_logits_all, val_all["y"])
    cal_probs_all = _sigmoid((val_logits_all + logit_bias) / temp_T)
    cal_probs_int8 = _sigmoid((val_logits_int8 + logit_bias) / temp_T)
    m_cal_flat = compute_binary_metrics(val_flat["y"], cal_probs_all[:n_f], opt_thr)
    m_cal_arch = compute_binary_metrics(val_arch["y"], cal_probs_all[n_f:], opt_thr)
    m_int8_flat = compute_binary_metrics(val_flat["y"], cal_probs_int8[:n_f], opt_thr)
    m_int8_arch = compute_binary_metrics(val_arch["y"], cal_probs_int8[n_f:], opt_thr)

    pos_mask_peak = float(np.mean(np.max(val_masks_all[val_all["y"] > 0.5], axis=(1, 2, 3))))
    neg_mask_peak = float(np.mean(np.max(val_masks_all[val_all["y"] <= 0.5], axis=(1, 2, 3))))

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
    print(f"  Shadow mask peak        : touch={pos_mask_peak:.3f} vs hover={neg_mask_peak:.3f}")
    print("-" * 72)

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
        "train_sessions": list(DEFAULT_TRAIN_SESSIONS),
        "val_sessions": list(DEFAULT_VAL_SESSIONS),
        "train_samples": int(len(train_data["y"])),
        "train_pos": int(train_data["y"].sum()),
        "train_neg": int((train_data["y"] == 0).sum()),
        "val_samples_flat": int(len(val_flat["y"])),
        "val_samples_arch": int(len(val_arch["y"])),
        "temperature": round(temp_T, 4),
        "logit_bias": round(logit_bias, 4),
        "threshold": round(opt_thr, 4),
        "channel_names": list(CHANNEL_NAMES),
        "phys_feature_names": list(PHYS_FEATURE_NAMES),
        "crop_shape": [CROP_SIZE, CROP_SIZE, CROP_CHANNELS],
        "phys_dim": PHYS_DIM,
        "shadow_mask_shape": [MASK_SIZE, MASK_SIZE, 1],
        "val_metrics": {
            "combined_flat_and_arch": {
                "auroc": round(m_cal_all["auroc"], 4),
                "f1": round(m_cal_all["f1"], 4),
                "precision": round(m_cal_all["precision"], 4),
                "recall": round(m_cal_all["recall"], 4),
                "hover_fpr": round(m_cal_all["hover_fpr"], 4),
                "accuracy": round(m_cal_all["accuracy"], 4),
            },
            "flat": {
                "auroc": round(m_cal_flat["auroc"], 4),
                "f1": round(m_cal_flat["f1"], 4),
                "precision": round(m_cal_flat["precision"], 4),
                "recall": round(m_cal_flat["recall"], 4),
                "hover_fpr": round(m_cal_flat["hover_fpr"], 4),
                "accuracy": round(m_cal_flat["accuracy"], 4),
            },
            "bent_arch": {
                "auroc": round(m_cal_arch["auroc"], 4),
                "f1": round(m_cal_arch["f1"], 4),
                "precision": round(m_cal_arch["precision"], 4),
                "recall": round(m_cal_arch["recall"], 4),
                "hover_fpr": round(m_cal_arch["hover_fpr"], 4),
                "accuracy": round(m_cal_arch["accuracy"], 4),
            },
            "shadow_mask_peak_touch": round(pos_mask_peak, 4),
            "shadow_mask_peak_hover": round(neg_mask_peak, 4),
        },
        "export": export_info,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(
        f"[Export] FP32={fp32_path.name} ({export_info['fp32_bytes']/1024:.1f} KiB) | "
        f"INT8={int8_path.name} ({export_info['int8_bytes']/1024:.1f} KiB, {export_info['int8_quant_mode']})"
    )
    print(f"[Export] Metadata written to {meta_path}")
    print(f"[Done] Total wall time: {time.perf_counter() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

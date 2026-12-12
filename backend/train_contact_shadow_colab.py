#!/usr/bin/env python3
"""Google Colab A100 GPU trainer for BentContactShadowNet on real_train_v80.npz.

Trains `BentContactShadowNet` (dual-head FP32 + full-INT8 LiteRT) using all 7 real
recorded sessions stored in `/content/drive/MyDrive/piano_v8/real_train_v80.npz`
with a strict session-disjoint train/validation split:
  - Train sessions (6):
      session_20261202_1504, session_20261202_1730, session_20261202_2013,
      session_20261205_2156_v414, session_20261206_1425_v51, session_blackkeys
      (+ arch/crease/wave bent-paper warped training copies)
  - Held-out Validation session (ZERO leakage):
      session_20261202_1815 (evaluated on BOTH flat and arch-bent frames)

Reuses the exact network architecture, physics augmentations, feature extractor,
post-export LiteRT Platt calibration, and FP32/INT8 export from
`backend/train_contact_shadow_metal.py` and `backend/contact_shadow_features.py`.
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
from backend.individual_key_tracker import BLACK_SPECS, build_canonical_key_quads_norm  # noqa: E402
from backend.train_contact_shadow_metal import (  # noqa: E402
    FINGER_LANDMARK_INDICES,
    _compute_finger_scale_px,
    _eval_exported_tflite,
    _sigmoid,
    build_augmented_dataset,
    build_bent_contact_shadow_net,
    compute_auroc,
    compute_binary_metrics,
    export_tflite_models,
    fit_temperature_and_threshold,
)

DEFAULT_NPZ_PATH = Path("/content/drive/MyDrive/piano_v8/real_train_v80.npz")
DEFAULT_HAND_TASK_PATH = Path("/content/hand_landmarker.task")
DEFAULT_LANDMARK_CACHE = Path("/content/drive/MyDrive/piano_v8/cache/real_v80_landmarks_3x.npz")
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

MODEL_VERSION = "BentContactShadowNet-v2.0-colab-a100"
UPSCALE_FACTOR = 3
PAD_FRAC = 0.18

_CANON_KEY_QUADS: Dict[int, np.ndarray] = build_canonical_key_quads_norm()
_BLACK_MIDIS: Set[int] = {int(s[0]) for s in BLACK_SPECS}
_WHITE_MIDIS: List[int] = [m for m in sorted(_CANON_KEY_QUADS.keys()) if m not in _BLACK_MIDIS]
_ORDERED_MIDIS: List[int] = [int(s[0]) for s in BLACK_SPECS] + _WHITE_MIDIS
_CANON_KEY_CENTERS: Dict[int, np.ndarray] = {
    m: np.mean(q, axis=0).astype(np.float32) for m, q in _CANON_KEY_QUADS.items()
}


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


def _decode_frame_bgr_3x(jb: np.ndarray, offs: np.ndarray, idx: int) -> np.ndarray:
    buf = jb[int(offs[idx]) : int(offs[idx + 1])]
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to decode JPEG frame {idx}")
    h, w = bgr.shape[:2]
    return cv2.resize(
        bgr,
        (w * UPSCALE_FACTOR, h * UPSCALE_FACTOR),
        interpolation=cv2.INTER_CUBIC,
    )


def _hit_key_norm(u: float, v: float) -> Optional[int]:
    """Hit-test normalized [0,1]^2 coordinate against canonical A4 keys (black keys first)."""
    pt = (float(u), float(v))
    for midi in _ORDERED_MIDIS:
        quad = _CANON_KEY_QUADS[midi]
        if cv2.pointPolygonTest(quad, pt, False) >= 0:
            return int(midi)
    return None


def extract_or_load_npz_landmarks(
    npz_data: Any,
    cache_path: Path,
    hand_task_path: Path,
) -> Tuple[Dict[int, List[Tuple[str, np.ndarray]]], Tuple[int, int]]:
    """Run MediaPipe HandLandmarker (3x upscaled + 18% padded IMAGE) over labeled frames."""
    offs = npz_data["frames_jpeg_offsets"]
    sample_bgr = _decode_frame_bgr_3x(npz_data["frames_jpeg_bytes"], offs, 0)
    h3, w3 = sample_bgr.shape[:2]

    if cache_path.exists():
        c = np.load(cache_path, allow_pickle=True)
        hands_by_f: Dict[int, List[Tuple[str, np.ndarray]]] = {}
        for fi, hl, lm in zip(c["frame_idx"], c["hand_label"], c["landmarks_21"]):
            hands_by_f.setdefault(int(fi), []).append((str(hl), lm.astype(np.float32)))
        print(f"[Landmarks] Loaded cached {cache_path}: {len(hands_by_f)} frames with hands")
        return hands_by_f, (w3, h3)

    if not hand_task_path.exists():
        raise FileNotFoundError(f"Missing MediaPipe HandLandmarker model: {hand_task_path}")

    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(hand_task_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.25,
        min_hand_presence_confidence=0.25,
    )
    lm_detector = vision.HandLandmarker.create_from_options(opts)

    labeled_mask = npz_data["labeled_mask"]
    session_idx = npz_data["session_idx"]
    session_names = [str(s) for s in npz_data["session_names"]]
    jb = npz_data["frames_jpeg_bytes"]

    frame_indices: List[int] = []
    hand_labels: List[str] = []
    landmarks_list: List[np.ndarray] = []

    labeled_total_by_s: Dict[str, int] = defaultdict(int)
    detected_by_s: Dict[str, int] = defaultdict(int)

    t0 = time.perf_counter()
    labeled_ids = np.where(labeled_mask > 0)[0]
    for k_i, idx in enumerate(labeled_ids):
        i = int(idx)
        sname = session_names[int(session_idx[i])]
        labeled_total_by_s[sname] += 1

        frame = _decode_frame_bgr_3x(jb, offs, i)
        fh, fw = frame.shape[:2]
        pad_x = int(round(fw * PAD_FRAC))
        pad_y = int(round(fh * PAD_FRAC))
        padded = cv2.copyMakeBorder(frame, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
        ph, pw = padded.shape[:2]
        rgb_pad = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        res = lm_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_pad))

        if res.hand_landmarks:
            detected_by_s[sname] += 1
            for hi, lms in enumerate(res.hand_landmarks):
                pts = np.array(
                    [[lm.x * pw - pad_x, lm.y * ph - pad_y] for lm in lms],
                    dtype=np.float32,
                )
                lbl = res.handedness[hi][0].category_name if hi < len(res.handedness) else "Right"
                frame_indices.append(i)
                hand_labels.append(lbl)
                landmarks_list.append(pts)

        if (k_i + 1) % 500 == 0 or (k_i + 1) == len(labeled_ids):
            print(
                f"[Landmarks] Processed {k_i + 1}/{len(labeled_ids)} labeled frames "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    lm_detector.close()

    tot_lab = sum(labeled_total_by_s.values())
    tot_det = sum(detected_by_s.values())
    print("-" * 72)
    print(f"[Landmarks] Coverage: {tot_det}/{tot_lab} ({tot_det / max(tot_lab, 1) * 100:.1f}%) labeled frames")
    for sname in session_names:
        lt = labeled_total_by_s[sname]
        dt = detected_by_s[sname]
        print(f"  {sname:28s}: {dt:4d}/{lt:4d} ({dt / max(lt, 1) * 100:5.1f}%)")
    print("-" * 72)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    lms_arr = np.stack(landmarks_list, axis=0) if landmarks_list else np.zeros((0, 21, 2), dtype=np.float32)
    np.savez_compressed(
        cache_path,
        frame_idx=np.array(frame_indices, dtype=np.int32),
        hand_label=np.array(hand_labels, dtype=object),
        landmarks_21=lms_arr,
    )

    hands_by_f: Dict[int, List[Tuple[str, np.ndarray]]] = {}
    for fi, hl, lm in zip(frame_indices, hand_labels, landmarks_list):
        hands_by_f.setdefault(int(fi), []).append((str(hl), lm.astype(np.float32)))
    return hands_by_f, (w3, h3)


def _build_npz_sample_specs(
    npz_data: Any,
    session_names_filter: Sequence[str],
    hands_by_f: Dict[int, List[Tuple[str, np.ndarray]]],
    frame_wh: Tuple[int, int],
) -> List[Dict[str, Any]]:
    """Build clean fingertip touch (y=1) vs hover/glide (y=0) specs from real_train_v80.npz."""
    w3, h3 = frame_wh
    target_set = set(session_names_filter)
    session_names = [str(s) for s in npz_data["session_names"]]
    session_idx = npz_data["session_idx"]
    labeled_mask = npz_data["labeled_mask"]
    pressed_vec = npz_data["pressed_keys_vec"]
    num_contacts = npz_data["num_contacts"]
    sample_weight = npz_data["sample_weight"]

    specs: List[Dict[str, Any]] = []
    n_frames = len(labeled_mask)

    for i in range(n_frames):
        if int(labeled_mask[i]) <= 0:
            continue
        sname = session_names[int(session_idx[i])]
        if sname not in target_set:
            continue
        hands = hands_by_f.get(i)
        if not hands:
            continue

        # Collect all detected fingertips inside the A4 sheet area
        tips: List[Dict[str, Any]] = []
        for hi, (_hl, lm) in enumerate(hands):
            for fnum, (_mcp_i, _pip_i, dip_i, tip_i) in FINGER_LANDMARK_INDICES.items():
                tip_px = lm[tip_i]
                dip_px = lm[dip_i]
                u = float(tip_px[0]) / float(w3)
                v = float(tip_px[1]) / float(h3)
                if not (-0.05 <= u <= 1.05 and -0.05 <= v <= 1.05):
                    continue
                s_px = _compute_finger_scale_px(lm, fnum)
                hit_midi = _hit_key_norm(u, v)
                tips.append(
                    {
                        "hand_idx": hi,
                        "fnum": fnum,
                        "tip_px": tip_px.copy(),
                        "dip_px": dip_px.copy(),
                        "s_px": float(s_px),
                        "u": u,
                        "v": v,
                        "hit_midi": hit_midi,
                    }
                )
        if not tips:
            continue

        pressed_midis = [53 + k for k in range(25) if float(pressed_vec[i, k]) > 0.5]
        nc = int(num_contacts[i])
        frame_w = max(1.0, float(sample_weight[i]))

        pos_indices: Set[int] = set()
        if pressed_midis and nc > 0:
            for m in pressed_midis:
                center = _CANON_KEY_CENTERS[m]
                best_ti: Optional[int] = None
                best_dist = float("inf")
                for ti, t in enumerate(tips):
                    if ti in pos_indices:
                        continue
                    dist = float(math.hypot(t["u"] - float(center[0]), t["v"] - float(center[1])))
                    if t["hit_midi"] == m or dist <= 0.045:
                        # Prefer direct polygon hits over near-miss distance
                        eff_dist = dist * (0.5 if t["hit_midi"] == m else 1.0)
                        if eff_dist < best_dist:
                            best_dist = eff_dist
                            best_ti = ti
                if best_ti is not None:
                    pos_indices.add(best_ti)
                    t = tips[best_ti]
                    specs.append(
                        {
                            "frame": i,
                            "session": sname,
                            "hand_idx": t["hand_idx"],
                            "fnum": t["fnum"],
                            "y": 1,
                            "midi": int(m),
                            "weight": frame_w,
                            "is_hover_trap": False,
                        }
                    )

        # Clean negative fingertips
        if nc == 0:
            for t in tips:
                on_key = t["hit_midi"] is not None
                specs.append(
                    {
                        "frame": i,
                        "session": sname,
                        "hand_idx": t["hand_idx"],
                        "fnum": t["fnum"],
                        "y": 0,
                        "midi": t["hit_midi"],
                        "weight": 1.35 if on_key else 0.80,
                        "is_hover_trap": bool(on_key),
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
                        "hand_idx": t["hand_idx"],
                        "fnum": t["fnum"],
                        "y": 0,
                        "midi": t["hit_midi"],
                        "weight": 1.15,
                        "is_hover_trap": bool(on_key),
                    }
                )

    return specs


def extract_npz_dataset_split(
    npz_data: Any,
    session_names: Sequence[str],
    hands_by_f: Dict[int, List[Tuple[str, np.ndarray]]],
    frame_wh: Tuple[int, int],
    cache_dir: Path,
    *,
    split_tag: str,
    bend_modes: Sequence[str] = ("none",),
    max_neg_ratio: float = 4.5,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Extract & cache `(crops, phys, masks, y, weights, is_bent)` from real_train_v80.npz."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key_str = f"npz:{split_tag}:{'_'.join(session_names)}:{'_'.join(bend_modes)}:r{max_neg_ratio}:v1"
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

    specs = _build_npz_sample_specs(npz_data, session_names, hands_by_f, frame_wh)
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

    for fi in sorted(by_frame.keys()):
        frame = _decode_frame_bgr_3x(jb, offs, fi)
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
                hi = int(sp["hand_idx"])
                fn = int(sp["fnum"])
                lm = hands_by_f[fi][hi][1]
                _, _, dip_i, tip_i = FINGER_LANDMARK_INDICES[fn]
                s_px = _compute_finger_scale_px(lm, fn)
                tip = lm[tip_i].copy()
                dip = lm[dip_i].copy()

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


def main() -> int:
    parser = argparse.ArgumentParser(description="Train BentContactShadowNet on Colab A100")
    parser.add_argument("--npz-path", type=Path, default=DEFAULT_NPZ_PATH)
    parser.add_argument("--hand-task-path", type=Path, default=DEFAULT_HAND_TASK_PATH)
    parser.add_argument("--landmark-cache", type=Path, default=DEFAULT_LANDMARK_CACHE)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--drive-out-dir", type=Path, default=DEFAULT_DRIVE_OUT_DIR)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "bent_contact_shadow_colab_cache",
    )
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.8e-3)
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
    print(f"[BentContactShadowNet] TensorFlow {tf.__version__} | Device: {device_label} ({device_str})")
    print(f"  NPZ dataset   : {args.npz_path}")
    print(f"  Train sessions: {list(DEFAULT_TRAIN_SESSIONS)} (+ arch/crease/wave warps)")
    print(f"  Val session   : {list(DEFAULT_VAL_SESSIONS)} (100% held-out, flat + arch-bent)")
    print("=" * 72)

    npz_data = np.load(args.npz_path, allow_pickle=True)
    hands_by_f, frame_wh = extract_or_load_npz_landmarks(
        npz_data, args.landmark_cache, args.hand_task_path
    )

    train_data = extract_npz_dataset_split(
        npz_data,
        DEFAULT_TRAIN_SESSIONS,
        hands_by_f,
        frame_wh,
        args.cache_dir,
        split_tag="train",
        bend_modes=("none", "arch", "crease", "wave"),
        max_neg_ratio=4.5,
        seed=args.seed,
    )
    val_flat = extract_npz_dataset_split(
        npz_data,
        DEFAULT_VAL_SESSIONS,
        hands_by_f,
        frame_wh,
        args.cache_dir,
        split_tag="val_flat",
        bend_modes=("none",),
        max_neg_ratio=0.0,
        seed=args.seed + 1,
    )
    val_arch = extract_npz_dataset_split(
        npz_data,
        DEFAULT_VAL_SESSIONS,
        hands_by_f,
        frame_wh,
        args.cache_dir,
        split_tag="val_arch",
        bend_modes=("arch",),
        max_neg_ratio=0.0,
        seed=args.seed + 2,
    )

    val_all = {
        k: np.concatenate([val_flat[k], val_arch[k]], axis=0) for k in val_flat.keys()
    }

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

        state: Dict[str, Any] = {
            "best_auroc": -1.0,
            "best_weights": None,
            "best_epoch": 0,
            "t_ep": time.perf_counter(),
        }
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

    fp32_path = args.models_dir / "bent_contact_shadow.tflite"
    int8_path = args.models_dir / "bent_contact_shadow_int8.tflite"
    meta_path = args.models_dir / "bent_contact_shadow_meta.json"

    rep_crops = np.concatenate([train_data["crops"][:160], val_flat["crops"][:60]], axis=0)
    rep_phys = np.concatenate([train_data["phys"][:160], val_flat["phys"][:60]], axis=0)
    export_info = export_tflite_models(tf, model, rep_crops, rep_phys, fp32_path, int8_path)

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

    def _round_metrics(m: Dict[str, float]) -> Dict[str, float]:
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
            "combined_flat_and_arch": _round_metrics(m_cal_all),
            "flat": _round_metrics(m_cal_flat),
            "bent_arch": _round_metrics(m_cal_arch),
            "int8_flat": _round_metrics(m_int8_flat),
            "int8_bent_arch": _round_metrics(m_int8_arch),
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

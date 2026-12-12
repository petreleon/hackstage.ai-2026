#!/usr/bin/env python3
"""LiteRT runtime detector for BentContactShadowNet (FP32 & INT8).

Provides:
  - `ContactShadowPrediction` dataclass
  - `BentContactShadowDetector` (loads `bent_contact_shadow.tflite` or
    `bent_contact_shadow_int8.tflite` via `ai_edge_litert`, with graceful
    fallback to `tf.lite.Interpreter`)
  - Built-in self-test (`python backend/contact_shadow_inference.py`) evaluating
    real held-out `session_20261202_1815` touch vs. hover frames on BOTH flat
    and synthetically bent (`apply_paper_bend_warp(frame, 'arch')`) video.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
for _p in (str(REPO_ROOT), str(BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backend.contact_shadow_features import (  # noqa: E402
    CROP_CHANNELS,
    CROP_SIZE,
    MASK_SIZE,
    PHYS_DIM,
    Point2D,
    extract_bent_contact_shadow_crop,
)

DEFAULT_MODELS_DIR = BACKEND_DIR / "models"
DEFAULT_FP32_MODEL = DEFAULT_MODELS_DIR / "bent_contact_shadow.tflite"
DEFAULT_INT8_MODEL = DEFAULT_MODELS_DIR / "bent_contact_shadow_int8.tflite"
DEFAULT_META_PATH = DEFAULT_MODELS_DIR / "bent_contact_shadow_meta.json"


@dataclass
class ContactShadowPrediction:
    """Per-fingertip bent-paper contact-shadow inference output."""

    prob: float
    raw_logit: float
    shadow_intensity: float
    penumbra_sharpness: float
    shadow_mask: np.ndarray  # (16, 16) float32 in [0, 1]
    latency_ms: float
    threshold: float = 0.5
    is_dark_key: bool = False


def _sigmoid_scalar(x: float) -> float:
    xf = float(x)
    if not math.isfinite(xf):
        return 1.0 if xf == float("inf") else 0.0
    xc = max(-30.0, min(30.0, xf))
    return 1.0 / (1.0 + math.exp(-xc))


def _safe_float(
    val: Any,
    default: float,
    lo: Optional[float] = None,
    hi: Optional[float] = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return default
    f = float(val)
    if not math.isfinite(f):
        return default
    if lo is not None and f < lo:
        return default
    if hi is not None and f > hi:
        return default
    return f


def _is_valid_point2d(pt: Any) -> bool:
    if pt is None:
        return False
    try:
        arr = np.asarray(pt, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return False
    return arr.size >= 2 and bool(np.all(np.isfinite(arr[:2])))


def _is_valid_frame_bgr(frame_bgr: Any) -> bool:
    if frame_bgr is None:
        return False
    try:
        arr = np.asarray(frame_bgr)
    except Exception:
        return False
    if arr.ndim != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0 or arr.shape[2] < 3:
        return False
    if not np.issubdtype(arr.dtype, np.number):
        return False
    if np.issubdtype(arr.dtype, np.floating) and not np.any(np.isfinite(arr)):
        return False
    return True


def _create_litert_interpreter(model_path: Path, num_threads: int = 2) -> Tuple[Any, str]:
    """Load TFLite model using `ai_edge_litert`, falling back to `tf.lite.Interpreter`."""
    try:
        from ai_edge_litert.interpreter import Interpreter as LiteRTInterpreter  # type: ignore

        try:
            interp = LiteRTInterpreter(model_path=str(model_path), num_threads=num_threads)
        except TypeError:
            interp = LiteRTInterpreter(model_path=str(model_path))
        interp.allocate_tensors()
        return interp, "ai_edge_litert"
    except Exception:
        pass

    import tensorflow as tf  # type: ignore

    interp = tf.lite.Interpreter(model_path=str(model_path), num_threads=num_threads)
    interp.allocate_tensors()
    return interp, "tf.lite"


class BentContactShadowDetector:
    """Fast CPU LiteRT detector for bent-paper fingertip contact shadows."""

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        *,
        int8: bool = False,
        meta_path: Optional[Union[str, Path]] = None,
        num_threads: int = 2,
    ) -> None:
        self.int8: bool = bool(int8)
        if model_path is not None:
            self.model_path = Path(model_path)
        else:
            self.model_path = DEFAULT_INT8_MODEL if self.int8 else DEFAULT_FP32_MODEL

        self.meta_path = Path(meta_path) if meta_path is not None else DEFAULT_META_PATH
        self._meta: Dict[str, Any] = {}
        if self.meta_path.exists():
            try:
                self._meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
            except Exception:
                self._meta = {}

        self.temperature: float = _safe_float(self._meta.get("temperature"), 1.0, 0.1, 10.0)
        self.logit_bias: float = _safe_float(self._meta.get("logit_bias"), 0.0)
        self.threshold: float = _safe_float(self._meta.get("threshold"), 0.5, 0.01, 0.99)
        self.dark_key_phys_threshold: float = _safe_float(
            self._meta.get("dark_key_phys_threshold"), 0.5, 0.0, 1.0
        )

        # Backwards-compatible per-key-type Platt calibration (falls back cleanly to global v2.2 params)
        self.temperature_white: float = _safe_float(
            self._meta.get("temperature_white"), self.temperature, 0.1, 10.0
        )
        self.logit_bias_white: float = _safe_float(
            self._meta.get("logit_bias_white"), self.logit_bias
        )
        self.threshold_white: float = _safe_float(
            self._meta.get("threshold_white"), self.threshold, 0.01, 0.99
        )
        self.temperature_black: float = _safe_float(
            self._meta.get("temperature_black"), self.temperature, 0.1, 10.0
        )
        self.logit_bias_black: float = _safe_float(
            self._meta.get("logit_bias_black"), self.logit_bias
        )
        self.threshold_black: float = _safe_float(
            self._meta.get("threshold_black"), self.threshold, 0.01, 0.99
        )

        raw_ver = self._meta.get("version")
        self.version: str = (
            raw_ver if isinstance(raw_ver, str) and len(raw_ver) > 0 else "BentContactShadowNet-v1.0"
        )

        if not self.model_path.exists():
            raise FileNotFoundError(f"Contact-shadow LiteRT model not found: {self.model_path}")

        self._interp, self.runtime = _create_litert_interpreter(self.model_path, num_threads=num_threads)
        self._in_details = self._interp.get_input_details()
        self._out_details = self._interp.get_output_details()

        # Bind inputs & outputs strictly by tensor shape so export ordering never breaks runtime
        self._crop_in_idx: int = -1
        self._phys_in_idx: int = -1
        for d in self._in_details:
            shp = tuple(int(v) for v in d["shape"])
            if len(shp) == 4 and shp[1:] == (CROP_SIZE, CROP_SIZE, CROP_CHANNELS):
                self._crop_in_idx = int(d["index"])
            elif len(shp) == 2 and shp[1] == PHYS_DIM:
                self._phys_in_idx = int(d["index"])
        if self._crop_in_idx < 0 or self._phys_in_idx < 0:
            raise RuntimeError(
                f"Unexpected input tensors in {self.model_path.name}: "
                f"{[(d['name'], list(d['shape'])) for d in self._in_details]}"
            )

        self._logit_out_idx: int = -1
        self._mask_out_idx: int = -1
        for d in self._out_details:
            shp = tuple(int(v) for v in d["shape"])
            n_elems = int(np.prod(shp))
            if n_elems == 1:
                self._logit_out_idx = int(d["index"])
            elif n_elems == MASK_SIZE * MASK_SIZE:
                self._mask_out_idx = int(d["index"])
        if self._logit_out_idx < 0:
            raise RuntimeError(
                f"Could not find scalar contact_logit output in {self.model_path.name}: "
                f"{[(d['name'], list(d['shape'])) for d in self._out_details]}"
            )

        self.is_loaded: bool = True

        # Pre-allocate batch-1 input buffers for zero-copy invoke
        self._crop_buf = np.zeros((1, CROP_SIZE, CROP_SIZE, CROP_CHANNELS), dtype=np.float32)
        self._phys_buf = np.zeros((1, PHYS_DIM), dtype=np.float32)

        # Warm up XNNPACK delegate once
        self._interp.set_tensor(self._crop_in_idx, self._crop_buf)
        self._interp.set_tensor(self._phys_in_idx, self._phys_buf)
        self._interp.invoke()

    def threshold_for_key(self, is_dark_key: Optional[bool] = None) -> float:
        """Return calibrated probability threshold for white (`False`), black (`True`), or global (`None`)."""
        if is_dark_key is None:
            return self.threshold
        return self.threshold_black if is_dark_key else self.threshold_white

    def calibration_for_key(self, is_dark_key: bool) -> Tuple[float, float, float]:
        """Return `(temperature, logit_bias, threshold)` for black (`True`) or white (`False`) keys."""
        if is_dark_key:
            return self.temperature_black, self.logit_bias_black, self.threshold_black
        return self.temperature_white, self.logit_bias_white, self.threshold_white

    def _invalid_prediction(self, t0: float) -> ContactShadowPrediction:
        return ContactShadowPrediction(
            prob=0.0,
            raw_logit=-10.0,
            shadow_intensity=0.0,
            penumbra_sharpness=0.0,
            shadow_mask=np.zeros((MASK_SIZE, MASK_SIZE), dtype=np.float32),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            threshold=self.threshold,
            is_dark_key=False,
        )

    def predict(
        self,
        frame_bgr: np.ndarray,
        tip_px: Point2D,
        dip_px: Optional[Point2D] = None,
        key_quad_px: Optional[np.ndarray] = None,
        finger_scale_px: Optional[float] = None,
    ) -> ContactShadowPrediction:
        """Run bent-paper contact-shadow feature extraction + LiteRT inference for one fingertip."""
        t0 = time.perf_counter()
        if (
            not _is_valid_frame_bgr(frame_bgr)
            or not _is_valid_point2d(tip_px)
            or (dip_px is not None and not _is_valid_point2d(dip_px))
        ):
            return self._invalid_prediction(t0)

        crop, phys, _pseudo = extract_bent_contact_shadow_crop(
            frame_bgr,
            tip_px=tip_px,
            dip_px=dip_px,
            key_quad_px=key_quad_px,
            finger_scale_px=finger_scale_px,
        )
        if not np.all(np.isfinite(crop)) or not np.all(np.isfinite(phys)):
            return self._invalid_prediction(t0)

        self._crop_buf[0] = crop
        self._phys_buf[0] = phys

        self._interp.set_tensor(self._crop_in_idx, self._crop_buf)
        self._interp.set_tensor(self._phys_in_idx, self._phys_buf)
        self._interp.invoke()

        raw_logit = float(np.asarray(self._interp.get_tensor(self._logit_out_idx)).ravel()[0])
        if not math.isfinite(raw_logit):
            raw_logit = -10.0

        dark_val = float(phys[5])
        is_dark_key = math.isfinite(dark_val) and (dark_val >= self.dark_key_phys_threshold)
        temp, bias, thr = self.calibration_for_key(is_dark_key)
        prob = _sigmoid_scalar((raw_logit + bias) / temp)

        if self._mask_out_idx >= 0:
            mask_raw = np.asarray(self._interp.get_tensor(self._mask_out_idx), dtype=np.float32)
            if not np.all(np.isfinite(mask_raw)):
                mask_raw = np.nan_to_num(mask_raw, nan=0.0, posinf=1.0, neginf=0.0)
            shadow_mask = np.clip(mask_raw.reshape(MASK_SIZE, MASK_SIZE), 0.0, 1.0)
            mask_peak = float(np.max(shadow_mask))
        else:
            shadow_mask = np.zeros((MASK_SIZE, MASK_SIZE), dtype=np.float32)
            mask_peak = 0.0

        # Blend physical core shadow opacity with learned contact-shadow heatmap activation
        c0 = float(phys[0])
        c1 = float(phys[1])
        core_opacity = float(np.clip(c0, 0.0, 1.0)) if math.isfinite(c0) else 0.0
        penumbra_sharpness = float(np.clip(c1, 0.0, 1.0)) if math.isfinite(c1) else 0.0
        shadow_intensity = float(np.clip(0.55 * mask_peak + 0.45 * core_opacity, 0.0, 1.0))

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ContactShadowPrediction(
            prob=prob,
            raw_logit=raw_logit,
            shadow_intensity=shadow_intensity,
            penumbra_sharpness=penumbra_sharpness,
            shadow_mask=shadow_mask,
            latency_ms=latency_ms,
            threshold=thr,
            is_dark_key=is_dark_key,
        )

    def model_info(self) -> Dict[str, Any]:
        """Return model metadata, runtime backend, and calibration stats."""
        return {
            "loaded": self.is_loaded,
            "version": self.version,
            "architecture": self._meta.get("architecture", "BentContactShadowNet"),
            "params": self._meta.get("params"),
            "device": self._meta.get("device", "Apple M4 Metal GPU"),
            "runtime": self.runtime,
            "quantization": "int8" if self.int8 else "fp32",
            "model_path": str(self.model_path),
            "temperature": self.temperature,
            "logit_bias": self.logit_bias,
            "threshold": self.threshold,
            "temperature_white": self.temperature_white,
            "logit_bias_white": self.logit_bias_white,
            "threshold_white": self.threshold_white,
            "temperature_black": self.temperature_black,
            "logit_bias_black": self.logit_bias_black,
            "threshold_black": self.threshold_black,
            "dark_key_phys_threshold": self.dark_key_phys_threshold,
            "val_metrics": self._meta.get("val_metrics", {}),
        }


# ---------------------------------------------------------------------------
# Self-Test on Real Held-Out session_20261202_1815 (Flat + Bent 'arch')
# ---------------------------------------------------------------------------
def _compute_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = (y_true > 0.5).astype(np.int32)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores)
    y_s = y[order]
    s_s = scores[order]
    ranks = np.empty(len(s_s), dtype=np.float64)
    i = 0
    while i < len(s_s):
        j = i + 1
        while j < len(s_s) and s_s[j] == s_s[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    return float(np.clip((np.sum(ranks[y_s == 1]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg), 0.0, 1.0))


def _verify_calibration_and_guards(det_fp32: BentContactShadowDetector, det_int8: Optional[BentContactShadowDetector]) -> bool:
    """Verify per-key white/black calibration metadata and NaN/empty-frame zero-prob guard."""
    for tag, det in [("FP32", det_fp32)] + ([("INT8", det_int8)] if det_int8 is not None else []):
        tw, bw, thr_w = det.calibration_for_key(False)
        tb, bb, thr_b = det.calibration_for_key(True)
        if not (
            math.isfinite(tw) and 0.1 <= tw <= 10.0 and math.isfinite(bw)
            and math.isfinite(thr_w) and 0.01 <= thr_w <= 0.99
            and math.isfinite(tb) and 0.1 <= tb <= 10.0 and math.isfinite(bb)
            and math.isfinite(thr_b) and 0.01 <= thr_b <= 0.99
            and abs(det.threshold_for_key(False) - thr_w) < 1e-9
            and abs(det.threshold_for_key(True) - thr_b) < 1e-9
        ):
            print(f"[SelfTest] ERROR: Invalid calibration parameters for {tag}")
            return False

        dummy = np.full((64, 64, 3), 200, dtype=np.uint8)
        invalid_cases = [
            ("empty_frame", np.zeros((0, 0, 3), dtype=np.uint8), (32.0, 32.0), None),
            ("nan_tip", dummy, (float("nan"), 32.0), None),
            ("nan_dip", dummy, (32.0, 32.0), (float("nan"), 40.0)),
            ("all_nan_frame", np.full((64, 64, 3), np.nan, dtype=np.float32), (32.0, 32.0), None),
        ]
        for cname, fr, tp, dp in invalid_cases:
            p = det.predict(fr, tp, dip_px=dp)
            if (
                p.prob != 0.0
                or p.raw_logit != -10.0
                or p.shadow_intensity != 0.0
                or p.penumbra_sharpness != 0.0
                or p.is_dark_key
                or p.shadow_mask.shape != (MASK_SIZE, MASK_SIZE)
                or float(np.max(np.abs(p.shadow_mask))) != 0.0
            ):
                print(
                    f"[SelfTest] ERROR: {tag} guard failed on {cname}: "
                    f"prob={p.prob} logit={p.raw_logit} dark={p.is_dark_key}"
                )
                return False
    print("[SelfTest] Calibration & NaN/empty-frame guards: PASS (prob=0.0, raw_logit=-10.0)")
    return True


def _load_mac_samples(
    sess_dir: Path,
    hand_task_path: Path,
) -> List[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[float], int]]:
    from backend.individual_key_tracker import build_canonical_key_quads_norm

    video_path = sess_dir / "raw_cam.mp4"
    events_path = sess_dir / "events.jsonl"
    events_by_f: Dict[int, Dict[str, Any]] = {}
    pressed_frames_by_hf: Dict[Tuple[str, int], set] = {}
    with events_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            ev = json.loads(line)
            fi = int(ev.get("frame", len(events_by_f)))
            events_by_f[fi] = ev
            if str(ev.get("page_status", "")) in ("SEARCHING", "HOLD"):
                continue
            for fg in ev.get("fingers") or []:
                if bool(fg.get("pressed", False)) and fg.get("midi") is not None:
                    pressed_frames_by_hf.setdefault((str(fg.get("hand", "Right")), int(fg.get("num", 2))), set()).add(fi)

    pos_f: List[int] = []
    neg_f: List[int] = []
    for fi in sorted(events_by_f.keys()):
        ev = events_by_f[fi]
        if str(ev.get("page_status", "")) in ("SEARCHING", "HOLD"):
            continue
        fgs = ev.get("fingers") or []
        if not fgs:
            continue
        if any(bool(fg.get("pressed", False)) and fg.get("midi") is not None for fg in fgs):
            pos_f.append(fi)
        elif all((not bool(fg.get("pressed", False))) and float(fg.get("prob", 0.0)) < 0.25 for fg in fgs):
            neg_f.append(fi)

    sel_pos = pos_f[:: max(1, len(pos_f) // 60)][:60]
    sel_neg = neg_f[:: max(1, len(neg_f) // 60)][:60]
    target_frames = sorted(set(sel_pos + sel_neg))

    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    img_opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(hand_task_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.30,
        min_hand_presence_confidence=0.30,
        min_tracking_confidence=0.30,
    )
    landmarker = vision.HandLandmarker.create_from_options(img_opts)

    finger_lm_idx = {1: (1, 2, 3, 4), 2: (5, 6, 7, 8), 3: (9, 10, 11, 12), 4: (13, 14, 15, 16), 5: (17, 18, 19, 20)}
    canon_corners = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    canon_quads = build_canonical_key_quads_norm()

    samples: List[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[float], int]] = []
    cap = cv2.VideoCapture(str(video_path))
    try:
        for fi in target_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            hands: List[Tuple[str, np.ndarray]] = []
            if res.hand_landmarks:
                for hi, lms in enumerate(res.hand_landmarks):
                    pts = np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float32)
                    lbl = res.handedness[hi][0].category_name if hi < len(res.handedness) else "Right"
                    hands.append((lbl, pts))
            else:
                pad_x, pad_y = int(round(w * 0.14)), int(round(h * 0.14))
                padded = cv2.copyMakeBorder(frame, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_REPLICATE)
                res_p = landmarker.detect(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(padded, cv2.COLOR_BGR2RGB))
                )
                if res_p.hand_landmarks:
                    ph, pw = padded.shape[:2]
                    for hi, lms in enumerate(res_p.hand_landmarks):
                        pts = np.array([[lm.x * pw - pad_x, lm.y * ph - pad_y] for lm in lms], dtype=np.float32)
                        lbl = res_p.handedness[hi][0].category_name if hi < len(res_p.handedness) else "Right"
                        hands.append((lbl, pts))
            if not hands:
                continue

            ev = events_by_f[fi]
            corners_px = ev.get("corners_px")
            H_n2p = None
            if corners_px is not None:
                c_arr = np.asarray(corners_px, dtype=np.float32)
                if c_arr.shape == (4, 2) and np.all(np.isfinite(c_arr)):
                    H_n2p = cv2.getPerspectiveTransform(canon_corners, c_arr)

            for fg in ev.get("fingers") or []:
                fn = int(fg.get("num", 2))
                if fn not in finger_lm_idx:
                    continue
                hl = str(fg.get("hand", "Right"))
                is_pressed = bool(fg.get("pressed", False)) and fg.get("midi") is not None
                if not is_pressed:
                    if float(fg.get("prob", 0.0)) >= 0.25:
                        continue
                    pset = pressed_frames_by_hf.get((hl, fn), set())
                    if any((fi + d) in pset for d in range(-3, 4)):
                        continue
                hi = 0
                for idx_h, (hl_m, _) in enumerate(hands):
                    if hl_m.lower() == hl.lower():
                        hi = idx_h
                        break
                lm = hands[hi][1]
                mcp_i, pip_i, dip_i, tip_i = finger_lm_idx[fn]
                s_px = max(
                    float(np.linalg.norm(lm[tip_i] - lm[dip_i])),
                    0.55 * float(np.linalg.norm(lm[dip_i] - lm[pip_i])),
                    0.32 * float(np.linalg.norm(lm[pip_i] - lm[mcp_i])),
                    8.0,
                )
                kq = None
                midi_val = fg.get("midi")
                if H_n2p is not None and midi_val is not None and int(midi_val) in canon_quads:
                    kq = cv2.perspectiveTransform(canon_quads[int(midi_val)].reshape(-1, 1, 2), H_n2p).reshape(4, 2)
                samples.append((frame, lm[tip_i].copy(), lm[dip_i].copy(), kq, s_px, 1 if is_pressed else 0))
    finally:
        cap.release()
        landmarker.close()
    return samples


def _load_repo_fallback_samples(
    sess_dir: Path,
) -> List[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[float], int]]:
    from backend.individual_key_tracker import IndividualKeyTracker

    video_path = sess_dir / "raw_cam.mp4"
    events_path = sess_dir / "events.jsonl"
    events_by_f: Dict[int, Dict[str, Any]] = {}
    pressed_frames_by_id: Dict[int, set] = {}

    with events_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            ev = json.loads(line)
            fi = int(ev.get("frame", len(events_by_f)))
            events_by_f[fi] = ev
            if str(ev.get("page_status", "")) in ("SEARCHING", "HOLD"):
                continue
            for fg in ev.get("fingers") or []:
                if bool(fg.get("pressed", False)) and fg.get("midi") is not None:
                    pressed_frames_by_id.setdefault(int(fg.get("id", 0)), set()).add(fi)

    pos_f: List[int] = []
    neg_f: List[int] = []
    for fi in sorted(events_by_f.keys()):
        ev = events_by_f[fi]
        if str(ev.get("page_status", "")) in ("SEARCHING", "HOLD"):
            continue
        fgs = ev.get("fingers") or []
        if not fgs:
            continue
        if any(bool(fg.get("pressed", False)) and fg.get("midi") is not None for fg in fgs):
            pos_f.append(fi)
        elif all(
            (not bool(fg.get("pressed", False)))
            and float(fg.get("shadow_prob") if fg.get("shadow_prob") is not None else fg.get("prob", 0.0)) < 0.25
            for fg in fgs
        ):
            neg_f.append(fi)

    sel_pos = pos_f[:: max(1, len(pos_f) // 60)][:60]
    sel_neg = neg_f[:: max(1, len(neg_f) // 60)][:60]
    target_frames = sorted(set(sel_pos + sel_neg))

    ikt = IndividualKeyTracker(temporal_smoothing=False)
    samples: List[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[float], int]] = []
    cap = cv2.VideoCapture(str(video_path))
    try:
        for fi in target_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            keys_res = ikt.update(frame, None)
            ev = events_by_f[fi]
            for fg in ev.get("fingers") or []:
                tip_raw = fg.get("tip_px")
                if not _is_valid_point2d(tip_raw):
                    continue
                tip_arr = np.asarray(tip_raw, dtype=np.float32).reshape(-1)[:2]
                fid = int(fg.get("id", 0))
                is_pressed = bool(fg.get("pressed", False)) and fg.get("midi") is not None
                if not is_pressed:
                    sp = fg.get("shadow_prob") if fg.get("shadow_prob") is not None else fg.get("prob", 0.0)
                    if float(sp) >= 0.25:
                        continue
                    pset = pressed_frames_by_id.get(fid, set())
                    if any((fi + d) in pset for d in range(-3, 4)):
                        continue
                kq = None
                midi_val = fg.get("midi")
                if midi_val is not None and int(midi_val) in keys_res.keys_by_midi:
                    kq = keys_res.keys_by_midi[int(midi_val)].quad_px.copy()
                samples.append((frame, tip_arr, None, kq, None, 1 if is_pressed else 0))
    finally:
        cap.release()
    return samples


def _run_self_test() -> int:
    from backend.bent_paper_benchmark import apply_paper_bend_warp, warp_points_forward

    # Load FP32 and INT8 detectors
    det_fp32 = BentContactShadowDetector(int8=False)
    det_int8 = BentContactShadowDetector(int8=True) if DEFAULT_INT8_MODEL.exists() else None
    print("=" * 76)
    print("[SelfTest] BentContactShadowDetector Info (FP32):")
    info = det_fp32.model_info()
    print(
        f"  version={info['version']} | runtime={info['runtime']} | "
        f"params={info['params']} | device={info['device']} | "
        f"T={info['temperature']:.3f} thr={info['threshold']:.3f} | "
        f"T_w={info['temperature_white']:.3f} thr_w={info['threshold_white']:.3f} | "
        f"T_b={info['temperature_black']:.3f} thr_b={info['threshold_black']:.3f}"
    )
    if det_int8 is not None:
        info8 = det_int8.model_info()
        print(
            f"[SelfTest] INT8 loaded: version={info8['version']} | runtime={info8['runtime']} | "
            f"thr_w={info8['threshold_white']:.3f} | thr_b={info8['threshold_black']:.3f}"
        )
    print("=" * 76)

    if not _verify_calibration_and_guards(det_fp32, det_int8):
        return 1

    mac_sess_dir = Path("/Users/teoteo/Desktop/HACKA_2/recordings/session_20261202_1815")
    mac_hand_task = Path("/Users/teoteo/Desktop/HACKA_2/pian_test_v7_v8/models/hand_landmarker.task")
    repo_sess_dir = REPO_ROOT / "recordings" / "session_20261212_163636"

    use_mac = (
        (mac_sess_dir / "raw_cam.mp4").exists()
        and (mac_sess_dir / "events.jsonl").exists()
        and mac_hand_task.exists()
    )

    samples: List[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[float], int]] = []
    sess_label = ""
    if use_mac:
        try:
            samples = _load_mac_samples(mac_sess_dir, mac_hand_task)
            sess_label = "session_20261202_1815"
        except Exception as exc:
            print(f"[SelfTest] macOS session load failed ({exc}); falling back to repo recording.")
            samples = []

    if not samples:
        if not (repo_sess_dir / "raw_cam.mp4").exists() or not (repo_sess_dir / "events.jsonl").exists():
            print(f"[SelfTest] Recording missing: neither {mac_sess_dir} nor {repo_sess_dir} available")
            return 1
        samples = _load_repo_fallback_samples(repo_sess_dir)
        sess_label = "session_20261212_163636 (repo fallback)"

    if not samples:
        print(f"[SelfTest] ERROR: No samples extracted from {sess_label}")
        return 1

    def _eval_detector(det: BentContactShadowDetector, label: str, bend_mode: str) -> Dict[str, float]:
        ys: List[int] = []
        probs: List[float] = []
        thrs: List[float] = []
        lats: List[float] = []
        sh_pos: List[float] = []
        sh_neg: List[float] = []
        for frame, tip, dip, kq, s_px, y in samples:
            h, w = frame.shape[:2]
            if bend_mode == "none":
                wf, wtip, wdip, wkq = frame, tip, dip, kq
            else:
                wf = apply_paper_bend_warp(frame, bend_mode, strength=1.0)
                if dip is not None:
                    pts = warp_points_forward(np.stack([tip, dip], axis=0), w, h, bend_mode, strength=1.0)
                    wtip, wdip = pts[0], pts[1]
                else:
                    wtip = warp_points_forward(tip.reshape(1, 2), w, h, bend_mode, strength=1.0)[0]
                    wdip = None
                wkq = warp_points_forward(kq, w, h, bend_mode, strength=1.0) if kq is not None else None
            pred = det.predict(wf, wtip, dip_px=wdip, key_quad_px=wkq, finger_scale_px=s_px)
            ys.append(y)
            probs.append(pred.prob)
            thrs.append(pred.threshold)
            lats.append(pred.latency_ms)
            if y == 1:
                sh_pos.append(pred.shadow_intensity)
            else:
                sh_neg.append(pred.shadow_intensity)

        y_arr = np.array(ys, dtype=np.float64)
        p_arr = np.array(probs, dtype=np.float64)
        t_arr = np.array(thrs, dtype=np.float64)
        pred_bin = p_arr >= t_arr
        tp = int(np.sum(pred_bin & (y_arr > 0.5)))
        fp = int(np.sum(pred_bin & (y_arr <= 0.5)))
        tn = int(np.sum((~pred_bin) & (y_arr <= 0.5)))
        fn = int(np.sum((~pred_bin) & (y_arr > 0.5)))
        acc = (tp + tn) / max(len(y_arr), 1)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-9)
        fpr = fp / max(fp + tn, 1)
        auroc = _compute_auroc(y_arr, p_arr)
        med_ms = float(np.median(lats))
        mean_p_pos = float(np.mean(p_arr[y_arr > 0.5])) if np.any(y_arr > 0.5) else 0.0
        mean_p_neg = float(np.mean(p_arr[y_arr <= 0.5])) if np.any(y_arr <= 0.5) else 0.0
        mean_sh_pos = float(np.mean(sh_pos)) if sh_pos else 0.0
        mean_sh_neg = float(np.mean(sh_neg)) if sh_neg else 0.0
        print(
            f"  {label:<18} | N={len(y_arr):3d} (pos={int(y_arr.sum()):2d}, neg={int((y_arr==0).sum()):3d}) | "
            f"AUROC={auroc:.4f} | Acc={acc*100:5.2f}% | F1={f1:.4f} | "
            f"HoverFPR={fpr*100:4.2f}% | med={med_ms:.2f}ms/finger | "
            f"prob(pos/neg)={mean_p_pos:.3f}/{mean_p_neg:.3f} | "
            f"sh_int(pos/neg)={mean_sh_pos:.2f}/{mean_sh_neg:.2f}"
        )
        return {
            "auroc": auroc,
            "acc": acc,
            "f1": f1,
            "fpr": fpr,
            "med_ms": med_ms,
            "mean_p_pos": mean_p_pos,
            "mean_p_neg": mean_p_neg,
        }

    print(f"[SelfTest] {sess_label} (touch vs hover-trap):")
    m_fp32_flat = _eval_detector(det_fp32, "FP32 / flat", "none")
    m_fp32_arch = _eval_detector(det_fp32, "FP32 / bent-arch", "arch")
    if det_int8 is not None:
        _eval_detector(det_int8, "INT8 / flat", "none")
        _eval_detector(det_int8, "INT8 / bent-arch", "arch")

    if sess_label == "session_20261202_1815":
        passed = (
            m_fp32_flat["auroc"] >= 0.85
            and m_fp32_arch["auroc"] >= 0.82
            and m_fp32_flat["med_ms"] <= 5.0
        )
    else:
        passed = (
            m_fp32_flat["auroc"] >= 0.80
            and m_fp32_arch["auroc"] >= 0.75
            and m_fp32_flat["mean_p_pos"] > m_fp32_flat["mean_p_neg"]
            and m_fp32_flat["med_ms"] <= 15.0
        )
    print("=" * 76)
    print("SELF-TEST RESULT:", "PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(_run_self_test())

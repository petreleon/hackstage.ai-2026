#!/usr/bin/env python3
"""Real-time Live Camera + Individual Bent-Paper Key Tracker + WebSocket/MJPEG Server.

Bridges HACKA_2's webcam / 4-dot PageTracker / HandPianoTracker + LiteRT contact engine
and `IndividualKeyTracker` (per-key bent-paper polygon tracking for all 25 F3-F5 keys)
into the Synthesia web frontend (`web/`).

Endpoints:
  - WebSocket: ws://localhost:8765 (note_on, note_off, status @ ~18 Hz, incoming commands)
  - HTTP:      http://localhost:8766/video     (live MJPEG stream)
               http://localhost:8766/frame.jpg (latest JPEG snapshot)
               http://localhost:8766/health    (JSON telemetry & status)

Example usage:
  /Users/teoteo/Desktop/HACKA_2/.venv/bin/python backend/piano_ws_server.py
  /Users/teoteo/Desktop/HACKA_2/.venv/bin/python backend/piano_ws_server.py --demo-recording --simulate-bend arch
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import math
from pathlib import Path
import queue
import select
import signal
import sys
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
for _p in (str(REPO_ROOT), str(BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ws_transport import RealtimeTransportServer

DEFAULT_HACKA2_DIR = Path("/Users/teoteo/Desktop/HACKA_2")
DEFAULT_DEMO_REL = Path("recordings/session_20261202_1815/raw_cam.mp4")
DEFAULT_RECORDINGS_DIR = REPO_ROOT / "recordings"
VALID_BEND_MODES = ("none", "arch", "crease", "wave")
VALID_CONTACT_MODES = ("hybrid", "shadow", "hacka2")
# MediaPipe 21-landmark indices: finger_num (1=Thumb..5=Pinky) -> (TIP_idx, DIP_idx)
_FINGER_TIP_DIP_IDX: Dict[int, Tuple[int, int]] = {
    1: (4, 3),
    2: (8, 7),
    3: (12, 11),
    4: (16, 15),
    5: (20, 19),
}


def _open_webcam(index: int = 0) -> Optional[cv2.VideoCapture]:
    """Open live webcam at 1280x720 MJPG 30 FPS (AVFoundation on macOS)."""
    cap: Optional[cv2.VideoCapture] = None
    if sys.platform == "darwin":
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if not cap.isOpened():
            cap.release()
            cap = None
    if cap is None:
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None
    for prop, val in (
        (cv2.CAP_PROP_BUFFERSIZE, 1),
        (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")),
        (cv2.CAP_PROP_FRAME_WIDTH, 1280),
        (cv2.CAP_PROP_FRAME_HEIGHT, 720),
        (cv2.CAP_PROP_FPS, 30),
    ):
        try:
            cap.set(prop, val)
        except Exception:
            pass
    return cap


class _LatestFrameGrabber:
    """Background webcam reader that always yields the freshest frame without buffer lag."""

    def __init__(self, cap: cv2.VideoCapture) -> None:
        self._cap = cap
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ts: float = 0.0
        self._seq: int = 0
        self._stop = threading.Event()
        self._release_on_exit = False
        self._thread = threading.Thread(target=self._run, name="webcam-grabber", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                if not self._cap.isOpened():
                    break
                ok, frame = self._cap.read()
                ts = time.monotonic()
                if ok and frame is not None:
                    with self._cond:
                        self._latest_frame = frame
                        self._latest_ts = ts
                        self._seq += 1
                        self._cond.notify_all()
                else:
                    self._stop.wait(0.005)
        finally:
            if self._release_on_exit:
                try:
                    self._cap.release()
                except Exception:
                    pass

    def read_latest(
        self, last_seq: int, timeout: float = 0.05
    ) -> Tuple[bool, Optional[np.ndarray], float, int]:
        with self._cond:
            if self._seq == last_seq and not self._stop.is_set():
                self._cond.wait(timeout=timeout)
            if self._seq != last_seq and self._latest_frame is not None:
                return True, self._latest_frame, self._latest_ts, self._seq
            return False, None, time.monotonic(), self._seq

    def stop(self) -> bool:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=2.0)
        if self._thread.is_alive():
            self._release_on_exit = True
            return False
        return True


def _apply_dark_mode_boost(frame_bgr: np.ndarray) -> np.ndarray:
    """Gentle low-light lift (LAB CLAHE + gamma) for dim rooms."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8))
    l_boost = clahe.apply(l_ch)
    lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** 0.78) * 255.0, 0, 255).astype(
        np.uint8
    )
    l_boost = cv2.LUT(l_boost, lut)
    return cv2.cvtColor(cv2.merge((l_boost, a_ch, b_ch)), cv2.COLOR_LAB2BGR)


def _make_placeholder_frame(message: str, submessage: str = "") -> np.ndarray:
    """Generate a clean dark status frame when no camera is currently available."""
    img = np.full((540, 960, 3), (24, 20, 18), dtype=np.uint8)
    cv2.putText(
        img,
        message,
        (48, 255),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (235, 235, 240),
        2,
        cv2.LINE_AA,
    )
    if submessage:
        cv2.putText(
            img,
            submessage,
            (48, 300),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (150, 185, 230),
            1,
            cv2.LINE_AA,
        )
    return img


def _extract_hand_boxes(
    skeletons: Sequence[Any],
    fingers: Sequence[Any],
    frame_w: int,
    frame_h: int,
) -> List[Tuple[int, int, int, int]]:
    """Build pixel bounding boxes around detected hands & fingertips for skin/key masking."""
    boxes: List[Tuple[int, int, int, int]] = []
    pad_skel = max(14, int(round(0.025 * min(frame_w, frame_h))))
    for skel in skeletons:
        pts = getattr(skel, "landmarks_px", None)
        if pts is None or len(pts) == 0:
            continue
        arr = np.asarray(pts, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] < 2:
            continue
        x0 = max(0, int(np.floor(float(arr[:, 0].min()))) - pad_skel)
        y0 = max(0, int(np.floor(float(arr[:, 1].min()))) - pad_skel)
        x1 = min(frame_w - 1, int(np.ceil(float(arr[:, 0].max()))) + pad_skel)
        y1 = min(frame_h - 1, int(np.ceil(float(arr[:, 1].max()))) + pad_skel)
        if x1 > x0 and y1 > y0:
            boxes.append((x0, y0, x1, y1))

    if not boxes and fingers:
        pad_tip = max(18, int(round(0.03 * min(frame_w, frame_h))))
        for f in fingers:
            tip = getattr(f, "tip_px", None)
            if tip is None:
                continue
            tx, ty = float(tip[0]), float(tip[1])
            x0 = max(0, int(round(tx)) - pad_tip)
            y0 = max(0, int(round(ty)) - pad_tip)
            x1 = min(frame_w - 1, int(round(tx)) + pad_tip)
            y1 = min(frame_h - 1, int(round(ty)) + pad_tip)
            if x1 > x0 and y1 > y0:
                boxes.append((x0, y0, x1, y1))
    return boxes


def _finger_numeric_id(finger: Any, fallback_idx: int) -> int:
    hand = str(getattr(finger, "hand_label", "Right")).lower()
    fnum = int(getattr(finger, "finger_num", fallback_idx + 1))
    fnum = max(1, min(5, fnum))
    return (5 + fnum) if hand.startswith("l") else fnum


def _clamp01(v: float) -> float:
    f = float(v)
    if not math.isfinite(f):
        return 0.0
    return max(0.0, min(1.0, f))


def _find_dip_px(
    finger: Any,
    skeletons: Sequence[Any],
    tip_px: Tuple[float, float],
) -> Optional[Tuple[float, float]]:
    """Resolve the DIP landmark pixel coordinates corresponding to a TrackedFinger."""
    if not skeletons:
        return None
    fnum = int(getattr(finger, "finger_num", 0))
    pair = _FINGER_TIP_DIP_IDX.get(fnum)
    if pair is None:
        return None
    tip_idx, dip_idx = pair
    hand_label = str(getattr(finger, "hand_label", "")).lower()

    best_dip: Optional[Tuple[float, float]] = None
    best_dist = float("inf")
    tx, ty = float(tip_px[0]), float(tip_px[1])

    for skel in skeletons:
        pts = getattr(skel, "landmarks_px", None)
        if pts is None or len(pts) <= max(tip_idx, dip_idx):
            continue
        arr = np.asarray(pts, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] < 2:
            continue
        s_label = str(getattr(skel, "hand_label", "")).lower()
        sx, sy = float(arr[tip_idx, 0]), float(arr[tip_idx, 1])
        dist = float(np.hypot(sx - tx, sy - ty))
        # Prefer matching hand_label strongly if both hands are present
        if hand_label and s_label and hand_label[0] != s_label[0]:
            dist += 1e4
        if dist < best_dist:
            best_dist = dist
            best_dip = (float(arr[dip_idx, 0]), float(arr[dip_idx, 1]))
    return best_dip


def _resolve_shadow_threshold(
    detector: Any,
    shadow_pred: Any,
    is_dark_key: bool,
) -> float:
    """Resolve per-key calibrated threshold with clean fallback to v2.2 global threshold."""
    pred_th = getattr(shadow_pred, "threshold", None)
    if isinstance(pred_th, (int, float)) and math.isfinite(float(pred_th)):
        th = float(pred_th)
    elif hasattr(detector, "threshold_for_key"):
        th = float(detector.threshold_for_key(is_dark_key))
    elif is_dark_key and getattr(detector, "threshold_black", None) is not None:
        th = float(getattr(detector, "threshold_black"))
    elif (not is_dark_key) and getattr(detector, "threshold_white", None) is not None:
        th = float(getattr(detector, "threshold_white"))
    else:
        th = float(getattr(detector, "threshold", 0.50))
    if not math.isfinite(th):
        return 0.50
    return max(0.05, min(0.95, th))


def _normalize_shadow_prob(prob: float, threshold: float) -> float:
    """Piecewise-linearly map calibrated shadow prob so threshold -> 0.50."""
    p = _clamp01(prob)
    th = max(0.05, min(0.95, float(threshold)))
    if p <= th:
        return 0.5 * (p / th)
    return 0.5 + 0.5 * ((p - th) / (1.0 - th))


def _point_in_boxes(x: float, y: float, boxes: Sequence[Tuple[int, int, int, int]]) -> bool:
    for x0, y0, x1, y1 in boxes:
        if x0 <= x <= x1 and y0 <= y <= y1:
            return True
    return False


def _estimate_paper_bgr(
    frame_bgr: np.ndarray,
    keys_res: Any = None,
    H_norm_to_px: Optional[np.ndarray] = None,
    hand_boxes: Sequence[Tuple[int, int, int, int]] = (),
) -> Optional[np.ndarray]:
    """Estimate clean unoccluded white-paper median BGR for color-cast detection & WB."""
    h, w = frame_bgr.shape[:2]
    samples: List[np.ndarray] = []

    # Primary: sample unoccluded white-key lower aprons from IndividualKeyTracker
    if keys_res is not None:
        keys = getattr(keys_res, "keys", None) or []
        for k in keys:
            if getattr(k, "is_black", True) or getattr(k, "occluded", True):
                continue
            if float(getattr(k, "confidence", 0.0)) < 0.65:
                continue
            q = getattr(k, "quad_px", None)
            if q is None or len(q) != 4:
                continue
            tl, tr, br, bl = q[0], q[1], q[2], q[3]
            for vf in (0.72, 0.82, 0.90):
                left_pt = tl + vf * (bl - tl)
                right_pt = tr + vf * (br - tr)
                for uf in (0.30, 0.50, 0.70):
                    px = float(left_pt[0] + uf * (right_pt[0] - left_pt[0]))
                    py = float(left_pt[1] + uf * (right_pt[1] - left_pt[1]))
                    ix, iy = int(round(px)), int(round(py))
                    if 0 <= ix < w and 0 <= iy < h and not _point_in_boxes(ix, iy, hand_boxes):
                        samples.append(frame_bgr[iy, ix])

    # Fallback: sample bright white-key apron interior via locked sheet homography ONLY
    # (never sample arbitrary uncalibrated background pixels when sheet is unlocked!)
    if len(samples) < 24 and H_norm_to_px is not None:
        us = np.linspace(0.08, 0.92, 16, dtype=np.float32)
        vs = np.linspace(0.65, 0.92, 6, dtype=np.float32)
        uu, vv = np.meshgrid(us, vs)
        pts_norm = np.stack([uu.ravel(), vv.ravel()], axis=1).reshape(-1, 1, 2)
        try:
            pts_px = cv2.perspectiveTransform(
                pts_norm, np.asarray(H_norm_to_px, dtype=np.float64)
            ).reshape(-1, 2)
            for px, py in pts_px:
                ix, iy = int(round(float(px))), int(round(float(py)))
                if 0 <= ix < w and 0 <= iy < h and not _point_in_boxes(ix, iy, hand_boxes):
                    samples.append(frame_bgr[iy, ix])
        except Exception:
            pass

    if len(samples) < 16:
        return None
    arr = np.asarray(samples, dtype=np.float32)

    luma = 0.114 * arr[:, 0] + 0.587 * arr[:, 1] + 0.299 * arr[:, 2]
    p75 = float(np.percentile(luma, 75.0))
    bright = arr[(luma >= max(65.0, p75)) & (luma < 248.0)]
    if len(bright) < 8:
        bright = arr[luma >= 55.0]
    if len(bright) < 8:
        return None
    return np.median(bright, axis=0).astype(np.float32)


def _apply_paper_white_balance(frame_bgr: np.ndarray, paper_bgr: np.ndarray) -> np.ndarray:
    """Fast LUT paper-anchored white balance when a strong color cast is present."""
    pb = np.maximum(np.asarray(paper_bgr, dtype=np.float32), 1.0)
    c_max = float(np.max(pb))
    c_min = float(np.min(pb))
    if c_max / c_min <= 1.15:
        return frame_bgr
    mean_gray = float(np.mean(pb))
    gains = np.clip(mean_gray / pb, 0.65, 1.55)
    idx = np.arange(256, dtype=np.float32)
    lut = np.empty((256, 1, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, 0, c] = np.clip(idx * float(gains[c]), 0.0, 255.0).astype(np.uint8)
    return cv2.LUT(frame_bgr, lut)


def _render_recording_overlay(
    frame_bgr: np.ndarray,
    key_tracker: Any,
    keys_res: Any,
    active_midis: Set[int],
    recording_fingers: Sequence[Dict[str, Any]],
    *,
    ui_state: str,
    fps: int,
    shadow_model_loaded: bool,
    shadow_latency_ms: float,
) -> np.ndarray:
    """Draw individual bent-key polygons, fingertip contact markers, and HUD strip onto BGR frame."""
    if key_tracker is not None and hasattr(key_tracker, "draw_overlay"):
        vis = key_tracker.draw_overlay(frame_bgr.copy(), keys_res, active_midis=active_midis)
    else:
        vis = frame_bgr.copy()

    h_img, w_img = vis.shape[:2]

    # Draw fingertip circles & ShadowNet probability annotations
    for f in recording_fingers:
        tip = f.get("tip_px")
        if not tip or len(tip) < 2:
            continue
        cx, cy = int(round(float(tip[0]))), int(round(float(tip[1])))
        if not (0 <= cx < w_img and 0 <= cy < h_img):
            continue
        pressed = bool(f.get("pressed", False))
        s_prob = f.get("shadow_prob")
        color = (110, 235, 130) if pressed else (245, 195, 75)
        radius = 11 if pressed else 7
        cv2.circle(vis, (cx, cy), radius + 4, (20, 20, 24), 2, cv2.LINE_AA)
        cv2.circle(vis, (cx, cy), radius, color, -1 if pressed else 2, cv2.LINE_AA)
        label_parts: List[str] = []
        if f.get("midi") is not None:
            label_parts.append(f"M{f['midi']}")
        if isinstance(s_prob, (int, float)):
            label_parts.append(f"{int(round(float(s_prob) * 100))}%")
        if label_parts:
            cv2.putText(
                vis,
                " ".join(label_parts),
                (cx + 12, max(18, cy - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (245, 245, 250),
                1,
                cv2.LINE_AA,
            )

    # Compact top-left REC + BENT + ShadowNet HUD strip
    bend_max = float(getattr(keys_res, "bend_max_px", 0.0))
    is_bent = bool(getattr(keys_res, "is_bent", False))
    keys_locked = int(getattr(keys_res, "keys_locked", 0))
    total_keys = int(getattr(keys_res, "total_keys", 25))
    bend_tag = f"BENT {bend_max:.1f}px" if is_bent else "FLAT"
    shadow_tag = (
        f"ShadowNet {shadow_latency_ms:.1f}ms" if shadow_model_loaded else "HACKA2"
    )
    hud_text = f"REC  {ui_state}  {keys_locked}/{total_keys} keys  {bend_tag}  {shadow_tag}  {fps}fps"

    (tw, th), _ = cv2.getTextSize(hud_text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
    bx0, by0, bx1, by1 = 12, 10, min(w_img - 12, 34 + tw + 14), 10 + th + 16
    roi = vis[by0:by1, bx0:bx1]
    if roi.size > 0:
        dark_bar = np.full_like(roi, (18, 16, 22))
        roi[:] = cv2.addWeighted(dark_bar, 0.72, roi, 0.28, 0.0)
    cv2.circle(vis, (bx0 + 11, (by0 + by1) // 2), 5, (68, 68, 245), -1, cv2.LINE_AA)
    cv2.putText(
        vis,
        hud_text,
        (bx0 + 22, by1 - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (242, 244, 248),
        1,
        cv2.LINE_AA,
    )
    return vis


class _SessionRecorder:
    """Thread-safe non-blocking dual-MP4 (raw_cam + overlay_cam) and events.jsonl recorder.

    Offloads `_render_recording_overlay`, both `cv2.VideoWriter.write` calls, and JSONL
    serialization onto a dedicated background thread backed by a bounded queue so the
    live CV loop never stalls during recording.
    """

    def __init__(self, *, repo_root: Path, queue_size: int = 12) -> None:
        self._repo_root = repo_root.resolve()
        self._queue_size = max(4, int(queue_size))
        self._lock = threading.Lock()
        self._active: bool = False
        self._session_dir: Optional[Path] = None
        self._session_rel: Optional[str] = None
        self._last_session_rel: Optional[str] = None
        self._started_at: float = 0.0
        self._frame_count: int = 0
        self._fps: float = 20.0
        self._queue: Optional["queue.Queue[Optional[Dict[str, Any]]]"] = None
        self._writer_thread: Optional[threading.Thread] = None

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._active

    def _to_relative_label(self, path: Path) -> str:
        resolved = path.resolve()
        try:
            return resolved.relative_to(self._repo_root).as_posix()
        except ValueError:
            return str(resolved)

    def start(
        self,
        recordings_dir: Path,
        measured_fps: float,
        *,
        key_tracker: Any = None,
    ) -> str:
        with self._lock:
            if self._active and self._session_rel is not None:
                return self._session_rel

            recordings_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            session_dir = recordings_dir / f"session_{stamp}"
            suffix = 1
            while session_dir.exists():
                session_dir = recordings_dir / f"session_{stamp}_{suffix:02d}"
                suffix += 1
            session_dir.mkdir(parents=True, exist_ok=True)

            fps = float(measured_fps) if measured_fps and measured_fps > 0 else 20.0
            fps = max(10.0, min(30.0, fps))

            events_path = session_dir / "events.jsonl"
            events_fh = events_path.open("w", encoding="utf-8", buffering=1)
            q: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue(maxsize=self._queue_size)
            worker = threading.Thread(
                target=self._writer_loop,
                args=(q, session_dir, fps, events_fh, key_tracker),
                name="session-recorder-writer",
                daemon=True,
            )
            try:
                worker.start()
            except Exception:
                try:
                    events_fh.close()
                except Exception:
                    pass
                raise

            self._session_dir = session_dir
            self._session_rel = self._to_relative_label(session_dir)
            self._started_at = time.monotonic()
            self._frame_count = 0
            self._fps = fps
            self._queue = q
            self._active = True
            self._writer_thread = worker
            return self._session_rel

    def write_frame(
        self,
        raw_bgr: np.ndarray,
        keys_res: Any,
        active_midis: Set[int],
        recording_fingers: Sequence[Dict[str, Any]],
        *,
        ui_state: str,
        fps: int,
        shadow_model_loaded: bool,
        shadow_latency_ms: float,
        event_record: Dict[str, Any],
    ) -> None:
        with self._lock:
            if not self._active or self._queue is None:
                return
            q = self._queue
            elapsed = round(max(0.0, time.monotonic() - self._started_at), 4)

        item: Dict[str, Any] = {
            "raw_bgr": raw_bgr.copy(),
            "keys_res": keys_res,
            "active_midis": set(active_midis),
            "recording_fingers": list(recording_fingers),
            "ui_state": ui_state,
            "fps": int(fps),
            "shadow_model_loaded": bool(shadow_model_loaded),
            "shadow_latency_ms": float(shadow_latency_ms),
            "event_record": dict(event_record),
            "t_s": elapsed,
        }
        try:
            q.put_nowait(item)
        except queue.Full:
            # Drop oldest queued frame so the live CV loop never stalls
            try:
                old = q.get_nowait()
                if old is None:
                    # Preserve shutdown sentinel if stop() raced with enqueue
                    q.put_nowait(None)
                    return
            except queue.Empty:
                pass
            try:
                q.put_nowait(item)
            except queue.Full:
                pass

    def _writer_loop(
        self,
        q: "queue.Queue[Optional[Dict[str, Any]]]",
        session_dir: Path,
        fps: float,
        events_fh: Any,
        key_tracker: Any,
    ) -> None:
        frame_size: Optional[Tuple[int, int]] = None
        raw_writer: Optional[cv2.VideoWriter] = None
        overlay_writer: Optional[cv2.VideoWriter] = None
        frame_idx = 0
        try:
            while True:
                item = q.get()
                if item is None:
                    break

                raw_bgr: np.ndarray = item["raw_bgr"]
                overlay_bgr = _render_recording_overlay(
                    raw_bgr,
                    key_tracker,
                    item["keys_res"],
                    item["active_midis"],
                    item["recording_fingers"],
                    ui_state=item["ui_state"],
                    fps=item["fps"],
                    shadow_model_loaded=item["shadow_model_loaded"],
                    shadow_latency_ms=item["shadow_latency_ms"],
                )

                h, w = raw_bgr.shape[:2]
                if frame_size is None:
                    frame_size = (w, h)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    raw_writer = cv2.VideoWriter(
                        str(session_dir / "raw_cam.mp4"), fourcc, fps, (w, h)
                    )
                    overlay_writer = cv2.VideoWriter(
                        str(session_dir / "overlay_cam.mp4"), fourcc, fps, (w, h)
                    )

                tw, th = frame_size
                raw_out = (
                    raw_bgr
                    if (raw_bgr.shape[1] == tw and raw_bgr.shape[0] == th)
                    else cv2.resize(raw_bgr, (tw, th), interpolation=cv2.INTER_AREA)
                )
                ovl_out = (
                    overlay_bgr
                    if (overlay_bgr.shape[1] == tw and overlay_bgr.shape[0] == th)
                    else cv2.resize(overlay_bgr, (tw, th), interpolation=cv2.INTER_AREA)
                )

                if raw_writer is not None and raw_writer.isOpened():
                    raw_writer.write(raw_out)
                if overlay_writer is not None and overlay_writer.isOpened():
                    overlay_writer.write(ovl_out)

                line_obj = {
                    "frame": frame_idx,
                    "t_s": item["t_s"],
                    **item["event_record"],
                }
                events_fh.write(
                    json.dumps(line_obj, separators=(",", ":"), ensure_ascii=False) + "\n"
                )
                frame_idx += 1
                with self._lock:
                    self._frame_count = frame_idx
        except Exception as exc:
            print(f"[piano_ws_server] Recorder writer error: {exc}")
        finally:
            if raw_writer is not None:
                try:
                    raw_writer.release()
                except Exception:
                    pass
            if overlay_writer is not None:
                try:
                    overlay_writer.release()
                except Exception:
                    pass
            if events_fh is not None:
                try:
                    events_fh.flush()
                    events_fh.close()
                except Exception:
                    pass

    def stop(self) -> Optional[str]:
        with self._lock:
            if not self._active:
                return self._last_session_rel
            finished_rel = self._session_rel
            q = self._queue
            worker = self._writer_thread
            self._active = False
            self._queue = None
            self._writer_thread = None

        if q is not None:
            # Wait briefly so queued frames flush cleanly ahead of the sentinel
            try:
                q.put(None, timeout=2.0)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(None)
                except queue.Full:
                    pass

        if worker is not None and worker.is_alive():
            worker.join(timeout=10.0)

        with self._lock:
            frames_written = self._frame_count
            self._last_session_rel = finished_rel
            self._session_dir = None
            self._session_rel = None
            self._started_at = 0.0
            self._frame_count = 0
            print(
                f"[piano_ws_server] Saved recording {finished_rel} ({frames_written} frames)"
            )
            return finished_rel

    def telemetry(self) -> Dict[str, Any]:
        with self._lock:
            if self._active:
                dur = round(max(0.0, time.monotonic() - self._started_at), 1)
                return {
                    "recording": True,
                    "recordingDurationSec": dur,
                    "recordingFrames": int(self._frame_count),
                    "recordingDir": self._session_rel,
                    "lastRecordingDir": self._last_session_rel,
                }
            return {
                "recording": False,
                "recordingDurationSec": 0.0,
                "recordingFrames": 0,
                "recordingDir": None,
                "lastRecordingDir": self._last_session_rel,
            }


class PianoVisionPipeline:
    """Runs capture + bend warp + HACKA_2 + IndividualKeyTracker on a dedicated thread."""

    def __init__(
        self,
        *,
        transport: RealtimeTransportServer,
        hacka2_dir: Path,
        camera_index: int = 0,
        video_path: Optional[Path] = None,
        demo_recording_path: Path,
        auto_fallback: bool = False,
        simulate_bend: str = "none",
        bend_strength: float = 1.0,
        draw_overlay: bool = False,
        no_hand_tracker: bool = False,
        hand_backend: str = "hybrid",
        contact_mode: str = "hybrid",
        shadow_model_path: Optional[Path] = None,
        shadow_int8: bool = False,
        recordings_dir: Path = DEFAULT_RECORDINGS_DIR,
        auto_record: bool = False,
        localize_width: int = 960,
        public_host: str = "localhost",
        http_port: int = 8766,
        jpeg_quality: int = 75,
        status_hz: float = 30.0,
    ) -> None:
        self.transport = transport
        self.hacka2_dir = hacka2_dir.resolve()
        self.camera_index = int(camera_index)
        self.video_path = video_path.resolve() if video_path is not None else None
        self.demo_recording_path = demo_recording_path.resolve()
        self.auto_fallback = bool(auto_fallback)
        self.bend_sim = simulate_bend if simulate_bend in VALID_BEND_MODES else "none"
        self.bend_strength = float(bend_strength)
        self.draw_overlay = bool(draw_overlay)
        self.no_hand_tracker = bool(no_hand_tracker)
        self.hand_backend = hand_backend
        self.contact_mode = contact_mode if contact_mode in VALID_CONTACT_MODES else "hybrid"
        self.shadow_model_path = shadow_model_path.resolve() if shadow_model_path is not None else None
        self.shadow_int8 = bool(shadow_int8)
        self.recordings_dir = recordings_dir.resolve()
        self.auto_record = bool(auto_record)
        self.localize_width = max(0, int(localize_width))
        self.video_url = f"http://{public_host}:{int(http_port)}/video"
        self.jpeg_quality = max(40, min(95, int(jpeg_quality)))
        self.status_interval = 1.0 / max(5.0, min(60.0, float(status_hz)))
        self._status_hz_effective = round(1.0 / self.status_interval, 1)

        self._stop_event = threading.Event()
        self._cmd_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._ikt_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ikt-worker")

        # Runtime mutable settings (modified only inside worker thread via _cmd_queue)
        self._dark_mode_boost = False
        self._source_mode: str = "video" if self.video_path is not None else "camera"
        self._active_video_path: Optional[Path] = self.video_path

        # Capture resources
        self._cap: Optional[cv2.VideoCapture] = None
        self._grabber: Optional[_LatestFrameGrabber] = None
        self._grabber_seq: int = 0
        self._video_fps: float = 25.0
        self._next_video_frame_t: float = 0.0
        self._capture_error: Optional[str] = None

        # CV engines (initialized on start)
        self._engine: Any = None
        self._page_tracker: Any = None
        self._key_tracker: Any = None
        self._apply_bend_fn: Any = None
        self._fast_quality_fn: Any = None
        self._analyze_quality_fn: Any = None
        self._shadow_detector: Any = None
        self._shadow_model_loaded: bool = False
        self._shadow_model_name: Optional[str] = None
        self._shadow_latency_ms: float = 0.0
        self._recorder = _SessionRecorder(repo_root=REPO_ROOT)

        # Cross-frame state for paper-anchored WB & 2/4 key-lock continuity
        self._paper_bgr_ema: Optional[np.ndarray] = None
        self._last_keys_res: Any = None
        self._last_hand_boxes: List[Tuple[int, int, int, int]] = []
        self._last_keys_locked: int = 0
        self._last_status_msg: Optional[Dict[str, Any]] = None

        # Note-on/note-off & contact hysteresis tracking across frames (keyed by integer fingerId)
        self._finger_active_midi: Dict[int, int] = {}
        self._finger_prev_pressed: Dict[int, bool] = {}
        self._last_status_sent_t: float = 0.0
        self._fps_times: Deque[float] = deque(maxlen=30)
        self._current_fps: int = 0

        # Shared health snapshot
        self._health_lock = threading.Lock()
        self._health: Dict[str, Any] = {
            "ok": True,
            "fps": 0,
            "state": "SEARCHING",
            "rawPageStatus": "SEARCHING",
            "keysLocked": 0,
            "totalKeys": 25,
            "bendRmsPx": 0.0,
            "bendMaxPx": 0.0,
            "isBent": False,
            "sourceMode": self._source_mode,
            "bendSim": self.bend_sim,
            "calibrated": False,
            "darkModeBoost": False,
            "contactMode": self.contact_mode,
            "statusHz": self._status_hz_effective,
            "localizeWidth": self.localize_width,
            "shadowModel": None,
            "shadowModelLoaded": False,
            "shadowLatencyMs": 0.0,
            "recording": False,
            "recordingDurationSec": 0.0,
            "recordingFrames": 0,
            "recordingDir": None,
            "lastRecordingDir": None,
        }

    # ------------------------------------------------------------------
    # Public thread-safe controls
    # ------------------------------------------------------------------

    def enqueue_command(self, cmd: Dict[str, Any]) -> None:
        self._cmd_queue.put(cmd)

    def get_health(self) -> Dict[str, Any]:
        with self._health_lock:
            snap = dict(self._health)
        snap.update(self._recorder.telemetry())
        return snap

    def start(self) -> None:
        self._init_engines()
        self._thread = threading.Thread(target=self._run_loop, name="piano-cv-loop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        thread_stopped = self._thread is None or not self._thread.is_alive()
        self._recorder.stop()
        try:
            self._ikt_executor.shutdown(wait=thread_stopped)
        except Exception:
            pass
        if thread_stopped:
            self._release_capture()
            if self._engine is not None:
                try:
                    self._engine.close()
                except Exception:
                    pass

    # ------------------------------------------------------------------
    # Engine & capture initialization
    # ------------------------------------------------------------------

    def _init_engines(self) -> None:
        if not self.hacka2_dir.is_dir():
            raise FileNotFoundError(f"HACKA_2 directory not found: {self.hacka2_dir}")
        if str(self.hacka2_dir) not in sys.path:
            sys.path.append(str(self.hacka2_dir))

        from individual_key_tracker import IndividualKeyTracker

        try:
            from bent_paper_benchmark import apply_paper_bend_warp
        except Exception as exc:
            print(f"[piano_ws_server] Warning: apply_paper_bend_warp unavailable ({exc}); bend sim disabled.")
            apply_paper_bend_warp = None

        self._key_tracker = IndividualKeyTracker()
        self._apply_bend_fn = apply_paper_bend_warp

        # Load BentContactShadowDetector (gracefully degrades if model file is missing)
        self._shadow_detector = None
        self._shadow_model_loaded = False
        self._shadow_model_name = None
        try:
            from contact_shadow_inference import BentContactShadowDetector

            detector = BentContactShadowDetector(
                model_path=self.shadow_model_path,
                int8=self.shadow_int8,
            )
            self._shadow_detector = detector
            self._shadow_model_loaded = bool(getattr(detector, "is_loaded", True))
            self._shadow_model_name = str(getattr(detector, "version", "BentContactShadowNet"))
            info = detector.model_info()
            tw = getattr(detector, "threshold_white", None)
            tb = getattr(detector, "threshold_black", None)
            thr_desc = (
                f"thr_w={float(tw):.2f}, thr_b={float(tb):.2f}"
                if (tw is not None and tb is not None)
                else f"threshold={detector.threshold:.2f}"
            )
            print(
                f"[piano_ws_server] Loaded {self._shadow_model_name} "
                f"({info.get('quantization', 'fp32')}, runtime={info.get('runtime', 'litert')}, "
                f"contact_mode={self.contact_mode}, {thr_desc})"
            )
        except FileNotFoundError as exc:
            print(f"[piano_ws_server] BentContactShadowDetector model not found ({exc}); degrading to HACKA_2 contact.")
        except Exception as exc:
            print(f"[piano_ws_server] Warning: BentContactShadowDetector unavailable ({exc}); degrading to HACKA_2 contact.")

        with self._health_lock:
            self._health["shadowModel"] = self._shadow_model_name
            self._health["shadowModelLoaded"] = self._shadow_model_loaded
            self._health["shadowLatencyMs"] = 0.0
            self._health["contactMode"] = self.contact_mode
        self.transport.update_health(self.get_health())

        if self.no_hand_tracker:
            from page_tracker import PageTracker

            self._page_tracker = PageTracker()
            self._engine = None
            print("[piano_ws_server] Initialized PageTracker + IndividualKeyTracker (--no-hand-tracker)")
        else:
            import piano_demo as pd

            engine = None
            if self.hand_backend == "hybrid":
                try:
                    import run_hybrid

                    engine = pd.PianoEngine(hand_backend="hybrid")
                    run_hybrid.configure_engine(engine, v7_version="v72e", v8_version="v812")
                    print("[piano_ws_server] Initialized HACKA_2 hybrid v7+v8 PianoEngine + IndividualKeyTracker")
                except Exception as exc:
                    print(f"[piano_ws_server] Hybrid init failed ({exc}), falling back to sheet backend")
                    engine = None

            if engine is None:
                fallback_backend = "sheet" if self.hand_backend == "hybrid" else self.hand_backend
                engine = pd.PianoEngine(hand_backend=fallback_backend)
                print(
                    f"[piano_ws_server] Initialized HACKA_2 PianoEngine(hand_backend={fallback_backend!r}) + IndividualKeyTracker"
                )

            self._engine = engine
            self._page_tracker = engine.page_tracker
            self._fast_quality_fn = getattr(pd, "_fast_frame_quality", None)
            self._analyze_quality_fn = getattr(pd, "analyze_frame_quality", None)

    def _release_capture(self) -> None:
        grabber_stopped = True
        if self._grabber is not None:
            try:
                grabber_stopped = self._grabber.stop()
            except Exception:
                grabber_stopped = False
            self._grabber = None
        if self._cap is not None:
            if grabber_stopped:
                try:
                    self._cap.release()
                except Exception:
                    pass
            self._cap = None

    def _open_source(self, mode: str) -> None:
        """Open either live webcam ('camera') or looping video file ('video')."""
        self._release_capture()
        self._release_all_active_notes()
        self._reset_trackers()
        self._capture_error = None

        if mode == "camera":
            cap = _open_webcam(self.camera_index)
            if cap is not None:
                self._cap = cap
                self._grabber = _LatestFrameGrabber(cap)
                self._grabber_seq = 0
                self._source_mode = "camera"
                print(f"[piano_ws_server] Opened live webcam index {self.camera_index}")
                return
            if self.auto_fallback and self.demo_recording_path.is_file():
                print(
                    f"[piano_ws_server] Webcam {self.camera_index} unavailable; auto-falling back to demo recording."
                )
                mode = "video"
                self._active_video_path = self.demo_recording_path
            else:
                self._source_mode = "camera"
                self._capture_error = f"Webcam index {self.camera_index} could not be opened"
                print(f"[piano_ws_server] ERROR: {self._capture_error}")
                return

        # Video / demo recording playback mode
        target_video = self._active_video_path or self.demo_recording_path
        if not target_video.is_file():
            self._source_mode = "video"
            self._capture_error = f"Video file not found: {target_video}"
            print(f"[piano_ws_server] ERROR: {self._capture_error}")
            return

        cap = cv2.VideoCapture(str(target_video))
        if not cap.isOpened():
            self._source_mode = "video"
            self._capture_error = f"Failed to open video: {target_video}"
            print(f"[piano_ws_server] ERROR: {self._capture_error}")
            return

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        if not (5.0 <= fps <= 60.0):
            fps = 24.0
        self._video_fps = min(30.0, max(12.0, fps))
        self._cap = cap
        self._source_mode = "video"
        self._next_video_frame_t = time.monotonic()
        print(f"[piano_ws_server] Opened looping video: {target_video} ({self._video_fps:.1f} FPS)")

    def _reset_trackers(self) -> None:
        self._paper_bgr_ema = None
        self._last_keys_res = None
        self._last_hand_boxes = []
        self._last_keys_locked = 0
        if self._key_tracker is not None:
            self._key_tracker.reset()
        if self._engine is not None:
            self._engine.reset_temporal_state(keep_page=False)
        elif self._page_tracker is not None:
            self._page_tracker.reset()

    # ------------------------------------------------------------------
    # Command processing
    # ------------------------------------------------------------------

    def _drain_commands(self) -> bool:
        """Process all queued WS JSON commands. Returns True if an immediate status push is desired."""
        changed = False
        while True:
            try:
                cmd = self._cmd_queue.get_nowait()
            except queue.Empty:
                break

            action = str(cmd.get("action") or "").strip().lower()
            value = cmd.get("value")

            if action == "set_dark_boost":
                self._dark_mode_boost = bool(value)
                print(f"[piano_ws_server] command: darkModeBoost={self._dark_mode_boost}")
                changed = True

            elif action == "reset_keys":
                self._release_all_active_notes()
                self._reset_trackers()
                print("[piano_ws_server] command: reset_keys")
                changed = True

            elif action == "calibrate_c4":
                if self._engine is not None:
                    self._engine.start_calibration(now=time.monotonic())
                    print("[piano_ws_server] command: calibrate_c4 started")
                changed = True

            elif action == "set_bend_sim":
                req_mode = str(value or "none").strip().lower()
                if req_mode in VALID_BEND_MODES and req_mode != self.bend_sim:
                    self.bend_sim = req_mode
                    self._release_all_active_notes()
                    self._reset_trackers()
                    print(f"[piano_ws_server] command: bendSim={self.bend_sim}")
                    changed = True

            elif action == "set_source":
                req_src = str(value or "").strip().lower()
                if req_src in ("recording", "video", "demo"):
                    if self._active_video_path is None:
                        self._active_video_path = self.demo_recording_path
                    self._open_source("video")
                    changed = True
                elif req_src == "camera":
                    self._open_source("camera")
                    changed = True

            elif action == "start_recording":
                fps_est = float(self._current_fps) if self._current_fps > 0 else 20.0
                rel_dir = self._recorder.start(
                    self.recordings_dir,
                    fps_est,
                    key_tracker=self._key_tracker,
                )
                print(f"[piano_ws_server] command: start_recording -> {rel_dir} ({fps_est:.1f} FPS)")
                rec_tel = self._recorder.telemetry()
                with self._health_lock:
                    self._health.update(rec_tel)
                self.transport.update_health(self.get_health())
                changed = True

            elif action == "stop_recording":
                finished_dir = self._recorder.stop()
                print(f"[piano_ws_server] command: stop_recording -> {finished_dir}")
                rec_tel = self._recorder.telemetry()
                with self._health_lock:
                    self._health.update(rec_tel)
                self.transport.update_health(self.get_health())
                changed = True

        return changed

    # ------------------------------------------------------------------
    # Note transition emitters
    # ------------------------------------------------------------------

    def _emit_note_on(self, midi: int, velocity: float, hand: str, finger_id: int) -> None:
        vel_f = float(velocity)
        if not math.isfinite(vel_f):
            vel_f = 0.78
        self.transport.broadcast_json_threadsafe(
            {
                "type": "note_on",
                "midi": int(midi),
                "velocity": round(max(0.1, min(1.0, vel_f)), 3),
                "hand": hand,
                "fingerId": int(finger_id),
            },
            droppable=False,
        )

    def _emit_note_off(self, midi: int, finger_id: int) -> None:
        self.transport.broadcast_json_threadsafe(
            {
                "type": "note_off",
                "midi": int(midi),
                "fingerId": int(finger_id),
            },
            droppable=False,
        )

    def _release_all_active_notes(self) -> None:
        self._finger_prev_pressed.clear()
        if not self._finger_active_midi:
            return
        for fid, midi in list(self._finger_active_midi.items()):
            self._emit_note_off(midi, fid)
        self._finger_active_midi.clear()

    # ------------------------------------------------------------------
    # Main CV loop
    # ------------------------------------------------------------------

    def _read_next_frame(self) -> Optional[np.ndarray]:
        if self._source_mode == "camera":
            if self._grabber is None:
                return None
            ok, frame, _ts, seq = self._grabber.read_latest(self._grabber_seq, timeout=0.05)
            if ok and frame is not None:
                self._grabber_seq = seq
                return frame
            return None

        # Looping video mode with smooth real-time pacing
        if self._cap is None:
            return None

        now = time.monotonic()
        wait_s = self._next_video_frame_t - now
        if wait_s > 0.002:
            # Sleep in short slices so commands and shutdown stay responsive
            time.sleep(min(wait_s, 0.02))
            if time.monotonic() < self._next_video_frame_t:
                return None

        ok, frame = self._cap.read()
        if not ok or frame is None:
            # Seamless loop back to start
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._release_all_active_notes()
            if self._engine is not None:
                self._engine.reset_hands()
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.05)
                return None

        frame_period = 1.0 / self._video_fps
        now2 = time.monotonic()
        if now2 - self._next_video_frame_t > 0.25:
            self._next_video_frame_t = now2 + frame_period
        else:
            self._next_video_frame_t += frame_period
        return frame

    def _encode_and_publish_mjpeg(self, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        out = frame_bgr
        if w > 960:
            scale = 960.0 / float(w)
            out = cv2.resize(
                frame_bgr,
                (960, max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        ok, enc = cv2.imencode(
            ".jpg",
            out,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )
        if ok:
            self.transport.set_jpeg_frame_threadsafe(enc.tobytes())

    def _run_scaled_page_tracker(
        self,
        page_tracker: Any,
        work_frame: np.ndarray,
        *,
        use_fast_quality: bool,
        with_quality: bool,
    ) -> Tuple[Any, Any, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """Run PageTracker on a downscaled copy when localize_width < w_img, returning fresh full-res geometry."""
        h_img, w_img = work_frame.shape[:2]
        quality = None
        if with_quality:
            if use_fast_quality and self._fast_quality_fn is not None:
                quality = self._fast_quality_fn(work_frame)
            elif self._analyze_quality_fn is not None:
                quality = self._analyze_quality_fn(work_frame)

        if self.localize_width > 0 and w_img > self.localize_width:
            pw = int(self.localize_width)
            ph = max(1, int(round(h_img * float(pw) / float(w_img))))
            page_frame = cv2.resize(work_frame, (pw, ph), interpolation=cv2.INTER_AREA)
            if with_quality:
                if use_fast_quality and self._fast_quality_fn is not None:
                    page_quality = self._fast_quality_fn(page_frame)
                elif self._analyze_quality_fn is not None:
                    page_quality = self._analyze_quality_fn(page_frame)
                else:
                    page_quality = None
                page = page_tracker.update(page_frame, quality=page_quality, stateless=False)
            else:
                page = page_tracker.update(page_frame)

            sx = float(w_img) / float(pw)
            sy = float(h_img) / float(ph)
            S_up = np.diag([sx, sy, 1.0])
            S_down = np.diag([1.0 / sx, 1.0 / sy, 1.0])

            raw_corners = getattr(page, "corners_px", None)
            page_corners_px = (
                raw_corners.astype(np.float32) * np.array([sx, sy], dtype=np.float32)
                if raw_corners is not None
                else None
            )
            raw_h_n2c = getattr(page, "H_norm_to_cam", None)
            H_norm_to_px = (
                S_up @ np.asarray(raw_h_n2c, dtype=np.float64)
                if raw_h_n2c is not None
                else None
            )
            raw_h_c2n = getattr(page, "H_cam_to_norm", None)
            H_cam_to_norm = (
                np.asarray(raw_h_c2n, dtype=np.float64) @ S_down
                if raw_h_c2n is not None
                else None
            )
            return page, quality, page_corners_px, H_norm_to_px, H_cam_to_norm

        if with_quality:
            page = page_tracker.update(work_frame, quality=quality, stateless=False)
        else:
            page = page_tracker.update(work_frame)

        raw_corners = getattr(page, "corners_px", None)
        page_corners_px = raw_corners.copy() if raw_corners is not None else None
        raw_h_n2c = getattr(page, "H_norm_to_cam", None)
        H_norm_to_px = np.asarray(raw_h_n2c, dtype=np.float64).copy() if raw_h_n2c is not None else None
        raw_h_c2n = getattr(page, "H_cam_to_norm", None)
        H_cam_to_norm = np.asarray(raw_h_c2n, dtype=np.float64).copy() if raw_h_c2n is not None else None
        return page, quality, page_corners_px, H_norm_to_px, H_cam_to_norm

    def _broadcast_idle_telemetry(self) -> None:
        """Immediately push fresh recording/control telemetry while camera frame is temporarily paused."""
        rec_tel = self._recorder.telemetry()
        with self._health_lock:
            self._health.update(rec_tel)
            self._health["darkModeBoost"] = self._dark_mode_boost
            self._health["bendSim"] = self.bend_sim
            self._health["sourceMode"] = self._source_mode
            self._health["statusHz"] = self._status_hz_effective
            self._health["localizeWidth"] = self.localize_width
            snap = dict(self._health)
        self.transport.update_health(snap)

        if self._last_status_msg is not None:
            status_msg = dict(self._last_status_msg)
            status_msg.update(rec_tel)
            status_msg["darkModeBoost"] = self._dark_mode_boost
            status_msg["bendSim"] = self.bend_sim
            status_msg["sourceMode"] = self._source_mode
            status_msg["statusHz"] = self._status_hz_effective
            status_msg["localizeWidth"] = self.localize_width
        else:
            status_msg = {
                "type": "status",
                "state": snap.get("state", "SEARCHING"),
                "rawPageStatus": snap.get("rawPageStatus", "SEARCHING"),
                "fps": int(snap.get("fps", 0)),
                "dotsVisible": int(snap.get("dotsVisible", 0)),
                "keysLocked": int(snap.get("keysLocked", 0)),
                "totalKeys": int(snap.get("totalKeys", 25)),
                "bendRmsPx": float(snap.get("bendRmsPx", 0.0)),
                "bendMaxPx": float(snap.get("bendMaxPx", 0.0)),
                "isBent": bool(snap.get("isBent", False)),
                "calibrated": bool(snap.get("calibrated", False)),
                "darkModeBoost": self._dark_mode_boost,
                "videoUrl": self.video_url,
                "sourceMode": self._source_mode,
                "bendSim": self.bend_sim,
                "statusHz": self._status_hz_effective,
                "localizeWidth": self.localize_width,
                "shadowModel": self._shadow_model_name,
                "shadowModelLoaded": self._shadow_model_loaded,
                "shadowLatencyMs": round(float(self._shadow_latency_ms), 2),
                **rec_tel,
                "activeFingers": [],
                "keys": [],
            }
        self._last_status_msg = status_msg
        self.transport.broadcast_json_threadsafe(
            status_msg,
            droppable=True,
            cache_as_status=True,
        )
        self._last_status_sent_t = time.monotonic()

    def _run_loop(self) -> None:
        self._open_source(self._source_mode)
        if self.auto_record and self._capture_error is None:
            fps_est = float(self._video_fps) if self._source_mode == "video" and self._video_fps > 0 else 20.0
            rel_dir = self._recorder.start(
                self.recordings_dir,
                fps_est,
                key_tracker=self._key_tracker,
            )
            print(f"[piano_ws_server] --record active: auto-recording -> {rel_dir} ({fps_est:.1f} FPS)")
            rec_tel = self._recorder.telemetry()
            with self._health_lock:
                self._health.update(rec_tel)
            self.transport.update_health(self.get_health())
        last_placeholder_t = 0.0
        pending_force_status = False

        try:
            while not self._stop_event.is_set():
                try:
                    if self._drain_commands():
                        pending_force_status = True

                    frame = self._read_next_frame()
                    if frame is None or getattr(frame, "size", 0) == 0 or frame.ndim < 2 or frame.shape[0] <= 0 or frame.shape[1] <= 0:
                        if self._capture_error is not None:
                            now = time.monotonic()
                            if pending_force_status or (now - last_placeholder_t > 0.5):
                                placeholder = _make_placeholder_frame(
                                    self._capture_error,
                                    "Switch source to Demo Video in HUD or launch with --demo-recording",
                                )
                                self._encode_and_publish_mjpeg(placeholder)
                                self._publish_error_status()
                                last_placeholder_t = now
                                pending_force_status = False
                            time.sleep(0.05)
                        else:
                            if pending_force_status:
                                self._broadcast_idle_telemetry()
                                pending_force_status = False
                            time.sleep(0.004)
                        continue

                    # Cap oversized live camera feeds (e.g. 1080p/4K Continuity Camera) to 1280px wide
                    if self._source_mode == "camera" and frame.shape[1] > 1280:
                        ch, cw = frame.shape[:2]
                        frame = cv2.resize(
                            frame,
                            (1280, max(1, int(round(ch * 1280.0 / float(cw))))),
                            interpolation=cv2.INTER_AREA,
                        )

                    force_status = pending_force_status
                    pending_force_status = False

                    now_t = time.monotonic()
                    self._fps_times.append(now_t)
                    if len(self._fps_times) >= 2:
                        span = self._fps_times[-1] - self._fps_times[0]
                        if span > 1e-3:
                            self._current_fps = int(round((len(self._fps_times) - 1) / span))

                    # 1. Optional dark mode boost + synthetic bend warp BEFORE tracking
                    work_frame = frame
                    if self._dark_mode_boost:
                        work_frame = _apply_dark_mode_boost(work_frame)

                    if self.bend_sim != "none" and self._apply_bend_fn is not None:
                        try:
                            work_frame = self._apply_bend_fn(
                                work_frame,
                                self.bend_sim,
                                strength=self.bend_strength,
                            )
                        except TypeError:
                            work_frame = self._apply_bend_fn(work_frame, self.bend_sim)

                    h_img, w_img = work_frame.shape[:2]

                    # 2. Run scaled HACKA_2 PageTracker on unmodified work_frame, then paper-anchored WB
                    # and overlapped IndividualKeyTracker + HandPianoTracker!
                    skeletons: List[Any] = []
                    fingers: List[Any] = []
                    calibrated = False
                    hand_boxes: List[Tuple[int, int, int, int]] = []
                    proc_frame = work_frame

                    if self._engine is not None:
                        use_fast_q = self._engine.hand_tracker.hand_backend in (
                            "sheet",
                            "sheet_v8",
                            "hybrid",
                        )
                        (
                            page,
                            quality,
                            page_corners_px,
                            H_norm_to_px,
                            H_cam_to_norm,
                        ) = self._run_scaled_page_tracker(
                            self._engine.page_tracker,
                            work_frame,
                            use_fast_quality=use_fast_q,
                            with_quality=True,
                        )
                        raw_page_status = str(getattr(page, "status", "SEARCHING"))
                        has_h = bool(page.has_homography) and (H_cam_to_norm is not None)

                        # Paper-anchored White Balance using locked white keys or full-res homography
                        # (keeps work_frame natural/original for PageTracker, MJPEG display, and raw_cam.mp4!)
                        paper_bgr_cur = _estimate_paper_bgr(
                            work_frame,
                            keys_res=self._last_keys_res,
                            H_norm_to_px=H_norm_to_px,
                            hand_boxes=self._last_hand_boxes,
                        )
                        if paper_bgr_cur is not None:
                            if self._paper_bgr_ema is None:
                                self._paper_bgr_ema = paper_bgr_cur.copy()
                            else:
                                self._paper_bgr_ema = (
                                    0.22 * paper_bgr_cur + 0.78 * self._paper_bgr_ema
                                ).astype(np.float32)
                        if self._paper_bgr_ema is not None:
                            proc_frame = _apply_paper_white_balance(work_frame, self._paper_bgr_ema)
                        hand_quality = (
                            self._fast_quality_fn(proc_frame)
                            if (proc_frame is not work_frame and self._fast_quality_fn is not None)
                            else quality
                        )

                        allow_2of4_bypass = (
                            raw_page_status in ("2/4", "HOLD")
                            and has_h
                            and (bool(getattr(page, "key_lock_active", False)) or self._last_keys_locked >= 16)
                        )
                        should_run_hands = has_h and (
                            raw_page_status in ("4/4", "3/4", "LOCKED") or allow_2of4_bypass
                        )

                        if should_run_hands:
                            # Overlap IndividualKeyTracker.update (CPU OpenCV) with HandPianoTracker.update
                            ikt_fut = None
                            if not self._stop_event.is_set():
                                try:
                                    ikt_fut = self._ikt_executor.submit(
                                        self._key_tracker.update,
                                        work_frame,
                                        H_norm_to_px,
                                        list(self._last_hand_boxes),
                                    )
                                except RuntimeError:
                                    ikt_fut = None
                            try:
                                eff_page_status = (
                                    "3/4" if raw_page_status in ("2/4", "HOLD") else raw_page_status
                                )
                                skeletons, fingers, _stale_released = self._engine.hand_tracker.update(
                                    proc_frame,
                                    page_corners_px,
                                    H_cam_to_norm,
                                    quality=hand_quality,
                                    now=now_t,
                                    stateless=False,
                                    page_status=eff_page_status,
                                )
                                if self._engine.calibration_session.is_active:
                                    cal_status = self._engine.calibration_session.step(
                                        fingers, H_cam_to_norm, now=now_t
                                    )
                                else:
                                    cal_status = self._engine.calibration_session.status()
                                hand_boxes = _extract_hand_boxes(skeletons, fingers, w_img, h_img)
                            finally:
                                if ikt_fut is not None:
                                    keys_res = ikt_fut.result()
                                else:
                                    keys_res = self._key_tracker.update(
                                        work_frame, H_norm_to_px, list(self._last_hand_boxes)
                                    )
                        else:
                            hold_boxes = (
                                list(self._last_hand_boxes)
                                if raw_page_status in ("2/4", "HOLD")
                                else []
                            )
                            keys_res = self._key_tracker.update(work_frame, H_norm_to_px, hold_boxes)
                            # Second-chance 2/4 or HOLD recovery if IndividualKeyTracker just locked >= 16 keys
                            if raw_page_status in ("2/4", "HOLD") and has_h and keys_res.keys_locked >= 16:
                                skeletons, fingers, _stale_released = self._engine.hand_tracker.update(
                                    proc_frame,
                                    page_corners_px,
                                    H_cam_to_norm,
                                    quality=hand_quality,
                                    now=now_t,
                                    stateless=False,
                                    page_status="3/4",
                                )
                                if self._engine.calibration_session.is_active:
                                    cal_status = self._engine.calibration_session.step(
                                        fingers, H_cam_to_norm, now=now_t
                                    )
                                else:
                                    cal_status = self._engine.calibration_session.status()
                                hand_boxes = _extract_hand_boxes(skeletons, fingers, w_img, h_img)
                            else:
                                self._engine.hand_tracker.reset_hands()
                                cal_status = self._engine.calibration_session.status()

                        if cal_status is not None:
                            calibrated = bool(
                                getattr(cal_status, "state", "") == "DONE"
                                or getattr(self._engine.litert_detector, "is_calibrated", False)
                            )
                        else:
                            calibrated = bool(page.has_homography)
                    else:
                        (
                            page,
                            _quality,
                            _page_corners_px,
                            H_norm_to_px,
                            _H_cam_to_norm,
                        ) = self._run_scaled_page_tracker(
                            self._page_tracker,
                            work_frame,
                            use_fast_quality=False,
                            with_quality=False,
                        )
                        raw_page_status = str(getattr(page, "status", "SEARCHING"))
                        calibrated = bool(page.has_homography)
                        keys_res = self._key_tracker.update(work_frame, H_norm_to_px, [])

                    self._last_keys_res = keys_res
                    self._last_hand_boxes = hand_boxes
                    self._last_keys_locked = int(keys_res.keys_locked)

                    # 4. Map fingertips via IndividualKeyTracker (exact bent-key polygons!) + BentContactShadowDetector
                    suppress_new = (raw_page_status == "HOLD") and (keys_res.keys_locked < 16)
                    active_fingers_payload: List[Dict[str, Any]] = []
                    recording_fingers: List[Dict[str, Any]] = []
                    seen_finger_ids: Set[int] = set()
                    active_midis: Set[int] = set()
                    frame_shadow_latencies: List[float] = []
                    sheet_is_bent = bool(keys_res.is_bent)

                    for idx, f in enumerate(fingers):
                        tip_px = getattr(f, "tip_px", None)
                        tip_valid = False
                        tx, ty = 0.0, 0.0
                        if tip_px is not None:
                            try:
                                if len(tip_px) >= 2:
                                    tx = float(tip_px[0])
                                    ty = float(tip_px[1])
                                    tip_valid = math.isfinite(tx) and math.isfinite(ty)
                            except (TypeError, ValueError):
                                tip_valid = False
                        if not tip_valid:
                            continue

                        fid = _finger_numeric_id(f, idx)
                        seen_finger_ids.add(fid)

                        x_norm = _clamp01(tx / max(1.0, float(w_img)))
                        y_norm = _clamp01(ty / max(1.0, float(h_img)))

                        indiv_hit = self._key_tracker.map_point_px(tx, ty, keys_res)
                        midi_val: Optional[int] = None
                        if indiv_hit is not None:
                            midi_val = int(indiv_hit.midi)
                        elif getattr(f, "hit", None) is not None and (
                            not sheet_is_bent or keys_res.keys_locked < 16
                        ):
                            midi_val = int(f.hit.key.midi)

                        matched_key = keys_res.keys_by_midi.get(midi_val) if midi_val is not None else None
                        key_quad_px = matched_key.quad_px if matched_key is not None else None
                        dip_px = _find_dip_px(f, skeletons, (tx, ty))
                        raw_scale = getattr(f, "s_finger_px", 0.0)
                        finger_scale_px = float(raw_scale) if raw_scale and float(raw_scale) > 4.0 else None

                        shadow_pred = None
                        if self._shadow_detector is not None:
                            try:
                                shadow_pred = self._shadow_detector.predict(
                                    proc_frame,
                                    (tx, ty),
                                    dip_px=dip_px,
                                    key_quad_px=key_quad_px,
                                    finger_scale_px=finger_scale_px,
                                )
                                if math.isfinite(float(shadow_pred.latency_ms)):
                                    frame_shadow_latencies.append(float(shadow_pred.latency_ms))
                            except Exception:
                                shadow_pred = None

                        shadow_valid = shadow_pred is not None and math.isfinite(float(shadow_pred.prob))
                        shadow_prob = _clamp01(float(shadow_pred.prob)) if shadow_valid else 0.0

                        tip_uv = getattr(f, "tip_uv", None)
                        u_val, v_val = x_norm, y_norm
                        if tip_uv is not None:
                            try:
                                if len(tip_uv) >= 2:
                                    u_cand = float(tip_uv[0])
                                    v_cand = float(tip_uv[1])
                                    if math.isfinite(u_cand) and math.isfinite(v_cand):
                                        u_val = _clamp01(u_cand)
                                        v_val = _clamp01(v_cand)
                            except (TypeError, ValueError):
                                pass

                        h2_pressed = bool(getattr(f, "is_pressed", False))
                        was_pressed = self._finger_prev_pressed.get(fid, False)

                        if midi_val is None:
                            is_pressed = False
                        elif self.contact_mode == "hacka2" or not shadow_valid:
                            is_pressed = h2_pressed
                        elif self.contact_mode == "shadow":
                            is_dark_k = bool(
                                getattr(
                                    shadow_pred,
                                    "is_dark_key",
                                    matched_key.is_black if matched_key is not None else False,
                                )
                            )
                            th = _resolve_shadow_threshold(self._shadow_detector, shadow_pred, is_dark_k)
                            rel_th = max(0.15, th - 0.12)
                            is_pressed = shadow_prob >= rel_th if was_pressed else shadow_prob >= th
                        else:
                            # Non-veto complementary hybrid fusion:
                            # Confident HACKA_2 presses are NEVER unilaterally vetoed by ShadowNet;
                            # ShadowNet complements & rescues bent-paper presses cleanly.
                            is_dark_k = bool(
                                getattr(
                                    shadow_pred,
                                    "is_dark_key",
                                    matched_key.is_black if matched_key is not None else False,
                                )
                            )
                            th = _resolve_shadow_threshold(self._shadow_detector, shadow_pred, is_dark_k)
                            s_norm = _normalize_shadow_prob(shadow_prob, th)
                            raw_h2_conf = getattr(f, "press_confidence", None)
                            if raw_h2_conf is None:
                                h2_conf = 0.85 if h2_pressed else 0.15
                            else:
                                h2_conf = _clamp01(float(raw_h2_conf))
                                if h2_pressed:
                                    h2_conf = max(h2_conf, 0.58)
                            w_shadow = 0.55 if sheet_is_bent else 0.38
                            fused = w_shadow * s_norm + (1.0 - w_shadow) * h2_conf
                            strong_shadow_press = (
                                shadow_prob >= min(0.92, max(0.62, th + 0.18))
                            ) or (s_norm >= 0.80)
                            if was_pressed:
                                is_pressed = (
                                    (h2_pressed and h2_conf >= 0.45)
                                    or (fused >= 0.42)
                                    or (shadow_prob >= min(0.84, max(0.48, th + 0.08)))
                                    or (s_norm >= 0.62)
                                )
                            else:
                                is_pressed = (
                                    (h2_pressed and h2_conf >= 0.52)
                                    or (fused >= 0.56)
                                    or strong_shadow_press
                                )

                        hand_str = (
                            "left" if str(getattr(f, "hand_label", "Right")).lower().startswith("l") else "right"
                        )
                        vel = float(getattr(f, "velocity", 0.0) or getattr(f, "press_velocity", 0.78) or 0.78)
                        if not math.isfinite(vel):
                            vel = 0.78

                        prev_midi = self._finger_active_midi.get(fid)
                        self._finger_prev_pressed[fid] = bool(
                            is_pressed and (not suppress_new or prev_midi is not None)
                        )
                        if is_pressed and midi_val is not None:
                            active_midis.add(midi_val)
                            if prev_midi is None:
                                if not suppress_new:
                                    self._finger_active_midi[fid] = midi_val
                                    self._emit_note_on(midi_val, vel, hand_str, fid)
                            elif prev_midi != midi_val:
                                self._emit_note_off(prev_midi, fid)
                                if not suppress_new:
                                    self._finger_active_midi[fid] = midi_val
                                    self._emit_note_on(midi_val, vel, hand_str, fid)
                                else:
                                    self._finger_active_midi.pop(fid, None)
                        else:
                            if prev_midi is not None:
                                self._emit_note_off(prev_midi, fid)
                                self._finger_active_midi.pop(fid, None)

                        sh_int = (
                            _clamp01(float(shadow_pred.shadow_intensity))
                            if shadow_valid and shadow_pred is not None and math.isfinite(float(shadow_pred.shadow_intensity))
                            else None
                        )
                        finger_entry: Dict[str, Any] = {
                            "id": fid,
                            "u": round(u_val, 4),
                            "v": round(v_val, 4),
                            "xNorm": round(x_norm, 4),
                            "yNorm": round(y_norm, 4),
                            "pressed": is_pressed,
                        }
                        rec_finger: Dict[str, Any] = {
                            "id": fid,
                            "tip_px": [round(tx, 1), round(ty, 1)],
                            "pressed": is_pressed,
                            "midi": midi_val,
                            "shadow_prob": round(shadow_prob, 3) if shadow_valid else None,
                            "shadow_intensity": round(sh_int, 3) if sh_int is not None else None,
                        }
                        if midi_val is not None:
                            finger_entry["midi"] = midi_val
                        if shadow_valid:
                            finger_entry["shadowProb"] = round(shadow_prob, 3)
                            if sh_int is not None:
                                finger_entry["shadowIntensity"] = round(sh_int, 3)
                        active_fingers_payload.append(finger_entry)
                        recording_fingers.append(rec_finger)

                    if frame_shadow_latencies:
                        mean_lat = float(sum(frame_shadow_latencies)) / float(len(frame_shadow_latencies))
                        if self._shadow_latency_ms <= 0.0:
                            self._shadow_latency_ms = mean_lat
                        else:
                            self._shadow_latency_ms = 0.35 * mean_lat + 0.65 * self._shadow_latency_ms

                    # Release any finger that disappeared from view this frame
                    for fid in list(self._finger_prev_pressed.keys()):
                        if fid not in seen_finger_ids:
                            self._finger_prev_pressed.pop(fid, None)
                    for fid in list(self._finger_active_midi.keys()):
                        if fid not in seen_finger_ids:
                            old_midi = self._finger_active_midi.pop(fid)
                            self._emit_note_off(old_midi, fid)

                    # 5. Derive unified UI lock state
                    page_status = str(getattr(page, "status", "SEARCHING"))
                    if page_status in ("LOCKED", "4/4", "3/4") or (
                        keys_res.keys_locked >= 12 and keys_res.source_mode != "held"
                    ):
                        ui_state = "LOCKED"
                    elif page_status in ("2/4", "HOLD") or keys_res.source_mode == "held":
                        ui_state = "HOLD"
                    else:
                        ui_state = "SEARCHING"

                    dots_visible = int(getattr(page, "visible_count", 0))
                    bend_rms = round(float(keys_res.bend_rms_px), 2)
                    bend_max = round(float(keys_res.bend_max_px), 2)
                    is_bent = bool(keys_res.is_bent)
                    keys_locked = int(keys_res.keys_locked)
                    total_keys = int(keys_res.total_keys)
                    shadow_lat = round(float(self._shadow_latency_ms), 2)

                    # 6. Enqueue non-blocking dual-stream MP4 + events.jsonl write if recording is active
                    if self._recorder.is_active:
                        self._recorder.write_frame(
                            work_frame,
                            keys_res,
                            active_midis,
                            recording_fingers,
                            ui_state=ui_state,
                            fps=self._current_fps,
                            shadow_model_loaded=self._shadow_model_loaded,
                            shadow_latency_ms=shadow_lat,
                            event_record={
                                "page_status": ui_state,
                                "rawPageStatus": raw_page_status,
                                "keys_locked": keys_locked,
                                "bend_max_px": bend_max,
                                "is_bent": is_bent,
                                "active_midis": sorted(active_midis),
                                "fingers": recording_fingers,
                            },
                        )

                    # 7. Encode & publish MJPEG frame
                    if self.draw_overlay and hasattr(self._key_tracker, "draw_overlay"):
                        vis_frame = self._key_tracker.draw_overlay(
                            work_frame.copy(),
                            keys_res,
                            active_midis=active_midis,
                        )
                    else:
                        vis_frame = work_frame
                    self._encode_and_publish_mjpeg(vis_frame)

                    # 8. Update /health telemetry on every frame
                    rec_tel = self._recorder.telemetry()
                    health_snap = {
                        "ok": True,
                        "fps": self._current_fps,
                        "state": ui_state,
                        "rawPageStatus": raw_page_status,
                        "dotsVisible": dots_visible,
                        "keysLocked": keys_locked,
                        "totalKeys": total_keys,
                        "bendRmsPx": bend_rms,
                        "bendMaxPx": bend_max,
                        "isBent": is_bent,
                        "sourceMode": self._source_mode,
                        "bendSim": self.bend_sim,
                        "calibrated": calibrated,
                        "darkModeBoost": self._dark_mode_boost,
                        "contactMode": self.contact_mode,
                        "statusHz": self._status_hz_effective,
                        "localizeWidth": self.localize_width,
                        "shadowModel": self._shadow_model_name,
                        "shadowModelLoaded": self._shadow_model_loaded,
                        "shadowLatencyMs": shadow_lat,
                        "trackerMode": str(getattr(keys_res, "source_mode", "")),
                        "processingMs": round(float(getattr(keys_res, "processing_ms", 0.0)), 2),
                        **rec_tel,
                    }
                    with self._health_lock:
                        self._health = health_snap
                    self.transport.update_health(health_snap)

                    # 9. Broadcast throttled status JSON (30-60 Hz)
                    if force_status or (now_t - self._last_status_sent_t) >= self.status_interval:
                        keys_payload = [
                            {
                                "midi": int(k.midi),
                                "noteName": str(k.note_name),
                                "isBlack": bool(k.is_black),
                                "quadNorm": [
                                    [round(float(pt[0]), 4), round(float(pt[1]), 4)] for pt in k.quad_norm
                                ],
                                "confidence": round(float(k.confidence), 3),
                                "occluded": bool(k.occluded),
                                "deviationPx": round(float(k.deviation_px), 2),
                            }
                            for k in keys_res.keys
                        ]

                        status_msg = {
                            "type": "status",
                            "state": ui_state,
                            "rawPageStatus": raw_page_status,
                            "fps": self._current_fps,
                            "dotsVisible": dots_visible,
                            "keysLocked": keys_locked,
                            "totalKeys": total_keys,
                            "bendRmsPx": bend_rms,
                            "bendMaxPx": bend_max,
                            "isBent": is_bent,
                            "calibrated": calibrated,
                            "darkModeBoost": self._dark_mode_boost,
                            "videoUrl": self.video_url,
                            "sourceMode": self._source_mode,
                            "bendSim": self.bend_sim,
                            "statusHz": self._status_hz_effective,
                            "localizeWidth": self.localize_width,
                            "shadowModel": self._shadow_model_name,
                            "shadowModelLoaded": self._shadow_model_loaded,
                            "shadowLatencyMs": shadow_lat,
                            **rec_tel,
                            "activeFingers": active_fingers_payload,
                            "keys": keys_payload,
                        }
                        self._last_status_msg = status_msg
                        self.transport.broadcast_json_threadsafe(
                            status_msg,
                            droppable=True,
                            cache_as_status=True,
                        )
                        self._last_status_sent_t = now_t
                except Exception as exc:
                    print(f"[piano_ws_server] Frame processing error: {exc}")
                    time.sleep(0.01)
        finally:
            self._release_all_active_notes()
            self._recorder.stop()
            self._release_capture()

    def _publish_error_status(self) -> None:
        shadow_lat = round(float(self._shadow_latency_ms), 2)
        rec_tel = self._recorder.telemetry()
        health_snap = {
            "ok": False,
            "error": self._capture_error,
            "fps": 0,
            "state": "SEARCHING",
            "rawPageStatus": "SEARCHING",
            "keysLocked": 0,
            "totalKeys": 25,
            "bendRmsPx": 0.0,
            "bendMaxPx": 0.0,
            "isBent": False,
            "sourceMode": self._source_mode,
            "bendSim": self.bend_sim,
            "calibrated": False,
            "darkModeBoost": self._dark_mode_boost,
            "contactMode": self.contact_mode,
            "statusHz": self._status_hz_effective,
            "localizeWidth": self.localize_width,
            "shadowModel": self._shadow_model_name,
            "shadowModelLoaded": self._shadow_model_loaded,
            "shadowLatencyMs": shadow_lat,
            **rec_tel,
        }
        with self._health_lock:
            self._health = health_snap
        self.transport.update_health(health_snap)
        status_msg = {
            "type": "status",
            "state": "SEARCHING",
            "rawPageStatus": "SEARCHING",
            "fps": 0,
            "dotsVisible": 0,
            "keysLocked": 0,
            "totalKeys": 25,
            "bendRmsPx": 0.0,
            "bendMaxPx": 0.0,
            "isBent": False,
            "calibrated": False,
            "darkModeBoost": self._dark_mode_boost,
            "videoUrl": self.video_url,
            "sourceMode": self._source_mode,
            "bendSim": self.bend_sim,
            "statusHz": self._status_hz_effective,
            "localizeWidth": self.localize_width,
            "shadowModel": self._shadow_model_name,
            "shadowModelLoaded": self._shadow_model_loaded,
            "shadowLatencyMs": shadow_lat,
            **rec_tel,
            "activeFingers": [],
            "keys": [],
        }
        self._last_status_msg = status_msg
        self.transport.broadcast_json_threadsafe(
            status_msg,
            droppable=True,
            cache_as_status=True,
        )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live Camera + Per-Key Bent-Paper CV + WebSocket/MJPEG Backend"
    )
    parser.add_argument(
        "--hacka2-dir",
        type=Path,
        default=DEFAULT_HACKA2_DIR,
        help=f"Path to HACKA_2 repository (default: {DEFAULT_HACKA2_DIR})",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Live webcam index (default: 0)",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Optional MP4/AVI path for offline/headless looping replay",
    )
    parser.add_argument(
        "--demo-recording",
        action="store_true",
        help="Shortcut to stream <hacka2-dir>/recordings/session_20261202_1815/raw_cam.mp4",
    )
    parser.add_argument(
        "--auto-fallback",
        action="store_true",
        help="Automatically fall back to demo recording if live webcam fails to open",
    )
    parser.add_argument(
        "--simulate-bend",
        choices=list(VALID_BEND_MODES),
        default="none",
        help="Apply live synthetic paper bend deformation before tracking (default: none)",
    )
    parser.add_argument(
        "--bend-strength",
        type=float,
        default=1.0,
        help="Synthetic bend strength multiplier (default: 1.0)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Bind host for WebSocket & HTTP servers (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--public-host",
        type=str,
        default="localhost",
        help="Hostname advertised in status.videoUrl (default: localhost)",
    )
    parser.add_argument("--ws-port", type=int, default=8765, help="WebSocket port (default: 8765)")
    parser.add_argument("--http-port", type=int, default=8766, help="HTTP MJPEG/health port (default: 8766)")
    parser.add_argument(
        "--draw-overlay",
        action="store_true",
        help="Bake OpenCV key polygons into MJPEG frames (default: False; UI renders SVG overlay)",
    )
    parser.add_argument(
        "--no-hand-tracker",
        action="store_true",
        help="Skip MediaPipe/LiteRT hand tracking (fast per-key testing mode)",
    )
    parser.add_argument(
        "--hand-backend",
        choices=["hybrid", "sheet", "mediapipe"],
        default="hybrid",
        help="HACKA_2 hand contact backend (default: hybrid)",
    )
    parser.add_argument(
        "--contact-mode",
        choices=list(VALID_CONTACT_MODES),
        default="hybrid",
        help="Fingertip contact decision mode: hybrid (BentContactShadowNet + HACKA_2), shadow, or hacka2 (default: hybrid)",
    )
    parser.add_argument(
        "--shadow-model",
        type=Path,
        default=None,
        help="Optional path to bent_contact_shadow.tflite (default: backend/models/bent_contact_shadow.tflite)",
    )
    parser.add_argument(
        "--shadow-int8",
        action="store_true",
        help="Use INT8 quantized BentContactShadowNet model (bent_contact_shadow_int8.tflite)",
    )
    parser.add_argument(
        "--recordings-dir",
        type=Path,
        default=DEFAULT_RECORDINGS_DIR,
        help=f"Output directory for live session recordings (default: {DEFAULT_RECORDINGS_DIR})",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Automatically start session recording (raw_cam.mp4, overlay_cam.mp4, events.jsonl) on launch",
    )
    parser.add_argument(
        "--localize-width",
        type=int,
        default=960,
        help="Target width for fast scaled PageTracker localization (0 = full-res, default: 960)",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=75,
        help="MJPEG JPEG quality 40..95 (default: 75)",
    )
    parser.add_argument(
        "--status-hz",
        type=float,
        default=30.0,
        help="WebSocket status broadcast rate in Hz, 5..60 (default: 30.0)",
    )
    return parser.parse_args(argv)


class _TtyQuitWatcher:
    """Non-blocking TTY stdin listener: pressing 'q'/'Q' triggers clean shutdown.

    Automatically skips when stdin is not an interactive TTY (e.g. daemon/redirected).
    """

    def __init__(self, on_quit: Callable[[], None]) -> None:
        self._on_quit = on_quit
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        try:
            if sys.stdin is None or not sys.stdin.isatty():
                return
            fd = sys.stdin.fileno()
        except Exception:
            return
        self._thread = threading.Thread(
            target=self._run, args=(fd,), name="tty-quit-watcher", daemon=True
        )
        self._thread.start()

    def _run(self, fd: int) -> None:
        old_attrs = None
        termios_mod = None
        try:
            import termios  # type: ignore
            import tty  # type: ignore

            termios_mod = termios
            old_attrs = termios.tcgetattr(fd)
            tty.setcbreak(fd)
        except Exception:
            old_attrs = None
            termios_mod = None

        try:
            while not self._stop.is_set():
                try:
                    ready, _, _ = select.select([fd], [], [], 0.15)
                except Exception:
                    break
                if not ready:
                    continue
                try:
                    ch = sys.stdin.read(1)
                except Exception:
                    break
                if not ch:
                    break
                if ch in ("q", "Q"):
                    print("\n[piano_ws_server] 'q' pressed in terminal — exiting cleanly...")
                    self._on_quit()
                    break
        finally:
            if termios_mod is not None and old_attrs is not None:
                try:
                    termios_mod.tcsetattr(fd, termios_mod.TCSADRAIN, old_attrs)
                except Exception:
                    pass

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.4)


async def _run_server(args: argparse.Namespace) -> int:
    hacka2_dir = args.hacka2_dir.resolve()
    demo_path = hacka2_dir / DEFAULT_DEMO_REL
    if not demo_path.is_file():
        local_demo = REPO_ROOT / "recordings" / "session_20261212_163636" / "raw_cam.mp4"
        if local_demo.is_file():
            demo_path = local_demo
    video_path = args.video
    if args.demo_recording and video_path is None:
        video_path = demo_path

    loop = asyncio.get_running_loop()
    stop_future: asyncio.Future[None] = loop.create_future()

    def _set_stop() -> None:
        if not stop_future.done():
            stop_future.set_result(None)

    def _request_stop() -> None:
        if loop.is_closed():
            return
        loop.call_soon_threadsafe(_set_stop)

    pipeline_ref: Dict[str, PianoVisionPipeline] = {}

    def on_command(cmd: Dict[str, Any]) -> None:
        action = str(cmd.get("action") or "").strip().lower()
        if action == "shutdown":
            print("[piano_ws_server] Shutdown requested via WebSocket command")
            _request_stop()
            return
        pipe = pipeline_ref.get("pipeline")
        if pipe is not None:
            pipe.enqueue_command(cmd)

    def on_http_shutdown() -> None:
        print("[piano_ws_server] Shutdown requested via HTTP POST /shutdown")
        _request_stop()

    def health_provider() -> Dict[str, Any]:
        pipe = pipeline_ref.get("pipeline")
        if pipe is not None:
            return pipe.get_health()
        return {"ok": True, "state": "SEARCHING"}

    transport = RealtimeTransportServer(
        host=args.host,
        ws_port=args.ws_port,
        http_port=args.http_port,
        on_command=on_command,
        health_provider=health_provider,
        on_shutdown=on_http_shutdown,
    )

    pipeline = PianoVisionPipeline(
        transport=transport,
        hacka2_dir=hacka2_dir,
        camera_index=args.camera,
        video_path=video_path,
        demo_recording_path=demo_path,
        auto_fallback=args.auto_fallback,
        simulate_bend=args.simulate_bend,
        bend_strength=args.bend_strength,
        draw_overlay=args.draw_overlay,
        no_hand_tracker=args.no_hand_tracker,
        hand_backend=args.hand_backend,
        contact_mode=args.contact_mode,
        shadow_model_path=args.shadow_model,
        shadow_int8=args.shadow_int8,
        recordings_dir=args.recordings_dir,
        auto_record=args.record,
        localize_width=args.localize_width,
        public_host=args.public_host,
        http_port=args.http_port,
        jpeg_quality=args.jpeg_quality,
        status_hz=args.status_hz,
    )
    pipeline_ref["pipeline"] = pipeline

    await transport.start()
    print(f"[piano_ws_server] WebSocket listening on ws://{args.host}:{args.ws_port}")
    print(
        f"[piano_ws_server] HTTP listening on http://{args.host}:{args.http_port} "
        f"(/video, /frame.jpg, /health, POST /record/start, POST /record/stop, POST /shutdown)"
    )

    pipeline.start()
    tty_watcher = _TtyQuitWatcher(_request_stop)
    tty_watcher.start()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _set_stop)
        except NotImplementedError:
            pass

    try:
        await stop_future
    except asyncio.CancelledError:
        pass
    finally:
        print("\n[piano_ws_server] Shutting down...")
        tty_watcher.stop()
        pipeline.stop()
        await transport.stop()
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    try:
        return asyncio.run(_run_server(args))
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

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
from pathlib import Path
import queue
import signal
import sys
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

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
        self._thread = threading.Thread(target=self._run, name="webcam-grabber", daemon=True)
        self._thread.start()

    def _run(self) -> None:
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

    def read_latest(
        self, last_seq: int, timeout: float = 0.05
    ) -> Tuple[bool, Optional[np.ndarray], float, int]:
        with self._cond:
            if self._seq == last_seq and not self._stop.is_set():
                self._cond.wait(timeout=timeout)
            if self._seq != last_seq and self._latest_frame is not None:
                return True, self._latest_frame, self._latest_ts, self._seq
            return False, None, time.monotonic(), self._seq

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=1.0)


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
    return max(0.0, min(1.0, float(v)))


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


def _normalize_shadow_prob(prob: float, threshold: float) -> float:
    """Piecewise-linearly map calibrated shadow prob so threshold -> 0.50."""
    p = _clamp01(prob)
    th = max(0.05, min(0.95, float(threshold)))
    if p <= th:
        return 0.5 * (p / th)
    return 0.5 + 0.5 * ((p - th) / (1.0 - th))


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
        public_host: str = "localhost",
        http_port: int = 8766,
        jpeg_quality: int = 75,
        status_hz: float = 18.0,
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
        self.video_url = f"http://{public_host}:{int(http_port)}/video"
        self.jpeg_quality = max(40, min(95, int(jpeg_quality)))
        self.status_interval = 1.0 / max(5.0, min(30.0, float(status_hz)))

        self._stop_event = threading.Event()
        self._cmd_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None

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
        self._shadow_detector: Any = None
        self._shadow_model_loaded: bool = False
        self._shadow_model_name: Optional[str] = None
        self._shadow_latency_ms: float = 0.0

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
            "shadowModel": None,
            "shadowModelLoaded": False,
            "shadowLatencyMs": 0.0,
        }

    # ------------------------------------------------------------------
    # Public thread-safe controls
    # ------------------------------------------------------------------

    def enqueue_command(self, cmd: Dict[str, Any]) -> None:
        self._cmd_queue.put(cmd)

    def get_health(self) -> Dict[str, Any]:
        with self._health_lock:
            return dict(self._health)

    def start(self) -> None:
        self._init_engines()
        self._thread = threading.Thread(target=self._run_loop, name="piano-cv-loop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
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
            print(
                f"[piano_ws_server] Loaded {self._shadow_model_name} "
                f"({info.get('quantization', 'fp32')}, runtime={info.get('runtime', 'litert')}, "
                f"contact_mode={self.contact_mode}, threshold={detector.threshold:.2f})"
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

    def _release_capture(self) -> None:
        if self._grabber is not None:
            try:
                self._grabber.stop()
            except Exception:
                pass
            self._grabber = None
        if self._cap is not None:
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

        return changed

    # ------------------------------------------------------------------
    # Note transition emitters
    # ------------------------------------------------------------------

    def _emit_note_on(self, midi: int, velocity: float, hand: str, finger_id: int) -> None:
        self.transport.broadcast_json_threadsafe(
            {
                "type": "note_on",
                "midi": int(midi),
                "velocity": round(max(0.1, min(1.0, float(velocity))), 3),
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

    def _run_loop(self) -> None:
        self._open_source(self._source_mode)
        last_placeholder_t = 0.0

        while not self._stop_event.is_set():
            force_status = self._drain_commands()

            frame = self._read_next_frame()
            if frame is None:
                if self._capture_error is not None:
                    now = time.monotonic()
                    if now - last_placeholder_t > 0.5:
                        placeholder = _make_placeholder_frame(
                            self._capture_error,
                            "Switch source to Demo Video in HUD or launch with --demo-recording",
                        )
                        self._encode_and_publish_mjpeg(placeholder)
                        self._publish_error_status()
                        last_placeholder_t = now
                    time.sleep(0.05)
                else:
                    time.sleep(0.004)
                continue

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

            # 2. Run HACKA_2 PageTracker + Hand/LiteRT Engine
            skeletons: List[Any] = []
            fingers: List[Any] = []
            calibrated = False

            if self._engine is not None:
                fres = self._engine.process_frame(work_frame, now=now_t)
                page = fres.page
                skeletons = list(fres.skeletons)
                fingers = list(fres.fingers)
                if fres.calibration is not None:
                    calibrated = bool(
                        getattr(fres.calibration, "state", "") == "DONE"
                        or getattr(self._engine.litert_detector, "is_calibrated", False)
                    )
                else:
                    calibrated = bool(page.has_homography)
            else:
                page = self._page_tracker.update(work_frame)
                calibrated = bool(page.has_homography)

            hand_boxes = _extract_hand_boxes(skeletons, fingers, w_img, h_img)

            # 3. Run IndividualKeyTracker on exact warped frame
            H_norm_to_px = getattr(page, "H_norm_to_cam", None)
            keys_res = self._key_tracker.update(work_frame, H_norm_to_px, hand_boxes)

            # 4. Map fingertips via IndividualKeyTracker (exact bent-key polygons!) + BentContactShadowDetector
            suppress_new = (page.status == "HOLD") and (keys_res.keys_locked == 0)
            active_fingers_payload: List[Dict[str, Any]] = []
            seen_finger_ids: Set[int] = set()
            active_midis: Set[int] = set()
            frame_shadow_latencies: List[float] = []
            sheet_is_bent = bool(keys_res.is_bent)

            for idx, f in enumerate(fingers):
                fid = _finger_numeric_id(f, idx)
                seen_finger_ids.add(fid)

                tip_px = getattr(f, "tip_px", None)
                tx = float(tip_px[0]) if tip_px is not None else 0.0
                ty = float(tip_px[1]) if tip_px is not None else 0.0
                x_norm = _clamp01(tx / max(1.0, float(w_img)))
                y_norm = _clamp01(ty / max(1.0, float(h_img)))

                indiv_hit = self._key_tracker.map_point_px(tx, ty, keys_res)
                midi_val: Optional[int] = None
                if indiv_hit is not None:
                    midi_val = int(indiv_hit.midi)
                elif getattr(f, "hit", None) is not None:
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
                            work_frame,
                            (tx, ty),
                            dip_px=dip_px,
                            key_quad_px=key_quad_px,
                            finger_scale_px=finger_scale_px,
                        )
                        frame_shadow_latencies.append(float(shadow_pred.latency_ms))
                    except Exception:
                        shadow_pred = None

                tip_uv = getattr(f, "tip_uv", None)
                if tip_uv is not None:
                    u_val = _clamp01(float(tip_uv[0]))
                    v_val = _clamp01(float(tip_uv[1]))
                else:
                    u_val = x_norm
                    v_val = y_norm

                h2_pressed = bool(getattr(f, "is_pressed", False))
                was_pressed = self._finger_prev_pressed.get(fid, False)

                if midi_val is None:
                    is_pressed = False
                elif self.contact_mode == "hacka2" or shadow_pred is None:
                    is_pressed = h2_pressed
                elif self.contact_mode == "shadow":
                    th = float(getattr(self._shadow_detector, "threshold", 0.38))
                    rel_th = max(0.18, th - 0.12)
                    is_pressed = (
                        shadow_pred.prob >= rel_th if was_pressed else shadow_pred.prob >= th
                    )
                else:
                    # hybrid mode: blend BentContactShadowDetector with HACKA_2 signal,
                    # weighting BentContactShadowNet stronger when paper is bent (curved shading!)
                    th = float(getattr(self._shadow_detector, "threshold", 0.38))
                    s_norm = _normalize_shadow_prob(shadow_pred.prob, th)
                    raw_h2_conf = getattr(f, "press_confidence", None)
                    if raw_h2_conf is None:
                        h2_conf = 0.85 if h2_pressed else 0.15
                    else:
                        h2_conf = _clamp01(float(raw_h2_conf))
                        if h2_pressed:
                            h2_conf = max(h2_conf, 0.58)
                    w_shadow = 0.68 if sheet_is_bent else 0.42
                    fused = w_shadow * s_norm + (1.0 - w_shadow) * h2_conf
                    if was_pressed:
                        is_pressed = (fused >= 0.40) or (
                            h2_pressed and shadow_pred.prob >= th * 0.65
                        )
                    else:
                        is_pressed = (
                            (fused >= 0.54)
                            or (h2_pressed and shadow_pred.prob >= th * 0.55)
                            or (sheet_is_bent and shadow_pred.prob >= max(th + 0.18, 0.56))
                        )

                self._finger_prev_pressed[fid] = is_pressed
                hand_str = (
                    "left" if str(getattr(f, "hand_label", "Right")).lower().startswith("l") else "right"
                )
                vel = float(getattr(f, "velocity", 0.0) or getattr(f, "press_velocity", 0.78) or 0.78)

                prev_midi = self._finger_active_midi.get(fid)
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

                finger_entry: Dict[str, Any] = {
                    "id": fid,
                    "u": round(u_val, 4),
                    "v": round(v_val, 4),
                    "xNorm": round(x_norm, 4),
                    "yNorm": round(y_norm, 4),
                    "pressed": is_pressed,
                }
                if midi_val is not None:
                    finger_entry["midi"] = midi_val
                if shadow_pred is not None:
                    finger_entry["shadowProb"] = round(float(shadow_pred.prob), 3)
                    finger_entry["shadowIntensity"] = round(float(shadow_pred.shadow_intensity), 3)
                active_fingers_payload.append(finger_entry)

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

            # 5. Encode & publish MJPEG frame
            if self.draw_overlay and hasattr(self._key_tracker, "draw_overlay"):
                vis_frame = self._key_tracker.draw_overlay(
                    work_frame.copy(),
                    keys_res,
                    active_midis=active_midis,
                )
            else:
                vis_frame = work_frame
            self._encode_and_publish_mjpeg(vis_frame)

            # 6. Derive unified UI lock state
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

            # Update /health telemetry on every frame
            shadow_lat = round(float(self._shadow_latency_ms), 2)
            health_snap = {
                "ok": True,
                "fps": self._current_fps,
                "state": ui_state,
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
                "shadowModel": self._shadow_model_name,
                "shadowModelLoaded": self._shadow_model_loaded,
                "shadowLatencyMs": shadow_lat,
                "trackerMode": str(getattr(keys_res, "source_mode", "")),
                "processingMs": round(float(getattr(keys_res, "processing_ms", 0.0)), 2),
            }
            with self._health_lock:
                self._health = health_snap
            self.transport.update_health(health_snap)

            # 7. Broadcast throttled status JSON (~15-20 Hz)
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
                    "shadowModel": self._shadow_model_name,
                    "shadowModelLoaded": self._shadow_model_loaded,
                    "shadowLatencyMs": shadow_lat,
                    "activeFingers": active_fingers_payload,
                    "keys": keys_payload,
                }
                self.transport.broadcast_json_threadsafe(
                    status_msg,
                    droppable=True,
                    cache_as_status=True,
                )
                self._last_status_sent_t = now_t

    def _publish_error_status(self) -> None:
        shadow_lat = round(float(self._shadow_latency_ms), 2)
        health_snap = {
            "ok": False,
            "error": self._capture_error,
            "fps": 0,
            "state": "SEARCHING",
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
            "shadowModel": self._shadow_model_name,
            "shadowModelLoaded": self._shadow_model_loaded,
            "shadowLatencyMs": shadow_lat,
        }
        with self._health_lock:
            self._health = health_snap
        self.transport.update_health(health_snap)
        self.transport.broadcast_json_threadsafe(
            {
                "type": "status",
                "state": "SEARCHING",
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
                "shadowModel": self._shadow_model_name,
                "shadowModelLoaded": self._shadow_model_loaded,
                "shadowLatencyMs": shadow_lat,
                "activeFingers": [],
                "keys": [],
            },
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
        "--jpeg-quality",
        type=int,
        default=75,
        help="MJPEG JPEG quality 40..95 (default: 75)",
    )
    parser.add_argument(
        "--status-hz",
        type=float,
        default=18.0,
        help="WebSocket status broadcast rate in Hz (default: 18.0)",
    )
    return parser.parse_args(argv)


async def _run_server(args: argparse.Namespace) -> int:
    hacka2_dir = args.hacka2_dir.resolve()
    demo_path = hacka2_dir / DEFAULT_DEMO_REL
    video_path = args.video
    if args.demo_recording and video_path is None:
        video_path = demo_path

    pipeline_ref: Dict[str, PianoVisionPipeline] = {}

    def on_command(cmd: Dict[str, Any]) -> None:
        pipe = pipeline_ref.get("pipeline")
        if pipe is not None:
            pipe.enqueue_command(cmd)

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
        f"(/video, /frame.jpg, /health)"
    )

    pipeline.start()

    stop_future: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    def _request_stop() -> None:
        if not stop_future.done():
            stop_future.set_result(None)

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_stop)
        except NotImplementedError:
            pass

    try:
        await stop_future
    except asyncio.CancelledError:
        pass
    finally:
        print("\n[piano_ws_server] Shutting down...")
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

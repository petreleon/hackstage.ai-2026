#!/usr/bin/env python3
"""Train, verify, benchmark, and export `FingerStabilizerNet` on Colab A100.

Learns a lightweight causal temporal TCN (`[1, 8, 10] -> [1, 4]`, pure
XNNPACK built-in ops) combining:
  1. Real webcam trajectories extracted from `recordings/session_*/raw_cam.mp4`
     using `SheetFingerNet` + `IndividualKeyTracker` + `BentContactShadowNet`
     (with non-leaking contiguous block temporal splits), AND
  2. Calibrated synthetic multi-regime sequences (stationary holds, in-place
     taps, fast jumps, landing/settling, smooth glissandos, 1-2 frame outlier
     spikes, variable FPS, and partial startup histories).

Usage on Colab A100:
  python3 /content/hackstage/backend/train_finger_stabilizer_colab.py \
      --out-dir /content/drive/MyDrive/piano_v8/bent_contact_shadow_a100
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
for _p in (str(REPO_ROOT), str(BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backend.contact_shadow_inference import BentContactShadowDetector  # noqa: E402
from backend.finger_stabilizer_inference import (  # noqa: E402
    FingerAnchorState,
    FingerObservation,
    FingerStabilizerInference,
    MAX_CORR_KW,
    NUM_FEATURES,
    WHITE_W_U,
    WHITE_W_V,
    WINDOW_LEN,
    apply_neural_stationary_lock,
    build_stabilizer_window,
)
from backend.individual_key_tracker import (  # noqa: E402
    IndividualKeyTracker,
    PIANO_U0,
    PIANO_V0,
    PIANO_V1,
    WHITE_SPECS,
    WHITE_W_U as IKT_WHITE_W_U,
)

MODEL_VERSION = "FingerStabilizerNet-v2.1-attn-colab-a100"
RECT_W = 256
RECT_H = 192
RECT_U_MIN = -0.15
RECT_U_MAX = 1.15
RECT_V_MIN = -0.22
RECT_V_MAX = 1.22

CANON_RECT_FROM_NORM = np.array(
    [
        [RECT_W / (RECT_U_MAX - RECT_U_MIN), 0.0, -RECT_U_MIN * RECT_W / (RECT_U_MAX - RECT_U_MIN)],
        [0.0, RECT_H / (RECT_V_MAX - RECT_V_MIN), -RECT_V_MIN * RECT_H / (RECT_V_MAX - RECT_V_MIN)],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)
CANON_NORM_FROM_RECT = np.linalg.inv(CANON_RECT_FROM_NORM)


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = (np.asarray(labels, dtype=np.float64).reshape(-1) >= 0.5).astype(np.int32)
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))
    if n_pos == 0 or n_neg == 0:
        return 1.0
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(scores, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    # Average ties
    sorted_s = scores[order]
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        if j - i > 1:
            avg_r = float(np.mean(ranks[order[i:j]]))
            ranks[order[i:j]] = avg_r
        i = j
    pos_rank_sum = float(np.sum(ranks[labels == 1]))
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def _recover_homography_from_keys(keys_res: Any) -> Optional[np.ndarray]:
    """Recover H_norm_to_px (3x3 float64) from IndividualKeyTracker white keys."""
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
        # Fallback including all tracked keys even if slightly occluded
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
    src_arr = np.asarray(src_pts, dtype=np.float64)
    dst_arr = np.asarray(dst_pts, dtype=np.float64)
    H, _ = cv2.findHomography(src_arr, dst_arr, method=0)
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)) or abs(float(np.linalg.det(H))) < 1e-9:
        return None
    return H.astype(np.float64)


class _SheetFingerNetExtractor:
    """Decode `web/public/models/sheet_finger_net.tflite` identically to `litertModels.ts`."""

    def __init__(self, model_path: Path, meta_path: Path) -> None:
        from ai_edge_litert.interpreter import Interpreter as LiteRTInterpreter  # type: ignore

        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.rect_w = int(meta.get("rect_w", RECT_W))
        self.rect_h = int(meta.get("rect_h", RECT_H))
        self.grid_w = int(meta.get("grid_w", 128))
        self.grid_h = int(meta.get("grid_h", 96))
        self.u_min = float(meta.get("u_min", RECT_U_MIN))
        self.u_span = float(meta.get("u_max", RECT_U_MAX)) - self.u_min
        self.v_min = float(meta.get("v_min", RECT_V_MIN))
        self.v_span = float(meta.get("v_max", RECT_V_MAX)) - self.v_min
        self.soft_3x3 = bool(meta.get("soft_3x3_decode", True))
        self.thresh = float(meta.get("calibrated_threshold", 0.5))

        self.interp = LiteRTInterpreter(model_path=str(model_path), num_threads=2)
        self.interp.allocate_tensors()
        self.in_idx = int(self.interp.get_input_details()[0]["index"])
        self.out_idx = int(self.interp.get_output_details()[0]["index"])
        self.tracks: List[Dict[str, Any]] = []

    def reset(self) -> None:
        self.tracks = []

    def predict(self, rect_rgb_01: np.ndarray, H_norm_to_px: np.ndarray) -> List[Dict[str, Any]]:
        self.interp.set_tensor(self.in_idx, rect_rgb_01[None, :, :, :].astype(np.float32))
        self.interp.invoke()
        grid = np.asarray(self.interp.get_tensor(self.out_idx)[0], dtype=np.float32)
        logits = grid[:, :, 0]
        probs = _sigmoid_np(logits)

        # 3x3 peak NMS
        H, W, C = grid.shape
        padded = np.pad(probs, 1, mode="edge")
        is_max = np.ones_like(probs, dtype=bool)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                is_max &= probs >= padded[1 + dy : 1 + dy + H, 1 + dx : 1 + dx + W]
        ys, xs = np.where(is_max & (probs > self.thresh))
        if len(xs) == 0:
            self._age(set())
            return []

        order = np.argsort(-probs[ys, xs])
        stride_x = self.rect_w / float(W)
        stride_y = self.rect_h / float(H)
        inv_rw = self.u_span / float(self.rect_w)
        inv_rh = self.v_span / float(self.rect_h)

        accepted: List[Dict[str, Any]] = []
        for idx in order:
            gy = int(ys[idx])
            gx = int(xs[idx])
            score = float(probs[gy, gx])
            if self.soft_3x3:
                y0, y1 = max(0, gy - 1), min(H - 1, gy + 1)
                x0, x1 = max(0, gx - 1), min(W - 1, gx + 1)
                sub = grid[y0 : y1 + 1, x0 : x1 + 1, :]
                lv = 2.0 * sub[:, :, 0]
                w = np.exp(lv - float(np.max(lv)))
                w /= max(float(np.sum(w)), 1e-12)
                ny_g, nx_g = np.meshgrid(np.arange(y0, y1 + 1), np.arange(x0, x1 + 1), indexing="ij")
                dx_g = np.clip(sub[:, :, 1], -1.1, 2.1)
                dy_g = np.clip(sub[:, :, 2], -1.1, 2.1)
                tip_rx = float(np.sum(w * (nx_g + dx_g) * stride_x))
                tip_ry = float(np.sum(w * (ny_g + dy_g) * stride_y))
                dip_du = float(np.sum(w * sub[:, :, 3]))
                dip_dv = float(np.sum(w * sub[:, :, 4]))
            else:
                dx = float(np.clip(grid[gy, gx, 1], -0.5, 1.5))
                dy = float(np.clip(grid[gy, gx, 2], -0.5, 1.5))
                tip_rx = (gx + dx) * stride_x
                tip_ry = (gy + dy) * stride_y
                dip_du = float(grid[gy, gx, 3])
                dip_dv = float(grid[gy, gx, 4])

            tip_u = self.u_min + (tip_rx + 0.5) * inv_rw
            tip_v = self.v_min + (tip_ry + 0.5) * inv_rh
            dip_u = tip_u + dip_du
            dip_v = tip_v + dip_dv

            too_close = False
            for prev in accepted:
                dkw = math.hypot((tip_u - prev["u"]) / WHITE_W_U, (tip_v - prev["v"]) / WHITE_W_V)
                if dkw < 0.55 or math.hypot(tip_rx - prev["rx"], tip_ry - prev["ry"]) < 6.0:
                    too_close = True
                    break
            if too_close:
                continue

            pts_uv = np.array([[[tip_u, tip_v]], [[dip_u, dip_v]]], dtype=np.float64)
            pts_px = cv2.perspectiveTransform(pts_uv, H_norm_to_px).reshape(2, 2)
            if not np.all(np.isfinite(pts_px)):
                continue
            tip_px = (float(pts_px[0, 0]), float(pts_px[0, 1]))
            dip_px = (float(pts_px[1, 0]), float(pts_px[1, 1]))
            fscale = float(np.clip(math.hypot(tip_px[0] - dip_px[0], tip_px[1] - dip_px[1]), 12.0, 48.0))
            accepted.append(
                {
                    "score": score,
                    "rx": tip_rx,
                    "ry": tip_ry,
                    "u": tip_u,
                    "v": tip_v,
                    "dip_u": dip_u,
                    "dip_v": dip_v,
                    "tip_px": tip_px,
                    "dip_px": dip_px,
                    "finger_scale_px": fscale,
                }
            )
            if len(accepted) >= 10:
                break

        # Tighter slot matching (1.35 * WHITE_W_U)
        max_dist = 1.35 * WHITE_W_U
        pairs: List[Tuple[float, int, int]] = []
        for ti, tr in enumerate(self.tracks):
            for di, det in enumerate(accepted):
                dist = math.hypot(det["u"] - tr["u"], det["v"] - tr["v"])
                if dist <= max_dist:
                    pairs.append((dist, ti, di))
        pairs.sort(key=lambda x: x[0])

        matched_t = set()
        det_slots = [-1] * len(accepted)
        for _d, ti, di in pairs:
            if ti in matched_t or det_slots[di] >= 0:
                continue
            matched_t.add(ti)
            tr = self.tracks[ti]
            tr["u"] = accepted[di]["u"]
            tr["v"] = accepted[di]["v"]
            tr["missed"] = 0
            det_slots[di] = tr["slot_id"]

        self._age(matched_t)
        used_ids = {t["slot_id"] for t in self.tracks}

        def alloc_id() -> int:
            sid = 1
            while sid in used_ids:
                sid += 1
            used_ids.add(sid)
            return sid

        for di, det in enumerate(accepted):
            sid = det_slots[di]
            if sid < 0:
                sid = alloc_id()
                self.tracks.append({"slot_id": sid, "u": det["u"], "v": det["v"], "missed": 0})
            det["slot_id"] = sid
        return accepted

    def _age(self, matched_t: set) -> None:
        kept = []
        for ti, tr in enumerate(self.tracks):
            if ti in matched_t:
                kept.append(tr)
            else:
                tr["missed"] += 1
                if tr["missed"] <= 8:
                    kept.append(tr)
        self.tracks = kept


def extract_real_tracks(
    recordings_dir: Path,
    cache_path: Path,
    force_reextract: bool = False,
) -> Tuple[List[Dict[str, np.ndarray]], Dict[str, Any]]:
    """Run vision models over local real recordings and cache contiguous finger tracks."""
    if cache_path.exists() and not force_reextract:
        data = np.load(cache_path, allow_pickle=True)
        tracks = list(data["tracks"])
        meta = json.loads(str(data["meta_json"]))
        print(f"[RealCache] Loaded {len(tracks)} real tracks from {cache_path}")
        return tracks, meta

    sfn_path = REPO_ROOT / "web" / "public" / "models" / "sheet_finger_net.tflite"
    sfn_meta = REPO_ROOT / "web" / "public" / "models" / "sheet_finger_net_meta.json"
    sh_path = BACKEND_DIR / "models" / "bent_contact_shadow.tflite"
    sh_meta = BACKEND_DIR / "models" / "bent_contact_shadow_meta.json"

    sfn = _SheetFingerNetExtractor(sfn_path, sfn_meta)
    shadow = BentContactShadowDetector(model_path=sh_path, meta_path=sh_meta)
    mp4s = sorted(recordings_dir.glob("session_*/raw_cam.mp4"))
    print(f"[RealExtract] Found {len(mp4s)} recording(s): {[p.parent.name for p in mp4s]}")

    all_tracks: List[Dict[str, np.ndarray]] = []
    session_summaries: Dict[str, Any] = {}

    for mp4 in mp4s:
        sess_name = mp4.parent.name
        cap = cv2.VideoCapture(str(mp4))
        if not cap.isOpened():
            continue
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if not math.isfinite(fps) or fps <= 1.0:
            fps = 30.0
        dt_sec = 1.0 / fps

        ikt = IndividualKeyTracker()
        sfn.reset()

        active_buffers: Dict[int, Dict[str, List[Any]]] = {}
        last_seen_frame: Dict[int, int] = {}
        sess_frames = 0
        sess_dets = 0
        last_H_norm: Optional[np.ndarray] = None
        missed_H = 0

        def flush_slot(sid: int) -> None:
            buf = active_buffers.pop(sid, None)
            last_seen_frame.pop(sid, None)
            if buf and len(buf["u"]) >= 8:
                all_tracks.append(
                    {
                        "session": np.array(sess_name),
                        "dt_sec": np.asarray(buf["dt_sec"], dtype=np.float32),
                        "u": np.asarray(buf["u"], dtype=np.float32),
                        "v": np.asarray(buf["v"], dtype=np.float32),
                        "dip_u": np.asarray(buf["dip_u"], dtype=np.float32),
                        "dip_v": np.asarray(buf["dip_v"], dtype=np.float32),
                        "score": np.asarray(buf["score"], dtype=np.float32),
                        "shadow_prob": np.asarray(buf["shadow_prob"], dtype=np.float32),
                        "midi": np.asarray(buf["midi"], dtype=np.int32),
                        "frame_w": np.asarray(buf["frame_w"], dtype=np.float32),
                        "frame_h": np.asarray(buf["frame_h"], dtype=np.float32),
                    }
                )

        frame_idx = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            fh, fw = frame_bgr.shape[:2]
            if fw > 720:
                scale = 720.0 / float(fw)
                nw = int(round(fw * scale / 2.0) * 2)
                nh = int(round(fh * scale / 2.0) * 2)
                frame_bgr = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
                fh, fw = frame_bgr.shape[:2]

            kres = ikt.update(frame_bgr, None)
            H_norm = _recover_homography_from_keys(kres)
            if H_norm is not None:
                last_H_norm = H_norm
                missed_H = 0
            elif last_H_norm is not None and missed_H < 15:
                H_norm = last_H_norm
                missed_H += 1

            if H_norm is not None:
                sess_frames += 1
                H_dst_to_src = H_norm @ CANON_NORM_FROM_RECT
                rect_bgr = cv2.warpPerspective(
                    frame_bgr,
                    H_dst_to_src,
                    (RECT_W, RECT_H),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(235, 235, 235),
                )
                rect_rgb = cv2.cvtColor(rect_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                dets = sfn.predict(rect_rgb, H_norm)
                for det in dets:
                    sid = int(det["slot_id"])
                    hit = ikt.map_point_px(det["tip_px"][0], det["tip_px"][1], kres)
                    key_quad = None
                    midi = -1
                    if hit is not None:
                        midi = int(hit.midi)
                        tp = kres.keys_by_midi.get(midi)
                        if tp is not None and tp.quad_px is not None:
                            key_quad = tp.quad_px
                    sh_pred = shadow.predict(
                        frame_bgr,
                        det["tip_px"],
                        det["dip_px"],
                        key_quad_px=key_quad,
                        finger_scale_px=det["finger_scale_px"],
                    )
                    if sid in last_seen_frame and (frame_idx - last_seen_frame[sid]) > 3:
                        flush_slot(sid)
                    buf = active_buffers.setdefault(
                        sid,
                        {
                            "dt_sec": [],
                            "u": [],
                            "v": [],
                            "dip_u": [],
                            "dip_v": [],
                            "score": [],
                            "shadow_prob": [],
                            "midi": [],
                            "frame_w": [],
                            "frame_h": [],
                        },
                    )
                    buf["dt_sec"].append(dt_sec)
                    buf["u"].append(det["u"])
                    buf["v"].append(det["v"])
                    buf["dip_u"].append(det["dip_u"])
                    buf["dip_v"].append(det["dip_v"])
                    buf["score"].append(det["score"])
                    buf["shadow_prob"].append(sh_pred.prob)
                    buf["midi"].append(midi)
                    buf["frame_w"].append(float(fw))
                    buf["frame_h"].append(float(fh))
                    last_seen_frame[sid] = frame_idx
                    sess_dets += 1

            frame_idx += 1

        cap.release()
        for sid in list(active_buffers.keys()):
            flush_slot(sid)
        session_summaries[sess_name] = {
            "total_frames": frame_idx,
            "locked_frames": sess_frames,
            "detections": sess_dets,
            "fps": fps,
        }
        print(
            f"[RealExtract] {sess_name}: frames={frame_idx}, locked={sess_frames}, "
            f"dets={sess_dets}, fps={fps:.1f}"
        )

    # Measure empirical stationary jitter on real tracks
    all_stat_stds_u: List[float] = []
    all_stat_stds_v: List[float] = []
    total_obs = 0
    for tr in all_tracks:
        u_kw = tr["u"] / WHITE_W_U
        v_kw = tr["v"] / WHITE_W_V
        total_obs += len(u_kw)
        for t in range(3, len(u_kw) - 3):
            w_u = u_kw[t - 3 : t + 4]
            w_v = v_kw[t - 3 : t + 4]
            du = float(np.max(w_u) - np.min(w_u))
            dv = float(np.max(w_v) - np.min(w_v))
            if math.hypot(du, dv) < 0.35:
                all_stat_stds_u.append(float(np.std(w_u)))
                all_stat_stds_v.append(float(np.std(w_v)))

    emp_std_u = float(np.median(all_stat_stds_u)) if all_stat_stds_u else 0.055
    emp_std_v = float(np.median(all_stat_stds_v)) if all_stat_stds_v else 0.045
    meta = {
        "sessions": session_summaries,
        "num_tracks": len(all_tracks),
        "total_obs": total_obs,
        "empirical_stationary_std_u_kw": emp_std_u,
        "empirical_stationary_std_v_kw": emp_std_v,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        tracks=np.array(all_tracks, dtype=object),
        meta_json=json.dumps(meta),
    )
    print(
        f"[RealExtract] Saved {len(all_tracks)} tracks ({total_obs} obs), "
        f"empirical stationary jitter std=({emp_std_u:.4f}, {emp_std_v:.4f}) kw"
    )
    return all_tracks, meta


def _compute_real_track_teachers(tr: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Non-causal bidirectional teacher cleaning + stationary label on one real track."""
    u = tr["u"].astype(np.float64)
    v = tr["v"].astype(np.float64)
    sh = tr["shadow_prob"].astype(np.float64)
    n = len(u)

    # First pass rolling median radius 2 to suppress single-frame outlier spikes
    u_med = np.empty_like(u)
    v_med = np.empty_like(v)
    sh_clean = np.empty_like(sh)
    for t in range(n):
        a = max(0, t - 2)
        b = min(n, t + 3)
        u_med[t] = float(np.median(u[a:b]))
        v_med[t] = float(np.median(v[a:b]))
        sh_clean[t] = float(np.median(sh[a:b]))

    u_clean = np.empty_like(u)
    v_clean = np.empty_like(v)
    is_stat = np.zeros(n, dtype=np.float64)

    for t in range(n):
        a = max(0, t - 4)
        b = min(n, t + 5)
        seg_u_kw = (u_med[a:b] - u_med[t]) / WHITE_W_U
        seg_v_kw = (v_med[a:b] - v_med[t]) / WHITE_W_V
        disp_kw = float(np.max(np.hypot(seg_u_kw, 0.7 * seg_v_kw)))

        if disp_kw <= 0.16:
            # Stationary plateau -> bidirectional trimmed average over larger window
            sa = max(0, t - 6)
            sb = min(n, t + 7)
            du_all = (u[sa:sb] - u_med[t]) / WHITE_W_U
            dv_all = (v[sa:sb] - v_med[t]) / WHITE_W_V
            keep = np.hypot(du_all, 0.7 * dv_all) <= 0.22
            if np.sum(keep) >= 3:
                u_clean[t] = float(np.mean(u[sa:sb][keep]))
                v_clean[t] = float(np.mean(v[sa:sb][keep]))
            else:
                u_clean[t] = u_med[t]
                v_clean[t] = v_med[t]
            is_stat[t] = 1.0
        elif disp_kw >= 0.30:
            # Active movement -> zero-lag local Savitzky-Golay blend
            prev_i = max(0, t - 1)
            next_i = min(n - 1, t + 1)
            u_clean[t] = 0.2 * u_med[prev_i] + 0.6 * u_med[t] + 0.2 * u_med[next_i]
            v_clean[t] = 0.2 * v_med[prev_i] + 0.6 * v_med[t] + 0.2 * v_med[next_i]
            is_stat[t] = 0.0
        else:
            u_clean[t] = 0.5 * u_med[t] + 0.5 * float(np.mean(u_med[max(0, t - 2) : min(n, t + 3)]))
            v_clean[t] = 0.5 * v_med[t] + 0.5 * float(np.mean(v_med[max(0, t - 2) : min(n, t + 3)]))
            is_stat[t] = -1.0  # Ambiguous transition -> ignored in stationary BCE via mask

    return u_clean, v_clean, is_stat, sh_clean


def build_real_windows(
    tracks: List[Dict[str, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert real tracks into strictly non-overlapping train/val sets."""
    X_tr, Y_tr, X_va, Y_va = [], [], [], []
    gap = 16

    for ti, tr in enumerate(tracks):
        n = len(tr["u"])
        if n < 8:
            continue
        u_clean, v_clean, is_stat, sh_clean = _compute_real_track_teachers(tr)

        obs_list = [
            FingerObservation(
                u=float(tr["u"][k]),
                v=float(tr["v"][k]),
                dip_u=float(tr["dip_u"][k]),
                dip_v=float(tr["dip_v"][k]),
                score=float(tr["score"][k]),
                shadow_prob=float(tr["shadow_prob"][k]),
                dt_sec=float(tr["dt_sec"][k]),
            )
            for k in range(n)
        ]

        if n >= 28:
            split_t = int(round((n - gap) * 0.72))
            val_start = split_t + gap
        else:
            split_t = -1
            val_start = -1
        short_to_val = (ti % 4) == 3

        t_lo = 2 if n < 16 else 4
        t_hi = n - 2 if n < 16 else n - 4
        for t in range(t_lo, t_hi):
            if split_t >= 0:
                in_train = t < split_t
                in_val = t >= val_start
            else:
                in_train = not short_to_val
                in_val = short_to_val
            if not (in_train or in_val):
                continue
            stat_lbl = is_stat[t]
            if stat_lbl < 0.0:
                continue
            hist = obs_list[max(0, t - WINDOW_LEN + 1) : t + 1]
            win = build_stabilizer_window(hist)
            corr_u_kw = float(np.clip((u_clean[t] - obs_list[t].u) / WHITE_W_U, -MAX_CORR_KW, MAX_CORR_KW))
            corr_v_kw = float(np.clip((v_clean[t] - obs_list[t].v) / WHITE_W_V, -MAX_CORR_KW, MAX_CORR_KW))
            w_pos = 1.5 if stat_lbl > 0.5 else 1.2
            target = np.array(
                [corr_u_kw, corr_v_kw, stat_lbl, float(np.clip(sh_clean[t], 0.0, 1.0)), w_pos],
                dtype=np.float32,
            )
            if in_train:
                X_tr.append(win)
                Y_tr.append(target)
            else:
                X_va.append(win)
                Y_va.append(target)

    def _stack(xs: List[np.ndarray], ys: List[np.ndarray], shape_tail: Tuple[int, ...]) -> Tuple[np.ndarray, np.ndarray]:
        if not xs:
            return np.zeros((0, *shape_tail), dtype=np.float32), np.zeros((0, 5), dtype=np.float32)
        return np.stack(xs, axis=0).astype(np.float32), np.stack(ys, axis=0).astype(np.float32)

    x_tr_arr, y_tr_arr = _stack(X_tr, Y_tr, (WINDOW_LEN, NUM_FEATURES))
    x_va_arr, y_va_arr = _stack(X_va, Y_va, (WINDOW_LEN, NUM_FEATURES))
    print(f"[RealDataset] Non-leaking temporal split: train={len(x_tr_arr)}, val={len(x_va_arr)}")
    return x_tr_arr, y_tr_arr, x_va_arr, y_va_arr


def generate_synthetic_dataset(
    n_samples: int,
    seed: int,
    emp_std_u: float,
    emp_std_v: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate diverse calibrated multi-regime 8-frame stabilizer trajectories.

    Regimes:
      0: Stationary hold (35%)
      1: Stationary tap-in-place with contact transition (15%)
      2: Fast intentional multi-key jump with zero-lag target (20%)
      3: Landing & settling after jump (15%)
      4: Smooth glissando / slide (10%)
      5: Stationary hold with 1-2 frame outlier spike (5%)
    Returns `(X, Y, regimes)`.
    """
    rng = np.random.default_rng(seed)
    X = np.zeros((n_samples, WINDOW_LEN, NUM_FEATURES), dtype=np.float32)
    Y = np.zeros((n_samples, 5), dtype=np.float32)
    regimes = np.zeros((n_samples,), dtype=np.int32)

    probs = np.array([0.32, 0.15, 0.20, 0.15, 0.10, 0.08], dtype=np.float64)
    base_sig_u = max(0.055, min(0.11, emp_std_u * 1.15))
    base_sig_v = max(0.045, min(0.09, emp_std_v * 1.15))

    win_buf = np.zeros((WINDOW_LEN, NUM_FEATURES), dtype=np.float32)
    chosen_regs = rng.choice(6, size=n_samples, p=probs)

    for i in range(n_samples):
        reg = int(chosen_regs[i])
        regimes[i] = reg

        # Variable camera FPS 12..60 Hz + slight jitter on frame timestamps
        fps = float(rng.choice([15.0, 20.0, 25.0, 30.0, 45.0, 60.0]))
        dt_base = 1.0 / fps

        u0 = float(rng.uniform(0.08, 0.92))
        v0 = float(rng.uniform(0.28, 0.86))
        dip_off_u = float(rng.normal(0.0, 0.18)) * WHITE_W_U
        dip_off_v = -float(rng.uniform(0.95, 1.55)) * WHITE_W_V

        clean_u = np.full(WINDOW_LEN, u0, dtype=np.float64)
        clean_v = np.full(WINDOW_LEN, v0, dtype=np.float64)
        clean_sh = np.zeros(WINDOW_LEN, dtype=np.float64)
        is_stat = 1.0
        w_pos = 1.5

        if reg == 0:
            # Stationary hold across BOTH quiet (0.004-0.03 kw) and noisy (0.03-0.145 kw) webcam regimes
            drift_u = float(rng.normal(0.0, 0.005)) * WHITE_W_U
            drift_v = float(rng.normal(0.0, 0.004)) * WHITE_W_V
            idx = np.arange(WINDOW_LEN, dtype=np.float64) - (WINDOW_LEN - 1)
            clean_u += idx * drift_u
            clean_v += idx * drift_v
            sh_level = float(rng.choice([rng.uniform(0.02, 0.18), rng.uniform(0.75, 0.96)]))
            clean_sh[:] = sh_level
            if rng.random() < 0.35:
                sig_u = float(rng.uniform(0.004, 0.030))
                sig_v = float(rng.uniform(0.004, 0.025))
            else:
                sig_u = float(rng.uniform(0.030, max(0.145, base_sig_u * 1.8)))
                sig_v = float(rng.uniform(0.025, max(0.115, base_sig_v * 1.8)))
            is_stat = 1.0
            w_pos = 1.7

        elif reg == 1:
            # Stationary tap-in-place (small v press deflection + contact transition)
            tap_t = int(rng.integers(2, WINDOW_LEN))
            pressing = bool(rng.integers(0, 2))
            v_delta = float(rng.uniform(0.04, 0.14)) * WHITE_W_V
            if pressing:
                clean_v[tap_t:] += v_delta
                clean_sh[:tap_t] = rng.uniform(0.03, 0.22)
                clean_sh[tap_t:] = rng.uniform(0.72, 0.96)
            else:
                clean_v[:tap_t] += v_delta
                clean_sh[:tap_t] = rng.uniform(0.72, 0.96)
                clean_sh[tap_t:] = rng.uniform(0.03, 0.22)
            if rng.random() < 0.35:
                sig_u = float(rng.uniform(0.005, 0.030))
                sig_v = float(rng.uniform(0.005, 0.025))
            else:
                sig_u = float(rng.uniform(0.030, 0.12))
                sig_v = float(rng.uniform(0.025, 0.10))
            is_stat = 1.0
            w_pos = 1.6

        elif reg == 2:
            # Fast intentional jump in recent 1..3 frames (must track with ZERO lag!)
            mode_r = float(rng.random())
            du_kw = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.75, 4.5))
            dv_kw = float(rng.normal(0.0, 0.70))
            if mode_r < 0.35:
                # 2-frame step jump already holding on the new key at [t-1, t]
                clean_u[WINDOW_LEN - 2 :] = u0 + du_kw * WHITE_W_U
                clean_v[WINDOW_LEN - 2 :] = v0 + dv_kw * WHITE_W_V
            else:
                jump_frames = int(rng.integers(1, 4))
                if jump_frames == 1 and abs(du_kw) < 1.05:
                    du_kw = math.copysign(float(rng.uniform(1.05, 4.2)), du_kw)
                start_idx = WINDOW_LEN - jump_frames
                for t in range(start_idx, WINDOW_LEN):
                    frac = float(t - start_idx + 1) / float(jump_frames)
                    clean_u[t] = u0 + frac * du_kw * WHITE_W_U
                    clean_v[t] = v0 + frac * dv_kw * WHITE_W_V
            clean_sh[:] = rng.uniform(0.02, 0.25)
            sig_u = float(rng.uniform(0.015, 0.055))
            sig_v = float(rng.uniform(0.015, 0.050))
            is_stat = 0.0
            w_pos = 1.8

        elif reg == 3:
            # Landed at new key 3..5 frames ago (only stationary once settled >= 4 frames)
            settled_len = int(rng.integers(3, 6))
            jump_idx = WINDOW_LEN - settled_len
            du_kw = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.7, 4.0))
            dv_kw = float(rng.normal(0.0, 0.55))
            clean_u[:jump_idx] = u0 - du_kw * WHITE_W_U
            clean_v[:jump_idx] = v0 - dv_kw * WHITE_W_V
            clean_sh[:jump_idx] = rng.uniform(0.04, 0.22)
            clean_sh[jump_idx:] = rng.uniform(0.68, 0.95) if rng.random() > 0.35 else rng.uniform(0.05, 0.25)
            sig_u = float(rng.uniform(0.020, 0.095))
            sig_v = float(rng.uniform(0.020, 0.080))
            is_stat = 1.0 if settled_len >= 4 else 0.0
            w_pos = 1.6

        elif reg == 4:
            # Smooth glissando / continuous slide
            vel_u_kw = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.28, 1.8)) * (dt_base / 0.033)
            vel_v_kw = float(rng.normal(0.0, 0.30)) * (dt_base / 0.033)
            for t in range(WINDOW_LEN):
                step = t - (WINDOW_LEN - 1)
                clean_u[t] = u0 + step * vel_u_kw * WHITE_W_U
                clean_v[t] = v0 + step * vel_v_kw * WHITE_W_V
            clean_sh[:] = rng.uniform(0.05, 0.35)
            sig_u = float(rng.uniform(0.02, 0.065))
            sig_v = float(rng.uniform(0.02, 0.055))
            is_stat = 0.0
            w_pos = 1.4

        else:
            # Regime 5: Stationary hold with isolated 1-frame outlier spike (never a coherent 2-frame key step)
            clean_sh[:] = rng.uniform(0.70, 0.95) if rng.random() > 0.3 else rng.uniform(0.04, 0.20)
            sig_u = float(rng.uniform(0.008, 0.085))
            sig_v = float(rng.uniform(0.008, 0.075))
            is_stat = 1.0
            w_pos = 2.5

        # Add detection noise + hand micro-tremor (scaled consistently with sig_u!) + occasional shadow flicker
        noise_u = rng.normal(0.0, sig_u * WHITE_W_U, size=WINDOW_LEN)
        noise_v = rng.normal(0.0, sig_v * WHITE_W_V, size=WINDOW_LEN)
        if reg in (0, 1, 5) and sig_u >= 0.025 and rng.random() < 0.40:
            # 6-9 Hz tiny physiological tremor
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            amp_u = float(rng.uniform(0.015, 0.055)) * WHITE_W_U
            ts = np.arange(WINDOW_LEN, dtype=np.float64) * dt_base
            noise_u += amp_u * np.sin(2.0 * math.pi * rng.uniform(5.5, 9.5) * ts + phase)

        raw_u = clean_u + noise_u
        raw_v = clean_v + noise_v
        if reg == 5:
            spike_pos = WINDOW_LEN - 1 if rng.random() < 0.75 else WINDOW_LEN - 2
            spike_dir = float(rng.choice([-1.0, 1.0]))
            raw_u[spike_pos] += spike_dir * float(rng.uniform(0.22, 0.92)) * WHITE_W_U
            raw_v[spike_pos] += float(rng.normal(0.0, 0.28)) * WHITE_W_V
            if rng.random() < 0.25 and spike_pos >= 3:
                # Non-adjacent secondary blip in past
                raw_u[spike_pos - 2] += (-spike_dir) * float(rng.uniform(0.22, 0.75)) * WHITE_W_U

        sh_noise = rng.normal(0.0, 0.06, size=WINDOW_LEN)
        raw_sh = np.clip(clean_sh + sh_noise, 0.0, 1.0)
        if rng.random() < 0.18:
            # 1-frame contact shadow dropout / false spike
            sp_t = int(rng.integers(1, WINDOW_LEN))
            raw_sh[sp_t] = 1.0 - raw_sh[sp_t]

        scores = np.clip(rng.normal(0.84, 0.08, size=WINDOW_LEN), 0.50, 0.99)
        dip_u = raw_u + dip_off_u + rng.normal(0.0, 0.07 * WHITE_W_U, size=WINDOW_LEN)
        dip_v = raw_v + dip_off_v + rng.normal(0.0, 0.07 * WHITE_W_V, size=WINDOW_LEN)
        dts = np.clip(dt_base * rng.uniform(0.82, 1.25, size=WINDOW_LEN), 0.008, 0.25)

        # Simulate startup / partial window padding (15% chance)
        start_k = 0
        if rng.random() < 0.15:
            valid_len = int(rng.integers(1, WINDOW_LEN))
            start_k = WINDOW_LEN - valid_len

        hist = [
            FingerObservation(
                u=float(raw_u[t]),
                v=float(raw_v[t]),
                dip_u=float(dip_u[t]),
                dip_v=float(dip_v[t]),
                score=float(scores[t]),
                shadow_prob=float(raw_sh[t]),
                dt_sec=float(dts[t]),
            )
            for t in range(start_k, WINDOW_LEN)
        ]
        X[i] = build_stabilizer_window(hist, out=win_buf)
        corr_u_kw = float(np.clip((clean_u[-1] - raw_u[-1]) / WHITE_W_U, -MAX_CORR_KW, MAX_CORR_KW))
        corr_v_kw = float(np.clip((clean_v[-1] - raw_v[-1]) / WHITE_W_V, -MAX_CORR_KW, MAX_CORR_KW))
        Y[i] = np.array(
            [corr_u_kw, corr_v_kw, is_stat, float(np.clip(clean_sh[-1], 0.0, 1.0)), w_pos],
            dtype=np.float32,
        )

    return X, Y, regimes


def build_finger_stabilizer_model() -> Any:
    """Build Zero-Bias Temporal Attention Causal TCN `[1, 8, 10] -> [1, 4]` (pure XNNPACK ops)."""
    import tensorflow as tf  # type: ignore

    layers = tf.keras.layers
    inp = layers.Input(shape=(WINDOW_LEN, NUM_FEATURES), dtype="float32", name="finger_seq")
    x2d = layers.Reshape((WINDOW_LEN, 1, NUM_FEATURES), name="seq_2d")(inp)

    # Exact relative-offset extractor scaled by WINDOW_LEN / MAX_CORR_KW
    # Zero bias guaranteed mathematically when input frames are constant (rel_u = rel_v = 0).
    w_rel = np.zeros((1, 1, NUM_FEATURES, 2), dtype=np.float32)
    w_rel[0, 0, 0, 0] = float(WINDOW_LEN) / float(MAX_CORR_KW)
    w_rel[0, 0, 1, 1] = float(WINDOW_LEN) / float(MAX_CORR_KW)
    rel_uv_x8 = layers.Conv2D(
        2,
        (1, 1),
        padding="valid",
        use_bias=False,
        trainable=False,
        kernel_initializer=tf.keras.initializers.Constant(w_rel),
        name="extract_rel_uv_x8",
    )(x2d)

    x = layers.Conv2D(32, (1, 1), padding="valid", activation="relu", name="stem")(x2d)

    # Block 1 (32 ch)
    h = layers.ZeroPadding2D(((2, 0), (0, 0)), name="b1_pad1")(x)
    h = layers.Conv2D(32, (3, 1), padding="valid", activation="relu", name="b1_c1")(h)
    h = layers.ZeroPadding2D(((2, 0), (0, 0)), name="b1_pad2")(h)
    h = layers.Conv2D(32, (3, 1), padding="valid", activation=None, name="b1_c2")(h)
    x = layers.ReLU(name="b1_out")(layers.Add(name="b1_add")([x, h]))

    # Block 2 (48 ch)
    skip = layers.Conv2D(48, (1, 1), padding="valid", activation=None, name="b2_skip")(x)
    h = layers.ZeroPadding2D(((2, 0), (0, 0)), name="b2_pad1")(x)
    h = layers.Conv2D(48, (3, 1), padding="valid", activation="relu", name="b2_c1")(h)
    h = layers.ZeroPadding2D(((2, 0), (0, 0)), name="b2_pad2")(h)
    h = layers.Conv2D(48, (3, 1), padding="valid", activation=None, name="b2_c2")(h)
    x = layers.ReLU(name="b2_out")(layers.Add(name="b2_add")([skip, h]))

    # Block 3 (48 ch, full 8-frame causal receptive field)
    h = layers.ZeroPadding2D(((2, 0), (0, 0)), name="b3_pad1")(x)
    h = layers.Conv2D(48, (3, 1), padding="valid", activation="relu", name="b3_c1")(h)
    h = layers.ZeroPadding2D(((2, 0), (0, 0)), name="b3_pad2")(h)
    h = layers.Conv2D(48, (3, 1), padding="valid", activation=None, name="b3_c2")(h)
    x = layers.ReLU(name="b3_out")(layers.Add(name="b3_add")([x, h]))

    # Temporal attention weights over the 8 causal frames -> convex weighted sum of rel_uv
    attn_h = layers.Conv2D(24, (1, 1), padding="valid", activation="relu", name="attn_h")(x)
    attn_logits = layers.Conv2D(1, (1, 1), padding="valid", activation=None, name="attn_logits")(attn_h)
    attn_flat = layers.Reshape((WINDOW_LEN,), name="attn_flat")(attn_logits)
    attn_w = layers.Softmax(axis=-1, name="attn_softmax")(attn_flat)
    attn_w_4d = layers.Reshape((WINDOW_LEN, 1, 1), name="attn_w_4d")(attn_w)
    weighted_uv = layers.Multiply(name="weighted_rel_uv")([rel_uv_x8, attn_w_4d])
    pos_corr = layers.GlobalAveragePooling2D(name="pos_corr")(weighted_uv)

    # Stationary & contact classification head
    f = layers.Flatten(name="flat")(x)
    f = layers.Dense(48, activation="relu", name="fc1")(f)
    f = layers.Dense(24, activation="relu", name="fc2")(f)
    gate_logits = layers.Dense(2, activation=None, name="gate_logits")(f)

    out = layers.Concatenate(axis=-1, name="stab_out")([pos_corr, gate_logits])
    return tf.keras.Model(inputs=inp, outputs=out, name="FingerStabilizerNet")


def _evaluate_val_metrics(
    model: Any,
    x_val: np.ndarray,
    y_val: np.ndarray,
    val_regimes: np.ndarray,
) -> Dict[str, float]:
    preds = np.asarray(model.predict(x_val, batch_size=1024, verbose=0), dtype=np.float64)
    pred_cu = np.clip(preds[:, 0] * MAX_CORR_KW, -MAX_CORR_KW, MAX_CORR_KW)
    pred_cv = np.clip(preds[:, 1] * MAX_CORR_KW, -MAX_CORR_KW, MAX_CORR_KW)
    p_still = _sigmoid_np(preds[:, 2])

    tgt_cu = y_val[:, 0].astype(np.float64)
    tgt_cv = y_val[:, 1].astype(np.float64)
    tgt_stat = y_val[:, 2].astype(np.float64)

    # Remember corr_u_kw = target - raw[-1], so raw error is |tgt_c| and residual error is |pred_c - tgt_c|
    raw_err = np.hypot(tgt_cu, tgt_cv)
    stab_err = np.hypot(pred_cu - tgt_cu, pred_cv - tgt_cv)

    stat_mask = tgt_stat >= 0.5
    raw_stat_rms = float(np.sqrt(np.mean(np.square(raw_err[stat_mask])))) if np.any(stat_mask) else 0.0
    stab_stat_rms = float(np.sqrt(np.mean(np.square(stab_err[stat_mask])))) if np.any(stat_mask) else 0.0
    stat_rms_red = (raw_stat_rms - stab_stat_rms) / max(raw_stat_rms, 1e-6)

    auroc = _compute_auroc(p_still, tgt_stat)
    jump_mask = val_regimes == 2
    jump_mae = float(np.mean(stab_err[jump_mask])) if np.any(jump_mask) else 0.0

    out_mask = val_regimes == 5
    if np.any(out_mask):
        raw_out_rms = float(np.sqrt(np.mean(np.square(raw_err[out_mask]))))
        stab_out_rms = float(np.sqrt(np.mean(np.square(stab_err[out_mask]))))
        outlier_red = (raw_out_rms - stab_out_rms) / max(raw_out_rms, 1e-6)
    else:
        outlier_red = 0.0

    balanced_score = (
        0.35 * stat_rms_red
        + 0.30 * auroc
        + 0.20 * outlier_red
        + 0.15 * max(0.0, 1.0 - jump_mae / 0.15)
    )
    return {
        "stat_rms_raw_kw": raw_stat_rms,
        "stat_rms_nn_kw": stab_stat_rms,
        "stat_rms_reduction": stat_rms_red,
        "stationary_auroc": auroc,
        "jump_mae_kw": jump_mae,
        "outlier_rejection": outlier_red,
        "balanced_score": balanced_score,
    }


def _benchmark_real_videos_end_to_end(
    tracks: List[Dict[str, np.ndarray]],
    model_path: Path,
    meta_path: Path,
) -> Dict[str, Any]:
    """Run sequential frame-by-frame stabilizer + anchor lock on real recorded tracks."""
    stab = FingerStabilizerInference(model_path=model_path, meta_path=meta_path)
    raw_disp_all: List[float] = []
    nn_disp_all: List[float] = []
    stab_disp_all: List[float] = []
    raw_disp_px_all: List[float] = []
    stab_disp_px_all: List[float] = []
    raw_flips = 0
    stab_flips = 0
    hold_frames = 0
    move_lags: List[float] = []

    for tr in tracks:
        n = len(tr["u"])
        if n < 12:
            continue
        u_clean, v_clean, is_stat, _ = _compute_real_track_teachers(tr)
        fw = float(np.median(tr["frame_w"])) if "frame_w" in tr else 720.0
        # Approximate pixels per white-key width (~0.62 of frame width / 15 keys)
        px_per_kw = max(12.0, fw * 0.62 / 15.0)

        hist: List[FingerObservation] = []
        state = FingerAnchorState()
        nn_us: List[float] = []
        nn_vs: List[float] = []
        stab_us: List[float] = []
        stab_vs: List[float] = []
        stab_stats: List[float] = []
        raw_midis = tr["midi"]

        for t in range(n):
            ru = float(tr["u"][t])
            rv = float(tr["v"][t])
            hist.append(
                FingerObservation(
                    u=ru,
                    v=rv,
                    dip_u=float(tr["dip_u"][t]),
                    dip_v=float(tr["dip_v"][t]),
                    score=float(tr["score"][t]),
                    shadow_prob=float(tr["shadow_prob"][t]),
                    dt_sec=float(tr["dt_sec"][t]),
                )
            )
            hist = hist[-WINDOW_LEN:]
            pred = stab.predict(hist)
            nn_us.append(ru + pred.corr_u_kw * WHITE_W_U)
            nn_vs.append(rv + pred.corr_v_kw * WHITE_W_V)
            su, sv, _, _, p_st, _ = apply_neural_stationary_lock(
                state,
                ru,
                rv,
                float(tr["dip_u"][t]),
                float(tr["dip_v"][t]),
                pred.corr_u_kw,
                pred.corr_v_kw,
                pred.stationary_prob,
                pred.contact_prob,
                float(tr["shadow_prob"][t]),
            )
            stab_us.append(su)
            stab_vs.append(sv)
            stab_stats.append(p_st)

        nn_u_arr = np.asarray(nn_us, dtype=np.float64)
        nn_v_arr = np.asarray(nn_vs, dtype=np.float64)
        su_arr = np.asarray(stab_us, dtype=np.float64)
        sv_arr = np.asarray(stab_vs, dtype=np.float64)
        ru_arr = tr["u"].astype(np.float64)
        rv_arr = tr["v"].astype(np.float64)

        for t in range(4, n - 4):
            if is_stat[t] > 0.5:
                hold_frames += 1
                # Error relative to local non-causal clean center
                r_err = math.hypot((ru_arr[t] - u_clean[t]) / WHITE_W_U, (rv_arr[t] - v_clean[t]) / WHITE_W_V)
                n_err = math.hypot((nn_u_arr[t] - u_clean[t]) / WHITE_W_U, (nn_v_arr[t] - v_clean[t]) / WHITE_W_V)
                s_err = math.hypot((su_arr[t] - u_clean[t]) / WHITE_W_U, (sv_arr[t] - v_clean[t]) / WHITE_W_V)
                raw_disp_all.append(r_err)
                nn_disp_all.append(n_err)
                stab_disp_all.append(s_err)
                # Step-to-step visual quiver speed (t-1 -> t)
                r_step = math.hypot((ru_arr[t] - ru_arr[t - 1]) / WHITE_W_U, (rv_arr[t] - rv_arr[t - 1]) / WHITE_W_V)
                s_step = math.hypot((su_arr[t] - su_arr[t - 1]) / WHITE_W_U, (sv_arr[t] - sv_arr[t - 1]) / WHITE_W_V)
                raw_disp_px_all.append(r_step * px_per_kw)
                stab_disp_px_all.append(s_step * px_per_kw)

                # Spurious MIDI flip on hold if predicted midi changed while stationary
                if raw_midis[t] >= 0 and raw_midis[t - 1] >= 0 and raw_midis[t] != raw_midis[t - 1] and is_stat[t - 1] > 0.5:
                    raw_flips += 1
                    # With key-boundary hysteresis, flip is blocked when stationary_prob >= 0.65 or move < 0.28 kw
                    step_kw = math.hypot((su_arr[t] - su_arr[t - 1]) / WHITE_W_U, (sv_arr[t] - sv_arr[t - 1]) / WHITE_W_V)
                    if not (stab_stats[t] >= 0.65 or step_kw < 0.28):
                        stab_flips += 1
            elif is_stat[t] == 0.0:
                move_lags.append(math.hypot((su_arr[t] - u_clean[t]) / WHITE_W_U, (sv_arr[t] - v_clean[t]) / WHITE_W_V))

    raw_rms_kw = float(np.sqrt(np.mean(np.square(raw_disp_all)))) if raw_disp_all else 0.0
    nn_rms_kw = float(np.sqrt(np.mean(np.square(nn_disp_all)))) if nn_disp_all else 0.0
    stab_rms_kw = float(np.sqrt(np.mean(np.square(stab_disp_all)))) if stab_disp_all else 0.0
    nn_red = (raw_rms_kw - nn_rms_kw) / max(raw_rms_kw, 1e-6) if raw_disp_all else 1.0
    rms_red = (raw_rms_kw - stab_rms_kw) / max(raw_rms_kw, 1e-6) if raw_disp_all else 1.0
    raw_quiver_px = float(np.sqrt(np.mean(np.square(raw_disp_px_all)))) if raw_disp_px_all else 0.0
    stab_quiver_px = float(np.sqrt(np.mean(np.square(stab_disp_px_all)))) if stab_disp_px_all else 0.0
    quiver_red = (raw_quiver_px - stab_quiver_px) / max(raw_quiver_px, 1e-6) if raw_disp_px_all else 1.0
    mean_move_lag = float(np.mean(move_lags)) if move_lags else 0.0

    return {
        "hold_frames": hold_frames,
        "raw_rms_kw": raw_rms_kw,
        "nn_rms_kw": nn_rms_kw,
        "real_nn_rms_reduction": nn_red,
        "stab_rms_kw": stab_rms_kw,
        "real_rms_reduction": rms_red,
        "raw_quiver_px": raw_quiver_px,
        "stab_quiver_px": stab_quiver_px,
        "real_quiver_reduction": quiver_red,
        "raw_hold_key_flips": raw_flips,
        "stab_hold_key_flips": stab_flips,
        "mean_move_lag_kw": mean_move_lag,
    }


def _benchmark_synth_e2e(model_path: Path, meta_path: Path) -> Dict[str, float]:
    """Run 200-frame sequential stationary hold (+spikes) & 2-key jump ground-truth test."""
    stab = FingerStabilizerInference(model_path=model_path, meta_path=meta_path)
    rng = np.random.default_rng(12345)
    true_u, true_v = 0.44, 0.58
    hist: List[FingerObservation] = []
    state = FingerAnchorState()
    raw_errs: List[float] = []
    stab_errs: List[float] = []
    raw_steps: List[float] = []
    stab_steps: List[float] = []
    prev_ru, prev_rv = true_u, true_v
    prev_su, prev_sv = true_u, true_v

    for i in range(200):
        nu = float(rng.normal(0.0, 0.075 * WHITE_W_U))
        nv = float(rng.normal(0.0, 0.060 * WHITE_W_V))
        if i in (35, 80, 125, 165):
            nu += (0.55 if i % 2 else -0.55) * WHITE_W_U
        ru = true_u + nu
        rv = true_v + nv
        sh = 0.92 if i > 15 else 0.08
        hist.append(
            FingerObservation(u=ru, v=rv, dip_u=ru, dip_v=rv - 1.2 * WHITE_W_V, score=0.88, shadow_prob=sh, dt_sec=0.033)
        )
        hist = hist[-WINDOW_LEN:]
        pred = stab.predict(hist)
        su, sv, _, _, _, _ = apply_neural_stationary_lock(
            state, ru, rv, ru, rv - 1.2 * WHITE_W_V,
            pred.corr_u_kw, pred.corr_v_kw, pred.stationary_prob, pred.contact_prob, sh,
        )
        if i >= 10:
            raw_errs.append(math.hypot((ru - true_u) / WHITE_W_U, (rv - true_v) / WHITE_W_V))
            stab_errs.append(math.hypot((su - true_u) / WHITE_W_U, (sv - true_v) / WHITE_W_V))
            raw_steps.append(math.hypot((ru - prev_ru) / WHITE_W_U, (rv - prev_rv) / WHITE_W_V))
            stab_steps.append(math.hypot((su - prev_su) / WHITE_W_U, (sv - prev_sv) / WHITE_W_V))
        prev_ru, prev_rv = ru, rv
        prev_su, prev_sv = su, sv

    target_u = true_u + 2.0 * WHITE_W_U
    jump_lags: List[float] = []
    for _ in range(6):
        ru = target_u + float(rng.normal(0.0, 0.025 * WHITE_W_U))
        rv = true_v + float(rng.normal(0.0, 0.025 * WHITE_W_V))
        hist.append(
            FingerObservation(u=ru, v=rv, dip_u=ru, dip_v=rv - 1.2 * WHITE_W_V, score=0.90, shadow_prob=0.10, dt_sec=0.033)
        )
        hist = hist[-WINDOW_LEN:]
        pred = stab.predict(hist)
        su, sv, _, _, _, _ = apply_neural_stationary_lock(
            state, ru, rv, ru, rv - 1.2 * WHITE_W_V,
            pred.corr_u_kw, pred.corr_v_kw, pred.stationary_prob, pred.contact_prob, 0.10,
        )
        jump_lags.append(math.hypot((su - target_u) / WHITE_W_U, (sv - true_v) / WHITE_W_V))

    raw_rms = float(np.sqrt(np.mean(np.square(raw_errs))))
    stab_rms = float(np.sqrt(np.mean(np.square(stab_errs))))
    raw_q = float(np.sqrt(np.mean(np.square(raw_steps))))
    stab_q = float(np.sqrt(np.mean(np.square(stab_steps))))
    return {
        "raw_rms_kw": raw_rms,
        "stab_rms_kw": stab_rms,
        "rms_reduction": (raw_rms - stab_rms) / max(raw_rms, 1e-6),
        "quiver_reduction": (raw_q - stab_q) / max(raw_q, 1e-6),
        "post_jump_lag_kw": float(np.mean(jump_lags[2:])),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train FingerStabilizerNet on Colab A100")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/content/drive/MyDrive/piano_v8/bent_contact_shadow_a100"),
    )
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--synth-train", type=int, default=120000)
    parser.add_argument("--synth-val", type=int, default=15000)
    parser.add_argument("--reextract", action="store_true")
    parser.add_argument("--seed", type=int, default=202612)
    args = parser.parse_args()

    import tensorflow as tf  # type: ignore

    # Disable TF32 on A100 tensor cores so GPU FP32 predictions match CPU TFLite identically
    try:
        tf.config.experimental.enable_tensor_float_32_execution(False)
    except Exception:
        pass

    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    print(f"TF version={tf.__version__}, GPUs={tf.config.list_physical_devices('GPU')}")

    work_dir = Path("/content/stabilizer_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "stabilizer_real_tracks_cache.npz"

    # 1. Extract real tracks
    tracks, real_meta = extract_real_tracks(
        REPO_ROOT / "recordings", cache_path, force_reextract=args.reextract
    )
    emp_u = float(real_meta.get("empirical_stationary_std_u_kw", 0.055))
    emp_v = float(real_meta.get("empirical_stationary_std_v_kw", 0.045))

    x_r_tr, y_r_tr, x_r_va, y_r_va = build_real_windows(tracks)

    # 2. Generate calibrated synthetic trajectories
    x_s_tr, y_s_tr, _reg_s_tr = generate_synthetic_dataset(args.synth_train, args.seed + 1, emp_u, emp_v)
    x_s_va, y_s_va, reg_s_va = generate_synthetic_dataset(args.synth_val, args.seed + 2, emp_u, emp_v)

    # Oversample real training windows 12x so real camera physics strongly guides the weights
    if len(x_r_tr) > 0:
        rep = max(1, min(20, (args.synth_train // 6) // len(x_r_tr)))
        x_r_rep = np.repeat(x_r_tr, rep, axis=0)
        y_r_rep = np.repeat(y_r_tr, rep, axis=0)
        x_train = np.concatenate([x_s_tr, x_r_rep], axis=0)
        y_train = np.concatenate([y_s_tr, y_r_rep], axis=0)
    else:
        x_train, y_train = x_s_tr, y_s_tr

    perm = np.random.default_rng(args.seed).permutation(len(x_train))
    x_train = x_train[perm]
    y_train = y_train[perm]

    # Combined validation (synthetic + real held-out blocks)
    reg_r_va = np.where(y_r_va[:, 2] >= 0.5, 0, 2).astype(np.int32) if len(y_r_va) > 0 else np.zeros((0,), dtype=np.int32)
    x_val_all = np.concatenate([x_s_va, x_r_va], axis=0) if len(x_r_va) > 0 else x_s_va
    y_val_all = np.concatenate([y_s_va, y_r_va], axis=0) if len(y_r_va) > 0 else y_s_va
    reg_val_all = np.concatenate([reg_s_va, reg_r_va], axis=0) if len(y_r_va) > 0 else reg_s_va

    print(f"[Train] Combined train={len(x_train)}, synth_val={len(x_s_va)}, real_val={len(x_r_va)}")

    # 3. Compile & train FingerStabilizerNet
    model = build_finger_stabilizer_model()
    model.summary()

    huber = tf.keras.losses.Huber(delta=0.25, reduction=tf.keras.losses.Reduction.NONE)
    bce = tf.keras.losses.BinaryCrossentropy(from_logits=True, reduction=tf.keras.losses.Reduction.NONE)

    def stabilizer_loss(y_true: Any, y_pred: Any) -> Any:
        tgt_cu = y_true[:, 0]
        tgt_cv = y_true[:, 1]
        tgt_stat = y_true[:, 2]
        tgt_cont = y_true[:, 3]
        w_pos = y_true[:, 4]

        pred_cu = MAX_CORR_KW * y_pred[:, 0]
        pred_cv = MAX_CORR_KW * y_pred[:, 1]
        stat_logit = y_pred[:, 2]
        cont_logit = y_pred[:, 3]

        pos_err_u = huber(tf.expand_dims(tgt_cu, -1), tf.expand_dims(pred_cu, -1))
        pos_err_v = huber(tf.expand_dims(tgt_cv, -1), tf.expand_dims(pred_cv, -1))
        loss_pos = w_pos * (pos_err_u + 0.85 * pos_err_v)

        loss_stat = bce(tf.expand_dims(tgt_stat, -1), tf.expand_dims(stat_logit, -1))
        loss_cont = 0.55 * bce(tf.expand_dims(tgt_cont, -1), tf.expand_dims(cont_logit, -1))
        return tf.reduce_mean(loss_pos + loss_stat + loss_cont)

    steps_per_epoch = max(1, len(x_train) // args.batch_size)
    lr_sched = tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=1.5e-3,
        decay_steps=args.epochs * steps_per_epoch,
        alpha=0.03,
    )
    opt = tf.keras.optimizers.AdamW(learning_rate=lr_sched, weight_decay=1e-4, clipnorm=1.0)
    model.compile(optimizer=opt, loss=stabilizer_loss)

    best_score = -1e9
    best_weights_path = work_dir / "best_weights.weights.h5"
    best_metrics: Dict[str, float] = {}

    for ep in range(1, args.epochs + 1):
        hist = model.fit(
            x_train,
            y_train,
            batch_size=args.batch_size,
            epochs=1,
            verbose=0,
        )
        tr_loss = float(hist.history["loss"][0])
        m_all = _evaluate_val_metrics(model, x_val_all, y_val_all, reg_val_all)
        score = m_all["balanced_score"]
        improved = score > best_score
        if improved:
            best_score = score
            best_metrics = m_all
            model.save_weights(str(best_weights_path))
        if ep == 1 or ep % 5 == 0 or ep == args.epochs or improved:
            print(
                f"Epoch {ep:02d}/{args.epochs} | loss={tr_loss:.4f} | "
                f"stat_red={m_all['stat_rms_reduction']*100:.1f}% | "
                f"auroc={m_all['stationary_auroc']:.4f} | "
                f"jump_mae={m_all['jump_mae_kw']:.4f} | "
                f"outlier_red={m_all['outlier_rejection']*100:.1f}% | "
                f"score={score:.4f}{' *BEST*' if improved else ''}"
            )

    model.load_weights(str(best_weights_path))
    m_synth = _evaluate_val_metrics(model, x_s_va, y_s_va, reg_s_va)
    m_real = _evaluate_val_metrics(model, x_r_va, y_r_va, reg_r_va) if len(x_r_va) > 0 else {}

    # 4. Export static batch=1 FP32 TFLite with strict built-in ops ONLY
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2  # type: ignore

    @tf.function(
        input_signature=[
            tf.TensorSpec(shape=[1, WINDOW_LEN, NUM_FEATURES], dtype=tf.float32, name="finger_seq")
        ]
    )
    def _serving_fn(finger_seq: Any) -> Any:
        return model(finger_seq, training=False)

    concrete_fn = _serving_fn.get_concrete_function()
    frozen_fn = convert_variables_to_constants_v2(concrete_fn)
    conv = tf.lite.TFLiteConverter.from_concrete_functions([frozen_fn], model)
    conv.optimizations = []
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    tflite_bytes = conv.convert()

    local_model_dir = BACKEND_DIR / "models"
    local_model_dir.mkdir(parents=True, exist_ok=True)
    tflite_path = local_model_dir / "finger_stabilizer.tflite"
    meta_path = local_model_dir / "finger_stabilizer_meta.json"
    tflite_path.write_bytes(tflite_bytes)

    # Verify static batch=1 shape_signatures, ops & Keras vs TFLite parity
    from ai_edge_litert.interpreter import Interpreter as LiteRTInterpreter  # type: ignore

    interp = LiteRTInterpreter(model_path=str(tflite_path), num_threads=1)
    interp.allocate_tensors()
    in_sigs = [d["shape_signature"].tolist() for d in interp.get_input_details()]
    out_sigs = [d["shape_signature"].tolist() for d in interp.get_output_details()]
    if any(-1 in sig for sig in in_sigs + out_sigs):
        raise RuntimeError(f"Dynamic -1 dimension in finger_stabilizer.tflite: in={in_sigs}, out={out_sigs}")
    op_names = sorted({str(op.get("op_name", "")) for op in interp._get_ops_details()}) if hasattr(interp, "_get_ops_details") else []
    flex_ops = [
        op
        for op in op_names
        if "FLEX" in op.upper() or "CUSTOM" in op.upper() or "VARIABLE" in op.upper() or "VAR_HANDLE" in op.upper()
    ]

    in_idx = int(interp.get_input_details()[0]["index"])
    out_idx = int(interp.get_output_details()[0]["index"])
    n_parity = min(256, len(x_s_va))
    keras_sub = np.asarray(model.predict(x_s_va[:n_parity], batch_size=256, verbose=0), dtype=np.float32)
    tfl_sub = np.empty_like(keras_sub)
    t0 = time.perf_counter()
    for j in range(n_parity):
        interp.set_tensor(in_idx, x_s_va[j : j + 1])
        interp.invoke()
        tfl_sub[j] = np.asarray(interp.get_tensor(out_idx)[0], dtype=np.float32)
    mean_lat_ms = (time.perf_counter() - t0) * 1000.0 / max(1, n_parity)
    max_abs_diff = float(np.max(np.abs(keras_sub - tfl_sub)))

    # Write provisional meta so FingerStabilizerInference loads it for real-video benchmark
    param_count = int(model.count_params())
    meta_payload: Dict[str, Any] = {
        "model_name": "FingerStabilizerNet",
        "model_version": MODEL_VERSION,
        "window_len": WINDOW_LEN,
        "num_features": NUM_FEATURES,
        "white_w_u": WHITE_W_U,
        "white_w_v": WHITE_W_V,
        "max_corr_kw": MAX_CORR_KW,
        "param_count": param_count,
        "tflite_bytes": len(tflite_bytes),
        "tflite_ops": op_names,
        "parity_max_abs_diff": max_abs_diff,
        "cpu_latency_ms": round(mean_lat_ms, 4),
        "synth_val_metrics": m_synth,
        "real_val_metrics": m_real,
        "real_extraction": real_meta,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    # 5. End-to-End Real-Video & Ground-Truth Synthetic Before vs After Benchmarks
    real_e2e = _benchmark_real_videos_end_to_end(tracks, tflite_path, meta_path)
    synth_e2e = _benchmark_synth_e2e(tflite_path, meta_path)
    meta_payload["real_e2e_benchmark"] = real_e2e
    meta_payload["synth_e2e_benchmark"] = synth_e2e

    gates = {
        "real_hold_frames >= 50": real_e2e["hold_frames"] >= 50,
        "synth_8f_stat_rms_reduction >= 0.62": m_synth["stat_rms_reduction"] >= 0.62,
        "synth_e2e_rms_reduction >= 0.75": synth_e2e["rms_reduction"] >= 0.75,
        "synth_e2e_quiver_reduction >= 0.80": synth_e2e["quiver_reduction"] >= 0.80,
        "synth_e2e_post_jump_lag_kw <= 0.15": synth_e2e["post_jump_lag_kw"] <= 0.15,
        "stationary_auroc >= 0.96": m_synth["stationary_auroc"] >= 0.96,
        "jump_mae_kw <= 0.12": m_synth["jump_mae_kw"] <= 0.12,
        "outlier_rejection >= 0.60": m_synth["outlier_rejection"] >= 0.60,
        "real_nn_rms_reduction >= 0.25": real_e2e["real_nn_rms_reduction"] >= 0.25,
        "real_e2e_quiver_reduction >= 0.72": real_e2e["real_quiver_reduction"] >= 0.72,
        "real_e2e_stab_rms_kw <= 0.045": real_e2e["stab_rms_kw"] <= 0.045,
        "real_hold_flips_reduced_or_zero": real_e2e["stab_hold_key_flips"] <= real_e2e["raw_hold_key_flips"],
        "parity_max_abs_diff < 1e-4": max_abs_diff < 1e-4,
        "zero_flex_ops": len(flex_ops) == 0,
        "cpu_latency_ms < 0.5": mean_lat_ms < 0.5,
    }
    all_pass = all(gates.values())
    meta_payload["acceptance_gates"] = gates
    meta_payload["acceptance_passed"] = all_pass
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    # Copy artifacts to web/public/models and Drive out_dir
    web_model_dir = REPO_ROOT / "web" / "public" / "models"
    web_model_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(tflite_path, web_model_dir / "finger_stabilizer.tflite")
    shutil.copy2(meta_path, web_model_dir / "finger_stabilizer_meta.json")
    shutil.copy2(tflite_path, args.out_dir / "finger_stabilizer.tflite")
    shutil.copy2(meta_path, args.out_dir / "finger_stabilizer_meta.json")

    print("\n================ FingerStabilizerNet v2.1 Report ================")
    print(f"Params: {param_count} | Size: {len(tflite_bytes)/1024:.1f} KB | Latency: {mean_lat_ms:.3f} ms")
    print(f"Ops: {op_names} | Flex ops: {flex_ops} | Parity diff: {max_abs_diff:.2e}")
    print(f"Synth Val: {json.dumps(m_synth, indent=2)}")
    if m_real:
        print(f"Real Val: {json.dumps(m_real, indent=2)}")
    print(f"Synth E2E Before/After: {json.dumps(synth_e2e, indent=2)}")
    print(f"Real Video End-to-End Before/After: {json.dumps(real_e2e, indent=2)}")
    for gname, gpass in gates.items():
        print(f"  [{'PASS' if gpass else 'FAIL'}] {gname}")
    print(f"ACCEPTANCE RESULT: {'PASS' if all_pass else 'FAIL'}")
    return 0 if all_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())

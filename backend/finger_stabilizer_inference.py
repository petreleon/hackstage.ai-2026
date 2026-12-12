#!/usr/bin/env python3
"""Temporal neural fingertip & contact stabilizer (FingerStabilizerNet + anchor lock).

Provides exact Python parity with the browser TypeScript implementation
(`web/src/vision/litertModels.ts` -> `FingerStabilizerBrowser` and
`web/src/vision/browserPianoEngine.ts` -> `applyNeuralStationaryLock`):
  - `build_stabilizer_window(history)` -> `(8, 10)` float32 causal feature matrix
  - `apply_neural_stationary_lock(...)` -> denoised UV, stationary gate, fused prob
  - `FingerStabilizerInference` -> LiteRT (`ai_edge_litert` / `tf.lite`) runtime + fallback
  - `--self-test` CLI verifying finite adversarial outputs, stationary RMS reduction,
    and fast-jump responsiveness.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
for _p in (str(REPO_ROOT), str(BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

WINDOW_LEN = 8
NUM_FEATURES = 10
WHITE_W_U = 252.0 / 265.0 / 15.0  # 0.06339622641509434
WHITE_W_V = 16.8 / 178.0  # 0.09438202247191011
MAX_CORR_KW = 1.5

DEFAULT_MODEL_PATH = BACKEND_DIR / "models" / "finger_stabilizer.tflite"
DEFAULT_META_PATH = BACKEND_DIR / "models" / "finger_stabilizer_meta.json"


@dataclass
class FingerObservation:
    """Single causal raw observation for one tracked finger slot."""

    u: float
    v: float
    dip_u: float
    dip_v: float
    score: float
    shadow_prob: float
    dt_sec: float = 0.033


@dataclass
class StabilizerPrediction:
    """Raw output decoded from `FingerStabilizerNet`."""

    corr_u_kw: float
    corr_v_kw: float
    stationary_prob: float
    contact_prob: float
    latency_ms: float
    used_model: bool = True


@dataclass
class FingerAnchorState:
    """Persistent per-slot stabilized state across frames."""

    initialized: bool = False
    stab_u: float = 0.0
    stab_v: float = 0.0
    stab_dip_u: float = 0.0
    stab_dip_v: float = 0.0
    stationary_prob: float = 0.0


def _clamp(val: float, lo: float, hi: float) -> float:
    if not math.isfinite(val):
        return 0.0
    return lo if val < lo else (hi if val > hi else val)


def _finite_or(val: Any, fallback: float = 0.0) -> float:
    if isinstance(val, bool):
        return fallback
    try:
        f = float(val)
    except (TypeError, ValueError):
        return fallback
    return f if math.isfinite(f) else fallback


def _sigmoid_scalar(x: float) -> float:
    xf = _finite_or(x, -10.0)
    xc = -30.0 if xf < -30.0 else (30.0 if xf > 30.0 else xf)
    return 1.0 / (1.0 + math.exp(-xc))


def _unpack_obs(item: Any) -> FingerObservation:
    if isinstance(item, FingerObservation):
        return FingerObservation(
            u=_finite_or(item.u, 0.0),
            v=_finite_or(item.v, 0.0),
            dip_u=_finite_or(item.dip_u, 0.0),
            dip_v=_finite_or(item.dip_v, 0.0),
            score=_finite_or(item.score, 0.0),
            shadow_prob=_finite_or(item.shadow_prob, 0.0),
            dt_sec=_finite_or(item.dt_sec, 0.033),
        )
    if isinstance(item, Mapping):
        u = _finite_or(item.get("u", 0.0), 0.0)
        v = _finite_or(item.get("v", 0.0), 0.0)
        dip_u = _finite_or(item.get("dip_u", item.get("dipU", u)), u)
        dip_v = _finite_or(item.get("dip_v", item.get("dipV", v)), v)
        score = _finite_or(item.get("score", 0.0), 0.0)
        shadow_prob = _finite_or(item.get("shadow_prob", item.get("shadowProb", 0.0)), 0.0)
        dt_sec = _finite_or(item.get("dt_sec", item.get("dtSec", 0.033)), 0.033)
        return FingerObservation(
            u=u,
            v=v,
            dip_u=dip_u,
            dip_v=dip_v,
            score=score,
            shadow_prob=shadow_prob,
            dt_sec=dt_sec,
        )
    u = _finite_or(getattr(item, "u", 0.0), 0.0)
    v = _finite_or(getattr(item, "v", 0.0), 0.0)
    dip_u = _finite_or(getattr(item, "dip_u", getattr(item, "dipU", u)), u)
    dip_v = _finite_or(getattr(item, "dip_v", getattr(item, "dipV", v)), v)
    score = _finite_or(getattr(item, "score", 0.0), 0.0)
    shadow_prob = _finite_or(getattr(item, "shadow_prob", getattr(item, "shadowProb", 0.0)), 0.0)
    dt_sec = _finite_or(getattr(item, "dt_sec", getattr(item, "dtSec", 0.033)), 0.033)
    return FingerObservation(
        u=u,
        v=v,
        dip_u=dip_u,
        dip_v=dip_v,
        score=score,
        shadow_prob=shadow_prob,
        dt_sec=dt_sec,
    )


def build_stabilizer_window(
    history: Sequence[Any],
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build exact `(8, 10)` float32 causal feature window from 1..8 raw observations.

    Must remain bit-for-bit aligned with `FingerStabilizerBrowser.buildFeatureWindow`
    in `web/src/vision/litertModels.ts`.
    """
    buf = (
        out
        if (
            out is not None
            and isinstance(out, np.ndarray)
            and out.shape == (WINDOW_LEN, NUM_FEATURES)
            and out.dtype == np.float32
        )
        else np.zeros((WINDOW_LEN, NUM_FEATURES), dtype=np.float32)
    )
    buf.fill(0.0)

    if not history:
        return buf

    tail_raw = history[-WINDOW_LEN:]
    tail = [_unpack_obs(x) for x in tail_raw]
    m = len(tail)
    if m <= 0:
        return buf

    pad = WINDOW_LEN - m
    last = tail[-1]
    last_u = last.u
    last_v = last.v

    for k in range(WINDOW_LEN):
        is_pad = k < pad
        cur = tail[0] if is_pad else tail[k - pad]
        prev = tail[0] if (k == 0 or (k - 1) < pad) else tail[k - 1 - pad]

        raw_dt = cur.dt_sec
        dt = 0.008 if raw_dt < 0.008 else (0.25 if raw_dt > 0.25 else raw_dt)
        if not math.isfinite(dt) or dt <= 0.0:
            dt = 0.033

        rel_u = _clamp((cur.u - last_u) / WHITE_W_U, -4.0, 4.0)
        rel_v = _clamp((cur.v - last_v) / WHITE_W_V, -4.0, 4.0)

        if k == 0 or is_pad:
            vel_u = 0.0
            vel_v = 0.0
        else:
            vel_u = _clamp(((cur.u - prev.u) / WHITE_W_U) / dt, -25.0, 25.0) / 10.0
            vel_v = _clamp(((cur.v - prev.v) / WHITE_W_V) / dt, -25.0, 25.0) / 10.0

        speed = _clamp(math.hypot(vel_u, 0.7 * vel_v), 0.0, 3.5)
        det_score = _clamp(cur.score, 0.0, 1.0)
        shadow_prob = _clamp(cur.shadow_prob, 0.0, 1.0)
        dip_du = _clamp((cur.u - cur.dip_u) / WHITE_W_U, -2.5, 2.5)
        dip_dv = _clamp((cur.v - cur.dip_v) / WHITE_W_V, -2.5, 2.5)
        dt_norm = 0.0 if is_pad else _clamp(dt / 0.05, 0.1, 4.0)

        vals = (
            rel_u,
            rel_v,
            vel_u,
            vel_v,
            speed,
            det_score,
            shadow_prob,
            dip_du,
            dip_dv,
            dt_norm,
        )
        for j, v in enumerate(vals):
            buf[k, j] = float(v) if math.isfinite(v) else 0.0

    return buf


def apply_neural_stationary_lock(
    state: FingerAnchorState,
    raw_u: float,
    raw_v: float,
    raw_dip_u: float,
    raw_dip_v: float,
    corr_u_kw: float,
    corr_v_kw: float,
    stationary_prob: float,
    contact_prob: float,
    raw_shadow_prob: float,
) -> Tuple[float, float, float, float, float, float]:
    """Update persistent `FingerAnchorState` with neural-gated stationary lock.

    Returns `(stab_u, stab_v, stab_dip_u, stab_dip_v, stationary_prob, fused_shadow_prob)`.
    Identical contract to `browserPianoEngine.ts`.
    """
    ru = _finite_or(raw_u, 0.5)
    rv = _finite_or(raw_v, 0.5)
    rdu = _finite_or(raw_dip_u, ru)
    rdv = _finite_or(raw_dip_v, rv)
    cu = _clamp(_finite_or(corr_u_kw, 0.0), -MAX_CORR_KW, MAX_CORR_KW)
    cv = _clamp(_finite_or(corr_v_kw, 0.0), -MAX_CORR_KW, MAX_CORR_KW)
    p_still = _clamp(_finite_or(stationary_prob, 0.0), 0.0, 1.0)
    c_prob = _clamp(_finite_or(contact_prob, 0.0), 0.0, 1.0)
    r_sh = _clamp(_finite_or(raw_shadow_prob, 0.0), 0.0, 1.0)

    u_nn = ru + cu * WHITE_W_U
    v_nn = rv + cv * WHITE_W_V

    if not state.initialized:
        state.initialized = True
        state.stab_u = u_nn
        state.stab_v = v_nn
        state.stab_dip_u = rdu
        state.stab_dip_v = rdv
    else:
        dist_kw = math.hypot(
            (u_nn - state.stab_u) / WHITE_W_U,
            (v_nn - state.stab_v) / WHITE_W_V,
        )
        if p_still >= 0.72 and dist_kw < 0.085:
            alpha = 0.0
        elif p_still >= 0.65 and dist_kw < 0.26:
            t = (dist_kw - 0.085) / 0.175
            alpha = _clamp(0.05 + 0.10 * t, 0.04, 0.16)
        elif p_still >= 0.45 and dist_kw < 0.40:
            alpha = _clamp(0.22 + 0.48 * (1.0 - p_still) + 0.35 * dist_kw, 0.20, 0.78)
        else:
            alpha = _clamp(0.75 + 0.23 * (1.0 - p_still), 0.75, 0.98)

        state.stab_u += alpha * (u_nn - state.stab_u)
        state.stab_v += alpha * (v_nn - state.stab_v)
        dip_alpha = 0.04 if alpha == 0.0 else alpha
        state.stab_dip_u += dip_alpha * (rdu - state.stab_dip_u)
        state.stab_dip_v += dip_alpha * (rdv - state.stab_dip_v)

    state.stationary_prob = p_still
    nn_weight = 0.55 if p_still >= 0.65 else 0.35
    fused_shadow_prob = _clamp((1.0 - nn_weight) * r_sh + nn_weight * c_prob, 0.0, 1.0)
    return (
        state.stab_u,
        state.stab_v,
        state.stab_dip_u,
        state.stab_dip_v,
        p_still,
        fused_shadow_prob,
    )


def _create_litert_interpreter(model_path: Path, num_threads: int = 1) -> Tuple[Any, str]:
    try:
        from ai_edge_litert.interpreter import Interpreter as LiteRTInterpreter  # type: ignore

        try:
            interp = LiteRTInterpreter(model_path=str(model_path), num_threads=num_threads)
        except TypeError:
            interp = LiteRTInterpreter(model_path=str(model_path))
        interp.allocate_tensors()
        return interp, "ai_edge_litert"
    except ImportError:
        import tensorflow as tf  # type: ignore

        try:
            interp = tf.lite.Interpreter(model_path=str(model_path), num_threads=num_threads)
        except TypeError:
            interp = tf.lite.Interpreter(model_path=str(model_path))
        interp.allocate_tensors()
        return interp, "tf.lite"


class FingerStabilizerInference:
    """LiteRT runtime wrapper for `FingerStabilizerNet` with deterministic fallback."""

    def __init__(
        self,
        model_path: Optional[Path] = None,
        meta_path: Optional[Path] = None,
        num_threads: int = 1,
    ) -> None:
        self.model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        self.meta_path = Path(meta_path) if meta_path is not None else DEFAULT_META_PATH
        self.meta: Dict[str, Any] = {}
        self.max_corr_kw = MAX_CORR_KW
        self.version = "FingerStabilizerNet-fallback"
        self.backend_name = "deterministic"
        self._interp: Any = None
        self._in_idx: int = 0
        self._out_idx: int = 0
        self._win_buf = np.zeros((WINDOW_LEN, NUM_FEATURES), dtype=np.float32)

        if self.meta_path.exists():
            try:
                loaded = json.loads(self.meta_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.meta = loaded
                    if isinstance(loaded.get("model_version"), str) and loaded["model_version"]:
                        self.version = loaded["model_version"]
                    self.max_corr_kw = _clamp(
                        _finite_or(loaded.get("max_corr_kw", MAX_CORR_KW), MAX_CORR_KW),
                        0.2,
                        3.0,
                    )
            except Exception:
                self.meta = {}

        if self.model_path.exists():
            try:
                interp, backend = _create_litert_interpreter(self.model_path, num_threads=num_threads)
                in_details = interp.get_input_details()
                out_details = interp.get_output_details()
                if (
                    in_details
                    and out_details
                    and tuple(in_details[0]["shape"]) == (1, WINDOW_LEN, NUM_FEATURES)
                    and tuple(out_details[0]["shape"]) == (1, 4)
                ):
                    self._interp = interp
                    self._in_idx = int(in_details[0]["index"])
                    self._out_idx = int(out_details[0]["index"])
                    self.backend_name = backend
            except Exception:
                self._interp = None

    @property
    def is_model_loaded(self) -> bool:
        return self._interp is not None

    def _fallback_predict(self, history: Sequence[Any], t0: float) -> StabilizerPrediction:
        if not history:
            return StabilizerPrediction(
                corr_u_kw=0.0,
                corr_v_kw=0.0,
                stationary_prob=0.5,
                contact_prob=0.0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                used_model=False,
            )
        tail = [_unpack_obs(x) for x in history[-WINDOW_LEN:]]
        last = tail[-1]
        if len(tail) == 1:
            return StabilizerPrediction(
                corr_u_kw=0.0,
                corr_v_kw=0.0,
                stationary_prob=0.6,
                contact_prob=_clamp(last.shadow_prob, 0.0, 1.0),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                used_model=False,
            )
        us = np.array([t.u for t in tail], dtype=np.float64)
        vs = np.array([t.v for t in tail], dtype=np.float64)
        med_u = float(np.median(us[-min(5, len(us)) :]))
        med_v = float(np.median(vs[-min(5, len(vs)) :]))
        disp_kw = math.hypot((last.u - med_u) / WHITE_W_U, (last.v - med_v) / WHITE_W_V)
        is_still_prob = _sigmoid_scalar((0.20 - disp_kw) * 16.0)
        corr_u = _clamp((med_u - last.u) / WHITE_W_U, -self.max_corr_kw, self.max_corr_kw) * is_still_prob
        corr_v = _clamp((med_v - last.v) / WHITE_W_V, -self.max_corr_kw, self.max_corr_kw) * is_still_prob
        med_sh = float(np.median([_clamp(t.shadow_prob, 0.0, 1.0) for t in tail[-min(4, len(tail)) :]]))
        return StabilizerPrediction(
            corr_u_kw=corr_u,
            corr_v_kw=corr_v,
            stationary_prob=is_still_prob,
            contact_prob=med_sh,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            used_model=False,
        )

    def predict(self, history: Sequence[Any]) -> StabilizerPrediction:
        """Predict spatial correction + stationary probability + stabilized contact probability."""
        t0 = time.perf_counter()
        if not history:
            return StabilizerPrediction(
                corr_u_kw=0.0,
                corr_v_kw=0.0,
                stationary_prob=0.5,
                contact_prob=0.0,
                latency_ms=0.0,
                used_model=self._interp is not None,
            )

        if self._interp is None:
            return self._fallback_predict(history, t0)

        win = build_stabilizer_window(history, out=self._win_buf)
        if not np.all(np.isfinite(win)):
            win = np.nan_to_num(win, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        self._interp.set_tensor(self._in_idx, win[None, :, :])
        self._interp.invoke()
        raw_out = np.asarray(self._interp.get_tensor(self._out_idx), dtype=np.float32).reshape(-1)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        if raw_out.size < 4 or not np.all(np.isfinite(raw_out[:4])):
            return self._fallback_predict(history, t0)

        corr_u_kw = _clamp(float(raw_out[0]) * self.max_corr_kw, -self.max_corr_kw, self.max_corr_kw)
        corr_v_kw = _clamp(float(raw_out[1]) * self.max_corr_kw, -self.max_corr_kw, self.max_corr_kw)
        stationary_prob = _sigmoid_scalar(float(raw_out[2]))
        contact_prob = _sigmoid_scalar(float(raw_out[3]))
        return StabilizerPrediction(
            corr_u_kw=corr_u_kw,
            corr_v_kw=corr_v_kw,
            stationary_prob=stationary_prob,
            contact_prob=contact_prob,
            latency_ms=latency_ms,
            used_model=True,
        )


def run_self_test(
    model_path: Optional[Path] = None,
    meta_path: Optional[Path] = None,
) -> int:
    """Run runtime contract, adversarial safety, stationary jitter & jump-lag self-tests."""
    stab = FingerStabilizerInference(model_path=model_path, meta_path=meta_path)
    print(
        f"Loaded FingerStabilizerInference: version={stab.version} "
        f"backend={stab.backend_name} model_loaded={stab.is_model_loaded}"
    )

    if not stab.is_model_loaded:
        print("FAIL: TFLite model missing or failed to load.")
        return 1

    # 1. Adversarial NaN / Inf / empty guards
    empty_pred = stab.predict([])
    nan_hist = [
        {
            "u": float("nan"),
            "v": float("inf"),
            "dipU": float("-inf"),
            "dipV": float("nan"),
            "score": float("nan"),
            "shadowProb": float("inf"),
            "dtSec": 0.0,
        }
        for _ in range(4)
    ]
    nan_pred = stab.predict(nan_hist)
    for tag, p in (("empty", empty_pred), ("nan", nan_pred)):
        vals = (p.corr_u_kw, p.corr_v_kw, p.stationary_prob, p.contact_prob)
        if not all(math.isfinite(x) for x in vals):
            print(f"FAIL: adversarial {tag} produced non-finite output: {p}")
            return 1

    # 2. Stationary jitter stress test (120 frames with sigma = 0.08 kw + 2 outlier spikes)
    rng = np.random.default_rng(42)
    true_u, true_v = 0.42, 0.56
    hist: list[FingerObservation] = []
    state = FingerAnchorState()
    raw_errs: list[float] = []
    stab_errs: list[float] = []
    latencies: list[float] = []

    for i in range(120):
        noise_u = float(rng.normal(0.0, 0.075 * WHITE_W_U))
        noise_v = float(rng.normal(0.0, 0.060 * WHITE_W_V))
        if i in (35, 80):
            noise_u += 0.45 * WHITE_W_U
        ru = true_u + noise_u
        rv = true_v + noise_v
        hist.append(
            FingerObservation(
                u=ru,
                v=rv,
                dip_u=ru,
                dip_v=rv - 1.2 * WHITE_W_V,
                score=0.88,
                shadow_prob=0.92 if i > 20 else 0.08,
                dt_sec=0.033,
            )
        )
        hist = hist[-WINDOW_LEN:]
        pred = stab.predict(hist)
        latencies.append(pred.latency_ms)
        su, sv, _, _, _, _ = apply_neural_stationary_lock(
            state,
            ru,
            rv,
            ru,
            rv - 1.2 * WHITE_W_V,
            pred.corr_u_kw,
            pred.corr_v_kw,
            pred.stationary_prob,
            pred.contact_prob,
            hist[-1].shadow_prob,
        )
        if i >= 10:
            raw_errs.append(math.hypot((ru - true_u) / WHITE_W_U, (rv - true_v) / WHITE_W_V))
            stab_errs.append(math.hypot((su - true_u) / WHITE_W_U, (sv - true_v) / WHITE_W_V))

    raw_rms = float(np.sqrt(np.mean(np.square(raw_errs))))
    stab_rms = float(np.sqrt(np.mean(np.square(stab_errs))))
    jitter_red = (raw_rms - stab_rms) / max(raw_rms, 1e-6)

    # 3. Fast intentional 2.0-key jump test (must track within <= 0.15 kw within 2 frames)
    target_u = true_u + 2.0 * WHITE_W_U
    jump_lags: list[float] = []
    for i in range(6):
        ru = target_u + float(rng.normal(0.0, 0.03 * WHITE_W_U))
        rv = true_v + float(rng.normal(0.0, 0.03 * WHITE_W_V))
        hist.append(
            FingerObservation(
                u=ru,
                v=rv,
                dip_u=ru,
                dip_v=rv - 1.2 * WHITE_W_V,
                score=0.90,
                shadow_prob=0.10,
                dt_sec=0.033,
            )
        )
        hist = hist[-WINDOW_LEN:]
        pred = stab.predict(hist)
        su, sv, _, _, _, _ = apply_neural_stationary_lock(
            state,
            ru,
            rv,
            ru,
            rv - 1.2 * WHITE_W_V,
            pred.corr_u_kw,
            pred.corr_v_kw,
            pred.stationary_prob,
            pred.contact_prob,
            0.10,
        )
        jump_lags.append(math.hypot((su - target_u) / WHITE_W_U, (sv - true_v) / WHITE_W_V))

    mean_lat = float(np.mean(latencies))
    post_jump_err = float(np.mean(jump_lags[2:]))
    print(
        f"Stationary RMS (raw -> stab): {raw_rms:.4f} -> {stab_rms:.4f} kw "
        f"(reduction={jitter_red * 100.0:.1f}%)"
    )
    print(f"Post-jump lag (frames 2..5): {post_jump_err:.4f} kw | Mean latency: {mean_lat:.3f} ms")

    ok = jitter_red >= 0.75 and post_jump_err <= 0.15 and mean_lat < 1.5
    print(f"SELF-TEST RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="FingerStabilizerNet LiteRT inference & self-test")
    parser.add_argument("--self-test", action="store_true", help="Run runtime verification tests")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--meta", type=Path, default=DEFAULT_META_PATH)
    args = parser.parse_args()
    if args.self_test:
        return run_self_test(model_path=args.model, meta_path=args.meta)
    stab = FingerStabilizerInference(model_path=args.model, meta_path=args.meta)
    print(json.dumps({"version": stab.version, "backend": stab.backend_name, "loaded": stab.is_model_loaded}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

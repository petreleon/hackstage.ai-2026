"""Viral Synthesia + Top-Right Recorded Profile PiP video template generator.

Generates share-ready H.264 + AAC MP4 videos (9:16 TikTok/Reels/Shorts or 16:9
YouTube/Demo) combining:
  - Full Synthesia falling-notes waterfall + glowing hit-line + particle sparks
  - Accurate 25-key F3-F5 (MIDI 53..77) keyboard synchronized with recorded notes
  - Rounded profile PiP card in the top-right corner playing the recorded video
    (overlay_cam.mp4 / raw_cam.mp4 / any custom video) with handle & bent-paper telemetry
  - Top-left viral hook + rotating kinetic captions + end CTA (strictly zero overlap)
  - Synthesized stereo piano audio matching every triggered note cleanly

Usage examples:
  .venv/bin/python backend/viral_video_template.py \
    --session recordings/session_20261212_163636 \
    --aspect 9:16 --start 11.0 --duration 14.0 \
    --output exports/viral_synthesia_9x16.mp4

  .venv/bin/python backend/viral_video_template.py \
    --session recordings/session_20261212_163636 \
    --aspect 16:9 --start 11.0 --duration 14.0 \
    --output exports/viral_synthesia_16x9.mp4
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import wave
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

# ---------------------------------------------------------------------------
# Piano Geometry & Pitch Palette (matches web/src/music/pianoLayout.ts)
# ---------------------------------------------------------------------------
MIDI_MIN = 53  # F3
MIDI_MAX = 77  # F5
WHITE_KEY_COUNT = 15
BLACK_TO_WHITE_W_RATIO = 12.0 / 16.8
BLACK_TO_WHITE_H_RATIO = 73.0 / 118.0
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
WHITE_SEMITONES = (0, 2, 4, 5, 7, 9, 11)
BLACK_AFTER_SCALE_DEG = {0, 1, 3, 4, 5}


@dataclass(frozen=True)
class KeyDef:
    midi: int
    note_name: str
    is_black: bool
    x_norm: float
    w_norm: float
    h_norm: float
    color_rgb: Tuple[int, int, int]
    glow_rgb: Tuple[int, int, int]


@dataclass
class NoteEvent:
    midi: int
    start_s: float
    end_s: float
    note_name: str
    is_black: bool
    color_rgb: Tuple[int, int, int]
    glow_rgb: Tuple[int, int, int]


@dataclass
class FrameTelemetry:
    t: float
    active_midis: List[int]
    keys_locked: int
    is_bent: bool
    bend_max_px: float
    page_status: str


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    life: float
    max_life: float
    color_rgb: Tuple[int, int, int]


def midi_to_note_name(midi: int) -> str:
    semitone = midi % 12
    octave = (midi // 12) - 1
    return f"{NOTE_NAMES[semitone]}{octave}"


def _pitch_palette(midi: int, is_black: bool) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
    """Vibrant Synthesia emerald/cyan/sky/violet palette across the 2-octave keyboard."""
    if is_black:
        return (139, 92, 246), (196, 181, 253)  # violet-500 / violet-300
    if midi < 60:
        return (56, 189, 248), (125, 211, 252)  # sky-400 (bass register)
    if midi in (60, 65, 72, 77):
        return (16, 185, 129), (110, 231, 183)  # emerald-500 (anchors C/F)
    return (34, 211, 238), (103, 232, 249)  # cyan-400


def build_compact_keys() -> List[KeyDef]:
    start_white_idx = 3  # F3
    start_octave = 3
    white_w = 1.0 / float(WHITE_KEY_COUNT)
    black_w = white_w * BLACK_TO_WHITE_W_RATIO
    half_bw = 0.5 * black_w
    keys: List[KeyDef] = []

    for i in range(WHITE_KEY_COUNT):
        w_abs = start_white_idx + i
        octave = start_octave + (w_abs // 7)
        scale_deg = w_abs % 7
        semitone = WHITE_SEMITONES[scale_deg]
        midi = 12 * (octave + 1) + semitone
        col, glow = _pitch_palette(midi, False)
        keys.append(
            KeyDef(
                midi=midi,
                note_name=midi_to_note_name(midi),
                is_black=False,
                x_norm=i * white_w,
                w_norm=white_w,
                h_norm=1.0,
                color_rgb=col,
                glow_rgb=glow,
            )
        )
        if scale_deg in BLACK_AFTER_SCALE_DEG and i < WHITE_KEY_COUNT - 1:
            b_midi = midi + 1
            if MIDI_MIN <= b_midi <= MIDI_MAX:
                b_col, b_glow = _pitch_palette(b_midi, True)
                keys.append(
                    KeyDef(
                        midi=b_midi,
                        note_name=midi_to_note_name(b_midi),
                        is_black=True,
                        x_norm=(i + 1) * white_w - half_bw,
                        w_norm=black_w,
                        h_norm=BLACK_TO_WHITE_H_RATIO,
                        color_rgb=b_col,
                        glow_rgb=b_glow,
                    )
                )
    return keys


KEYS = build_compact_keys()
KEYS_BY_MIDI: Dict[int, KeyDef] = {k.midi: k for k in KEYS}
WHITE_KEYS = [k for k in KEYS if not k.is_black]
BLACK_KEYS = [k for k in KEYS if k.is_black]


# ---------------------------------------------------------------------------
# Font Discovery (macOS Romanian diacritics supported natively)
# ---------------------------------------------------------------------------
_BOLD_FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/SFNSRounded.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
)
_REG_FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
)


def _load_font(size: int, *, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = _BOLD_FONT_CANDIDATES if bold else _REG_FONT_CANDIDATES
    for path in candidates:
        if Path(path).is_file():
            try:
                if path.endswith(".ttc"):
                    f = ImageFont.truetype(path, size=size, index=1 if bold else 0)
                else:
                    f = ImageFont.truetype(path, size=size)
                if bold and hasattr(f, "set_variation_by_name"):
                    try:
                        f.set_variation_by_name("Bold")
                    except Exception:
                        pass
                return f
            except Exception:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# Recording / Event Loading & Musical Debouncing
# ---------------------------------------------------------------------------
def load_session_telemetry(
    events_path: Path,
    video_fps_fallback: float,
) -> List[FrameTelemetry]:
    if not events_path.is_file():
        return []
    rows: List[FrameTelemetry] = []
    for idx, line in enumerate(events_path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        d = json.loads(line)
        t = float(d.get("t", idx / max(video_fps_fallback, 1.0)))
        raw_midis = d.get("active_midis") or []
        midis = sorted({int(m) for m in raw_midis if MIDI_MIN <= int(m) <= MIDI_MAX})
        rows.append(
            FrameTelemetry(
                t=t,
                active_midis=midis,
                keys_locked=int(d.get("keys_locked", 0)),
                is_bent=bool(d.get("is_bent", False)),
                bend_max_px=float(d.get("bend_max_px", 0.0)),
                page_status=str(d.get("page_status", "SEARCHING")),
            )
        )
    return rows


def extract_clean_note_events(
    telemetry: Sequence[FrameTelemetry],
    *,
    clip_start_s: float,
    clip_dur_s: float,
    merge_gap_s: float = 0.14,
    min_dur_s: float = 0.07,
) -> List[NoteEvent]:
    """Convert raw frame active_midis into clean musical NoteEvent intervals in clip time."""
    if not telemetry:
        return []

    raw_intervals: Dict[int, List[Tuple[float, float]]] = {}
    open_notes: Dict[int, float] = {}
    prev_t = telemetry[0].t

    for row in telemetry:
        cur_set = set(row.active_midis)
        for m in list(open_notes.keys()):
            if m not in cur_set:
                raw_intervals.setdefault(m, []).append((open_notes.pop(m), max(row.t, prev_t + 0.04)))
        for m in cur_set:
            if m not in open_notes:
                open_notes[m] = row.t
        prev_t = row.t

    end_t = telemetry[-1].t + 0.05
    for m, t0 in open_notes.items():
        raw_intervals.setdefault(m, []).append((t0, end_t))

    events: List[NoteEvent] = []
    for m, segs in raw_intervals.items():
        segs.sort()
        merged: List[List[float]] = []
        for a, b in segs:
            if merged and (a - merged[-1][1]) <= merge_gap_s:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])

        kdef = KEYS_BY_MIDI.get(m)
        if kdef is None:
            continue
        for a, b in merged:
            if (b - a) < min_dur_s:
                continue
            ca = a - clip_start_s
            cb = b - clip_start_s
            # Keep notes whose falling tail/body intersects the clip (+ lookahead window)
            if cb < -0.1 or ca > clip_dur_s + 3.2:
                continue
            events.append(
                NoteEvent(
                    midi=m,
                    start_s=ca,
                    end_s=max(ca + 0.12, cb),
                    note_name=kdef.note_name,
                    is_black=kdef.is_black,
                    color_rgb=kdef.color_rgb,
                    glow_rgb=kdef.glow_rgb,
                )
            )

    events.sort(key=lambda e: (e.start_s, e.midi))
    return events


def lookup_telemetry_at(telemetry: Sequence[FrameTelemetry], abs_t: float) -> FrameTelemetry:
    if not telemetry:
        return FrameTelemetry(t=abs_t, active_midis=[], keys_locked=25, is_bent=False, bend_max_px=0.0, page_status="LOCKED")
    # Binary search
    lo, hi = 0, len(telemetry) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if telemetry[mid].t <= abs_t:
            lo = mid
        else:
            hi = mid - 1
    return telemetry[lo]


# ---------------------------------------------------------------------------
# Stereo Piano Synthesizer (Pure NumPy -> WAV)
# ---------------------------------------------------------------------------
def synthesize_piano_wav(
    notes: Sequence[NoteEvent],
    duration_s: float,
    wav_path: Path,
    *,
    sample_rate: int = 44100,
) -> None:
    n_samples = max(1, int(math.ceil(duration_s * sample_rate)))
    mix_l = np.zeros(n_samples, dtype=np.float64)
    mix_r = np.zeros(n_samples, dtype=np.float64)

    for ev in notes:
        if ev.end_s <= 0.0 or ev.start_s >= duration_s:
            continue
        t_on = max(0.0, ev.start_s)
        dur = max(0.18, min(ev.end_s - t_on, 2.4))
        tail = 0.65
        total_len_s = dur + tail
        i0 = int(round(t_on * sample_rate))
        n_ev = min(n_samples - i0, int(round(total_len_s * sample_rate)))
        if n_ev <= 64:
            continue

        t_arr = np.arange(n_ev, dtype=np.float64) / float(sample_rate)
        freq = 440.0 * (2.0 ** ((ev.midi - 69) / 12.0))

        # Warm acoustic-style harmonic blend + hammer transient
        wave_sig = (
            1.00 * np.sin(2.0 * math.pi * freq * t_arr) * np.exp(-2.1 * t_arr)
            + 0.42 * np.sin(2.0 * math.pi * 2.0 * freq * t_arr) * np.exp(-3.4 * t_arr)
            + 0.18 * np.sin(2.0 * math.pi * 3.0 * freq * t_arr) * np.exp(-5.0 * t_arr)
            + 0.08 * np.sin(2.0 * math.pi * 4.0 * freq * t_arr) * np.exp(-7.2 * t_arr)
            + 0.05 * np.sin(2.0 * math.pi * 5.0 * freq * t_arr) * np.exp(-9.0 * t_arr)
        )
        # Soft hammer attack + release envelope after note off
        atk = np.minimum(1.0, t_arr / 0.008)
        rel = np.where(t_arr > dur, np.exp(-8.5 * (t_arr - dur)), 1.0)
        env = atk * rel * 0.34
        note_audio = wave_sig * env

        # Stereo pan subtly mapped across F3..F5
        pan = (ev.midi - MIDI_MIN) / float(MIDI_MAX - MIDI_MIN)  # 0..1
        gain_l = math.cos(pan * math.pi * 0.35 + 0.12)
        gain_r = math.sin(pan * math.pi * 0.35 + 0.12)
        mix_l[i0 : i0 + n_ev] += note_audio * gain_l
        mix_r[i0 : i0 + n_ev] += note_audio * gain_r

    # Gentle stereo room delay for studio warmth
    d1 = int(0.029 * sample_rate)
    d2 = int(0.047 * sample_rate)
    rev_l = mix_l.copy()
    rev_r = mix_r.copy()
    if n_samples > d2:
        rev_l[d1:] += 0.16 * mix_r[:-d1]
        rev_r[d2:] += 0.16 * mix_l[:-d2]

    stereo = np.stack([rev_l, rev_r], axis=1)
    peak = float(np.max(np.abs(stereo)))
    if peak > 1e-6:
        stereo = stereo / max(peak, 0.85) * 0.82
    pcm = np.clip(stereo * 32767.0, -32768.0, 32767.0).astype(np.int16)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


# ---------------------------------------------------------------------------
# Pre-rendered PIL UI Assets & Fast Compositing Helpers
# ---------------------------------------------------------------------------
def _blend_rgba_patch(canvas_rgb: np.ndarray, overlay_rgba: np.ndarray, x: int, y: int) -> None:
    """Alpha-blend an RGBA patch in-place onto RGB canvas."""
    oh, ow = overlay_rgba.shape[:2]
    ch, cw = canvas_rgb.shape[:2]
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(cw, x + ow)
    y1 = min(ch, y + oh)
    if x1 <= x0 or y1 <= y0:
        return
    px0, py0 = x0 - x, y0 - y
    px1, py1 = px0 + (x1 - x0), py0 + (y1 - y0)
    patch = overlay_rgba[py0:py1, px0:px1]
    alpha = patch[:, :, 3:4].astype(np.float32) / 255.0
    dst = canvas_rgb[y0:y1, x0:x1].astype(np.float32)
    src = patch[:, :, :3].astype(np.float32)
    canvas_rgb[y0:y1, x0:x1] = np.clip(src * alpha + dst * (1.0 - alpha), 0, 255).astype(np.uint8)


def _add_glow_rect(
    canvas_rgb: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color_rgb: Tuple[int, int, int],
    strength: float = 0.45,
) -> None:
    ch, cw = canvas_rgb.shape[:2]
    ax0, ay0 = max(0, x0), max(0, y0)
    ax1, ay1 = min(cw, x1), min(ch, y1)
    if ax1 <= ax0 or ay1 <= ay0:
        return
    roi = canvas_rgb[ay0:ay1, ax0:ax1].astype(np.float32)
    col = np.array(color_rgb, dtype=np.float32)
    canvas_rgb[ay0:ay1, ax0:ax1] = np.clip(roi + col * strength, 0, 255).astype(np.uint8)


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_w: int) -> List[str]:
    words = text.split()
    lines: List[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        bbox = draw.textbbox((0, 0), cand, font=font)
        if (bbox[2] - bbox[0]) <= max_w or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _render_top_left_hook_card(
    width: int,
    height: int,
    hook: str,
    subhook: str,
    step_text: str,
    *,
    vertical: bool,
) -> np.ndarray:
    """Render crisp top-left viral headline + subhook + active kinetic step as RGBA."""
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    if vertical:
        # Tall left column beside 9:16 top-right PiP
        # Subtle frosted glass panel behind hook for instant readability
        draw.rounded_rectangle(
            (0, 0, width - 1, height - 1),
            radius=24,
            fill=(10, 17, 34, 195),
            outline=(56, 189, 248, 70),
            width=2,
        )
        pad_x = 22
        y = 18

        # Subhook glowing pill
        f_pill = _load_font(20, bold=True)
        pill_box = draw.textbbox((0, 0), subhook, font=f_pill)
        pw = (pill_box[2] - pill_box[0]) + 28
        ph = 36
        draw.rounded_rectangle(
            (pad_x, y, min(width - pad_x, pad_x + pw), y + ph),
            radius=18,
            fill=(16, 185, 129, 46),
            outline=(52, 211, 153, 190),
            width=2,
        )
        draw.text((pad_x + 14, y + 6), subhook, font=f_pill, fill=(110, 231, 183, 255))
        y += ph + 16

        # Viral headline wrapped cleanly inside left panel
        f_hook = _load_font(42, bold=True)
        lines = _wrap_text(draw, hook, f_hook, width - 2 * pad_x)
        for ln in lines[:3]:
            draw.text((pad_x + 1, y + 2), ln, font=f_hook, fill=(0, 0, 0, 180))
            draw.text((pad_x, y), ln, font=f_hook, fill=(248, 250, 252, 255))
            y += 50

        # Active kinetic step bar near bottom of panel
        f_step = _load_font(22, bold=True)
        step_lines = _wrap_text(draw, step_text, f_step, width - 2 * pad_x - 24)
        sy = max(y + 12, height - 24 - len(step_lines) * 28 - 18)
        draw.rounded_rectangle(
            (pad_x, sy, width - pad_x, height - 18),
            radius=14,
            fill=(30, 41, 59, 215),
            outline=(56, 189, 248, 125),
            width=2,
        )
        ty = sy + 10
        for sln in step_lines[:2]:
            draw.text((pad_x + 14, ty), sln, font=f_step, fill=(186, 230, 253, 255))
            ty += 28
    else:
        # 16:9 compact floating top-left banner (never obstructs wide waterfall)
        draw.rounded_rectangle(
            (0, 0, width - 1, height - 1),
            radius=22,
            fill=(9, 15, 30, 210),
            outline=(56, 189, 248, 85),
            width=2,
        )
        pad_x = 24
        f_pill = _load_font(18, bold=True)
        pb = draw.textbbox((0, 0), subhook, font=f_pill)
        pw = (pb[2] - pb[0]) + 26
        draw.rounded_rectangle(
            (pad_x, 16, pad_x + pw, 48),
            radius=16,
            fill=(16, 185, 129, 48),
            outline=(52, 211, 153, 195),
            width=2,
        )
        draw.text((pad_x + 13, 21), subhook, font=f_pill, fill=(110, 231, 183, 255))

        f_step = _load_font(20, bold=True)
        draw.text((pad_x + pw + 18, 20), step_text, font=f_step, fill=(186, 230, 253, 255))

        f_hook = _load_font(40, bold=True)
        draw.text((pad_x + 1, 61), hook, font=f_hook, fill=(0, 0, 0, 175))
        draw.text((pad_x, 60), hook, font=f_hook, fill=(248, 250, 252, 255))

    return np.array(img, dtype=np.uint8)


def _render_cta_pill(text: str, *, width: int, height: int) -> np.ndarray:
    img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    f = _load_font(26, bold=True)
    tb = draw.textbbox((0, 0), text, font=f)
    tw = tb[2] - tb[0]
    th = tb[3] - tb[1]
    bx0 = max(4, (width - tw - 56) // 2)
    bx1 = min(width - 4, width - bx0)
    draw.rounded_rectangle(
        (bx0, 4, bx1, height - 4),
        radius=(height - 8) // 2,
        fill=(12, 22, 42, 232),
        outline=(52, 211, 153, 230),
        width=3,
    )
    draw.text(((width - tw) // 2, (height - th) // 2 - 3), text, font=f, fill=(236, 253, 245, 255))
    return np.array(img, dtype=np.uint8)


def _render_pip_frame_card(
    video_frame_bgr: np.ndarray,
    card_w: int,
    header_h: int,
    video_h: int,
    *,
    profile_handle: str,
    tel: FrameTelemetry,
    any_note_active: bool,
    t_clip: float,
    pip_mask_rgba_cache: Dict[str, Any],
) -> np.ndarray:
    """Build crisp rounded-corner top-right recorded profile PiP card as RGBA."""
    total_h = header_h + video_h

    # Trim any top duplicate HUD bar cleanly and center-crop without distortion
    if video_frame_bgr.shape[0] >= 480:
        video_frame_bgr = video_frame_bgr[38:, :, :]
    sh, sw = video_frame_bgr.shape[:2]
    target_ar = card_w / float(video_h)
    src_ar = sw / float(sh)
    if src_ar > target_ar:
        new_w = int(round(sh * target_ar))
        cx0 = max(0, (sw - new_w) // 2)
        crop = video_frame_bgr[:, cx0 : cx0 + new_w]
    else:
        new_h = int(round(sw / target_ar))
        # Slightly bias toward lower portion where hands + A4 paper piano sit
        cy0 = min(max(0, sh - new_h), max(0, int((sh - new_h) * 0.65)))
        crop = video_frame_bgr[cy0 : cy0 + new_h, :]
    resized_rgb = cv2.cvtColor(cv2.resize(crop, (card_w, video_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

    # Assemble full card RGB buffer (header + video)
    card = Image.new("RGBA", (card_w, total_h), (10, 16, 30, 255))
    card.paste(Image.fromarray(resized_rgb, mode="RGB"), (0, header_h))
    draw = ImageDraw.Draw(card)

    # Profile Header Bar
    draw.rectangle((0, 0, card_w, header_h), fill=(11, 18, 34, 245))
    draw.line((0, header_h - 1, card_w, header_h - 1), fill=(148, 163, 184, 55), width=1)

    # Avatar badge on left of header
    av_r = max(12, (header_h - 16) // 2)
    av_cx, av_cy = 14 + av_r, header_h // 2
    draw.ellipse(
        (av_cx - av_r, av_cy - av_r, av_cx + av_r, av_cy + av_r),
        fill=(16, 185, 129, 255),
        outline=(110, 231, 183, 255),
        width=2,
    )
    f_av = _load_font(max(13, int(av_r * 1.1)), bold=True)
    av_ch = profile_handle.lstrip("@")[:1].upper() or "P"
    ab = draw.textbbox((0, 0), av_ch, font=f_av)
    draw.text((av_cx - (ab[2] - ab[0]) // 2, av_cy - (ab[3] - ab[1]) // 2 - 2), av_ch, font=f_av, fill=(6, 12, 22, 255))

    f_handle = _load_font(19 if header_h >= 46 else 17, bold=True)
    hb = draw.textbbox((0, 0), profile_handle, font=f_handle)
    draw.text((av_cx + av_r + 10, (header_h - (hb[3] - hb[1])) // 2 - 2), profile_handle, font=f_handle, fill=(241, 245, 249, 255))

    # Pulsing REC / LIVE pill on right of header
    pulse = 0.55 + 0.45 * math.sin(t_clip * 5.2)
    f_rec = _load_font(14, bold=True)
    rec_label = "REC · A4 LIVE"
    rb = draw.textbbox((0, 0), rec_label, font=f_rec)
    rw = (rb[2] - rb[0]) + 32
    rx0 = card_w - rw - 12
    ry0 = (header_h - 26) // 2
    draw.rounded_rectangle(
        (rx0, ry0, card_w - 12, ry0 + 26),
        radius=13,
        fill=(225, 29, 72, int(170 + 60 * pulse)),
        outline=(253, 164, 175, 210),
        width=1,
    )
    draw.ellipse((rx0 + 9, ry0 + 9, rx0 + 17, ry0 + 17), fill=(255, 255, 255, int(180 + 75 * pulse)))
    draw.text((rx0 + 22, ry0 + 5), rec_label, font=f_rec, fill=(255, 255, 255, 255))

    # Bottom translucent telemetry footer inside video window
    foot_h = 34
    fy0 = total_h - foot_h
    draw.rectangle((0, fy0, card_w, total_h), fill=(7, 11, 22, 185))
    f_tel = _load_font(14, bold=True)
    lock_txt = f"{max(tel.keys_locked, 25 if tel.page_status == 'LOCKED' else tel.keys_locked)}/25 CLAPE · ShadowNet v2.2"
    draw.text((12, fy0 + 9), lock_txt, font=f_tel, fill=(167, 243, 208, 255))

    if tel.is_bent or tel.bend_max_px >= 4.0:
        b_txt = f"BENT {tel.bend_max_px:.1f}px"
        bb = draw.textbbox((0, 0), b_txt, font=f_tel)
        bw = (bb[2] - bb[0]) + 18
        draw.rounded_rectangle(
            (card_w - bw - 10, fy0 + 5, card_w - 10, total_h - 5),
            radius=11,
            fill=(245, 158, 11, 210),
        )
        draw.text((card_w - bw - 1, fy0 + 8), b_txt, font=f_tel, fill=(15, 23, 42, 255))

    # Apply precomputed rounded-alpha mask once
    if "mask" not in pip_mask_rgba_cache:
        m = Image.new("L", (card_w, total_h), 0)
        md = ImageDraw.Draw(m)
        md.rounded_rectangle((0, 0, card_w - 1, total_h - 1), radius=24, fill=255)
        pip_mask_rgba_cache["mask"] = m
    card.putalpha(pip_mask_rgba_cache["mask"])

    # Draw crisp rounded neon ring inside the masked boundary
    border_col = (52, 211, 153, 240) if any_note_active else (56, 189, 248, 210)
    ring_img = Image.new("RGBA", (card_w, total_h), (0, 0, 0, 0))
    rdraw = ImageDraw.Draw(ring_img)
    rdraw.rounded_rectangle((1, 1, card_w - 2, total_h - 2), radius=23, outline=border_col, width=3)
    card = Image.alpha_composite(card, ring_img)
    return np.array(card, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Base Canvas & Piano Keyboard Renderer
# ---------------------------------------------------------------------------
def build_static_studio_base(
    width: int,
    height: int,
    kbd_x0: int,
    kbd_x1: int,
    hit_y: int,
    kbd_h: int,
) -> np.ndarray:
    """Precompute deep gradient studio backdrop + lane dividers + subtle radial glow."""
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    top_col = np.array([6.0, 10.0, 22.0], dtype=np.float32)
    bot_col = np.array([13.0, 22.0, 44.0], dtype=np.float32)
    grad = top_col * (1.0 - ys) + bot_col * ys
    base = np.broadcast_to(grad, (height, width, 3)).copy().astype(np.float32)

    # Ambient cyan/emerald glow near hit-line
    yy, xx = np.ogrid[:height, :width]
    cx = 0.5 * (kbd_x0 + kbd_x1)
    dx = (xx - cx) / max(width * 0.45, 1.0)
    dy = (yy - hit_y) / max(height * 0.25, 1.0)
    radial = np.exp(-(dx * dx + dy * dy) * 1.4).astype(np.float32)[:, :, None]
    base += radial * np.array([10.0, 34.0, 48.0], dtype=np.float32)
    img_rgb = np.clip(base, 0, 255).astype(np.uint8)

    # Vertical Synthesia key lanes above hit-line
    kbd_w = kbd_x1 - kbd_x0
    for k in WHITE_KEYS:
        lx0 = int(round(kbd_x0 + k.x_norm * kbd_w))
        lx1 = int(round(kbd_x0 + (k.x_norm + k.w_norm) * kbd_w))
        if k.midi in (60, 72):  # Subtle Middle-C / C5 column tint
            _add_glow_rect(img_rgb, lx0, 0, lx1, hit_y, (12, 26, 36), strength=0.35)
        cv2.line(img_rgb, (lx0, 0), (lx0, hit_y), (30, 45, 72), 1, cv2.LINE_AA)
    cv2.line(img_rgb, (kbd_x1, 0), (kbd_x1, hit_y), (30, 45, 72), 1, cv2.LINE_AA)

    # Dark keyboard tray backdrop
    cv2.rectangle(img_rgb, (0, hit_y), (width, height), (7, 10, 18), -1)
    return img_rgb


def draw_piano_keyboard(
    canvas: np.ndarray,
    kbd_x0: int,
    kbd_x1: int,
    hit_y: int,
    kbd_h: int,
    active_midis: Dict[int, NoteEvent],
    note_labels_pil_cache: Dict[str, Any],
) -> None:
    """Draw 25-key F3-F5 piano keyboard with active illumination & glow."""
    kbd_w = kbd_x1 - kbd_x0

    # 1. White keys
    for k in WHITE_KEYS:
        x0 = int(round(kbd_x0 + k.x_norm * kbd_w)) + 1
        x1 = int(round(kbd_x0 + (k.x_norm + k.w_norm) * kbd_w)) - 1
        y0 = hit_y + 4
        y1 = hit_y + kbd_h - 4
        act = active_midis.get(k.midi)
        if act is not None:
            col = k.color_rgb
            glow = k.glow_rgb
            cv2.rectangle(canvas, (x0, y0), (x1, y1), col, -1)
            cv2.rectangle(canvas, (x0 + 3, y0 + 2), (x1 - 3, int(y0 + 0.65 * (y1 - y0))), glow, -1)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), (236, 253, 245), 2)
            # Hit-line upward halo
            _add_glow_rect(canvas, x0 - 4, hit_y - 38, x1 + 4, hit_y + 6, glow, strength=0.32)
        else:
            cv2.rectangle(canvas, (x0, y0), (x1, y1), (238, 242, 249), -1)
            cv2.rectangle(canvas, (x0, y1 - 14), (x1, y1), (194, 204, 222), -1)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), (140, 154, 178), 1)

        # Crisp key label near bottom of white key
        lbl = k.note_name
        tw = x1 - x0
        f_scale = 0.56 if tw >= 95 else 0.43
        txt_col = (8, 16, 28) if act is not None else ((14, 116, 144) if lbl.startswith("C") else (82, 96, 120))
        (tsz, _) = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, f_scale, 2 if act else 1)
        tx = x0 + (tw - tsz[0]) // 2
        ty = y1 - 22
        cv2.putText(canvas, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, f_scale, txt_col, 2 if act else 1, cv2.LINE_AA)

    # 2. Black keys
    for k in BLACK_KEYS:
        x0 = int(round(kbd_x0 + k.x_norm * kbd_w)) + 1
        x1 = int(round(kbd_x0 + (k.x_norm + k.w_norm) * kbd_w)) - 1
        y0 = hit_y + 4
        y1 = hit_y + int(round(kbd_h * k.h_norm))
        act = active_midis.get(k.midi)
        if act is not None:
            col = k.color_rgb
            glow = k.glow_rgb
            cv2.rectangle(canvas, (x0, y0), (x1, y1), col, -1)
            cv2.rectangle(canvas, (x0 + 3, y0 + 2), (x1 - 3, y1 - 14), glow, -1)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), (245, 243, 255), 2)
            _add_glow_rect(canvas, x0 - 4, hit_y - 34, x1 + 4, hit_y + 6, glow, strength=0.35)
        else:
            cv2.rectangle(canvas, (x0, y0), (x1, y1), (16, 22, 36), -1)
            cv2.rectangle(canvas, (x0 + 3, y0 + 2), (x1 - 3, y1 - 12), (28, 37, 58), -1)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), (55, 70, 102), 1)


def draw_falling_notes_and_hitline(
    canvas: np.ndarray,
    notes: Sequence[NoteEvent],
    t_clip: float,
    lookahead_s: float,
    kbd_x0: int,
    kbd_x1: int,
    stage_top_y: int,
    hit_y: int,
) -> Dict[int, NoteEvent]:
    """Draw Synthesia falling bars & return dict of currently hitting notes."""
    kbd_w = kbd_x1 - kbd_x0
    px_per_sec = float(hit_y - stage_top_y) / lookahead_s
    active_midis: Dict[int, NoteEvent] = {}

    for ev in notes:
        if ev.end_s < t_clip - 0.04 or ev.start_s > t_clip + lookahead_s:
            continue
        kdef = KEYS_BY_MIDI.get(ev.midi)
        if kdef is None:
            continue

        is_hitting = ev.start_s <= t_clip <= ev.end_s
        if is_hitting:
            active_midis[ev.midi] = ev

        y_bot = hit_y - (ev.start_s - t_clip) * px_per_sec
        y_top = hit_y - (ev.end_s - t_clip) * px_per_sec
        cy0 = max(stage_top_y, int(round(y_top)))
        cy1 = min(hit_y, int(round(y_bot)))
        if cy1 <= cy0 + 2:
            continue

        pad = 3 if not kdef.is_black else 2
        x0 = int(round(kbd_x0 + kdef.x_norm * kbd_w)) + pad
        x1 = int(round(kbd_x0 + (kdef.x_norm + kdef.w_norm) * kbd_w)) - pad
        if x1 <= x0 + 4:
            continue

        bar_col = ev.glow_rgb if is_hitting else ev.color_rgb
        # Soft outer bloom behind note
        _add_glow_rect(canvas, x0 - 4, cy0 - 2, x1 + 4, cy1 + 2, ev.color_rgb, strength=0.30 if is_hitting else 0.14)

        # Rounded visual note body (cv2 rounded capsule look)
        r = min(10, (x1 - x0) // 3, (cy1 - cy0) // 2)
        cv2.rectangle(canvas, (x0 + r, cy0), (x1 - r, cy1), bar_col, -1)
        cv2.rectangle(canvas, (x0, cy0 + r), (x1, cy1 - r), bar_col, -1)
        for cx, cy in ((x0 + r, cy0 + r), (x1 - r, cy0 + r), (x0 + r, cy1 - r), (x1 - r, cy1 - r)):
            cv2.circle(canvas, (cx, cy), r, bar_col, -1, cv2.LINE_AA)

        # Inner highlight specular strip
        hi_w = max(3, (x1 - x0) // 5)
        hi_col = tuple(min(255, int(c * 1.28 + 30)) for c in bar_col)
        cv2.rectangle(canvas, (x0 + 3, cy0 + 4), (x0 + 3 + hi_w, max(cy0 + 5, cy1 - 4)), hi_col, -1)

        # Note label when bar is tall enough
        if (cy1 - cy0) >= 34:
            lbl = ev.note_name
            f_sc = 0.50 if (x1 - x0) >= 48 else 0.36
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, f_sc, 2)
            if tw <= (x1 - x0) - 6:
                tx = x0 + ((x1 - x0) - tw) // 2
                ty = cy1 - 12 if (cy1 - cy0) > 64 else cy0 + ((cy1 - cy0) + th) // 2
                cv2.putText(canvas, lbl, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, f_sc, (8, 14, 28), 2, cv2.LINE_AA)

    # Crisp glowing hit-line
    _add_glow_rect(canvas, kbd_x0, hit_y - 6, kbd_x1, hit_y + 2, (34, 211, 238), strength=0.25)
    line_col = (110, 231, 183) if active_midis else (56, 189, 248)
    cv2.line(canvas, (kbd_x0, hit_y), (kbd_x1, hit_y), line_col, 3, cv2.LINE_AA)
    return active_midis


# ---------------------------------------------------------------------------
# Main Video Render Driver
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render viral Synthesia + top-right PiP MP4 video")
    p.add_argument(
        "--session",
        type=Path,
        default=Path("recordings/session_20261212_163636"),
        help="Recording session folder with overlay_cam.mp4 / raw_cam.mp4 + events.jsonl",
    )
    p.add_argument("--pip-video", type=Path, default=None, help="Optional override video for top-right PiP")
    p.add_argument("--pip-source", choices=("overlay", "raw"), default="overlay")
    p.add_argument("--aspect", choices=("9:16", "16:9"), default="9:16")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--start", type=float, default=11.0, help="Clip start time in seconds")
    p.add_argument("--duration", type=float, default=14.0, help="Clip duration in seconds")
    p.add_argument("--hook", type=str, default="Pian real pe o foaie A4")
    p.add_argument("--subhook", type=str, default="0 LEI · DOAR CAMERA + AI")
    p.add_argument("--profile", type=str, default="@PaperSynthesia")
    p.add_argument("--cta", type=str, default="Printează A4 · Cântă în 30s")
    p.add_argument("--output", type=Path, required=True, help="Output MP4 file path")
    return p.parse_args(argv)


def render_viral_video(args: argparse.Namespace) -> Path:
    session_dir: Path = args.session.resolve()
    events_path = session_dir / "events.jsonl"
    default_pip = session_dir / ("overlay_cam.mp4" if args.pip_source == "overlay" else "raw_cam.mp4")
    pip_video_path = args.pip_video.resolve() if args.pip_video is not None else default_pip
    if not pip_video_path.is_file():
        pip_video_path = session_dir / "raw_cam.mp4"
    if not pip_video_path.is_file():
        raise FileNotFoundError(f"PiP video not found: {pip_video_path}")

    cap = cv2.VideoCapture(str(pip_video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open PiP video: {pip_video_path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 22.0)
    src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    src_dur = src_frames / max(src_fps, 1.0)

    clip_start = max(0.0, min(float(args.start), max(0.0, src_dur - 1.0)))
    clip_dur = max(1.0, min(float(args.duration), src_dur - clip_start))
    out_fps = max(24, min(60, int(args.fps)))
    total_out_frames = int(round(clip_dur * out_fps))

    telemetry = load_session_telemetry(events_path, src_fps)
    notes = extract_clean_note_events(telemetry, clip_start_s=clip_start, clip_dur_s=clip_dur)

    vertical = args.aspect == "9:16"
    if vertical:
        width, height = 1080, 1920
        kbd_x0, kbd_x1 = 24, 1056
        hit_y, kbd_h = 1528, 344
        lookahead_s = 2.6
        # Top-right PiP card (strictly separated from top-left hook)
        pip_w, pip_hdr_h, pip_vid_h = 468, 48, 324
        pip_x, pip_y = width - 28 - pip_w, 72
        hook_x, hook_y = 28, 72
        hook_w, hook_h = pip_x - 24 - hook_x, 268
        cta_y = hit_y - 96
    else:
        width, height = 1920, 1080
        kbd_x0, kbd_x1 = 40, 1880
        hit_y, kbd_h = 812, 246
        lookahead_s = 2.4
        pip_w, pip_hdr_h, pip_vid_h = 540, 46, 304
        pip_x, pip_y = width - 32 - pip_w, 28
        hook_x, hook_y = 32, 28
        hook_w, hook_h = 820, 120
        cta_y = hit_y - 84

    base_canvas = build_static_studio_base(width, height, kbd_x0, kbd_x1, hit_y, kbd_h)

    # Pre-render timed kinetic hook overlays (3 clean storytelling beats across clip)
    steps_text = (
        "1. Printezi foaia A4 (0 lei)",
        "2. AI-ul vede umbra pe hârtie",
        "3. Cânți live — chiar și îndoită!",
    )
    hook_overlays = [
        _render_top_left_hook_card(hook_w, hook_h, args.hook, args.subhook, s, vertical=vertical)
        for s in steps_text
    ]
    cta_overlay = _render_cta_pill(args.cta, width=min(660, width - 80), height=64)

    # Preload only the clip slice frames needed from PiP video
    first_src_idx = max(0, int(math.floor(clip_start * src_fps)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first_src_idx)
    pip_frames: List[np.ndarray] = []
    max_src_needed = int(math.ceil((clip_dur + 0.5) * src_fps)) + 2
    for _ in range(max_src_needed):
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        pip_frames.append(fr)
    cap.release()
    if not pip_frames:
        raise RuntimeError(f"No frames decoded from {pip_video_path}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    pip_mask_cache: Dict[str, Any] = {}
    note_label_cache: Dict[str, Any] = {}
    particles: List[Particle] = []
    prev_active: set[int] = set()
    rng = random.Random(2026)
    kbd_w = kbd_x1 - kbd_x0

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = Path(tmpdir) / "piano_audio.wav"
        synthesize_piano_wav(notes, clip_dur, wav_path, sample_rate=44100)

        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(out_fps),
            "-i",
            "-",
            "-i",
            str(wav_path),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(args.output),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None

        dt = 1.0 / float(out_fps)
        try:
            for f_idx in range(total_out_frames):
                t_clip = f_idx * dt
                abs_t = clip_start + t_clip

                canvas = base_canvas.copy()

                # 1. Falling notes + hit-line
                active_midis = draw_falling_notes_and_hitline(
                    canvas,
                    notes,
                    t_clip,
                    lookahead_s,
                    kbd_x0,
                    kbd_x1,
                    stage_top_y=0,
                    hit_y=hit_y,
                )

                # Spawn upward sparks on new note-on impacts
                cur_set = set(active_midis.keys())
                for m in cur_set - prev_active:
                    kdef = KEYS_BY_MIDI[m]
                    cx = kbd_x0 + (kdef.x_norm + 0.5 * kdef.w_norm) * kbd_w
                    for _ in range(14):
                        particles.append(
                            Particle(
                                x=cx + rng.uniform(-16.0, 16.0),
                                y=float(hit_y - 2),
                                vx=rng.uniform(-95.0, 95.0),
                                vy=rng.uniform(-240.0, -70.0),
                                radius=rng.uniform(2.5, 5.5),
                                life=0.0,
                                max_life=rng.uniform(0.32, 0.58),
                                color_rgb=kdef.glow_rgb,
                            )
                        )
                prev_active = cur_set

                # Update & render particles
                next_particles: List[Particle] = []
                for pt in particles:
                    pt.life += dt
                    if pt.life >= pt.max_life:
                        continue
                    pt.x += pt.vx * dt
                    pt.y += pt.vy * dt
                    pt.vy += 320.0 * dt
                    fade = max(0.0, 1.0 - pt.life / pt.max_life)
                    col = tuple(int(c * fade) for c in pt.color_rgb)
                    rad = max(1, int(round(pt.radius * fade)))
                    cv2.circle(canvas, (int(round(pt.x)), int(round(pt.y))), rad, col, -1, cv2.LINE_AA)
                    next_particles.append(pt)
                particles = next_particles

                # 2. 25-key piano keyboard
                draw_piano_keyboard(canvas, kbd_x0, kbd_x1, hit_y, kbd_h, active_midis, note_label_cache)

                # 3. Top-left viral hook + rotating kinetic step
                beat_idx = min(2, int((t_clip / max(clip_dur, 0.1)) * 3.0))
                _blend_rgba_patch(canvas, hook_overlays[beat_idx], hook_x, hook_y)

                # 4. Top-right recorded profile PiP card
                rel_src_idx = min(len(pip_frames) - 1, max(0, int(round(t_clip * src_fps))))
                tel = lookup_telemetry_at(telemetry, abs_t)
                pip_card_rgba = _render_pip_frame_card(
                    pip_frames[rel_src_idx],
                    pip_w,
                    pip_hdr_h,
                    pip_vid_h,
                    profile_handle=args.profile,
                    tel=tel,
                    any_note_active=bool(active_midis),
                    t_clip=t_clip,
                    pip_mask_rgba_cache=pip_mask_cache,
                )
                # Subtle dark drop shadow behind top-right PiP
                _add_glow_rect(
                    canvas,
                    pip_x + 8,
                    pip_y + 10,
                    pip_x + pip_w + 10,
                    pip_y + pip_hdr_h + pip_vid_h + 12,
                    (-20, -20, -20),
                    strength=1.0,
                )
                _blend_rgba_patch(canvas, pip_card_rgba, pip_x, pip_y)

                # 5. End-of-clip CTA pill cleanly above hit-line
                if t_clip >= max(0.0, clip_dur - 4.2):
                    cta_x = (width - cta_overlay.shape[1]) // 2
                    _blend_rgba_patch(canvas, cta_overlay, cta_x, cta_y)

                proc.stdin.write(canvas.tobytes())
        finally:
            if proc.stdin:
                proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg exited with code {ret}")

    return args.output


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    out = render_viral_video(args)
    print(f"[viral_video_template] Rendered {out} ({out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

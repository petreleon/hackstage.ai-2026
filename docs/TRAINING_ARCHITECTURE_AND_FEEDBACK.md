# PaperSynthesia Architecture & Future ML Training Action Plan

This document captures the full end-to-end architecture of **PaperSynthesia (Compact A4 `F3–F5`)** together with the complete, evidence-backed **Future ML Training & Fine-Tuning Action Plan** synthesized from our 6-auditor forensic review of [`recordings/session_20261212_145311/`](../recordings/session_20261212_145311/) (see [`AUDIT_SESSION_20261212_145311.md`](AUDIT_SESSION_20261212_145311.md)).

> **Note**: Per project milestone scope, existing Apple M4 Metal GPU models (`backend/models/bent_contact_shadow*.tflite`) are preserved untouched in this release so training/re-calibration can be executed cleanly later using the archived recordings and structured feedback below.

---

## 1. End-to-End System Architecture

```text
+------------------------------------------------------------------------------+
|  A4 Printed Piano Sheet (pian_a4_compact.pdf · F3–F5 · 25 keys · 4 corner   |
|  fiducial dots · 265x178 mm 4-dot canvas · 16.8x118 white / 12.0x73 black)  |
+--------------------------------------+---------------------------------------+
                                       | Live Webcam / MP4 Replay (BGR)
                                       v
+------------------------------------------------------------------------------+
|  Python Vision & ML Backend (`backend/`)                                     |
|                                                                              |
|  1. `HACKA_2` Hybrid Engine (`PageTracker` + `SheetFingerNet v72e`           |
|     + `SheetContactV8Detector v812` + `LiteRTContactDetector v72e`)          |
|     - Solves 4-dot/3-dot/2-dot + black-key homography (`H_norm_to_px`,       |
|       180°-flip aware) and detects fingertip `(tip_px, dip_px)` + contact.   |
|                                                                              |
|  2. `IndividualKeyTracker` (`backend/individual_key_tracker.py`)             |
|     - Paper-relative white-balanced skin masking + 10-black-key 4-edge       |
|       subpixel quad fit + piecewise outlier-clamped rails + 16 independent   |
|       tilted white-key dividers + 3-2-3-2 contour fallback + IDW occlusion   |
|       hold. Outputs 25 individual `TrackedKeyPolygon` quads + `map_point_px`.|
|                                                                              |
|  3. `BentContactShadowNet` (`backend/contact_shadow_features.py`             |
|     + `backend/contact_shadow_inference.py` + `backend/models/*.tflite`)     |
|     - Extracts rotation-/scale-normalized 64x64x8 crop with curved 2nd-order |
|       paper illumination model `I_quad(x, y)` + 6 physics scalars.           |
|     - Runs dual-head LiteRT model (`contact_logit` + 16x16 `shadow_mask`)    |
|       at ~0.46 ms/finger CPU and fuses with HACKA_2 in `--contact-mode`.     |
|                                                                              |
|  4. `ws_transport.py` + `piano_ws_server.py`                                 |
|     - Zero-dependency stdlib `asyncio` RFC 6455 WS (`:8765`: `status`,       |
|       `note_on`, `note_off`, live commands) + HTTP (`:8766`: `/video` MJPEG, |
|       `/frame.jpg`, `/health`, `POST /record/start|stop`).                   |
|     - Thread-safe `_SessionRecorder` writing `raw_cam.mp4`, `overlay_cam.mp4`|
|       and `events.jsonl` per recorded session.                               |
+---------------------------+---------------------------+----------------------+
                            | WS (`:8765`) JSON         | HTTP (`:8766/video`)
                            v                           v
+------------------------------------------------------------------------------+
|  Synthesia Web Studio (`web/` — React 19 + TS 5.8 + Vite 6 + Tailwind v4)   |
|                                                                              |
|  - `src/music/pianoLayout.ts`: Exact 1:1 `F3–F5` (MIDI 53..77) geometry      |
|  - `src/audio/pianoSynth.ts`: Polyphonic Web Audio synth (Grand/Warm/Bright) |
|  - `src/music/songs.ts`: Monophonic 8-step `HACKA_2` guided demo + 5 pieces  |
|  - `src/music/midiParser.ts`: Dependency-free SMF Format 0/1 `.mid` loader   |
|  - `src/engine/playbackEngine.ts`: Watch / Practice (Wait) / Rhythm / Free   |
|  - `src/components/FallingNotesCanvas.tsx` + `PianoKeyboard.tsx` (1:1 60fps) |
|  - `src/components/TopTransportBar.tsx` + `StageOverlay.tsx` + `SongLibrary` |
|  - `src/services/paperBridge.ts` + `PaperCamHud.tsx`: Auto-connecting live   |
|    camera HUD, 25-key bent-sheet SVG overlay, `ShadowNet` rings, Rec/Stop.   |
+------------------------------------------------------------------------------+
```

### Current `BentContactShadowNet-v1.0-metal` Baseline (`backend/models/`)

- **Architecture**: Dual-head CNN + physics-feature MLP (`195,202` params); inputs `crop (64, 64, 8)` + `phys (6,)`; outputs `contact_logit (1,)` + `shadow_mask (16, 16, 1)`.
- **8 Crop Channels**: `[r_norm, g_norm, b_norm, shadow_opacity, penumbra_sharpness, contact_core_zoom, contact_seam_grad, finger_geom_prior]`.
- **6 Physics Features**: `[core_opacity, penumbra_sharpness_mean, gap_luminance, ring_contrast, seam_gradient, is_dark_key_context]`.
- **Training Setup**: Trained on Apple M4 Metal GPU (`/GPU:0`, `tensorflow==2.18.0`, `tensorflow-metal==1.2.0`, 20 epochs, `best_epoch=15`, `266s` train wall time) on `HACKA_2` sessions `session_20261202_1504` + `session_20261202_2013` (`6,681` samples: `1,215` pos / `5,466` neg with `none`/`arch`/`crease` warps); validated strictly session-disjoint on `session_20261202_1815` (`1,512` flat + `1,512` `arch`).
- **Baseline Held-Out Metrics (`session_20261202_1815`, warm overhead camera)**:
  - FP32 Flat: `AUROC 0.9652 | Acc 94.51% | F1 0.8551 | HoverFPR 4.44%`
  - FP32 Bent-Arch: `AUROC 0.9624 | Acc 93.52% | F1 0.8310 | HoverFPR 5.33%`
  - INT8 Flat / Arch: `AUROC 0.9653 / 0.9628` (`full_int8_float_io`, `273 KB`)
  - Calibration in `bent_contact_shadow_meta.json`: `temperature = 0.65`, `logit_bias = -2.3`, `threshold = 0.38`.
- **Artifacts**:
  - [`backend/models/bent_contact_shadow.tflite`](../backend/models/bent_contact_shadow.tflite) (FP32, `755 KB`)
  - [`backend/models/bent_contact_shadow_int8.tflite`](../backend/models/bent_contact_shadow_int8.tflite) (INT8, `273 KB`)
  - [`backend/models/bent_contact_shadow_meta.json`](../backend/models/bent_contact_shadow_meta.json)

---

## 2. Future Training & Fine-Tuning Action Plan (All 6 Auditors' ML Feedback)

The 6-auditor forensic review of `recordings/session_20261212_145311/` exposed the exact domain gaps between controlled warm-lit overhead sessions (`1504`, `2013`, `1815`) and live hackathon stage conditions (cool-blue LED ambient lighting, diagonal spotlights, low front-facing camera across the table, clipped bottom corner dots). Below is the prioritized roadmap for the next training iteration (`BentContactShadowNet-v2.0-metal` & `SheetFingerNet` fine-tuning):

### Action 1 — Cool-Blue / Arbitrary Color-Temperature & Spotlight Glare Augmentation
- **Why (Auditors 1–6)**: Live stage paper measured `BGR = [216..250, 155..226, 98..123]` (`B > 2×R`) and hand skin measured `BGR ≈ [168, 157, 146]` (`R - B = -11..-22`). Both `BentContactShadowNet` (`r_norm, g_norm, b_norm`) and `SheetFingerNet` (raw `rect_rgb / 255.0`) suffered severe confidence drops under blue stage lighting and harsh diagonal spotlight glare (`SheetFingerNet` raw max prob `0.07–0.49` jumped to `0.70–0.91` once white-balanced).
- **Training Change**:
  1. Add aggressive per-channel RGB gain / Planckian + stage-LED chromaticity augmentation (`B/R` ratio from `0.55×` tungsten to `2.2×` blue/cyan/magenta stage LEDs) plus localized diagonal specular glare ramps (`+30..+80` luminance streaks) in `backend/train_contact_shadow_metal.py` (and `HACKA_2`'s `train_finger_net.py`).
  2. Always train on crops extracted through the updated paper-anchored white-balanced `extract_bent_contact_shadow_crop()` so training and inference feature distributions stay identically normalized.

### Action 2 — Front-Facing Low-Oblique Camera Angle, Dorsal Occlusion & Inverted-DIP Hard Negatives
- **Why (Auditors 1, 2, 4, 5, 6)**:
  - In a front-facing across-the-table camera, the player's finger shaft/dorsum partially occludes the under-pad contact seam, while front spotlights illuminate the distal seam (`gap_luminance = 0.71..0.87`) and push cast shadows proximally behind the finger (`ring_contrast = -0.07..-0.22`).
  - When fingers approach the bottom image edge (`f=624..688`), `SheetFingerNet` predicted inverted `DIP -> TIP` vectors (`y_dip > y_tip`) mistaking knuckles for tips, and dropped curled/open-palm front-facing hands (`f=154..185`).
- **Training Change**:
  1. Include front-facing across-the-table sessions (starting with `recordings/session_20261212_145311/`) in the training pool alongside overhead sessions.
  2. Add synthetic **back-lit / proximal-shadow contact augmentations** (bright distal seam + subtle proximal contact crease/pad flattening) so `BentContactShadowNet` does not rely exclusively on a dark distal `_ZOOM_CORE_MASK` shadow.
  3. Add **hard-negative inverted-DIP / knuckle-crop samples** (`y = 0`) and **camera-side / curled-palm hand augmentations** when fine-tuning `SheetFingerNet`, paired with the runtime `dot(tip - dip, key_axis)` orientation guard in `contact_shadow_features.py`.

### Action 3 — Black-Key Contact-Shadow Recalibration (`logit_bias = -2.3`)
- **Why (Auditors 1, 3, 4, 6)**:
  - Global Platt `logit_bias = -2.3` (`T = 0.65`) was tuned to minimize white-key hover FPR on warm-lit `1815`, but it crushed real presses on both blue-lit white keys (`raw_logit = +0.49..+2.24` -> `prob = 0.058..0.180`) and **black keys** (`C#5` at `f=591, 607`: strong `core_opacity = 0.301..0.337`, `sh_int = 0.470`, yet `raw_logit = -0.45..-1.15` crushed to `prob = 0.005..0.014`).
- **Training Change**:
  1. Oversample black-key touch positives (`is_dark_key_context == 1`) by `2×–3×` during training and evaluate separate white-key vs. black-key AUROC / F1 / Hover FPR in `train_contact_shadow_metal.py`.
  2. Fit either a **per-key-type calibration** (`logit_bias_white`, `logit_bias_black`) or jointly calibrate temperature & bias on a **multi-domain validation set** combining `session_20261202_1815` (warm overhead hover-trap) + a held-out segment of blue-lit front-facing recordings (instead of optimizing `logit_bias` on `1815` alone).

### Action 4 — Incorporating `recordings/session_20261212_145311/` Into Apple M4 Metal Training
- **Archived Assets**:
  - [`recordings/session_20261212_145311/raw_cam.mp4`](../recordings/session_20261212_145311/raw_cam.mp4) (`691` frames, `1280×720`, `17 MB`)
  - [`recordings/session_20261212_145311/overlay_cam.mp4`](../recordings/session_20261212_145311/overlay_cam.mp4) (`21 MB`)
  - [`recordings/session_20261212_145311/events.jsonl`](../recordings/session_20261212_145311/events.jsonl) (`691` lines)
- **Audited Visual Ground-Truth Frame Labels (Ready for Curated Supervision)**:
  - **Confirmed Presses (`y = 1`)**:
    - `C4` (`midi=60`): `f=72..81`, `f=95..118`, `f=126..140`, `f=143..152`, `f=186..221`, `f=226..229`, `f=239..261`, `f=266..270`, `f=348..354`
    - `D4` (`midi=62`) / `C#4` (`midi=61`): `f=368`, `f=514`
    - `E4` (`midi=64`): `f=275..277`, `f=312`, `f=390..405`
    - `F4` (`midi=65`): `f=278..280`, `f=283..311`, `f=320..327`, `f=414..432`
    - `G4` (`midi=67`): `f=456..472`
    - `D5` (`midi=74`) / `C#5` (`midi=73`): `f=541..587`, `f=590..621`
  - **Confirmed Hovers / Bare-Sheet Negatives (`y = 0`)**:
    - Foreground camera-side hover (`D#5..F5`): `f=0..25`, `f=42..67`
    - Hovering middle finger (`G4`, shadow trap): `f=83..86`, `f=126..140` (`G4` finger only)
    - Lifted / moving / open-palm hovers: `f=154..185`, `f=357..366`, `f=372..387`, `f=406..413`, `f=435..453`, `f=475..490`, `f=502..511`, `f=517`
    - Clean bare-sheet background frames: `f=493..499`
- **Recommended Split Hygiene**: Keep `session_20261202_1815` strictly held out as the warm overhead hover-trap benchmark, and record at least one second blue-lit front-facing session so one front-facing session goes into `train` and a disjoint front-facing session serves as `val_stage_blue`.

### Action 5 — `SheetContactV8Detector` Background Priming & Physical Camera Framing Checklist
- **Background Priming (`HACKA_2` `v8.12`)**:
  - `models_v812/sheet_contact_v8_meta.json` requires `"zero_bg_required": true`. Capture 3–5 bare-sheet startup frames (or call `engine.prime_background(...)` whenever `keys_locked == 25` and no hand/foreground motion is detected, e.g. frames like `f=493..499`) so `SheetContactV8Detector` stops outputting near-zero logits (`<= 0.154`) during active play.
- **Physical Camera Framing Checklist for Future Sessions**:
  1. Keep **all 4 black corner dots** comfortably inside the camera FOV (leave `>= 6%` border margin so bottom-right `F3` and bottom-left `F5` dots never clip at `y=720`).
  2. Mount the camera **higher / slightly steeper** (ideally overhead or behind-shoulder `45°–75°`) so the dorsal hand does not occlude fingertip pads and extended fingers stay well inside the frame.
  3. Avoid resting secondary hands/objects near the corner fiducial dots during play.
  4. Hold hands clear of the sheet for ~1 second right after clicking **Rec** to provide clean bare-sheet calibration frames.

---

## 3. Copy-Paste Commands for Future Apple M4 Metal GPU Training

> **Do not run during this commit** — these are the exact commands to invoke later when ready to train on Apple M4 Metal GPU using the project's verified `.venv` (`tensorflow==2.18.0`, `tensorflow-metal==1.2.0`, `ai_edge_litert==2.4.1`, `cv2==5.1.0`, `mediapipe==1.4.0`).

```bash
# 1. Verify Apple M4 Metal GPU is visible to TensorFlow
/Users/teoteo/Desktop/Hacka_final/hackstage.ai-2026/.venv/bin/python -c \
  "import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices('GPU'))"

# 2. Run BentContactShadowNet training on Apple M4 Metal GPU (baseline HACKA_2 sessions)
/Users/teoteo/Desktop/Hacka_final/hackstage.ai-2026/.venv/bin/python \
  backend/train_contact_shadow_metal.py \
  --recordings-dir /Users/teoteo/Desktop/HACKA_2/recordings \
  --models-dir backend/models \
  --epochs 26 \
  --batch-size 128 \
  --lr 1.8e-3 \
  --seed 42

# 3. Validate exported FP32 & INT8 LiteRT models on flat + bent-arch frames
/Users/teoteo/Desktop/Hacka_final/hackstage.ai-2026/.venv/bin/python \
  backend/contact_shadow_inference.py

# 4. Run 25-key bent-paper + non-paper false-lock benchmark
/Users/teoteo/Desktop/Hacka_final/hackstage.ai-2026/.venv/bin/python \
  backend/bent_paper_benchmark.py

# 5. Replay the archived hackathon recording through the live WS/MJPEG server
/Users/teoteo/Desktop/Hacka_final/hackstage.ai-2026/.venv/bin/python \
  backend/piano_ws_server.py \
  --video recordings/session_20261212_145311/raw_cam.mp4
```

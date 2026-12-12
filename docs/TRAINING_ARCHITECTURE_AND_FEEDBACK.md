# PaperSynthesia Architecture & Future ML Training Action Plan

This document captures the full end-to-end architecture of **PaperSynthesia (Compact A4 `F3–F5`)** together with the complete, evidence-backed **Future ML Training & Fine-Tuning Action Plan** synthesized from our 6-auditor forensic review of [`recordings/session_20261212_145311/`](../recordings/session_20261212_145311/) (see [`AUDIT_SESSION_20261212_145311.md`](AUDIT_SESSION_20261212_145311.md)).

> **Note**: Existing shipped LiteRT artifacts (`backend/models/bent_contact_shadow*.tflite`, currently `BentContactShadowNet-v2.2-colab-a100`) remain untouched in this release. Both trainers (`backend/train_contact_shadow_colab.py` and `backend/train_contact_shadow_metal.py`) are upgraded to **BentContactShadowNet v3.1** for the next training run (while preserving existing v3 dataset cache paths/keys on Colab).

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

### Shipped Baseline Artifacts (`backend/models/`, `BentContactShadowNet-v2.2-colab-a100`)

- **Architecture**: Dual-head CNN + physics-feature MLP (`195,202` params); inputs `crop (64, 64, 8)` + `phys (6,)`; outputs `contact_logit (1,)` + `shadow_mask (16, 16, 1)`.
- **8 Crop Channels**: `[r_norm, g_norm, b_norm, shadow_opacity, penumbra_sharpness, contact_core_zoom, contact_seam_grad, finger_geom_prior]`.
- **6 Physics Features**: `[core_opacity, penumbra_sharpness_mean, gap_luminance, ring_contrast, seam_gradient, is_dark_key_context]`.
- **Shipped v2.2 Calibration (`bent_contact_shadow_meta.json`)**: `temperature = 0.85`, `logit_bias = 0.2`, `threshold = 0.5` (`15,844` train samples on A100; `val_1815` combined `AUROC 0.9806`, `stage_blue` `AUROC 0.9108`, `black_keys` `AUROC 0.9622`).
- **Artifacts**:
  - [`backend/models/bent_contact_shadow.tflite`](../backend/models/bent_contact_shadow.tflite) (FP32, `780,336` bytes)
  - [`backend/models/bent_contact_shadow_int8.tflite`](../backend/models/bent_contact_shadow_int8.tflite) (INT8, `286,112` bytes, `full_int8_float_io`)
  - [`backend/models/bent_contact_shadow_meta.json`](../backend/models/bent_contact_shadow_meta.json)

---

## 2. BentContactShadowNet v3.1 Architecture & Training Upgrades

Both [`backend/train_contact_shadow_metal.py`](../backend/train_contact_shadow_metal.py) and [`backend/train_contact_shadow_colab.py`](../backend/train_contact_shadow_colab.py) implement **BentContactShadowNet v3.1**, preserving **exact TFLite I/O tensor shapes** (`crop: [1, 64, 64, 8]`, `phys: [1, 6]` -> `contact_logit: [1, 1]`, `shadow_mask: [1, 16, 16, 1]`) and strictly restricting the model graph to **100% TFLite FP32/INT8 & LiteRT.js WASM XNNPACK compatible layers** (`Conv2D`, `DepthwiseConv2D`, `BatchNormalization`, `ReLU`, `GlobalAveragePooling2D`, `GlobalMaxPooling2D`, `UpSampling2D(nearest)`, `Dense`, `Reshape`, `Multiply`, `Add`, `Concatenate`, `Dropout`, `SpatialDropout2D` — zero `Lambda`, `einsum`, `LayerNorm`, or `GELU` ops).

### 2.1 Architecture Upgrades (`build_bent_contact_shadow_net_v3`)

1. **Multi-Scale Depthwise-Separable Residual Blocks (`_ms_se_ds_block`)**:
   - Parallel `3x3` (0mm contact seam & crisp penumbra edge) and `5x5` (wider cast hover-shadow air gap) `DepthwiseConv2D` branches fused via `Concatenate` + `1x1 Conv2D` projection.
2. **Squeeze-and-Excitation Channel Attention (`_se_block`)**:
   - `GlobalAveragePooling2D -> Dense(C//4, relu) -> Dense(C, sigmoid) -> Reshape((1,1,C)) -> Multiply` dynamically re-weights shadow-opacity/seam channels vs. raw RGB under harsh stage lighting.
3. **Physics-Guided FiLM Conditioning (`_film_condition`)**:
   - A 2-layer physics encoder (`phys (6,) -> Dense(32, relu) -> Dense(32, relu)`) generates per-channel scale `gamma` (`Dense + ReLU(6.0)`, bias-initialized to `1.0`) and shift `beta` (`Dense`, zero-initialized) applied via `Multiply` + `Add` inside Stage 2 (`8x8x80`) and Stage 3 (`4x4x128`), allowing convolutional features to adapt early to `phys[5]` (`is_dark_key_context`) and backlit `phys[2]` (`gap_luminance`).

### 2.2 Losses, Augmentations & Anti-Leakage Fixes

1. **Focal / Hover-Weighted Contact Loss (`make_focal_contact_loss`)**:
   - Logit-space focal BCE (`gamma=1.5`, `label_smoothing=0.03`) supporting soft MixUp targets, focusing gradient capacity on ambiguous hover traps and dark-key presses.
2. **Positive-Gated Soft Dice + Positive-Weighted Pixel BCE Mask Loss (`make_mask_soft_dice_bce_loss`)**:
   - `0.55 * BCE_pos_weighted + 0.45 * has_pos * SoftDice(eps=1e-3)` on `shadow_mask (16, 16, 1)`: weights pixel BCE by `(1.0 + 4.0 * y_t)` and gates Soft Dice strictly to positive-mask samples (`sum(y_t) > 0.05`) with `eps = 1e-3`, fixing the v3.0 mask head collapse (`0.0015`) while keeping negative frames near `0`.
3. **Synchronized Augmentations & Same-Key MixUp (`build_augmented_dataset_v3`)**:
   - Full dataset permutation prior to `tf.data` batching + per-sample synchronized 2D spatial shift (`+-3 px` on `crop[..., 0:7]` and `+-0.75 px` on `shadow_mask` via symmetric pad + `crop_and_resize`, keeping channel 7 `finger_geom_prior` centered on the tip).
   - Cool-blue / stage-LED chromaticity (`r_gain` in `[0.58, 1.15]`, `b_gain` in `[0.85, 1.65]`, `p=0.50`, covering real `B/R > 2.1x` stage lighting) + diagonal spotlight glare + backlit proximal-shadow augmentation + bounds-safe `phys` jitter (leaving `phys[5]` clean).
   - Batch **MixUp** (`p=0.30`, `Beta(0.35, 0.35)`) restricted strictly to same-key-type pairs (`|phys[5]_i - phys[5]_j| < 0.5`) so white-key and black-key `phys[5]` contexts are never corrupted.
4. **Domain-Balanced Weighting & Stage-2 Hard-Negative Hover Mining**:
   - `compute_domain_balanced_weights` applies bounded inverse-sqrt group balancing across `(source_domain, is_bent, is_black_key)` subgroups, `1.35x` black-key positive emphasis, `1.45x` on-key hover-trap emphasis, and 50/50 positive/negative normalization.
   - Mid-training `mine_hard_negative_hover_weights` scores training negatives only (zero validation leakage) and boosts the top 20% highest-probability hover traps by `2.2x` (`+1.15x` on-key) for Phase 2 fine-tuning.
5. **Multi-Domain Model Selection & Zero-Leakage INT8 Export**:
   - `compute_multidomain_selection_score` balances `flat`, `bent_arch`, `black_keys`, and `stage_blue` AUROC equally (`0.25` weight each) with a `|auc_flat - auc_arch|` parity penalty and worst-group floor penalty.
   - INT8 representative calibration datasets draw **exclusively from training samples** (zero held-out `val_1815` or `val_stage_blue` leakage).

### 2.3 Per-Key-Type Platt Calibration & Metadata Contract (`bent_contact_shadow_meta.json`)

To eliminate black-key recall compression while preserving tight white-key hover rejection, `fit_per_key_calibration_and_thresholds` exports **both** per-key-type and backwards-compatible global Platt parameters at the top level of `bent_contact_shadow_meta.json`:

| JSON Key | Selector / Role | Bounds / Default |
|---|---|---|
| `temperature`, `logit_bias`, `threshold` | Global v2.2-compatible fallback | `T in [0.20, 2.8]` (66-pt grid, inside `[0.1, 10.0]` runtime bounds), `thr in [0.25, 0.75]` |
| `temperature_white`, `logit_bias_white`, `threshold_white` | Applied when `phys[5] < 0.5` (white keys) | Falls back to global if `<25` samples |
| `temperature_black`, `logit_bias_black`, `threshold_black` | Applied when `phys[5] >= 0.5` (black keys) | L2-shrunk toward global when scarce |
| `dark_key_phys_threshold` | Runtime selector threshold on `phys[5]` | `0.5` |

---

## 3. Forensic Feedback & Training Action Plan (6-Auditor Review)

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

## 4. Copy-Paste Commands for Future Training (Apple M4 Metal & Colab A100)

> **Do not run during static audit** — these are the exact commands to invoke later when training **BentContactShadowNet v3.1** on Apple M4 Metal GPU or Google Colab A100.

```bash
# 1. Verify Apple M4 Metal GPU is visible to TensorFlow
/Users/teoteo/Desktop/Hacka_final/hackstage.ai-2026/.venv/bin/python -c \
  "import tensorflow as tf; print(tf.__version__, tf.config.list_physical_devices('GPU'))"

# 2. Run BentContactShadowNet v3.1 training on Apple M4 Metal GPU (baseline HACKA_2 sessions)
/Users/teoteo/Desktop/Hacka_final/hackstage.ai-2026/.venv/bin/python \
  backend/train_contact_shadow_metal.py \
  --recordings-dir /Users/teoteo/Desktop/HACKA_2/recordings \
  --models-dir backend/models \
  --epochs 32 \
  --batch-size 128 \
  --lr 1.2e-3 \
  --seed 42

# 3. Or run BentContactShadowNet v3.1 multi-domain training on Google Colab A100
python backend/train_contact_shadow_colab.py \
  --npz-path /content/drive/MyDrive/piano_v8/real_train_v80.npz \
  --live-train-session-dir recordings/session_20261212_163636 \
  --stage-session-dir recordings/session_20261212_145311 \
  --models-dir backend/models \
  --epochs 40 \
  --batch-size 128 \
  --lr 1.0e-3 \
  --seed 42

# 4. Validate exported FP32 & INT8 LiteRT models on flat + bent-arch frames
/Users/teoteo/Desktop/Hacka_final/hackstage.ai-2026/.venv/bin/python \
  backend/contact_shadow_inference.py

# 5. Run 25-key bent-paper + non-paper false-lock benchmark
/Users/teoteo/Desktop/Hacka_final/hackstage.ai-2026/.venv/bin/python \
  backend/bent_paper_benchmark.py

# 6. Replay the archived hackathon recording through the live WS/MJPEG server
/Users/teoteo/Desktop/Hacka_final/hackstage.ai-2026/.venv/bin/python \
  backend/piano_ws_server.py \
  --video recordings/session_20261212_145311/raw_cam.mp4
```

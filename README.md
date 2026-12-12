<div align="center">

<img src="web/public/icon.svg" alt="PaperSynthesia Logo" width="88" height="88" />

# PaperSynthesia

### Print an A4 sheet. Point your webcam. Play real piano — 100% in your browser.

[![Live App](https://img.shields.io/badge/Live_App-papersynthesia.vercel.app-10b981?style=for-the-badge&logo=vercel&logoColor=white)](https://papersynthesia.vercel.app)
[![Runtime](https://img.shields.io/badge/AI_Runtime-100%25_Browser_LiteRT.js_WASM-38bdf8?style=for-the-badge&logo=webassembly&logoColor=white)](#100-browser-ai--vision-architecture)
[![ShadowNet AUROC](https://img.shields.io/badge/ShadowNet_v2.2_AUROC-0.9806-8b5cf6?style=for-the-badge)](#verified-model--live-benchmarks)
[![Stack](https://img.shields.io/badge/React_19_+_Vite_6_+_Tailwind_v4-0f172a?style=for-the-badge&logo=react&logoColor=61dafb)](#repository-map)

**[Launch Studio Live → `papersynthesia.vercel.app`](https://papersynthesia.vercel.app)**

</div>

---

## The Idea: Why PaperSynthesia?

Learning piano shouldn't require a \$300+ MIDI keyboard, cables, or software installs.

**PaperSynthesia** turns **a single printed A4 sheet of paper** (`F3–F5`, 25 keys: 15 white + 10 black) and **any laptop or phone webcam** into a real-time, Synthesia-style interactive piano studio — running **100% client-side in your browser** via **LiteRT.js (`@litertjs/core`, WASM XNNPACK)** with zero Python or cloud GPU required.

Even when the paper **arches, curls, or creases** on your desk — or sits under **harsh stage/room lighting** — PaperSynthesia tracks every individual key polygon independently and separates true fingertip key presses from near-paper hovers using a physics-informed contact-shadow neural network.

---

## How It Works (3 Steps)

1. **Print the Compact A4 Piano** — 25 keys (`F3` to `F5`, MIDI `53–77`) inside a 4-dot optical fiducial canvas (`265 × 178 mm`).
2. **Open [papersynthesia.vercel.app](https://papersynthesia.vercel.app) & Click `Camera Web`** — Positioned right at the top-center of the bar. Your webcam feeds two neural networks directly inside WebAssembly at ~30 FPS.
3. **Play in Practice (Wait) Mode** — Falling notes pause cleanly at the strike line until your finger physically touches the printed key. Finish every note of the song to unlock the full-song YouTube celebration!

---

## 100% Browser AI & Vision Architecture

Everything runs locally in the browser tab — camera frames never leave your device:

```mermaid
flowchart LR
    CAM["Webcam Stream (getUserMedia, ~30 FPS)"] --> PAGE["ClientPageTracker (4-Dot Homography + Key-Lock)"]
    PAGE --> KEYS["ClientIndividualKeyTracker (25-Key Bent-Paper Mesh)"]
    PAGE --> RECT["Perspective Rectification (256x192x3 RGB)"]
    RECT --> SFN["SheetFingerNet v7.2 (LiteRT WASM -> 96x128x9 Grid)"]
    KEYS --> CROP["Physics Shadow Crop (64x64x8 + 6 Scalars)"]
    SFN --> CROP
    CROP --> SHADOW["BentContactShadowNet v2.2 (LiteRT WASM -> Contact Prob)"]
    KEYS --> HIT["Individual Key Hit-Test (mapPointPx)"]
    SFN --> HIT
    SHADOW --> ENGINE["Practice PlaybackEngine + WebPianoSynth"]
    HIT --> ENGINE
    ENGINE --> REWARD["SongCompleteYoutubeModal (Full Track Reward)"]
```

---

## The Hard Problem We Solved: Touch vs. Hover on Bent Paper

Standard webcam hand-tracking fails on a flat sheet of paper for two reasons:
1. **No physical key travel** — a finger hovering 4 mm above `C4` looks almost identical in 2D to a finger pressing `C4`.
2. **Bent & creased paper breaks flat homography & lighting** — arched sheets shift key positions by up to 30+ px and create strong curved illumination gradients that fool naive darkness thresholds.

### Our Physics-Informed Solution
- **Per-Key Deformable Mesh (`ClientIndividualKeyTracker` / `IndividualKeyTracker`)**: Independently tracks all 25 keys (black-key 4-edge subpixel quads, piecewise curved rails, tilted white-key dividers, and occlusion hold) so fingertip hit-testing stays locked even on arched, creased, or wavy A4 sheets.
- **Quadratic Surface Subtraction (`I_quad(x, y)`)**: Around each detected fingertip (`SheetFingerNet v7.2`), `contactShadowFeatures.ts` fits a 2nd-order local paper illumination surface `I_quad(x, y)` to factor out curved-sheet shading and stage color casts, extracting an **8-channel `64×64` contact-shadow & penumbra crop** (`r_norm`, `g_norm`, `b_norm`, `shadow_opacity`, `penumbra_sharpness`, `contact_core_zoom`, `contact_seam_grad`, `finger_geom_prior`) plus **6 physical descriptors** (`core_opacity`, `penumbra_sharpness_mean`, `gap_luminance`, `ring_contrast`, `seam_gradient`, `is_dark_key_context`) for **`BentContactShadowNet v2.2`**.

---

## Verified Model & Live Benchmarks

### 1. Neural Models (Shipped in `web/public/models/`)

| Model | Architecture & Size | Key Verified Metrics |
| --- | --- | --- |
| **`SheetFingerNet v7.2`** | `233,457` params · `931 KB` TFLite (`256×192×3 → 96×128×9` stride-2, `soft_3x3_decode`) | `0.0%` bare-paper false-positive rate · `2.50 px` mean tip error · `6.35 ms` median inference (`ai_edge_litert`) |
| **`BentContactShadowNet v2.2`** | `195,202` params · `780 KB` FP32 / `286 KB` INT8 (`64×64×8` + `6` physics scalars, trained on Colab A100 over `15,844` real samples) | **Flat + Arch**: `0.9806` AUROC, `93.58%` acc, `3.62%` hover FPR<br>**Bent-Arch**: `0.9820` AUROC, `94.12%` acc, `3.31%` hover FPR<br>**Unseen Blue Stage**: `0.9108` AUROC<br>**White / Black Keys**: `0.9697` / `0.9622` AUROC |

### 2. Live Session Audit (`recordings/session_20261212_163636`)

Evaluated across `1,172` live frames (`64.77 s` at ~`22.0 FPS`) in [`docs/SESSION_20261212_163636_REPORT.md`](docs/SESSION_20261212_163636_REPORT.md):
- **`LOCKED` tracking:** `1,172 / 1,172` frames (**`100.0%`**), `25/25` individual keys locked throughout
- **Bent & flat tracking:** `653` bent frames (median `7.66 px`, max `32.94 px` warp) + `519` flat frames
- **Clean press separation:** `shadow_prob` median `0.072` (hover) vs. up to `0.986` (press), triggering `440` clean note frames across the guided `C4 → D4 → E4 → B3` phrase

---

## Studio Features (`web/`)

- **Camera Web First (`TopTransportBar` + `PaperCamHud`)**: One-click **Camera Web** button right in the top bar plus centered **Pornește Camera Web** call-to-action on the 16:9 HUD, complete with 25-key bent-sheet SVG polygon overlay, ShadowNet probability rings, front/rear camera flip, dark-room boost, and client-side `.webm` recording.
- **Practice (Wait) Mode**: Clean 60 FPS waterfall stage aligned 1:1 with the 25-key `F3–F5` keyboard — pauses at the strike line with pulsing target beacons until you press the right key(s).
- **YouTube Full-Song Celebration**: Finishing a song automatically opens `SongCompleteYoutubeModal` playing the full track (`SScnajQ3b8g`) with **Cântă din nou** and **Deschide pe YouTube** actions.
- **Zero-Dependency Web Audio Synth**: Polyphonic layered harmonic piano synthesis with hammer transient, velocity-mapped filter, sustain pedal, reverb bus, metronome, and `Grand` / `Warm` / `Bright` timbres.
- **Built-In Library & `.mid` Import**: Includes the single-note `HACKA_2` guided piece (*O să strig în gura mare*), classics folded cleanly into `F3–F5`, and drag-and-drop Standard MIDI import.
- **Multi-Input & Mobile PWA**: Play via real A4 paper + webcam, touch/click glissando, 25-key PC keyboard shortcuts, Web MIDI, or the optional local Python vision backend (`ws://localhost:8765`). Installable on iOS/desktop via `manifest.webmanifest`.

---

## Repository Map

| Path | Description |
| --- | --- |
| [`web/src/vision/`](web/src/vision/) | 100% browser CV & AI pipeline: `browserPianoEngine.ts`, `pageAndKeyTracker.ts`, `litertModels.ts`, `contactShadowFeatures.ts`, `homography.ts` |
| [`web/src/engine/playbackEngine.ts`](web/src/engine/playbackEngine.ts) | Practice Wait Mode state machine, chord tolerance, A–B loop, and completion trigger |
| [`web/src/audio/pianoSynth.ts`](web/src/audio/pianoSynth.ts) | Web Audio API polyphonic piano synthesizer (`Grand`, `Warm`, `Bright`) |
| [`web/src/components/`](web/src/components/) | `TopTransportBar.tsx`, `FallingNotesCanvas.tsx`, `PianoKeyboard.tsx`, `PaperCamHud.tsx`, `SongCompleteYoutubeModal.tsx`, `SongLibraryDrawer.tsx`, `StageOverlay.tsx` |
| [`web/public/`](web/public/) | LiteRT.js WASM runtimes (`litert-wasm/`), exported `.tflite` models + metadata (`models/`), and PWA manifest (`manifest.webmanifest`) |
| [`backend/`](backend/README.md) | Optional Python stdlib WS/MJPEG server (`piano_ws_server.py`), `IndividualKeyTracker` (`individual_key_tracker.py`), Colab/Metal trainers, benchmarks, and viral PiP video generator (`viral_video_template.py`) |
| [`docs/`](docs/SESSION_20261212_163636_REPORT.md) | Forensic audits ([`AUDIT_SESSION_20261212_145311.md`](docs/AUDIT_SESSION_20261212_145311.md)), live session verification ([`SESSION_20261212_163636_REPORT.md`](docs/SESSION_20261212_163636_REPORT.md)), and training notes ([`TRAINING_ARCHITECTURE_AND_FEEDBACK.md`](docs/TRAINING_ARCHITECTURE_AND_FEEDBACK.md)) |
| [`recordings/`](recordings/session_20261212_163636/) | Archived multi-lighting and live demo sessions (`raw_cam.mp4`, `overlay_cam.mp4`, `events.jsonl`) for offline replay |

---

## Quick Start

### Option 1 — Instant in Browser (Recommended)
Open **[https://papersynthesia.vercel.app](https://papersynthesia.vercel.app)** and click **Camera Web**. No install, no backend.

### Option 2 — Run Web Studio Locally

```bash
cd web
npm install
npm run dev
```

Build & typecheck:

```bash
cd web
npm run typecheck
npm run build
```

### Option 3 — Optional Local Python CV Backend & Benchmarks

```bash
# Live webcam WS (:8765) + MJPEG (:8766/video) server
.venv/bin/python backend/piano_ws_server.py --auto-fallback

# Replay archived demo recording with synthetic bent-paper warp (arch | crease | wave | none)
.venv/bin/python backend/piano_ws_server.py --demo-recording --simulate-bend arch

# Run 25-key bent-paper benchmark & LiteRT shadow detector self-test
.venv/bin/python backend/bent_paper_benchmark.py
.venv/bin/python backend/contact_shadow_inference.py
```

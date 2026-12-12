# PaperSynthesia · A4 Compact Piano Studio

A Synthesia-style interactive web studio, real-time bent-paper computer-vision backend, and Apple M4 Metal GPU contact-shadow neural detector built for the **compact A4 paper piano (`F3–F5`, 25 keys: 15 white + 10 black)**, designed as the modern browser performance and practice companion to the **HACKA_2** paper-piano project.

## Project Structure

- **`web/`** — React 19 + TypeScript + Vite 6 + Tailwind v4 Synthesia studio (`FallingNotesCanvas`, `PianoKeyboard`, `WebPianoSynth`, `PlaybackEngine`, `SongLibraryDrawer`, and live camera `PaperCamHud` with 25-key bent-sheet SVG overlay, `ShadowNet` telemetry, and live `Rec` / `Stop` controls).
- **`backend/`** — Zero-dependency stdlib `asyncio` WebSocket (`:8765`) + HTTP MJPEG (`:8766/video`) Python vision server bridging `HACKA_2`, our independent **25-key bent-paper deformable mesh tracker**, and **BentContactShadowNet** (LiteRT fingertip contact-shadow detector trained on Apple M4 Metal GPU).
- **`docs/`** — Forensic audit reports and ML training documentation:
  - [`docs/AUDIT_SESSION_20261212_145311.md`](docs/AUDIT_SESSION_20261212_145311.md) — 6-auditor visual & code forensic audit of the live 691-frame hackathon recording (`session_20261212_145311`) and Before vs. After replay verification metrics.
  - [`docs/TRAINING_ARCHITECTURE_AND_FEEDBACK.md`](docs/TRAINING_ARCHITECTURE_AND_FEEDBACK.md) — Full end-to-end architecture, current `BentContactShadowNet-v1.0-metal` baseline, and future Apple M4 Metal GPU training & fine-tuning roadmap.
- **`recordings/session_20261212_145311/`** — Archived 691-frame (33.06s) live hackathon test recording (`raw_cam.mp4`, `overlay_cam.mp4`, `events.jsonl`) preserved for offline replay verification and future multi-lighting / front-facing training.

## Reference to `HACKA_2`

This project preserves exact geometric and pedagogical parity with `/Users/teoteo/Desktop/HACKA_2`:

- **Exact A4 Compact Key Proportions** (`piano_geometry.py` / `pian_a4_compact.pdf`): 15 white keys (`16.8 × 118 mm`) and 10 black keys (`12.0 × 73 mm`, width ratio `12/16.8`, height ratio `73/118`) spanning MIDI `53` (`F3`) through `77` (`F5`) inside the 4-dot optical tracking canvas (`265 × 178 mm`).
- **Single-Note HACKA_2 Guided Demo & Follow-the-Glow**: Default demo song (`O să strig în gura mare`) faithfully reproduces `HACKA_2/piano_demo.py`'s `GUIDED_SONG_PHRASES` as a strictly **single-note (monophonic, 1 key at a time)** 8-step sequence (`C4 → D4 → E4 → B3`), alongside 5 curated classic pieces folded cleanly into `F3–F5` and drag-and-drop `.mid` Standard MIDI import.
- **Individual Per-Key Bent-Paper Tracking (`backend/individual_key_tracker.py`)**: Independently locates and tracks all 25 keys (10 black-key 4-edge subpixel quads, piecewise curved rails, 16 independent tilted white-key dividers, 3-2-3-2 contour fallback, and IDW occlusion hold) so fingertip hit-testing stays exact even when the printed A4 sheet is arched, creased, bowed, or wavy (~8 ms/frame, `25/25` keys & `100%` grid accuracy on bent-paper benchmarks).

## BentContactShadowNet (`backend/models/`)

Trained on **Apple M4 Metal GPU** (`tensorflow==2.18.0` + `tensorflow-metal==1.2.0`) via `backend/train_contact_shadow_metal.py` to separate true fingertip contact presses from near-paper hovers even across curved/creased sheet shading:

- **Physics-Informed Curved-Surface Features (`backend/contact_shadow_features.py`)**: Fits a 2nd-order local paper illumination surface `I_quad(x, y)` per fingertip to remove arched/creased sheet shading gradients, producing an 8-channel `64×64` fine-grained contact-shadow/penumbra crop + 6 physical descriptors (`< 0.3 ms/finger`).
- **Exported LiteRT Artifacts (`backend/models/`)**:
  - `backend/models/bent_contact_shadow.tflite` (FP32, `755 KB`)
  - `backend/models/bent_contact_shadow_int8.tflite` (Full-INT8 float-IO, `273 KB`)
  - `backend/models/bent_contact_shadow_meta.json` (Platt calibration & validation metrics)
- **Held-Out Validation (`session_20261202_1815` hover-trap, zero leakage)**:
  - **Flat paper**: `AUROC 0.9652` (FP32) / `0.9653` (INT8), `94.51%` accuracy, `4.44%` hover FPR
  - **Bent-arch paper**: `AUROC 0.9624` (FP32) / `0.9628` (INT8), `93.52%` accuracy
  - **LiteRT CPU Runtime (`backend/contact_shadow_inference.py`)**: `~0.46 ms/finger` median latency

## Web Studio Features (`web/`)

- **60fps Synthesia Waterfall Stage**: 1:1 horizontally aligned falling-note lanes, glowing strike line, rising particles, measure/beat grid, A–B loop shading, and color-coded hands (electric cyan left hand, emerald mint right hand).
- **Four Play Modes**: `Watch` (auto-demo), `Practice` (Wait Mode — pauses at the strike line until you press the target key), `Rhythm` (real-time timing grades & streak scoring), and `Freeplay` (rising luminous bars).
- **Zero-Dependency Web Audio Piano Synth**: Polyphonic layered harmonic synthesis with hammer transient, velocity-mapped filter, sustain, reverb bus, and selectable timbres (`Grand`, `Warm`, `Bright`).
- **Live Camera + 25-Key Bent-Sheet & ShadowNet HUD**: Streams the live MJPEG feed (`http://localhost:8766/video`) inside a compact or expanded inspector with a 1:1 SVG overlay of all 25 individual tracked key polygons, live `FLAT`/`BENT` warp metrics, `ShadowNet` model badge & per-finger contact-shadow probability rings, bend-simulation controls (`Flat / Arch / Crease / Wave`), and local simulator fallback.
- **Ergonomic Input**: Click/touch glissando, full 25-key 2-row PC keyboard mapping (`Z–M` / `S–J` for `F3–E4`, `T–]` / `6–-` for `F4–F5`; `Space` Play/Pause, `R` Restart), Web MIDI, and Paper-Cam WebSocket input.

## Vision Backend (`backend/`)

- **`backend/individual_key_tracker.py`**: `IndividualKeyTracker` detecting all 25 keys independently on flat, arched, creased, or wavy sheets with `map_point_px()` hit-testing.
- **`backend/contact_shadow_inference.py`**: `BentContactShadowDetector` running `bent_contact_shadow.tflite` (or INT8) via `ai_edge_litert` on each finger's matched bent-key polygon.
- **`backend/piano_ws_server.py`**: Live capture/CV server integrating `HACKA_2`'s `PageTracker` + `HandPianoTracker` + `IndividualKeyTracker` + `BentContactShadowDetector` (`--contact-mode hybrid | shadow | hacka2`, default `hybrid`).
  - WebSocket (`ws://localhost:8765`): broadcasts `status` (25 `quadNorm` polygons, bend telemetry, `shadowModel` / `shadowModelLoaded` / `shadowLatencyMs`, active fingers with `shadowProb` / `shadowIntensity`), `note_on` / `note_off`, and accepts UI commands (`set_dark_boost`, `reset_keys`, `calibrate_c4`, `set_bend_sim`, `set_source`).
  - HTTP (`http://localhost:8766`): serves live MJPEG at `/video`, latest JPEG snapshot at `/frame.jpg`, and JSON telemetry at `/health`.
- **`backend/bent_paper_benchmark.py`**: Synthetic and real-recording bent-paper accuracy & latency benchmark (`flat`, `arch`, `crease`, `wave`, and hand occlusion).

See [`backend/README.md`](backend/README.md) for all CLI flags and WebSocket message schemas.

## Running Locally

### 1. Start the Web UI

```bash
cd web
npm install
npm run dev
```

Open `http://localhost:5173` in a modern desktop browser.

### 2. Start the Live Camera Vision Backend (Optional)

Using the local `.venv` (Apple M4 Metal + LiteRT + OpenCV + MediaPipe):

```bash
# Live webcam (add --auto-fallback to fall back to the demo recording if no camera is attached)
.venv/bin/python backend/piano_ws_server.py --auto-fallback

# Or replay the HACKA_2 recording with live bent-paper simulation (arch | crease | wave | none)
.venv/bin/python backend/piano_ws_server.py --demo-recording --simulate-bend arch
```

Then open **Paper Cam** in the top bar and connect to `ws://localhost:8765`.

### 3. Run Benchmarks, Self-Tests & Training

```bash
# Bent-paper 25-key CV benchmark
.venv/bin/python backend/bent_paper_benchmark.py

# BentContactShadowNet LiteRT self-test (flat + bent-arch)
.venv/bin/python backend/contact_shadow_inference.py

# Retrain BentContactShadowNet on Apple M4 Metal GPU
.venv/bin/python backend/train_contact_shadow_metal.py
```

### Web Scripts (`web/`)

- `npm run dev` — Start Vite development server
- `npm run typecheck` — Run strict TypeScript checking (`tsc --noEmit`)
- `npm run build` — Typecheck and create production bundle in `web/dist`
- `npm run preview` — Preview production build locally

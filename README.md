# PaperSynthesia · A4 Compact Piano Studio

A Synthesia-style interactive web studio and real-time computer-vision backend built for the **compact A4 paper piano (`F3–F5`, 25 keys: 15 white + 10 black)**, designed as the modern browser performance and bent-paper tracking companion to the **HACKA_2** paper-piano project.

## Project Structure

- **`web/`** — React 19 + TypeScript + Vite 6 + Tailwind v4 Synthesia studio (`FallingNotesCanvas`, `PianoKeyboard`, `WebPianoSynth`, `PlaybackEngine`, `SongLibraryDrawer`, and live camera `PaperCamHud` with 25-key bent-sheet SVG overlay).
- **`backend/`** — Zero-dependency stdlib `asyncio` WebSocket (`:8765`) + HTTP MJPEG (`:8766/video`) Python vision server bridging `HACKA_2` and our independent **25-key bent-paper deformable mesh tracker**.

## Reference to `HACKA_2`

This project preserves exact geometric and pedagogical parity with `/Users/teoteo/Desktop/HACKA_2`:

- **Exact A4 Compact Key Proportions** (`piano_geometry.py` / `pian_a4_compact.pdf`): 15 white keys (`16.8 × 118 mm`) and 10 black keys (`12.0 × 73 mm`, width ratio `12/16.8`, height ratio `73/118`) spanning MIDI `53` (`F3`) through `77` (`F5`) inside the 4-dot optical tracking canvas (`265 × 178 mm`).
- **HACKA_2 Guided Melody & Follow-the-Glow**: Incorporates the guided song from `HACKA_2/piano_demo.py` alongside curated two-hand Synthesia pieces folded cleanly into `F3–F5`, plus drag-and-drop `.mid` Standard MIDI import.
- **Individual Per-Key Bent-Paper Tracking (`backend/individual_key_tracker.py`)**: Independently locates and tracks all 25 keys (10 black-key 4-edge subpixel quads, piecewise curved rails, 16 independent tilted white-key dividers, 3-2-3-2 contour fallback, and IDW occlusion hold) so fingertip hit-testing stays exact even when the printed A4 sheet is arched, creased, bowed, or wavy (~8 ms/frame, `25/25` keys & `100%` grid accuracy on bent-paper benchmarks).

## Web Studio Features (`web/`)

- **60fps Synthesia Waterfall Stage**: 1:1 horizontally aligned falling-note lanes, glowing strike line, rising particles, measure/beat grid, A–B loop shading, and color-coded hands (electric cyan left hand, emerald mint right hand).
- **Four Play Modes**: `Watch` (auto-demo), `Practice` (Wait Mode — pauses at the strike line until you press the target key(s)), `Rhythm` (real-time timing grades & streak scoring), and `Freeplay` (rising luminous bars).
- **Zero-Dependency Web Audio Piano Synth**: Polyphonic layered harmonic synthesis with hammer transient, velocity-mapped filter, sustain, reverb bus, and selectable timbres (`Grand`, `Warm`, `Bright`).
- **Live Camera + 25-Key Bent-Sheet HUD**: Streams the live MJPEG feed (`http://localhost:8766/video`) inside a compact or expanded inspector with a 1:1 SVG overlay of all 25 individual tracked key polygons, live `FLAT`/`BENT` warp metrics, fingertip overlays, bend-simulation controls (`Flat / Arch / Crease / Wave`), and local demo simulator fallback.
- **Ergonomic Input**: Click/touch glissando, full 25-key 2-row PC keyboard mapping (`Z–M` / `S–J` for `F3–E4`, `T–]` / `6–-` for `F4–F5`; `Space` Play/Pause, `R` Restart), Web MIDI, and Paper-Cam WebSocket input.

## Vision Backend (`backend/`)

- **`backend/individual_key_tracker.py`**: `IndividualKeyTracker` detecting all 25 keys independently on flat, arched, creased, or wavy sheets with `map_point_px()` hit-testing.
- **`backend/piano_ws_server.py`**: Live capture/CV server integrating `HACKA_2`'s `PageTracker` + `HandPianoTracker` + LiteRT contact detection with `IndividualKeyTracker`.
  - WebSocket (`ws://localhost:8765`): broadcasts `status` (25 `quadNorm` polygons, bend telemetry, active fingers), `note_on` / `note_off`, and accepts UI commands (`set_dark_boost`, `reset_keys`, `calibrate_c4`, `set_bend_sim`, `set_source`).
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

Using the `HACKA_2` Python environment:

```bash
# Live webcam (add --auto-fallback to fall back to the demo recording if no camera is attached)
/Users/teoteo/Desktop/HACKA_2/.venv/bin/python backend/piano_ws_server.py --auto-fallback

# Or replay the HACKA_2 recording with live bent-paper simulation (arch | crease | wave | none)
/Users/teoteo/Desktop/HACKA_2/.venv/bin/python backend/piano_ws_server.py --demo-recording --simulate-bend arch
```

Then open **Paper Cam** in the top bar and connect to `ws://localhost:8765`.

### 3. Run the Bent-Paper CV Benchmark

```bash
/Users/teoteo/Desktop/HACKA_2/.venv/bin/python backend/bent_paper_benchmark.py
```

### Web Scripts (`web/`)

- `npm run dev` — Start Vite development server
- `npm run typecheck` — Run strict TypeScript checking (`tsc --noEmit`)
- `npm run build` — Typecheck and create production bundle in `web/dist`
- `npm run preview` — Preview production build locally

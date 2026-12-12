# PaperSynthesia · A4 Compact Piano Studio

A Synthesia-style interactive web studio built for the **compact A4 paper piano (`F3–F5`, 25 keys: 15 white + 10 black)**, designed as the modern browser performance and practice companion to the **HACKA_2** computer-vision paper-piano project.

## Reference to `HACKA_2`

This interface preserves exact geometric and pedagogical parity with `/Users/teoteo/Desktop/HACKA_2`:

- **Exact A4 Compact Key Proportions** (`piano_geometry.py` / `pian_a4_compact.pdf`): 15 white keys (`16.8 × 118 mm`) and 10 black keys (`12.0 × 73 mm`, width ratio `12/16.8`, height ratio `73/118`) spanning MIDI `53` (`F3`) through `77` (`F5`) inside the 4-dot optical tracking canvas (`265 × 178 mm`).
- **HACKA_2 Guided Melody & Follow-the-Glow**: Incorporates the guided song from `HACKA_2/piano_demo.py` alongside curated two-hand Synthesia pieces folded cleanly into `F3–F5`, plus drag-and-drop `.mid` Standard MIDI import.
- **Paper-Cam Telemetry Bridge**: Includes a live WebSocket client (`ws://localhost:8765`), 4-dot A4 sheet status HUD (`LOCKED / HOLD / SEARCHING`), fingertip contact overlays, interactive demo simulator, and Web MIDI hardware support.

## Features

- **60fps Synthesia Waterfall Stage**: 1:1 horizontally aligned falling-note lanes, glowing strike line, rising particles, measure/beat grid, A–B loop shading, and color-coded hands (electric cyan left hand, emerald mint right hand).
- **Four Play Modes**: `Watch` (auto-demo), `Practice` (Wait Mode — pauses at the strike line until you press the target key(s)), `Rhythm` (real-time timing grades & streak scoring), and `Freeplay` (rising luminous bars).
- **Zero-Dependency Web Audio Piano Synth**: Polyphonic layered harmonic synthesis with hammer transient, velocity-mapped filter, sustain, reverb bus, and selectable timbres (`Grand`, `Warm`, `Bright`).
- **Ergonomic Input**: Click/touch glissando on the keyboard, full 25-key 2-row PC keyboard mapping (`Z–M` / `S–J` for `F3–E4`, `T–]` / `6–-` for `F4–F5`; `Space` Play/Pause, `R` Restart), Web MIDI, and Paper-Cam WebSocket input.

## Running Locally

```bash
cd web
npm install
npm run dev
```

Open `http://localhost:5173` in a modern desktop browser.

### Scripts

- `npm run dev` — Start Vite development server
- `npm run typecheck` — Run strict TypeScript checking (`tsc --noEmit`)
- `npm run build` — Typecheck and create production bundle in `web/dist`
- `npm run preview` — Preview production build locally

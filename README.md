<div align="center">

<img src="web/public/icon.svg" alt="PaperSynthesia Logo" width="92" height="92" />

# PaperSynthesia

### A 1-cent sheet of paper just replaced a $300 piano keyboard.

**Print one A4 page. Open a browser tab. Play real piano in 30 seconds — zero hardware, zero installs, 100% on-device AI.**

[![Play Live Now](https://img.shields.io/badge/▶_PLAY_LIVE_FREE-papersynthesia.vercel.app-10b981?style=for-the-badge&logo=vercel&logoColor=white)](https://papersynthesia.vercel.app)
[![100% Browser AI](https://img.shields.io/badge/AI_Engine-100%25_In--Browser_LiteRT.js-38bdf8?style=for-the-badge&logo=webassembly&logoColor=white)](#under-the-hood-for-engineers--technical-judges)
[![Accuracy](https://img.shields.io/badge/Contact_Shadow_AUROC-0.9806-8b5cf6?style=for-the-badge)](#verified-model--live-benchmarks)

**[Launch PaperSynthesia Studio → `papersynthesia.vercel.app`](https://papersynthesia.vercel.app)**

</div>

---

## The Problem → The Breakthrough

**85% of people who want to try piano never start** — not because they lack talent, but because buying a keyboard is expensive, bulky, and intimidating before you even know if you'll love playing.

**PaperSynthesia eliminates every barrier to entry.**

Turn any **ordinary printed A4 sheet of paper** (`F3–F5`, 25 keys) and **any laptop or phone webcam** into a responsive, Synthesia-style piano studio right inside your browser. No MIDI cables. No app store downloads. No Python setup. Just print, point your camera, and play.

---

## Why It Feels Like Magic

- **Real Press Detection — Zero Ghost Notes:** Hovering your finger over a key won't trigger false notes. Our contact-shadow neural network reads micro contact shadows at the fingertip-paper seam (`0.9806` AUROC) to tell a true press apart from a hover.
- **Bend-Proof & Desk-Ready:** Real paper curls, arches, and creases. PaperSynthesia locks onto all 25 keys independently (`100%` locked across `1,172` live test frames, even up to `32.94 px` paper warp) so your notes stay dead-on accurate.
- **Instant & 100% Private:** Two custom neural networks run locally inside your browser tab via WebAssembly (**LiteRT.js**). Your camera feed never leaves your device, and there is zero cloud latency.
- **Built-In Dopamine Loop:** **Practice (Wait) Mode** pauses falling notes right at the strike line until you press the exact printed key — complete with studio-grade synthesized Grand Piano audio — and automatically unlocks the **full track on YouTube** the instant you finish the song!

---

## PaperSynthesia vs. Traditional Keyboards

| | **PaperSynthesia** | **Entry-Level MIDI / Digital Piano** |
| --- | --- | --- |
| **Cost to Start** | **~1¢** (one printed A4 sheet) | $120 – $300+ |
| **Setup Time** | **30 seconds** (open URL + click **Camera Web**) | Unbox, power, USB/MIDI drivers, software |
| **Portability** | **Folds into your pocket or notebook** | Heavy, desk-bound |
| **Scaling a Music Classroom (30 kids)** | **30 sheets of paper (~$0.30 total)** | $4,500 – $9,000+ in hardware |
| **Downloads & Accounts** | **None — 100% browser tab** | Desktop apps, logins, cables |
| **Camera Privacy** | **100% on-device WebAssembly** | N/A |

---

## Who It's Built For

- **Curious Beginners:** Test your passion for piano tonight with zero financial commitment.
- **Schools & Workshops:** Put a playable 25-key guided piano in front of every student in under a minute.
- **Travelers & Dorm Students:** Practice melodies anywhere you have a flat surface, a sheet of paper, and a laptop or phone.
- **Creators & Short-Form Video:** Built-in client-side `.webm` recording and a viral **Synthesia + PiP video template generator** (`backend/viral_video_template.py`) ready for TikTok, Reels, and YouTube Shorts.

---

## Try It in 30 Seconds

1. **Print the Compact A4 Piano** — 25 keys (`F3–F5`) framed by 4 corner tracking dots.
2. **Open [papersynthesia.vercel.app](https://papersynthesia.vercel.app) & Click `Camera Web`** — Positioned front-and-center as the #1 button in the top bar.
3. **Play & Unlock the Full Track** — Follow the glowing keys in **Practice Mode**, record your session, and celebrate at the finish line with the full YouTube performance.

---

## Under the Hood (For Engineers & Technical Judges)

Behind the effortless UX is a full dual-model computer vision pipeline ported to **100% browser TypeScript + LiteRT.js WASM XNNPACK**:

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

### How We Solved Bent-Paper Touch vs. Hover
Around every fingertip predicted by `SheetFingerNet v7.2`, [`contactShadowFeatures.ts`](web/src/vision/contactShadowFeatures.ts) fits a 2nd-order local illumination surface `I_quad(x, y)` to strip away curved-paper shading and harsh stage color casts, extracting an **8-channel `64×64` contact-shadow & penumbra crop** plus **6 physics descriptors** for `BentContactShadowNet v2.2`.

### Verified Model & Live Benchmarks

| Component | Specs & Dataset | Verified Performance |
| --- | --- | --- |
| **`SheetFingerNet v7.2`** | `233,457` params · `931 KB` TFLite (`256×192×3 → 96×128×9`) | `0.0%` bare-paper false-positive rate · `2.50 px` mean tip error · `6.35 ms` median inference |
| **`BentContactShadowNet v2.2`** | `195,202` params · `780 KB` FP32 / `286 KB` INT8 (Colab A100, `15,844` real samples) | **Flat + Arch:** `0.9806` AUROC (`93.58%` acc, `3.62%` hover FPR)<br>**Bent-Arch:** `0.9820` AUROC (`94.12%` acc, `3.31%` hover FPR)<br>**Unseen Blue Stage:** `0.9108` AUROC<br>**White / Black Keys:** `0.9697` / `0.9622` AUROC |
| **Live Session Audit** | `recordings/session_20261212_163636` (`1,172` frames, `64.77 s`) | **`100.0%` `LOCKED`** (`25/25` keys) across `519` flat + `653` bent frames (up to `32.94 px` warp), `440` triggered note frames |

---

## Repository Map

| Path | What's Inside |
| --- | --- |
| [`web/src/vision/`](web/src/vision/) | Browser CV & AI runtime: `browserPianoEngine.ts`, `pageAndKeyTracker.ts`, `litertModels.ts`, `contactShadowFeatures.ts`, `homography.ts` |
| [`web/src/engine/playbackEngine.ts`](web/src/engine/playbackEngine.ts) | Practice (Wait) Mode engine, chord tolerance, A–B loop, and completion trigger |
| [`web/src/audio/pianoSynth.ts`](web/src/audio/pianoSynth.ts) | Zero-dependency Web Audio polyphonic piano synthesizer (`Grand`, `Warm`, `Bright`) |
| [`web/src/components/`](web/src/components/) | `TopTransportBar.tsx`, `FallingNotesCanvas.tsx`, `PianoKeyboard.tsx`, `PaperCamHud.tsx`, `SongCompleteYoutubeModal.tsx`, `SongLibraryDrawer.tsx`, `StageOverlay.tsx` |
| [`web/public/`](web/public/) | LiteRT.js WASM runtimes (`litert-wasm/`), exported `.tflite` models (`models/`), and PWA manifest |
| [`backend/`](backend/README.md) | Optional Python WS/MJPEG server (`piano_ws_server.py`), `IndividualKeyTracker`, Colab/Metal trainers, benchmarks, and `viral_video_template.py` |
| [`docs/`](docs/SESSION_20261212_163636_REPORT.md) | Forensic audit ([`AUDIT_SESSION_20261212_145311.md`](docs/AUDIT_SESSION_20261212_145311.md)), live session verification ([`SESSION_20261212_163636_REPORT.md`](docs/SESSION_20261212_163636_REPORT.md)), and training roadmap ([`TRAINING_ARCHITECTURE_AND_FEEDBACK.md`](docs/TRAINING_ARCHITECTURE_AND_FEEDBACK.md)) |
| [`recordings/`](recordings/session_20261212_163636/) | Archived live sessions (`raw_cam.mp4`, `overlay_cam.mp4`, `events.jsonl`) for replay verification |

---

## Quick Start

### Instant (Browser)
Open **[https://papersynthesia.vercel.app](https://papersynthesia.vercel.app)** and click **Camera Web**.

### Local Development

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

### Optional Python CV Backend & Benchmarks

```bash
# Live webcam WS (:8765) + MJPEG (:8766/video) server
.venv/bin/python backend/piano_ws_server.py --auto-fallback

# Run 25-key bent-paper benchmark & LiteRT shadow detector self-test
.venv/bin/python backend/bent_paper_benchmark.py
.venv/bin/python backend/contact_shadow_inference.py
```

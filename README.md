<div align="center">

<img src="web/public/icon.svg" alt="PaperSynthesia Logo" width="92" height="92" />

# PaperSynthesia

### Ad on the outside. Playable piano on the inside.

**Turn any folded print ad, flyer, notebook cover, or album insert into an interactive 25-key piano — zero electronics, zero app installs, 100% in your browser.**

[![Play Live Now](https://img.shields.io/badge/▶_TRY_LIVE_STUDIO-papersynthesia.vercel.app-10b981?style=for-the-badge&logo=vercel&logoColor=white)](https://papersynthesia.vercel.app)
[![100% Browser AI](https://img.shields.io/badge/AI_Engine-100%25_Browser_LiteRT.js_WASM-38bdf8?style=for-the-badge&logo=webassembly&logoColor=white)](#under-the-hood-technical-architecture--verified-benchmarks)
[![Bent-Paper AUROC](https://img.shields.io/badge/Bent_Paper_AUROC-0.9946-8b5cf6?style=for-the-badge)](#verified-model--live-benchmarks)

**[Launch PaperSynthesia Live → `papersynthesia.vercel.app`](https://papersynthesia.vercel.app)**

</div>

---

## The Big Idea: Piano Inside, Ad Outside

Print ads and promo flyers usually get glanced at for two seconds and tossed in the bin. **PaperSynthesia flips physical print media into an interactive musical experience:**

- **Outside Cover (Exterior):** A full-bleed brand campaign, artist release, product launch, or sponsored notebook cover with a QR code: *"Open inside & play the hook!"*
- **Inside Spread (Interior):** A compact A4 **25-key playable piano (`F3–F5`)** printed with ordinary ink alongside 4 corner tracking dots. Unfold it on any desk, point your laptop or phone camera, and tap **Camera Web**.
- **The Conversion Payoff:** The user plays the brand's jingle or the artist's chorus note-by-note in **Practice (Wait) Mode** — and the moment they finish the last note, the browser **automatically launches the full music video or campaign on YouTube** (featured live demo: *O să strig în gura mare* → unlocks the full YouTube track).

```mermaid
flowchart LR
    EXT["Outside Cover: Brand / Artist Ad + QR"] --> INT["Unfold Cover: 25-Key Piano Inside (F3-F5)"]
    INT --> CAM["Tap Camera Web (100% Browser AI, Zero Installs)"]
    CAM --> PLAY["Play Jingle / Chorus in Practice Mode"]
    PLAY --> YT["Auto-Launch Full Video / Campaign on YouTube"]
    YT --> SHARE["Record & Share Viral Clip (.webm / PiP)"]
```

---

## Why This Format Wins

### 1. From Disposable Flyer to Keepsake Instrument
Nobody keeps a paper ad — **everybody keeps an instrument**. Placing the ad on the outside and the piano on the inside turns passive print spend into minutes of active hands-on brand engagement.

### 2. Zero Chips, Zero Batteries, Infinite Print Scale
No NFC tags, no capacitive foil, no speakers, no cables. Just **standard ink on folded paper**. Because all computer vision and audio synthesis run **100% client-side in WebAssembly**, serving 10 users or 100,000 printed covers adds virtually zero backend compute cost.

### 3. Engineered Specifically for Folded & Creased Paper
When you open a folded cover or booklet on a desk, **the paper never lies flat** — it always has a center crease, arch, or edge curl. That's the exact reason we built our **25-key deformable mesh tracker** and **`BentContactShadowNet v3.1`** (`0.9946` AUROC on bent/arched sheets), keeping every key locked and separating real finger presses from hovers even across folded paper.

### 4. Built-In Viral Content Loop
Every cover invites people to film themselves playing a trending melody on a piece of paper. The web app includes one-click **client-side `.webm` video recording**, and the repo ships [`backend/viral_video_template.py`](backend/viral_video_template.py) to export split-screen **Synthesia + PiP** clips ready for TikTok, Reels, and Shorts.

---

## High-Intent Campaigns Across Verticals

| Campaign Type | Outside Cover (Exterior) | Inside Spread (Interior) | Finish-Line Reward |
| --- | --- | --- | --- |
| **Music Artists & Labels** | Single / album artwork + *"Play the chorus to unlock the video"* | 25-key piano aligned to the song's hook | Auto-plays the full official music video on YouTube |
| **Brands & Agencies** | Full-page brand visual + QR code | Interactive brand jingle in Practice Mode | Launches campaign film, promo code, or YouTube spot |
| **Sponsored Notebooks & Magazines** | Sponsor ad on the outer cover subsidizes printing | Free practice piano inside every copy | Turn every student notebook into a music studio |
| **Cafés, Festivals & Events** | Event poster / table tent exterior | Unfoldable mini-piano for guests | Shareable recorded clip + event aftermovie unlock |

---

## Traditional Print Ad vs. PaperSynthesia Cover

| | **Traditional Folded Flyer / Cover** | **PaperSynthesia Playable Cover** |
| --- | --- | --- |
| **Interaction** | Passive glance (1–2 seconds) | Active hands-on play (30–90+ seconds) |
| **Retention** | Thrown away immediately | Kept on desks, shared with friends |
| **Fold & Crease Resilience** | N/A | Tracks all 25 keys across arches, curls & creases |
| **Hardware / Electronics** | None | **None** — ordinary ink + any browser webcam |
| **Digital Conversion** | Static QR link (rarely scanned) | Gamified Practice Mode → automatic YouTube launch |
| **Privacy** | N/A | **100% on-device AI** (video never leaves the tab) |

---

## Experience It Live in 30 Seconds

1. **Print or open the compact A4 piano spread** (`F3–F5`, 25 keys + 4 corner fiducial dots).
2. **Open [papersynthesia.vercel.app](https://papersynthesia.vercel.app)** and click **`Camera Web`** (the first button in the top bar).
3. **Play the guided notes in Practice Mode** — the falling notes wait for your fingers on paper, then celebrate completion by playing the full song on YouTube (`SScnajQ3b8g`).

---

## Under the Hood: Technical Architecture & Verified Benchmarks

Behind the print-ad experience runs a dual-neural-network vision pipeline ported to **100% browser TypeScript + LiteRT.js (`@litertjs/core`, WASM XNNPACK)**:

```mermaid
flowchart LR
    CAM["Webcam Stream (getUserMedia, ~30 FPS)"] --> PAGE["ClientPageTracker (4-Dot Homography + Key-Lock)"]
    PAGE --> KEYS["ClientIndividualKeyTracker (25-Key Bent-Paper Mesh)"]
    PAGE --> RECT["Perspective Rectification (256x192x3 RGB)"]
    RECT --> SFN["SheetFingerNet v7.2 (LiteRT WASM -> 96x128x9 Grid)"]
    KEYS --> CROP["Physics Shadow Crop (64x64x8 + 6 Scalars)"]
    SFN --> CROP
    CROP --> SHADOW["BentContactShadowNet v3.1 (LiteRT WASM -> Contact Prob)"]
    KEYS --> HIT["Individual Key Hit-Test (mapPointPx)"]
    SFN --> HIT
    SHADOW --> ENGINE["Practice PlaybackEngine + WebPianoSynth"]
    HIT --> ENGINE
    ENGINE --> REWARD["SongCompleteYoutubeModal (Full Track Reward)"]
```

### Solving Folded-Paper Touch vs. Hover
Around every fingertip predicted by `SheetFingerNet v7.2`, [`contactShadowFeatures.ts`](web/src/vision/contactShadowFeatures.ts) fits a 2nd-order local illumination surface `I_quad(x, y)` to factor out folded-paper shading gradients and stage lighting casts, producing an **8-channel `64×64` contact-shadow crop** plus **6 physics descriptors** for **`BentContactShadowNet v3.1`** (multi-scale SE attention + physics-guided FiLM conditioning).

### Verified Model & Live Benchmarks

| Component | Specs & Dataset | Verified Performance |
| --- | --- | --- |
| **`SheetFingerNet v7.2`** | `233,457` params · `931 KB` TFLite (`256×192×3 → 96×128×9`, `soft_3x3_decode`) | `0.0%` bare-paper false-positive rate · `2.50 px` mean tip error · `6.35 ms` median inference |
| **`BentContactShadowNet v3.1`** | `314,626` params · `1.22 MB` FP32 / `482 KB` INT8 (Colab A100, `14,302` real samples) | **Flat + Arch:** `0.9948` AUROC (`96.91%` acc, `1.90%` hover FPR)<br>**Bent-Arch:** `0.9946` AUROC (`96.67%` acc, `1.96%` hover FPR)<br>**Unseen Blue Stage:** `0.9148` AUROC (`0.8063` F1, `3.97%` hover FPR)<br>**White / Black Keys:** `0.9832` / `0.9518` AUROC |
| **Live Session Audit** | [`recordings/session_20261212_163636`](recordings/session_20261212_163636/) (`1,172` frames, `64.77 s`) | **`100.0%` `LOCKED`** (`25/25` keys) across `519` flat + `653` bent frames (up to `32.94 px` warp), `440` triggered note frames |

---

## Repository Map

| Path | Description |
| --- | --- |
| [`web/src/vision/`](web/src/vision/) | 100% browser CV & LiteRT.js pipeline (`browserPianoEngine.ts`, `pageAndKeyTracker.ts`, `litertModels.ts`, `contactShadowFeatures.ts`, `homography.ts`) |
| [`web/src/engine/playbackEngine.ts`](web/src/engine/playbackEngine.ts) | Practice (Wait) Mode engine, chord tolerance, A–B loop, and completion trigger |
| [`web/src/audio/pianoSynth.ts`](web/src/audio/pianoSynth.ts) | Zero-dependency Web Audio polyphonic piano synthesizer (`Grand`, `Warm`, `Bright`) |
| [`web/src/components/`](web/src/components/) | `TopTransportBar.tsx`, `FallingNotesCanvas.tsx`, `PianoKeyboard.tsx`, `PaperCamHud.tsx`, `SongCompleteYoutubeModal.tsx`, `SongLibraryDrawer.tsx`, `StageOverlay.tsx` |
| [`web/public/`](web/public/) | LiteRT.js WASM runtimes (`litert-wasm/`), exported `.tflite` models (`models/`), and PWA manifest |
| [`backend/`](backend/README.md) | Optional Python WS/MJPEG server (`piano_ws_server.py`), `IndividualKeyTracker`, Colab/Metal trainers, benchmarks, and [`viral_video_template.py`](backend/viral_video_template.py) |
| [`docs/`](docs/SESSION_20261212_163636_REPORT.md) | Forensic audit ([`AUDIT_SESSION_20261212_145311.md`](docs/AUDIT_SESSION_20261212_145311.md)), live session verification ([`SESSION_20261212_163636_REPORT.md`](docs/SESSION_20261212_163636_REPORT.md)), and training notes ([`TRAINING_ARCHITECTURE_AND_FEEDBACK.md`](docs/TRAINING_ARCHITECTURE_AND_FEEDBACK.md)) |
| [`recordings/`](recordings/session_20261212_163636/) | Archived multi-lighting and live demo sessions (`raw_cam.mp4`, `overlay_cam.mp4`, `events.jsonl`) |

---

## Quick Start

### Instant (Browser)
Open **[https://papersynthesia.vercel.app](https://papersynthesia.vercel.app)** and click **Camera Web**.

### Local Web Studio (`web/`)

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

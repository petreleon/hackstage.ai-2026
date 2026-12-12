# Paper Piano Live Camera + Per-Key Bent-Sheet + Contact-Shadow Backend

Real-time Python computer vision, Apple M4 Metal-trained contact-shadow detection, and transport server bridging `HACKA_2`'s webcam / 4-dot `PageTracker` / `HandPianoTracker` + LiteRT engine, `IndividualKeyTracker` (independent 25-key bent-paper polygon tracking), and `BentContactShadowDetector` into the Synthesia web UI (`../web`).

## Architecture

- **`ws_transport.py`**: Zero-dependency stdlib `asyncio` server exposing:
  - **WebSocket (`ws://0.0.0.0:8765`)**: Full RFC 6455 handshake, frame unmasking, fragmented frames, Ping/Pong, Close handling, concurrent multi-client JSON broadcast (`note_on`, `note_off`, `status` @ ~18 Hz), and bidirectional JSON commands.
  - **HTTP (`http://0.0.0.0:8766`)**:
    - `GET /video` — Live `multipart/x-mixed-replace` MJPEG stream (~20–30 FPS, CORS enabled).
    - `GET /frame.jpg` — Latest single JPEG snapshot.
    - `GET /health` — Live JSON telemetry (`ok`, `fps`, `state`, `keysLocked`, `bendRmsPx`, `bendMaxPx`, `isBent`, `sourceMode`, `bendSim`, `contactMode`, `shadowModel`, `shadowModelLoaded`, `shadowLatencyMs`, `recording`, `recordingDurationSec`, `recordingFrames`, `recordingDir`, `lastRecordingDir`, `wsClients`).
    - `POST /record/start` & `POST /record/stop` — Start/stop dual-stream MP4 (`raw_cam.mp4` + `overlay_cam.mp4`) and `events.jsonl` session recording.
- **`individual_key_tracker.py`**: Independent per-key detector & deformable mesh tracker for all 25 F3–F5 keys on flat, arched, creased, or wavy A4 paper.
- **`contact_shadow_features.py`**: Curved 2nd-order local paper surface illumination (`I_quad(x, y)`) normalizer & 8-channel contact-shadow penumbra feature extractor (`< 0.3 ms/finger`).
- **`train_contact_shadow_metal.py`**: Apple M4 Metal GPU (`tensorflow==2.18.0` + `tensorflow-metal==1.2.0`) trainer for `BentContactShadowNet` (dual-head `contact_logit` + `shadow_mask`, exports FP32 & INT8 LiteRT models to `backend/models/`).
- **`contact_shadow_inference.py`**: Fast CPU `ai_edge_litert` runtime detector (`BentContactShadowDetector`, `~0.46 ms/finger`) with built-in flat + bent-arch self-test.
- **`piano_ws_server.py`**: Dedicated capture/CV thread that runs `HACKA_2` + `IndividualKeyTracker` + `BentContactShadowDetector`, overrides pressed-key assignment with exact bent-key polygons (`map_point_px`), blends curved-sheet contact-shadow probability (`--contact-mode hybrid`), streams MJPEG frames, and handles live UI commands.
- **`bent_paper_benchmark.py`**: Standalone synthetic + real-recording bent-paper accuracy & latency benchmark (also exports `apply_paper_bend_warp` for live `--simulate-bend` testing).

## Quick Launch Commands

Uses the project virtual environment (`/Users/teoteo/Desktop/Hacka_final/hackstage.ai-2026/.venv/bin/python` with `ai_edge_litert`, `mediapipe`, `cv2`, and Apple M4 Metal `tensorflow==2.18.0`):

### 1. Live Webcam Mode (Default — Hybrid Contact-Shadow + HACKA_2)
```bash
/Users/teoteo/Desktop/Hacka_final/hackstage.ai-2026/.venv/bin/python backend/piano_ws_server.py
```
Add `--auto-fallback` to automatically fall back to the demo recording if no webcam is available:
```bash
/Users/teoteo/Desktop/Hacka_final/hackstage.ai-2026/.venv/bin/python backend/piano_ws_server.py --auto-fallback
```

### 2. Demo Recording + Live Bent-Paper Simulation (`arch | crease | wave | none`)
```bash
/Users/teoteo/Desktop/Hacka_final/hackstage.ai-2026/.venv/bin/python backend/piano_ws_server.py \
  --demo-recording \
  --simulate-bend arch
```

### 3. Contact-Shadow Self-Test & Bent-Paper Accuracy Benchmark
```bash
/Users/teoteo/Desktop/Hacka_final/hackstage.ai-2026/.venv/bin/python backend/contact_shadow_inference.py
/Users/teoteo/Desktop/Hacka_final/hackstage.ai-2026/.venv/bin/python backend/bent_paper_benchmark.py
```

### 4. Retrain `BentContactShadowNet` on Apple M4 Metal GPU
```bash
/Users/teoteo/Desktop/Hacka_final/hackstage.ai-2026/.venv/bin/python backend/train_contact_shadow_metal.py
```

## CLI Options (`piano_ws_server.py`)

| Flag | Default | Description |
| --- | --- | --- |
| `--hacka2-dir` | `/Users/teoteo/Desktop/HACKA_2` | Path to `HACKA_2` engine & recordings |
| `--camera` | `0` | Live webcam index |
| `--video` | `None` | Optional MP4/AVI file (loops seamlessly) |
| `--demo-recording` | `False` | Shortcut to `HACKA_2/recordings/session_20261202_1815/raw_cam.mp4` |
| `--auto-fallback` | `False` | Fall back to demo recording if webcam cannot open |
| `--simulate-bend` | `none` | Live synthetic bend warp: `none`, `arch`, `crease`, `wave` |
| `--contact-mode` | `hybrid` | Contact detection mode: `hybrid`, `shadow`, or `hacka2` |
| `--shadow-model` | `None` | Optional custom `.tflite` path (default: `backend/models/bent_contact_shadow.tflite`) |
| `--shadow-int8` | `False` | Use INT8 quantized `bent_contact_shadow_int8.tflite` |
| `--recordings-dir` | `recordings/` | Output directory for recorded sessions (`raw_cam.mp4`, `overlay_cam.mp4`, `events.jsonl`) |
| `--ws-port` | `8765` | WebSocket server port |
| `--http-port` | `8766` | HTTP MJPEG/snapshot/health server port |
| `--draw-overlay` | `False` | Bake OpenCV key polygons into MJPEG frames |
| `--no-hand-tracker` | `False` | Skip MediaPipe/LiteRT hand tracking for fast per-key testing |
| `--hand-backend` | `hybrid` | HACKA_2 backend (`hybrid`, `sheet`, `mediapipe`) |

## WebSocket Commands (UI -> Backend)

```json
{"type": "command", "action": "set_dark_boost", "value": true}
{"type": "command", "action": "reset_keys"}
{"type": "command", "action": "calibrate_c4"}
{"type": "command", "action": "set_bend_sim", "value": "arch"}
{"type": "command", "action": "set_source", "value": "camera"}
{"type": "command", "action": "start_recording"}
{"type": "command", "action": "stop_recording"}
```
(`set_source` accepts `"camera"` or `"recording"` / `"video"`.)

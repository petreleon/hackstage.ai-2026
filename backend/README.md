# Paper Piano Live Camera + Per-Key Bent-Sheet Backend

Real-time Python computer vision and transport server bridging `HACKA_2`'s webcam / 4-dot `PageTracker` / `HandPianoTracker` + LiteRT contact engine and `IndividualKeyTracker` (independent 25-key bent-paper polygon tracking) into the Synthesia web UI (`../web`).

## Architecture

- **`ws_transport.py`**: Zero-dependency stdlib `asyncio` server exposing:
  - **WebSocket (`ws://0.0.0.0:8765`)**: Full RFC 6455 handshake, frame unmasking, fragmented frames, Ping/Pong, Close handling, concurrent multi-client JSON broadcast (`note_on`, `note_off`, `status` @ ~18 Hz), and bidirectional JSON commands.
  - **HTTP (`http://0.0.0.0:8766`)**:
    - `GET /video` — Live `multipart/x-mixed-replace` MJPEG stream (~20–30 FPS, CORS enabled).
    - `GET /frame.jpg` — Latest single JPEG snapshot.
    - `GET /health` — Live JSON telemetry (`ok`, `fps`, `state`, `keysLocked`, `bendRmsPx`, `bendMaxPx`, `isBent`, `sourceMode`, `bendSim`, `wsClients`).
- **`individual_key_tracker.py`**: Independent per-key detector & deformable mesh tracker for all 25 F3–F5 keys on flat, arched, creased, or wavy A4 paper.
- **`piano_ws_server.py`**: Dedicated capture/CV thread that runs `HACKA_2` + `IndividualKeyTracker`, overrides pressed-key assignment with exact bent-key polygons (`map_point_px`), streams MJPEG frames, and handles live UI commands.
- **`bent_paper_benchmark.py`**: Standalone synthetic + real-recording bent-paper accuracy & latency benchmark (also exports `apply_paper_bend_warp` for live `--simulate-bend` testing).

## Quick Launch Commands

Uses the existing `HACKA_2` virtual environment (`/Users/teoteo/Desktop/HACKA_2/.venv/bin/python`):

### 1. Live Webcam Mode (Default)
```bash
/Users/teoteo/Desktop/HACKA_2/.venv/bin/python backend/piano_ws_server.py
```
Add `--auto-fallback` to automatically fall back to the demo recording if no webcam is available:
```bash
/Users/teoteo/Desktop/HACKA_2/.venv/bin/python backend/piano_ws_server.py --auto-fallback
```

### 2. Demo Recording + Live Bent-Paper Simulation (`arch | crease | wave | none`)
```bash
/Users/teoteo/Desktop/HACKA_2/.venv/bin/python backend/piano_ws_server.py --demo-recording --simulate-bend arch
```

### 3. Custom Video Replay / Fast Key-Only Mode
```bash
/Users/teoteo/Desktop/HACKA_2/.venv/bin/python backend/piano_ws_server.py \
  --video /path/to/recording.mp4 \
  --simulate-bend crease \
  --no-hand-tracker
```

### 4. Run Bent-Paper Accuracy Benchmark
```bash
/Users/teoteo/Desktop/HACKA_2/.venv/bin/python backend/bent_paper_benchmark.py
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
```
(`set_source` accepts `"camera"` or `"recording"` / `"video"`.)

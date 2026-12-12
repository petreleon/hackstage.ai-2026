"""Zero-dependency stdlib asyncio WebSocket (RFC 6455) + HTTP MJPEG/Status server.

Runs two lightweight TCP servers on one asyncio event loop:
  1. WebSocket server (default ws://0.0.0.0:8765) for real-time note_on/note_off
     events, status telemetry (with 25 individual bent-key polygons), and
     bidirectional JSON control commands from the web UI.
  2. HTTP server (default http://0.0.0.0:8766) exposing:
       - GET /video     -> multipart/x-mixed-replace MJPEG live camera stream
       - GET /frame.jpg -> latest single JPEG frame snapshot
       - GET /health    -> JSON telemetry & liveness snapshot

Designed for thread-safe frame/message ingestion from a dedicated OpenCV/CV
worker thread without ever blocking the asyncio network loop.
"""

from __future__ import annotations

import asyncio
import base64
from collections import deque
import hashlib
import json
import struct
import threading
import time
from typing import Any, Callable, Deque, Dict, Optional, Set
from urllib.parse import urlsplit

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_MAX_WS_PAYLOAD_BYTES = 4 * 1024 * 1024  # 4 MiB safety cap

CommandCallback = Callable[[Dict[str, Any]], None]
HealthProvider = Callable[[], Dict[str, Any]]
ShutdownCallback = Callable[[], None]


def _build_ws_frame(opcode: int, payload: bytes, *, fin: bool = True) -> bytes:
    """Encode an unmasked RFC 6455 server->client WebSocket frame."""
    b0 = (0x80 if fin else 0x00) | (opcode & 0x0F)
    length = len(payload)
    if length < 126:
        header = bytes((b0, length))
    elif length < 65536:
        header = struct.pack("!BBH", b0, 126, length)
    else:
        header = struct.pack("!BBQ", b0, 127, length)
    return header + payload


def _unmask_payload(data: bytes, mask_key: bytes) -> bytes:
    """Fast RFC 6455 client payload unmasking."""
    n = len(data)
    if n == 0:
        return b""
    m0, m1, m2, m3 = mask_key[0], mask_key[1], mask_key[2], mask_key[3]
    buf = bytearray(data)
    # Unroll 4 bytes at a time via slices or simple index loop (commands are small)
    for i in range(n):
        rem = i & 3
        if rem == 0:
            buf[i] ^= m0
        elif rem == 1:
            buf[i] ^= m1
        elif rem == 2:
            buf[i] ^= m2
        else:
            buf[i] ^= m3
    return bytes(buf)


def _compute_ws_accept(sec_key: str) -> str:
    digest = hashlib.sha1((sec_key.strip() + _WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


async def _read_http_request(
    reader: asyncio.StreamReader,
    *,
    timeout: float = 10.0,
) -> Optional[tuple[str, str, str, Dict[str, str]]]:
    """Read HTTP/1.x request line and headers. Returns (method, target, version, headers_lower)."""
    try:
        raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=timeout)
    except (
        asyncio.IncompleteReadError,
        asyncio.LimitOverrunError,
        asyncio.TimeoutError,
        ConnectionError,
    ):
        return None

    try:
        text = raw_head.decode("iso-8859-1")
    except UnicodeDecodeError:
        return None

    lines = text.split("\r\n")
    if not lines or not lines[0]:
        return None

    parts = lines[0].split(" ", 2)
    if len(parts) < 2:
        return None
    method = parts[0].upper()
    target = parts[1]
    version = parts[2] if len(parts) == 3 else "HTTP/1.1"

    headers: Dict[str, str] = {}
    for line in lines[1:]:
        if not line:
            continue
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return method, target, version, headers


class _WSClient:
    """Per-connection WebSocket outbound queue so one slow peer never stalls others."""

    def __init__(self, writer: asyncio.StreamWriter, peer: Any, max_queue: int = 48) -> None:
        self.writer = writer
        self.peer = peer
        self.closed = False
        self._closing = False
        self._max_queue = max(8, int(max_queue))
        self._deque: Deque[tuple[bool, bytes]] = deque()
        self._wake = asyncio.Event()
        self._writer_task: Optional[asyncio.Task[None]] = None

    def start(self) -> None:
        self._writer_task = asyncio.create_task(self._send_loop())

    def enqueue_frame(self, frame_bytes: bytes, *, droppable: bool = False) -> None:
        if self.closed or self._closing:
            return
        if len(self._deque) >= self._max_queue:
            # Prefer evicting the oldest droppable frame so high-priority note_on/note_off survive
            evicted = False
            for idx, (is_drop, _) in enumerate(self._deque):
                if is_drop:
                    del self._deque[idx]
                    evicted = True
                    break
            if not evicted:
                if droppable:
                    return
                self._deque.popleft()
        self._deque.append((droppable, frame_bytes))
        self._wake.set()

    async def _send_loop(self) -> None:
        try:
            while not self.closed:
                while self._deque:
                    _, frame_bytes = self._deque.popleft()
                    if self.closed:
                        break
                    self.writer.write(frame_bytes)
                    await self.writer.drain()
                if self._closing:
                    break
                self._wake.clear()
                if not self._deque and not self._closing and not self.closed:
                    await self._wake.wait()
        except (ConnectionError, OSError, asyncio.CancelledError):
            pass
        finally:
            self.closed = True

    async def flush_and_close(
        self, final_frame: Optional[bytes] = None, *, timeout: float = 0.25
    ) -> None:
        """Flush pending frames (plus an optional final close frame) via _send_loop, then close."""
        if not self.closed and not self._closing:
            self._closing = True
            if final_frame is not None:
                self._deque.append((False, final_frame))
            self._wake.set()
            if self._writer_task is not None and not self._writer_task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(self._writer_task), timeout=timeout)
                except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                    pass
        await self.close()

    async def close(self) -> None:
        if not self.closed:
            self.closed = True
        self._closing = True
        self._wake.set()
        if self._writer_task is not None and not self._writer_task.done():
            self._writer_task.cancel()
            try:
                await self._writer_task
            except (asyncio.CancelledError, Exception):
                pass
        try:
            self.writer.close()
            await self.writer.wait_closed()
        except Exception:
            pass


class RealtimeTransportServer:
    """Combined RFC 6455 WebSocket + HTTP MJPEG/Snapshot/Health server."""

    def __init__(
        self,
        *,
        host: str = "0.0.0.0",
        ws_port: int = 8765,
        http_port: int = 8766,
        on_command: Optional[CommandCallback] = None,
        health_provider: Optional[HealthProvider] = None,
        on_shutdown: Optional[ShutdownCallback] = None,
    ) -> None:
        self.host = host
        self.ws_port = int(ws_port)
        self.http_port = int(http_port)
        self._on_command = on_command
        self._health_provider = health_provider
        self._on_shutdown = on_shutdown

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._ws_server: Optional[asyncio.AbstractServer] = None
        self._http_server: Optional[asyncio.AbstractServer] = None
        self._clients: Set[_WSClient] = set()
        self._mjpeg_writers: Set[asyncio.StreamWriter] = set()
        self._stopping: bool = False

        # Thread-safe latest JPEG frame & cached status/health
        self._frame_lock = threading.Lock()
        self._latest_jpeg: Optional[bytes] = None
        self._latest_frame_seq: int = 0
        self._frame_event: Optional[asyncio.Event] = None

        self._latest_status_frame: Optional[bytes] = None
        self._health_lock = threading.Lock()
        self._health_state: Dict[str, Any] = {
            "ok": True,
            "fps": 0,
            "state": "SEARCHING",
            "keysLocked": 0,
            "totalKeys": 25,
            "bendRmsPx": 0.0,
            "bendMaxPx": 0.0,
            "isBent": False,
            "sourceMode": "camera",
            "bendSim": "none",
        }

    @property
    def client_count(self) -> int:
        return len(self._clients)

    async def start(self) -> None:
        """Bind and start both WebSocket and HTTP asyncio TCP servers."""
        self._loop = asyncio.get_running_loop()
        self._frame_event = asyncio.Event()

        self._ws_server = await asyncio.start_server(
            self._handle_ws_connection,
            host=self.host,
            port=self.ws_port,
            reuse_address=True,
        )
        self._http_server = await asyncio.start_server(
            self._handle_http_connection,
            host=self.host,
            port=self.http_port,
            reuse_address=True,
        )

    async def stop(self) -> None:
        """Gracefully close all clients, MJPEG streams, and shut down both servers."""
        self._stopping = True
        if self._frame_event is not None:
            self._frame_event.set()

        clients = list(self._clients)
        self._clients.clear()
        close_frame = _build_ws_frame(0x8, struct.pack("!H", 1001))
        for client in clients:
            await client.flush_and_close(close_frame, timeout=0.15)

        mjpeg_writers = list(self._mjpeg_writers)
        self._mjpeg_writers.clear()
        for w in mjpeg_writers:
            try:
                w.close()
            except Exception:
                pass

        if self._ws_server is not None:
            self._ws_server.close()
            try:
                await asyncio.wait_for(self._ws_server.wait_closed(), timeout=1.0)
            except Exception:
                pass
            self._ws_server = None

        if self._http_server is not None:
            self._http_server.close()
            try:
                await asyncio.wait_for(self._http_server.wait_closed(), timeout=1.0)
            except Exception:
                pass
            self._http_server = None

    # ------------------------------------------------------------------
    # Thread-safe producers called from the OpenCV/CV capture thread
    # ------------------------------------------------------------------

    def update_health(self, data: Dict[str, Any]) -> None:
        with self._health_lock:
            self._health_state.update(data)

    def set_jpeg_frame_threadsafe(self, jpeg_bytes: bytes) -> None:
        """Publish the newest JPEG frame for /video MJPEG and /frame.jpg."""
        with self._frame_lock:
            self._latest_jpeg = jpeg_bytes
            self._latest_frame_seq += 1
        loop = self._loop
        if loop is not None and not self._stopping and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(self._notify_new_frame)
            except RuntimeError:
                pass

    def _notify_new_frame(self) -> None:
        ev = self._frame_event
        if ev is not None:
            ev.set()
            ev.clear()

    def broadcast_json_threadsafe(
        self,
        payload: Dict[str, Any],
        *,
        droppable: bool = False,
        cache_as_status: bool = False,
    ) -> None:
        """Serialize JSON and broadcast to all connected WebSocket clients."""
        text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
        frame_bytes = _build_ws_frame(0x1, text.encode("utf-8"))
        loop = self._loop
        if loop is not None and not self._stopping and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(
                    self._broadcast_frame_bytes,
                    frame_bytes,
                    droppable,
                    cache_as_status,
                )
            except RuntimeError:
                pass

    def _broadcast_frame_bytes(
        self,
        frame_bytes: bytes,
        droppable: bool,
        cache_as_status: bool,
    ) -> None:
        if cache_as_status:
            self._latest_status_frame = frame_bytes
        if not self._clients:
            return
        dead: list[_WSClient] = []
        for client in self._clients:
            if client.closed:
                dead.append(client)
            else:
                client.enqueue_frame(frame_bytes, droppable=droppable)
        for client in dead:
            self._clients.discard(client)

    # ------------------------------------------------------------------
    # RFC 6455 WebSocket server handler
    # ------------------------------------------------------------------

    async def _handle_ws_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        peer = writer.get_extra_info("peername")
        req = await _read_http_request(reader, timeout=8.0)
        if req is None:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
            return

        method, _target, _version, headers = req
        sec_key = headers.get("sec-websocket-key")
        upgrade = headers.get("upgrade", "").lower()
        if method != "GET" or not sec_key or "websocket" not in upgrade:
            body = b'{"error":"WebSocket Upgrade Required"}'
            resp = (
                "HTTP/1.1 426 Upgrade Required\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                "Content-Type: application/json\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                f"Content-Length: {len(body)}\r\n"
                "\r\n"
            ).encode("ascii") + body
            try:
                writer.write(resp)
                await writer.drain()
            except Exception:
                pass
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
            return

        accept_val = _compute_ws_accept(sec_key)
        handshake = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept_val}\r\n"
            "\r\n"
        ).encode("ascii")

        try:
            writer.write(handshake)
            await writer.drain()
        except Exception:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
            return

        client = _WSClient(writer, peer)
        client.start()
        self._clients.add(client)

        # Immediately push the most recent status snapshot so new UI clients render immediately
        if self._latest_status_frame is not None:
            client.enqueue_frame(self._latest_status_frame, droppable=True)

        frag_opcode: Optional[int] = None
        frag_chunks: list[bytes] = []
        frag_total_len = 0
        close_to_send: Optional[bytes] = None

        try:
            while not client.closed:
                hdr = await reader.readexactly(2)
                b0, b1 = hdr[0], hdr[1]
                fin = bool(b0 & 0x80)
                rsv = b0 & 0x70
                opcode = b0 & 0x0F
                masked = bool(b1 & 0x80)
                length = b1 & 0x7F

                if rsv != 0 or not masked:
                    # RFC 6455 §5.1 & §5.2: RSV bits must be 0 (no extensions) and client frames must be masked
                    close_to_send = _build_ws_frame(0x8, struct.pack("!H", 1002))
                    break

                if (opcode & 0x08) and (not fin or length > 125):
                    # RFC 6455 §5.5: control frames must not be fragmented and length <= 125
                    close_to_send = _build_ws_frame(0x8, struct.pack("!H", 1002))
                    break

                if length == 126:
                    ext = await reader.readexactly(2)
                    (length,) = struct.unpack("!H", ext)
                elif length == 127:
                    ext = await reader.readexactly(8)
                    (length,) = struct.unpack("!Q", ext)

                if length > _MAX_WS_PAYLOAD_BYTES:
                    # 1009 Message Too Big
                    close_to_send = _build_ws_frame(0x8, struct.pack("!H", 1009))
                    break

                mask_key = await reader.readexactly(4)
                payload = await reader.readexactly(length) if length > 0 else b""
                if payload:
                    payload = _unmask_payload(payload, mask_key)

                # Control frames (may be interleaved inside fragmented messages)
                if opcode == 0x8:  # Close
                    if len(payload) == 1:
                        close_to_send = _build_ws_frame(0x8, struct.pack("!H", 1002))
                    else:
                        close_payload = payload[:2] if len(payload) >= 2 else struct.pack("!H", 1000)
                        close_to_send = _build_ws_frame(0x8, close_payload)
                    break
                if opcode == 0x9:  # Ping -> Pong
                    client.enqueue_frame(_build_ws_frame(0xA, payload[:125]))
                    continue
                if opcode == 0xA:  # Pong
                    continue
                if opcode & 0x08:  # Reserved control opcodes 0xB..0xF
                    close_to_send = _build_ws_frame(0x8, struct.pack("!H", 1002))
                    break

                # Data frames (text=0x1, binary=0x2, continuation=0x0)
                if opcode in (0x1, 0x2):
                    if frag_opcode is not None:
                        # RFC 6455 §5.4: cannot start a new data frame before finishing active fragmented message
                        close_to_send = _build_ws_frame(0x8, struct.pack("!H", 1002))
                        break
                    if fin:
                        full_payload = payload
                        msg_opcode = opcode
                    else:
                        frag_opcode = opcode
                        frag_chunks = [payload]
                        frag_total_len = len(payload)
                        continue
                elif opcode == 0x0:
                    if frag_opcode is None:
                        close_to_send = _build_ws_frame(0x8, struct.pack("!H", 1002))
                        break
                    frag_total_len += len(payload)
                    if frag_total_len > _MAX_WS_PAYLOAD_BYTES:
                        close_to_send = _build_ws_frame(0x8, struct.pack("!H", 1009))
                        break
                    frag_chunks.append(payload)
                    if not fin:
                        continue
                    full_payload = b"".join(frag_chunks)
                    msg_opcode = frag_opcode
                    frag_opcode = None
                    frag_chunks = []
                    frag_total_len = 0
                else:
                    # Unknown / reserved non-control opcode -> close with 1002 Protocol Error
                    close_to_send = _build_ws_frame(0x8, struct.pack("!H", 1002))
                    break

                if msg_opcode == 0x1:
                    self._dispatch_text_message(full_payload)
        except (asyncio.IncompleteReadError, ConnectionError, OSError, asyncio.CancelledError):
            pass
        finally:
            self._clients.discard(client)
            if close_to_send is not None:
                await client.flush_and_close(close_to_send, timeout=0.2)
            else:
                await client.close()

    def _dispatch_text_message(self, payload: bytes) -> None:
        if self._on_command is None:
            return
        try:
            decoded = payload.decode("utf-8")
            obj = json.loads(decoded)
        except (UnicodeDecodeError, json.JSONDecodeError):
            return
        if isinstance(obj, dict):
            try:
                self._on_command(obj)
            except Exception as exc:
                print(f"[ws_transport] command callback error: {exc}")

    # ------------------------------------------------------------------
    # HTTP MJPEG + Snapshot + Health handler
    # ------------------------------------------------------------------

    async def _handle_http_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            req = await _read_http_request(reader, timeout=8.0)
            if req is None:
                return
            method, target, _version, _headers = req
            path = urlsplit(target).path

            if method == "OPTIONS":
                resp = (
                    "HTTP/1.1 204 No Content\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                    "Access-Control-Allow-Headers: Content-Type\r\n"
                    "Content-Length: 0\r\n"
                    "Connection: close\r\n"
                    "\r\n"
                ).encode("ascii")
                writer.write(resp)
                await writer.drain()
                return

            if method == "POST":
                if path == "/shutdown":
                    await self._send_json(writer, 200, {"ok": True, "shuttingDown": True})
                    if self._on_shutdown is not None:
                        loop = self._loop
                        if loop is not None and not loop.is_closed():
                            loop.call_later(0.05, self._on_shutdown)
                        else:
                            self._on_shutdown()
                    return

                if path == "/record/start":
                    if self._on_command is not None:
                        try:
                            self._on_command({"type": "command", "action": "start_recording"})
                        except Exception as exc:
                            await self._send_json(writer, 500, {"ok": False, "error": str(exc)})
                            return
                    await asyncio.sleep(0.06)
                    payload = self._build_health_payload()
                    payload["action"] = "start_recording"
                    await self._send_json(writer, 200, payload)
                    return

                if path == "/record/stop":
                    if self._on_command is not None:
                        try:
                            self._on_command({"type": "command", "action": "stop_recording"})
                        except Exception as exc:
                            await self._send_json(writer, 500, {"ok": False, "error": str(exc)})
                            return
                    await asyncio.sleep(0.06)
                    payload = self._build_health_payload()
                    payload["action"] = "stop_recording"
                    await self._send_json(writer, 200, payload)
                    return

                await self._send_json(writer, 404, {"error": "Not Found"})
                return

            if method not in ("GET", "HEAD"):
                await self._send_json(writer, 405, {"error": "Method Not Allowed"})
                return

            if path == "/health":
                payload = self._build_health_payload()
                await self._send_json(writer, 200, payload, head_only=(method == "HEAD"))
                return

            if path == "/frame.jpg":
                await self._handle_snapshot(writer, head_only=(method == "HEAD"))
                return

            if path in ("/video", "/video.mjpg"):
                await self._handle_mjpeg_stream(writer)
                return

            await self._send_json(
                writer,
                404,
                {
                    "error": "Not Found",
                    "endpoints": [
                        "/video",
                        "/frame.jpg",
                        "/health",
                        "POST /record/start",
                        "POST /record/stop",
                        "POST /shutdown",
                    ],
                },
            )
        except (ConnectionError, OSError, asyncio.CancelledError):
            pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    def _build_health_payload(self) -> Dict[str, Any]:
        if self._health_provider is not None:
            try:
                data = dict(self._health_provider())
                data.setdefault("ok", True)
                data["wsClients"] = self.client_count
                return data
            except Exception:
                pass
        with self._health_lock:
            data = dict(self._health_state)
        data["wsClients"] = self.client_count
        return data

    async def _send_json(
        self,
        writer: asyncio.StreamWriter,
        status_code: int,
        payload: Dict[str, Any],
        *,
        head_only: bool = False,
    ) -> None:
        reasons = {
            200: "OK",
            404: "Not Found",
            405: "Method Not Allowed",
            500: "Internal Server Error",
            503: "Service Unavailable",
        }
        reason = reasons.get(status_code, "OK")
        body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        headers = (
            f"HTTP/1.1 {status_code} {reason}\r\n"
            "Content-Type: application/json; charset=utf-8\r\n"
            "Cache-Control: no-cache, no-store, must-revalidate\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: close\r\n"
            "\r\n"
        ).encode("ascii")
        writer.write(headers)
        if not head_only:
            writer.write(body)
        await writer.drain()

    async def _wait_for_frame(self, last_seq: int, timeout: float = 1.0) -> tuple[Optional[bytes], int]:
        with self._frame_lock:
            if self._latest_jpeg is not None and self._latest_frame_seq != last_seq:
                return self._latest_jpeg, self._latest_frame_seq
        ev = self._frame_event
        if ev is not None:
            try:
                await asyncio.wait_for(ev.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                pass
        with self._frame_lock:
            return self._latest_jpeg, self._latest_frame_seq

    async def _handle_snapshot(self, writer: asyncio.StreamWriter, *, head_only: bool = False) -> None:
        jpeg, _ = await self._wait_for_frame(-1, timeout=1.0)
        if jpeg is None:
            await self._send_json(writer, 503, {"ok": False, "error": "No camera frame available yet"})
            return
        headers = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: image/jpeg\r\n"
            "Cache-Control: no-cache, no-store, must-revalidate\r\n"
            "Pragma: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            f"Content-Length: {len(jpeg)}\r\n"
            "Connection: close\r\n"
            "\r\n"
        ).encode("ascii")
        writer.write(headers)
        if not head_only:
            writer.write(jpeg)
        await writer.drain()

    async def _handle_mjpeg_stream(self, writer: asyncio.StreamWriter) -> None:
        headers = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n"
            "Cache-Control: no-cache, no-store, must-revalidate\r\n"
            "Pragma: no-cache\r\n"
            "Expires: 0\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n"
            "\r\n"
        ).encode("ascii")
        writer.write(headers)
        await writer.drain()

        last_seq = -1
        last_sent_at = 0.0
        min_frame_interval = 1.0 / 32.0  # cap MJPEG flush rate cleanly at ~30 FPS
        self._mjpeg_writers.add(writer)
        try:
            while not self._stopping:
                jpeg, seq = await self._wait_for_frame(last_seq, timeout=0.5)
                if self._stopping:
                    break
                now = time.monotonic()
                if jpeg is None:
                    continue
                if seq == last_seq and (now - last_sent_at) < 1.0:
                    continue

                elapsed = now - last_sent_at
                if elapsed < min_frame_interval and last_sent_at > 0.0:
                    await asyncio.sleep(min_frame_interval - elapsed)
                    if self._stopping:
                        break

                part_header = (
                    "--frame\r\n"
                    "Content-Type: image/jpeg\r\n"
                    f"Content-Length: {len(jpeg)}\r\n"
                    "\r\n"
                ).encode("ascii")
                writer.write(part_header)
                writer.write(jpeg)
                writer.write(b"\r\n")
                await writer.drain()
                last_seq = seq
                last_sent_at = time.monotonic()
        finally:
            self._mjpeg_writers.discard(writer)

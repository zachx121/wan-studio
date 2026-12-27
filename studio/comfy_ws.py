"""Zero-dependency RFC 6455 WebSocket listener for real-time ComfyUI progress events."""
import base64
import json
import os
import socket
import ssl
import struct
import threading
import time
import urllib.parse
from typing import Any, Callable, Dict, Optional

from .config import COMFYUI_API_URL

COMFY_CLIENT_ID = "wan-studio-server"


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("WebSocket closed by peer")
        buf.extend(chunk)
    return bytes(buf)


def _send_masked_frame(sock: socket.socket, opcode: int, payload: bytes = b"") -> None:
    mask_key = os.urandom(4)
    length = len(payload)
    header = bytearray([0x80 | (opcode & 0x0F)])
    if length < 126:
        header.append(0x80 | length)
    elif length < 65536:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", length))
    header.extend(mask_key)
    masked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
    sock.sendall(bytes(header) + masked)


def _read_frame(sock: socket.socket):
    """Read one WebSocket frame -> (fin, opcode, payload)."""
    first2 = _recv_exact(sock, 2)
    b1, b2 = first2[0], first2[1]
    fin = bool(b1 & 0x80)
    opcode = b1 & 0x0F
    masked = bool(b2 & 0x80)
    length = b2 & 0x7F
    if length == 126:
        length = struct.unpack("!H", _recv_exact(sock, 2))[0]
    elif length == 127:
        length = struct.unpack("!Q", _recv_exact(sock, 8))[0]
    mask_key = _recv_exact(sock, 4) if masked else b""
    # Guard against unexpectedly huge binary frames (>32MB)
    if length > 32 * 1024 * 1024:
        raise ValueError(f"Frame too large: {length}")
    payload = _recv_exact(sock, length) if length else b""
    if masked and payload:
        payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
    return fin, opcode, payload


class ComfyWSListener:
    """Background daemon that maintains a persistent /ws connection to ComfyUI."""

    def __init__(
        self,
        base_url: str = COMFYUI_API_URL,
        client_id: str = COMFY_CLIENT_ID,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.client_id = client_id
        self.on_event = on_event
        self._thread: Optional[threading.Thread] = None
        self._stop = False
        self.connected = False

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop = False
        self._thread = threading.Thread(target=self._run_loop, name="comfy-ws", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop = True

    def _connect_and_stream(self) -> None:
        parsed = urllib.parse.urlparse(self.base_url)
        use_ssl = parsed.scheme == "https"
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if use_ssl else 80)
        base_path = parsed.path.rstrip("/")
        ws_path = f"{base_path}/ws?clientId={urllib.parse.quote(self.client_id)}"

        raw_sock = socket.create_connection((host, port), timeout=10)
        sock = ssl.create_default_context().wrap_socket(raw_sock, server_hostname=host) if use_ssl else raw_sock
        try:
            ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
            host_hdr = f"{host}:{port}" if port not in (80, 443) else host
            req = (
                f"GET {ws_path} HTTP/1.1\r\n"
                f"Host: {host_hdr}\r\n"
                f"Upgrade: websocket\r\n"
                f"Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {ws_key}\r\n"
                f"Sec-WebSocket-Version: 13\r\n\r\n"
            )
            sock.sendall(req.encode("ascii"))

            # Read HTTP upgrade response headers
            resp = bytearray()
            while b"\r\n\r\n" not in resp:
                chunk = sock.recv(1024)
                if not chunk:
                    raise ConnectionError("Closed during WS handshake")
                resp.extend(chunk)
                if len(resp) > 16384:
                    raise ConnectionError("Oversized WS handshake header")
            header_end = resp.index(b"\r\n\r\n") + 4
            status_line = bytes(resp[:header_end]).split(b"\r\n", 1)[0]
            if b"101" not in status_line:
                raise ConnectionError(f"WS handshake failed: {status_line!r}")

            # Socket timeout for periodic liveness / stop checks
            sock.settimeout(30.0)
            self.connected = True

            # Handle any trailing bytes already buffered after HTTP headers
            extra = bytes(resp[header_end:])
            if extra:
                # Rare on ComfyUI startup; wrap a small buffered reader if needed
                sock = _PrefixedSocket(sock, extra)

            frag_opcode = 0
            frag_buf = bytearray()

            while not self._stop:
                try:
                    fin, opcode, payload = _read_frame(sock)
                except socket.timeout:
                    # Send lightweight ping to keep connection alive
                    try:
                        _send_masked_frame(sock, 0x9, b"ping")
                    except Exception:
                        break
                    continue

                if opcode == 0x8:  # Close
                    break
                if opcode == 0x9:  # Ping
                    _send_masked_frame(sock, 0xA, payload[:125])
                    continue
                if opcode == 0xA:  # Pong
                    continue

                if opcode == 0x0:  # Continuation
                    frag_buf.extend(payload)
                    if not fin:
                        continue
                    opcode = frag_opcode
                    payload = bytes(frag_buf)
                    frag_buf.clear()
                elif not fin:
                    frag_opcode = opcode
                    frag_buf = bytearray(payload)
                    continue

                if opcode == 0x1:  # Text frame (JSON event)
                    try:
                        msg = json.loads(payload.decode("utf-8", errors="replace"))
                        if isinstance(msg, dict) and self.on_event:
                            self.on_event(msg)
                    except Exception:
                        pass
                # Binary frames (opcode == 0x2, live preview images) are intentionally skipped
        finally:
            self.connected = False
            try:
                sock.close()
            except Exception:
                pass

    def _run_loop(self) -> None:
        backoff = 1.0
        while not self._stop:
            try:
                self._connect_and_stream()
                backoff = 1.0
            except Exception:
                pass
            if self._stop:
                break
            time.sleep(backoff)
            backoff = min(5.0, backoff * 1.5)


class _PrefixedSocket:
    """Tiny wrapper to drain any leftover bytes read after HTTP 101 headers."""

    def __init__(self, sock: socket.socket, prefix: bytes):
        self._sock = sock
        self._buf = bytearray(prefix)

    def recv(self, n: int) -> bytes:
        if self._buf:
            out = bytes(self._buf[:n])
            del self._buf[:n]
            return out
        return self._sock.recv(n)

    def sendall(self, data: bytes) -> None:
        return self._sock.sendall(data)

    def close(self) -> None:
        return self._sock.close()

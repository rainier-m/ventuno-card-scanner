from __future__ import annotations

import logging
import socket
import struct
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

logger = logging.getLogger(__name__)


def _pack_msgpack_value(val: Any) -> bytes:
    """Minimal zero-dependency MessagePack encoder for RPC notifications."""
    if val is None:
        return b"\xc0"
    if isinstance(val, bool):
        return b"\xc3" if val else b"\xc2"
    if isinstance(val, int):
        if 0 <= val <= 0x7F:
            return bytes([val])
        if -32 <= val < 0:
            return struct.pack("b", val)
        if 0 <= val <= 0xFF:
            return b"\xcc" + struct.pack(">B", val)
        if 0 <= val <= 0xFFFF:
            return b"\xcd" + struct.pack(">H", val)
        if 0 <= val <= 0xFFFFFFFF:
            return b"\xce" + struct.pack(">I", val)
        if -128 <= val < 0:
            return b"\xd0" + struct.pack(">b", val)
        if -32768 <= val < 0:
            return b"\xd1" + struct.pack(">h", val)
        return b"\xd2" + struct.pack(">i", val)
    if isinstance(val, str):
        raw = val.encode("utf-8")
        n = len(raw)
        if n <= 31:
            return bytes([0xA0 | n]) + raw
        if n <= 0xFF:
            return b"\xd9" + struct.pack(">B", n) + raw
        return b"\xda" + struct.pack(">H", n) + raw
    if isinstance(val, (list, tuple)):
        n = len(val)
        header = bytes([0x90 | n]) if n <= 15 else (b"\xdc" + struct.pack(">H", n))
        return header + b"".join(_pack_msgpack_value(item) for item in val)
    raise TypeError(f"Unsupported MessagePack type: {type(val).__name__}")


def pack_msgpack_notification(method: str, params: Sequence[Any] = ()) -> bytes:
    """Encode a MessagePack-RPC notification frame: [2, method, list(params)]."""
    return _pack_msgpack_value([2, str(method), list(params)])


class _UnixRouterTransport:
    """Direct MessagePack-RPC client over Ventuno Q's /var/run/arduino-router.sock."""

    def __init__(self, socket_path: str = "/var/run/arduino-router.sock", timeout_s: float = 0.25) -> None:
        self.socket_path = socket_path
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._bridge_obj: Any = None
        self._mode = "unavailable"
        self._last_error: str | None = None
        self._last_probe = 0.0

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def _try_connect(self) -> bool:
        # 1. Prefer official arduino-router-bridge package if installed on Ventuno Q
        if self._bridge_obj is not None:
            return True
        if self._sock is not None:
            return True
        now = time.monotonic()
        if (now - self._last_probe) < 2.0:
            return False
        self._last_probe = now

        try:
            from arduino.router_bridge import Bridge  # type: ignore[import-not-found]

            br = Bridge()
            if br.connect(timeout=1):
                self._bridge_obj = br
                self._mode = "router_bridge"
                return True
        except Exception:
            pass

        # 2. Zero-dependency MessagePack-RPC over AF_UNIX /var/run/arduino-router.sock
        if not hasattr(socket, "AF_UNIX"):
            self._mode = "unavailable"
            return False
        sock_file = Path(self.socket_path)
        if not sock_file.exists():
            self._mode = "unavailable"
            self._last_error = f"Socket not found: {self.socket_path}"
            return False
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(self.timeout_s)
            s.connect(self.socket_path)
            self._sock = s
            self._mode = "unix_socket"
            self._last_error = None
            return True
        except PermissionError as exc:
            self._last_error = (
                f"Permission denied on {self.socket_path} — run: "
                "sudo usermod -aG arduino-router $USER && sudo systemctl restart ventuno-scanner.service"
            )
            logger.warning("%s (%s)", self._last_error, exc)
            self._mode = "unavailable"
            return False
        except OSError as exc:
            self._last_error = str(exc)
            logger.debug("arduino-router socket %s unavailable: %s", self.socket_path, exc)
            self._mode = "unavailable"
            return False

    def notify(self, method: str, params: list[Any]) -> bool:
        with self._lock:
            if not self._try_connect():
                return False
            if self._bridge_obj is not None:
                try:
                    self._bridge_obj.notify(method, *params)
                    return True
                except Exception as exc:
                    logger.debug("RouterBridge notify failed: %s", exc)
                    self._bridge_obj = None
                    self._mode = "unavailable"
                    return False
            if self._sock is not None:
                try:
                    self._sock.sendall(pack_msgpack_notification(method, params))
                    return True
                except OSError as exc:
                    logger.debug("arduino-router socket write failed: %s", exc)
                    try:
                        self._sock.close()
                    except OSError:
                        pass
                    self._sock = None
                    self._mode = "unavailable"
                    return False
            return False

    def close(self) -> None:
        with self._lock:
            if self._bridge_obj is not None:
                try:
                    self._bridge_obj.disconnect()
                except Exception:
                    pass
                self._bridge_obj = None
            if self._sock is not None:
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None
            self._mode = "unavailable"


class VentunoLedController:
    """Non-blocking controller for the Arduino VENTUNO Q 8x13 LED Matrix & 4x RGB LEDs.

    Features:
      - `flash_frame_corners()` : Shutter flash on 'Frame Card' -> 4 blue matrix corners
      - `start_processing()`    : Smoothly fills the 8x13 LED panel based on estimated scan time
      - `advance_progress(pct)` : Immediately bumps progress at real pipeline milestones
      - `show_result(decision)` : Snaps to 100%, then all Green + Checkmark (auto_accept)
                                  or all Orange + '!' (needs_review)
      - `set_idle()`            : Clears LEDs back to quiet idle
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        socket_path: str = "/var/run/arduino-router.sock",
        result_hold_s: float = 6.0,
        initial_estimate_ms: float = 900.0,
        tick_interval_s: float = 0.06,
        completion_pause_s: float = 0.08,
        transport: Callable[[str, list[Any]], bool] | None = None,
    ) -> None:
        self.enabled = enabled
        self.socket_path = socket_path
        self.result_hold_s = max(0.0, float(result_hold_s))
        self.tick_interval_s = max(0.01, float(tick_interval_s))
        self.completion_pause_s = max(0.0, float(completion_pause_s))

        self._unix_transport = None if transport is not None else _UnixRouterTransport(socket_path)
        self._custom_transport = transport

        self._lock = threading.RLock()
        self._state = "idle"
        self._progress_pct = 0
        self._connected = False
        self._avg_process_ms = max(200.0, float(initial_estimate_ms))
        self._process_started_at: float | None = None
        self._progress_stop = threading.Event()
        self._progress_thread: threading.Thread | None = None
        self._idle_timer: threading.Timer | None = None

    def _send(self, method: str, params: list[Any] | None = None) -> bool:
        if not self.enabled:
            return False
        args = list(params or [])
        ok = False
        if self._custom_transport is not None:
            try:
                ok = bool(self._custom_transport(method, args))
            except Exception as exc:
                logger.debug("Custom LED transport error: %s", exc)
                ok = False
        elif self._unix_transport is not None:
            ok = self._unix_transport.notify(method, args)
        with self._lock:
            self._connected = ok
        return ok

    def _cancel_timers_locked(self) -> None:
        self._progress_stop.set()
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _schedule_idle_locked(self) -> None:
        if self.result_hold_s <= 0:
            return
        t = threading.Timer(self.result_hold_s, self.set_idle)
        t.daemon = True
        self._idle_timer = t
        t.start()

    def flash_frame_corners(self) -> bool:
        """Flash the LED matrix briefly, then illuminate blue LEDs in the 4 corners."""
        with self._lock:
            self._cancel_timers_locked()
            self._state = "framed_corners"
            self._progress_pct = 0
            self._process_started_at = None
        return self._send("led_frame_flash", [])

    def start_processing(self, estimated_ms: float | None = None) -> None:
        """Begin filling the 8x13 LED panel smoothly based on expected scan completion time."""
        with self._lock:
            self._cancel_timers_locked()
            self._state = "processing"
            self._progress_pct = 8
            self._process_started_at = time.monotonic()
            est_ms = max(200.0, float(estimated_ms if estimated_ms is not None else self._avg_process_ms))
            stop_ev = threading.Event()
            self._progress_stop = stop_ev

        self._send("led_progress", [8])
        if not self.enabled:
            return

        def _animate() -> None:
            while not stop_ev.wait(self.tick_interval_s):
                with self._lock:
                    if self._state != "processing" or self._process_started_at is None:
                        return
                    elapsed_ms = (time.monotonic() - self._process_started_at) * 1000.0
                    # Asymptotic time fill: smoothly fills 8% -> 94% over estimated duration
                    ratio = min(1.0, elapsed_ms / est_ms)
                    eased = 1.0 - (1.0 - ratio) ** 1.6
                    target_pct = min(94, max(8, int(round(8 + eased * 86))))
                    if target_pct <= self._progress_pct:
                        continue
                    self._progress_pct = target_pct
                    pct_to_send = self._progress_pct
                self._send("led_progress", [pct_to_send])

        th = threading.Thread(target=_animate, name="ventuno-led-progress", daemon=True)
        with self._lock:
            self._progress_thread = th
        th.start()

    def advance_progress(self, pct: int) -> None:
        """Immediately push LED fill forward when a scan stage completes ahead of schedule."""
        clamped = max(0, min(99, int(pct)))
        with self._lock:
            if self._state != "processing" or clamped <= self._progress_pct:
                return
            self._progress_pct = clamped
        self._send("led_progress", [clamped])

    def show_result(self, decision: str) -> bool:
        """Complete progress to 100%, then show Green (auto_accept) or Orange (needs_review)."""
        was_processing = False
        with self._lock:
            self._cancel_timers_locked()
            was_processing = self._state == "processing"
            if self._process_started_at is not None:
                elapsed_ms = (time.monotonic() - self._process_started_at) * 1000.0
                if 50.0 <= elapsed_ms <= 15000.0:
                    self._avg_process_ms = 0.7 * self._avg_process_ms + 0.3 * elapsed_ms
            self._process_started_at = None

        if was_processing and decision in ("auto_accept", "needs_review"):
            with self._lock:
                self._progress_pct = 100
            self._send("led_progress", [100])
            if self.completion_pause_s > 0:
                time.sleep(self.completion_pause_s)

        if decision == "auto_accept":
            with self._lock:
                self._state = "success_green"
                self._progress_pct = 100
                self._schedule_idle_locked()
            return self._send("led_result", [1])

        if decision == "needs_review":
            with self._lock:
                self._state = "review_orange"
                self._progress_pct = 100
                self._schedule_idle_locked()
            return self._send("led_result", [2])

        return self.set_idle()

    def set_idle(self) -> bool:
        with self._lock:
            self._cancel_timers_locked()
            self._state = "idle"
            self._progress_pct = 0
            self._process_started_at = None
        return self._send("led_idle", [])

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            transport_name = (
                "custom"
                if self._custom_transport is not None
                else (self._unix_transport.mode if self._unix_transport is not None else "unavailable")
            )
            return {
                "enabled": self.enabled,
                "connected": self._connected,
                "transport": transport_name,
                "socket_path": self.socket_path,
                "state": self._state,
                "progress_pct": self._progress_pct,
                "avg_process_ms": int(round(self._avg_process_ms)),
                "last_error": self._unix_transport.last_error if self._unix_transport is not None else None,
            }

    def close(self) -> None:
        with self._lock:
            self._cancel_timers_locked()
        if self._unix_transport is not None:
            self._unix_transport.close()

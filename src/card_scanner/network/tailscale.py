from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time

from pydantic import BaseModel


class TailscaleInfo(BaseModel):
    installed: bool = False
    connected: bool = False
    hostname: str | None = None
    dns_name: str | None = None
    https_url: str | None = None
    tailscale_ip: str | None = None


def parse_tailscale_status(raw_json: str) -> TailscaleInfo:
    try:
        data = json.loads(raw_json)
    except Exception:
        return TailscaleInfo(installed=True, connected=False)

    if not isinstance(data, dict):
        return TailscaleInfo(installed=True, connected=False)

    state = str(data.get("BackendState", ""))
    connected = state == "Running"
    self_info = data.get("Self") or {}
    if not isinstance(self_info, dict):
        self_info = {}

    hostname = str(self_info.get("HostName") or "").strip() or None
    dns_raw = str(self_info.get("DNSName") or "").strip().rstrip(".")
    dns_name = dns_raw or None
    ips = self_info.get("TailscaleIPs") or []
    ts_ip = str(ips[0]) if isinstance(ips, list) and ips else None
    https_url = f"https://{dns_name}" if (connected and dns_name) else None

    return TailscaleInfo(
        installed=True,
        connected=connected,
        hostname=hostname,
        dns_name=dns_name,
        https_url=https_url,
        tailscale_ip=ts_ip,
    )


def build_serve_command(port: int = 8000, host: str = "127.0.0.1") -> list[str]:
    """Return the persistent tailnet-only `tailscale serve` command (Funnel stays OFF)."""
    return ["tailscale", "serve", "--bg", f"http://{host}:{int(port)}"]


_CACHE_LOCK = threading.Lock()
_CACHED_INFO: TailscaleInfo | None = None
_CACHED_AT: float = 0.0
_CACHE_TTL_S = 15.0


def get_tailscale_status(use_cache: bool = True) -> TailscaleInfo:
    global _CACHED_INFO, _CACHED_AT

    now = time.monotonic()
    if use_cache:
        with _CACHE_LOCK:
            if _CACHED_INFO is not None and (now - _CACHED_AT) < _CACHE_TTL_S:
                return _CACHED_INFO

    if not shutil.which("tailscale"):
        info = TailscaleInfo(installed=False, connected=False)
    else:
        try:
            proc = subprocess.run(
                ["tailscale", "status", "--json"],
                capture_output=True,
                text=True,
                timeout=2.5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                info = parse_tailscale_status(proc.stdout)
            else:
                info = TailscaleInfo(installed=True, connected=False)
        except Exception:
            info = TailscaleInfo(installed=True, connected=False)

    with _CACHE_LOCK:
        _CACHED_INFO = info
        _CACHED_AT = time.monotonic()
    return info

import json
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from card_scanner.camera.replay import ReplayCameraSource
from card_scanner.catalogs.registry import CatalogRegistry
from card_scanner.config import AppConfig
from card_scanner.engine import ScannerEngine
from card_scanner.matching.matcher import CardMatcher
from card_scanner.matching.thumb_cache import ThumbnailCache
from card_scanner.network.tailscale import (
    TailscaleInfo,
    build_serve_command,
    parse_tailscale_status,
)
from card_scanner.storage.catalog_db import CatalogDB
from card_scanner.storage.collection_db import CollectionDB
from card_scanner.vision.pipeline import VisionPipeline
from card_scanner.web.app import create_app


def test_parse_tailscale_status_extracts_https_url_and_ips():
    payload = json.dumps(
        {
            "BackendState": "Running",
            "Self": {
                "HostName": "ventuno-scanner",
                "DNSName": "ventuno-scanner.example-tailnet.ts.net.",
                "TailscaleIPs": ["100.64.12.34", "fd7a:115c:a1e0::1"],
            },
        }
    )
    info = parse_tailscale_status(payload)
    assert info.installed is True
    assert info.connected is True
    assert info.hostname == "ventuno-scanner"
    assert info.dns_name == "ventuno-scanner.example-tailnet.ts.net"
    assert info.https_url == "https://ventuno-scanner.example-tailnet.ts.net"
    assert info.tailscale_ip == "100.64.12.34"


def test_parse_tailscale_status_handles_stopped_or_invalid():
    stopped = parse_tailscale_status(json.dumps({"BackendState": "Stopped", "Self": {}}))
    assert stopped.installed is True
    assert stopped.connected is False
    assert stopped.https_url is None

    invalid = parse_tailscale_status("not-json")
    assert invalid.connected is False
    assert invalid.https_url is None


def test_build_serve_command_targets_localhost_port_without_funnel():
    cmd = build_serve_command(port=8000)
    assert cmd == ["tailscale", "serve", "--bg", "http://127.0.0.1:8000"]
    assert "funnel" not in " ".join(cmd).lower()


def test_tailscale_config_proxy_headers_defaults(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("SCANNER_HOST", raising=False)
    monkeypatch.delenv("SCANNER_PORT", raising=False)
    cfg = AppConfig.load(
        config_path=Path("config/default_config.yaml"),
        env_path=tmp_path / "none.env",
    )
    assert cfg.proxy_headers is True
    assert "127.0.0.1" in cfg.forwarded_allow_ips


def test_status_and_mjpeg_headers_for_tailscale_reverse_proxy(tmp_data_dir: Path, monkeypatch):
    cfg = AppConfig(data_dir=tmp_data_dir, active_game="mtg", auto_scan=False)
    catalog_db = CatalogDB(cfg.catalog_db_path)
    collection_db = CollectionDB(cfg.collection_db_path)

    frame = np.full((360, 640, 3), 24, dtype=np.uint8)
    cv2.rectangle(frame, (220, 40), (420, 320), (180, 180, 180), -1)

    engine = ScannerEngine(
        cfg,
        ReplayCameraSource(frames=[frame]),
        catalog_db,
        collection_db,
        CatalogRegistry.default(),
        VisionPipeline(),
        CardMatcher(catalog_db, ThumbnailCache(cfg.thumbs_dir, catalog_db, enabled=False)),
    )

    monkeypatch.setattr(
        "card_scanner.web.routes.get_tailscale_status",
        lambda: TailscaleInfo(
            installed=True,
            connected=True,
            hostname="ventuno-scanner",
            dns_name="ventuno-scanner.example.ts.net",
            https_url="https://ventuno-scanner.example.ts.net",
            tailscale_ip="100.64.12.34",
        ),
    )

    app = create_app(engine, cfg, start_engine=False)
    with TestClient(app) as client:
        r_status = client.get("/api/status")
        assert r_status.status_code == 200
        ts = r_status.json()["tailscale"]
        assert ts["connected"] is True
        assert ts["https_url"] == "https://ventuno-scanner.example.ts.net"

        with client.stream("GET", "/stream/mjpeg") as resp:
            assert resp.status_code == 200
            assert "no-cache" in resp.headers.get("cache-control", "").lower()
            assert resp.headers.get("x-accel-buffering", "").lower() == "no"
            chunk = next(resp.iter_bytes())
            assert b"--frame" in chunk or b"\xff\xd8" in chunk

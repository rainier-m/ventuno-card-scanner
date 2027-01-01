from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from card_scanner.camera.replay import ReplayCameraSource
from card_scanner.catalogs.mtg import MagicAdapter
from card_scanner.catalogs.registry import CatalogRegistry
from card_scanner.config import AppConfig
from card_scanner.engine import ScannerEngine
from card_scanner.matching.matcher import CardMatcher
from card_scanner.matching.thumb_cache import ThumbnailCache
from card_scanner.models import CardRecord
from card_scanner.storage.catalog_db import CatalogDB
from card_scanner.storage.collection_db import CollectionDB
from card_scanner.vision.pipeline import VisionPipeline
from card_scanner.web.app import create_app


def _make_centered_card_frame() -> np.ndarray:
    frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
    x1, y1, cw, ch = 480, 140, 315, 440
    frame[y1 : y1 + ch, x1 : x1 + cw] = (232, 232, 236)
    cv2.rectangle(frame, (x1 + 10, y1 + 10), (x1 + cw - 10, y1 + ch - 10), (35, 35, 45), 3)
    for y in range(y1 + 50, y1 + ch - 50, 20):
        cv2.line(frame, (x1 + 25, y), (x1 + cw - 25, y), (40, 40, 40), 2)
    return frame


class _StubOcr:
    def extract_lines(self, image_bgr: np.ndarray) -> list[tuple[str, float]]:
        return [("Undulating Witness", 0.99)]


def _build_client(tmp_path: Path, frame: np.ndarray) -> TestClient:
    cfg = AppConfig(data_dir=tmp_path / "data")
    cfg.trigger.retry_delay_ms = 0
    cfg.trigger.burst_frames = 2
    cfg.matching.lazy_thumb_cache = False
    cfg.matching.min_sharpness = 5.0

    catalog_db = CatalogDB(cfg.catalog_db_path)
    catalog_db.upsert_cards(
        [
            CardRecord(
                game_id="mtg",
                printing_id="fra-45",
                name="Undulating Witness",
                set_code="fra",
                set_name="Reality Fracture",
                collector_number="45",
                price_usd=0.08,
            )
        ]
    )
    collection_db = CollectionDB(cfg.collection_db_path)
    engine = ScannerEngine(
        cfg,
        ReplayCameraSource(frames=[frame]),
        catalog_db,
        collection_db,
        CatalogRegistry([MagicAdapter()]),
        VisionPipeline(ocr_backend=_StubOcr()),
        CardMatcher(catalog_db, ThumbnailCache(cfg.thumbs_dir, catalog_db, enabled=False), min_sharpness=5.0),
    )
    return TestClient(create_app(engine, cfg, start_engine=False))


def test_default_config_has_auto_scan_disabled():
    assert AppConfig().auto_scan is False
    loaded = AppConfig.load(Path("config/default_config.yaml"))
    assert loaded.auto_scan is False


def test_two_step_frame_rotate_and_process_workflow(tmp_path: Path):
    client = _build_client(tmp_path, _make_centered_card_frame())

    # Step 1: Frame Card -> stages preview, does NOT write anything to collection or review
    framed = client.post("/api/scan/frame").json()
    assert framed["framed"] is True
    assert framed["ready"] is True
    assert framed["edge_warning"] is False
    stage_id = framed["stage_id"]
    assert client.get("/api/collection").json()["items"] == []
    assert client.get("/api/review").json()["items"] == []

    # Preview JPEG works with and without ROI overlay
    prev = client.get(f"/api/scan/staged/{stage_id}?roi=true")
    assert prev.status_code == 200
    assert prev.headers["content-type"] == "image/jpeg"

    # Status exposes staged_frame across reloads
    st = client.get("/api/status").json()
    assert st["auto_scan"] is False
    assert st["staged_frame"]["stage_id"] == stage_id

    # Rotate 180 updates metadata
    rot = client.post(f"/api/scan/staged/{stage_id}/rotate").json()
    assert rot["rotation_deg"] == 180
    assert "v=2" in rot["preview_url"]

    # Step 2: Proceed to Scan -> commits exactly 1 scan and clears stage
    proc = client.post(f"/api/scan/staged/{stage_id}/process").json()
    assert proc["decision"] == "auto_accept"
    assert proc["scan"]["name"] == "Undulating Witness"
    assert len(client.get("/api/collection").json()["items"]) == 1
    assert client.get("/api/status").json()["staged_frame"] is None

    # Double-processing the same stage_id is rejected (no accidental duplicates!)
    again = client.post(f"/api/scan/staged/{stage_id}/process")
    assert again.status_code == 404


def test_cancel_staged_frame_writes_nothing_to_db(tmp_path: Path):
    client = _build_client(tmp_path, _make_centered_card_frame())
    framed = client.post("/api/scan/frame").json()
    stage_id = framed["stage_id"]

    cancelled = client.delete(f"/api/scan/staged/{stage_id}")
    assert cancelled.status_code == 200
    assert client.get("/api/status").json()["staged_frame"] is None
    assert client.get("/api/collection").json()["items"] == []
    assert client.get("/api/review").json()["items"] == []


def test_edge_warning_flagged_when_card_touches_frame_boundary(tmp_path: Path):
    frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
    # Place card 2px from top edge (within 12px edge-warning margin)
    x1, y1, cw, ch = 480, 2, 315, 440
    frame[y1 : y1 + ch, x1 : x1 + cw] = (232, 232, 236)
    cv2.rectangle(frame, (x1 + 10, y1 + 10), (x1 + cw - 10, y1 + ch - 10), (35, 35, 45), 3)
    client = _build_client(tmp_path, frame)

    framed = client.post("/api/scan/frame").json()
    assert framed["framed"] is True
    assert framed["edge_warning"] is True
    assert framed["ready"] is False
    assert any("edge" in w.lower() for w in framed["warnings"])


def test_guided_framing_ui_elements_present():
    html = Path("src/card_scanner/web/static/index.html").read_text(encoding="utf-8")
    js = Path("src/card_scanner/web/static/app.js").read_text(encoding="utf-8")
    assert 'id="frame-card-btn"' in html
    assert 'id="proceed-scan-btn"' in html
    assert 'id="staged-panel"' in html
    assert 'id="scan-busy-overlay"' in html
    assert 'id="auto-scan-toggle" />' in html  # unchecked by default
    assert "/api/scan/frame" in js
    assert "/process" in js
    assert "setScanBusy" in js

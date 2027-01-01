from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from card_scanner.camera.replay import ReplayCameraSource
from card_scanner.catalogs.mtg import MagicAdapter
from card_scanner.catalogs.registry import CatalogRegistry
from card_scanner.config import AppConfig
from card_scanner.engine import ScannerEngine
from card_scanner.hardware.ventuno_leds import (
    VentunoLedController,
    pack_msgpack_notification,
)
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
    def __init__(self, lines: list[tuple[str, float]]) -> None:
        self._lines = lines

    def extract_lines(self, image_bgr: np.ndarray) -> list[tuple[str, float]]:
        return list(self._lines)


def test_msgpack_notification_encoding():
    # [2, "led_progress", [65]] -> fixarray(3)=0x93, fixint(2)=0x02, fixstr(12)=0xac+"led_progress", fixarray(1)=0x91, fixint(65)=0x41
    raw = pack_msgpack_notification("led_progress", [65])
    assert raw == b"\x93\x02\xacled_progress\x91\x41"

    raw_flash = pack_msgpack_notification("led_frame_flash", [])
    assert raw_flash == b"\x93\x02\xafled_frame_flash\x90"


def test_ventuno_led_controller_progress_animation_results_and_auto_idle():
    calls: list[tuple[str, list]] = []

    def recorder(method: str, params: list) -> bool:
        calls.append((method, params))
        return True

    leds = VentunoLedController(
        enabled=True,
        result_hold_s=0.12,
        initial_estimate_ms=220.0,
        tick_interval_s=0.02,
        completion_pause_s=0.0,
        transport=recorder,
    )
    try:
        # 1. Frame Card shutter flash + 4 blue corner brackets
        assert leds.flash_frame_corners() is True
        assert calls[-1] == ("led_frame_flash", [])
        assert leds.get_status()["state"] == "framed_corners"

        # 2. Time-based progress fill advances smoothly upward
        calls.clear()
        leds.start_processing(estimated_ms=200.0)
        time.sleep(0.09)
        leds.advance_progress(75)
        progress_vals = [p[0] for m, p in calls if m == "led_progress"]
        assert len(progress_vals) >= 2
        assert progress_vals == sorted(progress_vals)
        assert progress_vals[-1] >= 75

        # 3. Matched -> snaps 100%, then all Green (status=1)
        assert leds.show_result("auto_accept") is True
        assert ("led_progress", [100]) in calls
        assert calls[-1] == ("led_result", [1])
        assert leds.get_status()["state"] == "success_green"

        # 4. Auto-idle clears LEDs after result_hold_s
        time.sleep(0.22)
        assert calls[-1] == ("led_idle", [])
        assert leds.get_status()["state"] == "idle"

        # 5. Needs review -> all Orange (status=2)
        calls.clear()
        leds.start_processing(estimated_ms=200.0)
        assert leds.show_result("needs_review") is True
        assert ("led_progress", [100]) in calls
        assert calls[-1] == ("led_result", [2])
        assert leds.get_status()["state"] == "review_orange"
    finally:
        leds.close()


def test_engine_and_api_drive_ventuno_leds_for_frame_accept_and_review(tmp_path: Path):
    events: list[tuple[str, list]] = []

    def recorder(method: str, params: list) -> bool:
        events.append((method, params))
        return True

    cfg = AppConfig(data_dir=tmp_path / "data")
    cfg.trigger.retry_delay_ms = 0
    cfg.trigger.burst_frames = 1
    cfg.matching.lazy_thumb_cache = False
    cfg.matching.min_sharpness = 5.0

    catalog_db = CatalogDB(cfg.catalog_db_path)
    catalog_db.upsert_cards(
        [
            CardRecord(
                game_id="mtg",
                printing_id="cmm-378",
                name="Sol Ring",
                set_code="cmm",
                set_name="Commander Masters",
                collector_number="378",
                price_usd=1.85,
            )
        ]
    )
    collection_db = CollectionDB(cfg.collection_db_path)
    leds = VentunoLedController(
        enabled=True,
        result_hold_s=0.0,
        completion_pause_s=0.0,
        transport=recorder,
    )
    ocr = _StubOcr([("Sol Ring", 0.98), ("0378 U", 0.95), ("CMM • EN", 0.95)])
    engine = ScannerEngine(
        cfg,
        ReplayCameraSource(frames=[_make_centered_card_frame()]),
        catalog_db,
        collection_db,
        CatalogRegistry([MagicAdapter()]),
        VisionPipeline(ocr_backend=ocr),
        CardMatcher(catalog_db, ThumbnailCache(cfg.thumbs_dir, catalog_db, enabled=False), min_sharpness=5.0),
        leds=leds,
    )
    client = TestClient(create_app(engine, cfg, start_engine=False))

    # Step 1: Frame Card -> flashes panel & lights 4 blue corners
    framed = client.post("/api/scan/frame").json()
    assert framed["framed"] is True
    assert ("led_frame_flash", []) in events
    assert client.get("/api/status").json()["leds"]["state"] == "framed_corners"

    # Step 2: Proceed to Scan -> progress fills to 100%, then Green (1)
    events.clear()
    proc = client.post(f"/api/scan/staged/{framed['stage_id']}/process").json()
    assert proc["decision"] == "auto_accept"
    assert any(m == "led_progress" for m, _ in events)
    assert ("led_progress", [100]) in events
    assert events[-1] == ("led_result", [1])

    # Step 3: Needs review scan -> progress fills to 100%, then Orange (2)
    ocr._lines = [("Completely Unknown Card XYZ", 0.40)]
    events.clear()
    rev = client.post("/api/scan/trigger").json()
    assert rev["decision"] == "needs_review"
    assert ("led_progress", [100]) in events
    assert events[-1] == ("led_result", [2])

    # Step 4: Manual LED test endpoint works for every state
    for action, expected_state in [
        ("frame_flash", "framed_corners"),
        ("success", "success_green"),
        ("review", "review_orange"),
        ("idle", "idle"),
    ]:
        r = client.post("/api/hardware/leds/test", json={"action": action})
        assert r.status_code == 200
        assert r.json()["leds"]["state"] == expected_state

    leds.close()


def test_ventuno_firmware_sketch_and_ui_hooks_exist():
    sketch = Path("firmware/ventuno_led_status/ventuno_led_status.ino").read_text(encoding="utf-8")
    for token in (
        "Arduino_LED_Matrix.h",
        "Arduino_RouterBridge.h",
        "FRAME_CORNERS",
        "FRAME_CHECKMARK",
        "FRAME_REVIEW",
        'Bridge.provide("led_frame_flash"',
        'Bridge.provide("led_progress"',
        'Bridge.provide("led_result"',
        'Bridge.provide("led_idle"',
        "setAllRgbSolid",
        "setRgbProgressSteps",
    ):
        assert token in sketch
    assert "updateRgbSoftwarePwm" not in sketch
    assert Path("scripts/flash_ventuno_leds.sh").exists()

    html = Path("src/card_scanner/web/static/index.html").read_text(encoding="utf-8")
    js = Path("src/card_scanner/web/static/app.js").read_text(encoding="utf-8")
    assert 'id="led-badge"' in html
    assert 'data-led-test="frame_flash"' in html
    assert "/api/hardware/leds/test" in js

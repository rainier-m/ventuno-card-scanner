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
from card_scanner.models import CardRecord
from card_scanner.storage.catalog_db import CatalogDB
from card_scanner.storage.collection_db import CollectionDB
from card_scanner.triggers.motion_settle import MotionSettleTrigger
from card_scanner.vision.pipeline import VisionPipeline
from card_scanner.web.app import create_app


def _make_textured_card(variant: str = "ring", brightness_delta: int = 0) -> np.ndarray:
    card = np.full((880, 630, 3), 110, dtype=np.uint8)
    if variant == "ring":
        cv2.circle(card, (315, 300), 170, (40, 210, 240), 26)
        cv2.rectangle(card, (45, 540), (585, 810), (30, 45, 110), -1)
        for y in range(560, 795, 22):
            cv2.line(card, (70, y), (550, y), (220, 220, 220), 3)
        cv2.rectangle(card, (45, 35), (520, 100), (225, 225, 225), -1)
    else:
        # Structurally different diagonal/grid pattern
        for x in range(40, 600, 70):
            cv2.line(card, (x, 40), (x, 840), (240, 240, 240), 16)
        cv2.rectangle(card, (140, 180), (490, 460), (20, 180, 50), -1)
        cv2.line(card, (20, 820), (610, 60), (10, 10, 10), 24)
    if brightness_delta != 0:
        card = np.clip(card.astype(np.int16) + brightness_delta, 0, 255).astype(np.uint8)
    return card


def _place_on_desk(card_crop: np.ndarray) -> np.ndarray:
    bg = np.full((720, 1280, 3), 24, dtype=np.uint8)
    small = cv2.resize(card_crop, (252, 352))
    x0, y0 = (1280 - 252) // 2, (720 - 352) // 2
    bg[y0 : y0 + 352, x0 : x0 + 252] = small
    return bg


def test_motion_settle_ignores_brief_contour_flicker_under_empty_reset_ms():
    trigger = MotionSettleTrigger(settle_ms=400, empty_reset_ms=600)
    crop = _make_textured_card("ring")
    frame = _place_on_desk(crop)
    empty = np.full((720, 1280, 3), 24, dtype=np.uint8)

    assert trigger.update(frame, has_card=True, timestamp_ms=0.0, card_crop=crop) is False
    assert trigger.update(frame, has_card=True, timestamp_ms=450.0, card_crop=crop) is True

    # Simulate brief Canny contour dropout for 300ms (5 frames) -> must NOT unlock!
    for t in (500.0, 560.0, 620.0, 680.0, 740.0):
        assert trigger.update(empty, has_card=False, timestamp_ms=t) is False

    # Same card reappears -> must NOT re-scan!
    for t in (800.0, 1000.0, 1300.0, 1800.0):
        assert trigger.update(frame, has_card=True, timestamp_ms=t, card_crop=crop) is False


def test_motion_settle_ignores_exposure_shift_on_same_card():
    trigger = MotionSettleTrigger(settle_ms=400, empty_reset_ms=600)
    crop_normal = _make_textured_card("ring", brightness_delta=0)
    crop_bright = _make_textured_card("ring", brightness_delta=45)
    frame_normal = _place_on_desk(crop_normal)
    frame_bright = _place_on_desk(crop_bright)

    assert trigger.update(frame_normal, has_card=True, timestamp_ms=0.0, card_crop=crop_normal) is False
    assert trigger.update(frame_normal, has_card=True, timestamp_ms=450.0, card_crop=crop_normal) is True

    # Auto-exposure jumps +45 gray levels on the exact same card -> must NOT re-scan!
    for t in (600.0, 900.0, 1200.0, 1600.0):
        assert trigger.update(frame_bright, has_card=True, timestamp_ms=t, card_crop=crop_bright) is False


def test_motion_settle_scans_after_real_removal_or_genuinely_different_card():
    trigger = MotionSettleTrigger(settle_ms=400, empty_reset_ms=600)
    crop1 = _make_textured_card("ring")
    crop2 = _make_textured_card("grid")
    frame1 = _place_on_desk(crop1)
    frame2 = _place_on_desk(crop2)
    empty = np.full((720, 1280, 3), 24, dtype=np.uint8)

    # First card scans once
    assert trigger.update(frame1, has_card=True, timestamp_ms=0.0, card_crop=crop1) is False
    assert trigger.update(frame1, has_card=True, timestamp_ms=450.0, card_crop=crop1) is True

    # Direct swap to structurally different card2 -> unlocks and scans after settling!
    assert trigger.update(frame2, has_card=True, timestamp_ms=700.0, card_crop=crop2) is False
    assert trigger.update(frame2, has_card=True, timestamp_ms=1150.0, card_crop=crop2) is True

    # Sustained empty desk >= 600ms -> unlocks so another copy of card2 can be scanned
    assert trigger.update(empty, has_card=False, timestamp_ms=1300.0) is False
    assert trigger.update(empty, has_card=False, timestamp_ms=1950.0) is False
    assert trigger.update(frame2, has_card=True, timestamp_ms=2100.0, card_crop=crop2) is False
    assert trigger.update(frame2, has_card=True, timestamp_ms=2550.0, card_crop=crop2) is True


class _DiagStubOcr:
    def extract_lines(self, image_bgr: np.ndarray) -> list[tuple[str, float]]:
        h, w = image_bgr.shape[:2]
        if w > 400 and h < 110:
            return [("Sol Ring", 0.96)]
        if w < 400:
            return [("0378 U", 0.92), ("CMM • EN", 0.94)]
        return [("Artifact", 0.90)]


def test_engine_and_api_expose_rich_scan_diagnostics(tmp_data_dir: Path):
    cfg = AppConfig(data_dir=tmp_data_dir, active_game="mtg", auto_scan=False)
    cfg.trigger.retry_delay_ms = 0
    cfg.trigger.burst_frames = 1
    catalog_db = CatalogDB(cfg.catalog_db_path)
    collection_db = CollectionDB(cfg.collection_db_path)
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

    frame = _place_on_desk(_make_textured_card("ring"))
    engine = ScannerEngine(
        cfg,
        ReplayCameraSource(frames=[frame, frame]),
        catalog_db,
        collection_db,
        CatalogRegistry.default(),
        VisionPipeline(ocr_backend=_DiagStubOcr()),
        CardMatcher(catalog_db, ThumbnailCache(cfg.thumbs_dir, catalog_db, enabled=False)),
    )
    app = create_app(engine, cfg, start_engine=False)
    with TestClient(app) as client:
        r = client.post("/api/scan/trigger")
        assert r.status_code == 200
        body = r.json()
        assert "diagnostics" in body
        diag = body["diagnostics"]
        assert diag["ocr"]["title_text"] == "Sol Ring"
        assert diag["ocr"]["set_code"] == "CMM"
        assert diag["ocr"]["collector_number"] == "0378"
        assert diag["geometry"]["sharpness"] > 0
        assert len(diag["candidates"]) == 1
        assert diag["candidates"][0]["name"] == "Sol Ring"

        r_diag = client.get("/api/diagnostics")
        assert r_diag.status_code == 200
        assert r_diag.json()["last_scan"]["ocr"]["title_text"] == "Sol Ring"


def test_mtg_adapter_parses_modern_rarity_before_collector_number():
    from card_scanner.catalogs.mtg import MagicAdapter

    adapter = MagicAdapter()
    ext = adapter.parse_ocr_lines(
        lines=["Identity Echo", "Enchantment", "R 0087", "FRA • EN"],
        roi_texts={"title": "Identity Echo", "type_line": "Enchantment", "collector": "R 0087\nFRA • EN"},
    )
    assert ext.title_text == "Identity Echo"
    assert ext.collector_number == "0087"
    assert ext.set_code == "FRA"


class _UpsideDownRulesTextOcr:
    """Reproduces scan38.jpg: upright title ROI reads upside-down rules text ('control have'),
    while 180-deg rotated title ROI reads 'Way of the Pyromancer'."""

    def extract_lines(self, image_bgr: np.ndarray) -> list[tuple[str, float]]:
        # Distinguish upright vs 180-rotated using bright banner placement on _make_textured_card
        h, w = image_bgr.shape[:2]
        if h < 120 and w > 400:
            if float(np.percentile(image_bgr, 80)) > 210.0:
                return [("Way of the Pyromancer", 0.96)]
            return [("control have", 0.82)]
        return []


def test_engine_flips_180_when_upright_title_roi_reads_upside_down_rules_text(tmp_data_dir: Path):
    cfg = AppConfig(data_dir=tmp_data_dir, active_game="mtg", auto_scan=False)
    cfg.trigger.retry_delay_ms = 0
    cfg.trigger.burst_frames = 1
    catalog_db = CatalogDB(cfg.catalog_db_path)
    collection_db = CollectionDB(cfg.collection_db_path)
    catalog_db.upsert_cards(
        [
            CardRecord(
                game_id="mtg",
                printing_id="fra-254",
                name="Way of the Pyromancer",
                set_code="fra",
                set_name="Reality Fracture",
                collector_number="254",
                rarity="uncommon",
                card_type="Legendary Enchantment",
            )
        ]
    )

    # Rotate _make_textured_card 180 deg so bright title banner sits at the bottom (upside-down card)
    upside_down_crop = cv2.rotate(_make_textured_card("ring"), cv2.ROTATE_180)
    frame = _place_on_desk(upside_down_crop)
    engine = ScannerEngine(
        cfg,
        ReplayCameraSource(frames=[frame, frame]),
        catalog_db,
        collection_db,
        CatalogRegistry.default(),
        VisionPipeline(ocr_backend=_UpsideDownRulesTextOcr()),
        CardMatcher(catalog_db, ThumbnailCache(cfg.thumbs_dir, catalog_db, enabled=False)),
    )

    res = engine.process_single_scan([frame], game_id="mtg")
    assert res["decision"] == "auto_accept"
    assert res["scan"]["name"] == "Way of the Pyromancer"
    assert res["diagnostics"]["geometry"]["rotated_180"] is True

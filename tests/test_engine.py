from pathlib import Path

import cv2
import numpy as np

from card_scanner.camera.replay import ReplayCameraSource
from card_scanner.camera.v4l2 import parse_v4l2_controls
from card_scanner.catalogs.registry import CatalogRegistry
from card_scanner.config import AppConfig
from card_scanner.engine import ScannerEngine
from card_scanner.matching.matcher import CardMatcher
from card_scanner.matching.thumb_cache import ThumbnailCache
from card_scanner.models import CardRecord
from card_scanner.storage.catalog_db import CatalogDB
from card_scanner.storage.collection_db import CollectionDB
from card_scanner.triggers.feeder_stub import MockFeederController
from card_scanner.triggers.motion_settle import MotionSettleTrigger
from card_scanner.vision.pipeline import VisionPipeline


def _make_card_frame(seed_color: tuple[int, int, int] = (170, 150, 130), blurry: bool = False) -> np.ndarray:
    bg = np.full((720, 1280, 3), 24, dtype=np.uint8)
    cw, ch = 252, 352  # 63:88 * 4
    card = np.full((ch, cw, 3), seed_color, dtype=np.uint8)
    cv2.rectangle(card, (6, 6), (cw - 6, ch - 6), (230, 230, 230), 3)
    for y in range(40, ch - 40, 20):
        cv2.line(card, (20, y), (cw - 20, y), (30, 30, 30), 2)
    x0, y0 = (1280 - cw) // 2, (720 - ch) // 2
    bg[y0 : y0 + ch, x0 : x0 + cw] = card
    if blurry:
        bg = cv2.GaussianBlur(bg, (31, 31), 0)
    return bg


def _make_empty_frame() -> np.ndarray:
    return np.full((720, 1280, 3), 24, dtype=np.uint8)


def test_v4l2_control_parser_handles_both_legacy_and_new_kernel_names():
    legacy_output = """
                     brightness 0x00980900 (int)    : min=0 max=255 step=1 default=128 value=128
                       contrast 0x00980901 (int)    : min=0 max=255 step=1 default=128 value=130
                  exposure_auto 0x009a0901 (menu)   : min=0 max=3 default=3 value=1
              exposure_absolute 0x009a0902 (int)    : min=3 max=2047 step=1 default=250 value=166
                     focus_auto 0x009a090c (bool)   : default=1 value=0
                 focus_absolute 0x009a090a (int)    : min=0 max=250 step=5 default=0 value=45
 white_balance_temperature_auto 0x0098090c (bool)   : default=1 value=0
      white_balance_temperature 0x0098091a (int)    : min=2000 max=6500 step=1 default=4000 value=4200
"""
    legacy = {c.name: c for c in parse_v4l2_controls(legacy_output)}
    assert legacy["focus_auto"].driver_name == "focus_auto"
    assert legacy["focus_absolute"].value == 45
    assert legacy["exposure_auto"].driver_name == "exposure_auto"
    assert legacy["white_balance_auto"].driver_name == "white_balance_temperature_auto"

    modern_output = """
                  auto_exposure 0x009a0901 (menu)   : min=0 max=3 default=3 value=1
         exposure_time_absolute 0x009a0902 (int)    : min=3 max=2047 step=1 default=250 value=200
     focus_automatic_continuous 0x009a090c (bool)   : default=1 value=0
                 focus_absolute 0x009a090a (int)    : min=0 max=250 step=5 default=0 value=60
        white_balance_automatic 0x0098090c (bool)   : default=1 value=0
"""
    modern = {c.name: c for c in parse_v4l2_controls(modern_output)}
    assert modern["focus_auto"].driver_name == "focus_automatic_continuous"
    assert modern["exposure_auto"].driver_name == "auto_exposure"
    assert modern["exposure_absolute"].driver_name == "exposure_time_absolute"
    assert modern["white_balance_auto"].driver_name == "white_balance_automatic"


def test_motion_settle_triggers_once_and_ignores_stationary_card():
    trigger = MotionSettleTrigger(settle_ms=400, motion_threshold=8.0, removal_diff_threshold=15.0)
    card1 = _make_card_frame((170, 150, 130))
    empty = _make_empty_frame()
    card2 = _make_card_frame((80, 190, 90))

    fires = 0
    for i in range(15):
        # 15 identical frames over 0..5600ms (every 400ms)
        if trigger.update(card1, has_card=True, timestamp_ms=i * 400.0):
            fires += 1
    assert fires == 1, "Stationary card must trigger exactly once until removed or replaced"

    # Remove card for >= empty_reset_ms (600ms) -> rearms trigger
    assert trigger.update(empty, has_card=False, timestamp_ms=6000.0) is False
    assert trigger.update(empty, has_card=False, timestamp_ms=6650.0) is False

    # Place card 2 and let it settle -> triggers once more
    assert trigger.update(card2, has_card=True, timestamp_ms=6800.0) is False
    assert trigger.update(card2, has_card=True, timestamp_ms=7250.0) is True
    assert trigger.update(card2, has_card=True, timestamp_ms=7800.0) is False


class _StaticOcr:
    def __init__(self, lines: list[tuple[str, float]]) -> None:
        self._lines = lines

    def extract_lines(self, image_bgr: np.ndarray) -> list[tuple[str, float]]:
        return list(self._lines)


def test_scanner_engine_micro_retries_blurry_frame_and_persists_scan(tmp_data_dir: Path):
    cfg = AppConfig(
        data_dir=tmp_data_dir,
        active_game="mtg",
        auto_scan=False,
        save_accepted_scan_images=True,
    )
    cfg.trigger.retry_delay_ms = 0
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

    blurry = _make_card_frame(blurry=True)
    crisp = _make_card_frame(blurry=False)
    cam = ReplayCameraSource(frames=[blurry, crisp, crisp])
    feeder = MockFeederController(mode="continue_with_stack_index")
    ocr = _StaticOcr([("Sol Ring", 0.96), ("0378 U", 0.92), ("CMM • EN", 0.94)])
    matcher = CardMatcher(catalog_db, ThumbnailCache(cfg.thumbs_dir, catalog_db, enabled=False))
    engine = ScannerEngine(
        config=cfg,
        camera=cam,
        catalog_db=catalog_db,
        collection_db=collection_db,
        registry=CatalogRegistry.default(),
        vision=VisionPipeline(ocr_backend=ocr),
        matcher=matcher,
        feeder=feeder,
    )

    events: list[dict] = []
    engine.subscribe(events.append)

    # First frame read from camera is blurry -> engine micro-retries from camera (which next returns crisp)
    first_frame = cam.read_frame()
    assert first_frame is not None
    result = engine.process_single_scan([first_frame], game_id="mtg")
    assert result["decision"] == "auto_accept"
    assert result["scan"]["name"] == "Sol Ring"
    scans = collection_db.list_scans()
    assert len(scans) == 1
    assert scans[0].image_path is not None
    assert (cfg.scans_dir / scans[0].image_path).exists()
    assert any(e["type"] == "scan_accepted" for e in events)
    assert feeder.history[-1] == ("auto_accept", None)


def test_scanner_engine_routes_uncertain_scan_to_review_queue_and_notifies_feeder(tmp_data_dir: Path):
    cfg = AppConfig(data_dir=tmp_data_dir, active_game="mtg", auto_scan=False)
    cfg.trigger.retry_delay_ms = 0
    catalog_db = CatalogDB(cfg.catalog_db_path)
    collection_db = CollectionDB(cfg.collection_db_path)
    catalog_db.upsert_cards(
        [
            CardRecord(game_id="mtg", printing_id="cmm-378", name="Sol Ring", set_code="cmm", collector_number="378"),
            CardRecord(game_id="mtg", printing_id="ltc-284", name="Sol Ring", set_code="ltc", collector_number="284"),
        ]
    )

    crisp = _make_card_frame(blurry=False)
    cam = ReplayCameraSource(frames=[crisp, crisp])
    feeder = MockFeederController(mode="pause_on_review")
    ocr = _StaticOcr([("Sol Ring", 0.91)])  # Ambiguous reprint without collector number or cached thumbs
    matcher = CardMatcher(catalog_db, ThumbnailCache(cfg.thumbs_dir, catalog_db, enabled=False))
    engine = ScannerEngine(
        config=cfg,
        camera=cam,
        catalog_db=catalog_db,
        collection_db=collection_db,
        registry=CatalogRegistry.default(),
        vision=VisionPipeline(ocr_backend=ocr),
        matcher=matcher,
        feeder=feeder,
    )

    events: list[dict] = []
    engine.subscribe(events.append)

    result = engine.process_single_scan([crisp], game_id="mtg")
    assert result["decision"] == "needs_review"
    assert len(collection_db.list_review_items("pending")) == 1
    assert any(e["type"] == "scan_review" for e in events)
    assert feeder.history[-1] == ("needs_review", None)
    assert feeder.paused is True

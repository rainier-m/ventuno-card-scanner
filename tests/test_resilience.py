import time
from pathlib import Path

import numpy as np

from card_scanner.camera.base import CameraSource
from card_scanner.catalogs.registry import CatalogRegistry
from card_scanner.config import AppConfig
from card_scanner.engine import ScannerEngine
from card_scanner.matching.matcher import CardMatcher
from card_scanner.matching.thumb_cache import ThumbnailCache
from card_scanner.models import CameraControlSpec
from card_scanner.storage.catalog_db import CatalogDB
from card_scanner.storage.collection_db import CollectionDB
from card_scanner.vision.pipeline import VisionPipeline


class _FlakyCamera(CameraSource):
    """Returns None for `fail_count` reads until reopened, then returns valid frames."""

    def __init__(self, fail_count: int = 25) -> None:
        self.fail_count = fail_count
        self.reads = 0
        self.open_calls = 0
        self.close_calls = 0
        self._frame = np.full((360, 640, 3), 24, dtype=np.uint8)

    def open(self) -> None:
        self.open_calls += 1

    def read_frame(self) -> np.ndarray | None:
        self.reads += 1
        if self.open_calls < 2 and self.reads <= self.fail_count:
            return None
        return self._frame.copy()

    def get_controls(self) -> list[CameraControlSpec]:
        return []

    def set_control(self, name: str, value: int) -> bool:
        return False

    def close(self) -> None:
        self.close_calls += 1


def test_engine_auto_reopens_camera_after_consecutive_none_frames(tmp_data_dir: Path):
    cfg = AppConfig(data_dir=tmp_data_dir, active_game="mtg", auto_scan=False)
    catalog_db = CatalogDB(cfg.catalog_db_path)
    collection_db = CollectionDB(cfg.collection_db_path)
    cam = _FlakyCamera(fail_count=100)
    engine = ScannerEngine(
        cfg,
        cam,
        catalog_db,
        collection_db,
        CatalogRegistry.default(),
        VisionPipeline(),
        CardMatcher(catalog_db, ThumbnailCache(cfg.thumbs_dir, catalog_db, enabled=False)),
    )
    engine.CAMERA_FAIL_REOPEN_THRESHOLD = 3
    engine.CAMERA_RETRY_SLEEP_S = 0.01

    engine.start()
    try:
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and cam.open_calls < 2:
            time.sleep(0.02)
        assert cam.open_calls >= 2, "Engine should auto-reopen camera after consecutive None reads"
        assert engine.get_metrics()["camera_restarts"] >= 1
        assert engine.get_metrics()["loop_alive"] is True
    finally:
        engine.stop()


def test_engine_loop_survives_processing_exception_without_dying(tmp_data_dir: Path, monkeypatch):
    cfg = AppConfig(data_dir=tmp_data_dir, active_game="mtg", auto_scan=False)
    catalog_db = CatalogDB(cfg.catalog_db_path)
    collection_db = CollectionDB(cfg.collection_db_path)
    cam = _FlakyCamera(fail_count=0)
    engine = ScannerEngine(
        cfg,
        cam,
        catalog_db,
        collection_db,
        CatalogRegistry.default(),
        VisionPipeline(),
        CardMatcher(catalog_db, ThumbnailCache(cfg.thumbs_dir, catalog_db, enabled=False)),
    )

    calls = 0

    def _boom_once(frame):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("simulated OpenCV glitch")
        return None

    monkeypatch.setattr("card_scanner.engine.detect_and_deskew", _boom_once)

    engine.start()
    try:
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and calls < 3:
            time.sleep(0.02)
        assert calls >= 3, "Background scanner loop must stay alive after transient frame error"
        assert engine.get_metrics()["loop_alive"] is True
        assert "simulated OpenCV glitch" in str(engine.get_metrics().get("last_error") or "")
    finally:
        engine.stop()

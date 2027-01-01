from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from card_scanner.camera.base import CameraSource
from card_scanner.catalogs.mtg import MagicAdapter
from card_scanner.catalogs.registry import CatalogRegistry
from card_scanner.config import AppConfig
from card_scanner.engine import ScannerEngine
from card_scanner.matching.matcher import CardMatcher
from card_scanner.matching.thumb_cache import ThumbnailCache
from card_scanner.models import CameraControlSpec, CardRecord
from card_scanner.storage.catalog_db import CatalogDB
from card_scanner.storage.collection_db import CollectionDB
from card_scanner.vision.detector import select_and_denoise_burst
from card_scanner.vision.pipeline import VisionPipeline
from card_scanner.web.app import create_app


def _make_card_frame(width: int = 1280, height: int = 720, seed: int = 42) -> np.ndarray:
    """Create a synthetic desk frame containing a crisp 63x88mm-aspect card."""
    frame = np.full((height, width, 3), 24, dtype=np.uint8)
    # 315 x 440 portrait card centered on dark mat (aspect 0.716)
    x1, y1 = (width - 315) // 2, (height - 440) // 2
    x2, y2 = x1 + 315, y1 + 440
    frame[y1:y2, x1:x2] = (232, 232, 236)
    cv2.rectangle(frame, (x1 + 8, y1 + 8), (x2 - 8, y2 - 8), (35, 35, 45), 3)
    cv2.putText(frame, "Thalia, the Survivor", (x1 + 18, y1 + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 15, 15), 2)
    cv2.rectangle(frame, (x1 + 22, y1 + 65), (x2 - 22, y1 + 245), (70, 125, 190), -1)
    cv2.putText(frame, "U 0205 FRA", (x1 + 18, y2 - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1)
    return frame


class FakeLogitechCamera(CameraSource):
    def __init__(self, frame: np.ndarray) -> None:
        self._frame = frame
        self.call_order: list[tuple[str, int]] = []
        self._controls: dict[str, CameraControlSpec] = {
            "focus_auto": CameraControlSpec(
                name="focus_auto", driver_name="focus_automatic_continuous", kind="bool", min_value=0, max_value=1, step=1, value=1, default=1
            ),
            "focus_absolute": CameraControlSpec(
                name="focus_absolute", driver_name="focus_absolute", kind="int", min_value=0, max_value=250, step=5, value=115, default=0
            ),
            "exposure_auto": CameraControlSpec(
                name="exposure_auto", driver_name="auto_exposure", kind="menu", min_value=0, max_value=3, step=1, value=3, default=3
            ),
            "exposure_absolute": CameraControlSpec(
                name="exposure_absolute", driver_name="exposure_time_absolute", kind="int", min_value=3, max_value=2047, step=1, value=333, default=250
            ),
            "white_balance_auto": CameraControlSpec(
                name="white_balance_auto", driver_name="white_balance_automatic", kind="bool", min_value=0, max_value=1, step=1, value=1, default=1
            ),
            "white_balance_temperature": CameraControlSpec(
                name="white_balance_temperature", driver_name="white_balance_temperature", kind="int", min_value=2000, max_value=6500, step=1, value=4008, default=4000
            ),
            "gain": CameraControlSpec(
                name="gain", driver_name="gain", kind="int", min_value=0, max_value=255, step=1, value=123, default=0
            ),
        }

    def open(self) -> None:
        pass

    def read_frame(self) -> np.ndarray | None:
        return self._frame.copy()

    def get_controls(self) -> list[CameraControlSpec]:
        return list(self._controls.values())

    def set_control(self, name: str, value: int) -> bool:
        self.call_order.append((name, int(value)))
        if name not in self._controls:
            return False
        self._controls[name] = self._controls[name].model_copy(update={"value": int(value)})
        return True

    def close(self) -> None:
        pass


class StubOcr:
    def __init__(self, lines: list[tuple[str, float]]) -> None:
        self._lines = lines

    def extract_lines(self, image_bgr: np.ndarray) -> list[tuple[str, float]]:
        return list(self._lines)


def _build_test_app(tmp_path: Path, ocr_lines: list[tuple[str, float]]):
    data_dir = tmp_path / "data"
    cfg = AppConfig(data_dir=data_dir)
    cfg.camera.profile_path = tmp_path / "config" / "camera_profile.json"
    cfg.trigger.retry_delay_ms = 0
    cfg.trigger.burst_frames = 3
    cfg.matching.lazy_thumb_cache = False
    cfg.matching.min_sharpness = 5.0

    catalog_db = CatalogDB(cfg.catalog_db_path)
    catalog_db.upsert_cards(
        [
            CardRecord(
                game_id="mtg",
                printing_id="fra-205",
                name="Thalia, the Survivor",
                set_code="fra",
                set_name="Reality Fracture",
                collector_number="205",
                card_type="Legendary Creature — Human Soldier",
                price_usd=0.20,
            )
        ]
    )
    collection_db = CollectionDB(cfg.collection_db_path)
    registry = CatalogRegistry([MagicAdapter()])
    frame = _make_card_frame()
    camera = FakeLogitechCamera(frame)
    vision = VisionPipeline(ocr_backend=StubOcr(ocr_lines))
    matcher = CardMatcher(
        catalog_db,
        ThumbnailCache(cfg.thumbs_dir, catalog_db, enabled=False),
        min_sharpness=cfg.matching.min_sharpness,
    )
    engine = ScannerEngine(cfg, camera, catalog_db, collection_db, registry, vision, matcher)
    app = create_app(engine, cfg, start_engine=False)
    return app, engine, camera, cfg


def test_select_and_denoise_burst_averages_stationary_and_skips_moving_frames():
    clean = _make_card_frame()
    rng = np.random.default_rng(123)
    noisy = [
        np.clip(clean.astype(np.int16) + rng.integers(-6, 7, size=clean.shape), 0, 255).astype(np.uint8)
        for _ in range(3)
    ]

    denoised, _, used = select_and_denoise_burst(noisy)
    assert used == 3
    mse_single = float(np.mean((noisy[0].astype(np.float32) - clean.astype(np.float32)) ** 2))
    mse_denoised = float(np.mean((denoised.astype(np.float32) - clean.astype(np.float32)) ** 2))
    assert mse_denoised < mse_single

    # Add a shifted/moving frame -> must be excluded so there is zero ghosting
    moved = np.roll(clean, shift=120, axis=1)
    _, _, used_with_motion = select_and_denoise_burst([noisy[0], noisy[1], moved])
    assert used_with_motion == 2


def test_resolve_review_auto_saves_lossless_training_bundle_and_cleans_temp_raw(tmp_path: Path):
    # Low-confidence garbage OCR triggers Review Queue
    app, engine, _, cfg = _build_test_app(tmp_path, ocr_lines=[("xyz blur", 0.3)])
    client = TestClient(app)

    trig = client.post("/api/scan/trigger").json()
    assert trig["decision"] == "needs_review"
    review = trig["review"]
    assert review["image_path"].endswith(".png")

    # Scan image endpoint serves lossless PNG with image/png media type
    img_resp = client.get(f"/api/scans/{review['image_path']}")
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"] == "image/png"

    # Companion full-resolution raw PNG exists while pending in review queue
    raw_companion = cfg.scans_dir / f"{Path(review['image_path']).stem}_raw.png"
    assert raw_companion.exists()

    # Resolve review item -> promotes full 1080p raw + 945x1320 crop + ROI strips into calibration dir
    res = client.post(
        f"/api/review/{review['id']}/resolve",
        json={"game_id": "mtg", "printing_id": "fra-205", "finish": "foil"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["training_sample_saved"] is True
    assert not raw_companion.exists()  # temporary raw companion cleaned up

    meta_path = Path(body["training_sample_path"])
    assert meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["source"] == "review_correction"
    assert meta["expected_name"] == "Thalia, the Survivor"
    assert meta["expected_set"] == "fra"
    assert meta["expected_collector"] == "205"
    assert meta["finish"] == "foil"
    assert meta["has_full_raw_frame"] is True
    assert meta["crop_shape"] == [1320, 945]
    assert (meta_path.parent / meta["image_file"]).exists()
    assert (meta_path.parent / meta["crop_file"]).exists()
    assert "title" in meta["roi_files"]
    assert "collector" in meta["roi_files"]
    assert "type_line" in meta["roi_files"]
    assert (meta_path.parent / meta["roi_files"]["title"]).exists()
    assert meta["camera_controls"]["focus_absolute"] == 115

    status = client.get("/api/status").json()
    assert status["calibration_counts"] == {"mtg": 1}


def test_save_scan_as_training_sample_uses_cached_full_raw_frame(tmp_path: Path):
    app, _, _, cfg = _build_test_app(
        tmp_path,
        ocr_lines=[("Thalia, the Survivor", 0.99)],
    )
    client = TestClient(app)

    trig = client.post("/api/scan/trigger").json()
    assert trig["decision"] == "auto_accept"
    scan = trig["scan"]
    # By default accepted scans use online artwork and do not bloat data/scans/
    assert scan["image_path"] is None
    assert not cfg.scans_dir.exists() or list(cfg.scans_dir.iterdir()) == []

    # Save Sample still captures the lossless bundle from the in-memory cached raw frame + crop
    resp = client.post(f"/api/collection/{scan['id']}/save-sample")
    assert resp.status_code == 200
    data = resp.json()
    assert data["saved"] is True
    meta = json.loads(Path(data["meta_path"]).read_text(encoding="utf-8"))
    assert meta["source"] == "scan_export"
    assert meta["has_full_raw_frame"] is True
    assert meta["frame_shape"] == [720, 1280]
    assert meta["crop_shape"] == [1320, 945]


def test_lock_manual_camera_controls_disables_auto_preserves_settled_values_and_persists_profile(
    tmp_path: Path,
):
    app, _, camera, cfg = _build_test_app(tmp_path, ocr_lines=[("Thalia, the Survivor", 0.99)])
    client = TestClient(app)

    resp = client.post("/api/camera/lock-manual")
    assert resp.status_code == 200
    data = resp.json()
    assert data["locked"] is True

    # Auto controls must be turned off BEFORE settled absolute values are applied
    names_in_order = [name for name, _ in camera.call_order]
    assert names_in_order.index("focus_auto") < names_in_order.index("focus_absolute")
    assert names_in_order.index("exposure_auto") < names_in_order.index("exposure_absolute")
    assert names_in_order.index("white_balance_auto") < names_in_order.index("white_balance_temperature")

    ctrls = {c["name"]: c["value"] for c in data["controls"]}
    assert ctrls["focus_auto"] == 0
    assert ctrls["focus_absolute"] == 115
    assert ctrls["exposure_auto"] == 1  # V4L2 Manual Mode for menu control
    assert ctrls["exposure_absolute"] == 333
    assert ctrls["white_balance_auto"] == 0
    assert ctrls["white_balance_temperature"] == 4008
    assert ctrls["gain"] == 123

    # Persisted profile reloads cleanly across restarts
    assert cfg.camera.profile_path.exists()
    saved = json.loads(cfg.camera.profile_path.read_text(encoding="utf-8"))
    assert saved["focus_auto"] == 0
    assert saved["exposure_auto"] == 1
    assert saved["focus_absolute"] == 115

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
from card_scanner.models import CandidateMatch, CardRecord, ReviewItem
from card_scanner.storage.catalog_db import CatalogDB
from card_scanner.storage.collection_db import CollectionDB
from card_scanner.vision.pipeline import VisionPipeline
from card_scanner.web.app import create_app


def _make_card_frame() -> np.ndarray:
    bg = np.full((720, 1280, 3), 24, dtype=np.uint8)
    cw, ch = 252, 352
    card = np.full((ch, cw, 3), (175, 155, 135), dtype=np.uint8)
    cv2.rectangle(card, (6, 6), (cw - 6, ch - 6), (235, 235, 235), 3)
    for y in range(40, ch - 40, 22):
        cv2.line(card, (20, y), (cw - 20, y), (35, 35, 35), 2)
    x0, y0 = (1280 - cw) // 2, (720 - ch) // 2
    bg[y0 : y0 + ch, x0 : x0 + cw] = card
    return bg


class _StubOcr:
    def __init__(self, lines: list[tuple[str, float]]) -> None:
        self.lines = lines

    def extract_lines(self, image_bgr: np.ndarray) -> list[tuple[str, float]]:
        return list(self.lines)


def _build_test_app(tmp_data_dir: Path, ocr_lines: list[tuple[str, float]] | None = None):
    cfg = AppConfig(data_dir=tmp_data_dir, active_game="mtg", auto_scan=False)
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
            ),
            CardRecord(
                game_id="cyberpunk",
                printing_id="sd01-wnc-003",
                name="Jackie Welles: Pour One Out For Me",
                set_code="SD01-WNC",
                set_name="Welcome to Night City: The Heist",
                collector_number="003",
                price_usd=5.00,
            ),
        ]
    )

    frame = _make_card_frame()
    cam = ReplayCameraSource(frames=[frame, frame, frame])
    ocr = _StubOcr(ocr_lines or [("Sol Ring", 0.96), ("0378 U", 0.93), ("CMM • EN", 0.95)])
    matcher = CardMatcher(catalog_db, ThumbnailCache(cfg.thumbs_dir, catalog_db, enabled=False))
    engine = ScannerEngine(
        config=cfg,
        camera=cam,
        catalog_db=catalog_db,
        collection_db=collection_db,
        registry=CatalogRegistry.default(),
        vision=VisionPipeline(ocr_backend=ocr),
        matcher=matcher,
    )
    app = create_app(engine, cfg, start_engine=False)
    return app, engine, catalog_db, collection_db


def test_index_and_status_endpoint(tmp_data_dir: Path):
    app, _, _, _ = _build_test_app(tmp_data_dir)
    with TestClient(app) as client:
        r_html = client.get("/")
        assert r_html.status_code == 200
        assert "Ventuno Card Scanner" in r_html.text

        r_status = client.get("/api/status")
        assert r_status.status_code == 200
        body = r_status.json()
        assert body["active_game"] == "mtg"
        assert body["catalog_counts"]["mtg"] == 1
        assert body["catalog_counts"]["cyberpunk"] == 1


def test_manual_scan_collection_patch_delete_and_exports(tmp_data_dir: Path):
    app, _, _, _ = _build_test_app(tmp_data_dir)
    with TestClient(app) as client:
        r_scan = client.post("/api/scan/trigger")
        assert r_scan.status_code == 200
        assert r_scan.json()["decision"] == "auto_accept"
        scan_id = r_scan.json()["scan"]["id"]

        r_col = client.get("/api/collection")
        assert r_col.status_code == 200
        assert len(r_col.json()["items"]) == 1

        r_patch = client.patch(f"/api/collection/{scan_id}", json={"finish": "foil", "quantity": 2})
        assert r_patch.status_code == 200
        assert r_patch.json()["finish"] == "foil"
        assert r_patch.json()["quantity"] == 2

        r_arch = client.get("/api/export/archidekt")
        assert r_arch.status_code == 200
        assert "2,Sol Ring,cmm,378,foil" in r_arch.text

        r_obs = client.get("/api/export/obsidian")
        assert r_obs.status_code == 200
        assert "Sol Ring" in r_obs.text

        r_del = client.delete(f"/api/collection/{scan_id}")
        assert r_del.status_code == 200
        assert len(client.get("/api/collection").json()["items"]) == 0


def test_review_queue_resolve_and_discard(tmp_data_dir: Path):
    app, engine, catalog_db, collection_db = _build_test_app(tmp_data_dir)
    card = catalog_db.get_card("mtg", "cmm-378")
    assert card is not None

    r1 = collection_db.add_review_item(
        ReviewItem(
            session_id=engine.active_session_id,
            game_id="mtg",
            reason="ambiguous_printing",
            raw_ocr_text="Sol Ring",
            confidence=0.72,
            candidates=[CandidateMatch(card=card, score=0.88, name_score=1.0)],
        )
    )
    r2 = collection_db.add_review_item(
        ReviewItem(
            session_id=engine.active_session_id,
            game_id="mtg",
            reason="low_name_score",
            raw_ocr_text="???",
            confidence=0.20,
        )
    )

    with TestClient(app) as client:
        assert len(client.get("/api/review").json()["items"]) == 2

        res = client.post(
            f"/api/review/{r1.id}/resolve",
            json={"game_id": "mtg", "printing_id": "cmm-378", "finish": "nonfoil"},
        )
        assert res.status_code == 200
        assert res.json()["name"] == "Sol Ring"

        disc = client.post(f"/api/review/{r2.id}/discard")
        assert disc.status_code == 200
        assert len(client.get("/api/review").json()["items"]) == 0
        assert len(client.get("/api/collection").json()["items"]) == 1


def test_camera_controls_and_calibration_endpoints(tmp_data_dir: Path):
    app, _, _, _ = _build_test_app(tmp_data_dir)
    with TestClient(app) as client:
        r_ctrls = client.get("/api/camera/controls")
        assert r_ctrls.status_code == 200
        names = [c["name"] for c in r_ctrls.json()["controls"]]
        assert "focus_absolute" in names

        r_set = client.post("/api/camera/controls", json={"name": "focus_absolute", "value": 90})
        assert r_set.status_code == 200
        assert r_set.json()["ok"] is True

        r_sample = client.post(
            "/api/calibrate/sample",
            json={"game_id": "mtg", "expected_name": "Sol Ring", "expected_set": "cmm", "expected_collector": "378"},
        )
        assert r_sample.status_code == 200
        assert r_sample.json()["saved"] is True

        r_bench = client.post("/api/calibrate/benchmark", json={"game_id": "mtg"})
        assert r_bench.status_code == 200
        assert r_bench.json()["total"] == 1
        assert r_bench.json()["name_correct"] == 1


def test_websocket_receives_live_scan_event(tmp_data_dir: Path):
    app, _, _, _ = _build_test_app(tmp_data_dir)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/events") as ws:
            r = client.post("/api/scan/trigger")
            assert r.status_code == 200
            msg = ws.receive_json()
            assert msg["type"] == "scan_accepted"
            assert msg["scan"]["name"] == "Sol Ring"

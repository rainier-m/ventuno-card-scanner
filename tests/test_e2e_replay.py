from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from card_scanner.camera.replay import ReplayCameraSource
from card_scanner.catalogs.cyberpunk import CyberpunkAdapter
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


def _make_coded_card_frame(blue_marker: int) -> np.ndarray:
    bg = np.full((720, 1280, 3), 24, dtype=np.uint8)
    cw, ch = 252, 352
    card = np.full((ch, cw, 3), (blue_marker, 150, 130), dtype=np.uint8)
    cv2.rectangle(card, (6, 6), (cw - 6, ch - 6), (235, 235, 235), 3)
    for y in range(40, ch - 40, 22):
        cv2.line(card, (20, y), (cw - 20, y), (35, 35, 35), 2)
    x0, y0 = (1280 - cw) // 2, (720 - ch) // 2
    bg[y0 : y0 + ch, x0 : x0 + cw] = card
    return bg


class _MultiCardStubOcr:
    def extract_lines(self, image_bgr: np.ndarray) -> list[tuple[str, float]]:
        b = float(np.mean(image_bgr[:, :, 0]))
        if b > 185:
            return [("Sol Ring", 0.96), ("0378 U", 0.94), ("CMM • EN", 0.95)]
        if b > 110:
            return [("Jackie Welles: Pour One Out For Me", 0.95), ("SD01-WNC 003", 0.93)]
        return [("Sol Ring", 0.91)]  # Ambiguous reprint -> review queue


def test_e2e_multi_game_scan_review_and_export_flow(tmp_data_dir: Path):
    cfg = AppConfig(data_dir=tmp_data_dir, active_game="mtg", auto_scan=False)
    cfg.trigger.retry_delay_ms = 0
    cfg.trigger.burst_frames = 1

    catalog_db = CatalogDB(cfg.catalog_db_path)
    collection_db = CollectionDB(cfg.collection_db_path)

    # Seed MTG (including reprint pair) and bundled Cyberpunk TCG seed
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
                game_id="mtg",
                printing_id="ltc-284",
                name="Sol Ring",
                set_code="ltc",
                set_name="Tales of Middle-earth Commander",
                collector_number="284",
                price_usd=2.10,
            ),
        ]
    )
    cpk = CyberpunkAdapter(seed_path=Path("data/seeds/cyberpunk_wnc_seed.json"))
    assert cpk.sync(catalog_db) >= 30

    # Replay sequence: MTG exact -> Cyberpunk Starter Legend -> Ambiguous MTG reprint (retry consumes 1 extra frame)
    frames = [
        _make_coded_card_frame(210),  # MTG CMM #378
        _make_coded_card_frame(140),  # Cyberpunk Jackie Welles
        _make_coded_card_frame(60),   # Ambiguous Sol Ring
        _make_coded_card_frame(60),   # Retry frame for ambiguous Sol Ring
    ]
    cam = ReplayCameraSource(frames=frames, loop=False)
    matcher = CardMatcher(catalog_db, ThumbnailCache(cfg.thumbs_dir, catalog_db, enabled=False))
    engine = ScannerEngine(
        config=cfg,
        camera=cam,
        catalog_db=catalog_db,
        collection_db=collection_db,
        registry=CatalogRegistry.default(seed_path=Path("data/seeds/cyberpunk_wnc_seed.json")),
        vision=VisionPipeline(ocr_backend=_MultiCardStubOcr()),
        matcher=matcher,
    )
    app = create_app(engine, cfg, start_engine=False)

    with TestClient(app) as client:
        # 1. Scan MTG Sol Ring (CMM #378)
        r1 = client.post("/api/scan/trigger")
        assert r1.status_code == 200
        assert r1.json()["decision"] == "auto_accept"
        assert r1.json()["scan"]["printing_id"] == "cmm-378"

        # 2. Switch to Cyberpunk TCG and scan Jackie Welles
        r_sw = client.post("/api/settings", json={"active_game": "cyberpunk"})
        assert r_sw.status_code == 200
        r2 = client.post("/api/scan/trigger")
        assert r2.status_code == 200
        assert r2.json()["decision"] == "auto_accept"
        assert r2.json()["scan"]["name"] == "Jackie Welles: Pour One Out For Me"

        # 3. Switch back to MTG and scan ambiguous Sol Ring -> Review Queue
        client.post("/api/settings", json={"active_game": "mtg"})
        r3 = client.post("/api/scan/trigger")
        assert r3.status_code == 200
        assert r3.json()["decision"] == "needs_review"
        review_id = r3.json()["review"]["id"]

        # 4. Resolve Review Queue item as LTC #284 foil
        r_res = client.post(
            f"/api/review/{review_id}/resolve",
            json={"game_id": "mtg", "printing_id": "ltc-284", "finish": "foil"},
        )
        assert r_res.status_code == 200

        # 5. Verify Archidekt CSV & Obsidian Markdown exports contain all expected cards
        arch = client.get("/api/export/archidekt").text
        assert "1,Sol Ring,cmm,378," in arch
        assert "1,Sol Ring,ltc,284,foil" in arch
        assert "Jackie Welles" not in arch  # Archidekt is MTG-only

        obs = client.get("/api/export/obsidian").text
        assert "total_cards: 3" in obs
        assert "Sol Ring" in obs
        assert "Jackie Welles: Pour One Out For Me" in obs

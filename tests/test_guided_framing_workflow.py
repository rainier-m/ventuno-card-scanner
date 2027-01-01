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
    assert 'id="col-select-all"' in html
    assert 'id="col-bulk-del-btn"' in html
    assert 'id="col-binder-select"' in html
    assert 'id="col-new-binder-btn"' in html
    assert 'id="col-dedup-btn"' in html
    assert 'id="col-clear-older-btn"' in html
    assert 'id="col-sort"' in html
    assert 'id="storage-badge"' in html
    assert 'id="prune-scans-btn"' in html
    assert 'id="reassign-save-btn"' in html
    assert 'id="reassign-qty"' in html
    assert 'id="reassign-selected-note"' in html
    assert 'id="binder-sort"' in html
    assert 'id="binder-color-bar"' in html
    assert 'id="mtg-color-group"' in html
    assert 'id="cpk-color-group"' in html
    assert 'data-color="CPK:R"' in html
    assert 'data-color="CPK:Y"' in html
    assert 'data-color="CPK:G"' in html
    assert 'data-color="CPK:B"' in html
    assert 'id="binder-color-mode"' in html
    assert "cardImageUrl" in js
    assert "saveReassignModal" in js
    assert "compareSetAndNumber" in js
    assert "manaColorSortKey" in js
    assert "matchesManaColorFilter" in js
    assert "CPK_COLOR_ORDER" in js
    assert "updateColorFilterVisibility" in js
    assert "/api/storage/prune-scans" in js
    css = Path("src/card_scanner/web/static/styles.css").read_text(encoding="utf-8")
    assert "width: 94%;" in css
    assert "min-width: 800px;" in css
    assert "grid-template-columns: minmax(0, 58fr) minmax(0, 42fr);" in css
    assert "table-layout: fixed;" in css


def test_collection_bulk_delete_deduplicate_clear_older_and_bulk_binder(tmp_path: Path):
    from card_scanner.models import ScanRecord

    cfg = AppConfig(data_dir=tmp_path / "data")
    catalog_db = CatalogDB(cfg.catalog_db_path)
    collection_db = CollectionDB(cfg.collection_db_path)
    engine = ScannerEngine(
        cfg,
        ReplayCameraSource(frames=[_make_centered_card_frame()]),
        catalog_db,
        collection_db,
        CatalogRegistry([MagicAdapter()]),
        VisionPipeline(ocr_backend=_StubOcr()),
        CardMatcher(catalog_db, ThumbnailCache(cfg.thumbs_dir, catalog_db, enabled=False)),
    )
    client = TestClient(create_app(engine, cfg, start_engine=False))
    sid = engine.active_session_id

    # Seed older scans (Dec 27) + duplicate scans + new scan (Jan 1)
    s_old_1 = collection_db.add_scan(
        ScanRecord(
            session_id=sid, game_id="mtg", printing_id="fra-87", name="Identity Echo",
            set_code="fra", collector_number="87", finish="nonfoil", price_usd=0.37,
            created_at="2026-12-27T02:30:00+00:00",
        )
    )
    s_old_dup = collection_db.add_scan(
        ScanRecord(
            session_id=sid, game_id="mtg", printing_id="fra-87", name="Identity Echo",
            set_code="fra", collector_number="87", finish="nonfoil", price_usd=0.37,
            created_at="2026-12-27T02:35:00+00:00",
        )
    )
    s_old_other = collection_db.add_scan(
        ScanRecord(
            session_id=sid, game_id="mtg", printing_id="fra-144", name="Primal Witchstalker",
            set_code="fra", collector_number="144", finish="nonfoil", price_usd=0.19,
            created_at="2026-12-27T02:40:00+00:00",
        )
    )
    s_today = collection_db.add_scan(
        ScanRecord(
            session_id=sid, game_id="mtg", printing_id="fra-92", name="Skilled Battlecarver",
            set_code="fra", collector_number="92", finish="nonfoil", price_usd=0.04,
            created_at="2027-01-01T14:14:00+00:00",
        )
    )

    # 1. Deduplicate removes the older duplicate of Identity Echo (keeps newest)
    dedup = client.post("/api/collection/deduplicate", json={"session_id": sid}).json()
    assert dedup["removed"] == 1
    remaining_ids = {i["id"] for i in client.get("/api/collection").json()["items"]}
    assert remaining_ids == {s_old_dup.id, s_old_other.id, s_today.id}

    # 2. Bulk-add selected scans to Main Binder
    binder = client.get("/api/binders").json()["binders"][0]
    bulk_b = client.post(
        "/api/collection/bulk-add-binder",
        json={"ids": [s_old_dup.id, s_today.id], "binder_id": binder["id"]},
    ).json()
    assert bulk_b["added"] == 2
    assert bulk_b["total_binder_cards"] == 2

    # 3. Clear older than 2027-01-01 removes Dec 27 scans while preserving Jan 1 scan AND Binder cards!
    cleared = client.post(
        "/api/collection/clear",
        json={"session_id": sid, "before_iso": "2027-01-01T00:00:00+00:00"},
    ).json()
    assert cleared["removed"] == 2
    items = client.get("/api/collection").json()["items"]
    assert [i["id"] for i in items] == [s_today.id]
    assert client.get("/api/binders").json()["total_binder_cards"] == 2

    # 4. Bulk delete removes remaining selected ID
    bdel = client.post("/api/collection/bulk-delete", json={"ids": [s_today.id]}).json()
    assert bdel["deleted"] == 1
    assert client.get("/api/collection").json()["items"] == []


def test_online_card_artwork_enrichment_zero_disk_bloat_and_prune_storage(tmp_path: Path):
    from card_scanner.models import ReviewItem

    assert AppConfig().save_accepted_scan_images is False
    loaded = AppConfig.load(Path("config/default_config.yaml"))
    assert loaded.save_accepted_scan_images is False

    cfg = AppConfig(data_dir=tmp_path / "data")
    cfg.trigger.retry_delay_ms = 0
    cfg.trigger.burst_frames = 2
    cfg.matching.lazy_thumb_cache = False
    cfg.matching.min_sharpness = 5.0

    small_uri = "https://cards.scryfall.io/small/front/a/b/ab123.jpg"
    expected_large = "https://cards.scryfall.io/normal/front/a/b/ab123.jpg"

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
                image_uri=small_uri,
            )
        ]
    )
    collection_db = CollectionDB(cfg.collection_db_path)
    engine = ScannerEngine(
        cfg,
        ReplayCameraSource(frames=[_make_centered_card_frame()]),
        catalog_db,
        collection_db,
        CatalogRegistry([MagicAdapter()]),
        VisionPipeline(ocr_backend=_StubOcr()),
        CardMatcher(catalog_db, ThumbnailCache(cfg.thumbs_dir, catalog_db, enabled=False), min_sharpness=5.0),
    )
    client = TestClient(create_app(engine, cfg, start_engine=False))

    # 1. Accepted scan returns online artwork URLs and writes 0 PNGs to data/scans/
    trig = client.post("/api/scan/trigger").json()
    assert trig["decision"] == "auto_accept"
    scan = trig["scan"]
    assert scan["image_path"] is None
    assert scan["online_image_url"] == small_uri
    assert scan["online_image_large_url"] == expected_large
    assert not cfg.scans_dir.exists() or list(cfg.scans_dir.iterdir()) == []

    # 2. Collection & Binder items are both enriched with online artwork URLs
    col_items = client.get("/api/collection").json()["items"]
    assert len(col_items) == 1
    assert col_items[0]["online_image_url"] == small_uri
    assert col_items[0]["online_image_large_url"] == expected_large

    binder = client.get("/api/binders").json()["binders"][0]
    add_b = client.post(
        f"/api/binders/{binder['id']}/items/from-scan",
        json={"scan_id": scan["id"], "quantity": 1},
    ).json()
    assert add_b["item"]["online_image_url"] == small_uri
    assert add_b["item"]["online_image_large_url"] == expected_large

    b_items = client.get(f"/api/binders/{binder['id']}/items").json()["items"]
    assert b_items[0]["online_image_url"] == small_uri
    assert b_items[0]["online_image_large_url"] == expected_large

    # 3. Pruning removes old local scan_*.png files while preserving pending review crop + raw companion
    cfg.scans_dir.mkdir(parents=True, exist_ok=True)
    old_scan_1 = cfg.scans_dir / "scan_111_aaa.png"
    old_scan_2 = cfg.scans_dir / "scan_222_bbb.png"
    pending_crop = cfg.scans_dir / "review_333_ccc.png"
    pending_raw = cfg.scans_dir / "review_333_ccc_raw.png"
    for p in (old_scan_1, old_scan_2, pending_crop, pending_raw):
        p.write_bytes(b"x" * 2048)

    collection_db.add_review_item(
        ReviewItem(
            session_id=engine.active_session_id,
            game_id="mtg",
            reason="low_confidence",
            raw_ocr_text="??",
            confidence=0.2,
            image_path=pending_crop.name,
            candidates=[],
        )
    )

    stats = client.get("/api/storage/scans").json()
    assert stats["file_count"] == 4
    assert stats["prunable_count"] == 2

    pruned = client.post("/api/storage/prune-scans").json()
    assert pruned["deleted_files"] == 2
    assert not old_scan_1.exists()
    assert not old_scan_2.exists()
    assert pending_crop.exists()
    assert pending_raw.exists()
    assert pruned["scans_storage"]["file_count"] == 2
    assert pruned["scans_storage"]["prunable_count"] == 0

    # 4. Fix / Edit modal endpoints: PATCH finish+quantity, and reassign with quantity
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
                image_uri="https://cards.scryfall.io/small/front/1/2/1234.jpg",
            )
        ]
    )
    patched = client.patch(
        f"/api/collection/{scan['id']}",
        json={"finish": "foil", "quantity": 3},
    ).json()
    assert patched["finish"] == "foil"
    assert patched["quantity"] == 3

    reassigned = client.post(
        f"/api/collection/{scan['id']}/reassign",
        json={"game_id": "mtg", "printing_id": "cmm-378", "finish": "etched", "quantity": 2},
    ).json()
    assert reassigned["name"] == "Sol Ring"
    assert reassigned["finish"] == "etched"
    assert reassigned["quantity"] == 2
    assert reassigned["online_image_large_url"] == "https://cards.scryfall.io/normal/front/1/2/1234.jpg"

    # 5. Binder items include colors, card_type, and rarity for sorting & mana color filtering
    catalog_db.upsert_cards(
        [
            CardRecord(
                game_id="mtg",
                printing_id="fra-205",
                name="Thalia, the Survivor",
                set_code="fra",
                set_name="Reality Fracture",
                collector_number="205",
                rarity="rare",
                card_type="Legendary Creature — Human Soldier",
                colors=["W", "G"],
                price_usd=2.50,
            ),
            CardRecord(
                game_id="mtg",
                printing_id="fra-260",
                name="Plains",
                set_code="fra",
                set_name="Reality Fracture",
                collector_number="260",
                rarity="common",
                card_type="Basic Land — Plains",
                colors=[],
                price_usd=0.25,
            ),
        ]
    )
    add_wg = client.post(
        f"/api/binders/{binder['id']}/items/from-card",
        json={"game_id": "mtg", "printing_id": "fra-205", "quantity": 1, "finish": "nonfoil"},
    ).json()
    assert add_wg["item"]["colors"] == ["W", "G"]
    assert add_wg["item"]["rarity"] == "rare"
    assert "Creature" in add_wg["item"]["card_type"]

    client.post(
        f"/api/binders/{binder['id']}/items/from-card",
        json={"game_id": "mtg", "printing_id": "fra-260", "quantity": 2, "finish": "nonfoil"},
    )
    enriched_binder_items = {
        it["printing_id"]: it
        for it in client.get(f"/api/binders/{binder['id']}/items").json()["items"]
    }
    assert enriched_binder_items["fra-205"]["colors"] == ["W", "G"]
    assert enriched_binder_items["fra-260"]["colors"] == []
    assert "Land" in enriched_binder_items["fra-260"]["card_type"]

    # 6. Review Queue defaults to newest item first (and status.latest_pending_review matches it)
    r_newer = collection_db.add_review_item(
        ReviewItem(
            session_id=engine.active_session_id,
            game_id="mtg",
            reason="ambiguous_printing",
            raw_ocr_text="Newer Review Card",
            confidence=0.62,
            image_path=None,
            candidates=[],
        )
    )
    rev_items = client.get("/api/review").json()["items"]
    assert len(rev_items) == 2
    assert rev_items[0]["id"] == r_newer.id
    assert rev_items[0]["raw_ocr_text"] == "Newer Review Card"
    assert rev_items[0]["id"] > rev_items[1]["id"]
    status_after = client.get("/api/status").json()
    assert status_after["latest_pending_review"]["id"] == r_newer.id

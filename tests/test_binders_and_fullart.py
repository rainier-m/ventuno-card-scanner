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
from card_scanner.models import CardRecord, OcrExtraction, ScanRecord
from card_scanner.storage.catalog_db import CatalogDB
from card_scanner.storage.collection_db import CollectionDB
from card_scanner.vision.detector import detect_and_deskew
from card_scanner.vision.pipeline import VisionPipeline
from card_scanner.web.app import create_app


def _make_card_frame() -> np.ndarray:
    frame = np.full((720, 1280, 3), 24, dtype=np.uint8)
    x1, y1 = (1280 - 315) // 2, (720 - 440) // 2
    frame[y1 : y1 + 440, x1 : x1 + 315] = (232, 232, 236)
    cv2.rectangle(frame, (x1 + 8, y1 + 8), (x1 + 307, y1 + 432), (35, 35, 45), 3)
    return frame


class _StubOcr:
    def __init__(self, lines: list[tuple[str, float]]) -> None:
        self._lines = lines

    def extract_lines(self, image_bgr: np.ndarray) -> list[tuple[str, float]]:
        return list(self._lines)


def test_binders_full_lifecycle_add_from_scan_increment_merge_and_export(tmp_path: Path):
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
                printing_id="fra-437",
                name="Carnivorous Cultivator // Enroot",
                set_code="fra",
                set_name="Reality Fracture",
                collector_number="437",
                price_usd=0.80,
            ),
            CardRecord(
                game_id="mtg",
                printing_id="fra-271",
                name="Plains",
                set_code="fra",
                set_name="Reality Fracture",
                collector_number="271",
                price_usd=0.35,
            ),
        ]
    )
    collection_db = CollectionDB(cfg.collection_db_path)
    engine = ScannerEngine(
        cfg,
        ReplayCameraSource(frames=[_make_card_frame()]),
        catalog_db,
        collection_db,
        CatalogRegistry([MagicAdapter()]),
        VisionPipeline(ocr_backend=_StubOcr([("xyz blur", 0.2)])),
        CardMatcher(catalog_db, ThumbnailCache(cfg.thumbs_dir, catalog_db, enabled=False), min_sharpness=5.0),
    )
    app = create_app(engine, cfg, start_engine=False)
    client = TestClient(app)

    # Default Main Binder is created automatically
    b_list = client.get("/api/binders").json()
    assert len(b_list["binders"]) == 1
    assert b_list["binders"][0]["name"] == "Main Binder"

    # Create a custom Foil Showcase binder
    created = client.post(
        "/api/binders",
        json={"name": "Foil Showcase", "kind": "binder", "game_id": "mtg"},
    ).json()
    binder_id = created["id"]

    # Add a confirmed scan to collection and send it to the binder twice -> quantity increments to 2
    scan = collection_db.add_scan(
        ScanRecord(
            session_id=engine.active_session_id,
            game_id="mtg",
            printing_id="fra-437",
            name="Carnivorous Cultivator // Enroot",
            set_code="fra",
            set_name="Reality Fracture",
            collector_number="437",
            finish="foil",
            price_usd=0.80,
            image_path="scan_test.png",
        )
    )
    r1 = client.post(
        f"/api/binders/{binder_id}/items/from-scan",
        json={"scan_id": scan.id, "finish": "foil"},
    ).json()
    assert r1["item"]["quantity"] == 1
    r2 = client.post(
        f"/api/binders/{binder_id}/items/from-scan",
        json={"scan_id": scan.id, "finish": "foil"},
    ).json()
    assert r2["item"]["quantity"] == 2
    assert r2["binder"]["total_cards"] == 2
    assert r2["binder"]["unique_cards"] == 1
    assert r2["binder"]["estimated_value_usd"] == 1.6

    # Adding same printing as nonfoil creates a separate slot, then switching finish to foil merges to 3
    r_nf = client.post(
        f"/api/binders/{binder_id}/items/from-scan",
        json={"scan_id": scan.id, "finish": "nonfoil"},
    ).json()
    assert r_nf["binder"]["unique_cards"] == 2
    merged = client.patch(
        f"/api/binders/items/{r_nf['item']['id']}",
        json={"finish": "foil"},
    ).json()
    assert merged["quantity"] == 3

    # Review resolve with binder_id adds straight into the binder in one call
    trig = client.post("/api/scan/trigger").json()
    assert trig["decision"] == "needs_review"
    rev_id = trig["review"]["id"]
    resolved = client.post(
        f"/api/review/{rev_id}/resolve",
        json={"game_id": "mtg", "printing_id": "fra-271", "finish": "foil", "binder_id": binder_id},
    ).json()
    assert resolved["binder_item"]["name"] == "Plains"
    assert resolved["binder_item"]["binder_id"] == binder_id

    # Binder exports work cleanly in Archidekt CSV, Generic CSV, JSON, and Obsidian MD
    arch = client.get(f"/api/binders/{binder_id}/export/archidekt")
    assert arch.status_code == 200
    assert "3,Carnivorous Cultivator // Enroot,fra,437,foil" in arch.text
    assert "1,Plains,fra,271,foil" in arch.text

    md = client.get(f"/api/binders/{binder_id}/export/obsidian")
    assert md.status_code == 200
    assert "# Foil Showcase" in md.text
    assert "Carnivorous Cultivator // Enroot" in md.text

    # Status reports total binder cards
    st = client.get("/api/status").json()
    assert st["total_binder_cards"] == 4

    # Deleting binder cleans up items
    assert client.delete(f"/api/binders/{binder_id}").status_code == 200
    assert client.get(f"/api/binders/{binder_id}/items").status_code == 404


def test_detect_and_deskew_finds_borderless_pastel_full_art_card_on_blue_mat():
    # Blue playmat (BGR ~ 160, 140, 115 -> luminance ~138)
    bg = np.full((720, 1280, 3), (160, 140, 115), dtype=np.uint8)
    # Borderless pastel peach card with nearly identical luminance (~140) but strong color contrast (LAB a/b)!
    x1, y1, cw, ch = 460, 120, 340, 475
    bg[y1 : y1 + ch, x1 : x1 + cw] = (112, 132, 178)
    # Soft internal art variation (no black outer border!)
    cv2.circle(bg, (x1 + cw // 2, y1 + ch // 2), 95, (125, 145, 185), -1)

    detected = detect_and_deskew(bg)
    assert detected is not None
    assert detected.warped_bgr.shape == (880, 630, 3)
    assert 0.62 <= detected.aspect_ratio <= 0.80


def test_matcher_finds_exact_basic_land_plains_among_many_printings_by_collector_number(tmp_data_dir: Path):
    db = CatalogDB(tmp_data_dir / "catalog.db")
    # Insert 60 different Plains printings (> search_by_name limit=40)
    plains_cards = [
        CardRecord(
            game_id="mtg",
            printing_id=f"set{i:02d}-{i + 1}",
            name="Plains",
            set_code=f"s{i:02d}",
            collector_number=str(i + 1),
            card_type="Basic Land — Plains",
        )
        for i in range(60)
    ]
    plains_cards.append(
        CardRecord(
            game_id="mtg",
            printing_id="fra-271",
            name="Plains",
            set_code="fra",
            set_name="Reality Fracture",
            collector_number="271",
            card_type="Basic Land — Plains",
            price_usd=0.35,
        )
    )
    db.upsert_cards(plains_cards)

    matcher = CardMatcher(db, ThumbnailCache(tmp_data_dir / "thumbs", db, enabled=False))
    ext = OcrExtraction(
        game_id="mtg",
        title_text="Plains",
        set_code=None,
        collector_number="0271",
        type_line="Basic Land — Plains",
        raw_lines=["Plains", "Basic Land — Plains", "0271"],
        ocr_confidence=0.98,
    )
    res = matcher.match("mtg", ext)
    assert res.decision == "auto_accept"
    assert res.matched_card is not None
    assert res.matched_card.printing_id == "fra-271"


def test_mtg_token_leviathan_t0006_fra_maps_to_tfra_and_auto_accepts(tmp_data_dir: Path):
    db = CatalogDB(tmp_data_dir / "catalog.db")
    db.upsert_cards(
        [
            CardRecord(
                game_id="mtg",
                printing_id="tfra-6",
                name="Leviathan",
                set_code="tfra",
                set_name="Reality Fracture Tokens",
                collector_number="6",
                card_type="Token Creature — Leviathan",
            ),
            CardRecord(
                game_id="mtg",
                printing_id="4bb-80",
                name="Leviathan",
                set_code="4bb",
                set_name="Fourth Edition Foreign Black Border",
                collector_number="80",
                card_type="Creature — Leviathan",
                price_usd=7.50,
            ),
            CardRecord(
                game_id="mtg",
                printing_id="drk-30",
                name="Leviathan",
                set_code="drk",
                set_name="The Dark",
                collector_number="30",
                card_type="Creature — Leviathan",
                price_usd=9.31,
            ),
        ]
    )

    adapter = MagicAdapter()
    # Exact live OCR output from Ventuno Q on Reality Fracture Leviathan Token!
    ext = adapter.parse_ocr_lines(
        lines=["LEVI", "ATL", "T0006", "FRA", "EN", "MAXIME", "MINARD"],
        roi_texts={
            "title": "LEVI ATL",
            "type_line": "",
            "collector": "T0006\nFRA EN MAXIME MINARD",
        },
    )
    assert ext.collector_number == "0006"
    assert ext.set_code == "TFRA"
    assert ext.metadata.get("is_token") is True

    matcher = CardMatcher(db, ThumbnailCache(tmp_data_dir / "thumbs", db, enabled=False))
    res = matcher.match("mtg", ext)
    assert res.decision == "auto_accept"
    assert res.matched_card is not None
    assert res.matched_card.printing_id == "tfra-6"
    assert res.matched_card.set_code == "tfra"


def test_reassign_and_reopen_after_bad_review_preserves_image_and_saves_sample(tmp_path: Path):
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
                printing_id="vow-195",
                name="Cultivator Colossus",
                set_code="vow",
                set_name="Innistrad: Crimson Vow",
                collector_number="195",
                price_usd=6.36,
            ),
            CardRecord(
                game_id="mtg",
                printing_id="fra-437",
                name="Carnivorous Cultivator // Enroot",
                set_code="fra",
                set_name="Reality Fracture",
                collector_number="437",
                price_usd=0.80,
            ),
        ]
    )
    collection_db = CollectionDB(cfg.collection_db_path)
    engine = ScannerEngine(
        cfg,
        ReplayCameraSource(frames=[_make_card_frame()]),
        catalog_db,
        collection_db,
        CatalogRegistry([MagicAdapter()]),
        VisionPipeline(ocr_backend=_StubOcr([("blurry", 0.2)])),
        CardMatcher(catalog_db, ThumbnailCache(cfg.thumbs_dir, catalog_db, enabled=False), min_sharpness=5.0),
    )
    app = create_app(engine, cfg, start_engine=False)
    client = TestClient(app)

    # 1. Scan goes to review, user accidentally picks Cultivator Colossus
    trig = client.post("/api/scan/trigger").json()
    rev_id = trig["review"]["id"]
    bad_scan = client.post(
        f"/api/review/{rev_id}/resolve",
        json={"game_id": "mtg", "printing_id": "vow-195", "finish": "foil"},
    ).json()
    assert bad_scan["name"] == "Cultivator Colossus"
    orig_image = bad_scan["image_path"]

    # 2. Direct Fix / Reassign in place to Carnivorous Cultivator // Enroot (FRA #437)
    fixed = client.post(
        f"/api/collection/{bad_scan['id']}/reassign",
        json={"game_id": "mtg", "printing_id": "fra-437", "finish": "foil"},
    ).json()
    assert fixed["id"] == bad_scan["id"]
    assert fixed["name"] == "Carnivorous Cultivator // Enroot"
    assert fixed["set_code"] == "fra"
    assert fixed["collector_number"] == "437"
    assert fixed["image_path"] == orig_image
    assert fixed["training_sample_saved"] is True

    # 3. Reopen back to Review Queue removes it from scanned_cards and restores a pending review with same image
    reopened = client.post(f"/api/collection/{fixed['id']}/reopen-review").json()
    assert reopened["status"] == "pending"
    assert reopened["image_path"] == orig_image
    assert "Carnivorous Cultivator // Enroot" in reopened["raw_ocr_text"]
    assert client.get("/api/collection").json()["items"] == []
    assert len(client.get("/api/review").json()["items"]) == 1


def test_matcher_finds_beast_token_in_tfra_when_collector_number_is_missed(tmp_data_dir: Path):
    db = CatalogDB(tmp_data_dir / "catalog.db")
    db.upsert_cards(
        [
            CardRecord(
                game_id="mtg",
                printing_id="tmed-w1",
                name="Beast",
                set_code="tmed",
                set_name="Mythic Edition Tokens",
                collector_number="W1",
                card_type="Token Creature — Beast",
            ),
            CardRecord(
                game_id="mtg",
                printing_id="tm15-5",
                name="Beast",
                set_code="tm15",
                set_name="Magic 2015 Tokens",
                collector_number="5",
                card_type="Token Creature — Beast",
            ),
            CardRecord(
                game_id="mtg",
                printing_id="tfra-10",
                name="Beast",
                set_code="tfra",
                set_name="Reality Fracture Tokens",
                collector_number="10",
                card_type="Token Creature — Beast",
            ),
        ]
    )
    matcher = CardMatcher(db, ThumbnailCache(tmp_data_dir / "thumbs", db, enabled=False))
    ext = OcrExtraction(
        game_id="mtg",
        title_text="BEAST",
        set_code="FRA",
        collector_number=None,
        type_line="",
        raw_lines=["BEAST", "FRA·EN", "SIMON DOMINIC"],
        ocr_confidence=0.97,
    )
    res = matcher.match("mtg", ext)
    assert res.decision == "auto_accept"
    assert res.matched_card is not None
    assert res.matched_card.printing_id == "tfra-10"


def test_one_off_add_card_directly_to_binder_and_ui_hooks(tmp_path: Path):
    cfg = AppConfig(data_dir=tmp_path / "data")
    catalog_db = CatalogDB(cfg.catalog_db_path)
    catalog_db.upsert_cards(
        [
            CardRecord(
                game_id="mtg",
                printing_id="tfra-10",
                name="Beast",
                set_code="tfra",
                set_name="Reality Fracture Tokens",
                collector_number="10",
                card_type="Token Creature — Beast",
            )
        ]
    )
    collection_db = CollectionDB(cfg.collection_db_path)
    engine = ScannerEngine(
        cfg,
        ReplayCameraSource(frames=[_make_card_frame()]),
        catalog_db,
        collection_db,
        CatalogRegistry([MagicAdapter()]),
        VisionPipeline(ocr_backend=_StubOcr([])),
        CardMatcher(catalog_db, ThumbnailCache(cfg.thumbs_dir, catalog_db, enabled=False)),
    )
    client = TestClient(create_app(engine, cfg, start_engine=False))

    b = client.get("/api/binders").json()["binders"][0]
    added = client.post(
        f"/api/binders/{b['id']}/items/from-card",
        json={"game_id": "mtg", "printing_id": "tfra-10", "quantity": 2, "finish": "foil"},
    ).json()
    assert added["item"]["name"] == "Beast"
    assert added["item"]["quantity"] == 2
    assert added["item"]["finish"] == "foil"

    html = Path("src/card_scanner/web/static/index.html").read_text(encoding="utf-8")
    assert 'id="last-review-binder-select"' in html
    assert 'id="last-review-search"' in html
    assert 'id="binder-quick-add"' in html


def test_detect_and_deskew_locks_tightly_when_card_touches_top_edge_near_mat_stitching():
    # Light-blue playmat + bottom wood desk edge + stitching seam (matches live Cyclops desk)
    bg = np.full((1080, 1920, 3), (148, 127, 111), dtype=np.uint8)
    bg[930:, :] = (110, 130, 155)  # wood desk below mat
    cv2.line(bg, (0, 925), (1920, 925), (85, 80, 75), 6)  # playmat stitching seam

    # Landscape black-bordered card touching the very top pixel (y = 0) of the frame!
    x1, y1, cw, ch = 320, 0, 1320, 905
    bg[y1 : y1 + ch, x1 : x1 + cw] = (20, 20, 22)  # black card border
    bg[y1 + 26 : y1 + ch - 26, x1 + 26 : x1 + cw - 26] = (210, 215, 225)  # bright card interior
    # Simulate top-right black bezel glare highlight
    bg[0:220, x1 + cw - 28 : x1 + cw] = (105, 105, 110)

    detected = detect_and_deskew(bg)
    assert detected is not None
    assert detected.warped_bgr.shape == (880, 630, 3)
    # Must stay tightly locked on the card (0.50..0.60 area) — NOT swallow the playmat/wood desk!
    assert 0.50 <= detected.area_ratio <= 0.60
    assert 0.65 <= detected.aspect_ratio <= 0.74


def test_binder_edit_metadata_card_notes_move_merge_and_no_cache_headers(tmp_path: Path):
    cfg = AppConfig(data_dir=tmp_path / "data")
    catalog_db = CatalogDB(cfg.catalog_db_path)
    catalog_db.upsert_cards(
        [
            CardRecord(
                game_id="mtg",
                printing_id="fra-254",
                name="Way of the Pyromancer",
                set_code="fra",
                set_name="Reality Fracture",
                collector_number="254",
                price_usd=0.26,
            )
        ]
    )
    collection_db = CollectionDB(cfg.collection_db_path)
    engine = ScannerEngine(
        cfg,
        ReplayCameraSource(frames=[_make_card_frame()]),
        catalog_db,
        collection_db,
        CatalogRegistry([MagicAdapter()]),
        VisionPipeline(ocr_backend=_StubOcr([])),
        CardMatcher(catalog_db, ThumbnailCache(cfg.thumbs_dir, catalog_db, enabled=False)),
    )
    client = TestClient(create_app(engine, cfg, start_engine=False))

    # No-cache headers prevent stale portal UI after updates
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "no-cache" in root_resp.headers.get("cache-control", "")

    b1 = client.get("/api/binders").json()["binders"][0]
    b2 = client.post("/api/binders", json={"name": "Trade Binder", "kind": "trade"}).json()

    # Edit binder metadata
    patched_b1 = client.patch(
        f"/api/binders/{b1['id']}",
        json={
            "name": "Reality Fracture Master",
            "kind": "collection",
            "game_id": "mtg",
            "description": "Complete set binder",
        },
    ).json()
    assert patched_b1["name"] == "Reality Fracture Master"
    assert patched_b1["kind"] == "collection"
    assert patched_b1["description"] == "Complete set binder"

    # Add card to b1 and edit qty + finish + notes
    added1 = client.post(
        f"/api/binders/{b1['id']}/items/from-card",
        json={"game_id": "mtg", "printing_id": "fra-254", "quantity": 1, "finish": "nonfoil"},
    ).json()["item"]
    edited = client.patch(
        f"/api/binders/items/{added1['id']}",
        json={"quantity": 2, "finish": "foil", "notes": "NM pack fresh"},
    ).json()
    assert edited["quantity"] == 2
    assert edited["finish"] == "foil"
    assert edited["notes"] == "NM pack fresh"

    # Add 1 foil copy to b2, then move b1's 2 foil copies into b2 -> merges cleanly to qty=3!
    client.post(
        f"/api/binders/{b2['id']}/items/from-card",
        json={"game_id": "mtg", "printing_id": "fra-254", "quantity": 1, "finish": "foil"},
    )
    moved = client.post(
        f"/api/binders/items/{edited['id']}/move",
        json={"target_binder_id": b2["id"]},
    ).json()
    assert moved["binder_id"] == b2["id"]
    assert moved["quantity"] == 3
    assert moved["notes"] == "NM pack fresh"
    assert client.get(f"/api/binders/{b1['id']}/items").json()["items"] == []

    # Verify UI modals exist
    html = Path("src/card_scanner/web/static/index.html").read_text(encoding="utf-8")
    assert 'id="edit-binder-modal"' in html
    assert 'id="binder-item-modal"' in html
    assert 'id="last-view-binder-btn"' in html

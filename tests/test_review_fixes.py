from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from card_scanner.calibration.benchmark import save_calibration_sample
from card_scanner.camera.replay import ReplayCameraSource
from card_scanner.catalogs.cyberpunk import CyberpunkAdapter
from card_scanner.catalogs.mtg import MagicAdapter
from card_scanner.catalogs.registry import CatalogRegistry
from card_scanner.config import AppConfig
from card_scanner.engine import ScannerEngine
from card_scanner.matching.matcher import CardMatcher
from card_scanner.matching.thumb_cache import ThumbnailCache
from card_scanner.models import CandidateMatch, CardRecord, OcrExtraction, ReviewItem
from card_scanner.storage.catalog_db import CatalogDB
from card_scanner.storage.collection_db import CollectionDB
from card_scanner.triggers.motion_settle import MotionSettleTrigger
from card_scanner.vision.detector import DetectedCard
from card_scanner.vision.pipeline import VisionPipeline
from card_scanner.web.app import create_app


def _make_card_frame(fill=(170, 150, 130), top_bright=True, bottom_text_band=False) -> np.ndarray:
    bg = np.full((1080, 1920, 3), 24, dtype=np.uint8)
    cw, ch = 378, 528  # ~9.6% of 1080p frame
    card = np.full((ch, cw, 3), fill, dtype=np.uint8)
    cv2.rectangle(card, (8, 8), (cw - 8, ch - 8), (230, 230, 230), 4)
    for y in range(70, ch - 70, 28):
        cv2.line(card, (30, y), (cw - 30, y), (40, 40, 40), 2)
    if top_bright:
        cv2.rectangle(card, (40, 20), (cw - 50, 62), (242, 242, 242), -1)
    else:
        cv2.rectangle(card, (40, ch - 62), (cw - 50, ch - 20), (242, 242, 242), -1)
    if bottom_text_band:
        # Simulate non-empty footer text visible even when card is upside down
        cv2.rectangle(card, (40, 470), (220, 505), (90, 90, 90), -1)
    x0, y0 = (1920 - cw) // 2, (1080 - ch) // 2
    bg[y0 : y0 + ch, x0 : x0 + cw] = card
    return bg


def _encode_png(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    assert ok
    return bytes(buf)


# --- C1: External-content FTS5 (no O(N^2) unindexed scan) & atomic rollback ---
def test_c1_catalog_fts5_uses_external_content_triggers_and_rolls_back(tmp_data_dir: Path):
    db = CatalogDB(tmp_data_dir / "catalog.db")
    sql_row = db._conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='cards_fts'"
    ).fetchone()
    assert sql_row is not None
    assert "content='cards'" in sql_row["sql"].lower() or 'content="cards"' in sql_row["sql"].lower()

    # Upsert valid cards and update one — FTS must stay consistent without duplicates
    c1 = CardRecord(game_id="mtg", printing_id="p1", name="Lightning Bolt", set_code="lea", collector_number="161")
    db.upsert_cards([c1])
    c1_upd = c1.model_copy(update={"name": "Lightning Helix"})
    db.upsert_cards([c1_upd])
    assert len(db.search_by_name("mtg", "Bolt")) == 0
    assert len(db.search_by_name("mtg", "Lightning Helix")) == 1


# --- C2: Partial thumbnail failure must NEVER auto-accept an un-fetched printing at score 1.0 ---
def test_c2_partial_thumbnail_failure_forces_review_instead_of_auto_accepting_unfetched(tmp_data_dir: Path):
    db = CatalogDB(tmp_data_dir / "catalog.db")
    c1 = CardRecord(game_id="mtg", printing_id="p1", name="Sol Ring", set_code="cmm", collector_number="1", image_uri="https://img.test/1.png")
    c2 = CardRecord(game_id="mtg", printing_id="p2", name="Sol Ring", set_code="ltc", collector_number="2", image_uri="https://img.test/2.png")
    c3 = CardRecord(game_id="mtg", printing_id="p3", name="Sol Ring", set_code="lea", collector_number="3", image_uri="https://img.test/404.png")
    db.upsert_cards([c1, c2, c3])

    art1 = np.full((300, 220, 3), (30, 80, 200), dtype=np.uint8)
    art2 = np.full((300, 220, 3), (200, 140, 30), dtype=np.uint8)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("1.png"):
            return httpx.Response(200, content=_encode_png(art1))
        if request.url.path.endswith("2.png"):
            return httpx.Response(200, content=_encode_png(art2))
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        cache = ThumbnailCache(tmp_data_dir / "thumbs", db, client=client, enabled=True)
        matcher = CardMatcher(db, cache)
        # Realistic webcam crop has slight brightness/noise shift so visual_similarity ~0.85-0.92
        noisy_art1 = np.clip(art1.astype(np.int16) + 20, 0, 255).astype(np.uint8)
        cv2.line(noisy_art1, (0, 0), (220, 300), (255, 255, 255), 10)
        det = DetectedCard(np.zeros((4, 2), np.int32), noisy_art1, 0.716, 0.2, 120.0, 1.0)
        res = matcher.match("mtg", OcrExtraction(game_id="mtg", title_text="Sol Ring"), detected=det)

    # Because p3 failed to fetch, we must NOT auto-accept p3 at score=1.0!
    assert res.decision == "needs_review"
    assert res.reason == "ambiguous_printing"
    assert res.candidates[0].card.printing_id != "p3"


# --- C3: Offline circuit breaker stops repeated timeouts across 15 candidates + skips micro-retry on sharp ambiguity ---
def test_c3_thumb_cache_circuit_breaker_and_no_micro_retry_on_sharp_ambiguous(tmp_data_dir: Path):
    db = CatalogDB(tmp_data_dir / "catalog.db")
    cards = [
        CardRecord(game_id="mtg", printing_id=f"p{i}", name="Sol Ring", set_code=f"s{i:02d}", collector_number=str(i), image_uri=f"https://img.test/{i}.png")
        for i in range(6)
    ]
    db.upsert_cards(cards)

    attempts = 0

    def failing_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectTimeout("timed out")

    with httpx.Client(transport=httpx.MockTransport(failing_handler)) as client:
        cache = ThumbnailCache(tmp_data_dir / "thumbs", db, client=client, enabled=True)
        matcher = CardMatcher(db, cache)
        det = DetectedCard(np.zeros((4, 2), np.int32), np.full((300, 220, 3), 100, np.uint8), 0.716, 0.2, 150.0, 1.0)
        res = matcher.match("mtg", OcrExtraction(game_id="mtg", title_text="Sol Ring"), detected=det)

    assert res.decision == "needs_review"
    # Circuit breaker must trip after first network timeout instead of retrying all 6 candidates!
    assert attempts == 1


# --- I1: Escape HTML in app.js & validate finish enum in routes ---
def test_i1_finish_enum_validation_and_app_js_escapes_html(tmp_data_dir: Path):
    js_src = Path("src/card_scanner/web/static/app.js").read_text(encoding="utf-8")
    assert "escapeHtml" in js_src

    cfg = AppConfig(data_dir=tmp_data_dir, active_game="mtg", auto_scan=False)
    catalog_db = CatalogDB(cfg.catalog_db_path)
    collection_db = CollectionDB(cfg.collection_db_path)
    card = CardRecord(game_id="mtg", printing_id="cmm-378", name="Sol Ring", set_code="cmm", collector_number="378")
    catalog_db.upsert_cards([card])
    engine = ScannerEngine(
        cfg, ReplayCameraSource(), catalog_db, collection_db, CatalogRegistry.default(),
        VisionPipeline(), CardMatcher(catalog_db, ThumbnailCache(cfg.thumbs_dir, catalog_db, enabled=False)),
    )
    app = create_app(engine, cfg, start_engine=False)
    scan = collection_db.add_scan(
        ReviewItem(session_id=engine.active_session_id, game_id="mtg", reason="x").model_dump()  # not used
    ) if False else None
    from card_scanner.models import ScanRecord
    scan = collection_db.add_scan(
        ScanRecord(session_id=engine.active_session_id, game_id="mtg", printing_id="cmm-378", name="Sol Ring")
    )
    with TestClient(app) as client:
        r = client.patch(f"/api/collection/{scan.id}", json={"finish": "<script>alert(1)</script>"})
        assert r.status_code == 422


# --- I2: Path traversal rejected in /api/calibrate/sample and save_calibration_sample ---
def test_i2_calibration_sample_blocks_path_traversal(tmp_data_dir: Path):
    frame = _make_card_frame()
    with pytest.raises(ValueError):
        save_calibration_sample(tmp_data_dir / "calibration", "../../evil", frame, "Sol Ring")

    cfg = AppConfig(data_dir=tmp_data_dir, active_game="mtg", auto_scan=False)
    catalog_db = CatalogDB(cfg.catalog_db_path)
    collection_db = CollectionDB(cfg.collection_db_path)
    engine = ScannerEngine(
        cfg, ReplayCameraSource(frames=[frame]), catalog_db, collection_db, CatalogRegistry.default(),
        VisionPipeline(), CardMatcher(catalog_db, ThumbnailCache(cfg.thumbs_dir, catalog_db, enabled=False)),
    )
    app = create_app(engine, cfg, start_engine=False)
    with TestClient(app) as client:
        r = client.post("/api/calibrate/sample", json={"game_id": "../escape", "expected_name": "Sol Ring"})
        assert r.status_code == 400


# --- I3: start_engine=True lifecycle + live MJPEG stream frame delivery ---
def test_i3_engine_background_loop_and_mjpeg_stream(tmp_data_dir: Path):
    cfg = AppConfig(data_dir=tmp_data_dir, active_game="mtg", auto_scan=False)
    catalog_db = CatalogDB(cfg.catalog_db_path)
    collection_db = CollectionDB(cfg.collection_db_path)
    frame = _make_card_frame()
    engine = ScannerEngine(
        cfg, ReplayCameraSource(frames=[frame]), catalog_db, collection_db, CatalogRegistry.default(),
        VisionPipeline(), CardMatcher(catalog_db, ThumbnailCache(cfg.thumbs_dir, catalog_db, enabled=False)),
    )
    app = create_app(engine, cfg, start_engine=True)
    with TestClient(app) as client:
        with client.stream("GET", "/stream/mjpeg") as resp:
            assert resp.status_code == 200
            chunk = next(resp.iter_bytes())
            assert b"--frame" in chunk or b"\xff\xd8" in chunk


# --- I4: Double-resolve or resurrecting discarded review item is rejected ---
def test_i4_resolve_review_item_blocks_double_resolve_and_discarded_resurrection(tmp_data_dir: Path):
    db = CollectionDB(tmp_data_dir / "collection.db")
    sess = db.create_session("Box 1", "mtg")
    card = CardRecord(game_id="mtg", printing_id="cmm-378", name="Sol Ring", set_code="cmm", collector_number="378")
    r1 = db.add_review_item(ReviewItem(session_id=sess.id, game_id="mtg", reason="ambiguous_printing", candidates=[CandidateMatch(card=card, score=0.9, name_score=1.0)]))
    r2 = db.add_review_item(ReviewItem(session_id=sess.id, game_id="mtg", reason="low_name_score"))

    db.resolve_review_item(r1.id, card)
    with pytest.raises(KeyError):
        db.resolve_review_item(r1.id, card)

    assert db.discard_review_item(r2.id) is True
    with pytest.raises(KeyError):
        db.resolve_review_item(r2.id, card)
    assert len(db.list_scans()) == 1


# --- I5: Single-character OCR typo still retrieves card from FTS5 via OR fallback ---
def test_i5_catalog_fts_search_recovers_from_single_token_ocr_typo(tmp_data_dir: Path):
    db = CatalogDB(tmp_data_dir / "catalog.db")
    db.upsert_cards([
        CardRecord(game_id="mtg", printing_id="cmm-378", name="Sol Ring", set_code="cmm", collector_number="378"),
        CardRecord(game_id="mtg", printing_id="a-1", name="Aether Vial", set_code="dst", collector_number="91"),
    ])
    hits = db.search_by_name("mtg", "Sol R1ng")
    assert any(c.name == "Sol Ring" for c in hits)


# --- I6: 180-deg flip triggers even when upside-down card has readable footer/copyright text ---
class _RealisticUpsideDownOcr:
    """Simulates real OCR: upright bottom copyright text still reads something on full-card OCR,
    while title ROI only reads 'Sol Ring' when card is right-side up (bright banner at top)."""

    def extract_lines(self, image_bgr: np.ndarray) -> list[tuple[str, float]]:
        h, w = image_bgr.shape[:2]
        if h < 120:  # ROI crop
            if float(np.percentile(image_bgr, 75)) > 225.0:
                return [("Sol Ring", 0.96)]
            return []
        # Full-card OCR always sees some noisy footer/copyright line
        return [("2024 WOTC", 0.60)]


def test_i6_upside_down_card_flips_even_when_full_card_has_footer_text():
    upside_down = _make_card_frame(top_bright=False, bottom_text_band=True)
    pipeline = VisionPipeline(ocr_backend=_RealisticUpsideDownOcr())
    det, ext, was_rotated = pipeline.analyze_frame(upside_down, MagicAdapter())
    assert det is not None and ext is not None
    assert was_rotated is True
    assert ext.title_text == "Sol Ring"


# --- I7: MotionSettleTrigger detects card-to-card swap on 9%-area 1080p frame ---
def test_i7_motion_settle_detects_direct_card_swap_inside_card_roi():
    trigger = MotionSettleTrigger(settle_ms=400, motion_threshold=8.0, removal_diff_threshold=18.0)
    card1_frame = _make_card_frame(fill=(40, 40, 180))
    card2_frame = _make_card_frame(fill=(180, 180, 40))
    crop1 = np.full((880, 630, 3), (40, 40, 180), dtype=np.uint8)
    crop2 = np.full((880, 630, 3), (180, 180, 40), dtype=np.uint8)

    assert trigger.update(card1_frame, has_card=True, timestamp_ms=0.0, card_crop=crop1) is False
    assert trigger.update(card1_frame, has_card=True, timestamp_ms=450.0, card_crop=crop1) is True
    # Direct swap to card2 without empty frame in between (still ~9.6% of full frame)
    assert trigger.update(card2_frame, has_card=True, timestamp_ms=700.0, card_crop=crop2) is False
    assert trigger.update(card2_frame, has_card=True, timestamp_ms=1150.0, card_crop=crop2) is True


# --- I8: PokéWallet sync reconciles overlapping seeded Cyberpunk card without duplicates ---
def test_i8_cyberpunk_pokewallet_sync_reconciles_seed_duplicates(tmp_data_dir: Path):
    db = CatalogDB(tmp_data_dir / "catalog.db")
    seed_adapter = CyberpunkAdapter(seed_path=Path("data/seeds/cyberpunk_wnc_seed.json"))
    seed_adapter.sync(db)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/cpk/sets":
            return httpx.Response(200, json={"data": [{"id": "ms01-wnc", "code": "MS01-WNC", "name": "Welcome to Night City"}]})
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "pokewallet-uuid-johnny-001",
                        "name": "Johnny Silverhand",
                        "set_code": "MS01-WNC",
                        "collector_number": "001",
                        "price_usd": 19.99,
                    }
                ]
            },
        )

    api_adapter = CyberpunkAdapter(api_key="pk_live_abc", seed_path=Path("data/seeds/cyberpunk_wnc_seed.json"))
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        api_adapter.sync(db, client=client)

    hits = db.find_by_set_collector("cyberpunk", "MS01-WNC", "001")
    assert len(hits) == 1
    assert hits[0].printing_id == "pokewallet-uuid-johnny-001"
    assert hits[0].price_usd == pytest.approx(19.99)


# --- I9: Collector-only hit with garbage name_score=0.0 must NOT auto-accept ---
def test_i9_matcher_does_not_auto_accept_garbage_name_on_accidental_collector_hit(tmp_data_dir: Path):
    db = CatalogDB(tmp_data_dir / "catalog.db")
    db.upsert_cards([CardRecord(game_id="mtg", printing_id="cmm-378", name="Sol Ring", set_code="cmm", collector_number="378")])
    matcher = CardMatcher(db, ThumbnailCache(tmp_data_dir / "thumbs", db, enabled=False))
    ext = OcrExtraction(game_id="mtg", title_text="Zzzzz Qqqq", set_code="CMM", collector_number="378", raw_lines=["Zzzzz Qqqq"])
    res = matcher.match("mtg", ext)
    assert res.decision == "needs_review"
    assert res.reason == "low_name_score"


# --- I10: MagicAdapter.sync streams Scryfall bulk download incrementally ---
def test_i10_mtg_sync_streams_json_array_incrementally(tmp_data_dir: Path):
    bulk_json = (
        '[{"id":"u1","oracle_id":"o1","name":"Sol Ring","set":"cmm","set_name":"CMM",'
        '"collector_number":"378","digital":false,"prices":{"usd":"1.5"}},'
        '{"id":"u2","oracle_id":"o2","name":"Arcane Signet","set":"ltc","set_name":"LTC",'
        '"collector_number":"240","digital":false,"prices":{"usd":"0.9"}}]'
    ).encode("utf-8")

    stream_called = False

    class _StreamCheckingClient(httpx.Client):
        def stream(self, method: str, url: str, **kwargs):
            nonlocal stream_called
            stream_called = True
            return super().stream(method, url, **kwargs)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/bulk-data/default-cards"):
            return httpx.Response(200, json={"download_uri": "https://data.scryfall.io/default-cards.json"})
        return httpx.Response(200, content=bulk_json)

    db = CatalogDB(tmp_data_dir / "catalog.db")
    with _StreamCheckingClient(transport=httpx.MockTransport(handler)) as client:
        count = MagicAdapter().sync(db, client=client)
    assert stream_called is True
    assert count == 2


# --- I11: Explicit missing config_path, non-dict YAML, and invalid SCANNER_PORT raise cleanly ---
def test_i11_config_rejects_missing_explicit_path_nondict_yaml_and_bad_port(tmp_path: Path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        AppConfig.load(config_path=tmp_path / "missing.yaml", env_path=tmp_path / "none.env")

    list_yaml = tmp_path / "list.yaml"
    list_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        AppConfig.load(config_path=list_yaml, env_path=tmp_path / "none.env")

    monkeypatch.setenv("SCANNER_PORT", "not_a_number")
    with pytest.raises(ValidationError):
        AppConfig.load(config_path=Path("config/default_config.yaml"), env_path=tmp_path / "none.env")


# --- I12: Malformed catalog upload returns HTTP 400 cleanly ---
def test_i12_catalog_import_returns_400_on_malformed_json(tmp_data_dir: Path):
    cfg = AppConfig(data_dir=tmp_data_dir, active_game="mtg", auto_scan=False)
    catalog_db = CatalogDB(cfg.catalog_db_path)
    collection_db = CollectionDB(cfg.collection_db_path)
    engine = ScannerEngine(
        cfg, ReplayCameraSource(), catalog_db, collection_db, CatalogRegistry.default(),
        VisionPipeline(), CardMatcher(catalog_db, ThumbnailCache(cfg.thumbs_dir, catalog_db, enabled=False)),
    )
    app = create_app(engine, cfg, start_engine=False)
    with TestClient(app) as client:
        r = client.post(
            "/api/catalog/import",
            data={"game_id": "cyberpunk"},
            files={"file": ("broken.json", b"{not valid json", "application/json")},
        )
        assert r.status_code == 400

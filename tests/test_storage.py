from pathlib import Path
import pytest
from pydantic import ValidationError

from card_scanner.config import AppConfig
from card_scanner.models import CandidateMatch, CardRecord, ReviewItem, ScanRecord
from card_scanner.storage.catalog_db import CatalogDB
from card_scanner.storage.collection_db import CollectionDB


def test_config_loads_defaults_without_env_and_redacts_api_key(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("POKEWALLET_API_KEY", raising=False)
    cfg = AppConfig.load(
        config_path=Path("config/default_config.yaml"),
        env_path=tmp_path / "nonexistent.env",
    )
    assert cfg.pokewallet_api_key is None
    assert cfg.port == 8000
    assert cfg.matching.name_threshold == pytest.approx(0.85)

    env_file = tmp_path / ".env"
    env_file.write_text("POKEWALLET_API_KEY=pk_test_secret_12345\nSCANNER_PORT=8123\n", encoding="utf-8")
    cfg2 = AppConfig.load(
        config_path=Path("config/default_config.yaml"),
        env_path=env_file,
    )
    assert cfg2.pokewallet_api_key is not None
    assert cfg2.pokewallet_api_key.get_secret_value() == "pk_test_secret_12345"
    assert cfg2.port == 8123
    assert "pk_test_secret_12345" not in repr(cfg2)
    assert "pk_test_secret_12345" not in str(cfg2)

    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("matching:\n  name_threshold: 1.5\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        AppConfig.load(config_path=bad_cfg, env_path=tmp_path / "nonexistent.env")


def test_catalog_db_upsert_fts_search_and_visual_hash(tmp_data_dir: Path):
    db = CatalogDB(tmp_data_dir / "catalog.db")
    cards = [
        CardRecord(
            game_id="mtg",
            printing_id="cmm-378",
            oracle_id="oracle-sol-ring",
            name="Sol Ring",
            set_code="cmm",
            set_name="Commander Masters",
            collector_number="378",
            rarity="uncommon",
            card_type="Artifact",
            colors=[],
            finishes=["nonfoil", "foil"],
            price_usd=1.85,
            image_uri="https://example.test/cmm-378.jpg",
        ),
        CardRecord(
            game_id="mtg",
            printing_id="ltc-284",
            oracle_id="oracle-sol-ring",
            name="Sol Ring",
            set_code="ltc",
            set_name="Tales of Middle-earth Commander",
            collector_number="284",
            rarity="uncommon",
            card_type="Artifact",
            colors=[],
            finishes=["nonfoil"],
            price_usd=2.10,
            image_uri="https://example.test/ltc-284.jpg",
        ),
        CardRecord(
            game_id="cyberpunk",
            printing_id="sd01-wnc-003",
            oracle_id="cpk-jackie-welles",
            name="Jackie Welles: Pour One Out For Me",
            set_code="SD01-WNC",
            set_name="The Heist Starter Deck",
            collector_number="003",
            rarity="legend",
            card_type="Legend",
            colors=["B"],
            finishes=["nonfoil"],
            price_usd=5.00,
            image_uri="https://example.test/jackie.jpg",
        ),
    ]
    inserted = db.upsert_cards(cards)
    assert inserted == 3
    assert db.count_by_game() == {"cyberpunk": 1, "mtg": 2}

    hits = db.search_by_name("mtg", "Sol Ring")
    assert len(hits) == 2

    exact = db.find_by_set_collector("mtg", "CMM", "0378")
    assert len(exact) == 1
    assert exact[0].printing_id == "cmm-378"

    cpk_hits = db.search_by_name("cyberpunk", "Jackie Welles")
    assert len(cpk_hits) == 1
    assert cpk_hits[0].set_code == "SD01-WNC"

    assert db.get_printings_by_name("mtg", "Sol Ring") == hits
    assert db.get_card("mtg", "cmm-378") is not None

    db.save_visual_hash(
        game_id="mtg",
        printing_id="cmm-378",
        dhash="0123456789abcdef",
        phash="fedcba9876543210",
        color_hist=[0.25, 0.75],
        thumb_path="data/thumbs/mtg/cmm-378.jpg",
    )
    vh = db.get_visual_hash("mtg", "cmm-378")
    assert vh is not None
    assert vh["dhash"] == "0123456789abcdef"
    assert vh["color_hist"] == pytest.approx([0.25, 0.75])


def test_collection_db_sessions_scans_and_review_resolution(tmp_data_dir: Path):
    db = CollectionDB(tmp_data_dir / "collection.db")
    sess = db.create_session("Box 1", "mtg")
    assert sess.id is not None
    assert len(db.list_sessions()) == 1

    scan = db.add_scan(
        ScanRecord(
            session_id=sess.id,
            game_id="mtg",
            printing_id="cmm-378",
            name="Sol Ring",
            set_code="cmm",
            set_name="Commander Masters",
            collector_number="378",
            finish="nonfoil",
            quantity=1,
            confidence=0.97,
            price_usd=1.85,
            image_path="scan_001.jpg",
        )
    )
    assert scan.id is not None

    updated = db.update_scan(scan.id, finish="foil", quantity=2)
    assert updated is not None
    assert updated.finish == "foil"
    assert updated.quantity == 2

    chosen = CardRecord(
        game_id="mtg",
        printing_id="ltc-284",
        oracle_id="oracle-sol-ring",
        name="Sol Ring",
        set_code="ltc",
        set_name="Tales of Middle-earth Commander",
        collector_number="284",
        price_usd=2.10,
    )
    review = db.add_review_item(
        ReviewItem(
            session_id=sess.id,
            game_id="mtg",
            reason="ambiguous_printing",
            raw_ocr_text="Sol Ring",
            confidence=0.71,
            image_path="review_001.jpg",
            candidates=[CandidateMatch(card=chosen, score=0.88, name_score=1.0)],
        )
    )
    assert review.id is not None
    assert len(db.list_review_items("pending")) == 1

    resolved_scan = db.resolve_review_item(review.id, chosen, finish="nonfoil")
    assert resolved_scan.printing_id == "ltc-284"
    assert len(db.list_review_items("pending")) == 0

    summary = db.collection_summary(sess.id)
    assert summary["total_cards"] == 3
    assert summary["unique_entries"] == 2
    assert summary["estimated_value_usd"] == pytest.approx(2 * 1.85 + 2.10)

    assert db.delete_scan(scan.id) is True
    assert len(db.list_scans(session_id=sess.id)) == 1

from pathlib import Path

import cv2
import numpy as np

from card_scanner.matching.matcher import CardMatcher
from card_scanner.matching.thumb_cache import ThumbnailCache, compute_visual_signature
from card_scanner.models import CardRecord, OcrExtraction
from card_scanner.storage.catalog_db import CatalogDB
from card_scanner.triggers.motion_settle import MotionSettleTrigger
from card_scanner.vision.detector import DetectedCard


def _make_card_crop(seed: int = 1) -> np.ndarray:
    img = np.full((880, 630, 3), 100, dtype=np.uint8)
    if seed == 1:
        cv2.circle(img, (315, 300), 170, (40, 200, 240), 26)
        cv2.rectangle(img, (45, 540), (585, 810), (30, 45, 110), -1)
    else:
        for x in range(40, 600, 70):
            cv2.line(img, (x, 40), (x, 840), (240, 240, 240), 16)
    return img


def _place_on_desk(crop: np.ndarray) -> np.ndarray:
    bg = np.full((720, 1280, 3), 24, dtype=np.uint8)
    small = cv2.resize(crop, (300, 420))
    bg[150:570, 490:790] = small
    return bg


def test_motion_settle_stays_locked_when_contour_drops_on_unmoved_card_for_seconds():
    trigger = MotionSettleTrigger(settle_ms=400, empty_reset_ms=600)
    crop = _make_card_crop(1)
    card_frame = _place_on_desk(crop)
    empty_desk = np.full((720, 1280, 3), 24, dtype=np.uint8)

    # First scan succeeds
    assert trigger.update(card_frame, has_card=True, timestamp_ms=0.0, card_crop=crop) is False
    assert trigger.update(card_frame, has_card=True, timestamp_ms=450.0, card_crop=crop) is True

    # Card NEVER moved, but Canny contour drops out (has_card=False) for 3 full seconds!
    for t in range(500, 3600, 200):
        assert trigger.update(card_frame, has_card=False, timestamp_ms=float(t)) is False

    # Contour snaps back on the exact same unmoved card -> MUST NOT RE-SCAN!
    for t in range(3700, 5000, 200):
        assert trigger.update(card_frame, has_card=True, timestamp_ms=float(t), card_crop=crop) is False

    # Now user actually removes the card from the mat (empty_desk pixels!) for >= 600ms
    assert trigger.update(empty_desk, has_card=False, timestamp_ms=5200.0) is False
    assert trigger.update(empty_desk, has_card=False, timestamp_ms=5900.0) is False

    # Putting another copy down now scans cleanly once!
    assert trigger.update(card_frame, has_card=True, timestamp_ms=6100.0, card_crop=crop) is False
    assert trigger.update(card_frame, has_card=True, timestamp_ms=6550.0, card_crop=crop) is True


def test_matcher_auto_accepts_identity_echo_fra_87_over_promo_87p_and_ignores_type_line(tmp_data_dir: Path):
    db = CatalogDB(tmp_data_dir / "catalog.db")
    c_main = CardRecord(game_id="mtg", printing_id="fra-87", name="Identity Echo", set_code="fra", collector_number="87", price_usd=0.37)
    c_promo = CardRecord(game_id="mtg", printing_id="pfra-87p", name="Identity Echo", set_code="pfra", collector_number="87p", price_usd=1.18)
    c_alt = CardRecord(game_id="mtg", printing_id="fra-371", name="Identity Echo", set_code="fra", collector_number="371", price_usd=0.43)
    c_noise = CardRecord(game_id="mtg", printing_id="wot-16", name="Copy Enchantment", set_code="wot", collector_number="16", price_usd=2.17)
    db.upsert_cards([c_main, c_promo, c_alt, c_noise])

    crop = _make_card_crop(1)
    sig_same = compute_visual_signature(crop)
    sig_alt = compute_visual_signature(_make_card_crop(2))
    db.save_visual_hash("mtg", "fra-87", sig_same[0], sig_same[1], sig_same[2], "a.jpg")
    db.save_visual_hash("mtg", "pfra-87p", sig_same[0], sig_same[1], sig_same[2], "b.jpg")
    db.save_visual_hash("mtg", "fra-371", sig_alt[0], sig_alt[1], sig_alt[2], "c.jpg")

    matcher = CardMatcher(db, ThumbnailCache(tmp_data_dir / "thumbs", db, enabled=False))
    det = DetectedCard(np.zeros((4, 2), np.int32), crop, 0.706, 0.266, 975.0, 0.0)
    ext = OcrExtraction(
        game_id="mtg",
        title_text="Identity Echo",
        set_code=None,
        collector_number="0087",
        type_line="Enchantment",
        raw_lines=["Identity", "Echo", "Enchantment", "sorcery.", "0087"],
        ocr_confidence=0.99,
    )
    res = matcher.match("mtg", ext, detected=det)
    assert res.decision == "auto_accept"
    assert res.matched_card is not None
    assert res.matched_card.printing_id == "fra-87"
    assert all(c.card.name != "Copy Enchantment" for c in res.candidates)


def test_app_js_refreshes_live_diagnostics_and_active_tabs():
    js_src = Path("src/card_scanner/web/static/app.js").read_text(encoding="utf-8")
    assert "lastDiagKey" in js_src
    assert 'activeTab === "review"' in js_src


def test_rapidocr_sorts_detections_left_to_right_on_same_line():
    from card_scanner.vision.ocr import sort_ocr_results

    # Simulates RapidOCR returning boxes right-to-left on a single title line:
    # "3" (x=520), "Survivor" (x=280), "thes" (x=180), "Thalia," (x=40)
    raw = [
        ([[520, 20], [560, 20], [560, 55], [520, 55]], "3", 0.99),
        ([[280, 22], [430, 22], [430, 54], [280, 54]], "Survivor", 0.98),
        ([[180, 24], [260, 24], [260, 52], [180, 52]], "thes", 0.95),
        ([[40, 20], [165, 20], [165, 55], [40, 55]], "Thalia,", 0.99),
    ]
    ordered = sort_ocr_results(raw)
    assert [text for text, _ in ordered] == ["Thalia,", "thes", "Survivor", "3"]


def test_matcher_picks_thalia_the_survivor_over_survivor_token_even_with_ocr_typo(tmp_data_dir: Path):
    db = CatalogDB(tmp_data_dir / "catalog.db")
    cards = [
        CardRecord(
            game_id="mtg",
            printing_id="tc18-12",
            name="Survivor",
            set_code="tc18",
            set_name="Commander 2018 Tokens",
            collector_number="12",
            card_type="Token Creature — Survivor",
        ),
        CardRecord(
            game_id="mtg",
            printing_id="hou-64",
            name="Grisly Survivor",
            set_code="hou",
            collector_number="64",
            card_type="Creature — Minotaur Warrior",
        ),
        CardRecord(
            game_id="mtg",
            printing_id="fra-205",
            name="Thalia, the Survivor",
            set_code="fra",
            set_name="Reality Fracture",
            collector_number="205",
            card_type="Legendary Creature — Human Soldier",
            price_usd=0.20,
        ),
        CardRecord(
            game_id="mtg",
            printing_id="fra-296",
            name="Thalia, the Survivor",
            set_code="fra",
            set_name="Reality Fracture",
            collector_number="296",
            card_type="Legendary Creature — Human Soldier",
            price_usd=0.56,
        ),
    ]
    db.upsert_cards(cards)
    matcher = CardMatcher(db, ThumbnailCache(tmp_data_dir / "thumbs", db, enabled=False))

    # Exact OCR output from Ventuno Q on Thalia, the Survivor (FRA #0205)!
    ext = OcrExtraction(
        game_id="mtg",
        title_text="3 thes Survivor Thalia,",
        set_code=None,
        collector_number="0205",
        type_line="Legendary Creature Human Soldier",
        raw_lines=["3", "thes", "Survivor", "Thalia,", "Legendary", "Creature", "Human", "Soldier", "0205"],
        ocr_confidence=0.9755,
    )
    res = matcher.match("mtg", ext)
    assert res.decision == "auto_accept"
    assert res.matched_card is not None
    assert res.matched_card.printing_id == "fra-205"
    assert res.matched_card.name == "Thalia, the Survivor"


def test_motion_settle_blocks_single_frame_bad_contour_glitch_on_static_card():
    trigger = MotionSettleTrigger(settle_ms=400, empty_reset_ms=600)
    crop = _make_card_crop(1)
    bogus_crop = _make_card_crop(2)
    frame = _place_on_desk(crop)
    contour = np.array([[490, 150], [790, 150], [790, 570], [490, 570]], dtype=np.int32)

    assert trigger.update(frame, has_card=True, timestamp_ms=0.0, card_crop=crop, card_contour=contour) is False
    assert trigger.update(frame, has_card=True, timestamp_ms=450.0, card_crop=crop, card_contour=contour) is True
    assert trigger.state == "locked"

    # Bad contour returns a totally different warped crop for 1+ frames while physical card NEVER moved
    assert trigger.update(frame, has_card=True, timestamp_ms=700.0, card_crop=bogus_crop, card_contour=contour) is False
    assert trigger.update(frame, has_card=True, timestamp_ms=1300.0, card_crop=bogus_crop, card_contour=contour) is False

    # Contour snaps back to the real card -> MUST stay locked and NEVER re-scan!
    for t in range(1400, 3200, 200):
        assert trigger.update(frame, has_card=True, timestamp_ms=float(t), card_crop=crop, card_contour=contour) is False
    assert trigger.state == "locked"


def test_motion_settle_blocks_contour_dropout_with_lighting_shift_and_side_motion():
    trigger = MotionSettleTrigger(settle_ms=400, empty_reset_ms=600)
    crop = _make_card_crop(1)
    frame = _place_on_desk(crop)
    contour = np.array([[490, 150], [790, 150], [790, 570], [490, 570]], dtype=np.int32)

    assert trigger.update(frame, has_card=True, timestamp_ms=0.0, card_crop=crop, card_contour=contour) is False
    assert trigger.update(frame, has_card=True, timestamp_ms=450.0, card_crop=crop, card_contour=contour) is True

    # Simulate +18 global brightness shift (60Hz lamp / auto-exposure) PLUS movement in top-left corner
    # while Canny contour drops out for 2.5 seconds -> card inside bbox has NOT moved!
    shifted = np.clip(frame.astype(np.int16) + 18, 0, 255).astype(np.uint8)
    shifted[10:250, 10:350] = 220  # hand / pile moved next to card outside card bbox
    for t in range(600, 3200, 200):
        assert trigger.update(shifted, has_card=False, timestamp_ms=float(t)) is False

    # Contour returns on the shifted static card -> MUST NOT RE-SCAN!
    shifted_crop = np.clip(crop.astype(np.int16) + 18, 0, 255).astype(np.uint8)
    for t in range(3300, 4800, 200):
        assert trigger.update(shifted, has_card=True, timestamp_ms=float(t), card_crop=shifted_crop, card_contour=contour) is False

    # Physically remove card from mat (dark empty desk inside card bbox) for >= 600ms -> unlocks cleanly!
    empty_desk = np.full((720, 1280, 3), 24, dtype=np.uint8)
    assert trigger.update(empty_desk, has_card=False, timestamp_ms=5000.0) is False
    assert trigger.update(empty_desk, has_card=False, timestamp_ms=5700.0) is False
    assert trigger.state == "ready"

    # Second physical copy placed down -> scans once!
    assert trigger.update(frame, has_card=True, timestamp_ms=5900.0, card_crop=crop, card_contour=contour) is False
    assert trigger.update(frame, has_card=True, timestamp_ms=6350.0, card_crop=crop, card_contour=contour) is True
    assert trigger.state == "locked"


def test_matcher_auto_accepts_split_adventure_card_carnivorous_cultivator_enroot(tmp_data_dir: Path):
    db = CatalogDB(tmp_data_dir / "catalog.db")
    db.upsert_cards(
        [
            CardRecord(
                game_id="mtg",
                printing_id="fra-437",
                name="Carnivorous Cultivator // Enroot",
                set_code="fra",
                set_name="Reality Fracture",
                collector_number="437",
                card_type="Creature — Elf Warlock // Sorcery",
                price_usd=0.80,
            ),
            CardRecord(
                game_id="mtg",
                printing_id="fra-100",
                name="Carnivorous Cultivator // Enroot",
                set_code="fra",
                set_name="Reality Fracture",
                collector_number="100",
                card_type="Creature — Elf Warlock // Sorcery",
                price_usd=0.99,
            ),
            CardRecord(
                game_id="mtg",
                printing_id="fra-430",
                name="Carnivorous Cultivator // Enroot",
                set_code="fra",
                set_name="Reality Fracture",
                collector_number="430",
                card_type="Creature — Elf Warlock // Sorcery",
                price_usd=0.99,
            ),
        ]
    )
    matcher = CardMatcher(db, ThumbnailCache(tmp_data_dir / "thumbs", db, enabled=False))
    # Exact live foil OCR output from Ventuno Q ("Cultvafor" typo + collector #0437)
    ext = OcrExtraction(
        game_id="mtg",
        title_text="Carnivorous Cultvafor",
        set_code=None,
        collector_number="0437",
        type_line="Creature Elf Warlock",
        raw_lines=["Carnivorous", "Cultvafor", "Creature", "Elf Warlock", "0437"],
        ocr_confidence=0.965,
    )
    res = matcher.match("mtg", ext)
    assert res.decision == "auto_accept"
    assert res.matched_card is not None
    assert res.matched_card.printing_id == "fra-437"


def test_mtg_adapter_ignores_lowercase_rules_text_and_parses_foil_promo_footer():
    from card_scanner.catalogs.mtg import MagicAdapter

    adapter = MagicAdapter()
    ext_rules = adapter.parse_ocr_lines(
        lines=["Carnivorous Cultivator", "Creature Elf Warlock", "to your hand.", "0437", "Bundle"],
        roi_texts={"title": "Carnivorous Cultivator", "collector": "to your hand.\n0437 Bundle"},
    )
    assert ext_rules.collector_number == "0437"
    assert ext_rules.set_code is None  # Must NOT match lowercase "your"!

    ext_foil = adapter.parse_ocr_lines(
        lines=["Carnivorous Cultivator", "P 0437 Bundle", "FRA ★ EN"],
        roi_texts={"title": "Carnivorous Cultivator", "collector": "P 0437 Bundle\nFRA ★ EN"},
    )
    assert ext_foil.collector_number == "0437"
    assert ext_foil.set_code == "FRA"


def test_portal_sync_hooks_inline_review_recent_hydration_and_session_scope():
    html = Path("src/card_scanner/web/static/index.html").read_text(encoding="utf-8")
    js = Path("src/card_scanner/web/static/app.js").read_text(encoding="utf-8")
    assert 'id="last-review-body"' in html
    assert 'id="col-session-filter"' in html
    assert "renderLastReview" in js
    assert "renderRecentList" in js
    assert "updateExportLinks" in js
    assert "latest_pending_review" in js

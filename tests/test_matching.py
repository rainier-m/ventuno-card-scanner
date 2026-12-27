from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest

from card_scanner.matching.matcher import CardMatcher
from card_scanner.matching.thumb_cache import (
    ThumbnailCache,
    compute_visual_signature,
    visual_similarity,
)
from card_scanner.models import CardRecord, OcrExtraction
from card_scanner.storage.catalog_db import CatalogDB
from card_scanner.vision.detector import DetectedCard


def _make_card_art(variant: str) -> np.ndarray:
    """Create visually distinct synthetic card images (630x880 BGR)."""
    img = np.zeros((880, 630, 3), dtype=np.uint8)
    if variant == "warm_ring":
        img[:, :] = (30, 60, 190)  # warm red/orange tone
        cv2.circle(img, (315, 320), 170, (40, 220, 255), 28)
        cv2.rectangle(img, (60, 560), (570, 800), (20, 40, 120), -1)
    else:
        img[:, :] = (190, 140, 25)  # cool blue/teal tone
        cv2.line(img, (60, 120), (570, 500), (255, 255, 255), 32)
        cv2.line(img, (570, 120), (60, 500), (255, 220, 100), 32)
        cv2.rectangle(img, (120, 560), (510, 810), (140, 210, 40), -1)
    return img


def _encode_png(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img_bgr)
    assert ok
    return bytes(buf)


def _seed_sol_rings(db: CatalogDB) -> tuple[CardRecord, CardRecord]:
    cmm = CardRecord(
        game_id="mtg",
        printing_id="cmm-378",
        oracle_id="oracle-sol-ring",
        name="Sol Ring",
        set_code="cmm",
        set_name="Commander Masters",
        collector_number="378",
        price_usd=1.85,
        image_uri="https://img.test/cmm-378.png",
    )
    ltc = CardRecord(
        game_id="mtg",
        printing_id="ltc-284",
        oracle_id="oracle-sol-ring",
        name="Sol Ring",
        set_code="ltc",
        set_name="Tales of Middle-earth Commander",
        collector_number="284",
        price_usd=2.10,
        image_uri="https://img.test/ltc-284.png",
    )
    db.upsert_cards([cmm, ltc])
    return cmm, ltc


def test_visual_signature_distinguishes_distinct_art():
    a = compute_visual_signature(_make_card_art("warm_ring"))
    b = compute_visual_signature(_make_card_art("cool_cross"))
    assert visual_similarity(a, a) == pytest.approx(1.0)
    assert visual_similarity(a, b) < 0.75


def test_matcher_auto_accepts_exact_mtg_set_and_collector_reprint(tmp_data_dir: Path):
    db = CatalogDB(tmp_data_dir / "catalog.db")
    _seed_sol_rings(db)
    cache = ThumbnailCache(tmp_data_dir / "thumbs", db, enabled=False)
    matcher = CardMatcher(db, cache)

    ext = OcrExtraction(
        game_id="mtg",
        title_text="Sol Ring",
        set_code="CMM",
        collector_number="0378",
        raw_lines=["Sol Ring", "0378 U", "CMM • EN"],
        ocr_confidence=0.95,
    )
    res = matcher.match("mtg", ext)
    assert res.decision == "auto_accept"
    assert res.matched_card is not None
    assert res.matched_card.printing_id == "cmm-378"


def test_matcher_lazy_fetches_thumbnails_to_disambiguate_pre2015_reprint(tmp_data_dir: Path):
    db = CatalogDB(tmp_data_dir / "catalog.db")
    _seed_sol_rings(db)
    warm_png = _encode_png(_make_card_art("warm_ring"))
    cool_png = _encode_png(_make_card_art("cool_cross"))

    fetch_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal fetch_count
        fetch_count += 1
        if request.url.path.endswith("cmm-378.png"):
            return httpx.Response(200, content=warm_png)
        if request.url.path.endswith("ltc-284.png"):
            return httpx.Response(200, content=cool_png)
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        cache = ThumbnailCache(tmp_data_dir / "thumbs", db, client=client, enabled=True)
        matcher = CardMatcher(db, cache)

        scanned_img = _make_card_art("cool_cross")
        detected = DetectedCard(
            contour=np.zeros((4, 2), dtype=np.int32),
            warped_bgr=scanned_img,
            aspect_ratio=0.716,
            area_ratio=0.25,
            sharpness=180.0,
            glare_pct=1.0,
        )
        ext = OcrExtraction(
            game_id="mtg",
            title_text="Sol Ring",
            set_code=None,
            collector_number=None,
            raw_lines=["Sol Ring"],
            ocr_confidence=0.94,
        )

        # First scan lazily fetches both candidate thumbnails over Wi-Fi
        res1 = matcher.match("mtg", ext, detected=detected)
        assert res1.decision == "auto_accept"
        assert res1.matched_card is not None
        assert res1.matched_card.printing_id == "ltc-284"
        assert fetch_count == 2

        # Second scan uses cached hashes with ZERO network requests
        res2 = matcher.match("mtg", ext, detected=detected)
        assert res2.decision == "auto_accept"
        assert res2.matched_card is not None
        assert res2.matched_card.printing_id == "ltc-284"
        assert fetch_count == 2


def test_matcher_offline_thumbnail_failure_degrades_to_review_queue(tmp_data_dir: Path):
    db = CatalogDB(tmp_data_dir / "catalog.db")
    _seed_sol_rings(db)

    def offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline")

    with httpx.Client(transport=httpx.MockTransport(offline_handler)) as client:
        cache = ThumbnailCache(tmp_data_dir / "thumbs", db, client=client, enabled=True)
        matcher = CardMatcher(db, cache)

        detected = DetectedCard(
            contour=np.zeros((4, 2), dtype=np.int32),
            warped_bgr=_make_card_art("warm_ring"),
            aspect_ratio=0.716,
            area_ratio=0.25,
            sharpness=150.0,
            glare_pct=1.0,
        )
        ext = OcrExtraction(game_id="mtg", title_text="Sol Ring", raw_lines=["Sol Ring"])
        res = matcher.match("mtg", ext, detected=detected)

    assert res.decision == "needs_review"
    assert res.reason == "ambiguous_printing"
    assert len(res.candidates) == 2


def test_matcher_routes_low_name_score_and_blurry_frames_to_review(tmp_data_dir: Path):
    db = CatalogDB(tmp_data_dir / "catalog.db")
    _seed_sol_rings(db)
    cache = ThumbnailCache(tmp_data_dir / "thumbs", db, enabled=False)
    matcher = CardMatcher(db, cache, min_sharpness=40.0)

    bad_ext = OcrExtraction(game_id="mtg", title_text="Xyzzy Qwerty Blorp", raw_lines=["Xyzzy"])
    res_low = matcher.match("mtg", bad_ext)
    assert res_low.decision == "needs_review"
    assert res_low.reason in ("low_name_score", "no_candidates")

    blurry = DetectedCard(
        contour=np.zeros((4, 2), dtype=np.int32),
        warped_bgr=_make_card_art("warm_ring"),
        aspect_ratio=0.716,
        area_ratio=0.25,
        sharpness=12.0,
        glare_pct=1.0,
    )
    good_ext = OcrExtraction(game_id="mtg", title_text="Sol Ring", set_code="CMM", collector_number="378")
    res_blur = matcher.match("mtg", good_ext, detected=blurry)
    assert res_blur.decision == "needs_review"
    assert res_blur.reason == "blurry_frame"


def test_matcher_matches_cyberpunk_card_by_serial_and_beta_normalized(tmp_data_dir: Path):
    db = CatalogDB(tmp_data_dir / "catalog.db")
    db.upsert_cards(
        [
            CardRecord(
                game_id="cyberpunk",
                printing_id="ms01-wnc-001",
                name="Johnny Silverhand",
                set_code="MS01-WNC",
                set_name="Welcome to Night City",
                collector_number="001",
                card_type="Legend",
            ),
            CardRecord(
                game_id="cyberpunk",
                printing_id="sd01-wnc-003",
                name="Jackie Welles: Pour One Out For Me",
                set_code="SD01-WNC",
                set_name="Welcome to Night City: The Heist",
                collector_number="003",
                card_type="Legend",
            ),
        ]
    )
    cache = ThumbnailCache(tmp_data_dir / "thumbs", db, enabled=False)
    matcher = CardMatcher(db, cache)

    ext = OcrExtraction(
        game_id="cyberpunk",
        title_text="Johnny Silverhand",
        set_code="MS01-WNC",
        collector_number="001",
        metadata={"is_beta": True},
    )
    res = matcher.match("cyberpunk", ext)
    assert res.decision == "auto_accept"
    assert res.matched_card is not None
    assert res.matched_card.printing_id == "ms01-wnc-001"

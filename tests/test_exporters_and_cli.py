import csv
import io
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from card_scanner.calibration.benchmark import (
    run_benchmark,
    save_calibration_sample,
)
from card_scanner.catalogs.mtg import MagicAdapter
from card_scanner.matching.matcher import CardMatcher
from card_scanner.matching.thumb_cache import ThumbnailCache
from card_scanner.models import CardRecord, ScanRecord
from card_scanner.storage.catalog_db import CatalogDB
from card_scanner.storage.exporters import (
    export_archidekt_csv,
    export_generic_csv,
    export_json,
    export_obsidian_markdown,
)
from card_scanner.vision.pipeline import VisionPipeline


def _sample_scans() -> list[ScanRecord]:
    return [
        ScanRecord(
            id=1,
            session_id=1,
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
        ),
        ScanRecord(
            id=2,
            session_id=1,
            game_id="mtg",
            printing_id="cmm-378",
            name="Sol Ring",
            set_code="cmm",
            set_name="Commander Masters",
            collector_number="378",
            finish="nonfoil",
            quantity=1,
            confidence=0.96,
            price_usd=1.85,
        ),
        ScanRecord(
            id=3,
            session_id=1,
            game_id="mtg",
            printing_id="cmm-378",
            name="Sol Ring",
            set_code="cmm",
            set_name="Commander Masters",
            collector_number="378",
            finish="foil",
            quantity=1,
            confidence=0.95,
            price_usd=3.50,
        ),
        ScanRecord(
            id=4,
            session_id=1,
            game_id="cyberpunk",
            printing_id="sd01-wnc-003",
            name="Jackie Welles: Pour One Out For Me",
            set_code="SD01-WNC",
            set_name="Welcome to Night City: The Heist",
            collector_number="003",
            finish="nonfoil",
            quantity=1,
            confidence=0.93,
            price_usd=5.00,
        ),
    ]


def test_archidekt_csv_aggregates_quantities_and_formats_foil():
    csv_text = export_archidekt_csv(_sample_scans())
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    # Archidekt export aggregates identical MTG printings+finish (and only exports MTG or includes all if filtered)
    mtg_rows = [r for r in rows if r["Name"] == "Sol Ring"]
    assert len(mtg_rows) == 2
    by_foil = {r["Foil"]: r for r in mtg_rows}
    assert by_foil[""]["Quantity"] == "2"
    assert by_foil[""]["Edition"] == "cmm"
    assert by_foil[""]["Collector Number"] == "378"
    assert by_foil["foil"]["Quantity"] == "1"


def test_obsidian_markdown_export_contains_frontmatter_and_table():
    md = export_obsidian_markdown(_sample_scans(), session_name="Box 1")
    assert md.startswith("---\n")
    assert "total_cards: 4" in md
    assert "tags:" in md
    assert "| Qty | Game | Card Name | Set | # | Finish | Est. USD |" in md
    assert "Sol Ring" in md
    assert "Jackie Welles: Pour One Out For Me" in md


def test_generic_csv_and_json_exports():
    scans = _sample_scans()
    csv_rows = list(csv.DictReader(io.StringIO(export_generic_csv(scans))))
    assert len(csv_rows) == 4
    assert csv_rows[0]["name"] == "Sol Ring"

    parsed = json.loads(export_json(scans))
    assert len(parsed) == 4
    assert parsed[3]["game_id"] == "cyberpunk"


class _SampleStubOcr:
    def __init__(self, mapping: dict[int, list[tuple[str, float]]]) -> None:
        self.mapping = mapping

    def extract_lines(self, image_bgr: np.ndarray) -> list[tuple[str, float]]:
        # Use blue channel signature pixel to pick deterministic OCR response
        b_mean = int(np.mean(image_bgr[:, :, 0]))
        if b_mean > 150:
            return self.mapping[1]
        return self.mapping[2]


def _make_distinct_frame(blue_val: int) -> np.ndarray:
    bg = np.full((720, 1280, 3), 20, dtype=np.uint8)
    cw, ch = 252, 352
    card = np.full((ch, cw, 3), (blue_val, 140, 140), dtype=np.uint8)
    cv2.rectangle(card, (6, 6), (cw - 6, ch - 6), (235, 235, 235), 3)
    for y in range(40, ch - 40, 22):
        cv2.line(card, (20, y), (cw - 20, y), (35, 35, 35), 2)
    x0, y0 = (1280 - cw) // 2, (720 - ch) // 2
    bg[y0 : y0 + ch, x0 : x0 + cw] = card
    return bg


def test_calibration_save_and_benchmark_report(tmp_data_dir: Path):
    db = CatalogDB(tmp_data_dir / "catalog.db")
    db.upsert_cards(
        [
            CardRecord(game_id="mtg", printing_id="cmm-378", name="Sol Ring", set_code="cmm", collector_number="378"),
            CardRecord(game_id="mtg", printing_id="ltc-240", name="Arcane Signet", set_code="ltc", collector_number="240"),
        ]
    )

    cal_dir = tmp_data_dir / "calibration"
    save_calibration_sample(cal_dir, "mtg", _make_distinct_frame(200), "Sol Ring", "cmm", "378")
    save_calibration_sample(cal_dir, "mtg", _make_distinct_frame(60), "Arcane Signet", "ltc", "240")

    ocr = _SampleStubOcr(
        {
            1: [("Sol Ring", 0.96), ("0378 U", 0.92), ("CMM • EN", 0.94)],
            2: [("Arcane Signet", 0.94), ("0240 C", 0.91), ("LTC • EN", 0.93)],
        }
    )
    matcher = CardMatcher(db, ThumbnailCache(tmp_data_dir / "thumbs", db, enabled=False))
    report = run_benchmark(
        dataset_dir=cal_dir / "mtg",
        game_id="mtg",
        adapter=MagicAdapter(),
        pipeline=VisionPipeline(ocr_backend=ocr),
        matcher=matcher,
    )
    assert report.total == 2
    assert report.name_correct == 2
    assert report.printing_correct == 2
    assert report.accuracy == pytest.approx(1.0)
    assert len(report.samples) == 2

from __future__ import annotations

import csv
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Sequence

import httpx

from card_scanner.models import CardRecord, OcrExtraction
from card_scanner.storage.catalog_db import CatalogDB


@dataclass(frozen=True)
class RoiBox:
    name: str
    x1: float
    y1: float
    x2: float
    y2: float
    rotation_deg: float = 0.0


class CatalogAdapter(ABC):
    game_id: str
    display_name: str
    ocr_mode: Literal["roi", "full"] = "roi"

    @abstractmethod
    def roi_profile(self) -> list[RoiBox]:
        ...

    @abstractmethod
    def parse_ocr_lines(
        self,
        lines: Sequence[str],
        roi_texts: dict[str, str] | None = None,
    ) -> OcrExtraction:
        ...

    @abstractmethod
    def sync(
        self,
        catalog_db: CatalogDB,
        client: httpx.Client | None = None,
    ) -> int:
        ...

    def import_file(self, catalog_db: CatalogDB, path: Path) -> int:
        path = Path(path)
        records: list[CardRecord] = []
        suffix = path.suffix.lower()
        if suffix == ".json":
            raw = json.loads(path.read_text(encoding="utf-8"))
            items = raw["data"] if isinstance(raw, dict) and "data" in raw else raw
            for item in items:
                records.append(self._normalize_dict_record(item))
        elif suffix == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    records.append(self._normalize_dict_record(row))
        else:
            raise ValueError(f"Unsupported catalog file format: {path.suffix}")
        return catalog_db.upsert_cards(records)

    def _normalize_dict_record(self, raw: dict) -> CardRecord:
        price_raw = raw.get("price_usd")
        price_val: float | None = None
        if price_raw not in (None, ""):
            try:
                price_val = float(price_raw)
            except (TypeError, ValueError):
                price_val = None

        colors = raw.get("colors", [])
        if isinstance(colors, str):
            colors = [c.strip() for c in colors.split(",") if c.strip()]

        finishes = raw.get("finishes", ["nonfoil"])
        if isinstance(finishes, str):
            finishes = [f.strip() for f in finishes.split(",") if f.strip()] or ["nonfoil"]

        name = str(raw.get("name", "")).strip()
        set_code = str(raw.get("set_code", "")).strip()
        collector = str(raw.get("collector_number", "")).strip()
        printing_id = str(raw.get("printing_id") or raw.get("id") or f"{set_code.lower()}-{collector.lower()}-{name.lower()}").strip()

        return CardRecord(
            game_id=self.game_id,
            printing_id=printing_id,
            oracle_id=str(raw.get("oracle_id") or printing_id),
            name=name,
            set_code=set_code,
            set_name=str(raw.get("set_name", "")).strip(),
            collector_number=collector,
            rarity=str(raw.get("rarity", "")).strip(),
            card_type=str(raw.get("card_type") or raw.get("type") or "").strip(),
            colors=colors,
            finishes=finishes,
            price_usd=price_val,
            image_uri=raw.get("image_uri") or raw.get("image_url") or None,
        )

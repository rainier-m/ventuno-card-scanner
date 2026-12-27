from __future__ import annotations

from typing import Sequence

import httpx

from card_scanner.catalogs.base import CatalogAdapter, RoiBox
from card_scanner.models import CardRecord, OcrExtraction
from card_scanner.storage.catalog_db import CatalogDB

SORCERY_API_URL = "https://api.sorcerytcg.com/api/cards"


class SorceryAdapter(CatalogAdapter):
    game_id = "sorcery"
    display_name = "Sorcery: Contested Realm"
    ocr_mode = "roi"

    def roi_profile(self) -> list[RoiBox]:
        return [
            RoiBox("title", 0.06, 0.04, 0.88, 0.14),
            RoiBox("type_line", 0.06, 0.56, 0.90, 0.65),
        ]

    def parse_ocr_lines(
        self,
        lines: Sequence[str],
        roi_texts: dict[str, str] | None = None,
    ) -> OcrExtraction:
        roi_texts = roi_texts or {}
        raw_lines = [line.strip() for line in lines if line and line.strip()]
        title = roi_texts.get("title", "").strip() or (raw_lines[0] if raw_lines else "")
        type_line = roi_texts.get("type_line", "").strip()
        return OcrExtraction(
            game_id=self.game_id,
            title_text=title,
            type_line=type_line,
            raw_lines=raw_lines,
        )

    def sync(
        self,
        catalog_db: CatalogDB,
        client: httpx.Client | None = None,
    ) -> int:
        owns_client = client is None
        http = client or httpx.Client(timeout=httpx.Timeout(60.0, connect=10.0))
        try:
            resp = http.get(SORCERY_API_URL)
            resp.raise_for_status()
            items = resp.json()
            records: list[CardRecord] = []
            for item in items:
                name = str(item.get("name", "")).strip()
                guardian = item.get("guardian") or {}
                rarity = str(guardian.get("rarity", ""))
                card_type = str(guardian.get("type", ""))
                sets = item.get("sets") or []
                if not sets:
                    pid = f"sorcery-{name.lower().replace(' ', '-')}"
                    records.append(
                        CardRecord(
                            game_id=self.game_id,
                            printing_id=pid,
                            oracle_id=pid,
                            name=name,
                            rarity=rarity,
                            card_type=card_type,
                        )
                    )
                    continue
                for s in sets:
                    set_name = str(s.get("name", ""))
                    set_slug = str(s.get("slug") or set_name.lower()[:3])
                    variants = s.get("variants") or [{"slug": f"{set_slug}_{name.lower().replace(' ', '_')}"}]
                    for v in variants:
                        pid = str(v.get("slug") or f"{set_slug}-{name.lower()}")
                        finish = str(v.get("finish", "Standard")).lower()
                        records.append(
                            CardRecord(
                                game_id=self.game_id,
                                printing_id=pid,
                                oracle_id=name.lower(),
                                name=name,
                                set_code=set_slug,
                                set_name=set_name,
                                rarity=rarity,
                                card_type=card_type,
                                finishes=[finish],
                            )
                        )
            return catalog_db.upsert_cards(records)
        finally:
            if owns_client:
                http.close()

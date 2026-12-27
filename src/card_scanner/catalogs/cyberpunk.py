from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import httpx

from card_scanner.catalogs.base import CatalogAdapter, RoiBox
from card_scanner.models import CardRecord, OcrExtraction
from card_scanner.storage.catalog_db import CatalogDB

POKEWALLET_BASE_URL = "https://api.pokewallet.io/cpk"

# Matches e.g. "MS01-WNC β001", "MS01-WNC B001", "MS01-WNC 8001", "SD01-WNC 003", "MS01-WNC 005b"
_SERIAL_PATTERN = re.compile(
    r"\b((?:MS|SD|PRM)\d{0,2}-[A-Z]{2,5})\s*[-:#]?\s*(?:([βßB8])(\d{3}[a-z]?)|(\d{3}[a-z]?))\b",
    re.IGNORECASE,
)


class CyberpunkAdapter(CatalogAdapter):
    game_id = "cyberpunk"
    display_name = "Cyberpunk TCG"
    ocr_mode = "full"

    def __init__(
        self,
        api_key: str | None = None,
        seed_path: Path | None = None,
    ) -> None:
        self.api_key = api_key
        self.seed_path = seed_path or Path("data/seeds/cyberpunk_wnc_seed.json")

    def roi_profile(self) -> list[RoiBox]:
        # Full-card OCR is primary, but these boxes assist visual calibration preview
        return [
            RoiBox("title", 0.05, 0.03, 0.95, 0.18),
            RoiBox("collector", 0.03, 0.86, 0.97, 0.985),
        ]

    def parse_ocr_lines(
        self,
        lines: Sequence[str],
        roi_texts: dict[str, str] | None = None,
    ) -> OcrExtraction:
        raw_lines = [line.strip() for line in lines if line and line.strip()]
        joined = "\n".join(raw_lines)

        set_code: str | None = None
        collector_number: str | None = None
        is_beta = False

        m = _SERIAL_PATTERN.search(joined)
        if m:
            set_code = m.group(1).upper()
            if m.group(2) is not None and m.group(3) is not None:
                is_beta = True
                collector_number = m.group(3).lower()
            elif m.group(4) is not None:
                collector_number = m.group(4).lower()

        # Choose the most plausible title line: ignore pure serial/stat lines
        title = ""
        if roi_texts and roi_texts.get("title", "").strip():
            title = roi_texts["title"].strip()
        if not title:
            for line in raw_lines:
                if _SERIAL_PATTERN.search(line):
                    continue
                if re.fullmatch(r"[\d\s/\+\-€\$]+", line):
                    continue
                if len(line) >= 2:
                    title = line
                    break

        return OcrExtraction(
            game_id=self.game_id,
            title_text=title,
            set_code=set_code,
            collector_number=collector_number,
            raw_lines=raw_lines,
            metadata={"is_beta": is_beta},
        )

    def sync(
        self,
        catalog_db: CatalogDB,
        client: httpx.Client | None = None,
    ) -> int:
        if not self.api_key:
            if self.seed_path.exists():
                return self.import_file(catalog_db, self.seed_path)
            return 0

        owns_client = client is None
        http = client or httpx.Client(
            base_url=POKEWALLET_BASE_URL,
            timeout=httpx.Timeout(30.0, connect=10.0),
            headers={"X-API-Key": self.api_key, "Accept": "application/json"},
        )
        try:
            sets_url = f"{POKEWALLET_BASE_URL}/sets"
            resp = http.get(sets_url, headers={"X-API-Key": self.api_key})
            if resp.status_code != 200:
                raise RuntimeError(
                    f"PokéWallet API error {resp.status_code} fetching Cyberpunk sets"
                )
            payload = resp.json()
            sets = payload.get("data", payload) if isinstance(payload, dict) else payload

            fetched_records: list[CardRecord] = []
            for s in sets:
                set_id = s.get("id") or s.get("code")
                set_code = str(s.get("code") or set_id or "").upper()
                set_name = str(s.get("name") or set_code)
                if not set_id:
                    continue
                cards_resp = http.get(
                    f"{POKEWALLET_BASE_URL}/sets/{set_id}/cards",
                    headers={"X-API-Key": self.api_key},
                )
                if cards_resp.status_code == 404:
                    cards_resp = http.get(
                        f"{POKEWALLET_BASE_URL}/cards",
                        params={"set": set_id},
                        headers={"X-API-Key": self.api_key},
                    )
                if cards_resp.status_code != 200:
                    raise RuntimeError(
                        f"PokéWallet API error {cards_resp.status_code} fetching cards for set {set_id}"
                    )
                cards_payload = cards_resp.json()
                items = (
                    cards_payload.get("data", cards_payload)
                    if isinstance(cards_payload, dict)
                    else cards_payload
                )
                for item in items:
                    price = self._extract_price(item)
                    img = (
                        item.get("image_url")
                        or item.get("image_uri")
                        or (item.get("images") or {}).get("small")
                        or (item.get("images") or {}).get("large")
                    )
                    collector = str(
                        item.get("collector_number") or item.get("number") or ""
                    ).strip()
                    pid = str(item.get("id") or f"{set_code.lower()}-{collector}").strip()
                    fetched_records.append(
                        CardRecord(
                            game_id=self.game_id,
                            printing_id=pid,
                            oracle_id=str(item.get("oracle_id") or pid),
                            name=str(item.get("name", "")).strip(),
                            set_code=str(item.get("set_code") or set_code).upper(),
                            set_name=str(item.get("set_name") or set_name),
                            collector_number=collector,
                            rarity=str(item.get("rarity", "")),
                            card_type=str(item.get("card_type") or item.get("type") or ""),
                            colors=list(item.get("colors") or []),
                            finishes=list(item.get("finishes") or ["nonfoil"]),
                            price_usd=price,
                            image_uri=img,
                        )
                    )

            return catalog_db.upsert_cards(fetched_records, reconcile_by_set_collector=True)
        finally:
            if owns_client:
                http.close()

    @staticmethod
    def _extract_price(item: dict) -> float | None:
        for candidate in (
            item.get("price_usd"),
            item.get("tcgplayer_price"),
            (item.get("prices") or {}).get("usd"),
            (item.get("tcgplayer") or {}).get("market"),
        ):
            if candidate not in (None, ""):
                try:
                    return float(candidate)
                except (TypeError, ValueError):
                    continue
        return None

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path
from typing import Iterator, Sequence

import httpx

from card_scanner.catalogs.base import CatalogAdapter, RoiBox
from card_scanner.models import CardRecord, OcrExtraction
from card_scanner.storage.catalog_db import CatalogDB

SCRYFALL_BULK_URL = "https://api.scryfall.com/bulk-data/default-cards"
USER_AGENT = "VentunoCardScanner/0.1 (local-hobby-scanner)"

_MTG_STOP_TOKENS = {"EN", "JP", "DE", "FR", "IT", "ES", "PT", "RU", "KO", "ZHS", "ZHT", "TM", "WOTC"}


class MagicAdapter(CatalogAdapter):
    game_id = "mtg"
    display_name = "Magic: The Gathering"
    ocr_mode = "roi"

    def roi_profile(self) -> list[RoiBox]:
        return [
            RoiBox("title", 0.05, 0.035, 0.84, 0.13),
            RoiBox("type_line", 0.05, 0.545, 0.88, 0.63),
            RoiBox("collector", 0.03, 0.90, 0.52, 0.985),
        ]

    def parse_ocr_lines(
        self,
        lines: Sequence[str],
        roi_texts: dict[str, str] | None = None,
    ) -> OcrExtraction:
        roi_texts = roi_texts or {}
        raw_lines = [line.strip() for line in lines if line and line.strip()]

        title = roi_texts.get("title", "").strip()
        if not title and raw_lines:
            title = raw_lines[0]
        # Strip trailing mana symbols or stray digits if OCR grabbed cost icons
        title = re.sub(r"\s+[0-9WUBRGCX\{\}\/]+$", "", title).strip()

        type_line = roi_texts.get("type_line", "").strip()
        collector_block = roi_texts.get("collector", "").strip()
        if not collector_block:
            collector_block = "\n".join(raw_lines[-3:])

        collector_number: str | None = None
        set_code: str | None = None

        # Pattern 1: "240/300 LTC" or "0378/450"
        m_slash = re.search(r"\b(\d{1,4}[A-Za-z]?)\s*/\s*\d{1,4}\b", collector_block)
        if m_slash:
            collector_number = m_slash.group(1)

        # Pattern 2a: Modern 2024+ footer "R 0087" / "U 0254" (rarity letter before collector number)
        if not collector_number:
            m_rarity_first = re.search(r"\b[CURMLST]\s+(\d{1,4}[A-Za-z]?)\b", collector_block)
            if m_rarity_first:
                collector_number = m_rarity_first.group(1)

        # Pattern 2b: Classic M15 footer "0378 U" / "378 R" / "0378 M" / "0378 C"
        if not collector_number:
            m_rarity = re.search(r"\b(\d{1,4}[A-Za-z]?)\s+[CURMLST]\b", collector_block)
            if m_rarity:
                collector_number = m_rarity.group(1)

        if not collector_number:
            m_num = re.search(r"\b(\d{2,4}[a-z]?)\b", collector_block)
            if m_num:
                collector_number = m_num.group(1)

        # Set code: 3-4 uppercase alphanumeric token not in language/stop list (preferring before • or EN)
        m_dot = re.search(r"\b([A-Z0-9]{3,4})\s*[•·\-]\s*[A-Z]{2}\b", collector_block.upper())
        if m_dot and m_dot.group(1) not in _MTG_STOP_TOKENS:
            set_code = m_dot.group(1)
        else:
            for tok in re.findall(r"\b([A-Z]{3,4})\b", collector_block.upper()):
                if tok not in _MTG_STOP_TOKENS:
                    set_code = tok
                    break

        return OcrExtraction(
            game_id=self.game_id,
            title_text=title,
            set_code=set_code,
            collector_number=collector_number,
            type_line=type_line,
            raw_lines=raw_lines,
        )

    def sync(
        self,
        catalog_db: CatalogDB,
        client: httpx.Client | None = None,
    ) -> int:
        owns_client = client is None
        http = client or httpx.Client(
            timeout=httpx.Timeout(120.0, connect=15.0),
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            follow_redirects=True,
        )
        try:
            meta_resp = http.get(SCRYFALL_BULK_URL)
            meta_resp.raise_for_status()
            download_uri = meta_resp.json()["download_uri"]

            with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
                tmp_path = Path(tmp.name)
                with http.stream("GET", download_uri) as bulk_resp:
                    bulk_resp.raise_for_status()
                    for chunk in bulk_resp.iter_bytes(chunk_size=1024 * 256):
                        tmp.write(chunk)

            total = 0
            batch: list[CardRecord] = []
            try:
                for item in _iter_json_array(tmp_path):
                    if item.get("digital"):
                        continue
                    image_uri = None
                    if isinstance(item.get("image_uris"), dict):
                        image_uri = item["image_uris"].get("small") or item["image_uris"].get("normal")
                    elif isinstance(item.get("card_faces"), list) and item["card_faces"]:
                        face_uris = item["card_faces"][0].get("image_uris") or {}
                        image_uri = face_uris.get("small") or face_uris.get("normal")

                    prices = item.get("prices") or {}
                    price_raw = prices.get("usd") or prices.get("usd_foil")
                    price_usd = float(price_raw) if price_raw not in (None, "") else None

                    batch.append(
                        CardRecord(
                            game_id=self.game_id,
                            printing_id=str(item["id"]),
                            oracle_id=str(item.get("oracle_id") or item["id"]),
                            name=str(item.get("name", "")).strip(),
                            set_code=str(item.get("set", "")).lower(),
                            set_name=str(item.get("set_name", "")),
                            collector_number=str(item.get("collector_number", "")),
                            rarity=str(item.get("rarity", "")),
                            card_type=str(item.get("type_line", "")),
                            colors=list(item.get("colors") or []),
                            finishes=list(item.get("finishes") or ["nonfoil"]),
                            price_usd=price_usd,
                            image_uri=image_uri,
                        )
                    )
                    if len(batch) >= 2000:
                        total += catalog_db.upsert_cards(batch)
                        batch.clear()
                if batch:
                    total += catalog_db.upsert_cards(batch)
                return total
            finally:
                tmp_path.unlink(missing_ok=True)
        finally:
            if owns_client:
                http.close()


def _iter_json_array(path: Path, chunk_size: int = 1024 * 512) -> Iterator[dict]:
    """Incrementally yield objects from a large top-level JSON array without loading the whole file into RAM."""
    decoder = json.JSONDecoder()
    buf = ""
    in_array = False
    with path.open("r", encoding="utf-8") as f:
        while True:
            chunk = f.read(chunk_size)
            eof = chunk == ""
            buf += chunk
            pos = 0
            n = len(buf)
            if not in_array:
                while pos < n and buf[pos].isspace():
                    pos += 1
                if pos < n and buf[pos] == "[":
                    in_array = True
                    pos += 1
                elif eof:
                    return
                else:
                    buf = buf[pos:]
                    continue

            while True:
                while pos < n and buf[pos] in " \r\n\t,":
                    pos += 1
                if pos >= n:
                    break
                if buf[pos] == "]":
                    return
                try:
                    obj, end = decoder.raw_decode(buf, pos)
                except json.JSONDecodeError:
                    if eof:
                        raise
                    break
                if isinstance(obj, dict):
                    yield obj
                pos = end

            buf = buf[pos:]
            if eof:
                return

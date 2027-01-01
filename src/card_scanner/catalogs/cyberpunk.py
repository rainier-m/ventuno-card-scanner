from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Sequence

import httpx
from rapidfuzz import fuzz

from card_scanner.catalogs.base import CatalogAdapter, RoiBox
from card_scanner.models import CardRecord, OcrExtraction
from card_scanner.storage.catalog_db import CatalogDB

logger = logging.getLogger(__name__)

POKEWALLET_BASE_URL = "https://api.pokewallet.io/cpk"
NETDECK_CARDS_URL = "https://api.netdeck.gg/api/cards/cyberpunk"
USER_AGENT = "VentunoCardScanner/0.1 (local-hobby-scanner)"

# Official cyberpunktcg.com / netdeck.gg set code -> printed physical set code
_NETDECK_SET_CODE_MAP: dict[str, str] = {
    "welcometonightcityretail": "MS01-WNC",
    "welcometonightcitybeta": "MS01-WNC",
    "theheistretailstarterdeck": "SD01-WNC",
    "theheistbetastarterdeck": "SD01-WNC",
    "embracingpowerretailstarterdeck": "SD02-WNC",
    "embracingpowerbetastarterdeck": "SD02-WNC",
    "mercdemodeck": "DD01-WNC",
    "arasakademodeck": "DD02-WNC",
    "prereleaseretail": "PR-WNC",
    "prereleasebeta": "PR-WNC",
    "boxtoppersretail": "BT-WNC",
    "boxtoppersbeta": "BT-WNC",
    "edgerunneropens1": "EO-S1",
    "nightcitybrawls1": "NCB-S1",
    "nightcityshowdowns1": "NCS-S1",
    "judgepromos": "JP-S1",
    "prm01": "PRM01",
    "set-edgerunners-burn-bright": "EDG-BB",
}

_COLOR_MAP: dict[str, str] = {
    "red": "R",
    "yellow": "Y",
    "green": "G",
    "blue": "B",
    "r": "R",
    "y": "Y",
    "g": "G",
    "b": "B",
}

_CARD_TYPES = {"LEGEND", "UNIT", "GEAR", "PROGRAM"}

# Common Cyberpunk TCG classification/keyword pills that appear just beneath the title/subtitle
_TAG_TOKENS = {
    "MERC", "ROCKER", "SAMURAI", "CORPO", "NETRUNNER", "FIXER", "NOMAD", "SOLO",
    "TECHIE", "MEDTECH", "MEDIA", "LAWMAN", "GANG", "GANGER", "MAELSTROM", "TYGER CLAWS",
    "VALENTINOS", "VOODOO BOYS", "ANIMALS", "6TH STREET", "MOX", "ARASAKA",
    "MILITECH", "KANG TAO", "BIOTECHNICA", "TRAUMA TEAM", "NCPD", "MAXTAC",
    "CYBERWARE", "WEAPON", "VEHICLE", "QUICKHACK", "BRAINDANCE", "DAEMON",
    "ACTION", "EQUIPMENT", "DRONE", "AI", "CALL", "GO SOLO", "QUICK", "PLAY", "DEFEATED",
}

# Full combined serial e.g. "MS01-WNC β001", "MSOI-WNC 011", "SD01-WNC 003", "MS01-WNC 005b"
_SERIAL_PATTERN = re.compile(
    r"\b((?:MS|SD|DD|PR|BT|PRM)[0O]?[0-9OILl]?)\s*[-]?\s*([A-Z]{2,5})\s*(?:[\[\(][A-Zβß][\]\)]\s*)?[-:#]?\s*(?:([βßB8])(\d{3}[a-z]?)|(\d{3}[a-z]?))\b",
    re.IGNORECASE,
)

# Standalone set code along bottom-left edge (handles OCR 0->O, 1->I/L, C->G glitches & split lines like "MS01\nWNC(A)")
_SET_CODE_ONLY_PATTERN = re.compile(
    r"\b((?:MS|SD|DD|PR|BT|PRM)[0O]?[0-9OILl]?)\s*[-]?\s*(WN[CG][A-Z]{0,3}|[A-Z]{3,5})\b",
    re.IGNORECASE,
)

# Standalone diagonal collector number on yellow corner tab (e.g. "011", "005a", "β011", "B011")
_CORNER_NUM_PATTERN = re.compile(
    r"(?:^|[\s\[\(])(?:([βßB8])(\d{3}[a-z]?)|(\d{3}[a-z]?))(?=$|[\s\]\)])",
    re.IGNORECASE,
)


def _normalize_set_code_ocr(raw: str) -> str:
    """Normalize OCR lookalikes in Cyberpunk set prefix digits (e.g. MSOI-WNGIAJ -> MS01-WNC)."""
    s = raw.strip().upper().replace(" ", "")
    m = re.match(r"^(MS|SD|DD|PR|BT|PRM)([0-9OIL]{1,2})(-[A-Z]{2,7})?$", s)
    if not m:
        return s
    prefix, digits, suffix = m.group(1), m.group(2), m.group(3) or ""
    digits_fixed = digits.replace("O", "0").replace("I", "1").replace("L", "1")
    # OCR frequently reads "WNC[A]" as "WNCI", "WNCL", "WNCA", or "WNGIAJ"
    if suffix.startswith("-WNC") or suffix.startswith("-WNG"):
        suffix = "-WNC"
    return f"{prefix}{digits_fixed}{suffix}"


def _is_noise_line(line: str) -> bool:
    s = line.strip()
    if len(s) < 1:
        return True
    up = s.upper()
    if up in _CARD_TYPES:
        return True
    if re.fullmatch(r"[\d\s/\+\-€\$xX×]+", s):
        return True
    if re.match(r"^(?:I?LLUST\.?|ARTIST|TM\b|©|CD\s*PROJEKT|WEIRDCO)", up):
        return True
    if "CDPROJEKT" in up or "PROJEKT" in up:
        return True
    if _SET_CODE_ONLY_PATTERN.search(s) or _SERIAL_PATTERN.search(s):
        return True
    return False


def _is_tag_or_rules_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return True
    up = s.upper()
    if up in _TAG_TOKENS:
        return True
    # Multiple short tag tokens on one line (e.g. "MERC ROCKER SAMURAI")
    words = [w for w in re.split(r"[\s•·|]+", up) if w]
    if words and all(w in _TAG_TOKENS for w in words):
        return True
    # Rules sentences are mixed-case (contain lowercase letters) and typically have punctuation/periods
    lower_count = sum(1 for ch in s if ch.islower())
    upper_count = sum(1 for ch in s if ch.isupper())
    if lower_count > upper_count and len(s) >= 12:
        return True
    if "." in s and len(s) >= 15:
        return True
    return False


def _clean_title_lines(lines: Sequence[str]) -> str:
    kept: list[str] = []
    for raw in lines:
        s = raw.strip()
        if not s or _is_noise_line(s):
            continue
        if _is_tag_or_rules_line(s):
            if kept:
                break
            continue
        kept.append(s)
        if len(kept) >= 2:
            break
    if not kept:
        return ""
    if len(kept) == 1:
        return kept[0]
    # Cyberpunk cards display Name on line 1 and optional Subtitle on line 2 ("Name: Subtitle")
    if ":" in kept[0]:
        return kept[0]
    return f"{kept[0]}: {kept[1]}"


def _match_card_type(text: str) -> str:
    """Fuzzy-recognize Cyberpunk card-type badges (handles OCR glitches like 'LEGENO' -> 'Legend')."""
    if not text:
        return ""
    tokens = re.findall(r"[A-Za-z0-9]+", text.upper())
    for tok in tokens:
        if tok in _CARD_TYPES:
            return tok.title()
    best_ct = ""
    best_score = 0.0
    for tok in tokens:
        if len(tok) < 4:
            continue
        for ct in _CARD_TYPES:
            sc = fuzz.ratio(tok, ct)
            if sc > best_score:
                best_score = sc
                best_ct = ct
    return best_ct.title() if best_score >= 75.0 else ""


class CyberpunkAdapter(CatalogAdapter):
    game_id = "cyberpunk"
    display_name = "Cyberpunk TCG"
    ocr_mode = "roi"

    def __init__(
        self,
        api_key: str | None = None,
        seed_path: Path | None = None,
        use_official_api: bool = True,
    ) -> None:
        self.api_key = api_key
        self.seed_path = seed_path or Path("data/seeds/cyberpunk_wnc_seed.json")
        self.use_official_api = use_official_api

    def roi_profile(self) -> list[RoiBox]:
        # Verified across all 4 Cyberpunk TCG layouts (standard + full-art Legends, Units, Gears, Programs)
        return [
            RoiBox("type_line", 0.70, 0.02, 0.97, 0.10),
            RoiBox("legend_title", 0.17, 0.068, 0.82, 0.21),
            RoiBox("title", 0.04, 0.54, 0.92, 0.775),
            RoiBox("side_set", 0.00, 0.75, 0.09, 1.00, rotation_deg=-90.0),
            RoiBox("corner_num", 0.028, 0.87, 0.18, 1.00, rotation_deg=-45.0),
        ]

    def parse_ocr_lines(
        self,
        lines: Sequence[str],
        roi_texts: dict[str, str] | None = None,
    ) -> OcrExtraction:
        roi_texts = roi_texts or {}
        raw_lines = [line.strip() for line in lines if line and line.strip()]
        joined = "\n".join(raw_lines)

        # 1. Card Type (LEGEND / UNIT / GEAR / PROGRAM — tolerates OCR glitches like LEGENO)
        card_type = _match_card_type(roi_texts.get("type_line", ""))
        if not card_type:
            for line in raw_lines[:4]:
                card_type = _match_card_type(line)
                if card_type:
                    break

        # 2. Set code & Collector number: prefer dedicated rotated ROIs first so sideways side_set
        #    artifacts (like misreading diagonal "005b" as "009") never shadow corner_num.
        set_code: str | None = None
        collector_number: str | None = None
        is_beta = False

        corner_text = roi_texts.get("corner_num", "")
        if corner_text:
            corner_clean = _SET_CODE_ONLY_PATTERN.sub(" ", corner_text)
            m_num = _CORNER_NUM_PATTERN.search(corner_clean)
            if m_num:
                if m_num.group(1) is not None and m_num.group(2) is not None:
                    is_beta = True
                    collector_number = m_num.group(2).lower()
                elif m_num.group(3) is not None:
                    collector_number = m_num.group(3).lower()

        for src in (roi_texts.get("side_set", ""), corner_text):
            if not src:
                continue
            m_set = _SET_CODE_ONLY_PATTERN.search(src)
            if m_set:
                set_code = _normalize_set_code_ocr(f"{m_set.group(1)}-{m_set.group(2)}")
                break

        if not set_code or not collector_number:
            m = _SERIAL_PATTERN.search(joined)
            if m:
                if not set_code:
                    set_code = _normalize_set_code_ocr(f"{m.group(1)}-{m.group(2)}")
                if not collector_number:
                    if m.group(3) is not None and m.group(4) is not None:
                        is_beta = True
                        collector_number = m.group(4).lower()
                    elif m.group(5) is not None:
                        collector_number = m.group(5).lower()

        if not set_code:
            m_set = _SET_CODE_ONLY_PATTERN.search(joined)
            if m_set:
                set_code = _normalize_set_code_ocr(f"{m_set.group(1)}-{m_set.group(2)}")

        if not collector_number:
            m_num = _CORNER_NUM_PATTERN.search(_SET_CODE_ONLY_PATTERN.sub(" ", joined))
            if m_num:
                if m_num.group(1) is not None and m_num.group(2) is not None:
                    is_beta = True
                    collector_number = m_num.group(2).lower()
                elif m_num.group(3) is not None:
                    collector_number = m_num.group(3).lower()

        # 3. Title + optional Subtitle
        title = ""
        leg_lines = [s for s in roi_texts.get("legend_title", "").splitlines() if s.strip()]
        mid_lines = [s for s in roi_texts.get("title", "").splitlines() if s.strip()]

        if card_type == "Legend" and leg_lines:
            title = _clean_title_lines(leg_lines)
        if not title and mid_lines:
            title = _clean_title_lines(mid_lines)
        if not title and leg_lines:
            title = _clean_title_lines(leg_lines)
        if not title:
            title = _clean_title_lines(raw_lines)

        return OcrExtraction(
            game_id=self.game_id,
            title_text=title,
            set_code=set_code,
            collector_number=collector_number,
            type_line=card_type,
            raw_lines=raw_lines,
            metadata={"is_beta": is_beta, "card_type": card_type},
        )

    def sync(
        self,
        catalog_db: CatalogDB,
        client: httpx.Client | None = None,
    ) -> int:
        if self.api_key:
            return self._sync_pokewallet(catalog_db, client=client)

        if self.use_official_api:
            try:
                count = self._sync_official_netdeck(catalog_db, client=client)
                if count > 0:
                    return count
            except Exception as exc:
                if client is not None:
                    raise
                logger.warning("Official Cyberpunk TCG API sync failed (%s); falling back to local seed", exc)

        if self.seed_path.exists():
            return self.import_file(catalog_db, self.seed_path)
        return 0

    def _sync_official_netdeck(
        self,
        catalog_db: CatalogDB,
        client: httpx.Client | None = None,
    ) -> int:
        """Sync the full official English Cyberpunk TCG catalog from cyberpunktcg.com / api.netdeck.gg."""
        owns_client = client is None
        http = client or httpx.Client(
            timeout=httpx.Timeout(30.0, connect=10.0),
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            follow_redirects=True,
        )
        try:
            records: list[CardRecord] = []
            offset = 0
            limit = 100
            total: int | None = None

            while total is None or offset < total:
                resp = http.get(
                    NETDECK_CARDS_URL,
                    params={"limit": limit, "offset": offset},
                )
                if resp.status_code != 200:
                    raise RuntimeError(
                        f"Official Cyberpunk TCG API error {resp.status_code} at offset={offset}"
                    )
                payload = resp.json()
                items = payload.get("items") or []
                total = int(payload.get("total") or len(items))
                if not items:
                    break

                for item in items:
                    slug = str(item.get("slug") or "").strip()
                    oracle_id = str(item.get("id") or item.get("external_id") or slug)
                    display_name = str(item.get("display_name") or item.get("name") or "").strip()
                    if not display_name:
                        continue
                    card_type = str(item.get("card_type") or "").strip()
                    raw_color = str(item.get("color") or "").strip().lower()
                    colors = [_COLOR_MAP[raw_color]] if raw_color in _COLOR_MAP else []

                    printings = item.get("printings") or []
                    for p in printings:
                        lang = str(p.get("language") or "en").strip().lower()
                        if lang != "en":
                            continue
                        pid = str(p.get("id") or "").strip()
                        if not pid:
                            continue
                        set_obj = p.get("set") or {}
                        raw_set_code = str(set_obj.get("code") or "").strip()
                        set_name = str(set_obj.get("name") or raw_set_code).strip()
                        set_code = _NETDECK_SET_CODE_MAP.get(
                            raw_set_code.lower(), raw_set_code.upper() or "CPK"
                        )
                        collector = str(
                            p.get("collector_number") or item.get("print_number") or ""
                        ).strip()
                        rarity = str(p.get("rarity") or item.get("rarity") or "").strip().lower()
                        artist = str(p.get("artist") or item.get("artist") or "").strip()
                        finish = p.get("finish")
                        finishes = [str(finish).lower()] if finish else ["nonfoil", "foil"]

                        # Permanent redirect URL (never expires, serves fresh WebP render for exact printing)
                        image_uri = (
                            f"{NETDECK_CARDS_URL}/{slug}/image?printing={pid}"
                            if slug
                            else (p.get("image_url") or item.get("image_url"))
                        )
                        records.append(
                            CardRecord(
                                game_id=self.game_id,
                                printing_id=pid,
                                oracle_id=oracle_id,
                                name=display_name,
                                set_code=set_code,
                                set_name=set_name,
                                collector_number=collector,
                                rarity=rarity,
                                card_type=card_type,
                                colors=colors,
                                finishes=finishes,
                                price_usd=None,
                                image_uri=image_uri,
                                extra={
                                    "slug": slug,
                                    "artist": artist,
                                    "netdeck_set_code": raw_set_code,
                                    "is_beta": ("beta" in raw_set_code.lower()) or collector.startswith("β"),
                                },
                            )
                        )

                offset += len(items)

            if not records:
                return 0
            return catalog_db.upsert_cards(records, reconcile_by_set_collector=True)
        finally:
            if owns_client:
                http.close()

    def _sync_pokewallet(
        self,
        catalog_db: CatalogDB,
        client: httpx.Client | None = None,
    ) -> int:
        owns_client = client is None
        http = client or httpx.Client(
            base_url=POKEWALLET_BASE_URL,
            timeout=httpx.Timeout(30.0, connect=10.0),
            headers={"X-API-Key": self.api_key or "", "Accept": "application/json"},
        )
        try:
            sets_url = f"{POKEWALLET_BASE_URL}/sets"
            resp = http.get(sets_url, headers={"X-API-Key": self.api_key or ""})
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
                    headers={"X-API-Key": self.api_key or ""},
                )
                if cards_resp.status_code == 404:
                    cards_resp = http.get(
                        f"{POKEWALLET_BASE_URL}/cards",
                        params={"set": set_id},
                        headers={"X-API-Key": self.api_key or ""},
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

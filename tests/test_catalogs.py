import gzip
import json
from pathlib import Path

import httpx
import pytest

from card_scanner.catalogs.cyberpunk import CyberpunkAdapter
from card_scanner.catalogs.mtg import MagicAdapter
from card_scanner.catalogs.registry import CatalogRegistry
from card_scanner.catalogs.sorcery import SorceryAdapter
from card_scanner.storage.catalog_db import CatalogDB


def test_mtg_adapter_sync_parses_scryfall_bulk_and_skips_digital_only(tmp_data_dir: Path):
    bulk_payload = [
        {
            "id": "uuid-sol-ring-cmm",
            "oracle_id": "oracle-sol-ring",
            "name": "Sol Ring",
            "set": "cmm",
            "set_name": "Commander Masters",
            "collector_number": "378",
            "rarity": "uncommon",
            "type_line": "Artifact",
            "colors": [],
            "finishes": ["nonfoil", "foil"],
            "digital": False,
            "prices": {"usd": "1.85"},
            "image_uris": {"small": "https://cards.scryfall.io/small/sol.jpg", "art_crop": "https://cards.scryfall.io/art_crop/sol.jpg"},
        },
        {
            "id": "uuid-dfc-card",
            "oracle_id": "oracle-dfc",
            "name": "Delver of Secrets // Insectile Aberration",
            "set": "isd",
            "set_name": "Innistrad",
            "collector_number": "51",
            "rarity": "common",
            "type_line": "Creature — Human Wizard",
            "colors": ["U"],
            "finishes": ["nonfoil", "foil"],
            "digital": False,
            "prices": {"usd": "1.10"},
            "card_faces": [
                {"name": "Delver of Secrets", "image_uris": {"small": "https://cards.scryfall.io/small/delver.jpg"}}
            ],
        },
        {
            "id": "uuid-arena-only",
            "oracle_id": "oracle-arena",
            "name": "Alchemy Digital Card",
            "set": "ymkm",
            "set_name": "Alchemy",
            "collector_number": "1",
            "rarity": "rare",
            "digital": True,
            "prices": {"usd": None},
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/bulk-data/default-cards"):
            return httpx.Response(200, json={"download_uri": "https://data.scryfall.io/default-cards.json"})
        if request.url.path.endswith("/default-cards.json"):
            return httpx.Response(200, json=bulk_payload)
        return httpx.Response(404)

    db = CatalogDB(tmp_data_dir / "catalog.db")
    adapter = MagicAdapter()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        count = adapter.sync(db, client=client)

    assert count == 2
    assert db.count_by_game() == {"mtg": 2}
    sol = db.get_card("mtg", "uuid-sol-ring-cmm")
    assert sol is not None
    assert sol.price_usd == pytest.approx(1.85)
    assert sol.image_uri == "https://cards.scryfall.io/small/sol.jpg"
    delver = db.get_card("mtg", "uuid-dfc-card")
    assert delver is not None
    assert delver.image_uri == "https://cards.scryfall.io/small/delver.jpg"


def test_mtg_adapter_sync_supports_2026_jsonl_gz_download_uri(tmp_data_dir: Path):
    jsonl_lines = "\n".join(
        [
            json.dumps(
                {
                    "id": "uuid-fra-254",
                    "oracle_id": "oracle-pyro",
                    "name": "Way of the Pyromancer",
                    "set": "fra",
                    "set_name": "Reality Fracture",
                    "collector_number": "254",
                    "rarity": "uncommon",
                    "type_line": "Legendary Enchantment",
                    "digital": False,
                    "prices": {"usd": "0.50"},
                    "image_uris": {"small": "https://cards.scryfall.io/small/pyro.jpg"},
                }
            ),
            json.dumps(
                {
                    "id": "uuid-fra-087",
                    "oracle_id": "oracle-echo",
                    "name": "Identity Echo",
                    "set": "fra",
                    "set_name": "Reality Fracture",
                    "collector_number": "0087",
                    "rarity": "rare",
                    "type_line": "Enchantment",
                    "digital": False,
                    "prices": {"usd": "1.25"},
                    "image_uris": {"small": "https://cards.scryfall.io/small/echo.jpg"},
                }
            ),
        ]
    )
    gz_bytes = gzip.compress(jsonl_lines.encode("utf-8"))

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/bulk-data/default-cards"):
            return httpx.Response(
                200,
                json={
                    "object": "bulk_data",
                    "type": "default_cards",
                    "jsonl_download_uri": "https://data.scryfall.io/default-cards/default-cards.jsonl.gz",
                },
            )
        if request.url.path.endswith(".jsonl.gz"):
            return httpx.Response(200, content=gz_bytes)
        return httpx.Response(404)

    db = CatalogDB(tmp_data_dir / "catalog.db")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        count = MagicAdapter().sync(db, client=client)

    assert count == 2
    assert len(db.search_by_name("mtg", "Way of the Pyromancer")) == 1
    assert len(db.find_by_set_collector("mtg", "FRA", "87")) == 1


def test_mtg_adapter_parse_ocr_extracts_title_set_and_collector():
    adapter = MagicAdapter()
    ext = adapter.parse_ocr_lines(
        lines=["Sol Ring", "Artifact", "0378 U", "CMM • EN"],
        roi_texts={"title": "Sol Ring", "type_line": "Artifact", "collector": "0378 U\nCMM • EN"},
    )
    assert ext.title_text == "Sol Ring"
    assert ext.set_code == "CMM"
    assert ext.collector_number == "0378"

    ext2 = adapter.parse_ocr_lines(
        lines=["Arcane Signet", "240/300 LTC"],
        roi_texts={"title": "Arcane Signet", "collector": "240/300 LTC"},
    )
    assert ext2.set_code == "LTC"
    assert ext2.collector_number == "240"


def test_cyberpunk_adapter_seed_load_and_csv_import(tmp_data_dir: Path, tmp_path: Path):
    db = CatalogDB(tmp_data_dir / "catalog.db")
    adapter = CyberpunkAdapter(seed_path=Path("data/seeds/cyberpunk_wnc_seed.json"), use_official_api=False)
    count = adapter.sync(db)
    assert count >= 30
    assert len(db.search_by_name("cyberpunk", "Jackie Welles")) == 1
    assert len(db.search_by_name("cyberpunk", "Zetatech Faceplate")) == 1

    csv_file = tmp_path / "extra_cpk.csv"
    csv_file.write_text(
        "printing_id,name,set_code,set_name,collector_number,rarity,card_type,price_usd\n"
        "prm-wnc-001,Skippy: Smart Pistol,PRM-WNC,Welcome to Night City Promos,001,promo,Gear,12.50\n",
        encoding="utf-8",
    )
    added = adapter.import_file(db, csv_file)
    assert added == 1
    skippy = db.get_card("cyberpunk", "prm-wnc-001")
    assert skippy is not None
    assert skippy.price_usd == pytest.approx(12.50)


def test_cyberpunk_official_netdeck_sync_and_roi_parsing_retail_vs_beta(tmp_data_dir: Path):
    from card_scanner.matching.matcher import CardMatcher
    from card_scanner.matching.thumb_cache import ThumbnailCache

    payload = {
        "total": 1,
        "limit": 100,
        "offset": 0,
        "items": [
            {
                "id": "oracle-johnny-nsf",
                "display_name": "Johnny Silverhand: Never Stop Fighting",
                "slug": "johnny-silverhand-never-stop-fighting",
                "card_type": "Unit",
                "color": "Red",
                "print_number": "011",
                "printings": [
                    {
                        "id": "14ab188f-retail-011",
                        "collector_number": "011",
                        "language": "en",
                        "rarity": "Epic",
                        "artist": "Łukasz Poller",
                        "set": {"code": "welcometonightcityretail", "name": "Welcome to Night City — Retail"},
                    },
                    {
                        "id": "975957a0-beta-011",
                        "collector_number": "β011",
                        "language": "en",
                        "rarity": "Epic",
                        "artist": "Łukasz Poller",
                        "set": {"code": "welcometonightcitybeta", "name": "Welcome to Night City — Beta"},
                    },
                    {
                        "id": "41e87b8f-iconic-159",
                        "collector_number": "159",
                        "language": "en",
                        "rarity": "Iconic Other",
                        "artist": "Atomhawk",
                        "set": {"code": "welcometonightcityretail", "name": "Welcome to Night City — Retail"},
                    },
                    {
                        "id": "5fcbe583-fr-011",
                        "collector_number": "011",
                        "language": "fr",
                        "rarity": "Epic",
                        "set": {"code": "welcometonightcityretail-fr", "name": "Welcome to Night City — FR"},
                    },
                ],
            }
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    db = CatalogDB(tmp_data_dir / "catalog.db")
    adapter = CyberpunkAdapter()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        count = adapter.sync(db, client=client)

    # Skips FR printing, keeps 3 EN printings with permanent image URLs
    assert count == 3
    retail = db.get_card("cyberpunk", "14ab188f-retail-011")
    assert retail is not None
    assert retail.set_code == "MS01-WNC"
    assert retail.colors == ["R"]
    assert retail.image_uri == (
        "https://api.netdeck.gg/api/cards/cyberpunk/"
        "johnny-silverhand-never-stop-fighting/image?printing=14ab188f-retail-011"
    )

    # Real webcam OCR output with UNIT badge, subtitle, and MSOI-WNCI glitch -> matches Retail #011!
    ext_retail = adapter.parse_ocr_lines(
        lines=["UNIT", "06", "JOHNNY SILVERHAND", "NEVER STOP FIGHTING", "MSOI-WNCI"],
        roi_texts={
            "type_line": "UNIT",
            "legend_title": "",
            "title": "JOHNNY SILVERHAND\nNEVER STOP FIGHTING",
            "side_set": "MSOI-WNCI",
            "corner_num": "011",
        },
    )
    assert ext_retail.title_text == "JOHNNY SILVERHAND: NEVER STOP FIGHTING"
    assert ext_retail.set_code == "MS01-WNC"
    assert ext_retail.collector_number == "011"
    assert ext_retail.type_line == "Unit"
    assert ext_retail.metadata["is_beta"] is False

    matcher = CardMatcher(db, ThumbnailCache(tmp_data_dir / "thumbs", db, enabled=False))
    res_retail = matcher.match("cyberpunk", ext_retail)
    assert res_retail.decision == "auto_accept"
    assert res_retail.matched_card is not None
    assert res_retail.matched_card.printing_id == "14ab188f-retail-011"
    assert res_retail.confidence == pytest.approx(1.0)

    # Beta corner "B011" + no-space subtitle "NEVERSTOPFIGHTING" -> matches Beta #β011!
    ext_beta = adapter.parse_ocr_lines(
        lines=["UNIT", "JOHNNY SILVERHAND", "NEVERSTOPFIGHTING", "MSO1-WNC[A]", "B011"],
        roi_texts={
            "type_line": "UNIT",
            "title": "JOHNNY SILVERHAND\nNEVERSTOPFIGHTING\nMERC",
            "side_set": "MSO1-WNC[A]",
            "corner_num": "01-WNC[A]\nB011",
        },
    )
    assert ext_beta.title_text == "JOHNNY SILVERHAND: NEVERSTOPFIGHTING"
    assert ext_beta.set_code == "MS01-WNC"
    assert ext_beta.collector_number == "011"
    assert ext_beta.metadata["is_beta"] is True

    res_beta = matcher.match("cyberpunk", ext_beta)
    assert res_beta.decision == "auto_accept"
    assert res_beta.matched_card is not None
    assert res_beta.matched_card.printing_id == "975957a0-beta-011"

    # Fuzzy Legend badge ("LEGENO"), split-line set ("MS01\nWNC(A)"), WNG glitch, and corner priority over side noise
    ext_legend = adapter.parse_ocr_lines(
        lines=["LEGENO", "V", "STREETKID", "MSOI-WNGIAJ", "009", "005b"],
        roi_texts={
            "type_line": "LEGENO",
            "legend_title": "V\nSTREETKID",
            "title": "NIGE",
            "side_set": "MSOI-WNGIAJ\n009",
            "corner_num": "005b",
        },
    )
    assert ext_legend.type_line == "Legend"
    assert ext_legend.title_text == "V: STREETKID"
    assert ext_legend.set_code == "MS01-WNC"
    assert ext_legend.collector_number == "005b"

    ext_split = adapter.parse_ocr_lines(
        lines=["UNIT", "SCREW", "LOVELORN FOOL", "MS01", "WNC(A)"],
        roi_texts={
            "type_line": "UNIT",
            "title": "SCREW\nLOVELORN FOOL\nGANGER",
            "side_set": "MS01\nWNC(A)",
            "corner_num": "018",
        },
    )
    assert ext_split.title_text == "SCREW: LOVELORN FOOL"
    assert ext_split.set_code == "MS01-WNC"
    assert ext_split.collector_number == "018"


def test_cyberpunk_adapter_ocr_normalizes_beta_prefix_and_serials():
    adapter = CyberpunkAdapter()

    for raw_beta in ["β001", "B001", "8001"]:
        ext = adapter.parse_ocr_lines(["Johnny Silverhand", f"MS01-WNC {raw_beta}"])
        assert ext.set_code == "MS01-WNC"
        assert ext.collector_number == "001"
        assert ext.metadata.get("is_beta") is True

    ext_sd = adapter.parse_ocr_lines(["Jackie Welles: Pour One Out For Me", "SD01-WNC 003"])
    assert ext_sd.set_code == "SD01-WNC"
    assert ext_sd.collector_number == "003"
    assert ext_sd.metadata.get("is_beta") is False

    ext_variant = adapter.parse_ocr_lines(["V: Streetkid", "MS01-WNC 005b"])
    assert ext_variant.set_code == "MS01-WNC"
    assert ext_variant.collector_number == "005b"


def test_cyberpunk_pokewallet_sync_and_429_preserves_existing_catalog(tmp_data_dir: Path):
    db = CatalogDB(tmp_data_dir / "catalog.db")
    seed_adapter = CyberpunkAdapter(seed_path=Path("data/seeds/cyberpunk_wnc_seed.json"))
    initial = seed_adapter.sync(db)
    assert initial >= 30

    seen_headers: list[str | None] = []

    def ok_handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(request.headers.get("X-API-Key"))
        if request.url.path == "/cpk/sets":
            return httpx.Response(200, json={"data": [{"id": "ms01-wnc", "code": "MS01-WNC", "name": "Welcome to Night City"}]})
        if request.url.path in ("/cpk/sets/ms01-wnc/cards", "/cpk/cards"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "cpk-api-171",
                            "name": "Sasha Yakovleva",
                            "set_code": "MS01-WNC",
                            "set_name": "Welcome to Night City",
                            "collector_number": "171",
                            "rarity": "iconic",
                            "type": "Legend",
                            "price_usd": 45.0,
                            "image_url": "https://cdn.pokewallet.io/cpk/171.jpg",
                        }
                    ]
                },
            )
        return httpx.Response(404)

    api_adapter = CyberpunkAdapter(api_key="pk_test_123", seed_path=Path("data/seeds/cyberpunk_wnc_seed.json"))
    with httpx.Client(transport=httpx.MockTransport(ok_handler)) as client:
        synced = api_adapter.sync(db, client=client)
    assert synced == 1
    assert all(h == "pk_test_123" for h in seen_headers)
    assert db.get_card("cyberpunk", "cpk-api-171") is not None

    # Now simulate HTTP 429 rate limit: must raise error AND preserve all existing DB rows!
    count_before = db.count_by_game()["cyberpunk"]

    def rate_limit_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": "rate limit exceeded"})

    with httpx.Client(transport=httpx.MockTransport(rate_limit_handler)) as client:
        with pytest.raises(RuntimeError, match="429"):
            api_adapter.sync(db, client=client)

    assert db.count_by_game()["cyberpunk"] == count_before


def test_sorcery_adapter_parses_official_api_payload_and_registry(tmp_data_dir: Path):
    payload = [
        {
            "name": "Philosopher's Stone",
            "guardian": {"rarity": "Unique", "type": "Artifact"},
            "sets": [
                {
                    "name": "Alpha",
                    "slug": "alp",
                    "variants": [{"slug": "alp_philosophers_stone_b_s", "finish": "Standard"}],
                }
            ],
        }
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    db = CatalogDB(tmp_data_dir / "catalog.db")
    adapter = SorceryAdapter()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        count = adapter.sync(db, client=client)
    assert count == 1
    hits = db.search_by_name("sorcery", "Philosopher")
    assert len(hits) == 1
    assert hits[0].set_code == "alp"

    reg = CatalogRegistry.default(seed_path=Path("data/seeds/cyberpunk_wnc_seed.json"))
    assert set(reg.all_ids()) == {"mtg", "cyberpunk", "sorcery"}

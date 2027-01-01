from __future__ import annotations

import json
import re
import sqlite3
import threading
from pathlib import Path
from typing import Sequence

from card_scanner.models import CardRecord, utc_now_iso


def normalize_collector(value: str) -> str:
    cleaned = value.strip().lower()
    if not cleaned:
        return ""
    # Strip leading zeros from numeric portion (e.g., "0378" -> "378", "005b" -> "5b")
    m = re.match(r"^0*(\d+[a-z]*)$", cleaned)
    if m:
        return m.group(1)
    return cleaned


def _fts_query(raw: str, operator: str = "AND") -> str:
    tokens = re.findall(r"[0-9A-Za-z]+", raw)
    if not tokens:
        return ""
    if operator == "OR":
        usable = [t for t in tokens[:8] if len(t) >= 3 and any(ch.isalpha() for ch in t)]
        if not usable:
            usable = tokens[:8]
        return " OR ".join(f'"{t}"*' for t in usable)
    return " ".join(f'"{t}"*' for t in tokens[:8])


class CatalogDB:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS cards (
                    game_id TEXT NOT NULL,
                    printing_id TEXT NOT NULL,
                    oracle_id TEXT NOT NULL DEFAULT '',
                    name TEXT NOT NULL,
                    name_lower TEXT NOT NULL,
                    set_code TEXT NOT NULL DEFAULT '',
                    set_code_lower TEXT NOT NULL DEFAULT '',
                    set_name TEXT NOT NULL DEFAULT '',
                    collector_number TEXT NOT NULL DEFAULT '',
                    collector_norm TEXT NOT NULL DEFAULT '',
                    rarity TEXT NOT NULL DEFAULT '',
                    card_type TEXT NOT NULL DEFAULT '',
                    colors_json TEXT NOT NULL DEFAULT '[]',
                    finishes_json TEXT NOT NULL DEFAULT '["nonfoil"]',
                    price_usd REAL,
                    image_uri TEXT,
                    extra_json TEXT NOT NULL DEFAULT '{}',
                    PRIMARY KEY (game_id, printing_id)
                );
                CREATE INDEX IF NOT EXISTS idx_cards_name_lower
                    ON cards(game_id, name_lower);
                CREATE INDEX IF NOT EXISTS idx_cards_set_col
                    ON cards(game_id, set_code_lower, collector_norm);

                CREATE VIRTUAL TABLE IF NOT EXISTS cards_fts USING fts5(
                    name,
                    set_code,
                    collector_number,
                    content='cards',
                    content_rowid='rowid'
                );

                CREATE TRIGGER IF NOT EXISTS cards_ai AFTER INSERT ON cards BEGIN
                    INSERT INTO cards_fts(rowid, name, set_code, collector_number)
                    VALUES (new.rowid, new.name, new.set_code, new.collector_number);
                END;

                CREATE TRIGGER IF NOT EXISTS cards_ad AFTER DELETE ON cards BEGIN
                    INSERT INTO cards_fts(cards_fts, rowid, name, set_code, collector_number)
                    VALUES ('delete', old.rowid, old.name, old.set_code, old.collector_number);
                END;

                CREATE TRIGGER IF NOT EXISTS cards_au AFTER UPDATE ON cards BEGIN
                    INSERT INTO cards_fts(cards_fts, rowid, name, set_code, collector_number)
                    VALUES ('delete', old.rowid, old.name, old.set_code, old.collector_number);
                    INSERT INTO cards_fts(rowid, name, set_code, collector_number)
                    VALUES (new.rowid, new.name, new.set_code, new.collector_number);
                END;

                CREATE TABLE IF NOT EXISTS card_hashes (
                    game_id TEXT NOT NULL,
                    printing_id TEXT NOT NULL,
                    dhash TEXT NOT NULL,
                    phash TEXT NOT NULL,
                    color_hist_json TEXT NOT NULL,
                    thumb_path TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (game_id, printing_id)
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_card(row: sqlite3.Row) -> CardRecord:
        return CardRecord(
            game_id=row["game_id"],
            printing_id=row["printing_id"],
            oracle_id=row["oracle_id"],
            name=row["name"],
            set_code=row["set_code"],
            set_name=row["set_name"],
            collector_number=row["collector_number"],
            rarity=row["rarity"],
            card_type=row["card_type"],
            colors=json.loads(row["colors_json"]),
            finishes=json.loads(row["finishes_json"]),
            price_usd=row["price_usd"],
            image_uri=row["image_uri"],
            extra=json.loads(row["extra_json"]),
        )

    def upsert_cards(
        self,
        cards: Sequence[CardRecord],
        reconcile_by_set_collector: bool = False,
    ) -> int:
        if not cards:
            return 0
        with self._lock:
            with self._conn:
                cur = self._conn.cursor()
                for c in cards:
                    sc_lower = c.set_code.lower()
                    cn_norm = normalize_collector(c.collector_number)
                    if reconcile_by_set_collector and sc_lower and cn_norm:
                        cur.execute(
                            """
                            DELETE FROM cards
                            WHERE game_id = ? AND set_code_lower = ? AND collector_norm = ? AND printing_id != ?
                            """,
                            (c.game_id, sc_lower, cn_norm, c.printing_id),
                        )
                    cur.execute(
                        """
                        INSERT INTO cards (
                            game_id, printing_id, oracle_id, name, name_lower,
                            set_code, set_code_lower, set_name, collector_number, collector_norm,
                            rarity, card_type, colors_json, finishes_json, price_usd, image_uri, extra_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(game_id, printing_id) DO UPDATE SET
                            oracle_id=excluded.oracle_id,
                            name=excluded.name,
                            name_lower=excluded.name_lower,
                            set_code=excluded.set_code,
                            set_code_lower=excluded.set_code_lower,
                            set_name=excluded.set_name,
                            collector_number=excluded.collector_number,
                            collector_norm=excluded.collector_norm,
                            rarity=excluded.rarity,
                            card_type=excluded.card_type,
                            colors_json=excluded.colors_json,
                            finishes_json=excluded.finishes_json,
                            price_usd=excluded.price_usd,
                            image_uri=excluded.image_uri,
                            extra_json=excluded.extra_json
                        """,
                        (
                            c.game_id,
                            c.printing_id,
                            c.oracle_id,
                            c.name,
                            c.name.lower(),
                            c.set_code,
                            sc_lower,
                            c.set_name,
                            c.collector_number,
                            cn_norm,
                            c.rarity,
                            c.card_type,
                            json.dumps(c.colors),
                            json.dumps(c.finishes),
                            c.price_usd,
                            c.image_uri,
                            json.dumps(c.extra),
                        ),
                    )
            return len(cards)

    def get_card(self, game_id: str, printing_id: str) -> CardRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM cards WHERE game_id = ? AND printing_id = ?",
                (game_id, printing_id),
            ).fetchone()
            return self._row_to_card(row) if row else None

    def get_card_metadata(
        self, pairs: Sequence[tuple[str, str]]
    ) -> dict[tuple[str, str], dict]:
        unique = list({(g, p) for g, p in pairs if g and p})
        if not unique:
            return {}
        out: dict[tuple[str, str], dict] = {}
        with self._lock:
            # Query in batches of 200 to stay well under SQLite variable limits
            for i in range(0, len(unique), 200):
                chunk = unique[i : i + 200]
                cond = " OR ".join("(game_id = ? AND printing_id = ?)" for _ in chunk)
                params: list[str] = []
                for g, p in chunk:
                    params.extend([g, p])
                rows = self._conn.execute(
                    f"""
                    SELECT game_id, printing_id, image_uri, colors_json, card_type, rarity
                    FROM cards
                    WHERE ({cond})
                    """,
                    params,
                ).fetchall()
                for r in rows:
                    try:
                        colors = json.loads(r["colors_json"]) if r["colors_json"] else []
                    except Exception:
                        colors = []
                    out[(r["game_id"], r["printing_id"])] = {
                        "image_uri": str(r["image_uri"]) if r["image_uri"] else None,
                        "colors": list(colors) if isinstance(colors, list) else [],
                        "card_type": str(r["card_type"] or ""),
                        "rarity": str(r["rarity"] or ""),
                    }
        return out

    def get_image_uris(
        self, pairs: Sequence[tuple[str, str]]
    ) -> dict[tuple[str, str], str]:
        meta = self.get_card_metadata(pairs)
        return {k: v["image_uri"] for k, v in meta.items() if v.get("image_uri")}

    def get_printings_by_name(self, game_id: str, name: str) -> list[CardRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM cards WHERE game_id = ? AND name_lower = ? ORDER BY set_code, collector_number",
                (game_id, name.strip().lower()),
            ).fetchall()
            return [self._row_to_card(r) for r in rows]

    def find_by_set_collector(
        self, game_id: str, set_code: str, collector_number: str
    ) -> list[CardRecord]:
        sc = set_code.strip().lower()
        cn = normalize_collector(collector_number)
        if not sc or not cn:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM cards
                WHERE game_id = ? AND set_code_lower = ? AND collector_norm = ?
                """,
                (game_id, sc, cn),
            ).fetchall()
            return [self._row_to_card(r) for r in rows]

    def find_by_name_and_collector(
        self, game_id: str, name: str, collector_number: str
    ) -> list[CardRecord]:
        nl = name.strip().lower()
        cn = normalize_collector(collector_number)
        if not nl or not cn:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM cards
                WHERE game_id = ? AND name_lower = ? AND collector_norm = ?
                """,
                (game_id, nl, cn),
            ).fetchall()
            return [self._row_to_card(r) for r in rows]

    def find_by_name_and_set(
        self, game_id: str, name: str, set_code: str
    ) -> list[CardRecord]:
        nl = name.strip().lower()
        sc = set_code.strip().lower()
        if not nl or not sc:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM cards
                WHERE game_id = ? AND name_lower = ? AND set_code_lower = ?
                """,
                (game_id, nl, sc),
            ).fetchall()
            return [self._row_to_card(r) for r in rows]

    def _run_fts(self, game_id: str, fts_q: str, limit: int) -> list[sqlite3.Row]:
        if not fts_q:
            return []
        try:
            return self._conn.execute(
                """
                SELECT c.* FROM cards_fts f
                JOIN cards c ON c.rowid = f.rowid
                WHERE c.game_id = ? AND cards_fts MATCH ?
                ORDER BY bm25(cards_fts)
                LIMIT ?
                """,
                (game_id, fts_q, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return []

    def search_by_name(
        self, game_id: str, query: str, limit: int = 25
    ) -> list[CardRecord]:
        q_clean = query.strip()
        if not q_clean:
            return []
        with self._lock:
            rows = self._run_fts(game_id, _fts_query(q_clean, "AND"), limit)
            if not rows:
                # Recover from single-token OCR typos / stray mana digits via OR query with wider candidate pool
                or_q = _fts_query(q_clean, "OR")
                if or_q:
                    rows = self._run_fts(game_id, or_q, max(limit, 120))
            if not rows:
                like = f"%{q_clean.lower()}%"
                rows = self._conn.execute(
                    """
                    SELECT * FROM cards
                    WHERE game_id = ? AND name_lower LIKE ?
                    ORDER BY name_lower
                    LIMIT ?
                    """,
                    (game_id, like, limit),
                ).fetchall()
            return [self._row_to_card(r) for r in rows]

    def list_cards(self, game_id: str, limit: int = 500) -> list[CardRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM cards WHERE game_id = ? ORDER BY name_lower LIMIT ?",
                (game_id, limit),
            ).fetchall()
            return [self._row_to_card(r) for r in rows]

    def count_by_game(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT game_id, COUNT(*) AS cnt FROM cards GROUP BY game_id"
            ).fetchall()
            return {r["game_id"]: int(r["cnt"]) for r in rows}

    def save_visual_hash(
        self,
        game_id: str,
        printing_id: str,
        dhash: str,
        phash: str,
        color_hist: list[float],
        thumb_path: str,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO card_hashes (
                    game_id, printing_id, dhash, phash, color_hist_json, thumb_path, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(game_id, printing_id) DO UPDATE SET
                    dhash=excluded.dhash,
                    phash=excluded.phash,
                    color_hist_json=excluded.color_hist_json,
                    thumb_path=excluded.thumb_path,
                    updated_at=excluded.updated_at
                """,
                (
                    game_id,
                    printing_id,
                    dhash,
                    phash,
                    json.dumps(color_hist),
                    thumb_path,
                    utc_now_iso(),
                ),
            )
            self._conn.commit()

    def get_visual_hash(self, game_id: str, printing_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM card_hashes WHERE game_id = ? AND printing_id = ?",
                (game_id, printing_id),
            ).fetchone()
            if not row:
                return None
            return {
                "dhash": row["dhash"],
                "phash": row["phash"],
                "color_hist": json.loads(row["color_hist_json"]),
                "thumb_path": row["thumb_path"],
                "updated_at": row["updated_at"],
            }

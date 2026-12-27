from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from card_scanner.models import (
    CandidateMatch,
    CardRecord,
    ReviewItem,
    ScanRecord,
    SessionRecord,
    utc_now_iso,
)


class CollectionDB:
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
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    game_id TEXT NOT NULL DEFAULT 'mtg',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS scanned_cards (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    game_id TEXT NOT NULL,
                    printing_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    set_code TEXT NOT NULL DEFAULT '',
                    set_name TEXT NOT NULL DEFAULT '',
                    collector_number TEXT NOT NULL DEFAULT '',
                    finish TEXT NOT NULL DEFAULT 'nonfoil',
                    quantity INTEGER NOT NULL DEFAULT 1,
                    confidence REAL NOT NULL DEFAULT 0.0,
                    price_usd REAL,
                    image_path TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(id)
                );
                CREATE INDEX IF NOT EXISTS idx_scans_session ON scanned_cards(session_id);
                CREATE INDEX IF NOT EXISTS idx_scans_game ON scanned_cards(game_id);

                CREATE TABLE IF NOT EXISTS review_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL,
                    game_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    raw_ocr_text TEXT NOT NULL DEFAULT '',
                    confidence REAL NOT NULL DEFAULT 0.0,
                    image_path TEXT,
                    candidates_json TEXT NOT NULL DEFAULT '[]',
                    status TEXT NOT NULL DEFAULT 'pending',
                    stack_index INTEGER,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(id)
                );
                CREATE INDEX IF NOT EXISTS idx_review_status ON review_queue(status);
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def create_session(self, name: str, game_id: str = "mtg") -> SessionRecord:
        now = utc_now_iso()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO sessions (name, game_id, created_at) VALUES (?, ?, ?)",
                (name.strip() or "Default Session", game_id, now),
            )
            self._conn.commit()
            return SessionRecord(id=cur.lastrowid, name=name.strip() or "Default Session", game_id=game_id, created_at=now)

    def list_sessions(self) -> list[SessionRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM sessions ORDER BY id DESC").fetchall()
            return [
                SessionRecord(
                    id=r["id"],
                    name=r["name"],
                    game_id=r["game_id"],
                    created_at=r["created_at"],
                )
                for r in rows
            ]

    def get_or_create_default_session(self, game_id: str = "mtg") -> SessionRecord:
        sessions = self.list_sessions()
        if sessions:
            return sessions[0]
        return self.create_session("Session 1", game_id)

    @staticmethod
    def _row_to_scan(r: sqlite3.Row) -> ScanRecord:
        return ScanRecord(
            id=r["id"],
            session_id=r["session_id"],
            game_id=r["game_id"],
            printing_id=r["printing_id"],
            name=r["name"],
            set_code=r["set_code"],
            set_name=r["set_name"],
            collector_number=r["collector_number"],
            finish=r["finish"],
            quantity=r["quantity"],
            confidence=r["confidence"],
            price_usd=r["price_usd"],
            image_path=r["image_path"],
            created_at=r["created_at"],
        )

    def add_scan(self, scan: ScanRecord) -> ScanRecord:
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO scanned_cards (
                    session_id, game_id, printing_id, name, set_code, set_name,
                    collector_number, finish, quantity, confidence, price_usd, image_path, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    scan.session_id,
                    scan.game_id,
                    scan.printing_id,
                    scan.name,
                    scan.set_code,
                    scan.set_name,
                    scan.collector_number,
                    scan.finish,
                    scan.quantity,
                    scan.confidence,
                    scan.price_usd,
                    scan.image_path,
                    scan.created_at,
                ),
            )
            self._conn.commit()
            return scan.model_copy(update={"id": cur.lastrowid})

    def list_scans(
        self,
        session_id: int | None = None,
        game_id: str | None = None,
        search: str | None = None,
        limit: int = 500,
    ) -> list[ScanRecord]:
        clauses = ["1=1"]
        params: list = []
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if game_id:
            clauses.append("game_id = ?")
            params.append(game_id)
        if search and search.strip():
            like = f"%{search.strip().lower()}%"
            clauses.append("(LOWER(name) LIKE ? OR LOWER(set_code) LIKE ? OR LOWER(collector_number) LIKE ?)")
            params.extend([like, like, like])
        params.append(limit)
        sql = f"SELECT * FROM scanned_cards WHERE {' AND '.join(clauses)} ORDER BY id DESC LIMIT ?"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [self._row_to_scan(r) for r in rows]

    def get_scan(self, scan_id: int) -> ScanRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM scanned_cards WHERE id = ?", (scan_id,)).fetchone()
            return self._row_to_scan(row) if row else None

    def update_scan(
        self,
        scan_id: int,
        finish: str | None = None,
        quantity: int | None = None,
    ) -> ScanRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM scanned_cards WHERE id = ?", (scan_id,)).fetchone()
            if not row:
                return None
            new_finish = finish if finish is not None else row["finish"]
            new_qty = max(1, quantity) if quantity is not None else row["quantity"]
            self._conn.execute(
                "UPDATE scanned_cards SET finish = ?, quantity = ? WHERE id = ?",
                (new_finish, new_qty, scan_id),
            )
            self._conn.commit()
            updated = self._conn.execute("SELECT * FROM scanned_cards WHERE id = ?", (scan_id,)).fetchone()
            return self._row_to_scan(updated)

    def delete_scan(self, scan_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM scanned_cards WHERE id = ?", (scan_id,))
            self._conn.commit()
            return cur.rowcount > 0

    @staticmethod
    def _row_to_review(r: sqlite3.Row) -> ReviewItem:
        raw_cands = json.loads(r["candidates_json"])
        cands = [CandidateMatch.model_validate(item) for item in raw_cands]
        return ReviewItem(
            id=r["id"],
            session_id=r["session_id"],
            game_id=r["game_id"],
            reason=r["reason"],
            raw_ocr_text=r["raw_ocr_text"],
            confidence=r["confidence"],
            image_path=r["image_path"],
            candidates=cands,
            status=r["status"],
            stack_index=r["stack_index"],
            created_at=r["created_at"],
        )

    def add_review_item(self, item: ReviewItem) -> ReviewItem:
        with self._lock:
            cands_json = json.dumps([c.model_dump() for c in item.candidates])
            cur = self._conn.execute(
                """
                INSERT INTO review_queue (
                    session_id, game_id, reason, raw_ocr_text, confidence,
                    image_path, candidates_json, status, stack_index, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.session_id,
                    item.game_id,
                    item.reason,
                    item.raw_ocr_text,
                    item.confidence,
                    item.image_path,
                    cands_json,
                    item.status,
                    item.stack_index,
                    item.created_at,
                ),
            )
            self._conn.commit()
            return item.model_copy(update={"id": cur.lastrowid})

    def get_review_item(self, review_id: int) -> ReviewItem | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM review_queue WHERE id = ?", (review_id,)).fetchone()
            return self._row_to_review(row) if row else None

    def list_review_items(self, status: str = "pending") -> list[ReviewItem]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM review_queue WHERE status = ? ORDER BY id ASC",
                (status,),
            ).fetchall()
            return [self._row_to_review(r) for r in rows]

    def resolve_review_item(
        self,
        review_id: int,
        chosen: CardRecord,
        finish: str = "nonfoil",
    ) -> ScanRecord:
        with self._lock:
            with self._conn:
                row = self._conn.execute(
                    "SELECT * FROM review_queue WHERE id = ? AND status = 'pending'",
                    (review_id,),
                ).fetchone()
                if not row:
                    raise KeyError(f"Pending review item {review_id} not found")
                upd = self._conn.execute(
                    "UPDATE review_queue SET status = 'resolved' WHERE id = ? AND status = 'pending'",
                    (review_id,),
                )
                if upd.rowcount != 1:
                    raise KeyError(f"Pending review item {review_id} already resolved or discarded")
                scan = ScanRecord(
                    session_id=row["session_id"],
                    game_id=chosen.game_id,
                    printing_id=chosen.printing_id,
                    name=chosen.name,
                    set_code=chosen.set_code,
                    set_name=chosen.set_name,
                    collector_number=chosen.collector_number,
                    finish=finish,
                    quantity=1,
                    confidence=1.0,
                    price_usd=chosen.price_usd,
                    image_path=row["image_path"],
                )
                cur = self._conn.execute(
                    """
                    INSERT INTO scanned_cards (
                        session_id, game_id, printing_id, name, set_code, set_name,
                        collector_number, finish, quantity, confidence, price_usd, image_path, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        scan.session_id,
                        scan.game_id,
                        scan.printing_id,
                        scan.name,
                        scan.set_code,
                        scan.set_name,
                        scan.collector_number,
                        scan.finish,
                        scan.quantity,
                        scan.confidence,
                        scan.price_usd,
                        scan.image_path,
                        scan.created_at,
                    ),
                )
                return scan.model_copy(update={"id": cur.lastrowid})

    def discard_review_item(self, review_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE review_queue SET status = 'discarded' WHERE id = ? AND status = 'pending'",
                (review_id,),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def collection_summary(self, session_id: int | None = None) -> dict:
        with self._lock:
            if session_id is not None:
                row = self._conn.execute(
                    """
                    SELECT
                        COALESCE(SUM(quantity), 0) AS total_cards,
                        COUNT(*) AS unique_entries,
                        COALESCE(SUM(COALESCE(price_usd, 0.0) * quantity), 0.0) AS est_val
                    FROM scanned_cards WHERE session_id = ?
                    """,
                    (session_id,),
                ).fetchone()
            else:
                row = self._conn.execute(
                    """
                    SELECT
                        COALESCE(SUM(quantity), 0) AS total_cards,
                        COUNT(*) AS unique_entries,
                        COALESCE(SUM(COALESCE(price_usd, 0.0) * quantity), 0.0) AS est_val
                    FROM scanned_cards
                    """
                ).fetchone()
            pending = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM review_queue WHERE status = 'pending'"
            ).fetchone()["cnt"]
            return {
                "total_cards": int(row["total_cards"]),
                "unique_entries": int(row["unique_entries"]),
                "estimated_value_usd": round(float(row["est_val"]), 2),
                "pending_review": int(pending),
            }

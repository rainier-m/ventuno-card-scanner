from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path

from card_scanner.models import (
    BinderItemRecord,
    BinderKind,
    BinderRecord,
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

                CREATE TABLE IF NOT EXISTS binders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL DEFAULT 'binder',
                    game_id TEXT NOT NULL DEFAULT 'all',
                    description TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS binder_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    binder_id INTEGER NOT NULL,
                    game_id TEXT NOT NULL,
                    printing_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    set_code TEXT NOT NULL DEFAULT '',
                    set_name TEXT NOT NULL DEFAULT '',
                    collector_number TEXT NOT NULL DEFAULT '',
                    finish TEXT NOT NULL DEFAULT 'nonfoil',
                    quantity INTEGER NOT NULL DEFAULT 1,
                    price_usd REAL,
                    image_path TEXT,
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(binder_id, game_id, printing_id, finish),
                    FOREIGN KEY(binder_id) REFERENCES binders(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_binder_items_binder ON binder_items(binder_id);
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

    def delete_scans_bulk(self, scan_ids: list[int]) -> int:
        clean_ids = [int(i) for i in scan_ids]
        if not clean_ids:
            return 0
        placeholders = ",".join("?" for _ in clean_ids)
        with self._lock:
            cur = self._conn.execute(
                f"DELETE FROM scanned_cards WHERE id IN ({placeholders})",
                clean_ids,
            )
            self._conn.commit()
            return int(cur.rowcount)

    def deduplicate_scans(self, session_id: int | None = None) -> int:
        """Keep only the newest scan row per (session_id, game_id, printing_id, finish)."""
        with self._lock:
            if session_id is not None:
                cur = self._conn.execute(
                    """
                    DELETE FROM scanned_cards
                    WHERE session_id = ?
                      AND id NOT IN (
                          SELECT MAX(id) FROM scanned_cards
                          WHERE session_id = ?
                          GROUP BY session_id, game_id, printing_id, finish
                      )
                    """,
                    (session_id, session_id),
                )
            else:
                cur = self._conn.execute(
                    """
                    DELETE FROM scanned_cards
                    WHERE id NOT IN (
                        SELECT MAX(id) FROM scanned_cards
                        GROUP BY session_id, game_id, printing_id, finish
                    )
                    """
                )
            self._conn.commit()
            return int(cur.rowcount)

    def clear_scans(
        self,
        session_id: int | None = None,
        game_id: str | None = None,
        before_iso: str | None = None,
    ) -> int:
        clauses = ["1=1"]
        params: list = []
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if game_id:
            clauses.append("game_id = ?")
            params.append(game_id)
        if before_iso:
            clauses.append("created_at < ?")
            params.append(before_iso)
        with self._lock:
            cur = self._conn.execute(
                f"DELETE FROM scanned_cards WHERE {' AND '.join(clauses)}",
                params,
            )
            self._conn.commit()
            return int(cur.rowcount)

    def reassign_scan(
        self,
        scan_id: int,
        chosen: CardRecord,
        finish: str | None = None,
        quantity: int | None = None,
    ) -> ScanRecord | None:
        """Replace a mistaken scan's matched card in place, preserving its scan crop and session."""
        with self._lock:
            with self._conn:
                row = self._conn.execute(
                    "SELECT * FROM scanned_cards WHERE id = ?", (scan_id,)
                ).fetchone()
                if not row:
                    return None
                new_finish = finish if finish is not None else row["finish"]
                new_qty = max(1, int(quantity)) if quantity is not None else int(row["quantity"])
                self._conn.execute(
                    """
                    UPDATE scanned_cards
                    SET game_id = ?, printing_id = ?, name = ?, set_code = ?, set_name = ?,
                        collector_number = ?, finish = ?, quantity = ?, confidence = 1.0, price_usd = ?
                    WHERE id = ?
                    """,
                    (
                        chosen.game_id,
                        chosen.printing_id,
                        chosen.name,
                        chosen.set_code,
                        chosen.set_name,
                        chosen.collector_number,
                        new_finish,
                        new_qty,
                        chosen.price_usd,
                        scan_id,
                    ),
                )
                updated = self._conn.execute(
                    "SELECT * FROM scanned_cards WHERE id = ?", (scan_id,)
                ).fetchone()
                return self._row_to_scan(updated)

    def reopen_scan_to_review(
        self,
        scan_id: int,
        reason: str = "manual_reopen",
    ) -> ReviewItem | None:
        """Undo a confirmed scan back into the pending Review Queue while keeping its scan crop."""
        now = utc_now_iso()
        with self._lock:
            with self._conn:
                row = self._conn.execute(
                    "SELECT * FROM scanned_cards WHERE id = ?", (scan_id,)
                ).fetchone()
                if not row:
                    return None
                note = f"Reopened from: {row['name']} ({row['set_code'].upper()} #{row['collector_number']})"
                cur = self._conn.execute(
                    """
                    INSERT INTO review_queue (
                        session_id, game_id, reason, raw_ocr_text, confidence,
                        image_path, candidates_json, status, stack_index, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, '[]', 'pending', NULL, ?)
                    """,
                    (
                        row["session_id"],
                        row["game_id"],
                        reason,
                        note,
                        row["confidence"],
                        row["image_path"],
                        now,
                    ),
                )
                self._conn.execute("DELETE FROM scanned_cards WHERE id = ?", (scan_id,))
                rev_row = self._conn.execute(
                    "SELECT * FROM review_queue WHERE id = ?", (cur.lastrowid,)
                ).fetchone()
                return self._row_to_review(rev_row)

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
                "SELECT * FROM review_queue WHERE status = ? ORDER BY id DESC",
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

    # --- Binders / Collections ---

    @staticmethod
    def _row_to_binder(r: sqlite3.Row) -> BinderRecord:
        return BinderRecord(
            id=r["id"],
            name=r["name"],
            kind=r["kind"],
            game_id=r["game_id"],
            description=r["description"],
            total_cards=int(r["total_cards"]),
            unique_cards=int(r["unique_cards"]),
            estimated_value_usd=round(float(r["est_val"]), 2),
            created_at=r["created_at"],
        )

    @staticmethod
    def _row_to_binder_item(r: sqlite3.Row) -> BinderItemRecord:
        return BinderItemRecord(
            id=r["id"],
            binder_id=r["binder_id"],
            game_id=r["game_id"],
            printing_id=r["printing_id"],
            name=r["name"],
            set_code=r["set_code"],
            set_name=r["set_name"],
            collector_number=r["collector_number"],
            finish=r["finish"],
            quantity=r["quantity"],
            price_usd=r["price_usd"],
            image_path=r["image_path"],
            notes=r["notes"],
            created_at=r["created_at"],
            updated_at=r["updated_at"],
        )

    def create_binder(
        self,
        name: str,
        kind: BinderKind = "binder",
        game_id: str = "all",
        description: str = "",
    ) -> BinderRecord:
        now = utc_now_iso()
        clean_name = name.strip() or "Main Binder"
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO binders (name, kind, game_id, description, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (clean_name, kind, game_id, description.strip(), now),
            )
            self._conn.commit()
            return BinderRecord(
                id=cur.lastrowid,
                name=clean_name,
                kind=kind,
                game_id=game_id,
                description=description.strip(),
                created_at=now,
            )

    def list_binders(self) -> list[BinderRecord]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    b.*,
                    COALESCE(SUM(bi.quantity), 0) AS total_cards,
                    COUNT(bi.id) AS unique_cards,
                    COALESCE(SUM(COALESCE(bi.price_usd, 0.0) * bi.quantity), 0.0) AS est_val
                FROM binders b
                LEFT JOIN binder_items bi ON bi.binder_id = b.id
                GROUP BY b.id
                ORDER BY b.id ASC
                """
            ).fetchall()
            return [self._row_to_binder(r) for r in rows]

    def get_binder(self, binder_id: int) -> BinderRecord | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT
                    b.*,
                    COALESCE(SUM(bi.quantity), 0) AS total_cards,
                    COUNT(bi.id) AS unique_cards,
                    COALESCE(SUM(COALESCE(bi.price_usd, 0.0) * bi.quantity), 0.0) AS est_val
                FROM binders b
                LEFT JOIN binder_items bi ON bi.binder_id = b.id
                WHERE b.id = ?
                GROUP BY b.id
                """,
                (binder_id,),
            ).fetchone()
            return self._row_to_binder(row) if row else None

    def get_or_create_default_binder(self) -> BinderRecord:
        binders = self.list_binders()
        if binders:
            return binders[0]
        return self.create_binder("Main Binder", kind="binder", game_id="all")

    def delete_binder(self, binder_id: int) -> bool:
        with self._lock:
            with self._conn:
                self._conn.execute("DELETE FROM binder_items WHERE binder_id = ?", (binder_id,))
                cur = self._conn.execute("DELETE FROM binders WHERE id = ?", (binder_id,))
                return cur.rowcount > 0

    def update_binder(
        self,
        binder_id: int,
        name: str | None = None,
        kind: BinderKind | None = None,
        game_id: str | None = None,
        description: str | None = None,
    ) -> BinderRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM binders WHERE id = ?", (binder_id,)).fetchone()
            if not row:
                return None
            new_name = (name.strip() or row["name"]) if name is not None else row["name"]
            new_kind = kind if kind is not None else row["kind"]
            new_game = game_id if game_id is not None else row["game_id"]
            new_desc = description.strip() if description is not None else row["description"]
            self._conn.execute(
                """
                UPDATE binders
                SET name = ?, kind = ?, game_id = ?, description = ?
                WHERE id = ?
                """,
                (new_name, new_kind, new_game, new_desc, binder_id),
            )
            self._conn.commit()
            return self.get_binder(binder_id)

    def get_binder_item(self, item_id: int) -> BinderItemRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM binder_items WHERE id = ?", (item_id,)
            ).fetchone()
            return self._row_to_binder_item(row) if row else None

    def move_binder_item(self, item_id: int, target_binder_id: int) -> BinderItemRecord | None:
        """Move a binder item into another binder, merging quantity if printing+finish already exists."""
        now = utc_now_iso()
        with self._lock:
            with self._conn:
                row = self._conn.execute(
                    "SELECT * FROM binder_items WHERE id = ?", (item_id,)
                ).fetchone()
                if not row:
                    return None
                if not self._conn.execute(
                    "SELECT 1 FROM binders WHERE id = ?", (target_binder_id,)
                ).fetchone():
                    raise KeyError(f"Target binder {target_binder_id} not found")
                if int(row["binder_id"]) == int(target_binder_id):
                    return self._row_to_binder_item(row)

                existing = self._conn.execute(
                    """
                    SELECT * FROM binder_items
                    WHERE binder_id = ? AND game_id = ? AND printing_id = ? AND finish = ?
                    """,
                    (target_binder_id, row["game_id"], row["printing_id"], row["finish"]),
                ).fetchone()
                if existing:
                    self._conn.execute(
                        """
                        UPDATE binder_items
                        SET quantity = quantity + ?,
                            image_path = COALESCE(?, image_path),
                            notes = CASE WHEN ? != '' THEN ? ELSE notes END,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            int(row["quantity"]),
                            row["image_path"],
                            row["notes"],
                            row["notes"],
                            now,
                            existing["id"],
                        ),
                    )
                    self._conn.execute("DELETE FROM binder_items WHERE id = ?", (item_id,))
                    merged = self._conn.execute(
                        "SELECT * FROM binder_items WHERE id = ?", (existing["id"],)
                    ).fetchone()
                    return self._row_to_binder_item(merged)

                self._conn.execute(
                    "UPDATE binder_items SET binder_id = ?, updated_at = ? WHERE id = ?",
                    (target_binder_id, now, item_id),
                )
                moved = self._conn.execute(
                    "SELECT * FROM binder_items WHERE id = ?", (item_id,)
                ).fetchone()
                return self._row_to_binder_item(moved)

    def add_card_to_binder(
        self,
        binder_id: int,
        card: CardRecord,
        quantity: int = 1,
        finish: str = "nonfoil",
        image_path: str | None = None,
        notes: str = "",
    ) -> BinderItemRecord:
        pseudo_scan = ScanRecord(
            session_id=0,
            game_id=card.game_id,
            printing_id=card.printing_id,
            name=card.name,
            set_code=card.set_code,
            set_name=card.set_name,
            collector_number=card.collector_number,
            finish=finish,
            quantity=quantity,
            confidence=1.0,
            price_usd=card.price_usd,
            image_path=image_path,
        )
        return self.add_scan_to_binder(
            binder_id, pseudo_scan, quantity=quantity, finish=finish, notes=notes
        )

    def add_scan_to_binder(
        self,
        binder_id: int,
        scan: ScanRecord,
        quantity: int = 1,
        finish: str | None = None,
        notes: str = "",
    ) -> BinderItemRecord:
        qty = max(1, int(quantity))
        use_finish = finish if finish is not None else scan.finish
        now = utc_now_iso()
        with self._lock:
            if not self._conn.execute("SELECT 1 FROM binders WHERE id = ?", (binder_id,)).fetchone():
                raise KeyError(f"Binder {binder_id} not found")
            self._conn.execute(
                """
                INSERT INTO binder_items (
                    binder_id, game_id, printing_id, name, set_code, set_name,
                    collector_number, finish, quantity, price_usd, image_path, notes,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(binder_id, game_id, printing_id, finish) DO UPDATE SET
                    quantity = binder_items.quantity + excluded.quantity,
                    price_usd = COALESCE(excluded.price_usd, binder_items.price_usd),
                    image_path = COALESCE(excluded.image_path, binder_items.image_path),
                    notes = CASE WHEN excluded.notes != '' THEN excluded.notes ELSE binder_items.notes END,
                    updated_at = excluded.updated_at
                """,
                (
                    binder_id,
                    scan.game_id,
                    scan.printing_id,
                    scan.name,
                    scan.set_code,
                    scan.set_name,
                    scan.collector_number,
                    use_finish,
                    qty,
                    scan.price_usd,
                    scan.image_path,
                    notes.strip(),
                    now,
                    now,
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                """
                SELECT * FROM binder_items
                WHERE binder_id = ? AND game_id = ? AND printing_id = ? AND finish = ?
                """,
                (binder_id, scan.game_id, scan.printing_id, use_finish),
            ).fetchone()
            return self._row_to_binder_item(row)

    def list_binder_items(
        self,
        binder_id: int,
        game_id: str | None = None,
        search: str | None = None,
        limit: int = 1000,
    ) -> list[BinderItemRecord]:
        clauses = ["binder_id = ?"]
        params: list = [binder_id]
        if game_id:
            clauses.append("game_id = ?")
            params.append(game_id)
        if search and search.strip():
            like = f"%{search.strip().lower()}%"
            clauses.append(
                "(LOWER(name) LIKE ? OR LOWER(set_code) LIKE ? OR LOWER(collector_number) LIKE ? OR LOWER(notes) LIKE ?)"
            )
            params.extend([like, like, like, like])
        params.append(limit)
        sql = f"SELECT * FROM binder_items WHERE {' AND '.join(clauses)} ORDER BY updated_at DESC, id DESC LIMIT ?"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [self._row_to_binder_item(r) for r in rows]

    def update_binder_item(
        self,
        item_id: int,
        quantity: int | None = None,
        finish: str | None = None,
        notes: str | None = None,
    ) -> BinderItemRecord | None:
        now = utc_now_iso()
        with self._lock:
            with self._conn:
                row = self._conn.execute(
                    "SELECT * FROM binder_items WHERE id = ?", (item_id,)
                ).fetchone()
                if not row:
                    return None
                new_qty = max(1, int(quantity)) if quantity is not None else int(row["quantity"])
                new_finish = finish if finish is not None else row["finish"]
                new_notes = notes.strip() if notes is not None else row["notes"]

                if new_finish != row["finish"]:
                    # If target finish already exists in same binder, merge quantities cleanly
                    existing = self._conn.execute(
                        """
                        SELECT * FROM binder_items
                        WHERE binder_id = ? AND game_id = ? AND printing_id = ? AND finish = ? AND id != ?
                        """,
                        (row["binder_id"], row["game_id"], row["printing_id"], new_finish, item_id),
                    ).fetchone()
                    if existing:
                        self._conn.execute(
                            """
                            UPDATE binder_items
                            SET quantity = quantity + ?, notes = CASE WHEN ? != '' THEN ? ELSE notes END, updated_at = ?
                            WHERE id = ?
                            """,
                            (new_qty, new_notes, new_notes, now, existing["id"]),
                        )
                        self._conn.execute("DELETE FROM binder_items WHERE id = ?", (item_id,))
                        merged = self._conn.execute(
                            "SELECT * FROM binder_items WHERE id = ?", (existing["id"],)
                        ).fetchone()
                        return self._row_to_binder_item(merged)

                self._conn.execute(
                    "UPDATE binder_items SET quantity = ?, finish = ?, notes = ?, updated_at = ? WHERE id = ?",
                    (new_qty, new_finish, new_notes, now, item_id),
                )
                updated = self._conn.execute(
                    "SELECT * FROM binder_items WHERE id = ?", (item_id,)
                ).fetchone()
                return self._row_to_binder_item(updated)

    def remove_binder_item(self, item_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM binder_items WHERE id = ?", (item_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def binder_items_as_scans(self, binder_id: int) -> list[ScanRecord]:
        items = self.list_binder_items(binder_id, limit=10000)
        return [
            ScanRecord(
                id=it.id,
                session_id=binder_id,
                game_id=it.game_id,
                printing_id=it.printing_id,
                name=it.name,
                set_code=it.set_code,
                set_name=it.set_name,
                collector_number=it.collector_number,
                finish=it.finish,
                quantity=it.quantity,
                confidence=1.0,
                price_usd=it.price_usd,
                image_path=it.image_path,
                created_at=it.created_at,
            )
            for it in items
        ]

    def total_binder_cards(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(quantity), 0) AS total_cards FROM binder_items"
            ).fetchone()
            return int(row["total_cards"])

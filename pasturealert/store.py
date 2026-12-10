"""SQLite cache: every fetch is stored with its time, so data is reused until it is stale."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS fetches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paddock_id TEXT NOT NULL,
    source TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    ok INTEGER NOT NULL,
    payload TEXT,
    error TEXT
);
CREATE INDEX IF NOT EXISTS ix_fetch ON fetches(paddock_id, source, fetched_at);
"""


class Store:
    def __init__(self, path: str | Path = "data/pasturealert.sqlite"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.executescript(SCHEMA)

    def save(self, paddock_id: str, source: str, payload: dict | None, error: str | None = None) -> None:
        self.db.execute(
            "INSERT INTO fetches(paddock_id, source, fetched_at, ok, payload, error) VALUES (?,?,?,?,?,?)",
            (
                paddock_id,
                source,
                dt.datetime.now(dt.timezone.utc).isoformat(),
                int(error is None),
                json.dumps(payload) if payload is not None else None,
                error,
            ),
        )
        self.db.commit()

    def latest(self, paddock_id: str, source: str) -> tuple[dict | None, dt.datetime | None]:
        row = self.db.execute(
            "SELECT payload, fetched_at FROM fetches WHERE paddock_id=? AND source=? AND ok=1 "
            "ORDER BY fetched_at DESC LIMIT 1",
            (paddock_id, source),
        ).fetchone()
        if not row:
            return None, None
        return json.loads(row[0]), dt.datetime.fromisoformat(row[1])

    def history(self, paddock_id: str, source: str, limit: int = 20) -> list[dict]:
        rows = self.db.execute(
            "SELECT fetched_at, ok, error FROM fetches WHERE paddock_id=? AND source=? "
            "ORDER BY fetched_at DESC LIMIT ?",
            (paddock_id, source, limit),
        ).fetchall()
        return [{"fetched_at": r[0], "ok": bool(r[1]), "error": r[2]} for r in rows]

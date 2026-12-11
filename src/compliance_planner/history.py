"""Saved answers for the web UI: one SQLite file, one row per scenario the user ran.

`POST /v1/plan` never writes here, so eval and load runs leave no trace; the UI saves explicitly.
A connection is opened per call: the calls are few and tiny, and it keeps the store thread-safe.
"""

from contextlib import closing
import datetime as dt
import pathlib
import sqlite3
import uuid

from compliance_planner.schemas import HistoryEntry, HistoryItem, PlanResponse

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id         TEXT PRIMARY KEY,
    scenario   TEXT NOT NULL,
    response   TEXT NOT NULL,
    cached     INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS runs_created_at ON runs (created_at DESC);
"""


class HistoryStore:
    def __init__(self, path: pathlib.Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=10)

    def add(self, scenario: str, response: PlanResponse, cached: bool = False) -> HistoryItem:
        item = HistoryItem(
            id=uuid.uuid4().hex,
            scenario=scenario,
            created_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        )
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT INTO runs (id, scenario, response, cached, created_at) VALUES (?, ?, ?, ?, ?)",
                (item.id, scenario, response.model_dump_json(), int(cached), item.created_at),
            )
        return item

    def list(self, limit: int = 200) -> list[HistoryItem]:
        with closing(self._connect()) as db:
            rows = db.execute(
                "SELECT id, scenario, created_at FROM runs ORDER BY created_at DESC, rowid DESC LIMIT ?", (limit,)
            ).fetchall()
        return [HistoryItem(id=r[0], scenario=r[1], created_at=r[2]) for r in rows]

    def get(self, run_id: str) -> HistoryEntry | None:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT id, scenario, created_at, response, cached FROM runs WHERE id = ?", (run_id,)
            ).fetchone()
        if row is None:
            return None
        return HistoryEntry(
            id=row[0],
            scenario=row[1],
            created_at=row[2],
            response=PlanResponse.model_validate_json(row[3]),
            cached=bool(row[4]),
        )

    def delete(self, run_id: str) -> bool:
        with closing(self._connect()) as db, db:
            return db.execute("DELETE FROM runs WHERE id = ?", (run_id,)).rowcount > 0

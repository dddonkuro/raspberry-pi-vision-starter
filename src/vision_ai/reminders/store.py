"""SQLite-backed reminder persistence (REM-005, DATA-002/003).

Mirrors ``event_store.py``/``security/audit.py``'s existing idiom
deliberately: stdlib ``sqlite3``, per-thread connections via
``threading.local()``, WAL mode, idempotent ``CREATE TABLE IF NOT EXISTS``
(see PROPOSED_ARCHITECTURE.md for why this codebase doesn't use a
migrations framework). IDs are ``uuid4`` strings rather than ULIDs (TDD
Listing 5 suggests ULID) -- stable and unique either way (DATA-003); adding
a ULID dependency for this alone isn't justified by CA-005 given the
codebase already uses uuid4 for ``tool_audit.correlation_id``.
"""
from __future__ import annotations

import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS reminder (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    due_ts TEXT NOT NULL,
    state TEXT NOT NULL,
    created_ts TEXT NOT NULL,
    fired_ts TEXT
);
CREATE INDEX IF NOT EXISTS idx_reminder_state_due ON reminder(state, due_ts);
"""

PENDING = "pending"
FIRED = "fired"
CANCELLED = "cancelled"


@dataclass(frozen=True)
class Reminder:
    id: str
    title: str
    due_ts: str  # ISO-8601 with UTC offset (DATA-005)
    state: str  # pending | fired | cancelled
    created_ts: str
    fired_ts: str | None


def _row_to_reminder(row: sqlite3.Row) -> Reminder:
    return Reminder(
        id=row["id"],
        title=row["title"],
        due_ts=row["due_ts"],
        state=row["state"],
        created_ts=row["created_ts"],
        fired_ts=row["fired_ts"],
    )


class ReminderStore:
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db_path = self.directory / "reminders.db"
        self._local = threading.local()
        self._init_schema()

    def _connection(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(str(self.db_path), timeout=30)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
        return conn

    def _init_schema(self) -> None:
        conn = self._connection()
        conn.executescript(_SCHEMA)
        conn.commit()

    def create(self, *, title: str, due_ts: str) -> Reminder:
        reminder_id = str(uuid.uuid4())
        created_ts = datetime.now(timezone.utc).isoformat()
        conn = self._connection()
        conn.execute(
            "INSERT INTO reminder (id, title, due_ts, state, created_ts, fired_ts) "
            "VALUES (?, ?, ?, ?, ?, NULL)",
            (reminder_id, title, due_ts, PENDING, created_ts),
        )
        conn.commit()
        return Reminder(
            id=reminder_id, title=title, due_ts=due_ts,
            state=PENDING, created_ts=created_ts, fired_ts=None,
        )

    def get(self, reminder_id: str) -> Reminder | None:
        conn = self._connection()
        row = conn.execute("SELECT * FROM reminder WHERE id = ?", (reminder_id,)).fetchone()
        return _row_to_reminder(row) if row else None

    def list_pending(self) -> list[Reminder]:
        conn = self._connection()
        rows = conn.execute(
            "SELECT * FROM reminder WHERE state = ? ORDER BY due_ts ASC", (PENDING,)
        ).fetchall()
        return [_row_to_reminder(row) for row in rows]

    def update(
        self, reminder_id: str, *, title: str | None = None, due_ts: str | None = None
    ) -> Reminder | None:
        current = self.get(reminder_id)
        if current is None or current.state != PENDING:
            return None
        new_title = title if title is not None else current.title
        new_due_ts = due_ts if due_ts is not None else current.due_ts
        conn = self._connection()
        conn.execute(
            "UPDATE reminder SET title = ?, due_ts = ? WHERE id = ? AND state = ?",
            (new_title, new_due_ts, reminder_id, PENDING),
        )
        conn.commit()
        return self.get(reminder_id)

    def cancel(self, reminder_id: str) -> Reminder | None:
        conn = self._connection()
        cursor = conn.execute(
            "UPDATE reminder SET state = ? WHERE id = ? AND state = ?",
            (CANCELLED, reminder_id, PENDING),
        )
        conn.commit()
        if cursor.rowcount == 0:
            return None
        return self.get(reminder_id)

    def mark_fired(self, reminder_id: str) -> Reminder | None:
        """Atomic ``pending`` -> ``fired`` transition. Returns ``None`` if
        the reminder wasn't pending (already fired/cancelled/missing), so a
        job invoked twice for the same id can't fire twice (REM-005).
        """
        fired_ts = datetime.now(timezone.utc).isoformat()
        conn = self._connection()
        cursor = conn.execute(
            "UPDATE reminder SET state = ?, fired_ts = ? WHERE id = ? AND state = ?",
            (FIRED, fired_ts, reminder_id, PENDING),
        )
        conn.commit()
        if cursor.rowcount == 0:
            return None
        return self.get(reminder_id)

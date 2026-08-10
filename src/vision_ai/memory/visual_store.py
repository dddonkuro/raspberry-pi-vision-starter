"""Visual observation persistence (MEM-004), TDD Listing 5's
``visual_observation`` table. Mirrors ``ambient/store.py``'s SQLite idiom
(own file, ``threading.local()`` per-thread connections, WAL,
``CREATE TABLE IF NOT EXISTS`` -- no migrations framework) rather than
introducing a second persistence pattern into the codebase.

**Deliberate deviation from TDD Listing 5**: the schema there declares
``event_id TEXT REFERENCES ambient_event(id) ON DELETE CASCADE`` -- a real
SQL foreign key. SQLite only enforces (and cascades) a foreign key within
the *same database file*, and every other domain in this codebase already
gets its own SQLite file (``ambient_events.db``, ``reminders.db``,
``confirmations.db``, ...) rather than a shared one -- see
``ambient/store.py``'s own docstring for why ambient events already live
separately from ``event_store.py``'s table. Forcing visual_observation
into ambient_event's file just to get a real FK would break that
established one-file-per-domain convention for one table. Instead
``event_id`` is stored as a plain logical reference (no FK, no cascade) --
the same non-enforced-cross-store-reference pattern ``tool_audit
.correlation_id`` already uses against ``pending_action.id``. A visual
observation outliving its ambient event (if the event were ever pruned
first) is harmless: it's still a valid, independently-queryable memory of
what was seen, and in practice ambient_event's own retention window is
longer than visual memory's default (90 days vs. 30, MEM-007), so this
never actually happens with default settings.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .models import VisualObservation

LOGGER = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS visual_observation (
    id TEXT PRIMARY KEY,
    event_id TEXT,
    track_id INTEGER,
    camera TEXT,
    zone TEXT,
    object_class TEXT,
    attributes_json TEXT,
    caption TEXT,
    first_ts TEXT NOT NULL,
    last_ts TEXT NOT NULL,
    thumb_path TEXT
);
CREATE INDEX IF NOT EXISTS ix_vis_track ON visual_observation(track_id, first_ts DESC);
CREATE INDEX IF NOT EXISTS ix_vis_query ON visual_observation(zone, object_class, first_ts DESC);
"""


def _row_to_observation(row: sqlite3.Row) -> VisualObservation:
    return VisualObservation(
        id=row["id"],
        event_id=row["event_id"],
        track_id=row["track_id"],
        camera=row["camera"],
        zone=row["zone"],
        object_class=row["object_class"],
        attributes=json.loads(row["attributes_json"]) if row["attributes_json"] else {},
        caption=row["caption"] or "",
        first_ts=row["first_ts"],
        last_ts=row["last_ts"],
        thumb_path=row["thumb_path"],
    )


class VisualObservationStore:
    def __init__(self, directory: str | Path, retention_days: int = 30) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db_path = self.directory / "visual_memory.db"
        self.retention_days = retention_days
        self._local = threading.local()
        self._write_count = 0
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

    def record(self, observation: VisualObservation) -> VisualObservation:
        conn = self._connection()
        conn.execute(
            "INSERT INTO visual_observation "
            "(id, event_id, track_id, camera, zone, object_class, attributes_json, "
            "caption, first_ts, last_ts, thumb_path) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                observation.id, observation.event_id, observation.track_id, observation.camera,
                observation.zone, observation.object_class, json.dumps(observation.attributes),
                observation.caption, observation.first_ts.isoformat(), observation.last_ts.isoformat(),
                observation.thumb_path,
            ),
        )
        conn.commit()

        self._write_count += 1
        if self._write_count % 200 == 0:
            self._prune(conn)

        return observation

    def _prune(self, conn: sqlite3.Connection) -> None:
        if self.retention_days <= 0:
            return
        cutoff = (datetime.now(timezone.utc) - timedelta(days=self.retention_days)).isoformat()
        try:
            cursor = conn.execute("DELETE FROM visual_observation WHERE first_ts < ?", (cutoff,))
            conn.commit()
            if cursor.rowcount:
                LOGGER.info(
                    "Pruned %d visual observation(s) older than %d days.",
                    cursor.rowcount, self.retention_days,
                )
        except Exception as exc:
            LOGGER.warning("Visual observation pruning failed: %s", exc)

    def search(
        self,
        *,
        zone: str | None = None,
        object_class: str | None = None,
        after: str | None = None,
        before: str | None = None,
        text: str | None = None,
        limit: int = 20,
    ) -> list[VisualObservation]:
        """Structured, deterministic query (MEM-005) over stored
        observations -- every field an exact match except ``text``, which
        is a best-effort ``LIKE`` prefilter against ``caption`` (the
        "descriptive/fuzzy" query shape TDD §10's retrieval router routes
        to vector ranking when MEM-006 is enabled; see retrieval.py).
        """
        conn = self._connection()
        clauses: list[str] = []
        params: list[object] = []
        if zone is not None:
            clauses.append("zone = ?")
            params.append(zone)
        if object_class is not None:
            clauses.append("object_class = ?")
            params.append(object_class)
        if after is not None:
            clauses.append("first_ts >= ?")
            params.append(after)
        if before is not None:
            clauses.append("first_ts <= ?")
            params.append(before)
        if text is not None:
            clauses.append("caption LIKE ?")
            params.append(f"%{text}%")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        rows = conn.execute(
            f"SELECT * FROM visual_observation {where} ORDER BY first_ts DESC LIMIT ?", params
        ).fetchall()
        return [_row_to_observation(row) for row in rows]

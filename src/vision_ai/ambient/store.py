"""Ambient event persistence (DATA-002), matching TDD Listing 5's
``ambient_event`` schema. Mirrors the rest of this codebase's SQLite idiom
(see ``security/audit.py``'s docstring) rather than introducing a
migrations framework.

This is a **different** table from ``event_store.py``'s ``events`` table --
that one is the child-safety-monitoring domain's risk-assessment log
(pre-existing, untouched by this refactor); this one is the general
ambient-event stream any future consumer (proactive notifications, Phase 7
visual memory, Phase 8 automations) subscribes to. Keeping them separate
preserves ``event_store.py``'s existing responsibility boundary (ARCH-003),
the same reasoning already applied to ``tool_audit``/``reminders`` living
in their own tables.

``record()`` is also where the 120s coalescing suppression rule (TDD §8:
"identical (type, zone, entity_class) within 120s collapses into one
event, recorded with occurrence_count instead of a second row") lives --
not in ``EventProcessor``, which only decides *that* a semantic transition
happened, not whether it's still "the same" occurrence as a recent one.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
from datetime import timedelta
from pathlib import Path

from .models import AmbientEvent

LOGGER = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS ambient_event (
    id TEXT PRIMARY KEY,
    event_type TEXT NOT NULL,
    ts TEXT NOT NULL,
    source TEXT NOT NULL,
    zone TEXT,
    entities_json TEXT,
    attributes_json TEXT,
    confidence REAL,
    occurrence_count INTEGER DEFAULT 1,
    dedup_key TEXT
);
CREATE INDEX IF NOT EXISTS ix_event_query ON ambient_event(event_type, zone, ts DESC);
CREATE INDEX IF NOT EXISTS ix_event_dedup ON ambient_event(dedup_key, ts DESC);
"""


def _dedup_key(event: AmbientEvent) -> str:
    primary_class = event.entities[0].get("class_name", "") if event.entities else ""
    return f"{event.event_type}:{event.zone or ''}:{primary_class}"


def _row_to_event(row: sqlite3.Row) -> AmbientEvent:
    return AmbientEvent(
        id=row["id"],
        event_type=row["event_type"],
        timestamp=row["ts"],
        source=row["source"],
        zone=row["zone"],
        entities=json.loads(row["entities_json"]) if row["entities_json"] else [],
        attributes=json.loads(row["attributes_json"]) if row["attributes_json"] else {},
        confidence=row["confidence"],
        occurrence_count=row["occurrence_count"],
    )


class AmbientEventStore:
    def __init__(self, directory: str | Path, retention_days: int = 90) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db_path = self.directory / "ambient_events.db"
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

    def record(self, event: AmbientEvent, *, suppress_window_s: float) -> tuple[AmbientEvent, bool]:
        """Persist *event*. Returns ``(stored_event, is_new)`` -- *is_new*
        is False when this coalesced into an existing row (occurrence_count
        incremented) rather than creating one, which callers (the event
        bus publish step) use to decide whether this is actually a fresh
        occurrence worth telling subscribers about.
        """
        dedup_key = _dedup_key(event)
        conn = self._connection()
        cutoff = (event.timestamp - timedelta(seconds=suppress_window_s)).isoformat()
        row = conn.execute(
            "SELECT id, occurrence_count FROM ambient_event "
            "WHERE dedup_key = ? AND ts >= ? ORDER BY ts DESC LIMIT 1",
            (dedup_key, cutoff),
        ).fetchone()

        if row is not None:
            new_count = row["occurrence_count"] + 1
            conn.execute(
                "UPDATE ambient_event SET occurrence_count = ?, ts = ? WHERE id = ?",
                (new_count, event.timestamp.isoformat(), row["id"]),
            )
            conn.commit()
            return event.model_copy(update={"id": row["id"], "occurrence_count": new_count}), False

        conn.execute(
            "INSERT INTO ambient_event "
            "(id, event_type, ts, source, zone, entities_json, attributes_json, "
            "confidence, occurrence_count, dedup_key) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                event.id, event.event_type, event.timestamp.isoformat(), event.source, event.zone,
                json.dumps(event.entities), json.dumps(event.attributes), event.confidence,
                1, dedup_key,
            ),
        )
        conn.commit()

        self._write_count += 1
        if self._write_count % 200 == 0:
            self._prune(conn)

        return event, True

    def _prune(self, conn: sqlite3.Connection) -> None:
        if self.retention_days <= 0:
            return
        from datetime import datetime, timezone

        cutoff = (datetime.now(timezone.utc) - timedelta(days=self.retention_days)).isoformat()
        try:
            cursor = conn.execute("DELETE FROM ambient_event WHERE ts < ?", (cutoff,))
            conn.commit()
            if cursor.rowcount:
                LOGGER.info("Pruned %d ambient events older than %d days.", cursor.rowcount, self.retention_days)
        except Exception as exc:
            LOGGER.warning("Ambient event pruning failed: %s", exc)

    def query_recent(
        self, *, limit: int = 100, event_type: str | None = None, zone: str | None = None
    ) -> list[AmbientEvent]:
        conn = self._connection()
        clauses = []
        params: list[object] = []
        if event_type is not None:
            clauses.append("event_type = ?")
            params.append(event_type)
        if zone is not None:
            clauses.append("zone = ?")
            params.append(zone)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        rows = conn.execute(
            f"SELECT * FROM ambient_event {where} ORDER BY ts DESC LIMIT ?", params
        ).fetchall()
        return [_row_to_event(row) for row in rows]

"""SQLite-backed persistence for monitoring activity ("event") history.

Replaces the previous approach of appending every analysis result to a
plain daily ``YYYY-MM-DD.jsonl`` file. That worked, but had two problems on
a long-running, resource-constrained device like a Raspberry Pi:

1. No indexing — answering "summarize today's activity" required reading
   and JSON-parsing every single line of the day's file (often 1000+
   entries at a 2s analysis interval across a few cameras) on every query,
   then crudely downsampling with a fixed stride to fit a prompt budget.
2. No retention/rotation — the files (and separately, alert snapshot
   images) grow forever with no automatic cleanup, which will eventually
   fill the SD card on a device that's meant to run for months.

``EventStore`` keeps the same "log every analysis result" behavior and the
same on-disk directory (``event_log_directory``), but stores rows in a
``events.db`` SQLite database with indexes on timestamp/zone/risk_level, and
prunes rows older than ``retention_days`` automatically. Existing
``*.jsonl`` files found in the directory are imported once, the first time
the database is created, so history already collected isn't lost.

This intentionally does not introduce a separate MCP server process: the
app already talks to the OpenAI API directly (not through an MCP client),
so a full MCP round-trip would add a process/protocol dependency without a
matching benefit for a single-app use case. SQLite gives the same practical
win (fast, structured, bounded-size historical queries) with far less
moving parts. If you later want other MCP-capable tools/agents to query
this same history, point a generic SQLite MCP server at this ``events.db``
file directly — no changes needed here.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .guardian import BehaviorAssessment

LOGGER = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    camera_id TEXT NOT NULL,
    zone TEXT NOT NULL,
    risk_level TEXT,
    matched_topic_id TEXT,
    summary TEXT,
    observed_behavior TEXT,
    detections TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp);
CREATE INDEX IF NOT EXISTS idx_events_zone ON events(zone);
CREATE INDEX IF NOT EXISTS idx_events_risk_level ON events(risk_level);
"""


class EventStore:
    """Persists analysis results to a local SQLite database and answers
    bounded, indexed historical queries against them.
    """

    def __init__(self, directory: str, retention_days: int = 30) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db_path = self.directory / "events.db"
        self.retention_days = retention_days
        self._local = threading.local()
        self._write_count = 0

        self._init_schema()
        self._migrate_legacy_jsonl()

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

    def _migrate_legacy_jsonl(self) -> None:
        """One-time import of pre-existing ``*.jsonl`` daily logs into the
        new database, so history collected before this change isn't lost.
        Only runs while the ``events`` table is still empty, so it's a
        no-op (and cheap — a single COUNT query) on every later startup.
        """
        conn = self._connection()
        try:
            (count,) = conn.execute("SELECT COUNT(*) FROM events").fetchone()
            if count:
                return

            jsonl_files = sorted(self.directory.glob("*.jsonl"))
            if not jsonl_files:
                return

            imported = 0
            for path in jsonl_files:
                with path.open("r", encoding="utf-8") as file:
                    for line in file:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            entry = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        conn.execute(
                            "INSERT INTO events "
                            "(timestamp, camera_id, zone, risk_level, matched_topic_id, "
                            "summary, observed_behavior, detections) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (
                                entry.get("timestamp", ""),
                                entry.get("camera_id", ""),
                                entry.get("zone", ""),
                                entry.get("risk_level"),
                                entry.get("matched_topic_id"),
                                entry.get("summary", ""),
                                entry.get("observed_behavior", ""),
                                json.dumps(entry.get("detections", {})),
                            ),
                        )
                        imported += 1
            conn.commit()
            if imported:
                LOGGER.info(
                    "Imported %d legacy activity-log entries from %d .jsonl file(s) into %s",
                    imported,
                    len(jsonl_files),
                    self.db_path,
                )
        except Exception as exc:
            LOGGER.warning("Legacy .jsonl import failed (continuing without it): %s", exc)

    def log(
        self,
        *,
        camera_id: str,
        zone: str,
        assessment: "BehaviorAssessment",
        detection_counts: dict[str, int],
    ) -> None:
        try:
            conn = self._connection()
            conn.execute(
                "INSERT INTO events "
                "(timestamp, camera_id, zone, risk_level, matched_topic_id, "
                "summary, observed_behavior, detections) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    datetime.now(timezone.utc).isoformat(),
                    camera_id,
                    zone,
                    assessment.risk_level,
                    assessment.matched_topic_id,
                    assessment.summary,
                    assessment.observed_behavior,
                    json.dumps(detection_counts),
                ),
            )
            conn.commit()

            self._write_count += 1
            if self._write_count % 200 == 0:
                self._prune(conn)
        except Exception as exc:
            LOGGER.warning("Failed to write activity log entry: %s", exc)

    def _prune(self, conn: sqlite3.Connection) -> None:
        if self.retention_days <= 0:
            return
        cutoff = (
            datetime.now(timezone.utc) - timedelta(days=self.retention_days)
        ).isoformat()
        try:
            cursor = conn.execute("DELETE FROM events WHERE timestamp < ?", (cutoff,))
            conn.commit()
            if cursor.rowcount:
                LOGGER.info(
                    "Pruned %d activity-log entries older than %d days",
                    cursor.rowcount,
                    self.retention_days,
                )
        except Exception as exc:
            LOGGER.warning("Activity log pruning failed: %s", exc)

    def query_since(self, since: datetime, limit: int = 500) -> list[dict]:
        """Return up to *limit* most recent entries at or after *since*,
        oldest first (matching the previous JSONL read order), as plain
        dicts with the same keys the old JSONL entries had.
        """
        conn = self._connection()
        rows = conn.execute(
            "SELECT * FROM ("
            "  SELECT * FROM events WHERE timestamp >= ? ORDER BY timestamp DESC LIMIT ?"
            ") ORDER BY timestamp ASC",
            (since.isoformat(), limit),
        ).fetchall()

        entries = []
        for row in rows:
            entry = dict(row)
            try:
                entry["detections"] = json.loads(entry["detections"] or "{}")
            except json.JSONDecodeError:
                entry["detections"] = {}
            entries.append(entry)
        return entries

    def query_today(self, limit: int = 500) -> list[dict]:
        """Return today's (UTC) entries — the same scope the old
        per-day ``YYYY-MM-DD.jsonl`` file provided.
        """
        start_of_day = datetime.now(timezone.utc).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        return self.query_since(start_of_day, limit=limit)

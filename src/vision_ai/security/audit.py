"""Append-only tool-call audit trail (SEC-008, DATA-002).

Mirrors ``event_store.py``'s existing SQLite idiom deliberately (stdlib
``sqlite3``, per-thread connections via ``threading.local()``, WAL mode,
idempotent ``CREATE TABLE IF NOT EXISTS``) rather than introducing a new
migrations framework -- see PROPOSED_ARCHITECTURE.md for why. Stored in its
own ``assistant.db``, separate from the child-safety-monitoring
``events.db``, since these are different domains (general tool-call audit
vs. monitoring activity log).

Redaction happens at construction (``ToolExecutor`` calls ``redact_args``
before this ever sees the arguments) so a secret can never reach a log line
via a path that forgot to redact -- this module just persists whatever it's
handed.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tool_audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    correlation_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    origin TEXT NOT NULL,
    user_id TEXT,
    outcome TEXT NOT NULL,
    risk_level TEXT NOT NULL,
    args_redacted TEXT,
    error_code TEXT,
    duration_ms INTEGER
);
CREATE INDEX IF NOT EXISTS idx_tool_audit_ts ON tool_audit(ts DESC);
CREATE INDEX IF NOT EXISTS idx_tool_audit_tool_name ON tool_audit(tool_name);
"""


def fingerprint(value: Any) -> str:
    """A short, non-reversible stand-in for a sensitive value: enough to
    correlate repeated calls in an audit trail without storing the secret
    itself (SEC-008: "value fingerprints -- sha256[:8] plus length").
    """
    text = json.dumps(value, sort_keys=True, default=str)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
    return f"sha256:{digest}:{len(text)}"


def redact_args(args: dict[str, Any], sensitive_fields: frozenset[str]) -> dict[str, Any]:
    """Field *keys* are always kept (so an audit reader can see what shape
    of call happened); only values named in *sensitive_fields* are replaced
    with a fingerprint.
    """
    return {
        key: (fingerprint(value) if key in sensitive_fields else value)
        for key, value in args.items()
    }


class AuditWriter:
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db_path = self.directory / "assistant.db"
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

    def record(
        self,
        *,
        correlation_id: str,
        tool_name: str,
        origin: str,
        user_id: str | None,
        outcome: str,
        risk_level: str,
        args_redacted: dict[str, Any] | None,
        error_code: str | None,
        duration_ms: int,
    ) -> None:
        """Write one audit row. Every outcome is audited, including denials
        (SEC-001) -- callers must call this on every branch of
        ``ToolExecutor.invoke``, not just successful ones. A failure here is
        logged, never raised: an audit-write failure must not itself break
        the tool call it's recording.
        """
        try:
            conn = self._connection()
            conn.execute(
                "INSERT INTO tool_audit "
                "(ts, correlation_id, tool_name, origin, user_id, outcome, "
                "risk_level, args_redacted, error_code, duration_ms) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    datetime.now(timezone.utc).isoformat(),
                    correlation_id,
                    tool_name,
                    origin,
                    user_id,
                    outcome,
                    risk_level,
                    json.dumps(args_redacted) if args_redacted is not None else None,
                    error_code,
                    duration_ms,
                ),
            )
            conn.commit()
        except Exception as exc:
            LOGGER.warning("Failed to write tool audit entry: %s", exc)

    def query_recent(self, limit: int = 100) -> list[dict]:
        """Used by tests and future admin/debug surfaces -- not part of the
        Phase 1 tool-facing contract."""
        conn = self._connection()
        rows = conn.execute(
            "SELECT * FROM tool_audit ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(row) for row in rows]

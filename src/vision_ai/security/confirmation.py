"""Confirmation as a suspended call (SEC-005, TDD §6.2).

Phase 1 left this as a documented seam with no working implementation,
because no Phase 1/2 tool ever resolved to CONFIRM. Phase 3's
``calendar.create``/``update``/``cancel`` (MEDIUM risk,
``requires_confirmation=True`` per SRS §10.2's risk table) are the first
tools that actually need it -- so it's built for real here, not deferred to
"Phase 4" as the TDD's own phase table suggested (TDD Table 2 lists this
module as "1 (hook) / 4", implying the working implementation waits for
``email.send``). CAL-004/005/006 are `[MUST]` and cannot function without a
real redeem path, and calendar ships before email in the phase order --
building this now, ahead of the TDD's suggested phase, is the only way
Phase 3 can actually satisfy those requirements.

Lifecycle (TDD §6.2 Figure 3)::

    PENDING --redeem(token, within ttl)--> EXECUTING --> DONE
      |
      +--user declines--> CANCELLED
      +--ttl expires-----> EXPIRED (swept lazily: marked on the next read
                                     of a stale PENDING row, not by a
                                     background timer)

Strong confirmation (HIGH/CRITICAL risk) additionally requires, per TDD
§6.2, an exact-phrase reply, the same ``session_id``, and no intervening
tool call. That's **not implemented here** -- no HIGH/CRITICAL-risk tool
exists yet to need it (``strong`` currently only selects the shorter TTL,
per TDD §15's ``strong_confirm_ttl_s`` vs ``confirm_ttl_s`` defaults).
Revisit when a HIGH-risk tool (e.g. a future ``home.unlock``) is added.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .authorization import Principal

LOGGER = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS pending_action (
    id TEXT PRIMARY KEY,
    tool_name TEXT NOT NULL,
    args_json TEXT NOT NULL,
    user_id TEXT NOT NULL,
    scopes_json TEXT NOT NULL,
    origin TEXT NOT NULL,
    session_id TEXT,
    strong INTEGER NOT NULL,
    state TEXT NOT NULL,
    created_ts TEXT NOT NULL,
    expires_ts TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_pending_action_state ON pending_action(state);
"""


class PendingState(StrEnum):
    PENDING = "pending"
    EXECUTING = "executing"
    DONE = "done"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


@dataclass(frozen=True)
class PendingAction:
    id: str
    tool_name: str
    args: dict[str, Any]
    user_id: str
    scopes: frozenset[str]
    origin: str
    session_id: str | None
    strong: bool
    state: str
    created_ts: str
    expires_ts: str


def _row_to_pending(row: sqlite3.Row) -> PendingAction:
    return PendingAction(
        id=row["id"],
        tool_name=row["tool_name"],
        args=json.loads(row["args_json"]),
        user_id=row["user_id"],
        scopes=frozenset(json.loads(row["scopes_json"])),
        origin=row["origin"],
        session_id=row["session_id"],
        strong=bool(row["strong"]),
        state=row["state"],
        created_ts=row["created_ts"],
        expires_ts=row["expires_ts"],
    )


class PendingActionStore:
    """SQLite-backed, mirroring the rest of this codebase's persistence
    idiom (see ``event_store.py``/``security/audit.py``)."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db_path = self.directory / "confirmations.db"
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

    def create(
        self,
        *,
        tool_name: str,
        args: dict[str, Any],
        principal: "Principal",
        strong: bool,
        ttl_s: float,
        session_id: str | None = None,
    ) -> PendingAction:
        token = str(uuid.uuid4())
        now = datetime.now(timezone.utc)
        expires = now + timedelta(seconds=ttl_s)
        conn = self._connection()
        conn.execute(
            "INSERT INTO pending_action "
            "(id, tool_name, args_json, user_id, scopes_json, origin, session_id, "
            "strong, state, created_ts, expires_ts) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                token, tool_name, json.dumps(args), principal.user_id,
                json.dumps(sorted(principal.scopes)), principal.origin.value, session_id,
                1 if strong else 0, PendingState.PENDING.value,
                now.isoformat(), expires.isoformat(),
            ),
        )
        conn.commit()
        return PendingAction(
            id=token, tool_name=tool_name, args=args, user_id=principal.user_id,
            scopes=principal.scopes, origin=principal.origin.value, session_id=session_id,
            strong=strong, state=PendingState.PENDING.value,
            created_ts=now.isoformat(), expires_ts=expires.isoformat(),
        )

    def get(self, token: str) -> PendingAction | None:
        conn = self._connection()
        row = conn.execute("SELECT * FROM pending_action WHERE id = ?", (token,)).fetchone()
        return _row_to_pending(row) if row else None

    def redeem(self, token: str) -> PendingAction | None:
        """Atomic PENDING -> EXECUTING transition. Returns ``None`` if the
        token doesn't exist, was already redeemed/declined, or has expired
        (marking it EXPIRED in that last case, lazily)."""
        current = self.get(token)
        if current is None or current.state != PendingState.PENDING.value:
            return None
        if datetime.now(timezone.utc) > datetime.fromisoformat(current.expires_ts):
            self._transition(token, PendingState.PENDING, PendingState.EXPIRED)
            return None
        if not self._transition(token, PendingState.PENDING, PendingState.EXECUTING):
            return None  # lost a race with a concurrent redeem/decline
        return self.get(token)

    def mark_done(self, token: str) -> None:
        self._transition(token, PendingState.EXECUTING, PendingState.DONE)

    def decline(self, token: str) -> PendingAction | None:
        current = self.get(token)
        if current is None or current.state != PendingState.PENDING.value:
            return None
        if not self._transition(token, PendingState.PENDING, PendingState.CANCELLED):
            return None
        return self.get(token)

    def _transition(self, token: str, expected: PendingState, new: PendingState) -> bool:
        conn = self._connection()
        cursor = conn.execute(
            "UPDATE pending_action SET state = ? WHERE id = ? AND state = ?",
            (new.value, token, expected.value),
        )
        conn.commit()
        return cursor.rowcount > 0

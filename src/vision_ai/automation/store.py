"""Automation rule persistence. Mirrors this codebase's established SQLite
idiom (own file, ``threading.local()`` per-thread connections, WAL,
idempotent ``CREATE TABLE IF NOT EXISTS`` -- see ``security/audit.py``'s
docstring) rather than a fifth variation on it.

Trigger/Condition/Action are each stored as a JSON blob column rather than
flattened into their own tables or columns -- the same choice
``ambient/store.py`` already made for ``AmbientEvent.entities``/
``attributes`` (variable-shape nested data that's always read back as a
whole, never queried by its own sub-fields directly). ``trigger_type`` is
pulled out to its own column since ``AutomationEngine`` needs to filter by
it efficiently (ambient-event rules vs. schedule rules are handled by
entirely different code paths).
"""
from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

from .models import Action, AutomationRule, Condition, Trigger, TriggerType

_SCHEMA = """
CREATE TABLE IF NOT EXISTS automation_rule (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    trigger_type TEXT NOT NULL,
    trigger_json TEXT NOT NULL,
    condition_json TEXT,
    action_json TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    created_ts TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_automation_trigger_type ON automation_rule(trigger_type, enabled);
"""


def _row_to_rule(row: sqlite3.Row) -> AutomationRule:
    return AutomationRule(
        id=row["id"],
        name=row["name"],
        trigger=Trigger.model_validate_json(row["trigger_json"]),
        condition=Condition.model_validate_json(row["condition_json"]) if row["condition_json"] else None,
        action=Action.model_validate_json(row["action_json"]),
        enabled=bool(row["enabled"]),
        created_ts=row["created_ts"],
    )


class AutomationRuleStore:
    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db_path = self.directory / "automation_rules.db"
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

    def create(self, rule: AutomationRule) -> AutomationRule:
        conn = self._connection()
        conn.execute(
            "INSERT INTO automation_rule "
            "(id, name, trigger_type, trigger_json, condition_json, action_json, enabled, created_ts) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                rule.id, rule.name, rule.trigger.type.value, rule.trigger.model_dump_json(),
                rule.condition.model_dump_json() if rule.condition else None,
                rule.action.model_dump_json(), int(rule.enabled), rule.created_ts.isoformat(),
            ),
        )
        conn.commit()
        return rule

    def get(self, rule_id: str) -> AutomationRule | None:
        conn = self._connection()
        row = conn.execute("SELECT * FROM automation_rule WHERE id = ?", (rule_id,)).fetchone()
        return _row_to_rule(row) if row else None

    def list_all(self) -> list[AutomationRule]:
        conn = self._connection()
        rows = conn.execute("SELECT * FROM automation_rule ORDER BY created_ts ASC").fetchall()
        return [_row_to_rule(row) for row in rows]

    def list_enabled(self, trigger_type: TriggerType | None = None) -> list[AutomationRule]:
        conn = self._connection()
        if trigger_type is None:
            rows = conn.execute(
                "SELECT * FROM automation_rule WHERE enabled = 1 ORDER BY created_ts ASC"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM automation_rule WHERE enabled = 1 AND trigger_type = ? ORDER BY created_ts ASC",
                (trigger_type.value,),
            ).fetchall()
        return [_row_to_rule(row) for row in rows]

    def delete(self, rule_id: str) -> AutomationRule | None:
        rule = self.get(rule_id)
        if rule is None:
            return None
        conn = self._connection()
        conn.execute("DELETE FROM automation_rule WHERE id = ?", (rule_id,))
        conn.commit()
        return rule

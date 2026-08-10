"""Invariant I-1 (TDD §3): no code path calls ``AssistantTool.execute()``
directly except ``ToolExecutor.invoke()``. This is the single technical
control behind ARCH-001, SEC-001, SEC-006, and AUTO-007 -- a source scan,
not just a convention, so a future tool call bypassing the executor
(and therefore its validation/authorization/audit) fails CI, not review.
"""
from __future__ import annotations

import ast
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parent.parent / "src" / "vision_ai"

# Files allowed to call `.execute(` on something that might be a registered
# tool. Only agent/executor.py itself; everything else in src/ must resolve
# tool calls through it. (sqlite3 Connection.execute() calls, e.g. in
# event_store.py and security/audit.py, are a different `.execute` --
# distinguished below by AST call structure, not just grep.)
ALLOWED_FILES = {SRC_ROOT / "agent" / "executor.py"}


def _calls_execute_on_non_connection(path: Path) -> list[int]:
    """Return line numbers of `<expr>.execute(...)` calls where the
    receiver isn't an obvious sqlite3 connection variable (named `conn`).
    """
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits: list[int] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "execute"
        ):
            receiver = node.func.value
            if isinstance(receiver, ast.Name) and receiver.id in ("conn", "connection"):
                continue  # sqlite3.Connection.execute(sql, params) -- not a tool call
            hits.append(node.lineno)
    return hits


def test_no_direct_tool_execute_calls_outside_the_executor() -> None:
    violations: dict[str, list[int]] = {}
    for path in SRC_ROOT.rglob("*.py"):
        if path in ALLOWED_FILES:
            continue
        hits = _calls_execute_on_non_connection(path)
        if hits:
            violations[str(path.relative_to(SRC_ROOT.parent.parent))] = hits

    assert not violations, (
        "Found .execute(...) call(s) outside agent/executor.py -- tool calls "
        f"must go through ToolExecutor.invoke(): {violations}"
    )

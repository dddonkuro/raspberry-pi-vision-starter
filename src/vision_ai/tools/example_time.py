"""Worked example tool for docs/ADDING_A_TOOL.md (SRS §18 item 9, TDD §16
step 12). Deliberately trivial (no external provider, no config) so the
guide can focus on the registration mechanics rather than domain logic.

Registered in ``agent/composition.py`` alongside ``web.search`` to prove
TOOL-008 (a new tool module registers itself with no changes needed to
``agent/executor.py``, ``agent/runtime.py``, or ``tools/registry.py``).
Since Phase 2, ``RealtimeVoiceAgent`` announces/dispatches every registry
tool generically, gated only by scope (see its ``_tool_definitions()``) --
this tool declares ``system.read``, a scope the voice agent's principal
deliberately doesn't hold, so it stays registered and fully working but not
voice-reachable, demonstrating that scope alone controls voice exposure.
See docs/ADDING_A_TOOL.md for the full walkthrough.
"""
from __future__ import annotations

from datetime import datetime, timezone

from .base import AssistantTool, RiskLevel, ToolArgs, ToolMetadata, ToolResult


class CurrentTimeArgs(ToolArgs):
    """No inputs needed -- an empty args model is a legitimate/common case."""


class CurrentTimeTool(AssistantTool):
    args_model = CurrentTimeArgs

    def __init__(self) -> None:
        self.metadata = ToolMetadata(
            name="system.current_time",
            description="Get the current date and time (UTC).",
            category="system",
            read_only=True,
            requires_confirmation=False,
            permissions=("system.read",),
            risk_level=RiskLevel.LOW,
            timeout_s=2.0,
        )

    async def execute(self) -> ToolResult:
        now = datetime.now(timezone.utc)
        text = now.strftime("%A, %B %d, %Y at %H:%M UTC")
        return ToolResult(success=True, data={"iso8601": now.isoformat()}, message=text)

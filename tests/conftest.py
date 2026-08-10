"""Shared fixtures for the Phase 1 tool-framework test suite."""
from __future__ import annotations

from typing import Any

import pytest

from vision_ai.security.audit import AuditWriter
from vision_ai.security.authorization import Origin, Principal, PolicySettings
from vision_ai.security.confirmation import PendingActionStore
from vision_ai.tools.base import AssistantTool, RiskLevel, ToolArgs, ToolMetadata, ToolResult


@pytest.fixture
def audit_writer(tmp_path) -> AuditWriter:
    return AuditWriter(tmp_path / "assistant")


@pytest.fixture
def pending_store(tmp_path) -> PendingActionStore:
    return PendingActionStore(tmp_path / "assistant")


@pytest.fixture
def policy_settings() -> PolicySettings:
    return PolicySettings(allow_critical=False)


@pytest.fixture
def interactive_principal() -> Principal:
    # Matches what RealtimeVoiceAgent actually grants its principal (see
    # realtime_agent.py) so tool tests don't each need their own scope set.
    return Principal(
        user_id="local_user",
        scopes=frozenset({
            "web.read", "reminder.read", "reminder.write",
            "calendar.read", "calendar.write",
            "email.read", "email.write", "email.send",
            "files.read", "documents.write",
            "vision.read",
            "automation.read", "automation.write",
        }),
        origin=Origin.USER_INTERACTIVE,
    )


class EchoArgs(ToolArgs):
    message: str


class EchoTool(AssistantTool):
    """A minimal always-succeeds tool used across executor/registry tests."""

    args_model = EchoArgs

    def __init__(
        self,
        name: str = "test.echo",
        *,
        risk_level: RiskLevel = RiskLevel.LOW,
        read_only: bool = True,
        requires_confirmation: bool = False,
        permissions: tuple[str, ...] = ("web.read",),
        timeout_s: float = 5.0,
    ) -> None:
        self.metadata = ToolMetadata(
            name=name,
            description="Echoes back the given message.",
            category="test",
            read_only=read_only,
            requires_confirmation=requires_confirmation,
            permissions=permissions,
            risk_level=risk_level,
            timeout_s=timeout_s,
        )
        self.calls: list[dict[str, Any]] = []

    async def execute(self, message: str) -> ToolResult:
        self.calls.append({"message": message})
        return ToolResult(success=True, data={"echo": message}, message=message)


class FailingTool(EchoTool):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(name="test.failing", **kwargs)

    async def execute(self, message: str) -> ToolResult:
        raise RuntimeError("boom")


class HangingTool(EchoTool):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(name="test.hanging", timeout_s=0.05, **kwargs)

    async def execute(self, message: str) -> ToolResult:
        import asyncio

        await asyncio.sleep(10)
        return ToolResult(success=True)

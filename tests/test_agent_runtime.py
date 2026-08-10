"""AgentRuntime: the real asyncio-loop-on-a-thread bridge (TOOL-006,
NFR-002), exercised end to end (not stubbed) since this is the one piece of
Phase 1 that's genuinely concurrency-sensitive.
"""
from __future__ import annotations

import threading

import pytest

from vision_ai.agent.executor import ToolExecutor
from vision_ai.agent.runtime import AgentRuntime
from vision_ai.security.authorization import PolicySettings
from vision_ai.tools.base import ErrorCode
from vision_ai.tools.registry import ToolRegistry

from .conftest import EchoTool, HangingTool


@pytest.fixture
def runtime(audit_writer, pending_store):
    registry = ToolRegistry()
    registry.register(EchoTool())
    registry.register(HangingTool())
    executor = ToolExecutor(registry, audit_writer, pending_store, PolicySettings())
    rt = AgentRuntime(executor)
    yield rt
    rt.shutdown()


def test_invoke_sync_runs_on_a_different_thread(runtime, interactive_principal) -> None:
    """Confirms invoke_sync genuinely bridges to the runtime's own loop
    thread rather than silently running inline on the caller's thread."""
    seen_thread_names = []

    class ThreadRecordingTool(EchoTool):
        async def execute(self, message: str):
            seen_thread_names.append(threading.current_thread().name)
            return await super().execute(message=message)

    registry = ToolRegistry()
    tool = ThreadRecordingTool(name="test.thread")
    registry.register(tool)
    from vision_ai.security.audit import AuditWriter
    from vision_ai.security.confirmation import PendingActionStore
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        executor = ToolExecutor(registry, AuditWriter(tmp), PendingActionStore(tmp), PolicySettings())
        rt = AgentRuntime(executor)
        try:
            calling_thread = threading.current_thread().name
            result = rt.invoke_sync("test.thread", {"message": "hi"}, interactive_principal)
            assert result.success is True
            assert seen_thread_names == ["agent-runtime"]
            assert seen_thread_names[0] != calling_thread
        finally:
            rt.shutdown()


def test_invoke_sync_success(runtime, interactive_principal) -> None:
    result = runtime.invoke_sync("test.echo", {"message": "hello"}, interactive_principal)
    assert result.success is True
    assert result.data == {"echo": "hello"}


def test_invoke_sync_timeout_from_caller_side(runtime, interactive_principal) -> None:
    """The tool's own metadata.timeout_s (0.05s) fires first via the
    executor; invoke_sync's own timeout is a backstop, not the primary path."""
    result = runtime.invoke_sync("test.hanging", {"message": "hi"}, interactive_principal, timeout=5.0)
    assert result.success is False
    assert result.error_code is ErrorCode.TIMEOUT


@pytest.mark.asyncio
async def test_native_async_invoke(runtime, interactive_principal) -> None:
    result = await runtime.invoke("test.echo", {"message": "async"}, interactive_principal)
    assert result.success is True
    assert result.data == {"echo": "async"}

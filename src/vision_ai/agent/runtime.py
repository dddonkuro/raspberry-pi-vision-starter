"""Dedicated asyncio event loop for the tool-calling agent runtime.

The rest of this application is entirely ``threading``-based (see
CURRENT_ARCHITECTURE.md §7) -- there is no asyncio anywhere else in the
codebase, and converting the vision/voice pipelines to asyncio would be
exactly the "big-bang rewrite" the SRS forbids (CA-002). Instead,
``AgentRuntime`` owns one small asyncio loop on its own background thread,
so tools genuinely run async/non-blocking (TOOL-006, NFR-002) without the
rest of the app needing to change. This mirrors the existing
vision-thread-to-app boundary pattern (``CameraWorker`` runs its own
thread and hands off frames) applied to the voice-thread-to-tool boundary.

Blocking work inside a tool (e.g. a synchronous ``openai`` SDK call) must
use ``asyncio.to_thread`` rather than call the blocking API directly on
this loop -- the loop's default executor is bounded to 2 workers so the
Pi is never oversubscribed (matches the TDD's "single
ThreadPoolExecutor(max_workers=2)" rule for blocking work).
"""
from __future__ import annotations

import asyncio
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ..security.authorization import Principal
from ..tools.base import ErrorCode, ToolResult
from ..tools.registry import ToolRegistry
from .executor import ToolCallRequest, ToolExecutor

LOGGER = logging.getLogger(__name__)


class AgentRuntime:
    def __init__(self, executor: ToolExecutor, max_blocking_workers: int = 2) -> None:
        self._executor = executor
        self._loop = asyncio.new_event_loop()
        self._loop.set_default_executor(ThreadPoolExecutor(max_workers=max_blocking_workers))
        self._thread = threading.Thread(target=self._run_loop, name="agent-runtime", daemon=True)
        self._thread.start()

    @property
    def registry(self) -> ToolRegistry:
        return self._executor.registry

    @property
    def loop(self) -> asyncio.AbstractEventLoop:
        """Exposed so other components that must run on this same loop
        (e.g. ``ReminderScheduler``'s ``AsyncIOScheduler``) can bind to it
        instead of creating a second, uncoordinated event loop."""
        return self._loop

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def invoke_sync(
        self, tool_name: str, args: dict[str, Any], principal: Principal, timeout: float = 30.0
    ) -> ToolResult:
        """Synchronous bridge for the existing threaded call sites (e.g.
        ``RealtimeVoiceAgent._execute_tool``, itself invoked from a
        synchronous Realtime-API event loop on its own thread).
        """
        request = ToolCallRequest(tool_name=tool_name, args=args, principal=principal)
        return self._bridge_sync(self._executor.invoke(request), "invoke_sync", timeout)

    async def invoke(
        self, tool_name: str, args: dict[str, Any], principal: Principal
    ) -> ToolResult:
        """Native async entry point for future asyncio-native callers
        (e.g. a text-chat orchestrator, scheduled reminders, automations)."""
        request = ToolCallRequest(tool_name=tool_name, args=args, principal=principal)
        return await self._executor.invoke(request)

    def redeem_sync(self, token: str, principal: Principal, timeout: float = 30.0) -> ToolResult:
        """Synchronous bridge for ``ToolExecutor.redeem`` (TDD §6.2) --
        called when the user has said "yes" to a pending confirmation."""
        return self._bridge_sync(self._executor.redeem(token, principal), "redeem_sync", timeout)

    def decline_sync(self, token: str, principal: Principal, timeout: float = 30.0) -> ToolResult:
        """Synchronous bridge for ``ToolExecutor.decline``."""
        return self._bridge_sync(self._executor.decline(token, principal), "decline_sync", timeout)

    def _bridge_sync(self, coro: Any, label: str, timeout: float) -> ToolResult:
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return future.result(timeout=timeout)
        except TimeoutError:
            return ToolResult(
                success=False, error="Tool call timed out.", error_code=ErrorCode.TIMEOUT
            )
        except Exception as exc:
            LOGGER.warning("%s failed: %s", label, exc)
            return ToolResult(
                success=False, error="That request failed unexpectedly.",
                error_code=ErrorCode.PROVIDER_ERROR,
            )

    def shutdown(self) -> None:
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)

"""Web search tool (WEB-001) -- migrated from the ad hoc implementation that
used to live inline in ``realtime_agent.RealtimeVoiceAgent._web_search``.

Behavior is unchanged: it still delegates to OpenAI's own hosted
``web_search`` Responses-API tool rather than implementing search itself,
and it's still gated by ``settings.enable_web_search``. What changed is
*how* it's reached -- through the registry/executor instead of a hardcoded
if/elif branch -- not what it does.
"""
from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from .base import AssistantTool, ErrorCode, RiskLevel, ToolArgs, ToolMetadata, ToolResult

if TYPE_CHECKING:
    from openai import OpenAI

    from ..config import Settings

LOGGER = logging.getLogger(__name__)


class WebSearchArgs(ToolArgs):
    query: str


class WebSearchTool(AssistantTool):
    args_model = WebSearchArgs

    def __init__(self, client: "OpenAI", settings: "Settings") -> None:
        self._client = client
        self._settings = settings
        self.metadata = ToolMetadata(
            name="web.search",
            description=(
                "Search the web for up-to-date information (news, weather, "
                "current events) not known from training data."
            ),
            category="web",
            read_only=True,
            requires_confirmation=False,
            permissions=("web.read",),
            risk_level=RiskLevel.LOW,
            timeout_s=20.0,
        )

    async def execute(self, query: str) -> ToolResult:
        if not self._settings.enable_web_search:
            return ToolResult(success=False, message="Web search is disabled.")

        try:
            # openai.OpenAI is a synchronous client (no AsyncOpenAI in use
            # elsewhere in this codebase) -- offload the blocking HTTP call
            # to the runtime's bounded thread pool so it never blocks the
            # agent event loop (TOOL-006, NFR-002).
            response = await asyncio.to_thread(
                self._client.responses.create,
                model=self._settings.openai_chat_model,
                input=query,
                tools=[{"type": "web_search"}],
            )
        except Exception as exc:
            LOGGER.warning("Web search failed: %s", exc)
            return ToolResult(
                success=False, message="Web search failed.",
                error=str(exc), error_code=ErrorCode.PROVIDER_ERROR,
            )

        text = response.output_text or "No results found."
        return ToolResult(success=True, data={"answer": text}, message=text)

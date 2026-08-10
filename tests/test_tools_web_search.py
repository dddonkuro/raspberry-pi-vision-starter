"""WebSearchTool in isolation (TOOL-001..008, WEB-001)."""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from vision_ai.security.authorization import Decision, PolicySettings, check
from vision_ai.tools.base import ErrorCode, RiskLevel
from vision_ai.tools.web import WebSearchArgs, WebSearchTool


@dataclass
class FakeSettings:
    enable_web_search: bool = True
    openai_chat_model: str = "gpt-5"


class FakeOpenAIClient:
    """Fakes the one method WebSearchTool calls:
    ``client.responses.create(...)``."""

    def __init__(self, output_text: str | None = "The answer.", raises: Exception | None = None) -> None:
        self._output_text = output_text
        self._raises = raises
        self.calls: list[dict[str, Any]] = []
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **kwargs: Any):
        self.calls.append(kwargs)
        if self._raises is not None:
            raise self._raises
        return SimpleNamespace(output_text=self._output_text)


@pytest.mark.asyncio
async def test_successful_search_returns_answer() -> None:
    client = FakeOpenAIClient(output_text="Paris is the capital of France.")
    tool = WebSearchTool(client, FakeSettings())

    result = await tool.execute(query="capital of France")

    assert result.success is True
    assert result.data == {"answer": "Paris is the capital of France."}
    assert result.message == "Paris is the capital of France."
    assert client.calls == [
        {"model": "gpt-5", "input": "capital of France", "tools": [{"type": "web_search"}]}
    ]


@pytest.mark.asyncio
async def test_disabled_web_search_short_circuits_without_calling_client() -> None:
    client = FakeOpenAIClient()
    tool = WebSearchTool(client, FakeSettings(enable_web_search=False))

    result = await tool.execute(query="anything")

    assert result.success is False
    assert result.message == "Web search is disabled."
    assert client.calls == []


@pytest.mark.asyncio
async def test_no_output_text_falls_back_to_no_results_found() -> None:
    client = FakeOpenAIClient(output_text=None)
    tool = WebSearchTool(client, FakeSettings())

    result = await tool.execute(query="anything")

    assert result.success is True
    assert result.data == {"answer": "No results found."}


@pytest.mark.asyncio
async def test_provider_exception_becomes_failed_tool_result_not_a_raise() -> None:
    client = FakeOpenAIClient(raises=RuntimeError("network exploded"))
    tool = WebSearchTool(client, FakeSettings())

    result = await tool.execute(query="anything")

    assert result.success is False
    assert result.error_code is ErrorCode.PROVIDER_ERROR
    assert result.message == "Web search failed."


def test_metadata_matches_web_001_requirements() -> None:
    tool = WebSearchTool(FakeOpenAIClient(), FakeSettings())

    assert tool.metadata.name == "web.search"
    assert tool.metadata.category == "web"
    assert tool.metadata.read_only is True
    assert tool.metadata.requires_confirmation is False
    assert tool.metadata.permissions == ("web.read",)
    assert tool.metadata.risk_level is RiskLevel.LOW
    assert tool.args_model is WebSearchArgs


def test_real_metadata_always_allows_for_scoped_interactive_principal() -> None:
    """Phase 1 invariant: no Phase 1 tool should ever resolve to CONFIRM,
    since security/confirmation.py has no working implementation yet."""
    from vision_ai.security.authorization import Origin, Principal

    tool = WebSearchTool(FakeOpenAIClient(), FakeSettings())
    principal = Principal(user_id="u", scopes=frozenset({"web.read"}), origin=Origin.USER_INTERACTIVE)

    decision = check(principal, tool.metadata, PolicySettings())
    assert decision.decision is Decision.ALLOW

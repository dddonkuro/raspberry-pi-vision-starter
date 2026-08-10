"""Central Tool Registry (TOOL-004).

A dictionary with rules: names are unique and immutable after registration
(duplicate registration raises immediately, not at call time -- TDD §5.2),
and ``schemas_for(principal)`` emits only the tools whose scopes the
principal actually holds. That filtering is a usability measure for the
model, not a security boundary -- ``ToolExecutor`` re-checks permissions on
every call regardless (SEC-001).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from .base import AssistantTool

if TYPE_CHECKING:
    from ..security.authorization import Principal


class DuplicateToolError(Exception):
    """Raised when two tools register the same ``metadata.name``."""


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, AssistantTool] = {}

    def register(self, tool: AssistantTool) -> AssistantTool:
        name = tool.metadata.name
        if name in self._tools:
            raise DuplicateToolError(f"Tool '{name}' is already registered.")
        self._tools[name] = tool
        return tool

    def get(self, name: str) -> AssistantTool | None:
        return self._tools.get(name)

    def all(self) -> list[AssistantTool]:
        return list(self._tools.values())

    def schemas_for(self, principal: "Principal") -> list[dict]:
        """Provider-compatible tool schemas, filtered to what *principal*
        currently has scope to call. Not a security control (TOOL-004) --
        just keeps the model from being offered tools it can't use.
        """
        return [
            tool.schema()
            for tool in self._tools.values()
            if set(tool.metadata.permissions) <= set(principal.scopes)
        ]

from __future__ import annotations

import pytest

from vision_ai.security.authorization import Origin, Principal
from vision_ai.tools.registry import DuplicateToolError, ToolRegistry

from .conftest import EchoTool


def test_register_and_get() -> None:
    registry = ToolRegistry()
    tool = EchoTool()
    registry.register(tool)

    assert registry.get("test.echo") is tool
    assert registry.get("nonexistent") is None
    assert registry.all() == [tool]


def test_duplicate_name_raises() -> None:
    registry = ToolRegistry()
    registry.register(EchoTool())

    with pytest.raises(DuplicateToolError):
        registry.register(EchoTool())


def test_schema_shape() -> None:
    registry = ToolRegistry()
    tool = EchoTool()
    registry.register(tool)

    schema = tool.schema()
    assert schema["type"] == "function"
    assert schema["name"] == "test.echo"
    assert "parameters" in schema
    assert schema["parameters"]["properties"]["message"]["type"] == "string"


def test_schemas_for_filters_by_scope() -> None:
    registry = ToolRegistry()
    registry.register(EchoTool(name="test.web", permissions=("web.read",)))
    registry.register(EchoTool(name="test.email", permissions=("email.read",)))

    web_only = Principal(user_id="u", scopes=frozenset({"web.read"}), origin=Origin.USER_INTERACTIVE)
    schemas = registry.schemas_for(web_only)

    names = {schema["name"] for schema in schemas}
    assert names == {"test.web"}


def test_schemas_for_empty_scopes_returns_nothing() -> None:
    registry = ToolRegistry()
    registry.register(EchoTool())

    no_scopes = Principal(user_id="u", scopes=frozenset(), origin=Origin.USER_INTERACTIVE)
    assert registry.schemas_for(no_scopes) == []

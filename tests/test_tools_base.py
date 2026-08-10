from __future__ import annotations

import pytest
from pydantic import ValidationError

from vision_ai.tools.base import RiskLevel, ToolMetadata


def test_metadata_construction_succeeds_with_valid_fields() -> None:
    meta = ToolMetadata(
        name="test.tool",
        description="d",
        category="test",
        read_only=True,
        requires_confirmation=False,
        permissions=("web.read",),
        risk_level=RiskLevel.LOW,
    )
    assert meta.name == "test.tool"
    assert meta.max_retries == 0


def test_retries_on_a_write_tool_raises_at_construction() -> None:
    """TDD §16 build-order step 6: 'Invalid metadata (retries on a write)
    raises at construction' -- not at call time."""
    with pytest.raises(ValidationError):
        ToolMetadata(
            name="test.write_tool",
            description="d",
            category="test",
            read_only=False,
            requires_confirmation=True,
            permissions=("email.write",),
            risk_level=RiskLevel.MEDIUM,
            max_retries=2,
        )


def test_retries_on_a_read_only_tool_is_fine() -> None:
    meta = ToolMetadata(
        name="test.read_tool",
        description="d",
        category="test",
        read_only=True,
        requires_confirmation=False,
        permissions=("web.read",),
        risk_level=RiskLevel.LOW,
        max_retries=2,
    )
    assert meta.max_retries == 2


def test_metadata_is_frozen() -> None:
    meta = ToolMetadata(
        name="test.tool",
        description="d",
        category="test",
        read_only=True,
        requires_confirmation=False,
        permissions=("web.read",),
        risk_level=RiskLevel.LOW,
    )
    with pytest.raises(ValidationError):
        meta.name = "changed"

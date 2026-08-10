"""The common tool contract every callable capability implements.

Extends SRS Appendix A's ``ToolMetadata``/``ToolResult`` with the fields the
``ToolExecutor`` needs to behave safely without per-tool special cases
(``timeout_s``, ``idempotent``, ``max_retries`` -- TDD §5.1). Declarative
metadata rather than per-tool logic is what lets ERR-001/NFR-004 hold for
tools written later by people who never read the SRS/TDD.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from enum import StrEnum
from typing import Any, ClassVar

from pydantic import BaseModel, Field, model_validator


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ErrorCode(StrEnum):
    """Closed error set (TDD §13). Provider exceptions are translated to one
    of these at the tool/provider boundary -- no vendor exception type is
    ever allowed to escape a tool's ``execute()``.
    """

    INVALID_ARGS = "invalid_args"
    PERMISSION_DENIED = "permission_denied"
    PENDING_CONFIRMATION = "pending_confirmation"
    AUTH_EXPIRED = "auth_expired"
    RATE_LIMITED = "rate_limited"
    TIMEOUT = "timeout"
    PROVIDER_ERROR = "provider_error"
    NOT_FOUND = "not_found"
    CONFLICT = "conflict"
    UNKNOWN_TOOL = "unknown_tool"
    CONFIRMATION_EXPIRED = "confirmation_expired"  # TDD §6.2 Figure 3: PENDING -> EXPIRED
    CONFIRMATION_NOT_FOUND = "confirmation_not_found"  # unknown/already-redeemed/declined token


class ToolMetadata(BaseModel):
    model_config = {"frozen": True}

    name: str  # stable, dotted, lowercase: "web.search"
    description: str  # written FOR the model: when to use, when not to
    category: str  # web | reminder | email | calendar | document | vision | home
    read_only: bool  # SEC-003
    requires_confirmation: bool  # SEC-005
    permissions: tuple[str, ...]  # SEC-001, scopes of SRS §10.1
    risk_level: RiskLevel  # SEC-004
    timeout_s: float = 20.0  # ERR-001
    idempotent: bool = False  # ERR-005; safe to replay
    max_retries: int = 0  # NFR-004; MUST be 0 when read_only is False

    @model_validator(mode="after")
    def _no_retries_on_write(self) -> "ToolMetadata":
        if not self.read_only and self.max_retries:
            raise ValueError(
                "max_retries must be 0 for a write (read_only=False) tool "
                f"(got {self.name!r} with max_retries={self.max_retries})"
            )
        return self


class ToolResult(BaseModel):
    success: bool
    data: Any | None = None  # JSON-serialisable, already redacted
    message: str | None = None  # one sentence, safe to speak aloud
    error: str | None = None  # human-readable
    error_code: ErrorCode | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolArgs(BaseModel):
    """Base class for a tool's input schema.

    ``sensitive_fields`` names args that must never appear verbatim in an
    audit record -- only a fingerprint (SEC-008). Empty by default; tools
    handling credentials, message bodies, etc. override it.
    """

    sensitive_fields: ClassVar[frozenset[str]] = frozenset()


class AssistantTool(ABC):
    """Every callable capability implements this (TOOL-001)."""

    metadata: ToolMetadata
    args_model: type[ToolArgs]

    def schema(self) -> dict:
        """Provider-compatible function/tool schema for the LLM (TOOL-004)."""
        return {
            "type": "function",
            "name": self.metadata.name,
            "description": self.metadata.description,
            "parameters": self.args_model.model_json_schema(),
        }

    @abstractmethod
    async def execute(self, **kwargs: Any) -> ToolResult:
        """Tool-specific behavior. Never called directly except by
        ``ToolExecutor.invoke()`` (Invariant I-1, TDD §3)."""
        ...

    def confirmation_summary(self, **kwargs: Any) -> str:
        """Human-readable summary of what this call would do, spoken/shown
        to the user before they confirm (SEC-005) -- built from the same
        validated args ``execute()`` would receive. The default is generic;
        override it on any tool where ``requires_confirmation=True`` or
        ``risk_level`` is HIGH/CRITICAL, since "Run reminder.create with
        {...}?" is not something a person can meaningfully agree to.
        """
        return f"Run {self.metadata.name} with {kwargs!r}?"

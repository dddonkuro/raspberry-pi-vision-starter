"""The nine-stage tool call path (TDD §3, Figure 2).

``ToolExecutor.invoke()`` is the *only* code path allowed to call
``AssistantTool.execute()`` (Invariant I-1). Every user-driven, scheduled,
or ambient-rule-driven action reaches a tool through here, so this is the
single technical control behind ARCH-001, SEC-001, SEC-006, and AUTO-007 --
not a convention, not a comment, an actual chokepoint.

Stages 1-6 and 9 are shared infrastructure; only stage 7 (EXECUTE) is
tool-specific. Stage 6 (idempotency GUARD) is a documented no-op: no tool
registered so far declares ``idempotent=True`` with a real replay need
(ERR-005 is a SHOULD; a real idempotency store is added alongside the first
write tool that actually needs one, rather than speculatively now).

Stage 5 (CONFIRM) persists a real ``pending_action`` via
``PendingActionStore`` and returns its token rather than executing --
``redeem()``/``decline()`` below are the other half of that flow, called
once the user has answered (see ``security/confirmation.py`` for why this
is built now rather than in a later phase).

Every successfully-executed result's ``message`` -- the only field that
actually reaches the model (see ``RealtimeVoiceAgent._invoke_registered_tool``,
which sends `message`, never `data`, back as the function-call output) --
is capped to ``max_result_chars`` (TDD §15's ``tools.max_result_chars``,
default 8000) before being returned. This existed as an unimplemented TDD
setting through Phases 1-4 because nothing needed it yet (search/calendar/
email results are naturally small); Phase 5's ``files.read`` is the first
tool whose output can be genuinely large (a multi-page PDF), so this is
where the backstop actually starts doing something -- it's a hard ceiling
behind ``files.read``'s own, smaller, pagination window, not a replacement
for it (AGENT-006).
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from ..security.audit import AuditWriter, redact_args
from ..security.authorization import Decision, Principal, PolicySettings, check
from ..security.confirmation import PendingActionStore, PendingState
from ..tools.base import ErrorCode, ToolResult
from ..tools.registry import ToolRegistry

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolCallRequest:
    tool_name: str
    args: dict[str, Any]
    principal: Principal
    correlation_id: str | None = None


class ToolExecutor:
    def __init__(
        self,
        registry: ToolRegistry,
        audit: AuditWriter,
        pending_store: PendingActionStore,
        policy_settings: PolicySettings | None = None,
        max_result_chars: int = 8000,
    ) -> None:
        self._registry = registry
        self._audit = audit
        self._pending_store = pending_store
        self._policy_settings = policy_settings or PolicySettings()
        self._max_result_chars = max_result_chars

    @property
    def registry(self) -> ToolRegistry:
        return self._registry

    def _cap_result(self, result: ToolResult) -> ToolResult:
        if result.message is None or len(result.message) <= self._max_result_chars:
            return result
        capped = result.message[: self._max_result_chars]
        return result.model_copy(update={
            "message": capped + f"\n\n[truncated to {self._max_result_chars} characters]",
            "metadata": {**result.metadata, "truncated": True},
        })

    async def invoke(self, request: ToolCallRequest) -> ToolResult:
        correlation_id = request.correlation_id or str(uuid.uuid4())
        start = time.monotonic()

        # 1. RESOLVE
        tool = self._registry.get(request.tool_name)
        if tool is None:
            self._audit_outcome(
                request, correlation_id, start,
                outcome="denied", risk_level="unknown",
                error_code=ErrorCode.NOT_FOUND, args_redacted=request.args or None,
            )
            return ToolResult(
                success=False,
                error=f"Unknown tool '{request.tool_name}'.",
                error_code=ErrorCode.NOT_FOUND,
            )

        meta = tool.metadata

        # 2. VALIDATE — never reaches the tool/provider on failure
        try:
            validated = tool.args_model(**request.args)
        except ValidationError as exc:
            self._audit_outcome(
                request, correlation_id, start,
                outcome="denied", risk_level=meta.risk_level.value,
                error_code=ErrorCode.INVALID_ARGS, args_redacted=request.args or None,
                tool_name=meta.name,
            )
            return ToolResult(success=False, error=str(exc), error_code=ErrorCode.INVALID_ARGS)

        args_redacted = redact_args(validated.model_dump(), validated.sensitive_fields)

        # 3. AUTHORIZE + 4. CLASSIFY (risk/read-write is already on metadata)
        decision = check(request.principal, meta, self._policy_settings)

        if decision.decision is Decision.DENY:
            self._audit_outcome(
                request, correlation_id, start,
                outcome="denied", risk_level=meta.risk_level.value,
                error_code=ErrorCode.PERMISSION_DENIED, args_redacted=args_redacted,
                tool_name=meta.name,
            )
            return ToolResult(
                success=False,
                error=f"Permission denied: {decision.reason}",
                error_code=ErrorCode.PERMISSION_DENIED,
                metadata={"reason": decision.reason},
            )

        # 5. CONFIRM — persist the validated call, do nothing else. The
        # caller relays `message` to the user; a later redeem()/decline()
        # call (by token) is what actually runs or discards it.
        if decision.decision is Decision.CONFIRM:
            ttl_s = (
                self._policy_settings.strong_confirm_ttl_s
                if decision.strong
                else self._policy_settings.confirm_ttl_s
            )
            pending = self._pending_store.create(
                tool_name=meta.name,
                args=validated.model_dump(),
                principal=request.principal,
                strong=decision.strong,
                ttl_s=ttl_s,
                session_id=correlation_id,
            )
            self._audit_outcome(
                request, correlation_id, start,
                outcome="pending", risk_level=meta.risk_level.value,
                error_code=ErrorCode.PENDING_CONFIRMATION, args_redacted=args_redacted,
                tool_name=meta.name,
            )
            summary = tool.confirmation_summary(**validated.model_dump())
            return ToolResult(
                success=False,
                message=summary,
                error_code=ErrorCode.PENDING_CONFIRMATION,
                metadata={"token": pending.id, "expires_in_s": ttl_s, "strong": decision.strong},
            )

        # 6. GUARD — no-op (see module docstring).

        # 7. EXECUTE
        try:
            result = await asyncio.wait_for(
                tool.execute(**validated.model_dump()), timeout=meta.timeout_s
            )
        except asyncio.TimeoutError:
            self._audit_outcome(
                request, correlation_id, start,
                outcome="timeout", risk_level=meta.risk_level.value,
                error_code=ErrorCode.TIMEOUT, args_redacted=args_redacted,
                tool_name=meta.name,
            )
            return ToolResult(success=False, error="Tool call timed out.", error_code=ErrorCode.TIMEOUT)
        except Exception as exc:  # 8. NORMALIZE — no vendor exception escapes
            LOGGER.warning("Tool '%s' raised: %s", meta.name, exc)
            self._audit_outcome(
                request, correlation_id, start,
                outcome="failure", risk_level=meta.risk_level.value,
                error_code=ErrorCode.PROVIDER_ERROR, args_redacted=args_redacted,
                tool_name=meta.name,
            )
            return ToolResult(
                success=False, error="That request failed unexpectedly.",
                error_code=ErrorCode.PROVIDER_ERROR,
            )

        # 9. AUDIT — every outcome, including this successful/failed-result one
        outcome = "success" if result.success else "failure"
        self._audit_outcome(
            request, correlation_id, start,
            outcome=outcome, risk_level=meta.risk_level.value,
            error_code=result.error_code, args_redacted=args_redacted,
            tool_name=meta.name,
        )
        return self._cap_result(result)

    async def redeem(self, token: str, principal: Principal) -> ToolResult:
        """Execute a previously-suspended call, using the exact arguments
        stored at CONFIRM time -- never a re-derived set (TDD §6.2). Stages
        1/2/3 already ran when the pending action was created; this re-runs
        only 7-9 (EXECUTE/NORMALIZE/AUDIT).
        """
        start = time.monotonic()
        pending = self._pending_store.redeem(token)
        if pending is None:
            stale = self._pending_store.get(token)
            code = (
                ErrorCode.CONFIRMATION_EXPIRED
                if stale is not None and stale.state == PendingState.EXPIRED.value
                else ErrorCode.CONFIRMATION_NOT_FOUND
            )
            return ToolResult(
                success=False, message="That confirmation is no longer valid.", error_code=code
            )

        if pending.user_id != principal.user_id:
            # Don't reveal whether the token exists for someone else.
            return ToolResult(
                success=False, message="That confirmation is no longer valid.",
                error_code=ErrorCode.CONFIRMATION_NOT_FOUND,
            )

        tool = self._registry.get(pending.tool_name)
        if tool is None:
            return ToolResult(
                success=False, message="That action is no longer available.",
                error_code=ErrorCode.NOT_FOUND,
            )

        try:
            result = await asyncio.wait_for(
                tool.execute(**pending.args), timeout=tool.metadata.timeout_s
            )
        except asyncio.TimeoutError:
            result = ToolResult(success=False, error="Tool call timed out.", error_code=ErrorCode.TIMEOUT)
        except Exception as exc:
            LOGGER.warning("Confirmed tool '%s' raised: %s", pending.tool_name, exc)
            result = ToolResult(
                success=False, error="That request failed unexpectedly.",
                error_code=ErrorCode.PROVIDER_ERROR,
            )

        self._pending_store.mark_done(token)
        self._audit.record(
            correlation_id=token,
            tool_name=pending.tool_name,
            origin=pending.origin,
            user_id=pending.user_id,
            outcome="success" if result.success else "failure",
            risk_level=tool.metadata.risk_level.value,
            args_redacted=redact_args(pending.args, tool.args_model.sensitive_fields),
            error_code=result.error_code.value if result.error_code else None,
            duration_ms=int((time.monotonic() - start) * 1000),
        )
        return self._cap_result(result)

    async def decline(self, token: str, principal: Principal) -> ToolResult:
        """Discard a pending action without ever calling execute()."""
        pending = self._pending_store.get(token)
        if pending is None or pending.user_id != principal.user_id:
            return ToolResult(
                success=False, message="That confirmation is no longer valid.",
                error_code=ErrorCode.CONFIRMATION_NOT_FOUND,
            )

        declined = self._pending_store.decline(token)
        if declined is None:
            return ToolResult(
                success=False, message="That confirmation is no longer valid.",
                error_code=ErrorCode.CONFIRMATION_NOT_FOUND,
            )

        tool = self._registry.get(pending.tool_name)
        self._audit.record(
            correlation_id=token,
            tool_name=pending.tool_name,
            origin=pending.origin,
            user_id=pending.user_id,
            outcome="cancelled",
            risk_level=tool.metadata.risk_level.value if tool else "unknown",
            args_redacted=None,
            error_code=None,
            duration_ms=0,
        )
        return ToolResult(success=True, message="Cancelled.")

    def _audit_outcome(
        self,
        request: ToolCallRequest,
        correlation_id: str,
        start: float,
        *,
        outcome: str,
        risk_level: str,
        error_code: ErrorCode | None,
        args_redacted: dict[str, Any] | None,
        tool_name: str | None = None,
    ) -> None:
        self._audit.record(
            correlation_id=correlation_id,
            tool_name=tool_name or request.tool_name,
            origin=request.principal.origin.value,
            user_id=request.principal.user_id,
            outcome=outcome,
            risk_level=risk_level,
            args_redacted=args_redacted,
            error_code=error_code.value if error_code else None,
            duration_ms=int((time.monotonic() - start) * 1000),
        )

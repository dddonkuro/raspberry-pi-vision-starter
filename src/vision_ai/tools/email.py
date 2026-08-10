"""Email tools (MAIL-001, 002, 004, 005).

MAIL-003 (summarize) deliberately has no tool of its own -- per TDD §14.2's
own worked example, summarizing retrieved messages is model work over
already-returned text, not a separate tool call.

Risk levels: search/read are LOW (read_only, SRS §10.2's `email.read LOW`).
draft is LOW/no-confirmation -- a Gmail draft has no external visibility
(nothing is sent, nothing anyone else can see), so it's the same tier as
reminder.create (Phase 2): a private, reversible note, not a communication.
send is MEDIUM/confirm-required, matching SRS §10.2's `email.send MEDIUM --
Confirm before sending` exactly, and only ever acts on an existing draft
(never a one-shot compose+send) -- see integrations/email_provider.py's
docstring for why.
"""
from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import TYPE_CHECKING, ClassVar

from pydantic import field_validator

from ..integrations.email_provider import (
    EmailAuthError,
    EmailDraft,
    EmailProviderError,
    EmailQuery,
    EmailRateLimitedError,
)
from .base import AssistantTool, ErrorCode, RiskLevel, ToolArgs, ToolMetadata, ToolResult

if TYPE_CHECKING:
    from ..integrations.email_provider import EmailMessage, EmailProvider, EmailSummary


def _validate_date(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"must be a date (YYYY-MM-DD): {exc}") from exc
    return value


async def _run_provider_call(coro):
    """Shared translation of provider exceptions -> ToolResult (ERR-002),
    mirroring tools/calendar.py's identically-shaped helper -- every email
    tool's execute() funnels its provider call through this."""
    try:
        return True, await coro
    except EmailAuthError as exc:
        return False, ToolResult(
            success=False,
            message="Email access needs to be re-authorized. Run the email setup command.",
            error=str(exc), error_code=ErrorCode.AUTH_EXPIRED,
        )
    except EmailRateLimitedError as exc:
        return False, ToolResult(
            success=False, message="Email is temporarily rate-limited; try again shortly.",
            error=str(exc), error_code=ErrorCode.RATE_LIMITED,
        )
    except EmailProviderError as exc:
        return False, ToolResult(
            success=False, message="Email request failed.", error=str(exc),
            error_code=ErrorCode.PROVIDER_ERROR,
        )


def _summary_to_dict(item: "EmailSummary") -> dict:
    return {
        "id": item.id, "thread_id": item.thread_id, "sender": item.sender,
        "subject": item.subject, "snippet": item.snippet, "date": item.date.isoformat(),
    }


def _message_to_dict(item: "EmailMessage") -> dict:
    return {
        "id": item.id, "thread_id": item.thread_id, "sender": item.sender,
        "to": list(item.to), "subject": item.subject, "date": item.date.isoformat(),
        "body_text": item.body_text,
    }


class SearchEmailArgs(ToolArgs):
    text: str | None = None
    sender: str | None = None
    subject: str | None = None
    after: str | None = None  # date, YYYY-MM-DD
    before: str | None = None  # date, YYYY-MM-DD
    labels: list[str] = []
    limit: int = 10

    @field_validator("after", "before")
    @classmethod
    def _check_dates(cls, value: str | None) -> str | None:
        return _validate_date(value)


class SearchEmailTool(AssistantTool):
    args_model = SearchEmailArgs

    def __init__(self, provider: "EmailProvider") -> None:
        self._provider = provider
        self.metadata = ToolMetadata(
            name="email.search",
            description=(
                "Search email by sender, subject, keywords, date range, or labels. "
                "Returns handles (id, sender, subject, snippet) -- use email.read to "
                "get a message's full body."
            ),
            category="email",
            read_only=True,
            requires_confirmation=False,
            permissions=("email.read",),
            risk_level=RiskLevel.LOW,
            timeout_s=15.0,
        )

    async def execute(
        self, text: str | None = None, sender: str | None = None, subject: str | None = None,
        after: str | None = None, before: str | None = None, labels: list[str] | None = None,
        limit: int = 10,
    ) -> ToolResult:
        query = EmailQuery(
            text=text, sender=sender, subject=subject,
            after=datetime.fromisoformat(after) if after else None,
            before=datetime.fromisoformat(before) if before else None,
            labels=tuple(labels or ()),
        )
        ok, result = await _run_provider_call(self._provider.search(query, limit))
        if not ok:
            return result
        messages = result
        data = [_summary_to_dict(m) for m in messages]
        message = (
            "No matching emails."
            if not messages
            else "; ".join(f"{m.sender}: {m.subject}" for m in messages)
        )
        return ToolResult(success=True, data={"messages": data}, message=message)


class ReadEmailArgs(ToolArgs):
    message_id: str


class ReadEmailTool(AssistantTool):
    args_model = ReadEmailArgs

    def __init__(self, provider: "EmailProvider") -> None:
        self._provider = provider
        self.metadata = ToolMetadata(
            name="email.read",
            description="Read the full content of a specific email by ID (from email.search results).",
            category="email",
            read_only=True,
            requires_confirmation=False,
            permissions=("email.read",),
            risk_level=RiskLevel.LOW,
            timeout_s=15.0,
        )

    async def execute(self, message_id: str) -> ToolResult:
        ok, result = await _run_provider_call(self._provider.get(message_id))
        if not ok:
            return result
        message = result
        return ToolResult(
            success=True, data=_message_to_dict(message),
            message=f"From {message.sender}, subject \"{message.subject}\": {message.body_text[:500]}",
        )


class DraftEmailArgs(ToolArgs):
    to: list[str]
    subject: str
    body: str
    in_reply_to: str | None = None

    # SEC-008: audit records should avoid storing full email content --
    # body is fingerprinted in the audit trail rather than stored verbatim.
    # This doesn't affect what the model sees (ToolResult.data, not args,
    # carries content back to the caller) -- only what's written to
    # tool_audit.
    sensitive_fields: ClassVar[frozenset[str]] = frozenset({"body"})


class DraftEmailTool(AssistantTool):
    args_model = DraftEmailArgs

    def __init__(self, provider: "EmailProvider") -> None:
        self._provider = provider
        self.metadata = ToolMetadata(
            name="email.draft",
            description=(
                "Create an email draft (optionally as a reply to an existing message, via "
                "in_reply_to) without sending it. Returns a draft_id for email.send."
            ),
            category="email",
            read_only=False,
            requires_confirmation=False,
            permissions=("email.write",),
            risk_level=RiskLevel.LOW,
            timeout_s=15.0,
        )

    async def execute(
        self, to: list[str], subject: str, body: str, in_reply_to: str | None = None
    ) -> ToolResult:
        draft = EmailDraft(to=tuple(to), subject=subject, body_text=body, in_reply_to=in_reply_to)
        ok, result = await _run_provider_call(self._provider.create_draft(draft))
        if not ok:
            return result
        ref = result
        return ToolResult(
            success=True,
            data={"draft_id": ref.draft_id, "message_id": ref.message_id},
            message=(
                f'Drafted an email to {", ".join(to)}, subject "{subject}". '
                "Say the word if you want me to send it."
            ),
        )


class SendEmailArgs(ToolArgs):
    draft_id: str


class SendEmailTool(AssistantTool):
    args_model = SendEmailArgs

    def __init__(self, provider: "EmailProvider") -> None:
        self._provider = provider
        self.metadata = ToolMetadata(
            name="email.send",
            description="Send a previously-created draft (see email.draft). Requires confirmation.",
            category="email",
            read_only=False,
            requires_confirmation=True,
            permissions=("email.send",),
            risk_level=RiskLevel.MEDIUM,
            timeout_s=15.0,
        )

    def confirmation_summary(self, *, draft_id: str) -> str:
        # No content to quote here (send only ever takes a draft_id, see
        # this module's docstring) -- the user already heard what's in the
        # draft when email.draft's own result message described it. This
        # mirrors calendar.cancel_event's confirmation_summary, which is
        # similarly content-free for the same reason.
        return "Send this drafted email? This can't be undone."

    async def execute(self, draft_id: str) -> ToolResult:
        ok, result = await _run_provider_call(
            self._provider.send_draft(draft_id, idempotency_key=str(uuid.uuid4()))
        )
        if not ok:
            return result
        receipt = result
        return ToolResult(
            success=True, data={"message_id": receipt.message_id, "thread_id": receipt.thread_id},
            message="Email sent.",
        )

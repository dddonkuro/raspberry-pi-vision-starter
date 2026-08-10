"""Email tools (MAIL-001, 002, 004, 005) through a real ToolRegistry/
ToolExecutor, using a fake EmailProvider -- the provider boundary itself is
covered by test_gmail_provider.py.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from vision_ai.agent.executor import ToolCallRequest, ToolExecutor
from vision_ai.integrations.email_provider import DraftRef, EmailDraft, EmailMessage, EmailQuery, EmailSummary, SendReceipt
from vision_ai.security.authorization import PolicySettings
from vision_ai.tools.base import ErrorCode
from vision_ai.tools.email import DraftEmailArgs, DraftEmailTool, ReadEmailTool, SearchEmailTool, SendEmailTool
from vision_ai.tools.registry import ToolRegistry


class FakeEmailProvider:
    def __init__(self) -> None:
        self.messages = {
            "m1": EmailMessage(
                id="m1", thread_id="t1", sender="alice@example.com", to=("me@example.com",),
                subject="Project update", date=datetime(2026, 8, 9, tzinfo=timezone.utc),
                body_text="Here's the update you asked for.",
            )
        }
        self.drafts: dict[str, EmailDraft] = {}
        self.sent: list[str] = []
        self._next_draft_id = 1

    async def search(self, query: EmailQuery, limit: int) -> list[EmailSummary]:
        return [
            EmailSummary(
                id=m.id, thread_id=m.thread_id, sender=m.sender, subject=m.subject,
                snippet=m.body_text[:50], date=m.date,
            )
            for m in self.messages.values()
        ]

    async def get(self, message_id: str) -> EmailMessage:
        return self.messages[message_id]

    async def create_draft(self, draft: EmailDraft) -> DraftRef:
        draft_id = f"draft{self._next_draft_id}"
        self._next_draft_id += 1
        self.drafts[draft_id] = draft
        return DraftRef(draft_id=draft_id, message_id=f"msg-{draft_id}")

    async def send_draft(self, draft_id: str, idempotency_key: str) -> SendReceipt:
        if draft_id not in self.drafts or draft_id in self.sent:
            raise KeyError(draft_id)
        self.sent.append(draft_id)
        return SendReceipt(message_id=f"sent-{draft_id}", thread_id="t1")


@pytest.fixture
def email_env(audit_writer, pending_store):
    provider = FakeEmailProvider()
    registry = ToolRegistry()
    registry.register(SearchEmailTool(provider))
    registry.register(ReadEmailTool(provider))
    registry.register(DraftEmailTool(provider))
    registry.register(SendEmailTool(provider))
    executor = ToolExecutor(registry, audit_writer, pending_store, PolicySettings())
    return executor, provider


# --- args validation ---------------------------------------------------

def test_draft_args_marks_body_sensitive() -> None:
    assert "body" in DraftEmailArgs.sensitive_fields
    assert "to" not in DraftEmailArgs.sensitive_fields
    assert "subject" not in DraftEmailArgs.sensitive_fields


# --- search / read: LOW, no confirmation -----------------------------------

@pytest.mark.asyncio
async def test_search_allows_without_confirmation(email_env, interactive_principal) -> None:
    executor, _ = email_env
    result = await executor.invoke(
        ToolCallRequest(tool_name="email.search", args={"sender": "alice@example.com"}, principal=interactive_principal)
    )
    assert result.success is True
    assert result.data["messages"][0]["subject"] == "Project update"


@pytest.mark.asyncio
async def test_read_returns_body(email_env, interactive_principal) -> None:
    executor, _ = email_env
    result = await executor.invoke(
        ToolCallRequest(tool_name="email.read", args={"message_id": "m1"}, principal=interactive_principal)
    )
    assert result.success is True
    assert "update you asked for" in result.data["body_text"]


@pytest.mark.asyncio
async def test_email_read_requires_scope(email_env) -> None:
    from vision_ai.security.authorization import Origin, Principal

    executor, _ = email_env
    no_scope = Principal(user_id="u", scopes=frozenset(), origin=Origin.USER_INTERACTIVE)
    result = await executor.invoke(
        ToolCallRequest(tool_name="email.read", args={"message_id": "m1"}, principal=no_scope)
    )
    assert result.success is False
    assert result.error_code is ErrorCode.PERMISSION_DENIED


# --- draft: LOW, no confirmation (unlike send) ------------------------------

@pytest.mark.asyncio
async def test_draft_does_not_require_confirmation(email_env, interactive_principal) -> None:
    executor, provider = email_env
    result = await executor.invoke(
        ToolCallRequest(
            tool_name="email.draft",
            args={"to": ["bob@example.com"], "subject": "Hi", "body": "Let's meet Tuesday."},
            principal=interactive_principal,
        )
    )
    assert result.success is True
    assert result.error_code is not ErrorCode.PENDING_CONFIRMATION
    assert len(provider.drafts) == 1


@pytest.mark.asyncio
async def test_draft_body_is_redacted_in_audit(email_env, interactive_principal, audit_writer) -> None:
    executor, _ = email_env
    await executor.invoke(
        ToolCallRequest(
            tool_name="email.draft",
            args={"to": ["bob@example.com"], "subject": "Hi", "body": "a very secret message body"},
            principal=interactive_principal,
        )
    )
    rows = audit_writer.query_recent(limit=5)
    draft_row = next(r for r in rows if r["tool_name"] == "email.draft")
    assert "a very secret message body" not in draft_row["args_redacted"]
    assert "bob@example.com" in draft_row["args_redacted"]  # recipient is NOT redacted


# --- send: MEDIUM, confirm-required -----------------------------------------

@pytest.mark.asyncio
async def test_send_requires_confirmation(email_env, interactive_principal) -> None:
    executor, provider = email_env
    draft_result = await executor.invoke(
        ToolCallRequest(
            tool_name="email.draft",
            args={"to": ["bob@example.com"], "subject": "Hi", "body": "text"},
            principal=interactive_principal,
        )
    )
    draft_id = draft_result.data["draft_id"]

    send_result = await executor.invoke(
        ToolCallRequest(tool_name="email.send", args={"draft_id": draft_id}, principal=interactive_principal)
    )
    assert send_result.success is False
    assert send_result.error_code is ErrorCode.PENDING_CONFIRMATION
    assert provider.sent == []


@pytest.mark.asyncio
async def test_send_after_confirmation_actually_sends(email_env, interactive_principal) -> None:
    executor, provider = email_env
    draft_result = await executor.invoke(
        ToolCallRequest(
            tool_name="email.draft",
            args={"to": ["bob@example.com"], "subject": "Hi", "body": "text"},
            principal=interactive_principal,
        )
    )
    draft_id = draft_result.data["draft_id"]

    pending = await executor.invoke(
        ToolCallRequest(tool_name="email.send", args={"draft_id": draft_id}, principal=interactive_principal)
    )
    result = await executor.redeem(pending.metadata["token"], interactive_principal)

    assert result.success is True
    assert provider.sent == [draft_id]


@pytest.mark.asyncio
async def test_send_declined_never_sends(email_env, interactive_principal) -> None:
    executor, provider = email_env
    draft_result = await executor.invoke(
        ToolCallRequest(
            tool_name="email.draft",
            args={"to": ["bob@example.com"], "subject": "Hi", "body": "text"},
            principal=interactive_principal,
        )
    )
    draft_id = draft_result.data["draft_id"]

    pending = await executor.invoke(
        ToolCallRequest(tool_name="email.send", args={"draft_id": draft_id}, principal=interactive_principal)
    )
    await executor.decline(pending.metadata["token"], interactive_principal)

    assert provider.sent == []


@pytest.mark.asyncio
async def test_send_twice_only_sends_once(email_env, interactive_principal) -> None:
    """The confirmation layer's redeem atomicity (Phase 3) is what makes
    this hold, same mechanism as calendar writes -- exercised again here
    because email.send is the highest-consequence tool built so far."""
    executor, provider = email_env
    draft_result = await executor.invoke(
        ToolCallRequest(
            tool_name="email.draft",
            args={"to": ["bob@example.com"], "subject": "Hi", "body": "text"},
            principal=interactive_principal,
        )
    )
    draft_id = draft_result.data["draft_id"]
    pending = await executor.invoke(
        ToolCallRequest(tool_name="email.send", args={"draft_id": draft_id}, principal=interactive_principal)
    )
    token = pending.metadata["token"]

    first = await executor.redeem(token, interactive_principal)
    second = await executor.redeem(token, interactive_principal)

    assert first.success is True
    assert second.success is False
    assert provider.sent == [draft_id]


@pytest.mark.asyncio
async def test_scheduled_origin_cannot_confirm_email_send(email_env) -> None:
    """AUTO-007: an unattended caller can never satisfy a confirmation."""
    from vision_ai.security.authorization import Origin, Principal

    executor, provider = email_env
    scheduled = Principal(user_id="local_user", scopes=frozenset({"email.send"}), origin=Origin.SCHEDULED)
    result = await executor.invoke(
        ToolCallRequest(tool_name="email.send", args={"draft_id": "draft1"}, principal=scheduled)
    )
    assert result.success is False
    assert result.error_code is ErrorCode.PERMISSION_DENIED
    assert provider.sent == []

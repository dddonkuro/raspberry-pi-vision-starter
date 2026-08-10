"""EmailProvider protocol + domain models (INT-001, MAIL-001..006, ARCH-005).

Domain models carry no Gmail-specific fields (TDD §12), so a future
Microsoft Graph implementation (MAIL-006/INT-003) is a new file
implementing this same protocol -- not an orchestration change.

``send`` deliberately only ever operates on an already-created draft (by
``draft_id``), matching TDD §12's protocol shape exactly
(``send(draft_id, idempotency_key)``) rather than a one-shot compose+send.
This isn't just protocol fidelity: it means nothing is ever sent without
first existing, inspectably, as a draft -- the confirmation summary shown
before sending can quote the draft's actual content, and MAIL-004
("create a draft without sending it") is a real, independently useful
step rather than an internal implementation detail.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol


@dataclass(frozen=True)
class EmailQuery:
    """Provider-agnostic search filters -- a Gmail implementation compiles
    these into Gmail's ``q=`` search syntax; a future Graph implementation
    would compile the same fields into an OData filter instead."""

    text: str | None = None
    sender: str | None = None
    subject: str | None = None
    after: datetime | None = None
    before: datetime | None = None
    labels: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class EmailSummary:
    id: str
    thread_id: str
    sender: str
    subject: str
    snippet: str
    date: datetime


@dataclass(frozen=True)
class EmailMessage:
    id: str
    thread_id: str
    sender: str
    to: tuple[str, ...]
    subject: str
    date: datetime
    body_text: str


@dataclass(frozen=True)
class EmailDraft:
    to: tuple[str, ...]
    subject: str
    body_text: str
    in_reply_to: str | None = None  # message_id being replied to, for threading


@dataclass(frozen=True)
class DraftRef:
    draft_id: str
    message_id: str


@dataclass(frozen=True)
class SendReceipt:
    message_id: str
    thread_id: str


class EmailAuthError(Exception):
    """Auth expired/revoked/never granted (ERR-003) -- mapped to
    ``ErrorCode.AUTH_EXPIRED`` at the tool boundary."""


class EmailProviderError(Exception):
    """Any other provider-side failure -- mapped to
    ``ErrorCode.PROVIDER_ERROR`` (ERR-002)."""


class EmailRateLimitedError(EmailProviderError):
    """Maps to ``ErrorCode.RATE_LIMITED`` (TDD Table 5: reads may retry
    with bounded backoff; a generic provider error should not)."""


class EmailProvider(Protocol):
    async def search(self, query: EmailQuery, limit: int) -> list[EmailSummary]: ...

    async def get(self, message_id: str) -> EmailMessage: ...

    async def create_draft(self, draft: EmailDraft) -> DraftRef: ...

    async def send_draft(self, draft_id: str, idempotency_key: str) -> SendReceipt: ...

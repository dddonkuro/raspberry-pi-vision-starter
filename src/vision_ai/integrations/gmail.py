"""Gmail provider (INT-001) -- implements ``EmailProvider`` via plain REST
calls over a shared ``httpx.AsyncClient`` (TDD Table 1), the same pattern
``google_calendar.py`` already established: no ``google-api-python-client``,
just HTTP + stdlib ``email`` for MIME building/parsing (CA-005).

Reuses ``integrations/oauth.py``'s ``TokenStore`` under a separate
``PROVIDER_KEY`` ("gmail", vs. "google_calendar") -- one Google OAuth
client (``GOOGLE_CLIENT_ID``/``SECRET``) can back multiple independent
authorization grants with different scopes; each is its own row in
``oauth_token`` (``provider`` is that table's primary key, per TDD Listing
5), requiring its own one-time ``email-auth`` setup even though the OAuth
client credentials are shared with Calendar's ``calendar-auth``.
"""
from __future__ import annotations

import base64
import logging
from datetime import datetime, timezone
from email.message import EmailMessage as MimeMessage
from email.utils import getaddresses, parsedate_to_datetime
from typing import Any

import httpx

from .email_provider import (
    DraftRef,
    EmailAuthError,
    EmailDraft,
    EmailMessage,
    EmailProviderError,
    EmailQuery,
    EmailRateLimitedError,
    EmailSummary,
    SendReceipt,
)
from .oauth import TokenStore

LOGGER = logging.getLogger(__name__)

_API_BASE = "https://gmail.googleapis.com/gmail/v1/users/me"
# Same Google-account-wide OAuth endpoint google_calendar.py uses -- not
# duplicated as a shared constant across the two files because each
# provider module should be readable/greppable on its own without needing
# to know that detail lives elsewhere.
TOKEN_URL = "https://oauth2.googleapis.com/token"
DEVICE_CODE_URL = "https://oauth2.googleapis.com/device/code"
# gmail.compose already covers create/read/update/delete drafts AND
# sending them -- a separate gmail.send scope isn't needed on top of it.
SCOPE = "https://www.googleapis.com/auth/gmail.readonly https://www.googleapis.com/auth/gmail.compose"
PROVIDER_KEY = "gmail"


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii")


def _header(headers: list[dict[str, str]], name: str) -> str:
    for h in headers:
        if h.get("name", "").lower() == name.lower():
            return h.get("value", "")
    return ""


def _extract_body_text(payload: dict[str, Any]) -> str:
    """Walk a Gmail message payload for the first text/plain part, falling
    back to a crude tag-strip of text/html if that's all there is. Not a
    full HTML parser (CA-005 -- not justified for a fallback path) --
    good enough for the model to read/summarize, not for perfect rendering.
    """
    mime_type = payload.get("mimeType", "")
    body_data = payload.get("body", {}).get("data")

    if mime_type == "text/plain" and body_data:
        return _b64url_decode(body_data).decode("utf-8", errors="replace")

    parts = payload.get("parts", [])
    for part in parts:
        if part.get("mimeType") == "text/plain":
            data = part.get("body", {}).get("data")
            if data:
                return _b64url_decode(data).decode("utf-8", errors="replace")

    for part in parts:
        if part.get("mimeType") == "text/html":
            data = part.get("body", {}).get("data")
            if data:
                html = _b64url_decode(data).decode("utf-8", errors="replace")
                return _strip_html(html)

    # Multipart/alternative or multipart/mixed nested another level deep.
    for part in parts:
        nested = _extract_body_text(part)
        if nested:
            return nested

    if mime_type == "text/html" and body_data:
        return _strip_html(_b64url_decode(body_data).decode("utf-8", errors="replace"))

    return ""


def _strip_html(html: str) -> str:
    import re

    text = re.sub(r"<[^>]+>", " ", html)
    return re.sub(r"\s+", " ", text).strip()


def _build_query_string(query: EmailQuery) -> str:
    """Compiles the provider-agnostic EmailQuery into Gmail's ``q=`` search
    syntax. A future Microsoft Graph provider would compile the same
    EmailQuery fields into an OData filter instead (INT-003) -- nothing
    about EmailQuery itself is Gmail-specific."""
    clauses: list[str] = []
    if query.sender:
        clauses.append(f"from:{query.sender}")
    if query.subject:
        clauses.append(f"subject:{query.subject}")
    if query.after:
        clauses.append(f"after:{query.after.strftime('%Y/%m/%d')}")
    if query.before:
        clauses.append(f"before:{query.before.strftime('%Y/%m/%d')}")
    for label in query.labels:
        clauses.append(f"label:{label}")
    if query.text:
        clauses.append(query.text)
    return " ".join(clauses)


class GmailProvider:
    def __init__(self, client: httpx.AsyncClient, token_store: TokenStore, client_id: str, client_secret: str) -> None:
        self._client = client
        self._token_store = token_store
        self._client_id = client_id
        self._client_secret = client_secret

    async def _access_token(self) -> str:
        return await self._token_store.get_access_token(
            self._client, provider=PROVIDER_KEY, token_url=TOKEN_URL,
            client_id=self._client_id, client_secret=self._client_secret,
        )

    async def _request(
        self, method: str, path: str, *, ignore_statuses: frozenset[int] = frozenset(), **kwargs: Any
    ) -> httpx.Response:
        token = await self._access_token()
        headers = {"Authorization": f"Bearer {token}", **kwargs.pop("headers", {})}
        try:
            response = await self._client.request(
                method, f"{_API_BASE}{path}", headers=headers, timeout=20.0, **kwargs
            )
        except httpx.HTTPError as exc:
            raise EmailProviderError(f"Gmail request failed: {exc}") from exc

        if response.status_code in ignore_statuses:
            return response
        if response.status_code == 401:
            raise EmailAuthError("Gmail rejected the access token.")
        if response.status_code == 429:
            raise EmailRateLimitedError("Gmail API rate limit exceeded.")
        if response.status_code >= 400:
            raise EmailProviderError(f"Gmail API error {response.status_code}: {response.text[:300]}")
        return response

    async def search(self, query: EmailQuery, limit: int) -> list[EmailSummary]:
        q = _build_query_string(query)
        response = await self._request(
            "GET", "/messages", params={"q": q, "maxResults": limit} if q else {"maxResults": limit}
        )
        refs = response.json().get("messages", [])

        summaries: list[EmailSummary] = []
        for ref in refs:
            detail = await self._request(
                "GET", f"/messages/{ref['id']}",
                params={
                    "format": "metadata",
                    "metadataHeaders": ["From", "Subject", "Date"],
                },
            )
            body = detail.json()
            headers = body.get("payload", {}).get("headers", [])
            summaries.append(EmailSummary(
                id=body["id"],
                thread_id=body["threadId"],
                sender=_header(headers, "From"),
                subject=_header(headers, "Subject"),
                snippet=body.get("snippet", ""),
                date=_parse_date(_header(headers, "Date")),
            ))
        return summaries

    async def get(self, message_id: str) -> EmailMessage:
        response = await self._request("GET", f"/messages/{message_id}", params={"format": "full"})
        body = response.json()
        headers = body.get("payload", {}).get("headers", [])
        to_header = _header(headers, "To")
        return EmailMessage(
            id=body["id"],
            thread_id=body["threadId"],
            sender=_header(headers, "From"),
            to=tuple(addr for _, addr in getaddresses([to_header]) if addr),
            subject=_header(headers, "Subject"),
            date=_parse_date(_header(headers, "Date")),
            body_text=_extract_body_text(body.get("payload", {})),
        )

    async def create_draft(self, draft: EmailDraft) -> DraftRef:
        mime = MimeMessage()
        mime["To"] = ", ".join(draft.to)
        mime["Subject"] = draft.subject

        # draft.in_reply_to is a Gmail message id (the same `id` our own
        # EmailMessage/EmailSummary expose) -- distinct from both Gmail's
        # threadId (needed so the reply files into the same conversation
        # in the UI) and the RFC-822 Message-ID header (needed for
        # In-Reply-To/References so *other* mail clients thread it too).
        # Neither is derivable from the message id alone, so replying costs
        # one extra metadata-only lookup.
        thread_id: str | None = None
        if draft.in_reply_to:
            original = await self._request(
                "GET", f"/messages/{draft.in_reply_to}",
                params={"format": "metadata", "metadataHeaders": ["Message-ID"]},
            )
            original_body = original.json()
            thread_id = original_body.get("threadId")
            message_id_header = _header(original_body.get("payload", {}).get("headers", []), "Message-ID")
            if message_id_header:
                mime["In-Reply-To"] = message_id_header
                mime["References"] = message_id_header

        mime.set_content(draft.body_text)

        raw = _b64url_encode(mime.as_bytes())
        body: dict[str, Any] = {"message": {"raw": raw}}
        if thread_id:
            body["message"]["threadId"] = thread_id

        response = await self._request("POST", "/drafts", json=body)
        result = response.json()
        return DraftRef(draft_id=result["id"], message_id=result["message"]["id"])

    async def send_draft(self, draft_id: str, idempotency_key: str) -> SendReceipt:
        # Gmail's API has no idempotency-key parameter -- unlike some
        # providers, it doesn't need one: drafts.send both sends AND
        # deletes the draft it operated on, so a second call with the same
        # draft_id 404s (the draft no longer exists) rather than sending a
        # duplicate. idempotency_key is accepted for EmailProvider protocol
        # conformance (a future provider might use it) but unused here --
        # see ERR-005: this is the "provider-supported idempotency" case,
        # not the "local execution guard" fallback case.
        response = await self._request("POST", "/drafts/send", json={"id": draft_id})
        result = response.json()
        return SendReceipt(message_id=result["id"], thread_id=result["threadId"])


def _parse_date(value: str) -> datetime:
    if not value:
        return datetime.now(timezone.utc)
    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return datetime.now(timezone.utc)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed

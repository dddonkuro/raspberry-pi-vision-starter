"""GmailProvider against a fake HTTP transport (TEST-001, NFR-007) -- no
live Google credentials or network calls anywhere here.
"""
from __future__ import annotations

import asyncio
import base64
import json

import httpx
import pytest
from cryptography.fernet import Fernet

from vision_ai.integrations.email_provider import (
    EmailAuthError,
    EmailDraft,
    EmailProviderError,
    EmailQuery,
    EmailRateLimitedError,
)
from vision_ai.integrations.gmail import GmailProvider
from vision_ai.integrations.oauth import TokenStore


def _b64(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode("utf-8")).decode("ascii")


def _provider(tmp_path, handler) -> GmailProvider:
    token_store = TokenStore(tmp_path, Fernet.generate_key())
    token_store.save(
        provider="gmail", account=None, scopes="gmail",
        access_token="valid-token", refresh_token="refresh", expires_in_s=3600,
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return GmailProvider(client, token_store, "cid", "secret")


# --- search -----------------------------------------------------------

def test_search_lists_then_fetches_metadata(tmp_path) -> None:
    seen_q = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/messages"):
            assert "Bearer valid-token" == request.headers["authorization"]
            seen_q.append(dict(request.url.params).get("q"))
            return httpx.Response(200, json={"messages": [{"id": "m1", "threadId": "t1"}]})
        assert request.url.path.endswith("/messages/m1")
        return httpx.Response(200, json={
            "id": "m1", "threadId": "t1", "snippet": "Hi there",
            "payload": {"headers": [
                {"name": "From", "value": "Alice <alice@example.com>"},
                {"name": "Subject", "value": "Hello"},
                {"name": "Date", "value": "Mon, 10 Aug 2026 09:00:00 -0400"},
            ]},
        })

    async def _run():
        provider = _provider(tmp_path, handler)
        return await provider.search(EmailQuery(sender="alice@example.com"), limit=10)

    results = asyncio.run(_run())
    assert len(results) == 1
    assert results[0].sender == "Alice <alice@example.com>"
    assert results[0].subject == "Hello"
    assert results[0].snippet == "Hi there"
    assert seen_q == ["from:alice@example.com"]


def test_search_query_string_combines_filters(tmp_path) -> None:
    from datetime import datetime, timezone

    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/messages"):
            seen["q"] = dict(request.url.params).get("q")
            return httpx.Response(200, json={"messages": []})
        raise AssertionError("should not fetch details for zero results")

    async def _run():
        provider = _provider(tmp_path, handler)
        query = EmailQuery(
            sender="bob@example.com", subject="invoice",
            after=datetime(2026, 1, 1, tzinfo=timezone.utc), labels=("important",),
        )
        return await provider.search(query, limit=5)

    results = asyncio.run(_run())
    assert results == []
    assert "from:bob@example.com" in seen["q"]
    assert "subject:invoice" in seen["q"]
    assert "after:2026/01/01" in seen["q"]
    assert "label:important" in seen["q"]


def test_search_empty_query_still_returns_recent(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "q" not in dict(request.url.params)
        return httpx.Response(200, json={"messages": []})

    async def _run():
        provider = _provider(tmp_path, handler)
        return await provider.search(EmailQuery(), limit=5)

    assert asyncio.run(_run()) == []


# --- get (read) ---------------------------------------------------------

def test_get_extracts_plain_text_body(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "id": "m1", "threadId": "t1",
            "payload": {
                "mimeType": "text/plain",
                "headers": [
                    {"name": "From", "value": "alice@example.com"},
                    {"name": "To", "value": "me@example.com"},
                    {"name": "Subject", "value": "Hi"},
                    {"name": "Date", "value": "Mon, 10 Aug 2026 09:00:00 -0400"},
                ],
                "body": {"data": _b64("Plain text body.")},
            },
        })

    async def _run():
        provider = _provider(tmp_path, handler)
        return await provider.get("m1")

    message = asyncio.run(_run())
    assert message.body_text == "Plain text body."
    assert message.to == ("me@example.com",)


def test_get_extracts_plain_text_from_multipart(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "id": "m1", "threadId": "t1",
            "payload": {
                "mimeType": "multipart/alternative",
                "headers": [{"name": "From", "value": "a@example.com"}, {"name": "To", "value": ""}],
                "parts": [
                    {"mimeType": "text/html", "body": {"data": _b64("<p>Hi <b>there</b></p>")}},
                    {"mimeType": "text/plain", "body": {"data": _b64("Hi there (plain)")}},
                ],
            },
        })

    async def _run():
        provider = _provider(tmp_path, handler)
        return await provider.get("m1")

    message = asyncio.run(_run())
    assert message.body_text == "Hi there (plain)"


def test_get_falls_back_to_html_when_no_plain_part(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "id": "m1", "threadId": "t1",
            "payload": {
                "mimeType": "multipart/alternative",
                "headers": [{"name": "From", "value": "a@example.com"}, {"name": "To", "value": ""}],
                "parts": [
                    {"mimeType": "text/html", "body": {"data": _b64("<p>Only <b>HTML</b> here</p>")}},
                ],
            },
        })

    async def _run():
        provider = _provider(tmp_path, handler)
        return await provider.get("m1")

    message = asyncio.run(_run())
    assert "Only HTML here" in message.body_text
    assert "<p>" not in message.body_text


# --- create_draft ---------------------------------------------------------

def test_create_draft_builds_mime_message(tmp_path) -> None:
    sent = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent["body"] = json.loads(request.content)
        return httpx.Response(200, json={"id": "d1", "message": {"id": "m2"}})

    async def _run():
        provider = _provider(tmp_path, handler)
        draft = EmailDraft(to=("bob@example.com",), subject="Re: Hi", body_text="Sounds good.")
        return await provider.create_draft(draft)

    ref = asyncio.run(_run())
    assert ref.draft_id == "d1"
    assert ref.message_id == "m2"
    raw = base64.urlsafe_b64decode(sent["body"]["message"]["raw"] + "==").decode("utf-8")
    assert "To: bob@example.com" in raw
    assert "Subject: Re: Hi" in raw
    assert "Sounds good." in raw


def test_create_draft_reply_sets_thread_and_reply_headers(tmp_path) -> None:
    requests_seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(request)
        if request.url.path.endswith("/messages/original-id"):
            return httpx.Response(200, json={
                "id": "original-id", "threadId": "thread-42",
                "payload": {"headers": [{"name": "Message-ID", "value": "<abc@mail.gmail.com>"}]},
            })
        return httpx.Response(200, json={"id": "d1", "message": {"id": "m2"}})

    async def _run():
        provider = _provider(tmp_path, handler)
        draft = EmailDraft(
            to=("bob@example.com",), subject="Re: Hi", body_text="Sounds good.",
            in_reply_to="original-id",
        )
        return await provider.create_draft(draft)

    asyncio.run(_run())
    create_request = requests_seen[-1]
    body = json.loads(create_request.content)
    assert body["message"]["threadId"] == "thread-42"
    raw = base64.urlsafe_b64decode(body["message"]["raw"] + "==").decode("utf-8")
    assert "In-Reply-To: <abc@mail.gmail.com>" in raw


# --- send_draft ---------------------------------------------------------

def test_send_draft(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content) == {"id": "d1"}
        return httpx.Response(200, json={"id": "m3", "threadId": "t3"})

    async def _run():
        provider = _provider(tmp_path, handler)
        return await provider.send_draft("d1", idempotency_key="ignored-by-gmail")

    receipt = asyncio.run(_run())
    assert receipt.message_id == "m3"
    assert receipt.thread_id == "t3"


def test_send_draft_already_sent_404s_not_double_sends(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "not found"})

    async def _run():
        provider = _provider(tmp_path, handler)
        await provider.send_draft("already-sent", idempotency_key="x")

    with pytest.raises(EmailProviderError):
        asyncio.run(_run())


# --- error mapping ---------------------------------------------------------

def test_401_raises_email_auth_error(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401)

    async def _run():
        provider = _provider(tmp_path, handler)
        await provider.search(EmailQuery(), limit=5)

    with pytest.raises(EmailAuthError):
        asyncio.run(_run())


def test_429_raises_rate_limited(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429)

    async def _run():
        provider = _provider(tmp_path, handler)
        await provider.search(EmailQuery(), limit=5)

    with pytest.raises(EmailRateLimitedError):
        asyncio.run(_run())

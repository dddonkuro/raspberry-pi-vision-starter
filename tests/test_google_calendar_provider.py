"""GoogleCalendarProvider against a fake HTTP transport (TEST-001,
NFR-007) -- no live Google credentials or network calls anywhere here.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone

import httpx
import pytest
from cryptography.fernet import Fernet

from vision_ai.integrations.calendar_provider import (
    CalendarAuthError,
    CalendarProviderError,
    CalendarRateLimitedError,
    EventDraft,
    EventPatch,
    TimeWindow,
)
from vision_ai.integrations.google_calendar import GoogleCalendarProvider
from vision_ai.integrations.oauth import TokenStore

WINDOW = TimeWindow(
    start=datetime(2026, 8, 10, 0, 0, tzinfo=timezone.utc),
    end=datetime(2026, 8, 11, 0, 0, tzinfo=timezone.utc),
)


def _provider(tmp_path, handler) -> GoogleCalendarProvider:
    token_store = TokenStore(tmp_path, Fernet.generate_key())
    token_store.save(
        provider="google_calendar", account=None, scopes="calendar",
        access_token="valid-token", refresh_token="refresh", expires_in_s=3600,
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return GoogleCalendarProvider(client, token_store, "cid", "secret")


def _event_json(event_id: str = "evt1", title: str = "Standup") -> dict:
    return {
        "id": event_id,
        "summary": title,
        "start": {"dateTime": "2026-08-10T09:00:00-04:00"},
        "end": {"dateTime": "2026-08-10T09:30:00-04:00"},
        "location": "Room A",
        "attendees": [{"email": "a@example.com"}],
    }


def test_list_events(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "Bearer valid-token" == request.headers["authorization"]
        assert "/calendars/primary/events" in str(request.url)
        return httpx.Response(200, json={"items": [_event_json()]})

    async def _run():
        provider = _provider(tmp_path, handler)
        return await provider.list_events(WINDOW)

    events = asyncio.run(_run())
    assert len(events) == 1
    assert events[0].title == "Standup"
    assert events[0].location == "Room A"
    assert events[0].attendees == ("a@example.com",)


def test_find_events_includes_query_param(tmp_path) -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["q"] = dict(request.url.params).get("q")
        return httpx.Response(200, json={"items": []})

    async def _run():
        provider = _provider(tmp_path, handler)
        return await provider.find_events("dentist", WINDOW)

    events = asyncio.run(_run())
    assert events == []
    assert seen["q"] == "dentist"


def test_free_busy(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "/freeBusy" in str(request.url)
        return httpx.Response(200, json={
            "calendars": {"primary": {"busy": [
                {"start": "2026-08-10T09:00:00+00:00", "end": "2026-08-10T10:00:00+00:00"}
            ]}}
        })

    async def _run():
        provider = _provider(tmp_path, handler)
        return await provider.free_busy(WINDOW)

    busy = asyncio.run(_run())
    assert len(busy) == 1
    assert busy[0].start.hour == 9


def test_create_event(tmp_path) -> None:
    sent = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent["body"] = json.loads(request.content)
        return httpx.Response(200, json=_event_json())

    async def _run():
        provider = _provider(tmp_path, handler)
        draft = EventDraft(
            title="Standup",
            start=datetime(2026, 8, 10, 9, 0, tzinfo=timezone.utc),
            end=datetime(2026, 8, 10, 9, 30, tzinfo=timezone.utc),
            attendees=("a@example.com",),
        )
        return await provider.create_event(draft)

    event = asyncio.run(_run())
    assert event.title == "Standup"
    assert sent["body"]["summary"] == "Standup"
    assert sent["body"]["attendees"] == [{"email": "a@example.com"}]


def test_update_event_only_sends_changed_fields(tmp_path) -> None:
    sent = {}

    def handler(request: httpx.Request) -> httpx.Response:
        sent["body"] = json.loads(request.content)
        return httpx.Response(200, json=_event_json(title="Renamed"))

    async def _run():
        provider = _provider(tmp_path, handler)
        return await provider.update_event("evt1", EventPatch(title="Renamed"))

    event = asyncio.run(_run())
    assert event.title == "Renamed"
    assert sent["body"] == {"summary": "Renamed"}


def test_update_event_not_found_returns_none(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "not found"})

    async def _run():
        provider = _provider(tmp_path, handler)
        return await provider.update_event("missing", EventPatch(title="x"))

    assert asyncio.run(_run()) is None


def test_cancel_event_success(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "DELETE"
        return httpx.Response(204)

    async def _run():
        provider = _provider(tmp_path, handler)
        return await provider.cancel_event("evt1")

    assert asyncio.run(_run()) is True


def test_cancel_event_not_found_returns_false(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    async def _run():
        provider = _provider(tmp_path, handler)
        return await provider.cancel_event("missing")

    assert asyncio.run(_run()) is False


def test_401_raises_calendar_auth_error(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "unauthorized"})

    async def _run():
        provider = _provider(tmp_path, handler)
        await provider.list_events(WINDOW)

    with pytest.raises(CalendarAuthError):
        asyncio.run(_run())


def test_429_raises_rate_limited_error(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429)

    async def _run():
        provider = _provider(tmp_path, handler)
        await provider.list_events(WINDOW)

    with pytest.raises(CalendarRateLimitedError):
        asyncio.run(_run())


def test_500_raises_generic_provider_error(tmp_path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    async def _run():
        provider = _provider(tmp_path, handler)
        await provider.list_events(WINDOW)

    with pytest.raises(CalendarProviderError):
        asyncio.run(_run())

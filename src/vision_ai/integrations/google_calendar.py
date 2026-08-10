"""Google Calendar provider (INT-002) -- implements ``CalendarProvider`` via
plain REST calls over a shared ``httpx.AsyncClient`` (TDD Table 1), not the
official ``google-api-python-client``/``google-auth`` stack. That stack
pulls in ~10 transitive dependencies (httplib2, google-api-core,
uritemplate, protobuf, ...) for what is, underneath, a small set of plain
OAuth2 + REST calls -- not justified by CA-005 for three list/search
endpoints and CRUD on one resource type.
"""
from __future__ import annotations

import logging
from datetime import date, datetime, timezone
from typing import Any

import httpx

from .calendar_provider import (
    BusyBlock,
    CalendarAuthError,
    CalendarEvent,
    CalendarProviderError,
    CalendarRateLimitedError,
    EventDraft,
    EventPatch,
    TimeWindow,
)
from .oauth import TokenStore

LOGGER = logging.getLogger(__name__)

_API_BASE = "https://www.googleapis.com/calendar/v3"
TOKEN_URL = "https://oauth2.googleapis.com/token"
DEVICE_CODE_URL = "https://oauth2.googleapis.com/device/code"
SCOPE = "https://www.googleapis.com/auth/calendar"
PROVIDER_KEY = "google_calendar"


def _parse_datetime(node: dict[str, Any]) -> datetime:
    if "dateTime" in node:
        return datetime.fromisoformat(node["dateTime"])
    # All-day event: only a "date" (YYYY-MM-DD) is present.
    return datetime.combine(date.fromisoformat(node["date"]), datetime.min.time(), tzinfo=timezone.utc)


def _format_datetime(value: datetime) -> dict[str, str]:
    if value.tzinfo is None:
        raise ValueError("Calendar datetimes must be timezone-aware.")
    return {"dateTime": value.isoformat()}


def _event_from_json(body: dict[str, Any]) -> CalendarEvent:
    return CalendarEvent(
        id=body["id"],
        title=body.get("summary", "(no title)"),
        start=_parse_datetime(body["start"]),
        end=_parse_datetime(body["end"]),
        location=body.get("location"),
        description=body.get("description"),
        attendees=tuple(a["email"] for a in body.get("attendees", []) if "email" in a),
    )


class GoogleCalendarProvider:
    """Implements ``CalendarProvider``. All calls act on the user's
    ``primary`` calendar -- multi-calendar selection isn't part of CAL-001..
    007's scope."""

    def __init__(self, client: httpx.AsyncClient, token_store: TokenStore, client_id: str, client_secret: str) -> None:
        self._client = client
        self._token_store = token_store
        self._client_id = client_id
        self._client_secret = client_secret

    async def _access_token(self) -> str:
        return await self._token_store.get_access_token(
            self._client,
            provider=PROVIDER_KEY,
            token_url=TOKEN_URL,
            client_id=self._client_id,
            client_secret=self._client_secret,
        )

    async def _request(
        self, method: str, path: str, *, ignore_statuses: frozenset[int] = frozenset(), **kwargs: Any
    ) -> httpx.Response:
        """*ignore_statuses* lets a caller treat a specific status (e.g. 404
        on an update/cancel of an already-gone event) as a normal result to
        inspect, rather than an exception -- everything else still raises.
        """
        token = await self._access_token()
        headers = {"Authorization": f"Bearer {token}", **kwargs.pop("headers", {})}
        try:
            response = await self._client.request(
                method, f"{_API_BASE}{path}", headers=headers, timeout=20.0, **kwargs
            )
        except httpx.HTTPError as exc:
            raise CalendarProviderError(f"Calendar request failed: {exc}") from exc

        if response.status_code in ignore_statuses:
            return response
        if response.status_code == 401:
            raise CalendarAuthError("Google rejected the calendar access token.")
        if response.status_code == 429:
            raise CalendarRateLimitedError("Calendar API rate limit exceeded.")
        if response.status_code >= 400:
            raise CalendarProviderError(
                f"Calendar API error {response.status_code}: {response.text[:300]}"
            )
        return response

    async def list_events(self, window: TimeWindow) -> list[CalendarEvent]:
        response = await self._request(
            "GET", "/calendars/primary/events",
            params={
                "timeMin": window.start.isoformat(),
                "timeMax": window.end.isoformat(),
                "singleEvents": "true",
                "orderBy": "startTime",
            },
        )
        return [_event_from_json(item) for item in response.json().get("items", [])]

    async def find_events(self, query: str, window: TimeWindow) -> list[CalendarEvent]:
        response = await self._request(
            "GET", "/calendars/primary/events",
            params={
                "timeMin": window.start.isoformat(),
                "timeMax": window.end.isoformat(),
                "singleEvents": "true",
                "orderBy": "startTime",
                "q": query,
            },
        )
        return [_event_from_json(item) for item in response.json().get("items", [])]

    async def free_busy(self, window: TimeWindow) -> list[BusyBlock]:
        response = await self._request(
            "POST", "/freeBusy",
            json={
                "timeMin": window.start.isoformat(),
                "timeMax": window.end.isoformat(),
                "items": [{"id": "primary"}],
            },
        )
        busy = response.json().get("calendars", {}).get("primary", {}).get("busy", [])
        return [
            BusyBlock(
                start=datetime.fromisoformat(block["start"]),
                end=datetime.fromisoformat(block["end"]),
            )
            for block in busy
        ]

    async def create_event(self, draft: EventDraft) -> CalendarEvent:
        body: dict[str, Any] = {
            "summary": draft.title,
            "start": _format_datetime(draft.start),
            "end": _format_datetime(draft.end),
        }
        if draft.location:
            body["location"] = draft.location
        if draft.description:
            body["description"] = draft.description
        if draft.attendees:
            body["attendees"] = [{"email": email} for email in draft.attendees]

        response = await self._request("POST", "/calendars/primary/events", json=body)
        return _event_from_json(response.json())

    async def update_event(self, event_id: str, patch: EventPatch) -> CalendarEvent | None:
        body: dict[str, Any] = {}
        if patch.title is not None:
            body["summary"] = patch.title
        if patch.start is not None:
            body["start"] = _format_datetime(patch.start)
        if patch.end is not None:
            body["end"] = _format_datetime(patch.end)
        if patch.location is not None:
            body["location"] = patch.location
        if patch.description is not None:
            body["description"] = patch.description

        if not body:
            return None

        response = await self._request(
            "PATCH", f"/calendars/primary/events/{event_id}", json=body,
            ignore_statuses=frozenset({404}),
        )
        if response.status_code == 404:
            return None
        return _event_from_json(response.json())

    async def cancel_event(self, event_id: str) -> bool:
        response = await self._request(
            "DELETE", f"/calendars/primary/events/{event_id}",
            ignore_statuses=frozenset({404}),
        )
        return response.status_code != 404

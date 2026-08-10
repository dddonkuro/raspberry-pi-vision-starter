"""TokenStore (INT-005, SEC-002, ERR-003) -- encryption round-trip,
refresh-behind-lock, and the NEEDS_REAUTH transition, all against a fake
HTTP transport (``httpx.MockTransport``) so no real network call or live
Google credential is ever needed (TEST-001, NFR-007).
"""
from __future__ import annotations

import asyncio

import httpx
import pytest
from cryptography.fernet import Fernet

from vision_ai.integrations.calendar_provider import CalendarAuthError, CalendarProviderError
from vision_ai.integrations.oauth import (
    DeviceFlowDenied,
    DeviceFlowPending,
    TokenState,
    TokenStore,
    poll_device_token,
    request_device_code,
)

TOKEN_URL = "https://oauth2.example/token"
DEVICE_CODE_URL = "https://oauth2.example/device/code"


@pytest.fixture
def key() -> bytes:
    return Fernet.generate_key()


def _store(tmp_path, key: bytes) -> TokenStore:
    return TokenStore(tmp_path, key)


# --- encryption round-trip ------------------------------------------------

def test_save_and_decrypt_round_trip(tmp_path, key) -> None:
    store = _store(tmp_path, key)
    store.save(
        provider="google_calendar", account="me@example.com", scopes="calendar",
        access_token="access-123", refresh_token="refresh-456", expires_in_s=3600,
    )
    conn = store._connection()
    row = conn.execute("SELECT * FROM oauth_token WHERE provider = ?", ("google_calendar",)).fetchone()
    assert row["access_ct"] != b"access-123"  # not stored in plaintext (SEC-002)
    assert store._decrypt(row["access_ct"]) == "access-123"
    assert store._decrypt(row["refresh_ct"]) == "refresh-456"
    assert store.state("google_calendar") is TokenState.ACTIVE


def test_wrong_key_cannot_decrypt(tmp_path, key) -> None:
    store1 = _store(tmp_path, key)
    store1.save(
        provider="google_calendar", account=None, scopes="calendar",
        access_token="access-123", refresh_token="refresh-456", expires_in_s=3600,
    )
    wrong_key = Fernet.generate_key()
    store2 = TokenStore(tmp_path, wrong_key)

    async def _try() -> None:
        async with httpx.AsyncClient() as client:
            with pytest.raises(CalendarAuthError):
                await store2.get_access_token(
                    client, provider="google_calendar", token_url=TOKEN_URL,
                    client_id="cid", client_secret="secret",
                )

    asyncio.run(_try())


# --- get_access_token: cached vs. refresh ---------------------------------

def test_returns_cached_token_without_refreshing_when_not_expired(tmp_path, key) -> None:
    store = _store(tmp_path, key)
    store.save(
        provider="google_calendar", account=None, scopes="calendar",
        access_token="still-valid", refresh_token="refresh-1", expires_in_s=3600,
    )

    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        raise AssertionError("token endpoint should not be called for a non-expired token")

    async def _run() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await store.get_access_token(
                client, provider="google_calendar", token_url=TOKEN_URL,
                client_id="cid", client_secret="secret",
            )

    token = asyncio.run(_run())
    assert token == "still-valid"
    assert calls == []


def test_refreshes_when_expired(tmp_path, key) -> None:
    store = _store(tmp_path, key)
    store.save(
        provider="google_calendar", account=None, scopes="calendar",
        access_token="stale", refresh_token="refresh-1", expires_in_s=-10,  # already expired
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert "refresh_token=refresh-1" in request.content.decode()
        return httpx.Response(200, json={"access_token": "fresh-token", "expires_in": 3600})

    async def _run() -> str:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await store.get_access_token(
                client, provider="google_calendar", token_url=TOKEN_URL,
                client_id="cid", client_secret="secret",
            )

    token = asyncio.run(_run())
    assert token == "fresh-token"
    row = store._connection().execute(
        "SELECT access_ct FROM oauth_token WHERE provider = ?", ("google_calendar",)
    ).fetchone()
    assert store._decrypt(row["access_ct"]) == "fresh-token"


def test_refresh_preserves_old_refresh_token_when_response_omits_one(tmp_path, key) -> None:
    store = _store(tmp_path, key)
    store.save(
        provider="google_calendar", account=None, scopes="calendar",
        access_token="stale", refresh_token="original-refresh", expires_in_s=-10,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"access_token": "fresh", "expires_in": 3600})  # no refresh_token

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await store.get_access_token(
                client, provider="google_calendar", token_url=TOKEN_URL,
                client_id="cid", client_secret="secret",
            )

    asyncio.run(_run())
    row = store._connection().execute(
        "SELECT refresh_ct FROM oauth_token WHERE provider = ?", ("google_calendar",)
    ).fetchone()
    assert store._decrypt(row["refresh_ct"]) == "original-refresh"


def test_invalid_grant_marks_needs_reauth(tmp_path, key) -> None:
    store = _store(tmp_path, key)
    store.save(
        provider="google_calendar", account=None, scopes="calendar",
        access_token="stale", refresh_token="revoked", expires_in_s=-10,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "invalid_grant"})

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(CalendarAuthError):
                await store.get_access_token(
                    client, provider="google_calendar", token_url=TOKEN_URL,
                    client_id="cid", client_secret="secret",
                )

    asyncio.run(_run())
    assert store.state("google_calendar") is TokenState.NEEDS_REAUTH


def test_needs_reauth_fails_fast_without_hitting_network_again(tmp_path, key) -> None:
    """Once marked NEEDS_REAUTH, subsequent calls must not retry a doomed
    refresh (ERR-003) -- they should fail immediately."""
    store = _store(tmp_path, key)
    store.save(
        provider="google_calendar", account=None, scopes="calendar",
        access_token="stale", refresh_token="revoked", expires_in_s=-10,
    )

    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, json={"error": "invalid_grant"})

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(CalendarAuthError):
                await store.get_access_token(
                    client, provider="google_calendar", token_url=TOKEN_URL,
                    client_id="cid", client_secret="secret",
                )
            with pytest.raises(CalendarAuthError):
                await store.get_access_token(
                    client, provider="google_calendar", token_url=TOKEN_URL,
                    client_id="cid", client_secret="secret",
                )

    asyncio.run(_run())
    assert calls["n"] == 1  # second call failed fast, no network hit


def test_never_authorized_raises_auth_error(tmp_path, key) -> None:
    store = _store(tmp_path, key)

    async def _run() -> None:
        async with httpx.AsyncClient() as client:
            with pytest.raises(CalendarAuthError):
                await store.get_access_token(
                    client, provider="google_calendar", token_url=TOKEN_URL,
                    client_id="cid", client_secret="secret",
                )

    asyncio.run(_run())


def test_server_error_raises_provider_error_not_auth_error(tmp_path, key) -> None:
    """A 500 is a transient provider problem, not a revoked grant -- must
    not be conflated with CalendarAuthError (ERR-002 vs ERR-003)."""
    store = _store(tmp_path, key)
    store.save(
        provider="google_calendar", account=None, scopes="calendar",
        access_token="stale", refresh_token="refresh-1", expires_in_s=-10,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="internal error")

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(CalendarProviderError):
                await store.get_access_token(
                    client, provider="google_calendar", token_url=TOKEN_URL,
                    client_id="cid", client_secret="secret",
                )

    asyncio.run(_run())
    assert store.state("google_calendar") is TokenState.ACTIVE  # not downgraded


# --- device authorization flow --------------------------------------------

def test_request_device_code() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "device_code": "devcode", "user_code": "ABCD-1234",
            "verification_url": "https://example/device", "interval": 5, "expires_in": 1800,
        })

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await request_device_code(client, DEVICE_CODE_URL, "cid", "scope")

    auth = asyncio.run(_run())
    assert auth.device_code == "devcode"
    assert auth.user_code == "ABCD-1234"
    assert auth.interval_s == 5


def test_poll_device_token_pending() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "authorization_pending"})

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(DeviceFlowPending):
                await poll_device_token(client, TOKEN_URL, "cid", "secret", "devcode")

    asyncio.run(_run())


def test_poll_device_token_success() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"access_token": "a", "refresh_token": "r", "expires_in": 3600})

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await poll_device_token(client, TOKEN_URL, "cid", "secret", "devcode")

    body = asyncio.run(_run())
    assert body["access_token"] == "a"


def test_poll_device_token_denied() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "access_denied"})

    async def _run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(DeviceFlowDenied):
                await poll_device_token(client, TOKEN_URL, "cid", "secret", "devcode")

    asyncio.run(_run())

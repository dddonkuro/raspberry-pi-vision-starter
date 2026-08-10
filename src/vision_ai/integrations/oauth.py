"""OAuth token lifecycle (INT-005, SEC-002, ERR-003).

A single ``TokenStore`` owns encrypted-at-rest storage and refresh, behind
an ``asyncio.Lock`` so concurrent tool calls refresh once, not once each.
On a refresh failure that means the grant was revoked, state moves to
``NEEDS_REAUTH`` and every subsequent call fails fast with
``CalendarAuthError`` (mapped to ``ErrorCode.AUTH_EXPIRED`` at the tool
boundary) instead of retrying a doomed refresh on every call.

Acquisition uses OAuth's device authorization grant (RFC 8628) rather than
the authorization-code-with-browser-redirect flow: this process runs
headless on a Raspberry Pi with no local browser or place to receive a
redirect, but device flow only needs the user to visit a URL *on any other
device* and type in a short code -- exactly the shape a "smart speaker"-like
device needs. See ``cli.py``'s ``calendar-auth`` command for the one-time
interactive setup that uses this.

Provider-agnostic by design (INT-003): nothing here is Google-specific --
endpoint URLs and client credentials are passed in by the caller, so a
future Microsoft Graph integration reuses this store under a different
``provider`` key.
"""
from __future__ import annotations

import logging
import sqlite3
import threading
from asyncio import Lock
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any

import httpx
from cryptography.fernet import Fernet, InvalidToken

from .calendar_provider import CalendarAuthError, CalendarProviderError

LOGGER = logging.getLogger(__name__)

# A token is refreshed slightly before it actually expires, so a call in
# flight never races the expiry instant.
_EXPIRY_SAFETY_MARGIN_S = 60

_SCHEMA = """
CREATE TABLE IF NOT EXISTS oauth_token (
    provider TEXT PRIMARY KEY,
    account TEXT,
    scopes TEXT,
    access_ct BLOB,
    refresh_ct BLOB,
    expires_ts TEXT,
    state TEXT NOT NULL
);
"""


class TokenState(StrEnum):
    ACTIVE = "active"
    NEEDS_REAUTH = "needs_reauth"


@dataclass(frozen=True)
class DeviceAuthorization:
    device_code: str
    user_code: str
    verification_url: str
    interval_s: int
    expires_in_s: int


async def request_device_code(
    client: httpx.AsyncClient, device_code_url: str, client_id: str, scope: str
) -> DeviceAuthorization:
    response = await client.post(
        device_code_url, data={"client_id": client_id, "scope": scope}
    )
    response.raise_for_status()
    body = response.json()
    return DeviceAuthorization(
        device_code=body["device_code"],
        user_code=body["user_code"],
        verification_url=body.get("verification_url") or body["verification_uri"],
        interval_s=int(body.get("interval", 5)),
        expires_in_s=int(body["expires_in"]),
    )


class DeviceFlowPending(Exception):
    """Raised by ``poll_device_token`` while the user hasn't finished the
    browser step yet -- callers should wait ``interval_s`` and retry."""


class DeviceFlowDenied(Exception):
    """The user declined, or the device code expired before they finished."""


async def poll_device_token(
    client: httpx.AsyncClient, token_url: str, client_id: str, client_secret: str, device_code: str
) -> dict[str, Any]:
    """One poll attempt. Raises ``DeviceFlowPending`` (keep polling),
    ``DeviceFlowDenied`` (stop, tell the user), or returns the token
    response body on success."""
    response = await client.post(
        token_url,
        data={
            "client_id": client_id,
            "client_secret": client_secret,
            "device_code": device_code,
            "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
        },
    )
    body = response.json()
    if response.status_code == 200:
        return body
    error = body.get("error", "")
    if error in ("authorization_pending", "slow_down"):
        raise DeviceFlowPending(error)
    raise DeviceFlowDenied(error or f"HTTP {response.status_code}")


class TokenStore:
    def __init__(self, directory: str | Path, encryption_key: bytes) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.db_path = self.directory / "oauth_tokens.db"
        self._local = threading.local()
        self._fernet = Fernet(encryption_key)
        self._refresh_lock = Lock()
        self._init_schema()

    def _connection(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(str(self.db_path), timeout=30)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
        return conn

    def _init_schema(self) -> None:
        conn = self._connection()
        conn.executescript(_SCHEMA)
        conn.commit()

    def _encrypt(self, value: str) -> bytes:
        return self._fernet.encrypt(value.encode("utf-8"))

    def _decrypt(self, value: bytes) -> str:
        return self._fernet.decrypt(value).decode("utf-8")

    def save(
        self,
        *,
        provider: str,
        account: str | None,
        scopes: str,
        access_token: str,
        refresh_token: str,
        expires_in_s: float,
    ) -> None:
        expires_ts = (datetime.now(timezone.utc) + timedelta(seconds=expires_in_s)).isoformat()
        conn = self._connection()
        conn.execute(
            "INSERT INTO oauth_token (provider, account, scopes, access_ct, refresh_ct, expires_ts, state) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(provider) DO UPDATE SET "
            "account=excluded.account, scopes=excluded.scopes, access_ct=excluded.access_ct, "
            "refresh_ct=excluded.refresh_ct, expires_ts=excluded.expires_ts, state=excluded.state",
            (
                provider, account, scopes,
                self._encrypt(access_token), self._encrypt(refresh_token),
                expires_ts, TokenState.ACTIVE.value,
            ),
        )
        conn.commit()

    def state(self, provider: str) -> TokenState | None:
        conn = self._connection()
        row = conn.execute(
            "SELECT state FROM oauth_token WHERE provider = ?", (provider,)
        ).fetchone()
        return TokenState(row["state"]) if row else None

    def _mark_needs_reauth(self, provider: str) -> None:
        conn = self._connection()
        conn.execute(
            "UPDATE oauth_token SET state = ? WHERE provider = ?",
            (TokenState.NEEDS_REAUTH.value, provider),
        )
        conn.commit()

    async def get_access_token(
        self,
        client: httpx.AsyncClient,
        *,
        provider: str,
        token_url: str,
        client_id: str,
        client_secret: str,
    ) -> str:
        """Returns a valid access token, refreshing first if it's expired
        (or close to it). Raises ``CalendarAuthError`` if this provider was
        never authorized, or if refresh fails because the grant was
        revoked -- never silently retries a doomed refresh on every call
        once that's happened (ERR-003).
        """
        async with self._refresh_lock:
            conn = self._connection()
            row = conn.execute(
                "SELECT * FROM oauth_token WHERE provider = ?", (provider,)
            ).fetchone()
            if row is None:
                raise CalendarAuthError(
                    f"'{provider}' has never been authorized. Run the setup command first."
                )
            if row["state"] == TokenState.NEEDS_REAUTH.value:
                raise CalendarAuthError(
                    f"'{provider}' authorization has expired or was revoked. Re-authorize it."
                )

            try:
                access_token = self._decrypt(row["access_ct"])
                refresh_token = self._decrypt(row["refresh_ct"])
            except InvalidToken as exc:
                # Wrong/rotated encryption key -- not recoverable by refresh.
                raise CalendarAuthError(
                    f"Stored credentials for '{provider}' could not be decrypted."
                ) from exc

            expires_at = datetime.fromisoformat(row["expires_ts"])
            still_valid_until = expires_at - timedelta(seconds=_EXPIRY_SAFETY_MARGIN_S)
            if datetime.now(timezone.utc) < still_valid_until:
                return access_token

            try:
                response = await client.post(
                    token_url,
                    data={
                        "client_id": client_id,
                        "client_secret": client_secret,
                        "refresh_token": refresh_token,
                        "grant_type": "refresh_token",
                    },
                )
            except httpx.HTTPError as exc:
                raise CalendarProviderError(f"Token refresh request failed: {exc}") from exc

            if response.status_code == 400:
                body = response.json() if response.content else {}
                if body.get("error") == "invalid_grant":
                    self._mark_needs_reauth(provider)
                    raise CalendarAuthError(
                        f"'{provider}' authorization was revoked. Re-authorize it."
                    )
                raise CalendarProviderError(f"Token refresh rejected: {body}")
            if response.status_code >= 500:
                raise CalendarProviderError(f"Token refresh failed: HTTP {response.status_code}")
            response.raise_for_status()

            body = response.json()
            new_access_token = body["access_token"]
            new_refresh_token = body.get("refresh_token", refresh_token)  # Google may omit it
            self.save(
                provider=provider,
                account=row["account"],
                scopes=row["scopes"],
                access_token=new_access_token,
                refresh_token=new_refresh_token,
                expires_in_s=float(body.get("expires_in", 3600)),
            )
            return new_access_token

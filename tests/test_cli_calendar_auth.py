"""cli.py's calendar_auth() guard clause -- the actual device-flow exchange
is already covered end to end by test_oauth_token_store.py's
request_device_code/poll_device_token tests against a fake transport.
"""
from __future__ import annotations

import pytest

from vision_ai.cli import calendar_auth


def _settings(**overrides):
    defaults = dict(google_client_id=None, google_client_secret=None, token_encryption_key=None)
    defaults.update(overrides)
    return type("S", (), defaults)()


def test_raises_when_nothing_configured() -> None:
    with pytest.raises(RuntimeError, match="GOOGLE_CLIENT_ID"):
        calendar_auth(_settings())


def test_raises_when_partially_configured() -> None:
    with pytest.raises(RuntimeError, match="GOOGLE_CLIENT_ID"):
        calendar_auth(_settings(google_client_id="cid", google_client_secret="secret"))

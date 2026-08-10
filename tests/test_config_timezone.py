from __future__ import annotations

import pytest

from vision_ai.config import _validated_timezone


def test_valid_iana_timezone_passes_through() -> None:
    assert _validated_timezone("America/New_York") == "America/New_York"


def test_utc_is_valid() -> None:
    assert _validated_timezone("UTC") == "UTC"


def test_invalid_timezone_raises_readable_error() -> None:
    with pytest.raises(ValueError, match="LOCAL_TIMEZONE"):
        _validated_timezone("Not/A_Real_Zone")

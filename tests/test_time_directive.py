from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from vision_ai.realtime_agent import _time_directive


def test_time_directive_includes_timezone_name() -> None:
    directive = _time_directive("America/New_York")
    assert "America/New_York" in directive


def test_time_directive_includes_current_iso_date() -> None:
    directive = _time_directive("UTC")
    today = datetime.now(ZoneInfo("UTC")).strftime("%Y-%m-%d")
    assert today in directive

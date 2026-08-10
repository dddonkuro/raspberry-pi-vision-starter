"""ProactivePolicy (AMB-006) -- the pure score() function (a table of
scenarios, per TDD §8.1) and the stateful quiet-hours/rate-floor wrapper.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from vision_ai.ambient.models import AmbientEvent
from vision_ai.ambient.proactive import ProactivePolicy, ScoreWeights, score
from vision_ai.config import ProactiveSettings


def _event(event_type: str = "PACKAGE_DELIVERED", confidence: float = 0.9) -> AmbientEvent:
    return AmbientEvent(
        id="e1", event_type=event_type, timestamp=datetime.now(timezone.utc), source="test",
        zone="porch", entities=[], attributes={}, confidence=confidence,
    )


# --- score(): pure function, table of scenarios -----------------------

@pytest.mark.parametrize(
    "event_type,confidence,seconds_since_last,expect_higher_than",
    [
        # A higher-importance event type scores higher, all else equal.
        ("PACKAGE_DELIVERED", 0.9, 1000, "PERSON_LEFT_ZONE"),
    ],
)
def test_more_important_event_type_scores_higher(event_type, confidence, seconds_since_last, expect_higher_than) -> None:
    higher = score(_event(event_type, confidence), seconds_since_last_notification=seconds_since_last)
    lower = score(_event(expect_higher_than, confidence), seconds_since_last_notification=seconds_since_last)
    assert higher > lower


def test_higher_confidence_scores_higher() -> None:
    low = score(_event(confidence=0.3), seconds_since_last_notification=1000)
    high = score(_event(confidence=0.95), seconds_since_last_notification=1000)
    assert high > low


def test_more_recent_notification_scores_lower() -> None:
    """The recency penalty should make an event score LOWER right after a
    previous notification than after a long gap."""
    just_notified = score(_event(), seconds_since_last_notification=1)
    long_gap = score(_event(), seconds_since_last_notification=10_000)
    assert long_gap > just_notified


def test_score_is_pure_same_inputs_same_output() -> None:
    event = _event()
    a = score(event, seconds_since_last_notification=500)
    b = score(event, seconds_since_last_notification=500)
    assert a == b


def test_custom_weights_change_the_outcome() -> None:
    event = _event(confidence=0.9)
    default = score(event, seconds_since_last_notification=1000)
    confidence_heavy = score(
        event, seconds_since_last_notification=1000,
        weights=ScoreWeights(importance=0.0, confidence=1.0, user_interest=0.0, recency_penalty=0.0, interruptibility=0.0),
    )
    assert confidence_heavy != default


# --- ProactivePolicy: quiet hours + rate floor --------------------------

def _policy(**overrides) -> ProactivePolicy:
    defaults = dict(
        quiet_hours_start="22:00", quiet_hours_end="07:00", min_interval_s=600, score_threshold=0.3,
    )
    defaults.update(overrides)
    return ProactivePolicy(ProactiveSettings(**defaults), local_timezone="UTC")


def test_high_score_event_notifies() -> None:
    policy = _policy(score_threshold=0.1)
    now = datetime(2026, 8, 10, 12, 0, tzinfo=timezone.utc)  # midday, not quiet hours
    assert policy.should_notify(_event(confidence=1.0), now=now) is True


def test_below_threshold_does_not_notify() -> None:
    policy = _policy(score_threshold=0.99)
    now = datetime(2026, 8, 10, 12, 0, tzinfo=timezone.utc)
    assert policy.should_notify(_event(), now=now) is False


def test_quiet_hours_suppresses_notification() -> None:
    policy = _policy(score_threshold=0.0, quiet_hours_start="22:00", quiet_hours_end="07:00")
    quiet_time = datetime(2026, 8, 10, 23, 30, tzinfo=timezone.utc)  # 23:30, within 22:00-07:00
    assert policy.should_notify(_event(), now=quiet_time) is False


def test_outside_quiet_hours_allows_notification() -> None:
    policy = _policy(score_threshold=0.0, quiet_hours_start="22:00", quiet_hours_end="07:00")
    day_time = datetime(2026, 8, 10, 15, 0, tzinfo=timezone.utc)
    assert policy.should_notify(_event(), now=day_time) is True


def test_min_interval_floor_blocks_rapid_renotification() -> None:
    policy = _policy(score_threshold=0.0, min_interval_s=600)
    t0 = datetime(2026, 8, 10, 12, 0, tzinfo=timezone.utc)
    assert policy.should_notify(_event(), now=t0) is True
    # Only 60s later -- well under the 600s floor.
    assert policy.should_notify(_event(), now=t0 + timedelta(seconds=60)) is False


def test_notification_allowed_again_after_min_interval_elapses() -> None:
    policy = _policy(score_threshold=0.0, min_interval_s=600)
    t0 = datetime(2026, 8, 10, 12, 0, tzinfo=timezone.utc)
    assert policy.should_notify(_event(), now=t0) is True
    assert policy.should_notify(_event(), now=t0 + timedelta(seconds=700)) is True


def test_quiet_hours_wrapping_midnight() -> None:
    policy = _policy(score_threshold=0.0, quiet_hours_start="22:00", quiet_hours_end="07:00")
    early_morning = datetime(2026, 8, 10, 3, 0, tzinfo=timezone.utc)  # 03:00, within the wrap
    assert policy.should_notify(_event(), now=early_morning) is False

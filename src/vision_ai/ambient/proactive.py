"""Proactive notification policy (AMB-006).

``score()`` is a pure function -- same inputs always produce the same
output, no I/O, no clock reads -- specifically so it can be "unit-tested
with a table of scenarios" per TDD §8.1, independent of the stateful
quiet-hours/rate-floor logic in ``ProactivePolicy`` that wraps it.

Two of the six factors TDD names (importance, urgency, confidence, user
preference, time since last notification, interruptibility) are
necessarily simplified here: there's no user-preference store and no
interruptibility signal (e.g. "is someone mid-conversation") anywhere in
this codebase yet, so ``user_interest``/``interruptibility_cost`` are
optional parameters with neutral defaults rather than derived from a real
source. "Urgency" isn't a separate factor here -- it's folded into
per-event-type ``importance`` (a PACKAGE_DELIVERED is inherently more
notification-worthy than a PERSON_LEFT_ZONE). Extending either is adding
an input to an already-pure function, not a design change.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time as dt_time, timezone
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

if TYPE_CHECKING:
    from ..config import ProactiveSettings
    from .models import AmbientEvent

_IMPORTANCE_BY_EVENT_TYPE: dict[str, float] = {
    "PACKAGE_DELIVERED": 0.9,
    "VEHICLE_ARRIVED": 0.6,
    "PERSON_ENTERED_ZONE": 0.5,
    "PERSON_LEFT_ZONE": 0.3,
}
_DEFAULT_IMPORTANCE = 0.4

# How quickly the "it's been a while" bonus decays back toward zero.
_RECENCY_HALF_LIFE_S = 300.0


@dataclass(frozen=True)
class ScoreWeights:
    importance: float = 0.45
    confidence: float = 0.2
    user_interest: float = 0.15
    recency_penalty: float = 0.15
    interruptibility: float = 0.05


def score(
    event: "AmbientEvent",
    *,
    seconds_since_last_notification: float,
    user_interest: float = 0.5,
    interruptibility_cost: float = 0.0,
    weights: ScoreWeights = ScoreWeights(),
) -> float:
    importance = _IMPORTANCE_BY_EVENT_TYPE.get(event.event_type, _DEFAULT_IMPORTANCE)
    # Higher when it's been a *short* time since the last notification --
    # this is a penalty (subtracted), so recently-notified stays penalized
    # and decays toward no penalty as more time passes.
    recency_penalty = 1.0 / (1.0 + seconds_since_last_notification / _RECENCY_HALF_LIFE_S)

    return (
        weights.importance * importance
        + weights.confidence * event.confidence
        + weights.user_interest * user_interest
        - weights.recency_penalty * recency_penalty
        - weights.interruptibility * interruptibility_cost
    )


def _parse_hhmm(value: str) -> dt_time:
    hour, minute = value.split(":")
    return dt_time(hour=int(hour), minute=int(minute))


class ProactivePolicy:
    """Stateful: tracks when the last notification actually fired, so the
    hard floor (TDD §8.1: "one unsolicited notification per 10 minutes")
    and quiet hours are enforced regardless of what any individual event's
    score is.
    """

    def __init__(
        self, settings: "ProactiveSettings", local_timezone: str, weights: ScoreWeights | None = None
    ) -> None:
        self._settings = settings
        self._local_timezone = local_timezone
        self._weights = weights or ScoreWeights()
        self._last_notified_at: datetime | None = None

    def should_notify(self, event: "AmbientEvent", *, now: datetime | None = None) -> bool:
        now = now or datetime.now(timezone.utc)

        if self._in_quiet_hours(now):
            return False

        if self._last_notified_at is not None:
            elapsed = (now - self._last_notified_at).total_seconds()
            if elapsed < self._settings.min_interval_s:
                return False
        else:
            elapsed = float("inf")

        event_score = score(event, seconds_since_last_notification=elapsed, weights=self._weights)
        if event_score < self._settings.score_threshold:
            return False

        self._last_notified_at = now
        return True

    def _in_quiet_hours(self, now: datetime) -> bool:
        local_now = now.astimezone(ZoneInfo(self._local_timezone)).time()
        start = _parse_hhmm(self._settings.quiet_hours_start)
        end = _parse_hhmm(self._settings.quiet_hours_end)
        if start <= end:
            return start <= local_now < end
        return local_now >= start or local_now < end  # wraps midnight, e.g. 22:00-07:00

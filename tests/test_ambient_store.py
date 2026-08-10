"""AmbientEventStore (DATA-002) -- persistence and the 120s coalescing
suppression rule (TDD §8)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from vision_ai.ambient.models import AmbientEvent
from vision_ai.ambient.store import AmbientEventStore


def _event(
    event_type: str = "PERSON_ENTERED_ZONE", zone: str = "porch", class_name: str = "person",
    ts: datetime | None = None, confidence: float = 0.9,
) -> AmbientEvent:
    return AmbientEvent(
        id="ignored-on-insert" if ts is None else f"evt-{ts.isoformat()}",
        event_type=event_type,
        timestamp=ts or datetime.now(timezone.utc),
        source="perception",
        zone=zone,
        entities=[{"class_name": class_name, "track_id": 1}],
        attributes={},
        confidence=confidence,
    )


def test_first_record_is_new(tmp_path) -> None:
    store = AmbientEventStore(tmp_path)
    stored, is_new = store.record(_event(), suppress_window_s=120)
    assert is_new is True
    assert stored.occurrence_count == 1


def test_second_identical_event_within_window_coalesces(tmp_path) -> None:
    store = AmbientEventStore(tmp_path)
    t0 = datetime.now(timezone.utc)
    first, _ = store.record(_event(ts=t0), suppress_window_s=120)
    second, is_new = store.record(_event(ts=t0 + timedelta(seconds=30)), suppress_window_s=120)

    assert is_new is False
    assert second.id == first.id
    assert second.occurrence_count == 2


def test_event_outside_window_creates_new_row(tmp_path) -> None:
    store = AmbientEventStore(tmp_path)
    t0 = datetime.now(timezone.utc)
    first, _ = store.record(_event(ts=t0), suppress_window_s=120)
    second, is_new = store.record(_event(ts=t0 + timedelta(seconds=200)), suppress_window_s=120)

    assert is_new is True
    assert second.id != first.id


def test_different_zone_does_not_coalesce(tmp_path) -> None:
    store = AmbientEventStore(tmp_path)
    t0 = datetime.now(timezone.utc)
    store.record(_event(zone="porch", ts=t0), suppress_window_s=120)
    _, is_new = store.record(_event(zone="kitchen", ts=t0 + timedelta(seconds=1)), suppress_window_s=120)
    assert is_new is True


def test_different_event_type_does_not_coalesce(tmp_path) -> None:
    store = AmbientEventStore(tmp_path)
    t0 = datetime.now(timezone.utc)
    store.record(_event(event_type="PERSON_ENTERED_ZONE", ts=t0), suppress_window_s=120)
    _, is_new = store.record(_event(event_type="PERSON_LEFT_ZONE", ts=t0 + timedelta(seconds=1)), suppress_window_s=120)
    assert is_new is True


def test_different_entity_class_does_not_coalesce(tmp_path) -> None:
    store = AmbientEventStore(tmp_path)
    t0 = datetime.now(timezone.utc)
    store.record(_event(class_name="person", ts=t0), suppress_window_s=120)
    _, is_new = store.record(_event(class_name="dog", ts=t0 + timedelta(seconds=1)), suppress_window_s=120)
    assert is_new is True


def test_query_recent_filters_by_type_and_zone(tmp_path) -> None:
    store = AmbientEventStore(tmp_path)
    t0 = datetime.now(timezone.utc)
    store.record(_event(event_type="PERSON_ENTERED_ZONE", zone="porch", ts=t0), suppress_window_s=1)
    store.record(_event(event_type="VEHICLE_ARRIVED", zone="driveway", ts=t0 + timedelta(seconds=5)), suppress_window_s=1)

    results = store.query_recent(event_type="VEHICLE_ARRIVED")
    assert len(results) == 1
    assert results[0].zone == "driveway"

    results = store.query_recent(zone="porch")
    assert len(results) == 1
    assert results[0].event_type == "PERSON_ENTERED_ZONE"


def test_query_recent_orders_newest_first(tmp_path) -> None:
    store = AmbientEventStore(tmp_path)
    t0 = datetime.now(timezone.utc)
    store.record(_event(ts=t0), suppress_window_s=1)
    store.record(_event(zone="kitchen", ts=t0 + timedelta(seconds=200)), suppress_window_s=1)

    results = store.query_recent(limit=10)
    assert results[0].zone == "kitchen"


def test_state_survives_across_store_instances(tmp_path) -> None:
    store1 = AmbientEventStore(tmp_path)
    store1.record(_event(), suppress_window_s=1)

    store2 = AmbientEventStore(tmp_path)
    assert len(store2.query_recent()) == 1

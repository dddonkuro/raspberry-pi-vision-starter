"""VisualObservationStore -- persistence and querying (MEM-004/005)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from vision_ai.memory.models import VisualObservation
from vision_ai.memory.visual_store import VisualObservationStore


def _observation(
    *, obs_id: str = "obs-1", event_id: str = "evt-1", zone: str = "porch",
    object_class: str = "person", caption: str = "person seen at porch",
    ts: datetime | None = None,
) -> VisualObservation:
    ts = ts or datetime.now(timezone.utc)
    return VisualObservation(
        id=obs_id, event_id=event_id, track_id=1, camera="front_door", zone=zone,
        object_class=object_class, attributes={"camera_id": "front_door"}, caption=caption,
        first_ts=ts, last_ts=ts, thumb_path=None,
    )


def test_record_and_search_roundtrip(tmp_path) -> None:
    store = VisualObservationStore(tmp_path)
    store.record(_observation())

    results = store.search()
    assert len(results) == 1
    assert results[0].id == "obs-1"
    assert results[0].zone == "porch"
    assert results[0].object_class == "person"
    assert results[0].attributes == {"camera_id": "front_door"}


def test_search_filters_by_zone_and_object_class(tmp_path) -> None:
    store = VisualObservationStore(tmp_path)
    store.record(_observation(obs_id="a", zone="porch", object_class="person"))
    store.record(_observation(obs_id="b", zone="driveway", object_class="car"))

    assert [o.id for o in store.search(zone="porch")] == ["a"]
    assert [o.id for o in store.search(object_class="car")] == ["b"]
    assert store.search(zone="garage") == []


def test_search_filters_by_time_range(tmp_path) -> None:
    store = VisualObservationStore(tmp_path)
    now = datetime.now(timezone.utc)
    store.record(_observation(obs_id="old", ts=now - timedelta(days=2)))
    store.record(_observation(obs_id="new", ts=now))

    results = store.search(after=(now - timedelta(hours=1)).isoformat())
    assert [o.id for o in results] == ["new"]


def test_search_text_is_best_effort_substring_match(tmp_path) -> None:
    store = VisualObservationStore(tmp_path)
    store.record(_observation(obs_id="a", caption="person seen at porch"))
    store.record(_observation(obs_id="b", caption="vehicle arrived at driveway"))

    assert [o.id for o in store.search(text="porch")] == ["a"]
    assert store.search(text="nonexistent") == []


def test_search_respects_limit_and_orders_newest_first(tmp_path) -> None:
    store = VisualObservationStore(tmp_path)
    now = datetime.now(timezone.utc)
    for i in range(3):
        store.record(_observation(obs_id=f"obs-{i}", ts=now - timedelta(minutes=3 - i)))

    results = store.search(limit=2)
    assert len(results) == 2
    assert results[0].id == "obs-2"  # most recent first


def test_retention_prunes_old_observations(tmp_path) -> None:
    store = VisualObservationStore(tmp_path, retention_days=1)
    store._write_count = 199  # next write triggers _prune (every 200th write)
    old_ts = datetime.now(timezone.utc) - timedelta(days=5)
    store.record(_observation(obs_id="old", ts=old_ts))

    assert store.search() == []


def test_zero_retention_disables_pruning(tmp_path) -> None:
    store = VisualObservationStore(tmp_path, retention_days=0)
    store._write_count = 199
    old_ts = datetime.now(timezone.utc) - timedelta(days=999)
    store.record(_observation(obs_id="old", ts=old_ts))

    assert len(store.search()) == 1

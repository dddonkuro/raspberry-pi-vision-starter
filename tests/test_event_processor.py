"""EventProcessor -- the per-track dedup state machine (AMB-004/005)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from vision_ai.ambient.event_bus import EventBus
from vision_ai.ambient.event_processor import EventProcessor, TrackState
from vision_ai.ambient.models import PerceptionObservation
from vision_ai.ambient.store import AmbientEventStore
from vision_ai.config import AmbientSettings


def _settings(**overrides) -> AmbientSettings:
    defaults = dict(
        min_frames=3,
        conf_threshold=0.55,
        leave_timeout_s=8.0,
        suppress_window_s=120.0,
        vehicle_debounce_s=60.0,
        person_classes=("person",),
        vehicle_classes=("car", "truck", "bus"),
        package_class=None,
        package_hold_s=30.0,
        package_correlation_window_s=300.0,
        event_retention_days=90,
    )
    defaults.update(overrides)
    return AmbientSettings(**defaults)


def _obs(
    camera_id: str = "front_door", zone: str = "porch", track_id: int = 1,
    class_name: str = "person", confidence: float = 0.9, ts: datetime | None = None,
) -> PerceptionObservation:
    return PerceptionObservation(
        camera_id=camera_id, zone=zone, track_id=track_id, class_name=class_name,
        confidence=confidence, timestamp=ts or datetime.now(timezone.utc),
    )


@pytest.fixture
def processor(tmp_path):
    bus = EventBus()
    store = AmbientEventStore(tmp_path)
    return EventProcessor(bus, store, _settings()), bus, store


# --- entry debounce ----------------------------------------------------

@pytest.mark.asyncio
async def test_no_event_before_min_frames_reached(processor) -> None:
    proc, bus, store = processor
    queue = bus.subscribe("ambient")

    await proc.handle_observation(_obs())
    await proc.handle_observation(_obs())  # only 2 of 3 required frames

    assert queue.qsize() == 0
    assert store.query_recent() == []


@pytest.mark.asyncio
async def test_person_entered_zone_fires_at_min_frames(processor) -> None:
    proc, bus, store = processor
    queue = bus.subscribe("ambient")

    for _ in range(3):
        await proc.handle_observation(_obs())

    assert queue.qsize() == 1
    event = queue.get_nowait()
    assert event.event_type == "PERSON_ENTERED_ZONE"
    assert event.zone == "porch"


@pytest.mark.asyncio
async def test_low_confidence_frames_do_not_count_toward_min_frames(processor) -> None:
    proc, bus, store = processor
    queue = bus.subscribe("ambient")

    await proc.handle_observation(_obs(confidence=0.9))
    await proc.handle_observation(_obs(confidence=0.1))  # resets the streak
    await proc.handle_observation(_obs(confidence=0.9))
    await proc.handle_observation(_obs(confidence=0.9))

    # Only 2 consecutive qualifying frames after the reset -- not yet PRESENT.
    assert queue.qsize() == 0


@pytest.mark.asyncio
async def test_track_only_fires_once_while_present(processor) -> None:
    proc, bus, store = processor
    queue = bus.subscribe("ambient")

    for _ in range(6):  # well past the 3-frame threshold
        await proc.handle_observation(_obs())

    assert queue.qsize() == 1  # not one event per frame


# --- departure (periodic_sweep) -----------------------------------------

@pytest.mark.asyncio
async def test_person_left_zone_fires_after_leave_timeout(processor) -> None:
    proc, bus, store = processor
    queue = bus.subscribe("ambient")
    t0 = datetime.now(timezone.utc)

    for i in range(3):
        await proc.handle_observation(_obs(ts=t0 + timedelta(seconds=i * 0.1)))
    queue.get_nowait()  # drain the ENTER event

    await proc.periodic_sweep(now=t0 + timedelta(seconds=5))  # not yet 8s idle
    assert queue.qsize() == 0

    await proc.periodic_sweep(now=t0 + timedelta(seconds=9))  # now past leave_timeout_s
    assert queue.qsize() == 1
    event = queue.get_nowait()
    assert event.event_type == "PERSON_LEFT_ZONE"


@pytest.mark.asyncio
async def test_reappearing_track_after_gone_can_fire_enter_again(processor) -> None:
    proc, bus, store = processor
    queue = bus.subscribe("ambient")
    t0 = datetime.now(timezone.utc)

    for i in range(3):
        await proc.handle_observation(_obs(ts=t0 + timedelta(seconds=i * 0.1)))
    queue.get_nowait()

    await proc.periodic_sweep(now=t0 + timedelta(seconds=9))
    queue.get_nowait()  # LEFT event

    # Re-enters later, past the store's suppression window too.
    t1 = t0 + timedelta(seconds=300)
    for i in range(3):
        await proc.handle_observation(_obs(ts=t1 + timedelta(seconds=i * 0.1)))

    assert queue.qsize() == 1
    assert queue.get_nowait().event_type == "PERSON_ENTERED_ZONE"


# --- vehicle ---------------------------------------------------------------

@pytest.mark.asyncio
async def test_vehicle_arrived(processor) -> None:
    proc, bus, store = processor
    queue = bus.subscribe("ambient")

    for _ in range(3):
        await proc.handle_observation(_obs(class_name="car", zone="driveway"))

    assert queue.qsize() == 1
    assert queue.get_nowait().event_type == "VEHICLE_ARRIVED"


# --- package (composite, opt-in) --------------------------------------

@pytest.mark.asyncio
async def test_package_delivered_disabled_by_default() -> None:
    """package_class is None by default -- stock COCO has no package
    class, so this must stay inert rather than misfiring on some other
    class (see event_processor.py's module docstring)."""
    bus = EventBus()
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        store = AmbientEventStore(tmp)
        proc = EventProcessor(bus, store, _settings(package_class=None))
        queue = bus.subscribe("ambient")
        t0 = datetime.now(timezone.utc)

        for i in range(3):
            await proc.handle_observation(_obs(class_name="person", zone="porch", track_id=1, ts=t0 + timedelta(seconds=i * 0.1)))
        queue.get_nowait()
        await proc.periodic_sweep(now=t0 + timedelta(seconds=9))
        queue.get_nowait()  # LEFT

        for i in range(3):
            await proc.handle_observation(_obs(class_name="suitcase", zone="porch", track_id=2, ts=t0 + timedelta(seconds=10 + i * 0.1)))
        await proc.periodic_sweep(now=t0 + timedelta(seconds=45))

        assert queue.qsize() == 0  # never fires -- package_class unset


@pytest.mark.asyncio
async def test_package_delivered_fires_when_configured_and_correlated(tmp_path) -> None:
    bus = EventBus()
    store = AmbientEventStore(tmp_path)
    settings = _settings(package_class="suitcase", package_hold_s=30.0, min_frames=1)
    proc = EventProcessor(bus, store, settings)
    queue = bus.subscribe("ambient")
    t0 = datetime.now(timezone.utc)

    # Person present then departs the porch.
    await proc.handle_observation(_obs(class_name="person", zone="porch", track_id=1, ts=t0))
    queue.get_nowait()  # ENTER
    await proc.periodic_sweep(now=t0 + timedelta(seconds=9))
    queue.get_nowait()  # LEFT

    # A "package" (proxy class) appears and stays -- a real stationary
    # object keeps getting re-detected every poll cycle, so simulate
    # repeated observations to keep the track's last_seen fresh (a single
    # observation would go GONE at leave_timeout_s before the hold check
    # ever passes, which is correct behavior, not a bug to work around).
    t_pkg = t0 + timedelta(seconds=10)
    await proc.handle_observation(_obs(class_name="suitcase", zone="porch", track_id=2, ts=t_pkg))

    await proc.handle_observation(_obs(class_name="suitcase", zone="porch", track_id=2, ts=t_pkg + timedelta(seconds=5)))
    await proc.periodic_sweep(now=t_pkg + timedelta(seconds=10))  # not held long enough yet
    assert queue.qsize() == 0

    await proc.handle_observation(_obs(class_name="suitcase", zone="porch", track_id=2, ts=t_pkg + timedelta(seconds=25)))
    await proc.periodic_sweep(now=t_pkg + timedelta(seconds=31))  # now held >= 30s
    assert queue.qsize() == 1
    assert queue.get_nowait().event_type == "PACKAGE_DELIVERED"


@pytest.mark.asyncio
async def test_package_delivered_does_not_fire_twice(tmp_path) -> None:
    bus = EventBus()
    store = AmbientEventStore(tmp_path)
    settings = _settings(package_class="suitcase", package_hold_s=5.0, min_frames=1)
    proc = EventProcessor(bus, store, settings)
    queue = bus.subscribe("ambient")
    t0 = datetime.now(timezone.utc)

    await proc.handle_observation(_obs(class_name="person", zone="porch", track_id=1, ts=t0))
    queue.get_nowait()
    await proc.periodic_sweep(now=t0 + timedelta(seconds=9))
    queue.get_nowait()

    t_pkg = t0 + timedelta(seconds=10)
    await proc.handle_observation(_obs(class_name="suitcase", zone="porch", track_id=2, ts=t_pkg))
    await proc.periodic_sweep(now=t_pkg + timedelta(seconds=6))
    assert queue.qsize() == 1
    queue.get_nowait()

    await proc.periodic_sweep(now=t_pkg + timedelta(seconds=20))
    await proc.periodic_sweep(now=t_pkg + timedelta(seconds=30))
    assert queue.qsize() == 0


# --- current_tracks (VIS-001/002) --------------------------------------

@pytest.mark.asyncio
async def test_current_tracks_empty_before_anything_present(processor) -> None:
    proc, _bus, _store = processor
    assert proc.current_tracks() == []


@pytest.mark.asyncio
async def test_current_tracks_includes_present_track(processor) -> None:
    proc, _bus, _store = processor
    for _ in range(3):  # min_frames=3
        await proc.handle_observation(_obs(camera_id="front_door", zone="porch", track_id=1, class_name="person"))

    tracks = proc.current_tracks()
    assert len(tracks) == 1
    assert tracks[0].camera_id == "front_door"
    assert tracks[0].zone == "porch"
    assert tracks[0].track_id == 1
    assert tracks[0].class_name == "person"
    assert tracks[0].last_seen is not None


@pytest.mark.asyncio
async def test_current_tracks_excludes_unseen_and_gone_tracks(processor) -> None:
    proc, _bus, _store = processor
    # Only 2 of 3 required frames -- stays UNSEEN, never reaches PRESENT.
    await proc.handle_observation(_obs(track_id=1))
    await proc.handle_observation(_obs(track_id=1))
    assert proc.current_tracks() == []

    # A track that became PRESENT then left (GONE) drops out too.
    await proc.handle_observation(_obs(track_id=2))
    for _ in range(2):
        await proc.handle_observation(_obs(track_id=2))
    assert len(proc.current_tracks()) == 1  # track 2 now PRESENT

    await proc.periodic_sweep(now=datetime.now(timezone.utc) + timedelta(seconds=30))
    assert proc.current_tracks() == []

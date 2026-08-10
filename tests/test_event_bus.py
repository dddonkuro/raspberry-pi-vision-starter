"""EventBus (AMB-002/003) -- per-subscriber isolation, drop-oldest
backpressure, topic isolation."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest

from vision_ai.ambient.event_bus import EventBus
from vision_ai.ambient.models import AmbientEvent


def _event(event_id: str = "e1") -> AmbientEvent:
    return AmbientEvent(
        id=event_id, event_type="PERSON_ENTERED_ZONE", timestamp=datetime.now(timezone.utc),
        source="test", zone="porch", entities=[], attributes={}, confidence=0.9,
    )


def test_publish_with_no_subscribers_does_not_raise() -> None:
    bus = EventBus()
    bus.publish("ambient", _event())  # must not raise


@pytest.mark.asyncio
async def test_single_subscriber_receives_event() -> None:
    bus = EventBus()
    queue = bus.subscribe("ambient")
    bus.publish("ambient", _event("e1"))

    received = await asyncio.wait_for(queue.get(), timeout=1)
    assert received.id == "e1"


@pytest.mark.asyncio
async def test_multiple_subscribers_each_receive_the_event() -> None:
    bus = EventBus()
    q1 = bus.subscribe("ambient")
    q2 = bus.subscribe("ambient")
    bus.publish("ambient", _event("e1"))

    assert (await asyncio.wait_for(q1.get(), timeout=1)).id == "e1"
    assert (await asyncio.wait_for(q2.get(), timeout=1)).id == "e1"


@pytest.mark.asyncio
async def test_topics_are_isolated() -> None:
    bus = EventBus()
    ambient_queue = bus.subscribe("ambient")
    other_queue = bus.subscribe("other")
    bus.publish("ambient", _event("e1"))

    assert (await asyncio.wait_for(ambient_queue.get(), timeout=1)).id == "e1"
    assert other_queue.qsize() == 0


@pytest.mark.asyncio
async def test_publish_order_is_preserved() -> None:
    bus = EventBus()
    queue = bus.subscribe("ambient")
    for i in range(5):
        bus.publish("ambient", _event(f"e{i}"))

    received_ids = [(await queue.get()).id for _ in range(5)]
    assert received_ids == [f"e{i}" for i in range(5)]


@pytest.mark.asyncio
async def test_full_queue_drops_oldest_not_newest() -> None:
    bus = EventBus(queue_maxsize=2)
    queue = bus.subscribe("ambient")
    bus.publish("ambient", _event("e1"))
    bus.publish("ambient", _event("e2"))
    bus.publish("ambient", _event("e3"))  # queue full at e1,e2 -- e1 should be dropped

    assert queue.qsize() == 2
    remaining = [(await queue.get()).id, (await queue.get()).id]
    assert remaining == ["e2", "e3"]


@pytest.mark.asyncio
async def test_one_slow_subscriber_does_not_block_another() -> None:
    bus = EventBus(queue_maxsize=1)
    slow_queue = bus.subscribe("ambient")
    fast_queue = bus.subscribe("ambient")

    for i in range(3):
        bus.publish("ambient", _event(f"e{i}"))
        if i == 0:
            # Drain fast_queue promptly after the first publish, simulating
            # a consumer that keeps up -- slow_queue is never drained here.
            await fast_queue.get()

    # publish() never blocked despite slow_queue overflowing (maxsize=1,
    # 3 publishes, 0 drains) -- it just kept the newest, drop-oldest.
    assert slow_queue.qsize() == 1
    assert (await slow_queue.get()).id == "e2"
    # The fast subscriber, having drained promptly, isn't stuck behind
    # the slow one and still gets the latest event too.
    assert (await asyncio.wait_for(fast_queue.get(), timeout=1)).id == "e2"

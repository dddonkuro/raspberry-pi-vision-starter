"""In-process asyncio event bus (AMB-002, AMB-003).

Each subscriber gets its own bounded queue and drains it at its own pace;
a slow or failing subscriber drops its own oldest items rather than
blocking publishers or other subscribers (NFR-003) -- publishing is a
non-blocking ``put_nowait`` with drop-oldest-on-full, never an ``await``
that could stall the publisher on a stuck consumer. Publish order per
topic is preserved (each subscriber's queue is FIFO).

An asyncio in-process implementation is explicitly acceptable for MVP
(AMB-002) -- no external broker, no persistence in the bus itself
(persistence is ``AmbientEventStore``'s job, and it's always subscribed
first so a slow downstream consumer can never cause an event to go
unrecorded).
"""
from __future__ import annotations

import asyncio
import logging
from collections import defaultdict

from .models import AmbientEvent

LOGGER = logging.getLogger(__name__)

DEFAULT_QUEUE_MAXSIZE = 256


class EventBus:
    def __init__(self, queue_maxsize: int = DEFAULT_QUEUE_MAXSIZE) -> None:
        self._queue_maxsize = queue_maxsize
        self._subscribers: dict[str, list[asyncio.Queue[AmbientEvent]]] = defaultdict(list)

    def subscribe(self, topic: str) -> "asyncio.Queue[AmbientEvent]":
        queue: asyncio.Queue[AmbientEvent] = asyncio.Queue(maxsize=self._queue_maxsize)
        self._subscribers[topic].append(queue)
        return queue

    def publish(self, topic: str, event: AmbientEvent) -> None:
        for queue in self._subscribers.get(topic, []):
            self._put_dropping_oldest(queue, event)

    def _put_dropping_oldest(self, queue: "asyncio.Queue[AmbientEvent]", event: AmbientEvent) -> None:
        try:
            queue.put_nowait(event)
            return
        except asyncio.QueueFull:
            pass
        try:
            queue.get_nowait()
            LOGGER.warning("Event bus subscriber queue full -- dropped oldest event.")
        except asyncio.QueueEmpty:
            pass
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            LOGGER.warning("Event bus subscriber queue still full after drop -- event lost.")

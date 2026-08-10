"""Composition root for the ambient event layer -- mirrors
``agent/composition.py``'s pattern (one place bus -> store -> processor ->
adapter -> proactive policy get wired together, NFR-006/NFR-008).

Everything asyncio-side (EventProcessor's queue-draining loop, its
periodic sweep, and the notification consumer) runs on ``AgentRuntime``'s
existing loop -- Phase 1's "one asyncio loop total" design -- not a second,
uncoordinated one. ``build_ambient_layer`` schedules all three via
``asyncio.run_coroutine_threadsafe`` and returns immediately; the caller
(``guardian.py``) doesn't need to await anything.

``AmbientComponents.on_notify`` is deliberately mutable and unset at
construction, set by the caller afterward -- the exact same pattern
``ReminderScheduler.on_fire`` already established in Phase 2, for the same
reason: the thing that can actually speak a notification
(``RealtimeVoiceAgent``) doesn't exist yet at the point the ambient layer
is built (it needs ``AgentRuntime``, built even earlier). See guardian.py's
``ChildSafetyMonitor.__init__``.
"""
from __future__ import annotations

import asyncio
import logging
import queue as queue_module
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from ..perception.adapter import PerceptionAdapter
from .event_bus import DEFAULT_QUEUE_MAXSIZE, EventBus
from .event_processor import EventProcessor
from .models import AmbientEvent
from .proactive import ProactivePolicy
from .store import AmbientEventStore

if TYPE_CHECKING:
    import concurrent.futures

    from ..agent.runtime import AgentRuntime
    from ..config import Settings
    from ..multi_camera import CameraWorker

LOGGER = logging.getLogger(__name__)

SWEEP_INTERVAL_S = 2.0


class AmbientComponents:
    def __init__(
        self,
        adapter: PerceptionAdapter,
        event_processor: EventProcessor,
        event_bus: EventBus,
        event_store: AmbientEventStore,
        proactive_policy: ProactivePolicy,
    ) -> None:
        self.adapter = adapter
        self.event_processor = event_processor
        self.event_bus = event_bus
        self.event_store = event_store
        self.proactive_policy = proactive_policy
        # Set by the caller once something that can speak exists -- see
        # module docstring.
        self.on_notify: Callable[[AmbientEvent], None] | None = None
        # The three run_coroutine_threadsafe futures for the background
        # loops (processor drain, periodic sweep, notify) -- cancelled in
        # stop() so they don't outlive the agent runtime's loop as
        # zombie tasks (harmless but noisy: asyncio logs "Task was
        # destroyed but it is pending!" for each one otherwise).
        self._background_futures: list["concurrent.futures.Future"] = []

    def start(self) -> None:
        self.adapter.start()

    def stop(self) -> None:
        self.adapter.stop()
        for future in self._background_futures:
            future.cancel()


def build_ambient_layer(
    settings: "Settings",
    workers: dict[str, "CameraWorker"],
    agent_runtime: "AgentRuntime",
    assistant_dir: Path,
) -> AmbientComponents:
    bus = EventBus()
    store = AmbientEventStore(assistant_dir, retention_days=settings.ambient.event_retention_days)
    processor = EventProcessor(bus, store, settings.ambient)

    observation_queue: "queue_module.Queue" = queue_module.Queue(maxsize=DEFAULT_QUEUE_MAXSIZE)
    adapter = PerceptionAdapter.for_settings(workers, settings, observation_queue)

    proactive_policy = ProactivePolicy(settings.proactive, settings.local_timezone)
    components = AmbientComponents(adapter, processor, bus, store, proactive_policy)

    components._background_futures = [
        asyncio.run_coroutine_threadsafe(processor.run_forever(observation_queue), agent_runtime.loop),
        asyncio.run_coroutine_threadsafe(_sweep_forever(processor), agent_runtime.loop),
        asyncio.run_coroutine_threadsafe(_notify_forever(bus, proactive_policy, components), agent_runtime.loop),
    ]

    return components


async def _sweep_forever(processor: EventProcessor, interval_s: float = SWEEP_INTERVAL_S) -> None:
    while True:
        await asyncio.sleep(interval_s)
        try:
            await processor.periodic_sweep()
        except Exception as exc:
            LOGGER.warning("Ambient periodic sweep failed: %s", exc)


async def _notify_forever(bus: EventBus, policy: ProactivePolicy, components: AmbientComponents) -> None:
    subscriber_queue = bus.subscribe("ambient")
    while True:
        event = await subscriber_queue.get()
        if not policy.should_notify(event):
            continue
        handler = components.on_notify
        if handler is None:
            continue
        try:
            handler(event)
        except Exception as exc:
            LOGGER.warning("Ambient notification handler failed: %s", exc)

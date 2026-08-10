"""Composition root for the visual memory layer (MEM-004, Phase 7) --
mirrors ``ambient/composition.py``'s pattern: a second, independent
subscriber to the *same* ambient event bus (``EventBus.subscribe("ambient")``
hands back a fresh queue each call -- see ``event_bus.py``'s module
docstring: "each subscriber gets its own bounded queue"), draining on the
same ``AgentRuntime`` loop as everything else (Phase 1's "one asyncio loop
total" design).

Built *after* ``build_ambient_layer`` (needs its ``event_bus``) -- see
``guardian.py``'s ``ChildSafetyMonitor.__init__`` for the exact ordering,
and ``tools/vision.py``'s ``VisionMemoryContext`` docstring for why the
``vision.*`` query tools (registered earlier, inside ``build_agent_runtime``)
get their store/processor references wired in after this returns rather
than passed in at registration time.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

from .recorder import VisualMemoryRecorder
from .visual_store import VisualObservationStore

if TYPE_CHECKING:
    import concurrent.futures

    from ..agent.runtime import AgentRuntime
    from ..ambient.composition import AmbientComponents
    from ..config import Settings
    from ..multi_camera import CameraWorker


class MemoryComponents:
    def __init__(self, store: VisualObservationStore) -> None:
        self.store = store
        # Same "stash the future so stop() can cancel it" pattern as
        # AmbientComponents._background_futures -- see that class's
        # docstring for why (avoids noisy "Task was destroyed but it is
        # pending!" logging on shutdown).
        self._background_future: "concurrent.futures.Future | None" = None

    def stop(self) -> None:
        if self._background_future is not None:
            self._background_future.cancel()


def build_memory_layer(
    settings: "Settings",
    workers: "dict[str, CameraWorker]",
    ambient: "AmbientComponents",
    agent_runtime: "AgentRuntime",
    assistant_dir: Path,
) -> MemoryComponents:
    store = VisualObservationStore(assistant_dir, retention_days=settings.memory.visual_retention_days)
    recorder = VisualMemoryRecorder(store, workers, assistant_dir / "visual_snapshots")

    components = MemoryComponents(store)
    subscriber_queue = ambient.event_bus.subscribe("ambient")
    components._background_future = asyncio.run_coroutine_threadsafe(
        recorder.run_forever(subscriber_queue), agent_runtime.loop
    )
    return components

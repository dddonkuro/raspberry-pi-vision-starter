"""Composition root for the automation engine (Phase 8) -- mirrors
``memory/composition.py``'s pattern: a third, independent subscriber to
the ambient event bus (for AMBIENT_EVENT-triggered rules), plus its own
APScheduler (for SCHEDULE-triggered rules), both driven off the same
``AgentRuntime`` loop as everything else (Phase 1's "one asyncio loop
total" design).

Built *after* ``build_ambient_layer`` (needs its ``event_bus``), the same
ordering ``guardian.py`` already establishes for ``build_memory_layer``.
Unlike that composition function, ``AutomationEngine.start()`` re-arms
persisted cron jobs immediately -- there's nothing camera-related to wait
for, so ``guardian.py`` calls it right after construction, matching
``ReminderScheduler.start()``'s precedent rather than
``AmbientComponents.start()``'s (which specifically waits for ``run()``
to start the camera-reading thread it needs).
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import TYPE_CHECKING

from .engine import AutomationEngine
from .store import AutomationRuleStore

if TYPE_CHECKING:
    import concurrent.futures

    from ..agent.runtime import AgentRuntime
    from ..ambient.composition import AmbientComponents
    from ..config import Settings


class AutomationComponents:
    def __init__(self, store: AutomationRuleStore, engine: AutomationEngine) -> None:
        self.store = store
        self.engine = engine
        # Same "stash the future so stop() can cancel it" pattern as
        # AmbientComponents/MemoryComponents -- avoids noisy "Task was
        # destroyed but it is pending!" logging on shutdown.
        self._background_future: "concurrent.futures.Future | None" = None

    def start(self) -> None:
        self.engine.start()

    def stop(self) -> None:
        if self._background_future is not None:
            self._background_future.cancel()
        self.engine.stop()


def build_automation_layer(
    settings: "Settings", ambient: "AmbientComponents", agent_runtime: "AgentRuntime", assistant_dir: Path
) -> AutomationComponents:
    store = AutomationRuleStore(assistant_dir)
    engine = AutomationEngine(store, agent_runtime, settings.local_timezone)

    components = AutomationComponents(store, engine)
    subscriber_queue = ambient.event_bus.subscribe("ambient")
    components._background_future = asyncio.run_coroutine_threadsafe(
        engine.run_forever(subscriber_queue), agent_runtime.loop
    )
    return components

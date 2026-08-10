"""The memory retrieval router (TDD §10): "the retrieval router therefore
chooses by question shape before it chooses by relevance (MEM-005,
MEM-006)."

By the time a query reaches this module, the model has already done the
shape-classification TDD's table describes -- ``vision.search_memory``'s
args (zone/object_class/after/before vs. ``text``) are structured fields
the model fills in itself, not free natural language this module has to
parse. So the only routing decision actually left here is: does ``text``
get treated as a semantic-similarity query (MEM-006, embed + rank) or a
plain substring prefilter (MEM-005-adjacent, always available)? Today it's
always the latter -- ``settings.memory.vector_enabled`` is off by default
(see config.py's ``MemorySettings`` docstring for why embeddings aren't
built yet), and this function's job is to be the one seam a future
vector-ranking pass slots into (embed ``text``, prefilter via
``store.search`` the same as now, re-rank the candidates by similarity)
without every caller of ``vision.search_memory`` needing to change.
"""
from __future__ import annotations

from dataclasses import dataclass

from .models import VisualObservation
from .visual_store import VisualObservationStore


@dataclass(frozen=True)
class VisualMemoryQuery:
    zone: str | None = None
    object_class: str | None = None
    after: str | None = None
    before: str | None = None
    text: str | None = None
    limit: int = 20


def search_visual_memory(store: VisualObservationStore, query: VisualMemoryQuery) -> list[VisualObservation]:
    return store.search(
        zone=query.zone, object_class=query.object_class, after=query.after,
        before=query.before, text=query.text, limit=query.limit,
    )

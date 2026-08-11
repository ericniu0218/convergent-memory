"""Semantic search over a replica's converged state.

Default surface: entries that are **live**, **active** (not superseded),
and **not currently in conflict**. Conflicting entries are withheld
deliberately — an unresolved contradiction is precisely the case where
returning one side as if it were the answer would be wrong. Pass
``include_history=True`` to see everything the replica knows: removed,
superseded, and conflicting entries alike, each labelled.

"Currently in conflict" is evaluated against live state rather than being
a sticky mark: an entry is conflicted iff it has a ``conflicts_with`` edge
to a *counterpart that is itself still live and active*. So resolving a
conflict (superseding the loser) returns the winner to the default surface
automatically, while the edge survives as provenance.

Embeddings are cached per entry id. Entry content is immutable in this
data model — "changing" a memory inserts a new entry plus a supersedes
edge — so a cached vector can never go stale. New and merged-in entries
are embedded in one batch per search.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import numpy as np

from ..semantic.embedder import Embedder

if TYPE_CHECKING:
    from convergent_memory import Entry, EntryId, Replica


@dataclass(frozen=True)
class SearchResult:
    """One ranked hit. ``entry`` is the full entry view from the core."""

    entry: "Entry"
    similarity: float
    conflicted: bool

    @property
    def content(self) -> str:
        return self.entry.content

    @property
    def id(self) -> "EntryId":
        return self.entry.id

    @property
    def status(self) -> str:
        return self.entry.status


class MemoryQuery:
    """Semantic search bound to one replica.

    The replica is read live on every call, so results always reflect
    whatever has been merged in so far — no index to rebuild or invalidate
    after sync.
    """

    def __init__(self, replica: "Replica", embedder: Embedder) -> None:
        self._replica = replica
        self._embedder = embedder
        self._cache: dict["EntryId", np.ndarray] = {}

    def conflicted_ids(self) -> set["EntryId"]:
        """Entries with an unresolved conflict against a live active peer."""
        usable = {
            e.id for e in self._replica.all_entries() if e.live and e.status == "active"
        }
        conflicted: set["EntryId"] = set()
        for edge in self._replica.edges():
            if edge.kind != "conflicts_with":
                continue
            if edge.from_id in usable and edge.to_id in usable:
                conflicted.add(edge.from_id)
                conflicted.add(edge.to_id)
        return conflicted

    def _vectors_for(self, entries: list["Entry"]) -> np.ndarray:
        missing = [e for e in entries if e.id not in self._cache]
        if missing:
            fresh = self._embedder.embed([e.content for e in missing])
            for entry, vector in zip(missing, fresh):
                self._cache[entry.id] = vector
        return np.stack([self._cache[e.id] for e in entries])

    def search(
        self,
        text: str,
        top_k: int = 5,
        *,
        include_history: bool = False,
        min_similarity: float = 0.0,
    ) -> list[SearchResult]:
        """Rank entries by cosine similarity to ``text``.

        With ``include_history=False`` (default) only live, active,
        non-conflicting entries are searched. With ``include_history=True``
        every known entry is searched, including removed, superseded, and
        conflicting ones — inspect ``result.entry.live``,
        ``result.status``, and ``result.conflicted`` to tell them apart.
        """
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        conflicted = self.conflicted_ids()
        if include_history:
            entries = self._replica.all_entries()
        else:
            entries = [
                e for e in self._replica.active_entries() if e.id not in conflicted
            ]
        if not entries:
            return []

        query_vector = self._embedder.embed([text])[0]
        similarities = self._vectors_for(entries) @ query_vector

        results = [
            SearchResult(
                entry=entry,
                similarity=float(similarity),
                conflicted=entry.id in conflicted,
            )
            for entry, similarity in zip(entries, similarities)
            if float(similarity) >= min_similarity
        ]
        results.sort(key=lambda r: r.similarity, reverse=True)
        return results[:top_k]

    def best(self, text: str, *, min_similarity: float = 0.0) -> Optional[SearchResult]:
        """The single best non-conflicting match, or None."""
        hits = self.search(text, top_k=1, min_similarity=min_similarity)
        return hits[0] if hits else None

"""Semantic conflict detection over converged CRDT state.

What this layer does and does not guarantee — stated plainly:

The Rust core's convergence is *provable*: replicas reach identical state,
verified by exhaustive property tests. This layer is *heuristic*. It flags
pairs of active entries that

1. were written **causally concurrently** — a fact, read from the CRDT's
   per-entry insert-time contexts (``causal_relation == "concurrent"``),
   not inferred from timestamps; and
2. are **embedding-similar** above a threshold — a proxy for "about the
   same thing".

Embedding similarity is not contradiction detection. It has false
positives (similar but compatible entries — "deploy uses us-east-1" vs
"backups also live in us-east-1") and false negatives (contradictions
phrased dissimilarly). A flagged pair means **"needs resolution"**, never
"resolved"; resolution is a separate, explicit act (see :func:`resolve`).
An NLI- or LLM-based contradiction classifier can replace the similarity
proxy behind the same :class:`~.embedder.Embedder`-shaped seam.

Scanning is O(n²) in active entries (embeddings are computed once and
compared vectorized; the causal check is a per-surviving-pair core call).
Fine for the MVP; blocking/ANN pre-filtering is the obvious scaling lever.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING, Iterable

from .embedder import Embedder

if TYPE_CHECKING:
    from convergent_memory import EntryId, Replica


@dataclass(frozen=True)
class ConflictCandidate:
    """A pair of concurrently written, semantically similar active entries."""

    a: "EntryId"
    b: "EntryId"
    content_a: str
    content_b: str
    similarity: float


class ConflictDetector:
    """Scans a replica's converged active set for conflict candidates.

    ``similarity_threshold`` trades false positives against false
    negatives; 0.75 is a reasonable default for MiniLM-class models, where
    contradictory near-paraphrases ("deploy target is us-east-1" /
    "deploy target is us-west-2") score high and merely related content
    scores mid-range.
    """

    def __init__(self, embedder: Embedder, similarity_threshold: float = 0.75) -> None:
        if not 0.0 < similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in (0, 1]")
        self._embedder = embedder
        self._threshold = similarity_threshold

    def scan(self, replica: "Replica") -> list[ConflictCandidate]:
        """Conflict candidates among active entries, most similar first.

        Pairs already carrying a ``conflicts_with`` edge (from any replica
        — the flags converge like all CRDT data) are skipped, so repeated
        scans don't re-report known conflicts.
        """
        entries = replica.active_entries()
        if len(entries) < 2:
            return []

        already_flagged = {
            frozenset((edge.from_id, edge.to_id))
            for edge in replica.edges()
            if edge.kind == "conflicts_with"
        }

        vectors = self._embedder.embed([e.content for e in entries])
        similarities = vectors @ vectors.T

        candidates: list[ConflictCandidate] = []
        for (i, ea), (j, eb) in combinations(enumerate(entries), 2):
            if frozenset((ea.id, eb.id)) in already_flagged:
                continue
            similarity = float(similarities[i, j])
            if similarity < self._threshold:
                continue
            if replica.causal_relation(ea.id, eb.id) != "concurrent":
                continue
            candidates.append(
                ConflictCandidate(
                    a=ea.id,
                    b=eb.id,
                    content_a=ea.content,
                    content_b=eb.content,
                    similarity=similarity,
                )
            )
        candidates.sort(key=lambda c: c.similarity, reverse=True)
        return candidates

    def flag(self, replica: "Replica", candidates: Iterable[ConflictCandidate]) -> int:
        """Record candidates as ``conflicts_with`` provenance edges.

        The flags are ordinary CRDT writes: they gossip to every replica
        through the same merge machinery as the entries themselves.
        Returns the number of edges written.
        """
        flagged = 0
        for candidate in candidates:
            if replica.flag_conflict(candidate.a, candidate.b):
                flagged += 1
        return flagged

    def scan_and_flag(self, replica: "Replica") -> list[ConflictCandidate]:
        candidates = self.scan(replica)
        self.flag(replica, candidates)
        return candidates


def resolve(replica: "Replica", candidate: ConflictCandidate, keep: "EntryId") -> bool:
    """Resolve a flagged conflict by superseding the losing entry.

    ``keep`` must be one of the candidate's entries. The loser is marked
    superseded (dropping it from the active query surface everywhere, once
    synced); the ``conflicts_with`` edge remains as provenance of why.
    This is an explicit decision by the caller — the detector itself never
    picks a winner.
    """
    if keep == candidate.a:
        lose = candidate.b
    elif keep == candidate.b:
        lose = candidate.a
    else:
        raise ValueError("keep must be one of the candidate's entries")
    return replica.set_status(lose, "superseded")

"""Semantic conflict detection over converged CRDT state."""

from .detector import ConflictCandidate, ConflictDetector, resolve
from .embedder import Embedder, FastEmbedEmbedder, HashingEmbedder

__all__ = [
    "ConflictCandidate",
    "ConflictDetector",
    "Embedder",
    "FastEmbedEmbedder",
    "HashingEmbedder",
    "resolve",
]

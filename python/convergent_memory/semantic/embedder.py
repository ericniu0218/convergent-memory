"""Text embedding backends for semantic conflict detection.

The detector needs exactly one operation: batch-embed strings into
L2-normalized vectors, so cosine similarity is a plain dot product.
Anything satisfying :class:`Embedder` plugs in — including a future
NLI/LLM-based contradiction scorer wrapped to the same shape.

Backends:

- :class:`FastEmbedEmbedder` — a real local sentence-embedding model
  (ONNX MiniLM via ``fastembed``). No API calls and no torch dependency;
  reproducible offline after the one-time model download.
- :class:`HashingEmbedder` — deterministic token-hashing bag-of-words,
  dependency-light, for unit tests. Its "similarity" is token overlap,
  nothing more; never use it for real detection quality.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol, Sequence

import numpy as np


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return an (n, d) float32 array of L2-normalized embeddings."""
        ...


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return (matrix / norms).astype(np.float32)


class HashingEmbedder:
    """Token-hashing bag-of-words vectors (test double)."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in re.findall(r"\w+", text.lower()):
                digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
                out[i, int.from_bytes(digest, "little") % self.dim] += 1.0
        return _l2_normalize(out)


class FastEmbedEmbedder:
    """Local ONNX sentence-embedding model via ``fastembed``.

    Requires the ``semantic`` extra (``pip install 'convergent-memory[semantic]'``).
    The first instantiation downloads the model to the local HuggingFace
    cache; every run after that is fully offline.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from fastembed import TextEmbedding  # deferred import: optional heavy dep

        self._model = TextEmbedding(model_name=model_name)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.array(list(self._model.embed(list(texts))), dtype=np.float32)
        if vectors.size == 0:
            return np.zeros((0, 1), dtype=np.float32)
        return _l2_normalize(vectors)

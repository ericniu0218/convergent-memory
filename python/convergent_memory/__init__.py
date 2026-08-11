"""Convergent memory: CRDT-backed shared memory for concurrent AI agents.

The Rust core (``convergent_memory_core``) provides the provable part —
structural convergence of all replicas. This package adds the layers that
are heuristic by nature and iterate faster in Python: semantic conflict
detection over converged state, and (coming) semantic query.
"""

from convergent_memory._core import Edge, Entry, EntryId, Replica, StoreState

__all__ = ["Edge", "Entry", "EntryId", "Replica", "StoreState"]

"""Tests for the semantic conflict detection layer.

Unit tests use the deterministic HashingEmbedder (token overlap) so no
model download is needed; the detector's *logic* — causal gating, flag
convergence, dedup, resolution — is what's under test. One integration
test runs the real fastembed model when the optional dependency is
installed.
"""

import pytest

from convergent_memory import Replica
from convergent_memory.semantic import (
    ConflictDetector,
    HashingEmbedder,
    resolve,
)

EAST = "deploy target is us-east-1"
WEST = "deploy target is us-west-2"


def detector(threshold: float = 0.5) -> ConflictDetector:
    # HashingEmbedder similarity is token overlap; EAST/WEST share
    # 4 of 6 tokens (cosine ~0.67), unrelated sentences share ~0.
    return ConflictDetector(HashingEmbedder(), similarity_threshold=threshold)


def concurrent_pair(text_a: str, text_b: str):
    """Two replicas write without seeing each other, then fully sync."""
    a, b = Replica(1), Replica(2)
    x = a.insert(text_a, 0.9)
    y = b.insert(text_b, 0.9)
    a.apply_remote(b.snapshot())
    b.apply_remote(a.snapshot())
    return a, b, x, y


def test_concurrent_similar_entries_flagged_and_flag_converges():
    a, b, x, y = concurrent_pair(EAST, WEST)
    candidates = detector().scan_and_flag(a)

    assert len(candidates) == 1
    c = candidates[0]
    assert {c.a, c.b} == {x, y}
    assert c.similarity > 0.5

    # The flag is ordinary CRDT data: it reaches the other replica by sync.
    b.apply_remote(a.snapshot())
    assert any(e.kind == "conflicts_with" for e in b.edges_of(x))


def test_causally_ordered_entries_are_not_conflicts():
    # Same contradictory-looking contents, but written SEQUENTIALLY:
    # replica 2 saw the first entry before writing the second. That's a
    # revision, not a conflict — only true concurrency gets flagged.
    a, b = Replica(1), Replica(2)
    a.insert(EAST, 0.9)
    b.apply_remote(a.snapshot())
    b.insert(WEST, 0.9)
    a.apply_remote(b.snapshot())

    assert detector().scan(a) == []


def test_concurrent_but_dissimilar_entries_are_not_conflicts():
    a, _, _, _ = concurrent_pair(EAST, "the demo starts at noon on Friday")
    assert detector().scan(a) == []


def test_already_flagged_pairs_are_not_rereported():
    a, _, _, _ = concurrent_pair(EAST, WEST)
    det = detector()
    assert len(det.scan_and_flag(a)) == 1
    assert det.scan(a) == []


def test_superseded_entries_are_excluded():
    a, _, _, y = concurrent_pair(EAST, WEST)
    a.set_status(y, "superseded")
    assert detector().scan(a) == []


def test_resolve_supersedes_the_loser_and_keeps_provenance():
    a, _, x, y = concurrent_pair(EAST, WEST)
    det = detector()
    candidate = det.scan_and_flag(a)[0]

    assert resolve(a, candidate, keep=x)
    assert a.get(x).status == "active"
    assert a.get(y).status == "superseded"
    assert [e.content for e in a.active_entries()] == [EAST]
    # The conflict edge survives as provenance of the resolution.
    assert any(e.kind == "conflicts_with" for e in a.edges_of(y))

    with pytest.raises(ValueError):
        resolve(a, candidate, keep=Replica(9).insert("elsewhere"))


def test_threshold_validation():
    with pytest.raises(ValueError):
        ConflictDetector(HashingEmbedder(), similarity_threshold=0.0)
    with pytest.raises(ValueError):
        ConflictDetector(HashingEmbedder(), similarity_threshold=1.5)


def _fastembed_available() -> bool:
    try:
        import fastembed  # noqa: F401

        return True
    except ImportError:
        return False


@pytest.mark.skipif(not _fastembed_available(), reason="fastembed not installed")
def test_real_model_flags_contradiction_but_not_unrelated_content():
    from convergent_memory.semantic import FastEmbedEmbedder

    # Three agents write concurrently: two contradictory deploy targets and
    # one unrelated note. Full sync afterwards.
    a, b, c = Replica(1), Replica(2), Replica(3)
    x = a.insert(EAST, 0.9)
    y = b.insert(WEST, 0.9)
    c.insert("the standup meeting moved to 10am", 0.9)
    for src in (b, c):
        a.apply_remote(src.snapshot())

    det = ConflictDetector(FastEmbedEmbedder(), similarity_threshold=0.75)
    candidates = det.scan(a)

    assert len(candidates) == 1
    assert {candidates[0].a, candidates[0].b} == {x, y}

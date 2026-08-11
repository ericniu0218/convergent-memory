"""Tests for the semantic query interface.

Unit tests use the deterministic HashingEmbedder (token overlap) so they
need no model download; what's under test is the *surface policy* — which
entries are visible by default, what history exposes, and how conflict
state gates results. One integration test uses the real model.
"""

import pytest

from convergent_memory import Replica
from convergent_memory.query import MemoryQuery
from convergent_memory.semantic import ConflictDetector, HashingEmbedder, resolve

EAST = "deploy target is us-east-1"
WEST = "deploy target is us-west-2"
STANDUP = "the standup meeting moved to 10am"


def query_for(replica: Replica) -> MemoryQuery:
    return MemoryQuery(replica, HashingEmbedder())


def test_search_ranks_by_similarity():
    r = Replica(1)
    r.insert(EAST, 0.9)
    r.insert(STANDUP, 0.9)

    hits = query_for(r).search("deploy target region")
    assert hits[0].content == EAST
    assert hits[0].similarity > hits[-1].similarity


def test_superseded_and_removed_entries_are_hidden_by_default():
    r = Replica(1)
    old = r.insert("v1 deploy notes", 0.9)
    r.supersede(old, "v2 deploy notes", 0.9)
    gone = r.insert("temporary deploy scratch", 0.9)
    r.remove(gone)

    q = query_for(r)
    contents = [h.content for h in q.search("deploy notes", top_k=10)]
    assert contents == ["v2 deploy notes"]

    # History shows everything, labelled.
    history = q.search("deploy", top_k=10, include_history=True)
    by_content = {h.content: h for h in history}
    assert set(by_content) == {"v1 deploy notes", "v2 deploy notes", "temporary deploy scratch"}
    assert by_content["v1 deploy notes"].status == "superseded"
    assert by_content["temporary deploy scratch"].entry.live is False


def test_conflicting_entries_are_withheld_until_resolved():
    a, b = Replica(1), Replica(2)
    x = a.insert(EAST, 0.9)
    b.insert(WEST, 0.9)
    a.apply_remote(b.snapshot())

    detector = ConflictDetector(HashingEmbedder(), similarity_threshold=0.5)
    candidate = detector.scan_and_flag(a)[0]

    q = query_for(a)
    # Both sides of an unresolved contradiction are withheld: returning
    # either one as "the answer" would be wrong.
    assert q.search("deploy target", top_k=10) == []
    assert q.conflicted_ids() == {candidate.a, candidate.b}

    # Full history still exposes them, flagged.
    history = q.search("deploy target", top_k=10, include_history=True)
    assert len(history) == 2
    assert all(h.conflicted for h in history)

    # Resolving returns the winner to the default surface; the loser stays
    # out as superseded, and the provenance edge survives.
    resolve(a, candidate, keep=x)
    assert [h.content for h in q.search("deploy target", top_k=10)] == [EAST]
    assert q.conflicted_ids() == set()
    assert any(e.kind == "conflicts_with" for e in a.edges_of(x))


def test_results_reflect_merged_state_without_reindexing():
    a, b = Replica(1), Replica(2)
    a.insert(STANDUP, 0.9)
    b.insert(EAST, 0.9)

    q = query_for(a)
    assert q.search("deploy target", top_k=1)[0].content == STANDUP

    a.apply_remote(b.snapshot())
    assert q.search("deploy target", top_k=1)[0].content == EAST


def test_top_k_and_min_similarity_filters():
    r = Replica(1)
    r.insert(EAST, 0.9)
    r.insert(WEST, 0.9)
    r.insert(STANDUP, 0.9)

    q = query_for(r)
    assert len(q.search("deploy target", top_k=2)) == 2
    # Nothing overlaps this query's tokens, so everything is filtered out.
    assert q.search("unrelated vocabulary", min_similarity=0.5) == []

    with pytest.raises(ValueError):
        q.search("x", top_k=0)


def test_best_and_empty_store():
    r = Replica(1)
    q = query_for(r)
    assert q.search("anything") == []
    assert q.best("anything") is None

    r.insert(EAST, 0.9)
    assert q.best("deploy target").content == EAST


def _fastembed_available() -> bool:
    try:
        import fastembed  # noqa: F401

        return True
    except ImportError:
        return False


@pytest.mark.skipif(not _fastembed_available(), reason="fastembed not installed")
def test_real_model_semantic_search_matches_paraphrase():
    from convergent_memory.semantic import FastEmbedEmbedder

    r = Replica(1)
    r.insert("the production database runs PostgreSQL 16", 0.9)
    r.insert("the standup meeting moved to 10am", 0.9)
    r.insert("CI runs on GitHub Actions", 0.9)

    q = MemoryQuery(r, FastEmbedEmbedder())
    # Paraphrase with no shared content words — real embeddings should
    # still rank the database entry first (a keyword search would not).
    hit = q.best("which relational engine backs prod?")
    assert hit is not None
    assert hit.content == "the production database runs PostgreSQL 16"

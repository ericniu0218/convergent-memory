"""End-to-end smoke tests for the convergent_memory native bindings.

These exercise the Python-facing surface: concurrent writes converging via
snapshot and delta sync, supersede/conflict provenance, true causality
queries, and the bytes round-trip. Exhaustive CRDT correctness lives in the
Rust property suite; this file proves the boundary works.
"""

import pytest

from convergent_memory import Replica, StoreState


def test_concurrent_inserts_converge():
    a, b = Replica(1), Replica(2)
    a.insert("deploy target is us-east-1", 0.9)
    b.insert("deploy target is us-west-2", 0.8)

    a.apply_remote(b.snapshot())
    b.apply_remote(a.snapshot())

    contents_a = {e.content for e in a.active_entries()}
    contents_b = {e.content for e in b.active_entries()}
    assert contents_a == contents_b == {
        "deploy target is us-east-1",
        "deploy target is us-west-2",
    }


def test_delta_sync_path():
    a, b = Replica(1), Replica(2)
    a.insert("one")
    delta = a.take_pending_delta()
    assert delta is not None
    assert delta.item_count() > 0

    b.apply_remote_delta(delta)
    assert [e.content for e in b.active_entries()] == ["one"]
    # Nothing new since the take.
    assert a.take_pending_delta() is None


def test_supersede_and_active_filter():
    r = Replica(1)
    old = r.insert("v1", 0.5)
    new = r.supersede(old, "v2", 0.9)
    assert new is not None

    assert [e.content for e in r.active_entries()] == ["v2"]
    assert r.get(old).status == "superseded"
    assert len(r.all_entries()) == 2
    assert [e.kind for e in r.edges_of(old)] == ["supersedes"]


def test_causal_relation():
    a, b = Replica(1), Replica(2)

    # Sequential: b writes after seeing a's entry.
    x = a.insert("x")
    b.apply_remote(a.snapshot())
    y = b.insert("y")
    a.apply_remote(b.snapshot())
    assert a.causal_relation(x, y) == "before"
    assert a.causal_relation(y, x) == "after"
    assert a.causal_relation(x, x) == "equal"

    # Concurrent: neither writer saw the other's entry.
    p = a.insert("p")
    q = b.insert("q")
    a.apply_remote(b.snapshot())
    assert a.causal_relation(p, q) == "concurrent"

    # Unknown entry -> None.
    stranger = Replica(9).insert("elsewhere")
    assert a.causal_relation(x, stranger) is None


def test_flag_conflict():
    a, b = Replica(1), Replica(2)
    x = a.insert("us-east-1")
    y = b.insert("us-west-2")

    assert not a.flag_conflict(x, y)  # y unknown at a yet
    a.apply_remote(b.snapshot())
    assert a.flag_conflict(x, y)
    assert [e.kind for e in a.edges_of(x)] == ["conflicts_with"]


def test_state_bytes_round_trip():
    a = Replica(1)
    a.insert("persist me", 0.7)
    blob = a.snapshot().to_bytes()
    assert isinstance(blob, bytes)

    b = Replica(2)
    b.apply_remote(StoreState.from_bytes(blob))
    entries = b.active_entries()
    assert [e.content for e in entries] == ["persist me"]
    assert entries[0].confidence == pytest.approx(0.7)
    assert entries[0].author == 1


def test_remove_and_restore():
    r = Replica(1)
    i = r.insert("temp")
    r.remove(i)
    assert r.active_entries() == []
    assert not r.is_live(i)
    assert r.knows(i)

    assert r.restore(i)
    assert [e.content for e in r.active_entries()] == ["temp"]


def test_entry_id_identity_and_hashing():
    r = Replica(7)
    i = r.insert("x")
    assert (i.replica, i.counter) == (7, 1)

    j = r.get(i).id
    assert i == j
    assert hash(i) == hash(j)
    assert {i: "ok"}[j] == "ok"


def test_invalid_inputs_raise():
    r = Replica(1)
    with pytest.raises(ValueError):
        r.insert("bad", float("nan"))
    i = r.insert("x")
    with pytest.raises(ValueError):
        r.set_status(i, "bogus")

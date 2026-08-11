//! The replica layer: one [`Replica`] per agent.
//!
//! [`cmem_crdt::MemoryStore`] is deliberately mechanical — it owns no clock
//! and allocates no dots. This crate supplies exactly those two things,
//! bound to a replica identity, and exposes:
//!
//! - **local write API**: every mutation is accepted immediately, with no
//!   coordination — dots and HLC timestamps are allocated locally;
//! - **sync surface**: [`Replica::snapshot`] / [`Replica::apply_remote`],
//!   the full-state exchange the gossip layer drives. `apply_remote` also
//!   folds the remote state's greatest timestamp into the local clock, so
//!   writes issued after a merge are timestamped after everything the merge
//!   delivered (the HLC causality guarantee).
//!
//! Correctness invariant owned here: dots are `(replica id, counter)` with a
//! strictly increasing local counter, so they are globally unique as long as
//! replica ids are — which is the deployment's (or simulation harness's)
//! responsibility.

use cmem_clock::{Hlc, HlcClock, ReplicaId};
use cmem_crdt::{Confidence, Dot, EdgeKind, EntryId, MemoryStore, Merge, Status};

/// A single agent's replica: local clock + dot allocator + converged store,
/// plus a pending **delta** accumulating everything not yet handed to the
/// sync layer.
///
/// Every local mutation is built as a minimal fragment (see
/// [`MemoryStore`]'s `*_fragment` constructors), merged into the store, and
/// joined into the pending delta — one code path, so the delta shipped to
/// peers is exactly the effect applied locally. Received delta fragments
/// that changed local state are joined into the pending delta as well,
/// which is what lets gossip disseminate transitively rather than only
/// pairwise (and only *effective* ones, so known data doesn't echo).
///
/// Generic over the physical clock source exactly like [`HlcClock`], so the
/// simulation harness can drive replicas on virtual, skewed time while
/// production replicas use [`Replica::system`].
#[derive(Debug, Clone)]
pub struct Replica<F = fn() -> u64> {
    clock: HlcClock<F>,
    counter: u64,
    store: MemoryStore,
    pending: MemoryStore,
}

impl Replica {
    /// A replica on the system wall clock.
    pub fn system(id: ReplicaId) -> Self {
        Self {
            clock: HlcClock::system(id),
            counter: 0,
            store: MemoryStore::new(),
            pending: MemoryStore::new(),
        }
    }
}

impl<F: FnMut() -> u64> Replica<F> {
    pub fn with_clock_source(id: ReplicaId, source: F) -> Self {
        Self {
            clock: HlcClock::with_source(id, source),
            counter: 0,
            store: MemoryStore::new(),
            pending: MemoryStore::new(),
        }
    }

    /// Apply a fragment locally and stage it for outgoing delta sync.
    fn absorb(&mut self, fragment: MemoryStore) {
        self.store.apply_fragment(&fragment);
        self.pending.merge(&fragment);
    }

    pub fn id(&self) -> ReplicaId {
        self.clock.replica()
    }

    /// Read access to the converged state.
    pub fn store(&self) -> &MemoryStore {
        &self.store
    }

    fn next_dot(&mut self) -> Dot {
        self.counter += 1;
        Dot::new(self.clock.replica(), self.counter)
    }

    fn tick(&mut self) -> Hlc {
        self.clock.tick()
    }

    // --- local write API -------------------------------------------------

    /// Record a new memory entry. The entry captures this replica's causal
    /// context at write time, which is what later answers "was this written
    /// concurrently with that?" (see `MemoryStore::causal_relation`).
    pub fn insert(&mut self, content: impl Into<String>, confidence: Confidence) -> EntryId {
        let dot = self.next_dot();
        let ts = self.tick();
        let observed = self.store.observed_context();
        let (id, fragment) =
            MemoryStore::insert_fragment(dot, content.into(), confidence, ts, observed);
        self.absorb(fragment);
        id
    }

    /// Hide an entry from the live set (history is retained).
    pub fn remove(&mut self, id: &EntryId) {
        let fragment = self.store.remove_fragment(id);
        self.absorb(fragment);
    }

    /// Re-add a previously removed entry. Returns false for unknown ids.
    pub fn restore(&mut self, id: EntryId) -> bool {
        if !self.store.knows(&id) {
            return false;
        }
        let dot = self.next_dot();
        let fragment = self
            .store
            .restore_fragment(dot, id)
            .expect("checked knows()");
        self.absorb(fragment);
        true
    }

    pub fn set_status(&mut self, id: &EntryId, status: Status) -> bool {
        let ts = self.tick();
        match self.store.status_fragment(id, status, ts) {
            Some(fragment) => {
                self.absorb(fragment);
                true
            }
            None => false,
        }
    }

    pub fn set_confidence(&mut self, id: &EntryId, confidence: Confidence) -> bool {
        let ts = self.tick();
        match self.store.confidence_fragment(id, confidence, ts) {
            Some(fragment) => {
                self.absorb(fragment);
                true
            }
            None => false,
        }
    }

    /// The common agent operation "I now believe X instead of Y", as one
    /// call: insert the new entry, mark the old one superseded, and record
    /// the `Supersedes` provenance edge. Returns `None` if `old` is unknown
    /// here (nothing to supersede yet — it hasn't arrived via sync).
    pub fn supersede(
        &mut self,
        old: &EntryId,
        content: impl Into<String>,
        confidence: Confidence,
    ) -> Option<EntryId> {
        if !self.store.knows(old) {
            return None;
        }
        let new = self.insert(content, confidence);
        self.set_status(old, Status::Superseded);
        let ts = self.tick();
        let by = self.clock.replica();
        if let Some(fragment) = self
            .store
            .edge_fragment(new, *old, EdgeKind::Supersedes, by, ts)
        {
            self.absorb(fragment);
        }
        Some(new)
    }

    /// Record a detected semantic contradiction between two entries as a
    /// `ConflictsWith` provenance edge (the semantic layer's write path).
    pub fn flag_conflict(&mut self, a: &EntryId, b: &EntryId) -> bool {
        let ts = self.tick();
        let by = self.clock.replica();
        match self
            .store
            .edge_fragment(*a, *b, EdgeKind::ConflictsWith, by, ts)
        {
            Some(fragment) => {
                self.absorb(fragment);
                true
            }
            None => false,
        }
    }

    // --- sync surface ----------------------------------------------------

    /// The full local state, for shipping to a peer (full-state sync, and
    /// the catch-up fallback in delta sync).
    pub fn snapshot(&self) -> MemoryStore {
        self.store.clone()
    }

    /// Merge a peer's full state and advance the local clock past
    /// everything it contained. Safe under duplication and any delivery
    /// order. Full states are NOT staged for re-forwarding (peers fetch
    /// missed data from its producers or delta-forwarders).
    pub fn apply_remote(&mut self, remote: &MemoryStore) {
        self.store.merge(remote);
        self.clock.observe(remote.latest_timestamp());
    }

    /// Merge a peer's delta fragment. Fragments that changed local state
    /// ("effective deltas") are also joined into the pending delta so they
    /// propagate transitively through subsequent gossip rounds; no-op
    /// deliveries are not re-staged — otherwise fully-disseminated data
    /// would echo between replicas forever, since every re-stage mints a
    /// fresh unacked interval.
    ///
    /// Change detection costs O(fragment), not O(state): the merge itself
    /// reports whether anything moved, so applying a delta never touches
    /// more than the delta describes.
    pub fn apply_remote_delta(&mut self, fragment: &MemoryStore) {
        let changed = self.store.merge_changed(fragment);
        self.clock.observe(fragment.latest_timestamp());
        if changed {
            self.pending.merge(fragment);
        }
    }

    /// Hand the accumulated delta to the sync layer, resetting it. `None`
    /// when nothing changed since the last take.
    pub fn take_pending_delta(&mut self) -> Option<MemoryStore> {
        if self.pending == MemoryStore::new() {
            None
        } else {
            Some(std::mem::take(&mut self.pending))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn replica(id: u64, base: u64) -> Replica<impl FnMut() -> u64> {
        let mut t = base;
        Replica::with_clock_source(ReplicaId(id), move || {
            t += 1;
            t
        })
    }

    #[test]
    fn supersede_records_status_and_provenance() {
        let mut r = replica(1, 1000);
        let old = r.insert("deploy target is us-east-1", Confidence::new(0.8));
        let new = r
            .supersede(&old, "deploy target is us-west-2", Confidence::new(0.9))
            .unwrap();

        let active: Vec<_> = r.store().active_views().map(|v| v.id).collect();
        assert_eq!(active, vec![new]);
        let edge = r.store().edges_touching(&old).next().unwrap();
        assert_eq!(edge.kind, EdgeKind::Supersedes);
        assert_eq!((edge.from, edge.to), (new, old));
    }

    #[test]
    fn supersede_unknown_entry_is_rejected() {
        let mut a = replica(1, 1000);
        let mut b = replica(2, 1000);
        let id = a.insert("only on a", Confidence::new(0.5));
        assert_eq!(b.supersede(&id, "rewrite", Confidence::new(0.5)), None);
        b.apply_remote(&a.snapshot());
        assert!(b.supersede(&id, "rewrite", Confidence::new(0.5)).is_some());
    }

    #[test]
    fn snapshot_apply_remote_round_trip_converges() {
        let mut a = replica(1, 1000);
        let mut b = replica(2, 900_000); // skewed
        let x = a.insert("from a", Confidence::new(0.9));
        let y = b.insert("from b", Confidence::new(0.7));

        a.apply_remote(&b.snapshot());
        b.apply_remote(&a.snapshot());
        assert_eq!(a.store(), b.store());
        assert!(a.store().is_live(&x) && a.store().is_live(&y));
    }

    #[test]
    fn writes_after_sync_are_timestamped_after_synced_state() {
        let mut a = replica(1, 1_000_000_000); // clock far ahead
        let mut b = replica(2, 10); // clock far behind
        let old = a.insert("v1", Confidence::new(0.9));

        b.apply_remote(&a.snapshot());
        // Despite b's wall clock being ~11 days behind a's, b's supersede
        // must win LWW against the state it causally follows.
        let new = b.supersede(&old, "v2", Confidence::new(0.9)).unwrap();
        a.apply_remote(&b.snapshot());

        assert_eq!(a.store().view(&old).unwrap().status, Status::Superseded);
        let active: Vec<_> = a.store().active_views().map(|v| v.id).collect();
        assert_eq!(active, vec![new]);
    }

    #[test]
    fn causal_relation_distinguishes_sequence_from_concurrency() {
        use cmem_crdt::CausalOrder;
        let mut a = replica(1, 1000);
        let mut b = replica(2, 1000);

        // Sequential across replicas: b writes AFTER seeing a's entry.
        let x = a.insert("x", Confidence::new(0.9));
        b.apply_remote(&a.snapshot());
        let y = b.insert("y", Confidence::new(0.9));
        a.apply_remote(&b.snapshot());
        assert_eq!(a.store().causal_relation(&x, &y), Some(CausalOrder::Before));
        assert_eq!(a.store().causal_relation(&y, &x), Some(CausalOrder::After));

        // Truly concurrent: neither writer saw the other's entry — even
        // though HLC totally orders their timestamps regardless.
        let p = a.insert("deploy to us-east-1", Confidence::new(0.9));
        let q = b.insert("deploy to us-west-2", Confidence::new(0.9));
        a.apply_remote(&b.snapshot());
        assert_eq!(
            a.store().causal_relation(&p, &q),
            Some(CausalOrder::Concurrent)
        );

        // Same-replica writes are always sequenced.
        let z = a.insert("z", Confidence::new(0.9));
        assert_eq!(a.store().causal_relation(&p, &z), Some(CausalOrder::Before));
    }

    #[test]
    fn remove_then_restore() {
        let mut r = replica(1, 1000);
        let id = r.insert("ephemeral", Confidence::new(0.5));
        r.remove(&id);
        assert!(!r.store().is_live(&id));
        assert!(r.restore(id));
        assert!(r.store().is_live(&id));
    }

    #[test]
    fn flag_conflict_requires_both_entries_known() {
        let mut a = replica(1, 1000);
        let mut b = replica(2, 1000);
        let x = a.insert("target is us-east-1", Confidence::new(0.9));
        let y = b.insert("target is us-west-2", Confidence::new(0.9));

        assert!(!a.flag_conflict(&x, &y)); // y unknown at a
        a.apply_remote(&b.snapshot());
        assert!(a.flag_conflict(&x, &y));
        assert_eq!(
            a.store().edges_touching(&x).next().unwrap().kind,
            EdgeKind::ConflictsWith
        );
    }
}

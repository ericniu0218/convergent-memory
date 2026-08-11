use std::collections::BTreeMap;

use cmem_clock::{CausalOrder, DotContext, Hlc, ReplicaId};
use serde::{Deserialize, Serialize};

use crate::{Dot, GSet, LwwRegister, Merge, OrSet};

/// A memory entry's identity: the dot of the insert that created it.
/// Globally unique for free, and it encodes provenance (author replica,
/// event number) without a separate id allocator.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct EntryId(pub Dot);

/// Lifecycle state of an entry. Kept deliberately small; "in conflict" is
/// not a status but a *derived* property of `ConflictsWith` edges, so there
/// is a single source of truth for it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum Status {
    Active,
    Superseded,
}

/// Confidence in [0, 1]. Wraps `f32` with bit-level equality/ordering
/// (`total_cmp`) so converged states compare identical and can live inside
/// ordered containers. Constructor rejects NaN and clamps to range.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Confidence(f32);

impl Confidence {
    pub fn new(value: f32) -> Self {
        assert!(value.is_finite(), "confidence must be finite");
        // Normalize -0.0 so bit-equality can't distinguish it from 0.0.
        let value = if value == 0.0 {
            0.0
        } else {
            value.clamp(0.0, 1.0)
        };
        Self(value)
    }

    pub fn get(self) -> f32 {
        self.0
    }
}

impl PartialEq for Confidence {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}
impl Eq for Confidence {}
impl PartialOrd for Confidence {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Confidence {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}
impl std::hash::Hash for Confidence {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}

/// Relationship kinds in the provenance graph.
///
/// `ConflictsWith` is how the semantic layer records a detected
/// contradiction: as ordinary CRDT data that converges through the same
/// merge machinery as everything else, not as an out-of-band annotation.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub enum EdgeKind {
    Supersedes,
    ConflictsWith,
}

/// A provenance edge. `by`/`at` record who asserted the relationship and
/// when; they participate in identity, so two replicas concurrently
/// flagging the same pair yield two edges — a union, never a lost write.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct Edge {
    pub from: EntryId,
    pub to: EntryId,
    pub kind: EdgeKind,
    pub by: ReplicaId,
    pub at: Hlc,
}

/// The write-once part of an entry. Content is immutable at creation:
/// "changing" a memory is expressed as inserting a new entry plus a
/// `Supersedes` edge, which keeps provenance intact.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Serialize, Deserialize)]
pub struct Payload {
    pub content: String,
    pub author: ReplicaId,
    pub created_at: Hlc,
    /// The writer's observed causal context at insert time. This is what
    /// makes real happens-before queries possible: entry A happened before
    /// entry B iff B's `observed` covers A's creating dot. HLC timestamps
    /// cannot answer that (they are totally ordered by construction);
    /// the semantic conflict layer needs true concurrency, not "close in
    /// time". Inert data — it never feeds membership merge coverage.
    pub observed: DotContext,
}

/// A read-side view of one entry, assembled from the component CRDTs.
#[derive(Clone, PartialEq, Debug)]
pub struct EntryView<'a> {
    pub id: EntryId,
    pub content: &'a str,
    pub author: ReplicaId,
    pub created_at: Hlc,
    pub status: Status,
    pub confidence: f32,
    pub live: bool,
}

/// The composed memory document: one value of this type per replica.
///
/// Composition of CRDTs is again a CRDT: merge is field-wise, and each
/// field's merge is a lattice join (OR-Set merge, pointwise LWW merge over
/// keyed registers, write-once union for payloads, set union for edges).
/// The convergence property tests exercise this type as a whole, not just
/// the parts.
///
/// This layer is deliberately mechanical: it owns no clock and allocates no
/// dots. Timestamps and dots come from the replica layer, which is what
/// makes this type trivially testable under simulated skew.
#[derive(Clone, PartialEq, Eq, Debug, Default, Serialize, Deserialize)]
pub struct MemoryStore {
    /// Which entries are live. OR-Set so remove/restore behave correctly
    /// under concurrency (add-wins).
    membership: OrSet<EntryId>,
    /// Write-once content, keyed by id. Merge is union; a key collision
    /// necessarily carries an identical payload (the id *is* the creating
    /// dot).
    payloads: BTreeMap<EntryId, Payload>,
    status: BTreeMap<EntryId, LwwRegister<Status>>,
    confidence: BTreeMap<EntryId, LwwRegister<Confidence>>,
    edges: GSet<Edge>,
}

impl MemoryStore {
    pub fn new() -> Self {
        Self::default()
    }

    // --- delta fragments --------------------------------------------------
    //
    // Every mutation below is expressed as "build a minimal fragment, merge
    // it in". The fragment IS the delta the sync layer ships, and because
    // applying and shipping share the code path, they cannot drift apart.
    // Fragment constructors validate against local state first (validity is
    // a local precondition; a valid fragment is safe to merge anywhere).

    /// The standalone fragment for creating a new entry: one membership dot
    /// with an exact causal footprint, plus payload and both registers.
    /// `dot` must be fresh; it becomes the entry id. `observed` is the
    /// writer's causal context at insert time (see [`Payload::observed`]).
    pub fn insert_fragment(
        dot: Dot,
        content: String,
        confidence: Confidence,
        at: Hlc,
        observed: DotContext,
    ) -> (EntryId, MemoryStore) {
        let id = EntryId(dot);
        let mut fragment = MemoryStore::new();
        fragment.membership = OrSet::add_fragment(dot, id);
        fragment.payloads.insert(
            id,
            Payload {
                content,
                author: dot.replica,
                created_at: at,
                observed,
            },
        );
        fragment
            .status
            .insert(id, LwwRegister::new(Status::Active, at));
        fragment
            .confidence
            .insert(id, LwwRegister::new(confidence, at));
        (id, fragment)
    }

    /// The fragment removing `id`'s live membership dots as observed here
    /// (empty — a harmless no-op — if the entry isn't live locally).
    pub fn remove_fragment(&self, id: &EntryId) -> MemoryStore {
        let mut fragment = MemoryStore::new();
        fragment.membership = self.membership.remove_fragment(id);
        fragment
    }

    /// The fragment re-adding a removed entry under a fresh dot. `None` for
    /// unknown ids.
    pub fn restore_fragment(&self, dot: Dot, id: EntryId) -> Option<MemoryStore> {
        if !self.payloads.contains_key(&id) {
            return None;
        }
        let mut fragment = MemoryStore::new();
        fragment.membership = OrSet::add_fragment(dot, id);
        Some(fragment)
    }

    /// `None` for ids not known here (the entry is "unknown" until its
    /// payload arrives via sync, even if stray registers arrived first).
    pub fn status_fragment(&self, id: &EntryId, status: Status, ts: Hlc) -> Option<MemoryStore> {
        if !self.payloads.contains_key(id) {
            return None;
        }
        let mut fragment = MemoryStore::new();
        fragment.status.insert(*id, LwwRegister::new(status, ts));
        Some(fragment)
    }

    pub fn confidence_fragment(
        &self,
        id: &EntryId,
        confidence: Confidence,
        ts: Hlc,
    ) -> Option<MemoryStore> {
        if !self.payloads.contains_key(id) {
            return None;
        }
        let mut fragment = MemoryStore::new();
        fragment
            .confidence
            .insert(*id, LwwRegister::new(confidence, ts));
        Some(fragment)
    }

    /// `None` for self-edges or endpoints not known here. Edges may
    /// reference removed entries — provenance outlives liveness.
    pub fn edge_fragment(
        &self,
        from: EntryId,
        to: EntryId,
        kind: EdgeKind,
        by: ReplicaId,
        at: Hlc,
    ) -> Option<MemoryStore> {
        if from == to || !self.payloads.contains_key(&from) || !self.payloads.contains_key(&to) {
            return None;
        }
        let mut fragment = MemoryStore::new();
        fragment.edges.insert(Edge {
            from,
            to,
            kind,
            by,
            at,
        });
        Some(fragment)
    }

    /// Apply a fragment (or any remote state — they are the same type and
    /// the same operation: a lattice join).
    pub fn apply_fragment(&mut self, fragment: &MemoryStore) {
        self.merge(fragment);
    }

    // --- classic mutators (fragment + merge under the hood) ---------------

    /// Create a new entry. `dot` must be fresh; it becomes the entry id.
    /// The insert-time causal context is captured from this store.
    pub fn insert(
        &mut self,
        dot: Dot,
        content: String,
        confidence: Confidence,
        at: Hlc,
    ) -> EntryId {
        debug_assert!(
            !self.payloads.contains_key(&EntryId(dot)),
            "entry id (dot) reused"
        );
        let observed = self.observed_context();
        let (id, fragment) = Self::insert_fragment(dot, content, confidence, at, observed);
        self.merge(&fragment);
        id
    }

    /// This store's current causal context: every membership dot it has
    /// observed. Captured into each new entry's payload at insert time.
    pub fn observed_context(&self) -> DotContext {
        self.membership.context().clone()
    }

    /// How entries `a` and `b` relate causally, judged from their recorded
    /// insert-time contexts. `None` if either entry is unknown here.
    /// `Before` means `a` happened before `b` (b's writer had observed a).
    pub fn causal_relation(&self, a: &EntryId, b: &EntryId) -> Option<CausalOrder> {
        let pa = self.payloads.get(a)?;
        let pb = self.payloads.get(b)?;
        if a == b {
            return Some(CausalOrder::Equal);
        }
        let a_before_b = pb.observed.covers(a.0);
        let b_before_a = pa.observed.covers(b.0);
        debug_assert!(!(a_before_b && b_before_a), "causal cycle between entries");
        Some(match (a_before_b, b_before_a) {
            (true, _) => CausalOrder::Before,
            (_, true) => CausalOrder::After,
            _ => CausalOrder::Concurrent,
        })
    }

    /// Remove an entry from the live set. Payload, registers, and edges are
    /// retained: removal hides an entry from queries, it does not erase
    /// history.
    pub fn remove(&mut self, id: &EntryId) {
        let fragment = self.remove_fragment(id);
        self.merge(&fragment);
    }

    /// Re-add a previously removed entry under a fresh dot (the OR-Set
    /// semantic a 2P-Set cannot express). Returns false for unknown ids.
    pub fn restore(&mut self, dot: Dot, id: EntryId) -> bool {
        match self.restore_fragment(dot, id) {
            Some(fragment) => {
                self.merge(&fragment);
                true
            }
            None => false,
        }
    }

    /// Returns false for ids never seen here (nothing to update yet — the
    /// entry will arrive, registers included, via merge).
    pub fn set_status(&mut self, id: &EntryId, status: Status, ts: Hlc) -> bool {
        match self.status_fragment(id, status, ts) {
            Some(fragment) => {
                self.merge(&fragment);
                true
            }
            None => false,
        }
    }

    pub fn set_confidence(&mut self, id: &EntryId, confidence: Confidence, ts: Hlc) -> bool {
        match self.confidence_fragment(id, confidence, ts) {
            Some(fragment) => {
                self.merge(&fragment);
                true
            }
            None => false,
        }
    }

    /// Assert a relationship between two known entries. Self-edges are
    /// rejected.
    pub fn add_edge(
        &mut self,
        from: EntryId,
        to: EntryId,
        kind: EdgeKind,
        by: ReplicaId,
        at: Hlc,
    ) -> bool {
        match self.edge_fragment(from, to, kind, by, at) {
            Some(fragment) => {
                self.merge(&fragment);
                true
            }
            None => false,
        }
    }

    /// Total component-record count: a proxy for serialized message size,
    /// used by the sync simulation's bandwidth accounting (real byte
    /// accounting arrives with real serialization in the benchmark layer).
    pub fn item_count(&self) -> usize {
        self.membership.live_dot_count()
            + self.payloads.len()
            + self.status.len()
            + self.confidence.len()
            + self.edges.len()
    }

    pub fn is_live(&self, id: &EntryId) -> bool {
        self.membership.contains(id)
    }

    /// Whether this replica has seen the entry at all (live or not).
    pub fn knows(&self, id: &EntryId) -> bool {
        self.payloads.contains_key(id)
    }

    /// Every id this replica has ever seen, live or not.
    pub fn known_ids(&self) -> impl Iterator<Item = EntryId> + '_ {
        self.payloads.keys().copied()
    }

    pub fn live_ids(&self) -> impl Iterator<Item = EntryId> + '_ {
        self.membership.iter().copied()
    }

    pub fn view(&self, id: &EntryId) -> Option<EntryView<'_>> {
        let payload = self.payloads.get(id)?;
        Some(EntryView {
            id: *id,
            content: &payload.content,
            author: payload.author,
            created_at: payload.created_at,
            status: *self.status.get(id)?.get(),
            confidence: self.confidence.get(id)?.get().get(),
            live: self.is_live(id),
        })
    }

    /// Live entries whose status is `Active` — the default query surface.
    pub fn active_views(&self) -> impl Iterator<Item = EntryView<'_>> {
        self.live_ids()
            .collect::<Vec<_>>()
            .into_iter()
            .filter_map(|id| self.view(&id))
            .filter(|v| v.status == Status::Active)
    }

    pub fn edges(&self) -> impl Iterator<Item = &Edge> {
        self.edges.iter()
    }

    pub fn edges_touching(&self, id: &EntryId) -> impl Iterator<Item = &Edge> {
        let id = *id;
        self.edges
            .iter()
            .filter(move |e| e.from == id || e.to == id)
    }

    /// The greatest HLC timestamp present anywhere in this state. The sync
    /// layer feeds this to the receiving replica's clock (`observe`) so that
    /// writes issued after a merge are timestamped after everything the
    /// merge delivered.
    pub fn latest_timestamp(&self) -> Hlc {
        let payloads = self.payloads.values().map(|p| p.created_at);
        let status = self.status.values().map(|r| r.timestamp());
        let confidence = self.confidence.values().map(|r| r.timestamp());
        let edges = self.edges.iter().map(|e| e.at);
        payloads
            .chain(status)
            .chain(confidence)
            .chain(edges)
            .max()
            .unwrap_or_default()
    }
}

impl Merge for MemoryStore {
    fn merge_changed(&mut self, other: &Self) -> bool {
        let mut changed = self.membership.merge_changed(&other.membership);
        for (id, payload) in &other.payloads {
            match self.payloads.get(id) {
                Some(existing) => debug_assert!(
                    existing == payload,
                    "same entry id with different payloads — replica id collision"
                ),
                None => {
                    self.payloads.insert(*id, payload.clone());
                    changed = true;
                }
            }
        }
        for (id, reg) in &other.status {
            match self.status.get_mut(id) {
                Some(existing) => changed |= existing.merge_changed(reg),
                None => {
                    self.status.insert(*id, reg.clone());
                    changed = true;
                }
            }
        }
        for (id, reg) in &other.confidence {
            match self.confidence.get_mut(id) {
                Some(existing) => changed |= existing.merge_changed(reg),
                None => {
                    self.confidence.insert(*id, reg.clone());
                    changed = true;
                }
            }
        }
        changed | self.edges.merge_changed(&other.edges)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cmem_clock::{HlcClock, ReplicaId};

    struct TestReplica {
        clock: HlcClock<Box<dyn FnMut() -> u64>>,
        counter: u64,
        store: MemoryStore,
    }

    impl TestReplica {
        fn new(id: u64, base: u64) -> Self {
            let mut t = base;
            Self {
                clock: HlcClock::with_source(
                    ReplicaId(id),
                    Box::new(move || {
                        t += 1;
                        t
                    }),
                ),
                counter: 0,
                store: MemoryStore::new(),
            }
        }

        fn dot(&mut self) -> Dot {
            self.counter += 1;
            Dot::new(self.clock.replica(), self.counter)
        }

        fn insert(&mut self, content: &str) -> EntryId {
            let dot = self.dot();
            let ts = self.clock.tick();
            self.store
                .insert(dot, content.to_string(), Confidence::new(0.9), ts)
        }

        fn pull_from(&mut self, other: &MemoryStore) {
            self.store.merge(other);
            self.clock.observe(other.latest_timestamp());
        }
    }

    #[test]
    fn supersede_flow() {
        let mut r = TestReplica::new(1, 1000);
        let old = r.insert("deploy target is us-east-1");
        let new = r.insert("deploy target is us-west-2");
        let ts = r.clock.tick();
        assert!(r.store.set_status(&old, Status::Superseded, ts));
        let ts = r.clock.tick();
        assert!(
            r.store
                .add_edge(new, old, EdgeKind::Supersedes, ReplicaId(1), ts)
        );

        let active: Vec<_> = r.store.active_views().map(|v| v.id).collect();
        assert_eq!(active, vec![new]);
        // Full history still visible.
        assert_eq!(r.store.known_ids().count(), 2);
        assert_eq!(r.store.edges_touching(&old).count(), 1);
    }

    #[test]
    fn concurrent_remove_and_restore_add_wins() {
        let mut a = TestReplica::new(1, 1000);
        let id = a.insert("keep me");
        let mut b = TestReplica::new(2, 500_000); // heavily skewed clock
        b.pull_from(&a.store);

        // Concurrently: A removes, B restores (fresh dot).
        a.store.remove(&id);
        let dot = b.dot();
        assert!(b.store.restore(dot, id));

        a.pull_from(&b.store.clone());
        b.pull_from(&a.store.clone());
        assert_eq!(a.store, b.store);
        assert!(a.store.is_live(&id), "concurrent restore must win");
    }

    #[test]
    fn concurrent_status_writes_resolve_identically_everywhere() {
        let mut a = TestReplica::new(1, 1_000_000); // far-future clock
        let mut b = TestReplica::new(2, 10);
        let id = a.insert("entry");
        b.pull_from(&a.store);

        let ts_a = a.clock.tick();
        a.store.set_status(&id, Status::Superseded, ts_a);
        let ts_b = b.clock.tick();
        b.store.set_status(&id, Status::Active, ts_b);

        a.pull_from(&b.store.clone());
        b.pull_from(&a.store.clone());
        assert_eq!(a.store, b.store);
        // Which write wins is timestamp-determined; that both replicas agree
        // is the guarantee under test.
        assert_eq!(
            a.store.view(&id).unwrap().status,
            b.store.view(&id).unwrap().status
        );
    }

    #[test]
    fn status_update_for_unknown_entry_is_rejected_until_merge_delivers_it() {
        let mut a = TestReplica::new(1, 1000);
        let mut b = TestReplica::new(2, 1000);
        let id = a.insert("entry");
        let ts = b.clock.tick();
        assert!(!b.store.set_status(&id, Status::Superseded, ts));
        b.pull_from(&a.store);
        let ts = b.clock.tick();
        assert!(b.store.set_status(&id, Status::Superseded, ts));
    }
}

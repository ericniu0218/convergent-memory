//! The load-bearing correctness suite: property-based convergence tests.
//!
//! Strategy: simulate N replicas, each with its own dot counter and an HLC
//! driven by a deterministic *skewed* physical clock (bases up to ~2e9 ms
//! apart, steps of 0–3 ms per event, including frozen clocks). Replicas
//! issue random sequences of every operation the store supports, with
//! random partial gossip interleaved. Then anti-entropy rounds run over all
//! ordered replica pairs in a proptest-shuffled order, and every replica
//! must end **bit-identical** (`==` over the full state).
//!
//! Together with the algebraic tests (commutativity, associativity,
//! idempotence over reachable states), this is the evidence for the
//! project's core claim: convergence is independent of operation
//! interleaving, gossip order, message duplication, and clock skew.

use cmem_clock::{HlcClock, ReplicaId};
use cmem_crdt::{
    Confidence, Dot, EdgeKind, EntryId, MemoryStore, Merge, MvRegister, OrSet, Status,
};
use proptest::prelude::*;

// ---------------------------------------------------------------------------
// Simulation driver
// ---------------------------------------------------------------------------

/// One simulated replica: skewed deterministic clock + dot counter + store.
struct Sim {
    clock: HlcClock<Box<dyn FnMut() -> u64>>,
    counter: u64,
    store: MemoryStore,
}

impl Sim {
    fn new(id: u64, clock_base: u64, clock_step: u64) -> Self {
        let mut t = clock_base;
        Self {
            clock: HlcClock::with_source(
                ReplicaId(id),
                Box::new(move || {
                    t = t.wrapping_add(clock_step);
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

    /// State-based sync: merge a remote state and fold its greatest
    /// timestamp into the local clock, so later local writes are
    /// timestamped after everything the merge delivered.
    fn pull(&mut self, remote: &MemoryStore) {
        self.store.merge(remote);
        self.clock.observe(remote.latest_timestamp());
    }

    fn apply(&mut self, op: &Op) {
        let known: Vec<EntryId> = self.store.known_ids().collect();
        match op {
            Op::Insert {
                content,
                confidence,
            } => {
                let dot = self.dot();
                let ts = self.clock.tick();
                self.store
                    .insert(dot, format!("mem-{content}"), conf(*confidence), ts);
            }
            Op::Remove { target } => {
                if let Some(id) = pick(&known, *target) {
                    self.store.remove(&id);
                }
            }
            Op::Restore { target } => {
                if let Some(id) = pick(&known, *target) {
                    let dot = self.dot();
                    self.store.restore(dot, id);
                }
            }
            Op::SetStatus { target, superseded } => {
                if let Some(id) = pick(&known, *target) {
                    let status = if *superseded {
                        Status::Superseded
                    } else {
                        Status::Active
                    };
                    let ts = self.clock.tick();
                    self.store.set_status(&id, status, ts);
                }
            }
            Op::SetConfidence { target, value } => {
                if let Some(id) = pick(&known, *target) {
                    let ts = self.clock.tick();
                    self.store.set_confidence(&id, conf(*value), ts);
                }
            }
            Op::AddEdge { from, to, conflict } => {
                if let (Some(f), Some(t)) = (pick(&known, *from), pick(&known, *to)) {
                    let kind = if *conflict {
                        EdgeKind::ConflictsWith
                    } else {
                        EdgeKind::Supersedes
                    };
                    let by = self.clock.replica();
                    let ts = self.clock.tick();
                    self.store.add_edge(f, t, kind, by, ts);
                }
            }
        }
    }
}

fn pick(ids: &[EntryId], seed: u8) -> Option<EntryId> {
    if ids.is_empty() {
        None
    } else {
        Some(ids[seed as usize % ids.len()])
    }
}

fn conf(seed: u8) -> Confidence {
    Confidence::new((seed % 101) as f32 / 100.0)
}

#[derive(Debug, Clone)]
enum Op {
    Insert { content: u8, confidence: u8 },
    Remove { target: u8 },
    Restore { target: u8 },
    SetStatus { target: u8, superseded: bool },
    SetConfidence { target: u8, value: u8 },
    AddEdge { from: u8, to: u8, conflict: bool },
}

#[derive(Debug, Clone)]
enum Event {
    /// A purely local operation at one replica.
    Op { replica: u8, op: Op },
    /// One-directional partial sync: `to` pulls `from`'s current state.
    Gossip { from: u8, to: u8 },
}

#[derive(Debug)]
struct Scenario {
    /// (clock base ms, clock step ms) per replica — wildly skewed on purpose.
    clocks: Vec<(u64, u64)>,
    events: Vec<Event>,
    /// Two independent shufflings of all ordered replica pairs, used as
    /// anti-entropy schedules. Convergence must not depend on which is used.
    pair_order_a: Vec<(usize, usize)>,
    pair_order_b: Vec<(usize, usize)>,
}

fn arb_op() -> impl Strategy<Value = Op> {
    prop_oneof![
        (any::<u8>(), any::<u8>()).prop_map(|(content, confidence)| Op::Insert {
            content,
            confidence
        }),
        any::<u8>().prop_map(|target| Op::Remove { target }),
        any::<u8>().prop_map(|target| Op::Restore { target }),
        (any::<u8>(), any::<bool>())
            .prop_map(|(target, superseded)| Op::SetStatus { target, superseded }),
        (any::<u8>(), any::<u8>()).prop_map(|(target, value)| Op::SetConfidence { target, value }),
        (any::<u8>(), any::<u8>(), any::<bool>()).prop_map(|(from, to, conflict)| Op::AddEdge {
            from,
            to,
            conflict
        }),
    ]
}

fn arb_event() -> impl Strategy<Value = Event> {
    prop_oneof![
        4 => (any::<u8>(), arb_op()).prop_map(|(replica, op)| Event::Op { replica, op }),
        1 => (any::<u8>(), any::<u8>()).prop_map(|(from, to)| Event::Gossip { from, to }),
    ]
}

fn arb_scenario() -> impl Strategy<Value = Scenario> {
    (2usize..=5).prop_flat_map(|n| {
        let pairs: Vec<(usize, usize)> = (0..n)
            .flat_map(|i| (0..n).filter(move |&j| j != i).map(move |j| (i, j)))
            .collect();
        (
            proptest::collection::vec((0u64..2_000_000_000u64, 0u64..4u64), n),
            proptest::collection::vec(arb_event(), 0..80),
            Just(pairs.clone()).prop_shuffle(),
            Just(pairs).prop_shuffle(),
        )
            .prop_map(|(clocks, events, pair_order_a, pair_order_b)| Scenario {
                clocks,
                events,
                pair_order_a,
                pair_order_b,
            })
    })
}

/// Deterministically replay a scenario's local ops and partial gossip.
fn run(scenario: &Scenario) -> Vec<Sim> {
    let n = scenario.clocks.len();
    let mut sims: Vec<Sim> = scenario
        .clocks
        .iter()
        .enumerate()
        .map(|(i, &(base, step))| Sim::new(i as u64 + 1, base, step))
        .collect();
    for event in &scenario.events {
        match event {
            Event::Op { replica, op } => {
                let i = *replica as usize % n;
                sims[i].apply(op);
            }
            Event::Gossip { from, to } => {
                let f = *from as usize % n;
                let t = *to as usize % n;
                if f != t {
                    let state = sims[f].store.clone();
                    sims[t].pull(&state);
                }
            }
        }
    }
    sims
}

/// Anti-entropy: every ordered pair (i pulls from j) in the given order.
/// One full pass delivers every replica's pre-pass state everywhere; the
/// second pass doubles as an in-situ idempotence check (it must change
/// nothing).
fn converge(sims: &mut [Sim], pair_order: &[(usize, usize)]) {
    for _ in 0..2 {
        for &(i, j) in pair_order {
            let state = sims[j].store.clone();
            sims[i].pull(&state);
        }
    }
}

fn merged(a: &MemoryStore, b: &MemoryStore) -> MemoryStore {
    let mut m = a.clone();
    m.merge(b);
    m
}

// ---------------------------------------------------------------------------
// The headline property: convergence
// ---------------------------------------------------------------------------

proptest! {
    #![proptest_config(ProptestConfig::with_cases(512))]

    /// After arbitrary concurrent operations, arbitrary partial gossip, and
    /// full anti-entropy in an arbitrary order, all replicas are
    /// bit-identical — despite clock skew of up to ~23 days between them.
    #[test]
    fn replicas_converge(scenario in arb_scenario()) {
        let mut sims = run(&scenario);
        converge(&mut sims, &scenario.pair_order_a);
        for pair in sims.windows(2) {
            prop_assert_eq!(&pair[0].store, &pair[1].store);
        }
    }

    /// The converged state itself does not depend on the anti-entropy
    /// schedule: two independent shufflings of the sync order produce the
    /// same final state.
    #[test]
    fn converged_state_is_independent_of_gossip_order(scenario in arb_scenario()) {
        let mut sims_a = run(&scenario);
        converge(&mut sims_a, &scenario.pair_order_a);
        let mut sims_b = run(&scenario);
        converge(&mut sims_b, &scenario.pair_order_b);
        prop_assert_eq!(&sims_a[0].store, &sims_b[0].store);
    }

    /// Re-delivering any replica's full state after convergence changes
    /// nothing (duplicate messages are harmless).
    #[test]
    fn redelivery_after_convergence_is_a_noop(scenario in arb_scenario()) {
        let mut sims = run(&scenario);
        converge(&mut sims, &scenario.pair_order_a);
        let converged = sims[0].store.clone();
        for sim in &sims {
            let redelivered = merged(&converged, &sim.store);
            prop_assert_eq!(&redelivered, &converged);
        }
    }
}

// ---------------------------------------------------------------------------
// Algebraic laws over reachable states
// ---------------------------------------------------------------------------

proptest! {
    /// Merge on the composed document is commutative, associative, and
    /// idempotent over states reachable by real operation histories
    /// (including entangled histories via partial gossip).
    #[test]
    fn store_merge_laws(scenario in arb_scenario()) {
        let sims = run(&scenario);
        let a = &sims[0].store;
        let b = &sims[1 % sims.len()].store;
        let c = &sims[sims.len() - 1].store;

        // Commutative
        prop_assert_eq!(merged(a, b), merged(b, a));
        // Associative
        prop_assert_eq!(merged(&merged(a, b), c), merged(a, &merged(b, c)));
        // Idempotent
        prop_assert_eq!(merged(a, a), a.clone());
        // Absorption of re-delivery
        let ab = merged(a, b);
        prop_assert_eq!(merged(&ab, b), ab);
    }
}

// ---------------------------------------------------------------------------
// Per-primitive laws: OR-Set
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum SetOp {
    Add(u8),
    Remove(u8),
}

fn arb_set_ops() -> impl Strategy<Value = Vec<SetOp>> {
    proptest::collection::vec(
        prop_oneof![
            any::<u8>().prop_map(SetOp::Add),
            any::<u8>().prop_map(SetOp::Remove),
        ],
        0..15,
    )
}

/// Build an OR-Set state by applying ops at `replica` on top of a shared
/// seed history, so the three states in the law tests share observed dots —
/// the interesting case for observed-remove semantics.
fn build_orset(replica: u64, ops: &[SetOp], seed: &OrSet<u8>) -> OrSet<u8> {
    let mut set = seed.clone();
    let mut counter = 0;
    for op in ops {
        match op {
            SetOp::Add(v) => {
                counter += 1;
                set.add(Dot::new(ReplicaId(replica), counter), *v);
            }
            SetOp::Remove(v) => {
                set.remove(v);
            }
        }
    }
    set
}

proptest! {
    #[test]
    fn orset_merge_laws(
        seed_ops in arb_set_ops(),
        ops_a in arb_set_ops(),
        ops_b in arb_set_ops(),
        ops_c in arb_set_ops(),
    ) {
        let seed = build_orset(100, &seed_ops, &OrSet::new());
        let a = build_orset(1, &ops_a, &seed);
        let b = build_orset(2, &ops_b, &seed);
        let c = build_orset(3, &ops_c, &seed);

        let mut ab = a.clone();
        ab.merge(&b);
        let mut ba = b.clone();
        ba.merge(&a);
        prop_assert_eq!(&ab, &ba);

        let mut ab_c = ab.clone();
        ab_c.merge(&c);
        let mut bc = b.clone();
        bc.merge(&c);
        let mut a_bc = a.clone();
        a_bc.merge(&bc);
        prop_assert_eq!(&ab_c, &a_bc);

        let mut aa = a.clone();
        aa.merge(&a);
        prop_assert_eq!(&aa, &a);
    }

    /// Add-wins: an element added concurrently with (unobserved by) a
    /// remove is present after merge.
    #[test]
    fn orset_add_wins(value in any::<u8>(), seed_ops in arb_set_ops()) {
        let seed = build_orset(100, &seed_ops, &OrSet::new());
        let mut remover = seed.clone();
        remover.remove(&value);
        let mut adder = seed.clone();
        adder.add(Dot::new(ReplicaId(2), 1), value);

        let mut merged_state = remover.clone();
        merged_state.merge(&adder);
        prop_assert!(merged_state.contains(&value));
    }
}

// ---------------------------------------------------------------------------
// Per-primitive laws: MV-Register
// ---------------------------------------------------------------------------

fn build_mv(replica: u64, values: &[u8], seed: &MvRegister<u8>) -> MvRegister<u8> {
    let mut reg = seed.clone();
    for v in values {
        reg.set(ReplicaId(replica), *v);
    }
    reg
}

proptest! {
    #[test]
    fn mvreg_merge_laws(
        seed_values in proptest::collection::vec(any::<u8>(), 0..3),
        vals_a in proptest::collection::vec(any::<u8>(), 0..4),
        vals_b in proptest::collection::vec(any::<u8>(), 0..4),
        vals_c in proptest::collection::vec(any::<u8>(), 0..4),
    ) {
        let seed = build_mv(100, &seed_values, &MvRegister::new());
        let a = build_mv(1, &vals_a, &seed);
        let b = build_mv(2, &vals_b, &seed);
        let c = build_mv(3, &vals_c, &seed);

        let mv_merged = |x: &MvRegister<u8>, y: &MvRegister<u8>| {
            let mut m = x.clone();
            m.merge(y);
            m
        };

        prop_assert_eq!(mv_merged(&a, &b), mv_merged(&b, &a));
        prop_assert_eq!(
            mv_merged(&mv_merged(&a, &b), &c),
            mv_merged(&a, &mv_merged(&b, &c))
        );
        prop_assert_eq!(mv_merged(&a, &a), a.clone());
    }

    /// Divergent writes over a shared prefix all survive the merge; a
    /// subsequent write that has observed the merged state collapses them.
    #[test]
    fn mvreg_keeps_concurrent_writes_and_collapses_on_observed_write(
        seed_values in proptest::collection::vec(any::<u8>(), 1..3),
        val_a in any::<u8>(),
        val_b in any::<u8>(),
    ) {
        let seed = build_mv(100, &seed_values, &MvRegister::new());
        let a = build_mv(1, &[val_a], &seed);
        let b = build_mv(2, &[val_b], &seed);

        let mut m = a.clone();
        m.merge(&b);
        // Two causally concurrent writes -> two versions, even if the
        // written values happen to be equal (their version vectors differ).
        prop_assert_eq!(m.get().count(), 2);

        m.set(ReplicaId(3), 42);
        prop_assert_eq!(m.get().copied().collect::<Vec<_>>(), vec![42]);
    }
}

// ---------------------------------------------------------------------------
// merge_changed exactness
// ---------------------------------------------------------------------------

proptest! {
    /// The `merge_changed` flag is exact — `true` iff the merge actually
    /// altered the receiver — checked against a clone-and-compare oracle
    /// over states reachable by real operation histories.
    ///
    /// This is what lets delta forwarding detect redundant deliveries in
    /// O(delta) instead of O(state). A flag that were merely conservative
    /// ("true when unsure") would silently reintroduce the echo storm the
    /// sync layer guards against, so exactness is tested, not assumed.
    #[test]
    fn merge_changed_matches_clone_and_compare(scenario in arb_scenario()) {
        let sims = run(&scenario);
        for i in 0..sims.len() {
            for j in 0..sims.len() {
                let mut target = sims[i].store.clone();
                let before = target.clone();
                let reported = target.merge_changed(&sims[j].store);
                prop_assert_eq!(
                    reported,
                    target != before,
                    "merge_changed disagreed with observed state change ({} <- {})",
                    i,
                    j
                );

                // Re-merging the same source can never change anything
                // again (idempotence), so the flag must be false.
                prop_assert!(!target.merge_changed(&sims[j].store));
            }
        }
    }
}

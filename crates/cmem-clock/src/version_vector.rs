use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::ReplicaId;

/// How two version vectors relate causally.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CausalOrder {
    Equal,
    /// `self` happened strictly before `other`.
    Before,
    /// `self` happened strictly after `other`.
    After,
    /// Neither dominates: the events were concurrent.
    Concurrent,
}

/// A version vector: per-replica event counters. Missing replicas count as 0.
///
/// Backed by a `BTreeMap` so iteration, equality, hashing, and serialization
/// are all deterministic — replicas that converge must be *bit-identical*,
/// and the property tests compare states with `==`.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub struct VersionVector(BTreeMap<ReplicaId, u64>);

impl VersionVector {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, replica: ReplicaId) -> u64 {
        self.0.get(&replica).copied().unwrap_or(0)
    }

    /// The `(replica, highest observed counter)` pairs, ascending by
    /// replica. Absent replicas (counter 0) are not represented.
    pub fn iter(&self) -> impl Iterator<Item = (ReplicaId, u64)> + '_ {
        self.0.iter().map(|(&r, &c)| (r, c))
    }

    /// Total number of events covered — the sum of all counters.
    pub fn event_count(&self) -> u64 {
        self.0.values().sum()
    }

    /// Advance `replica`'s counter by one and return the new value.
    pub fn increment(&mut self, replica: ReplicaId) -> u64 {
        let counter = self.0.entry(replica).or_insert(0);
        *counter += 1;
        *counter
    }

    /// Record that all events from `replica` up to and including `counter`
    /// have been observed (no-op if already covered).
    pub fn extend_to(&mut self, replica: ReplicaId, counter: u64) {
        let entry = self.0.entry(replica).or_insert(0);
        *entry = (*entry).max(counter);
    }

    /// Pointwise maximum. This is the lattice join: commutative, associative,
    /// idempotent.
    pub fn merge(&mut self, other: &Self) {
        self.merge_changed(other);
    }

    /// [`VersionVector::merge`], reporting whether `self` changed. Never
    /// materializes zero-valued entries, so equal vectors always have
    /// identical representations.
    pub fn merge_changed(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (&replica, &count) in &other.0 {
            if self.get(replica) < count {
                self.0.insert(replica, count);
                changed = true;
            }
        }
        changed
    }

    /// True if `self >= other` pointwise (non-strict domination).
    pub fn dominates(&self, other: &Self) -> bool {
        other.0.iter().all(|(&r, &c)| self.get(r) >= c)
    }

    pub fn causal_cmp(&self, other: &Self) -> CausalOrder {
        match (self.dominates(other), other.dominates(self)) {
            (true, true) => CausalOrder::Equal,
            (true, false) => CausalOrder::After,
            (false, true) => CausalOrder::Before,
            (false, false) => CausalOrder::Concurrent,
        }
    }

    /// An arbitrary but deterministic total order, for keeping containers of
    /// version vectors in canonical form. This is NOT the causal order —
    /// use [`VersionVector::causal_cmp`] for causality.
    pub fn canonical_cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.cmp(&other.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn vv(entries: &[(u64, u64)]) -> VersionVector {
        let mut v = VersionVector::new();
        for &(r, c) in entries {
            for _ in 0..c {
                v.increment(ReplicaId(r));
            }
        }
        v
    }

    #[test]
    fn dominance_and_concurrency() {
        let a = vv(&[(1, 2), (2, 1)]);
        let b = vv(&[(1, 1)]);
        let c = vv(&[(3, 1)]);
        assert_eq!(a.causal_cmp(&b), CausalOrder::After);
        assert_eq!(b.causal_cmp(&a), CausalOrder::Before);
        assert_eq!(b.causal_cmp(&c), CausalOrder::Concurrent);
        assert_eq!(a.causal_cmp(&a.clone()), CausalOrder::Equal);
    }

    fn arb_vv() -> impl Strategy<Value = VersionVector> {
        proptest::collection::btree_map(0u64..6, 0u64..8, 0..6).prop_map(|m| {
            let mut v = VersionVector::new();
            for (r, c) in m {
                for _ in 0..c {
                    v.increment(ReplicaId(r));
                }
            }
            v
        })
    }

    proptest! {
        #[test]
        fn merge_is_join(a in arb_vv(), b in arb_vv(), c in arb_vv()) {
            // Commutative
            let mut ab = a.clone();
            ab.merge(&b);
            let mut ba = b.clone();
            ba.merge(&a);
            prop_assert_eq!(&ab, &ba);

            // Associative
            let mut ab_c = ab.clone();
            ab_c.merge(&c);
            let mut bc = b.clone();
            bc.merge(&c);
            let mut a_bc = a.clone();
            a_bc.merge(&bc);
            prop_assert_eq!(&ab_c, &a_bc);

            // Idempotent
            let mut aa = a.clone();
            aa.merge(&a);
            prop_assert_eq!(&aa, &a);

            // Join dominates both inputs
            prop_assert!(ab.dominates(&a) && ab.dominates(&b));
        }
    }
}

use cmem_clock::{ReplicaId, VersionVector};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::Merge;

/// Multi-value register: the alternative to LWW that *keeps* concurrent
/// writes instead of picking a winner.
///
/// Each write is tagged with a version vector (the join of everything the
/// writer had seen for this register, plus its own increment). Merge keeps
/// the causally maximal writes: a write that another write has provably
/// observed is discarded; writes with no causal relation are all kept, and
/// `get()` exposes them for a higher layer to reconcile.
///
/// Invariant: `versions` holds pairwise-concurrent entries, sorted by
/// [`VersionVector::canonical_cmp`] then value, so converged replicas are
/// structurally identical and derived `==` is a valid convergence check.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(bound(serialize = "T: Serialize", deserialize = "T: DeserializeOwned"))]
pub struct MvRegister<T: Clone + Ord> {
    versions: Vec<(VersionVector, T)>,
}

impl<T: Clone + Ord> Default for MvRegister<T> {
    fn default() -> Self {
        Self {
            versions: Vec::new(),
        }
    }
}

impl<T: Clone + Ord> MvRegister<T> {
    /// An unset register (`get()` is empty).
    pub fn new() -> Self {
        Self::default()
    }

    /// Write `value`, causally dominating every version currently visible
    /// to this replica. Concurrent writes elsewhere are unaffected and will
    /// coexist after merge.
    pub fn set(&mut self, replica: ReplicaId, value: T) {
        let mut vv = VersionVector::new();
        for (v, _) in &self.versions {
            vv.merge(v);
        }
        vv.increment(replica);
        self.versions = vec![(vv, value)];
    }

    /// All causally-maximal values. Length > 1 means unreconciled
    /// concurrent writes.
    pub fn get(&self) -> impl Iterator<Item = &T> {
        self.versions.iter().map(|(_, v)| v)
    }

    pub fn is_conflicted(&self) -> bool {
        self.versions.len() > 1
    }

    fn canonicalize(&mut self) {
        self.versions
            .sort_by(|(v1, t1), (v2, t2)| v1.canonical_cmp(v2).then_with(|| t1.cmp(t2)));
        self.versions.dedup();
    }
}

impl<T: Clone + Ord> Merge for MvRegister<T> {
    fn merge_changed(&mut self, other: &Self) -> bool {
        let mut all = self.versions.clone();
        all.extend(other.versions.iter().cloned());
        // Keep the causal maxima: drop any version strictly dominated by
        // another. Union-then-maxima over a partial order is a lattice join
        // on antichains — commutative, associative, idempotent.
        let merged: Vec<_> = all
            .iter()
            .filter(|(vv, _)| !all.iter().any(|(w, _)| w != vv && w.dominates(vv)))
            .cloned()
            .collect();
        let previous = std::mem::replace(&mut self.versions, merged);
        self.canonicalize();
        // The antichain is tiny (one element per unreconciled concurrent
        // write), so comparing it directly is cheap.
        self.versions != previous
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_writes_coexist_then_reconcile() {
        let r1 = ReplicaId(1);
        let r2 = ReplicaId(2);

        let mut a: MvRegister<&str> = MvRegister::new();
        a.set(r1, "us-east-1");
        let mut b: MvRegister<&str> = MvRegister::new();
        b.set(r2, "us-west-2");

        // Neither writer saw the other: both values survive the merge.
        a.merge(&b);
        assert!(a.is_conflicted());
        let values: Vec<_> = a.get().copied().collect();
        assert_eq!(values, vec!["us-east-1", "us-west-2"]);

        // A writer that has SEEN both dominates both: back to one value.
        a.set(r1, "us-east-1 (resolved)");
        assert!(!a.is_conflicted());
        b.merge(&a);
        assert!(!b.is_conflicted());
        assert_eq!(b.get().next(), Some(&"us-east-1 (resolved)"));
    }

    #[test]
    fn dominated_version_is_discarded_on_merge() {
        let r1 = ReplicaId(1);
        let mut a: MvRegister<&str> = MvRegister::new();
        a.set(r1, "v1");
        let stale = a.clone();
        a.set(r1, "v2"); // observed v1, so dominates it
        a.merge(&stale);
        assert_eq!(a.get().collect::<Vec<_>>(), vec![&"v2"]);
    }
}

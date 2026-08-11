use std::collections::{BTreeMap, BTreeSet};

use cmem_clock::DotContext;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::{Dot, Merge};

/// Observed-remove set **without tombstones** (ORSWOT).
///
/// State is only the live `(dot -> value)` entries plus a [`DotContext`]
/// recording every dot ever observed here. A dot covered by the context but
/// absent from the entries *is* a removal — no per-event tombstone exists,
/// so memory is O(live entries + replicas + transient context cloud) instead
/// of growing with operation history.
///
/// Semantics (identical to the tombstoned OR-Set this replaced, verified by
/// the same property suite):
/// - **Add-wins under concurrency**: a remove deletes only the dots the
///   remover has *observed*; an add it hasn't seen survives the merge.
/// - **Removed values can be re-added** with a fresh dot (2P-Sets cannot).
///
/// Delta support: `add`/`remove` apply their effect *by merging a minimal
/// fragment* and return that fragment, so local mutation and remote sync are
/// the same code path and a shipped delta is exactly the applied effect.
/// Fragments carry exact causal footprints (see [`DotContext`]) — this is
/// what makes shipping them sound.
///
/// Invariant: `clock` covers every dot in `entries`.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(bound(serialize = "T: Serialize", deserialize = "T: DeserializeOwned"))]
pub struct OrSet<T: Clone + Ord> {
    /// Every dot ever observed (live or removed), exactly.
    clock: DotContext,
    /// Live add events only.
    entries: BTreeMap<Dot, T>,
}

impl<T: Clone + Ord> Default for OrSet<T> {
    fn default() -> Self {
        Self {
            clock: DotContext::new(),
            entries: BTreeMap::new(),
        }
    }
}

impl<T: Clone + Ord> OrSet<T> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add `value` tagged with `dot`, returning the delta fragment. The
    /// caller must supply a globally fresh dot (the replica layer owns the
    /// per-replica counter).
    pub fn add(&mut self, dot: Dot, value: T) -> Self {
        debug_assert!(
            !self.clock.covers(dot),
            "dot reused — replica id collision or counter regression"
        );
        let delta = Self::add_fragment(dot, value);
        self.merge(&delta);
        delta
    }

    /// The standalone delta for adding `value` at `dot`: one entry, and a
    /// causal context of exactly that one dot.
    pub fn add_fragment(dot: Dot, value: T) -> Self {
        let mut entries = BTreeMap::new();
        entries.insert(dot, value);
        Self {
            clock: DotContext::from_dot(dot),
            entries,
        }
    }

    /// Remove `value` (every live dot observed for it here), returning the
    /// delta fragment. Adds not yet observed here are unaffected — the
    /// "observed-remove" semantic.
    pub fn remove(&mut self, value: &T) -> Self {
        let delta = self.remove_fragment(value);
        self.merge(&delta);
        delta
    }

    /// The standalone delta for removing `value`: no entries, and a causal
    /// context of exactly the live dots being removed. Merging it anywhere
    /// deletes those dots and nothing else.
    pub fn remove_fragment(&self, value: &T) -> Self {
        let dots: Vec<Dot> = self
            .entries
            .iter()
            .filter(|(_, v)| *v == value)
            .map(|(dot, _)| *dot)
            .collect();
        Self {
            clock: DotContext::from_dots(dots),
            entries: BTreeMap::new(),
        }
    }

    pub fn contains(&self, value: &T) -> bool {
        self.entries.values().any(|v| v == value)
    }

    /// Live values, deduplicated (a value re-added under several dots
    /// appears once).
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.entries.values().collect::<BTreeSet<_>>().into_iter()
    }

    pub fn len(&self) -> usize {
        self.iter().count()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of live `(dot -> value)` records — a size proxy for sync
    /// accounting (distinct from `len`, which deduplicates values).
    pub fn live_dot_count(&self) -> usize {
        self.entries.len()
    }

    /// The exact causal context of every dot ever observed here.
    pub fn context(&self) -> &DotContext {
        &self.clock
    }
}

/// Largest incoming context this merge will enumerate rather than scan.
///
/// Merging must drop local entries whose dots the sender observed and
/// discarded. Finding them by scanning local entries is O(local state),
/// which makes every insert (a one-dot delta merged into the store) O(n)
/// and the whole workload quadratic. When the sender's context is small —
/// always true for a delta fragment, never true for a full state — the
/// covered dots can be enumerated directly, making the merge O(delta).
/// The bound is generous relative to realistic delta sizes while staying
/// far below the point where enumeration would cost more than a scan.
const DELTA_ENUMERATION_LIMIT: usize = 1024;

impl<T: Clone + Ord> Merge for OrSet<T> {
    fn merge_changed(&mut self, other: &Self) -> bool {
        // Drop own entries that `other` observed and no longer holds —
        // those are removals. Entries `other` never observed are untouched
        // (that is the observed-remove semantic). Both branches below
        // implement exactly that; they differ only in how they find the
        // affected dots.
        let mut changed = false;
        match other.clock.covered_dots(DELTA_ENUMERATION_LIMIT) {
            Some(dots) => {
                for dot in dots {
                    if !other.entries.contains_key(&dot) && self.entries.remove(&dot).is_some() {
                        changed = true;
                    }
                }
            }
            None => {
                let before = self.entries.len();
                self.entries
                    .retain(|dot, _| other.entries.contains_key(dot) || !other.clock.covers(*dot));
                changed = self.entries.len() != before;
            }
        }
        // Adopt other's entries unless we observed-and-removed them.
        for (dot, value) in &other.entries {
            match self.entries.get(dot) {
                Some(existing) => debug_assert!(
                    existing == value,
                    "same dot mapped to different values — replica id collision"
                ),
                None => {
                    if !self.clock.covers(*dot) {
                        self.entries.insert(*dot, value.clone());
                        changed = true;
                    }
                }
            }
        }
        // Gaining causal knowledge is a state change even when no entry
        // moved: it changes how future merges resolve. Evaluate before the
        // `||` so the merge always runs.
        let clock_changed = self.clock.merge_changed(&other.clock);
        changed || clock_changed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cmem_clock::ReplicaId;

    fn dot(replica: u64, counter: u64) -> Dot {
        Dot::new(ReplicaId(replica), counter)
    }

    #[test]
    fn add_remove_readd() {
        let mut set = OrSet::new();
        set.add(dot(1, 1), "x");
        assert!(set.contains(&"x"));
        set.remove(&"x");
        assert!(!set.contains(&"x"));
        // Re-add with a fresh dot — impossible in a 2P-Set.
        set.add(dot(1, 2), "x");
        assert!(set.contains(&"x"));
    }

    #[test]
    fn concurrent_add_wins_over_remove() {
        // Both replicas start having observed the same add of "x".
        let mut a = OrSet::new();
        a.add(dot(1, 1), "x");
        let mut b = a.clone();

        // A removes "x"; concurrently B re-adds it under a new dot A
        // hasn't observed.
        a.remove(&"x");
        b.add(dot(2, 1), "x");

        a.merge(&b.clone());
        b.merge(&a.clone());
        assert_eq!(a, b);
        // The unobserved add survives: the concurrent write is not lost.
        assert!(a.contains(&"x"));
    }

    #[test]
    fn remove_only_affects_observed_dots() {
        let mut a = OrSet::new();
        let mut b = OrSet::new();
        b.add(dot(2, 1), "x");
        // A never saw B's add; its remove must be a no-op on it.
        a.remove(&"x");
        a.merge(&b);
        assert!(a.contains(&"x"));
    }

    #[test]
    fn no_tombstone_growth() {
        let mut set = OrSet::new();
        for i in 1..=1000 {
            set.add(dot(1, i), i);
            set.remove(&i);
        }
        // A thousand add/remove cycles leave no per-event residue: the
        // context compacts to a single vector entry and no live records.
        assert_eq!(set.live_dot_count(), 0);
        assert!(set.is_empty());
    }

    /// The enumeration fast path and the scanning fallback must agree.
    /// Forcing the fallback by inflating the sender's context past the
    /// limit has to produce the same state either way.
    #[test]
    fn delta_and_scan_paths_agree() {
        let mut origin = OrSet::new();
        for i in 1..=5 {
            origin.add(dot(1, i), i);
        }
        origin.remove(&3);

        let mut small = OrSet::new();
        for i in 1..=5 {
            small.add(dot(1, i), i);
        }
        let mut large = small.clone();

        // `small` merges a compact context (enumeration path).
        small.merge(&origin);
        // `large` merges a context inflated past the limit (scan path).
        let mut inflated = origin.clone();
        for i in 1..=(DELTA_ENUMERATION_LIMIT as u64 + 10) {
            inflated.add(dot(9, i), 1000 + i);
        }
        assert!(
            inflated
                .clock
                .covered_dots(DELTA_ENUMERATION_LIMIT)
                .is_none(),
            "test needs the scan path"
        );
        large.merge(&inflated);

        assert!(!small.contains(&3), "enumeration path missed the removal");
        assert!(!large.contains(&3), "scan path missed the removal");
        for i in [1u64, 2, 4, 5] {
            assert!(small.contains(&i) && large.contains(&i));
        }
    }

    #[test]
    fn remove_fragment_deletes_exactly_the_observed_dots_elsewhere() {
        let mut origin = OrSet::new();
        origin.add(dot(1, 1), "x");
        let mut peer = origin.clone();
        peer.add(dot(2, 1), "x"); // concurrent re-add, unknown to origin

        let fragment = origin.remove_fragment(&"x");
        peer.merge(&fragment);
        // Origin's dot is gone, the concurrent one survives.
        assert!(peer.contains(&"x"));
        assert_eq!(peer.live_dot_count(), 1);
    }

    #[test]
    fn add_fragment_alone_conveys_the_add() {
        let mut set = OrSet::new();
        let fragment = set.add(dot(1, 5), "x");
        let mut other: OrSet<&str> = OrSet::new();
        other.merge(&fragment);
        assert!(other.contains(&"x"));
        // And critically, the fragment did not over-claim dots (1,1)..(1,4):
        // an add of "y" at (1,3) arriving later must still be accepted.
        other.merge(&OrSet::add_fragment(dot(1, 3), "y"));
        assert!(other.contains(&"y"));
    }
}

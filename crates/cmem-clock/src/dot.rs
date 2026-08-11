use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::{ReplicaId, VersionVector};

/// A globally unique event identifier: the `counter`-th event issued by
/// `replica`.
///
/// Uniqueness (each replica increments its own counter and replica ids don't
/// collide) is what lets the OR-Set distinguish "this add was observed and
/// then removed" from "this add hasn't been seen here yet" — the property
/// a 2P-Set lacks.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize)]
pub struct Dot {
    pub replica: ReplicaId,
    pub counter: u64,
}

impl Dot {
    pub fn new(replica: ReplicaId, counter: u64) -> Self {
        Self { replica, counter }
    }
}

/// A causal context: the *exact* set of dots observed, represented as a
/// version-vector prefix plus a "cloud" of out-of-prefix dots.
///
/// A plain version vector can only say "everything up to counter k" — it
/// cannot represent having seen dot `(r, 7)` without claiming `(r, 1..=6)`
/// as well. That prefix over-claim is exactly what makes naive delta
/// sync of an ORSWOT unsound: a small delta would implicitly assert causal
/// knowledge it does not carry, and receivers would treat never-delivered
/// adds as removed. The cloud makes contexts exact, so a delta fragment can
/// carry the causal footprint of precisely its own events.
///
/// Invariant: always kept in canonical (compacted) form — every cloud dot is
/// beyond, and not adjacent to, the vector prefix for its replica — so the
/// representation of a given dot set is unique and derived equality is a
/// valid convergence check.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default, Serialize, Deserialize)]
pub struct DotContext {
    vv: VersionVector,
    cloud: BTreeSet<Dot>,
}

impl DotContext {
    pub fn new() -> Self {
        Self::default()
    }

    /// The context containing exactly one dot.
    pub fn from_dot(dot: Dot) -> Self {
        let mut ctx = Self::new();
        ctx.add_dot(dot);
        ctx
    }

    /// The context containing exactly the given dots.
    pub fn from_dots(dots: impl IntoIterator<Item = Dot>) -> Self {
        let mut ctx = Self::new();
        ctx.cloud.extend(dots);
        ctx.compact();
        ctx
    }

    pub fn covers(&self, dot: Dot) -> bool {
        self.vv.get(dot.replica) >= dot.counter || self.cloud.contains(&dot)
    }

    /// How many dots this context covers.
    pub fn dot_count(&self) -> u64 {
        self.vv.event_count() + self.cloud.len() as u64
    }

    /// Every covered dot, if there are at most `limit` of them.
    ///
    /// A context can cover an unbounded number of dots (its vector prefix
    /// stands for a whole range), so enumeration is only offered when the
    /// context is small — which is exactly the case for a delta fragment,
    /// whose context describes just its own events. Callers use this to
    /// take an O(delta) path and fall back to an O(state) scan when it
    /// returns `None`.
    pub fn covered_dots(&self, limit: usize) -> Option<Vec<Dot>> {
        let total = self.dot_count();
        if total > limit as u64 {
            return None;
        }
        let mut dots = Vec::with_capacity(total as usize);
        for (replica, highest) in self.vv.iter() {
            for counter in 1..=highest {
                dots.push(Dot::new(replica, counter));
            }
        }
        dots.extend(self.cloud.iter().copied());
        Some(dots)
    }

    pub fn add_dot(&mut self, dot: Dot) {
        self.cloud.insert(dot);
        self.compact();
    }

    /// Lattice join: the covered set becomes the union of both covered
    /// sets. Commutative, associative, idempotent.
    pub fn merge(&mut self, other: &Self) {
        self.merge_changed(other);
    }

    /// [`DotContext::merge`], reporting whether `self` changed — i.e.
    /// whether `other` covered any dot `self` did not. Lets callers detect
    /// a no-op delta without cloning state to compare against.
    pub fn merge_changed(&mut self, other: &Self) -> bool {
        let mut changed = self.vv.merge_changed(&other.vv);
        let novel: Vec<Dot> = other
            .cloud
            .iter()
            .copied()
            .filter(|dot| !self.covers(*dot))
            .collect();
        if !novel.is_empty() {
            self.cloud.extend(novel);
            changed = true;
        }
        if changed {
            // A raised prefix can absorb dots already in the cloud, so
            // recanonicalize whenever anything moved.
            self.compact();
        }
        changed
    }

    /// Fold cloud dots into the vector prefix wherever they are contiguous
    /// with it. A single pass in ascending `(replica, counter)` order is
    /// sufficient: within one replica, dots are visited in counter order,
    /// so a chain `k+1, k+2, ...` is absorbed as it is encountered.
    fn compact(&mut self) {
        let vv = &mut self.vv;
        self.cloud.retain(|dot| {
            let current = vv.get(dot.replica);
            if dot.counter == current + 1 {
                vv.extend_to(dot.replica, dot.counter);
                false
            } else {
                // Keep only dots strictly beyond the prefix; ones at or
                // below it are already covered.
                dot.counter > current
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn dot(replica: u64, counter: u64) -> Dot {
        Dot::new(ReplicaId(replica), counter)
    }

    #[test]
    fn contiguous_dots_compact_into_the_prefix() {
        let ctx = DotContext::from_dots([dot(1, 1), dot(1, 2), dot(1, 3)]);
        assert!(ctx.covers(dot(1, 3)));
        assert!(!ctx.covers(dot(1, 4)));
        // Canonical form: fully absorbed, no cloud residue.
        assert_eq!(ctx, {
            let mut c = DotContext::new();
            c.add_dot(dot(1, 1));
            c.add_dot(dot(1, 2));
            c.add_dot(dot(1, 3));
            c
        });
    }

    #[test]
    fn gap_dots_stay_in_the_cloud_without_over_claiming() {
        let ctx = DotContext::from_dot(dot(1, 7));
        assert!(ctx.covers(dot(1, 7)));
        // The whole point: (1, 7) alone must NOT imply (1, 1..=6).
        for counter in 1..7 {
            assert!(!ctx.covers(dot(1, counter)));
        }
    }

    #[test]
    fn filling_a_gap_compacts_across_it() {
        let mut ctx = DotContext::from_dots([dot(1, 1), dot(1, 3)]);
        assert!(!ctx.covers(dot(1, 2)));
        ctx.add_dot(dot(1, 2));
        // 1..=3 now contiguous; all absorbed.
        assert_eq!(
            ctx,
            DotContext::from_dots([dot(1, 1), dot(1, 2), dot(1, 3)])
        );
        assert!(ctx.covers(dot(1, 3)));
    }

    fn arb_dots() -> impl Strategy<Value = Vec<Dot>> {
        proptest::collection::vec((0u64..4, 1u64..10), 0..15)
            .prop_map(|v| v.into_iter().map(|(r, c)| dot(r, c)).collect())
    }

    proptest! {
        /// The representation is canonical: any insertion order of the same
        /// dot set produces identical contexts.
        #[test]
        fn canonical_regardless_of_insertion_order(dots in arb_dots(), seed in any::<u64>()) {
            let a = DotContext::from_dots(dots.iter().copied());
            let mut shuffled = dots.clone();
            // Deterministic pseudo-shuffle.
            let mut s = seed;
            for i in (1..shuffled.len()).rev() {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                shuffled.swap(i, (s % (i as u64 + 1)) as usize);
            }
            let mut b = DotContext::new();
            for d in shuffled {
                b.add_dot(d);
            }
            prop_assert_eq!(a, b);
        }

        /// `covers` is exactly set membership: no over-claim, no under-claim.
        #[test]
        fn covers_is_exact(dots in arb_dots()) {
            let ctx = DotContext::from_dots(dots.iter().copied());
            for r in 0..4u64 {
                for c in 1..10u64 {
                    let d = dot(r, c);
                    prop_assert_eq!(ctx.covers(d), dots.contains(&d));
                }
            }
        }

        /// Join laws, and joined coverage is the union of coverages.
        #[test]
        fn merge_is_join(xs in arb_dots(), ys in arb_dots(), zs in arb_dots()) {
            let a = DotContext::from_dots(xs.iter().copied());
            let b = DotContext::from_dots(ys.iter().copied());
            let c = DotContext::from_dots(zs.iter().copied());

            let joined = |x: &DotContext, y: &DotContext| {
                let mut m = x.clone();
                m.merge(y);
                m
            };

            prop_assert_eq!(joined(&a, &b), joined(&b, &a));
            prop_assert_eq!(joined(&joined(&a, &b), &c), joined(&a, &joined(&b, &c)));
            prop_assert_eq!(joined(&a, &a), a.clone());

            let ab = joined(&a, &b);
            for r in 0..4u64 {
                for cnt in 1..10u64 {
                    let d = dot(r, cnt);
                    prop_assert_eq!(ab.covers(d), a.covers(d) || b.covers(d));
                }
            }
        }
    }
}

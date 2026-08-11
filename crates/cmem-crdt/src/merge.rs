/// State-based CRDT merge (lattice join).
///
/// Implementations MUST be:
/// - **commutative**: `a ∨ b == b ∨ a`
/// - **associative**: `(a ∨ b) ∨ c == a ∨ (b ∨ c)`
/// - **idempotent**: `a ∨ a == a`
///
/// and monotone with respect to both inputs. These four properties are what
/// make replica convergence independent of message ordering, duplication,
/// and grouping. They are verified exhaustively by the property tests in
/// `tests/convergence.rs`; any new implementation must be added there.
pub trait Merge {
    /// Merge `other` into `self`, returning whether `self` changed.
    ///
    /// The return value must be exact: `false` iff the merge was a no-op.
    /// It exists so callers (delta forwarding, dirty tracking) can detect
    /// redundant deliveries in O(delta) instead of cloning O(state) to
    /// compare against — a distinction that dominates cost once stores are
    /// large, since deltas are small and frequent while stores are neither.
    /// `tests/convergence.rs` checks the flag against a clone-and-compare
    /// oracle.
    fn merge_changed(&mut self, other: &Self) -> bool;

    /// Merge `other` into `self`, discarding the change flag.
    fn merge(&mut self, other: &Self) {
        self.merge_changed(other);
    }
}

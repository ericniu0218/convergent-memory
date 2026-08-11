use cmem_clock::Hlc;
use serde::{Deserialize, Serialize};

use crate::Merge;

/// Last-write-wins register resolved by HLC timestamp.
///
/// Because [`Hlc`]'s order is total (replica id breaks ties), "last" is
/// well-defined and merge-order-independent: every replica picks the same
/// winner no matter when or how often states are exchanged.
///
/// Known semantic limitation, by design: LWW *discards* one of two
/// concurrent writes. That is the correct structural behavior for fields
/// like `status`, but it is exactly why concurrent contradictory *content*
/// is handled by the semantic conflict layer (and [`crate::MvRegister`]
/// exists for fields where both concurrent values must be preserved).
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
pub struct LwwRegister<T> {
    value: T,
    ts: Hlc,
}

impl<T: Clone> LwwRegister<T> {
    pub fn new(value: T, ts: Hlc) -> Self {
        Self { value, ts }
    }

    pub fn get(&self) -> &T {
        &self.value
    }

    pub fn timestamp(&self) -> Hlc {
        self.ts
    }

    /// Write `value` at `ts`. A write older than the current one is a no-op
    /// (it already lost), which makes local writes and remote merges the
    /// same operation.
    pub fn set(&mut self, value: T, ts: Hlc) -> bool {
        if ts > self.ts {
            self.value = value;
            self.ts = ts;
            true
        } else {
            false
        }
    }
}

impl<T: Clone> Merge for LwwRegister<T> {
    fn merge_changed(&mut self, other: &Self) -> bool {
        if other.ts > self.ts {
            self.value = other.value.clone();
            self.ts = other.ts;
            true
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cmem_clock::ReplicaId;

    fn ts(physical: u64, logical: u32, replica: u64) -> Hlc {
        Hlc {
            physical,
            logical,
            replica: ReplicaId(replica),
        }
    }

    #[test]
    fn newer_write_wins_older_is_noop() {
        let mut reg = LwwRegister::new("a", ts(10, 0, 1));
        assert!(reg.set("b", ts(11, 0, 1)));
        assert!(!reg.set("stale", ts(5, 0, 2)));
        assert_eq!(*reg.get(), "b");
    }

    #[test]
    fn replica_id_breaks_exact_ties_deterministically() {
        let mut a = LwwRegister::new("from-1", ts(10, 3, 1));
        let b = LwwRegister::new("from-2", ts(10, 3, 2));
        a.merge(&b);
        // Higher replica id wins the tie — arbitrary, but identical on
        // every replica, which is all convergence needs.
        assert_eq!(*a.get(), "from-2");

        let mut b2 = LwwRegister::new("from-2", ts(10, 3, 2));
        b2.merge(&LwwRegister::new("from-1", ts(10, 3, 1)));
        assert_eq!(*b2.get(), "from-2");
    }
}

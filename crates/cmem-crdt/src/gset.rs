use std::collections::BTreeSet;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::Merge;

/// Grow-only set. Merge is set union — the simplest possible lattice join.
///
/// Used for the provenance edge set: edges are only ever added, never
/// retracted, so history (supersessions, conflict flags) is monotone and
/// can never be lost by a merge.
#[derive(Clone, PartialEq, Eq, Debug, Serialize, Deserialize)]
#[serde(bound(serialize = "T: Serialize", deserialize = "T: DeserializeOwned"))]
pub struct GSet<T: Clone + Ord>(BTreeSet<T>);

impl<T: Clone + Ord> Default for GSet<T> {
    fn default() -> Self {
        Self(BTreeSet::new())
    }
}

impl<T: Clone + Ord> GSet<T> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns true if the value was not already present.
    pub fn insert(&mut self, value: T) -> bool {
        self.0.insert(value)
    }

    pub fn contains(&self, value: &T) -> bool {
        self.0.contains(value)
    }

    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.0.iter()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl<T: Clone + Ord> Merge for GSet<T> {
    fn merge_changed(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for value in &other.0 {
            if !self.0.contains(value) {
                self.0.insert(value.clone());
                changed = true;
            }
        }
        changed
    }
}

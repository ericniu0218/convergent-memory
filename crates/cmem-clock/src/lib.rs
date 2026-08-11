//! Logical clocks for convergent-memory.
//!
//! Two clock constructions with different jobs:
//!
//! - [`Hlc`] / [`HlcClock`]: hybrid logical clock timestamps. Totally ordered,
//!   close to wall-clock time, and immune to wall-clock skew corrupting
//!   causal order: if event A is observed before event B is issued, then
//!   `ts(A) < ts(B)` regardless of the physical clocks involved. Used for
//!   last-write-wins resolution.
//! - [`VersionVector`]: partial (causal) order over events. Can distinguish
//!   "concurrent" from "happened-before", which a single timestamp cannot.
//!   Used by the multi-value register and by semantic conflict detection to
//!   decide whether two writes were causally unrelated.

mod dot;
mod hlc;
mod version_vector;

pub use dot::{Dot, DotContext};
pub use hlc::{Hlc, HlcClock, ReplicaId};
pub use version_vector::{CausalOrder, VersionVector};

//! State-based CRDTs for convergent-memory.
//!
//! Every type here implements [`Merge`], whose contract (commutativity,
//! associativity, idempotence) is what guarantees that replicas applying
//! merges in any order, any grouping, any number of times converge to the
//! same state. That contract is enforced by the property tests in
//! `tests/convergence.rs`, which simulate N replicas with skewed clocks
//! issuing random concurrent operations and assert bit-identical convergence
//! under randomized gossip orders.
//!
//! Design notes:
//! - All CRDTs are *state-based* (CvRDTs): merge is a lattice join. Sync can
//!   ship either whole states or **delta fragments**: every mutator applies
//!   its effect *by merging a minimal fragment* and returns that fragment,
//!   so local mutation and remote sync share one code path and a shipped
//!   delta is exactly the applied effect.
//! - The OR-Set is an ORSWOT (no tombstones): live entries plus an exact
//!   causal context ([`cmem_clock::DotContext`]). Memory is bounded by live
//!   data, not operation history, and delta fragments carry exact causal
//!   footprints — the property that makes delta sync of removals sound.

mod gset;
mod lww;
mod merge;
mod mvreg;
mod orset;
mod store;

pub use cmem_clock::{CausalOrder, Dot, DotContext};
pub use gset::GSet;
pub use lww::LwwRegister;
pub use merge::Merge;
pub use mvreg::MvRegister;
pub use orset::OrSet;
pub use store::{Confidence, Edge, EdgeKind, EntryId, EntryView, MemoryStore, Payload, Status};

//! In-process gossip sync for convergent-memory replicas.
//!
//! This crate simulates the network instead of using one, on purpose: it is
//! a *deterministic discrete-event simulation* driven by virtual time and a
//! seeded RNG. Message latency, message loss, gossip cadence, and
//! per-replica clock skew are all configurable, and a given
//! (config, workload) pair replays identically every run — so convergence
//! times are reproducible measurements and property-test failures replay
//! exactly.
//!
//! Protocol: periodic push anti-entropy, in one of two modes
//! ([`SyncMode`]):
//!
//! - **FullState** — the naive baseline: every round ships the sender's
//!   whole state.
//! - **Delta** (default) — each round ships only the delta fragments the
//!   peer hasn't acknowledged. Per-peer ack cursors advance as receivers
//!   confirm contiguous ranges; delta history is bounded, and peers that
//!   fall behind it get a full-state catch-up. Received fragments are
//!   re-staged for forwarding, so dissemination stays transitive like true
//!   gossip. Sound removal deltas rely on exact causal contexts — see
//!   `cmem_clock::DotContext`.
//!
//! In both modes, because merge is idempotent, commutative and monotone,
//! duplication, reordering, and loss are all harmless — loss only delays
//! convergence, it cannot corrupt state.
//!
//! Real transport (threads, sockets) is deliberately *not* here: wall-clock
//! performance belongs to the benchmark crate, where it can be measured
//! honestly. This crate answers correctness-dynamics questions
//! (convergence time, staleness) in virtual time.

mod metrics;
mod sim;

pub use metrics::{SummaryStats, summarize};
pub use sim::{GossipSim, SimConfig, SimReplica, SyncMode};

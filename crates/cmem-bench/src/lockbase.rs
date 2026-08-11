//! Naive global-lock baseline: one shared store behind one mutex.
//!
//! This is the design the project argues against, implemented as favorably
//! as it can honestly be:
//!
//! - it uses [`MemoryStore`] directly rather than [`cmem_replica::Replica`],
//!   so it pays nothing for the delta staging a single shared copy has no
//!   use for;
//! - it holds the lock only around the insert itself;
//! - it does exactly the same per-write work as a CRDT replica does
//!   (dot allocation, HLC tick, causal-context capture, store insert).
//!
//! What it gets in exchange for serializing every writer is genuine
//! linearizability: one copy means zero staleness and no convergence
//! period. That is the trade the benchmark is measuring, and the report
//! states it rather than claiming a free win.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use cmem_clock::{HlcClock, ReplicaId};
use cmem_crdt::{Confidence, Dot, MemoryStore};
use serde::Serialize;

use crate::stats::LatencyStats;
use crate::workload;

/// The shared state every writer contends for.
struct SharedStore {
    clock: HlcClock,
    counter: u64,
    store: MemoryStore,
}

impl SharedStore {
    fn new() -> Self {
        Self {
            clock: HlcClock::system(ReplicaId(1)),
            counter: 0,
            store: MemoryStore::new(),
        }
    }

    fn insert(&mut self, content: String) {
        self.counter += 1;
        let dot = Dot::new(ReplicaId(1), self.counter);
        let ts = self.clock.tick();
        self.store.insert(dot, content, Confidence::new(0.9), ts);
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct LockTrial {
    pub throughput_ops_per_sec: f64,
    /// Includes lock acquisition — the whole point of the comparison.
    pub write_latency: LatencyStats,
    pub entries_total: usize,
}

/// Run one global-lock trial: `total_ops` inserts spread over `n_threads`.
pub fn run_trial(n_threads: usize, total_ops: usize) -> LockTrial {
    let ops_per_thread = total_ops / n_threads;
    let shared = Arc::new(Mutex::new(SharedStore::new()));
    let start = Arc::new(std::sync::Barrier::new(n_threads + 1));

    let (latencies, wall) = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..n_threads)
            .map(|i| {
                let shared = Arc::clone(&shared);
                let start = Arc::clone(&start);
                let mut contents = workload::contents(i, ops_per_thread);
                scope.spawn(move || {
                    let mut latencies = Vec::with_capacity(ops_per_thread);
                    start.wait();
                    for slot in contents.iter_mut() {
                        let content = std::mem::take(slot);
                        let t0 = Instant::now();
                        shared
                            .lock()
                            .expect("baseline mutex poisoned")
                            .insert(content);
                        latencies.push((Instant::now() - t0).as_nanos() as u64);
                    }
                    latencies
                })
            })
            .collect();

        start.wait();
        let t0 = Instant::now();
        let latencies: Vec<u64> = handles
            .into_iter()
            .flat_map(|h| h.join().expect("baseline thread panicked"))
            .collect();
        (latencies, t0.elapsed())
    });

    let mut latencies = latencies;
    let entries_total = shared
        .lock()
        .expect("baseline mutex poisoned")
        .store
        .known_ids()
        .count();

    LockTrial {
        throughput_ops_per_sec: (ops_per_thread * n_threads) as f64 / wall.as_secs_f64(),
        write_latency: LatencyStats::from_samples(&mut latencies).expect("writes recorded"),
        entries_total,
    }
}

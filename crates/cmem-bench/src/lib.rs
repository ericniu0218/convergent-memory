//! Concurrency benchmark: lock-free CRDT replicas vs. a naive global-lock
//! store, on identical workloads.
//!
//! Methodology decisions, all deliberate and all reported alongside the
//! numbers:
//!
//! - **Fixed total work.** Each sweep point performs the same total number
//!   of inserts regardless of thread count, so throughput curves show
//!   scaling rather than "more threads did more work", and memory stays
//!   comparable across points.
//! - **Identical inputs.** Both modes insert the same pre-generated
//!   strings; string building never lands inside a measured region.
//! - **Sync is paid for on the writer thread.** The CRDT mode's
//!   replication cost sits inside its measured window instead of being
//!   hidden in a background thread.
//! - **Median of N trials**, with the spread reported. The published
//!   statistics all come from one median trial, not a blend of several.
//! - **Convergence is verified, not assumed.** Every CRDT trial checks
//!   that all replicas ended with matching state fingerprints and the full
//!   entry count; a trial that failed to converge is flagged in the output.
//!
//! Known asymmetries the report states rather than hides: the lock
//! baseline is linearizable (zero staleness, no convergence period) and
//! holds one copy of the data, while the CRDT holds N replicas and offers
//! only eventual consistency.

pub mod crdt;
pub mod lockbase;
pub mod machine;
pub mod stats;
pub mod workload;

use serde::Serialize;

use crate::crdt::CrdtTrial;
use crate::lockbase::LockTrial;
use crate::machine::MachineSpec;
use crate::stats::{median_f64, median_trial_index};

#[derive(Clone, Debug, Serialize)]
pub struct BenchConfig {
    pub thread_counts: Vec<usize>,
    pub total_ops: usize,
    pub trials: usize,
    /// Writer operations between delta broadcasts (CRDT mode).
    pub sync_every: usize,
    pub warmup: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct ThroughputSpread {
    pub median: f64,
    pub min: f64,
    pub max: f64,
}

impl ThroughputSpread {
    fn of(values: &[f64]) -> Self {
        Self {
            median: median_f64(values),
            min: values.iter().copied().fold(f64::INFINITY, f64::min),
            max: values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct SweepPoint {
    pub threads: usize,
    pub ops_executed: usize,
    pub crdt_throughput: ThroughputSpread,
    pub lock_throughput: ThroughputSpread,
    /// Full statistics from the median-throughput CRDT trial.
    pub crdt: CrdtTrial,
    /// Full statistics from the median-throughput lock trial.
    pub lock: LockTrial,
}

#[derive(Clone, Debug, Serialize)]
pub struct BenchReport {
    pub machine: MachineSpec,
    pub config: BenchConfig,
    pub points: Vec<SweepPoint>,
    /// Peak resident set size reached by the whole sweep process — every
    /// thread count, both modes. A high-water mark, so it reflects the
    /// heaviest configuration run (in practice the largest replica count,
    /// where N replicas each hold every entry). `None` if unavailable.
    pub peak_rss_bytes: Option<u64>,
}

/// Run the full sweep, invoking `progress` before each measured point.
pub fn run_sweep(config: &BenchConfig, mut progress: impl FnMut(usize)) -> BenchReport {
    let mut points = Vec::new();

    for &threads in &config.thread_counts {
        progress(threads);

        if config.warmup {
            // Discarded: lets the allocator warm up and the CPU reach a
            // steady clock before anything is recorded.
            crdt::run_trial(threads, config.total_ops.min(4096), config.sync_every);
            lockbase::run_trial(threads, config.total_ops.min(4096));
        }

        let crdt_trials: Vec<CrdtTrial> = (0..config.trials)
            .map(|_| crdt::run_trial(threads, config.total_ops, config.sync_every))
            .collect();
        let lock_trials: Vec<LockTrial> = (0..config.trials)
            .map(|_| lockbase::run_trial(threads, config.total_ops))
            .collect();

        let crdt_tps: Vec<f64> = crdt_trials
            .iter()
            .map(|t| t.throughput_ops_per_sec)
            .collect();
        let lock_tps: Vec<f64> = lock_trials
            .iter()
            .map(|t| t.throughput_ops_per_sec)
            .collect();

        points.push(SweepPoint {
            threads,
            ops_executed: (config.total_ops / threads) * threads,
            crdt_throughput: ThroughputSpread::of(&crdt_tps),
            lock_throughput: ThroughputSpread::of(&lock_tps),
            crdt: crdt_trials[median_trial_index(&crdt_tps)].clone(),
            lock: lock_trials[median_trial_index(&lock_tps)].clone(),
        });
    }

    BenchReport {
        machine: MachineSpec::detect(),
        config: config.clone(),
        points,
        peak_rss_bytes: machine::peak_rss_bytes(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small end-to-end sweep: both modes run, the CRDT converges, and
    /// every replica ends up with every entry.
    #[test]
    fn sweep_runs_and_converges() {
        let config = BenchConfig {
            thread_counts: vec![1, 4],
            total_ops: 400,
            trials: 1,
            sync_every: 16,
            warmup: false,
        };
        let report = run_sweep(&config, |_| {});
        assert_eq!(report.points.len(), 2);
        for point in &report.points {
            assert!(
                point.crdt.converged,
                "{} threads: no convergence",
                point.threads
            );
            assert_eq!(point.crdt.entries_per_replica, point.ops_executed);
            assert_eq!(point.lock.entries_total, point.ops_executed);
            assert!(point.crdt_throughput.median > 0.0);
            assert!(point.lock_throughput.median > 0.0);
        }
        // Multi-replica points must produce staleness samples; the
        // single-replica point has no peers to be stale relative to.
        assert!(report.points[1].crdt.staleness.is_some());
        assert!(report.peak_rss_bytes.is_some_and(|rss| rss > 0));
    }
}

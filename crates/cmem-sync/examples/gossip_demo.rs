//! Demo: 5 agents write concurrently to shared memory over lossy gossip
//! with wildly skewed clocks, then converge — once with naive full-state
//! push, once with the delta protocol, on the identical workload.
//!
//! Two phases are measured separately because they tell different stories:
//! - bootstrap (building the store from nothing): delta ranges span most of
//!   the young store, so the two modes ship comparable volume;
//! - incremental (a few writes against the established store): full-state
//!   keeps shipping the entire store per message, delta ships only the new
//!   fragments — this is the regime an agent memory actually lives in.
//!
//! Run with: cargo run --example gossip_demo

use cmem_crdt::Confidence;
use cmem_sync::{GossipSim, SimConfig, SyncMode};

struct Outcome {
    bootstrap_conv: Option<u64>,
    bootstrap_units: u64,
    incr_conv: Option<u64>,
    incr_units: u64,
    p50: u64,
    p99: u64,
}

fn run(sync_mode: SyncMode) -> Outcome {
    let config = SimConfig {
        n_replicas: 5,
        gossip_interval_ms: 50,
        fanout: 2,
        latency_ms: (5, 60),
        loss_probability: 0.2,
        max_clock_skew_ms: 600_000, // clocks disagree by up to ±10 minutes
        sync_mode,
        seed: 42,
        ..SimConfig::default()
    };
    let mut sim = GossipSim::new(config);

    // Phase 1: bootstrap — 40 concurrent writes from a cold start.
    for i in 0..40u64 {
        sim.run_until(i * 50);
        let writer = (i % 5) as usize;
        sim.write(
            writer,
            format!("agent {writer} observation #{i}"),
            Confidence::new(0.9),
        );
    }
    let last_write_at = sim.now_ms();
    let bootstrap_conv = sim
        .run_until_converged(last_write_at + 60_000)
        .map(|at| at - last_write_at);
    // Let ack cursors settle so residual bootstrap resends don't bleed
    // into the incremental measurement.
    sim.run_until(sim.now_ms() + 10_000);
    let bootstrap_units = sim.units_sent();

    // Phase 2: incremental — 5 writes against the established store.
    for i in 0..5u64 {
        sim.run_until(sim.now_ms() + 50);
        let writer = (i % 5) as usize;
        sim.write(
            writer,
            format!("agent {writer} late observation #{i}"),
            Confidence::new(0.9),
        );
    }
    let last_write_at = sim.now_ms();
    let incr_conv = sim
        .run_until_converged(last_write_at + 60_000)
        .map(|at| at - last_write_at);
    let incr_units = sim.units_sent() - bootstrap_units;

    let stats = sim.staleness_summary().expect("writes were tracked");
    Outcome {
        bootstrap_conv,
        bootstrap_units,
        incr_conv,
        incr_units,
        p50: stats.p50,
        p99: stats.p99,
    }
}

fn fmt_conv(conv: Option<u64>) -> String {
    conv.map(|t| format!("{t} ms"))
        .unwrap_or_else(|| "DNF".into())
}

fn main() {
    println!(
        "workload: 5 replicas, 20% loss, ±10 min clock skew, seed 42\n\
         phase 1: 40 writes from cold start; phase 2: 5 writes on the established store\n"
    );
    println!(
        "{:<12} {:>16} {:>16} {:>16} {:>16} {:>9} {:>9}",
        "mode", "boot conv", "boot units", "incr conv", "incr units", "p50", "p99"
    );
    for mode in [SyncMode::FullState, SyncMode::Delta] {
        let o = run(mode);
        println!(
            "{:<12} {:>16} {:>16} {:>16} {:>16} {:>6} ms {:>6} ms",
            format!("{mode:?}"),
            fmt_conv(o.bootstrap_conv),
            o.bootstrap_units,
            fmt_conv(o.incr_conv),
            o.incr_units,
            o.p50,
            o.p99,
        );
    }
    println!(
        "\n(units = state records shipped; staleness percentiles cover all tracked\n\
         writes. The bootstrap window includes a 10 s idle settle period — note\n\
         that full-state keeps streaming the entire store even when nothing is\n\
         changing, while the delta protocol goes quiet once peers have acked.)"
    );
}

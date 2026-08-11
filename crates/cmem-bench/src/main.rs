use std::path::PathBuf;

use clap::Parser;
use cmem_bench::{BenchConfig, run_sweep};

/// Concurrency benchmark: CRDT replicas vs. a naive global-lock store.
#[derive(Parser, Debug)]
#[command(name = "cmem-bench", version)]
struct Args {
    /// Thread counts to sweep (also the CRDT replica count at each point).
    #[arg(long, value_delimiter = ',', default_value = "1,2,4,8,16")]
    threads: Vec<usize>,

    /// Total inserts per trial, split evenly across threads.
    #[arg(long, default_value_t = 32_768)]
    total_ops: usize,

    /// Trials per sweep point; reported statistics come from the
    /// median-throughput trial.
    #[arg(long, default_value_t = 5)]
    trials: usize,

    /// Writer operations between delta broadcasts (CRDT mode).
    #[arg(long, default_value_t = 32)]
    sync_every: usize,

    /// Skip the discarded warmup trial at each point.
    #[arg(long)]
    no_warmup: bool,

    /// Where to write the JSON results.
    #[arg(long, default_value = "bench_results.json")]
    out: PathBuf,
}

fn main() -> std::io::Result<()> {
    let args = Args::parse();
    assert!(!args.threads.is_empty(), "need at least one thread count");
    assert!(args.trials >= 1, "need at least one trial");
    assert!(args.sync_every >= 1, "sync-every must be positive");
    for &t in &args.threads {
        assert!(t >= 1, "thread counts must be positive");
        assert!(
            args.total_ops / t >= 1,
            "total-ops ({}) too small for {t} threads",
            args.total_ops
        );
    }

    if cfg!(debug_assertions) {
        eprintln!(
            "WARNING: debug build. Numbers are meaningless — rerun with \
             `cargo run --release -p cmem-bench`.\n"
        );
    }

    let config = BenchConfig {
        thread_counts: args.threads.clone(),
        total_ops: args.total_ops,
        trials: args.trials,
        sync_every: args.sync_every,
        warmup: !args.no_warmup,
    };

    eprintln!(
        "sweep: threads={:?} total_ops={} trials={} sync_every={}",
        config.thread_counts, config.total_ops, config.trials, config.sync_every
    );

    let report = run_sweep(&config, |threads| {
        eprintln!("  running {threads} threads...")
    });

    println!(
        "\n{:>7}  {:>14}  {:>14}  {:>7}  {:>12}  {:>12}  {:>10}  {:>11}",
        "threads",
        "crdt ops/s",
        "lock ops/s",
        "speedup",
        "crdt p99 µs",
        "lock p99 µs",
        "conv ms",
        "stale p99 µs"
    );
    for point in &report.points {
        let crdt_tps = point.crdt_throughput.median;
        let lock_tps = point.lock_throughput.median;
        println!(
            "{:>7}  {:>14.0}  {:>14.0}  {:>6.2}x  {:>12.1}  {:>12.1}  {:>10.1}  {:>11}",
            point.threads,
            crdt_tps,
            lock_tps,
            crdt_tps / lock_tps,
            point.crdt.write_latency.p99_ns as f64 / 1000.0,
            point.lock.write_latency.p99_ns as f64 / 1000.0,
            point.crdt.convergence_ms,
            point
                .crdt
                .staleness
                .map(|s| format!("{:.1}", s.p99_ns as f64 / 1000.0))
                .unwrap_or_else(|| "n/a".into()),
        );
        if !point.crdt.converged {
            eprintln!("  !! {} threads: replicas did NOT converge", point.threads);
        }
    }

    std::fs::write(&args.out, serde_json::to_string_pretty(&report)?)?;
    eprintln!("\nwrote {}", args.out.display());
    Ok(())
}

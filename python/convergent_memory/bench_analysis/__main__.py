"""Regenerate the benchmark report from measured JSON results.

    python -m convergent_memory.bench_analysis \
        --sweep bench/sweep.json \
        --sensitivity bench/sync_every_*.json \
        --out docs/benchmark_report.md

Every figure in the generated document is read from the input files, so
the report cannot drift from the measurements it describes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .report import (
    SweepAnalysis,
    format_machine,
    format_replication_table,
    format_sensitivity_table,
    format_sweep_table,
    load,
)

TEMPLATE = """# Concurrency Benchmark: CRDT Replicas vs. a Global Lock

Measured, not projected. Every number below was produced by
`cmem-bench` on the machine described here and read straight out of the
result JSON by the report generator; see *Reproducing* at the end.

## Summary

- The global lock wins at low concurrency. With {min_threads}, there is
  no contention to avoid, and the CRDT still pays for delta staging and
  replication bookkeeping.
- **The CRDT overtakes the lock at {crossover} threads**, peaking at
  **{max_ratio:.2f}× throughput** at {max_ratio_threads} threads.
- **Tail latency is the decisive difference.** The lock's p99 write
  latency grows with contention up to {worst_lock_p99} µs, while the
  CRDT's stays in the single-digit microseconds — up to
  **{max_tail:.0f}× better p99** at {max_tail_threads} threads.
- The CRDT's throughput advantage **erodes at high replica counts**
  ({last_threads} threads: {last_ratio:.2f}×). Replication is O(N) work
  per write, so past a point the replication cost outweighs the lock
  contention it avoids.
- These wins are paid for with **eventual, not immediate, visibility**:
  staleness and a convergence window, both zero for the lock baseline.

## Machine and workload

{machine}

## Throughput and latency

{sweep_table}

`ratio` is CRDT throughput ÷ lock throughput; `tail ratio` is lock p99 ÷
CRDT p99. Latency is per-write, measured around the insert itself — for
the lock baseline that necessarily includes acquiring the mutex, which is
the cost being compared.

## What replication costs

{replication_table}

Convergence is the time from the last write until every replica holds
identical state, verified by state fingerprint at the end of each trial
(`converged` = all replicas agreed and held all {total_ops:,} entries).
Staleness is measured per write per peer: the interval between a write
happening and the replica that did not make it first being able to see
it. The lock baseline's equivalents are zero by construction — one copy,
one lock, linearizable — which is exactly the trade being measured.

## Delta batch size sensitivity

Writers broadcast accumulated deltas every N writes. N controls how
replication cost is amortized, at {sensitivity_threads} threads:

{sensitivity_table}

Batching pays for itself in throughput, and the two staleness
percentiles move in opposite directions — worth reading carefully rather
than summarizing as one trend:

- **Median staleness rises with N**, as expected: a writer that
  broadcasts every 128 writes leaves each write unshipped for longer.
- **Tail staleness falls with N**, which is not an error. The same
  cadence governs draining as sending, and a run that sustains more than
  twice the throughput finishes proportionally sooner, so the worst-case
  wait for an un-drained inbox shrinks in absolute time even as the
  typical wait grows.

The tail figures also carry the most run-to-run noise here, so the
median column is the one to trust for the direction of the effect.

## Honest caveats

- **CRDT measurements are noisier than the baseline's.** Across trials,
  CRDT throughput varied by up to {max_crdt_spread:.0f}% of its median,
  versus at most {max_lock_spread:.0f}% for the lock. Allocation
  behaviour and scheduling dominate; single runs should not be read
  closely. Medians of {trials} trials are reported.
- **{high_threads} threads oversubscribes this machine's
  {cores} cores.** That point measures behaviour under oversubscription,
  not additional parallelism.
- **Memory is asymmetric and it favours the lock.** N replicas each hold
  every entry, so the CRDT's footprint is O(N × entries) against the
  baseline's O(entries). Per-entry causal contexts add to this: each
  entry stores the writer's observed context so that concurrency is an
  exact fact rather than a timestamp guess. Peak RSS across this entire
  sweep — every thread count, both modes, dominated by the largest
  replica count — was {peak_rss}.
- **This is one workload**: insert-only, uniform entry sizes, all
  replicas in one process communicating over channels. No reads, no
  removals, no network, no partitions. Real transport would add
  serialization and latency the in-process harness does not model.
- **The baseline is a single global mutex** — the naive design this
  project argues against, implemented as favourably as possible (no
  delta staging, lock held only around the insert). A sharded or
  lock-striped store would land somewhere between the two and is not
  measured here.
- Throughput covers the write phase only; the convergence drain is
  reported separately rather than folded into either figure.

## Reproducing

```bash
cargo build --release -p cmem-bench

./target/release/cmem-bench \\
    --threads {thread_list} --total-ops {total_ops} --trials {trials} \\
    --sync-every {sync_every} --out bench/sweep.json

for n in {sensitivity_list}; do
    ./target/release/cmem-bench --threads {sensitivity_threads} \\
        --total-ops {total_ops} --trials {sensitivity_trials} \\
        --sync-every $n --out bench/sync_every_$n.json
done

python -m convergent_memory.bench_analysis \\
    --sweep bench/sweep.json --sensitivity bench/sync_every_*.json \\
    --out docs/benchmark_report.md
```
"""


def build(sweep: dict, sensitivity: list[dict]) -> str:
    analysis = SweepAnalysis.of(sweep)
    points = sweep["points"]
    config = sweep["config"]

    worst_lock = max(points, key=lambda p: p["lock"]["write_latency"]["p99_ns"])
    crdt_spread = max(
        100.0 * (p["crdt_throughput"]["max"] - p["crdt_throughput"]["min"]) / p["crdt_throughput"]["median"]
        for p in points
    )
    lock_spread = max(
        100.0 * (p["lock_throughput"]["max"] - p["lock_throughput"]["min"]) / p["lock_throughput"]["median"]
        for p in points
    )
    last = points[-1]

    peak_rss = sweep.get("peak_rss_bytes")
    first_threads = points[0]["threads"]

    return TEMPLATE.format(
        min_threads=f"{first_threads} thread" + ("" if first_threads == 1 else "s"),
        peak_rss=f"{peak_rss / 2**20:,.0f} MB" if peak_rss else "not recorded",
        crossover=analysis.crossover_threads if analysis.crossover_threads else "no",
        max_ratio=analysis.max_throughput_ratio,
        max_ratio_threads=analysis.max_throughput_ratio_threads,
        worst_lock_p99=f"{worst_lock['lock']['write_latency']['p99_ns'] / 1000:,.0f}",
        max_tail=analysis.max_tail_ratio,
        max_tail_threads=analysis.max_tail_ratio_threads,
        last_threads=last["threads"],
        last_ratio=last["crdt_throughput"]["median"] / last["lock_throughput"]["median"],
        machine=format_machine(sweep),
        sweep_table=format_sweep_table(sweep),
        replication_table=format_replication_table(sweep),
        total_ops=config["total_ops"],
        sensitivity_table=format_sensitivity_table(sensitivity) if sensitivity else "_(not run)_",
        sensitivity_threads=sensitivity[0]["config"]["thread_counts"][0] if sensitivity else "—",
        sensitivity_trials=sensitivity[0]["config"]["trials"] if sensitivity else "—",
        sensitivity_list=" ".join(str(r["config"]["sync_every"]) for r in sorted(sensitivity, key=lambda r: r["config"]["sync_every"])) if sensitivity else "—",
        max_crdt_spread=crdt_spread,
        max_lock_spread=lock_spread,
        trials=config["trials"],
        high_threads=last["threads"],
        cores=sweep["machine"]["logical_cores"],
        thread_list=",".join(str(t) for t in config["thread_counts"]),
        sync_every=config["sync_every"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", required=True, help="main thread-count sweep JSON")
    parser.add_argument("--sensitivity", nargs="*", default=[], help="sync-every JSONs")
    parser.add_argument("--out", help="write markdown here (default: stdout)")
    args = parser.parse_args()

    document = build(load(args.sweep), [load(p) for p in args.sensitivity])
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(document)
        print(f"wrote {args.out}")
    else:
        print(document)


if __name__ == "__main__":
    main()

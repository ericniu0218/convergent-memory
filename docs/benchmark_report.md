# Concurrency Benchmark: CRDT Replicas vs. a Global Lock

Measured, not projected. Every number below was produced by
`cmem-bench` on the machine described here and read straight out of the
result JSON by the report generator; see *Reproducing* at the end.

## Summary

- The global lock wins at low concurrency. With 1 thread, there is
  no contention to avoid, and the CRDT still pays for delta staging and
  replication bookkeeping.
- **The CRDT overtakes the lock at 4 threads**, peaking at
  **2.14× throughput** at 8 threads.
- **Tail latency is the decisive difference.** The lock's p99 write
  latency grows with contention up to 535 µs, while the
  CRDT's stays in the single-digit microseconds — up to
  **108× better p99** at 16 threads.
- The CRDT's throughput advantage **erodes at high replica counts**
  (16 threads: 1.17×). Replication is O(N) work
  per write, so past a point the replication cost outweighs the lock
  contention it avoids.
- These wins are paid for with **eventual, not immediate, visibility**:
  staleness and a convergence window, both zero for the lock baseline.

## Machine and workload

- **CPU**: Apple M5 (10 logical cores)
- **Memory**: 16 GB
- **Platform**: aarch64 macos, release build
- **Workload**: 32,768 inserts per trial, split evenly across threads; 5 trials per point (median reported); delta broadcast every 32 writes

## Throughput and latency

| threads | CRDT ops/s | lock ops/s | ratio | CRDT p50 µs | lock p50 µs | CRDT p99 µs | lock p99 µs | tail ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,152,572 | 1,662,039 | 0.69× | 0.7 | 0.5 | 1.9 | 1.2 | 0.6× |
| 2 | 826,045 | 988,089 | 0.84× | 1.6 | 0.6 | 3.0 | 21.6 | 7.2× |
| 4 | 995,763 | 477,380 | 2.09× | 1.5 | 2.1 | 3.8 | 158.8 | 42.4× |
| 8 | 815,565 | 381,741 | 2.14× | 1.5 | 2.6 | 3.7 | 272.5 | 74.3× |
| 16 | 471,553 | 402,004 | 1.17× | 1.6 | 4.0 | 5.0 | 534.6 | 107.8× |

`ratio` is CRDT throughput ÷ lock throughput; `tail ratio` is lock p99 ÷
CRDT p99. Latency is per-write, measured around the insert itself — for
the lock baseline that necessarily includes acquiring the mutex, which is
the cost being compared.

## What replication costs

| threads | convergence ms | staleness p50 µs | staleness p99 µs | staleness max µs | sync p99 µs | converged |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 1 | 0.00 | — | — | — | 4.4 | yes |
| 2 | 0.44 | 58.9 | 645.1 | 813.3 | 75.5 | yes |
| 4 | 1.33 | 65.9 | 2,034.2 | 2,471.6 | 341.3 | yes |
| 8 | 10.69 | 180.1 | 18,274.4 | 18,816.3 | 5,260.3 | yes |
| 16 | 35.07 | 4,498.4 | 46,421.2 | 52,644.8 | 16,186.0 | yes |

Convergence is the time from the last write until every replica holds
identical state, verified by state fingerprint at the end of each trial
(`converged` = all replicas agreed and held all 32,768 entries).
Staleness is measured per write per peer: the interval between a write
happening and the replica that did not make it first being able to see
it. The lock baseline's equivalents are zero by construction — one copy,
one lock, linearizable — which is exactly the trade being measured.

## Delta batch size sensitivity

Writers broadcast accumulated deltas every N writes. N controls how
replication cost is amortized, at 8 threads:

| sync every N writes | CRDT ops/s | write p99 µs | staleness p50 µs | staleness p99 µs | convergence ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 328,159 | 5.1 | 11.4 | 38,857.0 | 17.38 |
| 8 | 652,134 | 5.3 | 41.4 | 15,456.0 | 8.52 |
| 32 | 748,647 | 4.8 | 148.8 | 16,840.3 | 9.25 |
| 128 | 857,096 | 4.9 | 521.8 | 9,747.5 | 6.15 |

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
  CRDT throughput varied by up to 62% of its median,
  versus at most 24% for the lock. Allocation
  behaviour and scheduling dominate; single runs should not be read
  closely. Medians of 5 trials are reported.
- **16 threads oversubscribes this machine's
  10 cores.** That point measures behaviour under oversubscription,
  not additional parallelism.
- **Memory is asymmetric and it favours the lock.** N replicas each hold
  every entry, so the CRDT's footprint is O(N × entries) against the
  baseline's O(entries). Per-entry causal contexts add to this: each
  entry stores the writer's observed context so that concurrency is an
  exact fact rather than a timestamp guess. Peak RSS across this entire
  sweep — every thread count, both modes, dominated by the largest
  replica count — was 863 MB.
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

./target/release/cmem-bench \
    --threads 1,2,4,8,16 --total-ops 32768 --trials 5 \
    --sync-every 32 --out bench/sweep.json

for n in 1 8 32 128; do
    ./target/release/cmem-bench --threads 8 \
        --total-ops 32768 --trials 3 \
        --sync-every $n --out bench/sync_every_$n.json
done

python -m convergent_memory.bench_analysis \
    --sweep bench/sweep.json --sensitivity bench/sync_every_*.json \
    --out docs/benchmark_report.md
```

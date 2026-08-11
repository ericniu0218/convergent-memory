# Convergent Memory

**A shared memory store for AI agents that never blocks a writer, never loses a
write, and — unlike a plain CRDT — notices when two agents record things that
contradict each other.**

Rust core (CRDTs, clocks, replication, benchmarks) with a Python layer for
semantic analysis and reporting. No global lock, no last-write-wins data loss,
and no hand-waving about what is proven versus what is merely estimated.

**At a glance** — 6 Rust crates + 3 Python modules · 91 tests (61 Rust, 30
Python) · property-based convergence testing over randomized multi-replica
scenarios · a multithreaded benchmark against a global-lock baseline with
[published methodology and numbers](docs/benchmark_report.md).

---

## The problem

Two agents work the same task at the same time. Agent A learns the deploy target
is `us-east-1` and writes it down. Milliseconds later, on another machine, Agent
B learns it is `us-west-2` and writes that down. Neither has seen the other's
note yet.

What should the shared memory do?

| Option | What goes wrong |
| --- | --- |
| **Take a global lock** so only one agent writes at a time | Correct, but every agent queues behind one mutex. Measured below: p99 write latency degrades from 1.2 µs to 535 µs as writers pile up. |
| **Last write wins** | Whichever note lands second silently erases the first. Information the system was explicitly given is gone, and nobody is told. |
| **Keep both** | The store is now internally consistent and semantically broken: it will confidently report two different deploy targets, forever. |

This project takes the third option — and then fixes it.

### Why "just use a CRDT" isn't the answer

A **CRDT** (conflict-free replicated data type) is a data structure whose merge
operation is mathematically guaranteed to produce identical results on every
machine, no matter what order updates arrive in, how often they are duplicated,
or which ones are delayed. That solves the *structural* problem completely: no
lost writes, no permanent divergence, no coordination needed to accept a write.

But convergence is a guarantee about **structure, not meaning**. Those two
deploy-target notes have different IDs, so they never structurally conflict.
Every replica converges — on a state containing both contradictory entries, and
keeps them happily forever.

Catching that requires answering two very different questions:

1. **Were these two writes actually concurrent?** — a *causality* question. If B
   wrote its note after seeing A's, that's a deliberate revision, not a conflict.
   This project answers it **exactly**, from causal metadata.
2. **Do they contradict each other?** — a *semantics* question, answered with
   embeddings and a threshold. This is a **heuristic**, and
   [Known limitations](#known-limitations) states exactly how it fails rather
   than implying the system "resolves" contradictions.

That split — provable underneath, honest estimate on top — is the design.

---

## Results

### Concurrency benchmark

Real OS threads writing to N lock-free replicas, versus the same workload
against a naive global-mutex store. Apple M5 (10 cores), 32,768 inserts per
trial, median of 5 trials. Full methodology and caveats:
**[docs/benchmark_report.md](docs/benchmark_report.md)**.

| threads | CRDT ops/s | lock ops/s | ratio | CRDT p99 | lock p99 | tail advantage |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,152,572 | 1,662,039 | 0.69× | 1.9 µs | 1.2 µs | — |
| 2 | 826,045 | 988,089 | 0.84× | 3.0 µs | 21.6 µs | 7× |
| 4 | 995,763 | 477,380 | 2.09× | 3.8 µs | 158.8 µs | 42× |
| 8 | 815,565 | 381,741 | 2.14× | 3.7 µs | 272.5 µs | 74× |
| 16 | 471,553 | 402,004 | 1.17× | 5.0 µs | 534.6 µs | 108× |

*(p99 = the slowest 1% of writes — the number that determines whether a system
feels responsive under load.)*

**How to read this honestly:**

- The lock **wins** when uncontended. With one writer there is no contention to
  avoid, and the CRDT still pays for replication bookkeeping.
- The CRDT overtakes it at **4 threads** and peaks at **2.14×** throughput.
- The decisive difference is the **tail**: the lock's p99 degrades ~450× under
  contention while the CRDT stays in single-digit microseconds — up to **108×
  better**.
- The throughput advantage **erodes at 16 replicas** (1.17×), because
  replication is O(N) work per write. Past a point, replicating costs more than
  the lock contention it avoids. Reporting this matters more than picking the
  thread count that flatters the design.
- It is paid for with **eventual, not immediate, visibility** (staleness and a
  convergence window, both zero for the lock) and **O(N × entries) memory**.

Every number in that report is regenerated from the raw measurement JSON by
`python -m convergent_memory.bench_analysis`, so the prose cannot drift from the
data.

### Correctness

61 Rust tests and 30 Python tests. The load-bearing ones are **property-based**:
rather than checking hand-picked examples, they generate thousands of randomized
scenarios and assert an invariant holds in all of them.

The headline property runs **512 randomized scenarios**, each spinning up 2–5
simulated replicas with deliberately broken clocks (drifting up to ~23 days
apart, some frozen, some running backwards), issuing random concurrent
operations with random partial gossip, then running anti-entropy in a random
order — and asserting every replica ends **bit-for-bit identical**. Merge
commutativity, associativity, and idempotence are tested separately, per
primitive and for the composed store.

```bash
cargo test
```

---

## Architecture

```mermaid
flowchart TB
    subgraph py["Python — heuristic layers, fast iteration"]
        Q["query<br/>semantic search over converged state"]
        S["semantic<br/>conflict detection:<br/>causality AND embedding similarity"]
        BA["bench_analysis<br/>generates the benchmark report"]
    end

    PYO3{{"PyO3 / maturin — in-process, no serialization"}}

    subgraph rs["Rust — provable core"]
        REP["cmem-replica<br/>one replica per agent: identity,<br/>ID allocation, sync surface"]
        CRDT["cmem-crdt<br/>ORSWOT, LWW/MV registers,<br/>provenance edge graph"]
        CLK["cmem-clock<br/>hybrid logical clocks,<br/>version vectors, dot contexts"]
        SYNC["cmem-sync<br/>deterministic gossip simulation"]
        BENCH["cmem-bench<br/>threads vs. global-lock baseline"]
    end

    Q --> PYO3
    S --> PYO3
    PYO3 --> REP
    SYNC --> REP
    BENCH --> REP
    REP --> CRDT
    CRDT --> CLK
    BENCH -.->|"measurement JSON"| BA
```

Every agent owns a replica. Writes are applied locally with **zero
coordination**, and replicas exchange deltas to converge:

```mermaid
flowchart LR
    A["Agent 1<br/>replica"] <-->|delta| B["Agent 2<br/>replica"]
    B <-->|delta| C["Agent 3<br/>replica"]
    A <-->|delta| C
```

| Crate / module | Responsibility |
| --- | --- |
| `cmem-clock` | Hybrid logical clocks, version vectors, **dot contexts** (exact causal footprints) |
| `cmem-crdt` | The CRDT types and the composed `MemoryStore` document |
| `cmem-replica` | Per-agent replica: clock + ID allocation + agent-level API + sync |
| `cmem-sync` | Deterministic discrete-event gossip simulation (latency, loss, skew) |
| `cmem-bench` | Multithreaded benchmark and the global-lock baseline |
| `cmem-py` | PyO3 bindings → `convergent_memory._core` |
| `convergent_memory.semantic` | Conflict detection (embeddings + causality) |
| `convergent_memory.query` | Semantic search over converged state |
| `convergent_memory.bench_analysis` | Regenerates the benchmark report from JSON |

---

## Four problems that had to be solved

These are the parts that were genuinely hard, and why the obvious approach
fails in each case.

### 1. You cannot trust wall clocks

Deciding "which write came last" using system time is unsound: machine clocks
drift, jump, and disagree. A replica whose clock is 10 minutes fast would win
every conflict it takes part in.

The fix is a **hybrid logical clock** — a timestamp of
`(physical time, logical counter, replica ID)` that tracks real time closely but
is *forced* to respect causality: if a replica observes an event before issuing
its own, its timestamp is guaranteed to be greater. Including the replica ID
makes the ordering *total*, so every replica independently picks the same
winner with no communication.

The clock's time source is injectable, which is what makes the guarantee
*testable*: the suite drives replicas on frozen clocks, backwards-running
clocks, and clocks days apart, then asserts causality still holds.

### 2. Deleting things is harder than adding them

A naive "two-phase set" can delete an element but can never re-add it. An
**observed-remove set** fixes that, but the textbook version leaves a tombstone
per deletion — so memory grows with *operation history*, forever.

This uses an **ORSWOT** (observed-remove set without tombstones): live entries
plus a compact record of every event ever seen. A deletion is represented by the
*absence* of an entry the replica knows about, so memory is bounded by live
data rather than history. A test runs 1,000 add/delete cycles and asserts no
live records remain — the causal record compacts to a single counter per
replica instead of 1,000 tombstones.

It also preserves the property that matters under concurrency: if one agent
deletes an entry while another concurrently re-adds it, the re-add **wins**
rather than being silently dropped.

### 3. "Concurrent" is a causal fact, not a timestamp coincidence

To flag a contradiction you must know the two writes were genuinely concurrent —
neither author had seen the other's note. Timestamps cannot answer this: they
are totally ordered by construction, so *everything* looks sequential.

So each entry records the writer's **causal context** at the moment of writing.
Then "A happened before B" is exact: B's context covers A's creating event.

That required a subtle piece of machinery. The usual tool — a version vector —
can only express "I've seen everything up to #7"; it *cannot* say "I've seen #7"
without also claiming #1–#6. That over-claim is harmless for whole-state sync
but silently corrupts delta sync: a small update would assert causal knowledge
it doesn't carry, and receivers would treat never-delivered writes as deleted.
The **dot context** (a version-vector prefix plus an explicit set of
out-of-order events) makes contexts exact. A property test asserts coverage is
*exactly* set membership — no over-claiming, no under-claiming.

### 4. Naive replication ships the entire store, forever

The simplest sync gossips a full snapshot every round — correct, and wasteful.
The **delta protocol** here tracks per-peer acknowledgement cursors over a
bounded history, ships only what each peer is missing, and falls back to a full
snapshot for peers too far behind.

Measured on the gossip demo: incremental writes against an established store
ship **~19× fewer records**, and delta traffic goes **completely silent** once
replicas agree — while full-state push keeps streaming forever.

```bash
cargo run --example gossip_demo
```

---

## Engineering highlights

The kind of thing that only shows up once you measure:

- **A quadratic merge, found by benchmarking.** Every insert merges a
  one-element delta into the store — but the merge scanned *all* local entries
  looking for deletions, making the whole workload O(n²). Fixed by enumerating
  the incoming delta's events directly when its context is small (always true
  for a delta, never for a full snapshot), with the scan kept as a fallback. A
  test forces both paths and asserts they agree.

- **Change detection that cloned the entire store.** Delta forwarding needed to
  know "did this actually change anything?", and the first version answered by
  cloning and comparing — O(state) per delta. The merge now *reports* whether it
  changed anything, in O(delta). A property test verifies that flag against a
  clone-and-compare oracle, because a flag that guessed "yes, changed" whenever
  it was unsure would silently reintroduce the echo storm described next.

  Combined effect of these two fixes on the same workload:
  **5.99 s → 1.11 s, and 2.9 GB → 131 MB.**

- **An echo storm.** Forwarding every received delta seemed right for gossip —
  until fully-disseminated data started circulating forever, since each forward
  minted a fresh un-acknowledged update. Fixed by forwarding only *effective*
  deltas (ones that actually changed local state), with a regression test
  asserting network traffic drops to exactly zero after convergence.

- **The benchmark verifies its own premise.** Every trial checks that all
  replicas ended with matching state fingerprints and the full entry count, so a
  run that failed to converge is reported as invalid rather than quietly
  producing throughput numbers.

---

## Quickstart

```bash
# Rust core: full test suite, including the property-based convergence tests
cargo test

# Gossip simulation: 5 agents, 20% packet loss, clocks ±10 minutes apart
cargo run --example gossip_demo

# Concurrency benchmark (release mode matters)
cargo build --release -p cmem-bench
./target/release/cmem-bench --threads 1,2,4,8,16 --out bench/sweep.json
```

```bash
# Python layers
python3.12 -m venv .venv && . .venv/bin/activate
pip install maturin pytest
maturin develop                 # builds the Rust core into the venv
pip install 'fastembed>=0.4'    # optional: real local embedding model
pytest python/tests
```

Concurrent writes, causality, and conflict detection end to end:

```python
from convergent_memory import Replica
from convergent_memory.semantic import ConflictDetector, FastEmbedEmbedder
from convergent_memory.query import MemoryQuery

a, b = Replica(1), Replica(2)
x = a.insert("deploy target is us-east-1", 0.9)
y = b.insert("deploy target is us-west-2", 0.8)   # concurrent — neither saw the other
a.apply_remote(b.snapshot())                      # replicas sync

a.causal_relation(x, y)      # -> "concurrent"  (a causal fact, not a clock guess)

detector = ConflictDetector(FastEmbedEmbedder(), similarity_threshold=0.75)
detector.scan_and_flag(a)    # -> [ConflictCandidate(x, y, similarity=0.90)]

# Search withholds BOTH sides of an unresolved contradiction: returning
# either one as "the answer" would be wrong.
q = MemoryQuery(a, FastEmbedEmbedder())
q.search("deploy target")                        # -> []
q.search("deploy target", include_history=True)  # -> both, labelled conflicted
```

The embedding model runs locally (ONNX MiniLM via `fastembed`) — no API calls,
no PyTorch dependency, and reproducible offline after a one-time download.

---

## Known limitations

Stated plainly, because the difference between these categories *is* the point
of the project.

**Provably guaranteed.** Structural convergence: all replicas reach an identical
state once updates are exchanged, verified by exhaustive property-based testing
across randomized interleavings, gossip orders, message duplication, and clock
skew. Causal relationships between entries (`before` / `after` / `concurrent`)
are likewise exact, read from recorded causal contexts.

**Heuristic, with known failure modes.** Deciding whether two concurrently
written entries actually *contradict* each other. The detector combines an exact
signal (causal concurrency) with an estimated one (embedding similarity above a
threshold). That estimate has:

- **false positives** — related but compatible entries ("deploy uses us-east-1"
  vs "backups also live in us-east-1") can be flagged;
- **false negatives** — contradictions phrased dissimilarly will be missed.

A flag means *needs resolution*, never *resolved*. Resolution is an explicit
caller decision, recorded as a status change with the conflict edge retained as
provenance. The similarity proxy can be swapped for an NLI or LLM contradiction
classifier behind the same interface.

**Out of scope.** Real network transport (replication is in-process today),
network partitions beyond eventual delivery, Byzantine or malicious replicas,
replica authentication, and persistence beyond the provided
serialization round-trip.

---

## Roadmap

- Real network transport (`tonic`/gRPC) reusing the same replica and merge logic
- NLI or LLM contradiction classifier, with measured precision/recall against
  the current embedding heuristic
- An MCP server or LangGraph checkpointer backend, so a real coding agent can
  use it rather than synthetic benchmark writers

//! CRDT mode: N writer threads, each owning a private replica.
//!
//! No thread ever waits on a shared lock to write. Each writer inserts into
//! its own replica and, every `sync_every` operations, broadcasts its
//! accumulated delta to peers over channels and drains whatever peers sent
//! it. Sync work happens *on the writer thread*, inside the measured
//! window, so the reported throughput pays for replication rather than
//! hiding it in a background thread.
//!
//! After the write phase, a barrier-synchronized anti-entropy loop runs
//! until no replica has anything left to send or apply; the time from the
//! last write to that point is the convergence time.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Barrier};
use std::time::Instant;

use cmem_clock::ReplicaId;
use cmem_crdt::{Confidence, EntryId, MemoryStore};
use cmem_replica::Replica;
use serde::Serialize;

use crate::stats::LatencyStats;
use crate::workload;

/// One thread's measurements, returned to the coordinator for merging.
struct ThreadOutcome {
    write_latencies: Vec<u64>,
    sync_latencies: Vec<u64>,
    /// When this thread's own writes happened.
    write_times: Vec<(EntryId, Instant)>,
    /// When this thread first learned of another replica's entry.
    first_sight: HashMap<EntryId, Instant>,
    last_write_at: Instant,
    converged_at: Instant,
    fingerprint: u64,
    entries_known: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct CrdtTrial {
    pub throughput_ops_per_sec: f64,
    pub write_latency: LatencyStats,
    pub sync_latency: Option<LatencyStats>,
    /// Virtual-free, real elapsed time from the last write until every
    /// replica held identical state.
    pub convergence_ms: f64,
    /// Per-write, per-peer time from write to first visibility elsewhere.
    pub staleness: Option<LatencyStats>,
    /// Whether all replicas ended with identical state fingerprints. A
    /// false here invalidates the trial.
    pub converged: bool,
    pub entries_per_replica: usize,
}

/// A cheap order-independent checksum of a store's observable state.
///
/// Bit-exact convergence is already proven by the property suite; here a
/// checksum keeps the end-of-run equality check O(n) without cloning N
/// full stores. XOR-folding per-entry hashes makes it independent of
/// iteration order.
fn fingerprint(store: &MemoryStore) -> u64 {
    fn mix(mut h: u64) -> u64 {
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51afd7ed558ccd);
        h ^= h >> 33;
        h.wrapping_mul(0xc4ceb9fe1a85ec53)
    }
    let mut acc = 0u64;
    for id in store.known_ids() {
        let view = store.view(&id).expect("known id has a view");
        let mut h = mix(id.0.replica.0 ^ mix(id.0.counter));
        h ^= mix(view.content.len() as u64);
        h ^= mix(view.confidence.to_bits() as u64);
        h ^= mix(view.status as u64 + 1);
        h ^= mix(u64::from(view.live) + 7);
        acc ^= mix(h);
    }
    for edge in store.edges() {
        acc ^= mix(edge.from.0.counter ^ mix(edge.to.0.counter ^ (edge.kind as u64 + 3)));
    }
    acc
}

#[allow(clippy::too_many_arguments)]
fn writer_thread(
    index: usize,
    n_threads: usize,
    ops: usize,
    sync_every: usize,
    mut contents: Vec<String>,
    peers: Vec<Sender<MemoryStore>>,
    inbox: Receiver<MemoryStore>,
    start: Arc<Barrier>,
    round: Arc<Barrier>,
    activity: Arc<AtomicUsize>,
) -> ThreadOutcome {
    let mut replica = Replica::system(ReplicaId(index as u64 + 1));
    let mut write_latencies = Vec::with_capacity(ops);
    let mut sync_latencies = Vec::with_capacity(ops / sync_every.max(1) + 1);
    let mut write_times = Vec::with_capacity(ops);
    let mut first_sight: HashMap<EntryId, Instant> = HashMap::new();

    // Drains the inbox, recording when previously-unseen entries arrive.
    // Reading ids off the *fragment* keeps this O(delivered) rather than
    // O(store).
    let drain = |replica: &mut Replica,
                 inbox: &Receiver<MemoryStore>,
                 first_sight: &mut HashMap<EntryId, Instant>|
     -> bool {
        let mut applied = false;
        while let Ok(fragment) = inbox.try_recv() {
            let arrival = Instant::now();
            for id in fragment.known_ids() {
                first_sight.entry(id).or_insert(arrival);
            }
            // `apply_remote` merges without re-staging the fragment for
            // forwarding. The topology here is a full mesh — every writer
            // broadcasts its own deltas to every peer directly — so
            // transitive forwarding would be pure amplification: each
            // entry would be re-sent by every replica that received it,
            // turning O(N) traffic per write into O(N²) and inflating
            // every delta with data its recipients already have.
            // `apply_remote_delta` (which does re-stage) is for partial
            // topologies, and the gossip simulation covers that case.
            replica.apply_remote(&fragment);
            applied = true;
        }
        applied
    };

    start.wait();

    for (k, slot) in contents.iter_mut().enumerate() {
        let content = std::mem::take(slot);
        let t0 = Instant::now();
        let id = replica.insert(content, Confidence::new(0.9));
        let t1 = Instant::now();
        write_latencies.push((t1 - t0).as_nanos() as u64);
        write_times.push((id, t1));

        if (k + 1) % sync_every == 0 {
            let s0 = Instant::now();
            if let Some(delta) = replica.take_pending_delta() {
                for peer in &peers {
                    let _ = peer.send(delta.clone());
                }
            }
            drain(&mut replica, &inbox, &mut first_sight);
            sync_latencies.push((Instant::now() - s0).as_nanos() as u64);
        }
    }
    let last_write_at = Instant::now();

    // --- anti-entropy to quiescence -------------------------------------
    // Each round: everyone broadcasts pending, then everyone drains. A
    // round in which no replica sent or applied anything means the cluster
    // is quiet, which (merges being monotone) means converged.
    round.wait();
    loop {
        let mut active = false;
        if let Some(delta) = replica.take_pending_delta() {
            active = true;
            for peer in &peers {
                let _ = peer.send(delta.clone());
            }
        }
        round.wait();

        if drain(&mut replica, &inbox, &mut first_sight) {
            active = true;
        }
        if active {
            activity.fetch_add(1, Ordering::SeqCst);
        }
        round.wait();

        let busy = activity.load(Ordering::SeqCst);
        round.wait();
        if index == 0 {
            activity.store(0, Ordering::SeqCst);
        }
        round.wait();

        if busy == 0 {
            break;
        }
    }
    let converged_at = Instant::now();
    debug_assert_eq!(n_threads, peers.len() + 1);

    ThreadOutcome {
        write_latencies,
        sync_latencies,
        write_times,
        first_sight,
        last_write_at,
        converged_at,
        fingerprint: fingerprint(replica.store()),
        entries_known: replica.store().known_ids().count(),
    }
}

/// Run one CRDT trial: `total_ops` inserts spread evenly over `n_threads`.
pub fn run_trial(n_threads: usize, total_ops: usize, sync_every: usize) -> CrdtTrial {
    let ops_per_thread = total_ops / n_threads;
    let mut senders: Vec<Sender<MemoryStore>> = Vec::with_capacity(n_threads);
    let mut receivers: Vec<Option<Receiver<MemoryStore>>> = Vec::with_capacity(n_threads);
    for _ in 0..n_threads {
        let (tx, rx) = channel();
        senders.push(tx);
        receivers.push(Some(rx));
    }

    let start = Arc::new(Barrier::new(n_threads + 1));
    let round = Arc::new(Barrier::new(n_threads));
    let activity = Arc::new(AtomicUsize::new(0));

    let outcomes = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..n_threads)
            .map(|i| {
                let peers: Vec<Sender<MemoryStore>> = senders
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != i)
                    .map(|(_, tx)| tx.clone())
                    .collect();
                let inbox = receivers[i].take().expect("each receiver taken once");
                let contents = workload::contents(i, ops_per_thread);
                let (start, round, activity) = (
                    Arc::clone(&start),
                    Arc::clone(&round),
                    Arc::clone(&activity),
                );
                scope.spawn(move || {
                    writer_thread(
                        i,
                        n_threads,
                        ops_per_thread,
                        sync_every,
                        contents,
                        peers,
                        inbox,
                        start,
                        round,
                        activity,
                    )
                })
            })
            .collect();

        // Senders held by this thread would keep channels alive; the
        // writers own all the clones they need.
        drop(senders);

        start.wait();
        let t0 = Instant::now();
        let outcomes: Vec<ThreadOutcome> = handles
            .into_iter()
            .map(|h| h.join().expect("writer thread panicked"))
            .collect();
        let wall = t0.elapsed();
        (outcomes, wall)
    });
    let (outcomes, _) = outcomes;

    // Throughput covers the write phase only (last write minus start of
    // writing); convergence is reported separately so neither figure
    // silently absorbs the other.
    let write_start = outcomes
        .iter()
        .flat_map(|o| o.write_times.first().map(|(_, t)| *t))
        .min()
        .expect("at least one write");
    let last_write_at = outcomes
        .iter()
        .map(|o| o.last_write_at)
        .max()
        .expect("non-empty");
    let write_wall = last_write_at - write_start;
    let ops_done = ops_per_thread * n_threads;

    let mut write_latencies: Vec<u64> = outcomes
        .iter()
        .flat_map(|o| o.write_latencies.iter().copied())
        .collect();
    let mut sync_latencies: Vec<u64> = outcomes
        .iter()
        .flat_map(|o| o.sync_latencies.iter().copied())
        .collect();

    // Staleness: for every entry, the gap between its author writing it
    // and each other replica first seeing it.
    let write_times: HashMap<EntryId, Instant> = outcomes
        .iter()
        .flat_map(|o| o.write_times.iter().copied())
        .collect();
    let mut staleness: Vec<u64> = outcomes
        .iter()
        .flat_map(|o| o.first_sight.iter())
        .filter_map(|(id, seen)| {
            let written = write_times.get(id)?;
            Some(seen.saturating_duration_since(*written).as_nanos() as u64)
        })
        .collect();

    let converged_at = outcomes
        .iter()
        .map(|o| o.converged_at)
        .max()
        .expect("non-empty");
    let first = outcomes[0].fingerprint;
    let converged = outcomes.iter().all(|o| o.fingerprint == first)
        && outcomes.iter().all(|o| o.entries_known == ops_done);

    CrdtTrial {
        throughput_ops_per_sec: ops_done as f64 / write_wall.as_secs_f64(),
        write_latency: LatencyStats::from_samples(&mut write_latencies).expect("writes recorded"),
        sync_latency: LatencyStats::from_samples(&mut sync_latencies),
        convergence_ms: (converged_at - last_write_at).as_secs_f64() * 1000.0,
        staleness: LatencyStats::from_samples(&mut staleness),
        converged,
        entries_per_replica: outcomes[0].entries_known,
    }
}

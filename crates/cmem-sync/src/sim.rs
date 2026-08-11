use std::cell::Cell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::rc::Rc;

use cmem_clock::ReplicaId;
use cmem_crdt::{Confidence, EntryId, MemoryStore, Merge};
use cmem_replica::Replica;
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};

use crate::metrics::{SummaryStats, summarize};

/// Virtual time starts at a realistic epoch so negative clock skew can be
/// applied without underflow and timestamps look like real epoch-millis.
const VIRTUAL_EPOCH_MS: u64 = 1_700_000_000_000;

/// How replicas exchange state.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SyncMode {
    /// Naive baseline: every gossip round ships the sender's entire state.
    /// No acks needed — any full state is self-sufficient.
    FullState,
    /// Delta protocol: each round ships only the fragments the peer hasn't
    /// acknowledged. Per-peer cursors advance on acks; delta history is
    /// bounded, and a peer that falls behind the retained history receives
    /// a full-state catch-up instead. Loss is handled by resending the
    /// unacked range (merges are idempotent, so overlap is harmless).
    Delta,
}

/// Simulation parameters. Everything that affects behavior is here, and the
/// same config + seed + workload replays identically.
#[derive(Clone, Debug)]
pub struct SimConfig {
    pub n_replicas: usize,
    /// How often each replica initiates a gossip round.
    pub gossip_interval_ms: u64,
    /// Distinct random peers contacted per round.
    pub fanout: usize,
    /// Uniform one-way message latency, inclusive range.
    pub latency_ms: (u64, u64),
    /// Probability a message (data or ack) is silently dropped. Must be
    /// < 1.0 — loss delays convergence but can never corrupt state.
    pub loss_probability: f64,
    /// Each replica's physical clock is offset by a fixed amount drawn
    /// uniformly from ±this. Convergence must be unaffected; this exists so
    /// tests and demos exercise the HLC skew story.
    pub max_clock_skew_ms: u64,
    pub sync_mode: SyncMode,
    /// Max delta intervals retained per replica (Delta mode). Peers whose
    /// ack cursor falls behind the retained history get a full-state
    /// catch-up.
    pub delta_history_cap: usize,
    pub seed: u64,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            n_replicas: 4,
            gossip_interval_ms: 50,
            fanout: 1,
            latency_ms: (5, 30),
            loss_probability: 0.0,
            max_clock_skew_ms: 0,
            sync_mode: SyncMode::Delta,
            delta_history_cap: 64,
            seed: 0,
        }
    }
}

/// Replicas in the simulation read virtual time through a shared cell.
pub type SimReplica = Replica<Box<dyn FnMut() -> u64>>;

enum Payload {
    /// The sender's whole state. `up_to_seq` is the sender's last flushed
    /// delta interval at send time (acked in Delta mode; 0 in FullState
    /// mode, where no cursors exist).
    FullState { state: MemoryStore, up_to_seq: u64 },
    /// The join of the sender's delta intervals `(receiver's ack, last_seq]`.
    Delta {
        fragment: MemoryStore,
        last_seq: u64,
    },
    /// Receiver -> sender: "I have merged everything of yours through seq".
    Ack { seq: u64 },
}

enum SimEvent {
    /// A replica initiates a gossip round (and reschedules itself).
    GossipTick { from: usize },
    Deliver {
        from: usize,
        to: usize,
        payload: Payload,
    },
}

/// Heap entry ordered by (time, seq). `seq` makes the order total and FIFO
/// among same-time events, so the whole simulation is deterministic.
struct Scheduled {
    at: u64,
    seq: u64,
    event: SimEvent,
}

impl PartialEq for Scheduled {
    fn eq(&self, other: &Self) -> bool {
        (self.at, self.seq) == (other.at, other.seq)
    }
}
impl Eq for Scheduled {}
impl PartialOrd for Scheduled {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Scheduled {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (self.at, self.seq).cmp(&(other.at, other.seq))
    }
}

/// Per-replica outgoing-delta bookkeeping (Delta mode).
///
/// Correctness of the cursor scheme: a message always covers the contiguous
/// range `(receiver's acked seq at send time, last_seq]`, and the receiver
/// acks `last_seq` only for a message it actually merged — so by induction a
/// peer that acked `k` has merged every interval `1..=k`, and resending from
/// the cursor can never skip anything. Ack loss just means a redundant
/// resend, which idempotent merges absorb.
struct NodeSyncState {
    next_seq: u64,
    history: VecDeque<(u64, MemoryStore)>,
    /// Highest seq each peer has acknowledged.
    acked: Vec<u64>,
}

/// Staleness bookkeeping for one tracked write.
struct PendingWrite {
    id: EntryId,
    written_at: u64,
    seen: Vec<bool>,
    remaining: usize,
}

/// Deterministic discrete-event gossip simulation over N replicas.
///
/// Drive it with [`GossipSim::write`] (tracked for staleness) and
/// [`GossipSim::run_until`] / [`GossipSim::run_until_converged`].
///
/// "Converged" means all replica states compare equal. That condition is
/// *stable* in the absence of new writes: any still-in-flight message
/// carries information the converged state already contains, and merging it
/// is a no-op (idempotence + monotonicity).
pub struct GossipSim {
    config: SimConfig,
    now: Rc<Cell<u64>>,
    replicas: Vec<SimReplica>,
    nodes: Vec<NodeSyncState>,
    queue: BinaryHeap<Reverse<Scheduled>>,
    rng: SmallRng,
    seq: u64,
    pending: Vec<PendingWrite>,
    staleness: Vec<u64>,
    delivered: u64,
    dropped: u64,
    units_sent: u64,
    full_states_sent: u64,
    deltas_sent: u64,
    acks_sent: u64,
}

impl GossipSim {
    pub fn new(config: SimConfig) -> Self {
        assert!(config.n_replicas >= 1, "need at least one replica");
        assert!(config.fanout >= 1, "fanout must be at least 1");
        assert!(config.gossip_interval_ms >= 1, "interval must be positive");
        assert!(
            config.delta_history_cap >= 1,
            "history cap must be positive"
        );
        assert!(
            config.latency_ms.0 <= config.latency_ms.1,
            "latency range inverted"
        );
        assert!(
            (0.0..1.0).contains(&config.loss_probability),
            "loss probability must be in [0, 1)"
        );

        let now = Rc::new(Cell::new(0u64));
        let mut rng = SmallRng::seed_from_u64(config.seed);

        let replicas = (0..config.n_replicas)
            .map(|i| {
                let skew: i64 = if config.max_clock_skew_ms == 0 {
                    0
                } else {
                    let max = config.max_clock_skew_ms as i64;
                    rng.random_range(-max..=max)
                };
                let now_ref = Rc::clone(&now);
                let source: Box<dyn FnMut() -> u64> = Box::new(move || {
                    (VIRTUAL_EPOCH_MS + now_ref.get()).saturating_add_signed(skew)
                });
                Replica::with_clock_source(ReplicaId(i as u64 + 1), source)
            })
            .collect();

        let nodes = (0..config.n_replicas)
            .map(|_| NodeSyncState {
                next_seq: 1,
                history: VecDeque::new(),
                acked: vec![0; config.n_replicas],
            })
            .collect();

        let mut sim = Self {
            config,
            now,
            replicas,
            nodes,
            queue: BinaryHeap::new(),
            rng,
            seq: 0,
            pending: Vec::new(),
            staleness: Vec::new(),
            delivered: 0,
            dropped: 0,
            units_sent: 0,
            full_states_sent: 0,
            deltas_sent: 0,
            acks_sent: 0,
        };
        // Stagger initial ticks across one interval so replicas don't
        // gossip in lockstep.
        for i in 0..sim.config.n_replicas {
            let offset = sim.rng.random_range(0..sim.config.gossip_interval_ms);
            sim.schedule(offset, SimEvent::GossipTick { from: i });
        }
        sim
    }

    // --- driving the simulation ------------------------------------------

    /// Issue a tracked write at the current virtual time. Staleness (time
    /// until each other replica can see it) is recorded automatically.
    pub fn write(
        &mut self,
        replica: usize,
        content: impl Into<String>,
        confidence: Confidence,
    ) -> EntryId {
        let id = self.replicas[replica].insert(content, confidence);
        let mut seen = vec![false; self.config.n_replicas];
        seen[replica] = true;
        self.pending.push(PendingWrite {
            id,
            written_at: self.now.get(),
            seen,
            remaining: self.config.n_replicas - 1,
        });
        id
    }

    /// Mutable access to a replica for untracked operations (supersede,
    /// conflict flags, removes). These affect state and therefore
    /// convergence, but are not staleness-tracked.
    pub fn replica_mut(&mut self, replica: usize) -> &mut SimReplica {
        &mut self.replicas[replica]
    }

    pub fn replica(&self, replica: usize) -> &SimReplica {
        &self.replicas[replica]
    }

    /// Process all events up to and including virtual time `t_ms`, then
    /// advance the clock to `t_ms`.
    pub fn run_until(&mut self, t_ms: u64) {
        while let Some(Reverse(next)) = self.queue.peek() {
            if next.at > t_ms {
                break;
            }
            self.step_one();
        }
        if self.now.get() < t_ms {
            self.now.set(t_ms);
        }
    }

    /// Run until all replicas' states compare equal, or until events would
    /// pass `deadline_ms`. Returns the virtual time of convergence.
    pub fn run_until_converged(&mut self, deadline_ms: u64) -> Option<u64> {
        if self.converged() {
            return Some(self.now.get());
        }
        while let Some(Reverse(next)) = self.queue.peek() {
            if next.at > deadline_ms {
                break;
            }
            let was_delivery = self.step_one();
            if was_delivery && self.converged() {
                return Some(self.now.get());
            }
        }
        None
    }

    /// Process a single event. Returns true if it was a state-changing
    /// delivery (full state or delta; acks don't change stores).
    fn step_one(&mut self) -> bool {
        let Reverse(sched) = self
            .queue
            .pop()
            .expect("queue never empties: gossip ticks are perpetual");
        debug_assert!(sched.at >= self.now.get(), "event scheduled in the past");
        self.now.set(sched.at);
        match sched.event {
            SimEvent::GossipTick { from } => {
                self.gossip_round(from);
                self.schedule(
                    self.config.gossip_interval_ms,
                    SimEvent::GossipTick { from },
                );
                false
            }
            SimEvent::Deliver { from, to, payload } => match payload {
                Payload::FullState { state, up_to_seq } => {
                    self.replicas[to].apply_remote(&state);
                    self.delivered += 1;
                    self.note_visibility(to);
                    if self.config.sync_mode == SyncMode::Delta {
                        self.send(to, from, Payload::Ack { seq: up_to_seq });
                    }
                    true
                }
                Payload::Delta { fragment, last_seq } => {
                    self.replicas[to].apply_remote_delta(&fragment);
                    self.delivered += 1;
                    self.note_visibility(to);
                    self.send(to, from, Payload::Ack { seq: last_seq });
                    true
                }
                Payload::Ack { seq } => {
                    let node = &mut self.nodes[to];
                    node.acked[from] = node.acked[from].max(seq);
                    // Drop history intervals every peer has confirmed.
                    let min_acked = node
                        .acked
                        .iter()
                        .enumerate()
                        .filter(|(peer, _)| *peer != to)
                        .map(|(_, s)| *s)
                        .min()
                        .unwrap_or(0);
                    while node.history.front().is_some_and(|(s, _)| *s <= min_acked) {
                        node.history.pop_front();
                    }
                    false
                }
            },
        }
    }

    /// One gossip round for `from`: flush its pending delta into history,
    /// then send each chosen peer what that peer is missing.
    fn gossip_round(&mut self, from: usize) {
        let peers = self.pick_peers(from);

        if self.config.sync_mode == SyncMode::FullState {
            let state = self.replicas[from].snapshot();
            for peer in peers {
                self.send(
                    from,
                    peer,
                    Payload::FullState {
                        state: state.clone(),
                        up_to_seq: 0,
                    },
                );
            }
            return;
        }

        // Delta mode: stage whatever changed since the last round.
        if let Some(fragment) = self.replicas[from].take_pending_delta() {
            let node = &mut self.nodes[from];
            let seq = node.next_seq;
            node.next_seq += 1;
            node.history.push_back((seq, fragment));
            while node.history.len() > self.config.delta_history_cap {
                node.history.pop_front();
            }
        }

        let last_seq = self.nodes[from].next_seq - 1;
        let mut outgoing: Vec<(usize, Payload)> = Vec::new();
        for peer in peers {
            let acked = self.nodes[from].acked[peer];
            if acked >= last_seq {
                continue; // peer is up to date; nothing to send
            }
            let oldest_retained = self.nodes[from].history.front().map(|(s, _)| *s);
            let payload = match oldest_retained {
                // The peer's next needed interval is still retained: ship
                // the join of everything past its cursor.
                Some(oldest) if acked + 1 >= oldest => {
                    let mut fragment = MemoryStore::new();
                    for (seq, f) in &self.nodes[from].history {
                        if *seq > acked {
                            fragment.merge(f);
                        }
                    }
                    Payload::Delta { fragment, last_seq }
                }
                // History no longer reaches back to the peer's cursor
                // (capped): full-state catch-up.
                _ => Payload::FullState {
                    state: self.replicas[from].snapshot(),
                    up_to_seq: last_seq,
                },
            };
            outgoing.push((peer, payload));
        }
        for (peer, payload) in outgoing {
            self.send(from, peer, payload);
        }
    }

    /// Account for a message, then either drop it (loss) or schedule its
    /// delivery after a random latency.
    fn send(&mut self, from: usize, to: usize, payload: Payload) {
        match &payload {
            Payload::FullState { state, .. } => {
                self.units_sent += state.item_count() as u64;
                self.full_states_sent += 1;
            }
            Payload::Delta { fragment, .. } => {
                self.units_sent += fragment.item_count() as u64;
                self.deltas_sent += 1;
            }
            Payload::Ack { .. } => {
                self.acks_sent += 1;
            }
        }
        if self.rng.random_bool(self.config.loss_probability) {
            self.dropped += 1;
            return;
        }
        let latency = self
            .rng
            .random_range(self.config.latency_ms.0..=self.config.latency_ms.1);
        self.schedule(latency, SimEvent::Deliver { from, to, payload });
    }

    fn schedule(&mut self, delay_ms: u64, event: SimEvent) {
        self.seq += 1;
        self.queue.push(Reverse(Scheduled {
            at: self.now.get() + delay_ms,
            seq: self.seq,
            event,
        }));
    }

    /// `fanout` distinct random peers (excluding self), via a partial
    /// Fisher-Yates shuffle.
    fn pick_peers(&mut self, from: usize) -> Vec<usize> {
        let mut peers: Vec<usize> = (0..self.config.n_replicas).filter(|&p| p != from).collect();
        let k = self.config.fanout.min(peers.len());
        for i in 0..k {
            let j = self.rng.random_range(i..peers.len());
            peers.swap(i, j);
        }
        peers.truncate(k);
        peers
    }

    fn note_visibility(&mut self, to: usize) {
        let now = self.now.get();
        let store = self.replicas[to].store();
        for write in &mut self.pending {
            if !write.seen[to] && store.knows(&write.id) {
                write.seen[to] = true;
                write.remaining -= 1;
                self.staleness.push(now - write.written_at);
            }
        }
        self.pending.retain(|w| w.remaining > 0);
    }

    // --- observation ------------------------------------------------------

    pub fn now_ms(&self) -> u64 {
        self.now.get()
    }

    pub fn converged(&self) -> bool {
        self.replicas
            .windows(2)
            .all(|pair| pair[0].store() == pair[1].store())
    }

    /// Raw staleness samples: virtual ms from each tracked write to its
    /// first visibility at each other replica.
    pub fn staleness_samples(&self) -> &[u64] {
        &self.staleness
    }

    pub fn staleness_summary(&self) -> Option<SummaryStats> {
        summarize(&self.staleness)
    }

    pub fn messages_delivered(&self) -> u64 {
        self.delivered
    }

    pub fn messages_dropped(&self) -> u64 {
        self.dropped
    }

    /// Total state records shipped (see `MemoryStore::item_count`) — the
    /// bandwidth proxy for comparing sync modes. Acks are counted as
    /// messages, not units.
    pub fn units_sent(&self) -> u64 {
        self.units_sent
    }

    pub fn full_states_sent(&self) -> u64 {
        self.full_states_sent
    }

    pub fn deltas_sent(&self) -> u64 {
        self.deltas_sent
    }

    pub fn acks_sent(&self) -> u64 {
        self.acks_sent
    }
}

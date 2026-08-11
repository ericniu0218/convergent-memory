//! Convergence tests for the gossip simulation: the CRDT guarantees from
//! `cmem-crdt` must survive an actual (simulated) network — partial
//! delivery, loss, duplication via resends, and clock skew — in BOTH sync
//! modes (naive full-state push and the delta protocol with acks and
//! catch-up fallback).

use cmem_crdt::{Confidence, Status};
use cmem_sync::{GossipSim, SimConfig, SyncMode};
use proptest::prelude::*;

struct ScenarioResult {
    converged_at: Option<u64>,
    staleness: Vec<u64>,
    delivered: u64,
    units_sent: u64,
    live_contents: Vec<String>,
}

/// A deterministic mixed workload (writes + supersede + conflict flag +
/// remove) under loss and heavy skew.
fn run_scenario(seed: u64, sync_mode: SyncMode) -> ScenarioResult {
    let config = SimConfig {
        n_replicas: 5,
        gossip_interval_ms: 50,
        fanout: 2,
        latency_ms: (10, 100),
        loss_probability: 0.3,
        max_clock_skew_ms: 500_000,
        sync_mode,
        seed,
        ..SimConfig::default()
    };
    let mut sim = GossipSim::new(config);

    let mut ids = Vec::new();
    for i in 0..20u64 {
        sim.run_until(i * 40);
        let id = sim.write(
            (i % 5) as usize,
            format!("observation {i}"),
            Confidence::new(0.9),
        );
        ids.push(id);
    }
    // Converge before the mixed ops so the op set is identical in every
    // sync mode (a knows() precondition mid-propagation would depend on
    // mode-specific gossip progress).
    sim.run_until_converged(sim.now_ms() + 120_000)
        .expect("initial convergence");
    sim.replica_mut(1)
        .supersede(&ids[0], "observation 0, revised", Confidence::new(0.95))
        .expect("known after convergence");
    assert!(sim.replica_mut(2).flag_conflict(&ids[1], &ids[2]));
    sim.replica_mut(3).remove(&ids.last().copied().unwrap());

    let converged_at = sim.run_until_converged(sim.now_ms() + 120_000);
    let mut staleness = sim.staleness_samples().to_vec();
    staleness.sort_unstable();
    let mut live_contents: Vec<String> = sim
        .replica(0)
        .store()
        .active_views()
        .map(|v| v.content.to_string())
        .collect();
    live_contents.sort();
    ScenarioResult {
        converged_at,
        staleness,
        delivered: sim.messages_delivered(),
        units_sent: sim.units_sent(),
        live_contents,
    }
}

#[test]
fn same_seed_replays_identically_in_both_modes() {
    for mode in [SyncMode::FullState, SyncMode::Delta] {
        let a = run_scenario(42, mode);
        let b = run_scenario(42, mode);
        assert!(a.converged_at.is_some(), "{mode:?} did not converge");
        assert_eq!(a.converged_at, b.converged_at, "{mode:?}");
        assert_eq!(a.staleness, b.staleness, "{mode:?}");
        assert_eq!(a.delivered, b.delivered, "{mode:?}");
        assert_eq!(a.units_sent, b.units_sent, "{mode:?}");
    }
}

#[test]
fn converges_under_loss_skew_and_mixed_ops_in_both_modes() {
    for mode in [SyncMode::FullState, SyncMode::Delta] {
        let result = run_scenario(7, mode);
        assert!(
            result.converged_at.is_some(),
            "{mode:?} did not converge within deadline"
        );
        // Every tracked write became visible at all 4 other replicas.
        assert_eq!(result.staleness.len(), 20 * 4, "{mode:?}");
    }
}

/// The protocols must agree on outcome: identical live content after
/// convergence. (Full states are not compared bit-for-bit across modes —
/// message timing feeds the HLC, so embedded timestamps legitimately
/// differ.)
#[test]
fn sync_modes_agree_on_converged_content() {
    let full = run_scenario(11, SyncMode::FullState);
    let delta = run_scenario(11, SyncMode::Delta);
    assert!(full.converged_at.is_some() && delta.converged_at.is_some());
    assert_eq!(full.live_contents, delta.live_contents);
    // 20 writes, minus one superseded and one removed, plus one revision.
    assert_eq!(full.live_contents.len(), 19);
}

/// The point of the delta protocol: once a store is established, an
/// incremental write costs a few shipped records, not the whole store per
/// message. (During cold bootstrap the two modes ship comparable volume —
/// every delta range spans most of the young store — so the meaningful
/// comparison is the incremental phase. Deterministic fixture; the
/// benchmark phase quantifies this across workloads.)
#[test]
fn delta_mode_ships_far_fewer_units_incrementally() {
    let incremental_units = |mode: SyncMode| -> u64 {
        let config = SimConfig {
            n_replicas: 5,
            fanout: 2,
            latency_ms: (10, 100),
            loss_probability: 0.3,
            max_clock_skew_ms: 500_000,
            sync_mode: mode,
            seed: 42,
            ..SimConfig::default()
        };
        let mut sim = GossipSim::new(config);
        for i in 0..20u64 {
            sim.run_until(i * 40);
            sim.write(
                (i % 5) as usize,
                format!("observation {i}"),
                Confidence::new(0.9),
            );
        }
        sim.run_until_converged(sim.now_ms() + 120_000).unwrap();
        // Store convergence precedes cursor convergence: let in-flight
        // acks/resends settle (see `delta_mode_goes_quiet_after_convergence`)
        // so bootstrap traffic doesn't pollute the incremental measurement.
        sim.run_until(sim.now_ms() + 10_000);

        // Established store; now measure the cost of a handful of new writes.
        let baseline = sim.units_sent();
        for i in 0..5u64 {
            sim.run_until(sim.now_ms() + 40);
            sim.write(
                (i % 5) as usize,
                format!("late note {i}"),
                Confidence::new(0.9),
            );
        }
        sim.run_until_converged(sim.now_ms() + 120_000).unwrap();
        sim.units_sent() - baseline
    };

    let full = incremental_units(SyncMode::FullState);
    let delta = incremental_units(SyncMode::Delta);
    assert!(
        delta * 2 < full,
        "expected delta incremental traffic ({delta}) to be well under half of full-state ({full})"
    );
}

/// After convergence the delta protocol goes quiet: nothing pending, all
/// cursors caught up, so gossip rounds send no data. This is the direct
/// regression test for the "echo storm" bug: re-staging *ineffective*
/// (no-op) received fragments would keep minting fresh unacked intervals
/// and the same data would circulate forever.
#[test]
fn delta_mode_goes_quiet_after_convergence() {
    let config = SimConfig {
        n_replicas: 5,
        fanout: 2,
        loss_probability: 0.2,
        seed: 5,
        ..SimConfig::default()
    };
    let mut sim = GossipSim::new(config);
    for i in 0..15u64 {
        sim.run_until(i * 30);
        sim.write((i % 5) as usize, format!("note {i}"), Confidence::new(0.9));
    }
    sim.run_until_converged(sim.now_ms() + 60_000).unwrap();

    // Allow in-flight acks/resends to settle, then require silence.
    sim.run_until(sim.now_ms() + 5_000);
    let settled = sim.units_sent();
    sim.run_until(sim.now_ms() + 10_000);
    assert_eq!(
        sim.units_sent(),
        settled,
        "delta traffic must stop once replicas have converged and acked"
    );
}

#[test]
fn superseded_status_agrees_everywhere_after_convergence() {
    let config = SimConfig {
        n_replicas: 3,
        max_clock_skew_ms: 800_000,
        seed: 3,
        ..SimConfig::default()
    };
    let mut sim = GossipSim::new(config);
    let old = sim.write(0, "deploy target is us-east-1", Confidence::new(0.9));
    sim.run_until_converged(60_000).unwrap();

    // A different, heavily skew-offset replica supersedes it.
    let new = sim
        .replica_mut(2)
        .supersede(&old, "deploy target is us-west-2", Confidence::new(0.9))
        .unwrap();
    sim.run_until_converged(sim.now_ms() + 60_000).unwrap();

    for i in 0..3 {
        let store = sim.replica(i).store();
        assert_eq!(store.view(&old).unwrap().status, Status::Superseded);
        let active: Vec<_> = store.active_views().map(|v| v.id).collect();
        assert_eq!(active, vec![new], "replica {i} disagrees on active set");
    }
}

/// A tiny history cap forces the full-state catch-up path constantly; the
/// protocol must still converge.
#[test]
fn delta_mode_converges_with_degenerate_history_cap() {
    let config = SimConfig {
        n_replicas: 4,
        loss_probability: 0.3,
        delta_history_cap: 1,
        seed: 9,
        ..SimConfig::default()
    };
    let mut sim = GossipSim::new(config);
    for i in 0..15u64 {
        sim.run_until(i * 30);
        sim.write((i % 4) as usize, format!("note {i}"), Confidence::new(0.8));
    }
    assert!(sim.run_until_converged(sim.now_ms() + 120_000).is_some());
    assert!(
        sim.full_states_sent() > 0,
        "cap of 1 should have forced catch-ups"
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    /// Random configs (both sync modes, up to 50% message loss, ±1000 s
    /// clock skew) with random write workloads: the cluster always
    /// converges, every write becomes visible everywhere, and no staleness
    /// sample can be smaller than the minimum one-way latency.
    #[test]
    fn random_workloads_converge(
        n in 2usize..=5,
        seed in any::<u64>(),
        loss in 0.0f64..0.5,
        lat_min in 1u64..30,
        lat_spread in 0u64..70,
        skew in prop_oneof![Just(0u64), 1u64..1_000_000],
        interval in 20u64..100,
        fanout in 1usize..=2,
        sync_mode in prop_oneof![Just(SyncMode::FullState), Just(SyncMode::Delta)],
        history_cap in prop_oneof![Just(1usize), Just(4), Just(64)],
        writes in proptest::collection::vec((0u64..400, any::<u8>(), any::<u8>()), 1..25),
    ) {
        let config = SimConfig {
            n_replicas: n,
            gossip_interval_ms: interval,
            fanout,
            latency_ms: (lat_min, lat_min + lat_spread),
            loss_probability: loss,
            max_clock_skew_ms: skew,
            sync_mode,
            delta_history_cap: history_cap,
            seed,
        };
        let mut sim = GossipSim::new(config);

        let mut t = 0u64;
        for (delay, replica, content) in &writes {
            t += delay;
            sim.run_until(t);
            sim.write(*replica as usize % n, format!("note-{content}"), Confidence::new(0.8));
        }

        let converged_at = sim.run_until_converged(t + 300_000);
        prop_assert!(converged_at.is_some(), "no convergence within virtual deadline");
        prop_assert!(sim.converged());

        // Completeness: every write reached every other replica.
        prop_assert_eq!(sim.staleness_samples().len(), writes.len() * (n - 1));
        // Physical lower bound: visibility requires at least one delivery,
        // and the message carrying the write was sent after the write.
        prop_assert!(sim.staleness_samples().iter().all(|&s| s >= lat_min));
    }
}

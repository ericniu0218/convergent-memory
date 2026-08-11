use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// Stable identifier for a replica, assigned once at replica creation.
///
/// Ids must be unique across the deployment: dot uniqueness and HLC
/// tie-breaking both depend on it. Assignment is the caller's problem
/// (the sync layer hands them out in simulation).
#[derive(
    Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize, Default,
)]
pub struct ReplicaId(pub u64);

/// A hybrid logical clock timestamp (Kulkarni et al., 2014).
///
/// The derived `Ord` is the significant part: `(physical, logical, replica)`
/// lexicographically. Including the replica id makes the order *total* —
/// two timestamps from different replicas never compare equal, so
/// last-write-wins resolution is deterministic and merge-order-independent.
#[derive(
    Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Serialize, Deserialize, Default,
)]
pub struct Hlc {
    /// Wall-clock component, milliseconds since the Unix epoch. Tracks the
    /// *largest* physical time this replica has locally read or remotely
    /// observed, so it can run ahead of the local wall clock.
    pub physical: u64,
    /// Logical component: disambiguates events that share a physical
    /// millisecond, and keeps the clock advancing when the wall clock
    /// stalls or jumps backwards.
    pub logical: u32,
    /// Total-order tiebreaker.
    pub replica: ReplicaId,
}

/// Per-replica HLC state.
///
/// `tick` timestamps a local event; `observe` folds in a timestamp received
/// from another replica. Both guarantee the returned timestamp is strictly
/// greater than every timestamp previously returned or observed by this
/// clock, even if the underlying physical clock is frozen or steps backwards.
///
/// The physical time source is pluggable (`with_source`) so tests can drive
/// deterministic skewed/frozen clocks; production code uses [`HlcClock::system`].
#[derive(Debug, Clone)]
pub struct HlcClock<F = fn() -> u64> {
    replica: ReplicaId,
    last: Hlc,
    now_ms: F,
}

fn system_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock before Unix epoch")
        .as_millis() as u64
}

impl HlcClock {
    /// A clock backed by the system wall clock.
    pub fn system(replica: ReplicaId) -> Self {
        HlcClock::with_source(replica, system_now_ms as fn() -> u64)
    }
}

impl<F: FnMut() -> u64> HlcClock<F> {
    /// A clock backed by an arbitrary millisecond source. The source does not
    /// need to be monotonic — the HLC algorithm compensates.
    pub fn with_source(replica: ReplicaId, now_ms: F) -> Self {
        Self {
            replica,
            last: Hlc {
                physical: 0,
                logical: 0,
                replica,
            },
            now_ms,
        }
    }

    pub fn replica(&self) -> ReplicaId {
        self.replica
    }

    /// The most recent timestamp issued or observed. Not a new timestamp.
    pub fn last(&self) -> Hlc {
        self.last
    }

    /// Timestamp a local event.
    pub fn tick(&mut self) -> Hlc {
        let pt = (self.now_ms)();
        self.last = if pt > self.last.physical {
            Hlc {
                physical: pt,
                logical: 0,
                replica: self.replica,
            }
        } else {
            Self::bump(self.last, self.replica)
        };
        self.last
    }

    /// Fold in a timestamp received from another replica, returning a fresh
    /// timestamp strictly greater than both `remote` and everything this
    /// clock issued before. This is what makes "A was delivered before B was
    /// written" imply `ts(A) < ts(B)` across replicas.
    pub fn observe(&mut self, remote: Hlc) -> Hlc {
        let pt = (self.now_ms)();
        let old = self.last;
        let physical = pt.max(old.physical).max(remote.physical);
        self.last = if physical == old.physical && physical == remote.physical {
            let base = if old.logical >= remote.logical {
                old
            } else {
                remote
            };
            Self::bump(
                Hlc {
                    physical,
                    logical: base.logical,
                    replica: self.replica,
                },
                self.replica,
            )
        } else if physical == old.physical {
            Self::bump(old, self.replica)
        } else if physical == remote.physical {
            Self::bump(
                Hlc {
                    physical,
                    logical: remote.logical,
                    replica: self.replica,
                },
                self.replica,
            )
        } else {
            // Fresh physical time strictly ahead of both.
            Hlc {
                physical,
                logical: 0,
                replica: self.replica,
            }
        };
        self.last
    }

    /// Increment the logical component, carrying into `physical` on overflow
    /// so the result is always strictly greater than the input.
    fn bump(ts: Hlc, replica: ReplicaId) -> Hlc {
        match ts.logical.checked_add(1) {
            Some(logical) => Hlc {
                physical: ts.physical,
                logical,
                replica,
            },
            None => Hlc {
                physical: ts.physical + 1,
                logical: 0,
                replica,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn stepped(replica: u64, base: u64, step: u64) -> HlcClock<impl FnMut() -> u64> {
        let mut t = base;
        HlcClock::with_source(ReplicaId(replica), move || {
            t = t.wrapping_add(step);
            t
        })
    }

    #[test]
    fn tick_is_monotonic_with_frozen_clock() {
        let mut clock = stepped(1, 1000, 0);
        let mut prev = clock.tick();
        for _ in 0..100 {
            let next = clock.tick();
            assert!(next > prev);
            prev = next;
        }
    }

    #[test]
    fn tick_is_monotonic_when_wall_clock_steps_backwards() {
        let mut t = 5000u64;
        let mut clock = HlcClock::with_source(ReplicaId(1), move || {
            t = t.saturating_sub(100); // wall clock running backwards
            t
        });
        let mut prev = clock.tick();
        for _ in 0..100 {
            let next = clock.tick();
            assert!(next > prev);
            prev = next;
        }
    }

    #[test]
    fn observe_result_exceeds_remote_and_local_history() {
        // Local clock far behind the remote's.
        let mut behind = stepped(1, 10, 1);
        let local = behind.tick();
        let remote = Hlc {
            physical: 1_000_000,
            logical: 7,
            replica: ReplicaId(2),
        };
        let merged = behind.observe(remote);
        assert!(merged > remote);
        assert!(merged > local);
        // And subsequent local ticks stay ahead of the observed remote time.
        assert!(behind.tick() > merged);
    }

    #[test]
    fn logical_overflow_carries_into_physical() {
        let mut clock = stepped(1, 100, 0);
        clock.last = Hlc {
            physical: 100,
            logical: u32::MAX,
            replica: ReplicaId(1),
        };
        let next = clock.tick();
        assert_eq!(next.physical, 101);
        assert_eq!(next.logical, 0);
    }

    proptest! {
        /// Any interleaving of local ticks and observations of arbitrary
        /// remote timestamps yields a strictly increasing sequence.
        #[test]
        fn timestamps_strictly_increase(
            base in 0u64..2_000_000_000,
            step in 0u64..5,
            events in proptest::collection::vec(
                proptest::option::of((0u64..2_000_000_000, 0u32..1000, 1u64..10)),
                1..200,
            ),
        ) {
            let mut clock = stepped(0, base, step);
            let mut prev = clock.tick();
            for event in events {
                let next = match event {
                    None => clock.tick(),
                    Some((physical, logical, replica)) => clock.observe(Hlc {
                        physical,
                        logical,
                        replica: ReplicaId(replica),
                    }),
                };
                prop_assert!(next > prev, "clock went backwards: {prev:?} -> {next:?}");
                prev = next;
            }
        }

        /// Causality across replicas: if B observes a timestamp A issued,
        /// every later timestamp B issues is greater than A's — regardless
        /// of how skewed the two physical clocks are.
        #[test]
        fn observed_send_orders_before_later_events(
            base_a in 0u64..2_000_000_000,
            base_b in 0u64..2_000_000_000,
            step in 0u64..5,
        ) {
            let mut a = stepped(1, base_a, step);
            let mut b = stepped(2, base_b, step);
            let sent = a.tick();
            let received = b.observe(sent);
            prop_assert!(received > sent);
            prop_assert!(b.tick() > sent);
        }
    }
}

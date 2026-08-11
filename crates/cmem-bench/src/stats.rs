use serde::Serialize;

/// Latency summary in nanoseconds, plus the sample count it came from.
///
/// Percentiles use the nearest-rank method on sorted samples (no
/// interpolation): the p-th percentile is the smallest sample with at
/// least p% of samples at or below it. Every reported percentile is
/// therefore an actually-observed measurement, not a synthesized one.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct LatencyStats {
    pub count: usize,
    pub mean_ns: f64,
    pub min_ns: u64,
    pub p50_ns: u64,
    pub p90_ns: u64,
    pub p99_ns: u64,
    pub p999_ns: u64,
    pub max_ns: u64,
}

impl LatencyStats {
    /// Sorts `samples` in place and summarizes. Returns `None` if empty.
    pub fn from_samples(samples: &mut [u64]) -> Option<Self> {
        if samples.is_empty() {
            return None;
        }
        samples.sort_unstable();
        let nearest_rank = |p: f64| -> u64 {
            let rank = (p * samples.len() as f64).ceil() as usize;
            samples[rank.clamp(1, samples.len()) - 1]
        };
        let sum: u128 = samples.iter().map(|&s| s as u128).sum();
        Some(Self {
            count: samples.len(),
            mean_ns: sum as f64 / samples.len() as f64,
            min_ns: samples[0],
            p50_ns: nearest_rank(0.50),
            p90_ns: nearest_rank(0.90),
            p99_ns: nearest_rank(0.99),
            p999_ns: nearest_rank(0.999),
            max_ns: samples[samples.len() - 1],
        })
    }
}

/// Median of a set of per-trial values. With an even count this takes the
/// lower of the two middle values rather than averaging, so every reported
/// figure corresponds to one real trial.
pub fn median_f64(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[(sorted.len() - 1) / 2]
}

pub fn median_u64(values: &[u64]) -> u64 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    sorted[(sorted.len() - 1) / 2]
}

/// Picks the trial whose throughput is the median, so all statistics in a
/// report describe a single coherent run rather than a mix of trials.
pub fn median_trial_index(throughputs: &[f64]) -> usize {
    let median = median_f64(throughputs);
    throughputs
        .iter()
        .position(|t| *t == median)
        .expect("median is one of the samples")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_rank_percentiles() {
        let mut samples: Vec<u64> = (1..=1000).collect();
        let stats = LatencyStats::from_samples(&mut samples).unwrap();
        assert_eq!(stats.p50_ns, 500);
        assert_eq!(stats.p99_ns, 990);
        assert_eq!(stats.p999_ns, 999);
        assert_eq!(stats.max_ns, 1000);
        assert_eq!(stats.min_ns, 1);
    }

    #[test]
    fn empty_samples_yield_none() {
        assert!(LatencyStats::from_samples(&mut []).is_none());
    }

    #[test]
    fn medians_pick_real_samples() {
        assert_eq!(median_f64(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median_f64(&[4.0, 1.0, 3.0, 2.0]), 2.0);
        assert_eq!(median_u64(&[30, 10, 20]), 20);
        assert_eq!(median_trial_index(&[3.0, 1.0, 2.0]), 2);
    }
}

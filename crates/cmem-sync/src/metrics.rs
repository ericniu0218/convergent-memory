/// Summary statistics over a set of duration samples (virtual milliseconds).
///
/// Percentiles use the nearest-rank method on the sorted samples: the p-th
/// percentile is the smallest sample such that at least p% of samples are
/// ≤ it. Exact, no interpolation — appropriate for the small-to-moderate
/// sample counts the simulation produces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SummaryStats {
    pub count: usize,
    pub mean: f64,
    pub p50: u64,
    pub p95: u64,
    pub p99: u64,
    pub max: u64,
}

pub fn summarize(samples: &[u64]) -> Option<SummaryStats> {
    if samples.is_empty() {
        return None;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_unstable();
    let nearest_rank = |p: f64| -> u64 {
        let rank = (p * sorted.len() as f64).ceil() as usize;
        sorted[rank.clamp(1, sorted.len()) - 1]
    };
    Some(SummaryStats {
        count: sorted.len(),
        mean: sorted.iter().sum::<u64>() as f64 / sorted.len() as f64,
        p50: nearest_rank(0.50),
        p95: nearest_rank(0.95),
        p99: nearest_rank(0.99),
        max: *sorted.last().expect("non-empty"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_rank_percentiles() {
        let samples: Vec<u64> = (1..=100).collect();
        let stats = summarize(&samples).unwrap();
        assert_eq!(stats.p50, 50);
        assert_eq!(stats.p95, 95);
        assert_eq!(stats.p99, 99);
        assert_eq!(stats.max, 100);
        assert_eq!(stats.mean, 50.5);
    }

    #[test]
    fn empty_input_yields_none() {
        assert_eq!(summarize(&[]), None);
    }

    #[test]
    fn single_sample() {
        let stats = summarize(&[7]).unwrap();
        assert_eq!((stats.p50, stats.p99, stats.max), (7, 7, 7));
    }
}

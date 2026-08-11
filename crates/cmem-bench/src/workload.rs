//! Shared workload generation.
//!
//! Content strings are built *before* the measured window so string
//! formatting never lands inside a latency sample, and both modes get
//! byte-identical inputs — the only difference between them is the
//! concurrency control being measured.

/// Realistic agent-memory-sized entries (~70 bytes), deterministic per
/// thread.
pub fn contents(thread_index: usize, count: usize) -> Vec<String> {
    (0..count)
        .map(|k| {
            format!(
                "agent {thread_index} observation {k}: deploy target region and \
                 service topology note"
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contents_are_deterministic_and_sized() {
        let a = contents(3, 4);
        assert_eq!(a, contents(3, 4));
        assert_eq!(a.len(), 4);
        assert!(a[0].len() > 60, "entries should be realistically sized");
    }
}

use std::process::Command;

use serde::Serialize;

/// Machine and build description, embedded in every result file so numbers
/// are never quoted without the context that produced them.
#[derive(Clone, Debug, Serialize)]
pub struct MachineSpec {
    pub os: String,
    pub arch: String,
    pub cpu: String,
    pub logical_cores: String,
    pub memory_bytes: String,
    pub rustc_profile: &'static str,
}

fn sysctl(key: &str) -> String {
    Command::new("sysctl")
        .args(["-n", key])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

/// Peak resident set size of this process so far, in bytes.
///
/// `ru_maxrss` is a high-water mark, so this is the largest footprint
/// reached at any point — which for a sweep is the heaviest configuration
/// it ran. Units differ by platform: bytes on macOS, kilobytes on Linux.
pub fn peak_rss_bytes() -> Option<u64> {
    // SAFETY: `getrusage` only writes into the provided struct, which is
    // zeroed and owned here.
    let usage = unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut usage) != 0 {
            return None;
        }
        usage
    };
    let maxrss = u64::try_from(usage.ru_maxrss).ok()?;
    Some(if cfg!(target_os = "macos") {
        maxrss
    } else {
        maxrss * 1024
    })
}

impl MachineSpec {
    pub fn detect() -> Self {
        Self {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            cpu: sysctl("machdep.cpu.brand_string"),
            logical_cores: sysctl("hw.logicalcpu"),
            memory_bytes: sysctl("hw.memsize"),
            rustc_profile: if cfg!(debug_assertions) {
                "debug (WARNING: benchmark numbers are only meaningful in release)"
            } else {
                "release"
            },
        }
    }
}

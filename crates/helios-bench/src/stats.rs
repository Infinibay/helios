//! High-precision latency percentile and throughput statistics for `helios-bench`.

use helios_shm::ShmRegion;
use serde::Serialize;

/// Cross-OS anonymous/memfd SHM helper for benchmarks (C6: compiles cleanly on Linux & Windows).
pub fn create_bench_shm(name: &str, size: u64) -> Result<ShmRegion, String> {
    #[cfg(target_os = "linux")]
    {
        ShmRegion::create_memfd(name, size).map_err(|e| format!("create_memfd({name}): {e}"))
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = name;
        ShmRegion::create_anonymous(size).map_err(|e| format!("create_anonymous: {e}"))
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct LatencyStats {
    pub samples: usize,
    pub min_ns: u64,
    pub p50_ns: u64,
    pub p95_ns: u64,
    pub p99_ns: u64,
    pub p999_ns: u64,
    pub max_ns: u64,
    pub mean_ns: f64,
}

impl LatencyStats {
    pub fn from_samples_ns(mut samples_ns: Vec<u64>) -> Self {
        if samples_ns.is_empty() {
            return Self {
                samples: 0,
                min_ns: 0,
                p50_ns: 0,
                p95_ns: 0,
                p99_ns: 0,
                p999_ns: 0,
                max_ns: 0,
                mean_ns: 0.0,
            };
        }
        samples_ns.sort_unstable();
        let n = samples_ns.len();
        let sum: u128 = samples_ns.iter().map(|&v| v as u128).sum();
        let mean_ns = sum as f64 / n as f64;

        Self {
            samples: n,
            min_ns: samples_ns[0],
            p50_ns: percentile(&samples_ns, 0.50),
            p95_ns: percentile(&samples_ns, 0.95),
            p99_ns: percentile(&samples_ns, 0.99),
            p999_ns: percentile(&samples_ns, 0.999),
            max_ns: samples_ns[n - 1],
            mean_ns,
        }
    }

    pub fn p50_us(&self) -> f64 {
        self.p50_ns as f64 / 1_000.0
    }

    pub fn p95_us(&self) -> f64 {
        self.p95_ns as f64 / 1_000.0
    }

    pub fn p99_us(&self) -> f64 {
        self.p99_ns as f64 / 1_000.0
    }
}

fn percentile(sorted: &[u64], q: f64) -> u64 {
    debug_assert!(!sorted.is_empty());
    let last = sorted.len() - 1;
    let idx = ((last as f64) * q).round() as usize;
    sorted[idx.min(last)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_exact_percentiles() {
        let data: Vec<u64> = (1..=1000).rev().collect();
        let st = LatencyStats::from_samples_ns(data);
        assert_eq!(st.samples, 1000);
        assert_eq!(st.min_ns, 1);
        assert_eq!(st.max_ns, 1000);
        assert!((st.mean_ns - 500.5).abs() < 1e-6);
        assert!((st.p50_ns as i64 - 500).abs() <= 1);
        assert!((st.p95_ns as i64 - 950).abs() <= 1);
        assert!((st.p99_ns as i64 - 990).abs() <= 1);
        assert!((st.p999_ns as i64 - 999).abs() <= 1);
    }

    #[test]
    fn empty_samples_safe() {
        let st = LatencyStats::from_samples_ns(Vec::new());
        assert_eq!(st.samples, 0);
        assert_eq!(st.p99_ns, 0);
    }
}

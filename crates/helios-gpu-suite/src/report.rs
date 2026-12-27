//! Configuration, result structures, frame-time statistics, ASCII table & JSON reporting.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// Which GPU APIs to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ApiFilter {
    All,
    Vk,
    Dx12,
    Dx11,
    Dx10,
    Gl,
}

impl ApiFilter {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "all" => Ok(Self::All),
            "vk" | "vulkan" => Ok(Self::Vk),
            "dx12" | "d3d12" => Ok(Self::Dx12),
            "dx11" | "d3d11" => Ok(Self::Dx11),
            "dx10" | "d3d10" => Ok(Self::Dx10),
            "gl" | "opengl" => Ok(Self::Gl),
            other => Err(format!(
                "unknown --api '{other}' (expected: all|vk|dx12|dx11|dx10|gl)"
            )),
        }
    }

    pub fn includes(self, api: &str) -> bool {
        match self {
            Self::All => true,
            Self::Vk => api.eq_ignore_ascii_case("vk") || api.eq_ignore_ascii_case("vulkan"),
            Self::Dx12 => api.eq_ignore_ascii_case("dx12"),
            Self::Dx11 => api.eq_ignore_ascii_case("dx11"),
            Self::Dx10 => api.eq_ignore_ascii_case("dx10"),
            Self::Gl => api.eq_ignore_ascii_case("gl") || api.eq_ignore_ascii_case("opengl"),
        }
    }
}

/// Global suite execution configuration parsed from CLI flags.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuiteConfig {
    pub api: ApiFilter,
    pub test_filter: Option<String>,
    pub width: u32,
    pub height: u32,
    pub fullscreen: bool,
    pub frames: u32,
    pub stream_stress: bool,
    pub watchdog_ms: u64,
    pub json_path: Option<String>,
    pub host_diag_url: Option<String>,
}

impl Default for SuiteConfig {
    fn default() -> Self {
        Self {
            api: ApiFilter::All,
            test_filter: None,
            width: 1920,
            height: 1080,
            fullscreen: false,
            frames: 180,
            stream_stress: false,
            watchdog_ms: 3000,
            json_path: None,
            host_diag_url: None,
        }
    }
}

impl SuiteConfig {
    /// Returns true if a test with `test_name` matches `--test <substring>` (case-insensitive).
    pub fn matches_test(&self, test_name: &str) -> bool {
        match &self.test_filter {
            None => true,
            Some(sub) => test_name
                .to_ascii_lowercase()
                .contains(&sub.to_ascii_lowercase()),
        }
    }

    /// Returns `self.frames`, or at least `stress_min` when `--stream-stress` is active.
    pub fn effective_frames(&self, stress_min: u32) -> u32 {
        if self.stream_stress {
            self.frames.max(stress_min)
        } else {
            self.frames
        }
    }
}

/// Execution outcome for an individual test case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum TestStatus {
    Pass,
    Fail,
    Hang,
    Skip,
}

impl TestStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "PASS",
            Self::Fail => "FAIL",
            Self::Hang => "HANG",
            Self::Skip => "SKIP",
        }
    }
}

impl fmt::Display for TestStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Quantitative metrics captured by a test case.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TestMetrics {
    pub frames: u64,
    pub fps: f64,
    pub p50_ms: f64,
    pub p99_ms: f64,
    pub crc32: Option<u32>,
    pub unique_frames: u32,
    pub vram_mb: Option<f64>,
    pub notes: String,
}

/// Result of a single GPU test case.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TestResult {
    pub api: String,
    pub name: String,
    pub status: TestStatus,
    pub duration_ms: u64,
    pub error: Option<String>,
    pub metrics: TestMetrics,
}

impl TestResult {
    pub fn pass(
        api: impl Into<String>,
        name: impl Into<String>,
        duration_ms: u64,
        metrics: TestMetrics,
    ) -> Self {
        Self {
            api: api.into(),
            name: name.into(),
            status: TestStatus::Pass,
            duration_ms,
            error: None,
            metrics,
        }
    }

    pub fn fail(
        api: impl Into<String>,
        name: impl Into<String>,
        duration_ms: u64,
        error: impl Into<String>,
        metrics: TestMetrics,
    ) -> Self {
        Self {
            api: api.into(),
            name: name.into(),
            status: TestStatus::Fail,
            duration_ms,
            error: Some(error.into()),
            metrics,
        }
    }

    pub fn skip(
        api: impl Into<String>,
        name: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        let reason_str = reason.into();
        Self {
            api: api.into(),
            name: name.into(),
            status: TestStatus::Skip,
            duration_ms: 0,
            error: None,
            metrics: TestMetrics {
                notes: reason_str,
                ..Default::default()
            },
        }
    }

    pub fn hang(
        api: impl Into<String>,
        name: impl Into<String>,
        duration_ms: u64,
        stage: impl AsRef<str>,
        frame: u64,
        elapsed_ms: u64,
    ) -> Self {
        let msg = format!(
            "watchdog stall: stage={} frame={} elapsed_ms={}",
            stage.as_ref(),
            frame,
            elapsed_ms
        );
        Self {
            api: api.into(),
            name: name.into(),
            status: TestStatus::Hang,
            duration_ms,
            error: Some(msg.clone()),
            metrics: TestMetrics {
                frames: frame,
                notes: msg,
                ..Default::default()
            },
        }
    }
}

/// Compute `(fps, p50_ms, p99_ms)` from a slice of per-frame durations in milliseconds.
pub fn compute_frame_stats(frame_times_ms: &[f64]) -> (f64, f64, f64) {
    if frame_times_ms.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let total_ms: f64 = frame_times_ms.iter().copied().sum();
    let fps = if total_ms > 0.0 {
        (frame_times_ms.len() as f64) * 1000.0 / total_ms
    } else {
        0.0
    };

    let mut sorted = frame_times_ms.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let p50 = sorted[((n - 1) * 50) / 100];
    let p99 = sorted[((n - 1) * 99) / 100];
    (fps, p50, p99)
}

/// Complete report across all executed GPU tests.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuiteReport {
    pub timestamp_unix_s: u64,
    pub os: String,
    pub arch: String,
    pub config: SuiteConfig,
    pub passed: usize,
    pub failed: usize,
    pub hung: usize,
    pub skipped: usize,
    pub results: Vec<TestResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host_diag: Option<serde_json::Value>,
}

impl SuiteReport {
    pub fn from_results(
        config: SuiteConfig,
        results: Vec<TestResult>,
        host_diag: Option<serde_json::Value>,
    ) -> Self {
        let passed = results
            .iter()
            .filter(|r| r.status == TestStatus::Pass)
            .count();
        let failed = results
            .iter()
            .filter(|r| r.status == TestStatus::Fail)
            .count();
        let hung = results
            .iter()
            .filter(|r| r.status == TestStatus::Hang)
            .count();
        let skipped = results
            .iter()
            .filter(|r| r.status == TestStatus::Skip)
            .count();

        let timestamp_unix_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        Self {
            timestamp_unix_s,
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            config,
            passed,
            failed,
            hung,
            skipped,
            results,
            host_diag,
        }
    }

    /// Render a clean ASCII summary table suitable for terminal and CI logs.
    pub fn format_ascii_table(&self) -> String {
        let mut out = String::new();
        let sep = "+------+-------------------------------+--------+---------+--------+---------+---------------+------------+------------------------------------------+";
        out.push_str(sep);
        out.push('\n');
        out.push_str(
            "| API  | TEST                          | STATUS | TIME ms | FRAMES | FPS     | p50 / p99 ms  | CRC32      | NOTES / ERROR                            |\n",
        );
        out.push_str(sep);
        out.push('\n');

        for r in &self.results {
            let fps_s = if r.metrics.fps > 0.0 {
                format!("{:7.1}", r.metrics.fps)
            } else {
                "      -".to_string()
            };
            let pct_s = if r.metrics.p50_ms > 0.0 || r.metrics.p99_ms > 0.0 {
                format!("{:5.2} / {:5.2}", r.metrics.p50_ms, r.metrics.p99_ms)
            } else {
                "      -      ".to_string()
            };
            let crc_s = match r.metrics.crc32 {
                Some(c) => format!("0x{c:08X}"),
                None => "     -    ".to_string(),
            };
            let detail = match &r.error {
                Some(e) if !r.metrics.notes.is_empty() && r.metrics.notes != *e => {
                    format!("{e} | {}", r.metrics.notes)
                }
                Some(e) => e.clone(),
                None => r.metrics.notes.clone(),
            };
            let detail_trunc = truncate_ascii(&detail, 40);
            let name_trunc = truncate_ascii(&r.name, 29);

            out.push_str(&format!(
                "| {:<4} | {:<29} | {:<6} | {:>7} | {:>6} | {} | {:<13} | {:<10} | {:<40} |\n",
                r.api.to_ascii_uppercase(),
                name_trunc,
                r.status.as_str(),
                r.duration_ms,
                r.metrics.frames,
                fps_s,
                pct_s,
                crc_s,
                detail_trunc,
            ));
        }

        out.push_str(sep);
        out.push('\n');
        out.push_str(&format!(
            "SUMMARY: total={} PASS={} FAIL={} HANG={} SKIP={} (res={}x{}, frames={}, stress={}, watchdog={}ms)\n",
            self.results.len(),
            self.passed,
            self.failed,
            self.hung,
            self.skipped,
            self.config.width,
            self.config.height,
            self.config.frames,
            self.config.stream_stress,
            self.config.watchdog_ms,
        ));
        out
    }

    pub fn write_json(&self, path: &str) -> std::io::Result<()> {
        if let Some(parent) = Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let body = serde_json::to_string_pretty(self).map_err(std::io::Error::other)?;
        fs::write(path, body)
    }
}

fn truncate_ascii(s: &str, max_chars: usize) -> String {
    let clean: String = s
        .chars()
        .map(|c| if c == '\n' || c == '\r' || c == '\t' { ' ' } else { c })
        .collect();
    let count = clean.chars().count();
    if count <= max_chars {
        clean
    } else if max_chars > 3 {
        let mut t: String = clean.chars().take(max_chars - 3).collect();
        t.push_str("...");
        t
    } else {
        clean.chars().take(max_chars).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_stats_percentiles() {
        let times: Vec<f64> = (1..=100).map(|v| v as f64).collect();
        let (fps, p50, p99) = compute_frame_stats(&times);
        assert!(fps > 19.0 && fps < 21.0);
        assert_eq!(p50, 50.0);
        assert_eq!(p99, 99.0);
    }

    #[test]
    fn report_formats_and_serializes() {
        let cfg = SuiteConfig::default();
        let res = vec![
            TestResult::pass(
                "vk",
                "vk_device_info",
                12,
                TestMetrics {
                    vram_mb: Some(24564.0),
                    notes: "Infinibay Helios (NVIDIA RTX A5000)".into(),
                    ..Default::default()
                },
            ),
            TestResult::skip("dx12", "dx12_device_and_queues", "d3d12.dll not present"),
        ];
        let rep = SuiteReport::from_results(cfg, res, None);
        assert_eq!(rep.passed, 1);
        assert_eq!(rep.skipped, 1);
        let table = rep.format_ascii_table();
        assert!(table.contains("vk_device_info"));
        assert!(table.contains("SUMMARY: total=2 PASS=1 FAIL=0 HANG=0 SKIP=1"));
        let json = serde_json::to_string(&rep).unwrap();
        assert!(json.contains("\"vk_device_info\""));
    }
}

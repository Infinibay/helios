//! Configuration, result structures, frame-time statistics, ASCII table & JSON reporting.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// Canonical test categories in display order.
pub const ALL_CATEGORIES: &[&str] = &[
    "sync", "ordering", "mem", "fmt", "pipe", "compute", "wsi", "stress", "general",
];

/// Functional test category filter (`--category`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CategoryFilter {
    #[default]
    All,
    Sync,
    Ordering,
    Mem,
    Fmt,
    Pipe,
    Compute,
    Wsi,
    Stress,
    General,
}

impl CategoryFilter {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "all" => Ok(Self::All),
            "sync" => Ok(Self::Sync),
            "ordering" | "order" => Ok(Self::Ordering),
            "mem" | "memory" => Ok(Self::Mem),
            "fmt" | "format" | "formats" => Ok(Self::Fmt),
            "pipe" | "pipeline" | "pipelines" => Ok(Self::Pipe),
            "compute" => Ok(Self::Compute),
            "wsi" | "swapchain" => Ok(Self::Wsi),
            "stress" => Ok(Self::Stress),
            "general" => Ok(Self::General),
            other => Err(format!(
                "unknown --category '{other}' (expected: all|sync|ordering|mem|fmt|pipe|compute|wsi|stress)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Sync => "sync",
            Self::Ordering => "ordering",
            Self::Mem => "mem",
            Self::Fmt => "fmt",
            Self::Pipe => "pipe",
            Self::Compute => "compute",
            Self::Wsi => "wsi",
            Self::Stress => "stress",
            Self::General => "general",
        }
    }

    pub fn includes(self, category: &str) -> bool {
        match self {
            Self::All => true,
            _ => category.eq_ignore_ascii_case(self.as_str()),
        }
    }
}

/// Auto-infer a functional category from a test name prefix (e.g. `vk_sync_*` -> `"sync"`).
pub fn infer_category(test_name: &str) -> &'static str {
    let lower = test_name.to_ascii_lowercase();
    let rest = lower
        .strip_prefix("vk_")
        .or_else(|| lower.strip_prefix("vulkan_"))
        .or_else(|| lower.strip_prefix("dx12_"))
        .or_else(|| lower.strip_prefix("dx11_"))
        .or_else(|| lower.strip_prefix("dx10_"))
        .or_else(|| lower.strip_prefix("gl_"))
        .or_else(|| lower.strip_prefix("opengl_"))
        .or_else(|| lower.strip_prefix("mp_"))
        .or_else(|| lower.strip_prefix("multiproc_"))
        .unwrap_or(&lower);

    // Primary category token right after `<api>_` takes precedence.
    if rest.starts_with("sync_") || rest == "sync" {
        return "sync";
    }
    if rest.starts_with("order_")
        || rest.starts_with("ordering_")
        || rest == "order"
        || rest == "ordering"
    {
        return "ordering";
    }
    if rest.starts_with("mem_") || rest == "mem" {
        return "mem";
    }
    if rest.starts_with("fmt_") || rest == "fmt" {
        return "fmt";
    }
    if rest.starts_with("pipe_") || rest == "pipe" {
        return "pipe";
    }
    if rest.starts_with("compute_") || rest == "compute" {
        return "compute";
    }
    if rest.starts_with("wsi_")
        || rest == "wsi"
        || rest.starts_with("swapchain_")
        || rest.starts_with("swap_buffers_")
    {
        return "wsi";
    }
    if rest.starts_with("stress_") || rest == "stress" {
        return "stress";
    }

    // Fallback substring match for legacy/compound test names.
    if lower.contains("_sync_") {
        "sync"
    } else if lower.contains("_order_") || lower.contains("_ordering_") {
        "ordering"
    } else if lower.contains("_mem_") {
        "mem"
    } else if lower.contains("_fmt_") {
        "fmt"
    } else if lower.contains("_pipe_") {
        "pipe"
    } else if lower.contains("_compute_") {
        "compute"
    } else if lower.contains("_wsi_") {
        "wsi"
    } else if lower.contains("_stress_") || lower.ends_with("_stress") {
        "stress"
    } else {
        "general"
    }
}

fn default_repeat() -> u32 {
    1
}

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
    Mp,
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
            "mp" | "multiproc" | "multi" => Ok(Self::Mp),
            other => Err(format!(
                "unknown --api '{other}' (expected: all|vk|dx12|dx11|dx10|gl|mp)"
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
            Self::Mp => api.eq_ignore_ascii_case("mp") || api.eq_ignore_ascii_case("multiproc"),
        }
    }
}

/// Global suite execution configuration parsed from CLI flags.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuiteConfig {
    pub api: ApiFilter,
    #[serde(default)]
    pub category: CategoryFilter,
    pub test_filter: Option<String>,
    #[serde(default = "default_repeat")]
    pub repeat: u32,
    #[serde(default)]
    pub fail_fast: bool,
    #[serde(default)]
    pub verbose: bool,
    pub width: u32,
    pub height: u32,
    pub fullscreen: bool,
    pub frames: u32,
    pub stream_stress: bool,
    pub watchdog_ms: u64,
    pub json_path: Option<String>,
    pub host_diag_url: Option<String>,
    #[serde(default)]
    pub infinigpu_diag_url: Option<String>,
}

impl Default for SuiteConfig {
    fn default() -> Self {
        Self {
            api: ApiFilter::All,
            category: CategoryFilter::All,
            test_filter: None,
            repeat: 1,
            fail_fast: false,
            verbose: false,
            width: 1920,
            height: 1080,
            fullscreen: false,
            frames: 180,
            stream_stress: false,
            watchdog_ms: 3000,
            json_path: None,
            host_diag_url: None,
            infinigpu_diag_url: None,
        }
    }
}

impl SuiteConfig {
    /// Returns true if a test with `test_name` matches `--category` and `--test <substring>` (case-insensitive).
    pub fn matches_test(&self, test_name: &str) -> bool {
        if !self.category.includes(infer_category(test_name)) {
            return false;
        }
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
    #[serde(default)]
    pub category: String,
    pub status: TestStatus,
    pub duration_ms: u64,
    pub error: Option<String>,
    pub metrics: TestMetrics,
}

impl TestResult {
    /// Returns the stored category, or infers it from `self.name` if empty.
    pub fn effective_category(&self) -> &str {
        if self.category.is_empty() {
            infer_category(&self.name)
        } else {
            &self.category
        }
    }

    pub fn pass(
        api: impl Into<String>,
        name: impl Into<String>,
        duration_ms: u64,
        metrics: TestMetrics,
    ) -> Self {
        let name = name.into();
        let category = infer_category(&name).to_string();
        Self {
            api: api.into(),
            name,
            category,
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
        let name = name.into();
        let category = infer_category(&name).to_string();
        Self {
            api: api.into(),
            name,
            category,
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
        let name = name.into();
        let category = infer_category(&name).to_string();
        let reason_str = reason.into();
        Self {
            api: api.into(),
            name,
            category,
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
        let name = name.into();
        let category = infer_category(&name).to_string();
        let msg = format!(
            "watchdog stall: stage={} frame={} elapsed_ms={}",
            stage.as_ref(),
            frame,
            elapsed_ms
        );
        Self {
            api: api.into(),
            name,
            category,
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
    ///
    /// When `results.len() > 40` and `--verbose` is not set, renders a compact
    /// Per-API x Category Matrix + all FAIL/HANG/SKIP details + Top Slowest Tests + SUMMARY.
    /// With `--verbose` (or `<= 40` tests), renders the full per-test ASCII table.
    pub fn format_ascii_table(&self) -> String {
        let mut out = String::new();
        let compact = !self.config.verbose && self.results.len() > 40;

        if !compact {
            let all_refs: Vec<&TestResult> = self.results.iter().collect();
            out.push_str(&format_detail_table(&all_refs));
            if self.results.len() > 40 {
                out.push('\n');
                out.push_str(&format_category_matrix(&self.results));
            }
        } else {
            out.push_str(&format_category_matrix(&self.results));
            out.push('\n');

            let non_passing: Vec<&TestResult> = self
                .results
                .iter()
                .filter(|r| r.status != TestStatus::Pass)
                .collect();

            if non_passing.is_empty() {
                out.push_str(&format!(
                    "NON-PASSING TESTS: none (all {} tests PASSED)\n",
                    self.results.len()
                ));
            } else {
                out.push_str(&format!(
                    "NON-PASSING TESTS (FAIL={} HANG={} SKIP={}):\n",
                    self.failed, self.hung, self.skipped
                ));
                out.push_str(&format_detail_table(&non_passing));

                let failures: Vec<&TestResult> = non_passing
                    .iter()
                    .copied()
                    .filter(|r| matches!(r.status, TestStatus::Fail | TestStatus::Hang))
                    .collect();
                if !failures.is_empty() {
                    out.push_str("FAIL / HANG FULL DIAGNOSTICS:\n");
                    for r in failures {
                        let err = r
                            .error
                            .as_deref()
                            .unwrap_or(r.metrics.notes.as_str());
                        out.push_str(&format!(
                            "  [{}] {}::{} ({} ms): {}\n",
                            r.status,
                            r.api.to_ascii_uppercase(),
                            r.name,
                            r.duration_ms,
                            err
                        ));
                    }
                }
            }

            out.push('\n');
            out.push_str(&format_slowest_tests(&self.results, 10));
        }

        out.push_str(&format!(
            "SUMMARY: total={} PASS={} FAIL={} HANG={} SKIP={} (res={}x{}, frames={}, stress={}, watchdog={}ms",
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
        if self.config.category != CategoryFilter::All {
            out.push_str(&format!(", cat={}", self.config.category.as_str()));
        }
        if self.config.repeat > 1 {
            out.push_str(&format!(", repeat={}", self.config.repeat));
        }
        if self.config.fail_fast {
            out.push_str(", fail-fast=true");
        }
        out.push(')');
        if compact {
            out.push_str(" [use --verbose for full table]");
        }
        out.push('\n');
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

#[derive(Default, Clone, Copy)]
struct CellCounts {
    pass: usize,
    fail: usize,
    hang: usize,
    skip: usize,
}

impl CellCounts {
    fn add(&mut self, status: TestStatus) {
        match status {
            TestStatus::Pass => self.pass += 1,
            TestStatus::Fail => self.fail += 1,
            TestStatus::Hang => self.hang += 1,
            TestStatus::Skip => self.skip += 1,
        }
    }

    fn merge(&mut self, other: CellCounts) {
        self.pass += other.pass;
        self.fail += other.fail;
        self.hang += other.hang;
        self.skip += other.skip;
    }

    fn total(self) -> usize {
        self.pass + self.fail + self.hang + self.skip
    }

    fn format_cell(self) -> String {
        let tot = self.total();
        if tot == 0 {
            "-".to_string()
        } else if self.fail > 0 || self.hang > 0 {
            format!("{}/{}!", self.pass, tot)
        } else if self.skip > 0 {
            format!("{}/{}s", self.pass, tot)
        } else {
            format!("{}/{}", self.pass, tot)
        }
    }
}

fn category_header_label(cat: &str) -> &'static str {
    match cat {
        "sync" => "SYNC",
        "ordering" => "ORDER",
        "mem" => "MEM",
        "fmt" => "FMT",
        "pipe" => "PIPE",
        "compute" => "COMP",
        "wsi" => "WSI",
        "stress" => "STRESS",
        _ => "GEN",
    }
}

fn format_category_matrix(results: &[TestResult]) -> String {
    let mut active_cats: Vec<&'static str> = Vec::new();
    for &cat in ALL_CATEGORIES {
        if results.iter().any(|r| r.effective_category() == cat) {
            active_cats.push(cat);
        }
    }

    let mut api_map: BTreeMap<String, BTreeMap<&str, CellCounts>> = BTreeMap::new();
    for r in results {
        let api_key = r.api.to_ascii_uppercase();
        let cat = r.effective_category();
        api_map
            .entry(api_key)
            .or_default()
            .entry(cat)
            .or_default()
            .add(r.status);
    }

    // Order known APIs canonically, followed by any extra API keys alphabetically.
    let preferred = ["VK", "DX11", "DX10", "DX12", "GL", "MP"];
    let mut apis: Vec<String> = Vec::new();
    for &p in &preferred {
        if api_map.contains_key(p) {
            apis.push(p.to_string());
        }
    }
    for k in api_map.keys() {
        if !apis.contains(k) {
            apis.push(k.clone());
        }
    }

    const CELL_W: usize = 8;
    const TOTAL_W: usize = 21;

    let mut sep = String::from("+-------+");
    for _ in &active_cats {
        sep.push_str(&format!("{:-<width$}+", "", width = CELL_W + 2));
    }
    sep.push_str(&format!("{:-<width$}+", "", width = TOTAL_W + 2));

    let mut out = String::new();
    out.push_str("PER-API x CATEGORY MATRIX (cell: PASS/TOTAL; '!'=FAIL/HANG, 's'=SKIP):\n");
    out.push_str(&sep);
    out.push('\n');
    out.push_str("| API   |");
    for &cat in &active_cats {
        out.push_str(&format!(" {:>width$} |", category_header_label(cat), width = CELL_W));
    }
    out.push_str(&format!(" {:<width$} |\n", "TOTAL (P/F/H/S)", width = TOTAL_W));
    out.push_str(&sep);
    out.push('\n');

    let mut col_totals: Vec<CellCounts> = vec![CellCounts::default(); active_cats.len()];
    let mut grand_total = CellCounts::default();

    for api in &apis {
        let cats = &api_map[api];
        let mut row_total = CellCounts::default();
        out.push_str(&format!("| {:<5} |", truncate_ascii(api, 5)));
        for (i, &cat) in active_cats.iter().enumerate() {
            let cell = cats.get(cat).copied().unwrap_or_default();
            row_total.merge(cell);
            col_totals[i].merge(cell);
            out.push_str(&format!(" {:>width$} |", cell.format_cell(), width = CELL_W));
        }
        grand_total.merge(row_total);
        let tot_str = format!(
            "{} ({}/{}/{}/{})",
            row_total.total(),
            row_total.pass,
            row_total.fail,
            row_total.hang,
            row_total.skip
        );
        out.push_str(&format!(" {:<width$} |\n", tot_str, width = TOTAL_W));
    }

    out.push_str(&sep);
    out.push('\n');
    out.push_str("| TOTAL |");
    for cell in &col_totals {
        out.push_str(&format!(" {:>width$} |", cell.format_cell(), width = CELL_W));
    }
    let grand_str = format!(
        "{} ({}/{}/{}/{})",
        grand_total.total(),
        grand_total.pass,
        grand_total.fail,
        grand_total.hang,
        grand_total.skip
    );
    out.push_str(&format!(" {:<width$} |\n", grand_str, width = TOTAL_W));
    out.push_str(&sep);
    out.push('\n');
    out
}

fn format_detail_table(results: &[&TestResult]) -> String {
    let mut out = String::new();
    let sep = "+------+-------------------------------+--------+---------+--------+---------+---------------+------------+------------------------------------------+";
    out.push_str(sep);
    out.push('\n');
    out.push_str(
        "| API  | TEST                          | STATUS | TIME ms | FRAMES | FPS     | p50 / p99 ms  | CRC32      | NOTES / ERROR                            |\n",
    );
    out.push_str(sep);
    out.push('\n');

    for r in results {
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
    out
}

fn format_slowest_tests(results: &[TestResult], limit: usize) -> String {
    let mut ranked: Vec<&TestResult> = results.iter().collect();
    ranked.sort_by(|a, b| {
        b.duration_ms
            .cmp(&a.duration_ms)
            .then_with(|| a.api.cmp(&b.api))
            .then_with(|| a.name.cmp(&b.name))
    });
    ranked.truncate(limit);

    let sep = "+----+------+----------+-------------------------------+--------+---------+--------+---------+";
    let mut out = String::new();
    out.push_str(&format!("TOP {} SLOWEST TESTS:\n", ranked.len()));
    out.push_str(sep);
    out.push('\n');
    out.push_str(
        "| #  | API  | CATEGORY | TEST                          | STATUS | TIME ms | FRAMES | FPS     |\n",
    );
    out.push_str(sep);
    out.push('\n');
    for (idx, r) in ranked.iter().enumerate() {
        let fps_s = if r.metrics.fps > 0.0 {
            format!("{:7.1}", r.metrics.fps)
        } else {
            "      -".to_string()
        };
        out.push_str(&format!(
            "| {:>2} | {:<4} | {:<8} | {:<29} | {:<6} | {:>7} | {:>6} | {} |\n",
            idx + 1,
            r.api.to_ascii_uppercase(),
            truncate_ascii(r.effective_category(), 8),
            truncate_ascii(&r.name, 29),
            r.status.as_str(),
            r.duration_ms,
            r.metrics.frames,
            fps_s,
        ));
    }
    out.push_str(sep);
    out.push('\n');
    out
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
        assert!(json.contains("\"category\":\"general\""));
    }

    #[test]
    fn category_inference_and_filtering() {
        assert_eq!(infer_category("vk_sync_fence_wait_all"), "sync");
        assert_eq!(infer_category("dx12_order_copy_to_direct"), "ordering");
        assert_eq!(infer_category("dx11_mem_size_64mb"), "mem");
        assert_eq!(infer_category("dx10_fmt_rgba8_unorm"), "fmt");
        assert_eq!(infer_category("gl_pipe_blend_additive"), "pipe");
        assert_eq!(infer_category("dx12_compute_uav"), "compute");
        assert_eq!(infer_category("vk_wsi_resize_stress"), "wsi");
        assert_eq!(infer_category("vk_swapchain_present"), "wsi");
        assert_eq!(infer_category("gl_swap_buffers_present"), "wsi");
        assert_eq!(infer_category("vk_stress_sync_burst"), "stress");
        assert_eq!(infer_category("gl_resize_stress"), "stress");
        assert_eq!(infer_category("mp_sync_concurrent_2x_vk_compute"), "sync");
        assert_eq!(infer_category("mp_stress_kill_vk_mid_present"), "stress");
        assert_eq!(infer_category("vk_device_info"), "general");
        assert_eq!(ApiFilter::parse("mp").unwrap(), ApiFilter::Mp);
        assert_eq!(ApiFilter::parse("multiproc").unwrap(), ApiFilter::Mp);
        assert!(ApiFilter::All.includes("mp"));
        assert!(ApiFilter::Mp.includes("mp"));
        assert!(!ApiFilter::Vk.includes("mp"));

        let cfg = SuiteConfig {
            category: CategoryFilter::Sync,
            test_filter: Some("fence".to_string()),
            ..SuiteConfig::default()
        };
        assert!(cfg.matches_test("vk_sync_fence_wait_all"));
        assert!(!cfg.matches_test("vk_sync_semaphore_chain"));
        assert!(!cfg.matches_test("vk_mem_fence_buffer"));
    }

    #[test]
    fn large_report_compact_vs_verbose_and_full_json() {
        let mut results = Vec::new();
        for i in 0..45 {
            results.push(TestResult::pass(
                "vk",
                format!("vk_sync_case_{i:02}"),
                (i as u64 + 1) * 5,
                TestMetrics::default(),
            ));
        }
        results.push(TestResult::fail(
            "dx12",
            "dx12_order_cross_queue_fail",
            999,
            "very long untruncated diagnostic error message explaining exact mismatch at offset 0x400",
            TestMetrics::default(),
        ));
        results.push(TestResult::skip("gl", "gl_compute_indirect", "extension missing"));

        // Default non-verbose mode (>40 tests) produces matrix + non-passing + slowest.
        let compact_rep = SuiteReport::from_results(SuiteConfig::default(), results.clone(), None);
        let compact_out = compact_rep.format_ascii_table();
        assert!(compact_out.contains("PER-API x CATEGORY MATRIX"));
        assert!(compact_out.contains("NON-PASSING TESTS"));
        assert!(compact_out.contains("dx12_order_cross_queue_fail"));
        assert!(compact_out.contains("gl_compute_indirect"));
        assert!(compact_out.contains("exact mismatch at offset 0x400"));
        assert!(compact_out.contains("TOP 10 SLOWEST TESTS"));
        assert!(!compact_out.contains("vk_sync_case_00"));

        // JSON always contains 100% of every TestResult.
        let json: serde_json::Value = serde_json::to_value(&compact_rep).unwrap();
        assert_eq!(json["results"].as_array().unwrap().len(), 47);

        // Verbose mode prints every row.
        let verbose_cfg = SuiteConfig {
            verbose: true,
            ..SuiteConfig::default()
        };
        let verbose_rep = SuiteReport::from_results(verbose_cfg, results, None);
        let verbose_out = verbose_rep.format_ascii_table();
        assert!(verbose_out.contains("vk_sync_case_00"));
        assert!(verbose_out.contains("PER-API x CATEGORY MATRIX"));
    }
}

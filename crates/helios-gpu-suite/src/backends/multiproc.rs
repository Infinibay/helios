//! Multi-process concurrent `COHERENT_SHM` & abrupt process-kill (`TerminateProcess`)
//! teardown recovery test backend (`--api mp` / included in `--api all`).
//!
//! Spawns real isolated OS child processes of `helios-gpu-suite` exercising:
//! - Concurrent multi-process `COHERENT_SHM` access across 2–4 simultaneous processes
//!   and all 4 GPU APIs (`vk`, `dx11`, `dx12`, `gl`), including dual WSI presentation (7 tests).
//! - Abrupt `TerminateProcess` (`Child::kill`) mid-compute and mid-present teardown &
//!   immediate recovery across `vk`, `dx11`, `dx12`, `gl`, a 5x kill storm, and peer-kill
//!   isolation while a survivor process runs (7 tests).
//!
//! Safety guarantees:
//! - Children are NEVER invoked with `--api all` or `--api mp` (enforced via [`ChildApi`]
//!   and the `HELIOS_GPU_SUITE_CHILD=1` recursion guard).
//! - Every child has dedicated chunk-draining stdout/stderr threads (preventing 4 KiB
//!   Windows pipe deadlocks and catching `[SUITE] (1)` even without trailing newlines).
//! - Every [`ManagedChild`] kills & reaps itself on `Drop`, preventing orphan leaks.
//! - Every wait loop polls `try_wait()` + `wd.beat(...)` every <=100ms under a strict
//!   per-child wall-clock timeout so hung children are killed and reported cleanly.

use crate::backends::{run_case, CaseOutcome};
use crate::report::{SuiteConfig, TestMetrics, TestResult};
use crate::watchdog::WatchdogHandle;
use parking_lot::Mutex;
use std::io::Read;
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const API: &str = "mp";
const CHILD_GUARD_ENV: &str = "HELIOS_GPU_SUITE_CHILD";
const MAX_CAPTURE_BYTES: usize = 64 * 1024;
const TRIM_TO_BYTES: usize = 32 * 1024;

/// Default wall-clock limit for concurrent & recovery child processes.
const CONCURRENT_TIMEOUT: Duration = Duration::from_secs(45);
const RECOVERY_TIMEOUT: Duration = Duration::from_secs(30);
const VICTIM_READY_TIMEOUT: Duration = Duration::from_secs(15);
const POLL_INTERVAL: Duration = Duration::from_millis(25);
const BEAT_INTERVAL: Duration = Duration::from_millis(100);

/// Frame count high enough that a swapchain victim never exits before abrupt kill.
const VICTIM_PRESENT_FRAMES: u32 = 50_000;
const RECOVERY_PRESENT_FRAMES: u32 = 20;
const DUAL_WSI_FRAMES: u32 = 30;

/// Complete catalog of all 15 multi-process & abrupt-kill recovery tests.
pub const ALL_MP_TEST_NAMES: &[&str] = &[
    // Concurrent Multi-Process COHERENT_SHM (8 tests)
    "mp_sync_concurrent_2x_vk_compute",
    "mp_sync_concurrent_4x_vk_mixed",
    "mp_sync_concurrent_vk_plus_gl",
    "mp_sync_concurrent_vk_plus_dx11",
    "mp_sync_concurrent_dx11_plus_dx12",
    "mp_sync_concurrent_dx12_plus_gl",
    "mp_stress_concurrent_all_4_apis",
    "mp_stress_concurrent_dual_wsi_present",
    // Abrupt TerminateProcess / SIGKILL Teardown & Recovery Torture (7 tests)
    "mp_stress_kill_vk_mid_compute",
    "mp_stress_kill_vk_mid_present",
    "mp_stress_kill_dx11_mid_present",
    "mp_stress_kill_dx12_mid_present",
    "mp_stress_kill_gl_mid_present",
    "mp_stress_kill_storm_5x_vk_present",
    "mp_stress_kill_peer_while_vk_running",
];

/// Strictly typed single-API target for child processes (forbids `all` / `mp` recursion).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChildApi {
    Vk,
    #[cfg_attr(not(windows), allow(dead_code))]
    Dx11,
    #[cfg_attr(not(windows), allow(dead_code))]
    Dx12,
    Gl,
}

impl ChildApi {
    const fn as_flag(self) -> &'static str {
        match self {
            Self::Vk => "vk",
            Self::Dx11 => "dx11",
            Self::Dx12 => "dx12",
            Self::Gl => "gl",
        }
    }

    const fn sustained_present_test(self) -> &'static str {
        match self {
            Self::Vk => "vk_wsi_swapchain_present",
            Self::Dx11 => "dx11_swapchain_present_stress",
            Self::Dx12 => "dx12_swapchain_present_stress",
            Self::Gl => "gl_stress_swapbuffers_sustained",
        }
    }
}

/// Child invocation target — either an explicit single GPU API or a hidden internal worker.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ChildTarget {
    Api(ChildApi),
    InternalWorker(&'static str),
}

/// Specification for spawning one `helios-gpu-suite` child process.
#[derive(Debug, Clone)]
struct ChildSpec {
    label: String,
    target: ChildTarget,
    category: Option<&'static str>,
    test_filter: Option<&'static str>,
    repeat: Option<u32>,
    frames: Option<u32>,
    res: Option<(u32, u32)>,
    fullscreen: bool,
    watchdog_ms: u64,
}

impl ChildSpec {
    fn api_category(label: impl Into<String>, api: ChildApi, category: &'static str, cfg: &SuiteConfig) -> Self {
        Self {
            label: label.into(),
            target: ChildTarget::Api(api),
            category: Some(category),
            test_filter: None,
            repeat: None,
            frames: None,
            res: None,
            fullscreen: false,
            watchdog_ms: child_watchdog_ms(cfg),
        }
    }

    fn api_present(label: impl Into<String>, api: ChildApi, frames: u32, cfg: &SuiteConfig) -> Self {
        let (w, h) = present_child_res(cfg);
        Self {
            label: label.into(),
            target: ChildTarget::Api(api),
            category: None,
            test_filter: Some(api.sustained_present_test()),
            repeat: None,
            frames: Some(frames),
            res: Some((w, h)),
            fullscreen: cfg.fullscreen,
            watchdog_ms: child_watchdog_ms(cfg),
        }
    }

    fn internal_worker(label: impl Into<String>, mode: &'static str, repeat: u32, cfg: &SuiteConfig) -> Self {
        Self {
            label: label.into(),
            target: ChildTarget::InternalWorker(mode),
            category: None,
            test_filter: None,
            repeat: Some(repeat.max(1)),
            frames: None,
            res: None,
            fullscreen: false,
            watchdog_ms: child_watchdog_ms(cfg).max(12_000),
        }
    }

    fn with_repeat(mut self, repeat: u32) -> Self {
        self.repeat = Some(repeat.max(1));
        self
    }

    fn build_args(&self) -> Vec<String> {
        let mut args = Vec::with_capacity(14);
        match self.target {
            ChildTarget::Api(api) => {
                args.push("--api".to_string());
                args.push(api.as_flag().to_string());
            }
            ChildTarget::InternalWorker(mode) => {
                args.push("--internal-worker".to_string());
                args.push(mode.to_string());
            }
        }
        if let Some(cat) = self.category {
            args.push("--category".to_string());
            args.push(cat.to_string());
        }
        if let Some(test) = self.test_filter {
            args.push("--test".to_string());
            args.push(test.to_string());
        }
        if let Some(rep) = self.repeat {
            args.push("--repeat".to_string());
            args.push(rep.to_string());
        }
        if let Some(frames) = self.frames {
            args.push("--frames".to_string());
            args.push(frames.to_string());
        }
        if let Some((w, h)) = self.res {
            args.push("--res".to_string());
            args.push(format!("{w}x{h}"));
        }
        if self.fullscreen {
            args.push("--fullscreen".to_string());
        }
        args.push("--watchdog-ms".to_string());
        args.push(self.watchdog_ms.to_string());
        args
    }
}

fn child_watchdog_ms(cfg: &SuiteConfig) -> u64 {
    cfg.watchdog_ms.max(8_000)
}

fn present_child_res(cfg: &SuiteConfig) -> (u32, u32) {
    if cfg.fullscreen {
        (cfg.width, cfg.height)
    } else {
        (cfg.width.min(1280), cfg.height.min(720))
    }
}

/// Bounded UTF-8 output buffer that keeps the tail without unbounded memory growth.
#[derive(Default)]
struct BoundedLog {
    data: String,
    truncated: bool,
}

impl BoundedLog {
    fn push_str(&mut self, chunk: &str) {
        self.data.push_str(chunk);
        if self.data.len() > MAX_CAPTURE_BYTES {
            let mut cut = self.data.len().saturating_sub(TRIM_TO_BYTES);
            while cut < self.data.len() && !self.data.is_char_boundary(cut) {
                cut += 1;
            }
            self.data.drain(..cut);
            self.truncated = true;
        }
    }

    fn contains_ready_marker(&self) -> bool {
        self.data.contains("[SUITE] (1)")
            || self.data.contains("READY\n")
            || self.data.contains("READY\r\n")
            || self.data == "READY"
    }

    fn text(&self) -> &str {
        &self.data
    }
}

fn spawn_pipe_reader<R: Read + Send + 'static>(
    mut pipe: R,
    log: Arc<Mutex<BoundedLog>>,
    ready: Arc<AtomicBool>,
) -> JoinHandle<()> {
    thread::spawn(move || {
        let mut buf = [0u8; 512];
        loop {
            match pipe.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    let text = String::from_utf8_lossy(&buf[..n]);
                    let mut guard = log.lock();
                    guard.push_str(&text);
                    if !ready.load(Ordering::Relaxed) && guard.contains_ready_marker() {
                        ready.store(true, Ordering::Release);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
    })
}

/// RAII child process wrapper that drains stdout/stderr continuously and kills/reaps on drop.
struct ManagedChild {
    label: String,
    child: Child,
    exit_status: Option<ExitStatus>,
    killed: bool,
    ready: Arc<AtomicBool>,
    stdout_log: Arc<Mutex<BoundedLog>>,
    stderr_log: Arc<Mutex<BoundedLog>>,
    stdout_thread: Option<JoinHandle<()>>,
    stderr_thread: Option<JoinHandle<()>>,
    started_at: Instant,
}

impl ManagedChild {
    fn spawn_spec(exe: &Path, spec: &ChildSpec) -> Result<Self, String> {
        let args = spec.build_args();
        let mut cmd = Command::new(exe);
        cmd.args(&args)
            .env(CHILD_GUARD_ENV, "1")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        Self::spawn_command(spec.label.clone(), &mut cmd)
    }

    fn spawn_command(label: String, cmd: &mut Command) -> Result<Self, String> {
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn child '{label}': {e}"))?;

        let ready = Arc::new(AtomicBool::new(false));
        let stdout_log = Arc::new(Mutex::new(BoundedLog::default()));
        let stderr_log = Arc::new(Mutex::new(BoundedLog::default()));

        let stdout_thread = child
            .stdout
            .take()
            .map(|p| spawn_pipe_reader(p, Arc::clone(&stdout_log), Arc::clone(&ready)));
        let stderr_thread = child
            .stderr
            .take()
            .map(|p| spawn_pipe_reader(p, Arc::clone(&stderr_log), Arc::clone(&ready)));

        Ok(Self {
            label,
            child,
            exit_status: None,
            killed: false,
            ready,
            stdout_log,
            stderr_log,
            stdout_thread,
            stderr_thread,
            started_at: Instant::now(),
        })
    }

    fn is_ready(&self) -> bool {
        self.ready.load(Ordering::Acquire)
    }

    fn try_wait(&mut self) -> Result<Option<ExitStatus>, String> {
        if let Some(status) = self.exit_status {
            return Ok(Some(status));
        }
        if self.killed {
            return Ok(None);
        }
        match self.child.try_wait() {
            Ok(Some(status)) => {
                self.exit_status = Some(status);
                Ok(Some(status))
            }
            Ok(None) => Ok(None),
            Err(e) => Err(format!("try_wait('{label}'): {e}", label = self.label)),
        }
    }

    fn join_readers(&mut self) {
        if let Some(t) = self.stdout_thread.take() {
            let _ = t.join();
        }
        if let Some(t) = self.stderr_thread.take() {
            let _ = t.join();
        }
    }

    fn finish_with_status(mut self, status: ExitStatus) -> ChildFinished {
        self.exit_status = Some(status);
        self.join_readers();
        let elapsed_ms = self.started_at.elapsed().as_millis() as u64;
        let stdout = self.stdout_log.lock().text().to_string();
        let stderr = self.stderr_log.lock().text().to_string();
        let summary = parse_child_summary(&stdout);
        ChildFinished {
            label: self.label.clone(),
            status: Some(status),
            timed_out: false,
            elapsed_ms,
            stdout,
            stderr,
            summary,
        }
    }

    fn kill_and_reap(mut self, timed_out: bool) -> ChildFinished {
        if self.exit_status.is_none() && !self.killed {
            let _ = self.child.kill();
            let _ = self.child.wait();
            self.killed = true;
        }
        self.join_readers();
        let elapsed_ms = self.started_at.elapsed().as_millis() as u64;
        let stdout = self.stdout_log.lock().text().to_string();
        let stderr = self.stderr_log.lock().text().to_string();
        let summary = parse_child_summary(&stdout);
        ChildFinished {
            label: self.label.clone(),
            status: self.exit_status,
            timed_out,
            elapsed_ms,
            stdout,
            stderr,
            summary,
        }
    }
}

impl Drop for ManagedChild {
    fn drop(&mut self) {
        if self.exit_status.is_none() && !self.killed {
            let _ = self.child.kill();
            let _ = self.child.wait();
            self.killed = true;
        }
        self.join_readers();
    }
}

/// Parsed `SUMMARY: total=... PASS=... FAIL=... HANG=... SKIP=...` counts from a child run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ChildSummary {
    total: usize,
    passed: usize,
    failed: usize,
    hung: usize,
    skipped: usize,
}

fn parse_child_summary(stdout: &str) -> Option<ChildSummary> {
    let line = stdout
        .lines()
        .rev()
        .find(|l| l.trim_start().starts_with("SUMMARY:"))?;
    let mut total = None;
    let mut passed = None;
    let mut failed = None;
    let mut hung = None;
    let mut skipped = None;

    for tok in line.split_whitespace() {
        let clean = tok.trim_end_matches(|c: char| !c.is_ascii_alphanumeric());
        if let Some(v) = clean.strip_prefix("total=") {
            total = v.parse().ok();
        } else if let Some(v) = clean.strip_prefix("PASS=") {
            passed = v.parse().ok();
        } else if let Some(v) = clean.strip_prefix("FAIL=") {
            failed = v.parse().ok();
        } else if let Some(v) = clean.strip_prefix("HANG=") {
            hung = v.parse().ok();
        } else if let Some(v) = clean.strip_prefix("SKIP=") {
            skipped = v.parse().ok();
        }
    }

    Some(ChildSummary {
        total: total?,
        passed: passed?,
        failed: failed?,
        hung: hung?,
        skipped: skipped?,
    })
}

struct ChildFinished {
    label: String,
    status: Option<ExitStatus>,
    timed_out: bool,
    elapsed_ms: u64,
    stdout: String,
    stderr: String,
    summary: Option<ChildSummary>,
}

impl ChildFinished {
    fn is_all_skipped(&self) -> bool {
        if let Some(status) = self.status {
            if status.success() {
                if let Some(s) = self.summary {
                    if s.total > 0
                        && s.passed == 0
                        && s.failed == 0
                        && s.hung == 0
                        && s.skipped == s.total
                    {
                        return true;
                    }
                    // On non-Windows hosts, Windows-only API stubs (e.g. dx11) only register
                    // a handful of legacy names so category filters may match 0 stub tests.
                    #[cfg(not(windows))]
                    if s.total == 0
                        && (self.label.starts_with("dx11")
                            || self.label.starts_with("dx12")
                            || (cfg!(not(target_os = "linux")) && self.label.starts_with("gl")))
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn verify_passed(&self) -> Result<ChildSummary, String> {
        if self.timed_out {
            return Err(format!(
                "child '{}' timed out/hung after {} ms (killed) | {}",
                self.label,
                self.elapsed_ms,
                extract_diag(&self.stdout, &self.stderr)
            ));
        }
        let Some(status) = self.status else {
            return Err(format!("child '{}' terminated without exit status", self.label));
        };
        if !status.success() {
            let code_str = match status.code() {
                Some(2) => "exit=2 (CHILD-HANG)".to_string(),
                Some(c) => format!("exit={c}"),
                None => "terminated by signal".to_string(),
            };
            return Err(format!(
                "child '{}' failed ({code_str}, {} ms) | {}",
                self.label,
                self.elapsed_ms,
                extract_diag(&self.stdout, &self.stderr)
            ));
        }
        let Some(summary) = self.summary else {
            return Err(format!(
                "child '{}' exited 0 without SUMMARY line | {}",
                self.label,
                extract_diag(&self.stdout, &self.stderr)
            ));
        };
        if summary.failed > 0 || summary.hung > 0 {
            return Err(format!(
                "child '{}' reported FAIL={} HANG={} | {}",
                self.label,
                summary.failed,
                summary.hung,
                extract_diag(&self.stdout, &self.stderr)
            ));
        }
        if summary.total == 0 {
            return Err(format!(
                "child '{}' matched 0 tests (check filter/category)",
                self.label
            ));
        }
        Ok(summary)
    }

    fn skip_reason(&self) -> String {
        for line in self.stdout.lines() {
            if line.contains("| SKIP") {
                return format!("{}: {}", self.label, line.trim());
            }
        }
        format!("{}: all {} tests skipped", self.label, self.summary.map_or(0, |s| s.skipped))
    }
}

fn extract_diag(stdout: &str, stderr: &str) -> String {
    // Prefer explicit hang or fail diagnostic lines.
    for line in stderr.lines().rev() {
        let t = line.trim();
        if t.contains("[SUITE-HANG]") || t.contains("-> FAIL") || t.contains("-> HANG") || t.contains("error:") {
            return truncate_diag(t, 240);
        }
    }
    for line in stdout.lines().rev() {
        let t = line.trim();
        if t.contains("[FAIL]") || t.contains("[HANG]") || t.contains("| FAIL") || t.contains("| HANG") {
            return truncate_diag(t, 240);
        }
    }
    let last_err = stderr.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("");
    let last_out = stdout.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("");
    let combined = match (last_err.is_empty(), last_out.is_empty()) {
        (false, false) => format!("stderr='{last_err}' stdout='{last_out}'"),
        (false, true) => format!("stderr='{last_err}'"),
        (true, false) => format!("stdout='{last_out}'"),
        (true, true) => "no child output".to_string(),
    };
    truncate_diag(&combined, 240)
}

fn truncate_diag(s: &str, max_chars: usize) -> String {
    let clean: String = s
        .chars()
        .map(|c| if c == '\n' || c == '\r' || c == '\t' { ' ' } else { c })
        .collect();
    if clean.chars().count() <= max_chars {
        clean
    } else {
        let mut out: String = clean.chars().take(max_chars.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}

/// Wait for a batch of concurrent children to exit under `timeout`, beating `wd` regularly.
/// Any child still alive past `timeout` is immediately killed and reaped.
fn wait_all_children(
    children: Vec<ManagedChild>,
    timeout: Duration,
    stage: &str,
    wd: &WatchdogHandle,
) -> Vec<ChildFinished> {
    let mut active: Vec<Option<ManagedChild>> = children.into_iter().map(Some).collect();
    let mut finished: Vec<Option<ChildFinished>> = (0..active.len()).map(|_| None).collect();
    let mut remaining = active.len();
    let deadline = Instant::now() + timeout;
    let mut last_beat = Instant::now();
    let mut ticks = 0u64;

    wd.beat(stage, 0);

    while remaining > 0 {
        for idx in 0..active.len() {
            let Some(ref mut child) = active[idx] else {
                continue;
            };
            match child.try_wait() {
                Ok(Some(status)) => {
                    if let Some(done_child) = active[idx].take() {
                        finished[idx] = Some(done_child.finish_with_status(status));
                        remaining -= 1;
                    }
                }
                Ok(None) => {}
                Err(_) => {
                    if let Some(bad_child) = active[idx].take() {
                        finished[idx] = Some(bad_child.kill_and_reap(false));
                        remaining -= 1;
                    }
                }
            }
        }

        if remaining == 0 {
            break;
        }

        let now = Instant::now();
        if now >= deadline {
            for idx in 0..active.len() {
                if let Some(hung_child) = active[idx].take() {
                    finished[idx] = Some(hung_child.kill_and_reap(true));
                }
            }
            break;
        }

        if now.duration_since(last_beat) >= BEAT_INTERVAL {
            ticks += 1;
            wd.beat(stage, ticks);
            last_beat = now;
        }

        thread::sleep(POLL_INTERVAL);
    }

    finished.into_iter().flatten().collect()
}

/// Run `specs` concurrently as independent OS child processes and verify all pass.
fn run_concurrent_specs(
    exe: &Path,
    specs: &[ChildSpec],
    stage: &str,
    timeout: Duration,
    wd: &WatchdogHandle,
) -> CaseOutcome {
    let mut children = Vec::with_capacity(specs.len());
    for spec in specs {
        match ManagedChild::spawn_spec(exe, spec) {
            Ok(c) => children.push(c),
            Err(e) => {
                // Dropping `children` kills & reaps all already-spawned peers cleanly.
                drop(children);
                return CaseOutcome::Fail {
                    error: e,
                    metrics: TestMetrics::default(),
                };
            }
        }
    }

    let results = wait_all_children(children, timeout, stage, wd);

    let mut total_passed = 0usize;
    let mut skip_reasons = Vec::new();
    let mut failures = Vec::new();
    let mut per_child_notes = Vec::with_capacity(results.len());

    for r in &results {
        if r.is_all_skipped() {
            skip_reasons.push(r.skip_reason());
            continue;
        }
        match r.verify_passed() {
            Ok(summary) => {
                total_passed += summary.passed;
                per_child_notes.push(format!("{}={}/{}({}ms)", r.label, summary.passed, summary.total, r.elapsed_ms));
            }
            Err(e) => failures.push(e),
        }
    }

    if !failures.is_empty() {
        return CaseOutcome::Fail {
            error: failures.join(" ; "),
            metrics: TestMetrics {
                frames: total_passed as u64,
                notes: per_child_notes.join(", "),
                ..Default::default()
            },
        };
    }

    if !skip_reasons.is_empty() {
        return CaseOutcome::Skip(skip_reasons.join(" ; "));
    }

    CaseOutcome::Pass(TestMetrics {
        frames: total_passed as u64,
        notes: format!("{} procs OK: {}", results.len(), per_child_notes.join(", ")),
        ..Default::default()
    })
}

enum VictimKillOutcome {
    KilledMidFlight { active_ms: u64 },
    Skipped(String),
    Failed(String),
}

/// Spawn a victim child, wait for `[SUITE] (1)` / `READY`, let it run for `active_window`,
/// then abruptly terminate it with `Child::kill()` (`TerminateProcess` on Windows).
fn spawn_and_abruptly_kill(
    exe: &Path,
    spec: &ChildSpec,
    active_window: Duration,
    stage: &str,
    wd: &WatchdogHandle,
) -> VictimKillOutcome {
    let mut victim = match ManagedChild::spawn_spec(exe, spec) {
        Ok(c) => c,
        Err(e) => return VictimKillOutcome::Failed(e),
    };

    let ready_deadline = Instant::now() + VICTIM_READY_TIMEOUT;
    let mut last_beat = Instant::now();
    let mut ticks = 0u64;
    wd.beat(stage, 0);

    // Phase 1: wait for child to print `[SUITE] (1)` (or `READY`).
    while !victim.is_ready() {
        match victim.try_wait() {
            Ok(Some(status)) => {
                let done = victim.finish_with_status(status);
                if done.is_all_skipped() {
                    return VictimKillOutcome::Skipped(done.skip_reason());
                }
                return VictimKillOutcome::Failed(format!(
                    "victim '{}' exited before starting ({:?}) | {}",
                    done.label,
                    done.status.and_then(|s| s.code()),
                    extract_diag(&done.stdout, &done.stderr)
                ));
            }
            Ok(None) => {}
            Err(e) => return VictimKillOutcome::Failed(e),
        }
        let now = Instant::now();
        if now >= ready_deadline {
            let done = victim.kill_and_reap(true);
            return VictimKillOutcome::Failed(format!(
                "victim '{}' never reached ready within {}ms | {}",
                done.label,
                VICTIM_READY_TIMEOUT.as_millis(),
                extract_diag(&done.stdout, &done.stderr)
            ));
        }
        if now.duration_since(last_beat) >= BEAT_INTERVAL {
            ticks += 1;
            wd.beat(stage, ticks);
            last_beat = now;
        }
        thread::sleep(POLL_INTERVAL);
    }

    // Phase 2: let victim execute actively on GPU/WSI for `active_window`.
    let active_start = Instant::now();
    let kill_at = active_start + active_window;
    while Instant::now() < kill_at {
        match victim.try_wait() {
            Ok(Some(status)) => {
                let done = victim.finish_with_status(status);
                if done.is_all_skipped() {
                    return VictimKillOutcome::Skipped(done.skip_reason());
                }
                if !status.success() {
                    return VictimKillOutcome::Failed(format!(
                        "victim '{}' crashed before kill ({:?}) | {}",
                        done.label,
                        status.code(),
                        extract_diag(&done.stdout, &done.stderr)
                    ));
                }
                return VictimKillOutcome::Failed(format!(
                    "victim '{}' exited early after {}ms before TerminateProcess could fire",
                    done.label,
                    active_start.elapsed().as_millis()
                ));
            }
            Ok(None) => {}
            Err(e) => return VictimKillOutcome::Failed(e),
        }
        let now = Instant::now();
        if now.duration_since(last_beat) >= BEAT_INTERVAL {
            ticks += 1;
            wd.beat(stage, ticks);
            last_beat = now;
        }
        thread::sleep(POLL_INTERVAL);
    }

    // Phase 3: abrupt `TerminateProcess` (Windows) / `SIGKILL` (Unix) + reap.
    let active_ms = active_start.elapsed().as_millis() as u64;
    wd.beat("terminate_process", ticks + 1);
    let _ = victim.kill_and_reap(false);
    VictimKillOutcome::KilledMidFlight { active_ms }
}

/// Run a single kill-mid-flight + immediate fresh-process recovery cycle.
fn run_kill_and_recover(
    exe: &Path,
    victim_spec: &ChildSpec,
    recovery_spec: &ChildSpec,
    active_window: Duration,
    stage: &str,
    wd: &WatchdogHandle,
) -> CaseOutcome {
    let killed_ms = match spawn_and_abruptly_kill(exe, victim_spec, active_window, stage, wd) {
        VictimKillOutcome::KilledMidFlight { active_ms } => active_ms,
        VictimKillOutcome::Skipped(reason) => return CaseOutcome::Skip(reason),
        VictimKillOutcome::Failed(err) => {
            return CaseOutcome::Fail {
                error: err,
                metrics: TestMetrics::default(),
            };
        }
    };

    let rec_child = match ManagedChild::spawn_spec(exe, recovery_spec) {
        Ok(c) => c,
        Err(e) => {
            return CaseOutcome::Fail {
                error: e,
                metrics: TestMetrics::default(),
            };
        }
    };

    let mut done = wait_all_children(vec![rec_child], RECOVERY_TIMEOUT, "recovery_verify", wd);
    let Some(rec) = done.pop() else {
        return CaseOutcome::Fail {
            error: "recovery child disappeared".to_string(),
            metrics: TestMetrics::default(),
        };
    };

    if rec.is_all_skipped() {
        return CaseOutcome::Skip(rec.skip_reason());
    }

    match rec.verify_passed() {
        Ok(summary) => CaseOutcome::Pass(TestMetrics {
            frames: summary.passed as u64,
            notes: format!(
                "killed '{}' after {}ms -> recovery '{}' PASS {}/{} ({}ms)",
                victim_spec.label, killed_ms, rec.label, summary.passed, summary.total, rec.elapsed_ms
            ),
            ..Default::default()
        }),
        Err(e) => CaseOutcome::Fail {
            error: format!("post-kill recovery failed after killing '{}': {e}", victim_spec.label),
            metrics: TestMetrics::default(),
        },
    }
}

/// Run all 14 multi-process concurrent `COHERENT_SHM` & abrupt kill-recovery tests.
pub fn run_tests(cfg: &SuiteConfig, wd: &WatchdogHandle) -> Vec<TestResult> {
    // Hard recursion guard: child processes never run the multiproc orchestrator.
    if std::env::var_os(CHILD_GUARD_ENV).is_some() {
        return Vec::new();
    }

    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            let mut out = Vec::new();
            for &name in ALL_MP_TEST_NAMES {
                if let Some(r) = run_case(API, name, cfg, wd, |_, _| CaseOutcome::Fail {
                    error: format!("std::env::current_exe() failed: {e}"),
                    metrics: TestMetrics::default(),
                }) {
                    out.push(r);
                }
            }
            return out;
        }
    };

    let mut results = Vec::with_capacity(ALL_MP_TEST_NAMES.len());

    // =========================================================================
    // Part 1: Concurrent Multi-Process COHERENT_SHM (7 tests)
    // =========================================================================

    // 1. mp_sync_concurrent_2x_vk_compute
    if let Some(r) = run_case(API, "mp_sync_concurrent_2x_vk_compute", cfg, wd, |cfg, wd| {
        let specs = [
            ChildSpec::api_category("vk-sync", ChildApi::Vk, "sync", cfg),
            ChildSpec::api_category("vk-compute", ChildApi::Vk, "compute", cfg),
        ];
        run_concurrent_specs(&exe, &specs, "mp_2x_vk", CONCURRENT_TIMEOUT, wd)
    }) {
        results.push(r);
    }

    // 2. mp_sync_concurrent_4x_vk_mixed
    if let Some(r) = run_case(API, "mp_sync_concurrent_4x_vk_mixed", cfg, wd, |cfg, wd| {
        let specs = [
            ChildSpec::api_category("vk-sync", ChildApi::Vk, "sync", cfg),
            ChildSpec::api_category("vk-ordering", ChildApi::Vk, "ordering", cfg),
            ChildSpec::api_category("vk-mem", ChildApi::Vk, "mem", cfg),
            ChildSpec::api_category("vk-compute", ChildApi::Vk, "compute", cfg),
        ];
        run_concurrent_specs(&exe, &specs, "mp_4x_vk", CONCURRENT_TIMEOUT, wd)
    }) {
        results.push(r);
    }

    // 3. mp_sync_concurrent_vk_plus_gl
    if let Some(r) = run_case(API, "mp_sync_concurrent_vk_plus_gl", cfg, wd, |cfg, wd| {
        let specs = [
            ChildSpec::api_category("vk-ordering", ChildApi::Vk, "ordering", cfg),
            ChildSpec::api_category("gl-compute", ChildApi::Gl, "compute", cfg),
        ];
        run_concurrent_specs(&exe, &specs, "mp_vk_gl", CONCURRENT_TIMEOUT, wd)
    }) {
        results.push(r);
    }

    // 4. mp_sync_concurrent_vk_plus_dx11
    if let Some(r) = run_case(API, "mp_sync_concurrent_vk_plus_dx11", cfg, wd, |cfg, wd| {
        #[cfg(not(windows))]
        {
            let _ = (cfg, wd);
            CaseOutcome::Skip("DirectX is Windows-only".to_string())
        }
        #[cfg(windows)]
        {
            let specs = [
                ChildSpec::api_category("vk-ordering", ChildApi::Vk, "ordering", cfg),
                ChildSpec::api_category("dx11-ordering", ChildApi::Dx11, "ordering", cfg),
            ];
            run_concurrent_specs(&exe, &specs, "mp_vk_dx11", CONCURRENT_TIMEOUT, wd)
        }
    }) {
        results.push(r);
    }

    // 5. mp_sync_concurrent_dx11_plus_dx12
    if let Some(r) = run_case(API, "mp_sync_concurrent_dx11_plus_dx12", cfg, wd, |cfg, wd| {
        #[cfg(not(windows))]
        {
            let _ = (cfg, wd);
            CaseOutcome::Skip("DirectX is Windows-only".to_string())
        }
        #[cfg(windows)]
        {
            let specs = [
                ChildSpec::api_category("dx11-compute", ChildApi::Dx11, "compute", cfg),
                ChildSpec::api_category("dx12-compute", ChildApi::Dx12, "compute", cfg),
            ];
            run_concurrent_specs(&exe, &specs, "mp_dx11_dx12", CONCURRENT_TIMEOUT, wd)
        }
    }) {
        results.push(r);
    }

    // 6. mp_sync_concurrent_dx12_plus_gl
    if let Some(r) = run_case(API, "mp_sync_concurrent_dx12_plus_gl", cfg, wd, |cfg, wd| {
        #[cfg(not(windows))]
        {
            let _ = (cfg, wd);
            CaseOutcome::Skip("DirectX is Windows-only".to_string())
        }
        #[cfg(windows)]
        {
            let specs = [
                ChildSpec::api_category("dx12-ordering", ChildApi::Dx12, "ordering", cfg),
                ChildSpec::api_category("gl-compute", ChildApi::Gl, "compute", cfg),
            ];
            run_concurrent_specs(&exe, &specs, "mp_dx12_gl", CONCURRENT_TIMEOUT, wd)
        }
    }) {
        results.push(r);
    }

    // 7. mp_stress_concurrent_all_4_apis
    if let Some(r) = run_case(API, "mp_stress_concurrent_all_4_apis", cfg, wd, |cfg, wd| {
        #[cfg(not(windows))]
        {
            let _ = (cfg, wd);
            CaseOutcome::Skip("DirectX is Windows-only".to_string())
        }
        #[cfg(windows)]
        {
            let specs = [
                ChildSpec::api_category("vk-sync", ChildApi::Vk, "sync", cfg),
                ChildSpec::api_category("dx11-ordering", ChildApi::Dx11, "ordering", cfg),
                ChildSpec::api_category("dx12-sync", ChildApi::Dx12, "sync", cfg),
                ChildSpec::api_category("gl-ordering", ChildApi::Gl, "ordering", cfg),
            ];
            run_concurrent_specs(&exe, &specs, "mp_all_4_apis", CONCURRENT_TIMEOUT, wd)
        }
    }) {
        results.push(r);
    }

    // 8. mp_stress_concurrent_dual_wsi_present
    if let Some(r) = run_case(API, "mp_stress_concurrent_dual_wsi_present", cfg, wd, |cfg, wd| {
        #[cfg(windows)]
        {
            let specs = [
                ChildSpec::api_present("vk-wsi", ChildApi::Vk, DUAL_WSI_FRAMES, cfg),
                ChildSpec::api_present("dx11-wsi", ChildApi::Dx11, DUAL_WSI_FRAMES, cfg),
            ];
            run_concurrent_specs(&exe, &specs, "mp_dual_wsi", CONCURRENT_TIMEOUT, wd)
        }
        #[cfg(target_os = "linux")]
        {
            let specs = [
                ChildSpec::api_present("vk-wsi", ChildApi::Vk, DUAL_WSI_FRAMES, cfg),
                ChildSpec::api_present("gl-wsi", ChildApi::Gl, DUAL_WSI_FRAMES, cfg),
            ];
            run_concurrent_specs(&exe, &specs, "mp_dual_wsi", CONCURRENT_TIMEOUT, wd)
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            let _ = (cfg, wd);
            CaseOutcome::Skip("DirectX is Windows-only".to_string())
        }
    }) {
        results.push(r);
    }

    // =========================================================================
    // Part 2: Abrupt TerminateProcess Teardown & Recovery Torture (7 tests)
    // =========================================================================

    // 8. mp_stress_kill_vk_mid_compute
    if let Some(r) = run_case(API, "mp_stress_kill_vk_mid_compute", cfg, wd, |cfg, wd| {
        let victim = ChildSpec::api_category("vk-compute-victim", ChildApi::Vk, "compute", cfg)
            .with_repeat(300);
        let recovery = ChildSpec::api_category("vk-compute-recover", ChildApi::Vk, "compute", cfg);
        run_kill_and_recover(
            &exe,
            &victim,
            &recovery,
            Duration::from_millis(350),
            "kill_vk_compute",
            wd,
        )
    }) {
        results.push(r);
    }

    // 9. mp_stress_kill_vk_mid_present
    if let Some(r) = run_case(API, "mp_stress_kill_vk_mid_present", cfg, wd, |cfg, wd| {
        let victim = ChildSpec::api_present("vk-present-victim", ChildApi::Vk, VICTIM_PRESENT_FRAMES, cfg);
        let recovery = ChildSpec::api_present("vk-present-recover", ChildApi::Vk, RECOVERY_PRESENT_FRAMES, cfg);
        run_kill_and_recover(
            &exe,
            &victim,
            &recovery,
            Duration::from_millis(800),
            "kill_vk_present",
            wd,
        )
    }) {
        results.push(r);
    }

    // 11. mp_stress_kill_dx11_mid_present
    if let Some(r) = run_case(API, "mp_stress_kill_dx11_mid_present", cfg, wd, |cfg, wd| {
        #[cfg(not(windows))]
        {
            let _ = (cfg, wd);
            CaseOutcome::Skip("DirectX is Windows-only".to_string())
        }
        #[cfg(windows)]
        {
            let victim = ChildSpec::api_present("dx11-present-victim", ChildApi::Dx11, VICTIM_PRESENT_FRAMES, cfg);
            let recovery = ChildSpec::api_present("dx11-present-recover", ChildApi::Dx11, RECOVERY_PRESENT_FRAMES, cfg);
            run_kill_and_recover(
                &exe,
                &victim,
                &recovery,
                Duration::from_millis(800),
                "kill_dx11_present",
                wd,
            )
        }
    }) {
        results.push(r);
    }

    // 12. mp_stress_kill_dx12_mid_present
    if let Some(r) = run_case(API, "mp_stress_kill_dx12_mid_present", cfg, wd, |cfg, wd| {
        #[cfg(not(windows))]
        {
            let _ = (cfg, wd);
            CaseOutcome::Skip("DirectX is Windows-only".to_string())
        }
        #[cfg(windows)]
        {
            let victim = ChildSpec::api_present("dx12-present-victim", ChildApi::Dx12, VICTIM_PRESENT_FRAMES, cfg);
            let recovery = ChildSpec::api_present("dx12-present-recover", ChildApi::Dx12, RECOVERY_PRESENT_FRAMES, cfg);
            run_kill_and_recover(
                &exe,
                &victim,
                &recovery,
                Duration::from_millis(800),
                "kill_dx12_present",
                wd,
            )
        }
    }) {
        results.push(r);
    }

    // 12. mp_stress_kill_gl_mid_present
    if let Some(r) = run_case(API, "mp_stress_kill_gl_mid_present", cfg, wd, |cfg, wd| {
        let victim = ChildSpec::api_present("gl-present-victim", ChildApi::Gl, VICTIM_PRESENT_FRAMES, cfg);
        let recovery = ChildSpec::api_present("gl-present-recover", ChildApi::Gl, RECOVERY_PRESENT_FRAMES, cfg);
        run_kill_and_recover(
            &exe,
            &victim,
            &recovery,
            Duration::from_millis(800),
            "kill_gl_present",
            wd,
        )
    }) {
        results.push(r);
    }

    // 13. mp_stress_kill_storm_5x_vk_present
    if let Some(r) = run_case(API, "mp_stress_kill_storm_5x_vk_present", cfg, wd, |cfg, wd| {
        const CYCLES: u32 = 5;
        let mut total_recovery_ms = 0u64;
        for cycle in 1..=CYCLES {
            let victim = ChildSpec::api_present(
                format!("vk-storm-victim-{cycle}"),
                ChildApi::Vk,
                VICTIM_PRESENT_FRAMES,
                cfg,
            );
            let recovery = ChildSpec::api_present(
                format!("vk-storm-recover-{cycle}"),
                ChildApi::Vk,
                RECOVERY_PRESENT_FRAMES,
                cfg,
            );
            let stage = format!("kill_storm_{cycle}_of_{CYCLES}");
            match spawn_and_abruptly_kill(&exe, &victim, Duration::from_millis(400), &stage, wd) {
                VictimKillOutcome::KilledMidFlight { .. } => {}
                VictimKillOutcome::Skipped(reason) => return CaseOutcome::Skip(reason),
                VictimKillOutcome::Failed(err) => {
                    return CaseOutcome::Fail {
                        error: format!("storm cycle {cycle}/{CYCLES}: {err}"),
                        metrics: TestMetrics {
                            frames: u64::from(cycle - 1),
                            ..Default::default()
                        },
                    };
                }
            }

            let rec_child = match ManagedChild::spawn_spec(&exe, &recovery) {
                Ok(c) => c,
                Err(e) => {
                    return CaseOutcome::Fail {
                        error: format!("storm cycle {cycle}/{CYCLES} spawn recovery: {e}"),
                        metrics: TestMetrics {
                            frames: u64::from(cycle - 1),
                            ..Default::default()
                        },
                    };
                }
            };
            let mut done = wait_all_children(vec![rec_child], RECOVERY_TIMEOUT, &stage, wd);
            let Some(rec) = done.pop() else {
                return CaseOutcome::Fail {
                    error: format!("storm cycle {cycle}/{CYCLES}: recovery disappeared"),
                    metrics: TestMetrics::default(),
                };
            };
            if rec.is_all_skipped() {
                return CaseOutcome::Skip(rec.skip_reason());
            }
            if let Err(e) = rec.verify_passed() {
                return CaseOutcome::Fail {
                    error: format!("storm cycle {cycle}/{CYCLES} recovery failed: {e}"),
                    metrics: TestMetrics {
                        frames: u64::from(cycle - 1),
                        ..Default::default()
                    },
                };
            }
            total_recovery_ms += rec.elapsed_ms;
        }

        CaseOutcome::Pass(TestMetrics {
            frames: u64::from(CYCLES),
            notes: format!(
                "{CYCLES}x consecutive VK swapchain TerminateProcess + 20f recovery OK (recovery_total={total_recovery_ms}ms)"
            ),
            ..Default::default()
        })
    }) {
        results.push(r);
    }

    // 14. mp_stress_kill_peer_while_vk_running
    if let Some(r) = run_case(API, "mp_stress_kill_peer_while_vk_running", cfg, wd, |cfg, wd| {
        const PEER_KILLS: u32 = 3;
        let survivor_spec = ChildSpec::internal_worker(
            "vk-survivor-mem-ord",
            "vk_mem_ordering_survivor",
            2,
            cfg,
        );
        let mut survivor = match ManagedChild::spawn_spec(&exe, &survivor_spec) {
            Ok(c) => c,
            Err(e) => {
                return CaseOutcome::Fail {
                    error: e,
                    metrics: TestMetrics::default(),
                };
            }
        };

        // Wait until survivor has started executing GPU work before killing peer swapchains.
        let ready_deadline = Instant::now() + VICTIM_READY_TIMEOUT;
        let mut last_beat = Instant::now();
        let mut ticks = 0u64;
        wd.beat("survivor_startup", 0);
        while !survivor.is_ready() {
            match survivor.try_wait() {
                Ok(Some(status)) => {
                    let done = survivor.finish_with_status(status);
                    if done.is_all_skipped() {
                        return CaseOutcome::Skip(done.skip_reason());
                    }
                    return CaseOutcome::Fail {
                        error: format!(
                            "survivor exited before ready ({:?}) | {}",
                            status.code(),
                            extract_diag(&done.stdout, &done.stderr)
                        ),
                        metrics: TestMetrics::default(),
                    };
                }
                Ok(None) => {}
                Err(e) => {
                    return CaseOutcome::Fail {
                        error: e,
                        metrics: TestMetrics::default(),
                    };
                }
            }
            let now = Instant::now();
            if now >= ready_deadline {
                let done = survivor.kill_and_reap(true);
                return CaseOutcome::Fail {
                    error: format!(
                        "survivor never reached ready within {}ms | {}",
                        VICTIM_READY_TIMEOUT.as_millis(),
                        extract_diag(&done.stdout, &done.stderr)
                    ),
                    metrics: TestMetrics::default(),
                };
            }
            if now.duration_since(last_beat) >= BEAT_INTERVAL {
                ticks += 1;
                wd.beat("survivor_startup", ticks);
                last_beat = now;
            }
            thread::sleep(POLL_INTERVAL);
        }

        // Kill 3 peer Vulkan swapchain victims while survivor executes mem + ordering tests.
        let mut kills_while_alive = 0u32;
        for kill_idx in 1..=PEER_KILLS {
            if matches!(survivor.try_wait(), Ok(None)) {
                kills_while_alive += 1;
            }
            let victim_spec = ChildSpec::api_present(
                format!("vk-peer-victim-{kill_idx}"),
                ChildApi::Vk,
                VICTIM_PRESENT_FRAMES,
                cfg,
            );
            let stage = format!("peer_kill_{kill_idx}_of_{PEER_KILLS}");
            match spawn_and_abruptly_kill(&exe, &victim_spec, Duration::from_millis(400), &stage, wd)
            {
                VictimKillOutcome::KilledMidFlight { .. } => {}
                VictimKillOutcome::Skipped(reason) => {
                    drop(survivor);
                    return CaseOutcome::Skip(reason);
                }
                VictimKillOutcome::Failed(err) => {
                    drop(survivor);
                    return CaseOutcome::Fail {
                        error: format!("peer victim {kill_idx}/{PEER_KILLS}: {err}"),
                        metrics: TestMetrics::default(),
                    };
                }
            }
        }

        // Wait for survivor to finish all mem + ordering tests cleanly.
        let mut done = wait_all_children(vec![survivor], CONCURRENT_TIMEOUT, "survivor_finish", wd);
        let Some(surv_res) = done.pop() else {
            return CaseOutcome::Fail {
                error: "survivor process disappeared".to_string(),
                metrics: TestMetrics::default(),
            };
        };

        if surv_res.is_all_skipped() {
            return CaseOutcome::Skip(surv_res.skip_reason());
        }

        match surv_res.verify_passed() {
            Ok(summary) => CaseOutcome::Pass(TestMetrics {
                frames: summary.passed as u64,
                notes: format!(
                    "survivor PASS {}/{} ({}ms) across {PEER_KILLS}x peer TerminateProcess (overlap={kills_while_alive}/{PEER_KILLS})",
                    summary.passed, summary.total, surv_res.elapsed_ms
                ),
                ..Default::default()
            }),
            Err(e) => CaseOutcome::Fail {
                error: format!("survivor corrupted/failed during peer kills: {e}"),
                metrics: TestMetrics::default(),
            },
        }
    }) {
        results.push(r);
    }

    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report::infer_category;
    use std::collections::HashSet;

    #[test]
    fn catalog_has_15_unique_tests_with_expected_categories() {
        assert_eq!(ALL_MP_TEST_NAMES.len(), 15);
        let unique: HashSet<&str> = ALL_MP_TEST_NAMES.iter().copied().collect();
        assert_eq!(unique.len(), 15);

        let sync_count = ALL_MP_TEST_NAMES
            .iter()
            .filter(|&&n| infer_category(n) == "sync")
            .count();
        let stress_count = ALL_MP_TEST_NAMES
            .iter()
            .filter(|&&n| infer_category(n) == "stress")
            .count();
        assert_eq!(sync_count, 6);
        assert_eq!(stress_count, 9);

        let kill_count = ALL_MP_TEST_NAMES
            .iter()
            .filter(|&&n| n.contains("kill"))
            .count();
        assert_eq!(kill_count, 7);
    }

    #[test]
    fn child_spec_never_recurses_and_forwards_fullscreen() {
        let cfg = SuiteConfig {
            width: 1920,
            height: 1080,
            fullscreen: true,
            watchdog_ms: 3000,
            ..SuiteConfig::default()
        };

        for api in [ChildApi::Vk, ChildApi::Dx11, ChildApi::Dx12, ChildApi::Gl] {
            let spec = ChildSpec::api_present("p", api, 20, &cfg);
            let args = spec.build_args();
            assert_eq!(args[0], "--api");
            assert_eq!(args[1], api.as_flag());
            assert_ne!(args[1], "all");
            assert_ne!(args[1], "mp");
            assert!(args.contains(&"--fullscreen".to_string()));
            assert!(args.contains(&"1920x1080".to_string()));
            assert!(args.contains(&"8000".to_string()));
        }

        let windowed_cfg = SuiteConfig {
            width: 1920,
            height: 1080,
            fullscreen: false,
            watchdog_ms: 10_000,
            ..SuiteConfig::default()
        };
        let win_spec = ChildSpec::api_present("w", ChildApi::Vk, 30, &windowed_cfg);
        let win_args = win_spec.build_args();
        assert!(!win_args.contains(&"--fullscreen".to_string()));
        assert!(win_args.contains(&"1280x720".to_string()));
        assert!(win_args.contains(&"10000".to_string()));
    }

    #[test]
    fn parses_child_summary_variants() {
        let ok = "table...\nSUMMARY: total=28 PASS=28 FAIL=0 HANG=0 SKIP=0 (res=1920x1080, frames=20)\n";
        assert_eq!(
            parse_child_summary(ok),
            Some(ChildSummary {
                total: 28,
                passed: 28,
                failed: 0,
                hung: 0,
                skipped: 0,
            })
        );

        let skip = "SUMMARY: total=1 PASS=0 FAIL=0 HANG=0 SKIP=1 (res=1280x720)\n";
        assert_eq!(
            parse_child_summary(skip),
            Some(ChildSummary {
                total: 1,
                passed: 0,
                failed: 0,
                hung: 0,
                skipped: 1,
            })
        );

        assert_eq!(parse_child_summary("no summary here"), None);
    }

    #[test]
    fn bounded_log_detects_split_ready_marker_without_newline() {
        let mut log = BoundedLog::default();
        log.push_str("[SUITE");
        assert!(!log.contains_ready_marker());
        log.push_str("] (1) vk::vk_wsi_swapchain_present ...");
        assert!(log.contains_ready_marker());

        let mut ready_log = BoundedLog::default();
        ready_log.push_str("REA");
        assert!(!ready_log.contains_ready_marker());
        ready_log.push_str("DY\n");
        assert!(ready_log.contains_ready_marker());
    }

    #[cfg(unix)]
    #[test]
    fn managed_child_kills_hung_process_on_timeout_and_detects_ready() {
        let cfg = SuiteConfig {
            watchdog_ms: 5000,
            ..SuiteConfig::default()
        };
        let wd = WatchdogHandle::new(cfg, false);

        // 1. Verify ready detection without trailing newline + timeout kill.
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", "printf '[SUITE] (1) fake ...' >&2; sleep 30"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let child = ManagedChild::spawn_command("hang-test".to_string(), &mut cmd).unwrap();

        let wait_start = Instant::now();
        while !child.is_ready() && wait_start.elapsed() < Duration::from_secs(2) {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(child.is_ready(), "should detect [SUITE] (1) without newline");

        let done = wait_all_children(vec![child], Duration::from_millis(200), "unit_timeout", &wd);
        assert_eq!(done.len(), 1);
        assert!(done[0].timed_out);
        assert!(done[0].verify_passed().is_err());

        // 2. Verify idempotent try_wait() caching when a child exits before wait_all_children.
        let mut fast_cmd = Command::new("/bin/sh");
        fast_cmd
            .args([
                "-c",
                "printf 'SUMMARY: total=2 PASS=2 FAIL=0 HANG=0 SKIP=0\\n'",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut fast = ManagedChild::spawn_command("fast-exit".to_string(), &mut fast_cmd).unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        while fast.try_wait().unwrap().is_none() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(fast.try_wait().unwrap().is_some(), "cached exit status must persist");
        let fast_done = wait_all_children(vec![fast], Duration::from_secs(2), "unit_fast", &wd);
        assert_eq!(fast_done.len(), 1);
        assert!(!fast_done[0].timed_out);
        let summary = fast_done[0].verify_passed().expect("fast child should pass");
        assert_eq!(summary.passed, 2);

        wd.shutdown();
    }
}

//! Per-test background watchdog thread that catches GPU/WSI/SHM stalls.

use crate::report::{SuiteConfig, SuiteReport, TestResult};
use parking_lot::Mutex;
use serde::Serialize;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Recorded stall details captured when a test exceeds `watchdog_ms` without a heartbeat.
#[derive(Debug, Clone, Serialize)]
pub struct HangInfo {
    pub api: String,
    pub test: String,
    pub stage: String,
    pub frame: u64,
    pub elapsed_ms: u64,
    pub watchdog_ms: u64,
    pub timestamp_unix_s: u64,
}

struct ActiveTest {
    api: String,
    test: String,
    stage: String,
    frame: u64,
    started_at: Instant,
    last_beat: Instant,
    triggered: bool,
}

struct WatchdogState {
    active: Option<ActiveTest>,
    last_hang: Option<HangInfo>,
    completed_results: Vec<TestResult>,
}

struct WatchdogInner {
    timeout_ms: u64,
    hang_dump_path: String,
    report_json_path: Option<String>,
    config: SuiteConfig,
    exit_on_hang: bool,
    stop: AtomicBool,
    hung_flag: AtomicBool,
    fail_fast_tripped: AtomicBool,
    test_counter: AtomicUsize,
    state: Mutex<WatchdogState>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

/// Shareable handle to the background stall watchdog.
///
/// Backends call `wd.beat(stage, frame_idx)` on every step and every frame.
#[derive(Clone)]
pub struct WatchdogHandle {
    inner: Arc<WatchdogInner>,
}

/// Alias so callers can refer to either `WatchdogHandle` or `WatchdogBeat`.
pub type WatchdogBeat = WatchdogHandle;

/// RAII guard returned by [`WatchdogHandle::start_test`]; clears the active test on drop.
pub struct WatchdogGuard {
    handle: WatchdogHandle,
}

impl WatchdogGuard {
    /// Forward a heartbeat to the underlying watchdog.
    #[inline]
    pub fn beat(&self, stage: &str, frame_idx: u64) {
        self.handle.beat(stage, frame_idx);
    }

    /// True if the watchdog fired during this test.
    #[inline]
    pub fn is_hung(&self) -> bool {
        self.handle.is_hung()
    }
}

impl Drop for WatchdogGuard {
    fn drop(&mut self) {
        let mut st = self.handle.inner.state.lock();
        st.active = None;
    }
}

impl WatchdogHandle {
    /// Spawn a background watchdog thread for the suite run.
    pub fn new(config: SuiteConfig, exit_on_hang: bool) -> Self {
        let timeout_ms = config.watchdog_ms.max(100);
        let report_json_path = config.json_path.clone();
        let hang_dump_path = match &config.json_path {
            Some(p) => format!("{p}.hang.json"),
            None => "helios_gpu_suite_hang.json".to_string(),
        };

        let inner = Arc::new(WatchdogInner {
            timeout_ms,
            hang_dump_path,
            report_json_path,
            config,
            exit_on_hang,
            stop: AtomicBool::new(false),
            hung_flag: AtomicBool::new(false),
            fail_fast_tripped: AtomicBool::new(false),
            test_counter: AtomicUsize::new(0),
            state: Mutex::new(WatchdogState {
                active: None,
                last_hang: None,
                completed_results: Vec::new(),
            }),
            thread: Mutex::new(None),
        });

        let bg = Arc::clone(&inner);
        let handle = thread::Builder::new()
            .name("suite-watchdog".to_string())
            .spawn(move || watchdog_loop(bg))
            .expect("failed to spawn watchdog thread");

        *inner.thread.lock() = Some(handle);
        Self { inner }
    }

    /// Begin monitoring a single test case. Dropping the returned guard ends monitoring.
    pub fn start_test(&self, api: &str, test: &str) -> WatchdogGuard {
        let now = Instant::now();
        self.inner.hung_flag.store(false, Ordering::Release);
        {
            let mut st = self.inner.state.lock();
            st.last_hang = None;
            st.active = Some(ActiveTest {
                api: api.to_string(),
                test: test.to_string(),
                stage: "init".to_string(),
                frame: 0,
                started_at: now,
                last_beat: now,
                triggered: false,
            });
        }
        WatchdogGuard {
            handle: self.clone(),
        }
    }

    /// Record forward progress in the currently running test.
    #[inline]
    pub fn beat(&self, stage: &str, frame_idx: u64) {
        let mut st = self.inner.state.lock();
        if let Some(active) = st.active.as_mut() {
            active.stage.clear();
            active.stage.push_str(stage);
            active.frame = frame_idx;
            active.last_beat = Instant::now();
        }
    }

    /// Snapshot completed results so a fatal hang still writes a valid partial report JSON.
    pub fn record_completed(&self, results: &[TestResult]) {
        let mut st = self.inner.state.lock();
        st.completed_results = results.to_vec();
    }

    /// True if the watchdog tripped during the current/last test.
    #[inline]
    pub fn is_hung(&self) -> bool {
        self.inner.hung_flag.load(Ordering::Acquire)
    }

    /// Returns details of the most recent hang, if any.
    pub fn last_hang(&self) -> Option<HangInfo> {
        self.inner.state.lock().last_hang.clone()
    }

    /// Configured stall threshold in milliseconds.
    #[inline]
    pub fn timeout_ms(&self) -> u64 {
        self.inner.timeout_ms
    }

    /// Record that a test failed or hung so `--fail-fast` skips remaining tests.
    #[inline]
    pub fn mark_fail_fast(&self) {
        self.inner.fail_fast_tripped.store(true, Ordering::Release);
    }

    /// Returns true once any FAIL or HANG has triggered fail-fast mode.
    #[inline]
    pub fn is_fail_fast_tripped(&self) -> bool {
        self.inner.fail_fast_tripped.load(Ordering::Acquire)
    }

    /// Return the next 1-based global test execution index for live progress output.
    #[inline]
    pub fn next_test_index(&self) -> usize {
        self.inner.test_counter.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// Shut down the background watchdog thread cleanly.
    pub fn shutdown(&self) {
        self.inner.stop.store(true, Ordering::Release);
        if let Some(t) = self.inner.thread.lock().take() {
            let _ = t.join();
        }
    }
}

fn watchdog_loop(inner: Arc<WatchdogInner>) {
    let poll = Duration::from_millis(50);
    while !inner.stop.load(Ordering::Acquire) {
        thread::sleep(poll);

        let hang_event: Option<(HangInfo, u64, Vec<TestResult>)> = {
            let mut st = inner.state.lock();
            if let Some(active) = st.active.as_mut() {
                let elapsed_ms = active.last_beat.elapsed().as_millis() as u64;
                if !active.triggered && elapsed_ms >= inner.timeout_ms {
                    active.triggered = true;
                    let total_ms = active.started_at.elapsed().as_millis() as u64;
                    let ts = SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    let info = HangInfo {
                        api: active.api.clone(),
                        test: active.test.clone(),
                        stage: active.stage.clone(),
                        frame: active.frame,
                        elapsed_ms,
                        watchdog_ms: inner.timeout_ms,
                        timestamp_unix_s: ts,
                    };
                    st.last_hang = Some(info.clone());
                    inner.hung_flag.store(true, Ordering::Release);
                    if inner.config.fail_fast {
                        inner.fail_fast_tripped.store(true, Ordering::Release);
                    }
                    Some((info, total_ms, st.completed_results.clone()))
                } else {
                    None
                }
            } else {
                None
            }
        };

        if let Some((info, total_ms, mut completed)) = hang_event {
            let mut stderr = std::io::stderr().lock();
            let _ = writeln!(
                stderr,
                "\n[SUITE-HANG] api={} test={} stage={} frame={} elapsed_ms={}",
                info.api, info.test, info.stage, info.frame, info.elapsed_ms
            );
            let _ = stderr.flush();
            drop(stderr);

            write_hang_dump(&inner.hang_dump_path, &info);

            if let Some(ref json_path) = inner.report_json_path {
                completed.push(TestResult::hang(
                    &info.api,
                    &info.test,
                    total_ms,
                    &info.stage,
                    info.frame,
                    info.elapsed_ms,
                ));
                let partial = SuiteReport::from_results(inner.config.clone(), completed, None);
                let _ = partial.write_json(json_path);
            }

            if inner.exit_on_hang {
                // Terminate immediately without running C/C++ `atexit` destructors (Mesa/Zink/LLVM),
                // which SIGSEGV when invoked from a background thread while the main thread is
                // blocked inside a GPU driver call.
                hard_exit(2);
            }
        }
    }
}

fn hard_exit(code: i32) -> ! {
    #[cfg(unix)]
    unsafe {
        extern "C" {
            fn _exit(status: i32) -> !;
        }
        _exit(code);
    }
    #[cfg(windows)]
    unsafe {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn TerminateProcess(h_process: *mut std::ffi::c_void, u_exit_code: u32) -> i32;
        }
        TerminateProcess(GetCurrentProcess(), code as u32);
        std::process::exit(code);
    }
    #[cfg(not(any(unix, windows)))]
    {
        std::process::exit(code);
    }
}

fn write_hang_dump(path: &str, info: &HangInfo) {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    if let Ok(body) = serde_json::to_string_pretty(info) {
        let _ = fs::write(path, body);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watchdog_detects_stall_without_exiting() {
        let tmp = std::env::temp_dir().join("helios_gpu_suite_wd_test.json");
        let cfg = SuiteConfig {
            watchdog_ms: 120,
            json_path: Some(tmp.to_string_lossy().into_owned()),
            ..SuiteConfig::default()
        };

        let wd = WatchdogHandle::new(cfg, false);
        let guard = wd.start_test("vk", "stall_unit_test");
        guard.beat("present", 42);
        thread::sleep(Duration::from_millis(260));
        assert!(guard.is_hung());
        let info = wd.last_hang().expect("hang info recorded");
        assert_eq!(info.api, "vk");
        assert_eq!(info.test, "stall_unit_test");
        assert_eq!(info.stage, "present");
        assert_eq!(info.frame, 42);
        drop(guard);
        wd.shutdown();

        let _ = fs::remove_file(&tmp);
        let _ = fs::remove_file(format!("{}.hang.json", tmp.to_string_lossy()));
    }
}

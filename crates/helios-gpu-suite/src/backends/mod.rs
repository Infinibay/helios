//! GPU API backend registry and shared test-runner harness.

pub mod dx10;
pub mod dx11;
pub mod dx12;
pub mod opengl;
pub mod vulkan;

use crate::report::{SuiteConfig, TestMetrics, TestResult};
use crate::watchdog::WatchdogHandle;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;

/// Descriptor for a single named GPU test case.
pub struct TestCase {
    pub api: &'static str,
    pub name: &'static str,
}

/// Trait implemented optionally by structured backend runners.
pub trait BackendRunner {
    fn api_name(&self) -> &'static str;
    fn run_tests(&self, cfg: &SuiteConfig, wd: &WatchdogHandle) -> Vec<TestResult>;
}

/// Outcome returned by a test closure passed to [`run_case`].
pub enum CaseOutcome {
    Pass(TestMetrics),
    Fail { error: String, metrics: TestMetrics },
    Skip(String),
}

/// Execute a single test case if it matches `cfg.matches_test(name)`, automatically
/// wrapping it with watchdog monitoring, wall-clock timing, panic catching, and live logging.
pub fn run_case<F>(
    api: &str,
    name: &str,
    cfg: &SuiteConfig,
    wd: &WatchdogHandle,
    f: F,
) -> Option<TestResult>
where
    F: FnOnce(&SuiteConfig, &WatchdogHandle) -> CaseOutcome,
{
    if !cfg.matches_test(name) {
        return None;
    }

    eprintln!("[SUITE] >>> {api}::{name}");
    let _guard = wd.start_test(api, name);
    let started = Instant::now();

    let result = match catch_unwind(AssertUnwindSafe(|| f(cfg, wd))) {
        Ok(CaseOutcome::Pass(metrics)) => {
            let ms = started.elapsed().as_millis() as u64;
            if let Some(h) = wd.last_hang() {
                TestResult::hang(api, name, ms, h.stage, h.frame, h.elapsed_ms)
            } else {
                TestResult::pass(api, name, ms, metrics)
            }
        }
        Ok(CaseOutcome::Fail { error, metrics }) => {
            let ms = started.elapsed().as_millis() as u64;
            TestResult::fail(api, name, ms, error, metrics)
        }
        Ok(CaseOutcome::Skip(reason)) => TestResult::skip(api, name, reason),
        Err(payload) => {
            let ms = started.elapsed().as_millis() as u64;
            let msg = if let Some(s) = payload.downcast_ref::<&str>() {
                format!("panic: {s}")
            } else if let Some(s) = payload.downcast_ref::<String>() {
                format!("panic: {s}")
            } else {
                "panic: unknown payload".to_string()
            };
            TestResult::fail(api, name, ms, msg, TestMetrics::default())
        }
    };

    eprintln!(
        "[SUITE] <<< {api}::{name} -> {} ({} ms){}",
        result.status,
        result.duration_ms,
        result
            .error
            .as_deref()
            .map(|e| format!(" | {e}"))
            .unwrap_or_default()
    );

    Some(result)
}

/// Dispatch all backends enabled by `cfg.api`, recording partial results to the watchdog
/// after each backend completes.
pub fn run_selected_backends(cfg: &SuiteConfig, wd: &WatchdogHandle) -> Vec<TestResult> {
    let mut all = Vec::new();

    type RunnerFn = fn(&SuiteConfig, &WatchdogHandle) -> Vec<TestResult>;
    let backends: &[(&str, RunnerFn)] = &[
        ("vk", vulkan::run_tests),
        ("dx11", dx11::run_tests),
        ("dx10", dx10::run_tests),
        ("dx12", dx12::run_tests),
        ("gl", opengl::run_tests),
    ];

    for &(api, runner) in backends {
        if !cfg.api.includes(api) {
            continue;
        }
        let mut results = runner(cfg, wd);
        all.append(&mut results);
        wd.record_completed(&all);
    }

    all
}

//! GPU API backend registry and shared test-runner harness.

pub mod dx10;
pub mod dx11;
pub mod dx12;
pub mod multiproc;
pub mod opengl;
pub mod vulkan;

use crate::report::{SuiteConfig, TestMetrics, TestResult, TestStatus};
use crate::watchdog::WatchdogHandle;
use std::io::Write;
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
    if cfg.fail_fast && wd.is_fail_fast_tripped() {
        return None;
    }
    if !cfg.matches_test(name) {
        return None;
    }

    let idx = wd.next_test_index();
    {
        let mut err = std::io::stderr().lock();
        let _ = write!(err, "[SUITE] ({idx}) {api}::{name} ...");
        let _ = err.flush();
    }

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

    if cfg.fail_fast && matches!(result.status, TestStatus::Fail | TestStatus::Hang) {
        wd.mark_fail_fast();
    }

    {
        let mut err = std::io::stderr().lock();
        let _ = writeln!(
            err,
            " -> {} ({} ms){}",
            result.status,
            result.duration_ms,
            result
                .error
                .as_deref()
                .map(|e| format!(" | {e}"))
                .unwrap_or_default()
        );
        let _ = err.flush();
    }

    Some(result)
}

/// Dispatch all backends enabled by `cfg.api`, repeating `cfg.repeat` times and honoring
/// `--fail-fast`, while recording partial results to the watchdog after each backend completes.
pub fn run_selected_backends(cfg: &SuiteConfig, wd: &WatchdogHandle) -> Vec<TestResult> {
    let mut all = Vec::new();

    type RunnerFn = fn(&SuiteConfig, &WatchdogHandle) -> Vec<TestResult>;
    let backends: &[(&str, RunnerFn)] = &[
        ("vk", vulkan::run_tests),
        ("dx10", dx10::run_tests),
        ("dx11", dx11::run_tests),
        ("dx12", dx12::run_tests),
        ("gl", opengl::run_tests),
        ("mp", multiproc::run_tests),
    ];

    let repeats = cfg.repeat.max(1);
    for iter in 0..repeats {
        if cfg.fail_fast && wd.is_fail_fast_tripped() {
            break;
        }
        if repeats > 1 {
            eprintln!("[SUITE] === Repeat {}/{repeats} ===", iter + 1);
        }

        for &(api, runner) in backends {
            if cfg.fail_fast && wd.is_fail_fast_tripped() {
                break;
            }
            if !cfg.api.includes(api) {
                continue;
            }
            let mut results = runner(cfg, wd);
            if cfg.fail_fast
                && results
                    .iter()
                    .any(|r| matches!(r.status, TestStatus::Fail | TestStatus::Hang))
            {
                wd.mark_fail_fast();
            }
            if repeats > 1 {
                let tag = format!("iter {}/{repeats}", iter + 1);
                for r in &mut results {
                    if r.metrics.notes.is_empty() {
                        r.metrics.notes = tag.clone();
                    } else {
                        r.metrics.notes = format!("{} [{tag}]", r.metrics.notes);
                    }
                }
            }
            all.append(&mut results);
            wd.record_completed(&all);
        }
    }

    all
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report::CategoryFilter;

    #[test]
    fn run_case_honors_category_filter_and_fail_fast() {
        let cfg = SuiteConfig {
            category: CategoryFilter::Sync,
            fail_fast: true,
            ..SuiteConfig::default()
        };
        let wd = WatchdogHandle::new(cfg.clone(), false);

        // Filtered out by category.
        let skipped = run_case("vk", "vk_mem_buffer_4kb", &cfg, &wd, |_, _| {
            CaseOutcome::Pass(TestMetrics::default())
        });
        assert!(skipped.is_none());

        // Matching category passes.
        let passed = run_case("vk", "vk_sync_fence_basic", &cfg, &wd, |_, _| {
            CaseOutcome::Pass(TestMetrics::default())
        })
        .expect("should run");
        assert_eq!(passed.status, TestStatus::Pass);
        assert_eq!(passed.category, "sync");
        assert!(!wd.is_fail_fast_tripped());

        // First failure trips fail-fast.
        let failed = run_case("vk", "vk_sync_fence_fail", &cfg, &wd, |_, _| {
            CaseOutcome::Fail {
                error: "synthetic failure".to_string(),
                metrics: TestMetrics::default(),
            }
        })
        .expect("should run");
        assert_eq!(failed.status, TestStatus::Fail);
        assert!(wd.is_fail_fast_tripped());

        // Subsequent test is short-circuited by fail-fast.
        let blocked = run_case("vk", "vk_sync_fence_after", &cfg, &wd, |_, _| {
            panic!("should never execute after fail-fast")
        });
        assert!(blocked.is_none());

        wd.shutdown();
    }
}

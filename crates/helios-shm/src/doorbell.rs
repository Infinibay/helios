//! Adaptive spin-then-sleep Dekker doorbell primitives (`FUTEX` on Linux, portable backoff elsewhere).
//!
//! Uses **single-variable** `FUTEX_WAIT` / `FUTEX_WAKE` directly on `cons_state` (or `prod_state`)
//! per Spec 02 §6.1–§6.2, closing the two-variable futex lost-wakeup race.

use crate::layout::{
    CONS_STATE_POLLING, CONS_STATE_SLEEPING, DEFAULT_SPIN_BUDGET_NS, DOORBELL_MODE_EVENTFD,
    DOORBELL_MODE_FUTEX, DOORBELL_MODE_IVSHMEM_MSIX, DOORBELL_MODE_SPIN_POLL, PROD_STATE_ACTIVE,
    PROD_STATE_WAITING_FOR_SPACE,
};
use core::sync::atomic::{self, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoorbellMode {
    SpinPoll,
    EventFd,
    IvshmemMsix,
    Futex,
}

impl DoorbellMode {
    pub fn from_raw(raw: u32) -> Self {
        match raw {
            DOORBELL_MODE_EVENTFD => Self::EventFd,
            DOORBELL_MODE_IVSHMEM_MSIX => Self::IvshmemMsix,
            DOORBELL_MODE_FUTEX => Self::Futex,
            _ => Self::SpinPoll,
        }
    }

    pub fn as_raw(self) -> u32 {
        match self {
            Self::SpinPoll => DOORBELL_MODE_SPIN_POLL,
            Self::EventFd => DOORBELL_MODE_EVENTFD,
            Self::IvshmemMsix => DOORBELL_MODE_IVSHMEM_MSIX,
            Self::Futex => DOORBELL_MODE_FUTEX,
        }
    }
}

/// Optional external kicker (e.g., `eventfd` write or companion 1-byte control-socket kick for `ivshmem-plain`).
pub trait DoorbellKicker: Send + Sync {
    fn kick(&self, queue_id: u32);
    fn wait_kick(&self, queue_id: u32, timeout: Duration);
}

#[derive(Clone, Copy, Debug)]
pub struct DoorbellConfig {
    pub mode: DoorbellMode,
    pub spin_budget_ns: u64,
    pub yield_iters: u32,
    pub max_poll_sleep_us: u64,
}

impl Default for DoorbellConfig {
    fn default() -> Self {
        Self {
            // C4 fix: Default to cross-VM safe adaptive SpinPoll (bounded 50 us..1 ms backoff
            // or companion DoorbellKicker). Futex is opt-in for same-kernel local processes only.
            mode: DoorbellMode::SpinPoll,
            spin_budget_ns: DEFAULT_SPIN_BUDGET_NS,
            yield_iters: 16,
            max_poll_sleep_us: 1_000,
        }
    }
}

/// Linux single-variable `FUTEX_WAIT` (shared across processes via SHM, so NOT `FUTEX_PRIVATE_FLAG`).
#[cfg(target_os = "linux")]
#[inline]
pub fn futex_wait(word: &AtomicU32, expected: u32, timeout: Option<Duration>) {
    let ts = timeout.map(|d| libc::timespec {
        tv_sec: d.as_secs() as libc::time_t,
        tv_nsec: d.subsec_nanos() as libc::c_long,
    });
    let ts_ptr = ts
        .as_ref()
        .map_or(core::ptr::null(), |t| t as *const libc::timespec);
    // SAFETY: `word` is a valid, 4-byte-aligned `AtomicU32` residing in mapped memory,
    // and `ts_ptr` is either null or points to a valid `libc::timespec` on the stack.
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word as *const AtomicU32 as *const u32,
            libc::FUTEX_WAIT,
            expected,
            ts_ptr,
            core::ptr::null::<u32>(),
            0u32,
        );
    }
}

/// Linux `FUTEX_WAKE` on a shared-memory `AtomicU32`.
#[cfg(target_os = "linux")]
#[inline]
pub fn futex_wake(word: &AtomicU32, count: i32) {
    // SAFETY: `word` is a valid, 4-byte-aligned `AtomicU32` residing in mapped memory.
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word as *const AtomicU32 as *const u32,
            libc::FUTEX_WAKE,
            count,
            core::ptr::null::<libc::timespec>(),
            core::ptr::null::<u32>(),
            0u32,
        );
    }
}

#[cfg(not(target_os = "linux"))]
#[inline]
pub fn futex_wait(_word: &AtomicU32, _expected: u32, timeout: Option<Duration>) {
    std::thread::sleep(timeout.unwrap_or(Duration::from_micros(200)));
}

#[cfg(not(target_os = "linux"))]
#[inline]
pub fn futex_wake(_word: &AtomicU32, _count: i32) {}

/// Producer-side Dekker wakeup after publishing `head.store(new_head, Ordering::Release)`.
#[inline]
pub fn notify_consumer_if_sleeping(
    cons_state: &AtomicU32,
    kick_counter: &AtomicU64,
    mode: DoorbellMode,
    queue_id: u32,
    kicker: Option<&dyn DoorbellKicker>,
) {
    // Pairs with consumer's SeqCst store(SLEEPING) + SeqCst load(head).
    atomic::fence(Ordering::SeqCst);
    if cons_state.load(Ordering::Acquire) == CONS_STATE_SLEEPING {
        kick_counter.fetch_add(1, Ordering::Relaxed);
        match mode {
            DoorbellMode::Futex => {
                // Transition SLEEPING -> POLLING BEFORE FUTEX_WAKE so a racing consumer
                // entering FUTEX_WAIT(&cons_state, SLEEPING) receives EAGAIN immediately.
                let _ = cons_state.compare_exchange(
                    CONS_STATE_SLEEPING,
                    CONS_STATE_POLLING,
                    Ordering::Release,
                    Ordering::Relaxed,
                );
                futex_wake(cons_state, 1);
            }
            DoorbellMode::EventFd | DoorbellMode::IvshmemMsix | DoorbellMode::SpinPoll => {
                if let Some(k) = kicker {
                    k.kick(queue_id);
                }
            }
        }
    }
}

/// Consumer-side adaptive spin-then-sleep wait until `head != local_tail` or `deadline` expires.
/// Returns `true` if data is available (`head != local_tail`), `false` on timeout.
pub fn wait_for_data(
    head: &AtomicU64,
    local_tail: u64,
    cons_state: &AtomicU32,
    cfg: &DoorbellConfig,
    queue_id: u32,
    kicker: Option<&dyn DoorbellKicker>,
    timeout: Option<Duration>,
) -> bool {
    let start = Instant::now();
    let overall_deadline = timeout.and_then(|t| start.checked_add(t));

    // Phase 1: Hot spin (< 2 us latency, zero syscalls)
    if cfg.spin_budget_ns > 0 {
        let spin_dur = Duration::from_nanos(cfg.spin_budget_ns);
        let spin_until = match (start.checked_add(spin_dur), overall_deadline) {
            (Some(s), Some(dl)) => Some(s.min(dl)),
            (Some(s), None) => Some(s),
            (None, dl) => dl,
        };
        loop {
            if head.load(Ordering::Acquire) != local_tail {
                return true;
            }
            if spin_until.is_some_and(|su| Instant::now() >= su) {
                break;
            }
            core::hint::spin_loop();
        }
    }

    // Phase 2: Short yield burst
    for _ in 0..cfg.yield_iters {
        if head.load(Ordering::Acquire) != local_tail {
            return true;
        }
        if overall_deadline.is_some_and(|dl| Instant::now() >= dl) {
            return false;
        }
        std::thread::yield_now();
    }

    // Phase 3: Dekker-safe sleep loop (0.0% idle CPU)
    let mut backoff_us = 50u64;
    loop {
        if let Some(dl) = overall_deadline {
            if Instant::now() >= dl {
                cons_state.store(CONS_STATE_POLLING, Ordering::Release);
                crate::wc_store_fence();
                return head.load(Ordering::Acquire) != local_tail;
            }
        }

        cons_state.store(CONS_STATE_SLEEPING, Ordering::SeqCst);
        // Critical Dekker re-check closing the lost-wakeup window
        if head.load(Ordering::SeqCst) != local_tail {
            cons_state.store(CONS_STATE_POLLING, Ordering::Release);
            crate::wc_store_fence();
            return true;
        }

        let remaining = overall_deadline.map(|dl| dl.saturating_duration_since(Instant::now()));
        match cfg.mode {
            DoorbellMode::Futex => {
                futex_wait(cons_state, CONS_STATE_SLEEPING, remaining);
            }
            DoorbellMode::EventFd | DoorbellMode::IvshmemMsix => {
                if let Some(k) = kicker {
                    k.wait_kick(
                        queue_id,
                        remaining.unwrap_or(Duration::from_millis(5)),
                    );
                } else {
                    let sleep_for = Duration::from_micros(backoff_us);
                    std::thread::sleep(remaining.map_or(sleep_for, |r| r.min(sleep_for)));
                    backoff_us = (backoff_us * 2).min(cfg.max_poll_sleep_us);
                }
            }
            DoorbellMode::SpinPoll => {
                if let Some(k) = kicker {
                    k.wait_kick(
                        queue_id,
                        remaining.unwrap_or(Duration::from_millis(5)),
                    );
                } else {
                    let sleep_for = Duration::from_micros(backoff_us);
                    std::thread::sleep(remaining.map_or(sleep_for, |r| r.min(sleep_for)));
                    backoff_us = (backoff_us * 2).min(cfg.max_poll_sleep_us);
                }
            }
        }

        cons_state.store(CONS_STATE_POLLING, Ordering::Release);
        crate::wc_store_fence();
        if head.load(Ordering::Acquire) != local_tail {
            return true;
        }
    }
}

/// Consumer-side symmetric Dekker wake when space is reclaimed and producer is waiting.
#[inline]
pub fn notify_producer_if_waiting(
    prod_state: &AtomicU32,
    mode: DoorbellMode,
    queue_id: u32,
    kicker: Option<&dyn DoorbellKicker>,
) {
    atomic::fence(Ordering::SeqCst);
    if prod_state.load(Ordering::Acquire) == PROD_STATE_WAITING_FOR_SPACE {
        match mode {
            DoorbellMode::Futex => {
                let _ = prod_state.compare_exchange(
                    PROD_STATE_WAITING_FOR_SPACE,
                    PROD_STATE_ACTIVE,
                    Ordering::Release,
                    Ordering::Relaxed,
                );
                futex_wake(prod_state, 1);
            }
            DoorbellMode::EventFd | DoorbellMode::IvshmemMsix | DoorbellMode::SpinPoll => {
                if let Some(k) = kicker {
                    k.kick(queue_id);
                }
            }
        }
    }
}

/// Producer-side symmetric Dekker wait when the ring is temporarily full.
/// Returns `true` when `capacity - local_head.wrapping_sub(tail) >= needed`, `false` on timeout.
#[allow(clippy::too_many_arguments)]
pub fn wait_for_space(
    tail: &AtomicU64,
    local_head: u64,
    capacity: u64,
    needed: u64,
    prod_state: &AtomicU32,
    cfg: &DoorbellConfig,
    queue_id: u32,
    kicker: Option<&dyn DoorbellKicker>,
    timeout: Option<Duration>,
) -> bool {
    let start = Instant::now();
    let overall_deadline = timeout.and_then(|t| start.checked_add(t));

    let has_space = |obs_tail: u64| -> bool {
        let used = local_head.wrapping_sub(obs_tail);
        used <= capacity && (capacity - used) >= needed
    };

    // Short hot spin first
    if cfg.spin_budget_ns > 0 {
        let spin_dur = Duration::from_nanos(cfg.spin_budget_ns);
        let spin_until = match (start.checked_add(spin_dur), overall_deadline) {
            (Some(s), Some(dl)) => Some(s.min(dl)),
            (Some(s), None) => Some(s),
            (None, dl) => dl,
        };
        loop {
            if has_space(tail.load(Ordering::Acquire)) {
                return true;
            }
            if spin_until.is_some_and(|su| Instant::now() >= su) {
                break;
            }
            core::hint::spin_loop();
        }
    }

    let mut backoff_us = 50u64;
    loop {
        if let Some(dl) = overall_deadline {
            if Instant::now() >= dl {
                prod_state.store(PROD_STATE_ACTIVE, Ordering::Release);
                crate::wc_store_fence();
                return has_space(tail.load(Ordering::Acquire));
            }
        }

        prod_state.store(PROD_STATE_WAITING_FOR_SPACE, Ordering::SeqCst);
        if has_space(tail.load(Ordering::SeqCst)) {
            prod_state.store(PROD_STATE_ACTIVE, Ordering::Release);
            crate::wc_store_fence();
            return true;
        }

        let remaining = overall_deadline.map(|dl| dl.saturating_duration_since(Instant::now()));
        let capped = remaining.map_or(Duration::from_millis(1), |r| r.min(Duration::from_millis(1)));
        match cfg.mode {
            DoorbellMode::Futex => {
                futex_wait(prod_state, PROD_STATE_WAITING_FOR_SPACE, Some(capped));
            }
            DoorbellMode::EventFd | DoorbellMode::IvshmemMsix => {
                if let Some(k) = kicker {
                    k.wait_kick(queue_id, capped);
                } else {
                    std::thread::sleep(Duration::from_micros(backoff_us).min(capped));
                    backoff_us = (backoff_us * 2).min(1_000);
                }
            }
            DoorbellMode::SpinPoll => {
                std::thread::sleep(Duration::from_micros(backoff_us).min(capped));
                backoff_us = (backoff_us * 2).min(1_000);
            }
        }

        prod_state.store(PROD_STATE_ACTIVE, Ordering::Release);
        crate::wc_store_fence();
        if has_space(tail.load(Ordering::Acquire)) {
            return true;
        }
    }
}

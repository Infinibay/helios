//! Adaptive spin-then-sleep Dekker doorbell primitives (`FUTEX` on Linux, high-resolution
//! waitable timers on Windows 10 1803+/11, portable backoff elsewhere).
//!
//! Uses **single-variable** `FUTEX_WAIT` / `FUTEX_WAKE` directly on `cons_state` (or `prod_state`)
//! per Spec 02 §6.1–§6.2, closing the two-variable futex lost-wakeup race.

#[cfg(not(target_os = "windows"))]
use crate::layout::DEFAULT_SPIN_BUDGET_NS;
use crate::layout::{
    CONS_STATE_POLLING, CONS_STATE_SLEEPING, DOORBELL_MODE_EVENTFD, DOORBELL_MODE_FUTEX,
    DOORBELL_MODE_IVSHMEM_MSIX, DOORBELL_MODE_SPIN_POLL, PROD_STATE_ACTIVE,
    PROD_STATE_WAITING_FOR_SPACE, WINDOWS_DEFAULT_SPIN_BUDGET_NS,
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

/// Converts a positive [`Duration`] to a negative Win32 `SetWaitableTimer` relative due time
/// in 100-nanosecond ticks (clamped to `[-i64::MAX, -1]`).
#[cfg(any(target_os = "windows", test))]
#[inline]
pub(crate) fn duration_to_win32_relative_due_time(dur: Duration) -> i64 {
    let ticks_100ns = dur.as_nanos().div_ceil(100).clamp(1, i64::MAX as u128) as i64;
    -ticks_100ns
}

/// Computes the effective spin budget for a guest SHM session given the host-advertised value.
///
/// On Windows in [`DoorbellMode::SpinPoll`], enforces a [`WINDOWS_DEFAULT_SPIN_BUDGET_NS`] (2 ms)
/// floor whenever spinning is enabled (`advertised_ns > 0`), preventing active sub-millisecond
/// SHM RPC bursts from falling into OS timer waits on every >50 us GPU call.
#[inline]
pub(crate) fn effective_spin_budget_ns(
    mode: DoorbellMode,
    advertised_ns: u64,
    is_windows: bool,
) -> u64 {
    if is_windows && mode == DoorbellMode::SpinPoll && advertised_ns > 0 {
        advertised_ns.max(WINDOWS_DEFAULT_SPIN_BUDGET_NS)
    } else {
        advertised_ns
    }
}

#[cfg(target_os = "windows")]
mod win_timer {
    use super::duration_to_win32_relative_due_time;
    use core::ffi::c_void;
    use std::time::Duration;

    const CREATE_WAITABLE_TIMER_HIGH_RESOLUTION: u32 = 0x0000_0002;
    const TIMER_ALL_ACCESS: u32 = 0x001F_0003;
    const INFINITE: u32 = 0xFFFF_FFFF;
    const WAIT_OBJECT_0: u32 = 0x0000_0000;

    #[link(name = "kernel32")]
    extern "system" {
        fn CreateWaitableTimerExW(
            lp_timer_attributes: *const c_void,
            lp_timer_name: *const u16,
            dw_flags: u32,
            dw_desired_access: u32,
        ) -> isize;
        fn SetWaitableTimer(
            h_timer: isize,
            lp_due_time: *const i64,
            l_period: i32,
            pfn_completion_routine: *const c_void,
            lp_arg_to_completion_routine: *const c_void,
            f_resume: i32,
        ) -> i32;
        fn WaitForSingleObject(h_handle: isize, dw_milliseconds: u32) -> u32;
        fn CloseHandle(h_object: isize) -> i32;
    }

    struct ThreadHighResTimer {
        handle: isize,
    }

    impl ThreadHighResTimer {
        fn new() -> Self {
            // SAFETY: Null attributes and name create an unnamed auto-reset high-resolution
            // waitable timer; returns 0 (NULL) on Windows versions prior to 10 1803.
            let handle = unsafe {
                CreateWaitableTimerExW(
                    core::ptr::null(),
                    core::ptr::null(),
                    CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                    TIMER_ALL_ACCESS,
                )
            };
            Self { handle }
        }
    }

    impl Drop for ThreadHighResTimer {
        fn drop(&mut self) {
            if self.handle != 0 {
                // SAFETY: `self.handle` was returned by `CreateWaitableTimerExW` and is owned here.
                unsafe {
                    let _ = CloseHandle(self.handle);
                }
            }
        }
    }

    thread_local! {
        static HIGH_RES_TIMER: ThreadHighResTimer = ThreadHighResTimer::new();
    }

    pub(super) fn sleep_high_res_win32(dur: Duration) {
        let due_time = duration_to_win32_relative_due_time(dur);
        let waited = HIGH_RES_TIMER
            .try_with(|timer| {
                if timer.handle == 0 {
                    return false;
                }
                // SAFETY: `timer.handle` is a valid auto-reset waitable timer handle owned by
                // this thread, and `due_time` points to a valid stack `i64`.
                let armed = unsafe {
                    SetWaitableTimer(
                        timer.handle,
                        &due_time,
                        0,
                        core::ptr::null(),
                        core::ptr::null(),
                        0,
                    )
                };
                if armed == 0 {
                    return false;
                }
                // SAFETY: `timer.handle` was just armed above.
                let rc = unsafe { WaitForSingleObject(timer.handle, INFINITE) };
                rc == WAIT_OBJECT_0
            })
            .unwrap_or(false);

        if !waited {
            std::thread::sleep(dur);
        }
    }
}

/// Sleeps for `dur` using a high-resolution timer where available.
///
/// On Windows 10 1803+/11, `std::thread::sleep` quantizes to the default 64 Hz system tick
/// (~15.625 ms). This helper uses a per-thread cached `CreateWaitableTimerExW` handle with
/// `CREATE_WAITABLE_TIMER_HIGH_RESOLUTION` (zero per-wait kernel object creation, RAII cleanup
/// on thread exit) and falls back cleanly to `std::thread::sleep` on older Windows versions or
/// during thread-local teardown. On Unix/Linux, delegates to `std::thread::sleep` (hrtimers).
#[inline]
pub fn sleep_high_res(dur: Duration) {
    if dur.is_zero() {
        return;
    }
    #[cfg(target_os = "windows")]
    {
        win_timer::sleep_high_res_win32(dur);
    }
    #[cfg(not(target_os = "windows"))]
    {
        std::thread::sleep(dur);
    }
}

#[inline]
fn initial_poll_backoff_us(max_poll_sleep_us: u64) -> u64 {
    #[cfg(target_os = "windows")]
    let base = 250u64;
    #[cfg(not(target_os = "windows"))]
    let base = 50u64;
    base.min(max_poll_sleep_us.max(1))
}

impl Default for DoorbellConfig {
    fn default() -> Self {
        #[cfg(target_os = "windows")]
        let (spin_budget_ns, yield_iters) = (WINDOWS_DEFAULT_SPIN_BUDGET_NS, 32);
        #[cfg(not(target_os = "windows"))]
        let (spin_budget_ns, yield_iters) = (DEFAULT_SPIN_BUDGET_NS, 16);

        Self {
            // C4 fix: Default to cross-VM safe adaptive SpinPoll (bounded sub-ms..1 ms backoff
            // or companion DoorbellKicker). Futex is opt-in for same-kernel local processes only.
            mode: DoorbellMode::SpinPoll,
            spin_budget_ns,
            yield_iters,
            max_poll_sleep_us: 1_000,
        }
    }
}

/// Computes the activity-aware host `DoorbellConfig` for cross-VM `SpinPoll` queues.
///
/// While a host queue has received packets recently (`active == true`), expands the hot spin
/// budget to 200 µs and caps backoff sleep at 100 µs to slash inter-packet wakeup latency on
/// multi-queue 3D bursts. Once idle past [`DoorbellConfig::HOST_ACTIVE_IDLE_DECAY`], decays
/// back to `base` (50 µs spin / 1 ms max poll sleep) so idle queues sit at ~0% host CPU.
#[inline]
pub(crate) fn adaptive_host_doorbell_config(
    base: DoorbellConfig,
    active: bool,
    is_windows: bool,
) -> DoorbellConfig {
    if !active || is_windows || base.mode != DoorbellMode::SpinPoll || base.spin_budget_ns == 0 {
        return base;
    }
    DoorbellConfig {
        spin_budget_ns: base
            .spin_budget_ns
            .max(DoorbellConfig::HOST_ACTIVE_SPIN_BUDGET_NS),
        max_poll_sleep_us: base
            .max_poll_sleep_us
            .min(DoorbellConfig::HOST_ACTIVE_MAX_POLL_SLEEP_US),
        ..base
    }
}

impl DoorbellConfig {
    /// Host `SpinPoll` hot-spin budget while a queue has recently observed packets (200 µs).
    pub const HOST_ACTIVE_SPIN_BUDGET_NS: u64 = 200_000;
    /// Host `SpinPoll` maximum backoff sleep while a queue is actively handling bursts (100 µs).
    pub const HOST_ACTIVE_MAX_POLL_SLEEP_US: u64 = 100;
    /// Idle window after the last packet before decaying back to low-CPU idle polling (50 ms).
    pub const HOST_ACTIVE_IDLE_DECAY: Duration = Duration::from_millis(50);

    /// Constructs a guest-side [`DoorbellConfig`] from superblock-advertised parameters.
    pub fn for_guest_session(mode: DoorbellMode, host_spin_budget_ns: u64) -> Self {
        Self {
            mode,
            spin_budget_ns: effective_spin_budget_ns(
                mode,
                host_spin_budget_ns,
                cfg!(target_os = "windows"),
            ),
            ..Self::default()
        }
    }

    /// Returns an activity-adapted host [`DoorbellConfig`] for a queue worker thread.
    #[inline]
    pub fn for_host_activity(base: Self, active: bool) -> Self {
        adaptive_host_doorbell_config(base, active, cfg!(target_os = "windows"))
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
    sleep_high_res(timeout.unwrap_or(Duration::from_micros(200)));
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
    // Fast path: in cross-VM `SpinPoll` without an external interrupt kicker, the consumer polls
    // `head` directly after its spin/sleep cadence — skip the expensive `SeqCst` fence and
    // cross-cacheline `cons_state` load completely!
    if mode != DoorbellMode::Futex && kicker.is_none() {
        return;
    }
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
        let mut iter = 0u32;
        loop {
            if head.load(Ordering::Acquire) != local_tail {
                return true;
            }
            if (iter & 15) == 15 && spin_until.is_some_and(|su| Instant::now() >= su) {
                break;
            }
            iter = iter.wrapping_add(1);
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
    let max_sleep_us = cfg.max_poll_sleep_us.max(1);
    let mut backoff_us = initial_poll_backoff_us(max_sleep_us);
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
            DoorbellMode::EventFd | DoorbellMode::IvshmemMsix | DoorbellMode::SpinPoll => {
                if let Some(k) = kicker {
                    k.wait_kick(queue_id, remaining.unwrap_or(Duration::from_millis(5)));
                } else {
                    let sleep_for = Duration::from_micros(backoff_us);
                    sleep_high_res(remaining.map_or(sleep_for, |r| r.min(sleep_for)));
                    backoff_us = (backoff_us.saturating_mul(2)).min(max_sleep_us);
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
    // Fast path: skip `SeqCst` fence + `prod_state` load when no futex/kicker wakeup exists.
    if mode != DoorbellMode::Futex && kicker.is_none() {
        return;
    }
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

    // Phase 1: Hot spin first
    if cfg.spin_budget_ns > 0 {
        let spin_dur = Duration::from_nanos(cfg.spin_budget_ns);
        let spin_until = match (start.checked_add(spin_dur), overall_deadline) {
            (Some(s), Some(dl)) => Some(s.min(dl)),
            (Some(s), None) => Some(s),
            (None, dl) => dl,
        };
        let mut iter = 0u32;
        loop {
            if has_space(tail.load(Ordering::Acquire)) {
                return true;
            }
            if (iter & 15) == 15 && spin_until.is_some_and(|su| Instant::now() >= su) {
                break;
            }
            iter = iter.wrapping_add(1);
            core::hint::spin_loop();
        }
    }

    // Phase 2: Short yield burst
    for _ in 0..cfg.yield_iters {
        if has_space(tail.load(Ordering::Acquire)) {
            return true;
        }
        if overall_deadline.is_some_and(|dl| Instant::now() >= dl) {
            return false;
        }
        std::thread::yield_now();
    }

    let max_sleep_us = cfg.max_poll_sleep_us.clamp(1, 1_000);
    let mut backoff_us = initial_poll_backoff_us(max_sleep_us);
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
        let capped = remaining.map_or(Duration::from_millis(1), |r| {
            r.min(Duration::from_millis(1))
        });
        match cfg.mode {
            DoorbellMode::Futex => {
                futex_wait(prod_state, PROD_STATE_WAITING_FOR_SPACE, Some(capped));
            }
            DoorbellMode::EventFd | DoorbellMode::IvshmemMsix | DoorbellMode::SpinPoll => {
                if let Some(k) = kicker {
                    k.wait_kick(queue_id, capped);
                } else {
                    sleep_high_res(Duration::from_micros(backoff_us).min(capped));
                    backoff_us = (backoff_us.saturating_mul(2)).min(max_sleep_us);
                }
            }
        }

        prod_state.store(PROD_STATE_ACTIVE, Ordering::Release);
        crate::wc_store_fence();
        if has_space(tail.load(Ordering::Acquire)) {
            return true;
        }
    }
}

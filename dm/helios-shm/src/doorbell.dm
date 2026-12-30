# Helios SHM — Adaptive Spin-Poll & Cross-Process Futex Doorbell (`no_alloc`)
# Owns:    DoorbellMode, DoorbellConfig, WC store fences, Linux futex wait/wake primitives
# Flow:    ring.dm & region.dm -> doorbell -> CPU pause / futex syscall
# Failure: bounded spin budgets fall back safely to futex/sleep without spinning forever
# Debug:   HELIOS_DEBUG=shm (verified by tests/session_doorbell_test.dm)

module HeliosShmDoorbell
no_alloc

import constants as c
import layout as layout
import std.core.cpu as cpu
import std.sync.thread as thread

# ============================================================================
# 1. Linux Futex Syscall FFI & Write-Combining Store Fence
# ============================================================================

#[cfg(os = "linux")]
#[repr(C)]
struct Timespec
  tv_sec: Int64
  tv_nsec: Int64
end

#[cfg(all(os = "linux", arch = "x86_64"))]
const SYS_FUTEX: Int64 = 202
#[cfg(all(os = "linux", arch = "aarch64"))]
const SYS_FUTEX: Int64 = 98
#[cfg(all(os = "linux", arch = "riscv64"))]
const SYS_FUTEX: Int64 = 98
#[cfg(all(os = "linux", not(any(arch = "x86_64", arch = "aarch64", arch = "riscv64"))))]
const SYS_FUTEX: Int64 = 202

# Shared across processes via SHM -> NOT FUTEX_PRIVATE_FLAG
const FUTEX_WAIT: Int32 = 0_i32
const FUTEX_WAKE: Int32 = 1_i32

#[cfg(os = "linux")]
extern_spec("libc")
  def shm_c_syscall_futex(
    num: Int64,
    uaddr: UInt64,
    op: Int32,
    val: UInt32,
    timeout: RawPtr,
    uaddr2: RawPtr,
    val3: UInt32
  ) -> Int64 as "syscall"
end

# Flushes x86 Write-Combining (WC) store buffers and orders prior stores before/after
# atomic cursor publish on PCIe `resource2_wc` mappings.
#[cfg(any(arch = "x86_64", arch = "x86"))]
pub def wc_store_fence
  trusted(reason: "sfence flushes x86 Write-Combining store buffers on PCIe BAR2 SHM mappings") do
    asm("sfence", clobbers: [:memory])
  end
end

#[cfg(not(any(arch = "x86_64", arch = "x86")))]
pub def wc_store_fence
  Atomic.fence_release()
end

# ============================================================================
# 2. Formally Verified Doorbell Timing, Spin Budget & Backoff Theorems
# ============================================================================

# Converts a positive nanosecond duration into negative Win32 `SetWaitableTimer` relative
# due time in 100-ns ticks (clamped to `[-Int64::MAX, -1]`, never 0, never overflows).
pub verified total def duration_ns_to_win32_relative_due_time(ns: UInt64) -> res: Int64
  ensures res <= -1 && res >= -9223372036854775807
  ensures (ns == 0_u64 ==> res == -1)
  ensures (ns >= 1_u64 && ns <= 100_u64 ==> res == -1)
  ensures (ns == 101_u64 ==> res == -2)
  ensures (ns == 250000_u64 ==> res == -2500)
  ensures (ns == 1000000_u64 ==> res == -10000)

  if ns == 0_u64
    return -1
  end
  # Overflow-safe ceil(ns / 100): ((ns - 1) / 100) + 1
  ticks_u64 = ((ns - 1_u64) / 100_u64) + 1_u64
  if ticks_u64 >= 9223372036854775807_u64
    -9223372036854775807
  else
    -(ticks_u64.to_i64_exact)
  end
end

# 128-bit nanosecond overload matching Rust `Duration::as_nanos()` (including `Duration::MAX`).
pub def duration_u128_ns_to_win32_relative_due_time(ns: UInt128) -> Int64
  return -1 if ns == 0_u128
  ticks = ((ns - 1_u128) / 100_u128) + 1_u128
  if ticks >= 9223372036854775807_u128
    -9223372036854775807
  else
    -(ticks.to_u64.to_i64)
  end
end

# Computes the effective guest spin budget in nanoseconds.
# On Windows in `SpinPoll` mode with spinning enabled (`advertised_ns > 0`), enforces the
# 2 ms (`WINDOWS_DEFAULT_SPIN_BUDGET_NS`) floor.
pub verified total def effective_spin_budget_ns(
  mode_raw: UInt32,
  advertised_ns: UInt64,
  is_windows: Bool
) -> res: UInt64
  ensures (is_windows && mode_raw == 0_u32 && advertised_ns > 0_u64) ==> (res >= 2000000_u64 && res >= advertised_ns)
  ensures (!is_windows || mode_raw != 0_u32 || advertised_ns == 0_u64) ==> res == advertised_ns

  if is_windows && mode_raw == 0_u32 && advertised_ns > 0_u64
    if advertised_ns < 2000000_u64
      2000000_u64
    else
      advertised_ns
    end
  else
    advertised_ns
  end
end

# Computes initial Phase-3 poll backoff in microseconds (250 us on Windows, 50 us on Unix),
# bounded by `max(max_poll_sleep_us, 1)`.
pub verified total def initial_poll_backoff_us(max_poll_sleep_us: UInt64, is_windows: Bool) -> res: UInt64
  ensures res >= 1_u64 && res <= 250_u64
  ensures (max_poll_sleep_us >= 1_u64 ==> res <= max_poll_sleep_us)
  ensures (max_poll_sleep_us == 0_u64 ==> res == 1_u64)

  cap = if max_poll_sleep_us < 1_u64 then 1_u64 else max_poll_sleep_us end
  base = if is_windows then 250_u64 else 50_u64 end
  if base < cap then base else cap end
end

# Overflow-safe doubling exponential backoff step clamped to `max_sleep_us`.
pub verified total def next_poll_backoff_us(cur_us: UInt64, max_sleep_us: UInt64) -> res: UInt64
  requires max_sleep_us >= 1_u64 && max_sleep_us <= 1000000_u64
  requires cur_us >= 1_u64 && cur_us <= max_sleep_us
  ensures  res >= cur_us && res <= max_sleep_us
  ensures  (cur_us * 2_u64 <= max_sleep_us ==> res == cur_us * 2_u64)
  ensures  (cur_us * 2_u64 > max_sleep_us ==> res == max_sleep_us)

  if cur_us * 2_u64 > max_sleep_us
    max_sleep_us
  else
    cur_us * 2_u64
  end
end

# Activity-aware host spin budget: expands to >= 200 us while active on Linux SpinPoll.
pub verified total def adaptive_host_spin_budget_ns(
  base_spin_ns: UInt64,
  active: Bool,
  is_windows: Bool,
  mode_raw: UInt32
) -> res: UInt64
  ensures (!active || is_windows || mode_raw != 0_u32 || base_spin_ns == 0_u64) ==> res == base_spin_ns
  ensures (active && !is_windows && mode_raw == 0_u32 && base_spin_ns > 0_u64) ==> (res >= 200000_u64 && res >= base_spin_ns)

  if !active || is_windows || mode_raw != 0_u32 || base_spin_ns == 0_u64
    base_spin_ns
  elsif base_spin_ns < 200000_u64
    200000_u64
  else
    base_spin_ns
  end
end

# Activity-aware host max poll sleep: caps at <= 100 us while active on Linux SpinPoll.
pub verified total def adaptive_host_max_sleep_us(
  base_max_sleep_us: UInt64,
  base_spin_ns: UInt64,
  active: Bool,
  is_windows: Bool,
  mode_raw: UInt32
) -> res: UInt64
  ensures (!active || is_windows || mode_raw != 0_u32 || base_spin_ns == 0_u64) ==> res == base_max_sleep_us
  ensures (active && !is_windows && mode_raw == 0_u32 && base_spin_ns > 0_u64) ==> (res <= 100_u64 && res <= base_max_sleep_us)

  if !active || is_windows || mode_raw != 0_u32 || base_spin_ns == 0_u64
    base_max_sleep_us
  elsif base_max_sleep_us > 100_u64
    100_u64
  else
    base_max_sleep_us
  end
end

# Verified space-availability check for producer Dekker backpressure.
pub verified total def space_available?(used: UInt64, capacity: UInt64, needed: UInt64) -> res: Bool
  ensures res ==> (used <= capacity && capacity - used >= needed)
  ensures used > capacity ==> !res

  used <= capacity && (capacity - used) >= needed
end

# ============================================================================
# 3. DoorbellMode, DoorbellKicker & DoorbellConfig
# ============================================================================

pub enum DoorbellMode = SpinPoll | EventFd | IvshmemMsix | Futex

impl DoorbellMode
  pub def from_raw(raw: UInt32) -> DoorbellMode
    if raw == c.DOORBELL_MODE_EVENTFD
      DoorbellMode::EventFd
    elsif raw == c.DOORBELL_MODE_IVSHMEM_MSIX
      DoorbellMode::IvshmemMsix
    elsif raw == c.DOORBELL_MODE_FUTEX
      DoorbellMode::Futex
    else
      DoorbellMode::SpinPoll
    end
  end

  pub def as_raw -> UInt32
    match self
      when DoorbellMode::SpinPoll    then c.DOORBELL_MODE_SPIN_POLL
      when DoorbellMode::EventFd     then c.DOORBELL_MODE_EVENTFD
      when DoorbellMode::IvshmemMsix then c.DOORBELL_MODE_IVSHMEM_MSIX
      when DoorbellMode::Futex       then c.DOORBELL_MODE_FUTEX
    end
  end

  pub def eq?(other: DoorbellMode) -> Bool
    as_raw == other.as_raw
  end
end

def noop_kick(_ctx: UInt64, _queue_id: UInt32)
end

def noop_wait(_ctx: UInt64, _queue_id: UInt32, _timeout_ns: UInt64)
end

# Zero-alloc external doorbell callback pair (wraps eventfd / control-socket / test counter).
pub struct DoorbellKicker
  enabled: Bool
  ctx: UInt64
  kick_fn: Fn(UInt64, UInt32)
  wait_fn: Fn(UInt64, UInt32, UInt64)
end

impl DoorbellKicker
  pub def disabled -> DoorbellKicker
    DoorbellKicker.new(enabled: false, ctx: 0_u64, kick_fn: noop_kick, wait_fn: noop_wait)
  end

  pub def create(ctx: UInt64, kick_fn: Fn(UInt64, UInt32), wait_fn: Fn(UInt64, UInt32, UInt64)) -> DoorbellKicker
    DoorbellKicker.new(enabled: true, ctx: ctx, kick_fn: kick_fn, wait_fn: wait_fn)
  end

  pub def enabled? -> Bool = @enabled

  pub def kick(queue_id: UInt32)
    return if !@enabled
    f = @kick_fn
    f(@ctx, queue_id)
  end

  pub def wait_kick(queue_id: UInt32, timeout_ns: UInt64)
    return if !@enabled
    f = @wait_fn
    f(@ctx, queue_id, timeout_ns)
  end
end

pub const HOST_ACTIVE_SPIN_BUDGET_NS: UInt64 = 200000_u64
pub const HOST_ACTIVE_MAX_POLL_SLEEP_US: UInt64 = 100_u64
pub const HOST_ACTIVE_IDLE_DECAY_NS: UInt64 = 50000000_u64 # 50 ms

pub struct DoorbellConfig
  mode: DoorbellMode
  spin_budget_ns: UInt64
  yield_iters: UInt32
  max_poll_sleep_us: UInt64
end

impl DoorbellConfig
  pub def default -> DoorbellConfig
    is_win = Target.is_windows?
    spin_ns = if is_win then c.WINDOWS_DEFAULT_SPIN_BUDGET_NS else c.DEFAULT_SPIN_BUDGET_NS end
    yields = if is_win then 32_u32 else 16_u32 end
    DoorbellConfig.new(
      mode: DoorbellMode::SpinPoll,
      spin_budget_ns: spin_ns,
      yield_iters: yields,
      max_poll_sleep_us: 1000_u64
    )
  end

  pub def for_guest_session(mode: DoorbellMode, host_spin_budget_ns: UInt64) -> DoorbellConfig
    base = DoorbellConfig.default
    eff = effective_spin_budget_ns(mode.as_raw, host_spin_budget_ns, Target.is_windows?)
    base with { mode: mode, spin_budget_ns: eff }
  end

  pub def for_host_activity(base: DoorbellConfig, active: Bool) -> DoorbellConfig
    adaptive_host_doorbell_config(base, active, Target.is_windows?)
  end
end

pub def adaptive_host_doorbell_config(
  base: DoorbellConfig,
  active: Bool,
  is_windows: Bool
) -> DoorbellConfig
  mode_raw = base.mode.as_raw
  new_spin = adaptive_host_spin_budget_ns(base.spin_budget_ns, active, is_windows, mode_raw)
  new_sleep = adaptive_host_max_sleep_us(base.max_poll_sleep_us, base.spin_budget_ns, active, is_windows, mode_raw)
  base with { spin_budget_ns: new_spin, max_poll_sleep_us: new_sleep }
end

# ============================================================================
# 4. High-Resolution Sleep & Linux Futex Primitives
# ============================================================================

pub def sleep_high_res_ns(dur_ns: UInt64)
  return if dur_ns == 0_u64
  clamped = if dur_ns > 9223372036854775807_u64 then 9223372036854775807 else dur_ns.to_i64 end
  thread.sleep_ns(clamped)
end

#[cfg(os = "linux")]
pub def futex_wait(word_addr: UInt64, expected: UInt32, has_timeout: Bool, timeout_ns: UInt64)
  if has_timeout
    secs = (timeout_ns / 1000000000_u64).to_i64
    nsecs = (timeout_ns % 1000000000_u64).to_i64
    ts = Timespec.new(tv_sec: secs, tv_nsec: nsecs)
    ts_ptr = Mem.addr_of(ts)
    trusted(reason: "word_addr is an aligned 32-bit SHM futex word and ts_ptr points to valid stack Timespec") do
      _ = libc.shm_c_syscall_futex(SYS_FUTEX, word_addr, FUTEX_WAIT, expected, ts_ptr, Ffi.null, 0_u32)
    end
  else
    trusted(reason: "word_addr is an aligned 32-bit SHM futex word with null timeout") do
      _ = libc.shm_c_syscall_futex(SYS_FUTEX, word_addr, FUTEX_WAIT, expected, Ffi.null, Ffi.null, 0_u32)
    end
  end
end

#[cfg(os = "linux")]
pub def futex_wake(word_addr: UInt64, count: Int32)
  cnt = if count < 0_i32 then 0_u32 else count.to_u32 end
  trusted(reason: "word_addr is an aligned 32-bit SHM futex word for FUTEX_WAKE") do
    _ = libc.shm_c_syscall_futex(SYS_FUTEX, word_addr, FUTEX_WAKE, cnt, Ffi.null, Ffi.null, 0_u32)
  end
end

#[cfg(not(os = "linux"))]
pub def futex_wait(word_addr: UInt64, expected: UInt32, has_timeout: Bool, timeout_ns: UInt64)
  _ = word_addr
  _ = expected
  dur = if has_timeout then timeout_ns else 200000_u64 end
  sleep_high_res_ns(dur)
end

#[cfg(not(os = "linux"))]
pub def futex_wake(word_addr: UInt64, count: Int32)
  _ = word_addr
  _ = count
end

# ============================================================================
# 5. Symmetric Dekker Notify & Wait Primitives (Producer & Consumer)
# ============================================================================

# Producer-side Dekker wakeup after publishing `head.store_release(new_head)`.
pub def notify_consumer_if_sleeping(
  cons_state_addr: UInt64,
  kick_counter_addr: UInt64,
  mode: DoorbellMode,
  queue_id: UInt32,
  kicker: DoorbellKicker
)
  is_futex = mode.as_raw == c.DOORBELL_MODE_FUTEX
  if !is_futex && !kicker.enabled
    return
  end
  # Pairs with consumer's SeqCst store(SLEEPING) + SeqCst load(head).
  Atomic.fence_seq_cst()
  if layout.atomic_load_u32_acquire(cons_state_addr) == c.CONS_STATE_SLEEPING
    _ = Atomic.fetch_add_u64(kick_counter_addr, 1_u64)
    if is_futex
      _ = layout.atomic_cas_u32(cons_state_addr, c.CONS_STATE_SLEEPING, c.CONS_STATE_POLLING)
      futex_wake(cons_state_addr, 1_i32)
    elsif kicker.enabled
      kicker.kick(queue_id)
    end
  end
end

def compute_deadline_ns(start_ns: Int64, has_timeout: Bool, timeout_ns: UInt64) -> Int64
  return 0 if !has_timeout
  delta = if timeout_ns > 9223372036854775807_u64 then 9223372036854775807 else timeout_ns.to_i64 end
  if start_ns <= Int64::MAX - delta then start_ns + delta else Int64::MAX end
end

def compute_spin_until_ns(
  start_ns: Int64,
  spin_budget_ns: UInt64,
  has_timeout: Bool,
  overall_deadline: Int64
) -> Int64
  spin_delta = if spin_budget_ns > 9223372036854775807_u64 then 9223372036854775807 else spin_budget_ns.to_i64 end
  spin_end = if start_ns <= Int64::MAX - spin_delta then start_ns + spin_delta else Int64::MAX end
  if has_timeout && overall_deadline < spin_end then overall_deadline else spin_end end
end

def clamp_sleep_us(raw_us: UInt64, max_cap_us: UInt64) -> UInt64
  if raw_us < 1_u64
    1_u64
  elsif raw_us > max_cap_us
    max_cap_us
  else
    raw_us
  end
end

def remaining_timeout_ns(has_timeout: Bool, overall_deadline: Int64) -> UInt64
  return 0_u64 if !has_timeout
  now = Clock.monotonic_ns
  if now >= overall_deadline then 0_u64 else (overall_deadline - now).to_u64 end
end

# Returns `1` if data arrived, `-1` if overall deadline expired, or `0` to enter Dekker sleep.
def wait_data_spin_and_yield(
  head_addr: UInt64,
  local_tail: UInt64,
  cfg: DoorbellConfig,
  start_ns: Int64,
  has_timeout: Bool,
  overall_deadline: Int64
) -> Int32
  if cfg.spin_budget_ns > 0_u64
    spin_until = compute_spin_until_ns(start_ns, cfg.spin_budget_ns, has_timeout, overall_deadline)
    iter: UInt32 = 0_u32
    while true
      return 1_i32 if Atomic.load_u64_acquire(head_addr) != local_tail
      break if (iter & 15_u32) == 15_u32 && Clock.monotonic_ns >= spin_until
      iter += 1_u32
      cpu.spin_hint
    end
  end
  yi: UInt32 = 0_u32
  while yi < cfg.yield_iters
    return 1_i32 if Atomic.load_u64_acquire(head_addr) != local_tail
    return -1_i32 if has_timeout && Clock.monotonic_ns >= overall_deadline
    thread.yield_now!
    yi += 1_u32
  end
  0_i32
end

# Consumer-side adaptive spin-then-sleep wait until `head != local_tail` or deadline expires.
pub def wait_for_data(
  head_addr: UInt64,
  local_tail: UInt64,
  cons_state_addr: UInt64,
  cfg: DoorbellConfig,
  queue_id: UInt32,
  kicker: DoorbellKicker,
  has_timeout: Bool,
  timeout_ns: UInt64
) -> Bool
  start_ns = Clock.monotonic_ns
  overall_deadline = compute_deadline_ns(start_ns, has_timeout, timeout_ns)
  fast = wait_data_spin_and_yield(head_addr, local_tail, cfg, start_ns, has_timeout, overall_deadline)
  return true if fast > 0_i32
  return false if fast < 0_i32

  # Phase 3: Dekker-safe sleep loop (0.0% idle CPU)
  max_sleep_us = clamp_sleep_us(cfg.max_poll_sleep_us, 1000000_u64)
  backoff_us = initial_poll_backoff_us(max_sleep_us, Target.is_windows?)
  is_futex = cfg.mode.as_raw == c.DOORBELL_MODE_FUTEX

  while true
    if has_timeout && Clock.monotonic_ns >= overall_deadline
      layout.atomic_store_u32_release(cons_state_addr, c.CONS_STATE_POLLING)
      wc_store_fence
      return Atomic.load_u64_acquire(head_addr) != local_tail
    end

    layout.atomic_store_u32_seq_cst(cons_state_addr, c.CONS_STATE_SLEEPING)
    # Critical Dekker re-check closing the lost-wakeup window
    if Atomic.load_u64(head_addr) != local_tail
      layout.atomic_store_u32_release(cons_state_addr, c.CONS_STATE_POLLING)
      wc_store_fence
      return true
    end

    rem_ns = remaining_timeout_ns(has_timeout, overall_deadline)
    if is_futex
      futex_wait(cons_state_addr, c.CONS_STATE_SLEEPING, has_timeout, rem_ns)
    elsif kicker.enabled
      wait_t = if has_timeout then rem_ns else 5000000_u64 end
      kicker.wait_kick(queue_id, wait_t)
    else
      sleep_for = backoff_us * 1000_u64
      eff_sleep = if has_timeout && rem_ns < sleep_for then rem_ns else sleep_for end
      sleep_high_res_ns(eff_sleep)
      backoff_us = next_poll_backoff_us(backoff_us, max_sleep_us)
    end

    layout.atomic_store_u32_release(cons_state_addr, c.CONS_STATE_POLLING)
    wc_store_fence
    return true if Atomic.load_u64_acquire(head_addr) != local_tail
  end
  false
end

# Consumer-side symmetric Dekker wake when space is reclaimed and producer is waiting.
pub def notify_producer_if_waiting(
  prod_state_addr: UInt64,
  mode: DoorbellMode,
  queue_id: UInt32,
  kicker: DoorbellKicker
)
  is_futex = mode.as_raw == c.DOORBELL_MODE_FUTEX
  if !is_futex && !kicker.enabled
    return
  end
  Atomic.fence_seq_cst()
  if layout.atomic_load_u32_acquire(prod_state_addr) == c.PROD_STATE_WAITING_FOR_SPACE
    if is_futex
      _ = layout.atomic_cas_u32(prod_state_addr, c.PROD_STATE_WAITING_FOR_SPACE, c.PROD_STATE_ACTIVE)
      futex_wake(prod_state_addr, 1_i32)
    elsif kicker.enabled
      kicker.kick(queue_id)
    end
  end
end

# Returns `1` if space became available, `-1` if deadline expired, or `0` to enter Dekker sleep.
def wait_space_spin_and_yield(
  tail_addr: UInt64,
  local_head: UInt64,
  capacity: UInt64,
  needed: UInt64,
  cfg: DoorbellConfig,
  start_ns: Int64,
  has_timeout: Bool,
  overall_deadline: Int64
) -> Int32
  if cfg.spin_budget_ns > 0_u64
    spin_until = compute_spin_until_ns(start_ns, cfg.spin_budget_ns, has_timeout, overall_deadline)
    Mem.prefetch_read(tail_addr, 3)
    iter: UInt32 = 0_u32
    while true
      used = local_head - Atomic.load_u64_acquire(tail_addr)
      return 1_i32 if space_available?(used, capacity, needed)
      break if (iter & 15_u32) == 15_u32 && Clock.monotonic_ns >= spin_until
      iter += 1_u32
      cpu.spin_hint
    end
  end
  yi: UInt32 = 0_u32
  while yi < cfg.yield_iters
    used = local_head - Atomic.load_u64_acquire(tail_addr)
    return 1_i32 if space_available?(used, capacity, needed)
    return -1_i32 if has_timeout && Clock.monotonic_ns >= overall_deadline
    thread.yield_now!
    yi += 1_u32
  end
  0_i32
end

# Producer-side symmetric Dekker wait when the ring is temporarily full.
pub def wait_for_space(
  tail_addr: UInt64,
  local_head: UInt64,
  capacity: UInt64,
  needed: UInt64,
  prod_state_addr: UInt64,
  cfg: DoorbellConfig,
  queue_id: UInt32,
  kicker: DoorbellKicker,
  has_timeout: Bool,
  timeout_ns: UInt64
) -> Bool
  start_ns = Clock.monotonic_ns
  overall_deadline = compute_deadline_ns(start_ns, has_timeout, timeout_ns)
  fast = wait_space_spin_and_yield(tail_addr, local_head, capacity, needed, cfg, start_ns, has_timeout, overall_deadline)
  return true if fast > 0_i32
  return false if fast < 0_i32

  # Phase 3: Dekker-safe sleep loop
  max_sleep_us = clamp_sleep_us(cfg.max_poll_sleep_us, 1000_u64)
  backoff_us = initial_poll_backoff_us(max_sleep_us, Target.is_windows?)
  is_futex = cfg.mode.as_raw == c.DOORBELL_MODE_FUTEX

  while true
    if has_timeout && Clock.monotonic_ns >= overall_deadline
      layout.atomic_store_u32_release(prod_state_addr, c.PROD_STATE_ACTIVE)
      wc_store_fence
      used = local_head - Atomic.load_u64_acquire(tail_addr)
      return space_available?(used, capacity, needed)
    end

    layout.atomic_store_u32_seq_cst(prod_state_addr, c.PROD_STATE_WAITING_FOR_SPACE)
    used_sc = local_head - Atomic.load_u64(tail_addr)
    if space_available?(used_sc, capacity, needed)
      layout.atomic_store_u32_release(prod_state_addr, c.PROD_STATE_ACTIVE)
      wc_store_fence
      return true
    end

    rem_ns = remaining_timeout_ns(has_timeout, overall_deadline)
    capped_ns = if has_timeout && rem_ns < 1000000_u64 then rem_ns else 1000000_u64 end
    if is_futex
      futex_wait(prod_state_addr, c.PROD_STATE_WAITING_FOR_SPACE, true, capped_ns)
    elsif kicker.enabled
      kicker.wait_kick(queue_id, capped_ns)
    else
      sleep_for = backoff_us * 1000_u64
      eff_sleep = if capped_ns < sleep_for then capped_ns else sleep_for end
      sleep_high_res_ns(eff_sleep)
      backoff_us = next_poll_backoff_us(backoff_us, max_sleep_us)
    end

    layout.atomic_store_u32_release(prod_state_addr, c.PROD_STATE_ACTIVE)
    wc_store_fence
    used_after = local_head - Atomic.load_u64_acquire(tail_addr)
    return true if space_available?(used_after, capacity, needed)
  end
  false
end

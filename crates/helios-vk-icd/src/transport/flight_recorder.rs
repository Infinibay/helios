//! Lock-free RPC flight recorder and 3-second hang watchdog for `helios-vk-icd`.
//!
//! Tracks every in-flight RPC (`send_async`, `call_sync`, `vkWaitForFences`, `vkQueuePresentKHR`)
//! using fixed atomic slots (zero mutexes, zero heap allocations on the hot path) plus a 64-entry
//! lock-free ring buffer of recently completed RPCs.
//!
//! When any tracked operation stalls for `>= 3000 ms`, the background watchdog thread immediately
//! dumps the stuck thread(s), opcode, `seq_id`, lock-free SHM `QueuePairControl` /
//! `BulkQueueControl` / `HostStatusBlock` snapshot, and the last 32 completed RPCs to
//! `C:\ProgramData\Infinibay\Helios\hang_dump.log` (or `HELIOS_HANG_DUMP_PATH` /
//! `/tmp/helios_hang_dump.log`).

use super::{TransportBackend, TransportClient, PROCESS_SHARED_TRANSPORT};
use helios_shm::layout::{
    BulkArenaHeader, BulkQueueControl, QueuePairControl, QUEUE_PAIR_CONTROL_STRIDE,
};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU16, AtomicU64, AtomicU8, Ordering};
use std::sync::{Once, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const MAX_INFLIGHT_SLOTS: usize = 64;
const COMPLETED_RING_LEN: usize = 64; // Must be power of two.
const COMPLETED_RING_MASK: usize = COMPLETED_RING_LEN - 1;
const HANG_THRESHOLD_MS: u64 = 3_000;
const REDUMP_INTERVAL_MS: u64 = 10_000;

pub const KIND_SHM: u8 = 0;
pub const KIND_STREAM: u8 = 1;
pub const KIND_FENCE_WAIT: u8 = 2;
pub const KIND_PRESENT: u8 = 3;
pub const KIND_SEMAPHORE_WAIT: u8 = 4;
pub const KIND_ACQUIRE_IMAGE: u8 = 5;
pub const KIND_WAIT_PRESENT: u8 = 6;

pub const STAGE_LOCK: u8 = 0;
pub const STAGE_SEND: u8 = 1;
pub const STAGE_WAIT_REPLY: u8 = 2;
pub const STAGE_FENCE_SPIN: u8 = 3;
pub const STAGE_PRESENT: u8 = 4;
pub const STAGE_SEM_SPIN: u8 = 5;
pub const STAGE_ACQUIRE_SPIN: u8 = 6;
pub const STAGE_WAIT_PRESENT_SPIN: u8 = 7;

fn kind_name(kind: u8) -> &'static str {
    match kind {
        KIND_SHM => "SHM",
        KIND_STREAM => "STREAM",
        KIND_FENCE_WAIT => "FENCE_WAIT",
        KIND_PRESENT => "PRESENT",
        KIND_SEMAPHORE_WAIT => "SEMAPHORE_WAIT",
        KIND_ACQUIRE_IMAGE => "ACQUIRE_IMAGE",
        KIND_WAIT_PRESENT => "WAIT_PRESENT",
        _ => "UNKNOWN",
    }
}

fn stage_name(stage: u8) -> &'static str {
    match stage {
        STAGE_LOCK => "LOCK",
        STAGE_SEND => "SEND",
        STAGE_WAIT_REPLY => "WAIT_REPLY",
        STAGE_FENCE_SPIN => "FENCE_SPIN",
        STAGE_PRESENT => "PRESENT",
        STAGE_SEM_SPIN => "SEM_SPIN",
        STAGE_ACQUIRE_SPIN => "ACQUIRE_SPIN",
        STAGE_WAIT_PRESENT_SPIN => "WAIT_PRESENT_SPIN",
        _ => "UNKNOWN",
    }
}

#[repr(C, align(64))]
struct InFlightSlot {
    active: AtomicU8,
    transport_kind: AtomicU8,
    stage: AtomicU8,
    _pad: u8,
    queue_idx: AtomicU16,
    opcode: AtomicU16,
    tid: AtomicU64,
    seq_id: AtomicU64,
    start_ms: AtomicU64,
    extra: AtomicU64,
    last_dumped_ms: AtomicU64,
}

impl InFlightSlot {
    const fn new() -> Self {
        Self {
            active: AtomicU8::new(0),
            transport_kind: AtomicU8::new(0),
            stage: AtomicU8::new(0),
            _pad: 0,
            queue_idx: AtomicU16::new(0),
            opcode: AtomicU16::new(0),
            tid: AtomicU64::new(0),
            seq_id: AtomicU64::new(0),
            start_ms: AtomicU64::new(0),
            extra: AtomicU64::new(0),
            last_dumped_ms: AtomicU64::new(0),
        }
    }
}

#[repr(C, align(64))]
struct CompletedEntry {
    ts_ms: AtomicU64,
    tid: AtomicU64,
    seq_id: AtomicU64,
    dt_us: AtomicU64,
    opcode: AtomicU16,
    queue_idx: AtomicU16,
    transport_kind: AtomicU8,
    stage: AtomicU8,
    _pad: [u8; 2],
}

impl CompletedEntry {
    const fn new() -> Self {
        Self {
            ts_ms: AtomicU64::new(0),
            tid: AtomicU64::new(0),
            seq_id: AtomicU64::new(0),
            dt_us: AtomicU64::new(0),
            opcode: AtomicU16::new(0),
            queue_idx: AtomicU16::new(0),
            transport_kind: AtomicU8::new(0),
            stage: AtomicU8::new(0),
            _pad: [0; 2],
        }
    }
}

static INFLIGHT_SLOTS: [InFlightSlot; MAX_INFLIGHT_SLOTS] =
    [const { InFlightSlot::new() }; MAX_INFLIGHT_SLOTS];
static COMPLETED_RING: [CompletedEntry; COMPLETED_RING_LEN] =
    [const { CompletedEntry::new() }; COMPLETED_RING_LEN];
static COMPLETED_HEAD: AtomicU64 = AtomicU64::new(0);
static MONO_EPOCH: OnceLock<Instant> = OnceLock::new();
static WATCHDOG_INIT: Once = Once::new();
static WATCHDOG_ENABLED: OnceLock<bool> = OnceLock::new();

#[inline]
fn mono_now_us() -> u64 {
    let ep = MONO_EPOCH.get_or_init(Instant::now);
    ep.elapsed().as_micros().min(u64::MAX as u128) as u64
}

#[inline]
fn current_os_tid() -> u64 {
    #[cfg(target_os = "windows")]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThreadId() -> u32;
        }
        // SAFETY: `GetCurrentThreadId` has no preconditions.
        unsafe { GetCurrentThreadId() as u64 }
    }
    #[cfg(target_os = "linux")]
    {
        // SAFETY: `SYS_gettid` is a read-only syscall with no side effects.
        unsafe { libc::syscall(libc::SYS_gettid) as u64 }
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        std::thread::current().id().hash(&mut h);
        h.finish()
    }
}

/// Returns `true` if the hang watchdog is enabled (default ON on Windows, or when
/// `HELIOS_HANG_WATCHDOG=1` on any OS; disable with `HELIOS_HANG_WATCHDOG=0`).
pub fn watchdog_enabled() -> bool {
    *WATCHDOG_ENABLED.get_or_init(|| {
        if let Ok(val) = std::env::var("HELIOS_HANG_WATCHDOG") {
            let v = val.trim().to_ascii_lowercase();
            return !matches!(v.as_str(), "0" | "false" | "no" | "off");
        }
        cfg!(target_os = "windows")
    })
}

fn hang_dump_path() -> std::path::PathBuf {
    if let Ok(p) = std::env::var("HELIOS_HANG_DUMP_PATH") {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            return std::path::PathBuf::from(trimmed);
        }
    }
    #[cfg(target_os = "windows")]
    {
        std::path::PathBuf::from(r"C:\ProgramData\Infinibay\Helios\hang_dump.log")
    }
    #[cfg(not(target_os = "windows"))]
    {
        std::path::PathBuf::from("/tmp/helios_hang_dump.log")
    }
}

/// Spawns the singleton 3-second hang watchdog thread if enabled. Safe to call repeatedly.
pub fn ensure_watchdog_started() {
    if !watchdog_enabled() {
        return;
    }
    let _ = MONO_EPOCH.get_or_init(Instant::now);
    WATCHDOG_INIT.call_once(|| {
        crate::pin_icd_module_on_windows();
        let _ = std::thread::Builder::new()
            .name("helios-hang-wd".into())
            .spawn(watchdog_loop);
    });
}

/// RAII flight-recorder guard for an in-flight RPC, fence wait, or present call.
pub struct InFlightGuard {
    slot_idx: usize,
    start_us: u64,
    tid: u64,
    opcode: u16,
    queue_idx: u16,
    transport_kind: u8,
}

impl InFlightGuard {
    #[inline]
    pub fn enter(
        transport_kind: u8,
        stage: u8,
        queue_idx: u16,
        opcode: u16,
        seq_id: u64,
        extra: u64,
    ) -> Self {
        let start_us = mono_now_us();
        let start_ms = start_us / 1_000;
        let tid = current_os_tid();
        let mut claimed = usize::MAX;
        // Hash TID to spread contention across slots.
        let base = (tid as usize) & (MAX_INFLIGHT_SLOTS - 1);
        for off in 0..MAX_INFLIGHT_SLOTS {
            let idx = (base + off) & (MAX_INFLIGHT_SLOTS - 1);
            let slot = &INFLIGHT_SLOTS[idx];
            if slot
                .active
                .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                slot.transport_kind.store(transport_kind, Ordering::Relaxed);
                slot.stage.store(stage, Ordering::Relaxed);
                slot.queue_idx.store(queue_idx, Ordering::Relaxed);
                slot.opcode.store(opcode, Ordering::Relaxed);
                slot.tid.store(tid, Ordering::Relaxed);
                slot.seq_id.store(seq_id, Ordering::Relaxed);
                slot.extra.store(extra, Ordering::Relaxed);
                slot.last_dumped_ms.store(0, Ordering::Relaxed);
                // Publish `start_ms` with Release so watchdog never sees stale `start_ms = 0`.
                slot.start_ms.store(start_ms.max(1), Ordering::Release);
                claimed = idx;
                break;
            }
        }
        Self {
            slot_idx: claimed,
            start_us,
            tid,
            opcode,
            queue_idx,
            transport_kind,
        }
    }

    #[inline]
    pub fn set_stage(&self, stage: u8) {
        if self.slot_idx < MAX_INFLIGHT_SLOTS {
            INFLIGHT_SLOTS[self.slot_idx]
                .stage
                .store(stage, Ordering::Release);
        }
    }

    #[inline]
    pub fn set_seq(&self, seq_id: u64) {
        if self.slot_idx < MAX_INFLIGHT_SLOTS {
            INFLIGHT_SLOTS[self.slot_idx]
                .seq_id
                .store(seq_id, Ordering::Release);
        }
    }

    #[inline]
    pub fn set_extra(&self, extra: u64) {
        if self.slot_idx < MAX_INFLIGHT_SLOTS {
            INFLIGHT_SLOTS[self.slot_idx]
                .extra
                .store(extra, Ordering::Release);
        }
    }
}

impl Drop for InFlightGuard {
    #[inline]
    fn drop(&mut self) {
        let now_us = mono_now_us();
        let dt_us = now_us.saturating_sub(self.start_us);
        let (seq_id, stage) = if self.slot_idx < MAX_INFLIGHT_SLOTS {
            let slot = &INFLIGHT_SLOTS[self.slot_idx];
            let s = slot.seq_id.load(Ordering::Relaxed);
            let st = slot.stage.load(Ordering::Relaxed);
            slot.start_ms.store(0, Ordering::Relaxed);
            slot.active.store(0, Ordering::Release);
            (s, st)
        } else {
            (0, 0)
        };
        let ring_idx = (COMPLETED_HEAD.fetch_add(1, Ordering::Relaxed) as usize) & COMPLETED_RING_MASK;
        let entry = &COMPLETED_RING[ring_idx];
        entry.ts_ms.store(now_us / 1_000, Ordering::Relaxed);
        entry.tid.store(self.tid, Ordering::Relaxed);
        entry.seq_id.store(seq_id, Ordering::Relaxed);
        entry.dt_us.store(dt_us, Ordering::Relaxed);
        entry.opcode.store(self.opcode, Ordering::Relaxed);
        entry.queue_idx.store(self.queue_idx, Ordering::Relaxed);
        entry
            .transport_kind
            .store(self.transport_kind, Ordering::Relaxed);
        entry.stage.store(stage, Ordering::Release);
    }
}

fn watchdog_loop() {
    loop {
        std::thread::sleep(Duration::from_millis(500));
        let now_ms = mono_now_us() / 1_000;
        let mut any_stuck = false;
        for slot in &INFLIGHT_SLOTS {
            if slot.active.load(Ordering::Acquire) == 0 {
                continue;
            }
            let start_ms = slot.start_ms.load(Ordering::Acquire);
            if start_ms == 0 || now_ms < start_ms {
                continue;
            }
            let elapsed = now_ms - start_ms;
            if elapsed >= HANG_THRESHOLD_MS {
                let last_dump = slot.last_dumped_ms.load(Ordering::Relaxed);
                if last_dump == 0 || now_ms.saturating_sub(last_dump) >= REDUMP_INTERVAL_MS {
                    any_stuck = true;
                    slot.last_dumped_ms.store(now_ms, Ordering::Relaxed);
                }
            }
        }
        if any_stuck {
            let report = build_hang_report(now_ms);
            write_hang_report(&report);
        }
    }
}

fn write_hang_report(report: &str) {
    let path = hang_dump_path();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        use std::io::Write;
        let _ = f.write_all(report.as_bytes());
        let _ = f.flush();
    }
}

/// Builds a complete diagnostic dump of all active in-flight operations, lock-free SHM/Stream
/// transport state, and the last 32 completed RPCs.
pub fn build_hang_report(now_ms: u64) -> String {
    let unix_s = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut out = String::with_capacity(4096);
    let _ = writeln!(
        out,
        "\n==================== HELIOS ICD HANG DUMP (pid={} unix={} mono_ms={}) ====================",
        std::process::id(),
        unix_s,
        now_ms
    );

    // 1. In-flight operations
    let _ = writeln!(out, "--- IN-FLIGHT OPERATIONS ---");
    let mut inflight_count = 0usize;
    for (idx, slot) in INFLIGHT_SLOTS.iter().enumerate() {
        if slot.active.load(Ordering::Acquire) == 0 {
            continue;
        }
        let start_ms = slot.start_ms.load(Ordering::Acquire);
        if start_ms == 0 {
            continue;
        }
        inflight_count += 1;
        let elapsed_ms = now_ms.saturating_sub(start_ms);
        let tid = slot.tid.load(Ordering::Relaxed);
        let kind = slot.transport_kind.load(Ordering::Relaxed);
        let stage = slot.stage.load(Ordering::Relaxed);
        let q = slot.queue_idx.load(Ordering::Relaxed);
        let op = slot.opcode.load(Ordering::Relaxed);
        let seq = slot.seq_id.load(Ordering::Relaxed);
        let extra = slot.extra.load(Ordering::Relaxed);
        let marker = if elapsed_ms >= HANG_THRESHOLD_MS {
            "STUCK"
        } else {
            "active"
        };
        let _ = writeln!(
            out,
            "  [{marker}] slot={idx} tid={tid} kind={} stage={} q={q} op={op:#06x} seq={seq} elapsed_ms={elapsed_ms} extra={extra:#x}",
            kind_name(kind),
            stage_name(stage)
        );
    }
    if inflight_count == 0 {
        let _ = writeln!(out, "  (none)");
    }

    // 2. Lock-free transport / SHM state
    let _ = writeln!(out, "--- TRANSPORT STATE ---");
    let client_opt = PROCESS_SHARED_TRANSPORT
        .try_lock()
        .and_then(|g| g.as_ref().and_then(|w| w.upgrade()));
    if let Some(client) = client_opt {
        format_transport_diag(&client, &mut out);
    } else {
        let _ = writeln!(out, "  (no shared TransportClient or lock busy)");
    }

    // 3. Last 32 completed RPCs
    let _ = writeln!(out, "--- LAST 32 COMPLETED RPCS ---");
    let head = COMPLETED_HEAD.load(Ordering::Acquire);
    let count = head.min(32);
    let start_idx = head.saturating_sub(count);
    for i in start_idx..head {
        let entry = &COMPLETED_RING[(i as usize) & COMPLETED_RING_MASK];
        let ts_ms = entry.ts_ms.load(Ordering::Relaxed);
        let tid = entry.tid.load(Ordering::Relaxed);
        let op = entry.opcode.load(Ordering::Relaxed);
        let q = entry.queue_idx.load(Ordering::Relaxed);
        let seq = entry.seq_id.load(Ordering::Relaxed);
        let dt_us = entry.dt_us.load(Ordering::Relaxed);
        let kind = entry.transport_kind.load(Ordering::Relaxed);
        let stage = entry.stage.load(Ordering::Acquire);
        let _ = writeln!(
            out,
            "  #{i} ts_ms={ts_ms} tid={tid} kind={} stage={} q={q} op={op:#06x} seq={seq} dt_us={dt_us}",
            kind_name(kind),
            stage_name(stage)
        );
    }
    let _ = writeln!(
        out,
        "=========================================================================================="
    );
    out
}

fn format_transport_diag(client: &TransportClient, out: &mut String) {
    let dev_lost = client.local_device_lost.load(Ordering::Acquire);
    match &client.backend {
        TransportBackend::Stream(st) => {
            let broken = st.broken.load(Ordering::Acquire);
            let next_seq = st.next_seq.load(Ordering::Relaxed);
            let stream_locked = st.stream.try_lock().is_none();
            let _ = writeln!(
                out,
                "  backend=STREAM broken={broken} local_device_lost={dev_lost} next_seq={next_seq} mutex_locked={stream_locked}"
            );
        }
        TransportBackend::Shm(shm) => {
            let geom = shm.session.geometry();
            let stale = shm.session.is_host_session_stale();
            let sb = shm.session.status_block();
            let hb1 = sb.host_heartbeat_ns().load(Ordering::Acquire);
            let sticky_lost = sb.sticky_device_lost().load(Ordering::Acquire);
            let err_vk = sb.first_async_error_vk_result().load(Ordering::Acquire);
            let err_seq = sb.first_async_error_seq().load(Ordering::Acquire);
            let err_qop = sb.first_async_error_queue_op().load(Ordering::Acquire);
            let err_cnt = sb.async_error_count().load(Ordering::Acquire);
            let vram_used = sb.vram_used_bytes().load(Ordering::Acquire);
            let vram_press = sb.vram_pressure_level().load(Ordering::Acquire);
            let last_pres = sb.last_present_complete_id().load(Ordering::Acquire);
            let _ = writeln!(
                out,
                "  backend=SHM cached_wb={} local_device_lost={dev_lost} host_stale={stale} leased_q={:?} leased_slab={:?} total_q={}",
                shm.session.is_cached_wb(),
                shm.leased_queue_range,
                shm.leased_slab_range,
                geom.queue_count
            );
            let _ = writeln!(
                out,
                "  status_block: hb_ns={hb1} sticky_lost={sticky_lost} async_err_cnt={err_cnt} first_err=(vk={err_vk} seq={err_seq} q_op={err_qop:#010x}) vram_used={}MiB pressure={vram_press} last_present_id={last_pres}",
                vram_used / (1024 * 1024)
            );

            // Inspect any stuck fence/semaphore/WSI sync_slot directly from status_block.
            for slot in &INFLIGHT_SLOTS {
                if slot.active.load(Ordering::Acquire) == 0 {
                    continue;
                }
                let kind = slot.transport_kind.load(Ordering::Relaxed);
                if matches!(
                    kind,
                    KIND_FENCE_WAIT | KIND_SEMAPHORE_WAIT | KIND_ACQUIRE_IMAGE | KIND_WAIT_PRESENT
                ) {
                    let extra = slot.extra.load(Ordering::Relaxed);
                    let sync_slot = (extra >> 48) as u16;
                    let target_val = extra & 0x0000_FFFF_FFFF_FFFF;
                    let current_val = sb.read_sync_slot(sync_slot);
                    let _ = writeln!(
                        out,
                        "  sync_slot_wait({}): tid={} sync_slot={sync_slot} target_val={target_val} current_slot_val={current_val:?}",
                        kind_name(kind),
                        slot.tid.load(Ordering::Relaxed)
                    );
                }
            }

            let base = shm.session.region().base_ptr();
            let q_start = shm.leased_queue_range.map_or(0, |(s, _, _)| s);
            let q_count = shm.queues.len() as u32;
            for local_q in 0..q_count {
                let global_q = q_start.saturating_add(local_q);
                if global_q >= geom.queue_count {
                    continue;
                }
                let locked = shm.queues[local_q as usize].try_lock().is_none();
                let last_sent = shm.last_sent_seq[local_q as usize].load(Ordering::Acquire);
                let q_off = geom.queue_table_offset as usize
                    + (global_q as usize) * QUEUE_PAIR_CONTROL_STRIDE as usize;
                // SAFETY: `ShmGuestSession` validated `queue_table_offset + queue_count * STRIDE <= len`.
                // Project strictly aligned fields via `addr_of!` (C5 aliasing-safe).
                let (
                    cmd_head,
                    cmd_tail,
                    cmd_cap,
                    prod_cmd,
                    cons_cmd,
                    comp_head,
                    comp_tail,
                    comp_cap,
                    prod_comp,
                    cons_comp,
                ) = unsafe {
                    let p = base.add(q_off).cast::<QueuePairControl>();
                    (
                        (*core::ptr::addr_of!((*p).cmd_head)).load(Ordering::Acquire),
                        (*core::ptr::addr_of!((*p).cmd_tail)).load(Ordering::Acquire),
                        core::ptr::read_volatile(core::ptr::addr_of!((*p).cmd_ring_capacity)),
                        (*core::ptr::addr_of!((*p).produced_cmd_seq)).load(Ordering::Acquire),
                        (*core::ptr::addr_of!((*p).consumed_cmd_seq)).load(Ordering::Acquire),
                        (*core::ptr::addr_of!((*p).comp_head)).load(Ordering::Acquire),
                        (*core::ptr::addr_of!((*p).comp_tail)).load(Ordering::Acquire),
                        core::ptr::read_volatile(core::ptr::addr_of!((*p).comp_ring_capacity)),
                        (*core::ptr::addr_of!((*p).produced_comp_seq)).load(Ordering::Acquire),
                        (*core::ptr::addr_of!((*p).consumed_comp_seq)).load(Ordering::Acquire),
                    )
                };
                let cmd_used = cmd_head.wrapping_sub(cmd_tail);
                let comp_used = comp_head.wrapping_sub(comp_tail);
                let _ = write!(
                    out,
                    "  q[{local_q}->g{global_q}] locked={locked} last_sent={last_sent} cmd=(h={cmd_head} t={cmd_tail} used={cmd_used}/{cmd_cap} prod={prod_cmd} cons={cons_cmd}) comp=(h={comp_head} t={comp_tail} used={comp_used}/{comp_cap} prod={prod_comp} cons={cons_comp})"
                );
                if geom.bulk_arena_size > 0 && (global_q as usize) < 64 {
                    // SAFETY: `ShmGuestSession` validated `bulk_arena_offset + HEADER <= len`.
                    let (g2h_h, g2h_t, g2h_cap, h2g_h, h2g_t, h2g_cap) = unsafe {
                        let ah = base
                            .add(geom.bulk_arena_offset as usize)
                            .cast::<BulkArenaHeader>();
                        let bq = core::ptr::addr_of!((*ah).queues)
                            .cast::<BulkQueueControl>()
                            .add(global_q as usize);
                        (
                            (*core::ptr::addr_of!((*bq).g2h.head)).load(Ordering::Acquire),
                            (*core::ptr::addr_of!((*bq).g2h.tail)).load(Ordering::Acquire),
                            core::ptr::read_volatile(core::ptr::addr_of!((*bq).g2h.capacity)),
                            (*core::ptr::addr_of!((*bq).h2g.head)).load(Ordering::Acquire),
                            (*core::ptr::addr_of!((*bq).h2g.tail)).load(Ordering::Acquire),
                            core::ptr::read_volatile(core::ptr::addr_of!((*bq).h2g.capacity)),
                        )
                    };
                    let _ = write!(
                        out,
                        " bulk_g2h=(h={g2h_h} t={g2h_t} used={}/{g2h_cap}) bulk_h2g=(h={h2g_h} t={h2g_t} used={}/{h2g_cap})",
                        g2h_h.wrapping_sub(g2h_t),
                        h2g_h.wrapping_sub(h2g_t)
                    );
                }
                let _ = writeln!(out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flight_recorder_tracks_inflight_and_completed_ring() {
        let g = InFlightGuard::enter(KIND_SHM, STAGE_SEND, 2, 0x0123, 42, 1024);
        let now_ms = mono_now_us() / 1_000;
        let report_active = build_hang_report(now_ms + 4_000);
        assert!(report_active.contains("STUCK"));
        assert!(report_active.contains("op=0x0123"));
        assert!(report_active.contains("seq=42"));
        drop(g);
        let report_after = build_hang_report(mono_now_us() / 1_000);
        assert!(report_after.contains("LAST 32 COMPLETED RPCS"));
        assert!(report_after.contains("op=0x0123"));
    }
}

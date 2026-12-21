//! `ShmSuperblock`, `HostStatusBlock`, and `QueuePairControl` cache-line-isolated SHM blocks.

use super::constants::*;
use core::marker::PhantomData;
use core::mem::{align_of, offset_of, size_of};
use core::ptr::addr_of;
use core::sync::atomic::{AtomicI32, AtomicI64, AtomicU32, AtomicU64, Ordering};

// ---------------------------------------------------------------------------
// 1. ShmSuperblock (0x0000..0x1000, 4096 B)
// ---------------------------------------------------------------------------

#[repr(C, align(4096))]
pub struct ShmSuperblock {
    // CL 0 (0x0000..0x0040): Identity & Table Offsets (Immutable after STATE_READY)
    pub magic: [u8; 4],
    pub version: u32,
    pub total_shm_size: u64,
    pub host_features: u64,
    pub queue_count: u32,
    pub queue_ctrl_stride: u32,
    pub status_block_offset: u64,
    pub status_block_size: u64,
    pub queue_table_offset: u64,
    pub queue_table_size: u64,

    // CL 1 (0x0040..0x0080): Data Region Geometry (Immutable after STATE_READY)
    pub rings_offset: u64,
    pub rings_size: u64,
    pub bulk_arena_offset: u64,
    pub bulk_arena_size: u64,
    pub coherent_heap_offset: u64,
    pub coherent_heap_size: u64,
    pub coherent_heap_align: u32,
    pub max_inline_packet_bytes: u32,
    pub session_epoch: u64,

    // CL 2 (0x0080..0x00C0): Host Handshake Atomics (Host-Written)
    pub host_state: AtomicU32,
    pub host_doorbell_mode: AtomicU32,
    pub active_features: AtomicU64,
    pub host_spin_budget_ns: AtomicU64,
    pub _pad_host_handshake: [u8; 40],

    // CL 3 (0x00C0..0x0100): Guest Handshake Atomics (Guest-Written)
    pub guest_state: AtomicU32,
    pub guest_requested_queues: AtomicU32,
    pub guest_features: AtomicU64,
    pub guest_pid_hash: AtomicU64,
    pub guest_os_kind: AtomicU32,
    pub _pad_guest_handshake: [u8; 36],

    // Tail (0x0100..0x1000)
    pub _reserved_superblock: [u8; 3840],
}

const _: () = {
    assert!(size_of::<ShmSuperblock>() == 4096);
    assert!(align_of::<ShmSuperblock>() == 4096);
    assert!(offset_of!(ShmSuperblock, magic) == 0x0000);
    assert!(offset_of!(ShmSuperblock, version) == 0x0004);
    assert!(offset_of!(ShmSuperblock, total_shm_size) == 0x0008);
    assert!(offset_of!(ShmSuperblock, host_features) == 0x0010);
    assert!(offset_of!(ShmSuperblock, queue_count) == 0x0018);
    assert!(offset_of!(ShmSuperblock, queue_ctrl_stride) == 0x001C);
    assert!(offset_of!(ShmSuperblock, status_block_offset) == 0x0020);
    assert!(offset_of!(ShmSuperblock, status_block_size) == 0x0028);
    assert!(offset_of!(ShmSuperblock, queue_table_offset) == 0x0030);
    assert!(offset_of!(ShmSuperblock, queue_table_size) == 0x0038);
    assert!(offset_of!(ShmSuperblock, rings_offset) == 0x0040);
    assert!(offset_of!(ShmSuperblock, rings_size) == 0x0048);
    assert!(offset_of!(ShmSuperblock, bulk_arena_offset) == 0x0050);
    assert!(offset_of!(ShmSuperblock, bulk_arena_size) == 0x0058);
    assert!(offset_of!(ShmSuperblock, coherent_heap_offset) == 0x0060);
    assert!(offset_of!(ShmSuperblock, coherent_heap_size) == 0x0068);
    assert!(offset_of!(ShmSuperblock, coherent_heap_align) == 0x0070);
    assert!(offset_of!(ShmSuperblock, max_inline_packet_bytes) == 0x0074);
    assert!(offset_of!(ShmSuperblock, session_epoch) == 0x0078);
    assert!(offset_of!(ShmSuperblock, host_state) == 0x0080);
    assert!(offset_of!(ShmSuperblock, host_doorbell_mode) == 0x0084);
    assert!(offset_of!(ShmSuperblock, active_features) == 0x0088);
    assert!(offset_of!(ShmSuperblock, host_spin_budget_ns) == 0x0090);
    assert!(offset_of!(ShmSuperblock, guest_state) == 0x00C0);
    assert!(offset_of!(ShmSuperblock, guest_requested_queues) == 0x00C4);
    assert!(offset_of!(ShmSuperblock, guest_features) == 0x00C8);
    assert!(offset_of!(ShmSuperblock, guest_pid_hash) == 0x00D0);
    assert!(offset_of!(ShmSuperblock, guest_os_kind) == 0x00D8);
    assert!(offset_of!(ShmSuperblock, _reserved_superblock) == 0x0100);
};

/// Aliasing-safe raw-pointer view over `ShmSuperblock` in `MAP_SHARED` memory (C5 fix).
///
/// Never creates `&ShmSuperblock` over concurrent shared memory: projects ONLY individual
/// `Atomic*` fields via `core::ptr::addr_of!` and reads immutable non-atomic fields via
/// `core::ptr::read_volatile`.
#[derive(Clone, Copy)]
pub struct SuperblockRef<'a> {
    ptr: *const ShmSuperblock,
    _marker: PhantomData<&'a ()>,
}

// SAFETY: `SuperblockRef` points to page-aligned `MAP_SHARED` memory valid for `'a` and
// performs only atomic or volatile accesses.
unsafe impl Send for SuperblockRef<'_> {}
// SAFETY: All interior accesses are atomic or volatile reads.
unsafe impl Sync for SuperblockRef<'_> {}

impl<'a> SuperblockRef<'a> {
    /// # Safety
    /// `ptr` must be 4096-byte aligned and valid for reads of `size_of::<ShmSuperblock>()` for `'a`.
    #[inline]
    pub const unsafe fn from_raw(ptr: *const ShmSuperblock) -> Self {
        Self {
            ptr,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub const fn as_ptr(self) -> *const ShmSuperblock {
        self.ptr
    }

    #[inline]
    pub fn magic(self) -> [u8; 4] {
        // SAFETY: `self.ptr` is valid for `'a`; non-atomic read is strictly volatile.
        unsafe { core::ptr::read_volatile(addr_of!((*self.ptr).magic)) }
    }

    #[inline]
    pub fn version(self) -> u32 {
        // SAFETY: `self.ptr` is valid for `'a`.
        unsafe { core::ptr::read_volatile(addr_of!((*self.ptr).version)) }
    }

    #[inline]
    pub fn total_shm_size(self) -> u64 {
        // SAFETY: `self.ptr` is valid for `'a`.
        unsafe { core::ptr::read_volatile(addr_of!((*self.ptr).total_shm_size)) }
    }

    #[inline]
    pub fn host_features(self) -> u64 {
        // SAFETY: `self.ptr` is valid for `'a`.
        unsafe { core::ptr::read_volatile(addr_of!((*self.ptr).host_features)) }
    }

    #[inline]
    pub fn queue_count(self) -> u32 {
        // SAFETY: `self.ptr` is valid for `'a`.
        unsafe { core::ptr::read_volatile(addr_of!((*self.ptr).queue_count)) }
    }

    #[inline]
    pub fn session_epoch(self) -> u64 {
        // SAFETY: `self.ptr` is valid for `'a`.
        unsafe { core::ptr::read_volatile(addr_of!((*self.ptr).session_epoch)) }
    }

    #[inline]
    pub fn host_state(self) -> &'a AtomicU32 {
        // SAFETY: Projects only the aligned `AtomicU32` field without forming `&ShmSuperblock`.
        unsafe { &*addr_of!((*self.ptr).host_state) }
    }

    #[inline]
    pub fn host_doorbell_mode(self) -> &'a AtomicU32 {
        // SAFETY: Projects only the aligned `AtomicU32` field.
        unsafe { &*addr_of!((*self.ptr).host_doorbell_mode) }
    }

    #[inline]
    pub fn active_features(self) -> &'a AtomicU64 {
        // SAFETY: Projects only the aligned `AtomicU64` field.
        unsafe { &*addr_of!((*self.ptr).active_features) }
    }

    #[inline]
    pub fn host_spin_budget_ns(self) -> &'a AtomicU64 {
        // SAFETY: Projects only the aligned `AtomicU64` field.
        unsafe { &*addr_of!((*self.ptr).host_spin_budget_ns) }
    }

    #[inline]
    pub fn guest_state(self) -> &'a AtomicU32 {
        // SAFETY: Projects only the aligned `AtomicU32` field.
        unsafe { &*addr_of!((*self.ptr).guest_state) }
    }

    #[inline]
    pub fn guest_requested_queues(self) -> &'a AtomicU32 {
        // SAFETY: Projects only the aligned `AtomicU32` field.
        unsafe { &*addr_of!((*self.ptr).guest_requested_queues) }
    }

    #[inline]
    pub fn guest_features(self) -> &'a AtomicU64 {
        // SAFETY: Projects only the aligned `AtomicU64` field.
        unsafe { &*addr_of!((*self.ptr).guest_features) }
    }

    #[inline]
    pub fn guest_pid_hash(self) -> &'a AtomicU64 {
        // SAFETY: Projects only the aligned `AtomicU64` field.
        unsafe { &*addr_of!((*self.ptr).guest_pid_hash) }
    }

    #[inline]
    pub fn guest_os_kind(self) -> &'a AtomicU32 {
        // SAFETY: Projects only the aligned `AtomicU32` field.
        unsafe { &*addr_of!((*self.ptr).guest_os_kind) }
    }
}

// ---------------------------------------------------------------------------
// 2. HostStatusBlock (0x1000..0x2000, 4096 B — Host-Written Mirror)
// ---------------------------------------------------------------------------

#[repr(C, align(4096))]
pub struct HostStatusBlock {
    // CL 0 (0x0000..0x0040): Session Health & Deferred Async Error Latch
    pub host_heartbeat_ns: AtomicU64,
    pub sticky_device_lost: AtomicU32,
    pub first_async_error_vk_result: AtomicI32,
    pub first_async_error_seq: AtomicU64,
    pub first_async_error_queue_op: AtomicU32,
    pub async_error_count: AtomicU32,
    pub _pad_health: [u8; 32],

    // CL 1 (0x0040..0x0080): VRAM Telemetry & Pressure
    pub vram_used_bytes: AtomicU64,
    pub vram_soft_limit_bytes: AtomicU64,
    pub vram_hard_limit_bytes: AtomicU64,
    pub vram_pressure_level: AtomicU32,
    pub _pad_vram_align: AtomicU32,
    pub vram_pressure_seq: AtomicU64,
    pub _pad_vram: [u8; 24],

    // CL 2 (0x0080..0x00C0): Present Pacing & VRR Feedback
    pub last_present_complete_id: AtomicU64,
    pub last_present_timestamp_ns: AtomicU64,
    pub encoder_queue_depth: AtomicU32,
    pub target_refresh_mhz: AtomicU32,
    pub last_encode_us: AtomicU32,
    pub pacing_flags: AtomicU32,
    pub pacing_phase_offset_ns: AtomicI64,
    pub _pad_present: [u8; 24],

    // CL 3 (0x00C0..0x0100): Reserved Telemetry
    pub _reserved_telemetry: [u8; 64],

    // CL 4..63 (0x0100..0x1000): Fast Sync / Timeline / Present ID Slots
    pub sync_slots: [AtomicU64; SYNC_SLOT_COUNT],
}

const _: () = {
    assert!(size_of::<HostStatusBlock>() == 4096);
    assert!(align_of::<HostStatusBlock>() == 4096);
    assert!(offset_of!(HostStatusBlock, host_heartbeat_ns) == 0x0000);
    assert!(offset_of!(HostStatusBlock, sticky_device_lost) == 0x0008);
    assert!(offset_of!(HostStatusBlock, first_async_error_vk_result) == 0x000C);
    assert!(offset_of!(HostStatusBlock, first_async_error_seq) == 0x0010);
    assert!(offset_of!(HostStatusBlock, first_async_error_queue_op) == 0x0018);
    assert!(offset_of!(HostStatusBlock, async_error_count) == 0x001C);
    assert!(offset_of!(HostStatusBlock, vram_used_bytes) == 0x0040);
    assert!(offset_of!(HostStatusBlock, vram_soft_limit_bytes) == 0x0048);
    assert!(offset_of!(HostStatusBlock, vram_hard_limit_bytes) == 0x0050);
    assert!(offset_of!(HostStatusBlock, vram_pressure_level) == 0x0058);
    assert!(offset_of!(HostStatusBlock, vram_pressure_seq) == 0x0060);
    assert!(offset_of!(HostStatusBlock, last_present_complete_id) == 0x0080);
    assert!(offset_of!(HostStatusBlock, last_present_timestamp_ns) == 0x0088);
    assert!(offset_of!(HostStatusBlock, encoder_queue_depth) == 0x0090);
    assert!(offset_of!(HostStatusBlock, target_refresh_mhz) == 0x0094);
    assert!(offset_of!(HostStatusBlock, last_encode_us) == 0x0098);
    assert!(offset_of!(HostStatusBlock, pacing_flags) == 0x009C);
    assert!(offset_of!(HostStatusBlock, pacing_phase_offset_ns) == 0x00A0);
    assert!(offset_of!(HostStatusBlock, _reserved_telemetry) == 0x00C0);
    assert!(offset_of!(HostStatusBlock, sync_slots) == 0x0100);
};

/// Aliasing-safe raw-pointer view over `HostStatusBlock` in `MAP_SHARED` memory (C5 fix).
///
/// Never creates `&HostStatusBlock` over concurrent shared memory: projects ONLY individual
/// `Atomic*` fields via `core::ptr::addr_of!`, leaving padding bytes completely untouched.
#[derive(Clone, Copy)]
pub struct StatusBlockRef<'a> {
    ptr: *const HostStatusBlock,
    _marker: PhantomData<&'a ()>,
}

// SAFETY: `StatusBlockRef` points to page-aligned `MAP_SHARED` memory valid for `'a` and
// performs strictly atomic accesses on individual aligned `Atomic*` fields.
unsafe impl Send for StatusBlockRef<'_> {}
// SAFETY: Concurrent atomic reads/writes across processes are sound via `addr_of!` projection.
unsafe impl Sync for StatusBlockRef<'_> {}

impl<'a> StatusBlockRef<'a> {
    /// # Safety
    /// `ptr` must be 4096-byte aligned and valid for `size_of::<HostStatusBlock>()` for `'a`.
    #[inline]
    pub const unsafe fn from_raw(ptr: *const HostStatusBlock) -> Self {
        Self {
            ptr,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub const fn as_ptr(self) -> *const HostStatusBlock {
        self.ptr
    }

    #[inline]
    pub fn host_heartbeat_ns(self) -> &'a AtomicU64 {
        // SAFETY: Projects only the aligned `AtomicU64` field.
        unsafe { &*addr_of!((*self.ptr).host_heartbeat_ns) }
    }

    #[inline]
    pub fn sticky_device_lost(self) -> &'a AtomicU32 {
        // SAFETY: Projects only the aligned `AtomicU32` field.
        unsafe { &*addr_of!((*self.ptr).sticky_device_lost) }
    }

    #[inline]
    pub fn first_async_error_vk_result(self) -> &'a AtomicI32 {
        // SAFETY: Projects only the aligned `AtomicI32` field.
        unsafe { &*addr_of!((*self.ptr).first_async_error_vk_result) }
    }

    #[inline]
    pub fn first_async_error_seq(self) -> &'a AtomicU64 {
        // SAFETY: Projects only the aligned `AtomicU64` field.
        unsafe { &*addr_of!((*self.ptr).first_async_error_seq) }
    }

    #[inline]
    pub fn first_async_error_queue_op(self) -> &'a AtomicU32 {
        // SAFETY: Projects only the aligned `AtomicU32` field.
        unsafe { &*addr_of!((*self.ptr).first_async_error_queue_op) }
    }

    #[inline]
    pub fn async_error_count(self) -> &'a AtomicU32 {
        // SAFETY: Projects only the aligned `AtomicU32` field.
        unsafe { &*addr_of!((*self.ptr).async_error_count) }
    }

    #[inline]
    pub fn vram_used_bytes(self) -> &'a AtomicU64 {
        // SAFETY: Projects only the aligned `AtomicU64` field.
        unsafe { &*addr_of!((*self.ptr).vram_used_bytes) }
    }

    #[inline]
    pub fn vram_soft_limit_bytes(self) -> &'a AtomicU64 {
        // SAFETY: Projects only the aligned `AtomicU64` field.
        unsafe { &*addr_of!((*self.ptr).vram_soft_limit_bytes) }
    }

    #[inline]
    pub fn vram_hard_limit_bytes(self) -> &'a AtomicU64 {
        // SAFETY: Projects only the aligned `AtomicU64` field.
        unsafe { &*addr_of!((*self.ptr).vram_hard_limit_bytes) }
    }

    #[inline]
    pub fn vram_pressure_level(self) -> &'a AtomicU32 {
        // SAFETY: Projects only the aligned `AtomicU32` field.
        unsafe { &*addr_of!((*self.ptr).vram_pressure_level) }
    }

    #[inline]
    pub fn vram_pressure_seq(self) -> &'a AtomicU64 {
        // SAFETY: Projects only the aligned `AtomicU64` field.
        unsafe { &*addr_of!((*self.ptr).vram_pressure_seq) }
    }

    #[inline]
    pub fn last_present_complete_id(self) -> &'a AtomicU64 {
        // SAFETY: Projects only the aligned `AtomicU64` field.
        unsafe { &*addr_of!((*self.ptr).last_present_complete_id) }
    }

    #[inline]
    pub fn last_present_timestamp_ns(self) -> &'a AtomicU64 {
        // SAFETY: Projects only the aligned `AtomicU64` field.
        unsafe { &*addr_of!((*self.ptr).last_present_timestamp_ns) }
    }

    #[inline]
    pub fn encoder_queue_depth(self) -> &'a AtomicU32 {
        // SAFETY: Projects only the aligned `AtomicU32` field.
        unsafe { &*addr_of!((*self.ptr).encoder_queue_depth) }
    }

    #[inline]
    pub fn target_refresh_mhz(self) -> &'a AtomicU32 {
        // SAFETY: Projects only the aligned `AtomicU32` field.
        unsafe { &*addr_of!((*self.ptr).target_refresh_mhz) }
    }

    #[inline]
    pub fn last_encode_us(self) -> &'a AtomicU32 {
        // SAFETY: Projects only the aligned `AtomicU32` field.
        unsafe { &*addr_of!((*self.ptr).last_encode_us) }
    }

    #[inline]
    pub fn pacing_flags(self) -> &'a AtomicU32 {
        // SAFETY: Projects only the aligned `AtomicU32` field.
        unsafe { &*addr_of!((*self.ptr).pacing_flags) }
    }

    #[inline]
    pub fn pacing_phase_offset_ns(self) -> &'a AtomicI64 {
        // SAFETY: Projects only the aligned `AtomicI64` field.
        unsafe { &*addr_of!((*self.ptr).pacing_phase_offset_ns) }
    }

    #[inline]
    pub fn sync_slot(self, slot: u16) -> Option<&'a AtomicU64> {
        let idx = slot as usize;
        if idx >= SYNC_SLOT_COUNT {
            return None;
        }
        // SAFETY: `idx < SYNC_SLOT_COUNT`; projects only element `idx` of `sync_slots`.
        unsafe {
            let base = addr_of!((*self.ptr).sync_slots).cast::<AtomicU64>();
            Some(&*base.add(idx))
        }
    }

    #[inline]
    pub fn is_device_lost(self) -> bool {
        self.sticky_device_lost().load(Ordering::Acquire) != 0
    }

    #[inline]
    pub fn set_device_lost(self) {
        self.sticky_device_lost().store(1, Ordering::Release);
    }

    /// Mirrors an asynchronous command error into CL0 (first-error latch + counter).
    /// Host maintains authoritative state privately; this mirror is strictly write-only for host.
    #[inline]
    pub fn mirror_async_error(
        self,
        vk_result: i32,
        seq: u64,
        queue_id: u16,
        opcode: u16,
        is_first: bool,
        total_errors: u32,
    ) {
        if is_first {
            self.first_async_error_seq().store(seq, Ordering::Relaxed);
            let packed = ((queue_id as u32) << 16) | (opcode as u32);
            self.first_async_error_queue_op()
                .store(packed, Ordering::Relaxed);
            self.first_async_error_vk_result()
                .store(vk_result, Ordering::Release);
        }
        self.async_error_count()
            .store(total_errors, Ordering::Release);
    }

    #[inline]
    pub fn mirror_vram_telemetry(
        self,
        used: u64,
        soft_limit: u64,
        hard_limit: u64,
        pressure_level: u32,
        pressure_seq: u64,
    ) {
        self.vram_used_bytes().store(used, Ordering::Relaxed);
        self.vram_soft_limit_bytes()
            .store(soft_limit, Ordering::Relaxed);
        self.vram_hard_limit_bytes()
            .store(hard_limit, Ordering::Relaxed);
        self.vram_pressure_level().store(
            pressure_level.min(VRAM_PRESSURE_CRITICAL),
            Ordering::Relaxed,
        );
        self.vram_pressure_seq()
            .store(pressure_seq, Ordering::Release);
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn mirror_present_pacing(
        self,
        complete_id: u64,
        timestamp_ns: u64,
        encoder_queue_depth: u32,
        target_refresh_mhz: u32,
        last_encode_us: u32,
        pacing_flags: u32,
        phase_offset_ns: i64,
    ) {
        self.last_present_timestamp_ns()
            .store(timestamp_ns, Ordering::Relaxed);
        self.encoder_queue_depth()
            .store(encoder_queue_depth, Ordering::Relaxed);
        self.target_refresh_mhz()
            .store(target_refresh_mhz, Ordering::Relaxed);
        self.last_encode_us()
            .store(last_encode_us, Ordering::Relaxed);
        self.pacing_flags().store(pacing_flags, Ordering::Relaxed);
        self.pacing_phase_offset_ns()
            .store(phase_offset_ns, Ordering::Relaxed);
        self.last_present_complete_id()
            .store(complete_id, Ordering::Release);
    }

    #[inline]
    pub fn read_sync_slot(self, slot: u16) -> Option<u64> {
        self.sync_slot(slot).map(|a| a.load(Ordering::Acquire))
    }

    /// Monotonically advances a sync slot (`fetch_max`) so asynchronous pollers can never
    /// regress a slot value already published by a faster inline completion path.
    #[inline]
    pub fn write_sync_slot(self, slot: u16, value: u64) -> bool {
        if let Some(a) = self.sync_slot(slot) {
            a.fetch_max(value, Ordering::AcqRel);
            true
        } else {
            false
        }
    }

    /// Explicitly initializes or resets a sync slot to `value` (used on object creation or
    /// after slot quarantine/recycling when no prior waiter can observe the old slot).
    #[inline]
    pub fn reset_sync_slot(self, slot: u16, value: u64) -> bool {
        if let Some(a) = self.sync_slot(slot) {
            a.store(value, Ordering::Release);
            true
        } else {
            false
        }
    }
}

// ---------------------------------------------------------------------------
// 3. QueuePairControl (0x2000 + q * 512, 512 B = 8 CLs)
// ---------------------------------------------------------------------------

#[repr(C, align(64))]
pub struct QueuePairControl {
    // CL 0 (0x000..0x040): Immutable Geometry
    pub queue_id: u32,
    pub queue_role: u32,
    pub cmd_ring_offset: u64,
    pub cmd_ring_capacity: u64,
    pub comp_ring_offset: u64,
    pub comp_ring_capacity: u64,
    pub host_doorbell_vector: u32,
    pub guest_doorbell_vector: u32,
    pub _pad_geom: [u8; 16],

    // CL 1 (0x040..0x080): Command Ring Producer (Guest-Written)
    pub cmd_head: AtomicU64,
    pub produced_cmd_seq: AtomicU64,
    pub cmd_prod_state: AtomicU32,
    pub _pad_cmd_prod: [u8; 44],

    // CL 2 (0x080..0x0C0): Command Ring Consumer (Host-Written)
    pub cmd_tail: AtomicU64,
    pub consumed_cmd_seq: AtomicU64,
    pub cmd_cons_state: AtomicU32,
    pub _reserved_cmd_cons: u32,
    pub _pad_cmd_cons: [u8; 40],

    // CL 3 (0x0C0..0x100): Command Ring Diagnostics
    pub cmd_doorbell_kicks: AtomicU64,
    pub _pad_cmd_diag: [u8; 56],

    // CL 4 (0x100..0x140): Completion Ring Producer (Host-Written)
    pub comp_head: AtomicU64,
    pub produced_comp_seq: AtomicU64,
    pub comp_prod_state: AtomicU32,
    pub _pad_comp_prod: [u8; 44],

    // CL 5 (0x140..0x180): Completion Ring Consumer (Guest-Written)
    pub comp_tail: AtomicU64,
    pub consumed_comp_seq: AtomicU64,
    pub comp_cons_state: AtomicU32,
    pub _reserved_comp_cons: u32,
    pub _pad_comp_cons: [u8; 40],

    // CL 6 (0x180..0x1C0): Completion Ring Diagnostics
    pub comp_doorbell_kicks: AtomicU64,
    pub _pad_comp_diag: [u8; 56],

    // CL 7 (0x1C0..0x200): Reserved
    pub _reserved_queue: [u8; 64],
}

const _: () = {
    assert!(size_of::<QueuePairControl>() == 512);
    assert!(align_of::<QueuePairControl>() == 64);
    assert!(offset_of!(QueuePairControl, queue_id) == 0x000);
    assert!(offset_of!(QueuePairControl, cmd_ring_offset) == 0x008);
    assert!(offset_of!(QueuePairControl, comp_ring_offset) == 0x018);
    assert!(offset_of!(QueuePairControl, cmd_head) == 0x040);
    assert!(offset_of!(QueuePairControl, produced_cmd_seq) == 0x048);
    assert!(offset_of!(QueuePairControl, cmd_prod_state) == 0x050);
    assert!(offset_of!(QueuePairControl, cmd_tail) == 0x080);
    assert!(offset_of!(QueuePairControl, consumed_cmd_seq) == 0x088);
    assert!(offset_of!(QueuePairControl, cmd_cons_state) == 0x090);
    assert!(offset_of!(QueuePairControl, cmd_doorbell_kicks) == 0x0C0);
    assert!(offset_of!(QueuePairControl, comp_head) == 0x100);
    assert!(offset_of!(QueuePairControl, produced_comp_seq) == 0x108);
    assert!(offset_of!(QueuePairControl, comp_prod_state) == 0x110);
    assert!(offset_of!(QueuePairControl, comp_tail) == 0x140);
    assert!(offset_of!(QueuePairControl, consumed_comp_seq) == 0x148);
    assert!(offset_of!(QueuePairControl, comp_cons_state) == 0x150);
    assert!(offset_of!(QueuePairControl, comp_doorbell_kicks) == 0x180);
    assert!(offset_of!(QueuePairControl, _reserved_queue) == 0x1C0);
};

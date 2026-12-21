//! Canonical `#[repr(C)]` shared-memory, wire packet, and zero-copy present (`HPRS`) layouts.
//!
//! All structures in this module are little-endian, have zero implicit compiler padding,
//! and are verified at compile time with `size_of`, `align_of`, and `core::mem::offset_of!`
//! assertions matching Specifications 02, 04, and 05.

use bytemuck::{Pod, Zeroable};
use core::marker::PhantomData;
use core::mem::{align_of, offset_of, size_of};
use core::ptr::addr_of;
use core::sync::atomic::{AtomicI32, AtomicI64, AtomicU32, AtomicU64, Ordering};

// ---------------------------------------------------------------------------
// Global Magic Numbers, Protocol Version & Sizing Constants
// ---------------------------------------------------------------------------

pub const HELIOS_SHM_MAGIC: [u8; 4] = *b"HLOS";
pub const HELIOS_BULK_ARENA_MAGIC: [u8; 4] = *b"HLBA";
pub const HELIOS_PRESENT_MAGIC: [u8; 4] = *b"HPRS";

pub const HELIOS_PROTO_MAJOR: u16 = 1;
pub const HELIOS_PROTO_MINOR: u16 = 0;
pub const HELIOS_PROTO_VERSION: u32 =
    ((HELIOS_PROTO_MAJOR as u32) << 16) | (HELIOS_PROTO_MINOR as u32);

pub const CACHE_LINE_SIZE: usize = 64;
pub const PAGE_SIZE: usize = 4096;
pub const HUGE_PAGE_SIZE: usize = 2 * 1024 * 1024;

pub const SHM_MIN_SIZE: u64 = 64 * 1024 * 1024;
pub const SHM_DEFAULT_SIZE: u64 = 256 * 1024 * 1024;
pub const SHM_MAX_SIZE: u64 = 4 * 1024 * 1024 * 1024;

pub const MAX_QUEUES: u32 = 64;
pub const DEFAULT_QUEUE_COUNT: u32 = 4;
pub const MIN_RING_CAPACITY: u64 = 64 * 1024;
pub const DEFAULT_CMD_RING_CAP: u64 = 2 * 1024 * 1024;
pub const DEFAULT_COMP_RING_CAP: u64 = 256 * 1024;
pub const DEFAULT_BULK_PER_QUEUE: u64 = 4 * 1024 * 1024;

pub const MAX_INLINE_PACKET_CAP: u32 = 256 * 1024;
pub const MAX_STREAM_PACKET_LEN: u32 = 16 * 1024 * 1024;
pub const PRE_AUTH_MAX_PACKET_LEN: u32 = 16 * 1024;

pub const SYNC_SLOT_COUNT: usize = 480;
pub const SYNC_SLOT_NONE: u16 = u16::MAX;
pub const BULK_ARENA_HEADER_SIZE: usize = 0x5000; // 20 KiB (4 KiB aligned)
pub const QUEUE_PAIR_CONTROL_STRIDE: u32 = 512;

pub const DEFAULT_SPIN_BUDGET_NS: u64 = 50_000;

// ---------------------------------------------------------------------------
// Feature Negotiation Bitmask (u64)
// ---------------------------------------------------------------------------

pub const FEAT_COHERENT_SHM: u64 = 1 << 0;
pub const FEAT_MULTI_QUEUE: u64 = 1 << 1;
pub const FEAT_DOORBELL_EVENTFD: u64 = 1 << 2;
pub const FEAT_ZERO_COPY_PRESENT: u64 = 1 << 3;
pub const FEAT_VRAM_PRESSURE: u64 = 1 << 4;
pub const FEAT_TIMELINE_SLOTS: u64 = 1 << 5;
pub const FEAT_CUDA_PROXY: u64 = 1 << 6;
pub const FEAT_BULK_ARENA: u64 = 1 << 7;

// ---------------------------------------------------------------------------
// Handshake, Queue, Doorbell, Pressure & Pacing State Constants
// ---------------------------------------------------------------------------

pub const HOST_STATE_INIT: u32 = 0;
pub const HOST_STATE_READY: u32 = 1;
pub const HOST_STATE_ACTIVE: u32 = 2;
pub const HOST_STATE_RESETTING: u32 = 3;
pub const HOST_STATE_SHUTDOWN: u32 = 4;
pub const HOST_STATE_FAULTED: u32 = 5;

pub const GUEST_STATE_DETACHED: u32 = 0;
pub const GUEST_STATE_NEGOTIATING: u32 = 1;
pub const GUEST_STATE_ACTIVE: u32 = 2;
pub const GUEST_STATE_DETACHING: u32 = 3;

pub const GUEST_OS_UNKNOWN: u32 = 0;
pub const GUEST_OS_LINUX: u32 = 1;
pub const GUEST_OS_WINDOWS: u32 = 2;

pub const DOORBELL_MODE_SPIN_POLL: u32 = 0;
pub const DOORBELL_MODE_EVENTFD: u32 = 1;
pub const DOORBELL_MODE_IVSHMEM_MSIX: u32 = 2;
pub const DOORBELL_MODE_FUTEX: u32 = 3;

pub const QUEUE_ROLE_GENERAL: u32 = 0;
pub const QUEUE_ROLE_TRANSFER: u32 = 1;
pub const QUEUE_ROLE_CONTROL: u32 = 2;

pub const CONS_STATE_POLLING: u32 = 0;
pub const CONS_STATE_SLEEPING: u32 = 1;

pub const PROD_STATE_ACTIVE: u32 = 0;
pub const PROD_STATE_WAITING_FOR_SPACE: u32 = 1;

/// Canonical 3-level `VramPressureLevel` (Specs 02, 03, 05).
pub const VRAM_PRESSURE_NORMAL: u32 = 0;
pub const VRAM_PRESSURE_ELEVATED: u32 = 1;
pub const VRAM_PRESSURE_CRITICAL: u32 = 2;

/// `HostStatusBlock::pacing_flags` bit definitions (Specs 02 §3.2 & 04 §5.1).
pub const PACING_FLAG_CLIENT_VRR_ENABLED: u32 = 1 << 0;
pub const PACING_FLAG_ACTIVE_MODE_MASK: u32 = 0b11 << 1;
pub const PACING_FLAG_SWAPCHAIN_STATUS_MASK: u32 = 0b11 << 3;
pub const PACING_FLAG_ENCODER_OVERLOADED: u32 = 1 << 5;
pub const PACING_FLAG_DISPLAY_DISCONNECTED: u32 = 1 << 6;

// ---------------------------------------------------------------------------
// Packet Header Flags & Pad Opcode
// ---------------------------------------------------------------------------

pub const OP_NOP_PAD: u16 = 0x0000;

pub const FLAG_SYNC_REPLY: u16 = 1 << 0;
pub const FLAG_BULK_REF: u16 = 1 << 1;
pub const FLAG_INLINE_CMD_BATCH: u16 = 1 << 2;
pub const FLAG_ERROR: u16 = 1 << 3;
pub const FLAG_ASYNC_EVENT: u16 = 1 << 4;
pub const FLAG_COMPRESSED: u16 = 1 << 5;
pub const FLAG_END_OF_FRAME: u16 = 1 << 6;
/// Multi-chunk H2G bulk reply continuation flag: more fragments for the same `seq_id` follow.
pub const FLAG_MORE_FRAGMENTS: u16 = 1 << 7;

// ---------------------------------------------------------------------------
// HPRS Present IPC Constants (Specs 04 §2.5 & 05 §4.3)
// ---------------------------------------------------------------------------

pub const HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE: u16 = 1;
pub const HPRS_MSG_PRESENT_SLOT: u16 = 2;
pub const HPRS_MSG_PRESENT_ACK: u16 = 3;
pub const HPRS_MSG_UNREGISTER_SURFACE: u16 = 4;

pub const REG_FLAG_OPAQUE_FD: u16 = 1 << 0;
pub const REG_FLAG_HAS_TIMELINE_SEM: u16 = 1 << 1;
pub const REG_FLAG_MULTI_PLANE: u16 = 1 << 2;

pub const PRESENT_FLAG_FORCE_IDR: u16 = 1 << 0;
pub const PRESENT_FLAG_RESIZE_PENDING: u16 = 1 << 1;
pub const PRESENT_FLAG_HAS_SYNC_FD: u16 = 1 << 2;
pub const PRESENT_FLAG_HDR10: u16 = 1 << 3;

pub const PRESENT_ACK_STATUS_OK: u16 = 0;
pub const PRESENT_ACK_STATUS_FALLBACK_STAGING: u16 = 1;
pub const PRESENT_ACK_STATUS_SURFACE_NOT_FOUND: u16 = 2;

pub const PRESENT_ACK_RESERVED_CLIENT_VRR: u32 = 1 << 0;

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
        self.vram_pressure_level()
            .store(pressure_level.min(VRAM_PRESSURE_CRITICAL), Ordering::Relaxed);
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
        self.last_encode_us().store(last_encode_us, Ordering::Relaxed);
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

// ---------------------------------------------------------------------------
// 4. Unified Wire Packet Header (32 B, Pod)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct HeliosPacketHeader {
    pub total_len: u32,
    pub opcode: u16,
    pub flags: u16,
    pub seq_id: u64,
    pub context_id: u64,
    pub payload_len: u32,
    pub crc32c: u32,
}

const _: () = {
    assert!(size_of::<HeliosPacketHeader>() == 32);
    assert!(align_of::<HeliosPacketHeader>() == 8);
    assert!(offset_of!(HeliosPacketHeader, total_len) == 0);
    assert!(offset_of!(HeliosPacketHeader, opcode) == 4);
    assert!(offset_of!(HeliosPacketHeader, flags) == 6);
    assert!(offset_of!(HeliosPacketHeader, seq_id) == 8);
    assert!(offset_of!(HeliosPacketHeader, context_id) == 16);
    assert!(offset_of!(HeliosPacketHeader, payload_len) == 24);
    assert!(offset_of!(HeliosPacketHeader, crc32c) == 28);
};

impl HeliosPacketHeader {
    pub const SIZE: usize = 32;

    #[inline]
    pub const fn new_shm(
        opcode: u16,
        flags: u16,
        seq_id: u64,
        context_id: u64,
        payload_len: u32,
        crc32c: u32,
    ) -> Self {
        let total = crate::align_up_8_u64(32u64 + payload_len as u64) as u32;
        Self {
            total_len: total,
            opcode,
            flags,
            seq_id,
            context_id,
            payload_len,
            crc32c,
        }
    }

    #[inline]
    pub const fn new_stream(
        opcode: u16,
        flags: u16,
        seq_id: u64,
        context_id: u64,
        payload_len: u32,
        crc32c: u32,
    ) -> Self {
        Self {
            total_len: 32u32.saturating_add(payload_len),
            opcode,
            flags,
            seq_id,
            context_id,
            payload_len,
            crc32c,
        }
    }

    #[inline]
    pub fn to_le_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..4].copy_from_slice(&self.total_len.to_le_bytes());
        out[4..6].copy_from_slice(&self.opcode.to_le_bytes());
        out[6..8].copy_from_slice(&self.flags.to_le_bytes());
        out[8..16].copy_from_slice(&self.seq_id.to_le_bytes());
        out[16..24].copy_from_slice(&self.context_id.to_le_bytes());
        out[24..28].copy_from_slice(&self.payload_len.to_le_bytes());
        out[28..32].copy_from_slice(&self.crc32c.to_le_bytes());
        out
    }

    #[inline]
    pub fn from_le_bytes(b: &[u8; 32]) -> Self {
        Self {
            total_len: u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            opcode: u16::from_le_bytes([b[4], b[5]]),
            flags: u16::from_le_bytes([b[6], b[7]]),
            seq_id: u64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
            context_id: u64::from_le_bytes([
                b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23],
            ]),
            payload_len: u32::from_le_bytes([b[24], b[25], b[26], b[27]]),
            crc32c: u32::from_le_bytes([b[28], b[29], b[30], b[31]]),
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Bulk Data Arena Header & Descriptor (HLBA, 20 KiB + 16 B Ref)
// ---------------------------------------------------------------------------

#[repr(C, align(64))]
pub struct BulkSubArenaControl {
    // CL 0 (0x00..0x40): Immutable Geometry + Producer cursor
    pub offset: u64,
    pub capacity: u64,
    pub head: AtomicU64,
    pub _pad_prod: [u8; 40],

    // CL 1 (0x40..0x80): Consumer cursor (separate cache line)
    pub tail: AtomicU64,
    pub _pad_cons: [u8; 56],
}

const _: () = {
    assert!(size_of::<BulkSubArenaControl>() == 128);
    assert!(align_of::<BulkSubArenaControl>() == 64);
    assert!(offset_of!(BulkSubArenaControl, offset) == 0x00);
    assert!(offset_of!(BulkSubArenaControl, capacity) == 0x08);
    assert!(offset_of!(BulkSubArenaControl, head) == 0x10);
    assert!(offset_of!(BulkSubArenaControl, tail) == 0x40);
};

#[repr(C, align(64))]
pub struct BulkQueueControl {
    pub g2h: BulkSubArenaControl,
    pub h2g: BulkSubArenaControl,
}

const _: () = {
    assert!(size_of::<BulkQueueControl>() == 256);
    assert!(align_of::<BulkQueueControl>() == 64);
    assert!(offset_of!(BulkQueueControl, g2h) == 0x00);
    assert!(offset_of!(BulkQueueControl, h2g) == 0x80);
};

#[repr(C, align(4096))]
pub struct BulkArenaHeader {
    // CL 0 (0x0000..0x0040): Immutable Arena Metadata
    pub magic: [u8; 4],
    pub version: u32,
    pub queue_count: u32,
    pub max_slice_divisor: u32,
    pub total_arena_size: u64,
    pub data_offset_rel: u64,
    pub _pad_meta: [u8; 32],

    // 0x0040..0x4040 (16384 B): Per-queue dual-SPSC control blocks
    pub queues: [BulkQueueControl; 64],

    // 0x4040..0x5000 (4032 B): Tail pad to 20 KiB
    pub _pad_tail: [u8; 4032],
}

const _: () = {
    assert!(size_of::<BulkArenaHeader>() == BULK_ARENA_HEADER_SIZE);
    assert!(align_of::<BulkArenaHeader>() == 4096);
    assert!(offset_of!(BulkArenaHeader, magic) == 0x0000);
    assert!(offset_of!(BulkArenaHeader, version) == 0x0004);
    assert!(offset_of!(BulkArenaHeader, queue_count) == 0x0008);
    assert!(offset_of!(BulkArenaHeader, max_slice_divisor) == 0x000C);
    assert!(offset_of!(BulkArenaHeader, total_arena_size) == 0x0010);
    assert!(offset_of!(BulkArenaHeader, data_offset_rel) == 0x0018);
    assert!(offset_of!(BulkArenaHeader, queues) == 0x0040);
    assert!(offset_of!(BulkArenaHeader, _pad_tail) == 0x4040);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct BulkArenaRef {
    pub offset: u64,
    pub len: u32,
    pub arena_epoch: u16,
    pub flags: u16,
}

const _: () = {
    assert!(size_of::<BulkArenaRef>() == 16);
    assert!(align_of::<BulkArenaRef>() == 8);
    assert!(offset_of!(BulkArenaRef, offset) == 0);
    assert!(offset_of!(BulkArenaRef, len) == 8);
    assert!(offset_of!(BulkArenaRef, arena_epoch) == 12);
    assert!(offset_of!(BulkArenaRef, flags) == 14);
};

impl BulkArenaRef {
    pub const SIZE: usize = 16;

    #[inline]
    pub fn to_le_bytes(&self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&self.offset.to_le_bytes());
        out[8..12].copy_from_slice(&self.len.to_le_bytes());
        out[12..14].copy_from_slice(&self.arena_epoch.to_le_bytes());
        out[14..16].copy_from_slice(&self.flags.to_le_bytes());
        out
    }

    #[inline]
    pub fn from_le_bytes(b: &[u8; 16]) -> Self {
        Self {
            offset: u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            len: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            arena_epoch: u16::from_le_bytes([b[12], b[13]]),
            flags: u16::from_le_bytes([b[14], b[15]]),
        }
    }
}

// ---------------------------------------------------------------------------
// 6. HPRS Zero-Copy Present IPC Structs (Specs 04 §2.5 & 05 §4.3)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct RegisterSwapchainImage {
    pub magic: [u8; 4],
    pub msg_type: u16,
    pub flags: u16,
    pub vm_id_hash: u64,
    pub vm_id: [u8; 64],
    pub surface_id: u64,
    pub image_index: u32,
    pub width: u32,
    pub height: u32,
    pub vk_format: i32,
    pub drm_fourcc: u32,
    pub _pad_fourcc: u32,
    pub drm_modifier: u64,
    pub stride: u32,
    pub plane_count: u8,
    pub _pad_stride: [u8; 3],
    pub offset: u64,
    pub allocation_size: u64,
    pub memory_type_index: u32,
    pub gpu_index: u32,
}

const _: () = {
    assert!(size_of::<RegisterSwapchainImage>() == 152);
    assert!(align_of::<RegisterSwapchainImage>() == 8);
    assert!(offset_of!(RegisterSwapchainImage, magic) == 0);
    assert!(offset_of!(RegisterSwapchainImage, msg_type) == 4);
    assert!(offset_of!(RegisterSwapchainImage, flags) == 6);
    assert!(offset_of!(RegisterSwapchainImage, vm_id_hash) == 8);
    assert!(offset_of!(RegisterSwapchainImage, vm_id) == 16);
    assert!(offset_of!(RegisterSwapchainImage, surface_id) == 80);
    assert!(offset_of!(RegisterSwapchainImage, image_index) == 88);
    assert!(offset_of!(RegisterSwapchainImage, width) == 92);
    assert!(offset_of!(RegisterSwapchainImage, height) == 96);
    assert!(offset_of!(RegisterSwapchainImage, vk_format) == 100);
    assert!(offset_of!(RegisterSwapchainImage, drm_fourcc) == 104);
    assert!(offset_of!(RegisterSwapchainImage, _pad_fourcc) == 108);
    assert!(offset_of!(RegisterSwapchainImage, drm_modifier) == 112);
    assert!(offset_of!(RegisterSwapchainImage, stride) == 120);
    assert!(offset_of!(RegisterSwapchainImage, plane_count) == 124);
    assert!(offset_of!(RegisterSwapchainImage, _pad_stride) == 125);
    assert!(offset_of!(RegisterSwapchainImage, offset) == 128);
    assert!(offset_of!(RegisterSwapchainImage, allocation_size) == 136);
    assert!(offset_of!(RegisterSwapchainImage, memory_type_index) == 144);
    assert!(offset_of!(RegisterSwapchainImage, gpu_index) == 148);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct ExtraPlaneLayout {
    pub offset: u64,
    pub stride: u32,
    pub _pad: u32,
}

const _: () = {
    assert!(size_of::<ExtraPlaneLayout>() == 16);
    assert!(align_of::<ExtraPlaneLayout>() == 8);
    assert!(offset_of!(ExtraPlaneLayout, offset) == 0);
    assert!(offset_of!(ExtraPlaneLayout, stride) == 8);
    assert!(offset_of!(ExtraPlaneLayout, _pad) == 12);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct PresentSlot {
    pub magic: [u8; 4],
    pub msg_type: u16,
    pub flags: u16,
    pub vm_id_hash: u64,
    pub surface_id: u64,
    pub image_index: u32,
    pub reserved: u32,
    pub wait_timeline_value: u64,
    pub signal_timeline_value: u64,
    pub present_id: u64,
    pub guest_submit_ns: u64,
}

const _: () = {
    assert!(size_of::<PresentSlot>() == 64);
    assert!(align_of::<PresentSlot>() == 8);
    assert!(offset_of!(PresentSlot, magic) == 0);
    assert!(offset_of!(PresentSlot, msg_type) == 4);
    assert!(offset_of!(PresentSlot, flags) == 6);
    assert!(offset_of!(PresentSlot, vm_id_hash) == 8);
    assert!(offset_of!(PresentSlot, surface_id) == 16);
    assert!(offset_of!(PresentSlot, image_index) == 24);
    assert!(offset_of!(PresentSlot, reserved) == 28);
    assert!(offset_of!(PresentSlot, wait_timeline_value) == 32);
    assert!(offset_of!(PresentSlot, signal_timeline_value) == 40);
    assert!(offset_of!(PresentSlot, present_id) == 48);
    assert!(offset_of!(PresentSlot, guest_submit_ns) == 56);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct PresentAck {
    pub magic: [u8; 4],
    pub msg_type: u16,
    pub status: u16,
    pub surface_id: u64,
    pub image_index: u32,
    pub encoder_queue_depth: u32,
    pub present_id: u64,
    pub encode_complete_ns: u64,
    pub target_refresh_mhz: u32,
    pub reserved: u32,
}

const _: () = {
    assert!(size_of::<PresentAck>() == 48);
    assert!(align_of::<PresentAck>() == 8);
    assert!(offset_of!(PresentAck, magic) == 0);
    assert!(offset_of!(PresentAck, msg_type) == 4);
    assert!(offset_of!(PresentAck, status) == 6);
    assert!(offset_of!(PresentAck, surface_id) == 8);
    assert!(offset_of!(PresentAck, image_index) == 16);
    assert!(offset_of!(PresentAck, encoder_queue_depth) == 20);
    assert!(offset_of!(PresentAck, present_id) == 24);
    assert!(offset_of!(PresentAck, encode_complete_ns) == 32);
    assert!(offset_of!(PresentAck, target_refresh_mhz) == 40);
    assert!(offset_of!(PresentAck, reserved) == 44);
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct UnregisterSurface {
    pub magic: [u8; 4],
    pub msg_type: u16,
    pub flags: u16,
    pub vm_id_hash: u64,
    pub surface_id: u64,
}

const _: () = {
    assert!(size_of::<UnregisterSurface>() == 24);
    assert!(align_of::<UnregisterSurface>() == 8);
    assert!(offset_of!(UnregisterSurface, magic) == 0);
    assert!(offset_of!(UnregisterSurface, msg_type) == 4);
    assert!(offset_of!(UnregisterSurface, flags) == 6);
    assert!(offset_of!(UnregisterSurface, vm_id_hash) == 8);
    assert!(offset_of!(UnregisterSurface, surface_id) == 16);
};

// ---------------------------------------------------------------------------
// 7. Geometry Computation (Host-Private Cached Layout)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ShmLayoutConfig {
    pub total_shm_size: u64,
    pub queue_count: u32,
    pub cmd_ring_capacity: u64,
    pub comp_ring_capacity: u64,
    pub bulk_per_queue_bytes: u64,
    pub coherent_heap_align: u32,
    pub host_features: u64,
    pub doorbell_mode: u32,
    pub spin_budget_ns: u64,
    pub session_epoch: u64,
}

impl Default for ShmLayoutConfig {
    fn default() -> Self {
        Self {
            total_shm_size: SHM_DEFAULT_SIZE,
            queue_count: DEFAULT_QUEUE_COUNT,
            cmd_ring_capacity: DEFAULT_CMD_RING_CAP,
            comp_ring_capacity: DEFAULT_COMP_RING_CAP,
            bulk_per_queue_bytes: DEFAULT_BULK_PER_QUEUE,
            coherent_heap_align: HUGE_PAGE_SIZE as u32,
            host_features: FEAT_COHERENT_SHM
                | FEAT_MULTI_QUEUE
                | FEAT_ZERO_COPY_PRESENT
                | FEAT_VRAM_PRESSURE
                | FEAT_TIMELINE_SLOTS
                | FEAT_BULK_ARENA,
            // C4 fix: Cross-VM ivshmem cannot share Linux kernel futex wait queues across
            // distinct guest/host kernels; default to adaptive SPIN_POLL (+ optional DoorbellKicker).
            // Same-kernel local tests may opt into DOORBELL_MODE_FUTEX explicitly.
            doorbell_mode: DOORBELL_MODE_SPIN_POLL,
            spin_budget_ns: DEFAULT_SPIN_BUDGET_NS,
            session_epoch: 1,
        }
    }
}

impl ShmLayoutConfig {
    /// Compact geometry suitable for fast unit tests & microbenchmarks without allocating 64+ MiB.
    pub fn compact_for_testing(queue_count: u32) -> Self {
        Self {
            total_shm_size: 4 * 1024 * 1024,
            queue_count,
            cmd_ring_capacity: MIN_RING_CAPACITY,
            comp_ring_capacity: MIN_RING_CAPACITY,
            bulk_per_queue_bytes: 256 * 1024,
            coherent_heap_align: PAGE_SIZE as u32,
            host_features: FEAT_COHERENT_SHM
                | FEAT_MULTI_QUEUE
                | FEAT_VRAM_PRESSURE
                | FEAT_TIMELINE_SLOTS
                | FEAT_BULK_ARENA,
            doorbell_mode: DOORBELL_MODE_SPIN_POLL,
            spin_budget_ns: 10_000,
            session_epoch: 1,
        }
    }

    /// Opt-in helper for same-kernel local tests/benchmarks that wish to exercise `FUTEX_WAIT`/`FUTEX_WAKE`.
    pub fn with_same_kernel_futex(mut self) -> Self {
        self.doorbell_mode = DOORBELL_MODE_FUTEX;
        self
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QueueRingGeometry {
    pub queue_id: u32,
    pub queue_role: u32,
    pub cmd_ring_offset: u64,
    pub cmd_ring_capacity: u64,
    pub comp_ring_offset: u64,
    pub comp_ring_capacity: u64,
    pub g2h_arena_offset: u64,
    pub g2h_arena_capacity: u64,
    pub h2g_arena_offset: u64,
    pub h2g_arena_capacity: u64,
}

/// Host-private cached SHM geometry (host NEVER re-reads geometry from SHM after init).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputedShmGeometry {
    pub total_shm_size: u64,
    pub queue_count: u32,
    pub status_block_offset: u64,
    pub status_block_size: u64,
    pub queue_table_offset: u64,
    pub queue_table_size: u64,
    pub rings_offset: u64,
    pub rings_size: u64,
    pub bulk_arena_offset: u64,
    pub bulk_arena_size: u64,
    pub coherent_heap_offset: u64,
    pub coherent_heap_size: u64,
    pub coherent_heap_align: u32,
    pub max_inline_packet_bytes: u32,
    pub queues: Vec<QueueRingGeometry>,
}

impl ComputedShmGeometry {
    pub fn compute(cfg: &ShmLayoutConfig) -> Result<Self, crate::ShmError> {
        if cfg.queue_count == 0 || cfg.queue_count > MAX_QUEUES {
            return Err(crate::ShmError::InvalidConfig(format!(
                "queue_count {} out of 1..={MAX_QUEUES}",
                cfg.queue_count
            )));
        }
        if !cfg.total_shm_size.is_multiple_of(PAGE_SIZE as u64) || cfg.total_shm_size > SHM_MAX_SIZE {
            return Err(crate::ShmError::InvalidConfig(format!(
                "total_shm_size {} must be page-aligned and <= {SHM_MAX_SIZE}",
                cfg.total_shm_size
            )));
        }
        if !cfg.cmd_ring_capacity.is_power_of_two() || cfg.cmd_ring_capacity < MIN_RING_CAPACITY {
            return Err(crate::ShmError::InvalidConfig(format!(
                "cmd_ring_capacity {} must be power of two >= {MIN_RING_CAPACITY}",
                cfg.cmd_ring_capacity
            )));
        }
        if !cfg.comp_ring_capacity.is_power_of_two() || cfg.comp_ring_capacity < MIN_RING_CAPACITY {
            return Err(crate::ShmError::InvalidConfig(format!(
                "comp_ring_capacity {} must be power of two >= {MIN_RING_CAPACITY}",
                cfg.comp_ring_capacity
            )));
        }
        let coh_align = (cfg.coherent_heap_align as u64).max(PAGE_SIZE as u64);
        if !coh_align.is_power_of_two() {
            return Err(crate::ShmError::InvalidConfig(format!(
                "coherent_heap_align {coh_align} must be a power of two"
            )));
        }

        let status_block_offset = 0x1000u64;
        let status_block_size = 0x1000u64;
        let queue_table_offset = 0x2000u64;
        let queue_table_size =
            crate::align_up_4096_u64(cfg.queue_count as u64 * QUEUE_PAIR_CONTROL_STRIDE as u64);

        let rings_offset = queue_table_offset + queue_table_size;
        let per_queue_rings = cfg
            .cmd_ring_capacity
            .checked_add(cfg.comp_ring_capacity)
            .ok_or_else(|| crate::ShmError::InvalidConfig("ring size overflow".into()))?;
        let rings_size = per_queue_rings
            .checked_mul(cfg.queue_count as u64)
            .ok_or_else(|| crate::ShmError::InvalidConfig("rings_size overflow".into()))?;
        let rings_end = rings_offset
            .checked_add(rings_size)
            .ok_or_else(|| crate::ShmError::InvalidConfig("rings_end overflow".into()))?;

        let bulk_enabled = (cfg.host_features & FEAT_BULK_ARENA) != 0 && cfg.bulk_per_queue_bytes > 0;
        let (bulk_arena_offset, bulk_arena_size, g2h_cap, h2g_cap, after_bulk) = if bulk_enabled {
            let g2h = crate::align_down_4096_u64(cfg.bulk_per_queue_bytes / 2);
            let h2g = crate::align_down_4096_u64(cfg.bulk_per_queue_bytes - g2h);
            if g2h < 8192 || h2g < 8192 {
                return Err(crate::ShmError::InvalidConfig(
                    "bulk_per_queue_bytes too small (each direction needs >= 8 KiB)".into(),
                ));
            }
            let total_data = (g2h + h2g)
                .checked_mul(cfg.queue_count as u64)
                .ok_or_else(|| crate::ShmError::InvalidConfig("bulk arena overflow".into()))?;
            let arena_size = BULK_ARENA_HEADER_SIZE as u64 + total_data;
            let align = if arena_size >= 4 * 1024 * 1024 && cfg.total_shm_size >= 16 * 1024 * 1024 {
                HUGE_PAGE_SIZE as u64
            } else {
                PAGE_SIZE as u64
            };
            let arena_off = crate::align_up_u64(rings_end, align);
            let end = arena_off
                .checked_add(arena_size)
                .ok_or_else(|| crate::ShmError::InvalidConfig("bulk arena end overflow".into()))?;
            (arena_off, arena_size, g2h, h2g, end)
        } else {
            (0, 0, 0, 0, rings_end)
        };

        if after_bulk > cfg.total_shm_size {
            return Err(crate::ShmError::InvalidConfig(format!(
                "SHM too small: need at least {after_bulk} bytes, got {}",
                cfg.total_shm_size
            )));
        }

        let (coherent_heap_offset, coherent_heap_size) =
            if (cfg.host_features & FEAT_COHERENT_SHM) != 0 {
                let off = crate::align_up_u64(after_bulk, coh_align);
                if off < cfg.total_shm_size {
                    let rem = cfg.total_shm_size - off;
                    let size = rem & !(coh_align - 1);
                    if size >= coh_align {
                        (off, size)
                    } else {
                        (0, 0)
                    }
                } else {
                    (0, 0)
                }
            } else {
                (0, 0)
            };

        let max_inline_packet_bytes = (cfg.cmd_ring_capacity / 4)
            .min(MAX_INLINE_PACKET_CAP as u64) as u32;

        let mut queues = Vec::with_capacity(cfg.queue_count as usize);
        let mut ring_cursor = rings_offset;
        let mut arena_cursor = if bulk_enabled {
            bulk_arena_offset + BULK_ARENA_HEADER_SIZE as u64
        } else {
            0
        };
        for q in 0..cfg.queue_count {
            let cmd_off = ring_cursor;
            ring_cursor += cfg.cmd_ring_capacity;
            let comp_off = ring_cursor;
            ring_cursor += cfg.comp_ring_capacity;

            let (g2h_off, h2g_off) = if bulk_enabled {
                let g = arena_cursor;
                arena_cursor += g2h_cap;
                let h = arena_cursor;
                arena_cursor += h2g_cap;
                (g, h)
            } else {
                (0, 0)
            };

            queues.push(QueueRingGeometry {
                queue_id: q,
                queue_role: if q == 0 {
                    QUEUE_ROLE_CONTROL
                } else {
                    QUEUE_ROLE_GENERAL
                },
                cmd_ring_offset: cmd_off,
                cmd_ring_capacity: cfg.cmd_ring_capacity,
                comp_ring_offset: comp_off,
                comp_ring_capacity: cfg.comp_ring_capacity,
                g2h_arena_offset: g2h_off,
                g2h_arena_capacity: g2h_cap,
                h2g_arena_offset: h2g_off,
                h2g_arena_capacity: h2g_cap,
            });
        }

        Ok(Self {
            total_shm_size: cfg.total_shm_size,
            queue_count: cfg.queue_count,
            status_block_offset,
            status_block_size,
            queue_table_offset,
            queue_table_size,
            rings_offset,
            rings_size,
            bulk_arena_offset,
            bulk_arena_size,
            coherent_heap_offset,
            coherent_heap_size,
            coherent_heap_align: coh_align as u32,
            max_inline_packet_bytes,
            queues,
        })
    }
}

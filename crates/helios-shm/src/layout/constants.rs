//! SHM magic numbers, sizing constants, feature negotiation bits, and state/flag constants.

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
/// Active spin budget floor on Windows guests in `SpinPoll` mode (2 ms).
/// Keeps sub-2 ms Vulkan SHM RPC bursts in the ~5-50 us latency regime instead of
/// falling into OS waitable timer wakeups (~0.5 ms granularity), while idle queues
/// still transition cleanly into high-resolution sleep.
pub const WINDOWS_DEFAULT_SPIN_BUDGET_NS: u64 = 2_000_000;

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
pub const HPRS_MSG_SET_CURSOR: u16 = 5;

pub const CURSOR_FLAG_VISIBLE: u16 = 1 << 0;
pub const MAX_HPRS_CURSOR_DIM: u16 = 128;

pub const REG_FLAG_OPAQUE_FD: u16 = 1 << 0;
pub const REG_FLAG_HAS_TIMELINE_SEM: u16 = 1 << 1;
pub const REG_FLAG_MULTI_PLANE: u16 = 1 << 2;
/// `RegisterSwapchainImage` carries a 16-byte `VkPhysicalDeviceIDProperties::deviceUUID` at offset 152 (total 168 B).
pub const REG_FLAG_HAS_DEVICE_UUID: u16 = 1 << 3;

pub const PRESENT_FLAG_FORCE_IDR: u16 = 1 << 0;
pub const PRESENT_FLAG_RESIZE_PENDING: u16 = 1 << 1;
pub const PRESENT_FLAG_HAS_SYNC_FD: u16 = 1 << 2;
pub const PRESENT_FLAG_HDR10: u16 = 1 << 3;
/// Signals `infinigpu-host` to release HPRS desktop override immediately (e.g. `Hybrid` demotion).
pub const PRESENT_FLAG_DEMOTE_DESKTOP: u16 = 1 << 4;

pub const PRESENT_ACK_STATUS_OK: u16 = 0;
pub const PRESENT_ACK_STATUS_FALLBACK_STAGING: u16 = 1;
pub const PRESENT_ACK_STATUS_SURFACE_NOT_FOUND: u16 = 2;

pub const PRESENT_ACK_RESERVED_CLIENT_VRR: u32 = 1 << 0;

# Helios SHM — Canonical Wire Constants, Offsets & Power-of-2 Helpers (`no_alloc`)
# Owns:    SHM magic numbers, page/cache-line alignment constants, superblock & ring offsets
# Flow:    all helios-shm, helios-proto, helios-host, and guest ICD modules -> constants
# Failure: pure constants & total verified arithmetic helpers; never allocates or fails
# Debug:   ABI parity verified by helios-shm/tests/abi_layout_test.dm

module HeliosShmConstants
no_alloc

import std.core.bits as bits
import std.core.mem as mem

# ============================================================================
# 1. Global Magic Numbers, Protocol Version & Sizing Constants
# ============================================================================

# Magic bytes as little-endian UInt32 and individual bytes:
#   "HLOS" = [0x48, 0x4C, 0x4F, 0x53] -> 0x534F4C48 LE
#   "HLBA" = [0x48, 0x4C, 0x42, 0x41] -> 0x41424C48 LE
#   "HPRS" = [0x48, 0x50, 0x52, 0x53] -> 0x53525048 LE
#   "HLHS" = [0x48, 0x4C, 0x48, 0x53] -> 0x53484C48 LE
pub const HELIOS_SHM_MAGIC_U32: UInt32 = 0x534F4C48_u32
pub const HELIOS_BULK_ARENA_MAGIC_U32: UInt32 = 0x41424C48_u32
pub const HELIOS_PRESENT_MAGIC_U32: UInt32 = 0x53525048_u32
pub const HELIOS_SHM_DRIVER_MAGIC: UInt32 = 0x53484C48_u32

pub const HELIOS_PROTO_MAJOR: UInt16 = 1_u16
pub const HELIOS_PROTO_MINOR: UInt16 = 0_u16
pub const HELIOS_PROTO_VERSION: UInt32 = 0x00010000_u32

pub const CACHE_LINE_SIZE: UInt64 = 64_u64
pub const PAGE_SIZE: UInt64 = 4096_u64
pub const HUGE_PAGE_SIZE: UInt64 = 2097152_u64 # 2 MiB

pub const SHM_MIN_SIZE: UInt64 = 67108864_u64        # 64 MiB
pub const SHM_DEFAULT_SIZE: UInt64 = 268435456_u64   # 256 MiB
pub const SHM_MAX_SIZE: UInt64 = 4294967296_u64      # 4 GiB

pub const MAX_QUEUES: UInt32 = 64_u32
pub const DEFAULT_QUEUE_COUNT: UInt32 = 4_u32
pub const MIN_RING_CAPACITY: UInt64 = 65536_u64      # 64 KiB
pub const DEFAULT_CMD_RING_CAP: UInt64 = 2097152_u64 # 2 MiB
pub const DEFAULT_COMP_RING_CAP: UInt64 = 262144_u64 # 256 KiB
pub const DEFAULT_BULK_PER_QUEUE: UInt64 = 4194304_u64 # 4 MiB

pub const MAX_INLINE_PACKET_CAP: UInt32 = 262144_u32    # 256 KiB
pub const MAX_STREAM_PACKET_LEN: UInt32 = 16777216_u32  # 16 MiB
pub const PRE_AUTH_MAX_PACKET_LEN: UInt32 = 16384_u32   # 16 KiB

pub const SYNC_SLOT_COUNT: UInt64 = 480_u64
pub const SYNC_SLOT_UMD_START: UInt16 = 0_u16
pub const SYNC_SLOT_UMD_END: UInt16 = 320_u16
pub const SYNC_SLOT_KMD_START: UInt16 = 320_u16
pub const SYNC_SLOT_KMD_END: UInt16 = 384_u16
pub const SYNC_SLOT_WSI_START: UInt16 = 384_u16
pub const SYNC_SLOT_WSI_END: UInt16 = 480_u16
pub const SYNC_SLOT_NONE: UInt16 = 0xFFFF_u16
pub const BULK_ARENA_HEADER_SIZE: UInt64 = 0x5000_u64 # 20 KiB (4 KiB aligned)
pub const QUEUE_PAIR_CONTROL_STRIDE: UInt32 = 512_u32
pub const HELIOS_PACKET_HEADER_SIZE: UInt64 = 32_u64
pub const BULK_ARENA_REF_SIZE: UInt64 = 16_u64
pub const BULK_MIN_SUB_ARENA_SIZE: UInt64 = 8192_u64

pub const DEFAULT_SPIN_BUDGET_NS: UInt64 = 50000_u64
pub const WINDOWS_DEFAULT_SPIN_BUDGET_NS: UInt64 = 2000000_u64

# Canonical COHERENT_SHM Super-Slab Bounds
pub const COHERENT_MIN_SUPER_SLAB_SIZE: UInt64 = 16777216_u64  # 16 MiB
pub const COHERENT_MID_SUPER_SLAB_SIZE: UInt64 = 33554432_u64  # 32 MiB
pub const COHERENT_MAX_SUPER_SLAB_SIZE: UInt64 = 134217728_u64 # 128 MiB
pub const COHERENT_ADAPTIVE_THRESHOLD: UInt64 = 536870912_u64  # 512 MiB

# ============================================================================
# 2. Feature Negotiation Bitmask (UInt64)
# ============================================================================

pub const FEAT_COHERENT_SHM: UInt64 = 1_u64
pub const FEAT_MULTI_QUEUE: UInt64 = 2_u64
pub const FEAT_DOORBELL_EVENTFD: UInt64 = 4_u64
pub const FEAT_ZERO_COPY_PRESENT: UInt64 = 8_u64
pub const FEAT_VRAM_PRESSURE: UInt64 = 16_u64
pub const FEAT_TIMELINE_SLOTS: UInt64 = 32_u64
pub const FEAT_CUDA_PROXY: UInt64 = 64_u64
pub const FEAT_BULK_ARENA: UInt64 = 128_u64

# ============================================================================
# 3. Handshake, Queue, Doorbell, Pressure & Pacing State Constants
# ============================================================================

pub const HOST_STATE_INIT: UInt32 = 0_u32
pub const HOST_STATE_READY: UInt32 = 1_u32
pub const HOST_STATE_ACTIVE: UInt32 = 2_u32
pub const HOST_STATE_RESETTING: UInt32 = 3_u32
pub const HOST_STATE_SHUTDOWN: UInt32 = 4_u32
pub const HOST_STATE_FAULTED: UInt32 = 5_u32

pub const GUEST_STATE_DETACHED: UInt32 = 0_u32
pub const GUEST_STATE_NEGOTIATING: UInt32 = 1_u32
pub const GUEST_STATE_ACTIVE: UInt32 = 2_u32
pub const GUEST_STATE_DETACHING: UInt32 = 3_u32

pub const GUEST_OS_UNKNOWN: UInt32 = 0_u32
pub const GUEST_OS_LINUX: UInt32 = 1_u32
pub const GUEST_OS_WINDOWS: UInt32 = 2_u32

pub const DOORBELL_MODE_SPIN_POLL: UInt32 = 0_u32
pub const DOORBELL_MODE_EVENTFD: UInt32 = 1_u32
pub const DOORBELL_MODE_IVSHMEM_MSIX: UInt32 = 2_u32
pub const DOORBELL_MODE_FUTEX: UInt32 = 3_u32

pub const QUEUE_ROLE_GENERAL: UInt32 = 0_u32
pub const QUEUE_ROLE_TRANSFER: UInt32 = 1_u32
pub const QUEUE_ROLE_CONTROL: UInt32 = 2_u32

pub const CONS_STATE_POLLING: UInt32 = 0_u32
pub const CONS_STATE_SLEEPING: UInt32 = 1_u32

pub const PROD_STATE_ACTIVE: UInt32 = 0_u32
pub const PROD_STATE_WAITING_FOR_SPACE: UInt32 = 1_u32

pub const VRAM_PRESSURE_NORMAL: UInt32 = 0_u32
pub const VRAM_PRESSURE_ELEVATED: UInt32 = 1_u32
pub const VRAM_PRESSURE_CRITICAL: UInt32 = 2_u32

pub const PACING_FLAG_CLIENT_VRR_ENABLED: UInt32 = 1_u32
pub const PACING_FLAG_ACTIVE_MODE_MASK: UInt32 = 6_u32        # 0b11 << 1
pub const PACING_FLAG_SWAPCHAIN_STATUS_MASK: UInt32 = 24_u32  # 0b11 << 3
pub const PACING_FLAG_ENCODER_OVERLOADED: UInt32 = 32_u32     # 1 << 5
pub const PACING_FLAG_DISPLAY_DISCONNECTED: UInt32 = 64_u32   # 1 << 6

# ============================================================================
# 4. Packet Header Flags & Pad Opcode
# ============================================================================

pub const OP_NOP_PAD: UInt16 = 0x0000_u16

pub const FLAG_SYNC_REPLY: UInt16 = 1_u16
pub const FLAG_BULK_REF: UInt16 = 2_u16
pub const FLAG_INLINE_CMD_BATCH: UInt16 = 4_u16
pub const FLAG_ERROR: UInt16 = 8_u16
pub const FLAG_ASYNC_EVENT: UInt16 = 16_u16
pub const FLAG_COMPRESSED: UInt16 = 32_u16
pub const FLAG_END_OF_FRAME: UInt16 = 64_u16
pub const FLAG_MORE_FRAGMENTS: UInt16 = 128_u16

# ============================================================================
# 5. HPRS Zero-Copy Present IPC Constants
# ============================================================================

pub const HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE: UInt16 = 1_u16
pub const HPRS_MSG_PRESENT_SLOT: UInt16 = 2_u16
pub const HPRS_MSG_PRESENT_ACK: UInt16 = 3_u16
pub const HPRS_MSG_UNREGISTER_SURFACE: UInt16 = 4_u16
pub const HPRS_MSG_SET_CURSOR: UInt16 = 5_u16

pub const CURSOR_FLAG_VISIBLE: UInt16 = 1_u16
pub const MAX_HPRS_CURSOR_DIM: UInt16 = 128_u16

pub const REG_FLAG_OPAQUE_FD: UInt16 = 1_u16
pub const REG_FLAG_HAS_TIMELINE_SEM: UInt16 = 2_u16
pub const REG_FLAG_MULTI_PLANE: UInt16 = 4_u16
pub const REG_FLAG_HAS_DEVICE_UUID: UInt16 = 8_u16

pub const PRESENT_FLAG_FORCE_IDR: UInt16 = 1_u16
pub const PRESENT_FLAG_RESIZE_PENDING: UInt16 = 2_u16
pub const PRESENT_FLAG_HAS_SYNC_FD: UInt16 = 4_u16
pub const PRESENT_FLAG_HDR10: UInt16 = 8_u16
pub const PRESENT_FLAG_DEMOTE_DESKTOP: UInt16 = 16_u16
pub const HPRS_PRESENT_FLAG_PERSISTENT_DESKTOP: UInt16 = 32_u16
pub const HPRS_PRESENT_FLAG_DEMOTE_DESKTOP: UInt16 = 64_u16
pub const WDDM_DESKTOP_SURFACE_ID: UInt64 = 0xFFFF_0001_u64

pub const PRESENT_ACK_STATUS_OK: UInt16 = 0_u16
pub const PRESENT_ACK_STATUS_FALLBACK_STAGING: UInt16 = 1_u16
pub const PRESENT_ACK_STATUS_SURFACE_NOT_FOUND: UInt16 = 2_u16

pub const PRESENT_ACK_RESERVED_CLIENT_VRR: UInt32 = 1_u32

# ============================================================================
# 6. Windows `helios_shm.sys` IOCTL ABI Constants
# ============================================================================

pub const HELIOS_SHM_WIN_DEVICE_PATH: StrView = r"\\.\HeliosShm"
pub const HELIOS_SHM_DRIVER_VERSION: UInt32 = 1_u32
pub const HELIOS_SHM_CACHE_WB: UInt32 = 1_u32
pub const HELIOS_SHM_CACHE_WC: UInt32 = 2_u32
pub const MIN_HELIOS_SHM_BAR2_SIZE: UInt64 = 67108864_u64 # 64 MiB

# CTL_CODE(0x8000, 0x800..0x802, METHOD_BUFFERED=0, FILE_ANY_ACCESS=0)
pub const IOCTL_HELIOS_SHM_GET_INFO: UInt32 = 0x80002000_u32
pub const IOCTL_HELIOS_SHM_MAP: UInt32 = 0x80002004_u32
pub const IOCTL_HELIOS_SHM_UNMAP: UInt32 = 0x80002008_u32

# ============================================================================
# 7. Exact Byte Offsets inside ShmSuperblock, HostStatusBlock, QueuePairControl, BulkArenaHeader
# ============================================================================

# ShmSuperblock (0x0000..0x1000, 4096 B)
pub const SB_OFF_MAGIC: UInt64 = 0x0000_u64
pub const SB_OFF_VERSION: UInt64 = 0x0004_u64
pub const SB_OFF_TOTAL_SHM_SIZE: UInt64 = 0x0008_u64
pub const SB_OFF_HOST_FEATURES: UInt64 = 0x0010_u64
pub const SB_OFF_QUEUE_COUNT: UInt64 = 0x0018_u64
pub const SB_OFF_QUEUE_CTRL_STRIDE: UInt64 = 0x001C_u64
pub const SB_OFF_STATUS_BLOCK_OFFSET: UInt64 = 0x0020_u64
pub const SB_OFF_STATUS_BLOCK_SIZE: UInt64 = 0x0028_u64
pub const SB_OFF_QUEUE_TABLE_OFFSET: UInt64 = 0x0030_u64
pub const SB_OFF_QUEUE_TABLE_SIZE: UInt64 = 0x0038_u64
pub const SB_OFF_RINGS_OFFSET: UInt64 = 0x0040_u64
pub const SB_OFF_RINGS_SIZE: UInt64 = 0x0048_u64
pub const SB_OFF_BULK_ARENA_OFFSET: UInt64 = 0x0050_u64
pub const SB_OFF_BULK_ARENA_SIZE: UInt64 = 0x0058_u64
pub const SB_OFF_COHERENT_HEAP_OFFSET: UInt64 = 0x0060_u64
pub const SB_OFF_COHERENT_HEAP_SIZE: UInt64 = 0x0068_u64
pub const SB_OFF_COHERENT_HEAP_ALIGN: UInt64 = 0x0070_u64
pub const SB_OFF_MAX_INLINE_PACKET_BYTES: UInt64 = 0x0074_u64
pub const SB_OFF_SESSION_EPOCH: UInt64 = 0x0078_u64
pub const SB_OFF_HOST_STATE: UInt64 = 0x0080_u64
pub const SB_OFF_HOST_DOORBELL_MODE: UInt64 = 0x0084_u64
pub const SB_OFF_ACTIVE_FEATURES: UInt64 = 0x0088_u64
pub const SB_OFF_HOST_SPIN_BUDGET_NS: UInt64 = 0x0090_u64
pub const SB_OFF_GUEST_STATE: UInt64 = 0x00C0_u64
pub const SB_OFF_GUEST_REQUESTED_QUEUES: UInt64 = 0x00C4_u64
pub const SB_OFF_GUEST_FEATURES: UInt64 = 0x00C8_u64
pub const SB_OFF_GUEST_PID_HASH: UInt64 = 0x00D0_u64
pub const SB_OFF_GUEST_OS_KIND: UInt64 = 0x00D8_u64
pub const SB_OFF_RESERVED_SUPERBLOCK: UInt64 = 0x0100_u64

# HostStatusBlock (0x1000..0x2000 relative to SHM base, offsets below relative to block base)
pub const HSB_OFF_HOST_HEARTBEAT_NS: UInt64 = 0x0000_u64
pub const HSB_OFF_STICKY_DEVICE_LOST: UInt64 = 0x0008_u64
pub const HSB_OFF_FIRST_ASYNC_ERROR_VK_RESULT: UInt64 = 0x000C_u64
pub const HSB_OFF_FIRST_ASYNC_ERROR_SEQ: UInt64 = 0x0010_u64
pub const HSB_OFF_FIRST_ASYNC_ERROR_QUEUE_OP: UInt64 = 0x0018_u64
pub const HSB_OFF_ASYNC_ERROR_COUNT: UInt64 = 0x001C_u64
pub const HSB_OFF_VRAM_USED_BYTES: UInt64 = 0x0040_u64
pub const HSB_OFF_VRAM_SOFT_LIMIT_BYTES: UInt64 = 0x0048_u64
pub const HSB_OFF_VRAM_HARD_LIMIT_BYTES: UInt64 = 0x0050_u64
pub const HSB_OFF_VRAM_PRESSURE_LEVEL: UInt64 = 0x0058_u64
pub const HSB_OFF_VRAM_PRESSURE_SEQ: UInt64 = 0x0060_u64
pub const HSB_OFF_LAST_PRESENT_COMPLETE_ID: UInt64 = 0x0080_u64
pub const HSB_OFF_LAST_PRESENT_TIMESTAMP_NS: UInt64 = 0x0088_u64
pub const HSB_OFF_ENCODER_QUEUE_DEPTH: UInt64 = 0x0090_u64
pub const HSB_OFF_TARGET_REFRESH_MHZ: UInt64 = 0x0094_u64
pub const HSB_OFF_LAST_ENCODE_US: UInt64 = 0x0098_u64
pub const HSB_OFF_PACING_FLAGS: UInt64 = 0x009C_u64
pub const HSB_OFF_PACING_PHASE_OFFSET_NS: UInt64 = 0x00A0_u64
pub const HSB_OFF_RESERVED_TELEMETRY: UInt64 = 0x00C0_u64
# CL 3 (0x10C0..0x1100 SHM / 0x00C0..0x0100 relative to HostStatusBlock): WDDM KMD Sync & Scanout
pub const HSB_OFF_KMD_FENCE_COMPLETED: UInt64 = 0x00C0_u64
pub const HSB_OFF_KMD_FENCE_NODE1_COMPLETED: UInt64 = 0x00C8_u64
pub const HSB_OFF_KMD_VSYNC_SEQ: UInt64 = 0x00D0_u64
pub const HSB_OFF_KMD_IRQ_ARMED: UInt64 = 0x00D8_u64
pub const HSB_OFF_KMD_ACTIVE_PRIMARY_SURFACE_ID: UInt64 = 0x00DC_u64
pub const HSB_OFF_KMD_ACTIVE_PRESENT_ID: UInt64 = 0x00E0_u64
pub const HSB_OFF_KMD_RESERVED: UInt64 = 0x00E8_u64
pub const HSB_OFF_SYNC_SLOTS: UInt64 = 0x0100_u64

# Verified disjoint sync_slots[0..479] partition classifier:
# 0 = UMD [0..319], 1 = KMD [320..383], 2 = WSI [384..479], 3 = invalid (>= 480).
pub verified total def sync_slot_partition(slot: UInt16) -> res: UInt8
  ensures res <= 3_u8
  ensures (slot < 320_u16 ==> res == 0_u8)
  ensures (slot >= 320_u16 && slot < 384_u16 ==> res == 1_u8)
  ensures (slot >= 384_u16 && slot < 480_u16 ==> res == 2_u8)
  ensures (slot >= 480_u16 ==> res == 3_u8)

  if slot < SYNC_SLOT_UMD_END
    0_u8
  elsif slot < SYNC_SLOT_KMD_END
    1_u8
  elsif slot < SYNC_SLOT_WSI_END
    2_u8
  else
    3_u8
  end
end

# QueuePairControl (512 B = 8 cache lines)
pub const QPC_OFF_QUEUE_ID: UInt64 = 0x000_u64
pub const QPC_OFF_QUEUE_ROLE: UInt64 = 0x004_u64
pub const QPC_OFF_CMD_RING_OFFSET: UInt64 = 0x008_u64
pub const QPC_OFF_CMD_RING_CAPACITY: UInt64 = 0x010_u64
pub const QPC_OFF_COMP_RING_OFFSET: UInt64 = 0x018_u64
pub const QPC_OFF_COMP_RING_CAPACITY: UInt64 = 0x020_u64
pub const QPC_OFF_HOST_DOORBELL_VECTOR: UInt64 = 0x028_u64
pub const QPC_OFF_GUEST_DOORBELL_VECTOR: UInt64 = 0x02C_u64
pub const QPC_OFF_CMD_HEAD: UInt64 = 0x040_u64
pub const QPC_OFF_PRODUCED_CMD_SEQ: UInt64 = 0x048_u64
pub const QPC_OFF_CMD_PROD_STATE: UInt64 = 0x050_u64
pub const QPC_OFF_CMD_TAIL: UInt64 = 0x080_u64
pub const QPC_OFF_CONSUMED_CMD_SEQ: UInt64 = 0x088_u64
pub const QPC_OFF_CMD_CONS_STATE: UInt64 = 0x090_u64
pub const QPC_OFF_CMD_DOORBELL_KICKS: UInt64 = 0x0C0_u64
pub const QPC_OFF_COMP_HEAD: UInt64 = 0x100_u64
pub const QPC_OFF_PRODUCED_COMP_SEQ: UInt64 = 0x108_u64
pub const QPC_OFF_COMP_PROD_STATE: UInt64 = 0x110_u64
pub const QPC_OFF_COMP_TAIL: UInt64 = 0x140_u64
pub const QPC_OFF_CONSUMED_COMP_SEQ: UInt64 = 0x148_u64
pub const QPC_OFF_COMP_CONS_STATE: UInt64 = 0x150_u64
pub const QPC_OFF_COMP_DOORBELL_KICKS: UInt64 = 0x180_u64
pub const QPC_OFF_RESERVED_QUEUE: UInt64 = 0x1C0_u64

# BulkSubArenaControl (128 B = 2 cache lines) & BulkQueueControl (256 B) & BulkArenaHeader (0x5000 B)
pub const BSAC_OFF_OFFSET: UInt64 = 0x00_u64
pub const BSAC_OFF_CAPACITY: UInt64 = 0x08_u64
pub const BSAC_OFF_HEAD: UInt64 = 0x10_u64
pub const BSAC_OFF_TAIL: UInt64 = 0x40_u64
pub const BQC_OFF_G2H: UInt64 = 0x00_u64
pub const BQC_OFF_H2G: UInt64 = 0x80_u64
pub const BQC_STRIDE: UInt64 = 256_u64

pub const BAH_OFF_MAGIC: UInt64 = 0x0000_u64
pub const BAH_OFF_VERSION: UInt64 = 0x0004_u64
pub const BAH_OFF_QUEUE_COUNT: UInt64 = 0x0008_u64
pub const BAH_OFF_MAX_SLICE_DIVISOR: UInt64 = 0x000C_u64
pub const BAH_OFF_TOTAL_ARENA_SIZE: UInt64 = 0x0010_u64
pub const BAH_OFF_DATA_OFFSET_REL: UInt64 = 0x0018_u64
pub const BAH_OFF_QUEUES: UInt64 = 0x0040_u64
pub const BAH_OFF_PAD_TAIL: UInt64 = 0x4040_u64

# ============================================================================
# 8. Formally Verified Alignment, Power-of-2 & Bit-Packing Kernels
# ============================================================================

pub verified total def align_up_8_u64(v: UInt64) -> res: UInt64
  requires v <= UInt64::MAX - 8_u64
  ensures  res >= v && res < v + 8_u64 && (res % 8_u64) == 0_u64
  ensures  ((v % 8_u64) == 0_u64 ==> res == v)

  rem = v % 8_u64
  if rem == 0_u64
    v
  else
    v + (8_u64 - rem)
  end
end

pub verified total def align_up_64_u64(v: UInt64) -> res: UInt64
  requires v <= UInt64::MAX - 64_u64
  ensures  res >= v && res < v + 64_u64 && (res % 64_u64) == 0_u64
  ensures  ((v % 64_u64) == 0_u64 ==> res == v)

  rem = v % 64_u64
  if rem == 0_u64
    v
  else
    v + (64_u64 - rem)
  end
end

pub verified total def align_up_4096_u64(v: UInt64) -> res: UInt64
  requires v <= UInt64::MAX - 4096_u64
  ensures  res >= v && res < v + 4096_u64 && (res % 4096_u64) == 0_u64
  ensures  ((v % 4096_u64) == 0_u64 ==> res == v)

  rem = v % 4096_u64
  if rem == 0_u64
    v
  else
    v + (4096_u64 - rem)
  end
end

pub verified total def align_down_4096_u64(v: UInt64) -> res: UInt64
  ensures res <= v && v - res < 4096_u64 && (res % 4096_u64) == 0_u64

  v - (v % 4096_u64)
end

pub verified total def align_up_2m_u64(v: UInt64) -> res: UInt64
  requires v <= UInt64::MAX - 2097152_u64
  ensures  res >= v && res < v + 2097152_u64 && (res % 2097152_u64) == 0_u64

  rem = v % 2097152_u64
  if rem == 0_u64
    v
  else
    v + (2097152_u64 - rem)
  end
end

pub verified total def align_up_u64(v: UInt64, align: UInt64) -> res: UInt64
  requires align > 0_u64
  requires v <= UInt64::MAX - align
  ensures  res >= v && res < v + align
  ensures  ((v % align) == 0_u64 ==> res == v)
  ensures  ((v % align) != 0_u64 ==> res == v + (align - (v % align)))

  rem = v % align
  if rem == 0_u64
    v
  else
    v + (align - rem)
  end
end

pub verified total def align_down_u64(v: UInt64, align: UInt64) -> res: UInt64
  requires align > 0_u64
  ensures  res <= v && v - res < align && res + (v % align) == v

  v - (v % align)
end

pub verified total def is_pow2_u64?(x: UInt64) -> res: Bool
  ensures x == 0_u64 ==> !res
  ensures x == 1_u64 ==> res
  ensures x == 4096_u64 ==> res
  ensures x == 65536_u64 ==> res

  x != 0_u64 && (x & (x - 1_u64)) == 0_u64
end

pub verified total def valid_ring_capacity?(cap: UInt64) -> res: Bool
  ensures res ==> cap >= 65536_u64 && cap <= 4294967296_u64 && (cap & (cap - 1_u64)) == 0_u64
  ensures cap < 65536_u64 ==> !res

  cap >= 65536_u64 && cap <= 4294967296_u64 && (cap & (cap - 1_u64)) == 0_u64
end

pub verified total def pack_proto_version(major: UInt64, minor: UInt64) -> res: UInt64
  requires major <= 65535_u64 && minor <= 65535_u64
  ensures  res <= 4294967295_u64
  ensures  (res / 65536_u64) == major && (res % 65536_u64) == minor

  major * 65536_u64 + minor
end

pub verified total def pack_queue_op(queue_id: UInt64, opcode: UInt64) -> res: UInt64
  requires queue_id <= 65535_u64 && opcode <= 65535_u64
  ensures  res <= 4294967295_u64
  ensures  (res / 65536_u64) == queue_id && (res % 65536_u64) == opcode

  queue_id * 65536_u64 + opcode
end

pub verified total def win32_ctl_code(device_type: UInt64, function: UInt64, method: UInt64, access: UInt64) -> res: UInt64
  requires device_type <= 65535_u64 && function <= 4095_u64 && method <= 3_u64 && access <= 3_u64
  ensures  res <= 4294967295_u64
  ensures  (res % 4_u64) == method

  device_type * 65536_u64 + access * 16384_u64 + function * 4_u64 + method
end

# Non-verified fast runtime helpers (bit-ops via hardware CLZ)
pub def next_pow2_u64(x: UInt64) -> UInt64
  bits.next_pow2(x)
end

pub def floor_pow2_u64(x: UInt64) -> UInt64
  return 0_u64 if x == 0_u64
  lz = bits.clz(x)
  return 0_u64 if lz >= 64_u64
  1_u64 << (63_u64 - lz)
end

pub verified total def align_up_8_wrapping(v: UInt64) -> res: UInt64
  ensures (res % 8_u64) == 0_u64
  ensures (v <= UInt64::MAX - 8_u64 ==> (res >= v && res < v + 8_u64))
  ensures (v > UInt64::MAX - 7_u64 ==> res == 0_u64)

  if v > UInt64::MAX - 7_u64
    0_u64
  elsif v == UInt64::MAX - 7_u64
    UInt64::MAX - 7_u64
  else
    align_up_8_u64(v)
  end
end

pub verified total def align_up_64_wrapping(v: UInt64) -> res: UInt64
  ensures (res % 64_u64) == 0_u64
  ensures (v <= UInt64::MAX - 64_u64 ==> (res >= v && res < v + 64_u64))
  ensures (v > UInt64::MAX - 63_u64 ==> res == 0_u64)

  if v > UInt64::MAX - 63_u64
    0_u64
  elsif v == UInt64::MAX - 63_u64
    UInt64::MAX - 63_u64
  else
    align_up_64_u64(v)
  end
end

pub total def magic_hlos_bytes -> FixedArray[UInt8, 4]
  out: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
  out[0] = 0x48_u8 # 'H'
  out[1] = 0x4C_u8 # 'L'
  out[2] = 0x4F_u8 # 'O'
  out[3] = 0x53_u8 # 'S'
  out
end

pub total def magic_hlba_bytes -> FixedArray[UInt8, 4]
  out: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
  out[0] = 0x48_u8 # 'H'
  out[1] = 0x4C_u8 # 'L'
  out[2] = 0x42_u8 # 'B'
  out[3] = 0x41_u8 # 'A'
  out
end

pub total def magic_hprs_bytes -> FixedArray[UInt8, 4]
  out: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
  out[0] = 0x48_u8 # 'H'
  out[1] = 0x50_u8 # 'P'
  out[2] = 0x52_u8 # 'R'
  out[3] = 0x53_u8 # 'S'
  out
end

pub total def magic_eq_u32?(b: FixedArray[UInt8, 4], expected_le: UInt32) -> Bool
  v = b[0].to_u32 | (b[1].to_u32 << 8_u32) | (b[2].to_u32 << 16_u32) | (b[3].to_u32 << 24_u32)
  v == expected_le
end

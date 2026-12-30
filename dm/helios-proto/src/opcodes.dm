# Helios Protocol — Canonical Wire Opcodes, Packet Flags & 32B Header Helpers (`no_alloc`)
# Owns:    OP_CTRL_*, OP_VK_*, OP_WSI_*, OP_EVT_*, OP_CUDA_*, FLAG_*, domain classifiers
# Flow:    all Helios transports & dispatchers -> opcodes & debug_trace.opcode_name
# Failure: pure constants & total verified framing/domain invariants
# Debug:   Use `helios_proto.debug_trace.opcode_name(op)` for human-readable logging

module HeliosProtoOpcodes
no_alloc

import std.core.endian as endian
import helios_shm.layout as shm_layout

# ============================================================================
# Protocol Version, Feature Bitmask, Limits & Packet Flags
# ============================================================================

pub const HELIOS_PROTO_MAJOR: UInt16 = 1_u16
pub const HELIOS_PROTO_MINOR: UInt16 = 0_u16
pub const HELIOS_PROTO_VERSION: UInt32 = 0x0001_0000_u32

pub const HELIOS_PACKET_HEADER_SIZE: UInt64 = 32_u64
pub const BULK_ARENA_REF_SIZE: UInt64 = 16_u64
pub const WAIT_QUEUE_SEQ_PAYLOAD_SIZE: UInt64 = 16_u64

pub const MAX_INLINE_PACKET_CAP: UInt32 = 262_144_u32          # 256 KiB
pub const MAX_STREAM_PACKET_LEN: UInt32 = 16_777_216_u32       # 16 MiB
pub const PRE_AUTH_MAX_PACKET_LEN: UInt32 = 16_384_u32         # 16 KiB
pub const MAX_AUTH_STREAM_PACKET_LEN: UInt32 = 67_108_864_u32  # 64 MiB

# Feature negotiation bitmask (u64)
pub const FEAT_COHERENT_SHM: UInt64 = 1_u64
pub const FEAT_MULTI_QUEUE: UInt64 = 2_u64
pub const FEAT_DOORBELL_EVENTFD: UInt64 = 4_u64
pub const FEAT_ZERO_COPY_PRESENT: UInt64 = 8_u64
pub const FEAT_VRAM_PRESSURE: UInt64 = 16_u64
pub const FEAT_TIMELINE_SLOTS: UInt64 = 32_u64
pub const FEAT_CUDA_PROXY: UInt64 = 64_u64
pub const FEAT_BULK_ARENA: UInt64 = 128_u64

# Packet header flags (u16)
pub const FLAG_SYNC_REPLY: UInt16 = 1_u16
pub const FLAG_BULK_REF: UInt16 = 2_u16
pub const FLAG_INLINE_CMD_BATCH: UInt16 = 4_u16
pub const FLAG_ERROR: UInt16 = 8_u16
pub const FLAG_ASYNC_EVENT: UInt16 = 16_u16
pub const FLAG_COMPRESSED: UInt16 = 32_u16
pub const FLAG_END_OF_FRAME: UInt16 = 64_u16
pub const FLAG_MORE_FRAGMENTS: UInt16 = 128_u16

# ============================================================================
# Canonical Packet Opcodes (`HeliosPacketHeader.opcode: UInt16`)
# ============================================================================

# 0x0000: Ring Wrap-Around Pad Sentinel
pub const OP_NOP_PAD: UInt16 = 0x0000_u16

# 0x0001..=0x0007: Transport, Auth & Session Control
pub const OP_CTRL_AUTH_HELLO: UInt16 = 0x0001_u16
pub const OP_CTRL_AUTH_ACK: UInt16 = 0x0002_u16
pub const OP_CTRL_PING: UInt16 = 0x0003_u16
pub const OP_CTRL_CREATE_CONTEXT: UInt16 = 0x0004_u16
pub const OP_CTRL_DESTROY_CONTEXT: UInt16 = 0x0005_u16
pub const OP_CTRL_WAIT_QUEUE_SEQ: UInt16 = 0x0006_u16
pub const OP_CTRL_SHUTDOWN: UInt16 = 0x0007_u16

# 0x0100..=0x011F: Instance, Physical Device & Logical Device
pub const OP_VK_CREATE_INSTANCE: UInt16 = 0x0100_u16
pub const OP_VK_DESTROY_INSTANCE: UInt16 = 0x0101_u16
pub const OP_VK_GET_FORMAT_PROPS: UInt16 = 0x0102_u16
pub const OP_VK_GET_IMAGE_FORMAT_PROPS: UInt16 = 0x0103_u16
pub const OP_VK_GET_DESC_SET_LAYOUT_SUPPORT: UInt16 = 0x0104_u16
pub const OP_VK_CREATE_DEVICE: UInt16 = 0x0105_u16
pub const OP_VK_DESTROY_DEVICE: UInt16 = 0x0106_u16

# 0x0120..=0x014F: Memory, COHERENT_SHM & Buffers
pub const OP_VK_ALLOCATE_MEMORY: UInt16 = 0x0120_u16
pub const OP_VK_REGISTER_SHM_MEMORY: UInt16 = 0x0121_u16
pub const OP_VK_FREE_MEMORY: UInt16 = 0x0122_u16
pub const OP_VK_WRITE_MEMORY_RANGE: UInt16 = 0x0123_u16
pub const OP_VK_READ_MEMORY_RANGE: UInt16 = 0x0124_u16
pub const OP_VK_GET_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS: UInt16 = 0x0125_u16
pub const OP_VK_CREATE_BUFFER: UInt16 = 0x0128_u16
pub const OP_VK_DESTROY_BUFFER: UInt16 = 0x0129_u16
pub const OP_VK_GET_BUFFER_MEM_REQS: UInt16 = 0x012A_u16
pub const OP_VK_BIND_BUFFER_MEMORY2: UInt16 = 0x012B_u16
pub const OP_VK_GET_BUFFER_DEVICE_ADDRESS: UInt16 = 0x012C_u16
pub const OP_VK_CREATE_BUFFER_VIEW: UInt16 = 0x012D_u16
pub const OP_VK_DESTROY_BUFFER_VIEW: UInt16 = 0x012E_u16
pub const OP_VK_GET_BUFFER_OPAQUE_CAPTURE_ADDRESS: UInt16 = 0x012F_u16

# 0x0150..=0x017F: Images, Views & Samplers
pub const OP_VK_CREATE_IMAGE: UInt16 = 0x0150_u16
pub const OP_VK_DESTROY_IMAGE: UInt16 = 0x0151_u16
pub const OP_VK_GET_IMAGE_MEM_REQS: UInt16 = 0x0152_u16
pub const OP_VK_GET_IMAGE_SUBRESOURCE_LAYOUT: UInt16 = 0x0153_u16
pub const OP_VK_BIND_IMAGE_MEMORY2: UInt16 = 0x0154_u16
pub const OP_VK_CREATE_IMAGE_VIEW: UInt16 = 0x0155_u16
pub const OP_VK_DESTROY_IMAGE_VIEW: UInt16 = 0x0156_u16
pub const OP_VK_CREATE_SAMPLER: UInt16 = 0x0157_u16
pub const OP_VK_DESTROY_SAMPLER: UInt16 = 0x0158_u16
pub const OP_VK_CREATE_SAMPLER_YCBCR: UInt16 = 0x0159_u16
pub const OP_VK_DESTROY_SAMPLER_YCBCR: UInt16 = 0x015A_u16
pub const OP_VK_GET_DEVICE_IMAGE_MEM_REQS: UInt16 = 0x015B_u16
pub const OP_VK_GET_DEVICE_IMAGE_SUBRESOURCE_LAYOUT: UInt16 = 0x015C_u16
# 0x0160..=0x0164: Cross-Process Shared Surface & Shared Sync (RFC-0003 HOST-03)
pub const OP_VK_EXPORT_SHARED_SURFACE: UInt16 = 0x0160_u16
pub const OP_VK_IMPORT_SHARED_SURFACE: UInt16 = 0x0161_u16
pub const OP_VK_SYNC_SHARED_SURFACE: UInt16 = 0x0162_u16
pub const OP_VK_EXPORT_SHARED_SYNC: UInt16 = 0x0163_u16
pub const OP_VK_IMPORT_SHARED_SYNC: UInt16 = 0x0164_u16

# 0x0180..=0x01BF: Shaders, Descriptors & Pipelines
pub const OP_VK_CREATE_SHADER_MODULE: UInt16 = 0x0180_u16
pub const OP_VK_CREATE_SHADER_MODULE_BY_HASH: UInt16 = 0x0181_u16
pub const OP_VK_DESTROY_SHADER_MODULE: UInt16 = 0x0182_u16
pub const OP_VK_CREATE_DESC_SET_LAYOUT: UInt16 = 0x0184_u16
pub const OP_VK_DESTROY_DESC_SET_LAYOUT: UInt16 = 0x0185_u16
pub const OP_VK_CREATE_DESC_POOL: UInt16 = 0x0186_u16
pub const OP_VK_DESTROY_DESC_POOL: UInt16 = 0x0187_u16
pub const OP_VK_RESET_DESC_POOL: UInt16 = 0x0188_u16
pub const OP_VK_ALLOCATE_DESC_SETS: UInt16 = 0x0189_u16
pub const OP_VK_FREE_DESC_SETS: UInt16 = 0x018A_u16
pub const OP_VK_UPDATE_DESC_SETS: UInt16 = 0x018B_u16
pub const OP_VK_CREATE_PIPELINE_LAYOUT: UInt16 = 0x0190_u16
pub const OP_VK_DESTROY_PIPELINE_LAYOUT: UInt16 = 0x0191_u16
pub const OP_VK_CREATE_PIPELINE_CACHE: UInt16 = 0x0192_u16
pub const OP_VK_DESTROY_PIPELINE_CACHE: UInt16 = 0x0193_u16
pub const OP_VK_MERGE_PIPELINE_CACHES: UInt16 = 0x0194_u16
pub const OP_VK_GET_PIPELINE_CACHE_DATA: UInt16 = 0x0195_u16
pub const OP_VK_CREATE_GRAPHICS_PIPELINES: UInt16 = 0x0196_u16
pub const OP_VK_CREATE_COMPUTE_PIPELINES: UInt16 = 0x0197_u16
pub const OP_VK_DESTROY_PIPELINE: UInt16 = 0x0198_u16

# 0x01C0..=0x01DF: Render Passes & Framebuffers
pub const OP_VK_CREATE_RENDER_PASS2: UInt16 = 0x01C0_u16
pub const OP_VK_DESTROY_RENDER_PASS: UInt16 = 0x01C1_u16
pub const OP_VK_CREATE_FRAMEBUFFER: UInt16 = 0x01C2_u16
pub const OP_VK_DESTROY_FRAMEBUFFER: UInt16 = 0x01C3_u16

# 0x01E0..=0x021F: Sync, Queries, Queue Execution & Sparse
pub const OP_VK_CREATE_FENCE: UInt16 = 0x01E0_u16
pub const OP_VK_DESTROY_FENCE: UInt16 = 0x01E1_u16
pub const OP_VK_RESET_FENCES: UInt16 = 0x01E2_u16
pub const OP_VK_WAIT_FOR_FENCES: UInt16 = 0x01E3_u16
pub const OP_VK_GET_FENCE_STATUS: UInt16 = 0x01E4_u16
pub const OP_VK_CREATE_SEMAPHORE: UInt16 = 0x01E8_u16
pub const OP_VK_DESTROY_SEMAPHORE: UInt16 = 0x01E9_u16
pub const OP_VK_SIGNAL_SEMAPHORE: UInt16 = 0x01EA_u16
pub const OP_VK_WAIT_SEMAPHORES: UInt16 = 0x01EB_u16
pub const OP_VK_GET_SEMAPHORE_COUNTER: UInt16 = 0x01EC_u16
pub const OP_VK_CREATE_EVENT: UInt16 = 0x01F0_u16
pub const OP_VK_DESTROY_EVENT: UInt16 = 0x01F1_u16
pub const OP_VK_SET_EVENT: UInt16 = 0x01F2_u16
pub const OP_VK_RESET_EVENT: UInt16 = 0x01F3_u16
pub const OP_VK_GET_EVENT_STATUS: UInt16 = 0x01F4_u16
pub const OP_VK_CREATE_QUERY_POOL: UInt16 = 0x01F8_u16
pub const OP_VK_DESTROY_QUERY_POOL: UInt16 = 0x01F9_u16
pub const OP_VK_RESET_QUERY_POOL: UInt16 = 0x01FA_u16
pub const OP_VK_GET_QUERY_POOL_RESULTS: UInt16 = 0x01FB_u16
pub const OP_VK_QUEUE_SUBMIT2: UInt16 = 0x0200_u16
pub const OP_VK_QUEUE_WAIT_IDLE: UInt16 = 0x0201_u16
pub const OP_VK_DEVICE_WAIT_IDLE: UInt16 = 0x0202_u16
pub const OP_VK_GET_SPARSE_IMAGE_FORMAT_PROPS: UInt16 = 0x0203_u16
pub const OP_VK_GET_IMAGE_SPARSE_MEM_REQS: UInt16 = 0x0204_u16
pub const OP_VK_GET_DEVICE_IMAGE_SPARSE_MEM_REQS: UInt16 = 0x0205_u16
pub const OP_VK_QUEUE_BIND_SPARSE: UInt16 = 0x0206_u16
pub const OP_VK_GET_CALIBRATEABLE_TIME_DOMAINS: UInt16 = 0x0207_u16
pub const OP_VK_GET_CALIBRATED_TIMESTAMPS: UInt16 = 0x0208_u16

# 0x0220..=0x023F: Ray Tracing
pub const OP_VK_GET_AS_BUILD_SIZES: UInt16 = 0x0220_u16
pub const OP_VK_CREATE_AS: UInt16 = 0x0221_u16
pub const OP_VK_DESTROY_AS: UInt16 = 0x0222_u16
pub const OP_VK_GET_AS_DEVICE_ADDRESS: UInt16 = 0x0223_u16
pub const OP_VK_GET_DEVICE_AS_COMPATIBILITY: UInt16 = 0x0224_u16
pub const OP_VK_CREATE_RT_PIPELINES: UInt16 = 0x0228_u16
pub const OP_VK_GET_RT_SHADER_GROUP_HANDLES: UInt16 = 0x0229_u16
pub const OP_VK_GET_RT_CAPTURE_REPLAY_HANDLES: UInt16 = 0x022A_u16
pub const OP_VK_GET_RT_SHADER_GROUP_STACK_SIZE: UInt16 = 0x022B_u16

# 0x0801..=0x0806: WSI & Zero-Copy Present
pub const OP_WSI_CREATE_SWAPCHAIN: UInt16 = 0x0801_u16
pub const OP_WSI_DESTROY_SWAPCHAIN: UInt16 = 0x0802_u16
pub const OP_WSI_ACQUIRE_SYNC: UInt16 = 0x0803_u16
pub const OP_WSI_PRESENT: UInt16 = 0x0804_u16
pub const OP_WSI_WAIT_FOR_PRESENT: UInt16 = 0x0805_u16
pub const OP_WSI_SET_CURSOR: UInt16 = 0x0806_u16

# 0x0901..=0x0905: Host -> Guest Async Events
pub const OP_EVT_VRAM_PRESSURE: UInt16 = 0x0901_u16
pub const OP_EVT_VRAM_PRESSURE_ACK: UInt16 = 0x0902_u16
pub const OP_EVT_PRESENT_COMPLETE: UInt16 = 0x0903_u16
pub const OP_EVT_ASYNC_ERROR: UInt16 = 0x0904_u16
pub const OP_EVT_DEVICE_LOST: UInt16 = 0x0905_u16

# 0x0A00..=0x0AFF: Unified CUDA Driver API Proxy
pub const OP_CUDA_RANGE_START: UInt16 = 0x0A00_u16
pub const OP_CUDA_RANGE_END: UInt16 = 0x0AFF_u16

pub const OP_CUDA_INIT: UInt16 = 0x0A01_u16
pub const OP_CUDA_DEVICE_GET_COUNT: UInt16 = 0x0A02_u16
pub const OP_CUDA_DEVICE_GET_NAME: UInt16 = 0x0A03_u16
pub const OP_CUDA_DEVICE_TOTAL_MEM: UInt16 = 0x0A04_u16
pub const OP_CUDA_DEVICE_GET_ATTRIBUTE: UInt16 = 0x0A05_u16
pub const OP_CUDA_CTX_CREATE: UInt16 = 0x0A06_u16
pub const OP_CUDA_CTX_DESTROY: UInt16 = 0x0A07_u16
pub const OP_CUDA_CTX_SYNCHRONIZE: UInt16 = 0x0A08_u16
pub const OP_CUDA_MEM_ALLOC: UInt16 = 0x0A09_u16
pub const OP_CUDA_MEM_FREE: UInt16 = 0x0A0A_u16
pub const OP_CUDA_MEMCPY_HTOD: UInt16 = 0x0A0B_u16
pub const OP_CUDA_MEMCPY_DTOH: UInt16 = 0x0A0C_u16
pub const OP_CUDA_MEMCPY_DTOD: UInt16 = 0x0A0D_u16
pub const OP_CUDA_MEMSET_D8: UInt16 = 0x0A0E_u16
pub const OP_CUDA_MEMSET_D32: UInt16 = 0x0A0F_u16
pub const OP_CUDA_MODULE_LOAD_DATA: UInt16 = 0x0A10_u16
pub const OP_CUDA_MODULE_UNLOAD: UInt16 = 0x0A11_u16
pub const OP_CUDA_MODULE_GET_FUNCTION: UInt16 = 0x0A12_u16
pub const OP_CUDA_LAUNCH_KERNEL: UInt16 = 0x0A13_u16
pub const OP_CUDA_STREAM_CREATE: UInt16 = 0x0A14_u16
pub const OP_CUDA_STREAM_DESTROY: UInt16 = 0x0A15_u16
pub const OP_CUDA_STREAM_SYNCHRONIZE: UInt16 = 0x0A16_u16
pub const OP_CUDA_EVENT_CREATE: UInt16 = 0x0A17_u16
pub const OP_CUDA_EVENT_DESTROY: UInt16 = 0x0A18_u16
pub const OP_CUDA_EVENT_RECORD: UInt16 = 0x0A19_u16
pub const OP_CUDA_EVENT_SYNCHRONIZE: UInt16 = 0x0A1A_u16
pub const OP_CUDA_MEM_GET_INFO: UInt16 = 0x0A1B_u16
pub const OP_CUDA_DEVICE_GET_UUID: UInt16 = 0x0A1C_u16
pub const OP_CUDA_DEVICE_GET_PCI_BUS_ID: UInt16 = 0x0A1D_u16
pub const OP_CUDA_STREAM_WAIT_EVENT: UInt16 = 0x0A1E_u16
pub const OP_CUDA_STREAM_QUERY: UInt16 = 0x0A1F_u16
pub const OP_CUDA_EVENT_QUERY: UInt16 = 0x0A20_u16
pub const OP_CUDA_EVENT_ELAPSED_TIME: UInt16 = 0x0A21_u16
pub const OP_CUDA_CTX_GET_LIMIT: UInt16 = 0x0A22_u16
pub const OP_CUDA_CTX_SET_LIMIT: UInt16 = 0x0A23_u16
pub const OP_CUDA_CTX_GET_STREAM_PRIORITY_RANGE: UInt16 = 0x0A24_u16
pub const OP_CUDA_MEMCPY_HTOD_ASYNC: UInt16 = 0x0A25_u16
pub const OP_CUDA_MEMCPY_DTOH_ASYNC: UInt16 = 0x0A26_u16
pub const OP_CUDA_MEMCPY_DTOD_ASYNC: UInt16 = 0x0A27_u16
pub const OP_CUDA_FUNC_GET_PARAM_INFO: UInt16 = 0x0A28_u16

# 0x0B00..=0x0BFF: WDDM 2.0+ KMD Wire Opcodes (RFC-0003 HOST-04)
pub const OP_WDDM_RANGE_START: UInt16 = 0x0B00_u16
pub const OP_WDDM_RANGE_END: UInt16 = 0x0BFF_u16

pub const OP_WDDM_CREATE_STANDARD_SURFACE: UInt16 = 0x0B00_u16
pub const OP_WDDM_PIN_SHARED_SURFACE: UInt16 = 0x0B01_u16
pub const OP_WDDM_RELEASE_SHARED_SURFACE: UInt16 = 0x0B02_u16
pub const OP_WDDM_SET_SCANOUT_MODE: UInt16 = 0x0B03_u16
pub const OP_WDDM_PRESENT_PRIMARY: UInt16 = 0x0B04_u16
pub const OP_WDDM_SUBMIT_DMA_BATCH: UInt16 = 0x0B05_u16
pub const OP_WDDM_SIGNAL_FENCE: UInt16 = 0x0B06_u16
pub const OP_WDDM_PREEMPT_ENGINE: UInt16 = 0x0B07_u16
pub const OP_WDDM_RESET_ENGINE: UInt16 = 0x0B08_u16

# Opcode domain classifiers
pub const DOMAIN_UNKNOWN: UInt8 = 0_u8
pub const DOMAIN_NOP_PAD: UInt8 = 1_u8
pub const DOMAIN_CTRL: UInt8 = 2_u8
pub const DOMAIN_VULKAN: UInt8 = 3_u8
pub const DOMAIN_VULKAN_RT: UInt8 = 4_u8
pub const DOMAIN_WSI: UInt8 = 5_u8
pub const DOMAIN_EVENT: UInt8 = 6_u8
pub const DOMAIN_CUDA: UInt8 = 7_u8
pub const DOMAIN_WDDM: UInt8 = 8_u8

# ============================================================================
# Formally Verified Alignment, Opcode Range & Packet Header Framing Theorems
# ============================================================================

pub verified total def align_up_8(v: UInt64) -> res: UInt64
  requires v <= UInt64::MAX - 7
  ensures  res >= v
  ensures  res - v < 8
  ensures  (res % 8) == 0

  ((v + 7_u64) / 8_u64) * 8_u64
end

pub verified total def shm_packet_total_len(payload_len: UInt64) -> res: UInt64
  requires payload_len <= 67108832
  ensures  res >= 32 + payload_len
  ensures  res <= 32 + payload_len + 7
  ensures  (res % 8) == 0

  align_up_8(32_u64 + payload_len)
end

pub verified total def stream_packet_total_len(payload_len: UInt64) -> res: UInt64
  requires payload_len <= 67108832
  ensures  res == 32 + payload_len
  ensures  res >= 32 && res <= 67108864

  32_u64 + payload_len
end

pub verified total def effective_stream_cap(max_packet_len: UInt64) -> res: UInt64
  ensures res <= 67108864
  ensures res <= max_packet_len
  ensures (max_packet_len <= 67108864 ==> res == max_packet_len)
  ensures (max_packet_len > 67108864 ==> res == 67108864)

  if max_packet_len < 67108864_u64
    max_packet_len
  else
    67108864_u64
  end
end

pub verified total def stream_header_valid?(total_len: UInt64, payload_len: UInt64, opcode: UInt16, flags: UInt16, max_packet_len: UInt64) -> res: Bool
  requires payload_len <= 4294967295
  ensures  res == (opcode != 0_u16 && (flags & 2_u16) == 0_u16 && total_len == 32 + payload_len && total_len <= effective_stream_cap(max_packet_len))

  return false if opcode == 0_u16
  return false if (flags & 2_u16) != 0_u16
  cap = effective_stream_cap(max_packet_len)
  expected = 32_u64 + payload_len
  total_len == expected && expected <= cap
end

pub verified total def bulk_ref_payload_len_valid?(payload_len: UInt64) -> res: Bool
  ensures res == (payload_len == 16)

  payload_len == 16_u64
end

pub verified total def bulk_ref_in_arena?(offset: UInt64, len: UInt64, arena_size: UInt64) -> res: Bool
  ensures res == (len > 0 && offset <= arena_size && len <= arena_size - offset)

  len > 0_u64 && offset <= arena_size && len <= arena_size - offset
end

# Disjoint opcode domain classification covering all Helios wire ranges.
pub verified total def opcode_domain(op: UInt16) -> res: UInt8
  ensures res <= 8_u8
  ensures (op == 0x0000_u16 ==> res == 1_u8)
  ensures ((op >= 0x0001_u16 && op <= 0x0007_u16) ==> res == 2_u8)
  ensures ((op >= 0x0100_u16 && op <= 0x021F_u16) ==> res == 3_u8)
  ensures ((op >= 0x0220_u16 && op <= 0x023F_u16) ==> res == 4_u8)
  ensures ((op >= 0x0801_u16 && op <= 0x0806_u16) ==> res == 5_u8)
  ensures ((op >= 0x0901_u16 && op <= 0x0905_u16) ==> res == 6_u8)
  ensures ((op >= 0x0A01_u16 && op <= 0x0A28_u16) ==> res == 7_u8)
  ensures ((op >= 0x0B00_u16 && op <= 0x0B08_u16) ==> res == 8_u8)

  if op == 0x0000_u16
    1_u8
  elsif op >= 0x0001_u16 && op <= 0x0007_u16
    2_u8
  elsif op >= 0x0100_u16 && op <= 0x021F_u16
    3_u8
  elsif op >= 0x0220_u16 && op <= 0x023F_u16
    4_u8
  elsif op >= 0x0801_u16 && op <= 0x0806_u16
    5_u8
  elsif op >= 0x0901_u16 && op <= 0x0905_u16
    6_u8
  elsif op >= 0x0A01_u16 && op <= 0x0A28_u16
    7_u8
  elsif op >= 0x0B00_u16 && op <= 0x0B08_u16
    8_u8
  else
    0_u8
  end
end

pub verified total def opcode_allowed_on_stream?(op: UInt16) -> res: Bool
  ensures res == (opcode_domain(op) >= 2_u8)

  opcode_domain(op) >= 2_u8
end

pub verified total def opcode_cuda?(op: UInt16) -> res: Bool
  ensures res == (op >= 0x0A00_u16 && op <= 0x0AFF_u16)

  op >= 0x0A00_u16 && op <= 0x0AFF_u16
end

pub verified total def opcode_wddm?(op: UInt16) -> res: Bool
  ensures res == (op >= 0x0B00_u16 && op <= 0x0BFF_u16)

  op >= 0x0B00_u16 && op <= 0x0BFF_u16
end

# ============================================================================
# Unified 32-Byte Wire Packet Header Helpers (Reusing `helios_shm.layout.HeliosPacketHeader`)
# ============================================================================

pub def packet_header_new_shm(
  opcode: UInt16,
  flags: UInt16,
  seq_id: UInt64,
  context_id: UInt64,
  payload_len: UInt32,
  crc32c: UInt32
) -> shm_layout.HeliosPacketHeader
  shm_layout.HeliosPacketHeader.new_shm(opcode, flags, seq_id, context_id, payload_len, crc32c)
end

pub def packet_header_new_stream(
  opcode: UInt16,
  flags: UInt16,
  seq_id: UInt64,
  context_id: UInt64,
  payload_len: UInt32,
  crc32c: UInt32
) -> shm_layout.HeliosPacketHeader
  shm_layout.HeliosPacketHeader.new_stream(opcode, flags, seq_id, context_id, payload_len, crc32c)
end

pub def packet_header_to_le_bytes(hdr: shm_layout.HeliosPacketHeader) -> FixedArray[UInt8, 32]
  hdr.to_le_bytes
end

pub def packet_header_from_bytes(b: Bytes) -> Option[shm_layout.HeliosPacketHeader]
  return None if b.size < 32_u64
  mut raw: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
  for i in 0...32
    raw[i] = b.byte_at(i.to_size)
  end
  Some(shm_layout.HeliosPacketHeader.from_le_bytes(raw))
end

# ============================================================================
# 16-Byte Bulk Data Arena Reference Helpers (Reusing `helios_shm.layout.BulkArenaRef`)
# ============================================================================

pub def encode_bulk_ref(r: shm_layout.BulkArenaRef) -> FixedArray[UInt8, 16]
  r.to_le_bytes
end

pub def decode_bulk_ref(pkt_payload: Bytes) -> Option[shm_layout.BulkArenaRef]
  return None if !bulk_ref_payload_len_valid?(pkt_payload.size)
  mut raw: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  for i in 0...16
    raw[i] = pkt_payload.byte_at(i.to_size)
  end
  Some(shm_layout.BulkArenaRef.from_le_bytes(raw))
end

# ============================================================================
# #[repr(C)] 16-Byte Cross-Queue Causal Dependency Barrier (`WaitQueueSeqPayload`)
# ============================================================================

#[repr(C)]
pub struct WaitQueueSeqPayload
  target_queue: UInt16
  _pad: FixedArray[UInt8, 6]
  target_seq: UInt64
end

const WAIT_QUEUE_OFF_TARGET_QUEUE: UInt64 = 0_u64
const WAIT_QUEUE_OFF_TARGET_SEQ: UInt64   = 8_u64

impl WaitQueueSeqPayload
  pub def create(target_queue: UInt16, target_seq: UInt64) -> WaitQueueSeqPayload
    WaitQueueSeqPayload.new(
      target_queue: target_queue,
      _pad: FixedArray.filled(0_u8),
      target_seq: target_seq
    )
  end

  pub def to_le_bytes -> FixedArray[UInt8, 16]
    out: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    b_q = endian.write_le_u16(@target_queue)
    b_s = endian.write_le_u64(@target_seq)
    out[0] = b_q[0]
    out[1] = b_q[1]
    for i in 0...8
      out[8 + i] = b_s[i]
    end
    out
  end

  pub def from_le_bytes(b: Bytes) -> Option[WaitQueueSeqPayload]
    return None if b.size != 16_u64
    Some(WaitQueueSeqPayload.create(
      endian.read_le_u16(b, WAIT_QUEUE_OFF_TARGET_QUEUE),
      endian.read_le_u64(b, WAIT_QUEUE_OFF_TARGET_SEQ)
    ))
  end
end

# ============================================================================
# Canonical Helios Protocol Error Codes (`FLAG_ERROR` completions)
# ============================================================================

pub enum HeliosErrorCode = Ok | UnknownOpcode | MalformedPayload | InvalidHandle | HandleCapExceeded | VramQuotaExceeded | AuthRejected | ViewerClientRejected | InvalidArenaRef | DeviceLost | SpirvValidationFailed | UnsupportedFeature | InternalError

pub def helios_error_code_from_raw(raw: UInt32) -> HeliosErrorCode
  case raw
  when 0_u32  then HeliosErrorCode::Ok
  when 1_u32  then HeliosErrorCode::UnknownOpcode
  when 2_u32  then HeliosErrorCode::MalformedPayload
  when 3_u32  then HeliosErrorCode::InvalidHandle
  when 4_u32  then HeliosErrorCode::HandleCapExceeded
  when 5_u32  then HeliosErrorCode::VramQuotaExceeded
  when 6_u32  then HeliosErrorCode::AuthRejected
  when 7_u32  then HeliosErrorCode::ViewerClientRejected
  when 8_u32  then HeliosErrorCode::InvalidArenaRef
  when 9_u32  then HeliosErrorCode::DeviceLost
  when 10_u32 then HeliosErrorCode::SpirvValidationFailed
  when 11_u32 then HeliosErrorCode::UnsupportedFeature
  when _      then HeliosErrorCode::InternalError
  end
end

pub def helios_error_code_to_u32(code: HeliosErrorCode) -> UInt32
  match code
  when HeliosErrorCode::Ok                    then 0_u32
  when HeliosErrorCode::UnknownOpcode         then 1_u32
  when HeliosErrorCode::MalformedPayload      then 2_u32
  when HeliosErrorCode::InvalidHandle         then 3_u32
  when HeliosErrorCode::HandleCapExceeded     then 4_u32
  when HeliosErrorCode::VramQuotaExceeded     then 5_u32
  when HeliosErrorCode::AuthRejected          then 6_u32
  when HeliosErrorCode::ViewerClientRejected  then 7_u32
  when HeliosErrorCode::InvalidArenaRef       then 8_u32
  when HeliosErrorCode::DeviceLost            then 9_u32
  when HeliosErrorCode::SpirvValidationFailed then 10_u32
  when HeliosErrorCode::UnsupportedFeature    then 11_u32
  when HeliosErrorCode::InternalError         then 12_u32
  end
end

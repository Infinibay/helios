# Helios Vulkan ICD — Live Cdylib Global State, SHM/TCP RPC Dispatch & Snapshot Cache
# Owns:    Spinlock-protected global ICD state, BAR2/TCP descriptors, snapshot cache, memory/buffer/cmd tables
# Flow:    cdylib_vk*.dm -> cdylib_vk_state -> transport (SHM/TCP) -> helios-host
# Failure: RPC/transport errors log structured `helios_proto.debug_trace` diagnostics & return Err(String)
# Debug:   HELIOS_DEBUG=rpc,shm,gpu,wsi (cached once at vkCreateInstance -> 0 ns hot-path cost when 0)

module HeliosVkIcdCdylibState

import std.os.ffi as ffi
import helios_shm.geometry as shm_geom
import helios_proto.opcodes as op
import helios_proto.debug_trace as dt
import transport as tr
import vk_session as vks
import vk_struct_offsets as vko

const ICD_LOCK_UNLOCKED: Int32 = 0_i32
const ICD_LOCK_LOCKED: Int32 = 1_i32

# Local CmdRecorder op kinds stored per command buffer (0 RPCs during vkCmd*)
pub const REC_OP_FILL_BUFFER: UInt32 = 1_u32
pub const REC_OP_COPY_BUFFER: UInt32 = 2_u32
pub const REC_OP_BIND_PIPELINE: UInt32 = 3_u32
pub const REC_OP_DRAW: UInt32 = 4_u32
pub const REC_OP_DRAW_INDEXED: UInt32 = 5_u32
pub const REC_OP_DISPATCH: UInt32 = 6_u32
pub const REC_OP_BIND_DESC_SET: UInt32 = 7_u32
pub const REC_OP_PUSH_CONSTANTS: UInt32 = 8_u32
pub const REC_OP_BARRIER_GLOBAL: UInt32 = 9_u32
pub const REC_OP_BARRIER_IMAGE: UInt32 = 10_u32
pub const REC_OP_COPY_BUF_TO_IMG: UInt32 = 11_u32
pub const REC_OP_COPY_IMG_TO_BUF: UInt32 = 12_u32
pub const REC_OP_COPY_IMG: UInt32 = 13_u32
pub const REC_OP_BLIT_IMG: UInt32 = 14_u32
pub const REC_OP_CLEAR_COLOR_IMG: UInt32 = 15_u32
pub const REC_OP_BEGIN_RP: UInt32 = 16_u32
pub const REC_OP_END_RP: UInt32 = 17_u32
pub const REC_OP_SET_VIEWPORT: UInt32 = 18_u32
pub const REC_OP_SET_SCISSOR: UInt32 = 19_u32
pub const REC_OP_BIND_VTX_BUF: UInt32 = 20_u32
pub const REC_OP_BIND_IDX_BUF: UInt32 = 21_u32
pub const REC_OP_RESET_QP: UInt32 = 22_u32
pub const REC_OP_WRITE_TS: UInt32 = 23_u32
pub const REC_OP_SET_EVENT: UInt32 = 24_u32
pub const REC_OP_RESET_EVENT: UInt32 = 25_u32
pub const REC_OP_WAIT_EVENT: UInt32 = 26_u32
pub const REC_OP_UPDATE_BUFFER: UInt32 = 27_u32
pub const REC_OP_DISPATCH_INDIRECT: UInt32 = 28_u32
pub const REC_OP_BEGIN_END_QUERY: UInt32 = 29_u32
pub const REC_OP_DRAW_INDIRECT: UInt32 = 30_u32
pub const REC_OP_DRAW_INDEXED_INDIRECT: UInt32 = 31_u32
pub const REC_OP_SET_DEPTH_BIAS: UInt32 = 32_u32
pub const REC_OP_SET_BLEND_CONSTANTS: UInt32 = 33_u32
pub const REC_OP_SET_STENCIL_MASK_REF: UInt32 = 34_u32
pub const REC_OP_SET_LINE_WIDTH: UInt32 = 35_u32
pub const REC_OP_EXT_RECORD: UInt32 = 36_u32

pub const MEM_FLAG_SHM: UInt32 = 1_u32
pub const MEM_FLAG_HOST_COHERENT: UInt32 = 2_u32
pub const MEM_FLAG_MAPPED: UInt32 = 4_u32
pub const MEM_FLAG_HOST_VISIBLE: UInt32 = 8_u32
pub const MAX_TRACKED_OBJS: Int64 = 1024
pub const MAX_CB_SLOTS: Int64 = 256
pub const CMDS_PER_CB: Int64 = 1024
pub const PUSH_CONST_STAGE_CAP: UInt64 = 65536_u64
pub const EXT_CMD_STAGE_CAP: UInt64 = 262144_u64

# ============================================================================
# 1. Static BSS Runtime State (Zero Heap Boxing, Protected by G_LIVE_VK_LOCK)
# ============================================================================

static mut G_LIVE_VK_LOCK: Int32 = 0_i32
static mut G_VK_DEBUG_MASK: UInt32 = 0_u32
static mut G_LIVE_VK_INST_HANDLE: FixedArray[UInt64, 2] = FixedArray.filled(0x01CDC0DE_u64)
static mut G_LIVE_VK_PHYS_HANDLE: FixedArray[UInt64, 2] = FixedArray.filled(0x01CDC0DE_u64)
static mut G_LIVE_VK_DEV_HANDLE: FixedArray[UInt64, 2] = FixedArray.filled(0x01CDC0DE_u64)
static mut G_LIVE_VK_QUEUE_HANDLE: FixedArray[UInt64, 32] = FixedArray.filled(0x01CDC0DE_u64)
static mut G_LIVE_VK_CMD_HANDLES: FixedArray[UInt64, 512] = FixedArray.filled(0x01CDC0DE_u64)
static mut G_LIVE_VK_NEXT_CMD_SLOT: UInt32 = 0_u32

# Live transport state (`G_TRANSPORT_KIND`: 0=none, 1=SHM broker, 3=TCP stream)
static mut G_TRANSPORT_KIND: UInt32 = 0_u32
static mut G_TCP_FD: Int32 = -1_i32
static mut G_SHM_BROKER_FD: Int32 = -1_i32
static mut G_SHM_BAR2_FD: Int32 = -1_i32
static mut G_SHM_BASE: UInt64 = 0_u64
static mut G_SHM_LEN: UInt64 = 0_u64
static mut G_SHM_QID: UInt32 = 0_u32
static mut G_SHM_MAX_INLINE: UInt32 = 0_u32
static mut G_SHM_QT_OFF: UInt64 = 0_u64
static mut G_SHM_CMD_OFF: UInt64 = 0_u64
static mut G_SHM_CMD_CAP: UInt64 = 0_u64
static mut G_SHM_COMP_OFF: UInt64 = 0_u64
static mut G_SHM_COMP_CAP: UInt64 = 0_u64
static mut G_SHM_BA_OFF: UInt64 = 0_u64
static mut G_SHM_BA_SZ: UInt64 = 0_u64
static mut G_SHM_G2H_OFF: UInt64 = 0_u64
static mut G_SHM_G2H_CAP: UInt64 = 0_u64
static mut G_SHM_H2G_OFF: UInt64 = 0_u64
static mut G_SHM_H2G_CAP: UInt64 = 0_u64
static mut G_SHM_COH_OFF: UInt64 = 0_u64
static mut G_SHM_COH_SZ: UInt64 = 0_u64
static mut G_SHM_SLAB_UNIT_SZ: UInt64 = 0_u64
static mut G_SHM_SLAB_TOTAL_CNT: UInt32 = 0_u32
static mut G_NEXT_SEQ: UInt64 = 2_u64
static mut G_ACTIVE_FEATS: UInt64 = 0_u64
static mut G_INST_CTX_ID: UInt64 = 0_u64
static mut G_LIVE_VK_DEV_SLOT: UInt32 = 0_u32
static mut G_DEV_CTX_ID: UInt64 = 0_u64
static mut G_HV_MEM_TYPE: UInt32 = 1_u32
static mut G_NEXT_MEM_SLOT: UInt32 = 1_u32
static mut G_NEXT_BUF_SLOT: UInt32 = 1_u32
static mut G_NEXT_FENCE_SLOT: UInt32 = 1_u32
static mut G_NEXT_OBJ_HANDLE: UInt64 = 0x2000_u64
static mut G_SWAPCHAIN_IDX: UInt32 = 0_u32

# Cached live `PhysicalDeviceSnapshot` fields from `OP_VK_CREATE_INSTANCE`
static mut G_SNAP_VALID: UInt32 = 0_u32
static mut G_SNAP_API_VER: UInt32 = 4206888_u32
static mut G_SNAP_DRV_VER: UInt32 = 1_u32
static mut G_SNAP_VENDOR_ID: UInt32 = 0x10DE_u32
static mut G_SNAP_DEVICE_ID: UInt32 = 0x2230_u32
static mut G_SNAP_DEVICE_TYPE: Int32 = 2_i32
static mut G_SNAP_DRV_ID: Int32 = 4_i32
static mut G_SNAP_DEV_NAME: FixedArray[UInt8, 256] = FixedArray.filled(0_u8)
static mut G_SNAP_DRV_NAME: FixedArray[UInt8, 256] = FixedArray.filled(0_u8)
static mut G_SNAP_DRV_INFO: FixedArray[UInt8, 256] = FixedArray.filled(0_u8)
static mut G_SNAP_PC_UUID: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
static mut G_SNAP_DEV_UUID: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
static mut G_SNAP_CONF_VER: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
static mut G_SNAP_QF_COUNT: UInt32 = 1_u32
static mut G_SNAP_QF_RAW: FixedArray[UInt32, 96] = FixedArray.filled(0_u32)
static mut G_SNAP_MT_COUNT: UInt32 = 2_u32
static mut G_SNAP_MT_RAW: FixedArray[UInt32, 64] = FixedArray.filled(0_u32)
static mut G_SNAP_MH_COUNT: UInt32 = 1_u32
static mut G_SNAP_MH_SIZES: FixedArray[UInt64, 16] = FixedArray.filled(0_u64)
static mut G_SNAP_MH_FLAGS: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
static mut G_SNAP_SUBGROUP_SIZE: UInt32 = 32_u32
static mut G_SNAP_BDA_SUPPORTED: UInt32 = 1_u32
static mut G_SNAP_ROBUST_UBO_ALIGN: UInt64 = 16_u64
static mut G_SNAP_ROBUST_SSBO_ALIGN: UInt64 = 4_u64
static mut G_SNAP_HAS_RAW_LIMITS: UInt32 = 0_u32
static mut G_SNAP_RAW_LIMITS: FixedArray[UInt8, 504] = FixedArray.filled(0_u8)
static mut G_SNAP_HAS_CORE_FEATS: UInt32 = 0_u32
static mut G_SNAP_F10_BITS: UInt64 = 0_u64
static mut G_SNAP_F11_BITS: UInt32 = 0_u32
static mut G_SNAP_F12_BITS: UInt64 = 0_u64
static mut G_SNAP_F13_BITS: UInt32 = 0_u32
static mut G_SNAP_FMT_COUNT: UInt32 = 0_u32
static mut G_SNAP_FMT_IDS: FixedArray[Int32, 256] = FixedArray.filled(0_i32)
static mut G_SNAP_FMT_LIN: FixedArray[UInt64, 256] = FixedArray.filled(0_u64)
static mut G_SNAP_FMT_OPT: FixedArray[UInt64, 256] = FixedArray.filled(0_u64)
static mut G_SNAP_FMT_BUF: FixedArray[UInt64, 256] = FixedArray.filled(0_u64)
static mut G_GPU_PENDING_READBACK: UInt32 = 0_u32

# Shadow / COHERENT_SHM memory allocation table (up to 1024 live VkDeviceMemory handles)
static mut G_MEM_HANDLES: FixedArray[UInt64, 1024] = FixedArray.filled(0_u64)
static mut G_MEM_PTRS: FixedArray[UInt64, 1024] = FixedArray.filled(0_u64)
static mut G_MEM_SIZES: FixedArray[UInt64, 1024] = FixedArray.filled(0_u64)
static mut G_MEM_FLAGS: FixedArray[UInt32, 1024] = FixedArray.filled(0_u32)

# COHERENT_SHM direct Write-Back BAR2 sub-slab lease cache
static mut G_COHERENT_SHM_ENABLED: UInt32 = 0_u32
static mut G_COHERENT_SHM_MT: UInt32 = 0xFFFFFFFF_u32
static mut G_SHM_SLAB_ID: UInt32 = 0_u32
static mut G_SHM_SLAB_CHUNKS: UInt32 = 0_u32
static mut G_SHM_SLAB_REL_BASE: UInt32 = 0_u32
static mut G_SHM_SLAB_BASE: UInt64 = 0_u64
static mut G_SHM_SLAB_SIZE: UInt64 = 0_u64
static mut G_SHM_SLAB_CURSOR: UInt64 = 0_u64
static mut G_BROKER_REQ_ID: UInt32 = 1_u32

# Reusable 64 KiB BSS scratch for zero-alloc SHM completion ring pops (under `G_LIVE_VK_LOCK`)
static mut G_VK_SHM_RX_SCRATCH: FixedArray[UInt8, 65536] = FixedArray.filled(0_u8)

# Buffer -> size & bound memory table (up to 1024 buffers)
static mut G_BUF_HANDLES: FixedArray[UInt64, 1024] = FixedArray.filled(0_u64)
static mut G_BUF_SIZES: FixedArray[UInt64, 1024] = FixedArray.filled(0_u64)
static mut G_BUF_MEM_HANDLES: FixedArray[UInt64, 1024] = FixedArray.filled(0_u64)
static mut G_BUF_MEM_OFFS: FixedArray[UInt64, 1024] = FixedArray.filled(0_u64)

# Image -> exact geometry & memory requirements cache (up to 1024 images; fixes Xid 31!)
static mut G_IMG_HANDLES: FixedArray[UInt64, 1024] = FixedArray.filled(0_u64)
static mut G_IMG_MEM_SIZES: FixedArray[UInt64, 1024] = FixedArray.filled(0_u64)
static mut G_IMG_ALIGNS: FixedArray[UInt64, 1024] = FixedArray.filled(0_u64)
static mut G_IMG_TYPE_BITS: FixedArray[UInt32, 1024] = FixedArray.filled(0_u32)
static mut G_IMG_WIDTHS: FixedArray[UInt32, 1024] = FixedArray.filled(0_u32)
static mut G_IMG_HEIGHTS: FixedArray[UInt32, 1024] = FixedArray.filled(0_u32)
static mut G_IMG_FORMATS: FixedArray[UInt32, 1024] = FixedArray.filled(0_u32)

# Per-CB CmdRecorder staging rings: 256 CB slots x 1024 commands = 262144 entries (0 RPCs during vkCmd*)
static mut G_CMD_COUNTS: FixedArray[UInt32, 256] = FixedArray.filled(0_u32)
static mut G_CMD_LAST_CB_SLOT: UInt32 = 0_u32
static mut G_CMD_OPS: FixedArray[UInt32, 262144] = FixedArray.filled(0_u32)
static mut G_CMD_A0: FixedArray[UInt64, 262144] = FixedArray.filled(0_u64)
static mut G_CMD_A1: FixedArray[UInt64, 262144] = FixedArray.filled(0_u64)
static mut G_CMD_A2: FixedArray[UInt64, 262144] = FixedArray.filled(0_u64)
static mut G_CMD_A3: FixedArray[UInt64, 262144] = FixedArray.filled(0_u64)
static mut G_CMD_A4: FixedArray[UInt64, 262144] = FixedArray.filled(0_u64)
static mut G_PUSH_CONST_BUF: FixedArray[UInt8, 65536] = FixedArray.filled(0_u8)
static mut G_PUSH_CONST_LEN: UInt32 = 0_u32
static mut G_UPDATE_BUF_DATA: FixedArray[UInt8, 131072] = FixedArray.filled(0_u8)
static mut G_UPDATE_BUF_LEN: UInt32 = 0_u32
static mut G_EXT_CMD_STAGE: FixedArray[UInt8, 262144] = FixedArray.filled(0_u8)
static mut G_EXT_CMD_STAGE_LEN: UInt32 = 0_u32

# ============================================================================
# 2. C-String, Pointer & Spinlock Primitives
# ============================================================================

pub def cstr_eq?(cstr_ptr: RawPtr, expected: StrView) -> Bool
  return false if Ffi.null?(cstr_ptr)
  n = expected.size
  for i in 0...n
    return false if Mem.volatile_read_u8(Ffi.ptr_add(cstr_ptr, i)) != expected.byte_at(i)
  end
  Mem.volatile_read_u8(Ffi.ptr_add(cstr_ptr, n)) == 0_u8
end

pub def cstr_starts_with?(cstr_ptr: RawPtr, prefix: StrView) -> Bool
  return false if Ffi.null?(cstr_ptr)
  for i in 0...prefix.size
    return false if Mem.volatile_read_u8(Ffi.ptr_add(cstr_ptr, i)) != prefix.byte_at(i)
  end
  true
end

pub def acquire_lock!
  trusted(reason: "atomic CAS spinlock protecting live Vulkan ICD global transport state") do
    p = Mem.addr_of(G_LIVE_VK_LOCK)
    while !Atomic.cas_i32(p, ICD_LOCK_UNLOCKED, ICD_LOCK_LOCKED)
      Cpu.spin_hint
    end
  end
end

pub def release_lock!
  trusted(reason: "release atomic spinlock on live Vulkan ICD global transport state") do
    Atomic.store_i32_release(Mem.addr_of(G_LIVE_VK_LOCK), ICD_LOCK_UNLOCKED)
  end
end

pub def init_debug_mask!
  mask = dt.debug_mask_from_env
  trusted(reason: "cache HELIOS_DEBUG bitmask once at Vulkan instance startup") do
    Mem.volatile_write_u32(Mem.addr_of(G_VK_DEBUG_MASK), mask)
  end
end

pub def debug_mask -> UInt32
  trusted(reason: "read cached HELIOS_DEBUG bitmask") do
    Mem.volatile_read_u32(Mem.addr_of(G_VK_DEBUG_MASK))
  end
end

pub def write_ptr_out(dst: RawPtr, val: RawPtr)
  return if Ffi.null?(dst)
  v = val
  if Mem.size_of[RawPtr]() == 4_u64
    Mem.volatile_write_u32(dst, Mem.volatile_read_u32(Mem.addr_of(v)))
  else
    Mem.volatile_write_u64(dst, Mem.volatile_read_u64(Mem.addr_of(v)))
  end
end

pub def write_cstr_to_ptr(dst: RawPtr, max_bytes: Int64, text: StrView)
  return if Ffi.null?(dst) || max_bytes <= 0
  n = if text.size < max_bytes - 1 then text.size else max_bytes - 1 end
  if n > 0
    trusted(reason: "copy bounded NUL-terminated C string into caller buffer") do
      ffi.memmove!(dst, text.as_ptr, n.to_u64)
    end
  end
  Mem.volatile_write_u8(Ffi.ptr_add(dst, n), 0_u8)
end

pub def copy_fixed256_to_ptr(dst: RawPtr, src_addr: RawPtr)
  return if Ffi.null?(dst)
  trusted(reason: "copy 256-byte fixed Vulkan string field") do
    ffi.memmove!(dst, src_addr, 256_u64)
  end
end

pub def write_ext_entry(base: RawPtr, idx: UInt32, name: StrView, spec_ver: UInt32)
  entry = Ffi.ptr_add(base, idx.to_i64 * vko.VK_EXT_PROP_STRIDE)
  write_cstr_to_ptr(entry, vko.VK_EXT_PROP_NAME_LEN, name)
  Mem.volatile_write_u32(Ffi.ptr_add(entry, vko.VK_EXT_PROP_OFF_SPEC_VERSION), spec_ver)
end

pub def next_obj_handle -> UInt64
  trusted(reason: "monotonic non-dispatchable handle counter in live Vulkan cdylib") do
    h_val = Mem.volatile_read_u64(Mem.addr_of(G_NEXT_OBJ_HANDLE))
    nxt = if h_val < 0x2000_u64 then 0x2001_u64 else h_val + 1_u64 end
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_OBJ_HANDLE), nxt)
    if h_val < 0x2000_u64 then 0x2000_u64 else h_val end
  end
end

pub def alloc_seq_id! -> UInt64
  trusted(reason: "allocate next SHM/TCP RPC sequence number") do
    s = Mem.volatile_read_u64(Mem.addr_of(G_NEXT_SEQ))
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_SEQ), s + 1_u64)
    s
  end
end

# ============================================================================
# 3. Dispatchable Handle Builders & Context/Slot Accessors
# ============================================================================

pub def init_inst_handle -> RawPtr
  trusted(reason: "write ICD_LOADER_MAGIC to VkInstance handle") do
    p = Mem.addr_of(G_LIVE_VK_INST_HANDLE)
    Mem.volatile_write_u64(p, vko.VK_ICD_LOADER_MAGIC)
    Mem.volatile_write_u64(Ffi.ptr_add(p, vko.VK_DISPATCH_HANDLE_ID_OFF), 1_u64)
    p
  end
end

pub def init_phys_handle -> RawPtr
  trusted(reason: "write ICD_LOADER_MAGIC to VkPhysicalDevice handle") do
    p = Mem.addr_of(G_LIVE_VK_PHYS_HANDLE)
    Mem.volatile_write_u64(p, vko.VK_ICD_LOADER_MAGIC)
    Mem.volatile_write_u64(Ffi.ptr_add(p, vko.VK_DISPATCH_HANDLE_ID_OFF), 1_u64)
    p
  end
end

pub def init_dev_handle(slot: UInt8, ctx_id: UInt64) -> RawPtr
  trusted(reason: "store active device context and write ICD_LOADER_MAGIC") do
    Mem.volatile_write_u32(Mem.addr_of(G_LIVE_VK_DEV_SLOT), slot.to_u32)
    Mem.volatile_write_u64(Mem.addr_of(G_DEV_CTX_ID), ctx_id)
    p = Mem.addr_of(G_LIVE_VK_DEV_HANDLE)
    Mem.volatile_write_u64(p, vko.VK_ICD_LOADER_MAGIC)
    Mem.volatile_write_u64(Ffi.ptr_add(p, vko.VK_DISPATCH_HANDLE_ID_OFF), ctx_id)
    p
  end
end

pub def init_queue_handle -> RawPtr
  init_queue_handle_for(0_u32, 0_u32)
end

pub def init_queue_handle_for(qf_idx: UInt32, q_idx: UInt32) -> RawPtr
  slot = ((qf_idx * 4_u32 + q_idx) & 15_u32).to_i64
  trusted(reason: "write ICD_LOADER_MAGIC and (qf_idx, q_idx) into VkQueue handle") do
    p = Ffi.ptr_add(Mem.addr_of(G_LIVE_VK_QUEUE_HANDLE), slot * 16)
    Mem.volatile_write_u64(p, vko.VK_ICD_LOADER_MAGIC)
    packed = qf_idx.to_u64 | (q_idx.to_u64 << 32_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(p, vko.VK_DISPATCH_HANDLE_ID_OFF), packed)
    p
  end
end

pub def queue_family_from_ptr(q: RawPtr) -> UInt32
  return 0_u32 if Ffi.null?(q)
  trusted(reason: "decode queue family index from VkQueue handle") do
    Mem.volatile_read_u64(Ffi.ptr_add(q, vko.VK_DISPATCH_HANDLE_ID_OFF)).to_u32
  end
end

pub def queue_index_from_ptr(q: RawPtr) -> UInt32
  return 0_u32 if Ffi.null?(q)
  trusted(reason: "decode queue index from VkQueue handle") do
    (Mem.volatile_read_u64(Ffi.ptr_add(q, vko.VK_DISPATCH_HANDLE_ID_OFF)) >> 32_u64).to_u32
  end
end

pub def mark_gpu_pending_readback!(pending: Bool)
  trusted(reason: "track whether non-empty GPU work requires HostShadow coherent readback") do
    Mem.volatile_write_u32(Mem.addr_of(G_GPU_PENDING_READBACK), if pending then 1_u32 else 0_u32 end)
  end
end

pub def gpu_pending_readback? -> Bool
  trusted(reason: "check whether non-empty GPU work requires HostShadow coherent readback") do
    Mem.volatile_read_u32(Mem.addr_of(G_GPU_PENDING_READBACK)) != 0_u32
  end
end

pub def alloc_cmd_handle -> RawPtr
  trusted(reason: "allocate dispatchable VkCommandBuffer handle slot (0..255)") do
    s = Mem.volatile_read_u32(Mem.addr_of(G_LIVE_VK_NEXT_CMD_SLOT))
    slot = s & 255_u32
    Mem.volatile_write_u32(Mem.addr_of(G_LIVE_VK_NEXT_CMD_SLOT), (slot + 1_u32) & 255_u32)
    p = Ffi.ptr_add(Mem.addr_of(G_LIVE_VK_CMD_HANDLES), slot.to_i64 * 16)
    Mem.volatile_write_u64(p, vko.VK_ICD_LOADER_MAGIC)
    Mem.volatile_write_u64(Ffi.ptr_add(p, vko.VK_DISPATCH_HANDLE_ID_OFF), (slot + 1_u32).to_u64)
    p
  end
end

pub def cb_slot_from_ptr(cb: RawPtr) -> Int64
  return 0 if Ffi.null?(cb)
  trusted(reason: "decode command buffer slot index from dispatchable handle") do
    id = Mem.volatile_read_u64(Ffi.ptr_add(cb, vko.VK_DISPATCH_HANDLE_ID_OFF))
    if id >= 1_u64 && id <= 256_u64 then (id - 1_u64).to_i64 else 0 end
  end
end

pub def inst_ctx_id -> UInt64
  trusted(reason: "read cached instance context id") do Mem.volatile_read_u64(Mem.addr_of(G_INST_CTX_ID)) end
end

pub def set_inst_ctx_id!(cid: UInt64)
  trusted(reason: "store instance context id") do Mem.volatile_write_u64(Mem.addr_of(G_INST_CTX_ID), cid) end
end

pub def dev_ctx_id -> UInt64
  trusted(reason: "read cached device context id") do Mem.volatile_read_u64(Mem.addr_of(G_DEV_CTX_ID)) end
end

pub def clear_dev_ctx!
  trusted(reason: "clear active device slot") do
    Mem.volatile_write_u32(Mem.addr_of(G_LIVE_VK_DEV_SLOT), 0_u32)
    Mem.volatile_write_u64(Mem.addr_of(G_DEV_CTX_ID), 0_u64)
  end
end

pub def dev_slot_u8 -> UInt8
  trusted(reason: "read active device slot") do
    ds = Mem.volatile_read_u32(Mem.addr_of(G_LIVE_VK_DEV_SLOT))
    if ds == 0_u32 then 1_u8 else ds.to_u8 end
  end
end

pub def next_mem_slot! -> UInt32
  trusted(reason: "increment DeviceMemory handle slot") do
    s = Mem.volatile_read_u32(Mem.addr_of(G_NEXT_MEM_SLOT))
    Mem.volatile_write_u32(Mem.addr_of(G_NEXT_MEM_SLOT), s + 1_u32)
    s
  end
end

pub def next_buf_slot! -> UInt32
  trusted(reason: "increment Buffer handle slot") do
    s = Mem.volatile_read_u32(Mem.addr_of(G_NEXT_BUF_SLOT))
    Mem.volatile_write_u32(Mem.addr_of(G_NEXT_BUF_SLOT), s + 1_u32)
    s
  end
end

pub def next_fence_slot! -> UInt32
  trusted(reason: "increment Fence handle slot") do
    s = Mem.volatile_read_u32(Mem.addr_of(G_NEXT_FENCE_SLOT))
    Mem.volatile_write_u32(Mem.addr_of(G_NEXT_FENCE_SLOT), s + 1_u32)
    s
  end
end

pub def next_swapchain_idx! -> UInt32
  trusted(reason: "advance WSI swapchain image index") do
    cur = Mem.volatile_read_u32(Mem.addr_of(G_SWAPCHAIN_IDX))
    Mem.volatile_write_u32(Mem.addr_of(G_SWAPCHAIN_IDX), (cur + 1_u32) % 3_u32)
    cur
  end
end

pub def transport_kind -> UInt32
  trusted(reason: "read active transport kind") do Mem.volatile_read_u32(Mem.addr_of(G_TRANSPORT_KIND)) end
end

pub def live_connected? -> Bool
  transport_kind != tr.TRANSPORT_DISCONNECTED && dev_ctx_id != 0_u64
end

pub def hv_mem_type -> UInt32
  trusted(reason: "read host-visible memory type index") do Mem.volatile_read_u32(Mem.addr_of(G_HV_MEM_TYPE)) end
end

pub def coherent_shm_enabled? -> Bool
  trusted(reason: "check COHERENT_SHM enabled flag") do Mem.volatile_read_u32(Mem.addr_of(G_COHERENT_SHM_ENABLED)) != 0_u32 end
end

pub def coherent_shm_mt -> UInt32
  trusted(reason: "read COHERENT_SHM memory type index") do Mem.volatile_read_u32(Mem.addr_of(G_COHERENT_SHM_MT)) end
end

# ============================================================================
# 4. Snapshot Storage, Transport Persistence & Live RPC Dispatch
# ============================================================================

pub def init_default_snapshot_if_needed!
  trusted(reason: "initialize fallback Vulkan 1.3 snapshot metadata before live connect") do
    if Mem.volatile_read_u32(Mem.addr_of(G_SNAP_VALID)) == 0_u32
      write_cstr_to_ptr(Mem.addr_of(G_SNAP_DEV_NAME), 256, "Helios Virtual GPU")
      write_cstr_to_ptr(Mem.addr_of(G_SNAP_DRV_NAME), 256, "Helios")
      write_cstr_to_ptr(Mem.addr_of(G_SNAP_DRV_INFO), 256, "Helios Demantoid Vulkan 1.3 ICD")
      Mem.volatile_write_u8(Mem.addr_of(G_SNAP_CONF_VER), 1_u8)
      Mem.volatile_write_u8(Ffi.ptr_add(Mem.addr_of(G_SNAP_CONF_VER), 1), 3_u8)
      Mem.volatile_write_u8(Ffi.ptr_add(Mem.addr_of(G_SNAP_CONF_VER), 2), 8_u8)
      Mem.volatile_write_u8(Ffi.ptr_add(Mem.addr_of(G_SNAP_CONF_VER), 3), 0_u8)
      Mem.volatile_write_u32(Mem.addr_of(G_SNAP_QF_COUNT), 1_u32)
      Mem.volatile_write_u32(Mem.addr_of(G_SNAP_QF_RAW), 7_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), vko.VK_QF_OFF_COUNT), 1_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), vko.VK_QF_OFF_TIMESTAMP_BITS), 64_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), vko.VK_QF_OFF_GRAN_X), 1_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), vko.VK_QF_OFF_GRAN_Y), 1_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), vko.VK_QF_OFF_GRAN_Z), 1_u32)
      Mem.volatile_write_u32(Mem.addr_of(G_SNAP_MT_COUNT), 2_u32)
      Mem.volatile_write_u32(Mem.addr_of(G_SNAP_MT_RAW), 1_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_MT_RAW), 4), 0_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_MT_RAW), 8), 6_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_MT_RAW), 12), 0_u32)
      Mem.volatile_write_u32(Mem.addr_of(G_SNAP_MH_COUNT), 1_u32)
      Mem.volatile_write_u64(Mem.addr_of(G_SNAP_MH_SIZES), 8589934592_u64)
      Mem.volatile_write_u32(Mem.addr_of(G_SNAP_MH_FLAGS), 1_u32)
    end
  end
end

pub def store_live_snapshot!(s: vks.VkContextSummary)
  trusted(reason: "cache live PhysicalDeviceSnapshot decoded from helios-host") do
    Mem.volatile_write_u32(Mem.addr_of(G_SNAP_VALID), 1_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_SNAP_API_VER), s.api_version)
    Mem.volatile_write_u32(Mem.addr_of(G_SNAP_DRV_VER), s.driver_version)
    Mem.volatile_write_u32(Mem.addr_of(G_SNAP_VENDOR_ID), s.vendor_id)
    Mem.volatile_write_u32(Mem.addr_of(G_SNAP_DEVICE_ID), s.device_id)
    Mem.volatile_write_u32(Mem.addr_of(G_SNAP_DEVICE_TYPE), s.device_type.to_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_SNAP_DRV_ID), vks.resolve_driver_id_for_vendor(s.driver_id, s.vendor_id))
    Mem.volatile_write_u32(Mem.addr_of(G_HV_MEM_TYPE), s.host_visible_memory_type_index)
    Mem.volatile_write_u32(Mem.addr_of(G_COHERENT_SHM_ENABLED), if s.coherent_shm_enabled then 1_u32 else 0_u32 end)
    Mem.volatile_write_u32(Mem.addr_of(G_COHERENT_SHM_MT), s.coherent_shm_memory_type_index)
    Mem.volatile_write_u32(Mem.addr_of(G_SNAP_SUBGROUP_SIZE), if s.subgroup_size == 0_u32 then 32_u32 else s.subgroup_size end)
    Mem.volatile_write_u32(Mem.addr_of(G_SNAP_BDA_SUPPORTED), if s.bda_supported then 1_u32 else 0_u32 end)
    Mem.volatile_write_u64(Mem.addr_of(G_SNAP_ROBUST_UBO_ALIGN), if s.robust_ubo_align == 0_u64 then 16_u64 else s.robust_ubo_align end)
    Mem.volatile_write_u64(Mem.addr_of(G_SNAP_ROBUST_SSBO_ALIGN), if s.robust_ssbo_align == 0_u64 then 4_u64 else s.robust_ssbo_align end)
    if s.raw_limits_bytes.size == vko.VK_LIMITS_RAW_SIZE
      ffi.memmove!(Mem.addr_of(G_SNAP_RAW_LIMITS), s.raw_limits_bytes.as_ptr, vko.VK_LIMITS_RAW_SIZE)
      Mem.volatile_write_u32(Mem.addr_of(G_SNAP_HAS_RAW_LIMITS), 1_u32)
    else
      Mem.volatile_write_u32(Mem.addr_of(G_SNAP_HAS_RAW_LIMITS), 0_u32)
    end
    Mem.volatile_write_u32(Mem.addr_of(G_SNAP_HAS_CORE_FEATS), if s.has_core_feature_bits then 1_u32 else 0_u32 end)
    Mem.volatile_write_u64(Mem.addr_of(G_SNAP_F10_BITS), s.features10_bits)
    Mem.volatile_write_u32(Mem.addr_of(G_SNAP_F11_BITS), s.features11_bits)
    Mem.volatile_write_u64(Mem.addr_of(G_SNAP_F12_BITS), s.features12_bits)
    Mem.volatile_write_u32(Mem.addr_of(G_SNAP_F13_BITS), s.features13_bits)
    f_cnt = if s.format_properties.size > 256_u64 then 256_u32 else s.format_properties.size.to_u32 end
    Mem.volatile_write_u32(Mem.addr_of(G_SNAP_FMT_COUNT), f_cnt)
    for fi in 0...f_cnt.to_i64
      fp = s.format_properties[fi]
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_FMT_IDS), fi * 4), fp.format.to_u32)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_SNAP_FMT_LIN), fi * 8), fp.linear_features)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_SNAP_FMT_OPT), fi * 8), fp.optimal_features)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_SNAP_FMT_BUF), fi * 8), fp.buffer_features)
    end
    write_cstr_to_ptr(Mem.addr_of(G_SNAP_DEV_NAME), 256, s.device_name)
    write_cstr_to_ptr(Mem.addr_of(G_SNAP_DRV_NAME), 256, if s.driver_name.empty? then "Helios" else s.driver_name end)
    write_cstr_to_ptr(Mem.addr_of(G_SNAP_DRV_INFO), 256, if s.driver_info.empty? then "Helios Demantoid Vulkan 1.3 ICD" else s.driver_info end)
    for ui in 0...16
      Mem.volatile_write_u8(Ffi.ptr_add(Mem.addr_of(G_SNAP_PC_UUID), ui), s.pipeline_cache_uuid[ui])
      Mem.volatile_write_u8(Ffi.ptr_add(Mem.addr_of(G_SNAP_DEV_UUID), ui), s.device_uuid[ui])
    end
    if s.conformance_version[0] == 0_u8 && s.conformance_version[1] == 0_u8
      Mem.volatile_write_u8(Mem.addr_of(G_SNAP_CONF_VER), 1_u8)
      Mem.volatile_write_u8(Ffi.ptr_add(Mem.addr_of(G_SNAP_CONF_VER), 1), 3_u8)
      Mem.volatile_write_u8(Ffi.ptr_add(Mem.addr_of(G_SNAP_CONF_VER), 2), 8_u8)
      Mem.volatile_write_u8(Ffi.ptr_add(Mem.addr_of(G_SNAP_CONF_VER), 3), 0_u8)
    else
      for ci in 0...4
        Mem.volatile_write_u8(Ffi.ptr_add(Mem.addr_of(G_SNAP_CONF_VER), ci), s.conformance_version[ci])
      end
    end
    q_cnt = if s.queue_families.size > 16_u64 then 16_u32 else s.queue_families.size.to_u32 end
    if q_cnt > 0_u32
      Mem.volatile_write_u32(Mem.addr_of(G_SNAP_QF_COUNT), q_cnt)
      for qi in 0...q_cnt.to_i64
        qf = s.queue_families[qi]
        base_off = qi * vko.VK_QF_PROPS_STRIDE
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), base_off + vko.VK_QF_OFF_FLAGS), qf.queue_flags)
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), base_off + vko.VK_QF_OFF_COUNT), qf.queue_count)
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), base_off + vko.VK_QF_OFF_TIMESTAMP_BITS), qf.timestamp_valid_bits)
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), base_off + vko.VK_QF_OFF_GRAN_X), qf.granularity_x)
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), base_off + vko.VK_QF_OFF_GRAN_Y), qf.granularity_y)
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), base_off + vko.VK_QF_OFF_GRAN_Z), qf.granularity_z)
      end
    end
    m_cnt = if s.memory_types.size > 32_u64 then 32_u32 else s.memory_types.size.to_u32 end
    if m_cnt > 0_u32
      Mem.volatile_write_u32(Mem.addr_of(G_SNAP_MT_COUNT), m_cnt)
      for mi in 0...m_cnt.to_i64
        mt = s.memory_types[mi]
        base_off = mi * vko.VK_PHYS_MEM_TYPE_STRIDE
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_MT_RAW), base_off + vko.VK_PHYS_MEM_TYPE_OFF_FLAGS), mt.property_flags)
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_MT_RAW), base_off + vko.VK_PHYS_MEM_TYPE_OFF_HEAP_IDX), mt.heap_index)
      end
    end
    h_cnt = if s.memory_heaps.size > 16_u64 then 16_u32 else s.memory_heaps.size.to_u32 end
    if h_cnt > 0_u32
      Mem.volatile_write_u32(Mem.addr_of(G_SNAP_MH_COUNT), h_cnt)
      for hi in 0...h_cnt.to_i64
        mh = s.memory_heaps[hi]
        Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_SNAP_MH_SIZES), hi * 8), mh.size)
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_MH_FLAGS), hi * 4), mh.flags)
      end
    end
  end
end

pub def fill_snapshot_props(p_props: RawPtr)
  trusted(reason: "populate VkPhysicalDeviceProperties from cached live GPU snapshot") do
    Mem.volatile_zero(p_props, vko.VK_PHYS_PROPS_SIZE)
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_PHYS_PROPS_OFF_API_VERSION), Mem.volatile_read_u32(Mem.addr_of(G_SNAP_API_VER)))
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_PHYS_PROPS_OFF_DRIVER_VERSION), Mem.volatile_read_u32(Mem.addr_of(G_SNAP_DRV_VER)))
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_PHYS_PROPS_OFF_VENDOR_ID), Mem.volatile_read_u32(Mem.addr_of(G_SNAP_VENDOR_ID)))
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_PHYS_PROPS_OFF_DEVICE_ID), Mem.volatile_read_u32(Mem.addr_of(G_SNAP_DEVICE_ID)))
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_PHYS_PROPS_OFF_DEVICE_TYPE), Mem.volatile_read_u32(Mem.addr_of(G_SNAP_DEVICE_TYPE)))
    copy_fixed256_to_ptr(Ffi.ptr_add(p_props, vko.VK_PHYS_PROPS_OFF_DEVICE_NAME), Mem.addr_of(G_SNAP_DEV_NAME))
    for ui in 0...16
      Mem.volatile_write_u8(Ffi.ptr_add(p_props, vko.VK_PHYS_PROPS_OFF_PIPELINE_CACHE_UUID + ui), Mem.volatile_read_u8(Ffi.ptr_add(Mem.addr_of(G_SNAP_PC_UUID), ui)))
    end
    if Mem.volatile_read_u32(Mem.addr_of(G_SNAP_HAS_RAW_LIMITS)) != 0_u32
      ffi.memmove!(Ffi.ptr_add(p_props, vko.VK_PHYS_PROPS_OFF_LIMITS), Mem.addr_of(G_SNAP_RAW_LIMITS), vko.VK_LIMITS_RAW_SIZE)
    else
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_IMG_DIM_1D), 16384_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_IMG_DIM_2D), 16384_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_IMG_DIM_3D), 2048_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_IMG_DIM_CUBE), 16384_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_IMG_ARRAY_LAYERS), 2048_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_UBO_RANGE), 65536_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_SSBO_RANGE), 134217728_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_PUSH_CONSTANTS), 256_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_MEM_ALLOCS), 4096_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_SAMPLER_ALLOCS), 4000_u32)
      Mem.volatile_write_u64(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_BUF_IMG_GRANULARITY), 1024_u64)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_BOUND_DESC_SETS), 8_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_PER_STAGE_SAMPLERS), 1048576_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_PER_STAGE_UBOS), 1048576_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_PER_STAGE_SSBOS), 1048576_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_PER_STAGE_SAMPLED_IMGS), 1048576_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_PER_STAGE_STORAGE_IMGS), 1048576_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_PER_STAGE_INPUT_ATTS), 1048576_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_PER_STAGE_RES), 4294967295_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_DESC_SET_SAMPLERS), 1048576_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_DESC_SET_UBOS), 1048576_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_DESC_SET_UBOS_DYN), 15_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_DESC_SET_SSBOS), 1048576_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_DESC_SET_SSBOS_DYN), 16_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_DESC_SET_SAMPLED_IMGS), 1048576_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_DESC_SET_STORAGE_IMGS), 1048576_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_DESC_SET_INPUT_ATTS), 1048576_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_VTX_ATTRS), 32_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_VTX_BINDS), 32_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_VTX_ATTR_OFF), 2047_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_VTX_BIND_STRIDE), 2048_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_VTX_OUT_COMPS), 128_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_FRAG_IN_COMPS), 128_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_FRAG_OUT_ATTS), 8_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_FRAG_COMBINED_RES), 16_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_COMPUTE_SHARED_MEM), 49152_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_COMPUTE_WG_COUNT_X), 65535_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_COMPUTE_WG_COUNT_Y), 65535_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_COMPUTE_WG_COUNT_Z), 65535_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_COMPUTE_WG_INVOC), 1024_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_COMPUTE_WG_SIZE_X), 1024_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_COMPUTE_WG_SIZE_Y), 1024_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_COMPUTE_WG_SIZE_Z), 64_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_VIEWPORTS), 16_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_VP_DIM_X), 16384_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_VP_DIM_Y), 16384_u32)
      Mem.volatile_write_u64(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MIN_MEM_MAP_ALIGN), 64_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MIN_TEXEL_BUF_ALIGN), 256_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MIN_UBO_ALIGN), 256_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MIN_SSBO_ALIGN), 256_u64)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_FB_WIDTH), 16384_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_FB_HEIGHT), 16384_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_FB_LAYERS), 2048_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_FB_COLOR_SAMPLES), 0xF_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_FB_DEPTH_SAMPLES), 0xF_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_FB_STENCIL_SAMPLES), 0xF_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_FB_NO_ATT_SAMPLES), 0xF_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_COLOR_ATTS), 8_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_SAMPLED_COLOR_SAMPLES), 0xF_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_SAMPLED_INT_SAMPLES), 0xF_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_SAMPLED_DEPTH_SAMPLES), 0xF_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_SAMPLED_STENCIL_SAMPLES), 0xF_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_STORAGE_IMG_SAMPLES), 0xF_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_TS_COMPUTE_GFX), 1_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_TIMESTAMP_PERIOD), vko.VK_F32_ONE_BITS)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_CLIP_DISTS), 8_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_CULL_DISTS), 8_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_COMB_CLIP_CULL), 8_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_POINT_SIZE_MIN), vko.VK_F32_ONE_BITS)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_POINT_SIZE_MAX), 0x42800000_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_LINE_WIDTH_MIN), vko.VK_F32_ONE_BITS)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_LINE_WIDTH_MAX), 0x41000000_u32)
      Mem.volatile_write_u64(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_NON_COHERENT_ATOM_SIZE), 256_u64)
    end
  end
end

pub def fill_pipeline_cache_header(dst: RawPtr)
  return if Ffi.null?(dst)
  trusted(reason: "populate spec-exact 32-byte VkPipelineCacheHeaderVersionOne from cached GPU snapshot") do
    Mem.volatile_write_u32(dst, 32_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(dst, 4), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(dst, 8), Mem.volatile_read_u32(Mem.addr_of(G_SNAP_VENDOR_ID)))
    Mem.volatile_write_u32(Ffi.ptr_add(dst, 12), Mem.volatile_read_u32(Mem.addr_of(G_SNAP_DEVICE_ID)))
    for ui in 0...16
      b = Mem.volatile_read_u8(Ffi.ptr_add(Mem.addr_of(G_SNAP_PC_UUID), ui))
      Mem.volatile_write_u8(Ffi.ptr_add(dst, 16 + ui), b)
    end
  end
end

pub def fill_snapshot_features(p_features: RawPtr)
  Mem.volatile_zero(p_features, vko.VK_PHYS_FEATURES_SIZE)
  has_cf = trusted(reason: "read cached core feature bitmask presence flag") do Mem.volatile_read_u32(Mem.addr_of(G_SNAP_HAS_CORE_FEATS)) end
  if has_cf != 0_u32
    f10 = trusted(reason: "read cached host VkPhysicalDeviceFeatures bitmask") do Mem.volatile_read_u64(Mem.addr_of(G_SNAP_F10_BITS)) end
    for bi in 0...55
      v = if ((f10 >> bi.to_u64) & 1_u64) != 0_u64 then 1_u32 else 0_u32 end
      Mem.volatile_write_u32(Ffi.ptr_add(p_features, bi * 4), v)
    end
  else
    Mem.volatile_write_u32(Ffi.ptr_add(p_features, vko.VK_FEAT_OFF_ROBUST_BUFFER_ACCESS), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_features, vko.VK_FEAT_OFF_FULL_DRAW_INDEX_U32), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_features, vko.VK_FEAT_OFF_INDEPENDENT_BLEND), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_features, vko.VK_FEAT_OFF_DEPTH_CLAMP), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_features, vko.VK_FEAT_OFF_FILL_MODE_NON_SOLID), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_features, vko.VK_FEAT_OFF_WIDE_LINES), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_features, vko.VK_FEAT_OFF_SAMPLER_ANISOTROPY), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_features, vko.VK_FEAT_OFF_VERTEX_STORES_ATOMICS), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_features, vko.VK_FEAT_OFF_FRAGMENT_STORES_ATOMICS), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_features, vko.VK_FEAT_OFF_SHADER_INT64), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_features, vko.VK_FEAT_OFF_SHADER_INT16), 1_u32)
  end
end

pub def fill_snapshot_features_pnext_node(node: RawPtr, stype: UInt32, off: Int64)
  has_cf = trusted(reason: "read cached core feature bitmask presence flag") do Mem.volatile_read_u32(Mem.addr_of(G_SNAP_HAS_CORE_FEATS)) end
  if stype == vko.VK_STYPE_PHYS_DEV_VULKAN_1_1_FEATURES
    if has_cf != 0_u32
      f11 = trusted(reason: "read cached host Vulkan11Features bitmask") do Mem.volatile_read_u32(Mem.addr_of(G_SNAP_F11_BITS)) end
      for bi in 0...12
        v = if ((f11 >> bi.to_u32) & 1_u32) != 0_u32 then 1_u32 else 0_u32 end
        Mem.volatile_write_u32(Ffi.ptr_add(node, off + bi * 4), v)
      end
    else
      Mem.volatile_write_u32(Ffi.ptr_add(node, off), 1_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(node, off + 40), 1_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(node, off + 44), 1_u32)
    end
  elsif stype == vko.VK_STYPE_PHYS_DEV_VULKAN_1_2_FEATURES
    bda_flag = trusted(reason: "read cached BDA support flag from live GPU snapshot") do Mem.volatile_read_u32(Mem.addr_of(G_SNAP_BDA_SUPPORTED)) end
    if has_cf != 0_u32
      f12 = trusted(reason: "read cached host Vulkan12Features bitmask") do Mem.volatile_read_u64(Mem.addr_of(G_SNAP_F12_BITS)) end
      for bi in 0...47
        v = if ((f12 >> bi.to_u64) & 1_u64) != 0_u64 then 1_u32 else 0_u32 end
        Mem.volatile_write_u32(Ffi.ptr_add(node, off + bi * 4), v)
      end
    end
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_VK12_FEAT_OFF_DESC_INDEXING), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_VK12_FEAT_OFF_SCALAR_BLOCK), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_VK12_FEAT_OFF_IMAGELESS_FB), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_VK12_FEAT_OFF_UBO_STD_LAYOUT), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_VK12_FEAT_OFF_SEP_DS_LAYOUTS), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_VK12_FEAT_OFF_HOST_QUERY_RESET), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_VK12_FEAT_OFF_TIMELINE_SEM), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_VK12_FEAT_OFF_BDA), bda_flag)
  elsif stype == vko.VK_STYPE_PHYS_DEV_VULKAN_1_3_FEATURES
    if has_cf != 0_u32
      f13 = trusted(reason: "read cached host Vulkan13Features bitmask") do Mem.volatile_read_u32(Mem.addr_of(G_SNAP_F13_BITS)) end
      for bi in 0...15
        v = if ((f13 >> bi.to_u32) & 1_u32) != 0_u32 then 1_u32 else 0_u32 end
        Mem.volatile_write_u32(Ffi.ptr_add(node, off + bi * 4), v)
      end
    end
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_VK13_FEAT_OFF_INLINE_UBO), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_VK13_FEAT_OFF_DEMOTE_HELPER), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_VK13_FEAT_OFF_SYNC2), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_VK13_FEAT_OFF_DYNAMIC_RENDERING), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_VK13_FEAT_OFF_MAINTENANCE4), 1_u32)
  elsif stype == vko.VK_STYPE_BDA_FEATURES
    bda_flag = trusted(reason: "read cached BDA support flag") do Mem.volatile_read_u32(Mem.addr_of(G_SNAP_BDA_SUPPORTED)) end
    Mem.volatile_write_u32(Ffi.ptr_add(node, off), bda_flag)
  elsif stype == vko.VK_STYPE_DYNAMIC_RENDERING_FEATURES
    Mem.volatile_write_u32(Ffi.ptr_add(node, off), 1_u32)
  elsif stype == vko.VK_STYPE_ROBUSTNESS_2_FEATURES_EXT
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_ROB2_FEAT_OFF_ROBUST_BUF2), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_ROB2_FEAT_OFF_ROBUST_IMG2), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_ROB2_FEAT_OFF_NULL_DESC), 1_u32)
  elsif stype == vko.VK_STYPE_MAINTENANCE5_FEATURES_KHR
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_M5_FEAT_OFF_MAINTENANCE5), 1_u32)
  elsif stype == vko.VK_STYPE_CUSTOM_BORDER_COLOR_FEATURES_EXT
    Mem.volatile_write_u32(Ffi.ptr_add(node, off), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + 4), 1_u32)
  elsif stype == vko.VK_STYPE_LINE_RAST_FEATURES_EXT
    for li in 0...6
      Mem.volatile_write_u32(Ffi.ptr_add(node, off + li * 4), 1_u32)
    end
  elsif stype == vko.VK_STYPE_TIMELINE_SEM_FEATURES ||
        stype == vko.VK_STYPE_SYNC2_FEATURES ||
        stype == vko.VK_STYPE_HOST_QUERY_RESET_FEATURES ||
        stype == vko.VK_STYPE_MAINTENANCE4_FEATURES
    Mem.volatile_write_u32(Ffi.ptr_add(node, off), 1_u32)
  end
end

pub def fill_snapshot_pnext_node(node: RawPtr, stype: UInt32, off: Int64)
  if stype == vko.VK_STYPE_PHYS_DEV_DRIVER_PROPS || stype == vko.VK_STYPE_PHYS_DEV_VULKAN_1_2_PROPS
    trusted(reason: "populate VkPhysicalDeviceDriverProperties / Vulkan12Properties from live snapshot") do
      Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_DRV_PROPS_OFF_DRIVER_ID), Mem.volatile_read_u32(Mem.addr_of(G_SNAP_DRV_ID)))
      copy_fixed256_to_ptr(Ffi.ptr_add(node, off + vko.VK_DRV_PROPS_OFF_DRIVER_NAME), Mem.addr_of(G_SNAP_DRV_NAME))
      copy_fixed256_to_ptr(Ffi.ptr_add(node, off + vko.VK_DRV_PROPS_OFF_DRIVER_INFO), Mem.addr_of(G_SNAP_DRV_INFO))
      for ci in 0...4
        Mem.volatile_write_u8(Ffi.ptr_add(node, off + vko.VK_DRV_PROPS_OFF_CONFORMANCE_VER + ci), Mem.volatile_read_u8(Ffi.ptr_add(Mem.addr_of(G_SNAP_CONF_VER), ci)))
      end
      if stype == vko.VK_STYPE_PHYS_DEV_VULKAN_1_2_PROPS
        Mem.volatile_write_u64(Ffi.ptr_add(node, off + vko.VK_VK12_PROPS_OFF_MAX_TIMELINE_DIFF), 0x7FFFFFFF_u64)
      end
    end
  elsif stype == vko.VK_STYPE_TIMELINE_SEM_PROPS
    Mem.volatile_write_u64(Ffi.ptr_add(node, off), 0x7FFFFFFF_u64)
  elsif stype == vko.VK_STYPE_PHYS_DEV_SUBGROUP_PROPS
    sg = trusted(reason: "read real host-probed subgroupSize from live snapshot") do
      v = Mem.volatile_read_u32(Mem.addr_of(G_SNAP_SUBGROUP_SIZE))
      if v == 0_u32 then 32_u32 else v end
    end
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_SUBGROUP_PROPS_OFF_SIZE), sg)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_SUBGROUP_PROPS_OFF_STAGES), 0x3F_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_SUBGROUP_PROPS_OFF_OPS), 0xFF_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_SUBGROUP_PROPS_OFF_QUAD_ALL), 1_u32)
  elsif stype == vko.VK_STYPE_PHYS_DEV_ID_PROPS || stype == vko.VK_STYPE_PHYS_DEV_VULKAN_1_1_PROPS
    trusted(reason: "populate VkPhysicalDeviceIDProperties / Vulkan11Properties from live snapshot") do
      for ui in 0...16
        Mem.volatile_write_u8(Ffi.ptr_add(node, off + vko.VK_ID_PROPS_OFF_DEVICE_UUID + ui), Mem.volatile_read_u8(Ffi.ptr_add(Mem.addr_of(G_SNAP_DEV_UUID), ui)))
        Mem.volatile_write_u8(Ffi.ptr_add(node, off + vko.VK_ID_PROPS_OFF_DRIVER_UUID + ui), Mem.volatile_read_u8(Ffi.ptr_add(Mem.addr_of(G_SNAP_PC_UUID), ui)))
      end
      if stype == vko.VK_STYPE_PHYS_DEV_VULKAN_1_1_PROPS
        sgv = Mem.volatile_read_u32(Mem.addr_of(G_SNAP_SUBGROUP_SIZE))
        sg = if sgv == 0_u32 then 32_u32 else sgv end
        Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_VK11_PROPS_OFF_SUBGROUP_SIZE), sg)
        Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_VK11_PROPS_OFF_SUBGROUP_STAGES), 0x3F_u32)
        Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_VK11_PROPS_OFF_SUBGROUP_OPS), 0xFF_u32)
        Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_VK11_PROPS_OFF_SUBGROUP_QUAD), 1_u32)
        Mem.volatile_write_u64(Ffi.ptr_add(node, off + vko.VK_VK11_PROPS_OFF_MAX_MEM_ALLOC_SZ), 4294967296_u64)
      end
    end
  elsif stype == vko.VK_STYPE_PHYS_DEV_VULKAN_1_3_PROPS
    sg = trusted(reason: "read subgroupSize for Vulkan13Properties") do
      v = Mem.volatile_read_u32(Mem.addr_of(G_SNAP_SUBGROUP_SIZE))
      if v == 0_u32 then 32_u32 else v end
    end
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_VK13_PROPS_OFF_MIN_SG), sg)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_VK13_PROPS_OFF_MAX_SG), sg)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_VK13_PROPS_OFF_MAX_WG_SGS), 32_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_VK13_PROPS_OFF_REQ_SG_STAGES), 0x20_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_VK13_PROPS_OFF_MAX_INLINE_UBO), 256_u32)
    Mem.volatile_write_u64(Ffi.ptr_add(node, off + vko.VK_VK13_PROPS_OFF_MAX_BUF_SZ), 4294967296_u64)
  elsif stype == vko.VK_STYPE_ROBUSTNESS_2_PROPS_EXT
    ssbo_a = trusted(reason: "read cached robustStorageBufferAccessSizeAlignment") do Mem.volatile_read_u64(Mem.addr_of(G_SNAP_ROBUST_SSBO_ALIGN)) end
    ubo_a = trusted(reason: "read cached robustUniformBufferAccessSizeAlignment") do Mem.volatile_read_u64(Mem.addr_of(G_SNAP_ROBUST_UBO_ALIGN)) end
    Mem.volatile_write_u64(Ffi.ptr_add(node, off + vko.VK_ROB2_PROPS_OFF_SSBO_ALIGN), if ssbo_a == 0_u64 then 4_u64 else ssbo_a end)
    Mem.volatile_write_u64(Ffi.ptr_add(node, off + vko.VK_ROB2_PROPS_OFF_UBO_ALIGN), if ubo_a == 0_u64 then 16_u64 else ubo_a end)
  elsif stype == vko.VK_STYPE_MAINTENANCE5_PROPS_KHR
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_M5_PROPS_OFF_EARLY_FRAG_COV), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_M5_PROPS_OFF_EARLY_FRAG_MASK), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_M5_PROPS_OFF_DS_SWIZZLE_ONE), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_M5_PROPS_OFF_POLY_POINT_SIZE), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_M5_PROPS_OFF_NON_STRICT_1PX), 1_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(node, off + vko.VK_M5_PROPS_OFF_NON_STRICT_WIDE), 1_u32)
  elsif stype == vko.VK_STYPE_CUSTOM_BORDER_COLOR_PROPS_EXT
    Mem.volatile_write_u32(Ffi.ptr_add(node, off), 4000_u32)
  elsif stype == vko.VK_STYPE_LINE_RAST_PROPS_EXT
    Mem.volatile_write_u32(Ffi.ptr_add(node, off), 8_u32)
  end
end

pub def fill_snapshot_format_props(fmt: Int32, p_props: RawPtr, p_props3: RawPtr, props3_off: Int64)
  trusted(reason: "populate VkFormatProperties and optional VkFormatProperties3 from cached host snapshot") do
    cnt = Mem.volatile_read_u32(Mem.addr_of(G_SNAP_FMT_COUNT))
    mut lin: UInt64 = 0x1FFF_u64
    mut opt: UInt64 = 0x1FFF_u64
    mut buf: UInt64 = 0x1FFF_u64
    if cnt > 0_u32
      lin = 0_u64
      opt = 0_u64
      buf = 0_u64
      safe_c = if cnt > 256_u32 then 256_u32 else cnt end
      for fi in 0...safe_c.to_i64
        fid = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_FMT_IDS), fi * 4)).to_i32
        if fid == fmt
          lin = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_SNAP_FMT_LIN), fi * 8))
          opt = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_SNAP_FMT_OPT), fi * 8))
          buf = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_SNAP_FMT_BUF), fi * 8))
          break
        end
      end
    end
    if !Ffi.null?(p_props)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_FMT_PROPS_OFF_LINEAR), (lin & 0xFFFF_FFFF_u64).to_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_FMT_PROPS_OFF_OPTIMAL), (opt & 0xFFFF_FFFF_u64).to_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_FMT_PROPS_OFF_BUFFER), (buf & 0xFFFF_FFFF_u64).to_u32)
    end
    if !Ffi.null?(p_props3)
      Mem.volatile_write_u64(Ffi.ptr_add(p_props3, props3_off + vko.VK_FMT_PROPS3_OFF_LINEAR), lin)
      Mem.volatile_write_u64(Ffi.ptr_add(p_props3, props3_off + vko.VK_FMT_PROPS3_OFF_OPTIMAL), opt)
      Mem.volatile_write_u64(Ffi.ptr_add(p_props3, props3_off + vko.VK_FMT_PROPS3_OFF_BUFFER), buf)
    end
  end
end

pub def mem_type_flags(mt_idx: UInt32) -> UInt32
  trusted(reason: "read cached VkMemoryType.propertyFlags for memoryTypeIndex") do
    cnt = Mem.volatile_read_u32(Mem.addr_of(G_SNAP_MT_COUNT))
    return 0_u32 if mt_idx >= cnt || mt_idx >= 32_u32
    Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_MT_RAW), mt_idx.to_i64 * vko.VK_PHYS_MEM_TYPE_STRIDE + vko.VK_PHYS_MEM_TYPE_OFF_FLAGS))
  end
end

pub def fill_snapshot_mem_props(p_mem: RawPtr)
  trusted(reason: "populate VkPhysicalDeviceMemoryProperties from cached live GPU snapshot") do
    Mem.volatile_zero(p_mem, vko.VK_PHYS_MEM_PROPS_SIZE)
    mt_cnt = Mem.volatile_read_u32(Mem.addr_of(G_SNAP_MT_COUNT))
    safe_mt = if mt_cnt > 32_u32 then 32_u32 else mt_cnt end
    Mem.volatile_write_u32(Ffi.ptr_add(p_mem, vko.VK_PHYS_MEM_OFF_TYPE_COUNT), safe_mt)
    for mi in 0...safe_mt.to_i64
      pf = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_MT_RAW), mi * vko.VK_PHYS_MEM_TYPE_STRIDE + vko.VK_PHYS_MEM_TYPE_OFF_FLAGS))
      hi = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_MT_RAW), mi * vko.VK_PHYS_MEM_TYPE_STRIDE + vko.VK_PHYS_MEM_TYPE_OFF_HEAP_IDX))
      Mem.volatile_write_u32(Ffi.ptr_add(p_mem, vko.VK_PHYS_MEM_OFF_TYPES + mi * vko.VK_PHYS_MEM_TYPE_STRIDE + vko.VK_PHYS_MEM_TYPE_OFF_FLAGS), pf)
      Mem.volatile_write_u32(Ffi.ptr_add(p_mem, vko.VK_PHYS_MEM_OFF_TYPES + mi * vko.VK_PHYS_MEM_TYPE_STRIDE + vko.VK_PHYS_MEM_TYPE_OFF_HEAP_IDX), hi)
    end
    mh_cnt = Mem.volatile_read_u32(Mem.addr_of(G_SNAP_MH_COUNT))
    safe_mh = if mh_cnt > 16_u32 then 16_u32 else mh_cnt end
    Mem.volatile_write_u32(Ffi.ptr_add(p_mem, vko.VK_PHYS_MEM_OFF_HEAP_COUNT), safe_mh)
    for hi in 0...safe_mh.to_i64
      sz = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_SNAP_MH_SIZES), hi * 8))
      fl = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_MH_FLAGS), hi * 4))
      Mem.volatile_write_u64(Ffi.ptr_add(p_mem, vko.VK_PHYS_MEM_OFF_HEAPS + hi * vko.VK_PHYS_MEM_HEAP_STRIDE + vko.VK_PHYS_MEM_HEAP_OFF_SIZE), sz)
      Mem.volatile_write_u32(Ffi.ptr_add(p_mem, vko.VK_PHYS_MEM_OFF_HEAPS + hi * vko.VK_PHYS_MEM_HEAP_STRIDE + vko.VK_PHYS_MEM_HEAP_OFF_FLAGS), fl)
    end
  end
end

pub def copy_snapshot_queue_families(p_out: RawPtr, to_w: UInt32, item_stride: Int64, payload_off: Int64)
  trusted(reason: "copy cached VkQueueFamilyProperties array") do
    for qi in 0...to_w.to_i64
      src_off = qi * vko.VK_QF_PROPS_STRIDE
      dst_q = Ffi.ptr_add(p_out, qi * item_stride + payload_off)
      for f in 0...6
        v = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), src_off + f * 4))
        Mem.volatile_write_u32(Ffi.ptr_add(dst_q, f * 4), v)
      end
    end
  end
end

pub def snapshot_qf_count -> UInt32
  trusted(reason: "read cached queue family count") do
    c = Mem.volatile_read_u32(Mem.addr_of(G_SNAP_QF_COUNT))
    if c == 0_u32 then 1_u32 elsif c > 16_u32 then 16_u32 else c end
  end
end

pub def store_raw_shm!(r: tr.ShmRawTransport)
  trusted(reason: "cache persistent SHM BAR2 mapping & broker descriptors in global state") do
    Mem.volatile_write_u32(Mem.addr_of(G_TRANSPORT_KIND), tr.TRANSPORT_SHM_LEASED)
    Mem.volatile_write_u32(Mem.addr_of(G_SHM_BROKER_FD), r.broker_fd.to_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_SHM_BAR2_FD), r.shm_fd.to_u32)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_BASE), r.shm_base)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_LEN), r.shm_len)
    Mem.volatile_write_u32(Mem.addr_of(G_SHM_QID), r.queue_id)
    Mem.volatile_write_u32(Mem.addr_of(G_SHM_MAX_INLINE), r.max_inline)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_QT_OFF), r.qt_off)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_CMD_OFF), r.cmd_off)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_CMD_CAP), r.cmd_cap)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_COMP_OFF), r.comp_off)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_COMP_CAP), r.comp_cap)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_BA_OFF), r.ba_off)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_BA_SZ), r.ba_sz)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_G2H_OFF), r.g2h_off)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_G2H_CAP), r.g2h_cap)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_H2G_OFF), r.h2g_off)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_H2G_CAP), r.h2g_cap)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_COH_OFF), r.coh_heap_off)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_COH_SZ), r.coh_heap_sz)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_SLAB_UNIT_SZ), r.slab_size)
    Mem.volatile_write_u32(Mem.addr_of(G_SHM_SLAB_TOTAL_CNT), r.slab_count)
    Mem.volatile_write_u64(Mem.addr_of(G_ACTIVE_FEATS), r.active_features)
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_SEQ), 2_u64)
  end
end

pub def store_tcp_transport!(fd: Int32, seq: UInt64, feats: UInt64, inst_ctx: UInt64)
  trusted(reason: "save authenticated TCP fd and instance context id") do
    Mem.volatile_write_u32(Mem.addr_of(G_TRANSPORT_KIND), tr.TRANSPORT_TCP_STREAM)
    Mem.volatile_write_u32(Mem.addr_of(G_TCP_FD), fd.to_u32)
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_SEQ), seq)
    Mem.volatile_write_u64(Mem.addr_of(G_ACTIVE_FEATS), feats)
    Mem.volatile_write_u64(Mem.addr_of(G_INST_CTX_ID), inst_ctx)
  end
end

pub def load_raw_shm -> tr.ShmRawTransport
  trusted(reason: "read cached persistent SHM BAR2 mapping & geometry from global state") do
    tr.ShmRawTransport.new(
      broker_fd: Mem.volatile_read_u32(Mem.addr_of(G_SHM_BROKER_FD)).to_i32,
      shm_fd: Mem.volatile_read_u32(Mem.addr_of(G_SHM_BAR2_FD)).to_i32,
      shm_base: Mem.volatile_read_u64(Mem.addr_of(G_SHM_BASE)),
      shm_len: Mem.volatile_read_u64(Mem.addr_of(G_SHM_LEN)),
      queue_id: Mem.volatile_read_u32(Mem.addr_of(G_SHM_QID)),
      max_inline: Mem.volatile_read_u32(Mem.addr_of(G_SHM_MAX_INLINE)),
      qt_off: Mem.volatile_read_u64(Mem.addr_of(G_SHM_QT_OFF)),
      cmd_off: Mem.volatile_read_u64(Mem.addr_of(G_SHM_CMD_OFF)),
      cmd_cap: Mem.volatile_read_u64(Mem.addr_of(G_SHM_CMD_CAP)),
      comp_off: Mem.volatile_read_u64(Mem.addr_of(G_SHM_COMP_OFF)),
      comp_cap: Mem.volatile_read_u64(Mem.addr_of(G_SHM_COMP_CAP)),
      ba_off: Mem.volatile_read_u64(Mem.addr_of(G_SHM_BA_OFF)),
      ba_sz: Mem.volatile_read_u64(Mem.addr_of(G_SHM_BA_SZ)),
      g2h_off: Mem.volatile_read_u64(Mem.addr_of(G_SHM_G2H_OFF)),
      g2h_cap: Mem.volatile_read_u64(Mem.addr_of(G_SHM_G2H_CAP)),
      h2g_off: Mem.volatile_read_u64(Mem.addr_of(G_SHM_H2G_OFF)),
      h2g_cap: Mem.volatile_read_u64(Mem.addr_of(G_SHM_H2G_CAP)),
      coh_heap_off: Mem.volatile_read_u64(Mem.addr_of(G_SHM_COH_OFF)),
      coh_heap_sz: Mem.volatile_read_u64(Mem.addr_of(G_SHM_COH_SZ)),
      slab_size: Mem.volatile_read_u64(Mem.addr_of(G_SHM_SLAB_UNIT_SZ)),
      slab_count: Mem.volatile_read_u32(Mem.addr_of(G_SHM_SLAB_TOTAL_CNT)),
      active_features: Mem.volatile_read_u64(Mem.addr_of(G_ACTIVE_FEATS))
    )
  end
end

pub def live_call_rpc!(opcode: UInt16, ctx_id: UInt64, payload: Bytes) -> Result[Array[UInt8], String]
  kind = transport_kind
  mask = debug_mask
  if kind == tr.TRANSPORT_SHM_LEASED
    seq = alloc_seq_id!
    dt.trace_rpc_line(mask, "helios-vk-icd", ctx_id, opcode, seq, "sync SHM call")
    scratch_addr = trusted(reason: "address of static 64 KiB BSS SHM rx scratch under G_LIVE_VK_LOCK") do
      ffi.ptr_to_u64(Mem.addr_of(G_VK_SHM_RX_SCRATCH))
    end
    res = tr.raw_shm_call_rpc_into_scratch!(load_raw_shm, opcode, seq, ctx_id, payload, scratch_addr, 65536_u64)
    match res
      when Ok(v)  then return Ok(v)
      when Err(e) then
        if dt.trace_enabled?(mask, dt.TRACE_RPC)
          dt.log_error_line(dt.format_rpc_error("helios-vk-icd", ctx_id, opcode, seq, e))
        end
        return Err(e)
    end
  end
  fd = trusted(reason: "read cached TCP socket fd") do Mem.volatile_read_u32(Mem.addr_of(G_TCP_FD)).to_i32 end
  return Err("no live helios-host connection") if fd < 0_i32
  seq = trusted(reason: "read next RPC sequence number") do Mem.volatile_read_u64(Mem.addr_of(G_NEXT_SEQ)) end
  feats = trusted(reason: "read active negotiated features") do Mem.volatile_read_u64(Mem.addr_of(G_ACTIVE_FEATS)) end
  mut tcp = tr.VkTcpTransport.from_raw_fd(fd, seq, feats)
  res = tcp.call_rpc!(opcode, ctx_id, payload)
  new_seq = tcp.next_seq_id
  _ = tcp.into_raw_fd!
  trusted(reason: "store updated RPC sequence number") do Mem.volatile_write_u64(Mem.addr_of(G_NEXT_SEQ), new_seq) end
  res
end

pub def live_read_vk_memory_chunk_into_ptr!(
  ctx_id: UInt64,
  req_payload: Bytes,
  dst_ptr: RawPtr,
  dst_cap: UInt64
) -> Result[Int32, String]
  kind = transport_kind
  if kind == tr.TRANSPORT_SHM_LEASED
    seq = alloc_seq_id!
    scratch_addr = trusted(reason: "address of static 64 KiB BSS SHM rx scratch under G_LIVE_VK_LOCK") do
      ffi.ptr_to_u64(Mem.addr_of(G_VK_SHM_RX_SCRATCH))
    end
    return tr.raw_shm_read_vk_memory_chunk_into_ptr!(
      load_raw_shm, seq, ctx_id, req_payload, dst_ptr, dst_cap, scratch_addr, 65536_u64
    )
  end
  match live_call_rpc!(op.OP_VK_READ_MEMORY_RANGE, ctx_id, req_payload)
    when Ok(rep) then
      match vks.decode_read_memory_range_resp(rep.as_bytes)
        when Ok(rr) then
          if rr.vk_result == 0_i32 && rr.data.size > 0_u64 && !Ffi.null?(dst_ptr)
            n = if rr.data.size.to_u64 < dst_cap then rr.data.size.to_u64 else dst_cap end
            trusted(reason: "copy TCP readback chunk into mapped HostShadow") do
              ffi.memmove!(dst_ptr, rr.data.as_ptr, n)
            end
          end
          Ok(rr.vk_result)
        when Err(e) then Err(e)
      end
    when Err(e) then Err(e)
  end
end

pub def live_send_async!(opcode: UInt16, ctx_id: UInt64, payload: Bytes) -> Result[Unit, String]
  kind = transport_kind
  mask = debug_mask
  if kind == tr.TRANSPORT_SHM_LEASED
    seq = alloc_seq_id!
    dt.trace_rpc_line(mask, "helios-vk-icd", ctx_id, opcode, seq, "async SHM send")
    return tr.raw_shm_send_async!(load_raw_shm, opcode, seq, ctx_id, payload)
  end
  fd = trusted(reason: "read cached TCP socket fd for async send") do Mem.volatile_read_u32(Mem.addr_of(G_TCP_FD)).to_i32 end
  return Err("no live helios-host connection") if fd < 0_i32
  seq = trusted(reason: "read next RPC seq for async send") do Mem.volatile_read_u64(Mem.addr_of(G_NEXT_SEQ)) end
  feats = trusted(reason: "read active features for async send") do Mem.volatile_read_u64(Mem.addr_of(G_ACTIVE_FEATS)) end
  mut tcp = tr.VkTcpTransport.from_raw_fd(fd, seq, feats)
  res = tcp.send_async!(opcode, ctx_id, payload)
  new_seq = tcp.next_seq_id
  _ = tcp.into_raw_fd!
  trusted(reason: "store updated RPC seq after async send") do Mem.volatile_write_u64(Mem.addr_of(G_NEXT_SEQ), new_seq) end
  match res
    when Ok(_)  then Ok(Unit)
    when Err(e) then Err(e)
  end
end

# ============================================================================
# 5. Memory, Buffer, BAR2 Sub-Slab & Local CmdRecorder Table Helpers
# ============================================================================

pub def lease_or_bump_shm_slab!(aligned_sz: UInt64) -> Option[UInt64]
  raw_shm = load_raw_shm
  valid_slab_sz = raw_shm.slab_size == 16777216_u64 || raw_shm.slab_size == 33554432_u64 ||
                  raw_shm.slab_size == 67108864_u64 || raw_shm.slab_size == 134217728_u64
  if raw_shm.coh_heap_off == 0_u64 || raw_shm.coh_heap_off > 4294967296_u64 ||
     raw_shm.coh_heap_sz == 0_u64 || !valid_slab_sz ||
     raw_shm.slab_count == 0_u32 || raw_shm.slab_count > 256_u32
    return None
  end
  slab_sz = trusted(reason: "read cached BAR2 sub-slab size") do Mem.volatile_read_u64(Mem.addr_of(G_SHM_SLAB_SIZE)) end
  slab_pos = trusted(reason: "read cached BAR2 sub-slab cursor") do Mem.volatile_read_u64(Mem.addr_of(G_SHM_SLAB_CURSOR)) end
  need_new_slab = slab_sz == 0_u64 || slab_pos > slab_sz || aligned_sz > (slab_sz - slab_pos)
  if need_new_slab
    req_bytes = if aligned_sz > 8388608_u64 then aligned_sz else 8388608_u64 end
    rid = trusted(reason: "increment broker chunk request id") do
      r = Mem.volatile_read_u32(Mem.addr_of(G_BROKER_REQ_ID)).to_u16
      Mem.volatile_write_u32(Mem.addr_of(G_BROKER_REQ_ID), if r == 65535_u16 then 1_u32 else (r + 1_u16).to_u32 end)
      r
    end
    match tr.raw_shm_request_chunk!(raw_shm, rid, req_bytes)
      when Ok(grant) then
        if grant.slab_id.to_u32 >= raw_shm.slab_count || grant.base_offset.to_u64 + grant.size_bytes > raw_shm.slab_size
          _ = tr.raw_shm_release_chunk!(raw_shm, rid, grant.slab_id, grant.chunk_count, grant.base_offset)
          return None
        end
        slab_bar2_off = shm_geom.super_slab_byte_offset(
          raw_shm.coh_heap_off, raw_shm.slab_size, grant.slab_id.to_u64, raw_shm.slab_count.to_u64
        )
        abs_base = slab_bar2_off + grant.base_offset.to_u64
        trusted(reason: "cache leased BAR2 COHERENT_SHM sub-slab at absolute BAR2 offset") do
          Mem.volatile_write_u32(Mem.addr_of(G_SHM_SLAB_ID), grant.slab_id.to_u32)
          Mem.volatile_write_u32(Mem.addr_of(G_SHM_SLAB_CHUNKS), grant.chunk_count.to_u32)
          Mem.volatile_write_u32(Mem.addr_of(G_SHM_SLAB_REL_BASE), grant.base_offset)
          Mem.volatile_write_u64(Mem.addr_of(G_SHM_SLAB_BASE), abs_base)
          Mem.volatile_write_u64(Mem.addr_of(G_SHM_SLAB_SIZE), grant.size_bytes)
          Mem.volatile_write_u64(Mem.addr_of(G_SHM_SLAB_CURSOR), 0_u64)
        end
      when Err(_) then return None
    end
  end
  cur_sz = trusted(reason: "re-read BAR2 sub-slab size") do Mem.volatile_read_u64(Mem.addr_of(G_SHM_SLAB_SIZE)) end
  cur_pos = trusted(reason: "re-read BAR2 sub-slab cursor") do Mem.volatile_read_u64(Mem.addr_of(G_SHM_SLAB_CURSOR)) end
  cur_base = trusted(reason: "read BAR2 sub-slab absolute offset") do Mem.volatile_read_u64(Mem.addr_of(G_SHM_SLAB_BASE)) end
  coh_end = raw_shm.coh_heap_off + raw_shm.coh_heap_sz
  if cur_sz > 0_u64 && cur_base >= raw_shm.coh_heap_off && cur_pos <= cur_sz &&
     aligned_sz <= cur_sz - cur_pos && cur_base + cur_pos + aligned_sz <= coh_end &&
     cur_base + cur_pos + aligned_sz <= raw_shm.shm_len
    Some(cur_base + cur_pos)
  else
    None
  end
end

pub def advance_shm_slab_cursor!(aligned_sz: UInt64)
  trusted(reason: "advance BAR2 COHERENT_SHM sub-slab cursor") do
    cur_pos = Mem.volatile_read_u64(Mem.addr_of(G_SHM_SLAB_CURSOR))
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_SLAB_CURSOR), cur_pos + aligned_sz)
  end
end

pub def record_mem_slot!(mem_h: UInt64, ptr_u64: UInt64, size: UInt64, flags: UInt32)
  trusted(reason: "record HostShadow or COHERENT_SHM allocation in 256-slot memory table") do
    for i in 0...MAX_TRACKED_OBJS
      if Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_HANDLES), i * 8)) == 0_u64
        Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_HANDLES), i * 8), mem_h)
        Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_PTRS), i * 8), ptr_u64)
        Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_SIZES), i * 8), size)
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_MEM_FLAGS), i * 4), flags)
        break
      end
    end
  end
end

pub def find_mem_slot(mem_h: UInt64) -> Int64
  trusted(reason: "search 256-slot global shadow memory handle table") do
    for i in 0...MAX_TRACKED_OBJS
      if Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_HANDLES), i * 8)) == mem_h
        return i
      end
    end
    -1
  end
end

pub struct MemSlotInfo
  handle: UInt64
  ptr_u64: UInt64
  size: UInt64
  is_shm: Bool
  is_host_coherent: Bool
  is_mapped: Bool
  is_host_visible: Bool
end

pub struct ImgSlotInfo
  mem_size: UInt64
  alignment: UInt64
  type_bits: UInt32
  width: UInt32
  height: UInt32
  vk_format: UInt32
end

pub struct StagedCmdEntry
  op_kind: UInt32
  a0: UInt64
  a1: UInt64
  a2: UInt64
  a3: UInt64
  a4: UInt64
end

pub def mem_slot_info(slot: Int64) -> MemSlotInfo
  trusted(reason: "read memory slot handle, pointer, size, and flags") do
    h = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_HANDLES), slot * 8))
    p = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_PTRS), slot * 8))
    sz = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_SIZES), slot * 8))
    fl = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_MEM_FLAGS), slot * 4))
    MemSlotInfo.new(
      handle: h,
      ptr_u64: p,
      size: sz,
      is_shm: (fl & MEM_FLAG_SHM) != 0_u32,
      is_host_coherent: (fl & MEM_FLAG_HOST_COHERENT) != 0_u32,
      is_mapped: (fl & MEM_FLAG_MAPPED) != 0_u32,
      is_host_visible: (fl & MEM_FLAG_HOST_VISIBLE) != 0_u32
    )
  end
end

pub def set_mem_mapped!(slot: Int64, mapped: Bool)
  return if slot < 0 || slot >= MAX_TRACKED_OBJS
  trusted(reason: "update mapped bit on memory slot flags") do
    fl = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_MEM_FLAGS), slot * 4))
    nfl = if mapped then (fl | MEM_FLAG_MAPPED) else (fl & (0xFFFFFFFF_u32 ^ MEM_FLAG_MAPPED)) end
    Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_MEM_FLAGS), slot * 4), nfl)
  end
end

pub def set_mem_ptr!(slot: Int64, ptr_u64: UInt64)
  return if slot < 0 || slot >= MAX_TRACKED_OBJS
  trusted(reason: "store lazily allocated HostShadow pointer in memory slot") do
    Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_PTRS), slot * 8), ptr_u64)
  end
end

pub def free_mem_slot!(slot: Int64)
  trusted(reason: "free CAllocBuf shadow allocation for destroyed VkDeviceMemory") do
    p_u64 = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_PTRS), slot * 8))
    sz = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_SIZES), slot * 8))
    fl = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_MEM_FLAGS), slot * 4))
    if (fl & MEM_FLAG_SHM) == 0_u32 && p_u64 != 0_u64 && sz > 0_u64
      if _b = ffi.CAllocBuf.from_raw(ffi.u64_to_ptr(p_u64), sz.to_size)
      end
    end
    Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_HANDLES), slot * 8), 0_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_PTRS), slot * 8), 0_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_SIZES), slot * 8), 0_u64)
    Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_MEM_FLAGS), slot * 4), 0_u32)
  end
end

pub def record_buf_slot!(buf_h: UInt64, size: UInt64)
  trusted(reason: "register buffer handle & size in 256-slot binding table") do
    for i in 0...MAX_TRACKED_OBJS
      if Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_HANDLES), i * 8)) == 0_u64
        Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_HANDLES), i * 8), buf_h)
        Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_SIZES), i * 8), size)
        break
      end
    end
  end
end

pub def find_buf_slot(buf_h: UInt64) -> Int64
  trusted(reason: "search 256-slot buffer->memory binding table") do
    for i in 0...MAX_TRACKED_OBJS
      if Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_HANDLES), i * 8)) == buf_h
        return i
      end
    end
    -1
  end
end

pub def buf_slot_size(slot: Int64) -> UInt64
  trusted(reason: "read cached VkBuffer size") do Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_SIZES), slot * 8)) end
end

pub def buf_slot_mem(slot: Int64) -> UInt64
  trusted(reason: "read bound memory handle for VkBuffer") do Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_MEM_HANDLES), slot * 8)) end
end

pub def bind_buf_slot!(slot: Int64, mem_h: UInt64, mem_off: UInt64)
  trusted(reason: "record buffer->memory binding") do
    Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_MEM_HANDLES), slot * 8), mem_h)
    Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_MEM_OFFS), slot * 8), mem_off)
  end
end

pub def clear_buf_slot!(slot: Int64)
  trusted(reason: "clear destroyed buffer binding slot") do
    Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_HANDLES), slot * 8), 0_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_SIZES), slot * 8), 0_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_MEM_HANDLES), slot * 8), 0_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_MEM_OFFS), slot * 8), 0_u64)
  end
end

pub def record_img_slot!(img_h: UInt64, mem_sz: UInt64, align: UInt64, type_bits: UInt32, w: UInt32, h: UInt32, fmt: UInt32)
  trusted(reason: "register VkImage geometry & memory requirements in 256-slot table") do
    for i in 0...MAX_TRACKED_OBJS
      cur = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_IMG_HANDLES), i * 8))
      if cur == 0_u64 || cur == img_h
        Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_IMG_HANDLES), i * 8), img_h)
        Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_IMG_MEM_SIZES), i * 8), mem_sz)
        Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_IMG_ALIGNS), i * 8), align)
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_IMG_TYPE_BITS), i * 4), type_bits)
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_IMG_WIDTHS), i * 4), w)
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_IMG_HEIGHTS), i * 4), h)
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_IMG_FORMATS), i * 4), fmt)
        break
      end
    end
  end
end

pub def find_img_slot(img_h: UInt64) -> Int64
  trusted(reason: "search 256-slot VkImage table") do
    for i in 0...MAX_TRACKED_OBJS
      if Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_IMG_HANDLES), i * 8)) == img_h
        return i
      end
    end
    -1
  end
end

pub def img_slot_info(slot: Int64) -> ImgSlotInfo
  trusted(reason: "read cached VkImage geometry & memory requirements") do
    ImgSlotInfo.new(
      mem_size: Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_IMG_MEM_SIZES), slot * 8)),
      alignment: Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_IMG_ALIGNS), slot * 8)),
      type_bits: Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_IMG_TYPE_BITS), slot * 4)),
      width: Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_IMG_WIDTHS), slot * 4)),
      height: Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_IMG_HEIGHTS), slot * 4)),
      vk_format: Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_IMG_FORMATS), slot * 4))
    )
  end
end

pub def clear_img_slot!(slot: Int64)
  trusted(reason: "clear destroyed VkImage slot") do
    Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_IMG_HANDLES), slot * 8), 0_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_IMG_MEM_SIZES), slot * 8), 0_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_IMG_ALIGNS), slot * 8), 0_u64)
    Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_IMG_TYPE_BITS), slot * 4), 0_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_IMG_WIDTHS), slot * 4), 0_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_IMG_HEIGHTS), slot * 4), 0_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_IMG_FORMATS), slot * 4), 0_u32)
  end
end

pub def reset_cb_ring!(cb_slot: Int64)
  s = if cb_slot < 0 || cb_slot >= MAX_CB_SLOTS then 0 else cb_slot end
  trusted(reason: "reset per-CB CmdRecorder staging ring") do
    Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_CMD_COUNTS), s * 4), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_CMD_LAST_CB_SLOT), s.to_u32)
  end
end

pub def last_cb_slot -> Int64
  trusted(reason: "read last begun command buffer slot") do
    s = Mem.volatile_read_u32(Mem.addr_of(G_CMD_LAST_CB_SLOT)).to_i64
    if s < 0 || s >= MAX_CB_SLOTS then 0 else s end
  end
end

pub def push_recorded_cmd_for!(cb_slot: Int64, op_kind: UInt32, a0: UInt64, a1: UInt64, a2: UInt64, a3: UInt64, a4: UInt64)
  s = if cb_slot < 0 || cb_slot >= MAX_CB_SLOTS then 0 else cb_slot end
  trusted(reason: "append Vulkan command into per-CB staging ring") do
    cnt = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_CMD_COUNTS), s * 4))
    if cnt.to_i64 < CMDS_PER_CB
      idx = s * CMDS_PER_CB + cnt.to_i64
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_CMD_OPS), idx * 4), op_kind)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A0), idx * 8), a0)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A1), idx * 8), a1)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A2), idx * 8), a2)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A3), idx * 8), a3)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A4), idx * 8), a4)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_CMD_COUNTS), s * 4), cnt + 1_u32)
    end
  end
end

pub def stash_push_constants!(p_values: RawPtr, size: UInt32) -> UInt32
  return PUSH_CONST_STAGE_CAP.to_u32 if Ffi.null?(p_values) || size == 0_u32
  trusted(reason: "append push constants into static 64 KiB staging buffer") do
    mut cur = Mem.volatile_read_u32(Mem.addr_of(G_PUSH_CONST_LEN))
    if cur.to_u64 + size.to_u64 > PUSH_CONST_STAGE_CAP
      cur = 0_u32
    end
    return PUSH_CONST_STAGE_CAP.to_u32 if size.to_u64 > PUSH_CONST_STAGE_CAP
    ffi.memmove!(Ffi.ptr_add(Mem.addr_of(G_PUSH_CONST_BUF), cur.to_i64), p_values, size.to_u64)
    Mem.volatile_write_u32(Mem.addr_of(G_PUSH_CONST_LEN), cur + size)
    cur
  end
end

pub def read_push_constants_slice(off: UInt32, size: UInt32) -> Array[UInt8]
  mut out = Array[UInt8].with_capacity(size.to_size)
  return out if size == 0_u32 || off.to_u64 + size.to_u64 > PUSH_CONST_STAGE_CAP
  out.resize!(size.to_size)
  trusted(reason: "copy staged push constants bytes into HCMD payload") do
    ffi.memmove!(out.as_mut_ptr, Ffi.ptr_add(Mem.addr_of(G_PUSH_CONST_BUF), off.to_i64), size.to_u64)
  end
  out
end

pub def stash_update_buf_bytes!(p_data: RawPtr, size: UInt32) -> UInt32
  return 131072_u32 if Ffi.null?(p_data) || size == 0_u32 || size > 65536_u32
  trusted(reason: "stage vkCmdUpdateBuffer bytes into 128 KiB BSS ring") do
    mut cur = Mem.volatile_read_u32(Mem.addr_of(G_UPDATE_BUF_LEN))
    if cur.to_u64 + size.to_u64 > 131072_u64
      cur = 0_u32
    end
    ffi.memmove!(Ffi.ptr_add(Mem.addr_of(G_UPDATE_BUF_DATA), cur.to_i64), p_data, size.to_u64)
    Mem.volatile_write_u32(Mem.addr_of(G_UPDATE_BUF_LEN), cur + size)
    cur
  end
end

pub def read_update_buf_slice(off: UInt32, size: UInt32) -> Array[UInt8]
  mut out = Array[UInt8].with_capacity(size.to_size)
  return out if size == 0_u32 || off.to_u64 + size.to_u64 > 131072_u64
  out.resize!(size.to_size)
  trusted(reason: "copy staged vkCmdUpdateBuffer bytes into HCMD payload") do
    ffi.memmove!(out.as_mut_ptr, Ffi.ptr_add(Mem.addr_of(G_UPDATE_BUF_DATA), off.to_i64), size.to_u64)
  end
  out
end

# Appends pre-encoded extended HCMD payload bytes into 64 KiB BSS staging ring for `REC_OP_EXT_RECORD`.
pub def stash_ext_cmd_bytes!(src: Bytes) -> UInt32
  sz = src.size.to_u32
  return EXT_CMD_STAGE_CAP.to_u32 if sz == 0_u32 || sz.to_u64 > EXT_CMD_STAGE_CAP
  trusted(reason: "append extended HCMD record payload bytes into 64 KiB BSS staging ring") do
    mut cur = Mem.volatile_read_u32(Mem.addr_of(G_EXT_CMD_STAGE_LEN))
    if cur.to_u64 + sz.to_u64 > EXT_CMD_STAGE_CAP
      cur = 0_u32
    end
    ffi.memmove!(Ffi.ptr_add(Mem.addr_of(G_EXT_CMD_STAGE), cur.to_i64), src.as_ptr, sz.to_u64)
    Mem.volatile_write_u32(Mem.addr_of(G_EXT_CMD_STAGE_LEN), cur + sz)
    cur
  end
end

pub def read_ext_cmd_slice(off: UInt32, size: UInt32) -> Array[UInt8]
  mut out = Array[UInt8].with_capacity(size.to_size)
  return out if size == 0_u32 || off.to_u64 + size.to_u64 > EXT_CMD_STAGE_CAP
  out.resize!(size.to_size)
  trusted(reason: "copy staged extended HCMD record bytes for replay") do
    ffi.memmove!(out.as_mut_ptr, Ffi.ptr_add(Mem.addr_of(G_EXT_CMD_STAGE), off.to_i64), size.to_u64)
  end
  out
end

# Inlines all recorded entries from secondary CB `src_slot` into primary CB `dst_slot` (`vkCmdExecuteCommands`).
pub def copy_cb_cmds_into!(src_slot: Int64, dst_slot: Int64)
  return if src_slot == dst_slot || src_slot < 0 || src_slot >= MAX_CB_SLOTS || dst_slot < 0 || dst_slot >= MAX_CB_SLOTS
  cnt = cmd_ring_count_for(src_slot)
  for ci in 0...cnt.to_i64
    e = read_cmd_ring_entry_for(src_slot, ci)
    push_recorded_cmd_for!(dst_slot, e.op_kind, e.a0, e.a1, e.a2, e.a3, e.a4)
  end
end

pub def cmd_ring_count_for(cb_slot: Int64) -> UInt32
  s = if cb_slot < 0 || cb_slot >= MAX_CB_SLOTS then 0 else cb_slot end
  trusted(reason: "read recorded command count for CB slot") do
    Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_CMD_COUNTS), s * 4))
  end
end

pub def read_cmd_ring_entry_for(cb_slot: Int64, idx: Int64) -> StagedCmdEntry
  s = if cb_slot < 0 || cb_slot >= MAX_CB_SLOTS then 0 else cb_slot end
  flat = s * CMDS_PER_CB + idx
  trusted(reason: "read recorded command entry from per-CB staging ring") do
    StagedCmdEntry.new(
      op_kind: Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_CMD_OPS), flat * 4)),
      a0: Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A0), flat * 8)),
      a1: Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A1), flat * 8)),
      a2: Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A2), flat * 8)),
      a3: Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A3), flat * 8)),
      a4: Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A4), flat * 8))
    )
  end
end

pub def close_live_transport_and_shadows!
  kind = transport_kind
  if kind == tr.TRANSPORT_SHM_LEASED
    raw = load_raw_shm
    slab_sz = trusted(reason: "read cached COHERENT_SHM slab size before close") do Mem.volatile_read_u64(Mem.addr_of(G_SHM_SLAB_SIZE)) end
    if slab_sz > 0_u64
      sid = trusted(reason: "read COHERENT_SHM slab id") do Mem.volatile_read_u32(Mem.addr_of(G_SHM_SLAB_ID)).to_u16 end
      scnt = trusted(reason: "read COHERENT_SHM chunk count") do Mem.volatile_read_u32(Mem.addr_of(G_SHM_SLAB_CHUNKS)).to_u16 end
      sbase = trusted(reason: "read COHERENT_SHM slab-relative base offset") do Mem.volatile_read_u32(Mem.addr_of(G_SHM_SLAB_REL_BASE)) end
      _ = tr.raw_shm_release_chunk!(raw, 0xFFFF_u16, sid, scnt, sbase)
    end
    tr.raw_shm_close!(raw)
  elsif kind == tr.TRANSPORT_TCP_STREAM
    fd = trusted(reason: "read TCP fd for close") do Mem.volatile_read_u32(Mem.addr_of(G_TCP_FD)).to_i32 end
    if fd >= 0_i32
      mut tcp = tr.VkTcpTransport.from_raw_fd(fd, 2_u64, 0_u64)
      tcp.close!
    end
  end
  trusted(reason: "clear transport state and free all HostShadow allocations") do
    Mem.volatile_write_u32(Mem.addr_of(G_TRANSPORT_KIND), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_TCP_FD), (-1_i32).to_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_SHM_BROKER_FD), (-1_i32).to_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_SHM_BAR2_FD), (-1_i32).to_u32)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_BASE), 0_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_LEN), 0_u64)
    Mem.volatile_write_u32(Mem.addr_of(G_SNAP_HAS_RAW_LIMITS), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_SNAP_HAS_CORE_FEATS), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_SNAP_FMT_COUNT), 0_u32)
    Mem.volatile_write_u64(Mem.addr_of(G_INST_CTX_ID), 0_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_DEV_CTX_ID), 0_u64)
    Mem.volatile_write_u32(Mem.addr_of(G_LIVE_VK_DEV_SLOT), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_COHERENT_SHM_ENABLED), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_COHERENT_SHM_MT), 0xFFFFFFFF_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_SHM_SLAB_ID), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_SHM_SLAB_CHUNKS), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_SHM_SLAB_REL_BASE), 0_u32)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_SLAB_BASE), 0_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_SLAB_SIZE), 0_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_SLAB_CURSOR), 0_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_COH_OFF), 0_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_COH_SZ), 0_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_SLAB_UNIT_SZ), 0_u64)
    Mem.volatile_write_u32(Mem.addr_of(G_SHM_SLAB_TOTAL_CNT), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_PUSH_CONST_LEN), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_UPDATE_BUF_LEN), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_EXT_CMD_STAGE_LEN), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_GPU_PENDING_READBACK), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_CMD_LAST_CB_SLOT), 0_u32)
    for cs in 0...MAX_CB_SLOTS
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_CMD_COUNTS), cs * 4), 0_u32)
    end
    for i in 0...MAX_TRACKED_OBJS
      p_u64 = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_PTRS), i * 8))
      sz = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_SIZES), i * 8))
      fl = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_MEM_FLAGS), i * 4))
      if (fl & MEM_FLAG_SHM) == 0_u32 && p_u64 != 0_u64 && sz > 0_u64
        if _buf = ffi.CAllocBuf.from_raw(ffi.u64_to_ptr(p_u64), sz.to_size)
        end
      end
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_HANDLES), i * 8), 0_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_PTRS), i * 8), 0_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_SIZES), i * 8), 0_u64)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_MEM_FLAGS), i * 4), 0_u32)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_HANDLES), i * 8), 0_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_SIZES), i * 8), 0_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_MEM_HANDLES), i * 8), 0_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_MEM_OFFS), i * 8), 0_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_IMG_HANDLES), i * 8), 0_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_IMG_MEM_SIZES), i * 8), 0_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_IMG_ALIGNS), i * 8), 0_u64)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_IMG_TYPE_BITS), i * 4), 0_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_IMG_WIDTHS), i * 4), 0_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_IMG_HEIGHTS), i * 4), 0_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_IMG_FORMATS), i * 4), 0_u32)
    end
  end
end

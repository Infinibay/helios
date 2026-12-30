# Helios Vulkan ICD — Live Cdylib Global State, SHM/TCP RPC Dispatch & Snapshot Cache
# Owns:    Spinlock-protected global ICD state, BAR2/TCP descriptors, snapshot cache, memory/buffer/cmd tables
# Flow:    cdylib_vk*.dm -> cdylib_vk_state -> transport (SHM/TCP) -> helios-host
# Failure: RPC/transport errors log structured `helios_proto.debug_trace` diagnostics & return Err(String)
# Debug:   HELIOS_DEBUG=rpc,shm,gpu,wsi (cached once at vkCreateInstance -> 0 ns hot-path cost when 0)

module HeliosVkIcdCdylibState

import std.os.ffi as ffi
import helios_proto.opcodes as op
import helios_proto.debug_trace as dt
import transport as tr
import vk_session as vks
import vk_struct_offsets as vko

const ICD_LOCK_UNLOCKED: Int32 = 0_i32
const ICD_LOCK_LOCKED: Int32 = 1_i32

# Local CmdRecorder op kinds stored in the fixed 64-entry staging ring (0 RPCs during vkCmd*)
pub const REC_OP_FILL_BUFFER: UInt32 = 1_u32
pub const REC_OP_COPY_BUFFER: UInt32 = 2_u32
pub const REC_OP_BIND_PIPELINE: UInt32 = 3_u32
pub const REC_OP_DRAW: UInt32 = 4_u32
pub const REC_OP_DRAW_INDEXED: UInt32 = 5_u32
pub const REC_OP_DISPATCH: UInt32 = 6_u32
pub const REC_OP_BIND_DESC_SET: UInt32 = 7_u32
pub const REC_OP_PUSH_CONSTANTS: UInt32 = 8_u32

# ============================================================================
# 1. Static BSS Runtime State (Zero Heap Boxing, Protected by G_LIVE_VK_LOCK)
# ============================================================================

static mut G_LIVE_VK_LOCK: Int32 = 0_i32
static mut G_VK_DEBUG_MASK: UInt32 = 0_u32
static mut G_LIVE_VK_INST_HANDLE: FixedArray[UInt64, 2] = FixedArray.filled(0x01CDC0DE_u64)
static mut G_LIVE_VK_PHYS_HANDLE: FixedArray[UInt64, 2] = FixedArray.filled(0x01CDC0DE_u64)
static mut G_LIVE_VK_DEV_HANDLE: FixedArray[UInt64, 2] = FixedArray.filled(0x01CDC0DE_u64)
static mut G_LIVE_VK_QUEUE_HANDLE: FixedArray[UInt64, 2] = FixedArray.filled(0x01CDC0DE_u64)
static mut G_LIVE_VK_CMD_HANDLES: FixedArray[UInt64, 16] = FixedArray.filled(0x01CDC0DE_u64)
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

# Shadow / COHERENT_SHM memory allocation table (up to 64 live VkDeviceMemory handles)
static mut G_MEM_HANDLES: FixedArray[UInt64, 64] = FixedArray.filled(0_u64)
static mut G_MEM_PTRS: FixedArray[UInt64, 64] = FixedArray.filled(0_u64)
static mut G_MEM_SIZES: FixedArray[UInt64, 64] = FixedArray.filled(0_u64)
static mut G_MEM_IS_SHM: FixedArray[UInt32, 64] = FixedArray.filled(0_u32)

# COHERENT_SHM direct Write-Back BAR2 sub-slab lease cache
static mut G_COHERENT_SHM_ENABLED: UInt32 = 0_u32
static mut G_COHERENT_SHM_MT: UInt32 = 0xFFFFFFFF_u32
static mut G_SHM_SLAB_ID: UInt32 = 0_u32
static mut G_SHM_SLAB_CHUNKS: UInt32 = 0_u32
static mut G_SHM_SLAB_BASE: UInt64 = 0_u64
static mut G_SHM_SLAB_SIZE: UInt64 = 0_u64
static mut G_SHM_SLAB_CURSOR: UInt64 = 0_u64
static mut G_BROKER_REQ_ID: UInt32 = 1_u32

# Reusable 64 KiB BSS scratch for zero-alloc SHM completion ring pops (under `G_LIVE_VK_LOCK`)
static mut G_VK_SHM_RX_SCRATCH: FixedArray[UInt8, 65536] = FixedArray.filled(0_u8)

# Buffer -> size & bound memory table (up to 64 buffers)
static mut G_BUF_HANDLES: FixedArray[UInt64, 64] = FixedArray.filled(0_u64)
static mut G_BUF_SIZES: FixedArray[UInt64, 64] = FixedArray.filled(0_u64)
static mut G_BUF_MEM_HANDLES: FixedArray[UInt64, 64] = FixedArray.filled(0_u64)
static mut G_BUF_MEM_OFFS: FixedArray[UInt64, 64] = FixedArray.filled(0_u64)

# Local CmdRecorder staging ring (0 RPCs during vkCmd* recording -> 1 async OP_VK_QUEUE_SUBMIT2)
static mut G_CMD_RECORDING: UInt32 = 0_u32
static mut G_CMD_COUNT: UInt32 = 0_u32
static mut G_CMD_OPS: FixedArray[UInt32, 64] = FixedArray.filled(0_u32)
static mut G_CMD_A0: FixedArray[UInt64, 64] = FixedArray.filled(0_u64)
static mut G_CMD_A1: FixedArray[UInt64, 64] = FixedArray.filled(0_u64)
static mut G_CMD_A2: FixedArray[UInt64, 64] = FixedArray.filled(0_u64)
static mut G_CMD_A3: FixedArray[UInt64, 64] = FixedArray.filled(0_u64)
static mut G_CMD_A4: FixedArray[UInt64, 64] = FixedArray.filled(0_u64)
static mut G_PUSH_CONST_BUF: FixedArray[UInt8, 256] = FixedArray.filled(0_u8)
static mut G_PUSH_CONST_LEN: UInt32 = 0_u32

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
  trusted(reason: "write ICD_LOADER_MAGIC to VkQueue handle") do
    p = Mem.addr_of(G_LIVE_VK_QUEUE_HANDLE)
    Mem.volatile_write_u64(p, vko.VK_ICD_LOADER_MAGIC)
    Mem.volatile_write_u64(Ffi.ptr_add(p, vko.VK_DISPATCH_HANDLE_ID_OFF), 1_u64)
    p
  end
end

pub def alloc_cmd_handle -> RawPtr
  trusted(reason: "allocate dispatchable VkCommandBuffer handle slot") do
    s = Mem.volatile_read_u32(Mem.addr_of(G_LIVE_VK_NEXT_CMD_SLOT))
    Mem.volatile_write_u32(Mem.addr_of(G_LIVE_VK_NEXT_CMD_SLOT), (s + 1_u32) & 7_u32)
    p = Ffi.ptr_add(Mem.addr_of(G_LIVE_VK_CMD_HANDLES), (s & 7_u32).to_i64 * 16)
    Mem.volatile_write_u64(p, vko.VK_ICD_LOADER_MAGIC)
    Mem.volatile_write_u64(Ffi.ptr_add(p, vko.VK_DISPATCH_HANDLE_ID_OFF), (s + 1_u32).to_u64)
    p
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
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_COMPUTE_SHARED_MEM), 49152_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_COMPUTE_WG_COUNT_X), 65535_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_COMPUTE_WG_COUNT_Y), 65535_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_COMPUTE_WG_COUNT_Z), 65535_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_COMPUTE_WG_INVOC), 1024_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_COMPUTE_WG_SIZE_X), 1024_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_COMPUTE_WG_SIZE_Y), 1024_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MAX_COMPUTE_WG_SIZE_Z), 64_u32)
    Mem.volatile_write_u64(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MIN_MEM_MAP_ALIGN), 64_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MIN_TEXEL_BUF_ALIGN), 256_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MIN_UBO_ALIGN), 256_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_MIN_SSBO_ALIGN), 256_u64)
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_TIMESTAMP_PERIOD), vko.VK_F32_ONE_BITS)
    Mem.volatile_write_u64(Ffi.ptr_add(p_props, vko.VK_LIMITS_OFF_NON_COHERENT_ATOM_SIZE), 256_u64)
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
    end
  elsif stype == vko.VK_STYPE_PHYS_DEV_ID_PROPS || stype == vko.VK_STYPE_PHYS_DEV_VULKAN_1_1_PROPS
    trusted(reason: "populate VkPhysicalDeviceIDProperties / Vulkan11Properties from live snapshot") do
      for ui in 0...16
        Mem.volatile_write_u8(Ffi.ptr_add(node, off + vko.VK_ID_PROPS_OFF_DEVICE_UUID + ui), Mem.volatile_read_u8(Ffi.ptr_add(Mem.addr_of(G_SNAP_DEV_UUID), ui)))
        Mem.volatile_write_u8(Ffi.ptr_add(node, off + vko.VK_ID_PROPS_OFF_DRIVER_UUID + ui), Mem.volatile_read_u8(Ffi.ptr_add(Mem.addr_of(G_SNAP_PC_UUID), ui)))
      end
    end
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
  slab_sz = trusted(reason: "read cached BAR2 sub-slab size") do Mem.volatile_read_u64(Mem.addr_of(G_SHM_SLAB_SIZE)) end
  if slab_sz == 0_u64
    rid = trusted(reason: "increment broker chunk request id") do
      r = Mem.volatile_read_u32(Mem.addr_of(G_BROKER_REQ_ID)).to_u16
      Mem.volatile_write_u32(Mem.addr_of(G_BROKER_REQ_ID), if r == 65535_u16 then 1_u32 else (r + 1_u16).to_u32 end)
      r
    end
    match tr.raw_shm_request_chunk!(raw_shm, rid, 8388608_u64)
      when Ok(grant) then
        trusted(reason: "cache leased BAR2 COHERENT_SHM sub-slab") do
          Mem.volatile_write_u32(Mem.addr_of(G_SHM_SLAB_ID), grant.slab_id.to_u32)
          Mem.volatile_write_u32(Mem.addr_of(G_SHM_SLAB_CHUNKS), grant.chunk_count.to_u32)
          Mem.volatile_write_u64(Mem.addr_of(G_SHM_SLAB_BASE), grant.base_offset.to_u64)
          Mem.volatile_write_u64(Mem.addr_of(G_SHM_SLAB_SIZE), grant.size_bytes)
          Mem.volatile_write_u64(Mem.addr_of(G_SHM_SLAB_CURSOR), 0_u64)
        end
      when Err(_) then return None
    end
  end
  cur_sz = trusted(reason: "re-read BAR2 sub-slab size") do Mem.volatile_read_u64(Mem.addr_of(G_SHM_SLAB_SIZE)) end
  cur_pos = trusted(reason: "re-read BAR2 sub-slab cursor") do Mem.volatile_read_u64(Mem.addr_of(G_SHM_SLAB_CURSOR)) end
  cur_base = trusted(reason: "read BAR2 sub-slab base offset") do Mem.volatile_read_u64(Mem.addr_of(G_SHM_SLAB_BASE)) end
  if cur_sz > 0_u64 && cur_pos <= cur_sz && aligned_sz <= cur_sz - cur_pos && cur_base + cur_pos + aligned_sz <= raw_shm.shm_len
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

pub def record_mem_slot!(mem_h: UInt64, ptr_u64: UInt64, size: UInt64, is_shm: Bool)
  trusted(reason: "record HostShadow or COHERENT_SHM allocation in global memory table") do
    for i in 0...64
      if Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_HANDLES), i * 8)) == 0_u64
        Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_HANDLES), i * 8), mem_h)
        Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_PTRS), i * 8), ptr_u64)
        Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_SIZES), i * 8), size)
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_MEM_IS_SHM), i * 4), if is_shm then 1_u32 else 0_u32 end)
        break
      end
    end
  end
end

pub def find_mem_slot(mem_h: UInt64) -> Int64
  trusted(reason: "search global shadow memory handle table") do
    for i in 0...64
      if Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_HANDLES), i * 8)) == mem_h
        return i
      end
    end
    -1
  end
end

pub struct MemSlotInfo
  ptr_u64: UInt64
  size: UInt64
  is_shm: Bool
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
  trusted(reason: "read memory slot pointer, size, and COHERENT_SHM flag") do
    p = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_PTRS), slot * 8))
    sz = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_SIZES), slot * 8))
    is_shm = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_MEM_IS_SHM), slot * 4)) != 0_u32
    MemSlotInfo.new(ptr_u64: p, size: sz, is_shm: is_shm)
  end
end

pub def free_mem_slot!(slot: Int64)
  trusted(reason: "free CAllocBuf shadow allocation for destroyed VkDeviceMemory") do
    p_u64 = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_PTRS), slot * 8))
    sz = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_SIZES), slot * 8))
    is_shm = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_MEM_IS_SHM), slot * 4))
    if is_shm == 0_u32 && p_u64 != 0_u64 && sz > 0_u64
      if _b = ffi.CAllocBuf.from_raw(ffi.u64_to_ptr(p_u64), sz.to_size)
      end
    end
    Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_HANDLES), slot * 8), 0_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_PTRS), slot * 8), 0_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_SIZES), slot * 8), 0_u64)
    Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_MEM_IS_SHM), slot * 4), 0_u32)
  end
end

pub def record_buf_slot!(buf_h: UInt64, size: UInt64)
  trusted(reason: "register buffer handle & size in binding table") do
    for i in 0...64
      if Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_HANDLES), i * 8)) == 0_u64
        Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_HANDLES), i * 8), buf_h)
        Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_SIZES), i * 8), size)
        break
      end
    end
  end
end

pub def find_buf_slot(buf_h: UInt64) -> Int64
  trusted(reason: "search buffer->memory binding table") do
    for i in 0...64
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

pub def reset_cmd_ring!(recording: Bool)
  trusted(reason: "reset local CmdRecorder staging ring") do
    Mem.volatile_write_u32(Mem.addr_of(G_CMD_RECORDING), if recording then 1_u32 else 0_u32 end)
    if recording
      Mem.volatile_write_u32(Mem.addr_of(G_CMD_COUNT), 0_u32)
      Mem.volatile_write_u32(Mem.addr_of(G_PUSH_CONST_LEN), 0_u32)
    end
  end
end

pub def push_recorded_cmd!(op_kind: UInt32, a0: UInt64, a1: UInt64, a2: UInt64, a3: UInt64, a4: UInt64)
  trusted(reason: "append Vulkan command into fixed local CmdRecorder staging ring") do
    cnt = Mem.volatile_read_u32(Mem.addr_of(G_CMD_COUNT))
    if cnt < 64_u32
      idx = cnt.to_i64
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_CMD_OPS), idx * 4), op_kind)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A0), idx * 8), a0)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A1), idx * 8), a1)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A2), idx * 8), a2)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A3), idx * 8), a3)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A4), idx * 8), a4)
      Mem.volatile_write_u32(Mem.addr_of(G_CMD_COUNT), cnt + 1_u32)
    end
  end
end

pub def stash_push_constants!(p_values: RawPtr, size: UInt32) -> UInt32
  return 0_u32 if Ffi.null?(p_values) || size == 0_u32
  trusted(reason: "append push constants into static 256B staging buffer") do
    cur = Mem.volatile_read_u32(Mem.addr_of(G_PUSH_CONST_LEN))
    return 256_u32 if cur.to_u64 + size.to_u64 > 256_u64
    ffi.memmove!(Ffi.ptr_add(Mem.addr_of(G_PUSH_CONST_BUF), cur.to_i64), p_values, size.to_u64)
    Mem.volatile_write_u32(Mem.addr_of(G_PUSH_CONST_LEN), cur + size)
    cur
  end
end

pub def read_push_constants_slice(off: UInt32, size: UInt32) -> Array[UInt8]
  mut out = Array[UInt8].with_capacity(size.to_size)
  return out if size == 0_u32 || off.to_u64 + size.to_u64 > 256_u64
  out.resize!(size.to_size)
  trusted(reason: "copy staged push constants bytes into HCMD payload") do
    ffi.memmove!(out.as_mut_ptr, Ffi.ptr_add(Mem.addr_of(G_PUSH_CONST_BUF), off.to_i64), size.to_u64)
  end
  out
end

pub def cmd_ring_count -> UInt32
  trusted(reason: "read recorded command count") do Mem.volatile_read_u32(Mem.addr_of(G_CMD_COUNT)) end
end

pub def read_cmd_ring_entry(idx: Int64) -> StagedCmdEntry
  trusted(reason: "read recorded command entry from staging ring") do
    StagedCmdEntry.new(
      op_kind: Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_CMD_OPS), idx * 4)),
      a0: Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A0), idx * 8)),
      a1: Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A1), idx * 8)),
      a2: Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A2), idx * 8)),
      a3: Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A3), idx * 8)),
      a4: Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A4), idx * 8))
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
      sbase = trusted(reason: "read COHERENT_SHM base offset") do Mem.volatile_read_u64(Mem.addr_of(G_SHM_SLAB_BASE)).to_u32 end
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
    Mem.volatile_write_u64(Mem.addr_of(G_INST_CTX_ID), 0_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_DEV_CTX_ID), 0_u64)
    Mem.volatile_write_u32(Mem.addr_of(G_LIVE_VK_DEV_SLOT), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_COHERENT_SHM_ENABLED), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_COHERENT_SHM_MT), 0xFFFFFFFF_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_SHM_SLAB_ID), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_SHM_SLAB_CHUNKS), 0_u32)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_SLAB_BASE), 0_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_SLAB_SIZE), 0_u64)
    Mem.volatile_write_u64(Mem.addr_of(G_SHM_SLAB_CURSOR), 0_u64)
    Mem.volatile_write_u32(Mem.addr_of(G_CMD_RECORDING), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_CMD_COUNT), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_PUSH_CONST_LEN), 0_u32)
    for i in 0...64
      p_u64 = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_PTRS), i * 8))
      sz = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_SIZES), i * 8))
      is_shm = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_MEM_IS_SHM), i * 4))
      if is_shm == 0_u32 && p_u64 != 0_u64 && sz > 0_u64
        if _buf = ffi.CAllocBuf.from_raw(ffi.u64_to_ptr(p_u64), sz.to_size)
        end
      end
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_HANDLES), i * 8), 0_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_PTRS), i * 8), 0_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_SIZES), i * 8), 0_u64)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_MEM_IS_SHM), i * 4), 0_u32)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_HANDLES), i * 8), 0_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_SIZES), i * 8), 0_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_MEM_HANDLES), i * 8), 0_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_MEM_OFFS), i * 8), 0_u64)
    end
  end
end

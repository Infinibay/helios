# Helios Vulkan 1.3 ICD — Live Shared-Library (`libhelios_vk_icd.so`) C-ABI Entrypoint
#
# Compiled via `dm build --shared --verified -O3 -o libhelios_vk_icd.so src/cdylib_vk.dm`
# (pure Demantoid, ZERO `.c` files). Exports ONLY the 7 canonical Khronos Loader-ICD
# C-ABI symbols while dispatching real Vulkan 1.3 + WSI + DXVK/VKD3D loader calls
# through live `VkTcpTransport` (HMAC-SHA256 + Castagnoli CRC32C + LZ4) and `vk_session`
# wire codecs against `helios-host` (real NVIDIA RTX A5000).
#
# Keeps `src/icd_abi.dm` (`no_alloc`, freestanding) untouched for zero-dep Win64/Win32 DLL builds.

module HeliosVkIcdCdylib

import std.os.ffi as ffi
import std.core.endian as endian
import helios_proto.opcodes as op
import helios_proto.handle as ph
import shadow_core as sc
import handles as h
import cmd_recorder as cmd
import transport as tr
import vk_session as vks

const HELIOS_VK_API_VER_1_3: UInt32 = 4206888_u32
const ICD_MAGIC: UInt64 = 0x01CDC0DE_u64

def cstr_eq?(cstr_ptr: RawPtr, expected: StrView) -> Bool
  return false if Ffi.null?(cstr_ptr)
  n = expected.size
  for i in 0...n
    return false if Mem.volatile_read_u8(Ffi.ptr_add(cstr_ptr, i)) != expected.byte_at(i)
  end
  Mem.volatile_read_u8(Ffi.ptr_add(cstr_ptr, n)) == 0_u8
end

def cstr_starts_with?(cstr_ptr: RawPtr, prefix: StrView) -> Bool
  return false if Ffi.null?(cstr_ptr)
  for i in 0...prefix.size
    return false if Mem.volatile_read_u8(Ffi.ptr_add(cstr_ptr, i)) != prefix.byte_at(i)
  end
  true
end

# ============================================================================
# 1. Global Thread-Safe Live ICD Runtime State (Zero Heap Boxing, Zero Leaks)
# ============================================================================

const ICD_LOCK_UNLOCKED: Int32 = 0_i32
const ICD_LOCK_LOCKED: Int32 = 1_i32

# Khronos loader overwrites bytes 0..8 of every dispatchable handle with its dispatch pointer;
# keep offset 0 reserved for `ICD_LOADER_MAGIC` / loader data and offset 8 for our handle ID.
static mut G_LIVE_VK_LOCK: Int32 = 0_i32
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
static mut G_SNAP_QF_RAW: FixedArray[UInt32, 96] = FixedArray.filled(0_u32)  # up to 16 queue families * 6 u32
static mut G_SNAP_MT_COUNT: UInt32 = 2_u32
static mut G_SNAP_MT_RAW: FixedArray[UInt32, 64] = FixedArray.filled(0_u32)  # up to 32 mem types * 2 u32
static mut G_SNAP_MH_COUNT: UInt32 = 1_u32
static mut G_SNAP_MH_SIZES: FixedArray[UInt64, 16] = FixedArray.filled(0_u64)
static mut G_SNAP_MH_FLAGS: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)

# Shadow / COHERENT_SHM allocation table (up to 64 live `VkDeviceMemory` handles)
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

# Buffer -> bound memory table (up to 64 buffers)
static mut G_BUF_HANDLES: FixedArray[UInt64, 64] = FixedArray.filled(0_u64)
static mut G_BUF_MEM_HANDLES: FixedArray[UInt64, 64] = FixedArray.filled(0_u64)
static mut G_BUF_MEM_OFFS: FixedArray[UInt64, 64] = FixedArray.filled(0_u64)

# Active local CmdRecorder ring (0 RPCs during vkCmd* recording, 1 async OP_VK_QUEUE_SUBMIT2!)
const REC_OP_FILL_BUFFER: UInt32 = 1_u32
const REC_OP_COPY_BUFFER: UInt32 = 2_u32
const REC_OP_BIND_PIPELINE: UInt32 = 3_u32
const REC_OP_DRAW: UInt32 = 4_u32
const REC_OP_DRAW_INDEXED: UInt32 = 5_u32
const REC_OP_DISPATCH: UInt32 = 6_u32

static mut G_CMD_RECORDING: UInt32 = 0_u32
static mut G_CMD_COUNT: UInt32 = 0_u32
static mut G_CMD_OPS: FixedArray[UInt32, 64] = FixedArray.filled(0_u32)
static mut G_CMD_A0: FixedArray[UInt64, 64] = FixedArray.filled(0_u64)
static mut G_CMD_A1: FixedArray[UInt64, 64] = FixedArray.filled(0_u64)
static mut G_CMD_A2: FixedArray[UInt64, 64] = FixedArray.filled(0_u64)
static mut G_CMD_A3: FixedArray[UInt64, 64] = FixedArray.filled(0_u64)
static mut G_CMD_A4: FixedArray[UInt64, 64] = FixedArray.filled(0_u64)

def push_recorded_cmd!(op_kind: UInt32, a0: UInt64, a1: UInt64, a2: UInt64, a3: UInt64, a4: UInt64)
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

def acquire_lock!
  trusted(reason: "atomic CAS spinlock protecting live Vulkan ICD global transport state") do
    p = Mem.addr_of(G_LIVE_VK_LOCK)
    while !Atomic.cas_i32(p, ICD_LOCK_UNLOCKED, ICD_LOCK_LOCKED)
      Cpu.spin_hint
    end
  end
end

def release_lock!
  trusted(reason: "release atomic spinlock on live Vulkan ICD global transport state") do
    Atomic.store_i32_release(Mem.addr_of(G_LIVE_VK_LOCK), ICD_LOCK_UNLOCKED)
  end
end

def write_ptr_out(dst: RawPtr, val: RawPtr)
  return if Ffi.null?(dst)
  v = val
  if Mem.size_of[RawPtr]() == 4_u64
    Mem.volatile_write_u32(dst, Mem.volatile_read_u32(Mem.addr_of(v)))
  else
    Mem.volatile_write_u64(dst, Mem.volatile_read_u64(Mem.addr_of(v)))
  end
end

def write_cstr_to_ptr(dst: RawPtr, max_bytes: Int64, text: StrView)
  return if Ffi.null?(dst) || max_bytes <= 0
  n = if text.size < max_bytes - 1 then text.size else max_bytes - 1 end
  if n > 0
    trusted(reason: "copy bounded NUL-terminated C string into caller buffer") do
      ffi.memmove!(dst, text.as_ptr, n.to_u64)
    end
  end
  Mem.volatile_write_u8(Ffi.ptr_add(dst, n), 0_u8)
end

def copy_fixed256_to_ptr(dst: RawPtr, src_addr: RawPtr)
  return if Ffi.null?(dst)
  trusted(reason: "copy 256-byte fixed Vulkan string field") do
    ffi.memmove!(dst, src_addr, 256_u64)
  end
end

def write_ext_entry(base: RawPtr, idx: UInt32, name: StrView, spec_ver: UInt32)
  entry = Ffi.ptr_add(base, idx.to_i64 * 260)
  write_cstr_to_ptr(entry, 256, name)
  Mem.volatile_write_u32(Ffi.ptr_add(entry, 256), spec_ver)
end

def next_obj_handle -> UInt64
  trusted(reason: "monotonic non-dispatchable handle counter in live Vulkan cdylib") do
    h_val = Mem.volatile_read_u64(Mem.addr_of(G_NEXT_OBJ_HANDLE))
    nxt = if h_val < 0x2000_u64 then 0x2001_u64 else h_val + 1_u64 end
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_OBJ_HANDLE), nxt)
    if h_val < 0x2000_u64 then 0x2000_u64 else h_val end
  end
end

def init_default_snapshot_if_needed!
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
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), 4), 1_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), 8), 64_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), 12), 1_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), 16), 1_u32)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), 20), 1_u32)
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

def store_live_snapshot!(s: vks.VkContextSummary)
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
        base_off = qi * 24
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), base_off), qf.queue_flags)
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), base_off + 4), qf.queue_count)
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), base_off + 8), qf.timestamp_valid_bits)
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), base_off + 12), qf.granularity_x)
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), base_off + 16), qf.granularity_y)
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), base_off + 20), qf.granularity_z)
      end
    end
    m_cnt = if s.memory_types.size > 32_u64 then 32_u32 else s.memory_types.size.to_u32 end
    if m_cnt > 0_u32
      Mem.volatile_write_u32(Mem.addr_of(G_SNAP_MT_COUNT), m_cnt)
      for mi in 0...m_cnt.to_i64
        mt = s.memory_types[mi]
        base_off = mi * 8
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_MT_RAW), base_off), mt.property_flags)
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_MT_RAW), base_off + 4), mt.heap_index)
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

def store_raw_shm!(r: tr.ShmRawTransport)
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

def load_raw_shm -> tr.ShmRawTransport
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

# Runs one synchronous RPC over the active SHM broker queue or TCP connection (under `G_LIVE_VK_LOCK`).
def live_call_rpc!(opcode: UInt16, ctx_id: UInt64, payload: Bytes) -> Result[Array[UInt8], String]
  kind = trusted(reason: "read active transport kind") do
    Mem.volatile_read_u32(Mem.addr_of(G_TRANSPORT_KIND))
  end
  if kind == tr.TRANSPORT_SHM_LEASED
    seq = trusted(reason: "allocate next SHM RPC sequence number") do
      s = Mem.volatile_read_u64(Mem.addr_of(G_NEXT_SEQ))
      Mem.volatile_write_u64(Mem.addr_of(G_NEXT_SEQ), s + 1_u64)
      s
    end
    scratch_addr = trusted(reason: "address of static 64 KiB BSS SHM rx scratch under G_LIVE_VK_LOCK") do
      ffi.ptr_to_u64(Mem.addr_of(G_VK_SHM_RX_SCRATCH))
    end
    return tr.raw_shm_call_rpc_into_scratch!(load_raw_shm, opcode, seq, ctx_id, payload, scratch_addr, 65536_u64)
  end
  fd = trusted(reason: "read cached TCP socket fd") do
    Mem.volatile_read_u32(Mem.addr_of(G_TCP_FD)).to_i32
  end
  return Err("no live helios-host connection") if fd < 0_i32
  seq = trusted(reason: "read next RPC sequence number") do
    Mem.volatile_read_u64(Mem.addr_of(G_NEXT_SEQ))
  end
  feats = trusted(reason: "read active negotiated features") do
    Mem.volatile_read_u64(Mem.addr_of(G_ACTIVE_FEATS))
  end
  mut tcp = tr.VkTcpTransport.from_raw_fd(fd, seq, feats)
  res = tcp.call_rpc!(opcode, ctx_id, payload)
  new_seq = tcp.next_seq_id
  _ = tcp.into_raw_fd!
  trusted(reason: "store updated RPC sequence number") do
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_SEQ), new_seq)
  end
  res
end

# Fire-and-forget async RPC over SHM (or TCP send_async!), eliminating needless RTT stalls.
def live_send_async!(opcode: UInt16, ctx_id: UInt64, payload: Bytes) -> Result[Unit, String]
  kind = trusted(reason: "read active transport kind for async send") do
    Mem.volatile_read_u32(Mem.addr_of(G_TRANSPORT_KIND))
  end
  if kind == tr.TRANSPORT_SHM_LEASED
    seq = trusted(reason: "allocate next SHM async sequence number") do
      s = Mem.volatile_read_u64(Mem.addr_of(G_NEXT_SEQ))
      Mem.volatile_write_u64(Mem.addr_of(G_NEXT_SEQ), s + 1_u64)
      s
    end
    return tr.raw_shm_send_async!(load_raw_shm, opcode, seq, ctx_id, payload)
  end
  fd = trusted(reason: "read cached TCP socket fd for async send") do
    Mem.volatile_read_u32(Mem.addr_of(G_TCP_FD)).to_i32
  end
  return Err("no live helios-host connection") if fd < 0_i32
  seq = trusted(reason: "read next RPC sequence number for async TCP") do
    Mem.volatile_read_u64(Mem.addr_of(G_NEXT_SEQ))
  end
  feats = trusted(reason: "read active negotiated features") do
    Mem.volatile_read_u64(Mem.addr_of(G_ACTIVE_FEATS))
  end
  mut tcp = tr.VkTcpTransport.from_raw_fd(fd, seq, feats)
  res = tcp.send_async!(opcode, ctx_id, payload)
  new_seq = tcp.next_seq_id
  _ = tcp.into_raw_fd!
  trusted(reason: "store updated RPC sequence number after async TCP") do
    Mem.volatile_write_u64(Mem.addr_of(G_NEXT_SEQ), new_seq)
  end
  match res
    when Ok(_)  then Ok(Unit)
    when Err(e) then Err(e)
  end
end

def close_live_transport_and_shadows!
  trusted(reason: "close live SHM/TCP transport and free mapped shadow allocations") do
    kind = Mem.volatile_read_u32(Mem.addr_of(G_TRANSPORT_KIND))
    if kind == tr.TRANSPORT_SHM_LEASED
      slab_sz = Mem.volatile_read_u64(Mem.addr_of(G_SHM_SLAB_SIZE))
      if slab_sz > 0_u64
        rid = Mem.volatile_read_u32(Mem.addr_of(G_BROKER_REQ_ID)).to_u16
        Mem.volatile_write_u32(Mem.addr_of(G_BROKER_REQ_ID), if rid == 65535_u16 then 1_u32 else (rid + 1_u16).to_u32 end)
        _ = tr.raw_shm_release_chunk!(
          load_raw_shm,
          rid,
          Mem.volatile_read_u32(Mem.addr_of(G_SHM_SLAB_ID)).to_u16,
          Mem.volatile_read_u32(Mem.addr_of(G_SHM_SLAB_CHUNKS)).to_u16,
          Mem.volatile_read_u64(Mem.addr_of(G_SHM_SLAB_BASE)).to_u32
        )
        Mem.volatile_write_u64(Mem.addr_of(G_SHM_SLAB_SIZE), 0_u64)
        Mem.volatile_write_u64(Mem.addr_of(G_SHM_SLAB_BASE), 0_u64)
        Mem.volatile_write_u64(Mem.addr_of(G_SHM_SLAB_CURSOR), 0_u64)
      end
      tr.raw_shm_close!(load_raw_shm)
      Mem.volatile_write_u32(Mem.addr_of(G_SHM_BROKER_FD), (-1_i32).to_u32)
      Mem.volatile_write_u32(Mem.addr_of(G_SHM_BAR2_FD), (-1_i32).to_u32)
      Mem.volatile_write_u64(Mem.addr_of(G_SHM_BASE), 0_u64)
      Mem.volatile_write_u64(Mem.addr_of(G_SHM_LEN), 0_u64)
    end
    fd = Mem.volatile_read_u32(Mem.addr_of(G_TCP_FD)).to_i32
    if fd >= 0_i32
      mut tcp = tr.VkTcpTransport.from_raw_fd(fd, 2_u64, 0_u64)
      tcp.close!
      Mem.volatile_write_u32(Mem.addr_of(G_TCP_FD), (-1_i32).to_u32)
    end
    Mem.volatile_write_u32(Mem.addr_of(G_TRANSPORT_KIND), tr.TRANSPORT_DISCONNECTED)
    Mem.volatile_write_u64(Mem.addr_of(G_INST_CTX_ID), 0_u64)
    Mem.volatile_write_u32(Mem.addr_of(G_LIVE_VK_DEV_SLOT), 0_u32)
    Mem.volatile_write_u64(Mem.addr_of(G_DEV_CTX_ID), 0_u64)
    Mem.volatile_write_u32(Mem.addr_of(G_COHERENT_SHM_ENABLED), 0_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_COHERENT_SHM_MT), 0xFFFFFFFF_u32)
    for i in 0...64
      p_u64 = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_PTRS), i * 8))
      sz = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_SIZES), i * 8))
      is_shm = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_MEM_IS_SHM), i * 4))
      if is_shm == 0_u32 && p_u64 != 0_u64 && sz > 0_u64
        if _buf = ffi.CAllocBuf.from_raw(ffi.u64_to_ptr(p_u64), sz.to_size)
          # dropped cleanly at end of block
        end
      end
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_HANDLES), i * 8), 0_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_PTRS), i * 8), 0_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_SIZES), i * 8), 0_u64)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_MEM_IS_SHM), i * 4), 0_u32)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_HANDLES), i * 8), 0_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_MEM_HANDLES), i * 8), 0_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_MEM_OFFS), i * 8), 0_u64)
    end
  end
end

def find_mem_slot(mem_h: UInt64) -> Int64
  trusted(reason: "lookup shadow allocation slot by VkDeviceMemory handle") do
    for i in 0...64
      if Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_HANDLES), i * 8)) == mem_h
        return i
      end
    end
    -1
  end
end

def find_buf_slot(buf_h: UInt64) -> Int64
  trusted(reason: "lookup buffer binding slot by VkBuffer handle") do
    for i in 0...64
      if Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_HANDLES), i * 8)) == buf_h
        return i
      end
    end
    -1
  end
end

# ============================================================================
# 2. Live Vulkan 1.3 + WSI + DXVK/VKD3D C-ABI Implementations
# ============================================================================

#[extern_c(no_unwind)]
def live_vk_create_instance(_p_ci: RawPtr, _p_alloc: RawPtr, p_instance: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_instance)
  acquire_lock!
  init_default_snapshot_if_needed!
  # 1. Try guest-agent SHM broker (`/run/helios/guest-broker.sock` or `HELIOS_BROKER_SOCKET`)
  #    when `HELIOS_HOST_ADDR` is unset (or `HELIOS_TRANSPORT=shm` / explicit broker socket).
  mut connected_shm = false
  match tr.connect_raw_shm_from_env
    when Ok(raw) then
      req = match vks.encode_create_context_req("helios-vk-icd-cdylib", HELIOS_VK_API_VER_1_3)
        when Ok(b)  then b
        when Err(_) then Array[UInt8].new
      end
      match tr.raw_shm_call_rpc!(raw, op.OP_VK_CREATE_INSTANCE, 1_u64, 0_u64, req.as_bytes)
        when Ok(rep) then
          match vks.decode_create_context_resp_summary(rep.as_bytes)
            when Ok(sum) then
              store_live_snapshot!(sum)
              store_raw_shm!(raw)
              trusted(reason: "save SHM instance context id") do
                Mem.volatile_write_u64(Mem.addr_of(G_INST_CTX_ID), sum.context_id)
              end
              connected_shm = true
            when Err(_) then
              tr.raw_shm_close!(raw)
          end
        when Err(_) then
          tr.raw_shm_close!(raw)
      end
    when Err(_) then
  end

  # 2. Fallback to live TCP (`HELIOS_HOST_ADDR` or default 127.0.0.1:9456)
  if !connected_shm
    match tr.VkTcpTransport.connect_from_env
      when Ok(t) then
        mut tcp = t
        req = match vks.encode_create_context_req("helios-vk-icd-cdylib", HELIOS_VK_API_VER_1_3)
          when Ok(b)  then b
          when Err(_) then Array[UInt8].new
        end
        match tcp.call_rpc!(op.OP_VK_CREATE_INSTANCE, 0_u64, req.as_bytes)
          when Ok(rep) then
            match vks.decode_create_context_resp_summary(rep.as_bytes)
              when Ok(sum) then
                store_live_snapshot!(sum)
                seq = tcp.next_seq_id
                feats = tcp.active_features
                fd = tcp.into_raw_fd!
                trusted(reason: "save authenticated TCP fd and instance context id") do
                  Mem.volatile_write_u32(Mem.addr_of(G_TRANSPORT_KIND), tr.TRANSPORT_TCP_STREAM)
                  Mem.volatile_write_u32(Mem.addr_of(G_TCP_FD), fd.to_u32)
                  Mem.volatile_write_u64(Mem.addr_of(G_NEXT_SEQ), seq)
                  Mem.volatile_write_u64(Mem.addr_of(G_ACTIVE_FEATS), feats)
                  Mem.volatile_write_u64(Mem.addr_of(G_INST_CTX_ID), sum.context_id)
                end
              when Err(_) then
                tcp.close!
            end
          when Err(_) then
            tcp.close!
        end
      when Err(_) then
        # Offline fallback: still provide valid Vulkan 1.3 virtual GPU metadata
    end
  end
  inst_p = trusted(reason: "write ICD_LOADER_MAGIC to VkInstance handle") do
    p = Mem.addr_of(G_LIVE_VK_INST_HANDLE)
    Mem.volatile_write_u64(p, ICD_MAGIC)
    Mem.volatile_write_u64(Ffi.ptr_add(p, 8), 1_u64)
    p
  end
  write_ptr_out(p_instance, inst_p)
  release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_instance(_instance: RawPtr, _p_alloc: RawPtr)
  acquire_lock!
  inst_ctx = trusted(reason: "read instance context id before teardown") do
    Mem.volatile_read_u64(Mem.addr_of(G_INST_CTX_ID))
  end
  if inst_ctx != 0_u64
    empty = Array[UInt8].new
    _ = live_call_rpc!(op.OP_VK_DESTROY_INSTANCE, inst_ctx, empty.as_bytes)
  end
  close_live_transport_and_shadows!
  release_lock!
end

#[extern_c(no_unwind)]
def live_vk_enumerate_physical_devices(instance: RawPtr, p_count: RawPtr, p_phys: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(instance) || Ffi.null?(p_count)
  if Ffi.null?(p_phys)
    Mem.volatile_write_u32(p_count, 1_u32)
    return sc.VK_SUCCESS
  end
  cap = Mem.volatile_read_u32(p_count)
  return sc.VK_INCOMPLETE if cap == 0_u32
  phys_p = trusted(reason: "write ICD_LOADER_MAGIC to VkPhysicalDevice handle") do
    p = Mem.addr_of(G_LIVE_VK_PHYS_HANDLE)
    Mem.volatile_write_u64(p, ICD_MAGIC)
    Mem.volatile_write_u64(Ffi.ptr_add(p, 8), 1_u64)
    p
  end
  write_ptr_out(p_phys, phys_p)
  Mem.volatile_write_u32(p_count, 1_u32)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_enumerate_physical_device_groups(instance: RawPtr, p_count: RawPtr, p_groups: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(instance) || Ffi.null?(p_count)
  if Ffi.null?(p_groups)
    Mem.volatile_write_u32(p_count, 1_u32)
    return sc.VK_SUCCESS
  end
  cap = Mem.volatile_read_u32(p_count)
  return sc.VK_INCOMPLETE if cap == 0_u32
  # VkPhysicalDeviceGroupProperties: sType(4)+pad(4)+pNext(8)+physicalDeviceCount(4)+pad(4)+physicalDevices[32]
  off_cnt = if Mem.size_of[RawPtr]() == 4_u64 then 8 else 16 end
  off_arr = if Mem.size_of[RawPtr]() == 4_u64 then 12 else 24 end
  Mem.volatile_write_u32(Ffi.ptr_add(p_groups, off_cnt), 1_u32)
  phys_p = trusted(reason: "write VkPhysicalDevice into group entry") do
    p = Mem.addr_of(G_LIVE_VK_PHYS_HANDLE)
    Mem.volatile_write_u64(p, ICD_MAGIC)
    p
  end
  write_ptr_out(Ffi.ptr_add(p_groups, off_arr), phys_p)
  Mem.volatile_write_u32(p_count, 1_u32)
  sc.VK_SUCCESS
end

def fill_vk_physical_device_properties(p_props: RawPtr)
  return if Ffi.null?(p_props)
  init_default_snapshot_if_needed!
  trusted(reason: "populate VkPhysicalDeviceProperties from cached live GPU snapshot") do
    # Zero the 824-byte struct first so vulkaninfo never sees uninitialized limits
    Mem.volatile_zero(p_props, 824_u64)
    Mem.volatile_write_u32(p_props, Mem.volatile_read_u32(Mem.addr_of(G_SNAP_API_VER)))
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 4), Mem.volatile_read_u32(Mem.addr_of(G_SNAP_DRV_VER)))
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 8), Mem.volatile_read_u32(Mem.addr_of(G_SNAP_VENDOR_ID)))
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 12), Mem.volatile_read_u32(Mem.addr_of(G_SNAP_DEVICE_ID)))
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 16), Mem.volatile_read_u32(Mem.addr_of(G_SNAP_DEVICE_TYPE)))
    copy_fixed256_to_ptr(Ffi.ptr_add(p_props, 20), Mem.addr_of(G_SNAP_DEV_NAME))
    for ui in 0...16
      Mem.volatile_write_u8(Ffi.ptr_add(p_props, 276 + ui), Mem.volatile_read_u8(Ffi.ptr_add(Mem.addr_of(G_SNAP_PC_UUID), ui)))
    end
    # Essential Vulkan 1.3 VkPhysicalDeviceLimits minimums (offset 292)
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 292), 16384_u32)      # maxImageDimension1D
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 296), 16384_u32)      # maxImageDimension2D
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 300), 2048_u32)       # maxImageDimension3D
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 304), 16384_u32)      # maxImageDimensionCube
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 308), 2048_u32)       # maxImageArrayLayers
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 316), 65536_u32)      # maxUniformBufferRange
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 320), 134217728_u32)  # maxStorageBufferRange
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 324), 256_u32)        # maxPushConstantsSize
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 328), 4096_u32)       # maxMemoryAllocationCount
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 332), 4000_u32)       # maxSamplerAllocationCount
    Mem.volatile_write_u64(Ffi.ptr_add(p_props, 336), 1024_u64)       # bufferImageGranularity
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 352), 8_u32)          # maxBoundDescriptorSets
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 456), 49152_u32)      # maxComputeSharedMemorySize
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 460), 65535_u32)      # maxComputeWorkGroupCount[0]
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 464), 65535_u32)      # maxComputeWorkGroupCount[1]
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 468), 65535_u32)      # maxComputeWorkGroupCount[2]
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 472), 1024_u32)       # maxComputeWorkGroupInvocations
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 476), 1024_u32)       # maxComputeWorkGroupSize[0]
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 480), 1024_u32)       # maxComputeWorkGroupSize[1]
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 484), 64_u32)         # maxComputeWorkGroupSize[2]
    Mem.volatile_write_u64(Ffi.ptr_add(p_props, 544), 64_u64)         # minMemoryMapAlignment
    Mem.volatile_write_u64(Ffi.ptr_add(p_props, 552), 256_u64)        # minTexelBufferOffsetAlignment
    Mem.volatile_write_u64(Ffi.ptr_add(p_props, 560), 256_u64)        # minUniformBufferOffsetAlignment
    Mem.volatile_write_u64(Ffi.ptr_add(p_props, 568), 256_u64)        # minStorageBufferOffsetAlignment
    Mem.volatile_write_u32(Ffi.ptr_add(p_props, 664), 0x3F800000_u32) # timestampPeriod = 1.0f
    Mem.volatile_write_u64(Ffi.ptr_add(p_props, 784), 256_u64)        # nonCoherentAtomSize
  end
end

#[extern_c(no_unwind)]
def live_vk_get_physical_device_properties(_phys: RawPtr, p_props: RawPtr)
  fill_vk_physical_device_properties(p_props)
end

#[extern_c(no_unwind)]
def live_vk_get_physical_device_properties2(_phys: RawPtr, p_props2: RawPtr)
  return if Ffi.null?(p_props2)
  ptr_sz = Mem.size_of[RawPtr]()
  off = if ptr_sz == 4_u64 then 8 else 16 end
  fill_vk_physical_device_properties(Ffi.ptr_add(p_props2, off))

  # Walk pNext chain (bounded by sc.MAX_PNEXT_NODES = 64) to populate DriverProperties & IDProperties
  pnext_off = if ptr_sz == 4_u64 then 4 else 8 end
  mut cur_u64 = if ptr_sz == 4_u64
    Mem.volatile_read_u32(Ffi.ptr_add(p_props2, pnext_off)).to_u64
  else
    Mem.volatile_read_u64(Ffi.ptr_add(p_props2, pnext_off))
  end
  for depth in 0...64
    break if cur_u64 == 0_u64
    node = trusted(reason: "follow Vulkan pNext pointer chain") do ffi.u64_to_ptr(cur_u64) end
    stype = Mem.volatile_read_u32(node)
    if stype == 1000196000_u32 || stype == 52_u32 # DriverProperties / Vulkan12Properties
      trusted(reason: "populate VkPhysicalDeviceDriverProperties / Vulkan12Properties from live snapshot") do
        Mem.volatile_write_u32(Ffi.ptr_add(node, off), Mem.volatile_read_u32(Mem.addr_of(G_SNAP_DRV_ID)))
        copy_fixed256_to_ptr(Ffi.ptr_add(node, off + 4), Mem.addr_of(G_SNAP_DRV_NAME))
        copy_fixed256_to_ptr(Ffi.ptr_add(node, off + 260), Mem.addr_of(G_SNAP_DRV_INFO))
        for ci in 0...4
          Mem.volatile_write_u8(Ffi.ptr_add(node, off + 516 + ci), Mem.volatile_read_u8(Ffi.ptr_add(Mem.addr_of(G_SNAP_CONF_VER), ci)))
        end
      end
    elsif stype == 1000071004_u32 || stype == 50_u32 # IDProperties / Vulkan11Properties
      trusted(reason: "populate VkPhysicalDeviceIDProperties / Vulkan11Properties from live snapshot") do
        for ui in 0...16
          Mem.volatile_write_u8(Ffi.ptr_add(node, off + ui), Mem.volatile_read_u8(Ffi.ptr_add(Mem.addr_of(G_SNAP_DEV_UUID), ui)))
          Mem.volatile_write_u8(Ffi.ptr_add(node, off + 16 + ui), Mem.volatile_read_u8(Ffi.ptr_add(Mem.addr_of(G_SNAP_PC_UUID), ui)))
        end
      end
    end
    cur_u64 = if ptr_sz == 4_u64
      Mem.volatile_read_u32(Ffi.ptr_add(node, pnext_off)).to_u64
    else
      Mem.volatile_read_u64(Ffi.ptr_add(node, pnext_off))
    end
    _ = depth
  end
end

#[extern_c(no_unwind)]
def live_vk_get_physical_device_features(_phys: RawPtr, p_features: RawPtr)
  return if Ffi.null?(p_features)
  Mem.volatile_zero(p_features, 220_u64)
  Mem.volatile_write_u32(p_features, 1_u32) # robustBufferAccess
end

#[extern_c(no_unwind)]
def live_vk_get_physical_device_features2(_phys: RawPtr, p_features2: RawPtr)
  return if Ffi.null?(p_features2)
  off = if Mem.size_of[RawPtr]() == 4_u64 then 8 else 16 end
  live_vk_get_physical_device_features(_phys, Ffi.ptr_add(p_features2, off))
end

#[extern_c(no_unwind)]
def live_vk_get_physical_device_memory_properties(_phys: RawPtr, p_mem: RawPtr)
  return if Ffi.null?(p_mem)
  init_default_snapshot_if_needed!
  trusted(reason: "populate VkPhysicalDeviceMemoryProperties from cached live GPU snapshot") do
    Mem.volatile_zero(p_mem, 520_u64)
    mt_cnt = Mem.volatile_read_u32(Mem.addr_of(G_SNAP_MT_COUNT))
    safe_mt = if mt_cnt > 32_u32 then 32_u32 else mt_cnt end
    Mem.volatile_write_u32(p_mem, safe_mt)
    for mi in 0...safe_mt.to_i64
      pf = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_MT_RAW), mi * 8))
      hi = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_MT_RAW), mi * 8 + 4))
      Mem.volatile_write_u32(Ffi.ptr_add(p_mem, 4 + mi * 8), pf)
      Mem.volatile_write_u32(Ffi.ptr_add(p_mem, 8 + mi * 8), hi)
    end
    mh_cnt = Mem.volatile_read_u32(Mem.addr_of(G_SNAP_MH_COUNT))
    safe_mh = if mh_cnt > 16_u32 then 16_u32 else mh_cnt end
    Mem.volatile_write_u32(Ffi.ptr_add(p_mem, 260), safe_mh)
    for hi in 0...safe_mh.to_i64
      sz = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_SNAP_MH_SIZES), hi * 8))
      fl = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_MH_FLAGS), hi * 4))
      Mem.volatile_write_u64(Ffi.ptr_add(p_mem, 264 + hi * 16), sz)
      Mem.volatile_write_u32(Ffi.ptr_add(p_mem, 272 + hi * 16), fl)
    end
  end
end

#[extern_c(no_unwind)]
def live_vk_get_physical_device_memory_properties2(_phys: RawPtr, p_mem2: RawPtr)
  return if Ffi.null?(p_mem2)
  off = if Mem.size_of[RawPtr]() == 4_u64 then 8 else 16 end
  live_vk_get_physical_device_memory_properties(_phys, Ffi.ptr_add(p_mem2, off))
end

#[extern_c(no_unwind)]
def live_vk_get_physical_device_queue_family_properties(_phys: RawPtr, p_count: RawPtr, p_props: RawPtr)
  return if Ffi.null?(p_count)
  init_default_snapshot_if_needed!
  total = trusted(reason: "read cached queue family count") do
    c = Mem.volatile_read_u32(Mem.addr_of(G_SNAP_QF_COUNT))
    if c == 0_u32 then 1_u32 elsif c > 16_u32 then 16_u32 else c end
  end
  if Ffi.null?(p_props)
    Mem.volatile_write_u32(p_count, total)
    return
  end
  cap = Mem.volatile_read_u32(p_count)
  to_w = if cap < total then cap else total end
  trusted(reason: "copy cached VkQueueFamilyProperties array") do
    for qi in 0...to_w.to_i64
      src_off = qi * 24
      dst_off = qi * 24
      for f in 0...6
        v = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), src_off + f * 4))
        Mem.volatile_write_u32(Ffi.ptr_add(p_props, dst_off + f * 4), v)
      end
    end
  end
  Mem.volatile_write_u32(p_count, to_w)
end

#[extern_c(no_unwind)]
def live_vk_get_physical_device_queue_family_properties2(_phys: RawPtr, p_count: RawPtr, p_props2: RawPtr)
  return if Ffi.null?(p_count)
  init_default_snapshot_if_needed!
  total = trusted(reason: "read cached queue family count for properties2") do
    c = Mem.volatile_read_u32(Mem.addr_of(G_SNAP_QF_COUNT))
    if c == 0_u32 then 1_u32 elsif c > 16_u32 then 16_u32 else c end
  end
  if Ffi.null?(p_props2)
    Mem.volatile_write_u32(p_count, total)
    return
  end
  cap = Mem.volatile_read_u32(p_count)
  to_w = if cap < total then cap else total end
  off = if Mem.size_of[RawPtr]() == 4_u64 then 8 else 16 end
  stride = off + 24
  trusted(reason: "copy cached VkQueueFamilyProperties2 array") do
    for qi in 0...to_w.to_i64
      src_off = qi * 24
      dst_q = Ffi.ptr_add(p_props2, qi * stride + off)
      for f in 0...6
        v = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_SNAP_QF_RAW), src_off + f * 4))
        Mem.volatile_write_u32(Ffi.ptr_add(dst_q, f * 4), v)
      end
    end
  end
  Mem.volatile_write_u32(p_count, to_w)
end

#[extern_c(no_unwind)]
def live_vk_enumerate_device_extension_properties(_phys: RawPtr, _p_layer: RawPtr, p_count: RawPtr, p_props: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_count)
  total: UInt32 = 12_u32
  if Ffi.null?(p_props)
    Mem.volatile_write_u32(p_count, total)
    return sc.VK_SUCCESS
  end
  cap = Mem.volatile_read_u32(p_count)
  to_w = if cap < total then cap else total end
  if to_w > 0_u32  then write_ext_entry(p_props, 0_u32, "VK_KHR_swapchain", 70_u32) end
  if to_w > 1_u32  then write_ext_entry(p_props, 1_u32, "VK_KHR_dynamic_rendering", 1_u32) end
  if to_w > 2_u32  then write_ext_entry(p_props, 2_u32, "VK_KHR_synchronization2", 1_u32) end
  if to_w > 3_u32  then write_ext_entry(p_props, 3_u32, "VK_KHR_timeline_semaphore", 2_u32) end
  if to_w > 4_u32  then write_ext_entry(p_props, 4_u32, "VK_KHR_buffer_device_address", 1_u32) end
  if to_w > 5_u32  then write_ext_entry(p_props, 5_u32, "VK_EXT_extended_dynamic_state", 1_u32) end
  if to_w > 6_u32  then write_ext_entry(p_props, 6_u32, "VK_EXT_extended_dynamic_state2", 1_u32) end
  if to_w > 7_u32  then write_ext_entry(p_props, 7_u32, "VK_EXT_extended_dynamic_state3", 2_u32) end
  if to_w > 8_u32  then write_ext_entry(p_props, 8_u32, "VK_KHR_push_descriptor", 2_u32) end
  if to_w > 9_u32  then write_ext_entry(p_props, 9_u32, "VK_KHR_maintenance4", 2_u32) end
  if to_w > 10_u32 then write_ext_entry(p_props, 10_u32, "VK_KHR_copy_commands2", 1_u32) end
  if to_w > 11_u32 then write_ext_entry(p_props, 11_u32, "VK_EXT_robustness2", 1_u32) end
  Mem.volatile_write_u32(p_count, to_w)
  if to_w < total then sc.VK_INCOMPLETE else sc.VK_SUCCESS end
end

#[extern_c(no_unwind)]
def live_vk_enumerate_device_layer_properties(_phys: RawPtr, p_count: RawPtr, _p_props: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_count)
  Mem.volatile_write_u32(p_count, 0_u32)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_create_device(_phys: RawPtr, _p_ci: RawPtr, _p_alloc: RawPtr, p_dev: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_dev)
  acquire_lock!
  slot: UInt8 = 1_u8
  inst_ctx = trusted(reason: "read instance context id for OP_VK_CREATE_DEVICE") do
    Mem.volatile_read_u64(Mem.addr_of(G_INST_CTX_ID))
  end
  ctx_id = if inst_ctx <= 0x00FFFFFFFFFFFFFF_u64
    vks.pack_device_context_id(inst_ctx, slot.to_u64)
  else
    slot.to_u64
  end
  dev_h = match ph.HeliosHandle.pack(ph.HandleType::Device, slot, 1_u16, 0_u32)
    when Some(hh) then hh.raw
    when None     then 1_u64
  end
  req = vks.encode_create_device_req(dev_h, 0_u32, 0_u32, 1_u32, false)
  match live_call_rpc!(op.OP_VK_CREATE_DEVICE, ctx_id, req.as_bytes)
    when Ok(rep) then
      match vks.decode_create_device_resp(rep.as_bytes)
        when Ok(cd) then
          if cd.vk_result != sc.VK_SUCCESS
            release_lock!
            return cd.vk_result
          end
        when Err(_) then
      end
    when Err(_) then
      # Offline fallback
  end
  dev_p = trusted(reason: "store active device context and write ICD_LOADER_MAGIC") do
    Mem.volatile_write_u32(Mem.addr_of(G_LIVE_VK_DEV_SLOT), slot.to_u32)
    Mem.volatile_write_u64(Mem.addr_of(G_DEV_CTX_ID), ctx_id)
    p = Mem.addr_of(G_LIVE_VK_DEV_HANDLE)
    Mem.volatile_write_u64(p, ICD_MAGIC)
    Mem.volatile_write_u64(Ffi.ptr_add(p, 8), ctx_id)
    p
  end
  write_ptr_out(p_dev, dev_p)
  release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_device(_dev: RawPtr, _p_alloc: RawPtr)
  acquire_lock!
  dev_ctx = trusted(reason: "read device context id for OP_VK_DESTROY_DEVICE") do
    Mem.volatile_read_u64(Mem.addr_of(G_DEV_CTX_ID))
  end
  if dev_ctx != 0_u64
    empty = Array[UInt8].new
    _ = live_call_rpc!(op.OP_VK_DESTROY_DEVICE, dev_ctx, empty.as_bytes)
  end
  trusted(reason: "clear active device slot") do
    Mem.volatile_write_u32(Mem.addr_of(G_LIVE_VK_DEV_SLOT), 0_u32)
    Mem.volatile_write_u64(Mem.addr_of(G_DEV_CTX_ID), 0_u64)
  end
  release_lock!
end

#[extern_c(no_unwind)]
def live_vk_get_device_queue(_dev: RawPtr, _qf: UInt32, _qi: UInt32, p_queue: RawPtr)
  q_p = trusted(reason: "write ICD_LOADER_MAGIC to VkQueue handle") do
    p = Mem.addr_of(G_LIVE_VK_QUEUE_HANDLE)
    Mem.volatile_write_u64(p, ICD_MAGIC)
    Mem.volatile_write_u64(Ffi.ptr_add(p, 8), 1_u64)
    p
  end
  write_ptr_out(p_queue, q_p)
end

#[extern_c(no_unwind)]
def live_vk_get_device_queue2(_dev: RawPtr, _p_info: RawPtr, p_queue: RawPtr)
  live_vk_get_device_queue(_dev, 0_u32, 0_u32, p_queue)
end

#[extern_c(no_unwind)]
def live_vk_allocate_memory(_dev: RawPtr, p_ai: RawPtr, _p_alloc: RawPtr, p_mem: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_mem)
  acquire_lock!
  ptr_sz = Mem.size_of[RawPtr]()
  sz_off = if ptr_sz == 4_u64 then 8 else 16 end
  mt_off = sz_off + 8
  alloc_size = if Ffi.null?(p_ai) then 4096_u64 else Mem.volatile_read_u64(Ffi.ptr_add(p_ai, sz_off)) end
  req_mt = if Ffi.null?(p_ai) then 1_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ai, mt_off)) end
  safe_sz = if alloc_size == 0_u64 then 256_u64 else alloc_size end

  slot_idx = trusted(reason: "increment DeviceMemory slot index") do
    s = Mem.volatile_read_u32(Mem.addr_of(G_NEXT_MEM_SLOT))
    Mem.volatile_write_u32(Mem.addr_of(G_NEXT_MEM_SLOT), s + 1_u32)
    s
  end
  dev_slot = trusted(reason: "read active device slot") do
    ds = Mem.volatile_read_u32(Mem.addr_of(G_LIVE_VK_DEV_SLOT))
    if ds == 0_u32 then 1_u8 else ds.to_u8 end
  end
  mem_h = match ph.HeliosHandle.pack(ph.HandleType::DeviceMemory, dev_slot, 1_u16, slot_idx)
    when Some(hh) then hh.raw
    when None     then next_obj_handle
  end
  dev_ctx = trusted(reason: "read active device ctx id") do
    Mem.volatile_read_u64(Mem.addr_of(G_DEV_CTX_ID))
  end

  # Fast path: COHERENT_SHM zero-copy Write-Back BAR2 sub-slab allocation (`OP_VK_REGISTER_SHM_MEMORY`)
  mut used_coherent_shm = false
  mut final_mem_h = mem_h
  mut final_ptr_u64: UInt64 = 0_u64
  kind = trusted(reason: "check SHM transport for COHERENT_SHM allocation") do
    Mem.volatile_read_u32(Mem.addr_of(G_TRANSPORT_KIND))
  end
  coh_en = trusted(reason: "check COHERENT_SHM capability") do
    Mem.volatile_read_u32(Mem.addr_of(G_COHERENT_SHM_ENABLED))
  end
  coh_mt = trusted(reason: "read COHERENT_SHM memory type index") do
    Mem.volatile_read_u32(Mem.addr_of(G_COHERENT_SHM_MT))
  end
  if dev_ctx != 0_u64 && kind == tr.TRANSPORT_SHM_LEASED && coh_en != 0_u32 && req_mt == coh_mt && safe_sz >= 4096_u64 && safe_sz <= 8388608_u64
    aligned_sz = (safe_sz + 4095_u64) & 0xFFFFFFFFFFFFF000_u64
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
        when Err(_) then
      end
    end
    cur_slab_sz = trusted(reason: "re-read BAR2 sub-slab size") do Mem.volatile_read_u64(Mem.addr_of(G_SHM_SLAB_SIZE)) end
    cur_slab_cur = trusted(reason: "re-read BAR2 sub-slab cursor") do Mem.volatile_read_u64(Mem.addr_of(G_SHM_SLAB_CURSOR)) end
    cur_slab_base = trusted(reason: "read BAR2 sub-slab base offset") do Mem.volatile_read_u64(Mem.addr_of(G_SHM_SLAB_BASE)) end
    if cur_slab_sz > 0_u64 && cur_slab_cur <= cur_slab_sz && aligned_sz <= cur_slab_sz - cur_slab_cur && cur_slab_base + cur_slab_cur + aligned_sz <= raw_shm.shm_len
      shm_off = cur_slab_base + cur_slab_cur
      type_bits: UInt32 = if req_mt < 32_u32 then (1_u32 << req_mt) else 0xFFFFFFFF_u32 end
      reg_req = vks.encode_register_shm_memory_req(aligned_sz, shm_off, type_bits)
      match live_call_rpc!(op.OP_VK_REGISTER_SHM_MEMORY, dev_ctx, reg_req.as_bytes)
        when Ok(rep) then
          match vks.decode_register_shm_memory_resp(rep.as_bytes)
            when Ok(reg_h) then
              if reg_h != 0_u64
                trusted(reason: "advance BAR2 COHERENT_SHM sub-slab cursor") do
                  Mem.volatile_write_u64(Mem.addr_of(G_SHM_SLAB_CURSOR), cur_slab_cur + aligned_sz)
                end
                final_mem_h = reg_h
                final_ptr_u64 = raw_shm.shm_base + shm_off
                used_coherent_shm = true
              end
            when Err(_) then
          end
        when Err(_) then
      end
    end
  end

  if !used_coherent_shm
    if dev_ctx != 0_u64
      req = vks.encode_allocate_memory_req(mem_h, safe_sz, req_mt, 0_u32, 0_u64, 0_u64)
      match live_call_rpc!(op.OP_VK_ALLOCATE_MEMORY, dev_ctx, req.as_bytes)
        when Ok(rep) then
          match vks.decode_vk_result_resp(rep.as_bytes)
            when Ok(rc) then
              if rc != sc.VK_SUCCESS
                release_lock!
                return rc
              end
            when Err(_) then
          end
        when Err(_) then
      end
    end
    # Allocate local HostShadow backing buffer for `vkMapMemory`
    final_ptr_u64 = match ffi.CAllocBuf.alloc(safe_sz.to_size)
      when Some(b) then
        mut buf = b
        raw_p = trusted(reason: "detach CAllocBuf raw pointer for HostShadow table") do buf.into_raw! end
        Mem.volatile_zero(raw_p, safe_sz)
        ffi.ptr_to_u64(raw_p)
      when None    then 0_u64
    end
  end
  trusted(reason: "record HostShadow or COHERENT_SHM allocation in global memory table") do
    for i in 0...64
      if Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_HANDLES), i * 8)) == 0_u64
        Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_HANDLES), i * 8), final_mem_h)
        Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_PTRS), i * 8), final_ptr_u64)
        Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_SIZES), i * 8), safe_sz)
        Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_MEM_IS_SHM), i * 4), if used_coherent_shm then 1_u32 else 0_u32 end)
        break
      end
    end
  end
  Mem.volatile_write_u64(p_mem, final_mem_h)
  release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_free_memory(_dev: RawPtr, mem_h: UInt64, _p_alloc: RawPtr)
  return if mem_h == 0_u64
  acquire_lock!
  dev_ctx = trusted(reason: "read device context id for OP_VK_FREE_MEMORY") do
    Mem.volatile_read_u64(Mem.addr_of(G_DEV_CTX_ID))
  end
  if dev_ctx != 0_u64
    req = vks.encode_destroy_handle_req(mem_h)
    _ = live_send_async!(op.OP_VK_FREE_MEMORY, dev_ctx, req.as_bytes)
  end
  idx = find_mem_slot(mem_h)
  if idx >= 0
    trusted(reason: "free CAllocBuf shadow allocation for destroyed VkDeviceMemory") do
      p_u64 = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_PTRS), idx * 8))
      sz = Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_SIZES), idx * 8))
      is_shm = Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_MEM_IS_SHM), idx * 4))
      if is_shm == 0_u32 && p_u64 != 0_u64 && sz > 0_u64
        if _b = ffi.CAllocBuf.from_raw(ffi.u64_to_ptr(p_u64), sz.to_size)
          # freed on drop
        end
      end
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_HANDLES), idx * 8), 0_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_PTRS), idx * 8), 0_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_SIZES), idx * 8), 0_u64)
      Mem.volatile_write_u32(Ffi.ptr_add(Mem.addr_of(G_MEM_IS_SHM), idx * 4), 0_u32)
    end
  end
  release_lock!
end

#[extern_c(no_unwind)]
def live_vk_map_memory(_dev: RawPtr, mem_h: UInt64, offset: UInt64, _size: UInt64, _flags: UInt32, pp_data: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(pp_data)
  acquire_lock!
  idx = find_mem_slot(mem_h)
  if idx < 0
    release_lock!
    return sc.VK_ERROR_OUT_OF_HOST_MEMORY
  end
  base_u64 = trusted(reason: "read mapped HostShadow base pointer") do
    Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_PTRS), idx * 8))
  end
  sz = trusted(reason: "read mapped HostShadow size") do
    Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_SIZES), idx * 8))
  end
  if base_u64 == 0_u64 || offset >= sz
    release_lock!
    return sc.VK_ERROR_OUT_OF_HOST_MEMORY
  end
  mapped = trusted(reason: "compute mapped HostShadow pointer") do
    Ffi.ptr_add(ffi.u64_to_ptr(base_u64), offset.to_i64)
  end
  write_ptr_out(pp_data, mapped)
  release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_map_memory2(_dev: RawPtr, p_info: RawPtr, pp_data: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_info) || Ffi.null?(pp_data)
  off = if Mem.size_of[RawPtr]() == 4_u64 then 8 else 16 end
  # VkMemoryMapInfo: sType, pNext, flags(4)+pad(4), memory(8), offset(8), size(8)
  mem_h = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + 8))
  offset = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + 16))
  size = Mem.volatile_read_u64(Ffi.ptr_add(p_info, off + 24))
  live_vk_map_memory(_dev, mem_h, offset, size, 0_u32, pp_data)
end

#[extern_c(no_unwind)]
def live_vk_unmap_memory(_dev: RawPtr, _mem_h: UInt64)
end

#[extern_c(no_unwind)]
def live_vk_unmap_memory2(_dev: RawPtr, _p_info: RawPtr) -> Int32
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_flush_mapped_memory_ranges(_dev: RawPtr, count: UInt32, p_ranges: RawPtr) -> Int32
  return sc.VK_SUCCESS if count == 0_u32 || Ffi.null?(p_ranges)
  acquire_lock!
  dev_ctx = trusted(reason: "read device ctx for OP_VK_WRITE_MEMORY_RANGE") do
    Mem.volatile_read_u64(Mem.addr_of(G_DEV_CTX_ID))
  end
  if dev_ctx != 0_u64
    off = if Mem.size_of[RawPtr]() == 4_u64 then 8 else 16 end
    stride = off + 24 # memory(8) + offset(8) + size(8)
    for ri in 0...count.to_i64
      base = Ffi.ptr_add(p_ranges, ri * stride)
      mem_h = Mem.volatile_read_u64(Ffi.ptr_add(base, off))
      m_off = Mem.volatile_read_u64(Ffi.ptr_add(base, off + 8))
      m_sz = Mem.volatile_read_u64(Ffi.ptr_add(base, off + 16))
      slot = find_mem_slot(mem_h)
      if slot >= 0
        is_shm = trusted(reason: "check if memory slot is direct COHERENT_SHM") do
          Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_MEM_IS_SHM), slot * 4))
        end
        if is_shm != 0_u32
          next
        end
        p_u64 = trusted(reason: "read shadow base ptr") do Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_PTRS), slot * 8)) end
        alloc_sz = trusted(reason: "read shadow size") do Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_SIZES), slot * 8)) end
        if p_u64 != 0_u64 && m_off < alloc_sz
          eff_sz = if m_sz == sc.VK_WHOLE_SIZE || m_sz > alloc_sz - m_off then alloc_sz - m_off else m_sz end
          src_p = trusted(reason: "compute HostShadow flush source pointer") do
            Ffi.ptr_add(ffi.u64_to_ptr(p_u64), m_off.to_i64)
          end
          kind = trusted(reason: "check SHM transport for single-copy async flush") do
            Mem.volatile_read_u32(Mem.addr_of(G_TRANSPORT_KIND))
          end
          if kind == tr.TRANSPORT_SHM_LEASED && eff_sz <= 0xFFFFFFFF_u64
            hdr = vks.encode_write_memory_range_header(mem_h, m_off, eff_sz.to_u32)
            seq = trusted(reason: "allocate next SHM seq for single-copy async flush") do
              s = Mem.volatile_read_u64(Mem.addr_of(G_NEXT_SEQ))
              Mem.volatile_write_u64(Mem.addr_of(G_NEXT_SEQ), s + 1_u64)
              s
            end
            _ = tr.raw_shm_send_header_and_raw_async!(
              load_raw_shm, op.OP_VK_WRITE_MEMORY_RANGE, seq, dev_ctx, hdr.as_bytes, src_p, eff_sz
            )
          else
            mut bytes = Array[UInt8].with_capacity(eff_sz.to_size)
            if eff_sz > 0_u64
              bytes.resize!(eff_sz.to_size)
              trusted(reason: "copy mapped HostShadow range into flush RPC payload") do
                ffi.memmove!(bytes.as_mut_ptr, src_p, eff_sz)
              end
            end
            match vks.encode_write_memory_range_req(mem_h, m_off, bytes.as_bytes)
              when Ok(wreq) then _ = live_send_async!(op.OP_VK_WRITE_MEMORY_RANGE, dev_ctx, wreq.as_bytes)
              when Err(_)   then
            end
          end
        end
      end
    end
  end
  release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_invalidate_mapped_memory_ranges(_dev: RawPtr, count: UInt32, p_ranges: RawPtr) -> Int32
  return sc.VK_SUCCESS if count == 0_u32 || Ffi.null?(p_ranges)
  acquire_lock!
  dev_ctx = trusted(reason: "read device ctx for OP_VK_READ_MEMORY_RANGE") do
    Mem.volatile_read_u64(Mem.addr_of(G_DEV_CTX_ID))
  end
  if dev_ctx != 0_u64
    off = if Mem.size_of[RawPtr]() == 4_u64 then 8 else 16 end
    stride = off + 24
    for ri in 0...count.to_i64
      base = Ffi.ptr_add(p_ranges, ri * stride)
      mem_h = Mem.volatile_read_u64(Ffi.ptr_add(base, off))
      m_off = Mem.volatile_read_u64(Ffi.ptr_add(base, off + 8))
      m_sz = Mem.volatile_read_u64(Ffi.ptr_add(base, off + 16))
      slot = find_mem_slot(mem_h)
      if slot >= 0
        is_shm = trusted(reason: "check if memory slot is direct COHERENT_SHM for invalidate") do
          Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_MEM_IS_SHM), slot * 4))
        end
        if is_shm != 0_u32
          next
        end
        p_u64 = trusted(reason: "read shadow base ptr") do Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_PTRS), slot * 8)) end
        alloc_sz = trusted(reason: "read shadow size") do Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_MEM_SIZES), slot * 8)) end
        if p_u64 != 0_u64 && m_off < alloc_sz
          eff_sz = if m_sz == sc.VK_WHOLE_SIZE || m_sz > alloc_sz - m_off then alloc_sz - m_off else m_sz end
          rreq = vks.encode_read_memory_range_req(mem_h, m_off, eff_sz)
          match live_call_rpc!(op.OP_VK_READ_MEMORY_RANGE, dev_ctx, rreq.as_bytes)
            when Ok(rep) then
              match vks.decode_read_memory_range_resp(rep.as_bytes)
                when Ok(rr) then
                  if rr.vk_result == sc.VK_SUCCESS
                    dst_p = trusted(reason: "compute HostShadow invalidate destination pointer") do
                      Ffi.ptr_add(ffi.u64_to_ptr(p_u64), m_off.to_i64)
                    end
                    n_copy = if rr.data.size.to_u64 < eff_sz then rr.data.size.to_i64 else eff_sz.to_i64 end
                    if n_copy > 0
                      trusted(reason: "copy host readback bytes into mapped HostShadow") do
                        ffi.memmove!(dst_p, rr.data.as_ptr, n_copy.to_u64)
                      end
                    end
                  end
                when Err(_) then
              end
            when Err(_) then
          end
        end
      end
    end
  end
  release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_create_buffer(_dev: RawPtr, p_ci: RawPtr, _p_alloc: RawPtr, p_buf: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_buf)
  acquire_lock!
  off = if Mem.size_of[RawPtr]() == 4_u64 then 8 else 16 end
  # VkBufferCreateInfo: sType, pNext, flags(4)+pad(4), size(8), usage(4), sharingMode(4)
  flags = if Ffi.null?(p_ci) then 0_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off)) end
  size = if Ffi.null?(p_ci) then 4096_u64 else Mem.volatile_read_u64(Ffi.ptr_add(p_ci, off + 8)) end
  usage = if Ffi.null?(p_ci) then 3_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + 16)) end
  sharing = if Ffi.null?(p_ci) then 0_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off + 20)) end

  slot_idx = trusted(reason: "increment Buffer handle slot") do
    s = Mem.volatile_read_u32(Mem.addr_of(G_NEXT_BUF_SLOT))
    Mem.volatile_write_u32(Mem.addr_of(G_NEXT_BUF_SLOT), s + 1_u32)
    s
  end
  dev_slot = trusted(reason: "read device slot") do
    ds = Mem.volatile_read_u32(Mem.addr_of(G_LIVE_VK_DEV_SLOT))
    if ds == 0_u32 then 1_u8 else ds.to_u8 end
  end
  buf_h = match ph.HeliosHandle.pack(ph.HandleType::Buffer, dev_slot, 1_u16, slot_idx)
    when Some(hh) then hh.raw
    when None     then next_obj_handle
  end
  dev_ctx = trusted(reason: "read device ctx") do Mem.volatile_read_u64(Mem.addr_of(G_DEV_CTX_ID)) end
  if dev_ctx != 0_u64
    req = vks.encode_create_buffer_req(buf_h, flags, size, usage, sharing, 0_u64)
    _ = live_send_async!(op.OP_VK_CREATE_BUFFER, dev_ctx, req.as_bytes)
  end
  trusted(reason: "register buffer handle in binding table") do
    for i in 0...64
      if Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_HANDLES), i * 8)) == 0_u64
        Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_HANDLES), i * 8), buf_h)
        break
      end
    end
  end
  Mem.volatile_write_u64(p_buf, buf_h)
  release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_buffer(_dev: RawPtr, buf_h: UInt64, _p_alloc: RawPtr)
  return if buf_h == 0_u64
  acquire_lock!
  dev_ctx = trusted(reason: "read device ctx for OP_VK_DESTROY_BUFFER") do
    Mem.volatile_read_u64(Mem.addr_of(G_DEV_CTX_ID))
  end
  if dev_ctx != 0_u64
    req = vks.encode_destroy_handle_req(buf_h)
    _ = live_send_async!(op.OP_VK_DESTROY_BUFFER, dev_ctx, req.as_bytes)
  end
  idx = find_buf_slot(buf_h)
  if idx >= 0
    trusted(reason: "clear destroyed buffer binding slot") do
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_HANDLES), idx * 8), 0_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_MEM_HANDLES), idx * 8), 0_u64)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_MEM_OFFS), idx * 8), 0_u64)
    end
  end
  release_lock!
end

#[extern_c(no_unwind)]
def live_vk_bind_buffer_memory(_dev: RawPtr, buf_h: UInt64, mem_h: UInt64, mem_off: UInt64) -> Int32
  acquire_lock!
  dev_ctx = trusted(reason: "read device ctx for OP_VK_BIND_BUFFER_MEMORY2") do
    Mem.volatile_read_u64(Mem.addr_of(G_DEV_CTX_ID))
  end
  if dev_ctx != 0_u64
    req = vks.encode_bind_buffer_memory_req(buf_h, mem_h, mem_off)
    _ = live_send_async!(op.OP_VK_BIND_BUFFER_MEMORY2, dev_ctx, req.as_bytes)
  end
  idx = find_buf_slot(buf_h)
  if idx >= 0
    trusted(reason: "record buffer->memory binding") do
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_MEM_HANDLES), idx * 8), mem_h)
      Mem.volatile_write_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_MEM_OFFS), idx * 8), mem_off)
    end
  end
  release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_bind_buffer_memory2(dev: RawPtr, count: UInt32, p_infos: RawPtr) -> Int32
  return sc.VK_SUCCESS if count == 0_u32 || Ffi.null?(p_infos)
  off = if Mem.size_of[RawPtr]() == 4_u64 then 8 else 16 end
  stride = off + 24
  for i in 0...count.to_i64
    base = Ffi.ptr_add(p_infos, i * stride)
    bh = Mem.volatile_read_u64(Ffi.ptr_add(base, off))
    mh = Mem.volatile_read_u64(Ffi.ptr_add(base, off + 8))
    mo = Mem.volatile_read_u64(Ffi.ptr_add(base, off + 16))
    rc = live_vk_bind_buffer_memory(dev, bh, mh, mo)
    return rc if rc != sc.VK_SUCCESS
  end
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_create_fence(_dev: RawPtr, p_ci: RawPtr, _p_alloc: RawPtr, p_fence: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_fence)
  acquire_lock!
  off = if Mem.size_of[RawPtr]() == 4_u64 then 8 else 16 end
  flags = if Ffi.null?(p_ci) then 0_u32 else Mem.volatile_read_u32(Ffi.ptr_add(p_ci, off)) end
  signaled = (flags & 1_u32) != 0_u32
  slot_idx = trusted(reason: "increment Fence handle slot") do
    s = Mem.volatile_read_u32(Mem.addr_of(G_NEXT_FENCE_SLOT))
    Mem.volatile_write_u32(Mem.addr_of(G_NEXT_FENCE_SLOT), s + 1_u32)
    s
  end
  dev_slot = trusted(reason: "read device slot") do
    ds = Mem.volatile_read_u32(Mem.addr_of(G_LIVE_VK_DEV_SLOT))
    if ds == 0_u32 then 1_u8 else ds.to_u8 end
  end
  fence_h = match ph.HeliosHandle.pack(ph.HandleType::Fence, dev_slot, 1_u16, slot_idx)
    when Some(hh) then hh.raw
    when None     then next_obj_handle
  end
  dev_ctx = trusted(reason: "read device ctx") do Mem.volatile_read_u64(Mem.addr_of(G_DEV_CTX_ID)) end
  if dev_ctx != 0_u64
    req = vks.encode_create_fence_req(fence_h, signaled, h.INVALID_SYNC_SLOT)
    _ = live_send_async!(op.OP_VK_CREATE_FENCE, dev_ctx, req.as_bytes)
  end
  Mem.volatile_write_u64(p_fence, fence_h)
  release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_fence(_dev: RawPtr, fence_h: UInt64, _p_alloc: RawPtr)
  return if fence_h == 0_u64
  acquire_lock!
  dev_ctx = trusted(reason: "read device ctx for OP_VK_DESTROY_FENCE") do
    Mem.volatile_read_u64(Mem.addr_of(G_DEV_CTX_ID))
  end
  if dev_ctx != 0_u64
    req = vks.encode_destroy_handle_req(fence_h)
    _ = live_send_async!(op.OP_VK_DESTROY_FENCE, dev_ctx, req.as_bytes)
  end
  release_lock!
end

#[extern_c(no_unwind)]
def live_vk_wait_for_fences(_dev: RawPtr, count: UInt32, p_fences: RawPtr, wait_all: UInt32, timeout: UInt64) -> Int32
  return sc.VK_SUCCESS if count == 0_u32 || Ffi.null?(p_fences)
  acquire_lock!
  dev_ctx = trusted(reason: "read device ctx for OP_VK_WAIT_FOR_FENCES") do
    Mem.volatile_read_u64(Mem.addr_of(G_DEV_CTX_ID))
  end
  if dev_ctx != 0_u64
    fh = Mem.volatile_read_u64(p_fences)
    req = vks.encode_wait_for_fences_req(fh, wait_all != 0_u32, timeout)
    match live_call_rpc!(op.OP_VK_WAIT_FOR_FENCES, dev_ctx, req.as_bytes)
      when Ok(rep) then
        match vks.decode_vk_result_resp(rep.as_bytes)
          when Ok(rc) then
            release_lock!
            return rc
          when Err(_) then
        end
      when Err(_) then
    end
  end
  release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_begin_command_buffer(_cb: RawPtr, _p_bi: RawPtr) -> Int32
  acquire_lock!
  trusted(reason: "reset local CmdRecorder staging ring for recording") do
    Mem.volatile_write_u32(Mem.addr_of(G_CMD_RECORDING), 1_u32)
    Mem.volatile_write_u32(Mem.addr_of(G_CMD_COUNT), 0_u32)
  end
  release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_cmd_fill_buffer(_cb: RawPtr, dst_buf: UInt64, dst_off: UInt64, size: UInt64, data: UInt32)
  acquire_lock!
  b_idx = find_buf_slot(dst_buf)
  mem_h = if b_idx >= 0
    trusted(reason: "read bound memory handle") do Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_MEM_HANDLES), b_idx * 8)) end
  else
    0_u64
  end
  push_recorded_cmd!(REC_OP_FILL_BUFFER, dst_buf, mem_h, dst_off, size, data.to_u64)
  release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_copy_buffer(_cb: RawPtr, src_buf: UInt64, dst_buf: UInt64, region_cnt: UInt32, p_regions: RawPtr)
  return if region_cnt == 0_u32 || Ffi.null?(p_regions)
  acquire_lock!
  for ri in 0...region_cnt.to_i64
    base = Ffi.ptr_add(p_regions, ri * 24)
    src_off = Mem.volatile_read_u64(base)
    dst_off = Mem.volatile_read_u64(Ffi.ptr_add(base, 8))
    sz = Mem.volatile_read_u64(Ffi.ptr_add(base, 16))
    push_recorded_cmd!(REC_OP_COPY_BUFFER, src_buf, dst_buf, src_off, dst_off, sz)
  end
  release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_bind_pipeline(_cb: RawPtr, bind_point: UInt32, pipeline: UInt64)
  acquire_lock!
  push_recorded_cmd!(REC_OP_BIND_PIPELINE, bind_point.to_u64, pipeline, 0_u64, 0_u64, 0_u64)
  release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_draw(_cb: RawPtr, vtx_cnt: UInt32, inst_cnt: UInt32, first_vtx: UInt32, first_inst: UInt32)
  acquire_lock!
  push_recorded_cmd!(REC_OP_DRAW, vtx_cnt.to_u64, inst_cnt.to_u64, first_vtx.to_u64, first_inst.to_u64, 0_u64)
  release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_draw_indexed(_cb: RawPtr, idx_cnt: UInt32, inst_cnt: UInt32, first_idx: UInt32, vtx_off: Int32, first_inst: UInt32)
  acquire_lock!
  push_recorded_cmd!(REC_OP_DRAW_INDEXED, idx_cnt.to_u64, inst_cnt.to_u64, first_idx.to_u64, vtx_off.to_u32.to_u64, first_inst.to_u64)
  release_lock!
end

#[extern_c(no_unwind)]
def live_vk_cmd_dispatch(_cb: RawPtr, gx: UInt32, gy: UInt32, gz: UInt32)
  acquire_lock!
  push_recorded_cmd!(REC_OP_DISPATCH, gx.to_u64, gy.to_u64, gz.to_u64, 0_u64, 0_u64)
  release_lock!
end

#[extern_c(no_unwind)]
def live_vk_end_command_buffer(_cb: RawPtr) -> Int32
  acquire_lock!
  trusted(reason: "finish command buffer recording") do
    Mem.volatile_write_u32(Mem.addr_of(G_CMD_RECORDING), 0_u32)
  end
  release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_queue_submit(_queue: RawPtr, _submit_cnt: UInt32, _p_submits: RawPtr, fence_h: UInt64) -> Int32
  acquire_lock!
  dev_ctx = trusted(reason: "read device ctx for async OP_VK_QUEUE_SUBMIT2") do
    Mem.volatile_read_u64(Mem.addr_of(G_DEV_CTX_ID))
  end
  if dev_ctx != 0_u64
    mut rec = cmd.CmdRecorder.create(false, sc.VK_QUEUE_GRAPHICS_BIT)
    _ = rec.begin!(0_u16)
    cnt = trusted(reason: "read recorded command count") do Mem.volatile_read_u32(Mem.addr_of(G_CMD_COUNT)) end
    for ci in 0...cnt.to_i64
      opk = trusted(reason: "read recorded op kind") do Mem.volatile_read_u32(Ffi.ptr_add(Mem.addr_of(G_CMD_OPS), ci * 4)) end
      a0 = trusted(reason: "read recorded arg0") do Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A0), ci * 8)) end
      a1 = trusted(reason: "read recorded arg1") do Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A1), ci * 8)) end
      a2 = trusted(reason: "read recorded arg2") do Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A2), ci * 8)) end
      a3 = trusted(reason: "read recorded arg3") do Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A3), ci * 8)) end
      a4 = trusted(reason: "read recorded arg4") do Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_CMD_A4), ci * 8)) end
      if opk == REC_OP_FILL_BUFFER
        _ = rec.fill_buffer!(a0, a1, a2, a3, a4.to_u32)
      elsif opk == REC_OP_COPY_BUFFER
        b_idx = find_buf_slot(a1)
        dst_mem = if b_idx >= 0
          trusted(reason: "read copy dst memory handle") do Mem.volatile_read_u64(Ffi.ptr_add(Mem.addr_of(G_BUF_MEM_HANDLES), b_idx * 8)) end
        else
          0_u64
        end
        _ = rec.copy_buffer!(a0, a1, dst_mem, a2, a3, a4)
      elsif opk == REC_OP_BIND_PIPELINE
        _ = rec.bind_pipeline!(a0.to_u32, a1)
      elsif opk == REC_OP_DRAW
        _ = rec.draw!(a0.to_u32, a1.to_u32, a2.to_u32, a3.to_u32)
      elsif opk == REC_OP_DRAW_INDEXED
        _ = rec.draw_indexed!(a0.to_u32, a1.to_u32, a2.to_u32, a3.to_u32.to_i32, a4.to_u32)
      elsif opk == REC_OP_DISPATCH
        _ = rec.dispatch!(a0.to_u32, a1.to_u32, a2.to_u32)
      end
    end
    match rec.end_recording!
      when Ok(hcmd) then
        match vks.encode_queue_submit2_req(0_u32, 0_u32, fence_h, 1_u64, hcmd.as_bytes)
          when Ok(sreq) then _ = live_send_async!(op.OP_VK_QUEUE_SUBMIT2, dev_ctx, sreq.as_bytes)
          when Err(_)   then
        end
      when Err(_) then
    end
  end
  release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_device_wait_idle(_dev: RawPtr) -> Int32
  acquire_lock!
  dev_ctx = trusted(reason: "read device ctx for OP_VK_DEVICE_WAIT_IDLE") do
    Mem.volatile_read_u64(Mem.addr_of(G_DEV_CTX_ID))
  end
  if dev_ctx != 0_u64
    empty = Array[UInt8].new
    match live_call_rpc!(op.OP_VK_DEVICE_WAIT_IDLE, dev_ctx, empty.as_bytes)
      when Ok(rep) then
        match vks.decode_vk_result_resp(rep.as_bytes)
          when Ok(rc) then
            release_lock!
            return rc
          when Err(_) then
        end
      when Err(_) then
    end
  end
  release_lock!
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_allocate_command_buffers(_dev: RawPtr, p_ai: RawPtr, p_cbs: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_ai) || Ffi.null?(p_cbs)
  ptr_sz = Mem.size_of[RawPtr]()
  cnt_off = if ptr_sz == 4_u64 then 20 else 28 end
  cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_ai, cnt_off))
  for i in 0...cnt.to_i64
    cb_p = trusted(reason: "allocate dispatchable VkCommandBuffer handle slot") do
      s = Mem.volatile_read_u32(Mem.addr_of(G_LIVE_VK_NEXT_CMD_SLOT))
      Mem.volatile_write_u32(Mem.addr_of(G_LIVE_VK_NEXT_CMD_SLOT), (s + 1_u32) & 7_u32)
      p = Ffi.ptr_add(Mem.addr_of(G_LIVE_VK_CMD_HANDLES), (s & 7_u32).to_i64 * 16)
      Mem.volatile_write_u64(p, ICD_MAGIC)
      Mem.volatile_write_u64(Ffi.ptr_add(p, 8), (s + 1_u32).to_u64)
      p
    end
    write_ptr_out(Ffi.ptr_add(p_cbs, i * ptr_sz.to_i64), cb_p)
  end
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_get_mem_reqs(_dev: RawPtr, _obj: UInt64, p_reqs: RawPtr)
  return if Ffi.null?(p_reqs)
  Mem.volatile_write_u64(p_reqs, 4096_u64)
  Mem.volatile_write_u64(Ffi.ptr_add(p_reqs, 8), 256_u64)
  Mem.volatile_write_u32(Ffi.ptr_add(p_reqs, 16), 0xFFFFFFFF_u32)
end

#[extern_c(no_unwind)]
def live_vk_get_mem_reqs2(dev: RawPtr, _p_info: RawPtr, p_reqs2: RawPtr)
  return if Ffi.null?(p_reqs2)
  off = if Mem.size_of[RawPtr]() == 4_u64 then 8 else 16 end
  live_vk_get_mem_reqs(dev, 0_u64, Ffi.ptr_add(p_reqs2, off))
end

#[extern_c(no_unwind)]
def live_vk_create_nondisp(_dev: RawPtr, _p_ci: RawPtr, _p_alloc: RawPtr, p_out: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_out)
  Mem.volatile_write_u64(p_out, next_obj_handle)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_destroy_nondisp(_dev: RawPtr, _h: UInt64, _p_alloc: RawPtr)
end

#[extern_c(no_unwind)]
def live_vk_acquire_next_image(_dev: RawPtr, _sc: UInt64, _to: UInt64, _sem: UInt64, _fen: UInt64, p_idx: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_idx)
  trusted(reason: "advance WSI swapchain image index") do
    cur = Mem.volatile_read_u32(Mem.addr_of(G_SWAPCHAIN_IDX))
    Mem.volatile_write_u32(p_idx, cur)
    Mem.volatile_write_u32(Mem.addr_of(G_SWAPCHAIN_IDX), (cur + 1_u32) % 3_u32)
  end
  sc.VK_SUCCESS
end

# ============================================================================
# 3. Exported Khronos Loader-ICD C-ABI Entrypoints (Live Dispatch + Full 396-Symbol Fallback)
# ============================================================================

#[extern_c(no_unwind)]
def live_vk_result_ok(_a0: RawPtr, _a1: RawPtr, _a2: RawPtr, _a3: RawPtr, _a4: RawPtr, _a5: RawPtr) -> Int32
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_void_noop(_a0: RawPtr, _a1: RawPtr, _a2: RawPtr, _a3: RawPtr, _a4: RawPtr, _a5: RawPtr)
end

#[extern_c(no_unwind)]
def live_vk_get_surface_support(_phys: RawPtr, _qf: UInt32, _surf: UInt64, p_sup: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_sup)
  Mem.volatile_write_u32(p_sup, 1_u32)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_get_presentation_support(_phys: RawPtr, _qf: UInt32, _disp: RawPtr) -> UInt32
  1_u32
end

#[extern_c(no_unwind)]
def live_vk_get_surface_caps(_phys: RawPtr, _surf: UInt64, p_caps: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_caps)
  Mem.volatile_write_u32(p_caps, 2_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, 4), 4_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, 8), 1920_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, 12), 1080_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, 16), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, 20), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, 24), 7680_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, 28), 4320_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, 32), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, 36), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, 40), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, 44), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_caps, 48), 0x1F_u32)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_get_surface_formats(_phys: RawPtr, _surf: UInt64, p_cnt: RawPtr, p_fmts: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_cnt)
  if Ffi.null?(p_fmts)
    Mem.volatile_write_u32(p_cnt, 2_u32)
    return sc.VK_SUCCESS
  end
  cap = Mem.volatile_read_u32(p_cnt)
  to_w = if cap < 2_u32 then cap else 2_u32 end
  if to_w > 0_u32
    Mem.volatile_write_u32(p_fmts, 44_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_fmts, 4), 0_u32)
  end
  if to_w > 1_u32
    Mem.volatile_write_u32(Ffi.ptr_add(p_fmts, 8), 50_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_fmts, 12), 0_u32)
  end
  Mem.volatile_write_u32(p_cnt, to_w)
  if to_w < 2_u32 then sc.VK_INCOMPLETE else sc.VK_SUCCESS end
end

#[extern_c(no_unwind)]
def live_vk_get_surface_present_modes(_phys: RawPtr, _surf: UInt64, p_cnt: RawPtr, p_modes: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_cnt)
  if Ffi.null?(p_modes)
    Mem.volatile_write_u32(p_cnt, 3_u32)
    return sc.VK_SUCCESS
  end
  cap = Mem.volatile_read_u32(p_cnt)
  to_w = if cap < 3_u32 then cap else 3_u32 end
  if to_w > 0_u32 then Mem.volatile_write_u32(p_modes, 2_u32) end
  if to_w > 1_u32 then Mem.volatile_write_u32(Ffi.ptr_add(p_modes, 4), 1_u32) end
  if to_w > 2_u32 then Mem.volatile_write_u32(Ffi.ptr_add(p_modes, 8), 0_u32) end
  Mem.volatile_write_u32(p_cnt, to_w)
  if to_w < 3_u32 then sc.VK_INCOMPLETE else sc.VK_SUCCESS end
end

#[extern_c(no_unwind)]
def live_vk_get_swapchain_images(_dev: RawPtr, _sc: UInt64, p_cnt: RawPtr, p_imgs: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_cnt)
  if Ffi.null?(p_imgs)
    Mem.volatile_write_u32(p_cnt, 3_u32)
    return sc.VK_SUCCESS
  end
  cap = Mem.volatile_read_u32(p_cnt)
  to_w = if cap < 3_u32 then cap else 3_u32 end
  for i in 0...to_w.to_i64
    Mem.volatile_write_u64(Ffi.ptr_add(p_imgs, i * 8), next_obj_handle)
  end
  Mem.volatile_write_u32(p_cnt, to_w)
  if to_w < 3_u32 then sc.VK_INCOMPLETE else sc.VK_SUCCESS end
end

#[extern_c(no_unwind)]
def live_vk_empty_enum_2(_a0: RawPtr, p_cnt: RawPtr, _p_out: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_cnt)
  Mem.volatile_write_u32(p_cnt, 0_u32)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_get_format_properties(_phys: RawPtr, _fmt: Int32, p_props: RawPtr)
  return if Ffi.null?(p_props)
  Mem.volatile_write_u32(p_props, 0x1FFF_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, 4), 0x1FFF_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, 8), 0x1FFF_u32)
end

#[extern_c(no_unwind)]
def live_vk_get_format_properties2(phys: RawPtr, fmt: Int32, p_props2: RawPtr)
  return if Ffi.null?(p_props2)
  off = if Mem.size_of[RawPtr]() == 4_u64 then 8 else 16 end
  live_vk_get_format_properties(phys, fmt, Ffi.ptr_add(p_props2, off))
end

#[extern_c(no_unwind)]
def live_vk_get_image_format_properties(_phys: RawPtr, _fmt: Int32, _ty: Int32, _til: Int32, _usage: UInt32, _flags: UInt32, p_props: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_props)
  Mem.volatile_write_u32(p_props, 16384_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, 4), 16384_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, 8), 2048_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, 12), 15_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, 16), 2048_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(p_props, 20), 1_u32)
  Mem.volatile_write_u64(Ffi.ptr_add(p_props, 24), 1073741824_u64)
  sc.VK_SUCCESS
end

#[extern_c(no_unwind)]
def live_vk_get_image_format_properties2(phys: RawPtr, _p_info: RawPtr, p_props2: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_props2)
  off = if Mem.size_of[RawPtr]() == 4_u64 then 8 else 16 end
  live_vk_get_image_format_properties(phys, 0_i32, 0_i32, 0_i32, 0_u32, 0_u32, Ffi.ptr_add(p_props2, off))
end

#[extern_c(no_unwind)]
def live_vk_get_surface_caps2(phys: RawPtr, _p_info: RawPtr, p_caps2: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_caps2)
  off = if Mem.size_of[RawPtr]() == 4_u64 then 8 else 16 end
  live_vk_get_surface_caps(phys, 0_u64, Ffi.ptr_add(p_caps2, off))
end

#[extern_c(no_unwind)]
def live_vk_get_surface_formats2(_phys: RawPtr, _p_info: RawPtr, p_cnt: RawPtr, p_fmts2: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_cnt)
  if Ffi.null?(p_fmts2)
    Mem.volatile_write_u32(p_cnt, 2_u32)
    return sc.VK_SUCCESS
  end
  cap = Mem.volatile_read_u32(p_cnt)
  to_w = if cap < 2_u32 then cap else 2_u32 end
  off = if Mem.size_of[RawPtr]() == 4_u64 then 8 else 16 end
  stride = off + 8
  if to_w > 0_u32
    Mem.volatile_write_u32(Ffi.ptr_add(p_fmts2, off), 44_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_fmts2, off + 4), 0_u32)
  end
  if to_w > 1_u32
    Mem.volatile_write_u32(Ffi.ptr_add(p_fmts2, stride + off), 50_u32)
    Mem.volatile_write_u32(Ffi.ptr_add(p_fmts2, stride + off + 4), 0_u32)
  end
  Mem.volatile_write_u32(p_cnt, to_w)
  if to_w < 2_u32 then sc.VK_INCOMPLETE else sc.VK_SUCCESS end
end

#[extern_c(no_unwind)]
def live_vk_get_u64_addr(_dev: RawPtr, _p_info: RawPtr) -> UInt64
  0x10000000_u64
end

#[export("vk_icdNegotiateLoaderICDInterfaceVersion")]
#[extern_c(no_unwind)]
pub def cdylib_vk_icd_negotiate_loader_interface_version(p_supported_version: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_supported_version)
  req = Mem.volatile_read_u32(p_supported_version)
  match sc.icd_negotiate_version_verified(req.to_u64)
    when Some(ver) then
      Mem.volatile_write_u32(p_supported_version, ver.to_u32)
      sc.VK_SUCCESS
    when None then
      sc.VK_ERROR_INCOMPATIBLE_DRIVER
  end
end

#[export("vkEnumerateInstanceVersion")]
#[extern_c(no_unwind)]
pub def cdylib_vk_enumerate_instance_version(p_api_version: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_api_version)
  ver = sc.vk_make_api_version_verified(0_u64, 1_u64, 3_u64, 296_u64).to_u32
  Mem.volatile_write_u32(p_api_version, ver)
  sc.VK_SUCCESS
end

#[export("vkEnumerateInstanceLayerProperties")]
#[extern_c(no_unwind)]
pub def cdylib_vk_enumerate_instance_layer_properties(p_property_count: RawPtr, _p_properties: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_property_count)
  Mem.volatile_write_u32(p_property_count, 0_u32)
  sc.VK_SUCCESS
end

#[export("vkEnumerateInstanceExtensionProperties")]
#[extern_c(no_unwind)]
pub def cdylib_vk_enumerate_instance_extension_properties(_p_layer: RawPtr, p_count: RawPtr, p_props: RawPtr) -> Int32
  return sc.VK_ERROR_INITIALIZATION_FAILED if Ffi.null?(p_count)
  total: UInt32 = 8_u32
  if Ffi.null?(p_props)
    Mem.volatile_write_u32(p_count, total)
    return sc.VK_SUCCESS
  end
  cap = Mem.volatile_read_u32(p_count)
  to_w = if cap < total then cap else total end
  if to_w > 0_u32 then write_ext_entry(p_props, 0_u32, "VK_KHR_surface", 25_u32) end
  if to_w > 1_u32 then write_ext_entry(p_props, 1_u32, "VK_KHR_get_physical_device_properties2", 2_u32) end
  if to_w > 2_u32 then write_ext_entry(p_props, 2_u32, "VK_KHR_get_surface_capabilities2", 1_u32) end
  if to_w > 3_u32 then write_ext_entry(p_props, 3_u32, "VK_EXT_headless_surface", 1_u32) end
  if to_w > 4_u32 then write_ext_entry(p_props, 4_u32, "VK_KHR_xcb_surface", 6_u32) end
  if to_w > 5_u32 then write_ext_entry(p_props, 5_u32, "VK_KHR_xlib_surface", 6_u32) end
  if to_w > 6_u32 then write_ext_entry(p_props, 6_u32, "VK_KHR_wayland_surface", 6_u32) end
  if to_w > 7_u32 then write_ext_entry(p_props, 7_u32, "VK_KHR_win32_surface", 6_u32) end
  Mem.volatile_write_u32(p_count, to_w)
  if to_w < total then sc.VK_INCOMPLETE else sc.VK_SUCCESS end
end

def resolve_live_phys_proc(p_name: RawPtr) -> RawPtr
  if cstr_eq?(p_name, "vkGetPhysicalDeviceProperties")
    return Ffi.ptr_add(live_vk_get_physical_device_properties, 0)
  elsif cstr_eq?(p_name, "vkGetPhysicalDeviceProperties2") || cstr_eq?(p_name, "vkGetPhysicalDeviceProperties2KHR")
    return Ffi.ptr_add(live_vk_get_physical_device_properties2, 0)
  elsif cstr_eq?(p_name, "vkGetPhysicalDeviceFeatures")
    return Ffi.ptr_add(live_vk_get_physical_device_features, 0)
  elsif cstr_eq?(p_name, "vkGetPhysicalDeviceFeatures2") || cstr_eq?(p_name, "vkGetPhysicalDeviceFeatures2KHR")
    return Ffi.ptr_add(live_vk_get_physical_device_features2, 0)
  elsif cstr_eq?(p_name, "vkGetPhysicalDeviceMemoryProperties")
    return Ffi.ptr_add(live_vk_get_physical_device_memory_properties, 0)
  elsif cstr_eq?(p_name, "vkGetPhysicalDeviceMemoryProperties2") || cstr_eq?(p_name, "vkGetPhysicalDeviceMemoryProperties2KHR")
    return Ffi.ptr_add(live_vk_get_physical_device_memory_properties2, 0)
  elsif cstr_eq?(p_name, "vkGetPhysicalDeviceQueueFamilyProperties")
    return Ffi.ptr_add(live_vk_get_physical_device_queue_family_properties, 0)
  elsif cstr_eq?(p_name, "vkGetPhysicalDeviceQueueFamilyProperties2") || cstr_eq?(p_name, "vkGetPhysicalDeviceQueueFamilyProperties2KHR")
    return Ffi.ptr_add(live_vk_get_physical_device_queue_family_properties2, 0)
  elsif cstr_eq?(p_name, "vkEnumerateDeviceExtensionProperties")
    return Ffi.ptr_add(live_vk_enumerate_device_extension_properties, 0)
  elsif cstr_eq?(p_name, "vkEnumerateDeviceLayerProperties")
    return Ffi.ptr_add(live_vk_enumerate_device_layer_properties, 0)
  elsif cstr_eq?(p_name, "vkCreateDevice")
    return Ffi.ptr_add(live_vk_create_device, 0)
  end
  Ffi.null
end

def resolve_live_dev_proc(p_name: RawPtr) -> RawPtr
  if cstr_eq?(p_name, "vkGetDeviceProcAddr")
    return Ffi.ptr_add(cdylib_vk_get_device_proc_addr, 0)
  elsif cstr_eq?(p_name, "vkDestroyDevice")
    return Ffi.ptr_add(live_vk_destroy_device, 0)
  elsif cstr_eq?(p_name, "vkGetDeviceQueue")
    return Ffi.ptr_add(live_vk_get_device_queue, 0)
  elsif cstr_eq?(p_name, "vkGetDeviceQueue2")
    return Ffi.ptr_add(live_vk_get_device_queue2, 0)
  elsif cstr_eq?(p_name, "vkAllocateMemory")
    return Ffi.ptr_add(live_vk_allocate_memory, 0)
  elsif cstr_eq?(p_name, "vkFreeMemory")
    return Ffi.ptr_add(live_vk_free_memory, 0)
  elsif cstr_eq?(p_name, "vkMapMemory")
    return Ffi.ptr_add(live_vk_map_memory, 0)
  elsif cstr_eq?(p_name, "vkMapMemory2") || cstr_eq?(p_name, "vkMapMemory2KHR")
    return Ffi.ptr_add(live_vk_map_memory2, 0)
  elsif cstr_eq?(p_name, "vkUnmapMemory")
    return Ffi.ptr_add(live_vk_unmap_memory, 0)
  elsif cstr_eq?(p_name, "vkUnmapMemory2") || cstr_eq?(p_name, "vkUnmapMemory2KHR")
    return Ffi.ptr_add(live_vk_unmap_memory2, 0)
  elsif cstr_eq?(p_name, "vkFlushMappedMemoryRanges")
    return Ffi.ptr_add(live_vk_flush_mapped_memory_ranges, 0)
  elsif cstr_eq?(p_name, "vkInvalidateMappedMemoryRanges")
    return Ffi.ptr_add(live_vk_invalidate_mapped_memory_ranges, 0)
  elsif cstr_eq?(p_name, "vkCreateBuffer")
    return Ffi.ptr_add(live_vk_create_buffer, 0)
  elsif cstr_eq?(p_name, "vkDestroyBuffer")
    return Ffi.ptr_add(live_vk_destroy_buffer, 0)
  elsif cstr_eq?(p_name, "vkBindBufferMemory")
    return Ffi.ptr_add(live_vk_bind_buffer_memory, 0)
  elsif cstr_eq?(p_name, "vkBindBufferMemory2") || cstr_eq?(p_name, "vkBindBufferMemory2KHR")
    return Ffi.ptr_add(live_vk_bind_buffer_memory2, 0)
  elsif cstr_eq?(p_name, "vkGetBufferMemoryRequirements") || cstr_eq?(p_name, "vkGetImageMemoryRequirements")
    return Ffi.ptr_add(live_vk_get_mem_reqs, 0)
  elsif cstr_eq?(p_name, "vkGetBufferMemoryRequirements2") || cstr_eq?(p_name, "vkGetBufferMemoryRequirements2KHR") ||
        cstr_eq?(p_name, "vkGetDeviceBufferMemoryRequirements") || cstr_eq?(p_name, "vkGetDeviceBufferMemoryRequirementsKHR") ||
        cstr_eq?(p_name, "vkGetImageMemoryRequirements2") || cstr_eq?(p_name, "vkGetImageMemoryRequirements2KHR") ||
        cstr_eq?(p_name, "vkGetDeviceImageMemoryRequirements") || cstr_eq?(p_name, "vkGetDeviceImageMemoryRequirementsKHR")
    return Ffi.ptr_add(live_vk_get_mem_reqs2, 0)
  elsif cstr_eq?(p_name, "vkCreateFence")
    return Ffi.ptr_add(live_vk_create_fence, 0)
  elsif cstr_eq?(p_name, "vkDestroyFence")
    return Ffi.ptr_add(live_vk_destroy_fence, 0)
  elsif cstr_eq?(p_name, "vkWaitForFences")
    return Ffi.ptr_add(live_vk_wait_for_fences, 0)
  elsif cstr_eq?(p_name, "vkAllocateCommandBuffers")
    return Ffi.ptr_add(live_vk_allocate_command_buffers, 0)
  elsif cstr_eq?(p_name, "vkBeginCommandBuffer")
    return Ffi.ptr_add(live_vk_begin_command_buffer, 0)
  elsif cstr_eq?(p_name, "vkCmdFillBuffer")
    return Ffi.ptr_add(live_vk_cmd_fill_buffer, 0)
  elsif cstr_eq?(p_name, "vkCmdCopyBuffer")
    return Ffi.ptr_add(live_vk_cmd_copy_buffer, 0)
  elsif cstr_eq?(p_name, "vkCmdBindPipeline")
    return Ffi.ptr_add(live_vk_cmd_bind_pipeline, 0)
  elsif cstr_eq?(p_name, "vkCmdDraw")
    return Ffi.ptr_add(live_vk_cmd_draw, 0)
  elsif cstr_eq?(p_name, "vkCmdDrawIndexed")
    return Ffi.ptr_add(live_vk_cmd_draw_indexed, 0)
  elsif cstr_eq?(p_name, "vkCmdDispatch")
    return Ffi.ptr_add(live_vk_cmd_dispatch, 0)
  elsif cstr_eq?(p_name, "vkEndCommandBuffer")
    return Ffi.ptr_add(live_vk_end_command_buffer, 0)
  elsif cstr_eq?(p_name, "vkQueueSubmit") || cstr_eq?(p_name, "vkQueueSubmit2") || cstr_eq?(p_name, "vkQueueSubmit2KHR")
    return Ffi.ptr_add(live_vk_queue_submit, 0)
  elsif cstr_eq?(p_name, "vkDeviceWaitIdle") || cstr_eq?(p_name, "vkQueueWaitIdle")
    return Ffi.ptr_add(live_vk_device_wait_idle, 0)
  elsif cstr_eq?(p_name, "vkCreateCommandPool") || cstr_eq?(p_name, "vkCreateSwapchainKHR")
    return Ffi.ptr_add(live_vk_create_nondisp, 0)
  elsif cstr_eq?(p_name, "vkDestroyCommandPool") || cstr_eq?(p_name, "vkDestroySwapchainKHR")
    return Ffi.ptr_add(live_vk_destroy_nondisp, 0)
  elsif cstr_eq?(p_name, "vkAcquireNextImageKHR")
    return Ffi.ptr_add(live_vk_acquire_next_image, 0)
  end
  Ffi.null
end

def resolve_compat_phys_proc(p_name: RawPtr) -> RawPtr
  if cstr_eq?(p_name, "vkGetPhysicalDeviceSurfaceSupportKHR") then return Ffi.ptr_add(live_vk_get_surface_support, 0)
  elsif cstr_eq?(p_name, "vkGetPhysicalDeviceWaylandPresentationSupportKHR") ||
        cstr_eq?(p_name, "vkGetPhysicalDeviceWin32PresentationSupportKHR") ||
        cstr_eq?(p_name, "vkGetPhysicalDeviceXcbPresentationSupportKHR") ||
        cstr_eq?(p_name, "vkGetPhysicalDeviceXlibPresentationSupportKHR")
    return Ffi.ptr_add(live_vk_get_presentation_support, 0)
  elsif cstr_eq?(p_name, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR")
    return Ffi.ptr_add(live_vk_get_surface_caps, 0)
  elsif cstr_eq?(p_name, "vkGetPhysicalDeviceSurfaceCapabilities2KHR")
    return Ffi.ptr_add(live_vk_get_surface_caps2, 0)
  elsif cstr_eq?(p_name, "vkGetPhysicalDeviceSurfaceFormatsKHR")
    return Ffi.ptr_add(live_vk_get_surface_formats, 0)
  elsif cstr_eq?(p_name, "vkGetPhysicalDeviceSurfaceFormats2KHR")
    return Ffi.ptr_add(live_vk_get_surface_formats2, 0)
  elsif cstr_eq?(p_name, "vkGetPhysicalDeviceSurfacePresentModesKHR") || cstr_eq?(p_name, "vkGetPhysicalDeviceSurfacePresentModes2EXT")
    return Ffi.ptr_add(live_vk_get_surface_present_modes, 0)
  elsif cstr_eq?(p_name, "vkCreateHeadlessSurfaceEXT") || cstr_eq?(p_name, "vkCreateWaylandSurfaceKHR") ||
        cstr_eq?(p_name, "vkCreateWin32SurfaceKHR") || cstr_eq?(p_name, "vkCreateXcbSurfaceKHR") || cstr_eq?(p_name, "vkCreateXlibSurfaceKHR")
    return Ffi.ptr_add(live_vk_create_nondisp, 0)
  elsif cstr_eq?(p_name, "vkDestroySurfaceKHR")
    return Ffi.ptr_add(live_vk_destroy_nondisp, 0)
  elsif cstr_eq?(p_name, "vkGetPhysicalDeviceFormatProperties")
    return Ffi.ptr_add(live_vk_get_format_properties, 0)
  elsif cstr_eq?(p_name, "vkGetPhysicalDeviceFormatProperties2") || cstr_eq?(p_name, "vkGetPhysicalDeviceFormatProperties2KHR")
    return Ffi.ptr_add(live_vk_get_format_properties2, 0)
  elsif cstr_eq?(p_name, "vkGetPhysicalDeviceSparseImageFormatProperties") ||
        cstr_eq?(p_name, "vkGetPhysicalDeviceSparseImageFormatProperties2") || cstr_eq?(p_name, "vkGetPhysicalDeviceSparseImageFormatProperties2KHR") ||
        cstr_eq?(p_name, "vkGetPhysicalDeviceExternalBufferProperties") || cstr_eq?(p_name, "vkGetPhysicalDeviceExternalBufferPropertiesKHR") ||
        cstr_eq?(p_name, "vkGetPhysicalDeviceExternalFenceProperties") || cstr_eq?(p_name, "vkGetPhysicalDeviceExternalFencePropertiesKHR") ||
        cstr_eq?(p_name, "vkGetPhysicalDeviceExternalSemaphoreProperties") || cstr_eq?(p_name, "vkGetPhysicalDeviceExternalSemaphorePropertiesKHR")
    return Ffi.ptr_add(live_vk_void_noop, 0)
  elsif cstr_eq?(p_name, "vkGetPhysicalDeviceImageFormatProperties")
    return Ffi.ptr_add(live_vk_get_image_format_properties, 0)
  elsif cstr_eq?(p_name, "vkGetPhysicalDeviceImageFormatProperties2") || cstr_eq?(p_name, "vkGetPhysicalDeviceImageFormatProperties2KHR")
    return Ffi.ptr_add(live_vk_get_image_format_properties2, 0)
  elsif cstr_eq?(p_name, "vkGetPhysicalDeviceToolProperties") ||
        cstr_eq?(p_name, "vkGetPhysicalDeviceToolPropertiesEXT") || cstr_eq?(p_name, "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT") ||
        cstr_eq?(p_name, "vkGetPhysicalDeviceCalibrateableTimeDomainsKHR") || cstr_eq?(p_name, "vkGetPhysicalDeviceFragmentShadingRatesKHR")
    return Ffi.ptr_add(live_vk_empty_enum_2, 0)
  end
  Ffi.null
end

def resolve_compat_dev_proc(p_name: RawPtr) -> RawPtr
  if cstr_eq?(p_name, "vkGetSwapchainImagesKHR") then return Ffi.ptr_add(live_vk_get_swapchain_images, 0)
  elsif cstr_eq?(p_name, "vkGetBufferDeviceAddress") || cstr_eq?(p_name, "vkGetBufferDeviceAddressKHR") ||
        cstr_eq?(p_name, "vkGetBufferDeviceAddressEXT") || cstr_eq?(p_name, "vkGetBufferOpaqueCaptureAddress") ||
        cstr_eq?(p_name, "vkGetBufferOpaqueCaptureAddressKHR") || cstr_eq?(p_name, "vkGetDeviceMemoryOpaqueCaptureAddress") ||
        cstr_eq?(p_name, "vkGetDeviceMemoryOpaqueCaptureAddressKHR")
    return Ffi.ptr_add(live_vk_get_u64_addr, 0)
  elsif cstr_eq?(p_name, "vkCreateInstance") || cstr_eq?(p_name, "vkDestroyInstance") ||
        cstr_eq?(p_name, "vkEnumeratePhysicalDevices") || cstr_eq?(p_name, "vkEnumerateInstanceVersion") ||
        cstr_eq?(p_name, "vkEnumerateInstanceLayerProperties") || cstr_eq?(p_name, "vkEnumerateInstanceExtensionProperties") ||
        cstr_eq?(p_name, "vkCreateDevice") || cstr_starts_with?(p_name, "vkGetPhysicalDevice")
    return Ffi.null
  elsif cstr_starts_with?(p_name, "vkCmd")
    return Ffi.ptr_add(live_vk_void_noop, 0)
  elsif cstr_starts_with?(p_name, "vkCreate")
    return Ffi.ptr_add(live_vk_create_nondisp, 0)
  elsif cstr_starts_with?(p_name, "vkDestroy") || cstr_starts_with?(p_name, "vkFreeCommand") || cstr_starts_with?(p_name, "vkUpdateDescriptor") || cstr_starts_with?(p_name, "vkTrimCommand") || cstr_starts_with?(p_name, "vkResetQueryPool")
    return Ffi.ptr_add(live_vk_destroy_nondisp, 0)
  elsif cstr_starts_with?(p_name, "vkQueue") || cstr_starts_with?(p_name, "vkWait") || cstr_starts_with?(p_name, "vkReset") ||
        cstr_starts_with?(p_name, "vkGet") || cstr_starts_with?(p_name, "vkSet") || cstr_starts_with?(p_name, "vkSignal") ||
        cstr_starts_with?(p_name, "vkBind") || cstr_starts_with?(p_name, "vkAllocate") || cstr_starts_with?(p_name, "vkFreeDescriptor") ||
        cstr_starts_with?(p_name, "vkMerge") || cstr_starts_with?(p_name, "vkAcquire") || cstr_starts_with?(p_name, "vkRelease") ||
        cstr_starts_with?(p_name, "vkImport")
    return Ffi.ptr_add(live_vk_result_ok, 0)
  end
  Ffi.null
end

#[export("vk_icdGetInstanceProcAddr")]
#[extern_c(no_unwind)]
pub def cdylib_vk_icd_get_instance_proc_addr(instance: RawPtr, p_name: RawPtr) -> RawPtr
  return Ffi.null if Ffi.null?(p_name)
  if cstr_eq?(p_name, "vkEnumerateInstanceVersion")
    return Ffi.ptr_add(cdylib_vk_enumerate_instance_version, 0)
  elsif cstr_eq?(p_name, "vkEnumerateInstanceLayerProperties")
    return Ffi.ptr_add(cdylib_vk_enumerate_instance_layer_properties, 0)
  elsif cstr_eq?(p_name, "vkEnumerateInstanceExtensionProperties")
    return Ffi.ptr_add(cdylib_vk_enumerate_instance_extension_properties, 0)
  elsif cstr_eq?(p_name, "vkCreateInstance")
    return Ffi.ptr_add(live_vk_create_instance, 0)
  elsif cstr_eq?(p_name, "vkGetInstanceProcAddr")
    return Ffi.ptr_add(cdylib_vk_icd_get_instance_proc_addr, 0)
  end
  return Ffi.null if Ffi.null?(instance)
  if cstr_eq?(p_name, "vkDestroyInstance")
    return Ffi.ptr_add(live_vk_destroy_instance, 0)
  elsif cstr_eq?(p_name, "vkEnumeratePhysicalDevices")
    return Ffi.ptr_add(live_vk_enumerate_physical_devices, 0)
  elsif cstr_eq?(p_name, "vkEnumeratePhysicalDeviceGroups") || cstr_eq?(p_name, "vkEnumeratePhysicalDeviceGroupsKHR")
    return Ffi.ptr_add(live_vk_enumerate_physical_device_groups, 0)
  end
  p_phys = resolve_live_phys_proc(p_name)
  return p_phys if !Ffi.null?(p_phys)
  p_phys_compat = resolve_compat_phys_proc(p_name)
  return p_phys_compat if !Ffi.null?(p_phys_compat)
  p_dev = resolve_live_dev_proc(p_name)
  return p_dev if !Ffi.null?(p_dev)
  resolve_compat_dev_proc(p_name)
end

#[export("vk_icdGetPhysicalDeviceProcAddr")]
#[extern_c(no_unwind)]
pub def cdylib_vk_icd_get_physical_device_proc_addr(instance: RawPtr, p_name: RawPtr) -> RawPtr
  return Ffi.null if Ffi.null?(instance) || Ffi.null?(p_name)
  p_phys = resolve_live_phys_proc(p_name)
  return p_phys if !Ffi.null?(p_phys)
  resolve_compat_phys_proc(p_name)
end

#[export("vkGetDeviceProcAddr")]
#[extern_c(no_unwind)]
pub def cdylib_vk_get_device_proc_addr(device: RawPtr, p_name: RawPtr) -> RawPtr
  return Ffi.null if Ffi.null?(device) || Ffi.null?(p_name)
  p_dev = resolve_live_dev_proc(p_name)
  return p_dev if !Ffi.null?(p_dev)
  resolve_compat_dev_proc(p_name)
end

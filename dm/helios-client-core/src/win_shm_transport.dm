# Helios Client Core — Freestanding Windows KMD Escape & SHM Transport (`no_alloc`)
# Owns:    D3dDdiCbEscape, KMD ESC_* callers, lock-free SPSC ring, BulkArena, CL0-CL3 & timeline tokens
# Flow:    helios_{umd11,ogl,umd12} -> win_shm_transport -> dxgkrnl pfnEscapeCb / BAR4 SHM -> helios-host
# Failure: returns typed Int32/Option error codes; never allocates, panics, or uses POSIX/CRT calls
# Debug:   Verified by helios-client-core/tests/client_core_test.dm & helios-client-core/specs.lock

module HeliosClientWinShmTransport
no_alloc

import std.core.endian as endian
import wddm_abi as wabi
import win_heap as wheap

# Canonical SHM wire constants & offsets (parity-tested 100% against `helios_shm.constants`)
pub const HELIOS_SHM_MAGIC_U32: UInt32 = 0x534F_4C48_u32 # "HLOS" LE
pub const SHM_PAGE_SIZE: UInt64 = 4096_u64
pub const SHM_QUEUE_ROLE_GENERAL: UInt32 = 0_u32
pub const SHM_QUEUE_PAIR_STRIDE: UInt64 = 512_u64
pub const SHM_SYNC_SLOT_COUNT: UInt64 = 480_u64
pub const SHM_BULK_ARENA_HEADER_SIZE: UInt64 = 0x5000_u64
pub const SHM_BULK_MIN_SUB_ARENA_SIZE: UInt64 = 8192_u64
pub const SHM_OP_NOP_PAD: UInt16 = 0x0000_u16
pub const SHM_FLAG_SYNC_REPLY: UInt16 = 1_u16
pub const SHM_FLAG_BULK_REF: UInt16 = 2_u16
pub const SHM_FLAG_ERROR: UInt16 = 8_u16
pub const SHM_FLAG_ASYNC_EVENT: UInt16 = 16_u16

pub const SB_OFF_MAGIC: UInt64 = 0x0000_u64
pub const SB_OFF_QUEUE_COUNT: UInt64 = 0x0018_u64
pub const SB_OFF_STATUS_BLOCK_OFFSET: UInt64 = 0x0020_u64
pub const SB_OFF_QUEUE_TABLE_OFFSET: UInt64 = 0x0030_u64
pub const SB_OFF_BULK_ARENA_OFFSET: UInt64 = 0x0050_u64
pub const SB_OFF_BULK_ARENA_SIZE: UInt64 = 0x0058_u64
pub const SB_OFF_COHERENT_HEAP_OFFSET: UInt64 = 0x0060_u64
pub const SB_OFF_COHERENT_HEAP_SIZE: UInt64 = 0x0068_u64
pub const SB_OFF_MAX_INLINE_PACKET_BYTES: UInt64 = 0x0074_u64
pub const SB_OFF_ACTIVE_FEATURES: UInt64 = 0x0088_u64

pub const HSB_OFF_STICKY_DEVICE_LOST: UInt64 = 0x0008_u64
pub const HSB_OFF_VRAM_USED_BYTES: UInt64 = 0x0040_u64
pub const HSB_OFF_VRAM_HARD_LIMIT_BYTES: UInt64 = 0x0050_u64
pub const HSB_OFF_VRAM_PRESSURE_LEVEL: UInt64 = 0x0058_u64
pub const HSB_OFF_KMD_FENCE_COMPLETED: UInt64 = 0x00C0_u64
pub const HSB_OFF_KMD_FENCE_NODE1_COMPLETED: UInt64 = 0x00C8_u64
pub const HSB_OFF_KMD_VSYNC_SEQ: UInt64 = 0x00D0_u64
pub const HSB_OFF_KMD_ACTIVE_PRIMARY_SURFACE_ID: UInt64 = 0x00DC_u64
pub const HSB_OFF_KMD_ACTIVE_PRESENT_ID: UInt64 = 0x00E0_u64
pub const HSB_OFF_SYNC_SLOTS: UInt64 = 0x0100_u64

pub const QPC_OFF_CMD_RING_OFFSET: UInt64 = 0x008_u64
pub const QPC_OFF_CMD_RING_CAPACITY: UInt64 = 0x010_u64
pub const QPC_OFF_COMP_RING_OFFSET: UInt64 = 0x018_u64
pub const QPC_OFF_COMP_RING_CAPACITY: UInt64 = 0x020_u64
pub const QPC_OFF_CMD_HEAD: UInt64 = 0x040_u64
pub const QPC_OFF_PRODUCED_CMD_SEQ: UInt64 = 0x048_u64
pub const QPC_OFF_CMD_TAIL: UInt64 = 0x080_u64
pub const QPC_OFF_COMP_HEAD: UInt64 = 0x100_u64
pub const QPC_OFF_COMP_TAIL: UInt64 = 0x140_u64
pub const QPC_OFF_CONSUMED_COMP_SEQ: UInt64 = 0x148_u64

pub const BAH_OFF_QUEUES: UInt64 = 0x0040_u64
pub const BQC_STRIDE: UInt64 = 256_u64
pub const BQC_OFF_G2H: UInt64 = 0x00_u64
pub const BQC_OFF_H2G: UInt64 = 0x80_u64
pub const BSAC_OFF_OFFSET: UInt64 = 0x00_u64
pub const BSAC_OFF_CAPACITY: UInt64 = 0x08_u64
pub const BSAC_OFF_HEAD: UInt64 = 0x10_u64
pub const BSAC_OFF_TAIL: UInt64 = 0x40_u64

pub verified total def shm_valid_ring_capacity?(cap: UInt64) -> res: Bool
  ensures res ==> cap >= 65536_u64 && cap <= 4294967296_u64 && (cap & (cap - 1_u64)) == 0_u64
  ensures cap < 65536_u64 ==> !res
  cap >= 65536_u64 && cap <= 4294967296_u64 && (cap & (cap - 1_u64)) == 0_u64
end

pub verified total def shm_super_slab_size(coherent_heap_size: UInt64) -> res: UInt64
  ensures res == 16777216_u64 || res == 33554432_u64 || res == 134217728_u64
  if coherent_heap_size >= 536870912_u64
    134217728_u64
  elsif coherent_heap_size >= 67108864_u64
    33554432_u64
  else
    16777216_u64
  end
end

# ============================================================================
# 1. Constants, Error Codes & Windows `D3DDDICB_ESCAPE` C-ABI Struct
# ============================================================================

pub const SHM_TR_OK: Int32 = 0_i32
pub const SHM_TR_ERR_INVALID: Int32 = -1_i32
pub const SHM_TR_ERR_FULL: Int32 = -2_i32
pub const SHM_TR_ERR_TIMEOUT: Int32 = -3_i32
pub const SHM_TR_ERR_TOO_LARGE: Int32 = -4_i32
pub const SHM_TR_ERR_ESCAPE: Int32 = -5_i32
pub const SHM_TR_ERR_BAD_MAGIC: Int32 = -6_i32
pub const SHM_TR_ERR_DEVICE_LOST: Int32 = -7_i32
pub const SHM_TR_ERR_HOST_ERROR: Int32 = -8_i32

# Bounded WoW64 32-bit VA view limits (16..128 MiB sub-range so all 16 queues Q0..Q15 fit in view)
pub const WOW64_MIN_VIEW_BYTES: UInt64 = 16777216_u64   # 16 MiB
pub const WOW64_MAX_VIEW_BYTES: UInt64 = 134217728_u64  # 128 MiB

# Matches WDK `D3DDDICB_ESCAPE` (exact x64 & x86 pointer-sized layout via RawPtr).
#[repr(C)]
pub struct D3dDdiCbEscape
  h_device: RawPtr                 # HANDLE (D3DKMT_HANDLE/HANDLE)
  flags: UInt32                    # D3DDDI_ESCAPEFLAGS
  p_private_driver_data: RawPtr    # VOID*
  private_driver_data_size: UInt32 # UINT
  h_context: RawPtr                # HANDLE (optional)
end

pub struct ShmPoppedHeader
  total_len: UInt32
  opcode: UInt16
  flags: UInt16
  seq_id: UInt64
  context_id: UInt64
  payload_len: UInt32
  crc32c: UInt32
end

pub struct ShmBulkRef
  arena_offset: UInt64
  byte_len: UInt32
  epoch: UInt32
end

# ============================================================================
# 2. Formally Verified Ring, BulkArena & WoW64 Sub-Range Math Kernels
# ============================================================================

# Computes bounded WoW64 SHM map view length clamped to `[4096, min(total_shm, max_cap)]`, 4 KiB aligned.
pub verified total def wow64_clamped_view_len(
  total_shm_size: UInt64,
  requested_cap: UInt64
) -> res: UInt64
  requires total_shm_size >= 4096_u64 && (total_shm_size % 4096_u64) == 0_u64
  requires requested_cap >= 4096_u64 && requested_cap <= 134217728_u64
  ensures  res >= 4096_u64
  ensures  res <= total_shm_size
  ensures  res <= requested_cap
  ensures  (res % 4096_u64) == 0_u64

  raw = if total_shm_size < requested_cap then total_shm_size else requested_cap end
  raw - (raw % 4096_u64)
end

# Proves overflow- and underflow-free containment of `[offset .. offset + len)` inside `[0 .. total)`.
pub verified total def shm_span_in_bounds?(
  offset: UInt64,
  len: UInt64,
  total: UInt64
) -> res: Bool
  ensures res ==> (len <= total && offset <= total - len)
  ensures len > total ==> !res

  len <= total && offset <= total - len
end

# Proves exact ring packet padded length (`align_up_8(32 + payload_len)`).
pub verified total def shm_ring_padded_pkt_len(payload_len: UInt64) -> res: UInt64
  requires payload_len <= 262112_u64
  ensures  res >= 32_u64 + payload_len
  ensures  res <= 32_u64 + payload_len + 7_u64
  ensures  (res % 8_u64) == 0_u64

  raw = 32_u64 + payload_len
  rem = raw % 8_u64
  if rem == 0_u64 then raw else raw + (8_u64 - rem) end
end

# Proves exact available bytes in a monotonic SPSC ring when `head >= tail` and `head - tail <= cap`.
pub verified total def shm_ring_free_space(head: UInt64, tail: UInt64, cap: UInt64) -> res: UInt64
  requires cap >= 65536_u64 && cap <= 4294967296_u64
  requires head >= tail && head - tail <= cap
  ensures  res == cap - (head - tail)
  ensures  res <= cap

  cap - (head - tail)
end

# Proves valid 8-byte `OP_NOP_PAD` wrap sentinel bounds (`step >= 8`, 8B-aligned, within `rem` & `used`).
pub verified total def shm_ring_valid_nop_pad?(
  step: UInt64,
  rem: UInt64,
  used: UInt64
) -> res: Bool
  requires rem >= 8_u64
  ensures  res ==> (step >= 8_u64 && step <= rem && step <= used && (step % 8_u64) == 0_u64)

  step >= 8_u64 && step <= rem && step <= used && (step % 8_u64) == 0_u64
end

# Proves strictly monotonic non-zero SHM sequence allocation across value-copied transports.
pub verified total def next_monotonic_seq(shm_last: UInt64, local_next: UInt64) -> res: UInt64
  ensures res >= 1_u64
  ensures shm_last < UInt64::MAX ==> res > shm_last

  if shm_last == UInt64::MAX
    1_u64
  elsif local_next > shm_last
    local_next
  else
    shm_last + 1_u64
  end
end

# Bug G1: Adaptive QPC-bounded SHM wait backoff (prevents 15.625ms Win32 Sleep(1) stall on hot RPCs!).
pub const SHM_WAIT_STAGE_SPIN: UInt8  = 0_u8
pub const SHM_WAIT_STAGE_YIELD: UInt8 = 1_u8
pub const SHM_WAIT_STAGE_SLEEP: UInt8 = 2_u8
pub const SHM_FAST_SPIN_ITERS: UInt32 = 256_u32
pub const SHM_WAIT_BUDGET_MS: UInt64  = 2_u64

pub verified total def shm_qpc_budget_ticks(qpc_freq: UInt64, budget_ms: UInt64) -> res: UInt64
  requires budget_ms <= 1000_u64
  ensures (qpc_freq == 0_u64 || budget_ms == 0_u64 ==> res == 0_u64)

  if qpc_freq == 0_u64 || budget_ms == 0_u64
    0_u64
  else
    (qpc_freq / 1000_u64) * budget_ms
  end
end

pub verified total def shm_wait_backoff_stage(
  fast_iters: UInt32,
  elapsed_qpc: UInt64,
  budget_qpc: UInt64
) -> res: UInt8
  ensures res <= 2_u8
  ensures (fast_iters < 256_u32 ==> res == 0_u8)
  ensures (fast_iters >= 256_u32 && budget_qpc > 0_u64 && elapsed_qpc < budget_qpc ==> res == 1_u8)
  ensures (fast_iters >= 256_u32 && budget_qpc > 0_u64 && elapsed_qpc >= budget_qpc ==> res == 2_u8)

  if fast_iters < SHM_FAST_SPIN_ITERS
    SHM_WAIT_STAGE_SPIN
  else
    if budget_qpc > 0_u64
      if elapsed_qpc < budget_qpc
        SHM_WAIT_STAGE_YIELD
      else
        SHM_WAIT_STAGE_SLEEP
      end
    else
      if fast_iters < 512_u32
        SHM_WAIT_STAGE_YIELD
      else
        SHM_WAIT_STAGE_SLEEP
      end
    end
  end
end

def shm_wait_step!(
  max_spins: UInt32,
  mut fast_iters: UInt32,
  mut sleep_spins: UInt32,
  mut qpc_start: UInt64,
  mut qpc_budget: UInt64
)
  if fast_iters < SHM_FAST_SPIN_ITERS
    Cpu.spin_hint
    fast_iters += 1_u32
    if max_spins < SHM_FAST_SPIN_ITERS
      sleep_spins += 1_u32
    end
    return
  end
  if qpc_start == 0_u64 && fast_iters == SHM_FAST_SPIN_ITERS
    now0 = wheap.win_qpc_now
    if now0 != 0_u64
      qpc_start = now0
      qpc_budget = shm_qpc_budget_ticks(wheap.win_qpc_freq, SHM_WAIT_BUDGET_MS)
    end
  end
  elapsed = if qpc_start != 0_u64
    now1 = wheap.win_qpc_now
    if now1 >= qpc_start then now1 - qpc_start else qpc_budget end
  else
    0_u64
  end
  stage = shm_wait_backoff_stage(fast_iters, elapsed, qpc_budget)
  if stage == SHM_WAIT_STAGE_YIELD
    if (fast_iters & 31_u32) == 0_u32
      wheap.win_thread_yield!
    else
      Cpu.spin_hint
    end
    if fast_iters < 0xFFFF_FFFE_u32 then fast_iters += 1_u32 end
    if qpc_budget == 0_u64
      sleep_spins += 1_u32
    end
  else
    wheap.win_sleep_ms!(1_u32)
    sleep_spins += 1_u32
  end
end

# Proves BulkArena 64-byte aligned slice length and max slice invariant (`<= cap / 2 - 64`).
pub verified total def bulk_slice_aligned_len(byte_len: UInt64) -> res: UInt64
  requires byte_len > 0_u64 && byte_len <= 67108864_u64
  ensures  res >= byte_len
  ensures  res < byte_len + 64_u64
  ensures  (res % 64_u64) == 0_u64

  rem = byte_len % 64_u64
  if rem == 0_u64 then byte_len else byte_len + (64_u64 - rem) end
end

# ============================================================================
# 3. `D3DKMTEscape` / `pfnEscapeCb` Control-Plane Wrappers (`Ffi.call_system`)
# ============================================================================

# Invokes the Windows WDDM runtime `pfnEscapeCb(hAdapter, &D3DDDICB_ESCAPE)` via `__stdcall`/Win64 ABI.
pub trusted def invoke_kmd_escape!(
  pfn_escape_cb: RawPtr,
  h_adapter: RawPtr,
  h_device: RawPtr,
  h_context: RawPtr,
  data_ptr: RawPtr,
  data_size: UInt32
) -> Int32
  return SHM_TR_ERR_INVALID if Ffi.null?(pfn_escape_cb) || Ffi.null?(data_ptr) || data_size < 24_u32
  mut esc = D3dDdiCbEscape.new(
    h_device: h_device,
    flags: 0_u32,
    p_private_driver_data: data_ptr,
    private_driver_data_size: data_size,
    h_context: h_context
  )
  trusted(reason: "invoke WDDM runtime pfnEscapeCb with system calling convention") do
    Ffi.call_system[Int32](pfn_escape_cb, h_adapter, Mem.addr_of(esc))
  end
end

pub trusted def escape_query_shm_info!(
  pfn_escape_cb: RawPtr,
  h_adapter: RawPtr,
  h_device: RawPtr,
  h_context: RawPtr,
  mut out_info: wabi.HeliosKmdEscapeQueryShmInfo
) -> Int32
  out_info = wabi.HeliosKmdEscapeQueryShmInfo.create
  rc = invoke_kmd_escape!(
    pfn_escape_cb, h_adapter, h_device, h_context,
    Mem.addr_of(out_info), wabi.WDDM_ABI_ESC_QUERY_SHM_SIZE.to_u32
  )
  return rc if rc < 0_i32
  out_info.header.status
end

pub trusted def escape_map_shm_user!(
  pfn_escape_cb: RawPtr,
  h_adapter: RawPtr,
  h_device: RawPtr,
  h_context: RawPtr,
  offset_bytes: UInt64,
  length_bytes: UInt64,
  map_flags: UInt32,
  mut out_map: wabi.HeliosKmdEscapeMapShm
) -> Int32
  out_map = wabi.HeliosKmdEscapeMapShm.create_map(offset_bytes, length_bytes, map_flags)
  rc = invoke_kmd_escape!(
    pfn_escape_cb, h_adapter, h_device, h_context,
    Mem.addr_of(out_map), wabi.WDDM_ABI_ESC_MAP_SHM_SIZE.to_u32
  )
  return rc if rc < 0_i32
  out_map.header.status
end

pub trusted def escape_unmap_shm_user!(
  pfn_escape_cb: RawPtr,
  h_adapter: RawPtr,
  h_device: RawPtr,
  h_context: RawPtr,
  mapped_user_va: UInt64
) -> Int32
  mut req = wabi.HeliosKmdEscapeMapShm.create_unmap(mapped_user_va)
  rc = invoke_kmd_escape!(
    pfn_escape_cb, h_adapter, h_device, h_context,
    Mem.addr_of(req), wabi.WDDM_ABI_ESC_MAP_SHM_SIZE.to_u32
  )
  return rc if rc < 0_i32
  req.header.status
end

pub trusted def escape_lease_shm_queue!(
  pfn_escape_cb: RawPtr,
  h_adapter: RawPtr,
  h_device: RawPtr,
  h_context: RawPtr,
  queue_role: UInt32,
  mut out_lease: wabi.HeliosKmdEscapeLeaseQueue
) -> Int32
  out_lease = wabi.HeliosKmdEscapeLeaseQueue.create_lease(queue_role)
  rc = invoke_kmd_escape!(
    pfn_escape_cb, h_adapter, h_device, h_context,
    Mem.addr_of(out_lease), wabi.WDDM_ABI_ESC_LEASE_QUEUE_SIZE.to_u32
  )
  return rc if rc < 0_i32
  out_lease.header.status
end

pub trusted def escape_release_shm_queue!(
  pfn_escape_cb: RawPtr,
  h_adapter: RawPtr,
  h_device: RawPtr,
  h_context: RawPtr,
  queue_id: UInt32
) -> Int32
  mut req = wabi.HeliosKmdEscapeLeaseQueue.create_release(queue_id)
  rc = invoke_kmd_escape!(
    pfn_escape_cb, h_adapter, h_device, h_context,
    Mem.addr_of(req), wabi.WDDM_ABI_ESC_LEASE_QUEUE_SIZE.to_u32
  )
  return rc if rc < 0_i32
  req.header.status
end

pub trusted def escape_alloc_get_global_id!(
  pfn_escape_cb: RawPtr,
  h_adapter: RawPtr,
  h_device: RawPtr,
  h_context: RawPtr,
  kmt_alloc_handle: UInt32,
  mut out_resp: wabi.HeliosKmdEscapeAllocGlobalId
) -> Int32
  out_resp = wabi.HeliosKmdEscapeAllocGlobalId.create(kmt_alloc_handle)
  rc = invoke_kmd_escape!(
    pfn_escape_cb, h_adapter, h_device, h_context,
    Mem.addr_of(out_resp), wabi.WDDM_ABI_ESC_ALLOC_GLOBAL_ID_SIZE.to_u32
  )
  return rc if rc < 0_i32
  out_resp.header.status
end

pub trusted def escape_alloc_sync_slot!(
  pfn_escape_cb: RawPtr,
  h_adapter: RawPtr,
  h_device: RawPtr,
  h_context: RawPtr,
  initial_value: UInt64,
  mut out_slot: wabi.HeliosKmdEscapeSyncSlot
) -> Int32
  out_slot = wabi.HeliosKmdEscapeSyncSlot.create_alloc(initial_value)
  rc = invoke_kmd_escape!(
    pfn_escape_cb, h_adapter, h_device, h_context,
    Mem.addr_of(out_slot), wabi.WDDM_ABI_ESC_SYNC_SLOT_SIZE.to_u32
  )
  return rc if rc < 0_i32
  out_slot.header.status
end

pub trusted def escape_free_sync_slot!(
  pfn_escape_cb: RawPtr,
  h_adapter: RawPtr,
  h_device: RawPtr,
  h_context: RawPtr,
  sync_slot: UInt32
) -> Int32
  mut req = wabi.HeliosKmdEscapeSyncSlot.create_free(sync_slot)
  rc = invoke_kmd_escape!(
    pfn_escape_cb, h_adapter, h_device, h_context,
    Mem.addr_of(req), wabi.WDDM_ABI_ESC_SYNC_SLOT_SIZE.to_u32
  )
  return rc if rc < 0_i32
  req.header.status
end

# ============================================================================
# 4. Freestanding `WinShmTransport` (SPSC Ring + BulkArena + CL0-CL3 + Timeline)
# ============================================================================

pub struct WinShmTransport
  shm_base: UInt64
  shm_len: UInt64
  queue_id: UInt32
  max_inline: UInt32
  status_off: UInt64
  qt_off: UInt64
  cmd_off: UInt64
  cmd_cap: UInt64
  comp_off: UInt64
  comp_cap: UInt64
  ba_off: UInt64
  ba_sz: UInt64
  g2h_off: UInt64
  g2h_cap: UInt64
  h2g_off: UInt64
  h2g_cap: UInt64
  coh_heap_off: UInt64
  coh_heap_sz: UInt64
  slab_size: UInt64
  slab_count: UInt32
  active_features: UInt64
  context_id: UInt32
  next_seq_id: UInt64
  host_sem_id: UInt64
  next_timeline_val: UInt64
  last_submitted_val: UInt64
  kmd_sync_slot: UInt32
  rpc_lock_addr: UInt64
end

def read_shm_u32(addr: UInt64) -> UInt32
  trusted(reason: "volatile read UInt32 from validated SHM offset") do
    Mem.volatile_read_u32(wheap.fs_u64_to_ptr(addr))
  end
end

def read_shm_u64(addr: UInt64) -> UInt64
  trusted(reason: "volatile read UInt64 from validated SHM offset") do
    Mem.volatile_read_u64(wheap.fs_u64_to_ptr(addr))
  end
end

def write_shm_u32!(addr: UInt64, v: UInt32)
  trusted(reason: "volatile write UInt32 to validated SHM offset") do
    Mem.volatile_write_u32(wheap.fs_u64_to_ptr(addr), v)
  end
end

def write_shm_u16!(addr: UInt64, v: UInt16)
  trusted(reason: "volatile write UInt16 to validated SHM offset") do
    Mem.volatile_write_u16(wheap.fs_u64_to_ptr(addr), v)
  end
end

def write_shm_u64!(addr: UInt64, v: UInt64)
  trusted(reason: "volatile write UInt64 to validated SHM offset") do
    Mem.volatile_write_u64(wheap.fs_u64_to_ptr(addr), v)
  end
end

def atomic_load_shm_u32(addr: UInt64) -> UInt32
  Atomic.load_i32_acquire(addr).to_u32
end

def atomic_load_shm_u64(addr: UInt64) -> UInt64
  Atomic.load_u64_acquire(addr)
end

def atomic_store_shm_u64!(addr: UInt64, v: UInt64)
  Atomic.store_u64_release(addr, v)
end

# Writes ONLY the canonical 8-byte `OP_NOP_PAD` wrap sentinel (`[u32 pad_len, u16 0, u16 0]`),
# matching `helios-shm/src/ring.dm:515-522` with zero out-of-bounds writes past ring capacity.
def write_nop_pad_to_shm!(addr: UInt64, pad_len: UInt32)
  write_shm_u32!(addr, pad_len)
  write_shm_u16!(addr + 4_u64, SHM_OP_NOP_PAD)
  write_shm_u16!(addr + 6_u64, 0_u16)
end

def write_pkt_hdr_to_shm!(
  addr: UInt64,
  total_len: UInt32,
  opcode: UInt16,
  flags: UInt16,
  seq_id: UInt64,
  context_id: UInt64,
  payload_len: UInt32
)
  write_shm_u32!(addr, total_len)
  write_shm_u16!(addr + 4_u64, opcode)
  write_shm_u16!(addr + 6_u64, flags)
  write_shm_u64!(addr + 8_u64, seq_id)
  write_shm_u64!(addr + 16_u64, context_id)
  write_shm_u32!(addr + 24_u64, payload_len)
  write_shm_u32!(addr + 28_u64, 0_u32)
end

# Reads the trailing 24 bytes of a validated 32-byte packet header (bytes 0..8 already read once).
def read_pkt_hdr_tail_from_shm(
  addr: UInt64,
  total_len: UInt32,
  opcode: UInt16,
  flags: UInt16
) -> ShmPoppedHeader
  ShmPoppedHeader.new(
    total_len: total_len,
    opcode: opcode,
    flags: flags,
    seq_id: read_shm_u64(addr + 8_u64),
    context_id: read_shm_u64(addr + 16_u64),
    payload_len: read_shm_u32(addr + 24_u64),
    crc32c: read_shm_u32(addr + 28_u64)
  )
end

impl WinShmTransport
  # Attaches directly to an already-mapped BAR4 SHM view (from `ESC_MAP_SHM_USER` or test buffer).
  pub def from_mapped_shm(
    shm_base: UInt64,
    shm_len: UInt64,
    queue_id: UInt32
  ) -> Option[WinShmTransport]
    return None if shm_base == 0_u64 || shm_len < SHM_PAGE_SIZE * 4_u64
    return None if read_shm_u32(shm_base + SB_OFF_MAGIC) != HELIOS_SHM_MAGIC_U32
    q_count = read_shm_u32(shm_base + SB_OFF_QUEUE_COUNT)
    return None if q_count == 0_u32 || queue_id >= q_count || queue_id > 1024_u32
    status_off = read_shm_u64(shm_base + SB_OFF_STATUS_BLOCK_OFFSET)
    qt_off = read_shm_u64(shm_base + SB_OFF_QUEUE_TABLE_OFFSET)
    max_inline = read_shm_u32(shm_base + SB_OFF_MAX_INLINE_PACKET_BYTES)
    ba_off = read_shm_u64(shm_base + SB_OFF_BULK_ARENA_OFFSET)
    ba_sz = read_shm_u64(shm_base + SB_OFF_BULK_ARENA_SIZE)
    coh_off = read_shm_u64(shm_base + SB_OFF_COHERENT_HEAP_OFFSET)
    coh_sz = read_shm_u64(shm_base + SB_OFF_COHERENT_HEAP_SIZE)
    feats = atomic_load_shm_u64(shm_base + SB_OFF_ACTIVE_FEATURES)
    return None if !shm_span_in_bounds?(status_off, SHM_PAGE_SIZE, shm_len)
    q_byte_off = queue_id.to_u64 * SHM_QUEUE_PAIR_STRIDE
    return None if !shm_span_in_bounds?(qt_off, q_byte_off + SHM_QUEUE_PAIR_STRIDE, shm_len)
    ctrl_off = qt_off + q_byte_off
    cmd_off = read_shm_u64(shm_base + ctrl_off + QPC_OFF_CMD_RING_OFFSET)
    cmd_cap = read_shm_u64(shm_base + ctrl_off + QPC_OFF_CMD_RING_CAPACITY)
    comp_off = read_shm_u64(shm_base + ctrl_off + QPC_OFF_COMP_RING_OFFSET)
    comp_cap = read_shm_u64(shm_base + ctrl_off + QPC_OFF_COMP_RING_CAPACITY)
    return None if !shm_valid_ring_capacity?(cmd_cap) || !shm_valid_ring_capacity?(comp_cap)
    return None if !shm_span_in_bounds?(cmd_off, cmd_cap, shm_len) || !shm_span_in_bounds?(comp_off, comp_cap, shm_len)
    # Overflow/underflow-safe BulkArena bounds check (critical for WoW64 sub-range maps where shm_len < ba_sz)
    mut eff_ba_sz: UInt64 = 0_u64
    mut g2h_off: UInt64 = 0_u64
    mut g2h_cap: UInt64 = 0_u64
    mut h2g_off: UInt64 = 0_u64
    mut h2g_cap: UInt64 = 0_u64
    bq_rel = BAH_OFF_QUEUES + queue_id.to_u64 * BQC_STRIDE
    if ba_sz >= SHM_BULK_ARENA_HEADER_SIZE &&
       shm_span_in_bounds?(ba_off, SHM_BULK_ARENA_HEADER_SIZE, shm_len) &&
       shm_span_in_bounds?(bq_rel, BQC_STRIDE, SHM_BULK_ARENA_HEADER_SIZE)
      bq_off = ba_off + bq_rel
      if shm_span_in_bounds?(bq_off, BQC_STRIDE, shm_len)
        raw_g2h_off = read_shm_u64(shm_base + bq_off + BQC_OFF_G2H + BSAC_OFF_OFFSET)
        raw_g2h_cap = read_shm_u64(shm_base + bq_off + BQC_OFF_G2H + BSAC_OFF_CAPACITY)
        raw_h2g_off = read_shm_u64(shm_base + bq_off + BQC_OFF_H2G + BSAC_OFF_OFFSET)
        raw_h2g_cap = read_shm_u64(shm_base + bq_off + BQC_OFF_H2G + BSAC_OFF_CAPACITY)
        if raw_g2h_cap >= SHM_BULK_MIN_SUB_ARENA_SIZE && shm_span_in_bounds?(raw_g2h_off, raw_g2h_cap, shm_len)
          g2h_off = raw_g2h_off
          g2h_cap = raw_g2h_cap
        end
        if raw_h2g_cap >= SHM_BULK_MIN_SUB_ARENA_SIZE && shm_span_in_bounds?(raw_h2g_off, raw_h2g_cap, shm_len)
          h2g_off = raw_h2g_off
          h2g_cap = raw_h2g_cap
        end
        if g2h_cap > 0_u64 || h2g_cap > 0_u64
          eff_ba_sz = ba_sz
        end
      end
    end
    slab_sz = shm_super_slab_size(coh_sz)
    slab_cnt = (coh_sz / slab_sz).to_u32
    Some(WinShmTransport.new(
      shm_base: shm_base, shm_len: shm_len, queue_id: queue_id, max_inline: max_inline,
      status_off: status_off, qt_off: qt_off, cmd_off: cmd_off, cmd_cap: cmd_cap,
      comp_off: comp_off, comp_cap: comp_cap, ba_off: ba_off, ba_sz: eff_ba_sz,
      g2h_off: g2h_off, g2h_cap: g2h_cap, h2g_off: h2g_off, h2g_cap: h2g_cap,
      coh_heap_off: coh_off, coh_heap_sz: coh_sz, slab_size: slab_sz, slab_count: slab_cnt,
      active_features: feats, context_id: 0_u32, next_seq_id: 1_u64,
      host_sem_id: 0_u64, next_timeline_val: 1_u64, last_submitted_val: 0_u64,
      kmd_sync_slot: wabi.DMA_SYNC_SLOT_NONE, rpc_lock_addr: 0_u64
    ))
  end

  # Returns a zero-initialized detached `WinShmTransport` placeholder.
  pub def empty -> WinShmTransport
    WinShmTransport.new(
      shm_base: 0_u64, shm_len: 0_u64, queue_id: 0_u32, max_inline: 4096_u32,
      status_off: 0_u64, qt_off: 0_u64, cmd_off: 0_u64, cmd_cap: 0_u64,
      comp_off: 0_u64, comp_cap: 0_u64, ba_off: 0_u64, ba_sz: 0_u64,
      g2h_off: 0_u64, g2h_cap: 0_u64, h2g_off: 0_u64, h2g_cap: 0_u64,
      coh_heap_off: 0_u64, coh_heap_sz: 0_u64, slab_size: 0_u64, slab_count: 0_u32,
      active_features: 0_u64, context_id: 0_u32, next_seq_id: 1_u64,
      host_sem_id: 0_u64, next_timeline_val: 1_u64, last_submitted_val: 0_u64,
      kmd_sync_slot: wabi.DMA_SYNC_SLOT_NONE, rpc_lock_addr: 0_u64
    )
  end

  # Full Windows WDDM UMD attach via `ESC_QUERY_SHM_INFO` -> `ESC_LEASE_SHM_QUEUE` -> `ESC_MAP_SHM_USER`.
  pub trusted def attach_via_escape!(
    pfn_escape_cb: RawPtr,
    h_adapter: RawPtr,
    h_device: RawPtr,
    h_context: RawPtr,
    wow64_subrange_cap: UInt64
  ) -> Option[WinShmTransport]
    mut info = wabi.HeliosKmdEscapeQueryShmInfo.create
    return None if escape_query_shm_info!(pfn_escape_cb, h_adapter, h_device, h_context, mut info) < 0_i32
    return None if info.total_shm_size < SHM_PAGE_SIZE * 4_u64
    mut lease = wabi.HeliosKmdEscapeLeaseQueue.create_lease(SHM_QUEUE_ROLE_GENERAL)
    return None if escape_lease_shm_queue!(pfn_escape_cb, h_adapter, h_device, h_context, SHM_QUEUE_ROLE_GENERAL, mut lease) < 0_i32
    aligned_total = info.total_shm_size - (info.total_shm_size % SHM_PAGE_SIZE)
    req_wow64 = (wow64_subrange_cap >= SHM_PAGE_SIZE && wow64_subrange_cap <= WOW64_MAX_VIEW_BYTES) || Mem.size_of[RawPtr]() == 4_u64
    eff_cap = if wow64_subrange_cap >= SHM_PAGE_SIZE && wow64_subrange_cap <= WOW64_MAX_VIEW_BYTES
      wow64_subrange_cap
    else
      WOW64_MAX_VIEW_BYTES
    end
    map_len = if req_wow64
      wow64_clamped_view_len(aligned_total, eff_cap)
    else
      aligned_total
    end
    map_flags = if req_wow64 || map_len < info.total_shm_size then wabi.MAP_SHM_FLAG_WOW64_SUBRANGE else 0_u32 end
    mut map_resp = wabi.HeliosKmdEscapeMapShm.create_map(0_u64, map_len, map_flags)
    if escape_map_shm_user!(pfn_escape_cb, h_adapter, h_device, h_context, 0_u64, map_len, map_flags, mut map_resp) < 0_i32
      _ = escape_release_shm_queue!(pfn_escape_cb, h_adapter, h_device, h_context, lease.queue_id)
      return None
    end
    match WinShmTransport.from_mapped_shm(map_resp.mapped_user_va, map_len, lease.queue_id)
      when Some(tr) then Some(tr)
      when None
        _ = escape_unmap_shm_user!(pfn_escape_cb, h_adapter, h_device, h_context, map_resp.mapped_user_va)
        _ = escape_release_shm_queue!(pfn_escape_cb, h_adapter, h_device, h_context, lease.queue_id)
        None
    end
  end

  pub trusted def detach_via_escape!(pfn_escape_cb: RawPtr, h_adapter: RawPtr, h_device: RawPtr, h_context: RawPtr)
    if @shm_base != 0_u64
      _ = escape_unmap_shm_user!(pfn_escape_cb, h_adapter, h_device, h_context, @shm_base)
      _ = escape_release_shm_queue!(pfn_escape_cb, h_adapter, h_device, h_context, @queue_id)
      @shm_base = 0_u64
      @shm_len = 0_u64
    end
  end

  pub def ctrl_addr -> UInt64 = @shm_base + @qt_off + @queue_id.to_u64 * SHM_QUEUE_PAIR_STRIDE
  pub def status_addr -> UInt64 = @shm_base + @status_off
  pub def rpc_lock_addr -> UInt64 = @rpc_lock_addr
  pub def set_rpc_lock_addr!(addr: UInt64)
    @rpc_lock_addr = addr
  end

  # Acquires optional per-device 32-bit atomic TTAS spinlock (free-threaded ID3D11/ID3D12 safety).
  pub def acquire_rpc_lock!
    return if @rpc_lock_addr == 0_u64
    mut fast_iters: UInt32 = 0_u32
    mut sleep_spins: UInt32 = 0_u32
    mut qpc_start: UInt64 = 0_u64
    mut qpc_budget: UInt64 = 0_u64
    while !Atomic.cas_i32(@rpc_lock_addr, 0_i32, 1_i32)
      while Atomic.load_i32_relaxed(@rpc_lock_addr) != 0_i32
        shm_wait_step!(0xFFFF_FFFF_u32, mut fast_iters, mut sleep_spins, mut qpc_start, mut qpc_budget)
      end
    end
  end

  # Releases optional per-device 32-bit atomic spinlock with release memory ordering.
  pub def release_rpc_lock!
    return if @rpc_lock_addr == 0_u64
    Atomic.store_i32_release(@rpc_lock_addr, 0_i32)
  end

  pub def alloc_seq_id! -> UInt64
    s = @next_seq_id
    @next_seq_id += 1_u64
    s
  end

  # Allocates a collision-free monotonic seq_id under `rpc_lock` even across value-copied transports.
  def alloc_seq_id_locked! -> UInt64
    if @rpc_lock_addr != 0_u64
      shm_last = atomic_load_shm_u64(ctrl_addr + QPC_OFF_PRODUCED_CMD_SEQ)
      s = next_monotonic_seq(shm_last, @next_seq_id)
      @next_seq_id = if s == UInt64::MAX then 1_u64 else s + 1_u64 end
      s
    else
      alloc_seq_id!
    end
  end
  pub def set_context_id!(ctx_id: UInt32)
    @context_id = ctx_id
  end
  pub def set_timeline_sem!(host_sem_id: UInt64, kmd_sync_slot: UInt32)
    @host_sem_id = host_sem_id
    @kmd_sync_slot = kmd_sync_slot
  end

  # Advances and returns the next monotonic dual-queue timeline milestone value.
  pub def next_timeline_milestone! -> UInt64
    v = @next_timeline_val
    @next_timeline_val += 1_u64
    @last_submitted_val = v
    v
  end

  # Stamps the 48-byte `HeliosDmaPrivateData` token passed to `pfnSubmitCommandCb`/`pfnPresentCb`.
  pub def build_dma_sync_token(
    opcode: UInt32,
    flags: UInt32,
    global_surf_id: UInt64,
    sync_slot: UInt32
  ) -> wabi.HeliosDmaPrivateData
    eff_slot = if sync_slot == wabi.DMA_SYNC_SLOT_NONE then @kmd_sync_slot else sync_slot end
    eff_flags = if @host_sem_id != 0_u64 && @last_submitted_val > 0_u64
      flags | wabi.DMA_FLAG_WAIT_SEM
    else
      flags
    end
    wabi.HeliosDmaPrivateData.create(
      opcode, eff_flags, @host_sem_id, @last_submitted_val, global_surf_id, eff_slot, @context_id
    )
  end

  # Lock-free SPSC CmdRing push with automatic `OP_NOP_PAD` wrap-around linearization.
  pub trusted def cmd_ring_try_push!(
    opcode: UInt16,
    flags: UInt16,
    seq_id: UInt64,
    context_id: UInt64,
    payload_ptr: RawPtr,
    payload_len: UInt64
  ) -> Int32
    inline_cap = if @max_inline > 32_u32 then @max_inline.to_u64 - 32_u64 else 0_u64 end
    return SHM_TR_ERR_TOO_LARGE if payload_len > inline_cap || payload_len > 262112_u64
    padded = shm_ring_padded_pkt_len(payload_len)
    ctrl = ctrl_addr
    head = atomic_load_shm_u64(ctrl + QPC_OFF_CMD_HEAD)
    tail = atomic_load_shm_u64(ctrl + QPC_OFF_CMD_TAIL)
    return SHM_TR_ERR_INVALID if head < tail || head - tail > @cmd_cap
    head_mod = head % @cmd_cap
    tail_space = @cmd_cap - head_mod
    return SHM_TR_ERR_INVALID if (head_mod & 7_u64) != 0_u64 || tail_space < 8_u64
    free_sp = shm_ring_free_space(head, tail, @cmd_cap)
    ring_base = @shm_base + @cmd_off
    if padded <= tail_space
      return SHM_TR_ERR_FULL if padded > free_sp
      pkt_addr = ring_base + head_mod
      write_pkt_hdr_to_shm!(pkt_addr, padded.to_u32, opcode, flags, seq_id, context_id, payload_len.to_u32)
      if payload_len > 0_u64 && !Ffi.null?(payload_ptr)
        trusted(reason: "copy inline CmdRing packet payload into SHM ring") do
          wheap.fs_copy_bytes!(wheap.fs_u64_to_ptr(pkt_addr + 32_u64), payload_ptr, payload_len)
        end
      end
      atomic_store_shm_u64!(ctrl + QPC_OFF_PRODUCED_CMD_SEQ, seq_id)
      atomic_store_shm_u64!(ctrl + QPC_OFF_CMD_HEAD, head + padded)
      SHM_TR_OK
    else
      need = tail_space + padded
      return SHM_TR_ERR_FULL if need > free_sp
      # Write ONLY the 8-byte OP_NOP_PAD sentinel [u32 tail_space, u16 0, u16 0] before wrapping
      write_nop_pad_to_shm!(ring_base + head_mod, tail_space.to_u32)
      write_pkt_hdr_to_shm!(ring_base, padded.to_u32, opcode, flags, seq_id, context_id, payload_len.to_u32)
      if payload_len > 0_u64 && !Ffi.null?(payload_ptr)
        trusted(reason: "copy wrapped CmdRing packet payload at ring offset 0") do
          wheap.fs_copy_bytes!(wheap.fs_u64_to_ptr(ring_base + 32_u64), payload_ptr, payload_len)
        end
      end
      atomic_store_shm_u64!(ctrl + QPC_OFF_PRODUCED_CMD_SEQ, seq_id)
      atomic_store_shm_u64!(ctrl + QPC_OFF_CMD_HEAD, head + need)
      SHM_TR_OK
    end
  end

  pub trusted def cmd_ring_push_blocking!(
    opcode: UInt16,
    flags: UInt16,
    seq_id: UInt64,
    context_id: UInt64,
    payload_ptr: RawPtr,
    payload_len: UInt64,
    max_spins: UInt32
  ) -> Int32
    mut fast_iters: UInt32 = 0_u32
    mut sleep_spins: UInt32 = 0_u32
    mut qpc_start: UInt64 = 0_u64
    mut qpc_budget: UInt64 = 0_u64
    while sleep_spins <= max_spins
      rc = cmd_ring_try_push!(opcode, flags, seq_id, context_id, payload_ptr, payload_len)
      return rc if rc != SHM_TR_ERR_FULL
      shm_wait_step!(max_spins, mut fast_iters, mut sleep_spins, mut qpc_start, mut qpc_budget)
    end
    SHM_TR_ERR_TIMEOUT
  end

  # Lock-free SPSC CompRing pop (skips 8-byte `OP_NOP_PAD`, copies payload into caller's `out_buf_ptr`).
  pub trusted def comp_ring_try_pop!(
    out_buf_ptr: RawPtr,
    out_buf_cap: UInt64
  ) -> Option[ShmPoppedHeader]
    ctrl = ctrl_addr
    ring_base = @shm_base + @comp_off
    mut tail = atomic_load_shm_u64(ctrl + QPC_OFF_COMP_TAIL)
    head = atomic_load_shm_u64(ctrl + QPC_OFF_COMP_HEAD)
    return None if head <= tail || head - tail > @comp_cap
    while tail < head
      used = head - tail
      tail_mod = tail % @comp_cap
      rem = @comp_cap - tail_mod
      return None if (tail_mod & 7_u64) != 0_u64 || rem < 8_u64
      # Read ONLY the 8-byte prefix [u32 total_len, u16 opcode, u16 flags] first so
      # 8/16/24-byte `OP_NOP_PAD` sentinels at `comp_cap - {8,16,24}` never read OOB.
      pkt_addr = ring_base + tail_mod
      step = read_shm_u32(pkt_addr).to_u64
      op_fl = read_shm_u32(pkt_addr + 4_u64)
      opcode = (op_fl & 0xFFFF_u32).to_u16
      flags = ((op_fl >> 16_u32) & 0xFFFF_u32).to_u16
      if opcode == SHM_OP_NOP_PAD
        return None if flags != 0_u16 || !shm_ring_valid_nop_pad?(step, rem, used)
        tail += step
        atomic_store_shm_u64!(ctrl + QPC_OFF_COMP_TAIL, tail)
        next
      end
      return None if step < 32_u64 || (step & 7_u64) != 0_u64 || step > used || step > rem
      hdr = read_pkt_hdr_tail_from_shm(pkt_addr, step.to_u32, opcode, flags)
      plen = hdr.payload_len.to_u64
      if plen > 0_u64 && !Ffi.null?(out_buf_ptr)
        n = if plen <= out_buf_cap then plen else out_buf_cap end
        if n > 0_u64 && 32_u64 + n <= step
          trusted(reason: "copy CompRing reply payload into caller scratch buffer") do
            wheap.fs_copy_bytes!(out_buf_ptr, wheap.fs_u64_to_ptr(pkt_addr + 32_u64), n)
          end
        end
      end
      tail += step
      atomic_store_shm_u64!(ctrl + QPC_OFF_CONSUMED_COMP_SEQ, hdr.seq_id)
      atomic_store_shm_u64!(ctrl + QPC_OFF_COMP_TAIL, tail)
      return Some(hdr)
    end
    None
  end

  # Single-copy BulkArena G2H write (`hdr` + `body`) returning 16B `ShmBulkRef`.
  pub trusted def bulk_g2h_write_2part!(
    hdr_ptr: RawPtr,
    hdr_len: UInt64,
    body_ptr: RawPtr,
    body_len: UInt64
  ) -> Option[ShmBulkRef]
    total_len = hdr_len + body_len
    return None if total_len == 0_u64 || @ba_sz == 0_u64 || @g2h_cap < SHM_BULK_MIN_SUB_ARENA_SIZE
    max_slice = @g2h_cap / 2_u64 - 64_u64
    return None if total_len > max_slice || total_len > 67108864_u64
    aligned = bulk_slice_aligned_len(total_len)
    g2h_ctrl = @shm_base + @ba_off + BAH_OFF_QUEUES + @queue_id.to_u64 * BQC_STRIDE + BQC_OFF_G2H
    head = atomic_load_shm_u64(g2h_ctrl + BSAC_OFF_HEAD)
    tail = atomic_load_shm_u64(g2h_ctrl + BSAC_OFF_TAIL)
    return None if head < tail || head - tail > @g2h_cap
    head_mod = head % @g2h_cap
    tail_space = @g2h_cap - head_mod
    free_sp = @g2h_cap - (head - tail)
    slice_head = if aligned <= tail_space then head else head + tail_space end
    need = (slice_head - head) + aligned
    return None if need > free_sp
    slice_mod = slice_head % @g2h_cap
    dst_addr = @shm_base + @g2h_off + slice_mod
    if hdr_len > 0_u64 && !Ffi.null?(hdr_ptr)
      trusted(reason: "copy BulkArena G2H header prefix directly into SHM sub-arena") do
        wheap.fs_copy_bytes!(wheap.fs_u64_to_ptr(dst_addr), hdr_ptr, hdr_len)
      end
    end
    if body_len > 0_u64 && !Ffi.null?(body_ptr)
      trusted(reason: "copy BulkArena G2H payload directly into SHM sub-arena") do
        wheap.fs_copy_bytes!(wheap.fs_u64_to_ptr(dst_addr + hdr_len), body_ptr, body_len)
      end
    end
    atomic_store_shm_u64!(g2h_ctrl + BSAC_OFF_HEAD, slice_head + aligned)
    Some(ShmBulkRef.new(
      arena_offset: slice_mod,
      byte_len: total_len.to_u32,
      epoch: (slice_head / @g2h_cap).to_u32
    ))
  end

  pub trusted def bulk_g2h_write!(data_ptr: RawPtr, data_len: UInt64) -> Option[ShmBulkRef]
    bulk_g2h_write_2part!(data_ptr, data_len, Ffi.null, 0_u64)
  end

  # Consumes a host H2G BulkArena slice referenced by `bref`, copies into `dst_ptr`, and advances H2G tail.
  pub trusted def bulk_h2g_read_into!(bref: ShmBulkRef, dst_ptr: RawPtr, dst_cap: UInt64) -> Int32
    len = bref.byte_len.to_u64
    return SHM_TR_ERR_INVALID if len == 0_u64 || len > 67108864_u64 || @ba_sz == 0_u64 || @h2g_cap < SHM_BULK_MIN_SUB_ARENA_SIZE
    return SHM_TR_ERR_INVALID if bref.arena_offset >= @h2g_cap || len > @h2g_cap - bref.arena_offset
    h2g_ctrl = @shm_base + @ba_off + BAH_OFF_QUEUES + @queue_id.to_u64 * BQC_STRIDE + BQC_OFF_H2G
    tail = atomic_load_shm_u64(h2g_ctrl + BSAC_OFF_TAIL)
    head = atomic_load_shm_u64(h2g_ctrl + BSAC_OFF_HEAD)
    return SHM_TR_ERR_INVALID if head < tail || head - tail > @h2g_cap
    n = if len <= dst_cap then len else dst_cap end
    if n > 0_u64 && !Ffi.null?(dst_ptr)
      trusted(reason: "copy H2G BulkArena slice into caller buffer") do
        wheap.fs_copy_bytes!(dst_ptr, wheap.fs_u64_to_ptr(@shm_base + @h2g_off + bref.arena_offset), n)
      end
    end
    aligned = bulk_slice_aligned_len(len)
    tail_mod = tail % @h2g_cap
    new_tail = if bref.arena_offset >= tail_mod
      tail + (bref.arena_offset - tail_mod) + aligned
    else
      tail + (@h2g_cap - tail_mod) + bref.arena_offset + aligned
    end
    clamped_tail = if new_tail <= head then new_tail else head end
    atomic_store_shm_u64!(h2g_ctrl + BSAC_OFF_TAIL, clamped_tail)
    SHM_TR_OK
  end

  # Sends an async (fire-and-forget) command (inner unlocked body; callers use `send_async!`).
  trusted def send_async_unlocked!(opcode: UInt16, ctx_id: UInt64, req_ptr: RawPtr, req_len: UInt64) -> Int32
    seq = alloc_seq_id_locked!
    inline_cap = if @max_inline > 32_u32 then @max_inline.to_u64 - 32_u64 else 0_u64 end
    if req_len <= inline_cap
      return cmd_ring_push_blocking!(opcode, 0_u16, seq, ctx_id, req_ptr, req_len, 4096_u32)
    end
    bref = match bulk_g2h_write!(req_ptr, req_len)
      when Some(r) then r
      when None    then return SHM_TR_ERR_TOO_LARGE
    end
    mut ref_buf: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    b0 = endian.write_le_u64(bref.arena_offset)
    b1 = endian.write_le_u32(bref.byte_len)
    b2 = endian.write_le_u32(bref.epoch)
    for i in 0...8
      ref_buf[i] = b0[i]
    end
    for i in 0...4
      ref_buf[8 + i] = b1[i]
      ref_buf[12 + i] = b2[i]
    end
    cmd_ring_push_blocking!(opcode, SHM_FLAG_BULK_REF, seq, ctx_id, Mem.addr_of(ref_buf), 16_u64, 4096_u32)
  end

  # Sends an async (fire-and-forget) command, serialized by `rpc_lock_addr` when configured.
  pub trusted def send_async!(opcode: UInt16, ctx_id: UInt64, req_ptr: RawPtr, req_len: UInt64) -> Int32
    acquire_rpc_lock!
    rc = send_async_unlocked!(opcode, ctx_id, req_ptr, req_len)
    release_rpc_lock!
    rc
  end

  # Inner unlocked synchronous RPC body (guaranteed lock release via `call_rpc_sync!`).
  trusted def call_rpc_sync_unlocked!(
    opcode: UInt16,
    ctx_id: UInt64,
    req_ptr: RawPtr,
    req_len: UInt64,
    resp_buf_ptr: RawPtr,
    resp_buf_cap: UInt64,
    max_spins: UInt32,
    mut out_resp_len: UInt64
  ) -> Int32
    seq = alloc_seq_id_locked!
    inline_cap = if @max_inline > 32_u32 then @max_inline.to_u64 - 32_u64 else 0_u64 end
    push_rc = if req_len <= inline_cap
      cmd_ring_push_blocking!(opcode, SHM_FLAG_SYNC_REPLY, seq, ctx_id, req_ptr, req_len, max_spins)
    else
      bref = match bulk_g2h_write!(req_ptr, req_len)
        when Some(r) then r
        when None    then return SHM_TR_ERR_TOO_LARGE
      end
      mut ref_buf: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
      b0 = endian.write_le_u64(bref.arena_offset)
      b1 = endian.write_le_u32(bref.byte_len)
      b2 = endian.write_le_u32(bref.epoch)
      for i in 0...8
        ref_buf[i] = b0[i]
      end
      for i in 0...4
        ref_buf[8 + i] = b1[i]
        ref_buf[12 + i] = b2[i]
      end
      cmd_ring_push_blocking!(opcode, SHM_FLAG_SYNC_REPLY | SHM_FLAG_BULK_REF, seq, ctx_id, Mem.addr_of(ref_buf), 16_u64, max_spins)
    end
    return push_rc if push_rc != SHM_TR_OK
    mut fast_iters: UInt32 = 0_u32
    mut sleep_spins: UInt32 = 0_u32
    mut qpc_start: UInt64 = 0_u64
    mut qpc_budget: UInt64 = 0_u64
    while sleep_spins <= max_spins
      match comp_ring_try_pop!(resp_buf_ptr, resp_buf_cap)
        when Some(hdr)
          if (hdr.flags & SHM_FLAG_ASYNC_EVENT) == 0_u16 && hdr.seq_id == seq
            if (hdr.flags & SHM_FLAG_BULK_REF) != 0_u16 && hdr.payload_len == 16_u32 && !Ffi.null?(resp_buf_ptr) && resp_buf_cap >= 16_u64
              rb_addr = wheap.fs_ptr_to_u64(resp_buf_ptr)
              bref = ShmBulkRef.new(
                arena_offset: read_shm_u64(rb_addr),
                byte_len: read_shm_u32(rb_addr + 8_u64),
                epoch: read_shm_u32(rb_addr + 12_u64)
              )
              rc = bulk_h2g_read_into!(bref, resp_buf_ptr, resp_buf_cap)
              return rc if rc != SHM_TR_OK
              out_resp_len = if bref.byte_len.to_u64 <= resp_buf_cap then bref.byte_len.to_u64 else resp_buf_cap end
            else
              out_resp_len = if hdr.payload_len.to_u64 <= resp_buf_cap then hdr.payload_len.to_u64 else resp_buf_cap end
            end
            return SHM_TR_ERR_HOST_ERROR if (hdr.flags & SHM_FLAG_ERROR) != 0_u16
            return SHM_TR_OK
          end
        when None
          shm_wait_step!(max_spins, mut fast_iters, mut sleep_spins, mut qpc_start, mut qpc_budget)
      end
    end
    SHM_TR_ERR_TIMEOUT
  end

  # Sends a synchronous RPC and polls CompRing until matching `seq_id` arrives, serialized by `rpc_lock_addr`.
  pub trusted def call_rpc_sync!(
    opcode: UInt16,
    ctx_id: UInt64,
    req_ptr: RawPtr,
    req_len: UInt64,
    resp_buf_ptr: RawPtr,
    resp_buf_cap: UInt64,
    max_spins: UInt32,
    mut out_resp_len: UInt64
  ) -> Int32
    acquire_rpc_lock!
    rc = call_rpc_sync_unlocked!(opcode, ctx_id, req_ptr, req_len, resp_buf_ptr, resp_buf_cap, max_spins, mut out_resp_len)
    release_rpc_lock!
    rc
  end

  # Lock-free 2-part SPSC CmdRing push (`hdr` + `body`) with automatic `OP_NOP_PAD` wrap-around.
  pub trusted def cmd_ring_try_push_2part!(
    opcode: UInt16,
    flags: UInt16,
    seq_id: UInt64,
    context_id: UInt64,
    hdr_ptr: RawPtr,
    hdr_len: UInt64,
    body_ptr: RawPtr,
    body_len: UInt64
  ) -> Int32
    return SHM_TR_ERR_TOO_LARGE if hdr_len > 262112_u64 || body_len > 262112_u64 - hdr_len
    payload_len = hdr_len + body_len
    inline_cap = if @max_inline > 32_u32 then @max_inline.to_u64 - 32_u64 else 0_u64 end
    return SHM_TR_ERR_TOO_LARGE if payload_len > inline_cap
    padded = shm_ring_padded_pkt_len(payload_len)
    ctrl = ctrl_addr
    head = atomic_load_shm_u64(ctrl + QPC_OFF_CMD_HEAD)
    tail = atomic_load_shm_u64(ctrl + QPC_OFF_CMD_TAIL)
    return SHM_TR_ERR_INVALID if head < tail || head - tail > @cmd_cap
    head_mod = head % @cmd_cap
    tail_space = @cmd_cap - head_mod
    return SHM_TR_ERR_INVALID if (head_mod & 7_u64) != 0_u64 || tail_space < 8_u64
    free_sp = shm_ring_free_space(head, tail, @cmd_cap)
    ring_base = @shm_base + @cmd_off
    mut dst_pkt = ring_base + head_mod
    mut advance = padded
    if padded > tail_space
      need = tail_space + padded
      return SHM_TR_ERR_FULL if need > free_sp
      write_nop_pad_to_shm!(ring_base + head_mod, tail_space.to_u32)
      dst_pkt = ring_base
      advance = need
    else
      return SHM_TR_ERR_FULL if padded > free_sp
    end
    write_pkt_hdr_to_shm!(dst_pkt, padded.to_u32, opcode, flags, seq_id, context_id, payload_len.to_u32)
    if hdr_len > 0_u64 && !Ffi.null?(hdr_ptr)
      trusted(reason: "copy 2-part inline CmdRing header prefix into SHM ring") do
        wheap.fs_copy_bytes!(wheap.fs_u64_to_ptr(dst_pkt + 32_u64), hdr_ptr, hdr_len)
      end
    end
    if body_len > 0_u64 && !Ffi.null?(body_ptr)
      trusted(reason: "copy 2-part inline CmdRing body into SHM ring") do
        wheap.fs_copy_bytes!(wheap.fs_u64_to_ptr(dst_pkt + 32_u64 + hdr_len), body_ptr, body_len)
      end
    end
    atomic_store_shm_u64!(ctrl + QPC_OFF_PRODUCED_CMD_SEQ, seq_id)
    atomic_store_shm_u64!(ctrl + QPC_OFF_CMD_HEAD, head + advance)
    SHM_TR_OK
  end

  pub trusted def cmd_ring_push_2part_blocking!(
    opcode: UInt16,
    flags: UInt16,
    seq_id: UInt64,
    context_id: UInt64,
    hdr_ptr: RawPtr,
    hdr_len: UInt64,
    body_ptr: RawPtr,
    body_len: UInt64,
    max_spins: UInt32
  ) -> Int32
    mut fast_iters: UInt32 = 0_u32
    mut sleep_spins: UInt32 = 0_u32
    mut qpc_start: UInt64 = 0_u64
    mut qpc_budget: UInt64 = 0_u64
    while sleep_spins <= max_spins
      rc = cmd_ring_try_push_2part!(opcode, flags, seq_id, context_id, hdr_ptr, hdr_len, body_ptr, body_len)
      return rc if rc != SHM_TR_ERR_FULL
      shm_wait_step!(max_spins, mut fast_iters, mut sleep_spins, mut qpc_start, mut qpc_budget)
    end
    SHM_TR_ERR_TIMEOUT
  end

  # Inner unlocked 2-part synchronous RPC body (guaranteed lock release via `call_rpc_sync_2part!`).
  trusted def call_rpc_sync_2part_unlocked!(
    opcode: UInt16,
    ctx_id: UInt64,
    hdr_ptr: RawPtr,
    hdr_len: UInt64,
    body_ptr: RawPtr,
    body_len: UInt64,
    resp_buf_ptr: RawPtr,
    resp_buf_cap: UInt64,
    max_spins: UInt32,
    mut out_resp_len: UInt64
  ) -> Int32
    seq = alloc_seq_id_locked!
    inline_cap = if @max_inline > 32_u32 then @max_inline.to_u64 - 32_u64 else 0_u64 end
    push_rc = if hdr_len <= inline_cap && body_len <= inline_cap - hdr_len
      cmd_ring_push_2part_blocking!(opcode, SHM_FLAG_SYNC_REPLY, seq, ctx_id, hdr_ptr, hdr_len, body_ptr, body_len, max_spins)
    else
      bref = match bulk_g2h_write_2part!(hdr_ptr, hdr_len, body_ptr, body_len)
        when Some(r) then r
        when None    then return SHM_TR_ERR_TOO_LARGE
      end
      mut ref_buf: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
      b0 = endian.write_le_u64(bref.arena_offset)
      b1 = endian.write_le_u32(bref.byte_len)
      b2 = endian.write_le_u32(bref.epoch)
      for i in 0...8
        ref_buf[i] = b0[i]
      end
      for i in 0...4
        ref_buf[8 + i] = b1[i]
        ref_buf[12 + i] = b2[i]
      end
      cmd_ring_push_blocking!(opcode, SHM_FLAG_SYNC_REPLY | SHM_FLAG_BULK_REF, seq, ctx_id, Mem.addr_of(ref_buf), 16_u64, max_spins)
    end
    return push_rc if push_rc != SHM_TR_OK
    mut fast_iters: UInt32 = 0_u32
    mut sleep_spins: UInt32 = 0_u32
    mut qpc_start: UInt64 = 0_u64
    mut qpc_budget: UInt64 = 0_u64
    while sleep_spins <= max_spins
      match comp_ring_try_pop!(resp_buf_ptr, resp_buf_cap)
        when Some(hdr)
          if (hdr.flags & SHM_FLAG_ASYNC_EVENT) == 0_u16 && hdr.seq_id == seq
            if (hdr.flags & SHM_FLAG_BULK_REF) != 0_u16 && hdr.payload_len == 16_u32 && !Ffi.null?(resp_buf_ptr) && resp_buf_cap >= 16_u64
              rb_addr = wheap.fs_ptr_to_u64(resp_buf_ptr)
              bref = ShmBulkRef.new(
                arena_offset: read_shm_u64(rb_addr),
                byte_len: read_shm_u32(rb_addr + 8_u64),
                epoch: read_shm_u32(rb_addr + 12_u64)
              )
              rc = bulk_h2g_read_into!(bref, resp_buf_ptr, resp_buf_cap)
              return rc if rc != SHM_TR_OK
              out_resp_len = if bref.byte_len.to_u64 <= resp_buf_cap then bref.byte_len.to_u64 else resp_buf_cap end
            else
              out_resp_len = if hdr.payload_len.to_u64 <= resp_buf_cap then hdr.payload_len.to_u64 else resp_buf_cap end
            end
            return SHM_TR_ERR_HOST_ERROR if (hdr.flags & SHM_FLAG_ERROR) != 0_u16
            return SHM_TR_OK
          end
        when None
          shm_wait_step!(max_spins, mut fast_iters, mut sleep_spins, mut qpc_start, mut qpc_budget)
      end
    end
    SHM_TR_ERR_TIMEOUT
  end

  # Sends a 2-part (`hdr` + `body`) synchronous RPC with single-copy G2H/H2G BulkArena spill, serialized by `rpc_lock_addr`.
  pub trusted def call_rpc_sync_2part!(
    opcode: UInt16,
    ctx_id: UInt64,
    hdr_ptr: RawPtr,
    hdr_len: UInt64,
    body_ptr: RawPtr,
    body_len: UInt64,
    resp_buf_ptr: RawPtr,
    resp_buf_cap: UInt64,
    max_spins: UInt32,
    mut out_resp_len: UInt64
  ) -> Int32
    acquire_rpc_lock!
    rc = call_rpc_sync_2part_unlocked!(opcode, ctx_id, hdr_ptr, hdr_len, body_ptr, body_len, resp_buf_ptr, resp_buf_cap, max_spins, mut out_resp_len)
    release_rpc_lock!
    rc
  end

  # ---- HostStatusBlock CL0..CL3 & `sync_slots[0..479]` Lock-Free Readers ----

  pub def read_device_lost -> Bool = atomic_load_shm_u32(status_addr + HSB_OFF_STICKY_DEVICE_LOST) != 0_u32
  pub def read_vram_used -> UInt64 = atomic_load_shm_u64(status_addr + HSB_OFF_VRAM_USED_BYTES)
  pub def read_vram_hard_limit -> UInt64 = atomic_load_shm_u64(status_addr + HSB_OFF_VRAM_HARD_LIMIT_BYTES)
  pub def read_vram_pressure -> UInt32 = atomic_load_shm_u32(status_addr + HSB_OFF_VRAM_PRESSURE_LEVEL)
  pub def read_kmd_fence_completed -> UInt64 = atomic_load_shm_u64(status_addr + HSB_OFF_KMD_FENCE_COMPLETED)
  pub def read_kmd_fence_node1_completed -> UInt64 = atomic_load_shm_u64(status_addr + HSB_OFF_KMD_FENCE_NODE1_COMPLETED)
  pub def read_kmd_vsync_seq -> UInt64 = atomic_load_shm_u64(status_addr + HSB_OFF_KMD_VSYNC_SEQ)
  pub def read_kmd_active_primary_surface_id -> UInt32 = atomic_load_shm_u32(status_addr + HSB_OFF_KMD_ACTIVE_PRIMARY_SURFACE_ID)
  pub def read_kmd_active_present_id -> UInt64 = atomic_load_shm_u64(status_addr + HSB_OFF_KMD_ACTIVE_PRESENT_ID)

  pub def read_sync_slot(slot: UInt16) -> UInt64
    return 0_u64 if slot.to_u64 >= SHM_SYNC_SLOT_COUNT
    atomic_load_shm_u64(status_addr + HSB_OFF_SYNC_SLOTS + slot.to_u64 * 8_u64)
  end

  pub def poll_sync_slot_until(slot: UInt16, target_val: UInt64, max_spins: UInt32) -> Int32
    return SHM_TR_ERR_INVALID if slot.to_u64 >= SHM_SYNC_SLOT_COUNT
    mut fast_iters: UInt32 = 0_u32
    mut sleep_spins: UInt32 = 0_u32
    mut qpc_start: UInt64 = 0_u64
    mut qpc_budget: UInt64 = 0_u64
    while sleep_spins <= max_spins
      return SHM_TR_ERR_DEVICE_LOST if read_device_lost
      return SHM_TR_OK if read_sync_slot(slot) >= target_val
      shm_wait_step!(max_spins, mut fast_iters, mut sleep_spins, mut qpc_start, mut qpc_budget)
    end
    SHM_TR_ERR_TIMEOUT
  end
end

# Helios SHM — C-ABI Superblock, StatusBlock, PacketHeader & BulkArenaRef (`no_alloc`)
# Owns:    #[repr(C)] SHM header structs, little-endian codecs, atomic superblock views
# Flow:    region.dm, ring.dm, arena.dm, helios-proto -> layout views & codecs
# Failure: bounds-checked decoders return Err on truncated or malformed headers
# Debug:   Byte-exact C-ABI sizes & offsets verified by tests/abi_layout_test.dm

module HeliosShmLayout
no_alloc

import constants as c
import std.core.endian as endian

# ============================================================================
# 1. Verified Wire Packet Length, Slot Offset & Telemetry Clamping Kernels
# ============================================================================

pub verified total def shm_packet_total_len(payload_len: UInt64) -> res: UInt64
  requires payload_len <= 262112_u64 # MAX_INLINE_PACKET_CAP - 32
  ensures  res >= 32_u64 + payload_len && res < 32_u64 + payload_len + 8_u64
  ensures  (res % 8_u64) == 0_u64 && res <= 262144_u64

  c.align_up_8_u64(32_u64 + payload_len)
end

pub verified total def stream_packet_total_len(payload_len: UInt64) -> res: UInt64
  requires payload_len <= 16777216_u64 # MAX_STREAM_PACKET_LEN
  ensures  res == 32_u64 + payload_len && res <= 16777248_u64

  32_u64 + payload_len
end

pub verified total def packet_pad_bytes(payload_len: UInt64) -> res: UInt64
  requires payload_len <= 262112_u64
  ensures  res < 8_u64 && 32_u64 + payload_len + res == shm_packet_total_len(payload_len)

  shm_packet_total_len(payload_len) - (32_u64 + payload_len)
end

pub verified total def sync_slot_byte_offset(slot: UInt64) -> res: UInt64
  requires slot < 480_u64
  ensures  res >= 256_u64 && res + 8_u64 <= 4096_u64 && (res % 8_u64) == 0_u64
  ensures  (res - 256_u64) / 8_u64 == slot

  256_u64 + slot * 8_u64
end

pub verified total def queue_ctrl_byte_offset(queue_table_offset: UInt64, queue_id: UInt64) -> res: UInt64
  requires queue_table_offset == 8192_u64
  requires queue_id < 64_u64
  ensures  res >= 8192_u64 && res + 512_u64 <= 8192_u64 + 64_u64 * 512_u64
  ensures  (res % 64_u64) == 0_u64
  ensures  (res - 8192_u64) / 512_u64 == queue_id

  queue_table_offset + queue_id * 512_u64
end

pub verified total def bulk_queue_ctrl_byte_offset(queue_id: UInt64) -> res: UInt64
  requires queue_id < 64_u64
  ensures  res >= 64_u64 && res + 256_u64 <= 16448_u64
  ensures  (res % 64_u64) == 0_u64
  ensures  (res - 64_u64) / 256_u64 == queue_id

  64_u64 + queue_id * 256_u64
end

pub verified total def clamp_vram_pressure(level: UInt64) -> res: UInt64
  ensures res <= 2_u64
  ensures level <= 2_u64 ==> res == level
  ensures level > 2_u64 ==> res == 2_u64

  if level > 2_u64
    2_u64
  else
    level
  end
end

# ============================================================================
# 2. ShmSuperblock (0x0000..0x1000, 4096 B, 4096-byte aligned)
# ============================================================================

#[repr(C, align(4096))]
pub struct ShmSuperblock
  # CL 0 (0x0000..0x0040): Identity & Table Offsets (Immutable after HOST_STATE_READY)
  magic: FixedArray[UInt8, 4]
  version: UInt32
  total_shm_size: UInt64
  host_features: UInt64
  queue_count: UInt32
  queue_ctrl_stride: UInt32
  status_block_offset: UInt64
  status_block_size: UInt64
  queue_table_offset: UInt64
  queue_table_size: UInt64

  # CL 1 (0x0040..0x0080): Data Region Geometry (Immutable after HOST_STATE_READY)
  rings_offset: UInt64
  rings_size: UInt64
  bulk_arena_offset: UInt64
  bulk_arena_size: UInt64
  coherent_heap_offset: UInt64
  coherent_heap_size: UInt64
  coherent_heap_align: UInt32
  max_inline_packet_bytes: UInt32
  session_epoch: UInt64

  # CL 2 (0x0080..0x00C0): Host Handshake Atomics (Host-Written)
  host_state: UInt32
  host_doorbell_mode: UInt32
  active_features: UInt64
  host_spin_budget_ns: UInt64
  _pad_host_handshake: FixedArray[UInt8, 40]

  # CL 3 (0x00C0..0x0100): Guest Handshake Atomics (Guest-Written)
  guest_state: UInt32
  guest_requested_queues: UInt32
  guest_features: UInt64
  guest_pid_hash: UInt64
  guest_os_kind: UInt32
  _pad_guest_handshake: FixedArray[UInt8, 36]

  # Tail (0x0100..0x1000)
  _reserved_superblock: FixedArray[UInt8, 3840]
end

# ============================================================================
# 3. HostStatusBlock (0x1000..0x2000, 4096 B, 4096-byte aligned)
# ============================================================================

#[repr(C, align(4096))]
pub struct HostStatusBlock
  # CL 0 (0x0000..0x0040): Session Health & Deferred Async Error Latch
  host_heartbeat_ns: UInt64
  sticky_device_lost: UInt32
  first_async_error_vk_result: Int32
  first_async_error_seq: UInt64
  first_async_error_queue_op: UInt32
  async_error_count: UInt32
  _pad_health: FixedArray[UInt8, 32]

  # CL 1 (0x0040..0x0080): VRAM Telemetry & Pressure
  vram_used_bytes: UInt64
  vram_soft_limit_bytes: UInt64
  vram_hard_limit_bytes: UInt64
  vram_pressure_level: UInt32
  _pad_vram_align: UInt32
  vram_pressure_seq: UInt64
  _pad_vram: FixedArray[UInt8, 24]

  # CL 2 (0x0080..0x00C0): Present Pacing & VRR Feedback
  last_present_complete_id: UInt64
  last_present_timestamp_ns: UInt64
  encoder_queue_depth: UInt32
  target_refresh_mhz: UInt32
  last_encode_us: UInt32
  pacing_flags: UInt32
  pacing_phase_offset_ns: Int64
  _pad_present: FixedArray[UInt8, 24]

  # CL 3 (0x00C0..0x0100): WDDM KMD Monitored Fences, VSync, Coalesced IRQ & Active Primary
  kmd_fence_completed: UInt64
  kmd_fence_node1_completed: UInt64
  kmd_vsync_seq: UInt64
  kmd_irq_armed: UInt32
  kmd_active_primary_surface_id: UInt32
  kmd_active_present_id: UInt64
  _reserved_kmd: FixedArray[UInt64, 3]

  # CL 4..63 (0x0100..0x1000): Fast Sync / Timeline / Present ID Slots (480 * 8 = 3840 B)
  sync_slots: FixedArray[UInt64, 480]
end

# ============================================================================
# 4. QueuePairControl (0x2000 + q * 512, 512 B = 8 Cache Lines, 64-byte aligned)
# ============================================================================

#[repr(C, align(64))]
pub struct QueuePairControl
  # CL 0 (0x000..0x040): Immutable Geometry
  queue_id: UInt32
  queue_role: UInt32
  cmd_ring_offset: UInt64
  cmd_ring_capacity: UInt64
  comp_ring_offset: UInt64
  comp_ring_capacity: UInt64
  host_doorbell_vector: UInt32
  guest_doorbell_vector: UInt32
  _pad_geom: FixedArray[UInt8, 16]

  # CL 1 (0x040..0x080): Command Ring Producer (Guest-Written)
  cmd_head: UInt64
  produced_cmd_seq: UInt64
  cmd_prod_state: UInt32
  _pad_cmd_prod: FixedArray[UInt8, 44]

  # CL 2 (0x080..0x0C0): Command Ring Consumer (Host-Written)
  cmd_tail: UInt64
  consumed_cmd_seq: UInt64
  cmd_cons_state: UInt32
  _reserved_cmd_cons: UInt32
  _pad_cmd_cons: FixedArray[UInt8, 40]

  # CL 3 (0x0C0..0x100): Command Ring Diagnostics
  cmd_doorbell_kicks: UInt64
  _pad_cmd_diag: FixedArray[UInt8, 56]

  # CL 4 (0x100..0x140): Completion Ring Producer (Host-Written)
  comp_head: UInt64
  produced_comp_seq: UInt64
  comp_prod_state: UInt32
  _pad_comp_prod: FixedArray[UInt8, 44]

  # CL 5 (0x140..0x180): Completion Ring Consumer (Guest-Written)
  comp_tail: UInt64
  consumed_comp_seq: UInt64
  comp_cons_state: UInt32
  _reserved_comp_cons: UInt32
  _pad_comp_cons: FixedArray[UInt8, 40]

  # CL 6 (0x180..0x1C0): Completion Ring Diagnostics
  comp_doorbell_kicks: UInt64
  _pad_comp_diag: FixedArray[UInt8, 56]

  # CL 7 (0x1C0..0x200): Reserved
  _reserved_queue: FixedArray[UInt8, 64]
end

# ============================================================================
# 5. Unified Wire Packet Header (32 B, 8-byte aligned)
# ============================================================================

#[repr(C)]
pub struct HeliosPacketHeader
  total_len: UInt32
  opcode: UInt16
  flags: UInt16
  seq_id: UInt64
  context_id: UInt64
  payload_len: UInt32
  crc32c: UInt32
end

impl HeliosPacketHeader
  pub def zero -> HeliosPacketHeader
    HeliosPacketHeader.new(
      total_len: 0_u32,
      opcode: 0_u16,
      flags: 0_u16,
      seq_id: 0_u64,
      context_id: 0_u64,
      payload_len: 0_u32,
      crc32c: 0_u32
    )
  end

  pub def new_shm(
    opcode: UInt16,
    flags: UInt16,
    seq_id: UInt64,
    context_id: UInt64,
    payload_len: UInt32,
    crc32c: UInt32
  ) -> HeliosPacketHeader
    total = c.align_up_8_u64(32_u64 + payload_len.to_u64).to_u32
    HeliosPacketHeader.new(
      total_len: total,
      opcode: opcode,
      flags: flags,
      seq_id: seq_id,
      context_id: context_id,
      payload_len: payload_len,
      crc32c: crc32c
    )
  end

  pub def new_stream(
    opcode: UInt16,
    flags: UInt16,
    seq_id: UInt64,
    context_id: UInt64,
    payload_len: UInt32,
    crc32c: UInt32
  ) -> HeliosPacketHeader
    raw_total = 32_u64 + payload_len.to_u64
    sat_total = if raw_total > 4294967295_u64 then 4294967295_u32 else raw_total.to_u32 end
    HeliosPacketHeader.new(
      total_len: sat_total,
      opcode: opcode,
      flags: flags,
      seq_id: seq_id,
      context_id: context_id,
      payload_len: payload_len,
      crc32c: crc32c
    )
  end

  pub def eq?(other: HeliosPacketHeader) -> Bool
    @total_len == other.total_len &&
    @opcode == other.opcode &&
    @flags == other.flags &&
    @seq_id == other.seq_id &&
    @context_id == other.context_id &&
    @payload_len == other.payload_len &&
    @crc32c == other.crc32c
  end

  pub total def to_le_bytes -> FixedArray[UInt8, 32]
    out: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
    tl = endian.write_le_u32(@total_len)
    op = endian.write_le_u16(@opcode)
    fl = endian.write_le_u16(@flags)
    sq = endian.write_le_u64(@seq_id)
    cx = endian.write_le_u64(@context_id)
    pl = endian.write_le_u32(@payload_len)
    cr = endian.write_le_u32(@crc32c)
    out[0] = tl[0]; out[1] = tl[1]; out[2] = tl[2]; out[3] = tl[3]
    out[4] = op[0]; out[5] = op[1]
    out[6] = fl[0]; out[7] = fl[1]
    out[8] = sq[0]; out[9] = sq[1]; out[10] = sq[2]; out[11] = sq[3]
    out[12] = sq[4]; out[13] = sq[5]; out[14] = sq[6]; out[15] = sq[7]
    out[16] = cx[0]; out[17] = cx[1]; out[18] = cx[2]; out[19] = cx[3]
    out[20] = cx[4]; out[21] = cx[5]; out[22] = cx[6]; out[23] = cx[7]
    out[24] = pl[0]; out[25] = pl[1]; out[26] = pl[2]; out[27] = pl[3]
    out[28] = cr[0]; out[29] = cr[1]; out[30] = cr[2]; out[31] = cr[3]
    out
  end

  pub total def from_le_bytes(b: FixedArray[UInt8, 32]) -> HeliosPacketHeader
    tl = endian.pack_le_u32(b[0].to_u64 & 255_u64, b[1].to_u64 & 255_u64, b[2].to_u64 & 255_u64, b[3].to_u64 & 255_u64).to_u32
    op = endian.pack_le_u16(b[4].to_u64 & 255_u64, b[5].to_u64 & 255_u64).to_u16
    fl = endian.pack_le_u16(b[6].to_u64 & 255_u64, b[7].to_u64 & 255_u64).to_u16
    sq_lo = endian.pack_le_u32(b[8].to_u64 & 255_u64, b[9].to_u64 & 255_u64, b[10].to_u64 & 255_u64, b[11].to_u64 & 255_u64)
    sq_hi = endian.pack_le_u32(b[12].to_u64 & 255_u64, b[13].to_u64 & 255_u64, b[14].to_u64 & 255_u64, b[15].to_u64 & 255_u64)
    cx_lo = endian.pack_le_u32(b[16].to_u64 & 255_u64, b[17].to_u64 & 255_u64, b[18].to_u64 & 255_u64, b[19].to_u64 & 255_u64)
    cx_hi = endian.pack_le_u32(b[20].to_u64 & 255_u64, b[21].to_u64 & 255_u64, b[22].to_u64 & 255_u64, b[23].to_u64 & 255_u64)
    pl = endian.pack_le_u32(b[24].to_u64 & 255_u64, b[25].to_u64 & 255_u64, b[26].to_u64 & 255_u64, b[27].to_u64 & 255_u64).to_u32
    cr = endian.pack_le_u32(b[28].to_u64 & 255_u64, b[29].to_u64 & 255_u64, b[30].to_u64 & 255_u64, b[31].to_u64 & 255_u64).to_u32
    HeliosPacketHeader.new(
      total_len: tl,
      opcode: op,
      flags: fl,
      seq_id: sq_lo | (sq_hi << 32_u64),
      context_id: cx_lo | (cx_hi << 32_u64),
      payload_len: pl,
      crc32c: cr
    )
  end
end

# ============================================================================
# 6. Bulk Data Arena Header & Descriptor (HLBA, 20 KiB + 16 B Ref)
# ============================================================================

#[repr(C, align(64))]
pub struct BulkSubArenaControl
  # CL 0 (0x00..0x40): Immutable Geometry + Producer cursor
  offset: UInt64
  capacity: UInt64
  head: UInt64
  _pad_prod: FixedArray[UInt8, 40]

  # CL 1 (0x40..0x80): Consumer cursor (separate cache line)
  tail: UInt64
  _pad_cons: FixedArray[UInt8, 56]
end

#[repr(C, align(64))]
pub struct BulkQueueControl
  g2h: BulkSubArenaControl
  h2g: BulkSubArenaControl
end

#[repr(C, align(4096))]
pub struct BulkArenaHeader
  # CL 0 (0x0000..0x0040): Immutable Arena Metadata
  magic: FixedArray[UInt8, 4]
  version: UInt32
  queue_count: UInt32
  max_slice_divisor: UInt32
  total_arena_size: UInt64
  data_offset_rel: UInt64
  _pad_meta: FixedArray[UInt8, 32]

  # 0x0040..0x4040 (16384 B): Per-queue dual-SPSC control blocks
  queues: FixedArray[BulkQueueControl, 64]

  # 0x4040..0x5000 (4032 B): Tail pad to 20 KiB
  _pad_tail: FixedArray[UInt8, 4032]
end

#[repr(C)]
pub struct BulkArenaRef
  offset: UInt64
  len: UInt32
  arena_epoch: UInt16
  flags: UInt16
end

impl BulkArenaRef
  pub def zero -> BulkArenaRef
    BulkArenaRef.new(offset: 0_u64, len: 0_u32, arena_epoch: 0_u16, flags: 0_u16)
  end

  pub def eq?(other: BulkArenaRef) -> Bool
    @offset == other.offset &&
    @len == other.len &&
    @arena_epoch == other.arena_epoch &&
    @flags == other.flags
  end

  pub total def to_le_bytes -> FixedArray[UInt8, 16]
    out: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    of = endian.write_le_u64(@offset)
    ln = endian.write_le_u32(@len)
    ep = endian.write_le_u16(@arena_epoch)
    fl = endian.write_le_u16(@flags)
    out[0] = of[0]; out[1] = of[1]; out[2] = of[2]; out[3] = of[3]
    out[4] = of[4]; out[5] = of[5]; out[6] = of[6]; out[7] = of[7]
    out[8] = ln[0]; out[9] = ln[1]; out[10] = ln[2]; out[11] = ln[3]
    out[12] = ep[0]; out[13] = ep[1]
    out[14] = fl[0]; out[15] = fl[1]
    out
  end

  pub total def from_le_bytes(b: FixedArray[UInt8, 16]) -> BulkArenaRef
    of_lo = endian.pack_le_u32(b[0].to_u64 & 255_u64, b[1].to_u64 & 255_u64, b[2].to_u64 & 255_u64, b[3].to_u64 & 255_u64)
    of_hi = endian.pack_le_u32(b[4].to_u64 & 255_u64, b[5].to_u64 & 255_u64, b[6].to_u64 & 255_u64, b[7].to_u64 & 255_u64)
    ln = endian.pack_le_u32(b[8].to_u64 & 255_u64, b[9].to_u64 & 255_u64, b[10].to_u64 & 255_u64, b[11].to_u64 & 255_u64).to_u32
    ep = endian.pack_le_u16(b[12].to_u64 & 255_u64, b[13].to_u64 & 255_u64).to_u16
    fl = endian.pack_le_u16(b[14].to_u64 & 255_u64, b[15].to_u64 & 255_u64).to_u16
    BulkArenaRef.new(
      offset: of_lo | (of_hi << 32_u64),
      len: ln,
      arena_epoch: ep,
      flags: fl
    )
  end
end

# ============================================================================
# 7. HPRS Zero-Copy Present IPC Structs (Specs 04 §2.5 & 05 §4.3)
# ============================================================================

#[repr(C)]
pub struct RegisterSwapchainImage
  magic: FixedArray[UInt8, 4]
  msg_type: UInt16
  flags: UInt16
  vm_id_hash: UInt64
  vm_id: FixedArray[UInt8, 64]
  surface_id: UInt64
  image_index: UInt32
  width: UInt32
  height: UInt32
  vk_format: Int32
  drm_fourcc: UInt32
  _pad_fourcc: UInt32
  drm_modifier: UInt64
  stride: UInt32
  plane_count: UInt8
  _pad_stride: FixedArray[UInt8, 3]
  offset: UInt64
  allocation_size: UInt64
  memory_type_index: UInt32
  gpu_index: UInt32
  device_uuid: FixedArray[UInt8, 16]
end

#[repr(C)]
pub struct ExtraPlaneLayout
  offset: UInt64
  stride: UInt32
  _pad: UInt32
end

#[repr(C)]
pub struct PresentSlot
  magic: FixedArray[UInt8, 4]
  msg_type: UInt16
  flags: UInt16
  vm_id_hash: UInt64
  surface_id: UInt64
  image_index: UInt32
  reserved: UInt32
  wait_timeline_value: UInt64
  signal_timeline_value: UInt64
  present_id: UInt64
  guest_submit_ns: UInt64
end

#[repr(C)]
pub struct PresentAck
  magic: FixedArray[UInt8, 4]
  msg_type: UInt16
  status: UInt16
  surface_id: UInt64
  image_index: UInt32
  encoder_queue_depth: UInt32
  present_id: UInt64
  encode_complete_ns: UInt64
  target_refresh_mhz: UInt32
  reserved: UInt32
end

#[repr(C)]
pub struct UnregisterSurface
  magic: FixedArray[UInt8, 4]
  msg_type: UInt16
  flags: UInt16
  vm_id_hash: UInt64
  surface_id: UInt64
end

#[repr(C)]
pub struct SetCursorHeader
  magic: FixedArray[UInt8, 4]
  msg_type: UInt16
  flags: UInt16
  vm_id_hash: UInt64
  surface_id: UInt64
  width: UInt16
  height: UInt16
  hotspot_x: UInt16
  hotspot_y: UInt16
end

# ============================================================================
# 8. Windows `helios_shm.sys` IOCTL ABI Structs (24 B each)
# ============================================================================

#[repr(C)]
pub struct HeliosShmInfo
  magic: UInt32
  version: UInt32
  cache_mode: UInt32
  reserved: UInt32
  bar2_size: UInt64
end

#[repr(C)]
pub struct HeliosShmMapResp
  ptr: UInt64
  size: UInt64
  cache_mode: UInt32
  reserved: UInt32
end

# ============================================================================
# 9. Aliasing-Safe Raw-Address Atomic/Volatile Views (`SuperblockView`, `StatusBlockView`)
#    Enforces C5 aliasing safety: NEVER forms `&ShmSuperblock` or `&HostStatusBlock`
#    over concurrent `MAP_SHARED` memory; accesses strictly via atomic/volatile addr ops.
# ============================================================================

pub def atomic_load_u32_acquire(addr: UInt64) -> UInt32
  Atomic.load_i32_acquire(addr).to_u32
end

pub def atomic_load_u32_relaxed(addr: UInt64) -> UInt32
  Atomic.load_i32_relaxed(addr).to_u32
end

pub def atomic_load_u32_seq_cst(addr: UInt64) -> UInt32
  Atomic.load_i32(addr).to_u32
end

pub def atomic_store_u32_release(addr: UInt64, val: UInt32)
  Atomic.store_i32_release(addr, val.to_i32)
end

pub def atomic_store_u32_relaxed(addr: UInt64, val: UInt32)
  Atomic.store_i32_relaxed(addr, val.to_i32)
end

pub def atomic_store_u32_seq_cst(addr: UInt64, val: UInt32)
  Atomic.store_i32(addr, val.to_i32)
end

pub def atomic_cas_u32(addr: UInt64, expected: UInt32, desired: UInt32) -> Bool
  Atomic.cas_i32(addr, expected.to_i32, desired.to_i32)
end

# Lock-free atomic exchange on an aligned 32-bit SHM slot (CAS loop).
pub def atomic_exchange_u32(addr: UInt64, val: UInt32) -> UInt32
  while true
    cur = atomic_load_u32_acquire(addr)
    return cur if atomic_cas_u32(addr, cur, val)
  end
  0_u32
end

# Monotonic lock-free `fetch_max` on an aligned 64-bit SHM slot (AcqRel CAS loop).
pub def atomic_fetch_max_u64(addr: UInt64, val: UInt64) -> UInt64
  while true
    cur = Atomic.load_u64_acquire(addr)
    return cur if cur >= val
    if Atomic.cas_u64(addr, cur, val)
      return cur
    end
  end
  0_u64
end

pub struct SuperblockView
  base_addr: UInt64
end

impl SuperblockView
  pub def from_addr(base_addr: UInt64) -> SuperblockView
    SuperblockView.new(base_addr: base_addr)
  end

  pub def addr -> UInt64 = @base_addr

  # Volatile reads of immutable CL0/CL1 geometry fields
  pub def magic_u32 -> UInt32
    Mem.volatile_read_u32(@base_addr + c.SB_OFF_MAGIC)
  end

  pub def version -> UInt32
    Mem.volatile_read_u32(@base_addr + c.SB_OFF_VERSION)
  end

  pub def total_shm_size -> UInt64
    Mem.volatile_read_u64(@base_addr + c.SB_OFF_TOTAL_SHM_SIZE)
  end

  pub def host_features -> UInt64
    Mem.volatile_read_u64(@base_addr + c.SB_OFF_HOST_FEATURES)
  end

  pub def queue_count -> UInt32
    Mem.volatile_read_u32(@base_addr + c.SB_OFF_QUEUE_COUNT)
  end

  pub def queue_ctrl_stride -> UInt32
    Mem.volatile_read_u32(@base_addr + c.SB_OFF_QUEUE_CTRL_STRIDE)
  end

  pub def status_block_offset -> UInt64
    Mem.volatile_read_u64(@base_addr + c.SB_OFF_STATUS_BLOCK_OFFSET)
  end

  pub def status_block_size -> UInt64
    Mem.volatile_read_u64(@base_addr + c.SB_OFF_STATUS_BLOCK_SIZE)
  end

  pub def queue_table_offset -> UInt64
    Mem.volatile_read_u64(@base_addr + c.SB_OFF_QUEUE_TABLE_OFFSET)
  end

  pub def queue_table_size -> UInt64
    Mem.volatile_read_u64(@base_addr + c.SB_OFF_QUEUE_TABLE_SIZE)
  end

  pub def rings_offset -> UInt64
    Mem.volatile_read_u64(@base_addr + c.SB_OFF_RINGS_OFFSET)
  end

  pub def rings_size -> UInt64
    Mem.volatile_read_u64(@base_addr + c.SB_OFF_RINGS_SIZE)
  end

  pub def bulk_arena_offset -> UInt64
    Mem.volatile_read_u64(@base_addr + c.SB_OFF_BULK_ARENA_OFFSET)
  end

  pub def bulk_arena_size -> UInt64
    Mem.volatile_read_u64(@base_addr + c.SB_OFF_BULK_ARENA_SIZE)
  end

  pub def coherent_heap_offset -> UInt64
    Mem.volatile_read_u64(@base_addr + c.SB_OFF_COHERENT_HEAP_OFFSET)
  end

  pub def coherent_heap_size -> UInt64
    Mem.volatile_read_u64(@base_addr + c.SB_OFF_COHERENT_HEAP_SIZE)
  end

  pub def coherent_heap_align -> UInt32
    Mem.volatile_read_u32(@base_addr + c.SB_OFF_COHERENT_HEAP_ALIGN)
  end

  pub def max_inline_packet_bytes -> UInt32
    Mem.volatile_read_u32(@base_addr + c.SB_OFF_MAX_INLINE_PACKET_BYTES)
  end

  pub def session_epoch -> UInt64
    Mem.volatile_read_u64(@base_addr + c.SB_OFF_SESSION_EPOCH)
  end

  # Atomic CL2 (Host-Written) accessors
  pub def load_host_state -> UInt32
    atomic_load_u32_acquire(@base_addr + c.SB_OFF_HOST_STATE)
  end

  pub def store_host_state_release!(st: UInt32)
    atomic_store_u32_release(@base_addr + c.SB_OFF_HOST_STATE, st)
  end

  pub def store_host_state_relaxed!(st: UInt32)
    atomic_store_u32_relaxed(@base_addr + c.SB_OFF_HOST_STATE, st)
  end

  pub def load_host_doorbell_mode -> UInt32
    atomic_load_u32_acquire(@base_addr + c.SB_OFF_HOST_DOORBELL_MODE)
  end

  pub def store_host_doorbell_mode_relaxed!(mode: UInt32)
    atomic_store_u32_relaxed(@base_addr + c.SB_OFF_HOST_DOORBELL_MODE, mode)
  end

  pub def load_active_features -> UInt64
    Atomic.load_u64_acquire(@base_addr + c.SB_OFF_ACTIVE_FEATURES)
  end

  pub def store_active_features_relaxed!(feats: UInt64)
    Atomic.store_u64_relaxed(@base_addr + c.SB_OFF_ACTIVE_FEATURES, feats)
  end

  pub def load_host_spin_budget_ns -> UInt64
    Atomic.load_u64_acquire(@base_addr + c.SB_OFF_HOST_SPIN_BUDGET_NS)
  end

  pub def store_host_spin_budget_ns_relaxed!(ns: UInt64)
    Atomic.store_u64_relaxed(@base_addr + c.SB_OFF_HOST_SPIN_BUDGET_NS, ns)
  end

  # Atomic CL3 (Guest-Written) accessors
  pub def load_guest_state -> UInt32
    atomic_load_u32_acquire(@base_addr + c.SB_OFF_GUEST_STATE)
  end

  pub def store_guest_state_release!(st: UInt32)
    atomic_store_u32_release(@base_addr + c.SB_OFF_GUEST_STATE, st)
  end

  pub def load_guest_requested_queues -> UInt32
    atomic_load_u32_acquire(@base_addr + c.SB_OFF_GUEST_REQUESTED_QUEUES)
  end

  pub def store_guest_requested_queues_relaxed!(q: UInt32)
    atomic_store_u32_relaxed(@base_addr + c.SB_OFF_GUEST_REQUESTED_QUEUES, q)
  end

  pub def load_guest_features -> UInt64
    Atomic.load_u64_acquire(@base_addr + c.SB_OFF_GUEST_FEATURES)
  end

  pub def store_guest_features_relaxed!(feats: UInt64)
    Atomic.store_u64_relaxed(@base_addr + c.SB_OFF_GUEST_FEATURES, feats)
  end

  pub def load_guest_pid_hash -> UInt64
    Atomic.load_u64_acquire(@base_addr + c.SB_OFF_GUEST_PID_HASH)
  end

  pub def store_guest_pid_hash_relaxed!(h: UInt64)
    Atomic.store_u64_relaxed(@base_addr + c.SB_OFF_GUEST_PID_HASH, h)
  end

  pub def load_guest_os_kind -> UInt32
    atomic_load_u32_acquire(@base_addr + c.SB_OFF_GUEST_OS_KIND)
  end

  pub def store_guest_os_kind_relaxed!(kind: UInt32)
    atomic_store_u32_relaxed(@base_addr + c.SB_OFF_GUEST_OS_KIND, kind)
  end
end

pub struct StatusBlockView
  base_addr: UInt64
end

impl StatusBlockView
  pub def from_addr(base_addr: UInt64) -> StatusBlockView
    StatusBlockView.new(base_addr: base_addr)
  end

  pub def addr -> UInt64 = @base_addr

  pub def load_heartbeat_ns -> UInt64
    Atomic.load_u64_acquire(@base_addr + c.HSB_OFF_HOST_HEARTBEAT_NS)
  end

  pub def store_heartbeat_ns!(ns: UInt64)
    Atomic.store_u64_release(@base_addr + c.HSB_OFF_HOST_HEARTBEAT_NS, ns)
  end

  pub def device_lost? -> Bool
    atomic_load_u32_acquire(@base_addr + c.HSB_OFF_STICKY_DEVICE_LOST) != 0_u32
  end

  pub def set_device_lost!
    atomic_store_u32_release(@base_addr + c.HSB_OFF_STICKY_DEVICE_LOST, 1_u32)
  end

  pub def first_async_error_vk_result -> Int32
    Atomic.load_i32_acquire(@base_addr + c.HSB_OFF_FIRST_ASYNC_ERROR_VK_RESULT)
  end

  pub def first_async_error_seq -> UInt64
    Atomic.load_u64_acquire(@base_addr + c.HSB_OFF_FIRST_ASYNC_ERROR_SEQ)
  end

  pub def first_async_error_queue_op -> UInt32
    atomic_load_u32_acquire(@base_addr + c.HSB_OFF_FIRST_ASYNC_ERROR_QUEUE_OP)
  end

  pub def async_error_count -> UInt32
    atomic_load_u32_acquire(@base_addr + c.HSB_OFF_ASYNC_ERROR_COUNT)
  end

  pub def vram_used_bytes -> UInt64
    Atomic.load_u64_acquire(@base_addr + c.HSB_OFF_VRAM_USED_BYTES)
  end

  pub def vram_soft_limit_bytes -> UInt64
    Atomic.load_u64_acquire(@base_addr + c.HSB_OFF_VRAM_SOFT_LIMIT_BYTES)
  end

  pub def vram_hard_limit_bytes -> UInt64
    Atomic.load_u64_acquire(@base_addr + c.HSB_OFF_VRAM_HARD_LIMIT_BYTES)
  end

  pub def vram_pressure_level -> UInt32
    atomic_load_u32_acquire(@base_addr + c.HSB_OFF_VRAM_PRESSURE_LEVEL)
  end

  pub def vram_pressure_seq -> UInt64
    Atomic.load_u64_acquire(@base_addr + c.HSB_OFF_VRAM_PRESSURE_SEQ)
  end

  pub def last_present_complete_id -> UInt64
    Atomic.load_u64_acquire(@base_addr + c.HSB_OFF_LAST_PRESENT_COMPLETE_ID)
  end

  pub def last_present_timestamp_ns -> UInt64
    Atomic.load_u64_acquire(@base_addr + c.HSB_OFF_LAST_PRESENT_TIMESTAMP_NS)
  end

  pub def encoder_queue_depth -> UInt32
    atomic_load_u32_acquire(@base_addr + c.HSB_OFF_ENCODER_QUEUE_DEPTH)
  end

  pub def target_refresh_mhz -> UInt32
    atomic_load_u32_acquire(@base_addr + c.HSB_OFF_TARGET_REFRESH_MHZ)
  end

  pub def last_encode_us -> UInt32
    atomic_load_u32_acquire(@base_addr + c.HSB_OFF_LAST_ENCODE_US)
  end

  pub def pacing_flags -> UInt32
    atomic_load_u32_acquire(@base_addr + c.HSB_OFF_PACING_FLAGS)
  end

  pub def pacing_phase_offset_ns -> Int64
    Atomic.load_i64_acquire(@base_addr + c.HSB_OFF_PACING_PHASE_OFFSET_NS)
  end

  pub def mirror_async_error!(
    vk_result: Int32,
    seq: UInt64,
    queue_id: UInt16,
    opcode: UInt16,
    is_first: Bool,
    total_errors: UInt32
  )
    if is_first
      Atomic.store_u64_relaxed(@base_addr + c.HSB_OFF_FIRST_ASYNC_ERROR_SEQ, seq)
      packed = c.pack_queue_op(queue_id.to_u64, opcode.to_u64).to_u32
      atomic_store_u32_relaxed(@base_addr + c.HSB_OFF_FIRST_ASYNC_ERROR_QUEUE_OP, packed)
      Atomic.store_i32_release(@base_addr + c.HSB_OFF_FIRST_ASYNC_ERROR_VK_RESULT, vk_result)
    end
    atomic_store_u32_release(@base_addr + c.HSB_OFF_ASYNC_ERROR_COUNT, total_errors)
  end

  pub def mirror_vram_telemetry!(
    used: UInt64,
    soft_limit: UInt64,
    hard_limit: UInt64,
    pressure_level: UInt32,
    pressure_seq: UInt64
  )
    Atomic.store_u64_relaxed(@base_addr + c.HSB_OFF_VRAM_USED_BYTES, used)
    Atomic.store_u64_relaxed(@base_addr + c.HSB_OFF_VRAM_SOFT_LIMIT_BYTES, soft_limit)
    Atomic.store_u64_relaxed(@base_addr + c.HSB_OFF_VRAM_HARD_LIMIT_BYTES, hard_limit)
    clamped = clamp_vram_pressure(pressure_level.to_u64).to_u32
    atomic_store_u32_relaxed(@base_addr + c.HSB_OFF_VRAM_PRESSURE_LEVEL, clamped)
    Atomic.store_u64_release(@base_addr + c.HSB_OFF_VRAM_PRESSURE_SEQ, pressure_seq)
  end

  pub def mirror_present_pacing!(
    complete_id: UInt64,
    timestamp_ns: UInt64,
    encoder_queue_depth: UInt32,
    target_refresh_mhz: UInt32,
    last_encode_us: UInt32,
    pacing_flags: UInt32,
    phase_offset_ns: Int64
  )
    Atomic.store_u64_relaxed(@base_addr + c.HSB_OFF_LAST_PRESENT_TIMESTAMP_NS, timestamp_ns)
    atomic_store_u32_relaxed(@base_addr + c.HSB_OFF_ENCODER_QUEUE_DEPTH, encoder_queue_depth)
    atomic_store_u32_relaxed(@base_addr + c.HSB_OFF_TARGET_REFRESH_MHZ, target_refresh_mhz)
    atomic_store_u32_relaxed(@base_addr + c.HSB_OFF_LAST_ENCODE_US, last_encode_us)
    atomic_store_u32_relaxed(@base_addr + c.HSB_OFF_PACING_FLAGS, pacing_flags)
    Atomic.store_i64_relaxed(@base_addr + c.HSB_OFF_PACING_PHASE_OFFSET_NS, phase_offset_ns)
    Atomic.store_u64_release(@base_addr + c.HSB_OFF_LAST_PRESENT_COMPLETE_ID, complete_id)
  end

  pub def read_sync_slot(slot: UInt16) -> Option[UInt64]
    idx = slot.to_u64
    return None if idx >= c.SYNC_SLOT_COUNT
    off = sync_slot_byte_offset(idx)
    Some(Atomic.load_u64_acquire(@base_addr + off))
  end

  # Monotonically advances a sync slot (`fetch_max`) so async pollers never regress.
  pub def write_sync_slot!(slot: UInt16, value: UInt64) -> Bool
    idx = slot.to_u64
    return false if idx >= c.SYNC_SLOT_COUNT
    off = sync_slot_byte_offset(idx)
    _ = atomic_fetch_max_u64(@base_addr + off, value)
    true
  end

  # Explicitly initializes or resets a sync slot (on creation or after quarantine/recycle).
  pub def reset_sync_slot!(slot: UInt16, value: UInt64) -> Bool
    idx = slot.to_u64
    return false if idx >= c.SYNC_SLOT_COUNT
    off = sync_slot_byte_offset(idx)
    Atomic.store_u64_release(@base_addr + off, value)
    true
  end

  # CL 3 (0x10C0..0x1100): WDDM KMD Monitored Fences, VSync, Coalesced IRQ & Active Primary
  pub def load_kmd_fence_completed -> UInt64
    Atomic.load_u64_acquire(@base_addr + c.HSB_OFF_KMD_FENCE_COMPLETED)
  end

  pub def advance_kmd_fence_completed!(val: UInt64) -> UInt64
    atomic_fetch_max_u64(@base_addr + c.HSB_OFF_KMD_FENCE_COMPLETED, val)
  end

  pub def store_kmd_fence_completed!(val: UInt64)
    Atomic.store_u64_release(@base_addr + c.HSB_OFF_KMD_FENCE_COMPLETED, val)
  end

  pub def load_kmd_fence_node1_completed -> UInt64
    Atomic.load_u64_acquire(@base_addr + c.HSB_OFF_KMD_FENCE_NODE1_COMPLETED)
  end

  pub def advance_kmd_fence_node1_completed!(val: UInt64) -> UInt64
    atomic_fetch_max_u64(@base_addr + c.HSB_OFF_KMD_FENCE_NODE1_COMPLETED, val)
  end

  pub def store_kmd_fence_node1_completed!(val: UInt64)
    Atomic.store_u64_release(@base_addr + c.HSB_OFF_KMD_FENCE_NODE1_COMPLETED, val)
  end

  pub def load_kmd_vsync_seq -> UInt64
    Atomic.load_u64_acquire(@base_addr + c.HSB_OFF_KMD_VSYNC_SEQ)
  end

  pub def advance_kmd_vsync_seq!(val: UInt64) -> UInt64
    atomic_fetch_max_u64(@base_addr + c.HSB_OFF_KMD_VSYNC_SEQ, val)
  end

  pub def arm_kmd_irq!
    atomic_store_u32_release(@base_addr + c.HSB_OFF_KMD_IRQ_ARMED, 1_u32)
  end

  # Coalesced fence IRQ latch: atomically clears `kmd_irq_armed` and returns true iff armed.
  pub def consume_kmd_irq_armed! -> Bool
    atomic_exchange_u32(@base_addr + c.HSB_OFF_KMD_IRQ_ARMED, 0_u32) != 0_u32
  end

  pub def load_kmd_active_primary_surface_id -> UInt32
    atomic_load_u32_acquire(@base_addr + c.HSB_OFF_KMD_ACTIVE_PRIMARY_SURFACE_ID)
  end

  pub def store_kmd_active_primary_surface_id!(surf_id: UInt32)
    atomic_store_u32_release(@base_addr + c.HSB_OFF_KMD_ACTIVE_PRIMARY_SURFACE_ID, surf_id)
  end

  pub def load_kmd_active_present_id -> UInt64
    Atomic.load_u64_acquire(@base_addr + c.HSB_OFF_KMD_ACTIVE_PRESENT_ID)
  end

  pub def store_kmd_active_present_id!(present_id: UInt64)
    Atomic.store_u64_release(@base_addr + c.HSB_OFF_KMD_ACTIVE_PRESENT_ID, present_id)
  end
end

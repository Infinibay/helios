# Helios KMD — Lock-Free SHM CmdRing Producer, Wire Encoders & CL3 Atomics (`no_alloc`)
# Owns:    ShmSuperblock / HostStatusBlock CL3 offsets, disjoint sync_slots (0..319 / 320..383 / 384..479),
#          lock-free SPSC CmdRing wrap & space proofs, 32 B HeliosPacketHeader + OP_WDDM_* (0x0B00..0x0B08)
#          + OP_WSI_SET_CURSOR (0x0806) + OP_CTRL_DESTROY_CONTEXT (0x0005) encoders matching helios-host!
# Flow:    adapter / ddi_memory / ddi_submit / ddi_vidpn -> shm_wire -> BAR4 SHM + BAR2 Doorbell
# Failure: full ring returns false without corrupting head; malformed superblocks rejected cleanly

module HeliosKmdShmWire
no_alloc

# ============================================================================
# 1. Canonical SHM Offsets & Wire Opcodes (Bit-Exact with helios-shm & helios-proto)
# ============================================================================

pub const HELIOS_SHM_MAGIC_U32: UInt32 = 0x534F4C48_u32 # "HLOS" LE
pub const HELIOS_PROTO_VERSION: UInt32 = 0x00010000_u32

# ShmSuperblock offsets (0x0000..0x1000)
pub const SB_OFF_MAGIC: UInt64              = 0x0000_u64
pub const SB_OFF_VERSION: UInt64            = 0x0004_u64
pub const SB_OFF_TOTAL_SHM_SIZE: UInt64     = 0x0008_u64
pub const SB_OFF_HOST_FEATURES: UInt64      = 0x0010_u64
pub const SB_OFF_QUEUE_COUNT: UInt64        = 0x0018_u64
pub const SB_OFF_QUEUE_CTRL_STRIDE: UInt64  = 0x001C_u64
pub const SB_OFF_STATUS_BLOCK_OFFSET: UInt64 = 0x0020_u64
pub const SB_OFF_QUEUE_TABLE_OFFSET: UInt64  = 0x0030_u64
pub const SB_OFF_COHERENT_HEAP_OFFSET: UInt64 = 0x0060_u64
pub const SB_OFF_COHERENT_HEAP_SIZE: UInt64   = 0x0068_u64
pub const SB_OFF_SESSION_EPOCH: UInt64        = 0x0078_u64
pub const SB_OFF_HOST_STATE: UInt64           = 0x0080_u64
pub const SB_OFF_GUEST_STATE: UInt64        = 0x00C0_u64
pub const SB_OFF_GUEST_OS_KIND: UInt64      = 0x00D8_u64

pub const GUEST_OS_WINDOWS: UInt32 = 2_u32
pub const GUEST_STATE_NEGOTIATING: UInt32 = 1_u32
pub const GUEST_STATE_ACTIVE: UInt32 = 2_u32
pub const RECLAIM_QUEUE_CONTEXT_ID: UInt64 = 0xFFFF_FFFF_FFFF_FFFF_u64
pub const RECLAIM_ALL_VM_QUEUES_ID: UInt64 = 0xFFFF_FFFF_FFFF_FFFF_u64

# HostStatusBlock offsets (relative to SHM + 0x1000)
pub const STATUS_BLOCK_BASE: UInt64                 = 0x1000_u64
pub const HSB_OFF_HOST_HEARTBEAT_NS: UInt64         = 0x0000_u64
pub const HSB_OFF_STICKY_DEVICE_LOST: UInt64        = 0x0008_u64
pub const HSB_OFF_VRAM_USED_BYTES: UInt64           = 0x0040_u64
pub const HSB_OFF_VRAM_HARD_LIMIT_BYTES: UInt64     = 0x0050_u64
pub const HSB_OFF_KMD_FENCE_COMPLETED: UInt64       = 0x00C0_u64
pub const HSB_OFF_KMD_FENCE_NODE1_COMPLETED: UInt64 = 0x00C8_u64
pub const HSB_OFF_KMD_VSYNC_SEQ: UInt64             = 0x00D0_u64
pub const HSB_OFF_KMD_IRQ_ARMED: UInt64             = 0x00D8_u64
pub const HSB_OFF_KMD_ACTIVE_PRIMARY_SURF: UInt64   = 0x00DC_u64
pub const HSB_OFF_KMD_ACTIVE_PRESENT_ID: UInt64     = 0x00E0_u64
pub const HSB_OFF_SYNC_SLOTS: UInt64                = 0x0100_u64

# QueuePairControl offsets (0x2000 + q * 512)
pub const QUEUE_TABLE_BASE: UInt64         = 0x2000_u64
pub const QPC_STRIDE: UInt64               = 512_u64
pub const QPC_OFF_CMD_RING_OFFSET: UInt64  = 0x008_u64
pub const QPC_OFF_CMD_RING_CAP: UInt64     = 0x010_u64
pub const QPC_OFF_COMP_RING_OFFSET: UInt64 = 0x018_u64
pub const QPC_OFF_COMP_RING_CAP: UInt64    = 0x020_u64
pub const QPC_OFF_CMD_HEAD: UInt64         = 0x040_u64
pub const QPC_OFF_PRODUCED_CMD_SEQ: UInt64 = 0x048_u64
pub const QPC_OFF_CMD_TAIL: UInt64         = 0x080_u64
pub const QPC_OFF_CMD_CONS_STATE: UInt64   = 0x090_u64
pub const QPC_OFF_CMD_DOORBELL_KICKS: UInt64 = 0x0C0_u64
pub const QPC_OFF_COMP_HEAD: UInt64        = 0x100_u64
pub const QPC_OFF_COMP_TAIL: UInt64        = 0x140_u64
pub const QPC_OFF_CONSUMED_COMP_SEQ: UInt64 = 0x148_u64

# Disjoint sync_slots[0..479] partitions (RFC-0003 HOST-01)
pub const SYNC_SLOT_UMD_START: UInt16 = 0_u16
pub const SYNC_SLOT_UMD_END: UInt16   = 320_u16
pub const SYNC_SLOT_KMD_START: UInt16 = 320_u16
pub const SYNC_SLOT_KMD_END: UInt16   = 384_u16
pub const SYNC_SLOT_WSI_START: UInt16 = 384_u16
pub const SYNC_SLOT_WSI_END: UInt16   = 480_u16
pub const SYNC_SLOT_NONE: UInt16      = 0xFFFF_u16

# HPRS Persistent Desktop Surface & Flags (matching RFC-0001/RFC-0002/helios-shm/helios-proto)
pub const WDDM_DESKTOP_SURFACE_ID: UInt64          = 0xFFFF_0001_u64
pub const HPRS_PRESENT_FLAG_DEMOTE_DESKTOP: UInt16     = 16_u16
pub const HPRS_PRESENT_FLAG_PERSISTENT_DESKTOP: UInt16 = 32_u16

# Wire Opcodes (matching helios-proto/src/opcodes.dm & helios-host/src/wddm_dispatch.dm)
pub const OP_NOP_PAD: UInt16                      = 0x0000_u16
pub const OP_CTRL_DESTROY_CONTEXT: UInt16         = 0x0005_u16
pub const OP_WSI_SET_CURSOR: UInt16               = 0x0806_u16
pub const OP_WDDM_CREATE_STANDARD_SURFACE: UInt16 = 0x0B00_u16
pub const OP_WDDM_PIN_SHARED_SURFACE: UInt16      = 0x0B01_u16
pub const OP_WDDM_RELEASE_SHARED_SURFACE: UInt16  = 0x0B02_u16
pub const OP_WDDM_SET_SCANOUT_MODE: UInt16        = 0x0B03_u16
pub const OP_WDDM_PRESENT_PRIMARY: UInt16         = 0x0B04_u16
pub const OP_WDDM_SUBMIT_DMA_BATCH: UInt16        = 0x0B05_u16
pub const OP_WDDM_SIGNAL_FENCE: UInt16            = 0x0B06_u16
pub const OP_WDDM_PREEMPT_ENGINE: UInt16          = 0x0B07_u16
pub const OP_WDDM_RESET_ENGINE: UInt16            = 0x0B08_u16

pub const FLAG_SYNC_REPLY: UInt16                 = 1_u16
pub const FLAG_ERROR: UInt16                      = 8_u16
pub const FLAG_ASYNC_EVENT: UInt16                = 16_u16
pub const FLAG_END_OF_FRAME: UInt16               = 64_u16

# Queue 0 is reserved exclusively for KMD (Q_KMD); UMDs lease queues 1..(queue_count - 1).
pub const KMD_DEDICATED_QUEUE_ID: UInt32          = 0_u32
pub const KMD_PRIVATE_SHM_HEAD_BYTES: UInt64      = 0x2200_u64 # Superblock + StatusBlock + Q0 ctrl (rounded to page = 0x3000)
pub const KMD_PRIVATE_SHM_GUARD_BYTES: UInt64     = 0x3000_u64 # First 3 pages (12 KiB) excluded from raw UMD write if requested, wait: UMDs need StatusBlock+QueueTable read/write, KMD private ring/pages tracked separately!

# ============================================================================
# 2. Formally Verified Ring Wrap, Alignment & Disjoint Sync Slot Proofs (TST-01)
# ============================================================================

pub verified total def align_up_8(v: UInt64) -> res: UInt64
  requires v <= UInt64::MAX - 7_u64
  ensures  res >= v && res - v < 8_u64 && (res % 8_u64) == 0_u64

  ((v + 7_u64) / 8_u64) * 8_u64
end

pub verified total def packet_aligned_len(payload_len: UInt64) -> res: UInt64
  requires payload_len <= 262112_u64
  ensures  res >= 32_u64 + payload_len
  ensures  res <= 262144_u64
  ensures  (res % 8_u64) == 0_u64

  align_up_8(32_u64 + payload_len)
end

# Disjoint sync_slots[0..479] partition classifier:
# 0 = UMD [0..319], 1 = KMD [320..383], 2 = WSI [384..479], 3 = invalid (>= 480)
pub verified total def sync_slot_owner(slot: UInt16) -> res: UInt8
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

pub verified total def sync_slot_shm_offset(slot: UInt16) -> res: UInt64
  requires slot < 480_u16
  ensures  res >= 0x1100_u64 && res + 8_u64 <= 0x2000_u64
  ensures  (res % 8_u64) == 0_u64
  ensures  (res - 0x1100_u64) / 8_u64 == slot.to_u64

  STATUS_BLOCK_BASE + HSB_OFF_SYNC_SLOTS + slot.to_u64 * 8_u64
end

# Proves SPSC ring free-byte calculation without underflow when head >= tail and (head - tail) <= cap.
pub verified total def ring_free_bytes(head: UInt64, tail: UInt64, cap: UInt64) -> res: UInt64
  requires cap >= 65536_u64 && cap <= 67108864_u64
  requires head >= tail && head - tail <= cap
  ensures  res <= cap
  ensures  res + (head - tail) == cap

  cap - (head - tail)
end

# Computes contiguous write slot offset + optional wrap-around NOP pad length in an SPSC ring.
pub struct RingWritePlan
  can_write: Bool
  need_pad: Bool
  pad_offset: UInt64
  pad_len: UInt64
  pkt_offset: UInt64
  new_head: UInt64
end

pub verified total def ring_plan_write(head: UInt64, tail: UInt64, cap: UInt64, pkt_len: UInt64) -> plan: RingWritePlan
  requires cap >= 65536_u64 && cap <= 67108864_u64
  requires (cap % 8_u64) == 0_u64
  requires head >= tail && head - tail <= cap
  requires head <= UInt64::MAX - cap
  requires pkt_len >= 32_u64 && pkt_len <= 32768_u64 && (pkt_len % 8_u64) == 0_u64
  ensures  plan.can_write ==> plan.pkt_offset + pkt_len <= cap
  ensures  plan.can_write ==> plan.new_head >= head + pkt_len
  ensures  plan.can_write ==> plan.new_head - tail <= cap
  ensures  (plan.can_write && plan.need_pad) ==> (plan.pad_offset + plan.pad_len == cap && plan.pkt_offset == 0_u64)

  free = ring_free_bytes(head, tail, cap)
  off = head % cap
  tail_space = cap - off
  if tail_space >= pkt_len
    if free >= pkt_len
      RingWritePlan.new(
        can_write: true, need_pad: false,
        pad_offset: 0_u64, pad_len: 0_u64,
        pkt_offset: off, new_head: head + pkt_len
      )
    else
      RingWritePlan.new(
        can_write: false, need_pad: false,
        pad_offset: 0_u64, pad_len: 0_u64,
        pkt_offset: 0_u64, new_head: head
      )
    end
  else
    # Need wrap-around NOP_PAD of size tail_space, then packet at offset 0
    total_need = tail_space + pkt_len
    if free >= total_need
      RingWritePlan.new(
        can_write: true, need_pad: true,
        pad_offset: off, pad_len: tail_space,
        pkt_offset: 0_u64, new_head: head + total_need
      )
    else
      RingWritePlan.new(
        can_write: false, need_pad: false,
        pad_offset: 0_u64, pad_len: 0_u64,
        pkt_offset: 0_u64, new_head: head
      )
    end
  end
end

# ============================================================================
# 3. Fixed-Buffer Wire Payload Encoders (Zero-Alloc, Matching helios-host!)
# ============================================================================

pub def put_le_u16!(mut buf: FixedArray[UInt8, 64], off: Size, v: UInt16)
  buf[off]     = (v & 0xFF_u16).to_u8
  buf[off + 1] = ((v >> 8_u16) & 0xFF_u16).to_u8
end

pub def put_le_u32!(mut buf: FixedArray[UInt8, 64], off: Size, v: UInt32)
  buf[off]     = (v & 0xFF_u32).to_u8
  buf[off + 1] = ((v >> 8_u32) & 0xFF_u32).to_u8
  buf[off + 2] = ((v >> 16_u32) & 0xFF_u32).to_u8
  buf[off + 3] = ((v >> 24_u32) & 0xFF_u32).to_u8
end

pub def put_le_u64!(mut buf: FixedArray[UInt8, 64], off: Size, v: UInt64)
  buf[off]     = (v & 0xFF_u64).to_u8
  buf[off + 1] = ((v >> 8_u64) & 0xFF_u64).to_u8
  buf[off + 2] = ((v >> 16_u64) & 0xFF_u64).to_u8
  buf[off + 3] = ((v >> 24_u64) & 0xFF_u64).to_u8
  buf[off + 4] = ((v >> 32_u64) & 0xFF_u64).to_u8
  buf[off + 5] = ((v >> 40_u64) & 0xFF_u64).to_u8
  buf[off + 6] = ((v >> 48_u64) & 0xFF_u64).to_u8
  buf[off + 7] = ((v >> 56_u64) & 0xFF_u64).to_u8
end

pub struct EncodedWddmPayload
  bytes: FixedArray[UInt8, 64]
  len: UInt32
end

# 0x0B00 OP_WDDM_CREATE_STANDARD_SURFACE: [u32 width, u32 height, i32 vk_format, u32 usage] = 16 B
pub def encode_create_standard_surface(width: UInt32, height: UInt32, vk_format: Int32, usage: UInt32) -> EncodedWddmPayload
  mut b: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
  put_le_u32!(mut b, 0, width)
  put_le_u32!(mut b, 4, height)
  put_le_u32!(mut b, 8, vk_format.to_u32)
  put_le_u32!(mut b, 12, usage)
  EncodedWddmPayload.new(bytes: b, len: 16_u32)
end

# 0x0B01 OP_WDDM_PIN_SHARED_SURFACE / 0x0B02 OP_WDDM_RELEASE_SHARED_SURFACE: [u64 global_surf_id] = 8 B
pub def encode_surface_id(global_surf_id: UInt64) -> EncodedWddmPayload
  mut b: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
  put_le_u64!(mut b, 0, global_surf_id)
  EncodedWddmPayload.new(bytes: b, len: 8_u32)
end

# 0x0B03 OP_WDDM_SET_SCANOUT_MODE: [u32 width, u32 height, i32 vk_format] = 12 B
pub def encode_set_scanout_mode(width: UInt32, height: UInt32, vk_format: Int32) -> EncodedWddmPayload
  mut b: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
  put_le_u32!(mut b, 0, width)
  put_le_u32!(mut b, 4, height)
  put_le_u32!(mut b, 8, vk_format.to_u32)
  EncodedWddmPayload.new(bytes: b, len: 12_u32)
end

# 0x0B04 OP_WDDM_PRESENT_PRIMARY: [u64 global_surf_id, u64 present_id, u16 extra_flags] = 18 B
pub def encode_present_primary(global_surf_id: UInt64, present_id: UInt64, extra_flags: UInt16) -> EncodedWddmPayload
  mut b: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
  put_le_u64!(mut b, 0, global_surf_id)
  put_le_u64!(mut b, 8, present_id)
  put_le_u16!(mut b, 16, extra_flags)
  EncodedWddmPayload.new(bytes: b, len: 18_u32)
end

# 0x0B05 OP_WDDM_SUBMIT_DMA_BATCH:
#   [u32 node_ord, u16 sync_slot, u16 pad, u64 fence_val, u64 host_sem_id, u64 target_val] = 32 B
pub def encode_submit_dma_batch(
  node_ord: UInt32,
  sync_slot: UInt16,
  fence_val: UInt64,
  host_sem_id: UInt64,
  target_val: UInt64
) -> EncodedWddmPayload
  mut b: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
  put_le_u32!(mut b, 0, node_ord)
  put_le_u16!(mut b, 4, sync_slot)
  put_le_u16!(mut b, 6, 0_u16)
  put_le_u64!(mut b, 8, fence_val)
  put_le_u64!(mut b, 16, host_sem_id)
  put_le_u64!(mut b, 24, target_val)
  EncodedWddmPayload.new(bytes: b, len: 32_u32)
end

# 0x0B06 OP_WDDM_SIGNAL_FENCE: [u32 node_ord, u16 sync_slot, u16 pad, u64 fence_val] = 16 B
pub def encode_signal_fence(node_ord: UInt32, sync_slot: UInt16, fence_val: UInt64) -> EncodedWddmPayload
  mut b: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
  put_le_u32!(mut b, 0, node_ord)
  put_le_u16!(mut b, 4, sync_slot)
  put_le_u16!(mut b, 6, 0_u16)
  put_le_u64!(mut b, 8, fence_val)
  EncodedWddmPayload.new(bytes: b, len: 16_u32)
end

# 0x0B07 OP_WDDM_PREEMPT_ENGINE / 0x0B08 OP_WDDM_RESET_ENGINE: [u32 node_ord, u64 fence_val] = 12 B
pub def encode_engine_control(node_ord: UInt32, fence_val: UInt64) -> EncodedWddmPayload
  mut b: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
  put_le_u32!(mut b, 0, node_ord)
  put_le_u64!(mut b, 4, fence_val)
  EncodedWddmPayload.new(bytes: b, len: 12_u32)
end

# 0x0005 OP_CTRL_DESTROY_CONTEXT: [u64 context_id] = 8 B
pub def encode_destroy_context(context_id: UInt64) -> EncodedWddmPayload
  mut b: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
  put_le_u64!(mut b, 0, context_id)
  EncodedWddmPayload.new(bytes: b, len: 8_u32)
end

# Delegated Queue 0 (Q_KMD) reclamation payload: target_queue_id in [1..63] or RECLAIM_ALL_VM_QUEUES_ID.
pub def encode_reclaim_queue(target_queue_id: UInt64) -> EncodedWddmPayload
  encode_destroy_context(target_queue_id)
end

# ============================================================================
# 4. Lock-Free SHM Ring Enqueue Helper (Operates on Mapped BAR4 Kernel VA)
# ============================================================================

pub def shm_write_bytes_raw(dst_addr: UInt64, src: FixedArray[UInt8, 64], len: UInt32)
  mut i: UInt64 = 0_u64
  lim = if len.to_u64 > 64_u64 then 64_u64 else len.to_u64 end
  while i < lim
    Mem.volatile_write_u8(dst_addr + i, src[i.to_size])
    i += 1_u64
  end
end

pub def shm_write_pkt_header(
  dst_addr: UInt64,
  total_len: UInt32,
  opcode: UInt16,
  flags: UInt16,
  seq_id: UInt64,
  context_id: UInt64,
  payload_len: UInt32
)
  Mem.volatile_write_u32(dst_addr + 0_u64, total_len)
  Mem.volatile_write_u16(dst_addr + 4_u64, opcode)
  Mem.volatile_write_u16(dst_addr + 6_u64, flags)
  Mem.volatile_write_u64(dst_addr + 8_u64, seq_id)
  Mem.volatile_write_u64(dst_addr + 16_u64, context_id)
  Mem.volatile_write_u32(dst_addr + 24_u64, payload_len)
  Mem.volatile_write_u32(dst_addr + 28_u64, 0_u32) # crc32c = 0
end

# Writes strictly the 8-byte OP_NOP_PAD sentinel ([u32 pad_len, u16 0, u16 0]) matching helios-shm/src/ring.dm.
# Safe for any 8B-aligned tail_space >= 8 (including 8, 16, 24 bytes) with ZERO OOB write past ring end!
pub def shm_write_nop_pad(dst_addr: UInt64, pad_len: UInt32)
  Mem.volatile_write_u32(dst_addr + 0_u64, pad_len)
  Mem.volatile_write_u16(dst_addr + 4_u64, OP_NOP_PAD)
  Mem.volatile_write_u16(dst_addr + 6_u64, 0_u16)
end

# Lock-free SPSC packet push to Q_KMD (queue 0) in BAR4 SHM.
# Caller serializes Q_KMD producers via adapter spinlock if called from concurrent paths.
pub def shm_enqueue_kmd_packet(
  shm_base: UInt64,
  shm_size: UInt64,
  q_ctrl_addr: UInt64,
  ring_off: UInt64,
  ring_cap: UInt64,
  opcode: UInt16,
  flags: UInt16,
  seq_id: UInt64,
  context_id: UInt64,
  payload: EncodedWddmPayload
) -> Bool
  return false if shm_base == 0_u64 || ring_cap < 65536_u64 || ring_cap > 67108864_u64
  return false if (ring_cap % 8_u64) != 0_u64
  return false if ring_off > shm_size || ring_cap > shm_size - ring_off
  return false if payload.len > 64_u32

  head = Atomic.load_u64_relaxed(q_ctrl_addr + QPC_OFF_CMD_HEAD)
  tail = Atomic.load_u64_acquire(q_ctrl_addr + QPC_OFF_CMD_TAIL)
  return false if head < tail || head - tail > ring_cap
  return false if head > UInt64::MAX - ring_cap

  pkt_len = packet_aligned_len(payload.len.to_u64)
  return false if pkt_len > 32768_u64

  plan = ring_plan_write(head, tail, ring_cap, pkt_len)
  return false if !plan.can_write

  ring_base = shm_base + ring_off
  if plan.need_pad
    pad_addr = ring_base + plan.pad_offset
    shm_write_nop_pad(pad_addr, plan.pad_len.to_u32)
  end

  pkt_addr = ring_base + plan.pkt_offset
  shm_write_pkt_header(pkt_addr, pkt_len.to_u32, opcode, flags, seq_id, context_id, payload.len)
  if payload.len > 0_u32
    shm_write_bytes_raw(pkt_addr + 32_u64, payload.bytes, payload.len)
  end

  # Release-store head & produced_cmd_seq so host poller observes complete packet bytes!
  Atomic.store_u64_release(q_ctrl_addr + QPC_OFF_CMD_HEAD, plan.new_head)
  Atomic.store_u64_release(q_ctrl_addr + QPC_OFF_PRODUCED_CMD_SEQ, seq_id)
  true
end

pub struct ShmReplyU64Result
  found: Bool
  rc: Int32
  val: UInt64
end

# Lock-free SPSC CompRing consumer for Q_KMD sync RPC replies (wddm_rc_u64_reply: [rc: i32, val: u64]).
# Drains OP_NOP_PAD and stale sequence IDs until `expected_seq` is observed or ring is empty.
pub def shm_try_pop_kmd_reply_u64(
  shm_base: UInt64,
  shm_size: UInt64,
  q_ctrl_addr: UInt64,
  comp_off: UInt64,
  comp_cap: UInt64,
  expected_seq: UInt64
) -> ShmReplyU64Result
  not_found = ShmReplyU64Result.new(found: false, rc: 0_i32, val: 0_u64)
  return not_found if shm_base == 0_u64 || comp_cap < 65536_u64 || comp_cap > 67108864_u64
  return not_found if (comp_cap % 8_u64) != 0_u64
  return not_found if comp_off > shm_size || comp_cap > shm_size - comp_off

  mut tail = Atomic.load_u64_relaxed(q_ctrl_addr + QPC_OFF_COMP_TAIL)
  head = Atomic.load_u64_acquire(q_ctrl_addr + QPC_OFF_COMP_HEAD)
  return not_found if head < tail || head - tail > comp_cap

  ring_base = shm_base + comp_off
  mut steps: UInt32 = 0_u32
  while tail < head && steps < 64_u32
    steps += 1_u32
    off = tail % comp_cap
    rem = comp_cap - off
    if rem < 8_u64
      tail += rem
      Atomic.store_u64_release(q_ctrl_addr + QPC_OFF_COMP_TAIL, tail)
      next
    end
    pkt = ring_base + off
    # Read strictly the 8-byte prefix first so 8/16/24-byte OP_NOP_PAD wrap sentinels never read OOB!
    total_len = Mem.volatile_read_u32(pkt + 0_u64).to_u64
    op = Mem.volatile_read_u16(pkt + 4_u64)
    flags = Mem.volatile_read_u16(pkt + 6_u64)
    if op == OP_NOP_PAD
      if total_len < 8_u64 || total_len > rem || total_len > head - tail || (total_len % 8_u64) != 0_u64
        break
      end
      tail += total_len
      Atomic.store_u64_release(q_ctrl_addr + QPC_OFF_COMP_TAIL, tail)
      next
    end
    if rem < 32_u64 || total_len < 32_u64 || total_len > rem || total_len > head - tail
      break
    end
    seq = Mem.volatile_read_u64(pkt + 8_u64)
    pay_len = Mem.volatile_read_u32(pkt + 24_u64)

    # Read ALL payload bytes BEFORE releasing COMP_TAIL back to host producer!
    is_async = (flags & FLAG_ASYNC_EVENT) != 0_u16
    is_err = (flags & FLAG_ERROR) != 0_u16
    is_match = !is_async && seq == expected_seq
    mut out_rc: Int32 = -1_i32
    mut out_val: UInt64 = 0_u64
    if is_match && !is_err && pay_len >= 12_u32 && total_len >= 44_u64
      out_rc = Mem.volatile_read_u32(pkt + 32_u64).to_i32
      lo = Mem.volatile_read_u32(pkt + 36_u64).to_u64
      hi = Mem.volatile_read_u32(pkt + 40_u64).to_u64
      out_val = lo | (hi << 32_u64)
    end

    tail += total_len
    if seq != 0_u64
      Atomic.store_u64_release(q_ctrl_addr + QPC_OFF_CONSUMED_COMP_SEQ, seq)
    end
    Atomic.store_u64_release(q_ctrl_addr + QPC_OFF_COMP_TAIL, tail)

    if is_match
      return ShmReplyU64Result.new(found: true, rc: out_rc, val: out_val)
    end
  end
  not_found
end

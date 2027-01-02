# Helios SHM — Lock-Free SPSC Packet Ring Producer & Consumer (`no_alloc`)
# Owns:    RingProducer, RingConsumer, Castagnoli CRC32C, dst-aligned 64B burst copies
# Flow:    region.dm & ICD/host transports -> ring -> SHM CmdRing / CompRing
# Failure: rejects corrupt cursors, CRC mismatches & malformed headers via ShmFault
# Debug:   HELIOS_DEBUG=shm (verified wrap-around & alignment contracts in specs.lock)

module HeliosShmRing
no_alloc

import constants as c
import layout as layout
import doorbell as db
import std.core.checksum as checksum
import std.core.endian as endian

# ============================================================================
# 1. Fault & Direction Types (`no_alloc`)
# ============================================================================

pub enum ShmFault =
  | CorruptCursor
  | InvalidPadSentinel
  | MalformedPacket
  | ForbiddenCompressedOnShm
  | CrcMismatch(UInt32, UInt32)
  | CorruptArenaCursor
  | InvalidArenaRef

pub enum RingPushErr =
  | InvalidPacket
  | PacketTooLarge(UInt64, UInt64)
  | Timeout
  | Fault(ShmFault)

pub enum RingDirection = Cmd | Comp

# ============================================================================
# 2. Formally Verified SPSC Ring Masking, Wrap-Around & Validation Theorems
# ============================================================================

pub verified total def ring_mask(cap: UInt64) -> res: UInt64
  requires cap >= 65536_u64 && cap <= 4294967296_u64 && (cap & (cap - 1_u64)) == 0_u64
  ensures  res == cap - 1_u64 && (cap & res) == 0_u64 && res >= 65535_u64

  cap - 1_u64
end

pub verified total def ring_offset_aligned(cursor: UInt64, cap: UInt64) -> res: UInt64
  requires cap == 65536_u64 || cap == 262144_u64 || cap == 1048576_u64 || cap == 2097152_u64 || cap == 4194304_u64
  requires (cursor % 8_u64) == 0_u64
  ensures  res < cap && (res % 8_u64) == 0_u64 && (res & 7_u64) == 0_u64

  if cap == 65536_u64
    cursor & 65535_u64
  elsif cap == 262144_u64
    cursor & 262143_u64
  elsif cap == 1048576_u64
    cursor & 1048575_u64
  elsif cap == 2097152_u64
    cursor & 2097151_u64
  else
    cursor & 4194303_u64
  end
end

# Proves the L1 invariant: for any 8-byte-aligned offset `< cap` inside an 8-byte-aligned ring,
# remaining tail space `rem = cap - off` is ALWAYS `>= 8`, so the 8-byte OP_NOP_PAD sentinel fits!
pub verified total def ring_tail_rem(off: UInt64, cap: UInt64) -> res: UInt64
  requires cap >= 65536_u64 && cap <= 4294967296_u64 && (cap % 8_u64) == 0_u64
  requires off < cap && (off % 8_u64) == 0_u64
  ensures  res >= 8_u64 && res <= cap && off + res == cap && (res % 8_u64) == 0_u64

  cap - off
end

pub verified total def ring_push_wraps?(off: UInt64, aligned_size: UInt64, cap: UInt64) -> res: Bool
  requires cap >= 65536_u64 && cap <= 4294967296_u64
  requires off < cap && aligned_size <= cap / 4_u64
  ensures  res == (off + aligned_size > cap)

  off + aligned_size > cap
end

pub verified total def ring_push_needed(off: UInt64, aligned_size: UInt64, cap: UInt64) -> res: UInt64
  requires cap >= 65536_u64 && cap <= 4294967296_u64 && (cap % 8_u64) == 0_u64
  requires off < cap && (off % 8_u64) == 0_u64
  requires aligned_size >= 32_u64 && aligned_size <= cap / 4_u64 && (aligned_size % 8_u64) == 0_u64
  ensures  (res % 8_u64) == 0_u64
  ensures  res >= aligned_size && res <= cap + aligned_size
  ensures  (off + aligned_size <= cap ==> res == aligned_size)
  ensures  (off + aligned_size > cap ==> res == (cap - off) + aligned_size)

  if off + aligned_size > cap
    (cap - off) + aligned_size
  else
    aligned_size
  end
end

pub verified total def ring_free_space(used: UInt64, cap: UInt64) -> res: UInt64
  requires used <= cap
  ensures  res <= cap && res + used == cap

  cap - used
end

pub verified total def ring_has_space?(used: UInt64, cap: UInt64, needed: UInt64) -> res: Bool
  ensures res ==> (used <= cap && cap - used >= needed)
  ensures used > cap ==> !res

  used <= cap && (cap - used) >= needed
end

pub verified total def ring_validate_pad_sentinel?(
  flags: UInt64,
  total_len: UInt64,
  rem: UInt64,
  used: UInt64
) -> res: Bool
  requires rem >= 8_u64
  ensures  res ==> (flags == 0_u64 && total_len == rem && total_len <= used && total_len >= 8_u64)

  flags == 0_u64 && total_len == rem && total_len <= used
end

pub verified total def ring_validate_packet_prefix?(
  total_len: UInt64,
  max_inline: UInt64,
  used: UInt64,
  off: UInt64,
  cap: UInt64
) -> res: Bool
  requires cap >= 65536_u64 && cap <= 4294967296_u64
  requires off < cap && max_inline <= cap / 4_u64
  ensures  res ==> (total_len >= 32_u64 && total_len <= max_inline && (total_len % 8_u64) == 0_u64 && total_len <= used && off + total_len <= cap)

  total_len >= 32_u64 &&
  total_len <= max_inline &&
  (total_len % 8_u64) == 0_u64 &&
  total_len <= used &&
  off + total_len <= cap
end

pub verified total def ring_next_seq(cur: UInt64) -> res: UInt64
  ensures res >= 1_u64
  ensures (cur < UInt64::MAX ==> res == cur + 1_u64)
  ensures (cur == UInt64::MAX ==> res == 1_u64)

  if cur == UInt64::MAX
    1_u64
  else
    cur + 1_u64
  end
end

# ============================================================================
# 3. 4x-Unrolled Volatile Copy-In / Copy-Out Primitives (Zero &T Aliasing)
#    Enforces single-read volatile copy-out from untrusted SHM and volatile copy-in
#    into exclusive SPSC producer spans.
# ============================================================================

const COPY_PREFETCH_LOOKAHEAD: UInt64 = 256_u64
const COPY_LANE_1_OFF: UInt64 = 8_u64
const COPY_LANE_2_OFF: UInt64 = 16_u64
const COPY_LANE_3_OFF: UInt64 = 24_u64
const COPY_LANE_4_OFF: UInt64 = 32_u64
const COPY_LANE_5_OFF: UInt64 = 40_u64
const COPY_LANE_6_OFF: UInt64 = 48_u64
const COPY_LANE_7_OFF: UInt64 = 56_u64
const RING_PREFIX_SIZE: UInt64 = 8_u64

pub def volatile_copy_out_addr(src_addr: UInt64, dst_addr: UInt64, len: UInt64)
  src = src_addr
  dst = dst_addr
  rem = len

  # Align `dst` to 8 bytes first so 2-part writes (e.g. 20B/28B header + MiB payload)
  # ALWAYS hit the 64-byte unrolled burst loop instead of falling back to 1B scalar copy!
  if rem >= 16_u64 && (dst & 7_u64) != 0_u64
    lead = 8_u64 - (dst & 7_u64)
    while lead > 0_u64
      Mem.volatile_write_u8(dst, Mem.volatile_read_u8(src))
      src += 1_u64
      dst += 1_u64
      rem -= 1_u64
      lead -= 1_u64
    end
  end

  if (dst & 7_u64) == 0_u64
    chunks64 = rem / 64_u64
    while chunks64 > 0_u64
      if chunks64 > 4_u64
        Mem.prefetch_read(src + COPY_PREFETCH_LOOKAHEAD, 3)
      end
      v0 = Mem.volatile_read_u64(src)
      v1 = Mem.volatile_read_u64(src + COPY_LANE_1_OFF)
      v2 = Mem.volatile_read_u64(src + COPY_LANE_2_OFF)
      v3 = Mem.volatile_read_u64(src + COPY_LANE_3_OFF)
      v4 = Mem.volatile_read_u64(src + COPY_LANE_4_OFF)
      v5 = Mem.volatile_read_u64(src + COPY_LANE_5_OFF)
      v6 = Mem.volatile_read_u64(src + COPY_LANE_6_OFF)
      v7 = Mem.volatile_read_u64(src + COPY_LANE_7_OFF)
      Mem.volatile_write_u64(dst, v0)
      Mem.volatile_write_u64(dst + COPY_LANE_1_OFF, v1)
      Mem.volatile_write_u64(dst + COPY_LANE_2_OFF, v2)
      Mem.volatile_write_u64(dst + COPY_LANE_3_OFF, v3)
      Mem.volatile_write_u64(dst + COPY_LANE_4_OFF, v4)
      Mem.volatile_write_u64(dst + COPY_LANE_5_OFF, v5)
      Mem.volatile_write_u64(dst + COPY_LANE_6_OFF, v6)
      Mem.volatile_write_u64(dst + COPY_LANE_7_OFF, v7)
      src += 64_u64
      dst += 64_u64
      chunks64 -= 1_u64
    end
    rem = rem & 63_u64

    qwords = rem / 8_u64
    while qwords > 0_u64
      v = Mem.volatile_read_u64(src)
      Mem.volatile_write_u64(dst, v)
      src += 8_u64
      dst += 8_u64
      qwords -= 1_u64
    end
    rem = rem & 7_u64
  end

  while rem > 0_u64
    b = Mem.volatile_read_u8(src)
    Mem.volatile_write_u8(dst, b)
    src += 1_u64
    dst += 1_u64
    rem -= 1_u64
  end
end

pub def volatile_copy_in_addr(dst_addr: UInt64, src_addr: UInt64, len: UInt64)
  volatile_copy_out_addr(src_addr, dst_addr, len)
end

pub def volatile_zero_addr(dst_addr: UInt64, count: UInt64)
  mut dst = dst_addr
  mut rem = count
  if (dst & 7_u64) == 0_u64
    while rem >= 32_u64
      Mem.volatile_write_u64(dst, 0_u64)
      Mem.volatile_write_u64(dst + COPY_LANE_1_OFF, 0_u64)
      Mem.volatile_write_u64(dst + COPY_LANE_2_OFF, 0_u64)
      Mem.volatile_write_u64(dst + COPY_LANE_3_OFF, 0_u64)
      dst += 32_u64
      rem -= 32_u64
    end
    while rem >= 8_u64
      Mem.volatile_write_u64(dst, 0_u64)
      dst += 8_u64
      rem -= 8_u64
    end
  end
  while rem > 0_u64
    Mem.volatile_write_u8(dst, 0_u8)
    dst += 1_u64
    rem -= 1_u64
  end
end

# Computes Castagnoli CRC32C (hardware SSE4.2 / ARMv8-CRC via `dispatch cpu` in std.core.checksum).
pub def crc32c_bytes(data: Bytes) -> UInt32
  checksum.crc32c(data)
end

pub def crc32c_addr(addr: UInt64, len: UInt64) -> UInt32
  return 0_u32 if len == 0_u64
  # Castagnoli CRC32C over private host-owned address `[addr .. addr + len)`.
  # Hardware SSE4.2 (`CRC32Q`/`CRC32B`) on x86_64 and ARMv8-CRC on ARM64 via `dispatch cpu`.
  dispatch cpu
    when x86_64("sse4.2")
      crc: UInt32 = 0xFFFFFFFF_u32
      i: UInt64 = 0_u64
      while i + 8_u64 <= len
        w = Mem.volatile_read_u64(addr + i)
        crc = CryptoHw.crc32c_u64(crc, w)
        i += 8_u64
      end
      while i < len
        crc = CryptoHw.crc32c_u8(crc, Mem.volatile_read_u8(addr + i))
        i += 1_u64
      end
      crc ^ 0xFFFFFFFF_u32
    when aarch64("crc")
      crc: UInt32 = 0xFFFFFFFF_u32
      i: UInt64 = 0_u64
      while i + 8_u64 <= len
        w = Mem.volatile_read_u64(addr + i)
        crc = CryptoHw.crc32c_u64(crc, w)
        i += 8_u64
      end
      while i < len
        crc = CryptoHw.crc32c_u8(crc, Mem.volatile_read_u8(addr + i))
        i += 1_u64
      end
      crc ^ 0xFFFFFFFF_u32
    else
      crc32c_addr_sw(addr, len)
  end
end

def crc32c_addr_sw(addr: UInt64, len: UInt64) -> UInt32
  return 0_u32 if len == 0_u64
  nib: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
  nib[0]  = 0x00000000_u32
  nib[1]  = 0x105EC76F_u32
  nib[2]  = 0x20BD8EDE_u32
  nib[3]  = 0x30E349B1_u32
  nib[4]  = 0x417B1DBC_u32
  nib[5]  = 0x5125DAD3_u32
  nib[6]  = 0x61C69362_u32
  nib[7]  = 0x7198540D_u32
  nib[8]  = 0x82F63B78_u32
  nib[9]  = 0x92A8FC17_u32
  nib[10] = 0xA24BB5A6_u32
  nib[11] = 0xB21572C9_u32
  nib[12] = 0xC38D26C4_u32
  nib[13] = 0xD3D3E1AB_u32
  nib[14] = 0xE330A81A_u32
  nib[15] = 0xF36E6F75_u32

  crc: UInt32 = 0xFFFFFFFF_u32
  i: UInt64 = 0_u64
  while i < len
    b = Mem.volatile_read_u8(addr + i).to_u32
    crc = (crc >> 4_u32) ^ nib[((crc ^ b) & 15_u32).to_size]
    crc = (crc >> 4_u32) ^ nib[((crc ^ (b >> 4_u32)) & 15_u32).to_size]
    i += 1_u64
  end
  crc ^ 0xFFFFFFFF_u32
end

# ============================================================================
# 4. Internal Control-Block Field Address Resolution
# ============================================================================

struct RingCtrlAddrs
  head_addr: UInt64
  tail_addr: UInt64
  prod_seq_addr: UInt64
  cons_seq_addr: UInt64
  prod_state_addr: UInt64
  cons_state_addr: UInt64
  kicks_addr: UInt64
end

def resolve_ctrl_addrs(ctrl_addr: UInt64, direction: RingDirection) -> RingCtrlAddrs
  match direction
    when RingDirection::Cmd then
      RingCtrlAddrs.new(
        head_addr: ctrl_addr + c.QPC_OFF_CMD_HEAD,
        tail_addr: ctrl_addr + c.QPC_OFF_CMD_TAIL,
        prod_seq_addr: ctrl_addr + c.QPC_OFF_PRODUCED_CMD_SEQ,
        cons_seq_addr: ctrl_addr + c.QPC_OFF_CONSUMED_CMD_SEQ,
        prod_state_addr: ctrl_addr + c.QPC_OFF_CMD_PROD_STATE,
        cons_state_addr: ctrl_addr + c.QPC_OFF_CMD_CONS_STATE,
        kicks_addr: ctrl_addr + c.QPC_OFF_CMD_DOORBELL_KICKS
      )
    when RingDirection::Comp then
      RingCtrlAddrs.new(
        head_addr: ctrl_addr + c.QPC_OFF_COMP_HEAD,
        tail_addr: ctrl_addr + c.QPC_OFF_COMP_TAIL,
        prod_seq_addr: ctrl_addr + c.QPC_OFF_PRODUCED_COMP_SEQ,
        cons_seq_addr: ctrl_addr + c.QPC_OFF_CONSUMED_COMP_SEQ,
        prod_state_addr: ctrl_addr + c.QPC_OFF_COMP_PROD_STATE,
        cons_state_addr: ctrl_addr + c.QPC_OFF_COMP_CONS_STATE,
        kicks_addr: ctrl_addr + c.QPC_OFF_COMP_DOORBELL_KICKS
      )
  end
end

# ============================================================================
# 5. Lock-Free SPSC RingProducer (`no_alloc`)
# ============================================================================

pub struct RingProducer
  ctrl_addr: UInt64
  buf_addr: UInt64
  capacity: UInt64
  mask: UInt64
  max_inline_packet_bytes: UInt32
  queue_id: UInt32
  direction: RingDirection
  local_head: UInt64
  cached_tail: UInt64
  next_seq: UInt64
  doorbell_cfg: db.DoorbellConfig
  kicker: db.DoorbellKicker
  verify_crc: Bool
end

impl RingProducer
  pub def create(
    ctrl_addr: UInt64,
    buf_addr: UInt64,
    capacity: UInt64,
    max_inline_packet_bytes: UInt32,
    queue_id: UInt32,
    direction: RingDirection,
    doorbell_cfg: db.DoorbellConfig,
    kicker: db.DoorbellKicker
  ) -> Result[RingProducer, ShmFault]
    if !c.valid_ring_capacity?(capacity)
      return Err(ShmFault::CorruptCursor)
    end
    if max_inline_packet_bytes < 32_u32 ||
       max_inline_packet_bytes > c.MAX_INLINE_PACKET_CAP ||
       max_inline_packet_bytes.to_u64 > capacity / 4_u64
      return Err(ShmFault::MalformedPacket)
    end
    addrs = resolve_ctrl_addrs(ctrl_addr, direction)
    head = Atomic.load_u64_acquire(addrs.head_addr)
    tail = Atomic.load_u64_acquire(addrs.tail_addr)
    prod_seq = Atomic.load_u64_acquire(addrs.prod_seq_addr)
    if (head & 7_u64) != 0_u64 || (tail & 7_u64) != 0_u64
      return Err(ShmFault::CorruptCursor)
    end
    Ok(RingProducer.new(
      ctrl_addr: ctrl_addr,
      buf_addr: buf_addr,
      capacity: capacity,
      mask: ring_mask(capacity),
      max_inline_packet_bytes: max_inline_packet_bytes,
      queue_id: queue_id,
      direction: direction,
      local_head: head,
      cached_tail: tail,
      next_seq: ring_next_seq(prod_seq),
      doorbell_cfg: doorbell_cfg,
      kicker: kicker,
      verify_crc: false
    ))
  end

  pub def set_crc_enabled!(enabled: Bool)
    @verify_crc = enabled
  end

  pub def queue_id -> UInt32 = @queue_id
  pub def capacity -> UInt64 = @capacity
  pub def max_inline_packet_bytes -> UInt32 = @max_inline_packet_bytes
  pub def local_head -> UInt64 = @local_head

  pub def alloc_seq! -> UInt64
    s = @next_seq
    @next_seq = ring_next_seq(@next_seq)
    s
  end

  pub def consumed_seq -> UInt64
    addrs = resolve_ctrl_addrs(@ctrl_addr, @direction)
    Atomic.load_u64_acquire(addrs.cons_seq_addr)
  end

  # Non-blocking lock-free SPSC enqueue from raw source address `[payload_addr .. +payload_len)`.
  # Returns `Ok(true)` if enqueued, `Ok(false)` if ring lacks space, or `Err(RingPushErr)`.
  pub def try_push_raw!(
    opcode: UInt16,
    flags: UInt16,
    seq_id: UInt64,
    context_id: UInt64,
    payload_addr: UInt64,
    payload_len: UInt64
  ) -> Result[Bool, RingPushErr]
    if opcode == c.OP_NOP_PAD
      return Err(RingPushErr::InvalidPacket)
    end
    if (flags & c.FLAG_COMPRESSED) != 0_u16
      return Err(RingPushErr::InvalidPacket)
    end
    if payload_len > 4294967295_u64
      return Err(RingPushErr::InvalidPacket)
    end
    if payload_len > 262112_u64
      return Err(RingPushErr::PacketTooLarge(32_u64 + payload_len, @max_inline_packet_bytes.to_u64))
    end
    aligned_size = layout.shm_packet_total_len(payload_len)
    if aligned_size > @max_inline_packet_bytes.to_u64
      return Err(RingPushErr::PacketTooLarge(aligned_size, @max_inline_packet_bytes.to_u64))
    end
    if (@local_head & 7_u64) != 0_u64
      return Err(RingPushErr::Fault(ShmFault::CorruptCursor))
    end

    off = @local_head & @mask
    rem = @capacity - off
    wraps = off + aligned_size > @capacity
    needed = if wraps then rem + aligned_size else aligned_size end

    addrs = resolve_ctrl_addrs(@ctrl_addr, @direction)
    used = @local_head - @cached_tail
    if !ring_has_space?(used, @capacity, needed)
      @cached_tail = Atomic.load_u64_acquire(addrs.tail_addr)
      if (@cached_tail & 7_u64) != 0_u64
        return Err(RingPushErr::Fault(ShmFault::CorruptCursor))
      end
      used2 = @local_head - @cached_tail
      if used2 > @capacity
        return Err(RingPushErr::Fault(ShmFault::CorruptCursor))
      end
      if (@capacity - used2) < needed
        return Ok(false)
      end
    end

    crc = if @verify_crc && payload_len > 0_u64 then crc32c_addr(payload_addr, payload_len) else 0_u32 end
    hdr = layout.HeliosPacketHeader.new_shm(opcode, flags, seq_id, context_id, payload_len.to_u32, crc)
    hdr_bytes = hdr.to_le_bytes
    pad_bytes = aligned_size - (c.HELIOS_PACKET_HEADER_SIZE + payload_len)

    if wraps
      # Write 8-byte OP_NOP_PAD wrap-around sentinel at `off`
      rem_le = endian.write_le_u32(rem.to_u32)
      for pi in 0...4
        Mem.volatile_write_u8(@buf_addr + off + pi.to_u64, rem_le[pi])
      end
      for zi in 4...8
        Mem.volatile_write_u8(@buf_addr + off + zi.to_u64, 0_u8)
      end

      write_hdr_volatile(@buf_addr, hdr_bytes)
      if payload_len > 0_u64
        volatile_copy_in_addr(@buf_addr + c.HELIOS_PACKET_HEADER_SIZE, payload_addr, payload_len)
      end
      volatile_zero_addr(@buf_addr + c.HELIOS_PACKET_HEADER_SIZE + payload_len, pad_bytes)
    else
      dst = @buf_addr + off
      write_hdr_volatile(dst, hdr_bytes)
      if payload_len > 0_u64
        volatile_copy_in_addr(dst + c.HELIOS_PACKET_HEADER_SIZE, payload_addr, payload_len)
      end
      volatile_zero_addr(dst + c.HELIOS_PACKET_HEADER_SIZE + payload_len, pad_bytes)
    end

    new_head = @local_head + needed
    @local_head = new_head
    if seq_id != 0_u64
      Atomic.store_u64_relaxed(addrs.prod_seq_addr, seq_id)
    end
    db.wc_store_fence
    Atomic.store_u64_release(addrs.head_addr, new_head)
    db.wc_store_fence

    db.notify_consumer_if_sleeping(
      addrs.cons_state_addr,
      addrs.kicks_addr,
      @doorbell_cfg.mode,
      @queue_id,
      @kicker
    )
    Ok(true)
  end

  # Blocking enqueue with symmetric Dekker backpressure (`PROD_STATE_WAITING_FOR_SPACE`).
  pub def push_blocking_raw!(
    opcode: UInt16,
    flags: UInt16,
    seq_id: UInt64,
    context_id: UInt64,
    payload_addr: UInt64,
    payload_len: UInt64,
    has_timeout: Bool,
    timeout_ns: UInt64
  ) -> Result[Unit, RingPushErr]
    while true
      pushed = try try_push_raw!(opcode, flags, seq_id, context_id, payload_addr, payload_len)
      return Ok(Unit) if pushed

      aligned_size = layout.shm_packet_total_len(payload_len)
      if (@local_head & 7_u64) != 0_u64
        return Err(RingPushErr::Fault(ShmFault::CorruptCursor))
      end
      off = @local_head & @mask
      needed = if off + aligned_size > @capacity then (@capacity - off) + aligned_size else aligned_size end
      addrs = resolve_ctrl_addrs(@ctrl_addr, @direction)
      if !db.wait_for_space(
        addrs.tail_addr,
        @local_head,
        @capacity,
        needed,
        addrs.prod_state_addr,
        @doorbell_cfg,
        @queue_id,
        @kicker,
        has_timeout,
        timeout_ns
      )
        return Err(RingPushErr::Timeout)
      end
      @cached_tail = Atomic.load_u64_acquire(addrs.tail_addr)
    end
    Ok(Unit)
  end
end

def write_hdr_volatile(dst_addr: UInt64, hdr_bytes: FixedArray[UInt8, 32])
  for i in 0...32
    Mem.volatile_write_u8(dst_addr + i.to_u64, hdr_bytes[i])
  end
end

# ============================================================================
# 6. Lock-Free SPSC RingConsumer (`no_alloc`, Strict Copy-Before-Validate TOCTOU)
# ============================================================================

pub struct RingConsumer
  ctrl_addr: UInt64
  buf_addr: UInt64
  capacity: UInt64
  mask: UInt64
  max_inline_packet_bytes: UInt32
  queue_id: UInt32
  direction: RingDirection
  local_tail: UInt64
  doorbell_cfg: db.DoorbellConfig
  kicker: db.DoorbellKicker
  enforce_crc: Bool
end

impl RingConsumer
  pub def create(
    ctrl_addr: UInt64,
    buf_addr: UInt64,
    capacity: UInt64,
    max_inline_packet_bytes: UInt32,
    queue_id: UInt32,
    direction: RingDirection,
    doorbell_cfg: db.DoorbellConfig,
    kicker: db.DoorbellKicker
  ) -> Result[RingConsumer, ShmFault]
    if !c.valid_ring_capacity?(capacity)
      return Err(ShmFault::CorruptCursor)
    end
    if max_inline_packet_bytes < 32_u32 ||
       max_inline_packet_bytes > c.MAX_INLINE_PACKET_CAP ||
       max_inline_packet_bytes.to_u64 > capacity / 4_u64
      return Err(ShmFault::MalformedPacket)
    end
    addrs = resolve_ctrl_addrs(ctrl_addr, direction)
    tail = Atomic.load_u64_acquire(addrs.tail_addr)
    if (tail & 7_u64) != 0_u64
      return Err(ShmFault::CorruptCursor)
    end
    Ok(RingConsumer.new(
      ctrl_addr: ctrl_addr,
      buf_addr: buf_addr,
      capacity: capacity,
      mask: ring_mask(capacity),
      max_inline_packet_bytes: max_inline_packet_bytes,
      queue_id: queue_id,
      direction: direction,
      local_tail: tail,
      doorbell_cfg: doorbell_cfg,
      kicker: kicker,
      enforce_crc: false
    ))
  end

  pub def set_enforce_crc!(enforce: Bool)
    @enforce_crc = enforce
  end

  pub def queue_id -> UInt32 = @queue_id
  pub def capacity -> UInt64 = @capacity
  pub def local_tail -> UInt64 = @local_tail
  pub def max_inline_packet_bytes -> UInt32 = @max_inline_packet_bytes
  pub def doorbell_config -> db.DoorbellConfig = @doorbell_cfg

  pub def set_doorbell_config!(cfg: db.DoorbellConfig)
    @doorbell_cfg = cfg
  end

  # Resynchronizes consumer `local_tail` and shared `tail` to current `head`, snapping any
  # corrupt unaligned `head` forward to an 8-byte boundary via CAS loop, and waking any
  # space-waiting producer.
  pub def resync_drop_pending!
    addrs = resolve_ctrl_addrs(@ctrl_addr, @direction)
    raw_head = Atomic.load_u64_acquire(addrs.head_addr)
    aligned_head = raw_head
    while true
      aligned = c.align_up_8_wrapping(raw_head)
      if aligned == raw_head
        aligned_head = aligned
        break
      end
      if Atomic.cas_u64(addrs.head_addr, raw_head, aligned)
        aligned_head = aligned
        break
      end
      raw_head = Atomic.load_u64_acquire(addrs.head_addr)
    end
    @local_tail = aligned_head
    Atomic.store_u64_release(addrs.tail_addr, aligned_head)
    db.wc_store_fence
    db.notify_producer_if_waiting(
      addrs.prod_state_addr,
      @doorbell_cfg.mode,
      @queue_id,
      @kicker
    )
  end

  pub def publish_consumed_seq!(seq: UInt64)
    addrs = resolve_ctrl_addrs(@ctrl_addr, @direction)
    Atomic.store_u64_release(addrs.cons_seq_addr, seq)
    db.wc_store_fence
  end

  def read_prefix_into_stack(off: UInt64) -> (FixedArray[UInt8, 8], UInt32, UInt16, UInt16)
    prefix: FixedArray[UInt8, 8] = FixedArray.filled(0_u8)
    for pi in 0...8
      prefix[pi] = Mem.volatile_read_u8(@buf_addr + off + pi.to_u64)
    end
    total_len = endian.pack_le_u32(
      prefix[0].to_u64 & 255_u64,
      prefix[1].to_u64 & 255_u64,
      prefix[2].to_u64 & 255_u64,
      prefix[3].to_u64 & 255_u64
    ).to_u32
    opcode = endian.pack_le_u16(prefix[4].to_u64 & 255_u64, prefix[5].to_u64 & 255_u64).to_u16
    flags = endian.pack_le_u16(prefix[6].to_u64 & 255_u64, prefix[7].to_u64 & 255_u64).to_u16
    (prefix, total_len, opcode, flags)
  end

  def publish_tail_and_notify!(addrs: RingCtrlAddrs, advance_bytes: UInt64)
    @local_tail += advance_bytes
    Atomic.store_u64_release(addrs.tail_addr, @local_tail)
    db.wc_store_fence
    db.notify_producer_if_waiting(addrs.prod_state_addr, @doorbell_cfg.mode, @queue_id, @kicker)
  end

  def parse_and_validate_popped_header(dst_addr: UInt64, total_u64: UInt64) -> Result[layout.HeliosPacketHeader, ShmFault]
    hdr_arr: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
    for hi in 0...32
      hdr_arr[hi] = Mem.volatile_read_u8(dst_addr + hi.to_u64)
    end
    header = layout.HeliosPacketHeader.from_le_bytes(hdr_arr)
    return Err(ShmFault::MalformedPacket) if header.payload_len.to_u64 > 262112_u64
    return Err(ShmFault::MalformedPacket) if layout.shm_packet_total_len(header.payload_len.to_u64) != header.total_len.to_u64
    return Err(ShmFault::ForbiddenCompressedOnShm) if (header.flags & c.FLAG_COMPRESSED) != 0_u16
    return Err(ShmFault::MalformedPacket) if (header.flags & c.FLAG_BULK_REF) != 0_u16 && header.payload_len != 16_u32
    return Err(ShmFault::MalformedPacket) if c.HELIOS_PACKET_HEADER_SIZE + header.payload_len.to_u64 > total_u64
    if header.crc32c != 0_u32 || @enforce_crc
      actual = crc32c_addr(dst_addr + c.HELIOS_PACKET_HEADER_SIZE, header.payload_len.to_u64)
      return Err(ShmFault::CrcMismatch(header.crc32c, actual)) if actual != header.crc32c
    end
    Ok(header)
  end

  # Non-blocking single-packet TOCTOU-safe copy-out into caller-owned private buffer
  # `[dst_addr .. dst_addr + dst_cap)` (requires `dst_cap >= max_inline_packet_bytes`).
  # On `Ok(Some(header))`, `[dst_addr .. dst_addr + 32 + header.payload_len)` holds the
  # validated 32-byte header followed immediately by exact payload bytes.
  pub def try_pop_into!(dst_addr: UInt64, dst_cap: UInt64) -> Result[Option[layout.HeliosPacketHeader], ShmFault]
    addrs = resolve_ctrl_addrs(@ctrl_addr, @direction)
    while true
      return Err(ShmFault::CorruptCursor) if (@local_tail & 7_u64) != 0_u64
      obs_head = Atomic.load_u64_acquire(addrs.head_addr)
      used = obs_head - @local_tail
      return Ok(None) if used == 0_u64
      return Err(ShmFault::CorruptCursor) if used > @capacity

      off = @local_tail & @mask
      rem = @capacity - off
      (prefix, total_len, opcode, flags) = read_prefix_into_stack(off)

      if opcode == c.OP_NOP_PAD
        if !ring_validate_pad_sentinel?(flags.to_u64, total_len.to_u64, rem, used)
          return Err(ShmFault::InvalidPadSentinel)
        end
        publish_tail_and_notify!(addrs, total_len.to_u64)
        next
      end

      total_u64 = total_len.to_u64
      if !ring_validate_packet_prefix?(total_u64, @max_inline_packet_bytes.to_u64, used, off, @capacity)
        return Err(ShmFault::MalformedPacket)
      end
      return Err(ShmFault::MalformedPacket) if total_u64 > dst_cap

      # Copy prefix (0..8) + remaining bytes (8..total_len) ONCE into private dst.
      for ki in 0...8
        Mem.volatile_write_u8(dst_addr + ki.to_u64, prefix[ki])
      end
      volatile_copy_out_addr(@buf_addr + off + RING_PREFIX_SIZE, dst_addr + RING_PREFIX_SIZE, total_u64 - RING_PREFIX_SIZE)
      publish_tail_and_notify!(addrs, total_u64)

      header = try parse_and_validate_popped_header(dst_addr, total_u64)
      return Ok(Some(header))
    end
    Ok(None)
  end

  # Blocking pop using adaptive spin-then-sleep Dekker doorbell.
  pub def pop_blocking_into!(
    dst_addr: UInt64,
    dst_cap: UInt64,
    has_timeout: Bool,
    timeout_ns: UInt64
  ) -> Result[Option[layout.HeliosPacketHeader], ShmFault]
    first = try try_pop_into!(dst_addr, dst_cap)
    match first
      when Some(h) then return Ok(Some(h))
      when None then
    end
    addrs = resolve_ctrl_addrs(@ctrl_addr, @direction)
    if !db.wait_for_data(
      addrs.head_addr,
      @local_tail,
      addrs.cons_state_addr,
      @doorbell_cfg,
      @queue_id,
      @kicker,
      has_timeout,
      timeout_ns
    )
      return Ok(None)
    end
    try_pop_into!(dst_addr, dst_cap)
  end
end

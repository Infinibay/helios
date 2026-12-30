# Helios SHM — Lock-Free Bulk Data Arena Producer & Consumer (`no_alloc`)
# Owns:    BulkArena FIFO sub-arena cursors, zero-copy peek/commit, single-copy 2-part writes
# Flow:    helios-{vk-icd,cuda-icd,host} -> helios_shm.arena -> BAR2 / memfd SHM
# Failure: rejects corrupt/unaligned cursors, epoch mismatch, and oversized slices cleanly
# Debug:   HELIOS_DEBUG=shm (verified contracts locked in helios-shm/specs.lock)

module HeliosShmArena
no_alloc

import constants as c
import layout as layout
import doorbell as db
import ring as ring
import std.core.cpu as cpu
import std.sync.thread as thread

# ============================================================================
# 1. Formally Verified Bulk Arena Alignment, Wrap, FIFO & Underflow Theorems
# ============================================================================

pub verified total def arena_max_slice_len(cap: UInt64) -> res: UInt64
  requires cap >= 8192_u64 && cap <= 4294967296_u64
  ensures  res >= 4096_u64 && res <= cap / 2_u64 && res <= 4294967295_u64

  half = cap / 2_u64
  if half > 4294967295_u64
    4294967295_u64
  else
    half
  end
end

pub verified total def arena_alloc_len(data_len: UInt64) -> res: UInt64
  requires data_len >= 1_u64 && data_len <= 2147483648_u64
  ensures  res >= data_len && res < data_len + 64_u64 && (res % 64_u64) == 0_u64

  c.align_up_64_u64(data_len)
end

pub verified total def arena_write_offset(off: UInt64, alloc_len: UInt64, cap: UInt64) -> res: UInt64
  requires cap >= 8192_u64 && cap <= 4294967296_u64 && (cap % 64_u64) == 0_u64
  requires off < cap && (off % 64_u64) == 0_u64
  requires alloc_len >= 64_u64 && alloc_len <= cap / 2_u64 && (alloc_len % 64_u64) == 0_u64
  ensures  res + alloc_len <= cap && (res % 64_u64) == 0_u64
  ensures  (off + alloc_len <= cap ==> res == off)
  ensures  (off + alloc_len > cap ==> res == 0_u64)

  if off + alloc_len > cap
    0_u64
  else
    off
  end
end

pub verified total def arena_write_needed(off: UInt64, alloc_len: UInt64, cap: UInt64) -> res: UInt64
  requires cap >= 8192_u64 && cap <= 4294967296_u64 && (cap % 64_u64) == 0_u64
  requires off < cap && (off % 64_u64) == 0_u64
  requires alloc_len >= 64_u64 && alloc_len <= cap / 2_u64 && (alloc_len % 64_u64) == 0_u64
  ensures  (res % 64_u64) == 0_u64 && res >= alloc_len && res <= cap + alloc_len
  ensures  (off + alloc_len <= cap ==> res == alloc_len)
  ensures  (off + alloc_len > cap ==> res == (cap - off) + alloc_len)

  if off + alloc_len > cap
    (cap - off) + alloc_len
  else
    alloc_len
  end
end

# Proves strict FIFO advance computation (either contiguous at `tail_off` or legal wrap-to-0).
pub verified total def arena_fifo_advance(
  ref_off: UInt64,
  tail_off: UInt64,
  alloc_len: UInt64,
  cap: UInt64
) -> res: UInt64?
  requires cap >= 8192_u64 && cap <= 4294967296_u64 && (cap % 64_u64) == 0_u64
  requires tail_off < cap && (tail_off % 64_u64) == 0_u64
  requires (ref_off % 64_u64) == 0_u64
  requires alloc_len >= 64_u64 && alloc_len <= cap / 2_u64 && (alloc_len % 64_u64) == 0_u64
  ensures match res
    when Some(adv) then (adv % 64_u64) == 0_u64 && adv >= alloc_len && adv <= cap + alloc_len
    when None      then ref_off != tail_off && !(ref_off == 0_u64 && tail_off + alloc_len > cap)
  end

  if ref_off == tail_off
    Some(alloc_len)
  elsif ref_off == 0_u64 && tail_off + alloc_len > cap
    Some((cap - tail_off) + alloc_len)
  else
    nil
  end
end

# Critical Spec 02 §5.4 / §9.1 Step 5 cursor-underflow guard.
pub verified total def arena_underflow_safe?(advance_bytes: UInt64, used: UInt64, cap: UInt64) -> res: Bool
  ensures res ==> (used <= cap && advance_bytes <= used && used - advance_bytes <= cap)
  ensures used > cap ==> !res
  ensures advance_bytes > used ==> !res

  used <= cap && advance_bytes <= used
end

# Proves two-part `(header_len + payload_len)` fits in `1..=max_slice` without overflow.
pub verified total def arena_two_part_total_len(
  header_len: UInt64,
  payload_len: UInt64,
  max_slice: UInt64
) -> res: UInt64?
  requires max_slice >= 1_u64 && max_slice <= 2147483648_u64
  ensures match res
    when Some(total) then total >= 1_u64 && total <= max_slice && header_len <= total && payload_len == total - header_len
    when None        then (header_len == 0_u64 && payload_len == 0_u64) || header_len > max_slice || payload_len > max_slice - header_len
  end

  return nil if header_len > max_slice || payload_len > max_slice - header_len
  total = header_len + payload_len
  return nil if total == 0_u64
  Some(total)
end

# Validated zero-copy consumer view into the SHM BulkArena ring prior to `commit_tail!`.
pub struct BulkArenaSlice
  addr: UInt64
  len: UInt64
  new_tail: UInt64
end

# ============================================================================
# 2. Lock-Free SPSC BulkArenaProducer (`no_alloc`)
# ============================================================================

pub struct BulkArenaProducer
  ctrl_addr: UInt64
  buf_addr: UInt64
  capacity: UInt64
  max_slice_len: UInt32
  local_head: UInt64
  cached_tail: UInt64
end

impl BulkArenaProducer
  pub def create(ctrl_addr: UInt64, buf_addr: UInt64, capacity: UInt64) -> Result[BulkArenaProducer, ring.ShmFault]
    if capacity < c.BULK_MIN_SUB_ARENA_SIZE || capacity > c.SHM_MAX_SIZE || (capacity % c.PAGE_SIZE) != 0_u64
      return Err(ring.ShmFault::CorruptArenaCursor)
    end
    head = Atomic.load_u64_acquire(ctrl_addr + c.BSAC_OFF_HEAD)
    tail = Atomic.load_u64_acquire(ctrl_addr + c.BSAC_OFF_TAIL)
    if (head & 63_u64) != 0_u64 || (tail & 63_u64) != 0_u64
      return Err(ring.ShmFault::CorruptArenaCursor)
    end
    Ok(BulkArenaProducer.new(
      ctrl_addr: ctrl_addr,
      buf_addr: buf_addr,
      capacity: capacity,
      max_slice_len: arena_max_slice_len(capacity).to_u32,
      local_head: head,
      cached_tail: tail
    ))
  end

  pub def capacity -> UInt64 = @capacity
  pub def max_slice_len -> UInt32 = @max_slice_len
  pub def local_head -> UInt64 = @local_head

  pub def try_write_raw!(src_addr: UInt64, len: UInt64) -> Result[Option[layout.BulkArenaRef], ring.RingPushErr]
    if len == 0_u64
      return Err(ring.RingPushErr::InvalidPacket)
    end
    if len > 4294967295_u64
      return Err(ring.RingPushErr::InvalidPacket)
    end
    if len > @max_slice_len.to_u64
      return Err(ring.RingPushErr::PacketTooLarge(len, @max_slice_len.to_u64))
    end
    if (@local_head & 63_u64) != 0_u64
      return Err(ring.RingPushErr::Fault(ring.ShmFault::CorruptArenaCursor))
    end

    alloc_len = arena_alloc_len(len)
    off = @local_head % @capacity
    write_off = arena_write_offset(off, alloc_len, @capacity)
    needed = arena_write_needed(off, alloc_len, @capacity)

    head_addr = @ctrl_addr + c.BSAC_OFF_HEAD
    tail_addr = @ctrl_addr + c.BSAC_OFF_TAIL

    used = @local_head - @cached_tail
    if used > @capacity || (@capacity - used) < needed
      @cached_tail = Atomic.load_u64_acquire(tail_addr)
      if (@cached_tail & 63_u64) != 0_u64
        return Err(ring.RingPushErr::Fault(ring.ShmFault::CorruptArenaCursor))
      end
      used2 = @local_head - @cached_tail
      if used2 > @capacity
        return Err(ring.RingPushErr::Fault(ring.ShmFault::CorruptArenaCursor))
      end
      if (@capacity - used2) < needed
        return Ok(None)
      end
    end

    ring.volatile_copy_in_addr(@buf_addr + write_off, src_addr, len)

    new_head = @local_head + needed
    epoch = ((new_head / @capacity) & 0xFFFF_u64).to_u16
    @local_head = new_head
    db.wc_store_fence
    Atomic.store_u64_release(head_addr, new_head)
    db.wc_store_fence

    Ok(Some(layout.BulkArenaRef.new(
      offset: write_off,
      len: len.to_u32,
      arena_epoch: epoch,
      flags: 0_u16
    )))
  end

  pub def write_blocking_raw!(
    src_addr: UInt64,
    len: UInt64,
    has_timeout: Bool,
    timeout_ns: UInt64
  ) -> Result[layout.BulkArenaRef, ring.RingPushErr]
    start_ns = Clock.monotonic_ns
    deadline: Int64 = if has_timeout
      delta = if timeout_ns > 9223372036854775807_u64 then 9223372036854775807 else timeout_ns.to_i64 end
      if start_ns <= Int64::MAX - delta then start_ns + delta else Int64::MAX end
    else
      0
    end
    spins: UInt32 = 0_u32
    while true
      res = try try_write_raw!(src_addr, len)
      match res
        when Some(r) then return Ok(r)
        when None then
      end
      if has_timeout && Clock.monotonic_ns >= deadline
        return Err(ring.RingPushErr::Timeout)
      end
      if spins < 256_u32
        cpu.spin_hint
        spins += 1_u32
      else
        thread.yield_now!
      end
    end
    Err(ring.RingPushErr::Timeout)
  end

  # Single-copy two-part write: copies `header` + `payload` directly into the SHM BulkArena
  # without any intermediate heap assembly buffer (eliminates guest 3-copy HtoD/flush churn).
  pub def try_write_header_and_raw!(
    header_addr: UInt64,
    header_len: UInt64,
    payload_addr: UInt64,
    payload_len: UInt64
  ) -> Result[Option[layout.BulkArenaRef], ring.RingPushErr]
    max_s = @max_slice_len.to_u64
    total = match arena_two_part_total_len(header_len, payload_len, max_s)
      when Some(t) then t
      when None    then
        if header_len == 0_u64 && payload_len == 0_u64
          return Err(ring.RingPushErr::InvalidPacket)
        else
          req_sz = if header_len > UInt64::MAX - payload_len then UInt64::MAX else header_len + payload_len end
          return Err(ring.RingPushErr::PacketTooLarge(req_sz, max_s))
        end
    end
    if (@local_head & 63_u64) != 0_u64
      return Err(ring.RingPushErr::Fault(ring.ShmFault::CorruptArenaCursor))
    end

    alloc_len = arena_alloc_len(total)
    off = @local_head % @capacity
    write_off = arena_write_offset(off, alloc_len, @capacity)
    needed = arena_write_needed(off, alloc_len, @capacity)

    head_addr = @ctrl_addr + c.BSAC_OFF_HEAD
    tail_addr = @ctrl_addr + c.BSAC_OFF_TAIL

    used = @local_head - @cached_tail
    if used > @capacity || (@capacity - used) < needed
      @cached_tail = Atomic.load_u64_acquire(tail_addr)
      if (@cached_tail & 63_u64) != 0_u64
        return Err(ring.RingPushErr::Fault(ring.ShmFault::CorruptArenaCursor))
      end
      used2 = @local_head - @cached_tail
      if used2 > @capacity
        return Err(ring.RingPushErr::Fault(ring.ShmFault::CorruptArenaCursor))
      end
      if (@capacity - used2) < needed
        return Ok(None)
      end
    end

    dst_base = @buf_addr + write_off
    if header_len > 0_u64
      ring.volatile_copy_in_addr(dst_base, header_addr, header_len)
    end
    if payload_len > 0_u64
      ring.volatile_copy_in_addr(dst_base + header_len, payload_addr, payload_len)
    end

    new_head = @local_head + needed
    epoch = ((new_head / @capacity) & 0xFFFF_u64).to_u16
    @local_head = new_head
    db.wc_store_fence
    Atomic.store_u64_release(head_addr, new_head)
    db.wc_store_fence

    Ok(Some(layout.BulkArenaRef.new(
      offset: write_off,
      len: total.to_u32,
      arena_epoch: epoch,
      flags: 0_u16
    )))
  end

  pub def write_header_and_raw_ptr!(
    header_addr: UInt64,
    header_len: UInt64,
    payload_addr: UInt64,
    payload_len: UInt64,
    has_timeout: Bool,
    timeout_ns: UInt64
  ) -> Result[layout.BulkArenaRef, ring.RingPushErr]
    start_ns = Clock.monotonic_ns
    deadline: Int64 = if has_timeout
      delta = if timeout_ns > 9223372036854775807_u64 then 9223372036854775807 else timeout_ns.to_i64 end
      if start_ns <= Int64::MAX - delta then start_ns + delta else Int64::MAX end
    else
      0
    end
    spins: UInt32 = 0_u32
    while true
      res = try try_write_header_and_raw!(header_addr, header_len, payload_addr, payload_len)
      match res
        when Some(r) then return Ok(r)
        when None then
      end
      if has_timeout && Clock.monotonic_ns >= deadline
        return Err(ring.RingPushErr::Timeout)
      end
      if spins < 256_u32
        cpu.spin_hint
        spins += 1_u32
      else
        thread.yield_now!
      end
    end
    Err(ring.RingPushErr::Timeout)
  end
end

# ============================================================================
# 3. Lock-Free SPSC BulkArenaConsumer (`no_alloc`, Mandatory Underflow & Epoch Guard)
# ============================================================================

pub struct BulkArenaConsumer
  ctrl_addr: UInt64
  buf_addr: UInt64
  capacity: UInt64
  max_slice_len: UInt32
  local_tail: UInt64
end

impl BulkArenaConsumer
  pub def create(ctrl_addr: UInt64, buf_addr: UInt64, capacity: UInt64) -> Result[BulkArenaConsumer, ring.ShmFault]
    if capacity < c.BULK_MIN_SUB_ARENA_SIZE || capacity > c.SHM_MAX_SIZE || (capacity % c.PAGE_SIZE) != 0_u64
      return Err(ring.ShmFault::CorruptArenaCursor)
    end
    tail = Atomic.load_u64_acquire(ctrl_addr + c.BSAC_OFF_TAIL)
    if (tail & 63_u64) != 0_u64
      return Err(ring.ShmFault::CorruptArenaCursor)
    end
    Ok(BulkArenaConsumer.new(
      ctrl_addr: ctrl_addr,
      buf_addr: buf_addr,
      capacity: capacity,
      max_slice_len: arena_max_slice_len(capacity).to_u32,
      local_tail: tail
    ))
  end

  pub def capacity -> UInt64 = @capacity
  pub def max_slice_len -> UInt32 = @max_slice_len
  pub def local_tail -> UInt64 = @local_tail

  # Resynchronizes bulk consumer tail to current head, snapping any corrupt unaligned
  # `head` forward to a 64-byte boundary via CAS loop, discarding unread slices.
  pub def resync_drop_pending!
    head_addr = @ctrl_addr + c.BSAC_OFF_HEAD
    tail_addr = @ctrl_addr + c.BSAC_OFF_TAIL
    raw_head = Atomic.load_u64_acquire(head_addr)
    aligned_head = raw_head
    while true
      aligned = c.align_up_64_wrapping(raw_head)
      if aligned == raw_head
        aligned_head = aligned
        break
      end
      if Atomic.cas_u64(head_addr, raw_head, aligned)
        aligned_head = aligned
        break
      end
      raw_head = Atomic.load_u64_acquire(head_addr)
    end
    @local_tail = aligned_head
    Atomic.store_u64_release(tail_addr, aligned_head)
    db.wc_store_fence
  end

  # Validates `arena_ref` against `obs_head`, strict FIFO `local_tail`, underflow guard, and
  # `arena_epoch`, returning a zero-copy `BulkArenaSlice` pointing directly into SHM BAR2.
  # Caller MUST invoke `commit_tail!(slice)` once DMA/consumption completes to release space.
  pub def peek_slice_ptr(arena_ref: layout.BulkArenaRef) -> Result[BulkArenaSlice, ring.ShmFault]
    if arena_ref.flags != 0_u16
      return Err(ring.ShmFault::InvalidArenaRef)
    end
    len_u64 = arena_ref.len.to_u64
    if len_u64 == 0_u64 || len_u64 > @max_slice_len.to_u64
      return Err(ring.ShmFault::InvalidArenaRef)
    end
    if (arena_ref.offset & 63_u64) != 0_u64
      return Err(ring.ShmFault::InvalidArenaRef)
    end
    alloc_len = arena_alloc_len(len_u64)
    if arena_ref.offset > @capacity || alloc_len > @capacity - arena_ref.offset
      return Err(ring.ShmFault::InvalidArenaRef)
    end

    if (@local_tail & 63_u64) != 0_u64
      return Err(ring.ShmFault::CorruptArenaCursor)
    end
    head_addr = @ctrl_addr + c.BSAC_OFF_HEAD
    obs_head = Atomic.load_u64_acquire(head_addr)
    if (obs_head & 63_u64) != 0_u64
      return Err(ring.ShmFault::CorruptArenaCursor)
    end
    used = obs_head - @local_tail
    if used > @capacity
      return Err(ring.ShmFault::CorruptArenaCursor)
    end

    tail_off = @local_tail % @capacity
    adv_opt = arena_fifo_advance(arena_ref.offset, tail_off, alloc_len, @capacity)
    advance_bytes = match adv_opt
      when Some(a) then a
      when None    then return Err(ring.ShmFault::InvalidArenaRef)
    end
    if !arena_underflow_safe?(advance_bytes, used, @capacity)
      return Err(ring.ShmFault::InvalidArenaRef)
    end

    new_tail = @local_tail + advance_bytes
    expected_epoch = ((new_tail / @capacity) & 0xFFFF_u64).to_u16
    if arena_ref.arena_epoch != expected_epoch
      return Err(ring.ShmFault::InvalidArenaRef)
    end

    Ok(BulkArenaSlice.new(
      addr: @buf_addr + arena_ref.offset,
      len: len_u64,
      new_tail: new_tail
    ))
  end

  # Publishes `slice.new_tail` with Release ordering after zero-copy DMA/consumption completes.
  pub def commit_tail!(slice: BulkArenaSlice) -> Result[Unit, ring.ShmFault]
    if (slice.new_tail & 63_u64) != 0_u64
      return Err(ring.ShmFault::CorruptArenaCursor)
    end
    adv = slice.new_tail - @local_tail
    if adv == 0_u64 || adv > @capacity
      return Err(ring.ShmFault::InvalidArenaRef)
    end
    @local_tail = slice.new_tail
    Atomic.store_u64_release(@ctrl_addr + c.BSAC_OFF_TAIL, @local_tail)
    db.wc_store_fence
    Ok(Unit)
  end

  # Validates `arena_ref` (parsed from host-private memory) against `obs_head`, strict FIFO
  # `local_tail`, underflow guard, and `arena_epoch`, then performs a single volatile copy-out
  # into caller-owned private buffer `[dst_addr .. dst_addr + dst_cap)`.
  pub def read_copy_out_raw!(
    arena_ref: layout.BulkArenaRef,
    dst_addr: UInt64,
    dst_cap: UInt64
  ) -> Result[UInt64, ring.ShmFault]
    if arena_ref.len.to_u64 > dst_cap
      return Err(ring.ShmFault::InvalidArenaRef)
    end
    sl = try peek_slice_ptr(arena_ref)
    ring.volatile_copy_out_addr(sl.addr, dst_addr, sl.len)
    _ = try commit_tail!(sl)
    Ok(sl.len)
  end
end

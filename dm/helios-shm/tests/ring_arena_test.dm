# Helios SHM — SPSC Ring Wrap-Around, Multithreaded Futex Backpressure,
# Adversarial TOCTOU Corruption & Bulk Data Arena Underflow-Guard Test Suite

module HeliosShmRingArenaTest

import std.test as test
import std.os.ffi as ffi
import src.constants as c
import src.layout as layout
import src.geometry as geom
import src.doorbell as db
import src.ring as ring
import src.arena as arena
import src.region as reg

def test_handshake_and_spsc_wrap_around!
  region = reg.ShmRegion.create_memfd("helios-shm-dm-test", 4194304_u64) or do assert(false); return end
  host_reg = region.clone_region
  host = reg.ShmHostSession.init(take host_reg, geom.ShmLayoutConfig.compact_for_testing(2_u32)) or do assert(false); return end

  guest_reg = region.clone_region
  guest_res = task_scope do |scope|
    gt = scope.spawn do
      reg.ShmGuestSession.attach(
        take guest_reg,
        c.FEAT_COHERENT_SHM | c.FEAT_MULTI_QUEUE | c.FEAT_BULK_ARENA,
        2_u32,
        2000000000_u64
      )
    end
    active = host.wait_guest_handshake(2000000000_u64) or do assert(false); return end
    g_res = gt.join
    match g_res
      when Ok(ref_g) then
        test.eq!(active, ref_g.active_features)
        assert((active & c.FEAT_BULK_ARENA) != 0_u64)
        Ok(ref_g)
      when Err(e) then Err(e)
    end
  end
  guest = guest_res or do assert(false); return end

  hq = host.take_queue_channel!(0_u32) or do assert(false); return end
  gq = guest.take_queue_channel!(0_u32) or do assert(false); return end
  test.eq!(gq.cmd_tx.queue_id, 0_u32)
  test.eq!(gq.cmd_tx.capacity, 65536_u64)
  test.eq!(gq.cmd_tx.local_head, 0_u64)
  test.eq!(hq.cmd_rx.queue_id, 0_u32)
  test.eq!(hq.cmd_rx.capacity, 65536_u64)
  test.eq!(hq.cmd_rx.max_inline_packet_bytes, gq.cmd_tx.max_inline_packet_bytes)
  gq.cmd_tx.set_crc_enabled!(true)
  hq.cmd_rx.set_enforce_crc!(true)

  # Direct raw no_alloc ring APIs: try_push_raw!, try_pop_into!, push_blocking_raw!, pop_blocking_into!
  raw_in = "direct-raw-pkt".as_bytes
  raw_out = Array[UInt8].with_capacity(128_u64)
  raw_out.resize!(128_u64)
  raw_seq1 = gq.cmd_tx.alloc_seq!
  assert(gq.cmd_tx.try_push_raw!(0x0044_u16, 0_u16, raw_seq1, 7_u64, ffi.ptr_to_u64(raw_in.as_ptr), raw_in.size) or do assert(false); return end)
  assert(gq.cmd_tx.local_head > 0_u64)
  raw_h1 = (hq.cmd_rx.try_pop_into!(ffi.ptr_to_u64(raw_out.as_ptr), raw_out.size) or do assert(false); return end) or do assert(false); return end
  test.eq!(raw_h1.seq_id, raw_seq1)
  test.eq!(raw_h1.payload_len, 14_u32)
  raw_seq2 = gq.cmd_tx.alloc_seq!
  _ = gq.cmd_tx.push_blocking_raw!(0x0045_u16, 0_u16, raw_seq2, 8_u64, ffi.ptr_to_u64(raw_in.as_ptr), raw_in.size, true, 1000000000_u64) or do assert(false); return end
  raw_h2 = (hq.cmd_rx.pop_blocking_into!(ffi.ptr_to_u64(raw_out.as_ptr), raw_out.size, true, 1000000000_u64) or do assert(false); return end) or do assert(false); return end
  test.eq!(raw_h2.seq_id, raw_seq2)
  test.eq!(raw_h2.opcode, 0x0045_u16)

  rx_buf = Array[UInt8].new
  payload = Array[UInt8].new

  # 4,000 packets of varied unaligned sizes across multiple wraps of the 64 KiB ring
  i: UInt64 = 0_u64
  while i < 4000_u64
    len = ((i * 37_u64 + 1_u64) % 513_u64).to_size
    payload.resize!(len)
    j: Size = 0_u64
    while j < len
      payload[j] = ((i + j) & 255_u64).to_u8
      j += 1_u64
    end
    seq = gq.cmd_tx.alloc_seq!
    pushed = reg.ring_try_push_bytes!(
      mut gq.cmd_tx,
      0x0128_u16,
      c.FLAG_INLINE_CMD_BATCH,
      seq,
      42_u64,
      payload.as_bytes
    ) or do assert(false); return end
    assert(pushed)

    hdr_opt = reg.ring_try_pop_array!(mut hq.cmd_rx, mut rx_buf) or do assert(false); return end
    hdr = hdr_opt or do assert(false); return end
    test.eq!(hdr.opcode, 0x0128_u16)
    test.eq!(hdr.flags, c.FLAG_INLINE_CMD_BATCH)
    test.eq!(hdr.seq_id, seq)
    test.eq!(hdr.context_id, 42_u64)
    test.eq!(hdr.payload_len.to_size, len)
    test.eq!(rx_buf.size, c.HELIOS_PACKET_HEADER_SIZE + len)
    if len > 0_u64
      test.eq!(rx_buf[32_u64], payload[0_u64])
      test.eq!(rx_buf[32_u64 + len - 1_u64], payload[len - 1_u64])
    end
    hq.cmd_rx.publish_consumed_seq!(seq)
    test.eq!(gq.cmd_tx.consumed_seq, seq)
    i += 1_u64
  end
  puts("  [ok] Handshake + 4,000-packet SPSC wrap-around with CRC32C exact")
end

def test_multithreaded_spsc_futex_backpressure!
  region = reg.ShmRegion.create_memfd("helios-shm-dm-futex", 4194304_u64) or do assert(false); return end
  test.eq!(geom.ShmLayoutConfig.default.doorbell_mode, c.DOORBELL_MODE_SPIN_POLL)
  cfg = geom.ShmLayoutConfig.compact_for_testing(2_u32).with_same_kernel_futex with { spin_budget_ns: 1000_u64 }
  host_reg = region.clone_region
  host = reg.ShmHostSession.init(take host_reg, cfg) or do assert(false); return end

  guest_reg = region.clone_region
  guest_res = task_scope do |scope|
    gt = scope.spawn do
      reg.ShmGuestSession.attach(
        take guest_reg,
        c.FEAT_BULK_ARENA | c.FEAT_MULTI_QUEUE,
        2_u32,
        2000000000_u64
      )
    end
    _ = host.wait_guest_handshake(2000000000_u64) or do assert(false); return end
    gt.join
  end
  guest = guest_res or do assert(false); return end

  hq = host.take_queue_channel!(1_u32) or do assert(false); return end
  gq = guest.take_queue_channel!(1_u32) or do assert(false); return end

  count: UInt64 = 4000_u64
  task_scope do |scope|
    worker = scope.spawn(take hq) do |mut hq|
      buf = Array[UInt8].with_capacity(4096_u64)
      reply_payload = Array[UInt8].with_capacity(8_u64)
      reply_payload.resize!(8_u64)
      received: UInt64 = 0_u64
      while received < count
        hdr_opt = reg.ring_pop_blocking_array!(mut hq.cmd_rx, mut buf, true, 5000000000_u64) or do assert(false); break end
        hdr = hdr_opt or do assert(false); break end
        received += 1_u64
        test.eq!(hdr.seq_id, received)
        exp_len = (received % 300_u64) + 1_u64
        test.eq!(hdr.payload_len.to_u64, exp_len)
        test.eq!(buf[32_u64], (received & 255_u64).to_u8)
        if (hdr.flags & c.FLAG_SYNC_REPLY) != 0_u16
          reply_payload[0_u64] = (received & 255_u64).to_u8
          reply_payload[1_u64] = ((received >> 8_u64) & 255_u64).to_u8
          _ = reg.ring_push_blocking_bytes!(
            mut hq.comp_tx,
            hdr.opcode,
            0_u16,
            hdr.seq_id,
            hdr.context_id,
            reply_payload.as_bytes,
            true,
            5000000000_u64
          ) or do assert(false); break end
        end
      end
      hq.cmd_rx.publish_consumed_seq!(received)
    end

    comp_buf = Array[UInt8].with_capacity(256_u64)
    send_buf = Array[UInt8].with_capacity(320_u64)
    i: UInt64 = 1_u64
    while i <= count
      len = (i % 300_u64) + 1_u64
      send_buf.resize!(len)
      b = (i & 255_u64).to_u8
      k: Size = 0_u64
      while k < len
        send_buf[k] = b
        k += 1_u64
      end
      flags = if (i % 250_u64) == 0_u64 then c.FLAG_SYNC_REPLY else 0_u16 end
      seq = gq.cmd_tx.alloc_seq!
      test.eq!(seq, i)
      _ = reg.ring_push_blocking_bytes!(
        mut gq.cmd_tx,
        0x0200_u16,
        flags,
        seq,
        1_u64,
        send_buf.as_bytes,
        true,
        5000000000_u64
      ) or do assert(false); break end
      if flags != 0_u16
        r_opt = reg.ring_pop_blocking_array!(mut gq.comp_rx, mut comp_buf, true, 5000000000_u64) or do assert(false); break end
        reply = r_opt or do assert(false); break end
        test.eq!(reply.seq_id, seq)
        test.eq!(comp_buf[32_u64], (seq & 255_u64).to_u8)
      end
      i += 1_u64
    end
    worker.join
  end
  test.eq!(gq.cmd_tx.consumed_seq, count)
  puts("  [ok] Multithreaded SPSC stress (4,000 pkts) with Linux FUTEX backpressure")
end

def test_ring_validation_errors_backpressure_and_crc_faults!
  region = reg.ShmRegion.create_memfd("helios-shm-dm-val", 4194304_u64) or do assert(false); return end
  host_reg = region.clone_region
  host = reg.ShmHostSession.init(take host_reg, geom.ShmLayoutConfig.compact_for_testing(1_u32)) or do assert(false); return end
  guest_reg = region.clone_region
  guest_res = task_scope do |scope|
    gt = scope.spawn do
      reg.ShmGuestSession.attach(take guest_reg, c.FEAT_BULK_ARENA, 1_u32, 2000000000_u64)
    end
    _ = host.wait_guest_handshake(2000000000_u64) or do assert(false); return end
    gt.join
  end
  guest = guest_res or do assert(false); return end

  # Out-of-range queue fails; double claim returns QueueAlreadyClaimed
  assert(host.take_queue_channel!(5_u32).err?)
  hq = host.take_queue_channel!(0_u32) or do assert(false); return end
  match host.take_queue_channel!(0_u32)
    when Err(reg.ShmError::QueueAlreadyClaimed(q)) then test.eq!(q, 0_u32)
    when _ then assert(false)
  end
  gq = guest.take_queue_channel!(0_u32) or do assert(false); return end
  match guest.take_queue_channel!(0_u32)
    when Err(reg.ShmError::QueueAlreadyClaimed(q)) then test.eq!(q, 0_u32)
    when _ then assert(false)
  end

  # Empty ring returns Ok(None) and pop_blocking times out
  buf = Array[UInt8].new
  empty_pop = reg.ring_try_pop_array!(mut hq.cmd_rx, mut buf) or do assert(false); return end
  assert(empty_pop.none?)
  timeout_pop = reg.ring_pop_blocking_array!(mut hq.cmd_rx, mut buf, true, 2000000_u64) or do assert(false); return end
  assert(timeout_pop.none?)

  # Invalid producer calls: OP_NOP_PAD, FLAG_COMPRESSED, oversized payload
  assert(reg.ring_try_push_bytes!(mut gq.cmd_tx, c.OP_NOP_PAD, 0_u16, 1_u64, 0_u64, "x".as_bytes).err?)
  assert(reg.ring_try_push_bytes!(mut gq.cmd_tx, 0x0003_u16, c.FLAG_COMPRESSED, 1_u64, 0_u64, "x".as_bytes).err?)
  too_big = Array[UInt8].new
  too_big.resize!(gq.cmd_tx.max_inline_packet_bytes.to_size + 1_u64)
  match reg.ring_try_push_bytes!(mut gq.cmd_tx, 0x0003_u16, 0_u16, 1_u64, 0_u64, too_big.as_bytes)
    when Err(reg.ShmError::PacketTooLarge(_, _)) then
    when _ then assert(false)
  end

  # Fill 64 KiB ring until try_push returns Ok(false) and push_blocking times out
  chunk = Array[UInt8].new
  chunk.resize!(4000_u64)
  pushed: UInt64 = 0_u64
  while true
    ok_push = reg.ring_try_push_bytes!(mut gq.cmd_tx, 0x0003_u16, 0_u16, pushed + 1_u64, 0_u64, chunk.as_bytes) or do assert(false); return end
    break if !ok_push
    pushed += 1_u64
    assert(pushed < 64_u64)
  end
  assert(pushed >= 10_u64)
  match reg.ring_push_blocking_bytes!(mut gq.cmd_tx, 0x0003_u16, 0_u16, 999_u64, 0_u64, chunk.as_bytes, true, 2000000_u64)
    when Err(reg.ShmError::Timeout) then
    when _ then assert(false)
  end

  # Drain all pushed packets
  d: UInt64 = 0_u64
  while d < pushed
    popped = reg.ring_try_pop_array!(mut hq.cmd_rx, mut buf) or do assert(false); return end
    assert(popped.some?)
    d += 1_u64
  end
  drained = reg.ring_try_pop_array!(mut hq.cmd_rx, mut buf) or do assert(false); return end
  assert(drained.none?)

  # CRC enforcement rejects zero-CRC packet when enforce_crc is enabled
  gq.cmd_tx.set_crc_enabled!(false)
  hq.cmd_rx.set_enforce_crc!(true)
  pushed_nc = reg.ring_try_push_bytes!(mut gq.cmd_tx, 0x0003_u16, 0_u16, 100_u64, 0_u64, "no-crc".as_bytes) or do assert(false); return end
  assert(pushed_nc)
  match reg.ring_try_pop_array!(mut hq.cmd_rx, mut buf)
    when Err(ring.ShmFault::CrcMismatch(exp, act)) then
      test.eq!(exp, 0_u32)
      assert(act != 0_u32)
    when _ then assert(false)
  end
  puts("  [ok] Ring validation errors, backpressure timeout & CRC fault detection")
end

def test_adversarial_corrupt_headers_resync_and_toctou_mutator!
  region = reg.ShmRegion.create_memfd("helios-shm-dm-adv", 4194304_u64) or do assert(false); return end
  host_reg = region.clone_region
  host = reg.ShmHostSession.init(take host_reg, geom.ShmLayoutConfig.compact_for_testing(2_u32)) or do assert(false); return end
  g = host.geometry
  base = region.base_addr
  ctrl0 = base + g.queue_table_offset
  ring0 = base + g.queues[0].cmd_ring_offset
  cap0 = g.queues[0].cmd_ring_capacity

  # L1: misaligned cmd_tail on queue 1 rejected on take_queue_channel!
  ctrl1 = ctrl0 + c.QUEUE_PAIR_CONTROL_STRIDE.to_u64
  Atomic.store_u64_release(ctrl1 + c.QPC_OFF_CMD_TAIL, 3_u64)
  match host.take_queue_channel!(1_u32)
    when Err(reg.ShmError::Fault(ring.ShmFault::CorruptCursor)) then
    when _ then assert(false)
  end

  hq = host.take_queue_channel!(0_u32) or do assert(false); return end
  buf = Array[UInt8].new

  # 1. Corrupt cmd_head > capacity -> CorruptCursor
  Atomic.store_u64_release(ctrl0 + c.QPC_OFF_CMD_HEAD, cap0 + 64_u64)
  match reg.ring_try_pop_array!(mut hq.cmd_rx, mut buf)
    when Err(ring.ShmFault::CorruptCursor) then
    when _ then assert(false)
  end

  # 2. Forged OP_NOP_PAD with wrong total_len (32 instead of rem=65536) -> InvalidPadSentinel
  Mem.volatile_write_u32(ring0, 32_u32)
  Mem.volatile_write_u32(ring0 + 4_u64, 0_u32)
  Atomic.store_u64_release(ctrl0 + c.QPC_OFF_CMD_HEAD, 32_u64)
  match reg.ring_try_pop_array!(mut hq.cmd_rx, mut buf)
    when Err(ring.ShmFault::InvalidPadSentinel) then
    when _ then assert(false)
  end

  # 3. Forged header with payload_len = UInt32::MAX (checked u64 overflow guard) -> MalformedPacket
  bad3 = layout.HeliosPacketHeader.new(
    total_len: 32_u32, opcode: 0x0100_u16, flags: 0_u16,
    seq_id: 1_u64, context_id: 0_u64, payload_len: 4294967295_u32, crc32c: 0_u32
  ).to_le_bytes
  k: Size = 0_u64
  while k < 32_u64
    Mem.volatile_write_u8(ring0 + k, bad3[k])
    k += 1_u64
  end
  Atomic.store_u64_release(ctrl0 + c.QPC_OFF_CMD_HEAD, 32_u64)
  match reg.ring_try_pop_array!(mut hq.cmd_rx, mut buf)
    when Err(ring.ShmFault::MalformedPacket) then
    when _ then assert(false)
  end

  # 4. Forged FLAG_COMPRESSED on SHM ring -> ForbiddenCompressedOnShm
  cur_tail = hq.cmd_rx.local_tail
  off = cur_tail & (cap0 - 1_u64)
  bad4 = layout.HeliosPacketHeader.new_shm(0x0100_u16, c.FLAG_COMPRESSED, 2_u64, 0_u64, 0_u32, 0_u32).to_le_bytes
  k = 0_u64
  while k < 32_u64
    Mem.volatile_write_u8(ring0 + off + k, bad4[k])
    k += 1_u64
  end
  Atomic.store_u64_release(ctrl0 + c.QPC_OFF_CMD_HEAD, cur_tail + 32_u64)
  match reg.ring_try_pop_array!(mut hq.cmd_rx, mut buf)
    when Err(ring.ShmFault::ForbiddenCompressedOnShm) then
    when _ then assert(false)
  end

  # 5. Corrupt unaligned cmd_head (13): resync_drop_pending! snaps forward to 16!
  Atomic.store_u64_release(ctrl0 + c.QPC_OFF_CMD_HEAD, 13_u64)
  hq.cmd_rx.resync_drop_pending!
  test.eq!(Atomic.load_u64_acquire(ctrl0 + c.QPC_OFF_CMD_HEAD), 16_u64)
  test.eq!(Atomic.load_u64_acquire(ctrl0 + c.QPC_OFF_CMD_TAIL), 16_u64)
  test.eq!(hq.cmd_rx.local_tail, 16_u64)

  # 6. Concurrent adversarial TOCTOU mutator thread flipping random bytes in cmd_ring
  stop_flag = 0_i32
  stop_addr = ffi.ptr_to_u64(Mem.addr_of(mut stop_flag))
  task_scope do |scope|
    attacker = scope.spawn do
      rng: UInt64 = 0xDEADBEEFCAFEBABE_u64
      while Atomic.load_i32_relaxed(stop_addr) == 0_i32
        rng = rng * 6364136223846793005_u64 + 1442695040888963407_u64
        slot = (rng % (cap0 / 8_u64)) * 8_u64
        Mem.volatile_write_u64(ring0 + slot, rng)
        t = Atomic.load_u64_relaxed(ctrl0 + c.QPC_OFF_CMD_TAIL)
        Atomic.store_u64_release(ctrl0 + c.QPC_OFF_CMD_HEAD, t + ((rng >> 16_u64) % 1024_u64) * 8_u64)
      end
    end

    p_iter: UInt64 = 0_u64
    while p_iter < 3000_u64
      _ = reg.ring_try_pop_array!(mut hq.cmd_rx, mut buf)
      p_iter += 1_u64
    end
    Atomic.store_i32_release(stop_addr, 1_i32)
    attacker.join
  end
  puts("  [ok] Adversarial headers, L1 resync & concurrent TOCTOU mutator (3,000 pops)")
end

def test_bulk_arena_wrap_underflow_epoch_and_resync!
  region = reg.ShmRegion.create_memfd("helios-shm-dm-bulk", 4194304_u64) or do assert(false); return end
  host_reg = region.clone_region
  host = reg.ShmHostSession.init(take host_reg, geom.ShmLayoutConfig.compact_for_testing(1_u32)) or do assert(false); return end
  guest_reg = region.clone_region
  guest_res = task_scope do |scope|
    gt = scope.spawn do
      reg.ShmGuestSession.attach(take guest_reg, c.FEAT_BULK_ARENA, 1_u32, 2000000000_u64)
    end
    _ = host.wait_guest_handshake(2000000000_u64) or do assert(false); return end
    gt.join
  end
  guest = guest_res or do assert(false); return end

  hq = host.take_queue_channel!(0_u32) or do assert(false); return end
  gq = guest.take_queue_channel!(0_u32) or do assert(false); return end
  g_bulk = gq.bulk_tx or do assert(false); return end
  h_bulk = hq.bulk_rx or do assert(false); return end
  h_bulk_tx = hq.bulk_tx or do assert(false); return end
  g_bulk_rx = gq.bulk_rx or do assert(false); return end

  # 1. Stress 150 varied-size wrap-around slices across G2H sub-arena
  out = Array[UInt8].new
  data = Array[UInt8].new
  i: UInt64 = 0_u64
  while i < 150_u64
    len = (1024_u64 + ((i * 997_u64) % 32768_u64)).to_size
    data.resize!(len)
    j: Size = 0_u64
    while j < len
      data[j] = ((i + j * 3_u64) & 255_u64).to_u8
      j += 1_u64
    end
    aref_opt = reg.arena_try_write_bytes!(mut g_bulk, data.as_bytes) or do assert(false); return end
    aref = aref_opt or do assert(false); return end
    _ = reg.arena_read_copy_out_array!(mut h_bulk, aref, mut out) or do assert(false); return end
    test.eq!(out.size, len)
    test.eq!(out[0_u64], data[0_u64])
    test.eq!(out[len - 1_u64], data[len - 1_u64])
    i += 1_u64
  end

  # H2G direction roundtrip
  h2g_opt = reg.arena_try_write_bytes!(mut h_bulk_tx, "host-to-guest-bulk-payload".as_bytes) or do assert(false); return end
  h2g_ref = h2g_opt or do assert(false); return end
  _ = reg.arena_read_copy_out_array!(mut g_bulk_rx, h2g_ref, mut out) or do assert(false); return end
  test.eq!(out.size, 26_u64)
  test.eq!(out[0_u64], 104_u8) # 'h'

  # 2. CRITICAL SECURITY TEST (Spec 02 §5.4): forged BulkArenaRef when head == tail (used == 0)
  tail_before = h_bulk.local_tail
  forged = layout.BulkArenaRef.new(
    offset: tail_before % h_bulk.capacity,
    len: 64_u32,
    arena_epoch: 0_u16,
    flags: 0_u16
  )
  match reg.arena_read_copy_out_array!(mut h_bulk, forged, mut out)
    when Err(ring.ShmFault::InvalidArenaRef) then
    when _ then assert(false)
  end
  test.eq!(h_bulk.local_tail, tail_before)

  # 3. Forged non-zero flags, unaligned offset, zero length, OOB offset
  bad_flags = layout.BulkArenaRef.new(offset: 0_u64, len: 64_u32, arena_epoch: 0_u16, flags: 1_u16)
  assert(reg.arena_read_copy_out_array!(mut h_bulk, bad_flags, mut out).err?)
  bad_align = layout.BulkArenaRef.new(offset: 7_u64, len: 64_u32, arena_epoch: 0_u16, flags: 0_u16)
  assert(reg.arena_read_copy_out_array!(mut h_bulk, bad_align, mut out).err?)
  bad_zero = layout.BulkArenaRef.new(offset: 0_u64, len: 0_u32, arena_epoch: 0_u16, flags: 0_u16)
  assert(reg.arena_read_copy_out_array!(mut h_bulk, bad_zero, mut out).err?)
  bad_oob = layout.BulkArenaRef.new(offset: h_bulk.capacity, len: 64_u32, arena_epoch: 0_u16, flags: 0_u16)
  assert(reg.arena_read_copy_out_array!(mut h_bulk, bad_oob, mut out).err?)

  # 4. L2 fix: forged stale arena_epoch rejected while original valid ref still succeeds
  payload64 = Array[UInt8].new
  payload64.resize!(64_u64)
  k: Size = 0_u64
  while k < 64_u64
    payload64[k] = 0x5A_u8
    k += 1_u64
  end
  v_opt = reg.arena_try_write_bytes!(mut g_bulk, payload64.as_bytes) or do assert(false); return end
  valid_ref = v_opt or do assert(false); return end
  bad_epoch_ref = valid_ref with { arena_epoch: valid_ref.arena_epoch + 1_u16 }
  match reg.arena_read_copy_out_array!(mut h_bulk, bad_epoch_ref, mut out)
    when Err(ring.ShmFault::InvalidArenaRef) then
    when _ then assert(false)
  end
  _ = reg.arena_read_copy_out_array!(mut h_bulk, valid_ref, mut out) or do assert(false); return end
  test.eq!(out.size, 64_u64)
  test.eq!(out[0_u64], 0x5A_u8)

  # 5. Empty & oversized writes rejected; full arena timeout + resync_drop_pending!
  assert(reg.arena_try_write_bytes!(mut g_bulk, "".as_bytes).err?)
  oversized = Array[UInt8].new
  oversized.resize!(g_bulk.max_slice_len.to_size + 1_u64)
  match reg.arena_try_write_bytes!(mut g_bulk, oversized.as_bytes)
    when Err(reg.ShmError::PacketTooLarge(_, _)) then
    when _ then assert(false)
  end

  block = Array[UInt8].new
  block.resize!(32768_u64)
  filled: UInt64 = 0_u64
  while true
    w_opt = reg.arena_try_write_bytes!(mut g_bulk, block.as_bytes) or do assert(false); return end
    break if w_opt.none?
    filled += 1_u64
    assert(filled < 16_u64)
  end
  assert(filled >= 1_u64)
  match reg.arena_write_blocking_bytes!(mut g_bulk, block.as_bytes, true, 2000000_u64)
    when Err(reg.ShmError::Timeout) then
    when _ then assert(false)
  end

  h_bulk.resync_drop_pending!
  fresh_opt = reg.arena_try_write_bytes!(mut g_bulk, "after-resync-data-0123456789".as_bytes) or do assert(false); return end
  fresh = fresh_opt or do assert(false); return end
  _ = reg.arena_read_copy_out_array!(mut h_bulk, fresh, mut out) or do assert(false); return end
  test.eq!(out.size, 28_u64)
  test.eq!(out[0_u64], 97_u8) # 'a'

  # Direct raw no_alloc bulk arena APIs: local_head, max_slice_len, try_write_raw!, write_blocking_raw!, read_copy_out_raw!
  test.eq!(g_bulk.capacity, h_bulk.capacity)
  test.eq!(h_bulk.max_slice_len, g_bulk.max_slice_len)
  head_before_raw = g_bulk.local_head
  raw_bulk_in = "raw-bulk-direct-slice".as_bytes
  raw_bulk_out = Array[UInt8].with_capacity(64_u64)
  raw_bulk_out.resize!(64_u64)
  raw_ref1 = (g_bulk.try_write_raw!(ffi.ptr_to_u64(raw_bulk_in.as_ptr), raw_bulk_in.size) or do assert(false); return end) or do assert(false); return end
  assert(g_bulk.local_head > head_before_raw)
  got_len1 = h_bulk.read_copy_out_raw!(raw_ref1, ffi.ptr_to_u64(raw_bulk_out.as_ptr), raw_bulk_out.size) or do assert(false); return end
  test.eq!(got_len1, raw_bulk_in.size)
  test.eq!(raw_bulk_out[0_u64], 114_u8) # 'r'
  raw_ref2 = g_bulk.write_blocking_raw!(ffi.ptr_to_u64(raw_bulk_in.as_ptr), raw_bulk_in.size, true, 1000000000_u64) or do assert(false); return end
  got_len2 = h_bulk.read_copy_out_raw!(raw_ref2, ffi.ptr_to_u64(raw_bulk_out.as_ptr), raw_bulk_out.size) or do assert(false); return end
  test.eq!(got_len2, raw_bulk_in.size)

  # 6. Adversarial runtime-contract guards: oversized capacity, unaligned arena cursors,
  #    resync_drop_pending! 64B snapping, and invalid RingProducer/RingConsumer max_inline_packet_bytes
  g_geo = host.geometry
  g2h_ctrl = region.base_addr + g_geo.bulk_arena_offset + c.BAH_OFF_QUEUES + c.BQC_OFF_G2H
  g2h_buf = region.base_addr + g_geo.queues[0].g2h_arena_offset
  g2h_cap = g_geo.queues[0].g2h_arena_capacity

  match arena.BulkArenaProducer.create(g2h_ctrl, g2h_buf, c.SHM_MAX_SIZE + c.PAGE_SIZE)
    when Err(ring.ShmFault::CorruptArenaCursor) then
    when _ then assert(false)
  end
  match arena.BulkArenaConsumer.create(g2h_ctrl, g2h_buf, c.SHM_MAX_SIZE + c.PAGE_SIZE)
    when Err(ring.ShmFault::CorruptArenaCursor) then
    when _ then assert(false)
  end

  # Corrupt unaligned head (13) -> read_copy_out_raw! & BulkArenaProducer.create reject CorruptArenaCursor,
  # then resync_drop_pending! snaps head & tail forward to 64!
  Atomic.store_u64_release(g2h_ctrl + c.BSAC_OFF_HEAD, 13_u64)
  match arena.BulkArenaProducer.create(g2h_ctrl, g2h_buf, g2h_cap)
    when Err(ring.ShmFault::CorruptArenaCursor) then
    when _ then assert(false)
  end
  match h_bulk.read_copy_out_raw!(raw_ref2, ffi.ptr_to_u64(raw_bulk_out.as_ptr), raw_bulk_out.size)
    when Err(ring.ShmFault::CorruptArenaCursor) then
    when _ then assert(false)
  end
  h_bulk.resync_drop_pending!
  test.eq!(Atomic.load_u64_acquire(g2h_ctrl + c.BSAC_OFF_HEAD), 64_u64)
  test.eq!(Atomic.load_u64_acquire(g2h_ctrl + c.BSAC_OFF_TAIL), 64_u64)
  test.eq!(h_bulk.local_tail, 64_u64)

  # Corrupt unaligned tail (19) -> BulkArenaConsumer.create & BulkArenaProducer.create reject CorruptArenaCursor
  Atomic.store_u64_release(g2h_ctrl + c.BSAC_OFF_TAIL, 19_u64)
  match arena.BulkArenaConsumer.create(g2h_ctrl, g2h_buf, g2h_cap)
    when Err(ring.ShmFault::CorruptArenaCursor) then
    when _ then assert(false)
  end
  match arena.BulkArenaProducer.create(g2h_ctrl, g2h_buf, g2h_cap)
    when Err(ring.ShmFault::CorruptArenaCursor) then
    when _ then assert(false)
  end

  # Invalid max_inline_packet_bytes rejected by RingProducer.create & RingConsumer.create
  q0_ctrl = region.base_addr + g_geo.queue_table_offset
  q0_buf = region.base_addr + g_geo.queues[0].cmd_ring_offset
  q0_cap = g_geo.queues[0].cmd_ring_capacity
  match ring.RingProducer.create(q0_ctrl, q0_buf, q0_cap, 16_u32, 0_u32, ring.RingDirection::Cmd, db.DoorbellConfig.default, db.DoorbellKicker.disabled)
    when Err(ring.ShmFault::MalformedPacket) then
    when _ then assert(false)
  end
  match ring.RingProducer.create(q0_ctrl, q0_buf, q0_cap, (q0_cap / 4_u64 + 8_u64).to_u32, 0_u32, ring.RingDirection::Cmd, db.DoorbellConfig.default, db.DoorbellKicker.disabled)
    when Err(ring.ShmFault::MalformedPacket) then
    when _ then assert(false)
  end
  match ring.RingConsumer.create(q0_ctrl, q0_buf, q0_cap, 16_u32, 0_u32, ring.RingDirection::Cmd, db.DoorbellConfig.default, db.DoorbellKicker.disabled)
    when Err(ring.ShmFault::MalformedPacket) then
    when _ then assert(false)
  end
  match ring.RingConsumer.create(q0_ctrl, q0_buf, q0_cap, c.MAX_INLINE_PACKET_CAP + 8_u32, 0_u32, ring.RingDirection::Cmd, db.DoorbellConfig.default, db.DoorbellKicker.disabled)
    when Err(ring.ShmFault::MalformedPacket) then
    when _ then assert(false)
  end
  puts("  [ok] Bulk Arena G2H/H2G wrap-around, underflow guard, L2 epoch & resync")
end

def test_bulk_arena_zero_copy_peek_commit_and_two_part_write!
  # Verified helper edge cases
  assert(arena.arena_two_part_total_len(0_u64, 0_u64, 4096_u64).none?)
  assert(arena.arena_two_part_total_len(4097_u64, 0_u64, 4096_u64).none?)
  assert(arena.arena_two_part_total_len(3000_u64, 2000_u64, 4096_u64).none?)
  match arena.arena_two_part_total_len(28_u64, 1024_u64, 4096_u64)
    when Some(t) then test.eq!(t, 1052_u64)
    when None    then assert(false)
  end

  region = reg.ShmRegion.create_memfd("helios-shm-dm-zc-arena", 4194304_u64) or do assert(false); return end
  host_reg = region.clone_region
  host = reg.ShmHostSession.init(take host_reg, geom.ShmLayoutConfig.compact_for_testing(1_u32)) or do assert(false); return end
  guest_reg = region.clone_region
  guest_res = task_scope do |scope|
    gt = scope.spawn do
      reg.ShmGuestSession.attach(take guest_reg, c.FEAT_BULK_ARENA, 1_u32, 2000000000_u64)
    end
    _ = host.wait_guest_handshake(2000000000_u64) or do assert(false); return end
    gt.join
  end
  guest = guest_res or do assert(false); return end

  hq = host.take_queue_channel!(0_u32) or do assert(false); return end
  gq = guest.take_queue_channel!(0_u32) or do assert(false); return end
  mut prod = gq.bulk_tx or do assert(false); return end
  mut cons = hq.bulk_rx or do assert(false); return end
  g2h_cap = prod.capacity

  # Write header (16B) + payload (1024B) directly via zero-copy 2-part write
  mut hdr = Array[UInt8].filled(16, 0xAA_u8)
  mut pay = Array[UInt8].filled(1024, 0x55_u8)
  pay[0] = 0x12_u8
  pay[1023] = 0x34_u8
  bref = reg.arena_write_header_and_raw_blocking!(
    mut prod, hdr.as_bytes, pay.as_ptr, 1024_u64, true, 1000000000_u64
  ) or do assert(false); return end
  test.eq!(bref.len, 1040_u32)

  # Zero-copy peek_slice_ptr -> verify bytes in-place BEFORE commit_tail!
  sl = reg.arena_peek_slice(cons, bref) or do assert(false); return end
  test.eq!(sl.len, 1040_u64)
  test.eq!(Mem.volatile_read_u8(sl.addr), 0xAA_u8)
  test.eq!(Mem.volatile_read_u8(sl.addr + 15_u64), 0xAA_u8)
  test.eq!(Mem.volatile_read_u8(sl.addr + 16_u64), 0x12_u8)
  test.eq!(Mem.volatile_read_u8(sl.addr + 1039_u64), 0x34_u8)
  # Tail MUST still be 0 before commit_tail!
  test.eq!(cons.local_tail, 0_u64)
  _ = reg.arena_commit_tail!(mut cons, sl) or do assert(false); return end
  test.eq!(cons.local_tail, sl.new_tail)

  # Guard paths: double-commit rejected, unaligned commit rejected, empty/oversized 2-part write rejected
  assert(cons.commit_tail!(sl).err?)
  bad_unaligned = arena.BulkArenaSlice.new(addr: sl.addr, len: 64_u64, new_tail: sl.new_tail + 7_u64)
  assert(cons.commit_tail!(bad_unaligned).err?)
  assert(prod.try_write_header_and_raw!(0_u64, 0_u64, 0_u64, 0_u64).err?)
  assert(prod.try_write_header_and_raw!(0_u64, 16_u64, 0_u64, g2h_cap).err?)

  # Direct no_alloc write_header_and_raw_ptr! round-trip + guard
  bref2 = prod.write_header_and_raw_ptr!(
    ffi.ptr_to_u64(hdr.as_ptr), 16_u64, ffi.ptr_to_u64(pay.as_ptr), 128_u64, true, 1000000000_u64
  ) or do assert(false); return end
  test.eq!(bref2.len, 144_u32)
  sl2 = cons.peek_slice_ptr(bref2) or do assert(false); return end
  test.eq!(Mem.volatile_read_u8(sl2.addr + 16_u64), 0x12_u8)
  _ = cons.commit_tail!(sl2) or do assert(false); return end
  assert(prod.write_header_and_raw_ptr!(0_u64, 0_u64, 0_u64, 0_u64, true, 1000_u64).err?)
  puts("  [ok] Zero-copy BulkArena peek_slice_ptr/commit_tail! & 2-part header+raw write")
end

def test_ring_unaligned_tail_and_bulk_ref_len_regressions!
  region = reg.ShmRegion.create_memfd("helios-shm-dm-reg-fix", 4194304_u64) or do assert(false); return end
  host_reg = region.clone_region
  host = reg.ShmHostSession.init(take host_reg, geom.ShmLayoutConfig.compact_for_testing(1_u32)) or do assert(false); return end
  guest_reg = region.clone_region
  guest_res = task_scope do |scope|
    gt = scope.spawn do
      reg.ShmGuestSession.attach(take guest_reg, c.FEAT_BULK_ARENA, 1_u32, 2000000000_u64)
    end
    _ = host.wait_guest_handshake(2000000000_u64) or do assert(false); return end
    gt.join
  end
  guest = guest_res or do assert(false); return end
  hq = host.take_queue_channel!(0_u32) or do assert(false); return end
  gq = guest.take_queue_channel!(0_u32) or do assert(false); return end

  # 1. FLAG_BULK_REF with payload_len != 16 MUST be rejected on consumer pop (RFC-0002 §1.5)
  bad_bref = Array[UInt8].filled(8, 0xAA_u8)
  ok_push = reg.ring_try_push_bytes!(mut gq.cmd_tx, 0x0100_u16, c.FLAG_BULK_REF, 1_u64, 1_u64, bad_bref.as_bytes) or do assert(false); return end
  assert(ok_push)
  mut rx_buf = Array[UInt8].new
  match reg.ring_try_pop_array!(mut hq.cmd_rx, mut rx_buf)
    when Err(ring.ShmFault::MalformedPacket) then
    when _ then assert(false)
  end

  # 2. Unaligned consumer tail in QueuePairControl MUST be rejected when producer refreshes @cached_tail
  q0_ctrl = region.base_addr + host.geometry.queue_table_offset
  Atomic.store_u64_release(q0_ctrl + c.QPC_OFF_CMD_TAIL, 3_u64)
  fill_chunk = Array[UInt8].filled(4000, 0x55_u8)
  mut saw_corrupt_tail = false
  mut seq_n: UInt64 = 2_u64
  while seq_n < 64_u64
    match reg.ring_try_push_bytes!(mut gq.cmd_tx, 0x0003_u16, 0_u16, seq_n, 0_u64, fill_chunk.as_bytes)
      when Ok(_) then seq_n += 1_u64
      when Err(reg.ShmError::Fault(_))
        saw_corrupt_tail = true
        break
      when Err(_) then assert(false); break
    end
  end
  assert(saw_corrupt_tail)
  puts("  [ok] Ring unaligned tail & invalid FLAG_BULK_REF length regressions")
end

def main
  puts("=== Helios SHM Ring & Bulk Arena Test Suite ===")
  test_handshake_and_spsc_wrap_around!
  test_multithreaded_spsc_futex_backpressure!
  test_ring_validation_errors_backpressure_and_crc_faults!
  test_adversarial_corrupt_headers_resync_and_toctou_mutator!
  test_bulk_arena_wrap_underflow_epoch_and_resync!
  test_bulk_arena_zero_copy_peek_commit_and_two_part_write!
  test_ring_unaligned_tail_and_bulk_ref_len_regressions!
  puts("OK all ring & bulk arena tests passed")
end

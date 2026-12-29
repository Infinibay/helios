# Helios SHM — Host/Guest Session Lifecycle, Status Block Telemetry, ShmOwnerLock,
# File-Backed SHM & Adaptive Dekker Doorbell Test Suite

module HeliosShmSessionDoorbellTest

import std.test as test
import std.os as os
import std.os.ffi as ffi
import src.constants as c
import src.layout as layout
import src.geometry as geom
import src.doorbell as db
import src.ring as ring
import src.region as reg

def test_status_block_telemetry_and_monotonic_sync_slots!
  region = reg.ShmRegion.create_memfd("helios-shm-sb-test", 4194304_u64) or do assert(false); return end
  host_reg = region.clone_region
  host = reg.ShmHostSession.init(take host_reg, geom.ShmLayoutConfig.compact_for_testing(2_u32)) or do assert(false); return end
  sb = host.status_block

  assert(!sb.device_lost?)
  sb.store_heartbeat_ns!(123456789_u64)
  test.eq!(sb.load_heartbeat_ns, 123456789_u64)

  sb.mirror_vram_telemetry!(
    134217728_u64,
    268435456_u64,
    536870912_u64,
    c.VRAM_PRESSURE_ELEVATED,
    7_u64
  )
  test.eq!(sb.vram_used_bytes, 134217728_u64)
  test.eq!(sb.vram_soft_limit_bytes, 268435456_u64)
  test.eq!(sb.vram_hard_limit_bytes, 536870912_u64)
  test.eq!(sb.vram_pressure_level, c.VRAM_PRESSURE_ELEVATED)
  test.eq!(sb.vram_pressure_seq, 7_u64)

  # Out-of-range pressure clamps to VRAM_PRESSURE_CRITICAL (2)
  sb.mirror_vram_telemetry!(1_u64, 2_u64, 3_u64, 99_u32, 8_u64)
  test.eq!(sb.vram_pressure_level, c.VRAM_PRESSURE_CRITICAL)

  # Monotonic fetch_max sync slots never regress
  test.eq!(sb.read_sync_slot(42_u16).unwrap_or(999_u64), 0_u64)
  assert(sb.write_sync_slot!(42_u16, 10_u64))
  test.eq!(sb.read_sync_slot(42_u16).unwrap_or(0_u64), 10_u64)
  assert(sb.write_sync_slot!(42_u16, 5_u64))
  test.eq!(sb.read_sync_slot(42_u16).unwrap_or(0_u64), 10_u64)
  assert(sb.write_sync_slot!(42_u16, 12_u64))
  test.eq!(sb.read_sync_slot(42_u16).unwrap_or(0_u64), 12_u64)
  assert(sb.reset_sync_slot!(42_u16, 0_u64))
  test.eq!(sb.read_sync_slot(42_u16).unwrap_or(999_u64), 0_u64)
  assert(sb.read_sync_slot(c.SYNC_SLOT_COUNT.to_u16).none?)
  assert(!sb.write_sync_slot!(c.SYNC_SLOT_COUNT.to_u16, 1_u64))
  assert(!sb.reset_sync_slot!(c.SYNC_SLOT_COUNT.to_u16, 0_u64))

  sb.mirror_present_pacing!(
    100_u64,
    999999_u64,
    1_u32,
    144000_u32,
    1100_u32,
    c.PACING_FLAG_CLIENT_VRR_ENABLED,
    -250000
  )
  test.eq!(sb.last_present_complete_id, 100_u64)
  test.eq!(sb.last_present_timestamp_ns, 999999_u64)
  test.eq!(sb.encoder_queue_depth, 1_u32)
  test.eq!(sb.target_refresh_mhz, 144000_u32)
  test.eq!(sb.last_encode_us, 1100_u32)
  test.eq!(sb.pacing_flags, c.PACING_FLAG_CLIENT_VRR_ENABLED)
  test.eq!(sb.pacing_phase_offset_ns, -250000)

  sb.mirror_async_error!(-2_i32, 55_u64, 1_u16, 0x0150_u16, true, 1_u32)
  test.eq!(sb.first_async_error_vk_result, -2_i32)
  test.eq!(sb.first_async_error_seq, 55_u64)
  test.eq!(sb.first_async_error_queue_op, (1_u32 << 16_u32) | 0x0150_u32)
  test.eq!(sb.async_error_count, 1_u32)
  # Subsequent non-first error preserves first-error latch and bumps count
  sb.mirror_async_error!(-4_i32, 99_u64, 2_u16, 0x0200_u16, false, 2_u32)
  test.eq!(sb.first_async_error_vk_result, -2_i32)
  test.eq!(sb.async_error_count, 2_u32)

  sb.set_device_lost!
  assert(sb.device_lost?)
  puts("  [ok] HostStatusBlock telemetry, pacing, async error latch & monotonic sync slots")
end

def test_sequential_guest_reattach_and_attach_existing_guards!
  region = reg.ShmRegion.create_memfd("helios-shm-reattach", 4194304_u64) or do assert(false); return end
  host_reg = region.clone_region
  host = reg.ShmHostSession.init(take host_reg, geom.ShmLayoutConfig.compact_for_testing(2_u32)) or do assert(false); return end

  # Before first handshake, attach_existing rejects HOST_STATE_READY
  r_early = region.clone_region
  match reg.ShmGuestSession.attach_existing(take r_early)
    when Err(reg.ShmError::InvalidState(st)) then test.eq!(st, c.HOST_STATE_READY)
    when _ then assert(false)
  end

  # Process #1 attaches and completes READY -> ACTIVE handshake
  r1 = region.clone_region
  guest1_res = task_scope do |scope|
    t1 = scope.spawn do
      reg.ShmGuestSession.attach(
        take r1,
        c.FEAT_COHERENT_SHM | c.FEAT_MULTI_QUEUE | c.FEAT_BULK_ARENA,
        2_u32,
        2000000000_u64
      )
    end
    active = host.wait_guest_handshake(2000000000_u64) or do assert(false); return end
    g1_res = t1.join
    match g1_res
      when Ok(g1) then
        test.eq!(g1.active_features, active)
        Ok(g1)
      when Err(e) then Err(e)
    end
  end
  guest1 = guest1_res or do assert(false); return end

  hq = host.take_queue_channel!(0_u32) or do assert(false); return end
  rx_buf = Array[UInt8].new
  comp_buf = Array[UInt8].new

  gq1 = guest1.take_queue_channel!(0_u32) or do assert(false); return end
  seq1 = gq1.cmd_tx.alloc_seq!
  test.eq!(seq1, 1_u64)
  _ = reg.ring_push_blocking_bytes!(mut gq1.cmd_tx, 0x0003_u16, c.FLAG_SYNC_REPLY, seq1, 0_u64, "proc1".as_bytes, true, 2000000000_u64) or do assert(false); return end
  h1_opt = reg.ring_pop_blocking_array!(mut hq.cmd_rx, mut rx_buf, true, 2000000000_u64) or do assert(false); return end
  h1 = h1_opt or do assert(false); return end
  test.eq!(h1.seq_id, seq1)
  test.eq!(rx_buf.size, 37_u64)
  _ = reg.ring_push_blocking_bytes!(mut hq.comp_tx, 0x0003_u16, 0_u16, seq1, 0_u64, "ack1".as_bytes, true, 2000000000_u64) or do assert(false); return end
  c1_opt = reg.ring_pop_blocking_array!(mut gq1.comp_rx, mut comp_buf, true, 2000000000_u64) or do assert(false); return end
  c1 = c1_opt or do assert(false); return end
  test.eq!(c1.seq_id, seq1)

  # Host remains HOST_STATE_ACTIVE -> Process #2 re-attaches directly via attach()!
  test.eq!(host.superblock.load_host_state, c.HOST_STATE_ACTIVE)
  r2 = region.clone_region
  guest2 = reg.ShmGuestSession.attach(
    take r2,
    c.FEAT_COHERENT_SHM | c.FEAT_MULTI_QUEUE | c.FEAT_BULK_ARENA,
    2_u32,
    2000000000_u64
  ) or do assert(false); return end
  test.eq!(guest2.active_features, guest1.active_features)
  test.eq!(host.superblock.load_guest_state, c.GUEST_STATE_ACTIVE)
  assert(guest2.multi_process_capable?)
  assert(guest2.cached_wb?)
  assert(guest2.coherent_heap_raw.some?)
  assert(host.coherent_heap_raw.some?)

  gq2 = guest2.take_queue_channel!(0_u32) or do assert(false); return end
  seq2 = gq2.cmd_tx.alloc_seq!
  test.eq!(seq2, 2_u64)
  _ = reg.ring_push_blocking_bytes!(mut gq2.cmd_tx, 0x0003_u16, c.FLAG_SYNC_REPLY, seq2, 0_u64, "proc2".as_bytes, true, 2000000000_u64) or do assert(false); return end
  h2_opt = reg.ring_pop_blocking_array!(mut hq.cmd_rx, mut rx_buf, true, 2000000000_u64) or do assert(false); return end
  h2 = h2_opt or do assert(false); return end
  test.eq!(h2.seq_id, seq2)

  # attach_existing succeeds now that HOST_STATE_ACTIVE
  r_ex = region.clone_region
  assert(reg.ShmGuestSession.attach_existing(take r_ex).ok?)

  # Corrupt max_inline_packet_bytes in superblock (< 32 and > cmd_cap / 4) rejected by attach_existing
  orig_max_inline = Mem.volatile_read_u32(region.base_addr + c.SB_OFF_MAX_INLINE_PACKET_BYTES)
  Mem.volatile_write_u32(region.base_addr + c.SB_OFF_MAX_INLINE_PACKET_BYTES, 16_u32)
  r_bad_mi1 = region.clone_region
  match reg.ShmGuestSession.attach_existing(take r_bad_mi1)
    when Err(reg.ShmError::InvalidSuperblock(_)) then
    when _ then assert(false)
  end
  Mem.volatile_write_u32(region.base_addr + c.SB_OFF_MAX_INLINE_PACKET_BYTES, 32768_u32) # > 64 KiB / 4
  r_bad_mi2 = region.clone_region
  match reg.ShmGuestSession.attach_existing(take r_bad_mi2)
    when Err(reg.ShmError::InvalidSuperblock(_)) then
    when _ then assert(false)
  end
  Mem.volatile_write_u32(region.base_addr + c.SB_OFF_MAX_INLINE_PACKET_BYTES, orig_max_inline)

  # Truncating queue_table_size in superblock causes attach_existing to reject InvalidSuperblock
  Mem.volatile_write_u64(region.base_addr + c.SB_OFF_QUEUE_TABLE_SIZE, c.QUEUE_PAIR_CONTROL_STRIDE.to_u64)
  r_bad = region.clone_region
  match reg.ShmGuestSession.attach_existing(take r_bad)
    when Err(reg.ShmError::InvalidSuperblock(_)) then
    when _ then assert(false)
  end
  puts("  [ok] Sequential guest reattach, attach_existing & queue_table_size guard")
end

def test_session_epoch_shutdown_and_restart!
  region = reg.ShmRegion.create_memfd("helios-shm-epoch", 4194304_u64) or do assert(false); return end
  cfg1 = geom.ShmLayoutConfig.compact_for_testing(2_u32) with { session_epoch: 0_u64 }
  h1_reg = region.clone_region
  host1 = reg.ShmHostSession.init(take h1_reg, cfg1) or do assert(false); return end
  epoch1 = host1.session_epoch
  assert(epoch1 != 0_u64)

  g_reg = region.clone_region
  guest1_res = task_scope do |scope|
    ht = scope.spawn do
      _ = host1.wait_guest_handshake(2000000000_u64)
    end
    g = reg.ShmGuestSession.attach(take g_reg, c.FEAT_BULK_ARENA | c.FEAT_MULTI_QUEUE, 2_u32, 2000000000_u64)
    ht.join
    g
  end
  guest1 = guest1_res or do assert(false); return end

  test.eq!(guest1.attached_session_epoch, epoch1)
  assert(!guest1.host_session_stale?)

  # 1. Host marks shutdown -> guest detects stale immediately
  host1.mark_shutdown!
  assert(guest1.host_session_stale?)

  # 2. New host restarts on same region with fresh epoch -> old guest STILL stale
  cfg2 = geom.ShmLayoutConfig.compact_for_testing(4_u32) with { session_epoch: 0_u64 }
  h2_reg = region.clone_region
  host2 = reg.ShmHostSession.init(take h2_reg, cfg2) or do assert(false); return end
  epoch2 = host2.session_epoch
  assert(epoch2 != 0_u64)
  assert(epoch2 != epoch1)
  assert(guest1.host_session_stale?)

  # 3. New guest attaches cleanly to epoch2 and sees 4 queues
  g2_reg = region.clone_region
  guest2_res = task_scope do |scope|
    ht2 = scope.spawn do
      _ = host2.wait_guest_handshake(2000000000_u64)
    end
    g = reg.ShmGuestSession.attach(take g2_reg, c.FEAT_BULK_ARENA | c.FEAT_MULTI_QUEUE, 4_u32, 2000000000_u64)
    ht2.join
    g
  end
  guest2 = guest2_res or do assert(false); return end
  test.eq!(guest2.attached_session_epoch, epoch2)
  test.eq!(guest2.geometry.queue_count, 4_u32)
  assert(!guest2.host_session_stale?)
  assert(guest1.host_session_stale?)
  puts("  [ok] Session epoch detects host shutdown & restart immediately")
end

def test_owner_lock_and_file_backed_shm!
  pid = os.pid
  lock_path = "/tmp/helios-shm-dm-owner-lock-#{pid}.lock"
  first_opt = reg.ShmOwnerLock.try_acquire(lock_path) or do assert(false); return end
  first = first_opt or do assert(false); return end
  assert(first.held?)
  second = reg.ShmOwnerLock.try_acquire(lock_path) or do assert(false); return end
  assert(second.none?)
  first.release!
  assert(!first.held?)
  third = reg.ShmOwnerLock.try_acquire(lock_path) or do assert(false); return end
  assert(third.some?)
  _ = reg.unlink_file(lock_path)

  # File-backed SHM create_file + open_file + corrupt magic detection
  shm_path = "/tmp/helios-shm-dm-file-#{pid}.shm"
  created = reg.ShmRegion.create_file(shm_path, 4194304_u64) or do assert(false); return end
  hf_reg = created.clone_region
  host_f = reg.ShmHostSession.init(take hf_reg, geom.ShmLayoutConfig.compact_for_testing(1_u32)) or do assert(false); return end
  host_f.superblock.store_host_state_release!(c.HOST_STATE_ACTIVE)

  opened = reg.ShmRegion.open_file(shm_path) or do assert(false); return end
  test.eq!(opened.len, 4194304_u64)
  op_ok = opened.clone_region
  assert(reg.ShmGuestSession.attach_existing(take op_ok).ok?)

  # Corrupt superblock magic ("BAD!") -> attach_existing rejects InvalidSuperblock
  Mem.volatile_write_u32(created.base_addr + c.SB_OFF_MAGIC, 0x21444142_u32)
  op_bad = opened.clone_region
  match reg.ShmGuestSession.attach_existing(take op_bad)
    when Err(reg.ShmError::InvalidSuperblock(_)) then
    when _ then assert(false)
  end
  _ = reg.unlink_file(shm_path)
  puts("  [ok] ShmOwnerLock flock exclusivity & file-backed SHM roundtrip")
end

def counting_kick(ctx: UInt64, _queue_id: UInt32)
  _ = Atomic.fetch_add_i32(ctx, 1_i32)
end

def counting_wait(_ctx: UInt64, _queue_id: UInt32, timeout_ns: UInt64)
  capped = if timeout_ns < 10000000_u64 then timeout_ns else 10000000_u64 end
  db.sleep_high_res_ns(capped)
end

def test_doorbell_policies_kicker_and_spin_poll!
  # DoorbellMode raw conversions
  assert(db.DoorbellMode.from_raw(0_u32).eq?(db.DoorbellMode::SpinPoll))
  assert(db.DoorbellMode.from_raw(1_u32).eq?(db.DoorbellMode::EventFd))
  assert(db.DoorbellMode.from_raw(2_u32).eq?(db.DoorbellMode::IvshmemMsix))
  assert(db.DoorbellMode.from_raw(3_u32).eq?(db.DoorbellMode::Futex))
  assert(db.DoorbellMode.from_raw(99_u32).eq?(db.DoorbellMode::SpinPoll))
  test.eq!(db.DoorbellMode::EventFd.as_raw, 1_u32)
  test.eq!(db.DoorbellMode::IvshmemMsix.as_raw, 2_u32)
  test.eq!(db.DoorbellMode::Futex.as_raw, 3_u32)

  # Win32 relative due time vectors
  test.eq!(db.duration_ns_to_win32_relative_due_time(0_u64), -1)
  test.eq!(db.duration_ns_to_win32_relative_due_time(1_u64), -1)
  test.eq!(db.duration_ns_to_win32_relative_due_time(100_u64), -1)
  test.eq!(db.duration_ns_to_win32_relative_due_time(101_u64), -2)
  test.eq!(db.duration_ns_to_win32_relative_due_time(250000_u64), -2500)
  test.eq!(db.duration_ns_to_win32_relative_due_time(1000000_u64), -10000)
  test.eq!(db.duration_ns_to_win32_relative_due_time(UInt64::MAX), -184467440737095517)
  test.eq!(db.duration_u128_ns_to_win32_relative_due_time(0_u128), -1)
  test.eq!(db.duration_u128_ns_to_win32_relative_due_time(250000_u128), -2500)
  test.eq!(db.duration_u128_ns_to_win32_relative_due_time(UInt128::MAX), -9223372036854775807)

  # Windows 2 ms SpinPoll floor vs Linux passthrough
  test.eq!(db.effective_spin_budget_ns(c.DOORBELL_MODE_SPIN_POLL, c.DEFAULT_SPIN_BUDGET_NS, true), c.WINDOWS_DEFAULT_SPIN_BUDGET_NS)
  test.eq!(db.effective_spin_budget_ns(c.DOORBELL_MODE_SPIN_POLL, 5000000_u64, true), 5000000_u64)
  test.eq!(db.effective_spin_budget_ns(c.DOORBELL_MODE_SPIN_POLL, 0_u64, true), 0_u64)
  test.eq!(db.effective_spin_budget_ns(c.DOORBELL_MODE_FUTEX, c.DEFAULT_SPIN_BUDGET_NS, true), c.DEFAULT_SPIN_BUDGET_NS)
  test.eq!(db.effective_spin_budget_ns(c.DOORBELL_MODE_SPIN_POLL, c.DEFAULT_SPIN_BUDGET_NS, false), c.DEFAULT_SPIN_BUDGET_NS)

  # Adaptive host active vs idle decay
  base = db.DoorbellConfig.new(
    mode: db.DoorbellMode::SpinPoll,
    spin_budget_ns: c.DEFAULT_SPIN_BUDGET_NS,
    yield_iters: 16_u32,
    max_poll_sleep_us: 1000_u64
  )
  act_linux = db.adaptive_host_doorbell_config(base, true, false)
  test.eq!(act_linux.spin_budget_ns, db.HOST_ACTIVE_SPIN_BUDGET_NS)
  test.eq!(act_linux.max_poll_sleep_us, db.HOST_ACTIVE_MAX_POLL_SLEEP_US)
  idle_linux = db.adaptive_host_doorbell_config(base, false, false)
  test.eq!(idle_linux.spin_budget_ns, base.spin_budget_ns)
  test.eq!(idle_linux.max_poll_sleep_us, base.max_poll_sleep_us)
  win_cfg = db.adaptive_host_doorbell_config(base, true, true)
  test.eq!(win_cfg.spin_budget_ns, base.spin_budget_ns)
  futex_cfg = db.adaptive_host_doorbell_config(base with { mode: db.DoorbellMode::Futex }, true, false)
  test.eq!(futex_cfg.spin_budget_ns, base.spin_budget_ns)
  zero_cfg = db.adaptive_host_doorbell_config(base with { spin_budget_ns: 0_u64 }, true, false)
  test.eq!(zero_cfg.spin_budget_ns, 0_u64)
  test.eq!(zero_cfg.max_poll_sleep_us, 1000_u64)

  # sleep_high_res_ns(0) returns immediately; 250 us completes promptly
  t0 = Clock.monotonic_ns
  db.sleep_high_res_ns(0_u64)
  d0 = Clock.monotonic_ns - t0
  assert(d0 < 50000000)
  t1 = Clock.monotonic_ns
  db.sleep_high_res_ns(250000_u64)
  d1 = Clock.monotonic_ns - t1
  assert(d1 < 50000000)

  # DoorbellKicker invoked on sleeping consumer in EventFd mode (spin_budget_ns = 0)
  kick_count = 0_i32
  kick_addr = ffi.ptr_to_u64(Mem.addr_of(mut kick_count))
  kicker = db.DoorbellKicker.create(kick_addr, counting_kick, counting_wait)

  region = reg.ShmRegion.create_memfd("helios-shm-kicker", 4194304_u64) or do assert(false); return end
  cfg = geom.ShmLayoutConfig.compact_for_testing(1_u32) with {
    doorbell_mode: c.DOORBELL_MODE_EVENTFD,
    spin_budget_ns: 0_u64
  }
  hk_reg = region.clone_region
  host = reg.ShmHostSession.init(take hk_reg, cfg) or do assert(false); return end
  g_reg = region.clone_region
  guest_res = task_scope do |scope|
    gt = scope.spawn do
      reg.ShmGuestSession.attach(take g_reg, c.FEAT_BULK_ARENA, 1_u32, 2000000000_u64)
    end
    _ = host.wait_guest_handshake(2000000000_u64) or do assert(false); return end
    gt.join
  end
  guest = guest_res or do assert(false); return end

  hq = host.take_queue_channel!(0_u32, kicker) or do assert(false); return end
  gq = guest.take_queue_channel!(0_u32, kicker) or do assert(false); return end
  adapted = db.DoorbellConfig.for_host_activity(hq.cmd_rx.doorbell_config, true)
  hq.cmd_rx.set_doorbell_config!(adapted)
  test.eq!(hq.cmd_rx.doorbell_config.spin_budget_ns, adapted.spin_budget_ns)

  # Wait deterministically until consumer actually publishes CONS_STATE_SLEEPING
  ctrl0_addr = region.base_addr + host.geometry.queue_table_offset
  cons_state_addr = ctrl0_addr + c.QPC_OFF_CMD_CONS_STATE

  task_scope do |scope|
    cons = scope.spawn(take hq) do |mut hq|
      buf = Array[UInt8].new
      hdr_opt = reg.ring_pop_blocking_array!(mut hq.cmd_rx, mut buf, true, 2000000000_u64) or do assert(false); return end
      hdr = hdr_opt or do assert(false); return end
      test.eq!(hdr.seq_id, 7_u64)
    end
    waited_ms = 0
    while layout.atomic_load_u32_acquire(cons_state_addr) != c.CONS_STATE_SLEEPING && waited_ms < 500
      db.sleep_high_res_ns(1000000_u64)
      waited_ms += 1
    end
    _ = reg.ring_push_blocking_bytes!(mut gq.cmd_tx, 0x0003_u16, 0_u16, 7_u64, 0_u64, "wake".as_bytes, true, 2000000000_u64) or do assert(false); return end
    cons.join
  end
  kicks_got = Atomic.load_i32_acquire(kick_addr)
  assert(kicks_got >= 1_i32)
  assert(Atomic.load_u64_acquire(ctrl0_addr + c.QPC_OFF_CMD_DOORBELL_KICKS) >= 1_u64)

  # SpinPoll end-to-end 40 x 4 KiB wrap-around roundtrip (wc_store_fence ordering)
  reg_sp = reg.ShmRegion.create_memfd("helios-shm-spinpoll", 4194304_u64) or do assert(false); return end
  cfg_sp = geom.ShmLayoutConfig.compact_for_testing(1_u32) with { host_features: c.FEAT_BULK_ARENA }
  hsp_reg = reg_sp.clone_region
  host_sp = reg.ShmHostSession.init(take hsp_reg, cfg_sp) or do assert(false); return end
  guest_sp_reg = reg_sp.clone_region

  task_scope do |scope|
    ht = scope.spawn(take host_sp) do |mut host_sp|
      _ = host_sp.wait_guest_handshake(3000000000_u64) or do assert(false); return end
      hq_s = host_sp.take_queue_channel!(0_u32) or do assert(false); return end
      spin_cfg = db.DoorbellConfig.new(
        mode: db.DoorbellMode::SpinPoll,
        spin_budget_ns: 50000_u64,
        yield_iters: 8_u32,
        max_poll_sleep_us: 100_u64
      )
      hq_s.cmd_rx.set_doorbell_config!(spin_cfg)
      buf = Array[UInt8].new
      rep = Array[UInt8].new
      rep.resize!(16_u64)
      i: UInt64 = 1_u64
      while i <= 40_u64
        hdr_opt = reg.ring_pop_blocking_array!(mut hq_s.cmd_rx, mut buf, true, 2000000000_u64) or do assert(false); break end
        hdr = hdr_opt or do assert(false); break end
        test.eq!(hdr.seq_id, i)
        test.eq!(hdr.payload_len, 4096_u32)
        test.eq!(buf[32_u64], i.to_u8)
        test.eq!(buf[32_u64 + 4095_u64], i.to_u8)
        rep[0_u64] = i.to_u8
        _ = reg.ring_push_blocking_bytes!(mut hq_s.comp_tx, hdr.opcode, 0_u16, i, 1_u64, rep.as_bytes, true, 2000000000_u64) or do assert(false); break end
        i += 1_u64
      end
      hq_s.cmd_rx.resync_drop_pending!
    end

    guest_sp = reg.ShmGuestSession.attach(take guest_sp_reg, c.FEAT_BULK_ARENA, 1_u32, 3000000000_u64) or do assert(false); return end
    gq_s = guest_sp.take_queue_channel!(0_u32) or do assert(false); return end
    reply_buf = Array[UInt8].new
    p4k = Array[UInt8].new
    p4k.resize!(4096_u64)
    i: UInt64 = 1_u64
    while i <= 40_u64
      k: Size = 0_u64
      while k < 4096_u64
        p4k[k] = i.to_u8
        k += 1_u64
      end
      seq = gq_s.cmd_tx.alloc_seq!
      test.eq!(seq, i)
      _ = reg.ring_push_blocking_bytes!(mut gq_s.cmd_tx, 0x0002_u16, 0_u16, seq, 1_u64, p4k.as_bytes, true, 2000000000_u64) or do assert(false); break end
      rhdr_opt = reg.ring_pop_blocking_array!(mut gq_s.comp_rx, mut reply_buf, true, 2000000000_u64) or do assert(false); break end
      rhdr = rhdr_opt or do assert(false); break end
      test.eq!(rhdr.seq_id, i)
      test.eq!(reply_buf[32_u64], i.to_u8)
      i += 1_u64
    end
    ht.join
  end

  # Invalid ShmRegion & session error paths + ShmRegion/ShmError/epoch/guest-view helpers
  assert(reg.ShmRegion.create_memfd("bad-size", 4096_u64).err?)
  assert(reg.ShmRegion.create_file("/tmp/bad-size.shm", 1024_u64).err?)
  assert(reg.ShmRegion.open_file("/tmp/nonexistent-helios-shm-xyz.shm").err?)
  assert(reg.ShmRegion.from_raw_fd(-1_i32, 65536_u64).err?)
  test.eq!(reg.ensure_nonzero_epoch(0_u64, 0_u64), 1_u64)
  test.eq!(reg.ensure_nonzero_epoch(0_u64, 42_u64), 42_u64)
  test.eq!(reg.ensure_nonzero_epoch(99_u64, 42_u64), 99_u64)
  ep_a = reg.generate_unique_session_epoch
  ep_b = reg.generate_unique_session_epoch
  assert(ep_a != 0_u64 && ep_b != 0_u64 && ep_a != ep_b)

  # ShmRegion metadata accessors & ShmHostSession.clone_region + ShmGuestSession views
  assert(!region.empty?)
  assert(ffi.ptr_to_u64(region.base_ptr) == region.base_addr)
  assert(region.raw_fd >= 0_i32)
  assert(region.strong_count >= 1)
  host_cloned = host.clone_region
  test.eq!(host_cloned.base_addr, region.base_addr)
  test.eq!(guest.superblock.addr, region.base_addr)
  test.eq!(guest.status_block.addr, region.base_addr + host.geometry.status_block_offset)

  # reg.from_geom_err (all 8 variants) & reg.from_push_err (all 4 variants)
  match reg.from_geom_err(geom.GeometryError::InvalidQueueCount)
    when reg.ShmError::InvalidConfig(_) then
    when _ then assert(false)
  end
  match reg.from_geom_err(geom.GeometryError::InvalidTotalSize)
    when reg.ShmError::InvalidConfig(_) then
    when _ then assert(false)
  end
  match reg.from_geom_err(geom.GeometryError::InvalidCmdRingCap)
    when reg.ShmError::InvalidConfig(_) then
    when _ then assert(false)
  end
  match reg.from_geom_err(geom.GeometryError::InvalidCompRingCap)
    when reg.ShmError::InvalidConfig(_) then
    when _ then assert(false)
  end
  match reg.from_geom_err(geom.GeometryError::InvalidCoherentAlign)
    when reg.ShmError::InvalidConfig(_) then
    when _ then assert(false)
  end
  match reg.from_geom_err(geom.GeometryError::BulkPerQueueTooSmall)
    when reg.ShmError::InvalidConfig(_) then
    when _ then assert(false)
  end
  match reg.from_geom_err(geom.GeometryError::ShmTooSmall)
    when reg.ShmError::InvalidConfig(_) then
    when _ then assert(false)
  end
  match reg.from_geom_err(geom.GeometryError::Overflow)
    when reg.ShmError::InvalidConfig(_) then
    when _ then assert(false)
  end
  match reg.from_push_err(ring.RingPushErr::PacketTooLarge(10_u64, 8_u64))
    when reg.ShmError::PacketTooLarge(10_u64, 8_u64) then
    when _ then assert(false)
  end
  match reg.from_push_err(ring.RingPushErr::InvalidPacket)
    when reg.ShmError::InvalidPacket(_) then
    when _ then assert(false)
  end
  match reg.from_push_err(ring.RingPushErr::Timeout)
    when reg.ShmError::Timeout then
    when _ then assert(false)
  end
  match reg.from_push_err(ring.RingPushErr::Fault(ring.ShmFault::CorruptCursor))
    when reg.ShmError::Fault(ring.ShmFault::CorruptCursor) then
    when _ then assert(false)
  end

  # Direct DoorbellKicker, DoorbellConfig.for_guest_session, futex_wait/wake, notify_* & wait_for_space
  assert(!db.DoorbellKicker.disabled.enabled?)
  assert(kicker.enabled?)
  kicks_before = Atomic.load_i32_acquire(kick_addr)
  kicker.kick(0_u32)
  test.eq!(Atomic.load_i32_acquire(kick_addr), kicks_before + 1_i32)
  kicker.wait_kick(0_u32, 10000_u64)
  g_cfg = db.DoorbellConfig.for_guest_session(db.DoorbellMode::SpinPoll, c.DEFAULT_SPIN_BUDGET_NS)
  test.eq!(g_cfg.mode.as_raw, c.DOORBELL_MODE_SPIN_POLL)

  # Direct Linux futex_wait mismatch returns immediately + futex_wake on idle word
  fw_word: UInt32 = 1_u32
  fw_addr = ffi.ptr_to_u64(Mem.addr_of(mut fw_word))
  db.futex_wait(fw_addr, 2_u32, true, 1000000_u64)
  db.futex_wake(fw_addr, 1_i32)

  # Direct Dekker notify_consumer_if_sleeping, wait_for_space & notify_producer_if_waiting
  cs_cell: UInt32 = c.CONS_STATE_SLEEPING
  kc_cell: UInt64 = 0_u64
  cs_a = ffi.ptr_to_u64(Mem.addr_of(mut cs_cell))
  kc_a = ffi.ptr_to_u64(Mem.addr_of(mut kc_cell))
  db.notify_consumer_if_sleeping(cs_a, kc_a, db.DoorbellMode::Futex, 0_u32, db.DoorbellKicker.disabled)
  test.eq!(Atomic.load_u64_acquire(kc_a), 1_u64)
  test.eq!(layout.atomic_load_u32_acquire(cs_a), c.CONS_STATE_POLLING)

  tail_cell: UInt64 = 0_u64
  ps_cell: UInt32 = c.PROD_STATE_ACTIVE
  tail_a = ffi.ptr_to_u64(Mem.addr_of(mut tail_cell))
  ps_a = ffi.ptr_to_u64(Mem.addr_of(mut ps_cell))
  futex_short = db.DoorbellConfig.new(
    mode: db.DoorbellMode::Futex,
    spin_budget_ns: 0_u64,
    yield_iters: 0_u32,
    max_poll_sleep_us: 250_u64
  )
  assert(!db.wait_for_space(tail_a, 65536_u64, 65536_u64, 64_u64, ps_a, futex_short, 0_u32, db.DoorbellKicker.disabled, true, 2000000_u64))
  task_scope do |scope|
    reclaimer = scope.spawn do
      db.sleep_high_res_ns(1000000_u64)
      Atomic.store_u64_release(tail_a, 128_u64)
      db.notify_producer_if_waiting(ps_a, db.DoorbellMode::Futex, 0_u32, db.DoorbellKicker.disabled)
    end
    assert(db.wait_for_space(tail_a, 65536_u64, 65536_u64, 64_u64, ps_a, futex_short, 0_u32, db.DoorbellKicker.disabled, true, 1000000000_u64))
    reclaimer.join
  end
  test.eq!(layout.atomic_load_u32_acquire(ps_a), c.PROD_STATE_ACTIVE)

  # Direct SpinPoll wait_for_data timeout + concurrent wake
  head_cell: UInt64 = 0_u64
  state_cell: UInt32 = c.CONS_STATE_POLLING
  head_a = ffi.ptr_to_u64(Mem.addr_of(mut head_cell))
  state_a = ffi.ptr_to_u64(Mem.addr_of(mut state_cell))
  short_cfg = db.DoorbellConfig.new(
    mode: db.DoorbellMode::SpinPoll,
    spin_budget_ns: 1000_u64,
    yield_iters: 2_u32,
    max_poll_sleep_us: 250_u64
  )
  assert(!db.wait_for_data(head_a, 0_u64, state_a, short_cfg, 0_u32, db.DoorbellKicker.disabled, true, 2000000_u64))
  test.eq!(layout.atomic_load_u32_acquire(state_a), c.CONS_STATE_POLLING)

  task_scope do |scope|
    prod = scope.spawn do
      db.sleep_high_res_ns(1000000_u64)
      Atomic.store_u64_release(head_a, 64_u64)
    end
    assert(db.wait_for_data(head_a, 0_u64, state_a, short_cfg, 0_u32, db.DoorbellKicker.disabled, true, 1000000000_u64))
    prod.join
  end
  test.eq!(layout.atomic_load_u32_acquire(state_a), c.CONS_STATE_POLLING)

  # Host handshake timeout when no guest attaches
  r_to = reg.ShmRegion.create_memfd("helios-shm-timeout", 4194304_u64) or do assert(false); return end
  r_to_h = r_to.clone_region
  host_to = reg.ShmHostSession.init(take r_to_h, geom.ShmLayoutConfig.compact_for_testing(1_u32)) or do assert(false); return end
  assert(host_to.poll_guest_handshake.none?)
  match host_to.wait_guest_handshake(2000000_u64)
    when Err(reg.ShmError::Timeout) then
    when _ then assert(false)
  end

  puts("  [ok] Doorbell policies, kicker wake & SpinPoll 40x4KiB wrap-around roundtrip")
end

def main
  puts("=== Helios SHM Session & Doorbell Test Suite ===")
  test_status_block_telemetry_and_monotonic_sync_slots!
  test_sequential_guest_reattach_and_attach_existing_guards!
  test_session_epoch_shutdown_and_restart!
  test_owner_lock_and_file_backed_shm!
  test_doorbell_policies_kicker_and_spin_poll!
  puts("OK all session & doorbell tests passed")
end

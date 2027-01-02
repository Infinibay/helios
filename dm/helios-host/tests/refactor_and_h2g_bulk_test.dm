# Helios Host — Wave 1 Refactor Coverage & H2G BulkArena (`>= 64 KiB`) Regression Test (#300 Bug #1)
# Owns:    Regression test proving CompRing vs CmdRing max_inline_packet_bytes fix + 100% direct pub def coverage of Wave 1 submodules
# Flow:    dm test -> refactor_and_h2g_bulk_test -> {shm_poller, control_http, vk_abi, vk_device_init, vk_replay, session_*}
# Failure: fails immediately if >= 64 KiB SHM H2G reply drops or corrupts, or if any LP64 struct builder offset drifts
# Debug:   DM_ALLOC_DEBUG=1 dm test tests/refactor_and_h2g_bulk_test.dm

module HeliosHostRefactorAndH2gBulkTest

import std.test as t
import std.os as os
import std.net as net
import std.sync.thread as sthread
import std.core.endian as endian
import helios_proto.opcodes as op
import helios_proto.events as events
import helios_proto.codec as codec
import helios_shm.constants as shm_c
import helios_shm.geometry as shm_geom
import helios_shm.layout as shm_layout
import helios_shm.region as shm_region
import control_api as api
import control_http as chttp
import gpu_backend as gpu
import vram_ledger as ledger
import scheduler as sched
import cache as cache
import present_ipc as pipc
import session as sess
import session_auth as sa
import session_resources as sres
import session_vk_mem as vk_mem
import session_vk_objs as vk_objs
import session_vk_sync as vk_sync
import session_wsi as wsi
import shm_poller as sp
import vk_abi as vk_abi
import vk_device_init as vk_init
import vk_replay as vk_replay
import vk_exec as vk_exec

# ============================================================================
# 1. Regression Test for #300 Bug #1: H2G BulkArena Spill when Reply >= 64 KiB
#    and CompRing (256 KiB, max_inline=64 KiB) < CmdRing (2 MiB, max_inline=512 KiB)
# ============================================================================

def test_shm_h2g_bulk_arena_reply_gt_64kib
  shm_path = "/tmp/helios-h2g-bulk-regress-#{os.pid}.shm"
  _ = shm_region.unlink_file(shm_path)

  # 64 MiB / 2 queues => CmdRing = 2 MiB (max_inline 512 KiB), CompRing = 256 KiB (max_inline 64 KiB)
  layout_cfg = api.build_shm_layout_config(67_108_864_u64, 2_u32)
  h_reg = match shm_region.ShmRegion.create_file(shm_path, 67_108_864_u64)
    when Ok(r)  then r
    when Err(_) then assert(false); return ()
  end
  mut host_shm = match shm_region.ShmHostSession.init(take h_reg, layout_cfg)
    when Ok(h)  then h
    when Err(_) then assert(false); return ()
  end
  g_reg = match shm_region.ShmRegion.open_file(shm_path)
    when Ok(r)  then r
    when Err(_) then assert(false); return ()
  end

  # Complete SHM READY -> ACTIVE handshake concurrently
  mut g_sess_opt: Option[shm_region.ShmGuestSession] = None
  mut h_accepted = false
  task_scope do |scope|
    g_task = scope.spawn(take g_reg) do |gr|
      req_feats = shm_c.FEAT_COHERENT_SHM | shm_c.FEAT_MULTI_QUEUE | shm_c.FEAT_BULK_ARENA | shm_c.FEAT_CUDA_PROXY
      shm_region.ShmGuestSession.attach(take gr, req_feats, 2_u32, 2_000_000_000_u64)
    end
    for _w in 0...500
      if host_shm.poll_guest_handshake.some?
        h_accepted = true
        break
      end
      sthread.sleep_ns(1_000_000)
    end
    match g_task.join
      when Ok(gs) then g_sess_opt = Some(take gs)
      when Err(_) then ()
    end
  end
  assert(h_accepted)
  mut guest_shm = match take g_sess_opt
    when Some(gs) then gs
    when None     then assert(false); return ()
  end

  mut hch = match host_shm.take_queue_channel!(0_u32)
    when Ok(c)  then c
    when Err(_) then assert(false); return ()
  end
  mut gch = match guest_shm.take_queue_channel!(0_u32)
    when Ok(c)  then c
    when Err(_) then assert(false); return ()
  end

  # Verify the exact asymmetry that caused #300 Bug #1: comp_tx.max_inline < 131_072 <= cmd_rx.max_inline
  assert(hch.comp_tx.max_inline_packet_bytes < 131_072_u64)
  assert(hch.cmd_rx.max_inline_packet_bytes >= 131_072_u64)

  # Build a 128 KiB (131,072 B) deterministic PING payload
  payload_len: UInt64 = 131_072_u64
  mut ping_buf = Array[UInt8].with_capacity(payload_len)
  for i in 0_u64...payload_len
    ping_buf.push!(((i * 37_u64 + 11_u64) & 0xFF_u64).to_u8)
  end

  # Guest pushes inline into CmdRing (128 KiB <= 512 KiB CmdRing inline cap)
  match shm_region.ring_try_push_bytes!(mut gch.cmd_tx, op.OP_CTRL_PING, op.FLAG_SYNC_REPLY, 42_u64, 0_u64, ping_buf.as_bytes)
    when Ok(_)  then ()
    when Err(_) then assert(false); return ()
  end

  mut vm_sess = sess.VmSession.create("vm-h2g-bulk", false, true, false)
  vm_sess.set_shm_hypervisor_bound!(true)
  mut auth_mgr = sa.AuthManager.create("")
  mut vram = ledger.HeliosVramLedger.create(4_294_967_296_u64, 268_435_456_u64)
  mut drr = sched.DrrScheduler.create
  mut cas = cache.SpirvCas.create(1_048_576_u64)

  # Pump host SHM queue — BEFORE #305 fix, this failed PacketTooLarge and dropped the 128 KiB reply!
  stats = match sp.pump_shm_queue_burst!(
    mut hch, host_shm.region, 2_u32, 16_u64, 1000_u64, 1_000_000_u64,
    mut vm_sess, mut auth_mgr, mut vram, mut drr, mut cas
  )
    when Ok(st) then st
    when Err(_) then assert(false); return ()
  end
  t.eq!(stats.packets_processed, 1_u64)
  t.eq!(stats.replies_sent, 1_u64)
  t.eq!(stats.bulk_tx_packets, 1_u64)

  # Guest pops CompRing packet and MUST see FLAG_BULK_REF pointing to H2G BulkArena
  mut comp_out = Array[UInt8].new
  pop_pkt = match shm_region.ring_try_pop_array!(mut gch.comp_rx, mut comp_out)
    when Ok(opt)
      match opt
        when Some(p) then p
        when None    then assert(false); return ()
      end
    when Err(_) then assert(false); return ()
  end
  t.eq!(pop_pkt.opcode, op.OP_CTRL_PING)
  t.eq!(pop_pkt.seq_id, 42_u64)
  assert((pop_pkt.flags & shm_c.FLAG_BULK_REF) != 0_u16)
  t.eq!(pop_pkt.payload_len, 16_u32)

  mut bref_bytes: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  for bi in 0...16
    bref_bytes[bi] = comp_out[32_u64 + bi.to_u64]
  end
  bref = shm_layout.BulkArenaRef.from_le_bytes(bref_bytes)
  t.eq!(bref.len.to_u64, payload_len)

  # Read full 128 KiB reply out of guest's H2G BulkArena (`bulk_rx`) and verify byte-for-byte integrity!
  mut rx_out = Array[UInt8].new
  mut brx = match take gch.bulk_rx
    when Some(a) then a
    when None    then assert(false); return ()
  end
  rd_res = shm_region.arena_read_copy_out_array!(mut brx, bref, mut rx_out)
  gch.bulk_rx = Some(take brx)
  match rd_res
    when Ok(_)  then ()
    when Err(_) then assert(false); return ()
  end
  t.eq!(rx_out.size.to_u64, payload_len)
  for i in 0_u64...payload_len
    t.eq!(rx_out[i], ping_buf[i])
  end

  _ = shm_region.unlink_file(shm_path)
end

# ============================================================================
# 2. Direct Unit Tests for `vk_abi` LP64 Struct Builders & Helpers
# ============================================================================

def test_vk_abi_builders_and_helpers
  mut b = Array[UInt8].filled(16_u64, 0_u8)
  vk_abi.put_u32!(mut b, 0, 0x1234_5678_u32)
  vk_abi.put_i32!(mut b, 4, -7_i32)
  vk_abi.put_u64!(mut b, 8, 0x0102_0304_0506_0708_u64)
  t.eq!(endian.read_le_u32(b.as_bytes, 0_u64), 0x1234_5678_u32)
  t.eq!(endian.read_le_i32(b.as_bytes, 4_u64), -7_i32)
  t.eq!(endian.read_le_u64(b.as_bytes, 8_u64), 0x0102_0304_0506_0708_u64)

  cstr_arr = "RTX-A5000\0extra".as_bytes
  t.eq!(vk_abi.read_cstr(cstr_arr, 0_u64, 32_u64), "RTX-A5000")
  _ = vk_abi.u64_to_raw(0x1000_u64)

  mr = vk_abi.build_mapped_memory_range(0xABCD_u64)
  t.eq!(mr.size.to_u64, 40_u64)
  t.eq!(endian.read_le_u32(mr.as_bytes, 0_u64), vk_abi.VK_STYPE_MAPPED_MEMORY_RANGE)
  t.eq!(endian.read_le_u64(mr.as_bytes, 16_u64), 0xABCD_u64)
  t.eq!(endian.read_le_u64(mr.as_bytes, 32_u64), vk_abi.VK_WHOLE_SIZE)

  bi = vk_abi.build_cmd_buf_begin_one_time
  t.eq!(bi.size.to_u64, 32_u64)
  t.eq!(endian.read_le_u32(bi.as_bytes, 0_u64), vk_abi.VK_STYPE_COMMAND_BUFFER_BEGIN_INFO)
  t.eq!(endian.read_le_u32(bi.as_bytes, 16_u64), vk_abi.VK_CMD_BUF_USAGE_ONE_TIME_SUBMIT_BIT)

  ib = vk_abi.build_image_memory_barrier(0x77_u64, 1_u32, 2_u32, 0_u32, 6_u32)
  t.eq!(ib.size.to_u64, 72_u64)
  t.eq!(endian.read_le_u64(ib.as_bytes, 40_u64), 0x77_u64)
  t.eq!(endian.read_le_u32(ib.as_bytes, 32_u64), vk_abi.VK_QUEUE_FAMILY_IGNORED)

  bic = vk_abi.build_buffer_image_copy(1920_u32, 1080_u32, 0_u32)
  t.eq!(bic.size.to_u64, 56_u64)
  t.eq!(endian.read_le_u32(bic.as_bytes, 16_u64), vk_abi.VK_IMAGE_ASPECT_COLOR_BIT)
  t.eq!(endian.read_le_u32(bic.as_bytes, 44_u64), 1920_u32)
  t.eq!(endian.read_le_u32(bic.as_bytes, 48_u64), 1080_u32)

  mai = vk_abi.build_memory_allocate_info(65536_u64, 3_u32, 0x2000_u64)
  t.eq!(mai.size.to_u64, 32_u64)
  t.eq!(endian.read_le_u64(mai.as_bytes, 8_u64), 0x2000_u64)
  t.eq!(endian.read_le_u64(mai.as_bytes, 16_u64), 65536_u64)
  t.eq!(endian.read_le_u32(mai.as_bytes, 24_u64), 3_u32)

  bci = vk_abi.build_buffer_create_info(0_u64, vk_abi.VK_BUFFER_USAGE_STORAGE_BUFFER, 0_u32, 0_u64)
  t.eq!(bci.size.to_u64, 56_u64)
  t.eq!(endian.read_le_u64(bci.as_bytes, 24_u64), 1_u64)

  bmi = vk_abi.build_bind_memory_info(vk_abi.VK_STYPE_BIND_BUFFER_MEMORY_INFO, 11_u64, 22_u64, 4096_u64)
  t.eq!(bmi.size.to_u64, 40_u64)
  t.eq!(endian.read_le_u64(bmi.as_bytes, 16_u64), 11_u64)
  t.eq!(endian.read_le_u64(bmi.as_bytes, 24_u64), 22_u64)
  t.eq!(endian.read_le_u64(bmi.as_bytes, 32_u64), 4096_u64)

  ic = vk_abi.build_image_copy(128_u32, 64_u32, 0_u32)
  t.eq!(ic.size.to_u64, 68_u64)
  t.eq!(endian.read_le_u32(ic.as_bytes, 56_u64), 128_u32)
  t.eq!(endian.read_le_u32(ic.as_bytes, 60_u64), 64_u32)

  ib2 = vk_abi.build_image_blit(128_u32, 64_u32, 64_u32, 32_u32, 0_u32)
  t.eq!(ib2.size.to_u64, 80_u64)
  t.eq!(endian.read_le_i32(ib2.as_bytes, 28_u64), 128_i32)
  t.eq!(endian.read_le_i32(ib2.as_bytes, 68_u64), 64_i32)

  # Wave 2 contracts: bounded wait slice + clamped multi-queue count
  t.eq!(vk_abi.vk_clamp_wait_slice_ns(0_u64), 0_u64)
  t.eq!(vk_abi.vk_clamp_wait_slice_ns(1_000_000_u64), 1_000_000_u64)
  t.eq!(vk_abi.vk_clamp_wait_slice_ns(0xFFFF_FFFF_FFFF_FFFF_u64), vk_abi.VK_HOST_WAIT_SLICE_NS)
  t.eq!(vk_exec.vk_clamp_wait_slice_ns(999_000_000_u64), vk_abi.VK_HOST_WAIT_SLICE_NS)
  t.eq!(vk_abi.vk_clamp_host_queue_count(0_u32), 1_u32)
  t.eq!(vk_abi.vk_clamp_host_queue_count(2_u32), 2_u32)
  t.eq!(vk_abi.vk_clamp_host_queue_count(16_u32), vk_abi.VK_MAX_HOST_QUEUES)
  t.eq!(vk_exec.vk_clamp_host_queue_count(8_u32), vk_abi.VK_MAX_HOST_QUEUES)
end

# ============================================================================
# 3. Direct Unit Tests for `vk_device_init`, `vk_replay`, `session_*`, `control_http`
# ============================================================================

def test_submodules_direct_coverage
  # 1. `session_auth.pressure_event_to_array`
  pevt = events.VramPressureEvent.new(
    pressure_seq: 7_u64,
    vram_used_bytes: 1000_u64,
    vram_soft_limit_bytes: 1500_u64,
    vram_hard_limit_bytes: 2000_u64,
    target_reclaim_bytes: 500_u64,
    level: events.VRAM_PRESSURE_ELEVATED,
    deadline_ms: 250_u32
  )
  parr = sa.pressure_event_to_array(pevt)
  t.eq!(parr.size.to_u64, 48_u64)

  # 2. `session_resources.release_vm_context!` + `session_vk_mem` + `session_vk_objs` + `session_wsi`
  mut ctxs = Array[sres.VmContextEntry].new
  ctxs.push!(sres.VmContextEntry.create(1_u64, 0_u8, 1_u64, "submod-test", gpu.VK_API_VERSION_1_3))
  mut vk_dev = vk_exec.VkExecDevice.empty
  mut pipc_cli = pipc.PresentIpcClient.connect_optional(None)
  mut wsi_pool = pipc.WsiSyncSlotPool.create
  mut vram = ledger.HeliosVramLedger.create(10_000_000_u64, 1_000_000_u64)
  mut cas = cache.SpirvCas.create(1_048_576_u64)

  assert(vk_mem.dispatch_bulk_vk_write_raw!(mut ctxs, 0_u64, mut vk_dev, 0_u64, 4_u64).none?)
  assert(vk_mem.dispatch_vk_mem_service_op!(op.OP_CTRL_PING, "vm-sub", mut ctxs, 0_u64, mut vk_dev, "".as_bytes, mut vram, None).none?)
  assert(vk_mem.dispatch_vk_mem_local_op!(op.OP_CTRL_PING, mut ctxs, 0_u64, mut vk_dev, false, false, 0_u64, 0_u64, 0_u64, "".as_bytes).none?)
  sh_bad = vk_objs.dispatch_vk_create_shader!(mut ctxs, 0_u64, mut vk_dev, "".as_bytes, mut cas)
  t.eq!(sh_bad.reply_flags, op.FLAG_ERROR)
  sub_bad = vk_sync.dispatch_vk_queue_submit_inner!(mut ctxs, 0_u64, mut vk_dev, None, "".as_bytes, 0)
  t.eq!(sub_bad.reply_flags, op.FLAG_ERROR)
  assert(vk_objs.dispatch_vk_obj_local_op!(op.OP_CTRL_PING, mut ctxs, 0_u64, mut vk_dev, "".as_bytes).none?)
  assert(vk_sync.dispatch_vk_sync_local_op!(op.OP_CTRL_PING, mut ctxs, 0_u64, mut vk_dev, None, "".as_bytes).none?)
  assert(vk_mem.try_fast_h2g_vk_read_memory!(mut ctxs, 0_u64, mut vk_dev, "".as_bytes, 65536_u64, 4_194_304_u64).none?)
  assert(wsi.dispatch_wsi_op!(op.OP_CTRL_PING, "vm-sub", mut ctxs, 0_u64, mut vk_dev, mut pipc_cli, mut wsi_pool, false, 0_u32, "".as_bytes).none?)

  sres.release_vm_context!("vm-sub", mut ctxs, 0_u64, mut vk_dev, mut pipc_cli, mut wsi_pool, mut vram, None)
  assert(!ctxs[0].alive)

  # 3. `vk_replay.record_hcmd_into_cb!` error guard + dynamic UBO count tracking
  mut rt = vk_replay.VkReplayTable.create
  rt.add_event!(1_u64, 2_u64)
  rt.add_dsl_dyn_count!(10_u64, 2_u32)
  t.eq!(rt.get_dsl_dyn_count(10_u64), 2_u32)
  t.eq!(rt.get_dsl_dyn_count(99_u64), 0_u32)
  rt.add_desc_set_dyn_count!(20_u64, 2_u32)
  bad_hcmd = vk_replay.record_hcmd_into_cb!(Ffi.null, "".as_bytes, rt, false)
  t.eq!(bad_hcmd.vk_result, vk_abi.VK_ERROR_UNKNOWN)

  # 4. `vk_device_init.open_headless_vk_device` (requesting out-of-range GPU index 99 cleanly returns Err)
  match vk_init.open_headless_vk_device(Some(99_u32), false)
    when Ok(_)  then assert(false)
    when Err(_) then ()
  end

  # 5. `control_http.read_http_request_bounded!` over loopback TCP
  listener = match net.TcpListener.bind("127.0.0.1", 0_u16)
    when Ok(l)  then l
    when Err(_) then assert(false); return ()
  end
  port = match listener.local_port
    when Ok(p)  then p
    when Err(_) then assert(false); return ()
  end
  mut cli = match net.TcpStream.connect("127.0.0.1", port)
    when Ok(c)  then c
    when Err(_) then assert(false); return ()
  end
  _ = cli.write_all_str!("GET /v1/health HTTP/1.1\r\nHost: localhost\r\n\r\n")
  match listener.accept!
    when Ok((s0, _))
      mut srv = s0
      match chttp.read_http_request_bounded!(mut srv)
        when chttp.HttpReadOutcome::Raw(raw)
          assert(raw.contains?("GET /v1/health"))
        when chttp.HttpReadOutcome::PayloadTooLarge
          assert(false)
      end
      srv.close!
    when Err(_) then assert(false)
  end
  cli.close!
end

# ============================================================================
# 1b. Regression: Oversized 4 MiB+8B H2G Reply Returns FLAG_ERROR Without Quarantine
# ============================================================================

def test_oversized_4mib_plus_8b_h2g_reply_does_not_quarantine_queue
  # Verify Lean-proved `shm_reply_fits_bulk?` on the exact live failing sizes:
  # 4,194,312 B (4 MiB + 8 B header) vs 1 MiB / 4 MiB max_slice_len.
  assert(!sp.shm_reply_fits_bulk?(0_u64, 1_048_576_u64))
  assert(sp.shm_reply_fits_bulk?(1_048_576_u64, 1_048_576_u64))
  assert(!sp.shm_reply_fits_bulk?(4_194_312_u64, 1_048_576_u64))
  assert(!sp.shm_reply_fits_bulk?(4_194_312_u64, 4_194_304_u64))
  assert(sp.shm_reply_fits_bulk?(262_152_u64, 1_048_576_u64))

  shm_path = "/tmp/helios-host-test-h2g-oversize-#{Clock.monotonic_ns}.shm"
  _ = shm_region.unlink_file(shm_path)

  # 16 MiB SHM, 2 queues, bulk_per_q = 4 MiB -> h2g_cap = 2 MiB -> max_slice_len = 1 MiB (same as Win11-Verified!)
  layout_cfg = shm_geom.ShmLayoutConfig.new(
    total_shm_size: 16_777_216_u64,
    queue_count: 2_u32,
    cmd_ring_capacity: 2_097_152_u64,
    comp_ring_capacity: 262_144_u64,
    bulk_per_queue_bytes: 4_194_304_u64,
    coherent_heap_align: 4096_u32,
    host_features: shm_c.FEAT_COHERENT_SHM | shm_c.FEAT_MULTI_QUEUE | shm_c.FEAT_BULK_ARENA,
    doorbell_mode: shm_c.DOORBELL_MODE_SPIN_POLL,
    spin_budget_ns: 100_000_u64,
    session_epoch: 0x0040_0008_CAFE_BABE_u64
  )
  h_reg = match shm_region.ShmRegion.create_file(shm_path, layout_cfg.total_shm_size)
    when Ok(r)  then r
    when Err(_) then assert(false); return ()
  end
  mut host_shm = match shm_region.ShmHostSession.init(take h_reg, layout_cfg)
    when Ok(s)  then s
    when Err(_) then assert(false); return ()
  end
  g_reg = match shm_region.ShmRegion.open_file(shm_path)
    when Ok(r)  then r
    when Err(_) then assert(false); return ()
  end

  mut g_sess_opt: Option[shm_region.ShmGuestSession] = None
  mut h_accepted = false
  task_scope do |scope|
    g_task = scope.spawn do
      shm_region.ShmGuestSession.attach(take g_reg, layout_cfg.host_features, 2_u32, 3_000_000_000_u64)
    end
    for _w in 0...500
      if host_shm.poll_guest_handshake.some?
        h_accepted = true
        break
      end
      sthread.sleep_ns(1_000_000)
    end
    match g_task.join
      when Ok(gs) then g_sess_opt = Some(take gs)
      when Err(_) then ()
    end
  end
  assert(h_accepted)
  mut guest_shm = match take g_sess_opt
    when Some(gs) then gs
    when None     then assert(false); return ()
  end

  mut hch = match host_shm.take_queue_channel!(0_u32)
    when Ok(c)  then c
    when Err(_) then assert(false); return ()
  end
  mut gch = match guest_shm.take_queue_channel!(0_u32)
    when Ok(c)  then c
    when Err(_) then assert(false); return ()
  end

  mut vm_sess = sess.VmSession.create("vm-h2g-oversize", false, true, false)
  vm_sess.set_shm_hypervisor_bound!(true)
  mut auth_mgr = sa.AuthManager.create("")
  mut vram = ledger.HeliosVramLedger.create(4_294_967_296_u64, 268_435_456_u64)
  mut drr = sched.DrrScheduler.create
  mut cas = cache.SpirvCas.create(1_048_576_u64)

  # 1. Create an ICD context + device + 4 MiB host-visible memory allocation
  mut ci_w = codec.BinWriter.create
  _ = ci_w.write_str!("oversize-test")
  ci_w.write_u32!(gpu.VK_API_VERSION_1_3)
  ci_w.write_u32!(0_u32)
  ci_w.write_u32!(0_u32)
  _ = shm_region.ring_try_push_bytes!(mut gch.cmd_tx, op.OP_VK_CREATE_INSTANCE, op.FLAG_SYNC_REPLY, 1_u64, 100_u64, ci_w.as_bytes)
  _ = sp.pump_shm_queue_burst!(mut hch, host_shm.region, 2_u32, 8_u64, 1000_u64, 1_000_000_u64, mut vm_sess, mut auth_mgr, mut vram, mut drr, mut cas)
  mut pop_buf = Array[UInt8].new
  _ = shm_region.ring_try_pop_array!(mut gch.comp_rx, mut pop_buf)

  mut cd_w = codec.BinWriter.create
  cd_w.write_u32!(0_u32); cd_w.write_u32!(0_u32); cd_w.write_u32!(0_u32); cd_w.write_u32!(0_u32); cd_w.write_u64!(0_u64)
  _ = shm_region.ring_try_push_bytes!(mut gch.cmd_tx, op.OP_VK_CREATE_DEVICE, op.FLAG_SYNC_REPLY, 2_u64, 100_u64, cd_w.as_bytes)
  _ = sp.pump_shm_queue_burst!(mut hch, host_shm.region, 2_u32, 8_u64, 1000_u64, 1_000_000_u64, mut vm_sess, mut auth_mgr, mut vram, mut drr, mut cas)
  _ = shm_region.ring_try_pop_array!(mut gch.comp_rx, mut pop_buf)

  # Allocate 4 MiB host-visible ICD memory (handle 0x060e0001_0000000a)
  mem_h = 0x060e0001_0000000a_u64
  mut am_w = codec.BinWriter.create
  am_w.write_u64!(mem_h); am_w.write_u64!(4_194_304_u64); am_w.write_u32!(1_u32); am_w.write_u32!(0_u32); am_w.write_u64!(0_u64); am_w.write_u64!(0_u64)
  _ = shm_region.ring_try_push_bytes!(mut gch.cmd_tx, op.OP_VK_ALLOCATE_MEMORY, op.FLAG_SYNC_REPLY, 3_u64, 100_u64, am_w.as_bytes)
  _ = sp.pump_shm_queue_burst!(mut hch, host_shm.region, 2_u32, 8_u64, 1000_u64, 1_000_000_u64, mut vm_sess, mut auth_mgr, mut vram, mut drr, mut cas)
  _ = shm_region.ring_try_pop_array!(mut gch.comp_rx, mut pop_buf)

  # 2. Send the EXACT live failing request: OP_VK_READ_MEMORY_RANGE(4 MiB) -> 4,194,312 B ICD reply (> 1 MiB max_slice_len)!
  mut rm_w = codec.BinWriter.create
  rm_w.write_u64!(mem_h); rm_w.write_u64!(0_u64); rm_w.write_u64!(4_194_304_u64)
  _ = shm_region.ring_try_push_bytes!(mut gch.cmd_tx, op.OP_VK_READ_MEMORY_RANGE, op.FLAG_SYNC_REPLY, 4_u64, 100_u64, rm_w.as_bytes)
  st_over = match sp.pump_shm_queue_burst!(mut hch, host_shm.region, 2_u32, 8_u64, 1000_u64, 1_000_000_u64, mut vm_sess, mut auth_mgr, mut vram, mut drr, mut cas)
    when Ok(st) then st
    when Err(_) then assert(false); return () # MUST NOT return Err (no queue quarantine!)
  end
  t.eq!(st_over.packets_processed, 1_u64)
  t.eq!(st_over.replies_sent, 1_u64)

  # Guest MUST receive an inline FLAG_ERROR reply for seq=4 instead of hanging forever
  err_pkt = match shm_region.ring_try_pop_array!(mut gch.comp_rx, mut pop_buf)
    when Ok(opt)
      match opt
        when Some(p) then p
        when None    then assert(false); return ()
      end
    when Err(_) then assert(false); return ()
  end
  t.eq!(err_pkt.opcode, op.OP_VK_READ_MEMORY_RANGE)
  t.eq!(err_pkt.seq_id, 4_u64)
  assert((err_pkt.flags & op.FLAG_ERROR) != 0_u16)

  # 3. Subsequent normal PING on the SAME queue MUST still succeed (proving queue is healthy & unquarantined!)
  _ = shm_region.ring_try_push_bytes!(mut gch.cmd_tx, op.OP_CTRL_PING, op.FLAG_SYNC_REPLY, 5_u64, 0_u64, "alive".as_bytes)
  st_next = match sp.pump_shm_queue_burst!(mut hch, host_shm.region, 2_u32, 8_u64, 1000_u64, 1_000_000_u64, mut vm_sess, mut auth_mgr, mut vram, mut drr, mut cas)
    when Ok(st) then st
    when Err(_) then assert(false); return ()
  end
  t.eq!(st_next.replies_sent, 1_u64)
  ok_pkt = match shm_region.ring_try_pop_array!(mut gch.comp_rx, mut pop_buf)
    when Ok(opt)
      match opt
        when Some(p) then p
        when None    then assert(false); return ()
      end
    when Err(_) then assert(false); return ()
  end
  t.eq!(ok_pkt.opcode, op.OP_CTRL_PING)
  t.eq!(ok_pkt.seq_id, 5_u64)
  t.eq!(ok_pkt.flags & op.FLAG_ERROR, 0_u16)

  _ = shm_region.unlink_file(shm_path)
end

def main -> Int32
  test_shm_h2g_bulk_arena_reply_gt_64kib
  test_oversized_4mib_plus_8b_h2g_reply_does_not_quarantine_queue
  test_vk_abi_builders_and_helpers
  test_submodules_direct_coverage
  puts "H2G BulkArena (>= 64 KiB CompRing spill) + 4MiB+8B non-quarantine + Wave 1 submodule coverage PASS"
  0_i32
end

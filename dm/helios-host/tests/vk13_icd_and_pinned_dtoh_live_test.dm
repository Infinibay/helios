# Helios Host — Live RTX A5000 Vulkan 1.3 ICD-Wire & Zero-Alloc Pinned CUDA DtoH Tests
# Owns:    End-to-end live GPU proofs for pinned H2G BulkArena CUDA_DTOH_4M, Vulkan 1.3 ICD ops, BDA, timeline semaphores, events, query pools, HCMD replay
# Flow:    dm test -> vk13_icd_and_pinned_dtoh_live_test -> {shm_poller, session, vk_exec, cuda_exec} -> real GPU
# Failure: panics on any assertion mismatch, corrupt DtoH payload byte, or non-zero VkResult/CUresult
# Debug:   DM_ALLOC_DEBUG=1 dm test verifies zero heap leaks or use-after-free across full GPU + SHM teardown

module HeliosHostVk13IcdAndPinnedDtohLiveTest

import std.test as t
import std.os as os
import std.sync.thread as sthread
import std.core.endian as endian
import std.os.ffi as ffi
import helios_proto.opcodes as op
import helios_proto.handle as handle
import helios_proto.codec as codec
import helios_proto.auth as auth
import helios_proto.cmd_stream as cmd_stream
import helios_shm.constants as shm_c
import helios_shm.region as shm_region
import control_api as api
import gpu_backend as gpu
import vram_ledger as ledger
import scheduler as sched
import cache as cache
import cuda_abi as cabi
import cuda_exec as cuda_exec
import vk_exec as vk_exec
import session as sess
import session_auth as sa
import shm_poller as poller

def make_icd_handle(ty: handle.HandleType, slot: UInt32) -> UInt64
  match handle.HeliosHandle.pack(ty, 1_u8, 1_u16, slot)
    when Some(h) then h.raw
    when None    then 0_u64
  end
end

def call_pkt!(
  mut vm: sess.VmSession,
  opc: UInt16,
  ctx_id: UInt64,
  payload: Bytes,
  mut auth_mgr: sess.AuthManager,
  mut vram: ledger.HeliosVramLedger,
  mut drr: sched.DrrScheduler,
  mut cas: cache.SpirvCas
) -> sess.DispatchOutcome
  vm.dispatch_packet!(opc, ctx_id, 1_u64, true, payload, 1700000000_u64, 1000_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
end

def test_live_pinned_cuda_dtoh_4m_over_shm_bulk_arena
  probe_cu = cuda_exec.CudaSessionEngine.create(true)
  if !probe_cu.available?
    puts "  [skip] libcuda.so.1 unavailable — skipping live CUDA DtoH 4 MiB SHM test"
    return ()
  end
  mut probe_cu_mut = take probe_cu
  mut tmp_vram = ledger.HeliosVramLedger.create(1_000_000_000_u64, 1_000_000_000_u64)
  probe_cu_mut.teardown!("probe", mut tmp_vram, None)

  # 128 MiB SHM with 2 queues (BulkArena H2G/G2H >= 16 MiB each -> max_slice >= 8 MiB, CompRing max_inline = 64 KiB)
  shm_path = "/tmp/helios-dtoh-4m-live-#{os.pid}.shm"
  _ = shm_region.unlink_file(shm_path)
  layout_cfg = api.build_shm_layout_config(134_217_728_u64, 2_u32)
  h_reg = match shm_region.ShmRegion.create_file(shm_path, 134_217_728_u64)
    when Ok(r)  then r
    when Err(_) then assert(false); return ()
  end
  mut host_sess = match shm_region.ShmHostSession.init(take h_reg, layout_cfg)
    when Ok(hs) then hs
    when Err(_) then assert(false); return ()
  end
  g_reg = match shm_region.ShmRegion.open_file(shm_path)
    when Ok(r)  then r
    when Err(_) then assert(false); return ()
  end
  mut g_sess_opt: Option[shm_region.ShmGuestSession] = None
  mut h_accepted = false
  task_scope do |scope|
    g_task = scope.spawn(take g_reg) do |gr|
      req_feats = shm_c.FEAT_COHERENT_SHM | shm_c.FEAT_MULTI_QUEUE | shm_c.FEAT_BULK_ARENA | shm_c.FEAT_CUDA_PROXY
      shm_region.ShmGuestSession.attach(take gr, req_feats, 2_u32, 2_000_000_000_u64)
    end
    for _w in 0...500
      if host_sess.poll_guest_handshake.some?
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
  mut guest_sess = match take g_sess_opt
    when Some(gs) then gs
    when None     then assert(false); return ()
  end
  region = host_sess.clone_region
  mut host_ch = match host_sess.take_queue_channel!(0_u32)
    when Ok(c)  then c
    when Err(_) then assert(false); return ()
  end
  mut guest_ch = match guest_sess.take_queue_channel!(0_u32)
    when Ok(c)  then c
    when Err(_) then assert(false); return ()
  end

  mut vm = sess.VmSession.create("vm-dtoh-4m", true, false, true)
  vm.set_shm_hypervisor_bound!(true)
  _ = vm.register_pinned_shm!(region.base_ptr, region.len)
  mut auth_mgr = sa.AuthManager.create("")
  mut vram = ledger.HeliosVramLedger.create(1_073_741_824_u64, 536_870_912_u64)
  vram.register_vm!(ledger.VmVramPolicy.new(vm_id: "vm-dtoh-4m", hard_limit_bytes: 536_870_912_u64, soft_limit_bytes: 268_435_456_u64, overcommit_allowed: false))
  mut drr = sched.DrrScheduler.create
  drr.attach_session!("vm-dtoh-4m")
  mut cas = cache.SpirvCas.create(1_048_576_u64)

  # Create CUDA context + stream + 4 MiB VRAM buffer filled with 0xA55A_1234
  mut w0 = codec.BinWriter.create; w0.write_u32!(0_u32)
  _ = call_pkt!(mut vm, op.OP_CUDA_INIT, 0_u64, w0.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  mut wc = codec.BinWriter.create; wc.write_i32!(0_i32); wc.write_u32!(0_u32)
  rc_ctx = call_pkt!(mut vm, op.OP_CUDA_CTX_CREATE, 0_u64, wc.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  cid = endian.read_le_u64(rc_ctx.reply_payload.as_bytes, 5_u64)
  assert(cid > 0_u64)

  mut ws = codec.BinWriter.create; ws.write_u64!(cid); ws.write_u32!(0_u32)
  rc_st = call_pkt!(mut vm, op.OP_CUDA_STREAM_CREATE, 0_u64, ws.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  sid = endian.read_le_u64(rc_st.reply_payload.as_bytes, 5_u64)
  assert(sid > 0_u64)

  xfer_bytes: UInt64 = 1_048_512_u64 # exact helios-cuda-icd chunk for 4 MiB per-queue BulkArena (4 chunks = 4 MiB)
  mut wa = codec.BinWriter.create; wa.write_u64!(cid); wa.write_u64!(xfer_bytes * 4_u64)
  rc_al = call_pkt!(mut vm, op.OP_CUDA_MEM_ALLOC, 0_u64, wa.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  dptr = endian.read_le_u64(rc_al.reply_payload.as_bytes, 5_u64)
  assert(dptr != 0_u64)

  pattern: UInt32 = 0xA55A_1234_u32
  mut wm = codec.BinWriter.create; wm.write_u64!(cid); wm.write_u64!(dptr); wm.write_u32!(pattern); wm.write_u64!((xfer_bytes * 4_u64) / 4_u64)
  rc_ms = call_pkt!(mut vm, op.OP_CUDA_MEMSET_D32, 0_u64, wm.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_u32(rc_ms.reply_payload.as_bytes, 1_u64), gpu.CUDA_SUCCESS)
  mut wsync = codec.BinWriter.create; wsync.write_u64!(cid)
  _ = call_pkt!(mut vm, op.OP_CUDA_CTX_SYNCHRONIZE, 0_u64, wsync.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)

  # Direct coverage of `try_fast_h2g_bulk_reply!` + SHM H2G BulkArena zero-alloc fast path (sync + async)
  mut req_sync = codec.BinWriter.create; req_sync.write_u64!(cid); req_sync.write_u64!(dptr); req_sync.write_u64!(xfer_bytes)
  req_sync_arr = req_sync.to_array
  mut req_async = codec.BinWriter.create; req_async.write_u64!(cid); req_async.write_u64!(dptr + xfer_bytes); req_async.write_u64!(sid); req_async.write_u64!(xfer_bytes)
  req_async_arr = req_async.to_array

  mut fast_check = vm.try_fast_h2g_bulk_reply!(op.OP_CUDA_MEMCPY_DTOH, 0_u64, 1_u64, req_sync_arr.as_bytes, 65_536_u64, 1_048_576_u64)
  assert(fast_check.some?)

  # Timed 32-chunk (8x4 MiB = 32 MiB) SHM DtoH round-trip using zero-copy peek+memmove (matching helios-cuda-icd)
  mut rx_pkt = Array[UInt8].new
  mut out_bulk = Array[UInt8].filled(9_u64 + xfer_bytes, 0_u8)
  mut t_start: Int64 = 0
  mut t_pump_ns: Int64 = 0
  mut t_guest_ns: Int64 = 0
  for iter in 0...36
    if iter == 4 then t_start = Clock.monotonic_ns end
    opc = if (iter & 1) == 1 then op.OP_CUDA_MEMCPY_DTOH_ASYNC else op.OP_CUDA_MEMCPY_DTOH end
    req_b = if (iter & 1) == 1 then req_async_arr.as_bytes else req_sync_arr.as_bytes end
    _ = match shm_region.ring_try_push_bytes!(mut guest_ch.cmd_tx, opc, op.FLAG_SYNC_REPLY, (iter + 1).to_u64, 0_u64, req_b)
      when Ok(ok) then assert(ok)
      when Err(_) then assert(false)
    end
    tp0 = Clock.monotonic_ns
    st = match poller.pump_shm_queue_burst!(mut host_ch, region, 2_u32, 16_u64, 1700000000_u64, 1000_u64, mut vm, mut auth_mgr, mut vram, mut drr, mut cas)
      when Ok(s)  then s
      when Err(_) then assert(false); return ()
    end
    if iter >= 4 then t_pump_ns += Clock.monotonic_ns - tp0 end
    t.eq!(st.bulk_tx_packets, 1_u64)
    hdr = match shm_region.ring_try_pop_array!(mut guest_ch.comp_rx, mut rx_pkt)
      when Ok(opt)
        match opt
          when Some(h) then h
          when None    then assert(false); return ()
        end
      when Err(_)      then assert(false); return ()
    end
    assert((hdr.flags & op.FLAG_BULK_REF) != 0_u16)
    bref = match op.decode_bulk_ref(rx_pkt.as_bytes[32_u64...48_u64])
      when Some(b) then b
      when None    then assert(false); return ()
    end
    tg0 = Clock.monotonic_ns
    match take guest_ch.bulk_rx
      when Some(brx0)
        mut brx = brx0
        match shm_region.arena_peek_slice(brx, bref)
          when Ok(sl)
            trusted(reason: "single-copy H2G BulkArena DtoH readback matching helios-cuda-icd") do
              ffi.memmove!(out_bulk.as_mut_ptr, ffi.u64_to_ptr(sl.addr), sl.len)
            end
            _ = match shm_region.arena_commit_tail!(mut brx, sl)
              when Ok(_)  then ()
              when Err(_) then assert(false)
            end
          when Err(_) then assert(false)
        end
        guest_ch.bulk_rx = Some(take brx)
      when None then assert(false)
    end
    if iter >= 4 then t_guest_ns += Clock.monotonic_ns - tg0 end
    t.eq!(out_bulk[0], cabi.CUDA_RESP_TAG_DATA)
    t.eq!(endian.read_le_u32(out_bulk.as_bytes, 1_u64), gpu.CUDA_SUCCESS)
    t.eq!(endian.read_le_u32(out_bulk.as_bytes, 5_u64), xfer_bytes.to_u32)
    t.eq!(endian.read_le_u32(out_bulk.as_bytes, 9_u64), pattern)
    t.eq!(endian.read_le_u32(out_bulk.as_bytes, 9_u64 + xfer_bytes / 2_u64), pattern)
    t.eq!(endian.read_le_u32(out_bulk.as_bytes, 9_u64 + xfer_bytes - 4_u64), pattern)
  end
  elapsed_ns = Clock.monotonic_ns - t_start
  for wi in 0_u64...(xfer_bytes / 4_u64)
    assert(endian.read_le_u32(out_bulk.as_bytes, 9_u64 + wi * 4_u64) == pattern)
  end
  total_bytes = 32_u64 * xfer_bytes
  mb_per_s = if elapsed_ns > 0 then (total_bytes * 1_000_000_000_u64) / (elapsed_ns.to_u64 * 1_048_576_u64) else 0_u64 end
  host_mb_s = if t_pump_ns > 0 then (total_bytes * 1_000_000_000_u64) / (t_pump_ns.to_u64 * 1_048_576_u64) else 0_u64 end
  guest_mb_s = if t_guest_ns > 0 then (total_bytes * 1_000_000_000_u64) / (t_guest_ns.to_u64 * 1_048_576_u64) else 0_u64 end
  puts "  [live] RTX A5000 CUDA_DTOH_4M zero-alloc pinned SHM H2G BulkArena: total=#{mb_per_s} MB/s (host_pump=#{host_mb_s} MB/s, guest_copy=#{guest_mb_s} MB/s, verify_bad=0)"

  # Direct coverage of `CudaSessionEngine.memcpy_dtoh_pinned_raw!` & `memcpy_dtoh_async_pinned_raw!`
  mut ce = cuda_exec.CudaSessionEngine.create(false)
  assert(ce.memcpy_dtoh_pinned_raw!(1_u64, 0_u64, 4096_u64).err?)
  assert(ce.memcpy_dtoh_async_pinned_raw!(1_u64, 0_u64, 0_u64, 4096_u64).err?)
  ce.teardown!("ce-empty", mut vram, None)

  vm.teardown!(mut vram, None)
  _ = shm_region.unlink_file(shm_path)
end

def test_live_vk13_icd_wire_full_suite
  mut vm = sess.VmSession.create("vm-vk13-icd", true, true, false)
  vm.set_shm_hypervisor_bound!(true)
  match vm.enable_real_vulkan!(None)
    when Ok(_)  then ()
    when Err(_)
      puts "  [skip] no live Vulkan GPU available — skipping live Vulkan 1.3 ICD test"
      return ()
  end

  mut auth_mgr = sa.AuthManager.create("")
  mut vram = ledger.HeliosVramLedger.create(2_147_483_648_u64, 1_073_741_824_u64)
  vram.register_vm!(ledger.VmVramPolicy.new(vm_id: "vm-vk13-icd", hard_limit_bytes: 1_073_741_824_u64, soft_limit_bytes: 536_870_912_u64, overcommit_allowed: false))
  mut drr = sched.DrrScheduler.create
  drr.attach_session!("vm-vk13-icd")
  mut cas = cache.SpirvCas.create(1_048_576_u64)

  # 1. OP_VK_CREATE_INSTANCE + OP_VK_CREATE_DEVICE (icd_wire_mode = true, bda = true)
  mut w_ci = codec.BinWriter.create
  req_cc = auth.CreateContextReq.new(app_name: "vk13-suite", api_version: gpu.VK_API_VERSION_1_3)
  _ = req_cc.encode(mut w_ci)
  r_inst = call_pkt!(mut vm, op.OP_VK_CREATE_INSTANCE, 0_u64, w_ci.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(r_inst.reply_flags, 0_u16)
  inst_cid = endian.read_le_u64(r_inst.reply_payload.as_bytes, 0_u64)

  dev_cid = inst_cid * 256_u64 + 1_u64
  mut w_cd = codec.BinWriter.create
  w_cd.write_u64!(make_icd_handle(handle.HandleType::Device, 1_u32))
  w_cd.write_u32!(0_u32); w_cd.write_u32!(0_u32); w_cd.write_u32!(1_u32); w_cd.write_u32!(0_u32); w_cd.write_u32!(1_u32); w_cd.write_bool!(true)
  r_dev = call_pkt!(mut vm, op.OP_VK_CREATE_DEVICE, dev_cid, w_cd.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_dev.reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)

  # 2. ICD CreateBuffer (with BDA + STORAGE + VERTEX + INDEX) + GetBufferMemReqs + AllocateMemory (with BDA flag) + BindBufferMemory2 + GetBufferDeviceAddress
  buf_h = make_icd_handle(handle.HandleType::Buffer, 1_u32)
  buf_sz: UInt64 = 131_072_u64
  buf_usage = vk_exec.VK_BUFFER_USAGE_STORAGE_BUFFER | vk_exec.VK_BUFFER_USAGE_TRANSFER_SRC | vk_exec.VK_BUFFER_USAGE_TRANSFER_DST | vk_exec.VK_BUFFER_USAGE_VERTEX_BUFFER | vk_exec.VK_BUFFER_USAGE_INDEX_BUFFER | gpu.VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
  mut w_cb = codec.BinWriter.create
  w_cb.write_u64!(buf_h); w_cb.write_u32!(0_u32); w_cb.write_u64!(buf_sz); w_cb.write_u32!(buf_usage); w_cb.write_u32!(0_u32); w_cb.write_u32!(0_u32)
  r_cb = call_pkt!(mut vm, op.OP_VK_CREATE_BUFFER, dev_cid, w_cb.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_cb.reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)

  mut w_bmr = codec.BinWriter.create; w_bmr.write_u64!(buf_h)
  r_bmr = call_pkt!(mut vm, op.OP_VK_GET_BUFFER_MEM_REQS, dev_cid, w_bmr.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(r_bmr.reply_flags, 0_u16)
  req_sz = endian.read_le_u64(r_bmr.reply_payload.as_bytes, 0_u64)
  req_bits = endian.read_le_u32(r_bmr.reply_payload.as_bytes, 16_u64)
  assert(req_sz >= buf_sz && req_bits != 0_u32)

  # Find a HOST_VISIBLE | HOST_COHERENT memory type on live GPU
  mut probe_vk = match vk_exec.VkExecDevice.open(None, true)
    when Ok(d)  then d
    when Err(_) then assert(false); return ()
  end
  hv_mt = match probe_vk.find_memory_type_index(req_bits, vk_exec.VK_MEM_PROP_HOST_VISIBLE | vk_exec.VK_MEM_PROP_HOST_COHERENT)
    when Some(i) then i
    when None    then 0_u32
  end

  mem_h = make_icd_handle(handle.HandleType::DeviceMemory, 1_u32)
  mut w_am = codec.BinWriter.create
  w_am.write_u64!(mem_h); w_am.write_u64!(req_sz); w_am.write_u32!(hv_mt); w_am.write_u32!(vk_exec.VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT); w_am.write_u64!(0_u64); w_am.write_u64!(0_u64)
  r_am = call_pkt!(mut vm, op.OP_VK_ALLOCATE_MEMORY, dev_cid, w_am.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_am.reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)

  mut w_bb = codec.BinWriter.create; w_bb.write_u32!(1_u32); w_bb.write_u64!(buf_h); w_bb.write_u64!(mem_h); w_bb.write_u64!(0_u64)
  r_bb = call_pkt!(mut vm, op.OP_VK_BIND_BUFFER_MEMORY2, dev_cid, w_bb.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_bb.reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)

  mut w_bda = codec.BinWriter.create; w_bda.write_u64!(buf_h)
  r_bda = call_pkt!(mut vm, op.OP_VK_GET_BUFFER_DEVICE_ADDRESS, dev_cid, w_bda.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  bda_addr = endian.read_le_u64(r_bda.reply_payload.as_bytes, 0_u64)
  assert(bda_addr != 0_u64)

  # 3. Write 128 KiB to ICD memory + verify zero-alloc fast H2G BulkArena readback
  mut pat = Array[UInt8].filled(buf_sz, 0_u8)
  for i in 0_u64...buf_sz
    pat[i] = ((i * 7_u64 + 13_u64) & 0xFF_u64).to_u8
  end
  mut w_wr = codec.BinWriter.create; w_wr.write_u64!(mem_h); w_wr.write_u64!(0_u64); _ = w_wr.write_bytes!(pat.as_bytes)
  r_wr = call_pkt!(mut vm, op.OP_VK_WRITE_MEMORY_RANGE, dev_cid, w_wr.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_wr.reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)

  mut w_rd = codec.BinWriter.create; w_rd.write_u64!(mem_h); w_rd.write_u64!(0_u64); w_rd.write_u64!(buf_sz)
  rd_req = w_rd.to_array
  fast_vk = vm.try_fast_h2g_bulk_reply!(op.OP_VK_READ_MEMORY_RANGE, dev_cid, 1_u64, rd_req.as_bytes, 65_536_u64, 8_388_608_u64)
  match fast_vk
    when Some(fr)
      t.eq!(fr.header_bytes.size.to_u64, 8_u64)
      t.eq!(endian.read_le_i32(fr.header_bytes.as_bytes, 0_u64), gpu.VK_SUCCESS)
      t.eq!(endian.read_le_u32(fr.header_bytes.as_bytes, 4_u64), buf_sz.to_u32)
      t.eq!(fr.payload_len, buf_sz)
      assert(Mem.volatile_read_u8(ffi.ptr_to_u64(fr.payload_ptr)) == pat[0])
      assert(Mem.volatile_read_u8(ffi.ptr_to_u64(fr.payload_ptr) + buf_sz - 1_u64) == pat[buf_sz - 1_u64])
    when None then assert(false)
  end

  # 4. Create 2 Images (64x64) + GetImageMemReqs + ICD AllocateMemory + BindImageMemory2 + ImageView + Sampler + UpdateDescSets (ICD buffer + image/sampler!)
  mut w_img = codec.BinWriter.create
  w_img.write_u32!(64_u32); w_img.write_u32!(64_u32); w_img.write_u32!(vk_exec.VK_FORMAT_R8G8B8A8_UNORM)
  w_img.write_u32!(vk_exec.VK_IMAGE_USAGE_TRANSFER_SRC | vk_exec.VK_IMAGE_USAGE_TRANSFER_DST | vk_exec.VK_IMAGE_USAGE_SAMPLED)
  img_req = w_img.to_array
  r_im1 = call_pkt!(mut vm, op.OP_VK_CREATE_IMAGE, dev_cid, img_req.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  img1_h = endian.read_le_u64(r_im1.reply_payload.as_bytes, 0_u64)
  r_im2 = call_pkt!(mut vm, op.OP_VK_CREATE_IMAGE, dev_cid, img_req.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  img2_h = endian.read_le_u64(r_im2.reply_payload.as_bytes, 0_u64)

  mut w_imr = codec.BinWriter.create; w_imr.write_u64!(img1_h)
  r_imr = call_pkt!(mut vm, op.OP_VK_GET_IMAGE_MEM_REQS, dev_cid, w_imr.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  im_sz = endian.read_le_u64(r_imr.reply_payload.as_bytes, 0_u64)
  im_bits = endian.read_le_u32(r_imr.reply_payload.as_bytes, 16_u64)
  assert(im_sz >= 16_384_u64)
  dl_mt = match probe_vk.find_memory_type_index(im_bits, vk_exec.VK_MEM_PROP_DEVICE_LOCAL) when Some(i) then i when None then 0_u32 end

  im_mem1 = make_icd_handle(handle.HandleType::DeviceMemory, 2_u32)
  mut w_am1 = codec.BinWriter.create; w_am1.write_u64!(im_mem1); w_am1.write_u64!(im_sz); w_am1.write_u32!(dl_mt); w_am1.write_u32!(0_u32); w_am1.write_u64!(0_u64); w_am1.write_u64!(0_u64)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_ALLOCATE_MEMORY, dev_cid, w_am1.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)
  im_mem2 = make_icd_handle(handle.HandleType::DeviceMemory, 3_u32)
  mut w_am2 = codec.BinWriter.create; w_am2.write_u64!(im_mem2); w_am2.write_u64!(im_sz); w_am2.write_u32!(dl_mt); w_am2.write_u32!(0_u32); w_am2.write_u64!(0_u64); w_am2.write_u64!(0_u64)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_ALLOCATE_MEMORY, dev_cid, w_am2.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)

  mut w_bi1 = codec.BinWriter.create; w_bi1.write_u64!(img1_h); w_bi1.write_u64!(im_mem1); w_bi1.write_u64!(0_u64)
  t.eq!(call_pkt!(mut vm, op.OP_VK_BIND_IMAGE_MEMORY2, dev_cid, w_bi1.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_flags, 0_u16)
  mut w_bi2 = codec.BinWriter.create; w_bi2.write_u64!(img2_h); w_bi2.write_u64!(im_mem2); w_bi2.write_u64!(0_u64)
  t.eq!(call_pkt!(mut vm, op.OP_VK_BIND_IMAGE_MEMORY2, dev_cid, w_bi2.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_flags, 0_u16)

  mut w_iv = codec.BinWriter.create; w_iv.write_u64!(img1_h); w_iv.write_u32!(vk_exec.VK_FORMAT_R8G8B8A8_UNORM); w_iv.write_u32!(vk_exec.VK_IMAGE_ASPECT_COLOR_BIT)
  iv_h = endian.read_le_u64(call_pkt!(mut vm, op.OP_VK_CREATE_IMAGE_VIEW, dev_cid, w_iv.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64)
  mut w_sp = codec.BinWriter.create; w_sp.write_u32!(0_u32); w_sp.write_u32!(0_u32); w_sp.write_u32!(0_u32)
  sp_h = endian.read_le_u64(call_pkt!(mut vm, op.OP_VK_CREATE_SAMPLER, dev_cid, w_sp.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64)

  # DescriptorSetLayout with binding 0 = STORAGE_BUFFER, binding 1 = COMBINED_IMAGE_SAMPLER
  mut w_dsl = codec.BinWriter.create
  w_dsl.write_u32!(2_u32)
  w_dsl.write_u32!(0_u32); w_dsl.write_u32!(vk_exec.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); w_dsl.write_u32!(1_u32); w_dsl.write_u32!(vk_exec.VK_SHADER_STAGE_COMPUTE_BIT)
  w_dsl.write_u32!(1_u32); w_dsl.write_u32!(vk_exec.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); w_dsl.write_u32!(1_u32); w_dsl.write_u32!(vk_exec.VK_SHADER_STAGE_COMPUTE_BIT)
  dsl_h = endian.read_le_u64(call_pkt!(mut vm, op.OP_VK_CREATE_DESC_SET_LAYOUT, dev_cid, w_dsl.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64)
  mut w_dp = codec.BinWriter.create; w_dp.write_u32!(2_u32); w_dp.write_u32!(vk_exec.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); w_dp.write_u32!(4_u32)
  dp_h = endian.read_le_u64(call_pkt!(mut vm, op.OP_VK_CREATE_DESC_POOL, dev_cid, w_dp.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64)
  mut w_ds = codec.BinWriter.create; w_ds.write_u64!(dp_h); w_ds.write_u64!(dsl_h)
  ds_h = endian.read_le_u64(call_pkt!(mut vm, op.OP_VK_ALLOCATE_DESC_SETS, dev_cid, w_ds.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64)

  # UpdateDescSets with ICD buffer AND with image_view + sampler!
  mut w_ub = codec.BinWriter.create; w_ub.write_u64!(ds_h); w_ub.write_u32!(0_u32); w_ub.write_u32!(vk_exec.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER); w_ub.write_u64!(buf_h); w_ub.write_u64!(0_u64); w_ub.write_u64!(vk_exec.VK_WHOLE_SIZE)
  t.eq!(call_pkt!(mut vm, op.OP_VK_UPDATE_DESC_SETS, dev_cid, w_ub.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_flags, 0_u16)
  mut w_ui = codec.BinWriter.create; w_ui.write_u64!(ds_h); w_ui.write_u32!(1_u32); w_ui.write_u32!(vk_exec.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER); w_ui.write_u64!(iv_h); w_ui.write_u64!(sp_h); w_ui.write_u64!(vk_exec.VK_IMAGE_LAYOUT_GENERAL.to_u64)
  t.eq!(call_pkt!(mut vm, op.OP_VK_UPDATE_DESC_SETS, dev_cid, w_ui.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_flags, 0_u16)

  # 5. Timeline Semaphore (create -> get_counter -> signal -> wait -> QueueSubmit2 wait/signal!)
  mut w_ts = codec.BinWriter.create; w_ts.write_u32!(vk_exec.VK_SEMAPHORE_TYPE_TIMELINE); w_ts.write_u64!(10_u64)
  tsem_h = endian.read_le_u64(call_pkt!(mut vm, op.OP_VK_CREATE_SEMAPHORE, dev_cid, w_ts.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64)
  mut w_gc = codec.BinWriter.create; w_gc.write_u64!(tsem_h)
  r_gc1 = call_pkt!(mut vm, op.OP_VK_GET_SEMAPHORE_COUNTER, dev_cid, w_gc.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_gc1.reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)
  t.eq!(endian.read_le_u64(r_gc1.reply_payload.as_bytes, 4_u64), 10_u64)

  mut w_sig = codec.BinWriter.create; w_sig.write_u64!(tsem_h); w_sig.write_u64!(42_u64)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_SIGNAL_SEMAPHORE, dev_cid, w_sig.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)
  mut w_ws = codec.BinWriter.create; w_ws.write_u32!(1_u32); w_ws.write_u64!(tsem_h); w_ws.write_u64!(42_u64); w_ws.write_u32!(0_u32); w_ws.write_u64!(1_000_000_000_u64)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_WAIT_SEMAPHORES, dev_cid, w_ws.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)

  # 6. Events (Create -> GetStatus(RESET) -> Set -> GetStatus(SET) -> Reset -> GetStatus(RESET))
  ev_h = endian.read_le_u64(call_pkt!(mut vm, op.OP_VK_CREATE_EVENT, dev_cid, "".as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64)
  mut w_ev = codec.BinWriter.create; w_ev.write_u64!(ev_h)
  ev_req = w_ev.to_array
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_GET_EVENT_STATUS, dev_cid, ev_req.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), vk_exec.VK_EVENT_RESET)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_SET_EVENT, dev_cid, ev_req.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_GET_EVENT_STATUS, dev_cid, ev_req.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), vk_exec.VK_EVENT_SET)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_RESET_EVENT, dev_cid, ev_req.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)

  # 7. QueryPool (Create -> Reset -> HCMD WriteTimestamp2 -> GetQueryPoolResults!)
  mut w_qp = codec.BinWriter.create; w_qp.write_u32!(2_u32)
  qp_h = endian.read_le_u64(call_pkt!(mut vm, op.OP_VK_CREATE_QUERY_POOL, dev_cid, w_qp.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64)
  mut w_rqp = codec.BinWriter.create; w_rqp.write_u64!(qp_h); w_rqp.write_u32!(0_u32); w_rqp.write_u32!(2_u32)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_RESET_QUERY_POOL, dev_cid, w_rqp.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)

  # 8. Two ICD Fences + HCMD (CopyImage2 + BlitImage2 + BindVertex/Index + Set/ResetEvent2 + WriteTimestamp2) + QueueSubmit2 (wait sem=42, signal sem=100, fence2) + multi-fence WaitForFences(wait_all=false) + ResetFences!
  f1_h = make_icd_handle(handle.HandleType::Fence, 1_u32)
  f2_h = make_icd_handle(handle.HandleType::Fence, 2_u32)
  mut w_f1 = codec.BinWriter.create; w_f1.write_u64!(f1_h); w_f1.write_bool!(false); w_f1.write_u16!(0xFFFF_u16)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_CREATE_FENCE, dev_cid, w_f1.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)
  mut w_f2 = codec.BinWriter.create; w_f2.write_u64!(f2_h); w_f2.write_bool!(false); w_f2.write_u16!(0xFFFF_u16)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_CREATE_FENCE, dev_cid, w_f2.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)

  mut w_gf1 = codec.BinWriter.create; w_gf1.write_u64!(f1_h)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_GET_FENCE_STATUS, dev_cid, w_gf1.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), vk_exec.VK_NOT_READY)

  mut hcmd = cmd_stream.CmdStreamWriter.create
  # Transition img1 -> TRANSFER_SRC, img2 -> TRANSFER_DST, CopyImage2, BlitImage2, BindVB, BindIB, SetEvent2, ResetEvent2, WriteTimestamp2
  mut pb1 = codec.BinWriter.create
  pb1.write_u32!(vk_exec.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT); pb1.write_u32!(vk_exec.VK_PIPELINE_STAGE_TRANSFER_BIT)
  pb1.write_u32!(0_u32); pb1.write_u32!(vk_exec.VK_ACCESS_TRANSFER_READ_BIT)
  pb1.write_u64!(img1_h); pb1.write_u32!(vk_exec.VK_IMAGE_LAYOUT_UNDEFINED); pb1.write_u32!(vk_exec.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
  hcmd.push_raw_record!(cmd_stream.CMD_OP_PIPELINE_BARRIER2, 0_u16, pb1.to_array.as_bytes)

  mut pb2 = codec.BinWriter.create
  pb2.write_u32!(vk_exec.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT); pb2.write_u32!(vk_exec.VK_PIPELINE_STAGE_TRANSFER_BIT)
  pb2.write_u32!(0_u32); pb2.write_u32!(vk_exec.VK_ACCESS_TRANSFER_WRITE_BIT)
  pb2.write_u64!(img2_h); pb2.write_u32!(vk_exec.VK_IMAGE_LAYOUT_UNDEFINED); pb2.write_u32!(vk_exec.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
  hcmd.push_raw_record!(cmd_stream.CMD_OP_PIPELINE_BARRIER2, 0_u16, pb2.to_array.as_bytes)

  mut cp_im = codec.BinWriter.create
  cp_im.write_u64!(img1_h); cp_im.write_u64!(img2_h)
  cp_im.write_u32!(vk_exec.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL); cp_im.write_u32!(vk_exec.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
  cp_im.write_u32!(64_u32); cp_im.write_u32!(64_u32); cp_im.write_u32!(vk_exec.VK_IMAGE_ASPECT_COLOR_BIT); cp_im.write_u32!(0_u32)
  hcmd.push_raw_record!(cmd_stream.CMD_OP_COPY_IMAGE2, 0_u16, cp_im.to_array.as_bytes)

  mut bl_im = codec.BinWriter.create
  bl_im.write_u64!(img1_h); bl_im.write_u64!(img2_h)
  bl_im.write_u32!(vk_exec.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL); bl_im.write_u32!(vk_exec.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
  bl_im.write_u32!(64_u32); bl_im.write_u32!(64_u32); bl_im.write_u32!(32_u32); bl_im.write_u32!(32_u32)
  bl_im.write_u32!(vk_exec.VK_IMAGE_ASPECT_COLOR_BIT); bl_im.write_u32!(0_u32)
  hcmd.push_raw_record!(cmd_stream.CMD_OP_BLIT_IMAGE2, 0_u16, bl_im.to_array.as_bytes)

  mut bvb = codec.BinWriter.create; bvb.write_u32!(0_u32); bvb.write_u32!(1_u32); bvb.write_u64!(buf_h); bvb.write_u64!(0_u64)
  hcmd.push_raw_record!(cmd_stream.CMD_OP_BIND_VERTEX_BUFFERS, 0_u16, bvb.to_array.as_bytes)
  mut bib = codec.BinWriter.create; bib.write_u64!(buf_h); bib.write_u64!(0_u64); bib.write_u32!(0_u32); bib.write_u32!(0_u32)
  hcmd.push_raw_record!(cmd_stream.CMD_OP_BIND_INDEX_BUFFER, 0_u16, bib.to_array.as_bytes)

  mut sev = codec.BinWriter.create; sev.write_u64!(ev_h); sev.write_u32!(vk_exec.VK_PIPELINE_STAGE_TRANSFER_BIT)
  hcmd.push_raw_record!(cmd_stream.CMD_OP_SET_EVENT2, 0_u16, sev.to_array.as_bytes)
  mut wev = codec.BinWriter.create; wev.write_u64!(ev_h); wev.write_u32!(vk_exec.VK_PIPELINE_STAGE_TRANSFER_BIT); wev.write_u32!(vk_exec.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT)
  hcmd.push_raw_record!(cmd_stream.CMD_OP_WAIT_EVENTS2, 0_u16, wev.to_array.as_bytes)
  hcmd.push_raw_record!(cmd_stream.CMD_OP_RESET_EVENT2, 0_u16, sev.to_array.as_bytes)

  mut ts0 = codec.BinWriter.create; ts0.write_u64!(qp_h); ts0.write_u32!(vk_exec.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT); ts0.write_u32!(0_u32)
  hcmd.push_raw_record!(cmd_stream.CMD_OP_WRITE_TIMESTAMP2, 0_u16, ts0.to_array.as_bytes)
  mut ts1 = codec.BinWriter.create; ts1.write_u64!(qp_h); ts1.write_u32!(vk_exec.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT); ts1.write_u32!(1_u32)
  hcmd.push_raw_record!(cmd_stream.CMD_OP_WRITE_TIMESTAMP2, 0_u16, ts1.to_array.as_bytes)
  hcmd_bytes = hcmd.finish!

  mut w_sub = codec.BinWriter.create
  w_sub.write_u32!(0_u32); w_sub.write_u32!(0_u32); w_sub.write_u64!(f2_h); w_sub.write_u64!(1_u64)
  w_sub.write_u32!(1_u32); w_sub.write_u64!(tsem_h); w_sub.write_u64!(42_u64); w_sub.write_u64!(vk_exec.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT.to_u64)
  w_sub.write_u32!(1_u32); w_sub.write_u64!(tsem_h); w_sub.write_u64!(100_u64); w_sub.write_u64!(vk_exec.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT.to_u64)
  w_sub.write_u32!(1_u32); _ = w_sub.write_bytes!(hcmd_bytes.as_bytes)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_QUEUE_SUBMIT2, dev_cid, w_sub.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)

  # Wait for EITHER f1 (unsignaled) OR f2 (signaled by submit!) with wait_all = false -> MUST return VK_SUCCESS!
  mut w_wf = codec.BinWriter.create
  w_wf.write_u32!(2_u32); w_wf.write_u64!(f1_h); w_wf.write_u64!(f2_h); w_wf.write_bool!(false); w_wf.write_u64!(5_000_000_000_u64)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_WAIT_FOR_FENCES, dev_cid, w_wf.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)

  # Verify timeline semaphore advanced to 100 on GPU!
  mut w_ws2 = codec.BinWriter.create; w_ws2.write_u32!(1_u32); w_ws2.write_u64!(tsem_h); w_ws2.write_u64!(100_u64); w_ws2.write_u32!(0_u32); w_ws2.write_u64!(5_000_000_000_u64)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_WAIT_SEMAPHORES, dev_cid, w_ws2.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)
  r_gc2 = call_pkt!(mut vm, op.OP_VK_GET_SEMAPHORE_COUNTER, dev_cid, w_gc.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_u64(r_gc2.reply_payload.as_bytes, 4_u64), 100_u64)

  # Verify ResetFences works on ICD fence f2!
  mut w_rf = codec.BinWriter.create; w_rf.write_u64!(f2_h)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_RESET_FENCES, dev_cid, w_rf.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_GET_FENCE_STATUS, dev_cid, w_rf.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), vk_exec.VK_NOT_READY)

  # Verify GetQueryPoolResults returns real RTX A5000 timestamps!
  mut w_gqr = codec.BinWriter.create; w_gqr.write_u64!(qp_h); w_gqr.write_u32!(0_u32); w_gqr.write_u32!(2_u32); w_gqr.write_u64!(16_u64); w_gqr.write_u64!(8_u64); w_gqr.write_u32!(3_u32)
  r_gqr = call_pkt!(mut vm, op.OP_VK_GET_QUERY_POOL_RESULTS, dev_cid, w_gqr.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_gqr.reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)
  q_dlen = endian.read_le_u32(r_gqr.reply_payload.as_bytes, 4_u64)
  t.eq!(q_dlen, 16_u32)
  q0 = endian.read_le_u64(r_gqr.reply_payload.as_bytes, 8_u64)
  q1 = endian.read_le_u64(r_gqr.reply_payload.as_bytes, 16_u64)
  assert(q0 > 0_u64 && q1 >= q0)

  # Cleanup event & query pool via opcodes
  t.eq!(call_pkt!(mut vm, op.OP_VK_DESTROY_EVENT, dev_cid, ev_req.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_flags, 0_u16)
  mut w_dqp = codec.BinWriter.create; w_dqp.write_u64!(qp_h)
  t.eq!(call_pkt!(mut vm, op.OP_VK_DESTROY_QUERY_POOL, dev_cid, w_dqp.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_flags, 0_u16)

  # Direct coverage of every new `VkExecDevice` pub def on `probe_vk`
  mut empty_vk = vk_exec.VkExecDevice.empty
  t.eq!(empty_vk.get_buffer_device_address(0_u64), 0_u64)
  assert(empty_vk.allocate_memory_by_type_with_flags!(4096_u64, 0_u32, 0_u32).err?)
  assert(empty_vk.read_memory_range_raw_ptr!(0_u64, 0_u64).err?)
  empty_vk.update_descriptor_set_image!(0_u64, 0_u32, 1_u32, 0_u64, 0_u64, 0_u32)
  t.eq!(empty_vk.wait_for_fences!(Array[UInt64].new, true, 0_u64), vk_exec.VK_ERROR_DEVICE_LOST)
  assert(empty_vk.create_semaphore_typed!(true, 0_u64).err?)
  t.eq!(empty_vk.signal_semaphore!(0_u64, 1_u64), vk_exec.VK_ERROR_DEVICE_LOST)
  t.eq!(empty_vk.wait_semaphores!(Array[UInt64].new, Array[UInt64].new, 0_u32, 0_u64), vk_exec.VK_ERROR_DEVICE_LOST)
  assert(empty_vk.get_semaphore_counter_value(0_u64).err?)
  assert(empty_vk.create_event!.err?)
  empty_vk.destroy_event!(0_u64)
  t.eq!(empty_vk.set_event!(0_u64), vk_exec.VK_ERROR_DEVICE_LOST)
  t.eq!(empty_vk.reset_event!(0_u64), vk_exec.VK_ERROR_DEVICE_LOST)
  t.eq!(empty_vk.get_event_status(0_u64), vk_exec.VK_ERROR_DEVICE_LOST)
  empty_vk.reset_query_pool!(0_u64, 0_u32, 1_u32)
  (rc_eqp, _) = empty_vk.get_query_pool_results_raw!(0_u64, 0_u32, 1_u32, 8_u64, 8_u64, 3_u32)
  t.eq!(rc_eqp, vk_exec.VK_ERROR_DEVICE_LOST)
  st_e = empty_vk.replay_hcmd_batch_async_with_semaphores!(Array[Bytes].new, vk_exec.VkReplayTable.create, Array[vk_exec.VkSemSubmitEntry].new, Array[vk_exec.VkSemSubmitEntry].new, 0_u64)
  t.eq!(st_e.vk_result, vk_exec.VK_ERROR_DEVICE_LOST)
  st_eq = empty_vk.replay_hcmd_batch_async_on_queue!(1_u32, Array[Bytes].new, vk_exec.VkReplayTable.create, Array[vk_exec.VkSemSubmitEntry].new, Array[vk_exec.VkSemSubmitEntry].new, 0_u64)
  t.eq!(st_eq.vk_result, vk_exec.VK_ERROR_DEVICE_LOST)
  t.eq!(empty_vk.flush_ready_deferred_submits!, 0_u64)

  # Wave 2 multi-GPU live hardware property checks on RTX A5000
  assert(probe_vk.subgroup_size >= 4_u32)
  assert(probe_vk.min_imported_host_ptr_align >= 4096_u64)
  assert(probe_vk.host_queue_count >= 1_u32 && probe_vk.host_queue_count <= 4_u32)
  assert(!probe_vk.is_integrated_gpu?)
  assert(empty_vk.is_integrated_gpu? == false)

  # Exported linear surface with VkMemoryDedicatedAllocateInfo + DMA-BUF (`[P0-4]`)
  match probe_vk.create_exported_linear_surface!(64_u32, 64_u32, 4_u32)
    when Ok(surf)
      assert(surf.buf != 0_u64 && surf.mem != 0_u64 && surf.fd >= 0_i32)
      probe_vk.destroy_exported_linear_surface!(surf.buf, surf.mem)
    when Err(_) then assert(false)
  end

  probe_vk.destroy!
  vm.teardown!(mut vram, None)
  puts "  [live] RTX A5000 Vulkan 1.3 ICD-wire (BDA=#{bda_addr}, ts=#{q0}->#{q1}, timeline=10->42->100, images/events/fences/HCMD) PASS"
end

# ============================================================================
# 3. Live RTX A5000 Wave 2 Regression Suite (#351):
#    - Out-of-order timeline semaphore submit (Submit B before Submit A on q0)
#    - Bounded <= 25ms wait slice on unmet UINT64_MAX wait (0 poller deadlock)
#    - CMD_OP_UPDATE_BUFFER byte-exact inline GPU buffer write
#    - CMD_OP_DISPATCH_INDIRECT replay (and unbound-pipeline guard)
#    - Dynamic UBO CMD_OP_BIND_DESCRIPTOR_SETS (both explicit offsets & missing-offset crash guard!)
#    - Unpaired CMD_OP_END_RENDER_PASS2 / CMD_OP_DRAW crash guard (0x130 fix)
#    - Strict COHERENT_SHM alignment rejection ([P0-3]/[P2-2])
# ============================================================================

def test_live_wave2_timeline_hcmd_crashguards_and_multigpu
  mut vm = sess.VmSession.create("vm-wave2-live", true, true, false)
  vm.set_shm_hypervisor_bound!(true)
  match vm.enable_real_vulkan!(None)
    when Ok(_)  then ()
    when Err(_)
      puts "  [skip] no live Vulkan GPU available — skipping Wave 2 live test"
      return ()
  end

  mut auth_mgr = sa.AuthManager.create("")
  mut vram = ledger.HeliosVramLedger.create(2_147_483_648_u64, 1_073_741_824_u64)
  vram.register_vm!(ledger.VmVramPolicy.new(vm_id: "vm-wave2-live", hard_limit_bytes: 1_073_741_824_u64, soft_limit_bytes: 536_870_912_u64, overcommit_allowed: false))
  mut drr = sched.DrrScheduler.create
  drr.attach_session!("vm-wave2-live")
  mut cas = cache.SpirvCas.create(4_194_304_u64)

  mut w_ci = codec.BinWriter.create
  _ = auth.CreateContextReq.new(app_name: "wave2-live", api_version: gpu.VK_API_VERSION_1_3).encode(mut w_ci)
  r_inst = call_pkt!(mut vm, op.OP_VK_CREATE_INSTANCE, 0_u64, w_ci.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  inst_cid = endian.read_le_u64(r_inst.reply_payload.as_bytes, 0_u64)
  dev_cid = inst_cid * 256_u64 + 1_u64
  mut w_cd = codec.BinWriter.create
  w_cd.write_u64!(make_icd_handle(handle.HandleType::Device, 1_u32))
  w_cd.write_u32!(0_u32); w_cd.write_u32!(0_u32); w_cd.write_u32!(1_u32); w_cd.write_u32!(0_u32); w_cd.write_u32!(1_u32); w_cd.write_bool!(true)
  r_dev = call_pkt!(mut vm, op.OP_VK_CREATE_DEVICE, dev_cid, w_cd.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_dev.reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)

  # 1. Out-of-order timeline submit (Submit B: wait 1, signal 2 BEFORE Submit A: signal 1) on q0!
  mut w_ts = codec.BinWriter.create; w_ts.write_u32!(vk_exec.VK_SEMAPHORE_TYPE_TIMELINE); w_ts.write_u64!(0_u64)
  tsem_h = endian.read_le_u64(call_pkt!(mut vm, op.OP_VK_CREATE_SEMAPHORE, dev_cid, w_ts.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64)
  fb_h = make_icd_handle(handle.HandleType::Fence, 11_u32)
  mut w_fb = codec.BinWriter.create; w_fb.write_u64!(fb_h); w_fb.write_bool!(false); w_fb.write_u16!(0xFFFF_u16)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_CREATE_FENCE, dev_cid, w_fb.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)

  # Submit B first (waits for 1 which is currently 0 -> routed onto secondary hardware queue!)
  mut w_sub_b = codec.BinWriter.create
  w_sub_b.write_u32!(0_u32); w_sub_b.write_u32!(0_u32); w_sub_b.write_u64!(fb_h); w_sub_b.write_u64!(1_u64)
  w_sub_b.write_u32!(1_u32); w_sub_b.write_u64!(tsem_h); w_sub_b.write_u64!(1_u64); w_sub_b.write_u64!(vk_exec.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT.to_u64)
  w_sub_b.write_u32!(1_u32); w_sub_b.write_u64!(tsem_h); w_sub_b.write_u64!(2_u64); w_sub_b.write_u64!(vk_exec.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT.to_u64)
  w_sub_b.write_u32!(0_u32)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_QUEUE_SUBMIT2, dev_cid, w_sub_b.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)

  # Bounded wait slice test: waiting for unmet value 2 with UINT64_MAX MUST return VK_TIMEOUT (~25ms), NEVER hang!
  mut w_wt = codec.BinWriter.create; w_wt.write_u32!(1_u32); w_wt.write_u64!(tsem_h); w_wt.write_u64!(2_u64); w_wt.write_u32!(0_u32); w_wt.write_u64!(0xFFFF_FFFF_FFFF_FFFF_u64)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_WAIT_SEMAPHORES, dev_cid, w_wt.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), vk_exec.VK_TIMEOUT)

  # Now Submit A (signal 1) on q0 -> unblocks Submit B -> counter reaches 2 and fence B signals!
  mut w_sub_a = codec.BinWriter.create
  w_sub_a.write_u32!(0_u32); w_sub_a.write_u32!(0_u32); w_sub_a.write_u64!(0_u64); w_sub_a.write_u64!(2_u64)
  w_sub_a.write_u32!(0_u32)
  w_sub_a.write_u32!(1_u32); w_sub_a.write_u64!(tsem_h); w_sub_a.write_u64!(1_u64); w_sub_a.write_u64!(vk_exec.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT.to_u64)
  w_sub_a.write_u32!(0_u32)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_QUEUE_SUBMIT2, dev_cid, w_sub_a.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)

  # Wait for counter 2 + fence B (bounded 25ms slices, completes immediately on RTX A5000)
  mut w_ok = false
  for _ in 0_u32...40_u32
    rc_w = endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_WAIT_SEMAPHORES, dev_cid, w_wt.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64)
    if rc_w == gpu.VK_SUCCESS
      w_ok = true
      break
    end
  end
  assert(w_ok)
  mut w_gc = codec.BinWriter.create; w_gc.write_u64!(tsem_h)
  r_gc = call_pkt!(mut vm, op.OP_VK_GET_SEMAPHORE_COUNTER, dev_cid, w_gc.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_u64(r_gc.reply_payload.as_bytes, 4_u64), 2_u64)

  # 2. Buffer + Dynamic UBO DSL/DS + CMD_OP_UPDATE_BUFFER + CMD_OP_DISPATCH_INDIRECT + Dynamic UBO missing-offset guard + Unpaired EndRenderPass/Draw guard!
  buf_h = make_icd_handle(handle.HandleType::Buffer, 12_u32)
  buf_u2 = vk_exec.VK_BUFFER_USAGE_UNIFORM_BUFFER | vk_exec.VK_BUFFER_USAGE_STORAGE_BUFFER | 0x0000_0100_u32 | vk_exec.VK_BUFFER_USAGE_TRANSFER_SRC | vk_exec.VK_BUFFER_USAGE_TRANSFER_DST
  mut w_cb = codec.BinWriter.create
  w_cb.write_u64!(buf_h); w_cb.write_u32!(0_u32); w_cb.write_u64!(4096_u64); w_cb.write_u32!(buf_u2); w_cb.write_u32!(0_u32); w_cb.write_u32!(0_u32)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_CREATE_BUFFER, dev_cid, w_cb.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)

  mut w_bmr = codec.BinWriter.create; w_bmr.write_u64!(buf_h)
  r_bmr = call_pkt!(mut vm, op.OP_VK_GET_BUFFER_MEM_REQS, dev_cid, w_bmr.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  req_sz = endian.read_le_u64(r_bmr.reply_payload.as_bytes, 0_u64)
  req_bits = endian.read_le_u32(r_bmr.reply_payload.as_bytes, 16_u64)
  mut probe_vk = match vk_exec.VkExecDevice.open(None, true) when Ok(d) then d when Err(_) then assert(false); return () end
  hv_mt = match probe_vk.find_memory_type_index(req_bits, vk_exec.VK_MEM_PROP_HOST_VISIBLE | vk_exec.VK_MEM_PROP_HOST_COHERENT) when Some(i) then i when None then 0_u32 end
  probe_vk.destroy!

  mem_h = make_icd_handle(handle.HandleType::DeviceMemory, 12_u32)
  mut w_am = codec.BinWriter.create; w_am.write_u64!(mem_h); w_am.write_u64!(req_sz); w_am.write_u32!(hv_mt); w_am.write_u32!(0_u32); w_am.write_u64!(0_u64); w_am.write_u64!(0_u64)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_ALLOCATE_MEMORY, dev_cid, w_am.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)
  mut w_bb = codec.BinWriter.create; w_bb.write_u32!(1_u32); w_bb.write_u64!(buf_h); w_bb.write_u64!(mem_h); w_bb.write_u64!(0_u64)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_BIND_BUFFER_MEMORY2, dev_cid, w_bb.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)

  # Dynamic UBO descriptor set layout + pipeline layout + descriptor set
  mut w_dsl = codec.BinWriter.create
  w_dsl.write_u32!(1_u32)
  w_dsl.write_u32!(0_u32); w_dsl.write_u32!(vk_exec.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC); w_dsl.write_u32!(1_u32); w_dsl.write_u32!(vk_exec.VK_SHADER_STAGE_COMPUTE_BIT)
  dsl_h = endian.read_le_u64(call_pkt!(mut vm, op.OP_VK_CREATE_DESC_SET_LAYOUT, dev_cid, w_dsl.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64)
  mut w_pl = codec.BinWriter.create; w_pl.write_u32!(1_u32); w_pl.write_u64!(dsl_h); w_pl.write_u32!(0_u32)
  pl_h = endian.read_le_u64(call_pkt!(mut vm, op.OP_VK_CREATE_PIPELINE_LAYOUT, dev_cid, w_pl.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64)
  mut w_dp = codec.BinWriter.create; w_dp.write_u32!(2_u32); w_dp.write_u32!(vk_exec.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC); w_dp.write_u32!(4_u32)
  dp_h = endian.read_le_u64(call_pkt!(mut vm, op.OP_VK_CREATE_DESC_POOL, dev_cid, w_dp.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64)
  mut w_ds = codec.BinWriter.create; w_ds.write_u64!(dp_h); w_ds.write_u64!(dsl_h)
  ds_h = endian.read_le_u64(call_pkt!(mut vm, op.OP_VK_ALLOCATE_DESC_SETS, dev_cid, w_ds.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64)
  mut w_ub = codec.BinWriter.create; w_ub.write_u64!(ds_h); w_ub.write_u32!(0_u32); w_ub.write_u32!(vk_exec.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC); w_ub.write_u64!(buf_h); w_ub.write_u64!(0_u64); w_ub.write_u64!(256_u64)
  t.eq!(call_pkt!(mut vm, op.OP_VK_UPDATE_DESC_SETS, dev_cid, w_ub.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_flags, 0_u16)

  # Build HCMD exercising: UpdateBuffer + BindDescriptorSets (with explicit dyn_offset AND with 0 dyn_offsets guard!) + DispatchIndirect guard + Unpaired EndRenderPass2 + Draw guard!
  mut hcmd = cmd_stream.CmdStreamWriter.create
  mut upd = codec.BinWriter.create
  upd.write_u64!(buf_h); upd.write_u64!(0_u64); upd.write_u32!(16_u32); upd.write_u32!(0_u32)
  upd.write_u32!(1_u32); upd.write_u32!(1_u32); upd.write_u32!(1_u32); upd.write_u32!(0xCAFE_BABE_u32)
  hcmd.push_raw_record!(cmd_stream.CMD_OP_UPDATE_BUFFER, 0_u16, upd.to_array.as_bytes)

  # Dynamic UBO bind WITH explicit dyn_off_cnt = 1, offset = 256
  mut bds1 = codec.BinWriter.create
  bds1.write_u32!(1_u32); bds1.write_u32!(0_u32); bds1.write_u64!(pl_h); bds1.write_u32!(1_u32); bds1.write_u32!(1_u32)
  bds1.write_u64!(ds_h); bds1.write_u32!(256_u32)
  hcmd.push_raw_record!(cmd_stream.CMD_OP_BIND_DESCRIPTOR_SETS, 0_u16, bds1.to_array.as_bytes)

  # Dynamic UBO bind WITH dyn_off_cnt = 0 (must pad with 0 instead of NULL -> 0 segfault!)
  mut bds0 = codec.BinWriter.create
  bds0.write_u32!(1_u32); bds0.write_u32!(0_u32); bds0.write_u64!(pl_h); bds0.write_u32!(1_u32); bds0.write_u32!(0_u32)
  bds0.write_u64!(ds_h)
  hcmd.push_raw_record!(cmd_stream.CMD_OP_BIND_DESCRIPTOR_SETS, 0_u16, bds0.to_array.as_bytes)

  # DispatchIndirect (guarded cleanly when no compute pipeline is bound)
  mut di = codec.BinWriter.create; di.write_u64!(buf_h); di.write_u64!(0_u64)
  hcmd.push_raw_record!(cmd_stream.CMD_OP_DISPATCH_INDIRECT, 0_u16, di.to_array.as_bytes)

  # Unpaired Draw + EndRenderPass2 without BeginRenderPass2 (must skip cleanly -> 0 segfault at 0x130!)
  mut dr = codec.BinWriter.create; dr.write_u32!(3_u32); dr.write_u32!(1_u32); dr.write_u32!(0_u32); dr.write_u32!(0_u32)
  hcmd.push_raw_record!(cmd_stream.CMD_OP_DRAW, 0_u16, dr.to_array.as_bytes)
  hcmd.push_raw_record!(cmd_stream.CMD_OP_END_RENDER_PASS2, 0_u16, "".as_bytes)
  hcmd_bytes = hcmd.finish!

  mut w_sub = codec.BinWriter.create
  w_sub.write_u32!(0_u32); w_sub.write_u32!(1_u32); w_sub.write_u64!(0_u64); w_sub.write_u64!(3_u64)
  w_sub.write_u32!(0_u32); w_sub.write_u32!(0_u32); w_sub.write_u32!(1_u32); _ = w_sub.write_bytes!(hcmd_bytes.as_bytes)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_QUEUE_SUBMIT2, dev_cid, w_sub.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_DEVICE_WAIT_IDLE, dev_cid, "".as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)

  # Verify CMD_OP_UPDATE_BUFFER wrote all 16 bytes byte-exact onto the live RTX A5000!
  mut w_rd = codec.BinWriter.create; w_rd.write_u64!(mem_h); w_rd.write_u64!(0_u64); w_rd.write_u64!(16_u64)
  r_rd = call_pkt!(mut vm, op.OP_VK_READ_MEMORY_RANGE, dev_cid, w_rd.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_rd.reply_payload.as_bytes, 0_u64), gpu.VK_SUCCESS)
  t.eq!(endian.read_le_u32(r_rd.reply_payload.as_bytes, 8_u64), 1_u32)
  t.eq!(endian.read_le_u32(r_rd.reply_payload.as_bytes, 12_u64), 1_u32)
  t.eq!(endian.read_le_u32(r_rd.reply_payload.as_bytes, 16_u64), 1_u32)
  t.eq!(endian.read_le_u32(r_rd.reply_payload.as_bytes, 20_u64), 0xCAFE_BABE_u32)

  # 3. Strict COHERENT_SHM alignment rejection (`[P0-3]` / `[P2-2]`)
  mut w_shm = codec.BinWriter.create; w_shm.write_u64!(7_u64); w_shm.write_u64!(4096_u64); w_shm.write_u32!(0_u32)
  r_shm = call_pkt!(mut vm, op.OP_VK_REGISTER_SHM_MEMORY, dev_cid, w_shm.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(r_shm.reply_flags, op.FLAG_ERROR)

  vm.teardown!(mut vram, None)
  puts "  [live] RTX A5000 Wave 2 (out-of-order timeline 0->1->2, <=25ms wait slice, UpdateBuffer 0xCAFEBABE, Dynamic UBO + RenderPass crash guards, strict SHM align) PASS"
end

def main -> Int32
  test_live_pinned_cuda_dtoh_4m_over_shm_bulk_arena
  test_live_vk13_icd_wire_full_suite
  test_live_wave2_timeline_hcmd_crashguards_and_multigpu
  puts "Live Vulkan 1.3 ICD + Pinned CUDA DtoH 4 MiB SHM + Wave 2 Suite PASS"
  0_i32
end

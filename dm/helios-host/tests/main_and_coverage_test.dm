# Helios Host Tests — 100% `pub def` Coverage & Cross-Module `main.dm` Theorem Runtime Checks

module HeliosHostMainAndCoverageTest

import std.test as t
import config as cfg
import slab as slab
import vram_ledger as ledger
import scheduler as sched
import cache as cache
import present_ipc as pipc
import gpu_backend as gpu
import session as sess
import control_api as api
import transport as xport
import main as host_main
import helios_shm.layout as shm_layout
import helios_proto.opcodes as op
import helios_proto.handle as handle
import helios_proto.codec as codec
import helios_proto.events as events
import helios_proto.present as present

def test_main_cross_module_proofs_and_self_test
  # Directly exercises src/main.dm via #[cfg(not(test))] def main
  t.eq!(host_main.host_provision_shm_bytes(16_u64), 67108864_u64)
  t.eq!(host_main.host_provision_shm_bytes(99999_u64), 4294967296_u64)
  t.eq!(host_main.host_slab_slot_roundtrip(0_u64), 0_u64)
  t.eq!(host_main.host_slab_slot_roundtrip(1048575_u64), 1048575_u64)
  t.eq!(host_main.host_vram_reserve_release_roundtrip(512_u64, 4096_u64, 1024_u64), 512_u64)
  t.eq!(host_main.host_vram_full_is_critical(3000_u64, 4000_u64), 2_u32)
  t.eq!(host_main.host_drr_step_bounds(0, 2_u32, 1000000), 3000000)
  t.eq!(host_main.host_drr_ewma_two_steps(500000_u64, 900000_u64, 900000_u64), 675000_u64)
  t.eq!(host_main.host_multi_tenant_buffer_usage(0x0002_020F_u32), 0x0000_000F_u32)
  t.eq!(host_main.host_wsi_fallback_mode(true), 1_u32)
  t.eq!(host_main.host_wsi_fallback_mode(false), 2_u32)
  t.eq!(host_main.host_hlpc_framed_size(20_u64), 100_u64)
  t.eq!(host_main.host_stream_cap_upgrade(true), 16384_u32)
  t.eq!(host_main.host_stream_cap_upgrade(false), 67108864_u32)
  assert(!host_main.host_shm_shutdown_blocked(true))
  assert(!host_main.host_shm_shutdown_blocked(false))
  assert(host_main.host_control_mutation_guarded(true))
  assert(!host_main.host_control_mutation_guarded(false))
  assert(!host_main.host_wait_queue_self_rejected(2_u16, 4_u32))
  t.eq!(host_main.host_wsi_readback_bytes(64_u32, 64_u32, pipc.VK_FORMAT_R8G8B8A8_UNORM), 16384_u64)
  assert(!host_main.host_vk_zero_dispatch_rejected(1_u32, 1_u32))
  assert(!host_main.host_cuda_oversized_block_rejected(1_u32, 2048_u32))
  t.eq!(host_main.host_cuda_memset_d32_within_1gib(16_u64), 64_u64)

  # Cross-module verified loop composition theorems in src/main.dm
  drr_res = host_main.host_drr_multi_round_bounded(0, 2_u32, 1000000, 5_u64)
  assert(drr_res >= -16000000 && drr_res <= 16000000)
  t.eq!(host_main.host_slab_batch_reserve_bounded(10_u64, 5_u64, 1024_u64), 15_u64)
  t.eq!(host_main.host_vram_batch_reserve_bounded(1024_u64, 4_u64, 4096_u64, 10485760_u64), 17408_u64)
  mut vk_props: FixedArray[UInt32, 32] = FixedArray.filled(0_u32)
  vk_props[0] = 1_u32
  vk_props[1] = 6_u32
  match host_main.host_vk_mem_type_select_matches(0x3_u32, vk_props, 2_u64, 6_u32)
    when Some(idx) then t.eq!(idx, 1_u64)
    when None      then assert(false)
  end
  assert(host_main.host_vk_mem_type_select_matches(0x1_u32, vk_props, 2_u64, 6_u32).none?)
  t.eq!(host_main.host_cuda_chunk_transfer_covers(0_u64), 0_u64)
  t.eq!(host_main.host_cuda_chunk_transfer_covers(67108865_u64), 2_u64)

  host_main.print_usage
  t.eq!(host_main.run_self_test(cfg.HostConfig.defaults), 0_i32)
end

def test_remaining_kernel_and_helper_coverage
  # config.dm
  t.eq!(cfg.vendor_code_from_pci(cfg.VENDOR_ID_NVIDIA), 1_u8)
  t.eq!(cfg.vendor_code_from_pci(cfg.VENDOR_ID_AMD), 2_u8)
  t.eq!(cfg.vendor_code_from_pci(cfg.VENDOR_ID_INTEL), 3_u8)
  t.eq!(cfg.vendor_code_from_pci(cfg.VENDOR_ID_MESA_CPU), 4_u8)
  t.eq!(cfg.vendor_code_from_pci(0_u32), 0_u8)
  mut vm_buf: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
  vm_buf[0] = 118_u8 # 'v'
  vm_buf[1] = 109_u8 # 'm'
  vm_buf[2] = 45_u8  # '-'
  vm_buf[3] = 49_u8  # '1'
  assert(cfg.vm_id_bytes_valid?(vm_buf, 4_u64))
  assert(!cfg.vm_id_bytes_valid?(vm_buf, 0_u64))
  vm_buf[2] = 47_u8  # '/'
  assert(!cfg.vm_id_bytes_valid?(vm_buf, 4_u64))

  # slab.dm verified loop kernels
  mut chunk_used: FixedArray[Bool, 1024] = FixedArray.filled(false)
  chunk_used[0] = true
  chunk_used[1] = true
  match slab.slab_find_first_free_slot(chunk_used)
    when Some(idx) then t.eq!(idx, 2_u64)
    when None      then assert(false)
  end
  t.eq!(slab.slab_count_live_in_chunk(chunk_used), 2_u64)
  all_used: FixedArray[Bool, 1024] = FixedArray.filled(true)
  assert(slab.slab_find_first_free_slot(all_used).none?)
  t.eq!(slab.slab_count_live_in_chunk(all_used), 1024_u64)
  t.eq!(slab.slab_batch_reserve_live(3_u64, 7_u64, 1024_u64), 10_u64)

  # vram_ledger.dm
  t.eq!(ledger.vram_reserve_used(100_u64, 500_u64, 50_u64), 150_u64)
  t.eq!(ledger.vram_release_used(150_u64, 50_u64), 100_u64)
  t.eq!(ledger.vram_release_used(10_u64, 50_u64), 0_u64)
  t.eq!(ledger.vram_batch_reserve_total(100_u64, 3_u64, 256_u64, 10485760_u64), 868_u64)
  mut used_arr: FixedArray[UInt64, 16] = FixedArray.filled(0_u64)
  mut hard_arr: FixedArray[UInt64, 16] = FixedArray.filled(1024_u64)
  used_arr[0] = 512_u64
  used_arr[1] = 1024_u64
  assert(ledger.vram_all_within_cap?(used_arr, hard_arr, 2_u64))
  used_arr[1] = 2048_u64
  assert(!ledger.vram_all_within_cap?(used_arr, hard_arr, 2_u64))
  t.eq!(ledger.vram_sum_capped(used_arr, 2_u64), 2560_u64)

  # scheduler.dm
  t.eq!(sched.drr_refill_deficit(0, 2_u32), 4000000)
  t.eq!(sched.drr_charge_deficit(4000000, 1500000), 2500000)
  t.eq!(sched.drr_clamp_ewma(1_u64), 50000_u64)
  t.eq!(sched.drr_clamp_ewma(999999999_u64), 50000000_u64)
  sim_def = sched.drr_simulate_rounds(0, 2_u32, 1000000, 4_u64)
  assert(sim_def >= -16000000 && sim_def <= 16000000)
  ewma_out = sched.drr_ewma_steps(500000_u64, 900000_u64, 3_u64)
  assert(ewma_out >= 50000_u64 && ewma_out <= 50000000_u64)

  # cache.dm (incl. PipelineCas.fingerprint, blake3_digest_eq?, spirv_walk_fixed_insts)
  t.eq!(cache.spirv_cas_clamp_max_bytes(10_u64), 1048576_u64)
  t.eq!(cache.spirv_cas_clamp_max_bytes(2097152_u64), 2097152_u64)
  assert(cache.cache_blob_size_allowed?(100_u64, 1024_u64))
  assert(!cache.cache_blob_size_allowed?(0_u64, 1024_u64))
  mut d_a: FixedArray[UInt8, 32] = FixedArray.filled(0x5A_u8)
  mut d_b: FixedArray[UInt8, 32] = FixedArray.filled(0x5A_u8)
  assert(cache.blake3_digest_eq?(d_a, d_b))
  d_b[31] = 0x5B_u8
  assert(!cache.blake3_digest_eq?(d_a, d_b))
  t.eq!(cache.spirv_walk_fixed_insts(17_u64, 4_u64), 3_u64)
  z_uuid: FixedArray[UInt8, 16] = FixedArray.filled(1_u8)
  part = cache.DriverCachePartition.new(
    vendor_id: cfg.VENDOR_ID_NVIDIA, device_id: 1_u32, driver_version: 1_u32,
    pipeline_cache_uuid: z_uuid, robustness_mask: 0_u64, abi_version: 1_u32
  )
  pcas = cache.PipelineCas.create(part, None, 1048576_u64)
  fp = pcas.fingerprint
  fp2 = part.fingerprint_blake3
  t.eq!(fp[0], fp2[0])

  # gpu_backend.dm
  t.eq!(gpu.gpu_type_rank(gpu.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU), 4_u32)
  t.eq!(gpu.gpu_type_rank(gpu.VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU), 3_u32)
  t.eq!(gpu.gpu_type_rank(gpu.VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU), 2_u32)
  t.eq!(gpu.gpu_type_rank(gpu.VK_PHYSICAL_DEVICE_TYPE_OTHER), 1_u32)
  t.eq!(gpu.gpu_type_rank(gpu.VK_PHYSICAL_DEVICE_TYPE_CPU), 0_u32)
  t.eq!(gpu.vk_version_major(gpu.VK_API_VERSION_1_3), 1_u32)
  t.eq!(gpu.vk_version_minor(gpu.VK_API_VERSION_1_3), 3_u32)
  t.eq!(gpu.vk_version_patch(gpu.VK_API_VERSION_1_3), 0_u32)
  assert(gpu.is_bda_extension?("VK_KHR_buffer_device_address"))
  assert(!gpu.is_bda_extension?("VK_KHR_timeline_semaphore"))
  cprobe = gpu.probe_cuda_driver
  _ = cprobe.ready?

  # present_ipc.dm
  t.eq!(pipc.readback_row_bytes(1920_u32, 4_u32), 7680_u64)
  assert(pipc.dirty_exceeds_80_percent?(90_u64, 100_u64))
  assert(!pipc.dirty_exceeds_80_percent?(80_u64, 100_u64))
  mut sc = pipc.HostSwapchainEntry.create(
    7_u64, 64_u32, 64_u32, pipc.VK_FORMAT_B8G8R8A8_UNORM, 2_u32,
    present.PresentMode::ReadbackShm, pipc.WsiSyncPair.new(acquire_slot: 384_u16, present_slot: 385_u16)
  )
  t.eq!(sc.alloc_present_id!, 1_u64)
  t.eq!(sc.alloc_present_id!, 2_u64)

  mut ipc = pipc.PresentIpcClient.connect_optional(Some("/tmp/nonexistent_helios_cov.sock"))
  assert(!ipc.try_reconnect!)
  slot_msg = present.present_slot_new(0_u16, 1_u64, 7_u64, 0_u32, 0_u64, 1_u64, 1_u64, 0_u64)
  assert(ipc.send_present_slot!(slot_msg).err?)
  unreg_msg = present.unregister_surface_new(0_u16, 1_u64, 7_u64)
  assert(ipc.send_unregister_surface!(unreg_msg).err?)
  ipc.close!

  # session.dm verified kernels & outcome builders & direct reclaim/teardown/WSI/CUDA
  assert(sess.auth_jti_store_has_room?(0_u64))
  assert(!sess.auth_jti_store_has_room?(65536_u64))
  assert(sess.auth_ticket_not_expired?(200_u64, 100_u64))
  assert(!sess.auth_ticket_not_expired?(100_u64, 100_u64))
  t.eq!(sess.negotiated_features_mask(7_u64, 3_u64), 3_u64)
  assert(sess.shutdown_allowed_on_transport?(false, true))
  assert(!sess.shutdown_allowed_on_transport?(true, true))
  assert(sess.context_slot_available?(0_u64))
  assert(sess.context_slot_available?(511_u64))
  assert(!sess.context_slot_available?(512_u64))
  assert(sess.is_reclaim_context_sentinel?(sess.RECLAIM_QUEUE_CONTEXT_ID))
  assert(sess.shm_queue_to_owner_group(0_u64) == 1_u64)
  assert(sess.shm_queue_to_owner_group(7_u64) == 8_u64)
  assert(sess.is_kmd_delegated_reclaim_allowed?(sess.SHM_KMD_OWNER_GROUP_ID, true))
  assert(!sess.is_kmd_delegated_reclaim_allowed?(0_u64, true))
  assert(!sess.is_kmd_delegated_reclaim_allowed?(2_u64, true))
  assert(!sess.is_kmd_delegated_reclaim_allowed?(1_u64, false))
  assert(!sess.is_reclaim_context_sentinel?(1_u64))

  err_bytes = sess.encode_error_payload(-1_i32, op.HeliosErrorCode::InternalError, "boom")
  assert(err_bytes.size > 0_u64)
  out_ok = sess.DispatchOutcome.ok_reply(Array[UInt8].new)
  assert(out_ok.has_reply)
  out_evt = sess.DispatchOutcome.ok_reply_with_event(Array[UInt8].new, op.OP_EVT_VRAM_PRESSURE, Array[UInt8].new)
  assert(out_evt.async_event.some?)
  out_err = sess.DispatchOutcome.err_reply(-4_i32, op.HeliosErrorCode::DeviceLost, "lost")
  t.eq!(out_err.reply_flags, op.FLAG_ERROR)

  mut s = sess.VmSession.create("vm-cov", true, true, true)
  s.set_shm_hypervisor_bound!(true)
  mut auth_mgr = sess.AuthManager.create("")
  mut vram = ledger.HeliosVramLedger.create(10000_u64, 1000_u64)
  mut drr = sched.DrrScheduler.create
  mut cas = cache.SpirvCas.create(1048576_u64)
  t.eq!(s.cuda_alloc_count, 0_u64)

  # Direct CUDA INIT + DEVICE_GET_COUNT + CTX_CREATE + MEM_ALLOC + reclaim_owner_group! + teardown!
  mut init_w = codec.BinWriter.create
  init_w.write_u32!(0_u32)
  cu_init = s.dispatch_packet!(op.OP_CUDA_INIT, 0_u64, 5_u64, true, init_w.as_bytes, 100_u64, 100_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  t.eq!(cu_init.reply_flags, 0_u16)
  t.eq!(cu_init.reply_payload[0], 0_u8) # CUDA_RESP_TAG_STATUS
  cu_cnt = s.dispatch_packet!(op.OP_CUDA_DEVICE_GET_COUNT, 0_u64, 5_u64, true, "".as_bytes, 100_u64, 100_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  t.eq!(cu_cnt.reply_flags, 0_u16)
  t.eq!(cu_cnt.reply_payload[0], 1_u8) # CUDA_RESP_TAG_I32

  mut ctx_w = codec.BinWriter.create
  ctx_w.write_i32!(0_i32)
  ctx_w.write_u32!(0_u32)
  cu_ctx_out = s.dispatch_packet!(op.OP_CUDA_CTX_CREATE, 0_u64, 5_u64, true, ctx_w.as_bytes, 100_u64, 100_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  mut ctx_r = codec.BinReader.from_bytes(cu_ctx_out.reply_payload.as_bytes)
  t.eq!(match ctx_r.read_u8! when Ok(v) then v when Err(_) then 255_u8 end, 2_u8) # CUDA_RESP_TAG_U64
  ctx_rc = match ctx_r.read_u32! when Ok(v) then v when Err(_) then 999_u32 end
  cu_ctx_id = match ctx_r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  if ctx_rc == gpu.CUDA_SUCCESS
    mut cw = codec.BinWriter.create
    cw.write_u64!(cu_ctx_id)
    cw.write_u64!(256_u64)
    _ = s.dispatch_packet!(op.OP_CUDA_MEM_ALLOC, 0_u64, 5_u64, true, cw.as_bytes, 100_u64, 100_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
    t.eq!(s.cuda_alloc_count, 1_u64)
    reclaimed = s.reclaim_owner_group!(5_u64, mut vram, None)
    t.eq!(reclaimed, 2_u64) # 1 alloc + 1 context
  end
  s.attach_present_ipc!(None)
  assert(!s.has_real_vulkan?)
  s.teardown!(mut vram, None)

  # control_api.dm remaining helpers
  assert(api.http_request_len_allowed?(128_u64))
  assert(!api.http_request_len_allowed?(0_u64))
  t.eq!(api.vram_mib_to_bytes_capped(1024_u64), 1073741824_u64)
  t.eq!(api.vram_mib_to_bytes_capped(999999999_u64), 1099511627776_u64)
  assert(api.vm_registry_can_add?(0_u64))
  assert(!api.vm_registry_can_add?(256_u64))
  assert(api.mutating_http_method_requires_secret?(true, true))
  assert(!api.mutating_http_method_requires_secret?(false, true))
  mut reg = api.VmRegistry.create(cfg.HostConfig.defaults, Array[gpu.HostGpuInfo].new)
  t.eq!(reg.gpu_count, 0_u64)
  assert(reg.try_acquire_stream_slot!)
  t.eq!(reg.active_stream_conns, 1_u64)
  reg.release_stream_slot!
  t.eq!(reg.active_stream_conns, 0_u64)
  assert(reg.get_shm_diag("none").none?)
  assert(reg.update_vram_policy!("none", 1024_u64, 512_u64).err?)
  resp = api.HttpResponse.json(200_u16, "OK", "{}")
  wire = resp.to_http_wire
  assert(wire.contains?("HTTP/1.1 200 OK"))
end

def main -> Int32
  test_main_cross_module_proofs_and_self_test
  test_remaining_kernel_and_helper_coverage
  0_i32
end


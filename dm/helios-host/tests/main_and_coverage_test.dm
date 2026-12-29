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
  t.assert_eq!(host_main.host_provision_shm_bytes(16_u64), 67108864_u64)
  t.assert_eq!(host_main.host_provision_shm_bytes(99999_u64), 4294967296_u64)
  t.assert_eq!(host_main.host_slab_slot_roundtrip(0_u64), 0_u64)
  t.assert_eq!(host_main.host_slab_slot_roundtrip(1048575_u64), 1048575_u64)
  t.assert_eq!(host_main.host_vram_reserve_release_roundtrip(512_u64, 4096_u64, 1024_u64), 512_u64)
  t.assert_eq!(host_main.host_vram_full_is_critical(3000_u64, 4000_u64), 2_u32)
  t.assert_eq!(host_main.host_drr_step_bounds(0, 2_u32, 1000000), 3000000)
  t.assert_eq!(host_main.host_drr_ewma_two_steps(500000_u64, 900000_u64, 900000_u64), 675000_u64)
  t.assert_eq!(host_main.host_multi_tenant_buffer_usage(0x0002_020F_u32), 0x0000_000F_u32)
  t.assert_eq!(host_main.host_wsi_fallback_mode(true), 1_u32)
  t.assert_eq!(host_main.host_wsi_fallback_mode(false), 2_u32)
  t.assert_eq!(host_main.host_hlpc_framed_size(20_u64), 100_u64)
  t.assert_eq!(host_main.host_stream_cap_upgrade(true), 16384_u32)
  t.assert_eq!(host_main.host_stream_cap_upgrade(false), 67108864_u32)
  t.assert!(!host_main.host_shm_shutdown_blocked(true))
  t.assert!(!host_main.host_shm_shutdown_blocked(false))
  t.assert!(host_main.host_control_mutation_guarded(true))
  t.assert!(!host_main.host_control_mutation_guarded(false))
  t.assert!(!host_main.host_wait_queue_self_rejected(2_u16, 4_u32))

  host_main.print_usage
  t.assert_eq!(host_main.run_self_test(cfg.HostConfig.defaults), 0_i32)
end

def test_remaining_kernel_and_helper_coverage
  # config.dm
  t.assert_eq!(cfg.vendor_code_from_pci(cfg.VENDOR_ID_NVIDIA), 1_u8)
  t.assert_eq!(cfg.vendor_code_from_pci(cfg.VENDOR_ID_AMD), 2_u8)
  t.assert_eq!(cfg.vendor_code_from_pci(cfg.VENDOR_ID_INTEL), 3_u8)
  t.assert_eq!(cfg.vendor_code_from_pci(cfg.VENDOR_ID_MESA_CPU), 4_u8)
  t.assert_eq!(cfg.vendor_code_from_pci(0_u32), 0_u8)

  # vram_ledger.dm
  t.assert_eq!(ledger.vram_reserve_used(100_u64, 500_u64, 50_u64), 150_u64)
  t.assert_eq!(ledger.vram_release_used(150_u64, 50_u64), 100_u64)
  t.assert_eq!(ledger.vram_release_used(10_u64, 50_u64), 0_u64)

  # scheduler.dm
  t.assert_eq!(sched.drr_refill_deficit(0, 2_u32), 4000000)
  t.assert_eq!(sched.drr_charge_deficit(4000000, 1500000), 2500000)
  t.assert_eq!(sched.drr_clamp_ewma(1_u64), 50000_u64)
  t.assert_eq!(sched.drr_clamp_ewma(999999999_u64), 50000000_u64)

  # cache.dm (incl. PipelineCas.fingerprint)
  t.assert_eq!(cache.spirv_cas_clamp_max_bytes(10_u64), 1048576_u64)
  t.assert_eq!(cache.spirv_cas_clamp_max_bytes(2097152_u64), 2097152_u64)
  t.assert!(cache.cache_blob_size_allowed?(100_u64, 1024_u64))
  t.assert!(!cache.cache_blob_size_allowed?(0_u64, 1024_u64))
  z_uuid: FixedArray[UInt8, 16] = FixedArray.filled(1_u8)
  part = cache.DriverCachePartition.new(
    vendor_id: cfg.VENDOR_ID_NVIDIA, device_id: 1_u32, driver_version: 1_u32,
    pipeline_cache_uuid: z_uuid, robustness_mask: 0_u64, abi_version: 1_u32
  )
  pcas = cache.PipelineCas.create(part, None, 1048576_u64)
  fp = pcas.fingerprint
  t.assert_eq!(fp[0], part.fingerprint_blake3[0])

  # gpu_backend.dm
  t.assert_eq!(gpu.gpu_type_rank(gpu.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU), 4_u32)
  t.assert_eq!(gpu.gpu_type_rank(gpu.VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU), 3_u32)
  t.assert_eq!(gpu.gpu_type_rank(gpu.VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU), 2_u32)
  t.assert_eq!(gpu.gpu_type_rank(gpu.VK_PHYSICAL_DEVICE_TYPE_OTHER), 1_u32)
  t.assert_eq!(gpu.gpu_type_rank(gpu.VK_PHYSICAL_DEVICE_TYPE_CPU), 0_u32)
  t.assert_eq!(gpu.vk_version_major(gpu.VK_API_VERSION_1_3), 1_u32)
  t.assert_eq!(gpu.vk_version_minor(gpu.VK_API_VERSION_1_3), 3_u32)
  t.assert_eq!(gpu.vk_version_patch(gpu.VK_API_VERSION_1_3), 0_u32)
  t.assert!(gpu.is_bda_extension?("VK_KHR_buffer_device_address"))
  t.assert!(!gpu.is_bda_extension?("VK_KHR_timeline_semaphore"))
  cprobe = gpu.probe_cuda_driver
  _ = cprobe.ready?

  # present_ipc.dm
  t.assert_eq!(pipc.readback_row_bytes(1920_u32, 4_u32), 7680_u64)
  t.assert!(pipc.dirty_exceeds_80_percent?(90_u64, 100_u64))
  t.assert!(!pipc.dirty_exceeds_80_percent?(80_u64, 100_u64))
  mut sc = pipc.HostSwapchainEntry.create(
    7_u64, 64_u32, 64_u32, pipc.VK_FORMAT_B8G8R8A8_UNORM, 2_u32,
    present.PresentMode::ReadbackShm, pipc.WsiSyncPair.new(acquire_slot: 384_u16, present_slot: 385_u16)
  )
  t.assert_eq!(sc.alloc_present_id!, 1_u64)
  t.assert_eq!(sc.alloc_present_id!, 2_u64)

  mut ipc = pipc.PresentIpcClient.connect_optional(Some("/tmp/nonexistent_helios_cov.sock"))
  t.assert!(!ipc.try_reconnect!)
  slot_msg = present.present_slot_new(0_u16, 1_u64, 7_u64, 0_u32, 0_u64, 1_u64, 1_u64, 0_u64)
  t.assert!(ipc.send_present_slot!(slot_msg).err?)
  unreg_msg = present.unregister_surface_new(0_u16, 1_u64, 7_u64)
  t.assert!(ipc.send_unregister_surface!(unreg_msg).err?)
  ipc.close!

  # session.dm verified kernels & outcome builders & direct reclaim/teardown/WSI/CUDA
  t.assert!(sess.auth_jti_store_has_room?(0_u64))
  t.assert!(!sess.auth_jti_store_has_room?(65536_u64))
  t.assert!(sess.auth_ticket_not_expired?(200_u64, 100_u64))
  t.assert!(!sess.auth_ticket_not_expired?(100_u64, 100_u64))
  t.assert_eq!(sess.negotiated_features_mask(7_u64, 3_u64), 3_u64)
  t.assert!(sess.shutdown_allowed_on_transport?(false, true))
  t.assert!(!sess.shutdown_allowed_on_transport?(true, true))
  t.assert!(sess.context_slot_available?(0_u64))
  t.assert!(!sess.context_slot_available?(64_u64))
  t.assert!(sess.is_reclaim_context_sentinel?(sess.RECLAIM_QUEUE_CONTEXT_ID))
  t.assert!(!sess.is_reclaim_context_sentinel?(1_u64))

  err_bytes = sess.encode_error_payload(-1_i32, op.HeliosErrorCode::InternalError, "boom")
  t.assert!(err_bytes.size > 0_u64)
  out_ok = sess.DispatchOutcome.ok_reply(Array[UInt8].new)
  t.assert!(out_ok.has_reply)
  out_evt = sess.DispatchOutcome.ok_reply_with_event(Array[UInt8].new, op.OP_EVT_VRAM_PRESSURE, Array[UInt8].new)
  t.assert!(out_evt.async_event.some?)
  out_err = sess.DispatchOutcome.err_reply(-4_i32, op.HeliosErrorCode::DeviceLost, "lost")
  t.assert_eq!(out_err.reply_flags, op.FLAG_ERROR)

  mut s = sess.VmSession.create("vm-cov", true, true, true)
  s.set_shm_hypervisor_bound!(true)
  mut auth_mgr = sess.AuthManager.create("")
  mut vram = ledger.HeliosVramLedger.create(10000_u64, 1000_u64)
  mut drr = sched.DrrScheduler.create
  mut cas = cache.SpirvCas.create(1048576_u64)
  t.assert_eq!(s.cuda_alloc_count, 0_u64)

  # Direct CUDA INIT + DEVICE_GET_COUNT + MEM_ALLOC + reclaim_owner_group! + teardown!
  cu_init = s.dispatch_packet!(op.OP_CUDA_INIT, 0_u64, 5_u64, true, "".as_bytes, 100_u64, 100_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  t.assert_eq!(cu_init.reply_flags, 0_u16)
  cu_cnt = s.dispatch_packet!(op.OP_CUDA_DEVICE_GET_COUNT, 0_u64, 5_u64, true, "".as_bytes, 100_u64, 100_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  t.assert_eq!(cu_cnt.reply_flags, 0_u16)
  mut cw = codec.BinWriter.create
  cw.write_u64!(256_u64)
  _ = s.dispatch_packet!(op.OP_CUDA_MEM_ALLOC, 0_u64, 5_u64, true, cw.as_bytes, 100_u64, 100_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  t.assert_eq!(s.cuda_alloc_count, 1_u64)
  reclaimed = s.reclaim_owner_group!(5_u64, mut vram, None)
  t.assert_eq!(reclaimed, 1_u64)
  s.teardown!(mut vram, None)

  # control_api.dm remaining helpers
  t.assert!(api.http_request_len_allowed?(128_u64))
  t.assert!(!api.http_request_len_allowed?(0_u64))
  t.assert_eq!(api.vram_mib_to_bytes_capped(1024_u64), 1073741824_u64)
  t.assert_eq!(api.vram_mib_to_bytes_capped(999999999_u64), 1099511627776_u64)
  t.assert!(api.vm_registry_can_add?(0_u64))
  t.assert!(!api.vm_registry_can_add?(256_u64))
  t.assert!(api.mutating_http_method_requires_secret?(true, true))
  t.assert!(!api.mutating_http_method_requires_secret?(false, true))
  mut reg = api.VmRegistry.create(cfg.HostConfig.defaults, Array[gpu.HostGpuInfo].new)
  t.assert_eq!(reg.gpu_count, 0_u64)
  t.assert!(reg.try_acquire_stream_slot!)
  t.assert_eq!(reg.active_stream_conns, 1_u64)
  reg.release_stream_slot!
  t.assert_eq!(reg.active_stream_conns, 0_u64)
  t.assert!(reg.get_shm_diag("none").none?)
  t.assert!(reg.update_vram_policy!("none", 1024_u64, 512_u64).err?)
  resp = api.HttpResponse.json(200_u16, "OK", "{}")
  wire = resp.to_http_wire
  t.assert!(wire.contains?("HTTP/1.1 200 OK"))
end

def main -> Int32
  test_main_cross_module_proofs_and_self_test
  test_remaining_kernel_and_helper_coverage
  0_i32
end


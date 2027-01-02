# Helios Host — RFC-0003 HOST-01..HOST-08 End-to-End Test Suite
# Owns:    Tests for SharedResourceTable/SharedSyncTable, OP_WDDM_* (0x0B00..0x0B08), BLAKE3 CAS (0x0181), YCbCr, Cursor, Control API wddm_mode
# Flow:    dm test -> wddm_host_test -> {shared_res, wddm_dispatch, session, control_api} -> live RTX GPU
# Failure: panics on any refcount leak, CL3 mismatch, CAS miss on cached shader, or VRAM leak
# Debug:   DM_ALLOC_DEBUG=1 dm test verifies zero heap leaks across WDDM + shared surface teardown

module HeliosHostWddmHostTest

import std.test as t
import std.core.endian as endian
import std.data.json as json
import std.os.ffi as ffi
import std.io.fs as fs
import std.os as os
import helios_proto.opcodes as op
import helios_proto.handle as handle
import helios_proto.codec as codec
import helios_proto.present as present
import helios_shm.constants as shm_c
import helios_shm.layout as shm_layout
import config as cfg
import gpu_backend as gpu
import vram_ledger as ledger
import scheduler as sched
import cache as cache
import control_api as api
import session as sess
import session_auth as sa
import shared_res as sres
import wddm_dispatch as wddm
import shm_poller as shmp

def call_pkt!(
  mut vm: sess.VmSession,
  opc: UInt16,
  ctx_id: UInt64,
  payload: Bytes,
  mut auth_mgr: sa.AuthManager,
  mut vram: ledger.HeliosVramLedger,
  mut drr: sched.DrrScheduler,
  mut cas: cache.SpirvCas
) -> sa.DispatchOutcome
  vm.dispatch_packet!(opc, ctx_id, 1_u64, true, payload, 1700000000_u64, 1000_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
end

def build_min_spirv -> Array[UInt8]
  mut w = codec.BinWriter.create
  w.write_u32!(0x07230203_u32); w.write_u32!(0x00010000_u32); w.write_u32!(0x000D000B_u32); w.write_u32!(0x00000008_u32); w.write_u32!(0_u32)
  w.write_u32!(0x00020011_u32); w.write_u32!(0x00000001_u32)
  w.write_u32!(0x0003000E_u32); w.write_u32!(0_u32); w.write_u32!(1_u32)
  w.write_u32!(0x0005000F_u32); w.write_u32!(5_u32); w.write_u32!(4_u32); w.write_u32!(0x6E69616D_u32); w.write_u32!(0_u32)
  w.write_u32!(0x00060010_u32); w.write_u32!(4_u32); w.write_u32!(17_u32); w.write_u32!(1_u32); w.write_u32!(1_u32); w.write_u32!(1_u32)
  w.write_u32!(0x00020013_u32); w.write_u32!(2_u32)
  w.write_u32!(0x00030021_u32); w.write_u32!(3_u32); w.write_u32!(2_u32)
  w.write_u32!(0x00050036_u32); w.write_u32!(2_u32); w.write_u32!(4_u32); w.write_u32!(0_u32); w.write_u32!(3_u32)
  w.write_u32!(0x000200F8_u32); w.write_u32!(5_u32)
  w.write_u32!(0x000100FD_u32); w.write_u32!(0x00010038_u32)
  w.to_array
end

def test_verified_shared_refcount_and_hirq_kernels
  t.eq!(sres.shared_total_refs(2_u32, 3_u32), 5_u64)
  assert(sres.shared_should_destroy?(0_u32, 0_u32))
  assert(!sres.shared_should_destroy?(1_u32, 0_u32))
  assert(!sres.shared_should_destroy?(0_u32, 1_u32))
  t.eq!(sres.shared_inc_ref(0_u32), 1_u32)
  t.eq!(sres.shared_dec_ref(1_u32), 0_u32)
  t.eq!(sres.shared_dec_ref(0_u32), 0_u32)
  assert(sres.shared_ref_roundtrip_conserved?(2_u32, 5_u32))
  assert(wddm.wddm_hirq_header_valid?(wddm.HIRQ_MAGIC_U32, wddm.HIRQ_VERSION_1, 3_u32))
  assert(!wddm.wddm_hirq_header_valid?(0_u32, 1_u32, 3_u32))
  assert(wddm.wddm_should_pulse_fence_irq?(true, true))
  assert(!wddm.wddm_should_pulse_fence_irq?(false, true))
  assert(!wddm.wddm_should_pulse_fence_irq?(true, false))
  m0 = shmp.queue_fault_mask_mark(0_u64, 3_u64)
  assert(shmp.queue_is_quarantined?(m0, 3_u64))
  assert(!shmp.queue_is_quarantined?(m0, 2_u64))
  m1 = shmp.queue_fault_mask_mark(m0, 63_u64)
  assert(shmp.queue_is_quarantined?(m1, 63_u64))
  t.eq!(shmp.queue_fault_mask_mark(m1, 64_u64), m1)
  assert(!shmp.queue_is_quarantined?(m1, 64_u64))
end

def test_control_api_wddm_mode_and_irq_sock_path
  t.eq!(cfg.MAX_QUEUE_COUNT, 64_u32)
  t.eq!(cfg.DEFAULT_QUEUE_COUNT, 48_u32)
  mut host_cfg = cfg.HostConfig.defaults
  t.eq!(host_cfg.queue_count, 48_u32)
  pid_v = os.pid
  tmp_shm = "/tmp/helios-wddm-ctrl-test-#{pid_v}.shm"
  mut reg = api.VmRegistry.create(take host_cfg, Array[gpu.HostGpuInfo].new)
  body = "{\"vm_id\":\"vm-wddm-1\",\"shm_path\":\"#{tmp_shm}\",\"shm_size_mib\":64,\"queues\":2,\"irq_sock_path\":\"/run/hyperion/vm-wddm-1.helios-irq.sock\",\"wddm_mode\":true}"
  req = api.HttpRequest.new(method: "POST", path: "/v1/vms", secret_header: None, body: body)
  resp = api.handle_http_request!(mut reg, take req)
  t.eq!(resp.status, 200_u16)
  assert(json.get_bool(resp.body_json, "wddm_mode").unwrap_or(false))
  t.eq!(json.get_str(resp.body_json, "irq_sock_path").unwrap_or(""), "/run/hyperion/vm-wddm-1.helios-irq.sock")
  match reg.find_vm("vm-wddm-1")
    when Some(v)
      assert(v.wddm_mode)
      t.eq!(v.irq_sock_path.unwrap_or(""), "/run/hyperion/vm-wddm-1.helios-irq.sock")
    when None then assert(false)
  end
  # Verify Zero-PII real-GPU execution counters exposed on GET /v1/vms
  reg.set_vm_gpu_counters!("vm-wddm-1", sa.GpuExecCounters.new(
    shaders_created: 3_u64, pipelines_created: 2_u64, draws_executed: 5_u64,
    dispatches_executed: 1_u64, copies_executed: 4_u64, gpu_readbacks_executed: 2_u64,
    queue_submits: 6_u64, wddm_presents_executed: 9_u64,
    active_contexts: 4_u64, max_contexts: sess.MAX_VM_CONTEXTS, context_cap_rejections: 0_u64
  ))
  list_req = api.HttpRequest.new(method: "GET", path: "/v1/vms", secret_header: None, body: "")
  list_resp = api.handle_http_request!(mut reg, take list_req)
  t.eq!(list_resp.status, 200_u16)
  assert(list_resp.body_json.contains?("\"shaders_created\":3"))
  assert(list_resp.body_json.contains?("\"pipelines_created\":2"))
  assert(list_resp.body_json.contains?("\"draws_executed\":5"))
  assert(list_resp.body_json.contains?("\"dispatches_executed\":1"))
  assert(list_resp.body_json.contains?("\"copies_executed\":4"))
  assert(list_resp.body_json.contains?("\"gpu_readbacks_executed\":2"))
  assert(list_resp.body_json.contains?("\"queue_submits\":6"))
  assert(list_resp.body_json.contains?("\"wddm_presents_executed\":9"))
  assert(list_resp.body_json.contains?("\"active_contexts\":4"))
  assert(list_resp.body_json.contains?("\"max_contexts\":512"))
  assert(list_resp.body_json.contains?("\"context_cap_rejections\":0"))
  assert(reg.unregister_vm!("vm-wddm-1"))
  _ = fs.remove_file(tmp_shm)
end

def test_wddm_shared_resources_cas_ycbcr_cursor_live
  mut vm = sess.VmSession.create("vm-wddm-live", true, true, false)
  _ = vm.enable_real_vulkan!(None)
  vm.set_shm_hypervisor_bound!(true)
  mut sb_backing = Array[UInt8].filled(4096_u64, 0_u8)
  mut sb_view = shm_layout.StatusBlockView.from_addr(ffi.ptr_to_u64(sb_backing.as_mut_ptr))
  vm.set_status_block_addr!(sb_view.addr)
  assert(!vm.wddm_irq_connected?)
  assert(!vm.attach_wddm_irq_sock!(Some("/tmp/nonexistent-hirq.sock")))
  assert(!vm.ensure_wddm_irq_connected!)
  vm.attach_wddm_irq_fds!(-1_i32, -1_i32, -1_i32)
  assert(!vm.poll_wddm_doorbells!(0_i32))

  mut auth_mgr = sa.AuthManager.create("")
  mut vram = ledger.HeliosVramLedger.create(2_147_483_648_u64, 1_073_741_824_u64)
  vram.register_vm!(ledger.VmVramPolicy.new(vm_id: "vm-wddm-live", hard_limit_bytes: 1_073_741_824_u64, soft_limit_bytes: 536_870_912_u64, overcommit_allowed: false))
  mut drr = sched.DrrScheduler.create
  drr.attach_session!("vm-wddm-live")
  mut cas = cache.SpirvCas.create(1_048_576_u64)

  # 1. Create DXVK context + logical device
  mut w_ctx = codec.BinWriter.create; w_ctx.write_str!("WddmTest"); w_ctx.write_u32!(1_u32); w_ctx.write_u32!(0x0040_3000_u32)
  r_ctx = call_pkt!(mut vm, op.OP_CTRL_CREATE_CONTEXT, 0_u64, w_ctx.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  inst_ctx = endian.read_le_u64(r_ctx.reply_payload.as_bytes, 0_u64)
  dev_ctx = (inst_ctx << 8_u64) | 1_u64
  dev_h = match handle.HeliosHandle.pack(handle.HandleType::Device, 1_u8, 1_u16, 1_u32) when Some(h) then h.raw when None then 0_u64 end
  mut w_dev = codec.BinWriter.create; w_dev.write_u64!(dev_h); w_dev.write_u32!(0_u32); w_dev.write_u32!(0_u32); w_dev.write_u32!(1_u32); w_dev.write_u32!(0_u32); w_dev.write_u32!(1_u32); w_dev.write_bool!(true)
  r_dev = call_pkt!(mut vm, op.OP_VK_CREATE_DEVICE, dev_ctx, w_dev.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_dev.reply_payload.as_bytes, 0_u64), 0_i32)

  # 2. HOST-03/04: OP_WDDM_CREATE_STANDARD_SURFACE (0x0B00) -> PIN -> IMPORT -> RELEASE (stays alive!)
  mut w_cs = codec.BinWriter.create; w_cs.write_u32!(64_u32); w_cs.write_u32!(64_u32); w_cs.write_i32!(37_i32); w_cs.write_u32!(0_u32); w_cs.write_u32!(0_u32)
  r_cs = call_pkt!(mut vm, op.OP_WDDM_CREATE_STANDARD_SURFACE, 0_u64, w_cs.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_cs.reply_payload.as_bytes, 0_u64), 0_i32)
  gid = endian.read_le_u64(r_cs.reply_payload.as_bytes, 4_u64)
  assert(gid > 0_u64)
  mut w_pin = codec.BinWriter.create; w_pin.write_u64!(gid)
  r_pin = call_pkt!(mut vm, op.OP_WDDM_PIN_SHARED_SURFACE, 0_u64, w_pin.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_pin.reply_payload.as_bytes, 0_u64), 0_i32)

  # Import shared surface into DXVK context (`ctx_refs = 1, kmd_refs = 2`)
  imp_img_h: UInt64 = 0x09020001_00000055_u64
  mut w_imp = codec.BinWriter.create; w_imp.write_u64!(imp_img_h); w_imp.write_u64!(gid)
  r_imp = call_pkt!(mut vm, op.OP_VK_IMPORT_SHARED_SURFACE, dev_ctx, w_imp.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_imp.reply_payload.as_bytes, 0_u64), 0_i32)
  t.eq!(endian.read_le_u32(r_imp.reply_payload.as_bytes, 4_u64), 64_u32)

  # Export & import shared timeline sync + bind to shared surface (`0x0163`, `0x0164`, `0x0162`)
  mut w_es = codec.BinWriter.create; w_es.write_u64!(0_u64); w_es.write_u64!(0_u64)
  r_es = call_pkt!(mut vm, op.OP_VK_EXPORT_SHARED_SYNC, dev_ctx, w_es.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_es.reply_payload.as_bytes, 0_u64), 0_i32)
  sync_gid = endian.read_le_u64(r_es.reply_payload.as_bytes, 4_u64)
  assert(sync_gid > 0_u64)
  mut w_is = codec.BinWriter.create; w_is.write_u64!(0x16020001_00000077_u64); w_is.write_u64!(sync_gid); w_is.write_u16!(321_u16)
  r_is = call_pkt!(mut vm, op.OP_VK_IMPORT_SHARED_SYNC, dev_ctx, w_is.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_is.reply_payload.as_bytes, 0_u64), 0_i32)
  mut w_ss = codec.BinWriter.create; w_ss.write_u64!(gid); w_ss.write_u64!(sync_gid); w_ss.write_u64!(0_u64)
  r_ss = call_pkt!(mut vm, op.OP_VK_SYNC_SHARED_SURFACE, dev_ctx, w_ss.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_ss.reply_payload.as_bytes, 0_u64), 0_i32)

  # 3. OP_WDDM_SET_SCANOUT_MODE (0x0B03) + OP_WDDM_PRESENT_PRIMARY (0x0B04)
  mut w_sm = codec.BinWriter.create; w_sm.write_u32!(1920_u32); w_sm.write_u32!(1080_u32); w_sm.write_i32!(44_i32); w_sm.write_u32!(60000_u32)
  r_sm = call_pkt!(mut vm, op.OP_WDDM_SET_SCANOUT_MODE, 0_u64, w_sm.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_sm.reply_payload.as_bytes, 0_u64), 0_i32)
  t.eq!(endian.read_le_u64(r_sm.reply_payload.as_bytes, 5_u64), shm_c.WDDM_DESKTOP_SURFACE_ID)

  mut w_pp = codec.BinWriter.create; w_pp.write_u64!(gid); w_pp.write_u64!(10_u64); w_pp.write_u16!(0_u16)
  r_pp = call_pkt!(mut vm, op.OP_WDDM_PRESENT_PRIMARY, 0_u64, w_pp.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_pp.reply_payload.as_bytes, 0_u64), 0_i32)
  t.eq!(sb_view.load_kmd_active_primary_surface_id, gid.to_u32)
  t.eq!(sb_view.load_kmd_active_present_id, 10_u64)
  t.eq!(sb_view.load_kmd_vsync_seq, 1_u64)
  t.eq!(vm.gpu_counters.wddm_presents_executed, 1_u64)

  # 3a. Regression test for DIRQL SetVidPnSourceAddress 60Hz flips (no Q0 packet):
  # When helios_kmd.sys publishes active_primary_surface_id + monotonic active_present_id in SHM CL3
  # at DIRQL and rings present_doorbell_efd, poll_dirql_present_flip! MUST execute the present!
  assert(!wddm.wddm_dirql_flip_pending?(10_u64, 10_u64, gid.to_u32))
  assert(!wddm.wddm_dirql_flip_pending?(11_u64, 10_u64, 0_u32))
  assert(wddm.wddm_dirql_flip_pending?(11_u64, 10_u64, gid.to_u32))
  assert(!vm.poll_dirql_present_flip!(Some(sb_view)))
  sb_view.store_kmd_active_primary_surface_id!(gid.to_u32)
  sb_view.store_kmd_active_present_id!(11_u64)
  assert(vm.poll_dirql_present_flip!(Some(sb_view)))
  t.eq!(vm.gpu_counters.wddm_presents_executed, 2_u64)
  t.eq!(sb_view.load_kmd_vsync_seq, 2_u64)
  # Second poll with unchanged present_id is a clean no-op (no duplicate present!)
  assert(!vm.poll_dirql_present_flip!(Some(sb_view)))
  t.eq!(vm.gpu_counters.wddm_presents_executed, 2_u64)

  # 3b. UMD OP_VK_CREATE_IMAGE + ALLOC + BIND -> OP_VK_EXPORT_SHARED_SURFACE (0x0160) -> DWM import + KMD pin ->
  #     Exporter DESTROY_IMAGE + FREE_MEMORY -> surface & VRAM MUST STAY ALIVE for KMD 0x0B04 & DWM (#830 Xid 31 fix)!
  vram_before_umd = vram.total_allocated
  umd_img_h: UInt64 = 0x09020001_00000088_u64
  umd_mem_h: UInt64 = 0x05020001_00000088_u64
  mut w_ci = codec.BinWriter.create
  w_ci.write_u64!(umd_img_h); w_ci.write_u32!(0_u32); w_ci.write_i32!(1_i32); w_ci.write_i32!(44_i32)
  w_ci.write_u32!(64_u32); w_ci.write_u32!(64_u32); w_ci.write_u32!(1_u32)
  w_ci.write_u32!(1_u32); w_ci.write_u32!(1_u32); w_ci.write_u32!(1_u32)
  w_ci.write_i32!(0_i32); w_ci.write_u32!(0x10_u32); w_ci.write_i32!(0_i32); w_ci.write_i32!(0_i32)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_CREATE_IMAGE, dev_ctx, w_ci.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), 0_i32)
  mut w_imr = codec.BinWriter.create; w_imr.write_u64!(umd_img_h)
  r_imr = call_pkt!(mut vm, op.OP_VK_GET_IMAGE_MEM_REQS, dev_ctx, w_imr.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_imr.reply_payload.as_bytes, 0_u64), 0_i32)
  im_sz = endian.read_le_u64(r_imr.reply_payload.as_bytes, 4_u64)
  mut w_am = codec.BinWriter.create
  w_am.write_u64!(umd_mem_h); w_am.write_u64!(im_sz); w_am.write_u32!(0_u32); w_am.write_u32!(0_u32); w_am.write_u64!(umd_img_h); w_am.write_u64!(0_u64)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_ALLOCATE_MEMORY, dev_ctx, w_am.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), 0_i32)
  vram_after_alloc = vram.total_allocated
  assert(vram_after_alloc >= vram_before_umd)
  mut w_bim = codec.BinWriter.create; w_bim.write_u32!(1_u32); w_bim.write_u64!(umd_img_h); w_bim.write_u64!(umd_mem_h); w_bim.write_u64!(0_u64)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_BIND_IMAGE_MEMORY2, dev_ctx, w_bim.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), 0_i32)
  mut w_exp = codec.BinWriter.create
  w_exp.write_u64!(umd_img_h); w_exp.write_u32!(64_u32); w_exp.write_u32!(64_u32); w_exp.write_i32!(44_i32); w_exp.write_u32!(0x10_u32)
  r_exp = call_pkt!(mut vm, op.OP_VK_EXPORT_SHARED_SURFACE, dev_ctx, w_exp.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_exp.reply_payload.as_bytes, 0_u64), 0_i32)
  umd_gid = endian.read_le_u64(r_exp.reply_payload.as_bytes, 4_u64)
  assert(umd_gid > gid)
  # KMD pins umd_gid, then exporter calls DESTROY_IMAGE + FREE_MEMORY -> surface & VRAM stay alive!
  mut w_upin = codec.BinWriter.create; w_upin.write_u64!(umd_gid)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_WDDM_PIN_SHARED_SURFACE, 0_u64, w_upin.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), 0_i32)
  mut w_di = codec.BinWriter.create; w_di.write_u64!(umd_img_h)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_DESTROY_IMAGE, dev_ctx, w_di.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), 0_i32)
  mut w_fm = codec.BinWriter.create; w_fm.write_u64!(umd_mem_h)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_FREE_MEMORY, dev_ctx, w_fm.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), 0_i32)
  t.eq!(vram.total_allocated, vram_after_alloc)
  # KMD OP_WDDM_PRESENT_PRIMARY still works cleanly on umd_gid after exporter destroyed its handles!
  mut w_pp2 = codec.BinWriter.create; w_pp2.write_u64!(umd_gid); w_pp2.write_u64!(12_u64); w_pp2.write_u16!(0_u16)
  r_pp2 = call_pkt!(mut vm, op.OP_WDDM_PRESENT_PRIMARY, 0_u64, w_pp2.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_pp2.reply_payload.as_bytes, 0_u64), 0_i32)
  t.eq!(sb_view.load_kmd_active_primary_surface_id, umd_gid.to_u32)
  t.eq!(sb_view.load_kmd_active_present_id, 12_u64)
  t.eq!(vm.gpu_counters.wddm_presents_executed, 3_u64)
  # Now KMD releases last ref -> VkImage + VkDeviceMemory freed + VRAM returned to vram_before_umd!
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_WDDM_RELEASE_SHARED_SURFACE, 0_u64, w_upin.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), 0_i32)
  t.eq!(vram.total_allocated, vram_before_umd)

  # 4. OP_WDDM_SUBMIT_DMA_BATCH (0x0B05) + OP_WDDM_SIGNAL_FENCE (0x0B06) + PREEMPT/RESET (0x0B07/0x0B08)
  sb_view.arm_kmd_irq!
  mut w_dma = codec.BinWriter.create
  w_dma.write_u32!(0_u32); w_dma.write_u16!(320_u16); w_dma.write_u16!(0_u16)
  w_dma.write_u64!(55_u64); w_dma.write_u64!(sync_gid); w_dma.write_u64!(0_u64)
  r_dma = call_pkt!(mut vm, op.OP_WDDM_SUBMIT_DMA_BATCH, 0_u64, w_dma.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_dma.reply_payload.as_bytes, 0_u64), 0_i32)
  t.eq!(sb_view.load_kmd_fence_completed, 55_u64)
  t.eq!(sb_view.read_sync_slot(320_u16).unwrap_or(0_u64), 55_u64)
  # With disconnected fence eventfd (-1), kmd_irq_armed MUST remain armed so reconnect never loses the pulse!
  assert(sb_view.consume_kmd_irq_armed!)

  mut w_sf = codec.BinWriter.create; w_sf.write_u32!(1_u32); w_sf.write_u16!(322_u16); w_sf.write_u16!(0_u16); w_sf.write_u64!(77_u64)
  r_sf = call_pkt!(mut vm, op.OP_WDDM_SIGNAL_FENCE, 0_u64, w_sf.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_sf.reply_payload.as_bytes, 0_u64), 0_i32)
  t.eq!(sb_view.load_kmd_fence_node1_completed, 77_u64)
  t.eq!(sb_view.read_sync_slot(322_u16).unwrap_or(0_u64), 77_u64)

  # PreemptionFenceId (999) MUST NOT clobber CL3 kmd_fence_completed (stays 55)!
  mut w_preempt = codec.BinWriter.create; w_preempt.write_u32!(0_u32); w_preempt.write_u64!(999_u64)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_WDDM_PREEMPT_ENGINE, 0_u64, w_preempt.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), 0_i32)
  t.eq!(sb_view.load_kmd_fence_completed, 55_u64)

  mut w_tdr = codec.BinWriter.create; w_tdr.write_u32!(0_u32); w_tdr.write_u64!(56_u64)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_WDDM_RESET_ENGINE, 0_u64, w_tdr.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), 0_i32)
  t.eq!(sb_view.load_kmd_fence_completed, 56_u64)

  # Reboot epoch reset: OP_WDDM_RESET_ENGINE with fence==0 MUST zero SHM CL3 completed fence!
  mut w_rst0 = codec.BinWriter.create; w_rst0.write_u32!(0_u32); w_rst0.write_u64!(0_u64)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_WDDM_RESET_ENGINE, 0_u64, w_rst0.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), 0_i32)
  t.eq!(sb_view.load_kmd_fence_completed, 0_u64)
  # Subsequent boot starts fences at 1 cleanly without stale 56 leaking back
  mut w_dma1 = codec.BinWriter.create
  w_dma1.write_u32!(0_u32); w_dma1.write_u16!(320_u16); w_dma1.write_u16!(0_u16)
  w_dma1.write_u64!(1_u64); w_dma1.write_u64!(sync_gid); w_dma1.write_u64!(0_u64)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_WDDM_SUBMIT_DMA_BATCH, 0_u64, w_dma1.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), 0_i32)
  t.eq!(sb_view.load_kmd_fence_completed, 1_u64)

  # Release both KMD refs (2 -> 1 -> 0): surface stays alive because ctx_refs == 1!
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_WDDM_RELEASE_SHARED_SURFACE, 0_u64, w_pin.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), 0_i32)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_WDDM_RELEASE_SHARED_SURFACE, 0_u64, w_pin.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), 0_i32)

  # 5. HOST-04: OP_VK_CREATE_SHADER_MODULE_BY_HASH (0x0181) BLAKE3 CAS HIT & MISS!
  spv = build_min_spirv
  digest = cache.blake3_hash(spv.as_bytes)
  mut w_sh1 = codec.BinWriter.create; w_sh1.write_u64!(0x0C020001_00000010_u64)
  for bi in 0...32
    w_sh1.write_u8!(digest[bi])
  end
  _ = w_sh1.write_bytes!(spv.as_bytes)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_CREATE_SHADER_MODULE, dev_ctx, w_sh1.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), 0_i32)

  mut w_hit = codec.BinWriter.create; w_hit.write_u64!(0x0C020001_00000011_u64)
  for bi in 0...32
    w_hit.write_u8!(digest[bi])
  end
  r_hit = call_pkt!(mut vm, op.OP_VK_CREATE_SHADER_MODULE_BY_HASH, dev_ctx, w_hit.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_hit.reply_payload.as_bytes, 0_u64), 0_i32) # CAS HIT!

  mut w_miss = codec.BinWriter.create; w_miss.write_u64!(0x0C020001_00000012_u64)
  for _bi in 0...32
    w_miss.write_u8!(0x55_u8)
  end
  r_miss = call_pkt!(mut vm, op.OP_VK_CREATE_SHADER_MODULE_BY_HASH, dev_ctx, w_miss.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(r_miss.reply_payload.as_bytes, 0_u64), -3_i32) # CAS MISS!

  # 6. HOST-05/07/08: OP_VK_CREATE_SAMPLER_YCBCR (0x0159/0x015A) & OP_WSI_SET_CURSOR (0x0806)
  yc_h: UInt64 = 0x1A020001_00000001_u64
  mut w_yc = codec.BinWriter.create
  w_yc.write_u64!(yc_h); w_yc.write_i32!(1000156003_i32); w_yc.write_i32!(3_i32); w_yc.write_i32!(1_i32)
  w_yc.write_i32!(0_i32); w_yc.write_i32!(0_i32); w_yc.write_i32!(0_i32); w_yc.write_i32!(0_i32)
  w_yc.write_i32!(0_i32); w_yc.write_i32!(0_i32); w_yc.write_i32!(1_i32); w_yc.write_bool!(false)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_CREATE_SAMPLER_YCBCR, dev_ctx, w_yc.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), 0_i32)
  mut w_dyc = codec.BinWriter.create; w_dyc.write_u64!(yc_h)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_VK_DESTROY_SAMPLER_YCBCR, dev_ctx, w_dyc.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), 0_i32)

  cur_req = present.WsiSetCursorReq.new(
    swapchain_handle: handle.HeliosHandle.null, visible: true,
    width: 2_u16, height: 2_u16, hotspot_x: 0_u16, hotspot_y: 0_u16,
    rgba: Array[UInt8].filled(16_u64, 255_u8)
  )
  mut w_cur = codec.BinWriter.create; _ = cur_req.encode(mut w_cur)
  t.eq!(endian.read_le_i32(call_pkt!(mut vm, op.OP_WSI_SET_CURSOR, dev_ctx, w_cur.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas).reply_payload.as_bytes, 0_u64), 0_i32)

  # 6b. Live OP_VK_GET_FORMAT_PROPS (0x0102) & OP_VK_GET_IMAGE_FORMAT_PROPS (0x0103)
  mut w_fp = codec.BinWriter.create; w_fp.write_i32!(37_i32) # VK_FORMAT_R8G8B8A8_UNORM
  out_fp = call_pkt!(mut vm, op.OP_VK_GET_FORMAT_PROPS, dev_ctx, w_fp.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(out_fp.reply_payload.as_bytes, 0_u64), 0_i32)
  t.eq!(endian.read_le_u64(out_fp.reply_payload.as_bytes, 12_u64) != 0_u64, true)

  mut w_ifp = codec.BinWriter.create
  w_ifp.write_i32!(37_i32); w_ifp.write_u32!(1_u32); w_ifp.write_u32!(0_u32); w_ifp.write_u32!(0x10_u32); w_ifp.write_u32!(0_u32)
  out_ifp = call_pkt!(mut vm, op.OP_VK_GET_IMAGE_FORMAT_PROPS, dev_ctx, w_ifp.to_array.as_bytes, mut auth_mgr, mut vram, mut drr, mut cas)
  t.eq!(endian.read_le_i32(out_ifp.reply_payload.as_bytes, 0_u64), 0_i32)
  t.eq!(endian.read_le_u32(out_ifp.reply_payload.as_bytes, 4_u64) >= 4096_u32, true)

  # 7. Verify live GPU counters recorded shader creation & full teardown -> VRAM == 0!
  gc = vm.gpu_counters
  t.eq!(gc.shaders_created >= 2_u64, true)
  vm.teardown!(mut vram, Some(sb_view))
  t.eq!(vram.total_allocated, 0_u64)
end

def test_hirq_inode_reconnect_detection
  pid_v = os.pid
  p = "/tmp/helios-hirq-inode-test-#{pid_v}.sock"
  _ = fs.remove_file(p)
  _ = fs.write_string(p, "epoch-1")
  ino1 = wddm.stat_path_inode(p)
  assert(ino1 != 0_u64)

  mut lnk = wddm.WddmIrqLink.from_fds(10_i32, 11_i32, 12_i32)
  lnk.sock_inode = ino1
  # Same inode -> no reconnect needed
  assert(!lnk.needs_reconnect!(p, true))

  # Simulate Hyperion VM reboot: unlink old socket, create new socket at same path (new inode!)
  _ = fs.remove_file(p)
  _ = fs.write_string("#{p}.hold", "hold-inode")
  _ = fs.write_string(p, "epoch-2")
  ino2 = wddm.stat_path_inode(p)
  assert(ino2 != 0_u64)
  if ino2 != ino1
    assert(lnk.needs_reconnect!(p, true))
  end

  # Missing socket file also triggers reconnect check
  _ = fs.remove_file(p)
  assert(lnk.needs_reconnect!(p, true))
  _ = fs.remove_file("#{p}.hold")
  # Clear synthetic fds so Drop doesn't close unrelated descriptors
  lnk.kmd_doorbell_efd = -1_i32
  lnk.present_doorbell_efd = -1_i32
  lnk.helios_fence_efd = -1_i32
end

def test_context_reuse_delegated_reclaim_and_soft_reboot_reset
  mut auth_mgr = sa.AuthManager.create("")
  mut vram = ledger.HeliosVramLedger.create(4294967296_u64, 536870912_u64)
  vram.register_vm!(ledger.VmVramPolicy.new(vm_id: "vm-reboot-test", hard_limit_bytes: 1073741824_u64, soft_limit_bytes: 536870912_u64, overcommit_allowed: false))
  mut drr = sched.DrrScheduler.create
  drr.attach_session!("vm-reboot-test")
  mut cas = cache.SpirvCas.create(4194304_u64)

  mut sb_mem = Array[UInt8].filled(4096_u64, 0_u8)
  sb_view = shm_layout.StatusBlockView.from_addr(ffi.ptr_to_u64(sb_mem.as_mut_ptr))

  mut vm = sess.VmSession.create("vm-reboot-test", false, false, false)
  vm.set_shm_hypervisor_bound!(true)
  vm.set_status_block_addr!(sb_view.addr)

  mut w_cc = codec.BinWriter.create
  w_cc.write_str!("dwm.exe"); w_cc.write_u32!(1_u32); w_cc.write_u32!(gpu.VK_API_VERSION_1_3)
  cc_bytes = w_cc.to_array

  # 1. Context slot reuse: 100 sequential create+destroy cycles keep table bounded (<= 2 slots)!
  for _i in 0...100
    r_c = vm.dispatch_packet!(op.OP_CTRL_CREATE_CONTEXT, 0_u64, 3_u64, true, cc_bytes.as_bytes, 1000_u64, 1_u64, mut auth_mgr, mut vram, mut drr, mut cas, Some(sb_view))
    t.eq!(r_c.reply_flags, 0_u16)
    cid = endian.read_le_u64(r_c.reply_payload.as_bytes, 0_u64)
    r_d = vm.dispatch_packet!(op.OP_CTRL_DESTROY_CONTEXT, cid, 3_u64, true, "".as_bytes, 1000_u64, 2_u64, mut auth_mgr, mut vram, mut drr, mut cas, Some(sb_view))
    t.eq!(r_d.reply_flags, 0_u16)
  end
  t.eq!(vm.context_count, 0_u64)
  assert(vm.context_table_len <= 2_u64)
  t.eq!(vm.gpu_counters.active_contexts, 0_u64)
  t.eq!(vm.gpu_counters.max_contexts, sess.MAX_VM_CONTEXTS)

  # 2. >64 concurrent contexts (80 contexts across SHM queues 7 and 8 -> owner_group_id = q + 1 = 8 and 9) succeed cleanly
  og_q0 = sess.shm_queue_to_owner_group(0_u64)
  og_q7 = sess.shm_queue_to_owner_group(7_u64)
  og_q8 = sess.shm_queue_to_owner_group(8_u64)
  for _i in 0...40
    r7 = vm.dispatch_packet!(op.OP_CTRL_CREATE_CONTEXT, 0_u64, og_q7, true, cc_bytes.as_bytes, 1000_u64, 3_u64, mut auth_mgr, mut vram, mut drr, mut cas, Some(sb_view))
    t.eq!(r7.reply_flags, 0_u16)
    r8 = vm.dispatch_packet!(op.OP_CTRL_CREATE_CONTEXT, 0_u64, og_q8, true, cc_bytes.as_bytes, 1000_u64, 4_u64, mut auth_mgr, mut vram, mut drr, mut cas, Some(sb_view))
    t.eq!(r8.reply_flags, 0_u16)
  end
  t.eq!(vm.context_count, 80_u64)
  t.eq!(vm.gpu_counters.active_contexts, 80_u64)

  # 3. Security boundary: unprivileged SHM Queue 8 (owner_group=9) passing payload=7 can ONLY reclaim its OWN Queue 8!
  mut w_q7 = codec.BinWriter.create; w_q7.write_u64!(7_u64)
  r_unpriv = vm.dispatch_packet!(op.OP_CTRL_DESTROY_CONTEXT, sess.RECLAIM_QUEUE_CONTEXT_ID, og_q8, true, w_q7.to_array.as_bytes, 1000_u64, 5_u64, mut auth_mgr, mut vram, mut drr, mut cas, Some(sb_view))
  t.eq!(r_unpriv.reply_flags, 0_u16)
  t.eq!(endian.read_le_u64(r_unpriv.reply_payload.as_bytes, 0_u64), 40_u64)
  t.eq!(vm.context_count, 40_u64) # Queue 7's 40 contexts remained untouched!

  # 4. SHM Queue 0 (Q_KMD, owner_group=1) delegated reclaim of Queue 7 (payload=7 -> owner_group=8) reclaims Queue 7 cleanly!
  r_kmd_q7 = vm.dispatch_packet!(op.OP_CTRL_DESTROY_CONTEXT, sess.RECLAIM_QUEUE_CONTEXT_ID, og_q0, true, w_q7.to_array.as_bytes, 1000_u64, 6_u64, mut auth_mgr, mut vram, mut drr, mut cas, Some(sb_view))
  t.eq!(r_kmd_q7.reply_flags, 0_u16)
  t.eq!(endian.read_le_u64(r_kmd_q7.reply_payload.as_bytes, 0_u64), 40_u64)
  t.eq!(vm.context_count, 0_u64)

  # 5. Fill all 512 contexts -> 513th fails with HandleCapExceeded & increments context_cap_rejections!
  for i in 0...512
    og_id = sess.shm_queue_to_owner_group(((i % 15) + 1).to_u64)
    r_fill = vm.dispatch_packet!(op.OP_CTRL_CREATE_CONTEXT, 0_u64, og_id, true, cc_bytes.as_bytes, 1000_u64, 10_u64, mut auth_mgr, mut vram, mut drr, mut cas, Some(sb_view))
    t.eq!(r_fill.reply_flags, 0_u16)
  end
  t.eq!(vm.context_count, 512_u64)
  r_over = vm.dispatch_packet!(op.OP_CTRL_CREATE_CONTEXT, 0_u64, sess.shm_queue_to_owner_group(12_u64), true, cc_bytes.as_bytes, 1000_u64, 11_u64, mut auth_mgr, mut vram, mut drr, mut cas, Some(sb_view))
  t.eq!(r_over.reply_flags, op.FLAG_ERROR)
  t.eq!(vm.gpu_counters.context_cap_rejections, 1_u64)

  # Also allocate a WDDM shared standard surface + advance CL3 fence before simulating guest soft reboot
  mut w_surf = codec.BinWriter.create
  w_surf.write_u32!(1920_u32); w_surf.write_u32!(1080_u32); w_surf.write_i32!(44_i32); w_surf.write_u32!(0_u32)
  r_surf = vm.dispatch_packet!(op.OP_WDDM_CREATE_STANDARD_SURFACE, 0_u64, og_q0, true, w_surf.to_array.as_bytes, 1000_u64, 12_u64, mut auth_mgr, mut vram, mut drr, mut cas, Some(sb_view))
  t.eq!(endian.read_le_i32(r_surf.reply_payload.as_bytes, 0_u64), 0_i32)
  mut w_sf = codec.BinWriter.create; w_sf.write_u32!(0_u32); w_sf.write_u16!(320_u16); w_sf.write_u16!(0_u16); w_sf.write_u64!(99_u64)
  _ = vm.dispatch_packet!(op.OP_WDDM_SIGNAL_FENCE, 0_u64, og_q0, true, w_sf.to_array.as_bytes, 1000_u64, 13_u64, mut auth_mgr, mut vram, mut drr, mut cas, Some(sb_view))
  t.eq!(sb_view.load_kmd_fence_completed, 99_u64)

  # 6. Guest soft reboot: Q0 (owner_group=1) sends RECLAIM_ALL_VM_QUEUES_ID -> reclaims ALL 512 contexts, shared surfaces, VRAM & fences!
  mut w_all = codec.BinWriter.create; w_all.write_u64!(sess.RECLAIM_ALL_VM_QUEUES_ID)
  r_rst = vm.dispatch_packet!(op.OP_CTRL_DESTROY_CONTEXT, sess.RECLAIM_QUEUE_CONTEXT_ID, og_q0, true, w_all.to_array.as_bytes, 1000_u64, 14_u64, mut auth_mgr, mut vram, mut drr, mut cas, Some(sb_view))
  t.eq!(r_rst.reply_flags, 0_u16)
  t.eq!(endian.read_le_u64(r_rst.reply_payload.as_bytes, 0_u64), 512_u64)
  t.eq!(vm.context_count, 0_u64)
  t.eq!(vm.context_table_len, 0_u64)
  t.eq!(vram.total_allocated, 0_u64)
  t.eq!(sb_view.load_kmd_fence_completed, 0_u64)
  assert(vm.take_boot_reset_occurred!)
  assert(!vm.take_boot_reset_occurred!)

  # Fresh post-reboot DWM context succeeds immediately!
  r_post = vm.dispatch_packet!(op.OP_CTRL_CREATE_CONTEXT, 0_u64, 1_u64, true, cc_bytes.as_bytes, 1000_u64, 15_u64, mut auth_mgr, mut vram, mut drr, mut cas, Some(sb_view))
  t.eq!(r_post.reply_flags, 0_u16)
  t.eq!(vm.context_count, 1_u64)

  vm.teardown!(mut vram, Some(sb_view))
  t.eq!(vram.total_allocated, 0_u64)
end

def main
  test_verified_shared_refcount_and_hirq_kernels
  test_control_api_wddm_mode_and_irq_sock_path
  test_wddm_shared_resources_cas_ycbcr_cursor_live
  test_hirq_inode_reconnect_detection
  test_context_reuse_delegated_reclaim_and_soft_reboot_reset
  puts "wddm_host_test: ALL PASS"
end

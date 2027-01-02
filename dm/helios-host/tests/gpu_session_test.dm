# Helios Host Tests — Multi-Vendor GPU Backend (`helios-ops` Invariants + Live Probe) & VmSession Dispatch

module HeliosHostGpuSessionTest

import std.test as t
import config as cfg
import gpu_backend as gpu
import session as sess
import vram_ledger as ledger
import scheduler as sched
import cache as cache
import vk_replay as vkr
import vk_dxvk_ffi as dffi
import helios_proto.opcodes as op
import helios_proto.handle as handle
import helios_proto.codec as codec
import helios_proto.auth as auth
import helios_proto.events as events
import helios_proto.present as present
import helios_proto.cmd_stream as cmd_stream

def make_valid_spirv -> Array[UInt8]
  mut w = codec.BinWriter.create
  w.write_u32!(cache.SPIRV_MAGIC)
  w.write_u32!(0x0001_0500_u32)
  w.write_u32!(0_u32)
  w.write_u32!(2_u32)
  w.write_u32!(0_u32)
  w.write_u32!(0x0001_0000_u32)
  w.to_array
end

def test_gpu_backend_invariants_and_live_probe
  # `helios-ops` buffer usage sanitization
  all_bits: UInt32 = 0x0002_0203_u32 # TRANSFER_SRC|DST + CONDITIONAL_RENDERING + BDA
  t.eq!(gpu.sanitize_buffer_usage(all_bits, false, false), 0x0000_0003_u32)
  t.eq!(gpu.sanitize_buffer_usage(all_bits, true, false),  0x0000_0203_u32)
  t.eq!(gpu.sanitize_buffer_usage(all_bits, false, true),  0x0002_0003_u32)
  t.eq!(gpu.sanitize_buffer_usage(all_bits, true, true),   all_bits)

  # Timestamp query gating (NEVER pure TRANSFER queues)
  assert(gpu.queue_supports_timestamps?(gpu.VK_QUEUE_GRAPHICS_BIT, 64_u32))
  assert(gpu.queue_supports_timestamps?(gpu.VK_QUEUE_COMPUTE_BIT, 64_u32))
  assert(!gpu.queue_supports_timestamps?(gpu.VK_QUEUE_TRANSFER_BIT, 64_u32))
  assert(!gpu.queue_supports_timestamps?(gpu.VK_QUEUE_GRAPHICS_BIT, 0_u32))

  # Zero-init fallback HOST_VISIBLE policy
  assert(gpu.memory_requires_zero_init?(true, false))
  assert(!gpu.memory_requires_zero_init?(true, true))
  assert(!gpu.memory_requires_zero_init?(false, false))

  # Safe VK_EXT_device_fault count clamping
  t.eq!(gpu.clamp_device_fault_count(12_u32), 12_u32)
  t.eq!(gpu.clamp_device_fault_count(999999_u32), 4096_u32)

  # Headless host extension filter MUST block VK_KHR_swapchain & mutable_format
  assert(gpu.is_forbidden_headless_extension?("VK_KHR_swapchain"))
  assert(gpu.is_forbidden_headless_extension?("VK_KHR_swapchain_mutable_format"))
  assert(!gpu.is_forbidden_headless_extension?("VK_KHR_external_memory_fd"))

  mut avail = Array[String].new
  avail.push!("VK_KHR_swapchain")
  avail.push!("VK_KHR_swapchain_mutable_format")
  avail.push!("VK_KHR_buffer_device_address")
  avail.push!("VK_KHR_external_memory_fd")
  avail.push!("VK_KHR_timeline_semaphore")

  mut req = Array[String].new
  req.push!("VK_KHR_swapchain")
  req.push!("VK_KHR_swapchain_mutable_format")
  req.push!("VK_KHR_buffer_device_address")
  req.push!("VK_KHR_external_memory_fd")
  req.push!("VK_KHR_external_memory_fd") # duplicate

  filtered_no_bda = gpu.filter_host_device_extensions(avail, req, false)
  t.eq!(filtered_no_bda.size, 1_u64)
  ext0 = filtered_no_bda[0].clone
  t.eq!(ext0, "VK_KHR_external_memory_fd")

  filtered_with_bda = gpu.filter_host_device_extensions(avail, req, true)
  t.eq!(filtered_with_bda.size, 2_u64)

  # Multi-vendor selection ranking: discrete AMD (24G) > integrated Intel (8G) > llvmpipe CPU (64G)
  z_uuid: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  mut mock_gpus = Array[gpu.HostGpuInfo].new
  mock_gpus.push!(gpu.HostGpuInfo.new(
    index: 0_u32, name: "llvmpipe", vendor: cfg.GpuVendor::Cpu, vendor_id: cfg.VENDOR_ID_MESA_CPU,
    device_id: 0_u32, device_type: gpu.VK_PHYSICAL_DEVICE_TYPE_CPU, api_version: gpu.VK_API_VERSION_1_3,
    driver_version: 1_u32, vram_total_bytes: 68719476736_u64, pipeline_cache_uuid: z_uuid,
    has_graphics_queue: true, has_compute_queue: true, has_timestamps: true,
    supports_external_memory_host: true, supports_robustness2: true, supports_device_fault: false,
    cuda_available: false
  ))
  mock_gpus.push!(gpu.HostGpuInfo.new(
    index: 1_u32, name: "Intel Arc iGPU", vendor: cfg.GpuVendor::Intel, vendor_id: cfg.VENDOR_ID_INTEL,
    device_id: 1_u32, device_type: gpu.VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU, api_version: gpu.VK_API_VERSION_1_3,
    driver_version: 1_u32, vram_total_bytes: 8589934592_u64, pipeline_cache_uuid: z_uuid,
    has_graphics_queue: true, has_compute_queue: true, has_timestamps: true,
    supports_external_memory_host: true, supports_robustness2: true, supports_device_fault: false,
    cuda_available: false
  ))
  mock_gpus.push!(gpu.HostGpuInfo.new(
    index: 2_u32, name: "AMD Radeon PRO W7900", vendor: cfg.GpuVendor::Amd, vendor_id: cfg.VENDOR_ID_AMD,
    device_id: 2_u32, device_type: gpu.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, api_version: gpu.VK_API_VERSION_1_3,
    driver_version: 1_u32, vram_total_bytes: 48000000000_u64, pipeline_cache_uuid: z_uuid,
    has_graphics_queue: true, has_compute_queue: true, has_timestamps: true,
    supports_external_memory_host: true, supports_robustness2: true, supports_device_fault: true,
    cuda_available: false
  ))
  best0 = match gpu.select_best_gpu_index(mock_gpus, None)
    when Some(i) then i
    when None    then 99_u32
  end
  best1 = match gpu.select_best_gpu_index(mock_gpus, Some(1_u32))
    when Some(i) then i
    when None    then 99_u32
  end
  t.eq!(best0, 2_u32)
  t.eq!(best1, 1_u32)
  t.eq!(gpu.format_vk_version(gpu.VK_API_VERSION_1_3), "1.3.0")
  t.eq!(gpu.gpu_device_type_name(gpu.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU), "discrete")

  # Live host probe (Vulkan + dynamic dlopen CUDA)
  live_gpus = gpu.probe_host_gpus
  assert(live_gpus.size >= 1_u64)
  _ = gpu.probe_cuda_driver
end

def test_auth_manager_and_session_dispatch
  secret = "super-secret-helios-key-2026"
  mut auth_mgr = sess.AuthManager.create(secret)
  assert(auth_mgr.requires_auth?)

  now_s: UInt64 = 1700000000_u64
  exp_s: UInt64 = now_s + 300_u64
  ticket = auth.sign_auth_ticket(secret.as_bytes, "vm-e2e", "jti-001", exp_s)

  # Viewer client MUST be rejected
  viewer_req = auth.AuthHelloReq.new(
    client_kind: auth.ClientKind::Viewer,
    protocol_version: op.HELIOS_PROTO_VERSION,
    vm_id: "vm-e2e", jti: "jti-001", expires_unix_s: exp_s,
    ticket_hmac_hex: ticket.clone, requested_features: sess.HOST_ADVERTISED_FEATURES
  )
  match auth_mgr.verify_hello!(viewer_req, None, now_s, false)
    when sess.AuthVerdict::Rejected(code, _)
      match code
        when op.HeliosErrorCode::ViewerClientRejected then ()
        when _ then assert(false)
      end
    when _ then assert(false)
  end

  # Valid GPU guest hello succeeds once, replay fails!
  mut vram = ledger.HeliosVramLedger.create(10000_u64, 1000_u64)
  vram.register_vm!(ledger.VmVramPolicy.new(vm_id: "vm-e2e", hard_limit_bytes: 2000_u64, soft_limit_bytes: 1000_u64, overcommit_allowed: false))
  mut drr = sched.DrrScheduler.create
  mut cas = cache.SpirvCas.create(1048576_u64)
  mut s = sess.VmSession.create("vm-e2e", false, true, true)

  # Unauthenticated PING rejected
  unauth_out = s.dispatch_packet!(op.OP_CTRL_PING, 0_u64, 1_u64, false, "hi".as_bytes, now_s, 100_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  t.eq!(unauth_out.reply_flags, op.FLAG_ERROR)

  # Authenticate via OP_CTRL_AUTH_HELLO
  hello_req = auth.AuthHelloReq.new(
    client_kind: auth.ClientKind::GpuGuest,
    protocol_version: op.HELIOS_PROTO_VERSION,
    vm_id: "vm-e2e", jti: "jti-001", expires_unix_s: exp_s,
    ticket_hmac_hex: ticket.clone, requested_features: sess.HOST_ADVERTISED_FEATURES
  )
  mut hw = codec.BinWriter.create
  _ = hello_req.encode(mut hw)
  auth_out = s.dispatch_packet!(op.OP_CTRL_AUTH_HELLO, 0_u64, 1_u64, false, hw.as_bytes, now_s, 100_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  t.eq!(auth_out.reply_flags, 0_u16)
  assert(s.is_authenticated?)
  t.eq!(auth_mgr.tracked_jti_count, 1_u64)

  # Replay with same jti rejected!
  replay_out = s.dispatch_packet!(op.OP_CTRL_AUTH_HELLO, 0_u64, 1_u64, false, hw.as_bytes, now_s, 100_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  t.eq!(replay_out.reply_flags, op.FLAG_ERROR)

  # PING echo
  ping_out = s.dispatch_packet!(op.OP_CTRL_PING, 0_u64, 1_u64, true, "helios".as_bytes, now_s, 200_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  t.eq!(ping_out.reply_flags, 0_u16)
  t.eq!(ping_out.reply_payload.size, 6_u64)

  # OP_CTRL_SHUTDOWN forbidden on shared SHM queue!
  shut_shm = s.dispatch_packet!(op.OP_CTRL_SHUTDOWN, 0_u64, 1_u64, true, "".as_bytes, now_s, 250_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  t.eq!(shut_shm.reply_flags, op.FLAG_ERROR)
  assert(!s.shutdown_requested?)

  # Create Vulkan context
  mut cw = codec.BinWriter.create
  cc_req = auth.CreateContextReq.new(app_name: "vkcube", api_version: gpu.VK_API_VERSION_1_3)
  _ = cc_req.encode(mut cw)
  ctx_out = s.dispatch_packet!(op.OP_CTRL_CREATE_CONTEXT, 0_u64, 10_u64, true, cw.as_bytes, now_s, 300_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  t.eq!(ctx_out.reply_flags, 0_u16)
  mut cr = codec.BinReader.from_bytes(ctx_out.reply_payload.as_bytes)
  ctx_id = match cr.read_u64!
    when Ok(v) then v
    when Err(_) then 0_u64
  end
  t.eq!(ctx_id, 1_u64)

  # Cross-owner access denied!
  mut bw = codec.BinWriter.create
  bw.write_u64!(4096_u64)
  bw.write_u32!(0x0002_0203_u32)
  bw.write_u32!(0_u32)
  cross_out = s.dispatch_packet!(op.OP_VK_CREATE_BUFFER, ctx_id, 99_u64, true, bw.as_bytes, now_s, 310_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  t.eq!(cross_out.reply_flags, op.FLAG_ERROR)

  # Valid buffer creation sanitizes CONDITIONAL_RENDERING + BDA bits
  buf_out = s.dispatch_packet!(op.OP_VK_CREATE_BUFFER, ctx_id, 10_u64, true, bw.as_bytes, now_s, 320_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  t.eq!(buf_out.reply_flags, 0_u16)
  mut br = codec.BinReader.from_bytes(buf_out.reply_payload.as_bytes)
  buf_h = match br.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  buf_usage = match br.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  t.eq!(buf_usage, 0x0000_0003_u32)

  # Allocate DEVICE_LOCAL memory -> triggers Elevated pressure at 1200/2000 (>= 1000 soft)
  mut mw = codec.BinWriter.create
  mw.write_u64!(1200_u64)
  mw.write_u32!(gpu.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | gpu.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
  mem_out = s.dispatch_packet!(op.OP_VK_ALLOCATE_MEMORY, ctx_id, 10_u64, true, mw.as_bytes, now_s, 330_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  t.eq!(mem_out.reply_flags, 0_u16)
  assert(mem_out.async_event.some?)

  # Shader module validation
  mut sw = codec.BinWriter.create
  spv = make_valid_spirv
  _ = sw.write_bytes!(spv.as_bytes)
  sh_out = s.dispatch_packet!(op.OP_VK_CREATE_SHADER_MODULE, ctx_id, 10_u64, true, sw.as_bytes, now_s, 340_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  t.eq!(sh_out.reply_flags, 0_u16)

  # HCMD command stream submit + DRR admission
  mut hcmd = cmd_stream.CmdStreamWriter.create(0_u16)
  hcmd.push_draw!(0_u16, cmd_stream.CmdDrawArgs.new(vertex_count: 3_u32, instance_count: 1_u32, first_vertex: 0_u32, first_instance: 0_u32))
  hcmd_bytes = hcmd.finish!
  sub_out = s.dispatch_packet!(op.OP_VK_QUEUE_SUBMIT2, ctx_id, 10_u64, true, hcmd_bytes, now_s, 350_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  t.eq!(sub_out.reply_flags, 0_u16)

  # WSI Swapchain create -> present -> destroy
  mut wsc = codec.BinWriter.create
  mut imgs = Array[handle.HeliosHandle].new
  imgs.push!(handle.HeliosHandle.null)
  sc_req = present.WsiCreateSwapchainReq.new(
    swapchain_handle: handle.HeliosHandle.null,
    old_swapchain: handle.HeliosHandle.null,
    image_handles: take imgs,
    width: 640_u32, height: 480_u32, vk_format: 44_i32, image_usage: 16_u32,
    present_mode_vk: 2_i32, helios_present_mode: present.PresentMode::DirectZeroCopy,
    view_formats: Array[Int32].new, allow_direct_export: true
  )
  _ = sc_req.encode(mut wsc)
  sc_out = s.dispatch_packet!(op.OP_WSI_CREATE_SWAPCHAIN, ctx_id, 10_u64, true, wsc.as_bytes, now_s, 360_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  t.eq!(sc_out.reply_flags, 0_u16)

  # CUDA proxy shares the same HeliosVramLedger! Create live CUDA context -> 500B alloc (1200 + 500 = 1700 <= 2000; +400 -> OOM!)
  mut cc_cu = codec.BinWriter.create
  cc_cu.write_i32!(0_i32)
  cc_cu.write_u32!(0_u32)
  ctx_cu_out = s.dispatch_packet!(op.OP_CUDA_CTX_CREATE, 0_u64, 10_u64, true, cc_cu.as_bytes, now_s, 365_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  mut ccr = codec.BinReader.from_bytes(ctx_cu_out.reply_payload.as_bytes)
  cc_tag = match ccr.read_u8! when Ok(v) then v when Err(_) then 255_u8 end
  cc_res = match ccr.read_u32! when Ok(v) then v when Err(_) then 999_u32 end
  cu_ctx = match ccr.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  t.eq!(cc_tag, 2_u8) # CUDA_RESP_TAG_U64
  if cc_res == gpu.CUDA_SUCCESS
    assert(cu_ctx > 0_u64)
    mut cuw = codec.BinWriter.create
    cuw.write_u64!(cu_ctx)
    cuw.write_u64!(500_u64)
    cu_out = s.dispatch_packet!(op.OP_CUDA_MEM_ALLOC, 0_u64, 10_u64, true, cuw.as_bytes, now_s, 370_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
    mut cur = codec.BinReader.from_bytes(cu_out.reply_payload.as_bytes)
    cu_tag = match cur.read_u8! when Ok(v) then v when Err(_) then 255_u8 end
    cu_res = match cur.read_u32! when Ok(v) then v when Err(_) then 999_u32 end
    cu_ptr = match cur.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    t.eq!(cu_tag, 2_u8)
    t.eq!(cu_res, gpu.CUDA_SUCCESS)
    assert(cu_ptr > 0_u64)
    t.eq!(vram.total_allocated, 1700_u64)

    # Free CUDA alloc
    mut cfw = codec.BinWriter.create
    cfw.write_u64!(cu_ctx)
    cfw.write_u64!(cu_ptr)
    cf_out = s.dispatch_packet!(op.OP_CUDA_MEM_FREE, 0_u64, 10_u64, true, cfw.as_bytes, now_s, 380_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
    mut cfr = codec.BinReader.from_bytes(cf_out.reply_payload.as_bytes)
    t.eq!(match cfr.read_u8! when Ok(v) then v when Err(_) then 255_u8 end, 0_u8)
    t.eq!(match cfr.read_u32! when Ok(v) then v when Err(_) then 999_u32 end, gpu.CUDA_SUCCESS)
    t.eq!(vram.total_allocated, 1200_u64)
  end

  # Destroy buffer, reclaim owner group (frees remaining 1200 VRAM + live CUDA context!)
  mut dbw = codec.BinWriter.create
  dbw.write_u64!(buf_h)
  _ = s.dispatch_packet!(op.OP_VK_DESTROY_BUFFER, ctx_id, 10_u64, true, dbw.as_bytes, now_s, 390_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  _ = s.dispatch_packet!(op.OP_CTRL_DESTROY_CONTEXT, sess.RECLAIM_QUEUE_CONTEXT_ID, 10_u64, true, "".as_bytes, now_s, 400_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  t.eq!(vram.total_allocated, 0_u64)
  t.eq!(s.context_count, 0_u64)
  s.teardown!(mut vram, None)

  # Direct coverage for bundled `HostServices` + `dispatch_with_services!`
  mut svc = sess.HostServices.create("", 4096_u64, 512_u64)
  mut s2 = sess.VmSession.create("vm-svc", true, true, false)
  s2.set_shm_hypervisor_bound!(true)
  svc_ping = s2.dispatch_with_services!(op.OP_CTRL_PING, 0_u64, 1_u64, true, "svc-ok".as_bytes, now_s, 410_u64, mut svc, None)
  t.eq!(svc_ping.reply_flags, 0_u16)
  t.eq!(svc_ping.reply_payload.size, 6_u64)
end

def test_audit_regression_fixes!
  # 1. VkHandleMap backward-shift deletion prevents tombstone leaks and preserves colliding probe chains
  mut hm = vkr.VkHandleMap.create
  for i in 1_u64...512_u64
    hm.put!(i, i * 10_u64)
  end
  for i in 1_u64...512_u64
    t.eq!(hm.get(i), i * 10_u64)
  end
  for i in 1_u64...256_u64
    t.eq!(hm.remove_val!(i), i * 10_u64)
  end
  for i in 256_u64...512_u64
    t.eq!(hm.get(i), i * 10_u64)
  end
  for i in 256_u64...512_u64
    t.eq!(hm.remove_val!(i), i * 10_u64)
  end
  t.eq!(hm.count, 0_u64)

  # 2. Khronos sType constant for VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_STREAM_CREATE_INFO_EXT
  t.eq!(dffi.STYPE_PIPELINE_RAST_STATE_STREAM_EXT, 1000028002_u32)

  # 3. SPIR-V OpCapability PhysicalStorageBufferAddresses (5347) detection & multi-tenant !bda_allowed rejection
  mut bda_spv_w = codec.BinWriter.create
  bda_spv_w.write_u32!(cache.SPIRV_MAGIC)
  bda_spv_w.write_u32!(0x0001_0500_u32)
  bda_spv_w.write_u32!(0_u32)
  bda_spv_w.write_u32!(4_u32)
  bda_spv_w.write_u32!(0_u32)
  bda_spv_w.write_u32!((2_u32 << 16_u32) | 17_u32) # OpCapability (2 words)
  bda_spv_w.write_u32!(5347_u32)                    # PhysicalStorageBufferAddresses
  bda_spv_bytes = bda_spv_w.to_array
  mut bda_words = Array[UInt32].new
  bda_words.push!(cache.SPIRV_MAGIC); bda_words.push!(0x0001_0500_u32); bda_words.push!(0_u32); bda_words.push!(4_u32); bda_words.push!(0_u32)
  bda_words.push!((2_u32 << 16_u32) | 17_u32); bda_words.push!(5347_u32)
  mut ok_words = Array[UInt32].new
  ok_words.push!(cache.SPIRV_MAGIC); ok_words.push!(0x0001_0500_u32); ok_words.push!(0_u32); ok_words.push!(2_u32); ok_words.push!(0_u32)
  ok_words.push!(0x0001_0000_u32)
  assert(cache.spirv_uses_physical_storage_buffer?(bda_words))
  assert(!cache.spirv_uses_physical_storage_buffer?(ok_words))

  mut auth_mgr = sess.AuthManager.create("tok-reg")
  mut vram = ledger.HeliosVramLedger.create(1024_u64 * 1024_u64, 16_u64)
  mut drr = sched.DrrScheduler.create
  mut cas = cache.SpirvCas.create(8_u64)
  # Multi-tenant session with bda_allowed = false
  mut s = sess.VmSession.create("vm-bda-deny", false, true, false)
  s.set_shm_hypervisor_bound!(true)
  mut ccw = codec.BinWriter.create
  auth.CreateContextReq.new(app_name: "test", api_version: gpu.VK_API_VERSION_1_3).encode(mut ccw)
  cc_out = s.dispatch_packet!(op.OP_CTRL_CREATE_CONTEXT, 0_u64, 2_u64, true, ccw.as_bytes, 1000_u64, 1_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  mut ccr = codec.BinReader.from_bytes(cc_out.reply_payload.as_bytes)
  cid = match ccr.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  assert(cid > 0_u64)

  mut shw = codec.BinWriter.create
  shw.write_u64!(0x1234_u64) # shader handle
  shw.write_u32!(bda_spv_bytes.size.to_u32)
  shw.write_bytes!(bda_spv_bytes.as_bytes)
  sh_out = s.dispatch_packet!(op.OP_VK_CREATE_SHADER_MODULE, cid, 2_u64, true, shw.as_bytes, 1000_u64, 2_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  assert((sh_out.reply_flags & op.FLAG_ERROR) != 0_u16)

  # 4. KMD Q0 OP_WSI_SET_CURSOR (context_id == 0, 20-byte [surf_id:u64, x:u32, y:u32, flags:u32]) succeeds cleanly
  mut kmd_cur = codec.BinWriter.create
  kmd_cur.write_u64!(present.WDDM_DESKTOP_SURFACE_ID)
  kmd_cur.write_u32!(640_u32)
  kmd_cur.write_u32!(360_u32)
  kmd_cur.write_u32!(1_u32)
  kc_out = s.dispatch_packet!(op.OP_WSI_SET_CURSOR, 0_u64, 1_u64, true, kmd_cur.as_bytes, 1000_u64, 3_u64, mut auth_mgr, mut vram, mut drr, mut cas, None)
  t.eq!(kc_out.reply_flags, 0_u16)
  mut kcr = codec.BinReader.from_bytes(kc_out.reply_payload.as_bytes)
  t.eq!(match kcr.read_i32! when Ok(v) then v when Err(_) then -1_i32 end, gpu.VK_SUCCESS)

  s.teardown!(mut vram, None)
end

def main -> Int32
  test_gpu_backend_invariants_and_live_probe
  test_auth_manager_and_session_dispatch
  test_audit_regression_fixes!
  0_i32
end

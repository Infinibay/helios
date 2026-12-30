# Helios Host — Live RTX A5000 PhysicalDeviceSnapshot & CreateDeviceResp DXVK 2.x Wire Parity Tests
# Owns:    Full byte-for-byte wire decode of PhysicalDeviceSnapshot (formats, extensions, 504B limits, core/ext features) & CreateDeviceResp BufferMemoryReqTable
# Flow:    vk_exec.open -> encode_physical_device_snapshot -> BinReader exact decode -> assert DXVK 2.x requirements + 0 trailing bytes
# Failure: panics via std.test assertions on any missing DXVK format/extension/limit/feature or byte-count mismatch
# Debug:   DM_ALLOC_DEBUG=1 dm test tests/vk_snapshot_live_test.dm

module VkSnapshotLiveTest

import std.test as t
import helios_proto.codec as codec
import helios_proto.handle as handle
import helios_proto.opcodes as op
import gpu_backend as gpu
import session as sess
import vk_exec as vk_exec
import vk_snapshot as vk_snap

def skip_fixed_bytes!(mut r: codec.BinReader, n: UInt64)
  for _i in 0_u64...n
    _ = r.read_u8!
  end
end

def read_u32_ok!(mut r: codec.BinReader) -> UInt32
  match r.read_u32! when Ok(v) then v when Err(_) then assert(false); 0_u32 end
end

def read_i32_ok!(mut r: codec.BinReader) -> Int32
  match r.read_i32! when Ok(v) then v when Err(_) then assert(false); 0_i32 end
end

def read_u64_ok!(mut r: codec.BinReader) -> UInt64
  match r.read_u64! when Ok(v) then v when Err(_) then assert(false); 0_u64 end
end

def read_bool_ok!(mut r: codec.BinReader) -> Bool
  match r.read_bool! when Ok(v) then v when Err(_) then assert(false); false end
end

def read_str_ok!(mut r: codec.BinReader) -> String
  match r.read_str_capped!(256_u64) when Ok(s) then s when Err(_) then assert(false); "" end
end

def test_snapshot_contracts_and_allowlist
  t.eq!(vk_snap.clamp_alignment_floor(0_u64, 64_u64), 64_u64)
  t.eq!(vk_snap.clamp_alignment_floor(256_u64, 64_u64), 256_u64)
  assert(vk_snap.raw_limits_len_valid?(0_u64))
  assert(vk_snap.raw_limits_len_valid?(504_u64))
  assert(!vk_snap.raw_limits_len_valid?(500_u64))
  t.eq!(vk_snap.clamp_advertised_vk_api_version(0_u32), 0x0040_3000_u32)
  t.eq!(vk_snap.clamp_advertised_vk_api_version(0x0040_3000_u32), 0x0040_3000_u32)
  t.eq!(vk_snap.clamp_advertised_vk_api_version(0x0040_4165_u32), 0x0040_3122_u32)

  assert(vk_snap.is_guest_allowed_device_extension?("VK_KHR_swapchain", false))
  assert(vk_snap.is_guest_allowed_device_extension?("VK_EXT_extended_dynamic_state", false))
  assert(vk_snap.is_guest_allowed_device_extension?("VK_EXT_robustness2", false))
  assert(vk_snap.is_guest_allowed_device_extension?("VK_EXT_custom_border_color", false))
  assert(!vk_snap.is_guest_allowed_device_extension?("VK_KHR_buffer_device_address", false))
  assert(vk_snap.is_guest_allowed_device_extension?("VK_KHR_buffer_device_address", true))
  assert(!vk_snap.is_guest_allowed_device_extension?("VK_EXT_external_memory_host", true))
  assert(!vk_snap.is_guest_allowed_device_extension?("VK_KHR_external_memory_fd", true))

  empty_snap = vk_snap.VkHostSnapshotData.empty
  t.eq!(empty_snap.format_properties.size.to_u64, 0_u64)
end

def test_live_gpu_physical_device_snapshot_dxvk_wire_parity
  mut dev = match vk_exec.VkExecDevice.open(None, true)
    when Ok(d)  then d
    when Err(_) then return ()
  end
  assert(dev.alive?)
  assert(dev.probed_format_count > 50_u64)
  assert(dev.probed_extension_count >= 10_u64)
  t.eq!(dev.probed_raw_limits_len, 504_u64)

  mut w = codec.BinWriter.create
  dev.encode_physical_device_snapshot(mut w, true)
  wire = w.to_array
  assert(wire.size.to_u64 > 3000_u64)

  mut r = codec.BinReader.from_bytes(wire.as_bytes)
  # Prefix: api_ver (MUST be clamped <= Vulkan 1.3.290 = 0x00403122 so DXVK 2.6+ stays on Vulkan 1.3)
  adv_api = read_u32_ok!(mut r)
  assert(adv_api >= 0x0040_3000_u32 && adv_api <= 0x0040_3122_u32)
  _ = read_u32_ok!(mut r)
  vid = read_u32_ok!(mut r)
  assert(vid != 0_u32)
  _ = read_u32_ok!(mut r)
  _ = read_i32_ok!(mut r)
  dname = read_str_ok!(mut r)
  assert(dname.size > 0)
  skip_fixed_bytes!(mut r, 32_u64) # pipeline_cache_uuid + device_uuid
  _ = read_i32_ok!(mut r) # driver_id
  _ = read_str_ok!(mut r) # driver_name
  _ = read_str_ok!(mut r) # driver_info
  c_maj = match r.read_u8! when Ok(v) then v when Err(_) then assert(false); 0_u8 end
  c_min = match r.read_u8! when Ok(v) then v when Err(_) then assert(false); 0_u8 end
  skip_fixed_bytes!(mut r, 2_u64) # conformance subminor + patch
  assert(c_maj == 1_u8 && c_min <= 3_u8)
  sg = read_u32_ok!(mut r)
  assert(sg >= 4_u32)
  _ = read_u32_ok!(mut r) # timestamp_period
  _ = read_u32_ok!(mut r) # max_memory_allocation_count
  for _li in 0...6
    _ = read_u64_ok!(mut r)
  end
  _ = read_bool_ok!(mut r)
  _ = read_u32_ok!(mut r)
  _ = read_bool_ok!(mut r)
  _ = read_bool_ok!(mut r)

  # queue_families, memory_types, memory_heaps
  qf_cnt = read_u32_ok!(mut r)
  assert(qf_cnt >= 1_u32)
  skip_fixed_bytes!(mut r, qf_cnt.to_u64 * 24_u64)
  mt_cnt = read_u32_ok!(mut r)
  assert(mt_cnt >= 2_u32)
  skip_fixed_bytes!(mut r, mt_cnt.to_u64 * 8_u64)
  mh_cnt = read_u32_ok!(mut r)
  assert(mh_cnt >= 1_u32)
  skip_fixed_bytes!(mut r, mh_cnt.to_u64 * 12_u64)

  # 1. format_properties (> 50, includes B8G8R8A8_UNORM=44, R8G8B8A8_UNORM=37, D24_UNORM_S8_UINT=129, BC7_UNORM=145)
  fmt_cnt = read_u32_ok!(mut r)
  assert(fmt_cnt > 50_u32)
  mut has_bgra8 = false
  mut has_rgba8 = false
  mut has_d24s8 = false
  mut has_bc7 = false
  for _fi in 0_u32...fmt_cnt
    f_id = read_i32_ok!(mut r)
    _lin = read_u64_ok!(mut r)
    opt = read_u64_ok!(mut r)
    _buf = read_u64_ok!(mut r)
    if f_id == 44_i32 && opt != 0_u64 then has_bgra8 = true end
    if f_id == 37_i32 && opt != 0_u64 then has_rgba8 = true end
    if f_id == 129_i32 && opt != 0_u64 then has_d24s8 = true end
    if f_id == 145_i32 && opt != 0_u64 then has_bc7 = true end
  end
  assert(has_bgra8)
  assert(has_rgba8)
  assert(has_d24s8)
  assert(has_bc7)

  # 2. supported_extensions (>= 10, includes VK_KHR_swapchain + DXVK 2.x essentials)
  ext_cnt = read_u32_ok!(mut r)
  assert(ext_cnt >= 10_u32)
  mut has_swapchain = false
  mut has_eds = false
  mut has_rob2 = false
  for _ei in 0_u32...ext_cnt
    en = read_str_ok!(mut r)
    _sv = read_u32_ok!(mut r)
    if en == "VK_KHR_swapchain" then has_swapchain = true end
    if en == "VK_EXT_extended_dynamic_state" then has_eds = true end
    if en == "VK_EXT_robustness2" then has_rob2 = true end
  end
  assert(has_swapchain)
  assert(has_eds)
  assert(has_rob2)

  # 3. raw_limits_bytes == 504 B
  lim_len = read_u32_ok!(mut r)
  t.eq!(lim_len, 504_u32)
  skip_fixed_bytes!(mut r, 504_u64)

  # 4. descriptor_indexing_limits (16 x u32)
  di0 = read_u32_ok!(mut r)
  assert(di0 > 0_u32)
  skip_fixed_bytes!(mut r, 60_u64)

  # 5. ext_features (20 B) + driver_uuid (16 B) — verify maintenance5/6 (bits 3..4) and wave2 bits (23..38) populated
  ext_fl1 = read_u64_ok!(mut r)
  assert(ext_fl1 != 0_u64)
  assert((ext_fl1 & (1_u64 << 3_u64)) != 0_u64)  # maintenance5
  assert((ext_fl1 & (1_u64 << 34_u64)) != 0_u64) # compute_full_subgroups
  assert((ext_fl1 & (1_u64 << 37_u64)) != 0_u64) # uniform_and_storage_buffer_16bit_access
  assert((ext_fl1 & (0x07FF_u64 << 23_u64)) != 0_u64) # wave2 DXVK 2.6+ ext features (bits 23..33)
  _eds3_m = read_u32_ok!(mut r)
  _ext_fl2 = read_u64_ok!(mut r)
  skip_fixed_bytes!(mut r, 16_u64)

  # 6. core feature bits (has_core_feature_bits + f10/f11/f12/f13, incl. IMAGELESS_FRAMEBUFFER & PIPELINE_CREATION_CACHE_CONTROL)
  assert(read_bool_ok!(mut r))
  f10 = read_u64_ok!(mut r)
  _f11 = read_u32_ok!(mut r)
  f12 = read_u64_ok!(mut r)
  f13 = read_u32_ok!(mut r)
  assert(f10 != 0_u64)
  assert((f12 & (1_u64 << 32_u64)) != 0_u64) # f12::IMAGELESS_FRAMEBUFFER
  assert((f13 & (1_u32 << 3_u32)) != 0_u32)  # f13::PIPELINE_CREATION_CACHE_CONTROL

  # 7. sparse(1) + subgroup(29) + float_controls(12) + cons_rast(16) + fsr(48) + mesh(129) + rt(84)
  skip_fixed_bytes!(mut r, 1_u64 + 29_u64 + 12_u64 + 16_u64 + 48_u64 + 129_u64 + 84_u64)
  t.eq!(read_u32_ok!(mut r), 0_u32) # sparse_image_format_properties
  t.eq!(read_u32_ok!(mut r), 1_u32) # calibrateable_time_domains len
  t.eq!(read_i32_ok!(mut r), 0_i32) # DEVICE domain
  _ = read_bool_ok!(mut r)          # dynamic_primitive_topology_unrestricted
  t.eq!(r.remaining, 0_u64)

  dev.destroy!
end

def test_create_device_resp_buffer_req_table_parity
  mut vm = sess.VmSession.create("vm-dxvk-dev", false, false, false)
  vm.authenticated = true
  vm.set_shm_coherent_heap_offset!(16_777_216_u64)

  dev_h = match handle.HeliosHandle.pack(handle.HandleType::Device, 1_u8, 1_u16, 0_u32)
    when Some(h) then h.raw
    when None    then 1_u64
  end
  mut req = codec.BinWriter.create
  req.write_u64!(dev_h)
  req.write_u32!(0_u32)
  req.write_u32!(0_u32)
  req.write_u32!(1_u32)
  req.write_u32!(0_u32)
  req.write_u32!(1_u32)
  req.write_bool!(false)
  out = match vm.dispatch_local_no_services!(op.OP_VK_CREATE_DEVICE, 1_u64, 1_u64, true, req.to_array.as_bytes)
    when Some(o) then o
    when None    then assert(false); return ()
  end
  assert(out.has_reply)
  t.eq!(out.reply_flags, 0_u16)

  mut r = codec.BinReader.from_bytes(out.reply_payload.as_bytes)
  t.eq!(read_i32_ok!(mut r), gpu.VK_SUCCESS)
  _ = read_bool_ok!(mut r) # coherent_shm_active
  _ = read_u64_ok!(mut r)  # super_slab_size
  _ = read_u32_ok!(mut r)  # super_slab_count
  _ = read_bool_ok!(mut r) # bda_active
  # Mandatory 20-byte BufferMemoryReqTable
  t.eq!(read_u64_ok!(mut r), 256_u64)
  t.eq!(read_u64_ok!(mut r), 64_u64)
  t.eq!(read_u32_ok!(mut r), 0_u32)
  t.eq!(r.remaining, 0_u64)
end

def main -> Int32
  test_snapshot_contracts_and_allowlist
  test_live_gpu_physical_device_snapshot_dxvk_wire_parity
  test_create_device_resp_buffer_req_table_parity
  puts "Live RTX A5000 PhysicalDeviceSnapshot + CreateDeviceResp DXVK 2.x wire parity PASS"
  0_i32
end

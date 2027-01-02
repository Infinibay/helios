# Unit & Live SHM-Broker (`SCM_RIGHTS` + BulkArena) E2E Tests for `src/cdylib_vk.dm`
#
# Kept in its own test binary (separate from `icd_abi.dm`) so its `#[export("vk*")]`
# C-ABI symbols never collide with the freestanding `no_alloc` `icd_abi.dm` exports.

module CdylibVkTest

import std.test as test
import std.os as os
import std.os.ffi as ffi
import std.os.time as ostime
import std.io.fs as fs
import std.net as net
import std.sync.thread as sthread
import helios_shm.constants as shm_c
import helios_shm.geometry as shm_geom
import helios_shm.region as shm_reg
import helios_proto.opcodes as op
import helios_proto.codec as pcodec
import helios_guest_agent.unix_server as ga_unix
import src.shadow_core as sc
import src.cmd_recorder as cmd
import src.transport as tr
import src.vk_session as vks
import src.vk_struct_offsets as vko
import src.cdylib_vk_state as vkst
import src.cdylib_vk_memory as vkmem
import src.cdylib_vk_sync_objs as vkso
import src.cdylib_vk_commands as vkcmd
import src.cdylib_vk_pipeline as vkpipe
import src.cdylib_vk_wsi as vkwsi
import src.cdylib_vk as cvk

const MIB: UInt64 = 1048576_u64

def cstr_buf(s: StrView) -> Array[UInt8]
  mut a = Array[UInt8].with_capacity((s.size + 1).to_size)
  for i in 0...s.size
    a.push!(s.byte_at(i))
  end
  a.push!(0_u8)
  a
end

def build_mock_vk_create_ctx_resp(ctx_id: UInt64, dev_name: StrView) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(512_u64)
  _ = bw.write_u64!(ctx_id)
  _ = bw.write_u32!(4206888_u32) # 1.3.296
  _ = bw.write_u32!(100_u32)
  _ = bw.write_u32!(0x10DE_u32)
  _ = bw.write_u32!(0x2231_u32)
  _ = bw.write_i32!(2_i32)       # DISCRETE_GPU
  _ = bw.write_str!(dev_name)
  # pipeline_cache_uuid (16B) + device_uuid (16B)
  for _ui in 0...16
    _ = bw.write_u8!(0x11_u8)
  end
  for _di in 0...16
    _ = bw.write_u8!(0x22_u8)
  end
  _ = bw.write_i32!(4_i32)
  _ = bw.write_str!("Helios SHM Host")
  _ = bw.write_str!("helios-host-shm-test")
  # 64B scalars_raw (first 4B = conformance_version 1.3.8.0)
  _ = bw.write_u8!(1_u8)
  _ = bw.write_u8!(3_u8)
  _ = bw.write_u8!(8_u8)
  _ = bw.write_u8!(0_u8)
  for _si in 0...60
    _ = bw.write_u8!(0_u8)
  end
  _ = bw.write_bool!(true)       # coherent_shm_enabled
  _ = bw.write_u32!(1_u32)       # coherent_shm_memory_type_index
  _ = bw.write_bool!(true)       # bda_supported
  _ = bw.write_bool!(true)       # robustness2_enabled
  # queue_families (1)
  _ = bw.write_u32!(1_u32)
  _ = bw.write_u32!(7_u32)
  _ = bw.write_u32!(16_u32)
  _ = bw.write_u32!(64_u32)
  _ = bw.write_u32!(1_u32)
  _ = bw.write_u32!(1_u32)
  _ = bw.write_u32!(1_u32)
  # memory_types (2)
  _ = bw.write_u32!(2_u32)
  _ = bw.write_u32!(1_u32)
  _ = bw.write_u32!(0_u32)
  _ = bw.write_u32!(6_u32)
  _ = bw.write_u32!(0_u32)
  # memory_heaps (1)
  _ = bw.write_u32!(1_u32)
  _ = bw.write_u64!(24_u64 * 1024_u64 * 1024_u64 * 1024_u64)
  _ = bw.write_u32!(1_u32)
  bw.to_array
end

def build_vk_result_i32(rc: Int32) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(8_u64)
  _ = bw.write_i32!(rc)
  bw.to_array
end

def build_vk_create_dev_resp -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity(16_u64)
  _ = bw.write_i32!(0_i32)
  _ = bw.write_u32!(0_u32)
  _ = bw.write_u64!(0_u64)
  bw.to_array
end

def build_vk_read_mem_resp(n_bytes: Int64, fill: UInt8) -> Array[UInt8]
  mut bw = pcodec.BinWriter.with_capacity((n_bytes + 16).to_u64)
  _ = bw.write_i32!(0_i32)
  _ = bw.write_u32!(n_bytes.to_u32)
  for _i in 0...n_bytes
    _ = bw.write_u8!(fill)
  end
  bw.to_array
end

def test_cdylib_vk_exports_and_lifecycle!
  # Ensure offline fallback path is deterministic (never touches live port 9456 or host broker)
  os.set_env!("HELIOS_TRANSPORT", "tcp")
  os.set_env!("HELIOS_HOST_ADDR", "127.0.0.1:1")
  assert(tr.resolve_broker_socket_from_env.none?)
  assert(tr.connect_raw_shm_from_env.err?)

  # 1. vk_icdNegotiateLoaderICDInterfaceVersion
  test.eq!(cvk.cdylib_vk_icd_negotiate_loader_interface_version(Ffi.null), sc.VK_ERROR_INITIALIZATION_FAILED)
  mut ver: UInt32 = 7_u32
  test.eq!(cvk.cdylib_vk_icd_negotiate_loader_interface_version(Mem.addr_of(ver)), sc.VK_SUCCESS)
  test.eq!(ver, 7_u32)
  ver = 5_u32
  test.eq!(cvk.cdylib_vk_icd_negotiate_loader_interface_version(Mem.addr_of(ver)), sc.VK_SUCCESS)
  test.eq!(ver, 5_u32)
  ver = 3_u32
  test.eq!(cvk.cdylib_vk_icd_negotiate_loader_interface_version(Mem.addr_of(ver)), sc.VK_ERROR_INCOMPATIBLE_DRIVER)

  # 2. vkEnumerateInstanceVersion
  test.eq!(cvk.cdylib_vk_enumerate_instance_version(Ffi.null), sc.VK_ERROR_INITIALIZATION_FAILED)
  mut api_ver: UInt32 = 0_u32
  test.eq!(cvk.cdylib_vk_enumerate_instance_version(Mem.addr_of(api_ver)), sc.VK_SUCCESS)
  test.eq!(api_ver, 4206888_u32)

  # 3. vkEnumerateInstanceLayerProperties
  test.eq!(cvk.cdylib_vk_enumerate_instance_layer_properties(Ffi.null, Ffi.null), sc.VK_ERROR_INITIALIZATION_FAILED)
  mut layer_cnt: UInt32 = 99_u32
  test.eq!(cvk.cdylib_vk_enumerate_instance_layer_properties(Mem.addr_of(layer_cnt), Ffi.null), sc.VK_SUCCESS)
  test.eq!(layer_cnt, 0_u32)

  # 4. vkEnumerateInstanceExtensionProperties
  test.eq!(cvk.cdylib_vk_enumerate_instance_extension_properties(Ffi.null, Ffi.null, Ffi.null), sc.VK_ERROR_INITIALIZATION_FAILED)
  mut ext_cnt: UInt32 = 0_u32
  test.eq!(cvk.cdylib_vk_enumerate_instance_extension_properties(Ffi.null, Mem.addr_of(ext_cnt), Ffi.null), sc.VK_SUCCESS)
  test.eq!(ext_cnt, 8_u32)
  mut ext_buf = Array[UInt8].filled(8 * 260, 0_u8)
  ext_cnt = 2_u32
  test.eq!(cvk.cdylib_vk_enumerate_instance_extension_properties(Ffi.null, Mem.addr_of(ext_cnt), ext_buf.as_ptr), sc.VK_INCOMPLETE)
  test.eq!(ext_cnt, 2_u32)
  ext_cnt = 8_u32
  test.eq!(cvk.cdylib_vk_enumerate_instance_extension_properties(Ffi.null, Mem.addr_of(ext_cnt), ext_buf.as_ptr), sc.VK_SUCCESS)
  test.eq!(ext_cnt, 8_u32)

  # 5. vk_icdGetInstanceProcAddr (global procs before instance)
  test.eq!(Ffi.null?(cvk.cdylib_vk_icd_get_instance_proc_addr(Ffi.null, Ffi.null)), true)
  n_create_inst = cstr_buf("vkCreateInstance")
  p_create_inst = cvk.cdylib_vk_icd_get_instance_proc_addr(Ffi.null, n_create_inst.as_ptr)
  test.eq!(Ffi.null?(p_create_inst), false)
  n_enum_ver = cstr_buf("vkEnumerateInstanceVersion")
  test.eq!(Ffi.null?(cvk.cdylib_vk_icd_get_instance_proc_addr(Ffi.null, n_enum_ver.as_ptr)), false)
  n_gipa = cstr_buf("vkGetInstanceProcAddr")
  test.eq!(Ffi.null?(cvk.cdylib_vk_icd_get_instance_proc_addr(Ffi.null, n_gipa.as_ptr)), false)
  n_unknown = cstr_buf("vkNotARealCommandXYZ")
  test.eq!(Ffi.null?(cvk.cdylib_vk_icd_get_instance_proc_addr(Ffi.null, n_unknown.as_ptr)), true)

  # 6. Full Vulkan 1.3 lifecycle through resolved function pointers
  mut inst_ptr: RawPtr = Ffi.null
  rc_inst = trusted(reason: "invoke vkCreateInstance via Ffi.call") do
    Ffi.call[Int32](p_create_inst, Ffi.null, Ffi.null, Mem.addr_of(inst_ptr))
  end
  test.eq!(rc_inst, sc.VK_SUCCESS)
  test.eq!(Ffi.null?(inst_ptr), false)

  # Enumerate physical devices & groups
  n_enum_phys = cstr_buf("vkEnumeratePhysicalDevices")
  p_enum_phys = cvk.cdylib_vk_icd_get_instance_proc_addr(inst_ptr, n_enum_phys.as_ptr)
  mut phys_cnt: UInt32 = 0_u32
  test.eq!(trusted(reason: "enum phys count") do Ffi.call[Int32](p_enum_phys, inst_ptr, Mem.addr_of(phys_cnt), Ffi.null) end, sc.VK_SUCCESS)
  test.eq!(phys_cnt, 1_u32)
  mut phys_ptr: RawPtr = Ffi.null
  test.eq!(trusted(reason: "enum phys handle") do Ffi.call[Int32](p_enum_phys, inst_ptr, Mem.addr_of(phys_cnt), Mem.addr_of(phys_ptr)) end, sc.VK_SUCCESS)
  test.eq!(Ffi.null?(phys_ptr), false)

  n_enum_grp = cstr_buf("vkEnumeratePhysicalDeviceGroups")
  p_enum_grp = cvk.cdylib_vk_icd_get_instance_proc_addr(inst_ptr, n_enum_grp.as_ptr)
  mut grp_cnt: UInt32 = 0_u32
  test.eq!(trusted(reason: "enum phys groups count") do Ffi.call[Int32](p_enum_grp, inst_ptr, Mem.addr_of(grp_cnt), Ffi.null) end, sc.VK_SUCCESS)
  test.eq!(grp_cnt, 1_u32)

  # vk_icdGetPhysicalDeviceProcAddr + properties2 pNext chain (Vulkan12Properties=52 & Vulkan11Properties=50)
  test.eq!(Ffi.null?(cvk.cdylib_vk_icd_get_physical_device_proc_addr(Ffi.null, n_unknown.as_ptr)), true)
  n_p2 = cstr_buf("vkGetPhysicalDeviceProperties2")
  p_props2 = cvk.cdylib_vk_icd_get_physical_device_proc_addr(inst_ptr, n_p2.as_ptr)
  test.eq!(Ffi.null?(p_props2), false)

  mut props2_buf = Array[UInt8].filled(16 + 824, 0_u8)
  mut vk12_buf = Array[UInt8].filled(736, 0_u8)
  mut vk11_buf = Array[UInt8].filled(112, 0_u8)
  mut vk13p_buf = Array[UInt8].filled(216, 0_u8)
  mut rob2p_buf = Array[UInt8].filled(32, 0_u8)
  mut m5p_buf = Array[UInt8].filled(40, 0_u8)
  Mem.volatile_write_u32(vk12_buf.as_ptr, 52_u32)
  Mem.volatile_write_u32(vk11_buf.as_ptr, 50_u32)
  Mem.volatile_write_u32(vk13p_buf.as_ptr, 54_u32)
  Mem.volatile_write_u32(rob2p_buf.as_ptr, vko.VK_STYPE_ROBUSTNESS_2_PROPS_EXT)
  Mem.volatile_write_u32(m5p_buf.as_ptr, vko.VK_STYPE_MAINTENANCE5_PROPS_KHR)
  Mem.volatile_write_u64(Ffi.ptr_add(props2_buf.as_ptr, 8), ffi.ptr_to_u64(vk12_buf.as_ptr))
  Mem.volatile_write_u64(Ffi.ptr_add(vk12_buf.as_ptr, 8), ffi.ptr_to_u64(vk11_buf.as_ptr))
  Mem.volatile_write_u64(Ffi.ptr_add(vk11_buf.as_ptr, 8), ffi.ptr_to_u64(vk13p_buf.as_ptr))
  Mem.volatile_write_u64(Ffi.ptr_add(vk13p_buf.as_ptr, 8), ffi.ptr_to_u64(rob2p_buf.as_ptr))
  Mem.volatile_write_u64(Ffi.ptr_add(rob2p_buf.as_ptr, 8), ffi.ptr_to_u64(m5p_buf.as_ptr))
  trusted(reason: "invoke vkGetPhysicalDeviceProperties2 with Vulkan12/11/13/Robustness2/Maintenance5 pNext chain") do
    Ffi.call[Int64](p_props2, phys_ptr, props2_buf.as_ptr)
  end
  # Verify exact C offsetof(VkPhysicalDeviceProperties, limits.*) alignment (+16 header for Properties2)
  test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(props2_buf.as_ptr, 16 + 296)), 16384_u32)
  test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(props2_buf.as_ptr, 16 + 300)), 16384_u32)
  test.eq!(Mem.volatile_read_u64(Ffi.ptr_add(props2_buf.as_ptr, 16 + 344)), 1024_u64)
  test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(props2_buf.as_ptr, 16 + 360)), 8_u32)
  test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(props2_buf.as_ptr, 16 + 512)), 49152_u32)
  test.eq!(Mem.volatile_read_u64(Ffi.ptr_add(props2_buf.as_ptr, 16 + 600)), 64_u64)
  test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(props2_buf.as_ptr, 16 + 720)), vko.VK_F32_ONE_BITS)
  test.eq!(Mem.volatile_read_u64(Ffi.ptr_add(props2_buf.as_ptr, 16 + 792)), 256_u64)
  test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(vk12_buf.as_ptr, 16)), 4_u32)
  test.eq!(Mem.volatile_read_u8(Ffi.ptr_add(vk12_buf.as_ptr, 532)), 1_u8)
  test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(vk11_buf.as_ptr, 64)), 32_u32)
  test.eq!(Mem.volatile_read_u64(Ffi.ptr_add(rob2p_buf.as_ptr, 16)), 4_u64)
  test.eq!(Mem.volatile_read_u64(Ffi.ptr_add(rob2p_buf.as_ptr, 24)), 16_u64)
  test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(m5p_buf.as_ptr, 24)), 1_u32)

  # Verify Mesa 26.2 Zink required Features2 pNext nodes (dynamicRendering, Robustness2.nullDescriptor, Maintenance5)
  n_f2 = cstr_buf("vkGetPhysicalDeviceFeatures2")
  p_feats2 = cvk.cdylib_vk_icd_get_physical_device_proc_addr(inst_ptr, n_f2.as_ptr)
  mut feats2_buf = Array[UInt8].filled(16 + 220, 0_u8)
  mut f13_buf = Array[UInt8].filled(80, 0_u8)
  mut rob2f_buf = Array[UInt8].filled(32, 0_u8)
  mut m5f_buf = Array[UInt8].filled(24, 0_u8)
  Mem.volatile_write_u32(f13_buf.as_ptr, vko.VK_STYPE_PHYS_DEV_VULKAN_1_3_FEATURES)
  Mem.volatile_write_u32(rob2f_buf.as_ptr, vko.VK_STYPE_ROBUSTNESS_2_FEATURES_EXT)
  Mem.volatile_write_u32(m5f_buf.as_ptr, vko.VK_STYPE_MAINTENANCE5_FEATURES_KHR)
  Mem.volatile_write_u64(Ffi.ptr_add(feats2_buf.as_ptr, 8), ffi.ptr_to_u64(f13_buf.as_ptr))
  Mem.volatile_write_u64(Ffi.ptr_add(f13_buf.as_ptr, 8), ffi.ptr_to_u64(rob2f_buf.as_ptr))
  Mem.volatile_write_u64(Ffi.ptr_add(rob2f_buf.as_ptr, 8), ffi.ptr_to_u64(m5f_buf.as_ptr))
  trusted(reason: "invoke vkGetPhysicalDeviceFeatures2 for Mesa 26.2 Zink pNext chain") do
    Ffi.call[Int64](p_feats2, phys_ptr, feats2_buf.as_ptr)
  end
  test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(f13_buf.as_ptr, 16 + vko.VK_VK13_FEAT_OFF_DYNAMIC_RENDERING)), 1_u32)
  test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(rob2f_buf.as_ptr, 16 + vko.VK_ROB2_FEAT_OFF_NULL_DESC)), 1_u32)
  test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(m5f_buf.as_ptr, 16 + vko.VK_M5_FEAT_OFF_MAINTENANCE5)), 1_u32)

  # Verify all 14 device extensions advertised (incl. dynamic_rendering, maintenance5, robustness2, custom_border_color, line_rasterization)
  n_dext = cstr_buf("vkEnumerateDeviceExtensionProperties")
  p_dext = cvk.cdylib_vk_icd_get_physical_device_proc_addr(inst_ptr, n_dext.as_ptr)
  mut dext_cnt: UInt32 = 0_u32
  test.eq!(trusted(reason: "enum dev ext count") do Ffi.call[Int32](p_dext, phys_ptr, Ffi.null, Mem.addr_of(dext_cnt), Ffi.null) end, sc.VK_SUCCESS)
  test.eq!(dext_cnt, 14_u32)

  # Compat physical device queries
  n_tools = cstr_buf("vkGetPhysicalDeviceToolProperties")
  p_tools = cvk.cdylib_vk_icd_get_physical_device_proc_addr(inst_ptr, n_tools.as_ptr)
  mut tool_cnt: UInt32 = 42_u32
  test.eq!(trusted(reason: "invoke tool properties") do Ffi.call[Int32](p_tools, phys_ptr, Mem.addr_of(tool_cnt), Ffi.null) end, sc.VK_SUCCESS)
  test.eq!(tool_cnt, 0_u32)

  n_fmt = cstr_buf("vkGetPhysicalDeviceFormatProperties")
  p_fmt = cvk.cdylib_vk_icd_get_physical_device_proc_addr(inst_ptr, n_fmt.as_ptr)
  mut fmt_out = Array[UInt8].filled(12, 0_u8)
  trusted(reason: "invoke format properties") do Ffi.call[Int64](p_fmt, phys_ptr, 44_i32, fmt_out.as_ptr) end
  test.eq!(Mem.volatile_read_u32(fmt_out.as_ptr), 0x1FFF_u32)

  n_ifmt = cstr_buf("vkGetPhysicalDeviceImageFormatProperties")
  p_ifmt = cvk.cdylib_vk_icd_get_physical_device_proc_addr(inst_ptr, n_ifmt.as_ptr)
  mut ifmt_out = Array[UInt8].filled(32, 0_u8)
  test.eq!(trusted(reason: "invoke image format properties") do Ffi.call[Int32](p_ifmt, phys_ptr, 44_i32, 1_i32, 0_i32, 1_u32, 0_u32, ifmt_out.as_ptr) end, sc.VK_SUCCESS)
  test.eq!(Mem.volatile_read_u32(ifmt_out.as_ptr), 16384_u32)

  n_scaps2 = cstr_buf("vkGetPhysicalDeviceSurfaceCapabilities2KHR")
  p_scaps2 = cvk.cdylib_vk_icd_get_physical_device_proc_addr(inst_ptr, n_scaps2.as_ptr)
  mut scaps2_out = Array[UInt8].filled(16 + 52, 0_u8)
  test.eq!(trusted(reason: "invoke surface caps2") do Ffi.call[Int32](p_scaps2, phys_ptr, Ffi.null, scaps2_out.as_ptr) end, sc.VK_SUCCESS)
  test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(scaps2_out.as_ptr, 16)), 2_u32)

  n_sfmts2 = cstr_buf("vkGetPhysicalDeviceSurfaceFormats2KHR")
  p_sfmts2 = cvk.cdylib_vk_icd_get_physical_device_proc_addr(inst_ptr, n_sfmts2.as_ptr)
  mut sfmt_cnt: UInt32 = 0_u32
  test.eq!(trusted(reason: "invoke surface formats2 count") do Ffi.call[Int32](p_sfmts2, phys_ptr, Ffi.null, Mem.addr_of(sfmt_cnt), Ffi.null) end, sc.VK_SUCCESS)
  test.eq!(sfmt_cnt, 2_u32)

  # Create device + test vkGetDeviceProcAddr + allocate/map/free/destroy
  n_cdev = cstr_buf("vkCreateDevice")
  p_cdev = cvk.cdylib_vk_icd_get_physical_device_proc_addr(inst_ptr, n_cdev.as_ptr)
  mut dev_ptr: RawPtr = Ffi.null
  test.eq!(trusted(reason: "invoke vkCreateDevice") do Ffi.call[Int32](p_cdev, phys_ptr, Ffi.null, Ffi.null, Mem.addr_of(dev_ptr)) end, sc.VK_SUCCESS)
  test.eq!(Ffi.null?(dev_ptr), false)

  test.eq!(Ffi.null?(cvk.cdylib_vk_get_device_proc_addr(Ffi.null, n_cdev.as_ptr)), true)
  test.eq!(Ffi.null?(cvk.cdylib_vk_get_device_proc_addr(dev_ptr, n_create_inst.as_ptr)), true)

  n_alloc = cstr_buf("vkAllocateMemory")
  n_map = cstr_buf("vkMapMemory")
  n_free = cstr_buf("vkFreeMemory")
  n_cbuf = cstr_buf("vkCreateBuffer")
  n_bind = cstr_buf("vkBindBufferMemory")
  n_dbuf = cstr_buf("vkDestroyBuffer")
  n_cfen = cstr_buf("vkCreateFence")
  n_wfen = cstr_buf("vkWaitForFences")
  n_dfen = cstr_buf("vkDestroyFence")
  n_idle = cstr_buf("vkDeviceWaitIdle")
  n_ddev = cstr_buf("vkDestroyDevice")
  n_dinst = cstr_buf("vkDestroyInstance")
  n_cmd_draw = cstr_buf("vkCmdDraw")
  n_bda = cstr_buf("vkGetBufferDeviceAddress")

  p_alloc = cvk.cdylib_vk_get_device_proc_addr(dev_ptr, n_alloc.as_ptr)
  p_map = cvk.cdylib_vk_get_device_proc_addr(dev_ptr, n_map.as_ptr)
  p_free = cvk.cdylib_vk_get_device_proc_addr(dev_ptr, n_free.as_ptr)
  p_cbuf = cvk.cdylib_vk_get_device_proc_addr(dev_ptr, n_cbuf.as_ptr)
  p_bind = cvk.cdylib_vk_get_device_proc_addr(dev_ptr, n_bind.as_ptr)
  p_dbuf = cvk.cdylib_vk_get_device_proc_addr(dev_ptr, n_dbuf.as_ptr)
  p_cfen = cvk.cdylib_vk_get_device_proc_addr(dev_ptr, n_cfen.as_ptr)
  p_wfen = cvk.cdylib_vk_get_device_proc_addr(dev_ptr, n_wfen.as_ptr)
  p_dfen = cvk.cdylib_vk_get_device_proc_addr(dev_ptr, n_dfen.as_ptr)
  p_idle = cvk.cdylib_vk_get_device_proc_addr(dev_ptr, n_idle.as_ptr)
  p_ddev = cvk.cdylib_vk_get_device_proc_addr(dev_ptr, n_ddev.as_ptr)
  p_dinst = cvk.cdylib_vk_icd_get_instance_proc_addr(inst_ptr, n_dinst.as_ptr)
  test.eq!(Ffi.null?(cvk.cdylib_vk_get_device_proc_addr(dev_ptr, n_cmd_draw.as_ptr)), false)
  test.eq!(Ffi.null?(cvk.cdylib_vk_get_device_proc_addr(dev_ptr, n_bda.as_ptr)), false)

  mut mem_h: UInt64 = 0_u64
  test.eq!(trusted(reason: "invoke vkAllocateMemory") do Ffi.call[Int32](p_alloc, dev_ptr, Ffi.null, Ffi.null, Mem.addr_of(mem_h)) end, sc.VK_SUCCESS)
  assert(mem_h != 0_u64)

  mut mapped: RawPtr = Ffi.null
  test.eq!(trusted(reason: "invoke vkMapMemory") do Ffi.call[Int32](p_map, dev_ptr, mem_h, 0_u64, 4096_u64, 0_u32, Mem.addr_of(mapped)) end, sc.VK_SUCCESS)
  test.eq!(Ffi.null?(mapped), false)

  mut buf_h: UInt64 = 0_u64
  test.eq!(trusted(reason: "invoke vkCreateBuffer") do Ffi.call[Int32](p_cbuf, dev_ptr, Ffi.null, Ffi.null, Mem.addr_of(buf_h)) end, sc.VK_SUCCESS)
  test.eq!(trusted(reason: "invoke vkBindBufferMemory") do Ffi.call[Int32](p_bind, dev_ptr, buf_h, mem_h, 0_u64) end, sc.VK_SUCCESS)

  mut fen_h: UInt64 = 0_u64
  test.eq!(trusted(reason: "invoke vkCreateFence") do Ffi.call[Int32](p_cfen, dev_ptr, Ffi.null, Ffi.null, Mem.addr_of(fen_h)) end, sc.VK_SUCCESS)
  test.eq!(trusted(reason: "invoke vkWaitForFences") do Ffi.call[Int32](p_wfen, dev_ptr, 1_u32, Mem.addr_of(fen_h), 1_u32, 1000_u64) end, sc.VK_SUCCESS)
  test.eq!(trusted(reason: "invoke vkDeviceWaitIdle") do Ffi.call[Int32](p_idle, dev_ptr) end, sc.VK_SUCCESS)

  trusted(reason: "teardown Vulkan objects cleanly") do
    Ffi.call[Int64](p_dfen, dev_ptr, fen_h, Ffi.null)
    Ffi.call[Int64](p_dbuf, dev_ptr, buf_h, Ffi.null)
    Ffi.call[Int64](p_free, dev_ptr, mem_h, Ffi.null)
    Ffi.call[Int64](p_ddev, dev_ptr, Ffi.null)
    Ffi.call[Int64](p_dinst, inst_ptr, Ffi.null)
  end

  mut raw_t = tr.VkTcpTransport.from_raw_fd(42_i32, 7_u64, 3_u64)
  test.eq!(raw_t.next_seq_id, 7_u64)
  test.eq!(raw_t.active_features, 3_u64)
  test.eq!(raw_t.into_raw_fd!, 42_i32)
end

def test_cdylib_vk_live_shm_broker_and_bulk_arena!
  # Real 32 MiB memfd SHM region + BulkArena + 16 MiB COHERENT_SHM super-slab + helios-guest-agent Unix broker (`SCM_RIGHTS`)!
  region = shm_reg.ShmRegion.create_memfd("helios-vk-cdylib-shm-e2e", 32_u64 * MIB) or do assert(false); return end
  host_reg = region.clone_region
  cfg = shm_geom.ShmLayoutConfig.compact_for_testing(1_u32) with { total_shm_size: 32_u64 * MIB }
  mut host_sess = shm_reg.ShmHostSession.init(take host_reg, cfg) or do assert(false); return end
  host_coh_off = host_sess.geometry.coherent_heap_offset
  host_coh_sz = host_sess.geometry.coherent_heap_size
  assert(host_coh_off > 0_u64 && host_coh_sz >= 16_u64 * MIB)
  host_ss = shm_geom.compute_super_slab_geometry(host_coh_sz)
  assert(host_ss.slab_count >= 1_u32 && host_ss.slab_size >= 16_u64 * MIB)
  mut host_ch = host_sess.take_queue_channel!(0_u32) or do assert(false); return end

  init_reg = region.clone_region
  task_scope do |hs_scope|
    gt = hs_scope.spawn(take init_reg) do |take ir|
      _gs = shm_reg.ShmGuestSession.attach(
        take ir,
        shm_c.FEAT_COHERENT_SHM | shm_c.FEAT_BULK_ARENA | shm_c.FEAT_MULTI_QUEUE,
        1_u32,
        5000000000_u64
      ) or do assert(false); return end
    end
    _w = host_sess.wait_guest_handshake(5000000000_u64) or do assert(false); return end
    gt.join
  end

  pid = os.pid
  sock_path = "/tmp/helios-vk-cdylib-shm-#{pid}.sock"
  _rm1 = fs.remove_file(sock_path)
  stop_flag: Int32 = 0_i32
  stop_addr = ffi.ptr_to_u64(Mem.addr_of(mut stop_flag))

  srv_reg = region.clone_region
  task_scope do |scope|
    srv = scope.spawn(take srv_reg) do |take sr|
      _res = ga_unix.serve_region_with_slab_size(sock_path, take sr, 1_u32, host_ss.slab_count, host_ss.slab_size, stop_addr)
    end

    # Host SHM poller handling inline AND G2H/H2G FLAG_BULK_REF BulkArena RPCs!
    pump = scope.spawn(take host_ch) do |take hc_in|
      mut hc = take hc_in
      mut rx = Array[UInt8].with_capacity(16384_u64)
      mut bulk_rx_buf = Array[UInt8].new
      mut served: UInt32 = 0_u32
      mut async_pkts: UInt32 = 0_u32
      mut reg_shm_rpcs: UInt32 = 0_u32
      pump_deadline = ostime.monotonic_ns + 5000000000
      while served < 15_u32 && ostime.monotonic_ns < pump_deadline
        match shm_reg.ring_try_pop_array!(mut hc.cmd_rx, mut rx)
          when Ok(opt) then
            match opt
              when Some(hdr) then
                inline_slice = rx.as_bytes.slice(32_u64, rx.size)
                if (hdr.flags & op.FLAG_BULK_REF) != 0_u16
                  if bref = op.decode_bulk_ref(inline_slice)
                    if brx0 = take hc.bulk_rx
                      mut brx = brx0
                      _r1 = shm_reg.arena_read_copy_out_array!(mut brx, bref, mut bulk_rx_buf)
                      hc.bulk_rx = Some(take brx)
                    end
                  end
                end
                if hdr.opcode == op.OP_VK_REGISTER_SHM_MEMORY
                  reg_shm_rpcs += 1_u32
                  # CRITICAL `#415` INVARIANT: COHERENT_SHM BAR2 offset MUST be >= coherent_heap_offset (NEVER 0 / Superblock / Rings!)
                  assert(inline_slice.size >= 20_u64)
                  mut rr = pcodec.BinReader.new(inline_slice)
                  reg_sz = rr.read_u64! or do assert(false); 0_u64 end
                  reg_off = rr.read_u64! or do assert(false); 0_u64 end
                  assert(reg_off >= host_coh_off)
                  assert(reg_off + reg_sz <= host_coh_off + host_coh_sz)
                end
                if (hdr.flags & op.FLAG_SYNC_REPLY) != 0_u16
                  rep = if hdr.opcode == op.OP_VK_CREATE_INSTANCE
                    build_mock_vk_create_ctx_resp(0x1111_u64, "Helios SHM RTX A5000")
                  elsif hdr.opcode == op.OP_VK_CREATE_DEVICE
                    build_vk_create_dev_resp
                  elsif hdr.opcode == op.OP_VK_REGISTER_SHM_MEMORY
                    mut rbw = pcodec.BinWriter.with_capacity(9_u64)
                    rbw.write_u64!(0xBEEF0001_u64)
                    rbw.write_bool!(false)
                    rbw.to_array
                  elsif hdr.opcode == op.OP_VK_READ_MEMORY_RANGE
                    build_vk_read_mem_resp(24576, 0xCD_u8) # > 16 KiB inline cap -> spills via H2G FLAG_BULK_REF!
                  else
                    build_vk_result_i32(0_i32)
                  end
                  if rep.size <= 16000_u64
                    _p1 = shm_reg.ring_try_push_bytes!(mut hc.comp_tx, hdr.opcode, 0_u16, hdr.seq_id, hdr.context_id, rep.as_bytes)
                  else
                    if btx0 = take hc.bulk_tx
                      mut btx = btx0
                      match shm_reg.arena_try_write_bytes!(mut btx, rep.as_bytes)
                        when Ok(opt_r) then
                          if bref = opt_r
                            rf = op.encode_bulk_ref(bref)
                            mut ra = Array[UInt8].with_capacity(16_u64)
                            for ri in 0...16
                              ra.push!(rf[ri])
                            end
                            _p2 = shm_reg.ring_try_push_bytes!(mut hc.comp_tx, hdr.opcode, op.FLAG_BULK_REF, hdr.seq_id, hdr.context_id, ra.as_bytes)
                          end
                        when Err(_) then
                      end
                      hc.bulk_tx = Some(take btx)
                    end
                  end
                else
                  async_pkts += 1_u32
                end
                served += 1_u32
              when None then
                sthread.sleep_ms(1)
            end
          when Err(_) then break
        end
      end
      assert(async_pkts >= 7_u32)
      assert(reg_shm_rpcs == 1_u32)
    end

    wi = 0
    while wi < 100 && !fs.exists?(sock_path)
      sthread.sleep_ms(5)
      wi += 1
    end
    assert(fs.exists?(sock_path))

    # Auto-connect via SHM broker socket (exact guest VM path!)
    os.set_env!("HELIOS_TRANSPORT", "auto")
    os.set_env!("HELIOS_BROKER_SOCKET", sock_path)
    os.set_env!("HELIOS_HOST_ADDR", "")

    n_ci = cstr_buf("vkCreateInstance")
    p_ci = cvk.cdylib_vk_icd_get_instance_proc_addr(Ffi.null, n_ci.as_ptr)
    mut inst: RawPtr = Ffi.null
    test.eq!(trusted(reason: "SHM vkCreateInstance") do Ffi.call[Int32](p_ci, Ffi.null, Ffi.null, Mem.addr_of(inst)) end, sc.VK_SUCCESS)

    n_ep = cstr_buf("vkEnumeratePhysicalDevices")
    p_ep = cvk.cdylib_vk_icd_get_instance_proc_addr(inst, n_ep.as_ptr)
    mut pcnt: UInt32 = 1_u32
    mut phys: RawPtr = Ffi.null
    test.eq!(trusted(reason: "SHM enum phys") do Ffi.call[Int32](p_ep, inst, Mem.addr_of(pcnt), Mem.addr_of(phys)) end, sc.VK_SUCCESS)

    # Verify PhysicalDeviceProperties came live over SHM ("Helios SHM RTX A5000")
    n_gp = cstr_buf("vkGetPhysicalDeviceProperties")
    p_gp = cvk.cdylib_vk_icd_get_physical_device_proc_addr(inst, n_gp.as_ptr)
    mut props = Array[UInt8].filled(824, 0_u8)
    trusted(reason: "SHM get props") do Ffi.call[Int64](p_gp, phys, props.as_ptr) end
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(props.as_ptr, 8)), 0x10DE_u32)
    test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(props.as_ptr, 12)), 0x2231_u32)
    test.eq!(Mem.volatile_read_u8(Ffi.ptr_add(props.as_ptr, 20)), 72_u8) # 'H' of "Helios SHM RTX A5000"

    # CreateDevice -> AllocateMemory(24 KiB) -> Map -> Flush (G2H BULK_REF!) -> Invalidate (H2G BULK_REF!) -> Free -> Destroy
    n_cd = cstr_buf("vkCreateDevice")
    p_cd = cvk.cdylib_vk_icd_get_physical_device_proc_addr(inst, n_cd.as_ptr)
    mut dev: RawPtr = Ffi.null
    test.eq!(trusted(reason: "SHM vkCreateDevice") do Ffi.call[Int32](p_cd, phys, Ffi.null, Ffi.null, Mem.addr_of(dev)) end, sc.VK_SUCCESS)

    n_am = cstr_buf("vkAllocateMemory")
    n_mm = cstr_buf("vkMapMemory")
    n_fl = cstr_buf("vkFlushMappedMemoryRanges")
    n_in = cstr_buf("vkInvalidateMappedMemoryRanges")
    n_fm = cstr_buf("vkFreeMemory")
    n_dd = cstr_buf("vkDestroyDevice")
    n_di = cstr_buf("vkDestroyInstance")
    p_am = cvk.cdylib_vk_get_device_proc_addr(dev, n_am.as_ptr)
    p_mm = cvk.cdylib_vk_get_device_proc_addr(dev, n_mm.as_ptr)
    p_fl = cvk.cdylib_vk_get_device_proc_addr(dev, n_fl.as_ptr)
    p_in = cvk.cdylib_vk_get_device_proc_addr(dev, n_in.as_ptr)
    p_fm = cvk.cdylib_vk_get_device_proc_addr(dev, n_fm.as_ptr)
    p_dd = cvk.cdylib_vk_get_device_proc_addr(dev, n_dd.as_ptr)
    p_di = cvk.cdylib_vk_icd_get_instance_proc_addr(inst, n_di.as_ptr)

    # VkMemoryAllocateInfo: sType(0), pNext(8), allocationSize(16)=24576, memoryTypeIndex(24)=0 (HostShadow fallback)
    mut mai = Array[UInt8].filled(32, 0_u8)
    Mem.volatile_write_u64(Ffi.ptr_add(mai.as_ptr, 16), 24576_u64)
    Mem.volatile_write_u32(Ffi.ptr_add(mai.as_ptr, 24), 0_u32)
    mut mem_h: UInt64 = 0_u64
    test.eq!(trusted(reason: "SHM vkAllocateMemory 24KiB") do Ffi.call[Int32](p_am, dev, mai.as_ptr, Ffi.null, Mem.addr_of(mem_h)) end, sc.VK_SUCCESS)

    # COHERENT_SHM direct Write-Back BAR2 sub-slab allocation (memoryTypeIndex=1 -> OP_VK_REGISTER_SHM_MEMORY + 0-RPC flush/invalidate!)
    mut mai_shm = Array[UInt8].filled(32, 0_u8)
    Mem.volatile_write_u64(Ffi.ptr_add(mai_shm.as_ptr, 16), 4096_u64)
    Mem.volatile_write_u32(Ffi.ptr_add(mai_shm.as_ptr, 24), 1_u32)
    mut shm_mem_h: UInt64 = 0_u64
    test.eq!(trusted(reason: "COHERENT_SHM vkAllocateMemory 4KiB") do Ffi.call[Int32](p_am, dev, mai_shm.as_ptr, Ffi.null, Mem.addr_of(shm_mem_h)) end, sc.VK_SUCCESS)
    test.eq!(shm_mem_h, 0xBEEF0001_u64)
    mut shm_mapped: RawPtr = Ffi.null
    test.eq!(trusted(reason: "COHERENT_SHM vkMapMemory") do Ffi.call[Int32](p_mm, dev, shm_mem_h, 0_u64, 4096_u64, 0_u32, Mem.addr_of(shm_mapped)) end, sc.VK_SUCCESS)
    test.eq!(Ffi.null?(shm_mapped), false)
    Mem.volatile_write_u8(shm_mapped, 0x5E_u8)
    test.eq!(Mem.volatile_read_u8(shm_mapped), 0x5E_u8)
    mut shm_rng = Array[UInt8].filled(40, 0_u8)
    Mem.volatile_write_u64(Ffi.ptr_add(shm_rng.as_ptr, 16), shm_mem_h)
    Mem.volatile_write_u64(Ffi.ptr_add(shm_rng.as_ptr, 24), 0_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(shm_rng.as_ptr, 32), 4096_u64)
    # Must emit 0 RPCs because COHERENT_SHM is hardware/BAR2 coherent!
    test.eq!(trusted(reason: "COHERENT_SHM 0-RPC flush") do Ffi.call[Int32](p_fl, dev, 1_u32, shm_rng.as_ptr) end, sc.VK_SUCCESS)
    test.eq!(trusted(reason: "COHERENT_SHM 0-RPC invalidate") do Ffi.call[Int32](p_in, dev, 1_u32, shm_rng.as_ptr) end, sc.VK_SUCCESS)

    # Async vkCreateBuffer + vkBindBufferMemory + vkDestroyBuffer (0 completion wait!)
    n_cbuf = cstr_buf("vkCreateBuffer")
    n_bbuf = cstr_buf("vkBindBufferMemory")
    n_dbuf = cstr_buf("vkDestroyBuffer")
    p_cbuf = cvk.cdylib_vk_get_device_proc_addr(dev, n_cbuf.as_ptr)
    p_bbuf = cvk.cdylib_vk_get_device_proc_addr(dev, n_bbuf.as_ptr)
    p_dbuf = cvk.cdylib_vk_get_device_proc_addr(dev, n_dbuf.as_ptr)
    mut buf_h: UInt64 = 0_u64
    test.eq!(trusted(reason: "async vkCreateBuffer") do Ffi.call[Int32](p_cbuf, dev, Ffi.null, Ffi.null, Mem.addr_of(buf_h)) end, sc.VK_SUCCESS)
    test.eq!(trusted(reason: "async vkBindBufferMemory") do Ffi.call[Int32](p_bbuf, dev, buf_h, mem_h, 0_u64) end, sc.VK_SUCCESS)

    mut mapped: RawPtr = Ffi.null
    test.eq!(trusted(reason: "SHM vkMapMemory") do Ffi.call[Int32](p_mm, dev, mem_h, 0_u64, 24576_u64, 0_u32, Mem.addr_of(mapped)) end, sc.VK_SUCCESS)
    Mem.volatile_write_u8(mapped, 0xAB_u8)
    Mem.volatile_write_u8(Ffi.ptr_add(mapped, 24575), 0xAB_u8)

    # VkMappedMemoryRange: sType(0), pNext(8), memory(16), offset(24)=0, size(32)=24576
    mut rng = Array[UInt8].filled(40, 0_u8)
    Mem.volatile_write_u64(Ffi.ptr_add(rng.as_ptr, 16), mem_h)
    Mem.volatile_write_u64(Ffi.ptr_add(rng.as_ptr, 24), 0_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(rng.as_ptr, 32), 24576_u64)
    test.eq!(trusted(reason: "SHM G2H single-copy async BulkArena flush") do Ffi.call[Int32](p_fl, dev, 1_u32, rng.as_ptr) end, sc.VK_SUCCESS)

    # Record multi-op HCMD batch locally (0 RPCs during recording!) + 1 async vkQueueSubmit + sync vkDeviceWaitIdle!
    n_cb = cstr_buf("vkBeginCommandBuffer")
    n_fb = cstr_buf("vkCmdFillBuffer")
    n_bp = cstr_buf("vkCmdBindPipeline")
    n_dp = cstr_buf("vkCmdDispatch")
    n_ec = cstr_buf("vkEndCommandBuffer")
    n_qs = cstr_buf("vkQueueSubmit")
    n_wi = cstr_buf("vkDeviceWaitIdle")
    p_cb = cvk.cdylib_vk_get_device_proc_addr(dev, n_cb.as_ptr)
    p_fb = cvk.cdylib_vk_get_device_proc_addr(dev, n_fb.as_ptr)
    p_bp = cvk.cdylib_vk_get_device_proc_addr(dev, n_bp.as_ptr)
    p_dp = cvk.cdylib_vk_get_device_proc_addr(dev, n_dp.as_ptr)
    p_ec = cvk.cdylib_vk_get_device_proc_addr(dev, n_ec.as_ptr)
    p_qs = cvk.cdylib_vk_get_device_proc_addr(dev, n_qs.as_ptr)
    p_wi = cvk.cdylib_vk_get_device_proc_addr(dev, n_wi.as_ptr)
    test.eq!(trusted(reason: "begin CB") do Ffi.call[Int32](p_cb, dev, Ffi.null) end, sc.VK_SUCCESS)
    trusted(reason: "record fill + bind + dispatch locally") do
      Ffi.call[Int64](p_fb, dev, 1_u64, 0_u64, 256_u64, 0xDEADBEEF_u32)
      Ffi.call[Int64](p_bp, dev, 1_u32, 0x3000_u64)
      Ffi.call[Int64](p_dp, dev, 8_u32, 1_u32, 1_u32)
    end
    test.eq!(trusted(reason: "end CB") do Ffi.call[Int32](p_ec, dev) end, sc.VK_SUCCESS)
    test.eq!(trusted(reason: "async vkQueueSubmit") do Ffi.call[Int32](p_qs, dev, 1_u32, Ffi.null, 0_u64) end, sc.VK_SUCCESS)
    test.eq!(trusted(reason: "sync vkDeviceWaitIdle") do Ffi.call[Int32](p_wi, dev) end, sc.VK_SUCCESS)

    test.eq!(trusted(reason: "SHM H2G BulkArena invalidate") do Ffi.call[Int32](p_in, dev, 1_u32, rng.as_ptr) end, sc.VK_SUCCESS)
    test.eq!(Mem.volatile_read_u8(mapped), 0xCD_u8)
    test.eq!(Mem.volatile_read_u8(Ffi.ptr_add(mapped, 24575)), 0xCD_u8)

    trusted(reason: "SHM Vulkan teardown") do
      Ffi.call[Int64](p_dbuf, dev, buf_h, Ffi.null)
      Ffi.call[Int64](p_fm, dev, shm_mem_h, Ffi.null)
      Ffi.call[Int64](p_fm, dev, mem_h, Ffi.null)
      Ffi.call[Int64](p_dd, dev, Ffi.null)
      Ffi.call[Int64](p_di, inst, Ffi.null)
    end

    pump.join
    Atomic.store_i32_release(stop_addr, 1_i32)
    match net.UnixStream.connect(sock_path)
      when Ok(p)  then p.close!
      when Err(_) then
    end
    srv.join
  end
  _rm1 = fs.remove_file(sock_path)
  os.set_env!("HELIOS_BROKER_SOCKET", "")
  # Direct helper coverage check (connect_raw_shm / raw_shm_call_rpc! / raw_shm_close! guard paths)
  assert(tr.connect_raw_shm("/tmp/nonexistent-helios-vk-shm-test.sock").err?)
  empty_raw = tr.ShmRawTransport.new(
    broker_fd: -1_i32, shm_fd: -1_i32, shm_base: 0_u64, shm_len: 0_u64,
    queue_id: 0_u32, max_inline: 0_u32, qt_off: 0_u64,
    cmd_off: 0_u64, cmd_cap: 0_u64, comp_off: 0_u64, comp_cap: 0_u64,
    ba_off: 0_u64, ba_sz: 0_u64, g2h_off: 0_u64, g2h_cap: 0_u64,
    h2g_off: 0_u64, h2g_cap: 0_u64,
    coh_heap_off: 0_u64, coh_heap_sz: 0_u64, slab_size: 0_u64, slab_count: 0_u32,
    active_features: 0_u64
  )
  empty_p = Array[UInt8].new
  assert(tr.raw_shm_call_rpc!(empty_raw, op.OP_CTRL_PING, 1_u64, 0_u64, empty_p.as_bytes).err?)
  assert(tr.raw_shm_call_rpc_into_scratch!(empty_raw, op.OP_CTRL_PING, 1_u64, 0_u64, empty_p.as_bytes, 0_u64, 0_u64).err?)
  assert(tr.raw_shm_send_async!(empty_raw, op.OP_CTRL_PING, 1_u64, 0_u64, empty_p.as_bytes).err?)
  assert(tr.raw_shm_send_header_and_raw_async!(empty_raw, op.OP_VK_WRITE_MEMORY_RANGE, 1_u64, 0_u64, empty_p.as_bytes, Ffi.null, 0_u64).err?)
  assert(tr.raw_shm_request_chunk!(empty_raw, 1_u16, 4096_u64).err?)
  assert(tr.raw_shm_release_chunk!(empty_raw, 1_u16, 0_u16, 1_u16, 0_u32).err?)
  # Codec coverage for encode_write_memory_range_header / encode_register_shm_memory_req / decode_register_shm_memory_resp
  wh = vks.encode_write_memory_range_header(0x11_u64, 0x22_u64, 0x33_u32)
  test.eq!(wh.size, 20_u64)
  rreq = vks.encode_register_shm_memory_req(4096_u64, 8192_u64, 2_u32)
  test.eq!(rreq.size, 20_u64)
  mut rrep = pcodec.BinWriter.with_capacity(9_u64)
  rrep.write_u64!(0xABCD_u64)
  rrep.write_bool!(false)
  match vks.decode_register_shm_memory_resp(rrep.as_bytes)
    when Ok(hval) then test.eq!(hval, 0xABCD_u64)
    when Err(_)   then assert(false)
  end
  tr.raw_shm_close!(empty_raw)
end

def test_amd_intel_nvidia_driver_id_resolution!
  # Multi-vendor #219 fix: driver_id==0 must map by PCI vendor_id, never coercing AMD/Intel to NVIDIA (4).
  test.eq!(vks.resolve_driver_id_for_vendor(0_i32, 0x1002_u32), 3_u32) # AMD -> VK_DRIVER_ID_MESA_RADV
  test.eq!(vks.resolve_driver_id_for_vendor(0_i32, 0x10DE_u32), 4_u32) # NVIDIA -> VK_DRIVER_ID_NVIDIA_PROPRIETARY
  test.eq!(vks.resolve_driver_id_for_vendor(0_i32, 0x8086_u32), 6_u32) # Intel -> VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA
  test.eq!(vks.resolve_driver_id_for_vendor(0_i32, 0x1234_u32), 0_u32) # Unknown vendor -> 0
  test.eq!(vks.resolve_driver_id_for_vendor(7_i32, 0x1002_u32), 7_u32) # Explicit non-zero driver_id preserved
  test.eq!(vks.resolve_driver_id_for_vendor(12_i32, 0x10DE_u32), 12_u32)
end

def test_bug_b_4mib_buffer_compute_pipelines_and_helpers!
  # 1. Verified C-ABI offset helpers (`vk_struct_offsets.dm`)
  test.eq!(vko.vk_pnext_offset(4_u64), 4)
  test.eq!(vko.vk_pnext_offset(8_u64), 8)
  test.eq!(vko.vk_chain_payload_offset(4_u64), 8)
  test.eq!(vko.vk_chain_payload_offset(8_u64), 16)

  # 2. Compute pipeline & CmdRecorder HCMD encoders (`vk_session.dm` + `cmd_recorder.dm`)
  mut spirv = Array[UInt8].filled(16, 0x03_u8)
  match vks.encode_create_shader_module_req(spirv.as_bytes)
    when Ok(b)  then assert(b.size >= 20_u64)
    when Err(_) then assert(false)
  end
  mut binds = Array[UInt32].with_capacity(4_u64)
  binds.push!(0_u32); binds.push!(7_u32); binds.push!(1_u32); binds.push!(0x20_u32)
  test.eq!(vks.encode_create_desc_set_layout_req(binds).size, 20_u64)
  test.eq!(vks.encode_create_desc_pool_req(4_u32, 7_u32, 4_u32).size, 12_u64)
  test.eq!(vks.encode_allocate_desc_sets_req(1_u64, 2_u64).size, 16_u64)
  test.eq!(vks.encode_update_desc_sets_req(1_u64, 0_u32, 7_u32, 2_u64, 0_u64, 4096_u64).size, 40_u64)
  mut dsls = Array[UInt64].with_capacity(1_u64)
  dsls.push!(2_u64)
  test.eq!(vks.encode_create_pipeline_layout_req(dsls, 0x20_u32, 16_u32).size, 20_u64)
  match vks.encode_create_compute_pipeline_req(1_u64, 2_u64, "main")
    when Ok(b)  then assert(b.size >= 24_u64)
    when Err(_) then assert(false)
  end
  mut hbw = pcodec.BinWriter.with_capacity(8_u64)
  hbw.write_u64!(0x5555_u64)
  match vks.decode_u64_handle_resp(hbw.as_bytes)
    when Ok(hv) then test.eq!(hv, 0x5555_u64)
    when Err(_) then assert(false)
  end
  mut rec = cmd.CmdRecorder.create(false, sc.VK_QUEUE_GRAPHICS_BIT)
  assert(rec.begin!(0_u16))
  assert(rec.bind_descriptor_sets!(1_u32, 0_u32, 0x10_u64, 0x20_u64))
  mut pc_data = Array[UInt8].filled(16, 0x42_u8)
  assert(rec.push_constants!(0x10_u64, 0x20_u32, 0_u32, pc_data.as_bytes))
  assert(rec.end_recording!.ok?)

  # 3. Direct Bug B Regression Test: 4 MiB VkBuffer -> vkGetBufferMemoryRequirements == 4 MiB -> vkAllocateMemory -> vkMapMemory -> write 4 MiB!
  os.set_env!("HELIOS_TRANSPORT", "tcp")
  os.set_env!("HELIOS_HOST_ADDR", "127.0.0.1:1")
  n_ci = cstr_buf("vkCreateInstance")
  p_ci = cvk.cdylib_vk_icd_get_instance_proc_addr(Ffi.null, n_ci.as_ptr)
  mut inst: RawPtr = Ffi.null
  test.eq!(trusted(reason: "BugB vkCreateInstance") do Ffi.call[Int32](p_ci, Ffi.null, Ffi.null, Mem.addr_of(inst)) end, sc.VK_SUCCESS)
  n_ep = cstr_buf("vkEnumeratePhysicalDevices")
  p_ep = cvk.cdylib_vk_icd_get_instance_proc_addr(inst, n_ep.as_ptr)
  mut pcnt: UInt32 = 1_u32
  mut phys: RawPtr = Ffi.null
  test.eq!(trusted(reason: "BugB enum phys") do Ffi.call[Int32](p_ep, inst, Mem.addr_of(pcnt), Mem.addr_of(phys)) end, sc.VK_SUCCESS)
  n_cd = cstr_buf("vkCreateDevice")
  p_cd = cvk.cdylib_vk_icd_get_physical_device_proc_addr(inst, n_cd.as_ptr)
  mut dev: RawPtr = Ffi.null
  test.eq!(trusted(reason: "BugB vkCreateDevice") do Ffi.call[Int32](p_cd, phys, Ffi.null, Ffi.null, Mem.addr_of(dev)) end, sc.VK_SUCCESS)

  n_cbuf = cstr_buf("vkCreateBuffer")
  n_mr = cstr_buf("vkGetBufferMemoryRequirements")
  n_am = cstr_buf("vkAllocateMemory")
  n_bb = cstr_buf("vkBindBufferMemory")
  n_mm = cstr_buf("vkMapMemory")
  n_fm = cstr_buf("vkFreeMemory")
  n_db = cstr_buf("vkDestroyBuffer")
  n_ccp = cstr_buf("vkCreateComputePipelines")
  n_dd = cstr_buf("vkDestroyDevice")
  n_di = cstr_buf("vkDestroyInstance")
  p_cbuf = vkmem.resolve_mem_proc(n_cbuf.as_ptr)
  p_mr = vkmem.resolve_mem_proc(n_mr.as_ptr)
  p_am = vkmem.resolve_mem_proc(n_am.as_ptr)
  p_bb = vkmem.resolve_mem_proc(n_bb.as_ptr)
  p_mm = vkmem.resolve_mem_proc(n_mm.as_ptr)
  p_fm = vkmem.resolve_mem_proc(n_fm.as_ptr)
  p_db = vkmem.resolve_mem_proc(n_db.as_ptr)
  p_ccp = vkso.resolve_sync_obj_proc(n_ccp.as_ptr)
  assert(!Ffi.null?(vkcmd.resolve_cmd_proc(cstr_buf("vkCmdDispatch").as_ptr)))
  assert(!Ffi.null?(vkcmd.resolve_compat_phys_proc(cstr_buf("vkGetPhysicalDeviceSurfaceSupportKHR").as_ptr)))
  assert(!Ffi.null?(vkcmd.resolve_compat_dev_proc(cstr_buf("vkGetSwapchainImagesKHR").as_ptr)))

  mut bci = Array[UInt8].filled(48, 0_u8)
  Mem.volatile_write_u64(Ffi.ptr_add(bci.as_ptr, 24), 4194304_u64) # 4 MiB VkBufferCreateInfo.size
  mut buf4: UInt64 = 0_u64
  test.eq!(trusted(reason: "BugB 4MiB vkCreateBuffer") do Ffi.call[Int32](p_cbuf, dev, bci.as_ptr, Ffi.null, Mem.addr_of(buf4)) end, sc.VK_SUCCESS)
  mut mr = Array[UInt8].filled(24, 0_u8)
  trusted(reason: "BugB vkGetBufferMemoryRequirements") do Ffi.call[Int64](p_mr, dev, buf4, mr.as_ptr) end
  test.eq!(Mem.volatile_read_u64(mr.as_ptr), 4194304_u64) # MUST be 4 MiB, NOT hardcoded 4096!

  mut mai = Array[UInt8].filled(32, 0_u8)
  Mem.volatile_write_u64(Ffi.ptr_add(mai.as_ptr, 16), 4194304_u64)
  mut mem4: UInt64 = 0_u64
  test.eq!(trusted(reason: "BugB 4MiB vkAllocateMemory") do Ffi.call[Int32](p_am, dev, mai.as_ptr, Ffi.null, Mem.addr_of(mem4)) end, sc.VK_SUCCESS)
  test.eq!(trusted(reason: "BugB vkBindBufferMemory") do Ffi.call[Int32](p_bb, dev, buf4, mem4, 0_u64) end, sc.VK_SUCCESS)
  mut mapped4: RawPtr = Ffi.null
  test.eq!(trusted(reason: "BugB 4MiB vkMapMemory") do Ffi.call[Int32](p_mm, dev, mem4, 0_u64, 4194304_u64, 0_u32, Mem.addr_of(mapped4)) end, sc.VK_SUCCESS)
  Mem.volatile_write_u8(mapped4, 0xA5_u8)
  Mem.volatile_write_u8(Ffi.ptr_add(mapped4, 4194303), 0x5A_u8)
  test.eq!(Mem.volatile_read_u8(Ffi.ptr_add(mapped4, 4194303)), 0x5A_u8)

  # 6-arg vkCreateComputePipelines must NOT overwrite pCreateInfos & must write non-zero pipeline handle!
  mut dummy_ci = Array[UInt8].filled(96, 0_u8)
  mut pipe_h: UInt64 = 0_u64
  test.eq!(trusted(reason: "BugB 6-arg vkCreateComputePipelines") do Ffi.call[Int32](p_ccp, dev, 0_u64, 1_u32, dummy_ci.as_ptr, Ffi.null, Mem.addr_of(pipe_h)) end, sc.VK_SUCCESS)
  assert(pipe_h != 0_u64)
  test.eq!(Mem.volatile_read_u64(dummy_ci.as_ptr), 0_u64)

  # Direct coverage of cdylib_vk_state helpers
  assert(vkst.cstr_eq?(n_cbuf.as_ptr, "vkCreateBuffer"))
  assert(vkst.cstr_starts_with?(n_cbuf.as_ptr, "vkCreate"))
  vkst.acquire_lock!
  vkst.init_debug_mask!
  _ = vkst.debug_mask
  vkst.init_default_snapshot_if_needed!
  _ = vkst.snapshot_qf_count
  _ = vkst.next_obj_handle
  _ = vkst.alloc_seq_id!
  _ = vkst.inst_ctx_id
  _ = vkst.dev_ctx_id
  _ = vkst.dev_slot_u8
  _ = vkst.next_mem_slot!
  _ = vkst.next_buf_slot!
  _ = vkst.next_fence_slot!
  _ = vkst.next_swapchain_idx!
  _ = vkst.transport_kind
  _ = vkst.live_connected?
  _ = vkst.hv_mem_type
  _ = vkst.coherent_shm_enabled?
  _ = vkst.coherent_shm_mt
  _ = vkst.load_raw_shm
  _ = vkst.init_inst_handle
  _ = vkst.init_phys_handle
  _ = vkst.init_queue_handle
  cb_h = vkst.alloc_cmd_handle
  cbs = vkst.cb_slot_from_ptr(cb_h)
  vkst.reset_cb_ring!(cbs)
  test.eq!(vkst.last_cb_slot, cbs)
  vkst.push_recorded_cmd_for!(cbs, vkst.REC_OP_DISPATCH, 1_u64, 1_u64, 1_u64, 0_u64, 0_u64)
  test.eq!(vkst.cmd_ring_count_for(cbs), 1_u32)
  _ = vkst.read_cmd_ring_entry_for(cbs, 0)
  off_pc = vkst.stash_push_constants!(pc_data.as_ptr, 16_u32)
  test.eq!(vkst.read_push_constants_slice(off_pc, 16_u32).size, 16_u64)
  vkst.reset_cb_ring!(cbs)
  _ = vkst.lease_or_bump_shm_slab!(4096_u64)
  vkst.advance_shm_slab_cursor!(0_u64)
  vkst.set_inst_ctx_id!(0_u64)
  vkst.store_tcp_transport!(-1_i32, 2_u64, 0_u64, 0_u64)
  vkst.store_raw_shm!(vkst.load_raw_shm)
  vkst.close_live_transport_and_shadows!
  vkst.clear_dev_ctx!
  _ = vkst.live_call_rpc!(op.OP_CTRL_PING, 0_u64, pc_data.as_bytes)
  _ = vkst.live_send_async!(op.OP_CTRL_PING, 0_u64, pc_data.as_bytes)
  _ = vkst.live_read_vk_memory_chunk_into_ptr!(0_u64, pc_data.as_bytes, Ffi.null, 0_u64)
  vkst.write_ptr_out(Ffi.null, Ffi.null)
  vkst.write_cstr_to_ptr(Ffi.null, 0, "")
  vkst.copy_fixed256_to_ptr(Ffi.null, Ffi.null)
  mut ext_b = Array[UInt8].filled(260, 0_u8)
  vkst.write_ext_entry(ext_b.as_ptr, 0_u32, "VK_TEST", 1_u32)
  mut props_b = Array[UInt8].filled(824, 0_u8)
  vkst.fill_snapshot_props(props_b.as_ptr)
  vkst.fill_snapshot_pnext_node(props_b.as_ptr, 0_u32, 16)
  mut feats_b = Array[UInt8].filled(256, 0_u8)
  vkst.fill_snapshot_features(feats_b.as_ptr)
  vkst.fill_snapshot_features_pnext_node(feats_b.as_ptr, vko.VK_STYPE_PHYS_DEV_VULKAN_1_2_FEATURES, 16)
  _ = vkst.mem_type_flags(0_u32)
  mut mp_b = Array[UInt8].filled(520, 0_u8)
  vkst.fill_snapshot_mem_props(mp_b.as_ptr)
  mut qf_b = Array[UInt8].filled(24, 0_u8)
  vkst.copy_snapshot_queue_families(qf_b.as_ptr, 1_u32, 24, 0)
  vkst.record_mem_slot!(0x999_u64, 0_u64, 4096_u64, vkst.MEM_FLAG_SHM | vkst.MEM_FLAG_HOST_COHERENT)
  mslot = vkst.find_mem_slot(0x999_u64)
  assert(mslot >= 0)
  vkst.set_mem_mapped!(mslot, true)
  vkst.set_mem_ptr!(mslot, 0_u64)
  _ = vkst.mem_slot_info(mslot)
  vkst.free_mem_slot!(mslot)
  vkst.record_buf_slot!(0x888_u64, 8192_u64)
  bslot = vkst.find_buf_slot(0x888_u64)
  test.eq!(vkst.buf_slot_size(bslot), 8192_u64)
  vkst.bind_buf_slot!(bslot, 0x777_u64, 0_u64)
  test.eq!(vkst.buf_slot_mem(bslot), 0x777_u64)
  vkst.clear_buf_slot!(bslot)
  vkst.record_img_slot!(0x555_u64, 3686400_u64, 4096_u64, 0xFF_u32, 1280_u32, 720_u32, 37_u32)
  islot = vkst.find_img_slot(0x555_u64)
  assert(islot >= 0)
  test.eq!(vkst.img_slot_info(islot).mem_size, 3686400_u64)
  vkst.clear_img_slot!(islot)
  vkmem.flush_all_coherent_shadows_locked!
  vkmem.invalidate_all_coherent_shadows_locked!
  _ = vkst.init_dev_handle(1_u8, 0_u64)
  if sum_ok = vks.decode_create_context_resp_summary(build_mock_vk_create_ctx_resp(1_u64, "Mock").as_bytes)
    vkst.store_live_snapshot!(sum_ok)
  end
  vkst.release_lock!

  p_dd = cvk.cdylib_vk_get_device_proc_addr(dev, n_dd.as_ptr)
  p_di = cvk.cdylib_vk_icd_get_instance_proc_addr(inst, n_di.as_ptr)
  trusted(reason: "BugB teardown") do
    Ffi.call[Int64](p_db, dev, buf4, Ffi.null)
    Ffi.call[Int64](p_fm, dev, mem4, Ffi.null)
    Ffi.call[Int64](p_dd, dev, Ffi.null)
    Ffi.call[Int64](p_di, inst, Ffi.null)
  end
end

def test_wave2_five_vk_fixes_and_coverage!
  # 1. Verified chunk math (Bug #2 + Fase 1.1: 4 MiB+8B H2G BulkArena never overflows!)
  test.eq!(vko.vk_shm_safe_chunk_bytes(2097152_u64, 2097152_u64), 1048320_u64)
  test.eq!(vko.vk_shm_safe_chunk_bytes(8192_u64, 8192_u64), 4096_u64)
  # Formally verified `vk_shm_bounded_chunk_bytes` proves `res + header <= min(g2h, h2g)/2` even at 8 KiB & 8 MiB
  test.eq!(vko.vk_shm_bounded_chunk_bytes(8192_u64, 8192_u64, 8_u64), 3840_u64)
  assert(vko.vk_shm_bounded_chunk_bytes(8192_u64, 8192_u64, 8_u64) + 8_u64 <= 4096_u64)
  test.eq!(vko.vk_shm_bounded_chunk_bytes(2097152_u64, 2097152_u64, 8_u64), 1048320_u64)
  test.eq!(vko.vk_shm_bounded_chunk_bytes(8388608_u64, 8388608_u64, 8_u64), 4194048_u64)
  assert(vko.vk_shm_bounded_chunk_bytes(8388608_u64, 8388608_u64, 8_u64) + 8_u64 <= 4194304_u64)
  test.eq!(vko.vk_shm_bounded_chunk_bytes(16777216_u64, 16777216_u64, 8_u64), 4194048_u64)
  dummy_raw = tr.ShmRawTransport.new(
    broker_fd: -1_i32, shm_fd: -1_i32, shm_base: 0_u64, shm_len: 0_u64,
    queue_id: 0_u32, max_inline: 65536_u32, qt_off: 0_u64, cmd_off: 0_u64, cmd_cap: 65536_u64,
    comp_off: 0_u64, comp_cap: 65536_u64, ba_off: 0_u64, ba_sz: 4194304_u64,
    g2h_off: 0_u64, g2h_cap: 2097152_u64, h2g_off: 0_u64, h2g_cap: 2097152_u64,
    coh_heap_off: 0_u64, coh_heap_sz: 0_u64, slab_size: 0_u64, slab_count: 0_u32,
    active_features: 0_u64
  )
  test.eq!(tr.vk_shm_max_chunk_bytes(dummy_raw), 1048320_u64)
  small_raw = tr.ShmRawTransport.new(
    broker_fd: -1_i32, shm_fd: -1_i32, shm_base: 0_u64, shm_len: 0_u64,
    queue_id: 0_u32, max_inline: 65536_u32, qt_off: 0_u64, cmd_off: 0_u64, cmd_cap: 65536_u64,
    comp_off: 0_u64, comp_cap: 65536_u64, ba_off: 0_u64, ba_sz: 16384_u64,
    g2h_off: 0_u64, g2h_cap: 8192_u64, h2g_off: 0_u64, h2g_cap: 8192_u64,
    coh_heap_off: 0_u64, coh_heap_sz: 0_u64, slab_size: 0_u64, slab_count: 0_u32,
    active_features: 0_u64
  )
  test.eq!(tr.vk_shm_max_chunk_bytes(small_raw), 3840_u64)
  empty_b = Array[UInt8].new
  assert(tr.raw_shm_read_vk_memory_chunk_into_ptr!(dummy_raw, 1_u64, 1_u64, empty_b.as_bytes, Ffi.null, 0_u64, 0_u64, 0_u64).err?)

  # 2. All new vk_session encoders & decoders
  _ = vks.encode_create_image_req(1280_u32, 720_u32, 37_u32, 0x1F_u32, 0_u32, 1_u32, 1_u32, 1_u32)
  _ = vks.encode_bind_image_memory_req(1_u64, 2_u64, 0_u64)
  _ = vks.encode_create_image_view_req(1_u64, 37_u32, 1_u32)
  _ = vks.encode_create_sampler_req(1_u32, 1_u32, 0_u32)
  _ = vks.encode_create_render_pass_req(37_u32, 6_u32)
  _ = vks.encode_create_framebuffer_req(1_u64, 2_u64, 1280_u32, 720_u32)
  assert(vks.encode_create_graphics_pipeline_req(1_u64, 2_u64, 3_u64, 4_u64, "main").ok?)
  _ = vks.encode_create_semaphore_req(1_u32, 7_u64)
  _ = vks.encode_signal_semaphore_req(1_u64, 9_u64)
  mut sems = Array[UInt64].new; sems.push!(1_u64)
  mut vals = Array[UInt64].new; vals.push!(9_u64)
  mut stgs = Array[UInt64].new; stgs.push!(0x10000_u64)
  _ = vks.encode_wait_semaphores_req(sems, vals, 0_u32, 1000_u64)
  _ = vks.encode_create_query_pool_req(4_u32, 2_u32)
  _ = vks.encode_reset_query_pool_req(1_u64, 0_u32, 4_u32)
  _ = vks.encode_get_query_pool_results_req(1_u64, 0_u32, 2_u32, 16_u64, 8_u64, 1_u32)
  _ = vks.encode_wait_for_fences_multi_req(sems, true, 1000_u64)
  mut streams = Array[Array[UInt8]].new
  assert(vks.encode_queue_submit2_full_req(0_u32, 0_u32, 1_u64, 1_u64, sems, vals, stgs, sems, vals, stgs, streams).ok?)

  mut bw = pcodec.BinWriter.with_capacity(32_u64)
  bw.write_u64!(3686400_u64); bw.write_u64!(4096_u64); bw.write_u32!(0xFF_u32)
  mr_dec = vks.decode_raw_mem_reqs_resp(bw.as_bytes) or do assert(false); return end
  test.eq!(mr_dec.size, 3686400_u64)
  mut bw2 = pcodec.BinWriter.with_capacity(16_u64)
  bw2.write_i32!(0_i32); bw2.write_u64!(42_u64)
  sc_dec = vks.decode_semaphore_counter_resp(bw2.as_bytes) or do assert(false); return end
  test.eq!(sc_dec.value, 42_u64)
  mut bw3 = pcodec.BinWriter.with_capacity(16_u64)
  bw3.write_i32!(0_i32); _ = bw3.write_bytes!(empty_b.as_bytes)
  assert(vks.decode_query_pool_results_resp(bw3.as_bytes).ok?)

  # 3. All new CmdRecorder HCMD encoders
  mut rec = cmd.CmdRecorder.create(false, sc.VK_QUEUE_GRAPHICS_BIT)
  assert(rec.begin!(0_u16))
  assert(rec.pipeline_barrier_global!(0x10000_u32, 0x10000_u32, 0x10000_u32, 0x18000_u32))
  assert(rec.pipeline_barrier_image!(0x10000_u32, 0x10000_u32, 0_u32, 0x1000_u32, 10_u64, 0_u32, 7_u32))
  assert(rec.copy_buffer_to_image!(1_u64, 10_u64, 7_u32, 1280_u32, 720_u32, 1_u32))
  assert(rec.copy_image_to_buffer!(10_u64, 2_u64, 3_u64, 6_u32, 1280_u32, 720_u32, 1_u32))
  assert(rec.copy_image!(10_u64, 11_u64, 6_u32, 7_u32, 64_u32, 64_u32, 1_u32))
  assert(rec.blit_image!(10_u64, 11_u64, 6_u32, 7_u32, 64_u32, 64_u32, 32_u32, 32_u32, 1_u32, 0_u32))
  assert(rec.clear_color_image!(10_u64, 7_u32, 0_u32, 0_u32, 0_u32, vko.VK_F32_ONE_BITS, 1_u32))
  assert(rec.begin_render_pass!(20_u64, 21_u64, 1280_u32, 720_u32, 0_u32, 0_u32, 0_u32, vko.VK_F32_ONE_BITS))
  assert(rec.set_viewport_raw!(0_u32, 0_u32, 1280_u32, 720_u32, 0_u32, vko.VK_F32_ONE_BITS))
  assert(rec.set_scissor_raw!(0_u32, 0_u32, 1280_u32, 720_u32))
  assert(rec.bind_vertex_buffer!(0_u32, 1_u64, 0_u64))
  assert(rec.bind_index_buffer!(2_u64, 0_u64, 0_u32))
  assert(rec.end_render_pass!)
  assert(rec.reset_query_pool!(30_u64, 0_u32, 2_u32))
  assert(rec.write_timestamp_replay!(30_u64, 0x10000_u32, 0_u32))
  mut dyns = Array[UInt32].with_capacity(2_u64)
  dyns.push!(256_u32); dyns.push!(512_u32)
  assert(rec.bind_descriptor_sets_dyn!(0_u32, 0_u32, 10_u64, 20_u64, dyns))
  assert(rec.dispatch_indirect!(50_u64, 16_u64))
  assert(rec.set_event!(40_u64, 0x10000_u32))
  assert(rec.reset_event!(40_u64, 0x10000_u32))
  assert(rec.wait_event!(40_u64, 0x10000_u32, 0x10000_u32))
  assert(rec.end_recording!.ok?)

  # 3b. Direct coverage of queue handle (qf, qi), pending-readback gate, update-buf staging, and real subgroupSize
  qh = vkst.init_queue_handle_for(2_u32, 3_u32)
  test.eq!(vkst.queue_family_from_ptr(qh), 2_u32)
  test.eq!(vkst.queue_index_from_ptr(qh), 3_u32)
  vkst.mark_gpu_pending_readback!(true)
  assert(vkst.gpu_pending_readback?)
  vkst.mark_gpu_pending_readback!(false)
  assert(!vkst.gpu_pending_readback?)
  mut ub_in = Array[UInt8].filled(16, 0x7E_u8)
  ub_off = vkst.stash_update_buf_bytes!(ub_in.as_ptr, 16_u32)
  ub_out = vkst.read_update_buf_slice(ub_off, 16_u32)
  test.eq!(ub_out.size, 16_u64)
  test.eq!(ub_out[0], 0x7E_u8)
  assert(!Ffi.null?(vkcmd.resolve_cmd_proc(cstr_buf("vkCmdUpdateBuffer").as_ptr)))
  assert(!Ffi.null?(vkcmd.resolve_cmd_proc(cstr_buf("vkCmdDispatchIndirect").as_ptr)))

  # 4. Bug #1 (VkImage 1280x720 MemReqs != 4096) & Bug #5 (Features2 pNext chain!) & sync procs
  n_ci = cstr_buf("vkCreateInstance")
  n_epd = cstr_buf("vkEnumeratePhysicalDevices")
  n_cd = cstr_buf("vkCreateDevice")
  n_f2 = cstr_buf("vkGetPhysicalDeviceFeatures2")
  n_cimg = cstr_buf("vkCreateImage")
  n_dimg = cstr_buf("vkDestroyImage")
  n_imr = cstr_buf("vkGetImageMemoryRequirements")
  n_gfs = cstr_buf("vkGetFenceStatus")
  n_dd = cstr_buf("vkDestroyDevice")
  n_di = cstr_buf("vkDestroyInstance")
  assert(!Ffi.null?(vkso.resolve_sync_obj_proc(n_gfs.as_ptr)))

  mut inst: RawPtr = Ffi.null
  p_ci = cvk.cdylib_vk_icd_get_instance_proc_addr(Ffi.null, n_ci.as_ptr)
  test.eq!(trusted(reason: "W2 vkCreateInstance") do Ffi.call[Int32](p_ci, Ffi.null, Ffi.null, Mem.addr_of(inst)) end, sc.VK_SUCCESS)
  p_epd = cvk.cdylib_vk_icd_get_instance_proc_addr(inst, n_epd.as_ptr)
  mut pcnt: UInt32 = 1_u32
  mut phys: RawPtr = Ffi.null
  test.eq!(trusted(reason: "W2 vkEnumeratePhysicalDevices") do Ffi.call[Int32](p_epd, inst, Mem.addr_of(pcnt), Mem.addr_of(phys)) end, sc.VK_SUCCESS)

  # Bug #5: Features2 -> Vulkan12Features -> Vulkan13Features pNext chain!
  mut f13 = Array[UInt8].filled(96, 0_u8)
  Mem.volatile_write_u32(f13.as_ptr, vko.VK_STYPE_PHYS_DEV_VULKAN_1_3_FEATURES)
  mut f12 = Array[UInt8].filled(224, 0_u8)
  Mem.volatile_write_u32(f12.as_ptr, vko.VK_STYPE_PHYS_DEV_VULKAN_1_2_FEATURES)
  Mem.volatile_write_u64(Ffi.ptr_add(f12.as_ptr, 8), ffi.ptr_to_u64(f13.as_ptr))
  mut f2 = Array[UInt8].filled(256, 0_u8)
  Mem.volatile_write_u64(Ffi.ptr_add(f2.as_ptr, 8), ffi.ptr_to_u64(f12.as_ptr))
  p_f2 = cvk.cdylib_vk_icd_get_instance_proc_addr(inst, n_f2.as_ptr)
  trusted(reason: "W2 vkGetPhysicalDeviceFeatures2") do Ffi.call[Int64](p_f2, phys, f2.as_ptr) end
  test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(f12.as_ptr, 16 + vko.VK_VK12_FEAT_OFF_TIMELINE_SEM)), 1_u32)
  test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(f12.as_ptr, 16 + vko.VK_VK12_FEAT_OFF_BDA)), 1_u32)
  test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(f13.as_ptr, 16 + vko.VK_VK13_FEAT_OFF_SYNC2)), 1_u32)
  test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(f13.as_ptr, 16 + vko.VK_VK13_FEAT_OFF_DYNAMIC_RENDERING)), 1_u32)

  # FormatProperties2 + FormatProperties3 pNext chain
  n_fmt2 = cstr_buf("vkGetPhysicalDeviceFormatProperties2")
  p_fmt2 = cvk.cdylib_vk_icd_get_instance_proc_addr(inst, n_fmt2.as_ptr)
  mut fp3_buf = Array[UInt8].filled(40, 0_u8)
  Mem.volatile_write_u32(fp3_buf.as_ptr, vko.VK_STYPE_FORMAT_PROPERTIES_3)
  mut fp2_buf = Array[UInt8].filled(32, 0_u8)
  Mem.volatile_write_u64(Ffi.ptr_add(fp2_buf.as_ptr, 8), ffi.ptr_to_u64(fp3_buf.as_ptr))
  trusted(reason: "invoke vkGetPhysicalDeviceFormatProperties2 + FormatProperties3") do
    Ffi.call[Int64](p_fmt2, phys, 44_i32, fp2_buf.as_ptr)
  end
  test.eq!(Mem.volatile_read_u64(Ffi.ptr_add(fp3_buf.as_ptr, 16 + vko.VK_FMT_PROPS3_OFF_OPTIMAL)), 0x1FFF_u64)

  # Bug #1: 1280x720 RGBA8 VkImage -> vkGetImageMemoryRequirements MUST be >= 3,686,400 (NOT 4096!)
  p_cd = cvk.cdylib_vk_icd_get_instance_proc_addr(inst, n_cd.as_ptr)
  mut dev: RawPtr = Ffi.null
  test.eq!(trusted(reason: "W2 vkCreateDevice") do Ffi.call[Int32](p_cd, phys, Ffi.null, Ffi.null, Mem.addr_of(dev)) end, sc.VK_SUCCESS)

  # Verify vkGetDescriptorSetLayoutSupport + VariableDescriptorCountLayoutSupport (Mesa 26.2 Zink zink_context_create)
  n_dsls = cstr_buf("vkGetDescriptorSetLayoutSupport")
  p_dsls = cvk.cdylib_vk_get_device_proc_addr(dev, n_dsls.as_ptr)
  mut dsl_var = Array[UInt8].filled(24, 0_u8)
  Mem.volatile_write_u32(dsl_var.as_ptr, vko.VK_STYPE_DSL_VAR_COUNT_SUPPORT)
  mut dsl_supp = Array[UInt8].filled(24, 0_u8)
  Mem.volatile_write_u64(Ffi.ptr_add(dsl_supp.as_ptr, 8), ffi.ptr_to_u64(dsl_var.as_ptr))
  trusted(reason: "invoke vkGetDescriptorSetLayoutSupport") do
    Ffi.call[Int64](p_dsls, dev, Ffi.null, dsl_supp.as_ptr)
  end
  test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(dsl_supp.as_ptr, 16)), 1_u32)
  test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(dsl_var.as_ptr, 16)), 65536_u32)
  p_cimg = cvk.cdylib_vk_get_device_proc_addr(dev, n_cimg.as_ptr)
  p_dimg = cvk.cdylib_vk_get_device_proc_addr(dev, n_dimg.as_ptr)
  p_imr = cvk.cdylib_vk_get_device_proc_addr(dev, n_imr.as_ptr)
  mut img_ci = Array[UInt8].filled(88, 0_u8)
  Mem.volatile_write_u32(Ffi.ptr_add(img_ci.as_ptr, 16 + vko.VK_IMG_CI_OFF_FORMAT), 37_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(img_ci.as_ptr, 16 + vko.VK_IMG_CI_OFF_EXTENT_W), 1280_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(img_ci.as_ptr, 16 + vko.VK_IMG_CI_OFF_EXTENT_H), 720_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(img_ci.as_ptr, 16 + vko.VK_IMG_CI_OFF_MIP_LEVELS), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(img_ci.as_ptr, 16 + vko.VK_IMG_CI_OFF_ARRAY_LAYERS), 1_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(img_ci.as_ptr, 16 + vko.VK_IMG_CI_OFF_SAMPLES), 1_u32)
  mut img_h: UInt64 = 0_u64
  test.eq!(trusted(reason: "W2 vkCreateImage 1280x720") do Ffi.call[Int32](p_cimg, dev, img_ci.as_ptr, Ffi.null, Mem.addr_of(img_h)) end, sc.VK_SUCCESS)
  assert(img_h != 0_u64)
  mut imr = Array[UInt8].filled(24, 0_u8)
  trusted(reason: "W2 vkGetImageMemoryRequirements") do Ffi.call[Int64](p_imr, dev, img_h, imr.as_ptr) end
  assert(Mem.volatile_read_u64(imr.as_ptr) >= 3686400_u64)

  p_dd = cvk.cdylib_vk_get_device_proc_addr(dev, n_dd.as_ptr)
  p_di = cvk.cdylib_vk_icd_get_instance_proc_addr(inst, n_di.as_ptr)
  trusted(reason: "W2 teardown") do
    Ffi.call[Int64](p_dimg, dev, img_h, Ffi.null)
    Ffi.call[Int64](p_dd, dev, Ffi.null)
    Ffi.call[Int64](p_di, inst, Ffi.null)
  end
end

def test_wave4_extended_wire_wsi_secondary_cb_and_coverage!
  # 1. Extended `#379`/`#382` vk_session wire encoders (exact byte lengths)
  img_req = vks.encode_create_image_ext_req(256_u32, 256_u32, 37_u32, 0x1F_u32, 16_u32, 2_u32, 9_u32, 8_u32, 1_u32, 0x10_u32)
  test.eq!(img_req.size, 40_u64)
  iv_req = vks.encode_create_image_view_ext_req(10_u64, 37_u32, 1_u32, 4_u32, 0_u32, 9_u32, 0_u32, 8_u32, 3_u32, 4_u32, 5_u32, 6_u32)
  test.eq!(iv_req.size, 52_u64)
  samp_req = vks.encode_create_sampler_ext_req(1_u32, 1_u32, 0_u32, 1_u32, 0_u32, 0x447A0000_u32)
  test.eq!(samp_req.size, 24_u64)
  rp_req = vks.encode_create_render_pass_ext_req(37_u32, 6_u32, 1_u32, 0_u32, 0_u32, 126_u32, 1_u32, 0_u32, 1_u32, 0_u32, 1_u32, 3_u32)
  test.eq!(rp_req.size, 48_u64)
  mut extra_ivs = Array[UInt64].new; extra_ivs.push!(22_u64)
  fb_req = vks.encode_create_framebuffer_ext_req(1_u64, 21_u64, 128_u32, 128_u32, extra_ivs, 1_u32)
  test.eq!(fb_req.size, 40_u64)
  mut spec_t = Array[UInt32].new; spec_t.push!(0_u32); spec_t.push!(0_u32); spec_t.push!(4_u32)
  mut spec_d = Array[UInt8].filled(4, 7_u8)
  assert(vks.encode_create_compute_pipeline_ext_req(1_u64, 2_u64, "main", spec_t, spec_d.as_bytes).ok?)
  mut fixed = Array[UInt32].filled(38, 0_u32)
  mut vbs = Array[UInt32].new; vbs.push!(0_u32); vbs.push!(16_u32); vbs.push!(0_u32)
  mut vas = Array[UInt32].new; vas.push!(0_u32); vas.push!(0_u32); vas.push!(106_u32); vas.push!(0_u32)
  mut dyns = Array[UInt32].new; dyns.push!(0_u32)
  assert(vks.encode_create_graphics_pipeline_ext_req(1_u64, 2_u64, 3_u64, 4_u64, "main", fixed, vbs, vas, dyns, spec_t, spec_d.as_bytes).ok?)

  # 2. Pipeline parser helpers (`cdylib_vk_pipeline`)
  test.eq!(vkpipe.read_cstr_bounded(cstr_buf("entry_main").as_ptr, 64), "entry_main")
  sp_empty = vkpipe.parse_spec_info(0_u64)
  test.eq!(sp_empty.triples.size, 0_u64)
  mut cp_ci = Array[UInt8].filled(96, 0_u8)
  Mem.volatile_write_u64(Ffi.ptr_add(cp_ci.as_ptr, 16 + vko.VK_COMPUTE_PIPE_CI_OFF_STAGE_MODULE), 10_u64)
  Mem.volatile_write_u64(Ffi.ptr_add(cp_ci.as_ptr, 16 + vko.VK_COMPUTE_PIPE_CI_OFF_LAYOUT), 20_u64)
  assert(vkpipe.encode_live_compute_pipeline_ci(cp_ci.as_ptr, 16).ok?)
  mut gp_ci = Array[UInt8].filled(144, 0_u8)
  assert(vkpipe.encode_live_graphics_pipeline_ci(gp_ci.as_ptr, 16).none?)

  # 3. Extended CmdRecorder `#379` emitters + raw staging & secondary CB inline copy
  mut rec = cmd.CmdRecorder.create(false, sc.VK_QUEUE_GRAPHICS_BIT)
  assert(rec.begin!(0_u16))
  assert(rec.begin_end_query!(10_u64, 0_u32, 0_u32))
  assert(rec.begin_end_query!(10_u64, 0_u32, 0x80000000_u32))
  assert(rec.pipeline_barrier_image_ext!(0x10000_u32, 0x10000_u32, 0_u32, 0x1000_u32, 10_u64, 0_u32, 3_u32, 2_u32, 0_u32, 1_u32, 0_u32, 1_u32))
  assert(rec.begin_render_pass_ext!(20_u64, 21_u64, 64_u32, 64_u32, 0_u32, 0_u32, 0_u32, vko.VK_F32_ONE_BITS, 1_u32, vko.VK_F32_ONE_BITS, 0_u32))
  assert(rec.copy_buffer_to_image_ext!(1_u64, 2_u64, 7_u32, 32_u32, 32_u32, 1_u32, 64_u64, 64_u32, 32_u32, 1_u32, 0_u32, 1_u32, 4_u32, 4_u32, 0_u32, 1_u32))
  assert(rec.copy_image_to_buffer_ext!(2_u64, 6_u32, 1_u64, 9_u64, 32_u32, 32_u32, 1_u32, 0_u64, 32_u32, 32_u32, 0_u32, 0_u32, 1_u32, 0_u32, 0_u32, 0_u32, 1_u32))
  assert(rec.copy_image_ext!(2_u64, 3_u64, 6_u32, 7_u32, 16_u32, 16_u32, 1_u32, 1_u32, 0_u32, 0_u32, 1_u32, 0_u32, 0_u32, 0_u32, 0_u32, 0_u32, 1_u32, 4_u32, 4_u32, 0_u32))
  assert(rec.blit_image_ext!(2_u64, 3_u64, 6_u32, 7_u32, 32_u32, 32_u32, 32_u32, 32_u32, 1_u32, 1_u32, 0_u32, 0_u32, 0_u32, 32_u32, 32_u32, 1_u32, 0_u32, 32_u32, 0_u32, 32_u32, 0_u32, 1_u32, 0_u32, 0_u32, 0_u32, 0_u32, 1_u32))
  assert(rec.clear_color_image_ext!(2_u64, 7_u32, 0_u32, 0_u32, 0_u32, vko.VK_F32_ONE_BITS, 1_u32, 1_u32, 2_u32, 0_u32, 1_u32))
  assert(rec.draw_indirect!(5_u64, 0_u64, 2_u32, 16_u32))
  assert(rec.draw_indexed_indirect!(5_u64, 0_u64, 2_u32, 20_u32))
  assert(rec.set_depth_bias!(0_u32, 0_u32, vko.VK_F32_ONE_BITS))
  assert(rec.set_blend_constants!(0_u32, 0_u32, 0_u32, vko.VK_F32_ONE_BITS))
  assert(rec.set_stencil_mask_ref!(2_u32, 3_u32, 0xFF_u32))
  assert(rec.set_line_width!(vko.VK_F32_ONE_BITS))
  assert(rec.push_raw_hcmd_record!(0x003D_u16, spec_d.as_bytes, 0_u64, 0_u64))
  assert(rec.end_recording!.ok?)

  # 4. Extended cmd staging ring + secondary CB inline copy + WSI resolver
  ext_off = vkst.stash_ext_cmd_bytes!(spec_d.as_bytes)
  ext_out = vkst.read_ext_cmd_slice(ext_off, 4_u32)
  test.eq!(ext_out.size, 4_u64)
  test.eq!(ext_out[0], 7_u8)
  vkst.reset_cb_ring!(1)
  vkst.reset_cb_ring!(2)
  vkst.push_recorded_cmd_for!(2, vkst.REC_OP_DRAW, 3_u64, 1_u64, 0_u64, 0_u64, 0_u64)
  vkst.copy_cb_cmds_into!(2, 1)
  test.eq!(vkst.cmd_ring_count_for(1), 1_u32)
  assert(!Ffi.null?(vkwsi.resolve_wsi_proc(cstr_buf("vkCreateSwapchainKHR").as_ptr)))
  assert(!Ffi.null?(vkwsi.resolve_wsi_proc(cstr_buf("vkAcquireNextImageKHR").as_ptr)))
  assert(!Ffi.null?(vkwsi.resolve_wsi_proc(cstr_buf("vkQueuePresentKHR").as_ptr)))
  assert(!Ffi.null?(vkcmd.resolve_cmd_proc(cstr_buf("vkCmdExecuteCommands").as_ptr)))
  assert(!Ffi.null?(vkcmd.resolve_cmd_proc(cstr_buf("vkCmdBeginQuery").as_ptr)))
  assert(!Ffi.null?(vkcmd.resolve_cmd_proc(cstr_buf("vkCmdSetEvent2").as_ptr)))
  assert(!Ffi.null?(vkso.resolve_sync_obj_proc(cstr_buf("vkGetPipelineCacheData").as_ptr)))

  # 5. Wave 4b regression: 300-command CB (> 64), > 4096B push constants (no wrap clobber), and vkGetPipelineCacheData
  test.eq!(vkst.MAX_TRACKED_OBJS, 1024)
  test.eq!(vkst.MAX_CB_SLOTS, 256)
  test.eq!(vkst.CMDS_PER_CB, 1024)
  test.eq!(vkst.PUSH_CONST_STAGE_CAP, 65536_u64)
  vkst.reset_cb_ring!(5)
  mut pc_first_off: UInt32 = 0_u32
  mut pc_last_off: UInt32 = 0_u32
  for ci in 0...300
    mut pc16 = Array[UInt8].filled(16, (ci % 251).to_u8)
    po = vkst.stash_push_constants!(pc16.as_ptr, 16_u32)
    if ci == 0 then pc_first_off = po end
    if ci == 299 then pc_last_off = po end
    vkst.push_recorded_cmd_for!(5, vkst.REC_OP_DISPATCH, (ci + 1).to_u64, 1_u64, 1_u64, 0_u64, 0_u64)
  end
  test.eq!(vkst.cmd_ring_count_for(5), 300_u32)
  test.eq!(vkst.read_cmd_ring_entry_for(5, 299).a0, 300_u64)
  assert(pc_first_off != pc_last_off)
  sl0 = vkst.read_push_constants_slice(pc_first_off, 16_u32)
  sl1 = vkst.read_push_constants_slice(pc_last_off, 16_u32)
  test.eq!(sl0[0], 0_u8)
  test.eq!(sl1[0], (299 % 251).to_u8)
  vkst.reset_cb_ring!(5)

  mut pcd_hdr = Array[UInt8].filled(32, 0_u8)
  vkst.fill_pipeline_cache_header(pcd_hdr.as_ptr)
  test.eq!(Mem.volatile_read_u32(pcd_hdr.as_ptr), 32_u32)
  test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(pcd_hdr.as_ptr, 4)), 1_u32)
  p_gpcd = vkso.resolve_sync_obj_proc(cstr_buf("vkGetPipelineCacheData").as_ptr)
  mut pc_sz: UInt64 = 0_u64
  test.eq!(trusted(reason: "vkGetPipelineCacheData size query") do Ffi.call[Int32](p_gpcd, Ffi.null, 1_u64, Mem.addr_of(pc_sz), Ffi.null) end, sc.VK_SUCCESS)
  test.eq!(pc_sz, 32_u64)
  mut pc_small: UInt64 = 8_u64
  mut pc_out = Array[UInt8].filled(32, 0_u8)
  test.eq!(trusted(reason: "vkGetPipelineCacheData small cap") do Ffi.call[Int32](p_gpcd, Ffi.null, 1_u64, Mem.addr_of(pc_small), pc_out.as_ptr) end, sc.VK_INCOMPLETE)
  test.eq!(pc_small, 0_u64)
  test.eq!(trusted(reason: "vkGetPipelineCacheData full read") do Ffi.call[Int32](p_gpcd, Ffi.null, 1_u64, Mem.addr_of(pc_sz), pc_out.as_ptr) end, sc.VK_SUCCESS)
  test.eq!(Mem.volatile_read_u32(pc_out.as_ptr), 32_u32)
  test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(pc_out.as_ptr, 4)), 1_u32)

  # 6. `#415` defense-in-depth: lease_or_bump_shm_slab! MUST return None when coh_heap_off == 0 or slab_count == 0
  vkst.acquire_lock!
  vkst.store_raw_shm!(tr.ShmRawTransport.new(
    broker_fd: -1_i32, shm_fd: -1_i32, shm_base: 0_u64, shm_len: 64_u64 * MIB,
    queue_id: 0_u32, max_inline: 65536_u32, qt_off: 0_u64, cmd_off: 0_u64, cmd_cap: 65536_u64,
    comp_off: 0_u64, comp_cap: 65536_u64, ba_off: 0_u64, ba_sz: 0_u64,
    g2h_off: 0_u64, g2h_cap: 0_u64, h2g_off: 0_u64, h2g_cap: 0_u64,
    coh_heap_off: 0_u64, coh_heap_sz: 32_u64 * MIB, slab_size: 16777216_u64, slab_count: 2_u32,
    active_features: 0_u64
  ))
  assert(vkst.lease_or_bump_shm_slab!(4096_u64).none?)
  vkst.close_live_transport_and_shadows!
  vkst.release_lock!
end

def main -> Int32
  test_amd_intel_nvidia_driver_id_resolution!
  test_cdylib_vk_exports_and_lifecycle!
  test_cdylib_vk_live_shm_broker_and_bulk_arena!
  test_bug_b_4mib_buffer_compute_pipelines_and_helpers!
  test_wave2_five_vk_fixes_and_coverage!
  test_wave4_extended_wire_wsi_secondary_cb_and_coverage!
  0_i32
end

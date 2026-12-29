# Unit & C-ABI Dispatch Tests for `src/cdylib_vk.dm` (Live Vulkan 1.3 Shared Library)
#
# Kept in its own test binary (separate from `icd_abi.dm`) so its `#[export("vk*")]`
# C-ABI symbols never collide with the freestanding `no_alloc` `icd_abi.dm` exports.

module CdylibVkTest

import std.test as test
import std.os as os
import std.os.ffi as ffi
import src.shadow_core as sc
import src.transport as tr
import src.cdylib_vk as cvk

def cstr_buf(s: StrView) -> Array[UInt8]
  mut a = Array[UInt8].with_capacity((s.size + 1).to_size)
  for i in 0...s.size
    a.push!(s.byte_at(i))
  end
  a.push!(0_u8)
  a
end

def test_cdylib_vk_exports_and_lifecycle!
  # Ensure offline fallback path is deterministic (never touches live port 9456)
  os.set_env!("HELIOS_HOST_ADDR", "127.0.0.1:1")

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
  mut vk12_buf = Array[UInt8].filled(16 + 528, 0_u8)
  mut vk11_buf = Array[UInt8].filled(16 + 64, 0_u8)
  # Link props2 -> vk12 (sType=52) -> vk11 (sType=50)
  Mem.volatile_write_u32(vk12_buf.as_ptr, 52_u32)
  Mem.volatile_write_u32(vk11_buf.as_ptr, 50_u32)
  Mem.volatile_write_u64(Ffi.ptr_add(props2_buf.as_ptr, 8), ffi.ptr_to_u64(vk12_buf.as_ptr))
  Mem.volatile_write_u64(Ffi.ptr_add(vk12_buf.as_ptr, 8), ffi.ptr_to_u64(vk11_buf.as_ptr))
  trusted(reason: "invoke vkGetPhysicalDeviceProperties2 with Vulkan12/11 pNext chain") do
    Ffi.call[Int64](p_props2, phys_ptr, props2_buf.as_ptr)
  end
  # driverID at offset 16 of vk12_buf should be non-zero (default 4)
  test.eq!(Mem.volatile_read_u32(Ffi.ptr_add(vk12_buf.as_ptr, 16)), 4_u32)
  # conformanceVersion[0] at offset 16+516=532 should be 1
  test.eq!(Mem.volatile_read_u8(Ffi.ptr_add(vk12_buf.as_ptr, 532)), 1_u8)

  # Compat physical device queries (tool properties count=0, format props, image format props, WSI)
  n_tools = cstr_buf("vkGetPhysicalDeviceToolProperties")
  p_tools = cvk.cdylib_vk_icd_get_physical_device_proc_addr(inst_ptr, n_tools.as_ptr)
  test.eq!(Ffi.null?(p_tools), false)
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

  # Verify VkTcpTransport raw fd roundtrip helper
  mut raw_t = tr.VkTcpTransport.from_raw_fd(42_i32, 7_u64, 3_u64)
  test.eq!(raw_t.next_seq_id, 7_u64)
  test.eq!(raw_t.active_features, 3_u64)
  test.eq!(raw_t.into_raw_fd!, 42_i32)
end

def main -> Int32
  test_cdylib_vk_exports_and_lifecycle!
  0_i32
end

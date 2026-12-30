# Helios Host — Vulkan Device Fault, Host-Pointer Properties, Buffers & Memory FFI Submodule
# Owns:    Raw VkDevice FFI helpers for VK_EXT_device_fault, VK_EXT_external_memory_host, buffers, BDA, and memory allocation/binding
# Flow:    vk_exec -> vk_exec_mem -> libvulkan.so.1
# Failure: enforces real minImportedHostPointerAlignment on host-pointer import; returns exact negative VkResult codes
# Debug:   modular split of vk_exec.dm keeping all Vulkan engine modules crisp and <= 650L

module HeliosHostVkExecMem

import std.core.endian as endian
import std.os.ffi as ffi
import gpu_backend as gpu
import vk_abi as abi

extern_spec("vkmem", link: "vulkan")
  def create_buffer(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_buf: RawPtr) -> Int32 as "vkCreateBuffer"
  def destroy_buffer(dev: RawPtr, buf: UInt64, p_alloc: RawPtr) as "vkDestroyBuffer"
  def get_buffer_mem_reqs(dev: RawPtr, buf: UInt64, p_reqs: RawPtr) as "vkGetBufferMemoryRequirements"
  def get_buffer_device_address(dev: RawPtr, p_info: RawPtr) -> UInt64 as "vkGetBufferDeviceAddress"
  def allocate_memory(dev: RawPtr, p_ai: RawPtr, p_alloc: RawPtr, p_mem: RawPtr) -> Int32 as "vkAllocateMemory"
  def free_memory(dev: RawPtr, mem: UInt64, p_alloc: RawPtr) as "vkFreeMemory"
  def bind_buffer_memory(dev: RawPtr, buf: UInt64, mem: UInt64, off: UInt64) -> Int32 as "vkBindBufferMemory"
  def bind_buffer_memory2(dev: RawPtr, cnt: UInt32, p_infos: RawPtr) -> Int32 as "vkBindBufferMemory2"
  def map_memory(dev: RawPtr, mem: UInt64, off: UInt64, size: UInt64, flags: UInt32, pp_data: RawPtr) -> Int32 as "vkMapMemory"
  def unmap_memory(dev: RawPtr, mem: UInt64) as "vkUnmapMemory"
  def flush_mapped_ranges(dev: RawPtr, cnt: UInt32, p_ranges: RawPtr) -> Int32 as "vkFlushMappedMemoryRanges"
  def invalidate_mapped_ranges(dev: RawPtr, cnt: UInt32, p_ranges: RawPtr) -> Int32 as "vkInvalidateMappedMemoryRanges"
end

pub def query_device_fault_info_raw!(dev_ptr: RawPtr, pfn_fault: UInt64) -> abi.VkDeviceFaultSnapshot
  pfn = abi.u64_to_raw(pfn_fault)
  mut counts = Array[UInt8].filled(32_u64, 0_u8)
  abi.put_u32!(mut counts, abi.VK_OFF_STYPE, abi.VK_STYPE_DEVICE_FAULT_COUNTS_EXT)
  rc1 = trusted(reason: "step 1 vkGetDeviceFaultInfoEXT") do Ffi.call[Int32](pfn, dev_ptr, counts.as_mut_ptr, Ffi.null) end
  if rc1 != abi.VK_SUCCESS && rc1 != abi.VK_INCOMPLETE
    return abi.VkDeviceFaultSnapshot.new(vk_result: rc1, description: "", address_info_count: 0_u32, vendor_info_count: 0_u32, vendor_binary_size: 0_u64)
  end
  cb = counts.as_bytes
  addr_cnt = gpu.clamp_device_fault_count(endian.read_le_u32(cb, 16_u64))
  vend_cnt = gpu.clamp_device_fault_count(endian.read_le_u32(cb, 20_u64))
  raw_vbin = endian.read_le_u64(cb, 24_u64)
  vbin_sz = if raw_vbin > 65536_u64 then 65536_u64 else raw_vbin end
  abi.put_u32!(mut counts, 16, addr_cnt); abi.put_u32!(mut counts, 20, vend_cnt); abi.put_u64!(mut counts, 24, vbin_sz)
  mut addr_buf = Array[UInt8].filled(if addr_cnt > 0_u32 then addr_cnt.to_u64 * 24_u64 else 24_u64 end, 0_u8)
  mut vend_buf = Array[UInt8].filled(if vend_cnt > 0_u32 then vend_cnt.to_u64 * 272_u64 else 272_u64 end, 0_u8)
  mut vbin_buf = Array[UInt8].filled(if vbin_sz > 0_u64 then vbin_sz else 8_u64 end, 0_u8)
  mut info = Array[UInt8].filled(296_u64, 0_u8)
  abi.put_u32!(mut info, abi.VK_OFF_STYPE, abi.VK_STYPE_DEVICE_FAULT_INFO_EXT)
  if addr_cnt > 0_u32 then abi.put_u64!(mut info, 272, ffi.ptr_to_u64(addr_buf.as_mut_ptr)) end
  if vend_cnt > 0_u32 then abi.put_u64!(mut info, 280, ffi.ptr_to_u64(vend_buf.as_mut_ptr)) end
  if vbin_sz > 0_u64 then abi.put_u64!(mut info, 288, ffi.ptr_to_u64(vbin_buf.as_mut_ptr)) end
  rc2 = trusted(reason: "step 2 vkGetDeviceFaultInfoEXT") do Ffi.call[Int32](pfn, dev_ptr, counts.as_mut_ptr, info.as_mut_ptr) end
  desc = abi.read_cstr(info.as_bytes, 16_u64, 256_u64)
  abi.VkDeviceFaultSnapshot.new(vk_result: rc2, description: take desc, address_info_count: addr_cnt, vendor_info_count: vend_cnt, vendor_binary_size: vbin_sz)
end

pub def query_host_ptr_mem_type_bits_raw(dev_ptr: RawPtr, pfn_hp: UInt64, min_align: UInt64, host_ptr: UInt64) -> Result[UInt32, Int32]
  eff_align = if min_align >= 4096_u64 && min_align <= 65536_u64 then min_align else 4096_u64 end
  return Err(abi.VK_ERROR_UNKNOWN) if !abi.vk_host_ptr_aligned?(host_ptr, eff_align)
  mut props = Array[UInt8].filled(24_u64, 0_u8)
  abi.put_u32!(mut props, abi.VK_OFF_STYPE, abi.VK_STYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT)
  rc = trusted(reason: "vkGetMemoryHostPointerPropertiesEXT") do
    Ffi.call[Int32](abi.u64_to_raw(pfn_hp), dev_ptr, abi.VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, abi.u64_to_raw(host_ptr), props.as_mut_ptr)
  end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u32(props.as_bytes, 16_u64)) else Err(rc) end
end

pub def create_buffer_ext_shm_raw!(dev_ptr: RawPtr, size: UInt64, safe_usage: UInt32, flags: UInt32) -> Result[UInt64, Int32]
  mut ext = Array[UInt8].filled(24_u64, 0_u8)
  abi.put_u32!(mut ext, abi.VK_OFF_STYPE, 1000072000_u32)
  abi.put_u32!(mut ext, 16, abi.VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT)
  ci = abi.build_buffer_create_info(size, safe_usage, flags, ffi.ptr_to_u64(ext.as_ptr))
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "vkCreateBuffer(COHERENT_SHM)") do vkmem.create_buffer(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def create_buffer_raw!(dev_ptr: RawPtr, size: UInt64, safe_usage: UInt32, flags: UInt32) -> Result[UInt64, Int32]
  ci = abi.build_buffer_create_info(size, safe_usage, flags, 0_u64)
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "vkCreateBuffer") do vkmem.create_buffer(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def destroy_buffer_raw!(dev_ptr: RawPtr, buf: UInt64)
  return if buf == 0_u64
  trusted(reason: "vkDestroyBuffer") do vkmem.destroy_buffer(dev_ptr, buf, Ffi.null) end
end

pub def get_buffer_mem_reqs_raw(dev_ptr: RawPtr, buf: UInt64) -> abi.VkMemRequirements
  return abi.VkMemRequirements.new(size: 0_u64, alignment: 1_u64, memory_type_bits: 0_u32) if buf == 0_u64
  mut reqs = Array[UInt8].filled(24_u64, 0_u8)
  trusted(reason: "vkGetBufferMemoryRequirements") do vkmem.get_buffer_mem_reqs(dev_ptr, buf, reqs.as_mut_ptr) end
  rb = reqs.as_bytes
  abi.VkMemRequirements.new(size: endian.read_le_u64(rb, 0_u64), alignment: endian.read_le_u64(rb, 8_u64), memory_type_bits: endian.read_le_u32(rb, 16_u64))
end

pub def get_buffer_device_address_raw(dev_ptr: RawPtr, buf: UInt64) -> UInt64
  mut info = Array[UInt8].filled(24_u64, 0_u8)
  abi.put_u32!(mut info, abi.VK_OFF_STYPE, abi.VK_STYPE_BUFFER_DEVICE_ADDRESS_INFO)
  abi.put_u64!(mut info, 16, buf)
  trusted(reason: "vkGetBufferDeviceAddress") do vkmem.get_buffer_device_address(dev_ptr, info.as_ptr) end
end

pub def allocate_memory_raw!(dev_ptr: RawPtr, alloc_sz: UInt64, mt_idx: UInt32, host_import_ptr: UInt64, alloc_flags: UInt32) -> Result[UInt64, Int32]
  allocate_memory_dedicated_raw!(dev_ptr, alloc_sz, mt_idx, host_import_ptr, alloc_flags, 0_u64, 0_u64)
end

pub def allocate_memory_dedicated_raw!(dev_ptr: RawPtr, alloc_sz: UInt64, mt_idx: UInt32, host_import_ptr: UInt64, alloc_flags: UInt32, ded_img: UInt64, ded_buf: UInt64) -> Result[UInt64, Int32]
  mut imp = Array[UInt8].filled(32_u64, 0_u8)
  mut fl = Array[UInt8].filled(24_u64, 0_u8)
  mut ded = Array[UInt8].filled(32_u64, 0_u8)
  mut p_next: UInt64 = 0_u64
  if ded_img != 0_u64 || ded_buf != 0_u64
    abi.put_u32!(mut ded, abi.VK_OFF_STYPE, 1000127001_u32)
    abi.put_u64!(mut ded, 16, ded_img)
    abi.put_u64!(mut ded, 24, ded_buf)
    p_next = ffi.ptr_to_u64(ded.as_ptr)
  end
  if alloc_flags != 0_u32
    abi.put_u32!(mut fl, abi.VK_OFF_STYPE, abi.VK_STYPE_MEMORY_ALLOCATE_FLAGS_INFO)
    abi.put_u64!(mut fl, abi.VK_OFF_PNEXT, p_next)
    abi.put_u32!(mut fl, 16, alloc_flags)
    p_next = ffi.ptr_to_u64(fl.as_ptr)
  end
  if host_import_ptr != 0_u64
    abi.put_u32!(mut imp, abi.VK_OFF_STYPE, abi.VK_STYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT)
    abi.put_u64!(mut imp, abi.VK_OFF_PNEXT, p_next)
    abi.put_u32!(mut imp, 16, abi.VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT)
    abi.put_u64!(mut imp, 24, host_import_ptr)
    p_next = ffi.ptr_to_u64(imp.as_ptr)
  end
  ai = abi.build_memory_allocate_info(alloc_sz, mt_idx, p_next)
  mut mem_out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "vkAllocateMemory") do vkmem.allocate_memory(dev_ptr, ai.as_ptr, Ffi.null, mem_out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(mem_out.as_bytes, 0_u64)) else Err(rc) end
end

pub def free_memory_raw!(dev_ptr: RawPtr, mem: UInt64)
  return if mem == 0_u64
  trusted(reason: "vkFreeMemory") do vkmem.free_memory(dev_ptr, mem, Ffi.null) end
end

pub def bind_buffer_memory_raw!(dev_ptr: RawPtr, buf: UInt64, mem: UInt64, offset: UInt64) -> Int32
  trusted(reason: "vkBindBufferMemory") do vkmem.bind_buffer_memory(dev_ptr, buf, mem, offset) end
end

pub def bind_buffer_memory2_raw!(dev_ptr: RawPtr, buf: UInt64, mem: UInt64, offset: UInt64) -> Int32
  bi = abi.build_bind_memory_info(abi.VK_STYPE_BIND_BUFFER_MEMORY_INFO, buf, mem, offset)
  trusted(reason: "vkBindBufferMemory2") do vkmem.bind_buffer_memory2(dev_ptr, 1_u32, bi.as_ptr) end
end

pub def map_memory_whole_raw!(dev_ptr: RawPtr, mem: UInt64) -> Result[UInt64, Int32]
  mut pp = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "vkMapMemory(0..VK_WHOLE_SIZE)") do vkmem.map_memory(dev_ptr, mem, 0_u64, abi.VK_WHOLE_SIZE, 0_u32, pp.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(pp.as_bytes, 0_u64)) else Err(rc) end
end

pub def unmap_memory_raw!(dev_ptr: RawPtr, mem: UInt64)
  return if mem == 0_u64
  trusted(reason: "vkUnmapMemory") do vkmem.unmap_memory(dev_ptr, mem) end
end

pub def flush_mapped_range_raw!(dev_ptr: RawPtr, mem: UInt64)
  mr = abi.build_mapped_memory_range(mem)
  trusted(reason: "vkFlushMappedMemoryRanges") do _ = vkmem.flush_mapped_ranges(dev_ptr, 1_u32, mr.as_ptr) end
end

pub def invalidate_mapped_range_raw!(dev_ptr: RawPtr, mem: UInt64)
  mr = abi.build_mapped_memory_range(mem)
  trusted(reason: "vkInvalidateMappedMemoryRanges") do _ = vkmem.invalidate_mapped_ranges(dev_ptr, 1_u32, mr.as_ptr) end
end

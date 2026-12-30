# Helios Host — Vulkan WSI Exported Linear Surfaces & Host-Cached Image Readback Submodule
# Owns:    OPAQUE_FD + DMA-BUF VkMemoryDedicatedAllocateInfo linear surface export and image-to-buffer copy CB recording
# Flow:    vk_exec -> vk_exec_wsi -> libvulkan.so.1 + vkGetMemoryFdKHR
# Failure: cleans up partially allocated VkBuffer/VkDeviceMemory on error; logs failures via debug_trace
# Debug:   HELIOS_DEBUG=wsi traces linear export and staging readback errors with named VkResult codes

module HeliosHostVkExecWsi

import std.core.endian as endian
import std.os.ffi as ffi
import helios_proto.debug_trace as dt
import vk_abi as abi

extern_spec("vkwsi", link: "vulkan")
  def create_buffer(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_buf: RawPtr) -> Int32 as "vkCreateBuffer"
  def destroy_buffer(dev: RawPtr, buf: UInt64, p_alloc: RawPtr) as "vkDestroyBuffer"
  def get_buffer_mem_reqs(dev: RawPtr, buf: UInt64, p_reqs: RawPtr) as "vkGetBufferMemoryRequirements"
  def allocate_memory(dev: RawPtr, p_ai: RawPtr, p_alloc: RawPtr, p_mem: RawPtr) -> Int32 as "vkAllocateMemory"
  def free_memory(dev: RawPtr, mem: UInt64, p_alloc: RawPtr) as "vkFreeMemory"
  def bind_buffer_memory(dev: RawPtr, buf: UInt64, mem: UInt64, off: UInt64) -> Int32 as "vkBindBufferMemory"
  def begin_cmd_buffer(cb: RawPtr, p_bi: RawPtr) -> Int32 as "vkBeginCommandBuffer"
  def end_cmd_buffer(cb: RawPtr) -> Int32 as "vkEndCommandBuffer"
  def cmd_copy_img_to_buf(cb: RawPtr, src_img: UInt64, src_layout: UInt32, dst_buf: UInt64, cnt: UInt32, p_regs: RawPtr) as "vkCmdCopyImageToBuffer"
  def cmd_pipeline_barrier(cb: RawPtr, src_st: UInt32, dst_st: UInt32, dep: UInt32, mc: UInt32, pm: RawPtr, bc: UInt32, pb: RawPtr, ic: UInt32, pi: RawPtr) as "vkCmdPipelineBarrier"
end

pub def record_image_to_buffer_copy_cb!(
  cb_ptr: RawPtr,
  img: UInt64,
  dst_buf: UInt64,
  width: UInt32,
  height: UInt32,
  current_layout: UInt32
) -> Int32
  bi = abi.build_cmd_buf_begin_one_time
  rc_b = trusted(reason: "beginning image-to-buffer copy CB") do vkwsi.begin_cmd_buffer(cb_ptr, bi.as_ptr) end
  return rc_b if rc_b != abi.VK_SUCCESS
  if current_layout != abi.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
    ib = abi.build_image_memory_barrier(img, abi.VK_ACCESS_MEMORY_WRITE_BIT, abi.VK_ACCESS_TRANSFER_READ_BIT, current_layout, abi.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
    trusted(reason: "transitioning VkImage to TRANSFER_SRC_OPTIMAL") do
      vkwsi.cmd_pipeline_barrier(cb_ptr, abi.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, abi.VK_PIPELINE_STAGE_TRANSFER_BIT, 0_u32, 0_u32, Ffi.null, 0_u32, Ffi.null, 1_u32, ib.as_ptr)
    end
  end
  bic = abi.build_buffer_image_copy(width, height, abi.VK_IMAGE_ASPECT_COLOR_BIT)
  trusted(reason: "recording vkCmdCopyImageToBuffer") do
    vkwsi.cmd_copy_img_to_buf(cb_ptr, img, abi.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_buf, 1_u32, bic.as_ptr)
  end
  mut mb = Array[UInt8].filled(24_u64, 0_u8)
  abi.put_u32!(mut mb, abi.VK_OFF_STYPE, abi.VK_STYPE_MEMORY_BARRIER)
  abi.put_u32!(mut mb, 16, abi.VK_ACCESS_TRANSFER_WRITE_BIT)
  abi.put_u32!(mut mb, 20, abi.VK_ACCESS_HOST_READ_BIT)
  trusted(reason: "flushing transfer writes to host visibility") do
    vkwsi.cmd_pipeline_barrier(cb_ptr, abi.VK_PIPELINE_STAGE_TRANSFER_BIT, abi.VK_PIPELINE_STAGE_HOST_BIT, 0_u32, 1_u32, mb.as_ptr, 0_u32, Ffi.null, 0_u32, Ffi.null)
  end
  trusted(reason: "ending image-to-buffer copy CB") do vkwsi.end_cmd_buffer(cb_ptr) end
end

pub def record_image_to_buffer_copy_preserve_layout_cb!(
  cb_ptr: RawPtr,
  img: UInt64,
  dst_buf: UInt64,
  width: UInt32,
  height: UInt32,
  current_layout: UInt32
) -> Int32
  bi = abi.build_cmd_buf_begin_one_time
  rc_b = trusted(reason: "beginning image-to-buffer copy CB (preserve layout)") do vkwsi.begin_cmd_buffer(cb_ptr, bi.as_ptr) end
  return rc_b if rc_b != abi.VK_SUCCESS
  if current_layout != abi.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
    ib = abi.build_image_memory_barrier(img, abi.VK_ACCESS_MEMORY_WRITE_BIT, abi.VK_ACCESS_TRANSFER_READ_BIT, current_layout, abi.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
    trusted(reason: "transitioning VkImage to TRANSFER_SRC_OPTIMAL") do
      vkwsi.cmd_pipeline_barrier(cb_ptr, abi.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, abi.VK_PIPELINE_STAGE_TRANSFER_BIT, 0_u32, 0_u32, Ffi.null, 0_u32, Ffi.null, 1_u32, ib.as_ptr)
    end
  end
  bic = abi.build_buffer_image_copy(width, height, abi.VK_IMAGE_ASPECT_COLOR_BIT)
  trusted(reason: "recording vkCmdCopyImageToBuffer") do
    vkwsi.cmd_copy_img_to_buf(cb_ptr, img, abi.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_buf, 1_u32, bic.as_ptr)
  end
  mut mb = Array[UInt8].filled(24_u64, 0_u8)
  abi.put_u32!(mut mb, abi.VK_OFF_STYPE, abi.VK_STYPE_MEMORY_BARRIER)
  abi.put_u32!(mut mb, 16, abi.VK_ACCESS_TRANSFER_WRITE_BIT)
  abi.put_u32!(mut mb, 20, abi.VK_ACCESS_HOST_READ_BIT)
  if current_layout != abi.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL && current_layout != 0_u32
    ib2 = abi.build_image_memory_barrier(img, abi.VK_ACCESS_TRANSFER_READ_BIT, abi.VK_ACCESS_MEMORY_READ_BIT | abi.VK_ACCESS_MEMORY_WRITE_BIT, abi.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, current_layout)
    trusted(reason: "restoring VkImage layout and flushing transfer writes to host visibility") do
      vkwsi.cmd_pipeline_barrier(cb_ptr, abi.VK_PIPELINE_STAGE_TRANSFER_BIT, abi.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | abi.VK_PIPELINE_STAGE_HOST_BIT, 0_u32, 1_u32, mb.as_ptr, 0_u32, Ffi.null, 1_u32, ib2.as_ptr)
    end
  else
    trusted(reason: "flushing transfer writes to host visibility") do
      vkwsi.cmd_pipeline_barrier(cb_ptr, abi.VK_PIPELINE_STAGE_TRANSFER_BIT, abi.VK_PIPELINE_STAGE_HOST_BIT, 0_u32, 1_u32, mb.as_ptr, 0_u32, Ffi.null, 0_u32, Ffi.null)
    end
  end
  trusted(reason: "ending image-to-buffer copy CB (preserve layout)") do vkwsi.end_cmd_buffer(cb_ptr) end
end

pub def create_exported_linear_surface_raw!(
  dev_ptr: RawPtr,
  pfn_get_mem_fd_khr: UInt64,
  ext_memory_dma_buf_enabled: Bool,
  mem_type_props: FixedArray[UInt32, 32],
  mem_type_count: UInt32,
  width: UInt32,
  height: UInt32,
  bpp: UInt32
) -> Result[abi.ExportedLinearSurface, Int32]
  return Err(abi.VK_ERROR_UNKNOWN) if !abi.vk_image_extent_valid?(width, height, 1_u32) || bpp < 1_u32 || bpp > 16_u32
  byte_len = abi.vk_readback_buffer_bytes(width, height, bpp)
  handle_types = abi.VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT | (if ext_memory_dma_buf_enabled then abi.VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT else 0_u32 end)
  mut ext_bi = Array[UInt8].filled(24_u64, 0_u8)
  abi.put_u32!(mut ext_bi, abi.VK_OFF_STYPE, abi.VK_STYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO)
  abi.put_u32!(mut ext_bi, 16, handle_types)
  ci = abi.build_buffer_create_info(byte_len, abi.VK_BUFFER_USAGE_TRANSFER_DST | abi.VK_BUFFER_USAGE_TRANSFER_SRC, 0_u32, ffi.ptr_to_u64(ext_bi.as_ptr))
  mut buf_out = Array[UInt8].filled(8_u64, 0_u8)
  rc_b = trusted(reason: "creating exportable linear VkBuffer for HPRS zero-copy NVENC/VA-API") do vkwsi.create_buffer(dev_ptr, ci.as_ptr, Ffi.null, buf_out.as_mut_ptr) end
  return Err(rc_b) if rc_b != abi.VK_SUCCESS
  buf_h = endian.read_le_u64(buf_out.as_bytes, 0_u64)

  mut reqs_buf = Array[UInt8].filled(24_u64, 0_u8)
  trusted(reason: "querying VkMemoryRequirements for exportable buffer") do vkwsi.get_buffer_mem_reqs(dev_ptr, buf_h, reqs_buf.as_mut_ptr) end
  req_sz = endian.read_le_u64(reqs_buf.as_bytes, 0_u64)
  req_bits = endian.read_le_u32(reqs_buf.as_bytes, 16_u64)
  mt_idx = match abi.vk_select_memory_type(req_bits, mem_type_props, mem_type_count.to_u64, abi.VK_MEM_PROP_DEVICE_LOCAL)
    when Some(i) then i.to_u32
    when None
      match abi.vk_select_memory_type(req_bits, mem_type_props, mem_type_count.to_u64, 0_u32)
        when Some(j) then j.to_u32
        when None
          trusted(reason: "destroying exportable buffer on no matching memory type") do vkwsi.destroy_buffer(dev_ptr, buf_h, Ffi.null) end
          return Err(abi.VK_ERROR_OUT_OF_DEVICE_MEMORY)
      end
  end
  mut ded_ai = Array[UInt8].filled(32_u64, 0_u8)
  abi.put_u32!(mut ded_ai, abi.VK_OFF_STYPE, abi.VK_STYPE_MEMORY_DEDICATED_ALLOCATE_INFO)
  abi.put_u64!(mut ded_ai, 24, buf_h)
  mut exp_ai = Array[UInt8].filled(24_u64, 0_u8)
  abi.put_u32!(mut exp_ai, abi.VK_OFF_STYPE, abi.VK_STYPE_EXPORT_MEMORY_ALLOCATE_INFO)
  abi.put_u64!(mut exp_ai, abi.VK_OFF_PNEXT, ffi.ptr_to_u64(ded_ai.as_ptr))
  abi.put_u32!(mut exp_ai, 16, handle_types)
  ai = abi.build_memory_allocate_info(req_sz, mt_idx, ffi.ptr_to_u64(exp_ai.as_ptr))
  mut mem_out = Array[UInt8].filled(8_u64, 0_u8)
  rc_m = trusted(reason: "allocating exportable DEVICE_LOCAL VkDeviceMemory (OPAQUE_FD+DMA-BUF)") do vkwsi.allocate_memory(dev_ptr, ai.as_ptr, Ffi.null, mem_out.as_mut_ptr) end
  if rc_m != abi.VK_SUCCESS
    trusted(reason: "destroying exportable buffer after alloc failure") do vkwsi.destroy_buffer(dev_ptr, buf_h, Ffi.null) end
    return Err(rc_m)
  end
  mem_h = endian.read_le_u64(mem_out.as_bytes, 0_u64)
  rc_bind = trusted(reason: "binding exportable memory to buffer") do vkwsi.bind_buffer_memory(dev_ptr, buf_h, mem_h, 0_u64) end
  if rc_bind != abi.VK_SUCCESS
    trusted(reason: "freeing exportable memory+buffer after bind failure") do
      vkwsi.free_memory(dev_ptr, mem_h, Ffi.null)
      vkwsi.destroy_buffer(dev_ptr, buf_h, Ffi.null)
    end
    return Err(rc_bind)
  end
  mut gfi = Array[UInt8].filled(32_u64, 0_u8)
  abi.put_u32!(mut gfi, abi.VK_OFF_STYPE, abi.VK_STYPE_MEMORY_GET_FD_INFO_KHR)
  abi.put_u64!(mut gfi, 16, mem_h)
  abi.put_u32!(mut gfi, 24, abi.VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT)
  mut fd_out = Array[UInt8].filled(4_u64, 0_u8)
  rc_fd = trusted(reason: "exporting OPAQUE_FD via vkGetMemoryFdKHR (Ffi.call)") do
    Ffi.call[Int32](abi.u64_to_raw(pfn_get_mem_fd_khr), dev_ptr, gfi.as_ptr, fd_out.as_mut_ptr)
  end
  if rc_fd != abi.VK_SUCCESS
    dt.log_error_line(dt.format_vk_error("helios-host/vk-wsi", 0_u64, "vkGetMemoryFdKHR", rc_fd, "OPAQUE_FD export failed"))
    trusted(reason: "freeing exportable memory+buffer after FD export failure") do
      vkwsi.free_memory(dev_ptr, mem_h, Ffi.null)
      vkwsi.destroy_buffer(dev_ptr, buf_h, Ffi.null)
    end
    return Err(rc_fd)
  end
  Ok(abi.ExportedLinearSurface.new(
    buf: buf_h, mem: mem_h, fd: endian.read_le_i32(fd_out.as_bytes, 0_u64),
    width: width, height: height, stride: width * bpp, allocation_size: req_sz, memory_type_index: mt_idx
  ))
end

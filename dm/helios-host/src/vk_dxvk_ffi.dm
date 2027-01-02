# Helios Host — Vulkan 1.3 Core & Extension FFI Bindings for DXVK 2.6+ Wire Mode
# Owns:    LP64 Vulkan 1.3 sType constants, core 1.3 libvulkan extern_spec bindings, and dynamic extension dispatch helpers
# Flow:    vk_dxvk_{res,desc,pipe,gfx_pipe,sync_wsi,replay,replay_ext} -> vk_dxvk_ffi -> libvulkan.so.1
# Failure: returns exact negative VkResult codes; optional extension commands gracefully no-op if unavailable on host GPU
# Debug:   modular <= 650L FFI foundation keeping all DXVK handlers pure Demantoid with zero C/Rust glue

module HeliosHostVkDxvkFfi

import std.core.endian as endian
import std.os.ffi as ffi
import vk_abi as abi

# Vulkan 1.3 / Extension StructureType constants (verified LP64 from Vulkan 1.3.281)
pub const STYPE_QUERY_POOL_CREATE_INFO: UInt32 = 11_u32
pub const STYPE_BUFFER_VIEW_CREATE_INFO: UInt32 = 13_u32
pub const STYPE_PIPELINE_CACHE_CREATE_INFO: UInt32 = 17_u32
pub const STYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO: UInt32 = 21_u32
pub const STYPE_COPY_DESCRIPTOR_SET: UInt32 = 36_u32
pub const STYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO: UInt32 = 1000072000_u32
pub const STYPE_RENDERING_INFO: UInt32 = 1000044000_u32
pub const STYPE_RENDERING_ATTACHMENT_INFO: UInt32 = 1000044001_u32
pub const STYPE_PIPELINE_RENDERING_CREATE_INFO: UInt32 = 1000044002_u32
pub const STYPE_PIPELINE_RASTERIZATION_STATE_STREAM_EXT: UInt32 = 1000028002_u32
pub const STYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_EXT: UInt32 = 1000102001_u32
pub const STYPE_ATTACHMENT_DESCRIPTION_2: UInt32 = 1000109000_u32
pub const STYPE_ATTACHMENT_REFERENCE_2: UInt32 = 1000109001_u32
pub const STYPE_SUBPASS_DESCRIPTION_2: UInt32 = 1000109002_u32
pub const STYPE_SUBPASS_DEPENDENCY_2: UInt32 = 1000109003_u32
pub const STYPE_RENDER_PASS_CREATE_INFO_2: UInt32 = 1000109004_u32
pub const STYPE_IMAGE_VIEW_USAGE_CREATE_INFO: UInt32 = 1000117002_u32
pub const STYPE_PIPELINE_TESSELLATION_DOMAIN_ORIGIN: UInt32 = 1000117003_u32
pub const STYPE_MEMORY_DEDICATED_ALLOCATE_INFO: UInt32 = 1000127001_u32
pub const STYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO: UInt32 = 1000130001_u32
pub const STYPE_WRITE_DESC_SET_INLINE_UNIFORM_BLOCK: UInt32 = 1000138002_u32
pub const STYPE_MEMORY_REQUIREMENTS_2: UInt32 = 1000146003_u32
pub const STYPE_IMAGE_FORMAT_LIST_CREATE_INFO: UInt32 = 1000147000_u32
pub const STYPE_DESC_SET_LAYOUT_BINDING_FLAGS: UInt32 = 1000161000_u32
pub const STYPE_DESC_SET_VAR_DESC_COUNT_ALLOC: UInt32 = 1000161003_u32
pub const STYPE_PIPELINE_VERTEX_INPUT_DIVISOR_KHR: UInt32 = 1000190001_u32
pub const STYPE_SUBPASS_DESC_DEPTH_STENCIL_RESOLVE: UInt32 = 1000199001_u32
pub const STYPE_PIPELINE_SHADER_STAGE_REQ_SUBGROUP_SIZE: UInt32 = 1000225001_u32
pub const STYPE_IMAGE_STENCIL_USAGE_CREATE_INFO: UInt32 = 1000246000_u32
pub const STYPE_PIPELINE_RAST_PROVOKING_VERTEX_EXT: UInt32 = 1000254001_u32
pub const STYPE_PIPELINE_RAST_LINE_STATE_KHR: UInt32 = 1000259001_u32
pub const STYPE_SAMPLER_CUSTOM_BORDER_COLOR_EXT: UInt32 = 1000287000_u32
pub const STYPE_MEMORY_BARRIER_2: UInt32 = 1000314000_u32
pub const STYPE_BUFFER_MEMORY_BARRIER_2: UInt32 = 1000314001_u32
pub const STYPE_IMAGE_MEMORY_BARRIER_2: UInt32 = 1000314002_u32
pub const STYPE_DEPENDENCY_INFO: UInt32 = 1000314003_u32
pub const STYPE_SUBRESOURCE_LAYOUT_2_KHR: UInt32 = 1000338002_u32
pub const STYPE_IMAGE_SUBRESOURCE_2_KHR: UInt32 = 1000338003_u32
pub const STYPE_MUTABLE_DESC_TYPE_CREATE_INFO_EXT: UInt32 = 1000351002_u32
pub const STYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_EXT: UInt32 = 1000355001_u32
pub const STYPE_PIPELINE_COLOR_WRITE_CREATE_INFO_EXT: UInt32 = 1000381001_u32
pub const STYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO: UInt32 = 1000156000_u32
pub const STYPE_SAMPLER_YCBCR_CONVERSION_INFO: UInt32 = 1000156001_u32
pub const STYPE_PIPELINE_RAST_STATE_STREAM_EXT: UInt32 = 1000028002_u32
pub const STYPE_PIPELINE_RAST_CONSERVATIVE_STATE_EXT: UInt32 = 1000101001_u32
pub const STYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT: UInt32 = 1000081000_u32
pub const STYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT: UInt32 = 1000081001_u32
pub const STYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT: UInt32 = 1000391001_u32
pub const STYPE_SAMPLER_BORDER_COLOR_COMP_MAP_EXT: UInt32 = 1000411001_u32
pub const STYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS: UInt32 = 1000413003_u32
pub const STYPE_DEVICE_IMAGE_SUBRESOURCE_INFO_KHR: UInt32 = 1000470004_u32
pub const STYPE_BUFFER_USAGE_FLAGS_2_KHR: UInt32 = 1000470006_u32

extern_spec("vkdxvk", link: "vulkan")
  def get_dev_proc_addr(dev: RawPtr, name: ffi.CStr) -> RawPtr as "vkGetDeviceProcAddr"
  def create_buffer_view(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_view: RawPtr) -> Int32 as "vkCreateBufferView"
  def destroy_buffer_view(dev: RawPtr, view: UInt64, p_alloc: RawPtr) as "vkDestroyBufferView"
  def create_image(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_img: RawPtr) -> Int32 as "vkCreateImage"
  def get_image_subresource_layout(dev: RawPtr, img: UInt64, p_sub: RawPtr, p_lay: RawPtr) as "vkGetImageSubresourceLayout"
  def get_dev_image_mem_reqs(dev: RawPtr, p_info: RawPtr, p_reqs2: RawPtr) as "vkGetDeviceImageMemoryRequirements"
  def create_image_view(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_view: RawPtr) -> Int32 as "vkCreateImageView"
  def create_sampler(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_samp: RawPtr) -> Int32 as "vkCreateSampler"
  def create_desc_set_layout(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_dsl: RawPtr) -> Int32 as "vkCreateDescriptorSetLayout"
  def create_desc_pool(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_pool: RawPtr) -> Int32 as "vkCreateDescriptorPool"
  def reset_desc_pool(dev: RawPtr, pool: UInt64, flags: UInt32) -> Int32 as "vkResetDescriptorPool"
  def allocate_desc_sets(dev: RawPtr, p_ai: RawPtr, p_sets: RawPtr) -> Int32 as "vkAllocateDescriptorSets"
  def free_desc_sets(dev: RawPtr, pool: UInt64, cnt: UInt32, p_sets: RawPtr) -> Int32 as "vkFreeDescriptorSets"
  def update_desc_sets(dev: RawPtr, w_cnt: UInt32, p_writes: RawPtr, c_cnt: UInt32, p_copies: RawPtr) as "vkUpdateDescriptorSets"
  def create_pipeline_layout(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_pl: RawPtr) -> Int32 as "vkCreatePipelineLayout"
  def create_pipeline_cache(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_pc: RawPtr) -> Int32 as "vkCreatePipelineCache"
  def destroy_pipeline_cache(dev: RawPtr, pc: UInt64, p_alloc: RawPtr) as "vkDestroyPipelineCache"
  def merge_pipeline_caches(dev: RawPtr, dst: UInt64, cnt: UInt32, p_srcs: RawPtr) -> Int32 as "vkMergePipelineCaches"
  def get_pipeline_cache_data(dev: RawPtr, pc: UInt64, p_sz: RawPtr, p_data: RawPtr) -> Int32 as "vkGetPipelineCacheData"
  def create_compute_pipelines(dev: RawPtr, pc: UInt64, cnt: UInt32, p_cis: RawPtr, p_alloc: RawPtr, p_pipes: RawPtr) -> Int32 as "vkCreateComputePipelines"
  def create_graphics_pipelines(dev: RawPtr, pc: UInt64, cnt: UInt32, p_cis: RawPtr, p_alloc: RawPtr, p_pipes: RawPtr) -> Int32 as "vkCreateGraphicsPipelines"
  def create_render_pass2(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_rp: RawPtr) -> Int32 as "vkCreateRenderPass2"
  def create_framebuffer(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_fb: RawPtr) -> Int32 as "vkCreateFramebuffer"
  def create_query_pool(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_qp: RawPtr) -> Int32 as "vkCreateQueryPool"
  def create_event(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_ev: RawPtr) -> Int32 as "vkCreateEvent"
  def cmd_begin_rendering(cb: RawPtr, p_ri: RawPtr) as "vkCmdBeginRendering"
  def cmd_end_rendering(cb: RawPtr) as "vkCmdEndRendering"
  def cmd_pipeline_barrier2(cb: RawPtr, p_dep: RawPtr) as "vkCmdPipelineBarrier2"
  def cmd_set_event2(cb: RawPtr, ev: UInt64, p_dep: RawPtr) as "vkCmdSetEvent2"
  def cmd_reset_event2(cb: RawPtr, ev: UInt64, stage: UInt64) as "vkCmdResetEvent2"
  def cmd_wait_events2(cb: RawPtr, cnt: UInt32, p_evs: RawPtr, p_deps: RawPtr) as "vkCmdWaitEvents2"
  def cmd_write_timestamp2(cb: RawPtr, stage: UInt64, qp: UInt64, query: UInt32) as "vkCmdWriteTimestamp2"
  def cmd_bind_vertex_buffers2(cb: RawPtr, first: UInt32, cnt: UInt32, p_bufs: RawPtr, p_offs: RawPtr, p_szs: RawPtr, p_strs: RawPtr) as "vkCmdBindVertexBuffers2"
  def cmd_set_viewport_with_count(cb: RawPtr, cnt: UInt32, p_vps: RawPtr) as "vkCmdSetViewportWithCount"
  def cmd_set_scissor_with_count(cb: RawPtr, cnt: UInt32, p_scs: RawPtr) as "vkCmdSetScissorWithCount"
  def cmd_set_cull_mode(cb: RawPtr, mode: UInt32) as "vkCmdSetCullMode"
  def cmd_set_front_face(cb: RawPtr, face: UInt32) as "vkCmdSetFrontFace"
  def cmd_set_primitive_topology(cb: RawPtr, topo: UInt32) as "vkCmdSetPrimitiveTopology"
  def cmd_set_depth_test_enable(cb: RawPtr, en: UInt32) as "vkCmdSetDepthTestEnable"
  def cmd_set_depth_write_enable(cb: RawPtr, en: UInt32) as "vkCmdSetDepthWriteEnable"
  def cmd_set_depth_compare_op(cb: RawPtr, cmp: UInt32) as "vkCmdSetDepthCompareOp"
  def cmd_set_depth_bounds_test_enable(cb: RawPtr, en: UInt32) as "vkCmdSetDepthBoundsTestEnable"
  def cmd_set_depth_bounds(cb: RawPtr, min_b: Float32, max_b: Float32) as "vkCmdSetDepthBounds"
  def cmd_set_stencil_test_enable(cb: RawPtr, en: UInt32) as "vkCmdSetStencilTestEnable"
  def cmd_set_stencil_op(cb: RawPtr, face: UInt32, fail: UInt32, pass: UInt32, dfail: UInt32, cmp: UInt32) as "vkCmdSetStencilOp"
  def cmd_set_rasterizer_discard_enable(cb: RawPtr, en: UInt32) as "vkCmdSetRasterizerDiscardEnable"
  def cmd_set_depth_bias_enable(cb: RawPtr, en: UInt32) as "vkCmdSetDepthBiasEnable"
  def cmd_set_primitive_restart_enable(cb: RawPtr, en: UInt32) as "vkCmdSetPrimitiveRestartEnable"
  def cmd_draw_indirect_count(cb: RawPtr, buf: UInt64, off: UInt64, cbuf: UInt64, coff: UInt64, max_cnt: UInt32, stride: UInt32) as "vkCmdDrawIndirectCount"
  def cmd_draw_indexed_indirect_count(cb: RawPtr, buf: UInt64, off: UInt64, cbuf: UInt64, coff: UInt64, max_cnt: UInt32, stride: UInt32) as "vkCmdDrawIndexedIndirectCount"
  def cmd_dispatch_base(cb: RawPtr, bx: UInt32, by: UInt32, bz: UInt32, gx: UInt32, gy: UInt32, gz: UInt32) as "vkCmdDispatchBase"
  def cmd_next_subpass(cb: RawPtr, contents: UInt32) as "vkCmdNextSubpass"
  def cmd_clear_attachments(cb: RawPtr, acnt: UInt32, p_atts: RawPtr, rcnt: UInt32, p_rects: RawPtr) as "vkCmdClearAttachments"
  def cmd_clear_depth_stencil_image(cb: RawPtr, img: UInt64, lay: UInt32, p_ds: RawPtr, rcnt: UInt32, p_ranges: RawPtr) as "vkCmdClearDepthStencilImage"
  def cmd_resolve_image(cb: RawPtr, src: UInt64, slay: UInt32, dst: UInt64, dlay: UInt32, rcnt: UInt32, p_regs: RawPtr) as "vkCmdResolveImage"
  def cmd_copy_query_pool_results(cb: RawPtr, qp: UInt64, first: UInt32, cnt: UInt32, dst: UInt64, off: UInt64, stride: UInt64, flags: UInt32) as "vkCmdCopyQueryPoolResults"
end

pub const VK_IMAGE_LAYOUT_PRESENT_SRC_KHR: UInt32 = 1000001002_u32
pub const VK_IMAGE_LAYOUT_GENERAL: UInt32 = 1_u32

# Headless VkDevice does not enable VK_KHR_swapchain; remap PRESENT_SRC_KHR -> GENERAL everywhere.
pub def sanitize_headless_layout(lay: UInt32) -> UInt32 = if lay == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR then VK_IMAGE_LAYOUT_GENERAL else lay end

pub def resolve_dev_pfn(dev_ptr: RawPtr, name: StrView) -> UInt64
  s = name.to_string
  p = trusted(reason: "resolving optional Vulkan device extension function via vkGetDeviceProcAddr") do
    vkdxvk.get_dev_proc_addr(dev_ptr, s.as_cstr)
  end
  ffi.ptr_to_u64(p)
end

pub def create_buffer_view_raw!(dev_ptr: RawPtr, flags: UInt32, buf: UInt64, fmt: Int32, off: UInt64, range: UInt64) -> Result[UInt64, Int32]
  mut ci = Array[UInt8].filled(56_u64, 0_u8)
  abi.put_u32!(mut ci, abi.VK_OFF_STYPE, STYPE_BUFFER_VIEW_CREATE_INFO)
  abi.put_u32!(mut ci, 16, flags)
  abi.put_u64!(mut ci, 24, buf)
  abi.put_u32!(mut ci, 32, fmt.to_u32)
  abi.put_u64!(mut ci, 40, off)
  abi.put_u64!(mut ci, 48, range)
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "vkCreateBufferView") do vkdxvk.create_buffer_view(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def destroy_buffer_view_raw!(dev_ptr: RawPtr, view: UInt64)
  return if view == 0_u64
  trusted(reason: "vkDestroyBufferView") do vkdxvk.destroy_buffer_view(dev_ptr, view, Ffi.null) end
end

pub def create_pipeline_cache_raw!(dev_ptr: RawPtr, flags: UInt32) -> Result[UInt64, Int32]
  mut ci = Array[UInt8].filled(40_u64, 0_u8)
  abi.put_u32!(mut ci, abi.VK_OFF_STYPE, STYPE_PIPELINE_CACHE_CREATE_INFO)
  abi.put_u32!(mut ci, 16, flags)
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "vkCreatePipelineCache") do vkdxvk.create_pipeline_cache(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def destroy_pipeline_cache_raw!(dev_ptr: RawPtr, pc: UInt64)
  return if pc == 0_u64
  trusted(reason: "vkDestroyPipelineCache") do vkdxvk.destroy_pipeline_cache(dev_ptr, pc, Ffi.null) end
end

pub def merge_pipeline_caches_raw!(dev_ptr: RawPtr, dst: UInt64, srcs: Array[UInt64]) -> Int32
  return abi.VK_SUCCESS if dst == 0_u64 || srcs.size == 0_u64
  mut sb = Array[UInt8].filled(srcs.size * 8_u64, 0_u8)
  for i in 0_u64...srcs.size
    abi.put_u64!(mut sb, i.to_int * 8, srcs[i])
  end
  trusted(reason: "vkMergePipelineCaches") do vkdxvk.merge_pipeline_caches(dev_ptr, dst, srcs.size.to_u32, sb.as_ptr) end
end

pub def get_pipeline_cache_data_raw(dev_ptr: RawPtr, pc: UInt64, max_bytes: UInt32, size_only: Bool) -> Result[(Array[UInt8], UInt64), Int32]
  return Ok((Array[UInt8].new, 0_u64)) if pc == 0_u64
  mut sz_buf = Array[UInt8].filled(8_u64, 0_u8)
  rc1 = trusted(reason: "vkGetPipelineCacheData size query") do vkdxvk.get_pipeline_cache_data(dev_ptr, pc, sz_buf.as_mut_ptr, Ffi.null) end
  return Err(rc1) if rc1 != abi.VK_SUCCESS
  total_sz = endian.read_le_u64(sz_buf.as_bytes, 0_u64)
  return Ok((Array[UInt8].new, total_sz)) if size_only || total_sz == 0_u64 || max_bytes == 0_u32
  cap = if total_sz > max_bytes.to_u64 then max_bytes.to_u64 else total_sz end
  eff = if cap > 16_777_216_u64 then 16_777_216_u64 else cap end
  abi.put_u64!(mut sz_buf, 0, eff)
  mut data = Array[UInt8].filled(eff, 0_u8)
  rc2 = trusted(reason: "vkGetPipelineCacheData bytes query") do vkdxvk.get_pipeline_cache_data(dev_ptr, pc, sz_buf.as_mut_ptr, data.as_mut_ptr) end
  return Err(rc2) if rc2 != abi.VK_SUCCESS && rc2 != abi.VK_INCOMPLETE
  got = endian.read_le_u64(sz_buf.as_bytes, 0_u64)
  if got < eff
    mut trimmed = Array[UInt8].with_capacity(got)
    for i in 0_u64...got
      trimmed.push!(data[i])
    end
    return Ok((take trimmed, total_sz))
  end
  Ok((take data, total_sz))
end

pub def create_query_pool_ext!(dev_ptr: RawPtr, flags: UInt32, qtype: Int32, qcnt: UInt32, pipe_stats: UInt32) -> Result[UInt64, Int32]
  mut ci = Array[UInt8].filled(32_u64, 0_u8)
  abi.put_u32!(mut ci, abi.VK_OFF_STYPE, STYPE_QUERY_POOL_CREATE_INFO)
  abi.put_u32!(mut ci, 16, flags)
  abi.put_u32!(mut ci, 20, qtype.to_u32)
  abi.put_u32!(mut ci, 24, if qcnt == 0_u32 then 1_u32 else qcnt end)
  abi.put_u32!(mut ci, 28, pipe_stats)
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "vkCreateQueryPool(DXVK)") do vkdxvk.create_query_pool(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def create_event_ext!(dev_ptr: RawPtr, flags: UInt32) -> Result[UInt64, Int32]
  mut ci = Array[UInt8].filled(24_u64, 0_u8)
  abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_EVENT_CREATE_INFO)
  abi.put_u32!(mut ci, 16, flags)
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "vkCreateEvent(DXVK)") do vkdxvk.create_event(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def get_image_subresource_layout_raw(dev_ptr: RawPtr, img: UInt64, aspect: UInt32, mip: UInt32, layer: UInt32) -> Array[UInt64]
  mut out = Array[UInt64].filled(5_u64, 0_u64)
  return out if img == 0_u64
  mut sub = Array[UInt8].filled(12_u64, 0_u8)
  abi.put_u32!(mut sub, 0, aspect)
  abi.put_u32!(mut sub, 4, mip)
  abi.put_u32!(mut sub, 8, layer)
  mut lay = Array[UInt8].filled(40_u64, 0_u8)
  trusted(reason: "vkGetImageSubresourceLayout") do vkdxvk.get_image_subresource_layout(dev_ptr, img, sub.as_ptr, lay.as_mut_ptr) end
  lb = lay.as_bytes
  for i in 0_u64...5_u64
    out[i] = endian.read_le_u64(lb, i * 8_u64)
  end
  out
end

pub def get_dev_image_mem_reqs_raw(dev_ptr: RawPtr, p_img_ci: RawPtr) -> abi.VkMemRequirements
  mut info = Array[UInt8].filled(32_u64, 0_u8)
  abi.put_u32!(mut info, abi.VK_OFF_STYPE, STYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS)
  abi.put_u64!(mut info, 16, ffi.ptr_to_u64(p_img_ci))
  mut reqs2 = Array[UInt8].filled(40_u64, 0_u8)
  abi.put_u32!(mut reqs2, abi.VK_OFF_STYPE, STYPE_MEMORY_REQUIREMENTS_2)
  trusted(reason: "vkGetDeviceImageMemoryRequirements") do vkdxvk.get_dev_image_mem_reqs(dev_ptr, info.as_ptr, reqs2.as_mut_ptr) end
  rb = reqs2.as_bytes
  abi.VkMemRequirements.new(
    size: endian.read_le_u64(rb, 16_u64),
    alignment: endian.read_le_u64(rb, 24_u64),
    memory_type_bits: endian.read_le_u32(rb, 32_u64)
  )
end

pub def get_dev_image_subresource_layout_raw(dev_ptr: RawPtr, p_img_ci: RawPtr, aspect: UInt32, mip: UInt32, layer: UInt32) -> Array[UInt64]
  mut out = Array[UInt64].filled(5_u64, 0_u64)
  pfn_khr = resolve_dev_pfn(dev_ptr, "vkGetDeviceImageSubresourceLayoutKHR")
  pfn = if pfn_khr != 0_u64 then pfn_khr else resolve_dev_pfn(dev_ptr, "vkGetDeviceImageSubresourceLayout") end
  return out if pfn == 0_u64
  mut sub2 = Array[UInt8].filled(32_u64, 0_u8)
  abi.put_u32!(mut sub2, abi.VK_OFF_STYPE, STYPE_IMAGE_SUBRESOURCE_2_KHR)
  abi.put_u32!(mut sub2, 16, aspect)
  abi.put_u32!(mut sub2, 20, mip)
  abi.put_u32!(mut sub2, 24, layer)
  mut info = Array[UInt8].filled(32_u64, 0_u8)
  abi.put_u32!(mut info, abi.VK_OFF_STYPE, STYPE_DEVICE_IMAGE_SUBRESOURCE_INFO_KHR)
  abi.put_u64!(mut info, 16, ffi.ptr_to_u64(p_img_ci))
  abi.put_u64!(mut info, 24, ffi.ptr_to_u64(sub2.as_ptr))
  mut lay2 = Array[UInt8].filled(56_u64, 0_u8)
  abi.put_u32!(mut lay2, abi.VK_OFF_STYPE, STYPE_SUBRESOURCE_LAYOUT_2_KHR)
  trusted(reason: "vkGetDeviceImageSubresourceLayoutKHR") do Ffi.call[Unit](abi.u64_to_raw(pfn), dev_ptr, info.as_ptr, lay2.as_mut_ptr) end
  lb = lay2.as_bytes
  for i in 0_u64...5_u64
    out[i] = endian.read_le_u64(lb, 16_u64 + i * 8_u64)
  end
  out
end

pub def create_image_raw!(dev_ptr: RawPtr, p_ci: RawPtr) -> Result[UInt64, Int32]
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "vkCreateImage(DXVK)") do vkdxvk.create_image(dev_ptr, p_ci, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def create_image_view_raw!(dev_ptr: RawPtr, p_ci: RawPtr) -> Result[UInt64, Int32]
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "vkCreateImageView(DXVK)") do vkdxvk.create_image_view(dev_ptr, p_ci, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def create_sampler_raw!(dev_ptr: RawPtr, p_ci: RawPtr) -> Result[UInt64, Int32]
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "vkCreateSampler(DXVK)") do vkdxvk.create_sampler(dev_ptr, p_ci, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def create_sampler_ycbcr_conversion_raw!(dev_ptr: RawPtr, p_ci: RawPtr) -> Result[UInt64, Int32]
  pfn0 = resolve_dev_pfn(dev_ptr, "vkCreateSamplerYcbcrConversion")
  pfn = if pfn0 != 0_u64 then pfn0 else resolve_dev_pfn(dev_ptr, "vkCreateSamplerYcbcrConversionKHR") end
  return Err(abi.VK_ERROR_EXTENSION_NOT_PRESENT) if pfn == 0_u64
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "vkCreateSamplerYcbcrConversion") do
    Ffi.call[Int32](abi.u64_to_raw(pfn), dev_ptr, p_ci, Ffi.null, out.as_mut_ptr)
  end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def destroy_sampler_ycbcr_conversion_raw!(dev_ptr: RawPtr, conv: UInt64)
  return if conv == 0_u64
  pfn0 = resolve_dev_pfn(dev_ptr, "vkDestroySamplerYcbcrConversion")
  pfn = if pfn0 != 0_u64 then pfn0 else resolve_dev_pfn(dev_ptr, "vkDestroySamplerYcbcrConversionKHR") end
  if pfn != 0_u64
    trusted(reason: "vkDestroySamplerYcbcrConversion") do
      Ffi.call[Unit](abi.u64_to_raw(pfn), dev_ptr, conv, Ffi.null)
    end
  end
end

pub def create_desc_set_layout_raw!(dev_ptr: RawPtr, p_ci: RawPtr) -> Result[UInt64, Int32]
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "vkCreateDescriptorSetLayout(DXVK)") do vkdxvk.create_desc_set_layout(dev_ptr, p_ci, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def create_desc_pool_raw!(dev_ptr: RawPtr, p_ci: RawPtr) -> Result[UInt64, Int32]
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "vkCreateDescriptorPool(DXVK)") do vkdxvk.create_desc_pool(dev_ptr, p_ci, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def reset_desc_pool_raw!(dev_ptr: RawPtr, pool: UInt64, flags: UInt32) -> Int32
  return abi.VK_SUCCESS if pool == 0_u64
  trusted(reason: "vkResetDescriptorPool(DXVK)") do vkdxvk.reset_desc_pool(dev_ptr, pool, flags) end
end

pub def allocate_desc_sets_raw!(dev_ptr: RawPtr, p_ai: RawPtr, cnt: UInt32) -> Result[Array[UInt64], Int32]
  return Ok(Array[UInt64].new) if cnt == 0_u32
  mut out_buf = Array[UInt8].filled(cnt.to_u64 * 8_u64, 0_u8)
  rc = trusted(reason: "vkAllocateDescriptorSets(DXVK)") do vkdxvk.allocate_desc_sets(dev_ptr, p_ai, out_buf.as_mut_ptr) end
  return Err(rc) if rc != abi.VK_SUCCESS
  ob = out_buf.as_bytes
  mut sets = Array[UInt64].with_capacity(cnt.to_u64)
  for i in 0_u64...cnt.to_u64
    sets.push!(endian.read_le_u64(ob, i * 8_u64))
  end
  Ok(take sets)
end

pub def free_desc_sets_raw!(dev_ptr: RawPtr, pool: UInt64, sets: Array[UInt64]) -> Int32
  return abi.VK_SUCCESS if pool == 0_u64 || sets.size == 0_u64
  mut sb = Array[UInt8].filled(sets.size * 8_u64, 0_u8)
  for i in 0_u64...sets.size
    abi.put_u64!(mut sb, i.to_int * 8, sets[i])
  end
  trusted(reason: "vkFreeDescriptorSets(DXVK)") do vkdxvk.free_desc_sets(dev_ptr, pool, sets.size.to_u32, sb.as_ptr) end
end

pub def update_desc_sets_raw!(dev_ptr: RawPtr, w_cnt: UInt32, p_writes: RawPtr, c_cnt: UInt32, p_copies: RawPtr)
  return if w_cnt == 0_u32 && c_cnt == 0_u32
  trusted(reason: "vkUpdateDescriptorSets(DXVK)") do vkdxvk.update_desc_sets(dev_ptr, w_cnt, p_writes, c_cnt, p_copies) end
end

pub def create_pipeline_layout_raw!(dev_ptr: RawPtr, p_ci: RawPtr) -> Result[UInt64, Int32]
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "vkCreatePipelineLayout(DXVK)") do vkdxvk.create_pipeline_layout(dev_ptr, p_ci, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def create_compute_pipeline_raw!(dev_ptr: RawPtr, cache: UInt64, p_ci: RawPtr) -> Result[UInt64, Int32]
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "vkCreateComputePipelines(DXVK)") do vkdxvk.create_compute_pipelines(dev_ptr, cache, 1_u32, p_ci, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def create_graphics_pipeline_raw!(dev_ptr: RawPtr, cache: UInt64, p_ci: RawPtr) -> Result[UInt64, Int32]
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "vkCreateGraphicsPipelines(DXVK)") do vkdxvk.create_graphics_pipelines(dev_ptr, cache, 1_u32, p_ci, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def create_render_pass2_raw!(dev_ptr: RawPtr, p_ci: RawPtr) -> Result[UInt64, Int32]
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "vkCreateRenderPass2(DXVK)") do vkdxvk.create_render_pass2(dev_ptr, p_ci, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def create_framebuffer_raw!(dev_ptr: RawPtr, p_ci: RawPtr) -> Result[UInt64, Int32]
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "vkCreateFramebuffer(DXVK)") do vkdxvk.create_framebuffer(dev_ptr, p_ci, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

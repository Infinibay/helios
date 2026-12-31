# Helios Host — Vulkan Object, Pipeline, RenderPass & Framebuffer Execution Submodule
# Owns:    Raw VkDevice FFI calls for images, views, samplers, shaders, descriptors, compute & full graphics pipelines, render passes, framebuffers
# Flow:    vk_exec -> vk_exec_objs -> libvulkan.so.1 (using vk_structs LP64 builders)
# Failure: returns exact negative VkResult codes on Vulkan driver errors; zero panics on empty/invalid inputs
# Debug:   modular <= 650L split of vk_exec.dm with named offsets from vk_structs.dm

module HeliosHostVkExecObjs

import std.core.endian as endian
import std.os.ffi as ffi
import vk_abi as abi
import vk_structs as vs

extern_spec("vkobjs", link: "vulkan")
  def create_image(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_img: RawPtr) -> Int32 as "vkCreateImage"
  def destroy_image(dev: RawPtr, img: UInt64, p_alloc: RawPtr) as "vkDestroyImage"
  def get_image_mem_reqs(dev: RawPtr, img: UInt64, p_reqs: RawPtr) as "vkGetImageMemoryRequirements"
  def bind_image_memory(dev: RawPtr, img: UInt64, mem: UInt64, off: UInt64) -> Int32 as "vkBindImageMemory"
  def bind_image_memory2(dev: RawPtr, cnt: UInt32, p_infos: RawPtr) -> Int32 as "vkBindImageMemory2"
  def create_image_view(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_view: RawPtr) -> Int32 as "vkCreateImageView"
  def destroy_image_view(dev: RawPtr, view: UInt64, p_alloc: RawPtr) as "vkDestroyImageView"
  def create_sampler(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_samp: RawPtr) -> Int32 as "vkCreateSampler"
  def destroy_sampler(dev: RawPtr, samp: UInt64, p_alloc: RawPtr) as "vkDestroySampler"
  def create_shader_module(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_mod: RawPtr) -> Int32 as "vkCreateShaderModule"
  def destroy_shader_module(dev: RawPtr, shmod: UInt64, p_alloc: RawPtr) as "vkDestroyShaderModule"
  def create_desc_set_layout(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_dsl: RawPtr) -> Int32 as "vkCreateDescriptorSetLayout"
  def destroy_desc_set_layout(dev: RawPtr, dsl: UInt64, p_alloc: RawPtr) as "vkDestroyDescriptorSetLayout"
  def create_desc_pool(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_pool: RawPtr) -> Int32 as "vkCreateDescriptorPool"
  def destroy_desc_pool(dev: RawPtr, pool: UInt64, p_alloc: RawPtr) as "vkDestroyDescriptorPool"
  def reset_desc_pool(dev: RawPtr, pool: UInt64, flags: UInt32) -> Int32 as "vkResetDescriptorPool"
  def allocate_desc_sets(dev: RawPtr, p_ai: RawPtr, p_sets: RawPtr) -> Int32 as "vkAllocateDescriptorSets"
  def update_desc_sets(dev: RawPtr, w_cnt: UInt32, p_writes: RawPtr, c_cnt: UInt32, p_copies: RawPtr) as "vkUpdateDescriptorSets"
  def create_pipeline_layout(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_pl: RawPtr) -> Int32 as "vkCreatePipelineLayout"
  def destroy_pipeline_layout(dev: RawPtr, pl: UInt64, p_alloc: RawPtr) as "vkDestroyPipelineLayout"
  def create_compute_pipelines(dev: RawPtr, cache: UInt64, cnt: UInt32, p_cis: RawPtr, p_alloc: RawPtr, p_pipes: RawPtr) -> Int32 as "vkCreateComputePipelines"
  def create_graphics_pipelines(dev: RawPtr, cache: UInt64, cnt: UInt32, p_cis: RawPtr, p_alloc: RawPtr, p_pipes: RawPtr) -> Int32 as "vkCreateGraphicsPipelines"
  def destroy_pipeline(dev: RawPtr, pipe: UInt64, p_alloc: RawPtr) as "vkDestroyPipeline"
  def create_render_pass(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_rp: RawPtr) -> Int32 as "vkCreateRenderPass"
  def destroy_render_pass(dev: RawPtr, rp: UInt64, p_alloc: RawPtr) as "vkDestroyRenderPass"
  def create_framebuffer(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_fb: RawPtr) -> Int32 as "vkCreateFramebuffer"
  def destroy_framebuffer(dev: RawPtr, fb: UInt64, p_alloc: RawPtr) as "vkDestroyFramebuffer"
end

# ============================================================================
# 1. Images, ImageViews, Samplers & Shaders
# ============================================================================

pub def create_image_ext!(dev_ptr: RawPtr, desc: vs.VkImageDesc) -> Result[UInt64, Int32]
  eff_d = if desc.depth == 0_u32 then 1_u32 else desc.depth end
  return Err(abi.VK_ERROR_UNKNOWN) if !abi.vk_image_extent_valid?(desc.width, desc.height, eff_d)
  ci = vs.build_image_create_info_ext(desc)
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "creating VkImage via vkCreateImage") do vkobjs.create_image(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def destroy_image!(dev_ptr: RawPtr, img: UInt64)
  return if img == 0_u64
  trusted(reason: "destroying live VkImage handle") do vkobjs.destroy_image(dev_ptr, img, Ffi.null) end
end

pub def get_image_mem_reqs(dev_ptr: RawPtr, img: UInt64) -> abi.VkMemRequirements
  return abi.VkMemRequirements.new(size: 0_u64, alignment: 1_u64, memory_type_bits: 0_u32) if img == 0_u64
  mut reqs = Array[UInt8].filled(24_u64, 0_u8)
  trusted(reason: "querying VkMemoryRequirements for live VkImage") do vkobjs.get_image_mem_reqs(dev_ptr, img, reqs.as_mut_ptr) end
  rb = reqs.as_bytes
  abi.VkMemRequirements.new(size: endian.read_le_u64(rb, 0_u64), alignment: endian.read_le_u64(rb, 8_u64), memory_type_bits: endian.read_le_u32(rb, 16_u64))
end

pub def bind_image_memory!(dev_ptr: RawPtr, img: UInt64, mem: UInt64, offset: UInt64) -> Int32
  trusted(reason: "binding VkDeviceMemory to VkImage") do vkobjs.bind_image_memory(dev_ptr, img, mem, offset) end
end

pub def bind_image_memory2!(dev_ptr: RawPtr, img: UInt64, mem: UInt64, offset: UInt64) -> Int32
  bi = abi.build_bind_memory_info(abi.VK_STYPE_BIND_IMAGE_MEMORY_INFO, img, mem, offset)
  trusted(reason: "binding VkDeviceMemory to VkImage via vkBindImageMemory2") do vkobjs.bind_image_memory2(dev_ptr, 1_u32, bi.as_ptr) end
end

pub def create_image_view_ext!(dev_ptr: RawPtr, desc: vs.VkImageViewDesc) -> Result[UInt64, Int32]
  ci = vs.build_image_view_create_info_ext(desc)
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "creating VkImageView via vkCreateImageView") do vkobjs.create_image_view(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def destroy_image_view!(dev_ptr: RawPtr, view: UInt64)
  return if view == 0_u64
  trusted(reason: "destroying live VkImageView handle") do vkobjs.destroy_image_view(dev_ptr, view, Ffi.null) end
end

pub def create_sampler_ext!(dev_ptr: RawPtr, desc: vs.VkSamplerDesc) -> Result[UInt64, Int32]
  ci = vs.build_sampler_create_info_ext(desc)
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "creating VkSampler via vkCreateSampler") do vkobjs.create_sampler(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def destroy_sampler!(dev_ptr: RawPtr, samp: UInt64)
  return if samp == 0_u64
  trusted(reason: "destroying live VkSampler handle") do vkobjs.destroy_sampler(dev_ptr, samp, Ffi.null) end
end

pub def create_shader_module!(dev_ptr: RawPtr, spirv_bytes: Bytes) -> Result[UInt64, Int32]
  return Err(abi.VK_ERROR_UNKNOWN) if spirv_bytes.size < 20_u64 || (spirv_bytes.size % 4_u64) != 0_u64
  mut ci = Array[UInt8].filled(40_u64, 0_u8)
  abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_SHADER_MODULE_CREATE_INFO)
  abi.put_u64!(mut ci, 24, spirv_bytes.size)
  abi.put_u64!(mut ci, 32, ffi.ptr_to_u64(spirv_bytes.as_ptr))
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "creating VkShaderModule from validated SPIR-V bytes") do vkobjs.create_shader_module(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def destroy_shader_module!(dev_ptr: RawPtr, shmod: UInt64)
  return if shmod == 0_u64
  trusted(reason: "destroying live VkShaderModule handle") do vkobjs.destroy_shader_module(dev_ptr, shmod, Ffi.null) end
end

# ============================================================================
# 2. Descriptor Set Layouts, Pools, Sets & Pipeline Layouts
# ============================================================================

pub def create_descriptor_set_layout!(dev_ptr: RawPtr, bindings: Array[abi.VkDescLayoutBinding]) -> Result[UInt64, Int32]
  bc = bindings.size.to_u64
  mut b_buf = Array[UInt8].filled(if bc == 0_u64 then 24_u64 else bc * 24_u64 end, 0_u8)
  for i in 0_u64...bc
    off = i.to_int * 24
    abi.put_u32!(mut b_buf, off, bindings[i].binding)
    abi.put_u32!(mut b_buf, off + 4, bindings[i].descriptor_type)
    abi.put_u32!(mut b_buf, off + 8, bindings[i].descriptor_count)
    abi.put_u32!(mut b_buf, off + 12, bindings[i].stage_flags)
  end
  mut ci = Array[UInt8].filled(32_u64, 0_u8)
  abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO)
  abi.put_u32!(mut ci, 20, bc.to_u32)
  if bc > 0_u64 then abi.put_u64!(mut ci, 24, ffi.ptr_to_u64(b_buf.as_ptr)) end
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "creating VkDescriptorSetLayout via vkCreateDescriptorSetLayout") do vkobjs.create_desc_set_layout(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def destroy_descriptor_set_layout!(dev_ptr: RawPtr, dsl: UInt64)
  return if dsl == 0_u64
  trusted(reason: "destroying live VkDescriptorSetLayout handle") do vkobjs.destroy_desc_set_layout(dev_ptr, dsl, Ffi.null) end
end

pub def create_descriptor_pool!(dev_ptr: RawPtr, max_sets: UInt32, desc_type: UInt32, desc_count: UInt32) -> Result[UInt64, Int32]
  mut ps = Array[UInt8].filled(8_u64, 0_u8)
  abi.put_u32!(mut ps, 0, desc_type)
  abi.put_u32!(mut ps, 4, if desc_count == 0_u32 then 1_u32 else desc_count end)
  mut ci = Array[UInt8].filled(40_u64, 0_u8)
  abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_DESCRIPTOR_POOL_CREATE_INFO)
  abi.put_u32!(mut ci, abi.VK_OFF_FLAGS, abi.VK_DESC_POOL_CREATE_FREE_SET_BIT)
  abi.put_u32!(mut ci, 20, if max_sets == 0_u32 then 1_u32 else max_sets end)
  abi.put_u32!(mut ci, 24, 1_u32)
  abi.put_u64!(mut ci, 32, ffi.ptr_to_u64(ps.as_ptr))
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "creating VkDescriptorPool via vkCreateDescriptorPool") do vkobjs.create_desc_pool(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def destroy_descriptor_pool!(dev_ptr: RawPtr, pool: UInt64)
  return if pool == 0_u64
  trusted(reason: "destroying live VkDescriptorPool handle") do vkobjs.destroy_desc_pool(dev_ptr, pool, Ffi.null) end
end

pub def reset_descriptor_pool!(dev_ptr: RawPtr, pool: UInt64) -> Int32
  return abi.VK_SUCCESS if pool == 0_u64
  trusted(reason: "resetting live VkDescriptorPool via vkResetDescriptorPool") do vkobjs.reset_desc_pool(dev_ptr, pool, 0_u32) end
end

pub def allocate_descriptor_set!(dev_ptr: RawPtr, pool: UInt64, set_layout: UInt64) -> Result[UInt64, Int32]
  mut sl_buf = Array[UInt8].filled(8_u64, 0_u8)
  abi.put_u64!(mut sl_buf, 0, set_layout)
  mut ai = Array[UInt8].filled(40_u64, 0_u8)
  abi.put_u32!(mut ai, abi.VK_OFF_STYPE, abi.VK_STYPE_DESCRIPTOR_SET_ALLOCATE_INFO)
  abi.put_u64!(mut ai, 16, pool)
  abi.put_u32!(mut ai, 24, 1_u32)
  abi.put_u64!(mut ai, 32, ffi.ptr_to_u64(sl_buf.as_ptr))
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "allocating VkDescriptorSet via vkAllocateDescriptorSets") do vkobjs.allocate_desc_sets(dev_ptr, ai.as_ptr, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def update_descriptor_set_buffer!(dev_ptr: RawPtr, dst_set: UInt64, dst_binding: UInt32, desc_type: UInt32, buf: UInt64, offset: UInt64, range: UInt64)
  mut binfo = Array[UInt8].filled(24_u64, 0_u8)
  abi.put_u64!(mut binfo, 0, buf)
  abi.put_u64!(mut binfo, 8, offset)
  abi.put_u64!(mut binfo, 16, range)
  mut wr = Array[UInt8].filled(64_u64, 0_u8)
  abi.put_u32!(mut wr, abi.VK_OFF_STYPE, abi.VK_STYPE_WRITE_DESCRIPTOR_SET)
  abi.put_u64!(mut wr, 16, dst_set)
  abi.put_u32!(mut wr, 24, dst_binding)
  abi.put_u32!(mut wr, 32, 1_u32)
  abi.put_u32!(mut wr, 36, desc_type)
  abi.put_u64!(mut wr, 48, ffi.ptr_to_u64(binfo.as_ptr))
  trusted(reason: "updating VkDescriptorSet buffer binding via vkUpdateDescriptorSets") do vkobjs.update_desc_sets(dev_ptr, 1_u32, wr.as_ptr, 0_u32, Ffi.null) end
end

pub def update_descriptor_set_image!(dev_ptr: RawPtr, dst_set: UInt64, dst_binding: UInt32, desc_type: UInt32, sampler: UInt64, image_view: UInt64, image_layout: UInt32)
  mut iinfo = Array[UInt8].filled(24_u64, 0_u8)
  abi.put_u64!(mut iinfo, 0, sampler)
  abi.put_u64!(mut iinfo, 8, image_view)
  abi.put_u32!(mut iinfo, 16, image_layout)
  mut wr = Array[UInt8].filled(64_u64, 0_u8)
  abi.put_u32!(mut wr, abi.VK_OFF_STYPE, abi.VK_STYPE_WRITE_DESCRIPTOR_SET)
  abi.put_u64!(mut wr, 16, dst_set)
  abi.put_u32!(mut wr, 24, dst_binding)
  abi.put_u32!(mut wr, 32, 1_u32)
  abi.put_u32!(mut wr, 36, desc_type)
  abi.put_u64!(mut wr, 40, ffi.ptr_to_u64(iinfo.as_ptr))
  trusted(reason: "updating VkDescriptorSet image/sampler binding via vkUpdateDescriptorSets") do vkobjs.update_desc_sets(dev_ptr, 1_u32, wr.as_ptr, 0_u32, Ffi.null) end
end

pub def create_pipeline_layout!(dev_ptr: RawPtr, set_layouts: Array[UInt64], push_stage_flags: UInt32, push_size: UInt32) -> Result[UInt64, Int32]
  sc = set_layouts.size.to_u64
  mut sl_buf = Array[UInt8].filled(if sc == 0_u64 then 8_u64 else sc * 8_u64 end, 0_u8)
  for i in 0_u64...sc
    abi.put_u64!(mut sl_buf, i.to_int * 8, set_layouts[i])
  end
  mut pc_buf = Array[UInt8].filled(12_u64, 0_u8)
  abi.put_u32!(mut pc_buf, 0, push_stage_flags)
  abi.put_u32!(mut pc_buf, 8, push_size)
  mut ci = Array[UInt8].filled(48_u64, 0_u8)
  abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_PIPELINE_LAYOUT_CREATE_INFO)
  abi.put_u32!(mut ci, 20, sc.to_u32)
  if sc > 0_u64 then abi.put_u64!(mut ci, 24, ffi.ptr_to_u64(sl_buf.as_ptr)) end
  if push_size > 0_u32
    abi.put_u32!(mut ci, 32, 1_u32)
    abi.put_u64!(mut ci, 40, ffi.ptr_to_u64(pc_buf.as_ptr))
  end
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "creating VkPipelineLayout via vkCreatePipelineLayout") do vkobjs.create_pipeline_layout(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def destroy_pipeline_layout!(dev_ptr: RawPtr, pl: UInt64)
  return if pl == 0_u64
  trusted(reason: "destroying live VkPipelineLayout handle") do vkobjs.destroy_pipeline_layout(dev_ptr, pl, Ffi.null) end
end

# ============================================================================
# 3. Compute & Full Fixed-Function Graphics Pipelines (with Spec Constants)
# ============================================================================

def pack_spec_map_entries(entries: Array[vs.VkSpecMapEntry]) -> Array[UInt8]
  n = entries.size.to_u64
  mut buf = Array[UInt8].filled(if n == 0_u64 then 16_u64 else n * 16_u64 end, 0_u8)
  for i in 0_u64...n
    off = i.to_int * vs.SPEC_MAP_SIZE
    abi.put_u32!(mut buf, off, entries[i].constant_id)
    abi.put_u32!(mut buf, off + 4, entries[i].offset)
    abi.put_u64!(mut buf, off + 8, entries[i].size.to_u64)
  end
  buf
end

def pack_spec_info(entries_cnt: UInt32, map_ptr: UInt64, data_sz: UInt64, data_ptr: UInt64) -> Array[UInt8]
  mut si = Array[UInt8].filled(vs.SPEC_INFO_SIZE, 0_u8)
  abi.put_u32!(mut si, 0, entries_cnt)
  abi.put_u64!(mut si, 8, map_ptr)
  abi.put_u64!(mut si, 16, data_sz)
  abi.put_u64!(mut si, 24, data_ptr)
  si
end

pub def create_compute_pipeline_ext!(
  dev_ptr: RawPtr,
  shader_mod: UInt64,
  entry_name: StrView,
  layout: UInt64,
  spec_entries: Array[vs.VkSpecMapEntry],
  spec_data: Array[UInt8]
) -> Result[UInt64, Int32]
  return Err(abi.VK_ERROR_UNKNOWN) if shader_mod == 0_u64 || layout == 0_u64
  ep = entry_name.to_string
  spec_map_buf = pack_spec_map_entries(spec_entries)
  has_spec = spec_entries.size > 0 && spec_data.size > 0
  spec_info = pack_spec_info(spec_entries.size.to_u32, ffi.ptr_to_u64(spec_map_buf.as_ptr), spec_data.size.to_u64, ffi.ptr_to_u64(spec_data.as_ptr))
  mut ci = Array[UInt8].filled(96_u64, 0_u8)
  abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_COMPUTE_PIPELINE_CREATE_INFO)
  abi.put_u32!(mut ci, 24, abi.VK_STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
  abi.put_u32!(mut ci, 44, abi.VK_SHADER_STAGE_COMPUTE_BIT)
  abi.put_u64!(mut ci, 48, shader_mod)
  abi.put_u64!(mut ci, 56, ffi.ptr_to_u64(ep.as_bytes.as_ptr))
  if has_spec then abi.put_u64!(mut ci, 64, ffi.ptr_to_u64(spec_info.as_ptr)) end
  abi.put_u64!(mut ci, 72, layout)
  abi.put_i32!(mut ci, 88, -1_i32)
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "creating VkPipeline (compute) via vkCreateComputePipelines") do
    vkobjs.create_compute_pipelines(dev_ptr, 0_u64, 1_u32, ci.as_ptr, Ffi.null, out.as_mut_ptr)
  end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

def pack_stencil_state!(mut buf: Array[UInt8], off: Int64, st: vs.VkStencilOpDesc)
  abi.put_u32!(mut buf, off, st.fail_op)
  abi.put_u32!(mut buf, off + 4, st.pass_op)
  abi.put_u32!(mut buf, off + 8, st.depth_fail_op)
  abi.put_u32!(mut buf, off + 12, st.compare_op)
  abi.put_u32!(mut buf, off + 16, st.compare_mask)
  abi.put_u32!(mut buf, off + 20, st.write_mask)
  abi.put_u32!(mut buf, off + 24, st.reference)
end

def pack_raster_and_ds_states(d: vs.VkGraphicsPipelineDesc) -> (Array[UInt8], Array[UInt8])
  mut rast = Array[UInt8].filled(vs.RAST_CI_SIZE, 0_u8)
  abi.put_u32!(mut rast, abi.VK_OFF_STYPE, abi.VK_STYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO)
  abi.put_u32!(mut rast, vs.RAST_OFF_POLY, d.polygon_mode)
  abi.put_u32!(mut rast, vs.RAST_OFF_CULL, d.cull_mode)
  abi.put_u32!(mut rast, vs.RAST_OFF_FRONT, d.front_face)
  abi.put_u32!(mut rast, vs.RAST_OFF_DB_EN, d.depth_bias_enable)
  abi.put_u32!(mut rast, vs.RAST_OFF_DB_CONST, d.depth_bias_const_bits)
  abi.put_u32!(mut rast, vs.RAST_OFF_DB_SLOPE, d.depth_bias_slope_bits)
  abi.put_u32!(mut rast, vs.RAST_OFF_LINE_W, abi.F32_ONE_BITS)
  mut ds = Array[UInt8].filled(vs.DS_CI_SIZE, 0_u8)
  abi.put_u32!(mut ds, abi.VK_OFF_STYPE, abi.VK_STYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO)
  abi.put_u32!(mut ds, vs.DS_OFF_TEST_EN, d.depth_test_enable)
  abi.put_u32!(mut ds, vs.DS_OFF_WRITE_EN, d.depth_write_enable)
  abi.put_u32!(mut ds, vs.DS_OFF_CMP_OP, d.depth_compare_op)
  abi.put_u32!(mut ds, vs.DS_OFF_STENCIL_EN, d.stencil_test_enable)
  pack_stencil_state!(mut ds, vs.DS_OFF_FRONT, d.front_stencil)
  pack_stencil_state!(mut ds, vs.DS_OFF_BACK, d.back_stencil)
  abi.put_u32!(mut ds, vs.DS_OFF_MAX_DEPTH, abi.F32_ONE_BITS)
  (take rast, take ds)
end

def pack_vertex_buffers_and_attrs(d: vs.VkGraphicsPipelineDesc) -> (Array[UInt8], Array[UInt8])
  vbc = d.vertex_bindings.size.to_u64
  mut vb_buf = Array[UInt8].filled(if vbc == 0_u64 then 12_u64 else vbc * 12_u64 end, 0_u8)
  for i in 0_u64...vbc
    off = i.to_int * vs.VTX_BIND_STRIDE
    abi.put_u32!(mut vb_buf, off, d.vertex_bindings[i].binding)
    abi.put_u32!(mut vb_buf, off + 4, d.vertex_bindings[i].stride)
    abi.put_u32!(mut vb_buf, off + 8, d.vertex_bindings[i].input_rate)
  end
  vac = d.vertex_attrs.size.to_u64
  mut va_buf = Array[UInt8].filled(if vac == 0_u64 then 16_u64 else vac * 16_u64 end, 0_u8)
  for i in 0_u64...vac
    off = i.to_int * vs.VTX_ATTR_STRIDE
    abi.put_u32!(mut va_buf, off, d.vertex_attrs[i].location)
    abi.put_u32!(mut va_buf, off + 4, d.vertex_attrs[i].binding)
    abi.put_u32!(mut va_buf, off + 8, d.vertex_attrs[i].vk_format)
    abi.put_u32!(mut va_buf, off + 12, d.vertex_attrs[i].offset)
  end
  (take vb_buf, take va_buf)
end

pub def create_graphics_pipeline_ext!(dev_ptr: RawPtr, d: vs.VkGraphicsPipelineDesc) -> Result[UInt64, Int32]
  return Err(abi.VK_ERROR_UNKNOWN) if d.vert_mod == 0_u64 || d.layout == 0_u64 || d.render_pass == 0_u64
  ep_u64 = ffi.ptr_to_u64(d.entry_name.as_bytes.as_ptr)
  spec_map = pack_spec_map_entries(d.spec_entries)
  has_spec = d.spec_entries.size > 0 && d.spec_data.size > 0
  spec_info = pack_spec_info(d.spec_entries.size.to_u32, ffi.ptr_to_u64(spec_map.as_ptr), d.spec_data.size.to_u64, ffi.ptr_to_u64(d.spec_data.as_ptr))
  stage_cnt = if d.frag_mod != 0_u64 then 2_u32 else 1_u32 end
  mut stages = Array[UInt8].filled(96_u64, 0_u8)
  abi.put_u32!(mut stages, 0, abi.VK_STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
  abi.put_u32!(mut stages, vs.STAGE_OFF_STAGE, abi.VK_SHADER_STAGE_VERTEX_BIT)
  abi.put_u64!(mut stages, vs.STAGE_OFF_MOD, d.vert_mod)
  abi.put_u64!(mut stages, vs.STAGE_OFF_NAME, ep_u64)
  if has_spec then abi.put_u64!(mut stages, vs.STAGE_OFF_SPEC, ffi.ptr_to_u64(spec_info.as_ptr)) end
  if d.frag_mod != 0_u64
    abi.put_u32!(mut stages, vs.STAGE_CI_SIZE, abi.VK_STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
    abi.put_u32!(mut stages, vs.STAGE_CI_SIZE + vs.STAGE_OFF_STAGE, abi.VK_SHADER_STAGE_FRAGMENT_BIT)
    abi.put_u64!(mut stages, vs.STAGE_CI_SIZE + vs.STAGE_OFF_MOD, d.frag_mod)
    abi.put_u64!(mut stages, vs.STAGE_CI_SIZE + vs.STAGE_OFF_NAME, ep_u64)
    if has_spec then abi.put_u64!(mut stages, vs.STAGE_CI_SIZE + vs.STAGE_OFF_SPEC, ffi.ptr_to_u64(spec_info.as_ptr)) end
  end

  (vb_buf, va_buf) = pack_vertex_buffers_and_attrs(d)
  mut vtx = Array[UInt8].filled(vs.VTX_IN_SIZE, 0_u8)
  abi.put_u32!(mut vtx, abi.VK_OFF_STYPE, abi.VK_STYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO)
  abi.put_u32!(mut vtx, 20, d.vertex_bindings.size.to_u32)
  if d.vertex_bindings.size > 0 then abi.put_u64!(mut vtx, 24, ffi.ptr_to_u64(vb_buf.as_ptr)) end
  abi.put_u32!(mut vtx, 32, d.vertex_attrs.size.to_u32)
  if d.vertex_attrs.size > 0 then abi.put_u64!(mut vtx, 40, ffi.ptr_to_u64(va_buf.as_ptr)) end

  mut ia = Array[UInt8].filled(32_u64, 0_u8)
  abi.put_u32!(mut ia, abi.VK_OFF_STYPE, abi.VK_STYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO)
  abi.put_u32!(mut ia, 20, d.topology)
  mut vp = Array[UInt8].filled(48_u64, 0_u8)
  abi.put_u32!(mut vp, abi.VK_OFF_STYPE, abi.VK_STYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO)
  abi.put_u32!(mut vp, 20, 1_u32)
  abi.put_u32!(mut vp, 32, 1_u32)
  (rast, ds) = pack_raster_and_ds_states(d)
  mut ms = Array[UInt8].filled(48_u64, 0_u8)
  abi.put_u32!(mut ms, abi.VK_OFF_STYPE, abi.VK_STYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO)
  abi.put_u32!(mut ms, 20, if d.samples == 0_u32 then 1_u32 else d.samples end)

  mut cb_att = Array[UInt8].filled(vs.BLEND_ATT_SIZE, 0_u8)
  abi.put_u32!(mut cb_att, 0, d.blend_enable)
  abi.put_u32!(mut cb_att, 4, d.src_color)
  abi.put_u32!(mut cb_att, 8, d.dst_color)
  abi.put_u32!(mut cb_att, 12, d.color_op)
  abi.put_u32!(mut cb_att, 16, d.src_alpha)
  abi.put_u32!(mut cb_att, 20, d.dst_alpha)
  abi.put_u32!(mut cb_att, 24, d.alpha_op)
  abi.put_u32!(mut cb_att, 28, d.color_write_mask)
  mut cb_st = Array[UInt8].filled(vs.BLEND_ST_SIZE, 0_u8)
  abi.put_u32!(mut cb_st, abi.VK_OFF_STYPE, abi.VK_STYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO)
  if d.frag_mod != 0_u64
    abi.put_u32!(mut cb_st, vs.BLEND_OFF_ATT_CNT, 1_u32)
    abi.put_u64!(mut cb_st, vs.BLEND_OFF_P_ATTS, ffi.ptr_to_u64(cb_att.as_ptr))
  end
  abi.put_u32!(mut cb_st, vs.BLEND_OFF_CONSTS, d.blend_const_r)
  abi.put_u32!(mut cb_st, vs.BLEND_OFF_CONSTS + 4, d.blend_const_g)
  abi.put_u32!(mut cb_st, vs.BLEND_OFF_CONSTS + 8, d.blend_const_b)
  abi.put_u32!(mut cb_st, vs.BLEND_OFF_CONSTS + 12, d.blend_const_a)

  dc = d.dynamic_states.size.to_u64
  mut dyn_arr = Array[UInt8].filled(if dc == 0_u64 then 8_u64 else dc * 4_u64 end, 0_u8)
  for di in 0_u64...dc
    abi.put_u32!(mut dyn_arr, di.to_int * 4, d.dynamic_states[di])
  end
  mut dyn_st = Array[UInt8].filled(32_u64, 0_u8)
  abi.put_u32!(mut dyn_st, abi.VK_OFF_STYPE, abi.VK_STYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO)
  abi.put_u32!(mut dyn_st, 20, dc.to_u32)
  if dc > 0_u64 then abi.put_u64!(mut dyn_st, 24, ffi.ptr_to_u64(dyn_arr.as_ptr)) end

  mut ci = Array[UInt8].filled(vs.GPIPE_CI_SIZE, 0_u8)
  abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_GRAPHICS_PIPELINE_CREATE_INFO)
  abi.put_u32!(mut ci, vs.GPIPE_OFF_STAGE_CNT, stage_cnt)
  abi.put_u64!(mut ci, vs.GPIPE_OFF_P_STAGES, ffi.ptr_to_u64(stages.as_ptr))
  abi.put_u64!(mut ci, vs.GPIPE_OFF_P_VTX, ffi.ptr_to_u64(vtx.as_ptr))
  abi.put_u64!(mut ci, vs.GPIPE_OFF_P_IA, ffi.ptr_to_u64(ia.as_ptr))
  abi.put_u64!(mut ci, vs.GPIPE_OFF_P_VP, ffi.ptr_to_u64(vp.as_ptr))
  abi.put_u64!(mut ci, vs.GPIPE_OFF_P_RAST, ffi.ptr_to_u64(rast.as_ptr))
  abi.put_u64!(mut ci, vs.GPIPE_OFF_P_MS, ffi.ptr_to_u64(ms.as_ptr))
  abi.put_u64!(mut ci, vs.GPIPE_OFF_P_DS, ffi.ptr_to_u64(ds.as_ptr))
  abi.put_u64!(mut ci, vs.GPIPE_OFF_P_BLEND, ffi.ptr_to_u64(cb_st.as_ptr))
  abi.put_u64!(mut ci, vs.GPIPE_OFF_P_DYN, ffi.ptr_to_u64(dyn_st.as_ptr))
  abi.put_u64!(mut ci, vs.GPIPE_OFF_LAYOUT, d.layout)
  abi.put_u64!(mut ci, vs.GPIPE_OFF_RP, d.render_pass)
  abi.put_i32!(mut ci, vs.GPIPE_OFF_BASE_IDX, -1_i32)
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "creating VkPipeline (graphics) via vkCreateGraphicsPipelines") do
    vkobjs.create_graphics_pipelines(dev_ptr, 0_u64, 1_u32, ci.as_ptr, Ffi.null, out.as_mut_ptr)
  end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def destroy_pipeline!(dev_ptr: RawPtr, pipe: UInt64)
  return if pipe == 0_u64
  trusted(reason: "destroying live VkPipeline handle") do vkobjs.destroy_pipeline(dev_ptr, pipe, Ffi.null) end
end

# ============================================================================
# 4. RenderPasses (Color, Color+Depth/Stencil, Depth-Only) & Framebuffers
# ============================================================================

pub def create_render_pass_ext!(dev_ptr: RawPtr, d: vs.VkRenderPassDesc) -> Result[UInt64, Int32]
  has_color = d.color_format != 0_u32
  has_depth = d.depth_format != 0_u32
  eff_samples = if d.samples == 0_u32 then 1_u32 else d.samples end
  att_cnt = (if has_color then 1_u32 else 0_u32 end) + (if has_depth then 1_u32 else 0_u32 end)
  return Err(abi.VK_ERROR_UNKNOWN) if att_cnt == 0_u32
  mut atts = Array[UInt8].filled(att_cnt.to_u64 * 36_u64, 0_u8)
  mut idx: Int64 = 0
  if has_color
    abi.put_u32!(mut atts, idx * vs.ATT_DESC_SIZE + vs.ATT_OFF_FORMAT, d.color_format)
    abi.put_u32!(mut atts, idx * vs.ATT_DESC_SIZE + vs.ATT_OFF_SAMPLES, eff_samples)
    abi.put_u32!(mut atts, idx * vs.ATT_DESC_SIZE + vs.ATT_OFF_LOAD_OP, d.color_load_op)
    abi.put_u32!(mut atts, idx * vs.ATT_DESC_SIZE + vs.ATT_OFF_STORE_OP, d.color_store_op)
    abi.put_u32!(mut atts, idx * vs.ATT_DESC_SIZE + vs.ATT_OFF_STENCIL_LOAD, 2_u32)
    abi.put_u32!(mut atts, idx * vs.ATT_DESC_SIZE + vs.ATT_OFF_STENCIL_STORE, 1_u32)
    abi.put_u32!(mut atts, idx * vs.ATT_DESC_SIZE + vs.ATT_OFF_INIT_LAY, d.color_initial_layout)
    abi.put_u32!(mut atts, idx * vs.ATT_DESC_SIZE + vs.ATT_OFF_FINAL_LAY, d.color_final_layout)
    idx += 1
  end
  depth_att_idx = idx.to_u32
  if has_depth
    abi.put_u32!(mut atts, idx * vs.ATT_DESC_SIZE + vs.ATT_OFF_FORMAT, d.depth_format)
    abi.put_u32!(mut atts, idx * vs.ATT_DESC_SIZE + vs.ATT_OFF_SAMPLES, eff_samples)
    abi.put_u32!(mut atts, idx * vs.ATT_DESC_SIZE + vs.ATT_OFF_LOAD_OP, d.depth_load_op)
    abi.put_u32!(mut atts, idx * vs.ATT_DESC_SIZE + vs.ATT_OFF_STORE_OP, d.depth_store_op)
    abi.put_u32!(mut atts, idx * vs.ATT_DESC_SIZE + vs.ATT_OFF_STENCIL_LOAD, d.stencil_load_op)
    abi.put_u32!(mut atts, idx * vs.ATT_DESC_SIZE + vs.ATT_OFF_STENCIL_STORE, d.stencil_store_op)
    abi.put_u32!(mut atts, idx * vs.ATT_DESC_SIZE + vs.ATT_OFF_INIT_LAY, abi.VK_IMAGE_LAYOUT_UNDEFINED)
    abi.put_u32!(mut atts, idx * vs.ATT_DESC_SIZE + vs.ATT_OFF_FINAL_LAY, d.depth_final_layout)
  end
  mut cref = Array[UInt8].filled(8_u64, 0_u8)
  abi.put_u32!(mut cref, 0, 0_u32)
  abi.put_u32!(mut cref, 4, abi.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
  mut dref = Array[UInt8].filled(8_u64, 0_u8)
  abi.put_u32!(mut dref, 0, depth_att_idx)
  abi.put_u32!(mut dref, 4, abi.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
  mut sub = Array[UInt8].filled(vs.SUBPASS_SIZE, 0_u8)
  abi.put_u32!(mut sub, vs.SUBPASS_OFF_BIND_PT, abi.VK_PIPELINE_BIND_POINT_GRAPHICS)
  if has_color
    abi.put_u32!(mut sub, vs.SUBPASS_OFF_COLOR_CNT, 1_u32)
    abi.put_u64!(mut sub, vs.SUBPASS_OFF_P_COLOR, ffi.ptr_to_u64(cref.as_ptr))
  end
  if has_depth
    abi.put_u64!(mut sub, vs.SUBPASS_OFF_P_DEPTH, ffi.ptr_to_u64(dref.as_ptr))
  end
  mut ci = Array[UInt8].filled(vs.RP_CI_SIZE, 0_u8)
  abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_RENDER_PASS_CREATE_INFO)
  abi.put_u32!(mut ci, vs.RP_OFF_ATT_CNT, att_cnt)
  abi.put_u64!(mut ci, vs.RP_OFF_P_ATTS, ffi.ptr_to_u64(atts.as_ptr))
  abi.put_u32!(mut ci, vs.RP_OFF_SUB_CNT, 1_u32)
  abi.put_u64!(mut ci, vs.RP_OFF_P_SUBS, ffi.ptr_to_u64(sub.as_ptr))
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "creating VkRenderPass via vkCreateRenderPass") do vkobjs.create_render_pass(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def destroy_render_pass!(dev_ptr: RawPtr, rp: UInt64)
  return if rp == 0_u64
  trusted(reason: "destroying live VkRenderPass handle") do vkobjs.destroy_render_pass(dev_ptr, rp, Ffi.null) end
end

pub def create_framebuffer_ext!(dev_ptr: RawPtr, render_pass: UInt64, attachment_views: Array[UInt64], width: UInt32, height: UInt32, layers: UInt32) -> Result[UInt64, Int32]
  return Err(abi.VK_ERROR_UNKNOWN) if !abi.vk_image_extent_valid?(width, height, 1_u32) || attachment_views.size == 0
  ac = attachment_views.size.to_u64
  mut av = Array[UInt8].filled(ac * 8_u64, 0_u8)
  for i in 0_u64...ac
    abi.put_u64!(mut av, i.to_int * 8, attachment_views[i])
  end
  mut ci = Array[UInt8].filled(vs.FB_CI_SIZE, 0_u8)
  abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_FRAMEBUFFER_CREATE_INFO)
  abi.put_u64!(mut ci, vs.FB_OFF_RP, render_pass)
  abi.put_u32!(mut ci, vs.FB_OFF_ATT_CNT, ac.to_u32)
  abi.put_u64!(mut ci, vs.FB_OFF_P_ATTS, ffi.ptr_to_u64(av.as_ptr))
  abi.put_u32!(mut ci, vs.FB_OFF_W, width)
  abi.put_u32!(mut ci, vs.FB_OFF_H, height)
  abi.put_u32!(mut ci, vs.FB_OFF_LAYERS, if layers == 0_u32 then 1_u32 else layers end)
  mut out = Array[UInt8].filled(8_u64, 0_u8)
  rc = trusted(reason: "creating VkFramebuffer via vkCreateFramebuffer") do vkobjs.create_framebuffer(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
  if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
end

pub def destroy_framebuffer!(dev_ptr: RawPtr, fb: UInt64)
  return if fb == 0_u64
  trusted(reason: "destroying live VkFramebuffer handle") do vkobjs.destroy_framebuffer(dev_ptr, fb, Ffi.null) end
end

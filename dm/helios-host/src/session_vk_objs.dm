# Helios Host — Vulkan Images, Views, Samplers, Shaders, Descriptors, Pipelines & RenderPasses
# Owns:    OP_VK_* handlers for images/views/samplers, SPIR-V shaders, descriptors (buffer+image/sampler), pipelines, render passes, framebuffers
# Flow:    session -> session_vk_objs -> vk_exec / cache.SpirvCas / session_resources
# Failure: validates handles via GenSlab + ICD tables + SPIR-V CAS, logs Vulkan driver errors via helios_proto.debug_trace
# Debug:   HELIOS_DEBUG=gpu traces Vulkan pipeline/descriptor/image failures with named VkResult codes

module HeliosHostSessionVkObjs

import helios_proto.opcodes as op
import helios_proto.handle as handle
import helios_proto.codec as codec
import helios_proto.debug_trace as dt
import slab as slab
import cache as cache
import gpu_backend as gpu
import present_ipc as pipc
import vk_exec as vk_exec
import vk_structs as vs
import session_auth as sa
import session_resources as res

def vk_result_ok_reply(rc: Int32) -> sa.DispatchOutcome
  mut w = codec.BinWriter.create
  w.write_i32!(rc)
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def log_vk_failure(ctx_id: UInt64, label: StrView, rc: Int32, detail: StrView)
  dt.log_error_line(dt.format_vk_error("helios-host/vk-objs", ctx_id, label, rc, detail))
end

# ============================================================================
# 1. Images, ImageViews & Samplers
# ============================================================================

def dispatch_vk_create_image!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  width = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateImage missing width") end
  height = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateImage missing height") end
  vk_fmt = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateImage missing format") end
  usage = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateImage missing usage") end
  depth = match r.read_u32! when Ok(v) then (if v == 0_u32 then 1_u32 else v end) when Err(_) then 1_u32 end
  img_type = match r.read_u32! when Ok(v) then v when Err(_) then 1_u32 end
  mip_lvls = match r.read_u32! when Ok(v) then (if v == 0_u32 then 1_u32 else v end) when Err(_) then 1_u32 end
  arr_layers = match r.read_u32! when Ok(v) then (if v == 0_u32 then 1_u32 else v end) when Err(_) then 1_u32 end
  samples = match r.read_u32! when Ok(v) then (if v == 0_u32 then 1_u32 else v end) when Err(_) then 1_u32 end
  img_flags = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  if !vk_exec.vk_image_extent_valid?(width, height, depth)
    return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateImage invalid extent")
  end
  mut vk_img: UInt64 = 0_u64
  if vk_dev.alive?
    desc = vs.VkImageDesc.new(
      width: width, height: height, depth: depth, image_type: img_type, vk_format: vk_fmt,
      mip_levels: mip_lvls, array_layers: arr_layers, samples: samples,
      tiling: vk_exec.VK_IMAGE_TILING_OPTIMAL, usage: usage, flags: img_flags
    )
    vk_img = match vk_dev.create_image_ext!(desc)
      when Ok(img) then img
      when Err(rc)
        log_vk_failure(contexts[ctx_idx].context_id, "vkCreateImage", rc, "image creation failed")
        return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateImage failed")
    end
  end
  entry = res.ImageResource.new(width: width, height: height, vk_format: vk_fmt, usage: usage, bound_memory: 0_u64, vk_handle: vk_img)
  match contexts[ctx_idx].images.insert!(entry)
    when Ok(h)
      if vk_img != 0_u64 then contexts[ctx_idx].replay_table.add_image!(h.raw, vk_img) end
      mut w = codec.BinWriter.create
      w.write_u64!(h.raw)
      sa.DispatchOutcome.ok_reply(w.to_array)
    when Err(e)
      if vk_dev.alive? && vk_img != 0_u64 then vk_dev.destroy_image!(vk_img) end
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "image handle cap exceeded")
  end
end

def dispatch_vk_destroy_image!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyImage missing handle") end
  match contexts[ctx_idx].images.remove!(handle.HeliosHandle.from_raw(raw_h))
    when Ok(entry)
      _ = contexts[ctx_idx].replay_table.images.remove_val!(raw_h)
      if vk_dev.alive? && entry.vk_handle != 0_u64 then vk_dev.destroy_image!(entry.vk_handle) end
      sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    when Err(e) then sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid image handle")
  end
end

def dispatch_vk_get_image_mem_reqs!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "GetImageMemReqs missing handle") end
  img = match contexts[ctx_idx].images.get_clone(handle.HeliosHandle.from_raw(raw_h))
    when Ok(im) then im
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid image handle")
  end
  mut w = codec.BinWriter.create
  if vk_dev.alive? && img.vk_handle != 0_u64
    reqs = vk_dev.get_image_mem_reqs(img.vk_handle)
    w.write_u64!(reqs.size)
    w.write_u64!(reqs.alignment)
    w.write_u32!(reqs.memory_type_bits)
  else
    bpp = pipc.vk_format_bpp(img.vk_format.to_i32)
    w.write_u64!(img.width.to_u64 * img.height.to_u64 * bpp.to_u64)
    w.write_u64!(4096_u64)
    w.write_u32!(0xFFFF_FFFF_u32)
  end
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def dispatch_vk_bind_image_memory!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  img_h_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "BindImageMemory missing image") end
  mem_h_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "BindImageMemory missing memory") end
  off = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "BindImageMemory missing offset") end
  img_h = handle.HeliosHandle.from_raw(img_h_raw)
  mut img = match contexts[ctx_idx].images.get_clone(img_h)
    when Ok(im) then im
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid image handle")
  end
  mut mem_vk: UInt64 = 0_u64
  mut found_mem = false
  if contexts[ctx_idx].icd_wire_mode
    for mi in 0_u64...contexts[ctx_idx].icd_memories.size.to_u64
      if contexts[ctx_idx].icd_memories[mi].alive && contexts[ctx_idx].icd_memories[mi].guest_handle == mem_h_raw
        mem_vk = contexts[ctx_idx].icd_memories[mi].vk_handle
        found_mem = true
        break
      end
    end
  end
  if !found_mem
    mem = match contexts[ctx_idx].memories.get_clone(handle.HeliosHandle.from_raw(mem_h_raw))
      when Ok(m)  then m
      when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid memory handle")
    end
    mem_vk = mem.vk_handle
  end
  if vk_dev.alive? && img.vk_handle != 0_u64 && mem_vk != 0_u64
    rc = vk_dev.bind_image_memory2!(img.vk_handle, mem_vk, off)
    if rc != gpu.VK_SUCCESS
      log_vk_failure(contexts[ctx_idx].context_id, "vkBindImageMemory2", rc, "image bind failed")
      return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkBindImageMemory2 failed")
    end
  end
  img.bound_memory = mem_h_raw
  _ = contexts[ctx_idx].images.replace!(img_h, take img)
  sa.DispatchOutcome.ok_reply(Array[UInt8].new)
end

def dispatch_vk_create_image_view!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  img_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateImageView missing image") end
  vk_fmt = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateImageView missing format") end
  aspect = match r.read_u32! when Ok(v) then v when Err(_) then vk_exec.VK_IMAGE_ASPECT_COLOR_BIT end
  vtype = match r.read_u32! when Ok(v) then v when Err(_) then 1_u32 end
  bmip = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  lcnt = match r.read_u32! when Ok(v) then (if v == 0_u32 then 1_u32 else v end) when Err(_) then 1_u32 end
  blay = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  acnt = match r.read_u32! when Ok(v) then (if v == 0_u32 then 1_u32 else v end) when Err(_) then 1_u32 end
  sw_r = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  sw_g = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  sw_b = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  sw_a = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  img = match contexts[ctx_idx].images.get_clone(handle.HeliosHandle.from_raw(img_raw))
    when Ok(im) then im
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid image handle")
  end
  mut vk_h: UInt64 = 0_u64
  if vk_dev.alive? && img.vk_handle != 0_u64
    vdesc = vs.VkImageViewDesc.new(
      image: img.vk_handle, view_type: vtype, vk_format: vk_fmt, aspect_mask: aspect,
      base_mip: bmip, level_count: lcnt, base_layer: blay, layer_count: acnt,
      swizzle_r: sw_r, swizzle_g: sw_g, swizzle_b: sw_b, swizzle_a: sw_a
    )
    vk_h = match vk_dev.create_image_view_ext!(vdesc)
      when Ok(v) then v
      when Err(rc)
        log_vk_failure(contexts[ctx_idx].context_id, "vkCreateImageView", rc, "image view creation failed")
        return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateImageView failed")
    end
  end
  match contexts[ctx_idx].image_views.insert!(res.VkObjResource.new(vk_handle: vk_h))
    when Ok(h)
      mut w = codec.BinWriter.create
      w.write_u64!(h.raw)
      sa.DispatchOutcome.ok_reply(w.to_array)
    when Err(e)
      if vk_dev.alive? && vk_h != 0_u64 then vk_dev.destroy_image_view!(vk_h) end
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "image view handle cap exceeded")
  end
end

def dispatch_vk_destroy_image_view!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyImageView missing handle") end
  match contexts[ctx_idx].image_views.remove!(handle.HeliosHandle.from_raw(raw_h))
    when Ok(v)
      _ = contexts[ctx_idx].replay_table.image_views.remove_val!(raw_h)
      if vk_dev.alive? && v.vk_handle != 0_u64 then vk_dev.destroy_image_view!(v.vk_handle) end
      sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    when Err(e) then sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid image view handle")
  end
end

def dispatch_vk_create_sampler!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  mag = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  min_f = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  addr = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  mm = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  min_lod = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  max_lod = match r.read_u32! when Ok(v) then v when Err(_) then vk_exec.F32_MAX_LOD_1000_BITS end
  mut vk_h: UInt64 = 0_u64
  if vk_dev.alive?
    sdesc = vs.VkSamplerDesc.new(mag_filter: mag, min_filter: min_f, addr_mode: addr, mipmap_mode: mm, min_lod_bits: min_lod, max_lod_bits: max_lod)
    vk_h = match vk_dev.create_sampler_ext!(sdesc)
      when Ok(s) then s
      when Err(rc)
        log_vk_failure(contexts[ctx_idx].context_id, "vkCreateSampler", rc, "sampler creation failed")
        return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateSampler failed")
    end
  end
  match contexts[ctx_idx].samplers.insert!(res.VkObjResource.new(vk_handle: vk_h))
    when Ok(h)
      mut w = codec.BinWriter.create
      w.write_u64!(h.raw)
      sa.DispatchOutcome.ok_reply(w.to_array)
    when Err(e)
      if vk_dev.alive? && vk_h != 0_u64 then vk_dev.destroy_sampler!(vk_h) end
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "sampler handle cap exceeded")
  end
end

def dispatch_vk_destroy_sampler!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroySampler missing handle") end
  match contexts[ctx_idx].samplers.remove!(handle.HeliosHandle.from_raw(raw_h))
    when Ok(s)
      _ = contexts[ctx_idx].replay_table.samplers.remove_val!(raw_h)
      if vk_dev.alive? && s.vk_handle != 0_u64 then vk_dev.destroy_sampler!(s.vk_handle) end
      sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    when Err(e) then sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid sampler handle")
  end
end

# ============================================================================
# 2. Descriptors, Pipeline Layouts, Pipelines, RenderPasses & Framebuffers
# ============================================================================

def dispatch_vk_create_desc_set_layout!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  cnt = match r.read_u32! when Ok(v) then v.to_u64 when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateDescSetLayout missing count") end
  return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "too many descriptor bindings") if cnt > 64_u64
  mut bindings = Array[vk_exec.VkDescLayoutBinding].with_capacity(cnt)
  mut dyn_cnt_total: UInt64 = 0_u64
  for _i in 0_u64...cnt
    b = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "truncated binding") end
    dtype = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "truncated desc_type") end
    dc = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "truncated desc_count") end
    sf = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "truncated stage_flags") end
    if dtype == vk_exec.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC || dtype == vk_exec.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC
      dyn_cnt_total += dc.to_u64
    end
    bindings.push!(vk_exec.VkDescLayoutBinding.new(binding: b, descriptor_type: dtype, descriptor_count: dc, stage_flags: sf))
  end
  mut vk_h: UInt64 = 0_u64
  if vk_dev.alive?
    vk_h = match vk_dev.create_descriptor_set_layout!(bindings)
      when Ok(l) then l
      when Err(rc)
        log_vk_failure(contexts[ctx_idx].context_id, "vkCreateDescriptorSetLayout", rc, "layout creation failed")
        return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateDescriptorSetLayout failed")
    end
  end
  match contexts[ctx_idx].desc_set_layouts.insert!(res.VkObjResource.new(vk_handle: vk_h))
    when Ok(h)
      if dyn_cnt_total > 0_u64 then contexts[ctx_idx].replay_table.add_dsl_dyn_count!(h.raw, dyn_cnt_total) end
      mut w = codec.BinWriter.create
      w.write_u64!(h.raw)
      sa.DispatchOutcome.ok_reply(w.to_array)
    when Err(e)
      if vk_dev.alive? && vk_h != 0_u64 then vk_dev.destroy_descriptor_set_layout!(vk_h) end
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "descriptor set layout handle cap exceeded")
  end
end

def dispatch_vk_destroy_desc_set_layout!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyDescSetLayout missing handle") end
  match contexts[ctx_idx].desc_set_layouts.remove!(handle.HeliosHandle.from_raw(raw_h))
    when Ok(l)
      if vk_dev.alive? && l.vk_handle != 0_u64 then vk_dev.destroy_descriptor_set_layout!(l.vk_handle) end
      sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    when Err(e) then sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid descriptor set layout handle")
  end
end

def dispatch_vk_create_desc_pool!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  max_sets = match r.read_u32! when Ok(v) then v when Err(_) then 4_u32 end
  dtype = match r.read_u32! when Ok(v) then v when Err(_) then vk_exec.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER end
  dcnt = match r.read_u32! when Ok(v) then v when Err(_) then 4_u32 end
  mut vk_h: UInt64 = 0_u64
  if vk_dev.alive?
    vk_h = match vk_dev.create_descriptor_pool!(max_sets, dtype, dcnt)
      when Ok(p) then p
      when Err(rc)
        log_vk_failure(contexts[ctx_idx].context_id, "vkCreateDescriptorPool", rc, "pool creation failed")
        return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateDescriptorPool failed")
    end
  end
  match contexts[ctx_idx].desc_pools.insert!(res.VkObjResource.new(vk_handle: vk_h))
    when Ok(h)
      mut w = codec.BinWriter.create
      w.write_u64!(h.raw)
      sa.DispatchOutcome.ok_reply(w.to_array)
    when Err(e)
      if vk_dev.alive? && vk_h != 0_u64 then vk_dev.destroy_descriptor_pool!(vk_h) end
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "descriptor pool handle cap exceeded")
  end
end

def dispatch_vk_destroy_desc_pool!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyDescPool missing handle") end
  match contexts[ctx_idx].desc_pools.remove!(handle.HeliosHandle.from_raw(raw_h))
    when Ok(p)
      if vk_dev.alive? && p.vk_handle != 0_u64 then vk_dev.destroy_descriptor_pool!(p.vk_handle) end
      sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    when Err(e) then sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid descriptor pool handle")
  end
end

def dispatch_vk_reset_desc_pool!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "ResetDescPool missing handle") end
  pool = match contexts[ctx_idx].desc_pools.get_clone(handle.HeliosHandle.from_raw(raw_h))
    when Ok(p)  then p
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid descriptor pool handle")
  end
  rc = if vk_dev.alive? && pool.vk_handle != 0_u64 then vk_dev.reset_descriptor_pool!(pool.vk_handle) else gpu.VK_SUCCESS end
  vk_result_ok_reply(rc)
end

def dispatch_vk_allocate_desc_sets!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  pool_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "AllocateDescSets missing pool") end
  dsl_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "AllocateDescSets missing layout") end
  pool = match contexts[ctx_idx].desc_pools.get_clone(handle.HeliosHandle.from_raw(pool_raw))
    when Ok(p)  then p
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid descriptor pool handle")
  end
  dsl = match contexts[ctx_idx].desc_set_layouts.get_clone(handle.HeliosHandle.from_raw(dsl_raw))
    when Ok(l)  then l
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid descriptor set layout handle")
  end
  mut vk_h: UInt64 = 0_u64
  if vk_dev.alive? && pool.vk_handle != 0_u64 && dsl.vk_handle != 0_u64
    vk_h = match vk_dev.allocate_descriptor_set!(pool.vk_handle, dsl.vk_handle)
      when Ok(ds) then ds
      when Err(rc)
        log_vk_failure(contexts[ctx_idx].context_id, "vkAllocateDescriptorSets", rc, "descriptor set alloc failed")
        return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkAllocateDescriptorSets failed")
    end
  end
  match contexts[ctx_idx].desc_sets.insert!(res.VkObjResource.new(vk_handle: vk_h))
    when Ok(h)
      if vk_h != 0_u64 then contexts[ctx_idx].replay_table.add_desc_set!(h.raw, vk_h) end
      dyn_cnt = contexts[ctx_idx].replay_table.get_dsl_dyn_count(dsl_raw)
      if dyn_cnt > 0_u64 then contexts[ctx_idx].replay_table.add_desc_set_dyn_count!(h.raw, dyn_cnt) end
      mut w = codec.BinWriter.create
      w.write_u64!(h.raw)
      sa.DispatchOutcome.ok_reply(w.to_array)
    when Err(e)
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "descriptor set handle cap exceeded")
  end
end

def dispatch_vk_update_desc_sets!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  ds_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "UpdateDescSets missing set") end
  binding = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "UpdateDescSets missing binding") end
  dtype = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "UpdateDescSets missing desc_type") end
  obj_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "UpdateDescSets missing object handle") end
  off_or_samp = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  rng_or_lay = match r.read_u64! when Ok(v) then v when Err(_) then vk_exec.VK_WHOLE_SIZE end
  ds = match contexts[ctx_idx].desc_sets.get_clone(handle.HeliosHandle.from_raw(ds_raw))
    when Ok(s)  then s
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid descriptor set handle")
  end
  is_img_desc = dtype == vk_exec.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                dtype == vk_exec.VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                dtype == vk_exec.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
  if is_img_desc
    iv = match contexts[ctx_idx].image_views.get_clone(handle.HeliosHandle.from_raw(obj_raw))
      when Ok(v)  then v
      when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid image view handle")
    end
    mut samp_vk: UInt64 = 0_u64
    if off_or_samp != 0_u64
      sp = match contexts[ctx_idx].samplers.get_clone(handle.HeliosHandle.from_raw(off_or_samp))
        when Ok(v)  then v
        when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid sampler handle")
      end
      samp_vk = sp.vk_handle
    end
    if vk_dev.alive? && ds.vk_handle != 0_u64 && iv.vk_handle != 0_u64
      vk_dev.update_descriptor_set_image!(ds.vk_handle, binding, dtype, samp_vk, iv.vk_handle, rng_or_lay.to_u32)
    end
    return sa.DispatchOutcome.ok_reply(Array[UInt8].new)
  end
  mut buf_vk: UInt64 = 0_u64
  mut found_buf = false
  if contexts[ctx_idx].icd_wire_mode
    for bi in 0_u64...contexts[ctx_idx].icd_buffers.size.to_u64
      if contexts[ctx_idx].icd_buffers[bi].alive && contexts[ctx_idx].icd_buffers[bi].guest_handle == obj_raw
        buf_vk = contexts[ctx_idx].icd_buffers[bi].vk_handle
        found_buf = true
        break
      end
    end
  end
  if !found_buf
    buf = match contexts[ctx_idx].buffers.get_clone(handle.HeliosHandle.from_raw(obj_raw))
      when Ok(b)  then b
      when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid buffer handle")
    end
    buf_vk = buf.vk_handle
  end
  if vk_dev.alive? && ds.vk_handle != 0_u64 && buf_vk != 0_u64
    vk_dev.update_descriptor_set_buffer!(ds.vk_handle, binding, dtype, buf_vk, off_or_samp, rng_or_lay)
  end
  sa.DispatchOutcome.ok_reply(Array[UInt8].new)
end

def dispatch_vk_create_pipeline_layout!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  cnt = match r.read_u32! when Ok(v) then v.to_u64 when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreatePipelineLayout missing count") end
  return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "too many set layouts") if cnt > 16_u64
  mut host_dsls = Array[UInt64].with_capacity(cnt)
  for _i in 0_u64...cnt
    dsl_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "truncated set layout") end
    dsl = match contexts[ctx_idx].desc_set_layouts.get_clone(handle.HeliosHandle.from_raw(dsl_raw))
      when Ok(l)  then l
      when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid descriptor set layout handle")
    end
    host_dsls.push!(dsl.vk_handle)
  end
  push_stages = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  push_size = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  mut vk_h: UInt64 = 0_u64
  if vk_dev.alive?
    vk_h = match vk_dev.create_pipeline_layout!(host_dsls, push_stages, push_size)
      when Ok(pl) then pl
      when Err(rc)
        log_vk_failure(contexts[ctx_idx].context_id, "vkCreatePipelineLayout", rc, "pipeline layout failed")
        return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreatePipelineLayout failed")
    end
  end
  match contexts[ctx_idx].pipeline_layouts.insert!(res.VkObjResource.new(vk_handle: vk_h))
    when Ok(h)
      if vk_h != 0_u64 then contexts[ctx_idx].replay_table.add_pipeline_layout!(h.raw, vk_h) end
      mut w = codec.BinWriter.create
      w.write_u64!(h.raw)
      sa.DispatchOutcome.ok_reply(w.to_array)
    when Err(e)
      if vk_dev.alive? && vk_h != 0_u64 then vk_dev.destroy_pipeline_layout!(vk_h) end
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "pipeline layout handle cap exceeded")
  end
end

def dispatch_vk_destroy_pipeline_layout!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyPipelineLayout missing handle") end
  match contexts[ctx_idx].pipeline_layouts.remove!(handle.HeliosHandle.from_raw(raw_h))
    when Ok(pl)
      _ = contexts[ctx_idx].replay_table.pipeline_layouts.remove_val!(raw_h)
      if vk_dev.alive? && pl.vk_handle != 0_u64 then vk_dev.destroy_pipeline_layout!(pl.vk_handle) end
      sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    when Err(e) then sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid pipeline layout handle")
  end
end

def read_spec_constants!(mut r: codec.BinReader) -> (Array[vs.VkSpecMapEntry], Array[UInt8])
  mut entries = Array[vs.VkSpecMapEntry].new
  mut data = Array[UInt8].new
  cnt = match r.read_u32! when Ok(v) then v when Err(_) then return (take entries, take data) end
  return (take entries, take data) if cnt == 0_u32 || cnt > 64_u32
  for _i in 0_u32...cnt
    cid = match r.read_u32! when Ok(v) then v when Err(_) then break end
    off = match r.read_u32! when Ok(v) then v when Err(_) then break end
    sz = match r.read_u32! when Ok(v) then v when Err(_) then break end
    entries.push!(vs.VkSpecMapEntry.new(constant_id: cid, offset: off, size: sz))
  end
  match r.read_bytes_capped!(65536_u64)
    when Ok(bs)
      for bi in 0_u64...bs.size
        data.push!(bs[bi])
      end
    when Err(_) then ()
  end
  (take entries, take data)
end

def read_stencil_op!(mut r: codec.BinReader) -> vs.VkStencilOpDesc
  f_op = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  p_op = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  df_op = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  cmp = match r.read_u32! when Ok(v) then v when Err(_) then 7_u32 end
  cmask = match r.read_u32! when Ok(v) then v when Err(_) then 0xFF_u32 end
  wmask = match r.read_u32! when Ok(v) then v when Err(_) then 0xFF_u32 end
  ref_v = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  vs.VkStencilOpDesc.new(fail_op: f_op, pass_op: p_op, depth_fail_op: df_op, compare_op: cmp, compare_mask: cmask, write_mask: wmask, reference: ref_v)
end

def parse_graphics_pipeline_ext!(mut r: codec.BinReader, mut d: vs.VkGraphicsPipelineDesc)
  magic = match r.read_u32! when Ok(v) then v when Err(_) then return end
  return if magic != vk_exec.VK_GPIP_EXT_MAGIC
  d.topology = match r.read_u32! when Ok(v) then v when Err(_) then return end
  d.polygon_mode = match r.read_u32! when Ok(v) then v when Err(_) then return end
  d.cull_mode = match r.read_u32! when Ok(v) then v when Err(_) then return end
  d.front_face = match r.read_u32! when Ok(v) then v when Err(_) then return end
  d.depth_bias_enable = match r.read_u32! when Ok(v) then v when Err(_) then return end
  d.depth_bias_const_bits = match r.read_u32! when Ok(v) then v when Err(_) then return end
  d.depth_bias_slope_bits = match r.read_u32! when Ok(v) then v when Err(_) then return end
  d.depth_test_enable = match r.read_u32! when Ok(v) then v when Err(_) then return end
  d.depth_write_enable = match r.read_u32! when Ok(v) then v when Err(_) then return end
  d.depth_compare_op = match r.read_u32! when Ok(v) then v when Err(_) then return end
  d.stencil_test_enable = match r.read_u32! when Ok(v) then v when Err(_) then return end
  d.front_stencil = read_stencil_op!(mut r)
  d.back_stencil = read_stencil_op!(mut r)
  d.blend_enable = match r.read_u32! when Ok(v) then v when Err(_) then return end
  d.src_color = match r.read_u32! when Ok(v) then v when Err(_) then return end
  d.dst_color = match r.read_u32! when Ok(v) then v when Err(_) then return end
  d.color_op = match r.read_u32! when Ok(v) then v when Err(_) then return end
  d.src_alpha = match r.read_u32! when Ok(v) then v when Err(_) then return end
  d.dst_alpha = match r.read_u32! when Ok(v) then v when Err(_) then return end
  d.alpha_op = match r.read_u32! when Ok(v) then v when Err(_) then return end
  d.color_write_mask = match r.read_u32! when Ok(v) then v when Err(_) then return end
  d.blend_const_r = match r.read_u32! when Ok(v) then v when Err(_) then return end
  d.blend_const_g = match r.read_u32! when Ok(v) then v when Err(_) then return end
  d.blend_const_b = match r.read_u32! when Ok(v) then v when Err(_) then return end
  d.blend_const_a = match r.read_u32! when Ok(v) then v when Err(_) then return end
  d.samples = match r.read_u32! when Ok(v) then (if v == 0_u32 then 1_u32 else v end) when Err(_) then return end
  vb_cnt = match r.read_u32! when Ok(v) then (if v > 32_u32 then 32_u32 else v end) when Err(_) then 0_u32 end
  for _vi in 0_u32...vb_cnt
    b = match r.read_u32! when Ok(v) then v when Err(_) then break end
    st = match r.read_u32! when Ok(v) then v when Err(_) then break end
    ir = match r.read_u32! when Ok(v) then v when Err(_) then break end
    d.vertex_bindings.push!(vs.VkVertexBindingDesc.new(binding: b, stride: st, input_rate: ir))
  end
  va_cnt = match r.read_u32! when Ok(v) then (if v > 64_u32 then 64_u32 else v end) when Err(_) then 0_u32 end
  for _ai in 0_u32...va_cnt
    loc = match r.read_u32! when Ok(v) then v when Err(_) then break end
    b = match r.read_u32! when Ok(v) then v when Err(_) then break end
    fmt = match r.read_u32! when Ok(v) then v when Err(_) then break end
    off = match r.read_u32! when Ok(v) then v when Err(_) then break end
    d.vertex_attrs.push!(vs.VkVertexAttrDesc.new(location: loc, binding: b, vk_format: fmt, offset: off))
  end
  dyn_cnt = match r.read_u32! when Ok(v) then (if v > 32_u32 then 32_u32 else v end) when Err(_) then 0_u32 end
  if dyn_cnt > 0_u32
    mut dyns = Array[UInt32].with_capacity(dyn_cnt.to_u64)
    for _di in 0_u32...dyn_cnt
      ds_v = match r.read_u32! when Ok(v) then v when Err(_) then break end
      dyns.push!(ds_v)
    end
    d.dynamic_states = take dyns
  end
  (se, sd) = read_spec_constants!(mut r)
  d.spec_entries = take se
  d.spec_data = take sd
end

def dispatch_vk_create_compute_pipeline!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  sh_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateComputePipeline missing shader") end
  pl_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateComputePipeline missing layout") end
  entry = match r.read_str_capped!(256_u64) when Ok(s) then s when Err(_) then "main" end
  (spec_entries, spec_data) = read_spec_constants!(mut r)
  sh = match contexts[ctx_idx].shaders.get_clone(handle.HeliosHandle.from_raw(sh_raw))
    when Ok(s)  then s
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid shader handle")
  end
  pl = match contexts[ctx_idx].pipeline_layouts.get_clone(handle.HeliosHandle.from_raw(pl_raw))
    when Ok(l)  then l
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid pipeline layout handle")
  end
  mut vk_h: UInt64 = 0_u64
  if vk_dev.alive? && sh.vk_handle != 0_u64 && pl.vk_handle != 0_u64
    vk_h = match vk_dev.create_compute_pipeline_ext!(sh.vk_handle, entry, pl.vk_handle, spec_entries, spec_data)
      when Ok(p) then p
      when Err(rc)
        log_vk_failure(contexts[ctx_idx].context_id, "vkCreateComputePipelines", rc, "compute pipeline failed")
        return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateComputePipelines failed")
    end
  end
  match contexts[ctx_idx].pipelines.insert!(res.VkObjResource.new(vk_handle: vk_h))
    when Ok(h)
      if vk_h != 0_u64 then contexts[ctx_idx].replay_table.add_pipeline!(h.raw, vk_h) end
      mut w = codec.BinWriter.create
      w.write_u64!(h.raw)
      sa.DispatchOutcome.ok_reply(w.to_array)
    when Err(e)
      if vk_dev.alive? && vk_h != 0_u64 then vk_dev.destroy_pipeline!(vk_h) end
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "pipeline handle cap exceeded")
  end
end

def dispatch_vk_create_graphics_pipeline!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  vs_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateGraphicsPipeline missing vs") end
  fs_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateGraphicsPipeline missing fs") end
  pl_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateGraphicsPipeline missing layout") end
  rp_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateGraphicsPipeline missing render_pass") end
  entry = match r.read_str_capped!(256_u64) when Ok(s) then s when Err(_) then "main" end
  vsh = match contexts[ctx_idx].shaders.get_clone(handle.HeliosHandle.from_raw(vs_raw))
    when Ok(s)  then s
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid vert shader handle")
  end
  mut fs_vk: UInt64 = 0_u64
  if fs_raw != 0_u64
    fsh = match contexts[ctx_idx].shaders.get_clone(handle.HeliosHandle.from_raw(fs_raw))
      when Ok(s)  then s
      when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid frag shader handle")
    end
    fs_vk = fsh.vk_handle
  end
  pl = match contexts[ctx_idx].pipeline_layouts.get_clone(handle.HeliosHandle.from_raw(pl_raw))
    when Ok(l)  then l
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid pipeline layout handle")
  end
  rp = match contexts[ctx_idx].render_passes.get_clone(handle.HeliosHandle.from_raw(rp_raw))
    when Ok(p)  then p
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid render pass handle")
  end
  mut desc = vs.default_graphics_pipeline_desc(vsh.vk_handle, fs_vk, entry, pl.vk_handle, rp.vk_handle)
  parse_graphics_pipeline_ext!(mut r, mut desc)
  mut vk_h: UInt64 = 0_u64
  if vk_dev.alive?
    if vsh.vk_handle == 0_u64 || pl.vk_handle == 0_u64 || rp.vk_handle == 0_u64 || (fs_raw != 0_u64 && fs_vk == 0_u64)
      return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::InvalidHandle, "null VkShaderModule, VkPipelineLayout, or VkRenderPass handle")
    end
    vk_h = match vk_dev.create_graphics_pipeline_ext!(desc)
      when Ok(p) then p
      when Err(rc)
        log_vk_failure(contexts[ctx_idx].context_id, "vkCreateGraphicsPipelines", rc, "graphics pipeline failed")
        return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateGraphicsPipelines failed")
    end
  end
  match contexts[ctx_idx].pipelines.insert!(res.VkObjResource.new(vk_handle: vk_h))
    when Ok(h)
      if vk_h != 0_u64 then contexts[ctx_idx].replay_table.add_pipeline!(h.raw, vk_h) end
      mut w = codec.BinWriter.create
      w.write_u64!(h.raw)
      sa.DispatchOutcome.ok_reply(w.to_array)
    when Err(e)
      if vk_dev.alive? && vk_h != 0_u64 then vk_dev.destroy_pipeline!(vk_h) end
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "pipeline handle cap exceeded")
  end
end

def dispatch_vk_destroy_pipeline!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyPipeline missing handle") end
  match contexts[ctx_idx].pipelines.remove!(handle.HeliosHandle.from_raw(raw_h))
    when Ok(p)
      _ = contexts[ctx_idx].replay_table.pipelines.remove_val!(raw_h)
      if vk_dev.alive? && p.vk_handle != 0_u64 then vk_dev.destroy_pipeline!(p.vk_handle) end
      sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    when Err(e) then sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid pipeline handle")
  end
end

def dispatch_vk_create_render_pass!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  vk_fmt = match r.read_u32! when Ok(v) then v when Err(_) then vk_exec.VK_FORMAT_R8G8B8A8_UNORM end
  final_lay = match r.read_u32! when Ok(v) then v when Err(_) then vk_exec.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL end
  c_load = match r.read_u32! when Ok(v) then v when Err(_) then 1_u32 end
  c_store = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  c_init = match r.read_u32! when Ok(v) then v when Err(_) then vk_exec.VK_IMAGE_LAYOUT_UNDEFINED end
  d_fmt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  d_load = match r.read_u32! when Ok(v) then v when Err(_) then 1_u32 end
  d_store = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  s_load = match r.read_u32! when Ok(v) then v when Err(_) then 1_u32 end
  s_store = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  samples = match r.read_u32! when Ok(v) then (if v == 0_u32 then 1_u32 else v end) when Err(_) then 1_u32 end
  d_final = match r.read_u32! when Ok(v) then v when Err(_) then vk_exec.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL end
  mut vk_h: UInt64 = 0_u64
  if vk_dev.alive?
    rp_desc = vs.VkRenderPassDesc.new(
      color_format: vk_fmt, color_final_layout: final_lay, color_load_op: c_load, color_store_op: c_store,
      color_initial_layout: c_init, depth_format: d_fmt, depth_load_op: d_load, depth_store_op: d_store,
      stencil_load_op: s_load, stencil_store_op: s_store, samples: samples, depth_final_layout: d_final
    )
    vk_h = match vk_dev.create_render_pass_ext!(rp_desc)
      when Ok(rp) then rp
      when Err(rc)
        log_vk_failure(contexts[ctx_idx].context_id, "vkCreateRenderPass", rc, "render pass failed")
        return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateRenderPass failed")
    end
  end
  match contexts[ctx_idx].render_passes.insert!(res.VkObjResource.new(vk_handle: vk_h))
    when Ok(h)
      if vk_h != 0_u64 then contexts[ctx_idx].replay_table.add_render_pass!(h.raw, vk_h) end
      mut w = codec.BinWriter.create
      w.write_u64!(h.raw)
      sa.DispatchOutcome.ok_reply(w.to_array)
    when Err(e)
      if vk_dev.alive? && vk_h != 0_u64 then vk_dev.destroy_render_pass!(vk_h) end
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "render pass handle cap exceeded")
  end
end

def dispatch_vk_destroy_render_pass!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyRenderPass missing handle") end
  match contexts[ctx_idx].render_passes.remove!(handle.HeliosHandle.from_raw(raw_h))
    when Ok(rp)
      _ = contexts[ctx_idx].replay_table.render_passes.remove_val!(raw_h)
      if vk_dev.alive? && rp.vk_handle != 0_u64 then vk_dev.destroy_render_pass!(rp.vk_handle) end
      sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    when Err(e) then sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid render pass handle")
  end
end

def dispatch_vk_create_framebuffer!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  rp_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateFramebuffer missing render_pass") end
  iv_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateFramebuffer missing image_view") end
  width = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateFramebuffer missing width") end
  height = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateFramebuffer missing height") end
  rp = match contexts[ctx_idx].render_passes.get_clone(handle.HeliosHandle.from_raw(rp_raw))
    when Ok(p)  then p
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid render pass handle")
  end
  iv = match contexts[ctx_idx].image_views.get_clone(handle.HeliosHandle.from_raw(iv_raw))
    when Ok(v)  then v
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid image view handle")
  end
  mut vk_views = Array[UInt64].with_capacity(4_u64)
  if iv.vk_handle != 0_u64 then vk_views.push!(iv.vk_handle) end
  extra_cnt = match r.read_u32! when Ok(v) then (if v > 8_u32 then 8_u32 else v end) when Err(_) then 0_u32 end
  for _ei in 0_u32...extra_cnt
    e_raw = match r.read_u64! when Ok(v) then v when Err(_) then break end
    eiv = match contexts[ctx_idx].image_views.get_clone(handle.HeliosHandle.from_raw(e_raw))
      when Ok(v)  then v
      when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid extra image view handle")
    end
    if eiv.vk_handle != 0_u64 then vk_views.push!(eiv.vk_handle) end
  end
  layers = match r.read_u32! when Ok(v) then (if v == 0_u32 then 1_u32 else v end) when Err(_) then 1_u32 end
  mut vk_h: UInt64 = 0_u64
  if vk_dev.alive? && rp.vk_handle != 0_u64 && vk_views.size > 0
    vk_h = match vk_dev.create_framebuffer_ext!(rp.vk_handle, vk_views, width, height, layers)
      when Ok(fb) then fb
      when Err(rc)
        log_vk_failure(contexts[ctx_idx].context_id, "vkCreateFramebuffer", rc, "framebuffer failed")
        return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateFramebuffer failed")
    end
  end
  match contexts[ctx_idx].framebuffers.insert!(res.VkObjResource.new(vk_handle: vk_h))
    when Ok(h)
      if vk_h != 0_u64 then contexts[ctx_idx].replay_table.add_framebuffer!(h.raw, vk_h) end
      mut w = codec.BinWriter.create
      w.write_u64!(h.raw)
      sa.DispatchOutcome.ok_reply(w.to_array)
    when Err(e)
      if vk_dev.alive? && vk_h != 0_u64 then vk_dev.destroy_framebuffer!(vk_h) end
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "framebuffer handle cap exceeded")
  end
end

def dispatch_vk_destroy_framebuffer!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyFramebuffer missing handle") end
  match contexts[ctx_idx].framebuffers.remove!(handle.HeliosHandle.from_raw(raw_h))
    when Ok(fb)
      _ = contexts[ctx_idx].replay_table.framebuffers.remove_val!(raw_h)
      if vk_dev.alive? && fb.vk_handle != 0_u64 then vk_dev.destroy_framebuffer!(fb.vk_handle) end
      sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    when Err(e) then sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid framebuffer handle")
  end
end

# ============================================================================
# 3. Shaders, Fences, Semaphores, QueryPools & QueueSubmit2
# ============================================================================

pub def dispatch_vk_create_shader_with_policy!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  payload: Bytes,
  mut spirv_cas: cache.SpirvCas,
  bda_allowed: Bool
) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  code = match r.read_bytes_capped!(sa.MAX_SHADER_UPLOAD_BYTES)
    when Ok(b)  then b
    when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateShaderModule malformed bytes")
  end
  zero_hash: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
  validated = match spirv_cas.insert_and_validate!(zero_hash, code)
    when Ok(v)  then v
    when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::SpirvValidationFailed, "SPIR-V structural validation failed")
  end
  if !bda_allowed && cache.spirv_uses_physical_storage_buffer?(validated.words)
    return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::SpirvValidationFailed, "PhysicalStorageBufferAddresses forbidden in multi-tenant mode")
  end
  mut vk_sm: UInt64 = 0_u64
  if vk_dev.alive?
    vk_sm = match vk_dev.create_shader_module!(code)
      when Ok(sm) then sm
      when Err(rc)
        log_vk_failure(contexts[ctx_idx].context_id, "vkCreateShaderModule", rc, "shader module creation failed")
        return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::SpirvValidationFailed, "vkCreateShaderModule failed")
    end
  end
  shader = res.ShaderResource.new(blake3_hash: validated.blake3_hash, word_count: validated.words.size.to_u64, vk_handle: vk_sm)
  match contexts[ctx_idx].shaders.insert!(shader)
    when Ok(h)
      mut w = codec.BinWriter.create
      w.write_u64!(h.raw)
      w.write_u64!(validated.words.size.to_u64)
      sa.DispatchOutcome.ok_reply(w.to_array)
    when Err(e)
      if vk_dev.alive? && vk_sm != 0_u64 then vk_dev.destroy_shader_module!(vk_sm) end
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "shader handle cap exceeded")
  end
end

pub def dispatch_vk_create_shader!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  payload: Bytes,
  mut spirv_cas: cache.SpirvCas
) -> sa.DispatchOutcome
  dispatch_vk_create_shader_with_policy!(mut contexts, ctx_idx, mut vk_dev, payload, mut spirv_cas, true)
end

# Real 32-byte BLAKE3 SpirvCas lookup for non-DXVK OP_VK_CREATE_SHADER_MODULE_BY_HASH (0x0181) (HOST-04).
pub def dispatch_vk_create_shader_by_hash_with_policy!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  payload: Bytes,
  spirv_cas: cache.SpirvCas,
  bda_allowed: Bool
) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  mut h32: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
  for hi in 0...32
    h32[hi] = match r.read_u8! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
  end
  validated = match spirv_cas.get(h32)
    when Some(v) then v
    when None    then return vk_result_ok_reply(-3_i32)
  end
  if !bda_allowed && cache.spirv_uses_physical_storage_buffer?(validated.words)
    return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::SpirvValidationFailed, "PhysicalStorageBufferAddresses forbidden in multi-tenant mode")
  end
  mut code_bytes = Array[UInt8].with_capacity(validated.words.size.to_u64 * 4_u64)
  for i in 0_u64...validated.words.size.to_u64
    w_u = validated.words[i]
    code_bytes.push!((w_u & 0xFF_u32).to_u8); code_bytes.push!(((w_u >> 8_u32) & 0xFF_u32).to_u8)
    code_bytes.push!(((w_u >> 16_u32) & 0xFF_u32).to_u8); code_bytes.push!(((w_u >> 24_u32) & 0xFF_u32).to_u8)
  end
  mut vk_sm: UInt64 = 0_u64
  if vk_dev.alive?
    vk_sm = match vk_dev.create_shader_module!(code_bytes.as_bytes)
      when Ok(sm)  then sm
      when Err(rc) then return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::SpirvValidationFailed, "vkCreateShaderModuleByHash failed")
    end
  end
  shader = res.ShaderResource.new(blake3_hash: validated.blake3_hash, word_count: validated.words.size.to_u64, vk_handle: vk_sm)
  match contexts[ctx_idx].shaders.insert!(shader)
    when Ok(h)
      mut w = codec.BinWriter.create
      w.write_u64!(h.raw)
      w.write_u64!(validated.words.size.to_u64)
      sa.DispatchOutcome.ok_reply(w.to_array)
    when Err(e)
      if vk_dev.alive? && vk_sm != 0_u64 then vk_dev.destroy_shader_module!(vk_sm) end
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "shader handle cap exceeded")
  end
end

pub def dispatch_vk_create_shader_by_hash!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  payload: Bytes,
  spirv_cas: cache.SpirvCas
) -> sa.DispatchOutcome
  dispatch_vk_create_shader_by_hash_with_policy!(mut contexts, ctx_idx, mut vk_dev, payload, spirv_cas, true)
end

def dispatch_vk_destroy_shader!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyShaderModule missing handle") end
  match contexts[ctx_idx].shaders.remove!(handle.HeliosHandle.from_raw(raw_h))
    when Ok(sh)
      if vk_dev.alive? && sh.vk_handle != 0_u64 then vk_dev.destroy_shader_module!(sh.vk_handle) end
      sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    when Err(e) then sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid shader handle")
  end
end

# Dispatches lock-free Vulkan image/view/sampler/shader/descriptor/pipeline/render-pass/framebuffer ops.
pub def dispatch_vk_obj_local_op!(
  opcode: UInt16,
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  payload: Bytes
) -> Option[sa.DispatchOutcome]
  if opcode == op.OP_VK_CREATE_IMAGE then Some(dispatch_vk_create_image!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_IMAGE then Some(dispatch_vk_destroy_image!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_GET_IMAGE_MEM_REQS then Some(dispatch_vk_get_image_mem_reqs!(mut contexts, ctx_idx, vk_dev, payload))
  elsif opcode == op.OP_VK_BIND_IMAGE_MEMORY2 then Some(dispatch_vk_bind_image_memory!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_CREATE_IMAGE_VIEW then Some(dispatch_vk_create_image_view!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_IMAGE_VIEW then Some(dispatch_vk_destroy_image_view!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_CREATE_SAMPLER then Some(dispatch_vk_create_sampler!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_SAMPLER then Some(dispatch_vk_destroy_sampler!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_SHADER_MODULE then Some(dispatch_vk_destroy_shader!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_CREATE_DESC_SET_LAYOUT then Some(dispatch_vk_create_desc_set_layout!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_DESC_SET_LAYOUT then Some(dispatch_vk_destroy_desc_set_layout!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_CREATE_DESC_POOL then Some(dispatch_vk_create_desc_pool!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_DESC_POOL then Some(dispatch_vk_destroy_desc_pool!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_RESET_DESC_POOL then Some(dispatch_vk_reset_desc_pool!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_ALLOCATE_DESC_SETS then Some(dispatch_vk_allocate_desc_sets!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_UPDATE_DESC_SETS then Some(dispatch_vk_update_desc_sets!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_CREATE_PIPELINE_LAYOUT then Some(dispatch_vk_create_pipeline_layout!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_PIPELINE_LAYOUT then Some(dispatch_vk_destroy_pipeline_layout!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_CREATE_COMPUTE_PIPELINES then Some(dispatch_vk_create_compute_pipeline!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_CREATE_GRAPHICS_PIPELINES then Some(dispatch_vk_create_graphics_pipeline!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_PIPELINE then Some(dispatch_vk_destroy_pipeline!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_CREATE_RENDER_PASS2 then Some(dispatch_vk_create_render_pass!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_RENDER_PASS then Some(dispatch_vk_destroy_render_pass!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_CREATE_FRAMEBUFFER then Some(dispatch_vk_create_framebuffer!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_FRAMEBUFFER then Some(dispatch_vk_destroy_framebuffer!(mut contexts, ctx_idx, mut vk_dev, payload))
  else
    None
  end
end

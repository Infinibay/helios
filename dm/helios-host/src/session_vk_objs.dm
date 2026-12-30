# Helios Host — Vulkan Images, Shaders, Descriptors, Pipelines, Sync & QueueSubmit2 Dispatchers
# Owns:    OP_VK_* handlers for images/views/samplers, SPIR-V shaders, descriptors, pipelines, render passes, framebuffers, fences/semaphores/queries, QueueSubmit2
# Flow:    session -> session_vk_objs -> vk_exec / cache.SpirvCas / session_resources
# Failure: validates handles via GenSlab + SPIR-V CAS, logs Vulkan driver errors via helios_proto.debug_trace
# Debug:   HELIOS_DEBUG=gpu traces Vulkan pipeline/submit failures with named VkResult codes

module HeliosHostSessionVkObjs

import helios_proto.opcodes as op
import helios_proto.handle as handle
import helios_proto.codec as codec
import helios_proto.cmd_stream as cmd_stream
import helios_proto.debug_trace as dt
import slab as slab
import cache as cache
import gpu_backend as gpu
import present_ipc as pipc
import vk_exec as vk_exec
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
  if !vk_exec.vk_image_extent_valid?(width, height, 1_u32)
    return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateImage invalid extent")
  end
  mut vk_img: UInt64 = 0_u64
  if vk_dev.alive?
    vk_img = match vk_dev.create_image_2d!(width, height, vk_fmt, usage, vk_exec.VK_IMAGE_TILING_OPTIMAL)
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
  mem = match contexts[ctx_idx].memories.get_clone(handle.HeliosHandle.from_raw(mem_h_raw))
    when Ok(m)  then m
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid memory handle")
  end
  if vk_dev.alive? && img.vk_handle != 0_u64 && mem.vk_handle != 0_u64
    rc = vk_dev.bind_image_memory2!(img.vk_handle, mem.vk_handle, off)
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
  img = match contexts[ctx_idx].images.get_clone(handle.HeliosHandle.from_raw(img_raw))
    when Ok(im) then im
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid image handle")
  end
  mut vk_h: UInt64 = 0_u64
  if vk_dev.alive? && img.vk_handle != 0_u64
    vk_h = match vk_dev.create_image_view_2d!(img.vk_handle, vk_fmt, aspect)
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
  mut vk_h: UInt64 = 0_u64
  if vk_dev.alive?
    vk_h = match vk_dev.create_sampler_basic!(mag, min_f, addr)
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
  for _i in 0_u64...cnt
    b = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "truncated binding") end
    dtype = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "truncated desc_type") end
    dc = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "truncated desc_count") end
    sf = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "truncated stage_flags") end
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
  buf_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "UpdateDescSets missing buffer") end
  off = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  rng = match r.read_u64! when Ok(v) then v when Err(_) then vk_exec.VK_WHOLE_SIZE end
  ds = match contexts[ctx_idx].desc_sets.get_clone(handle.HeliosHandle.from_raw(ds_raw))
    when Ok(s)  then s
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid descriptor set handle")
  end
  buf = match contexts[ctx_idx].buffers.get_clone(handle.HeliosHandle.from_raw(buf_raw))
    when Ok(b)  then b
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid buffer handle")
  end
  if vk_dev.alive? && ds.vk_handle != 0_u64 && buf.vk_handle != 0_u64
    vk_dev.update_descriptor_set_buffer!(ds.vk_handle, binding, dtype, buf.vk_handle, off, rng)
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
      if vk_dev.alive? && pl.vk_handle != 0_u64 then vk_dev.destroy_pipeline_layout!(pl.vk_handle) end
      sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    when Err(e) then sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid pipeline layout handle")
  end
end

def dispatch_vk_create_compute_pipeline!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  sh_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateComputePipeline missing shader") end
  pl_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateComputePipeline missing layout") end
  entry = match r.read_str_capped!(256_u64) when Ok(s) then s when Err(_) then "main" end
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
    vk_h = match vk_dev.create_compute_pipeline!(sh.vk_handle, entry, pl.vk_handle)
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
  vs = match contexts[ctx_idx].shaders.get_clone(handle.HeliosHandle.from_raw(vs_raw))
    when Ok(s)  then s
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid vert shader handle")
  end
  fs = match contexts[ctx_idx].shaders.get_clone(handle.HeliosHandle.from_raw(fs_raw))
    when Ok(s)  then s
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid frag shader handle")
  end
  pl = match contexts[ctx_idx].pipeline_layouts.get_clone(handle.HeliosHandle.from_raw(pl_raw))
    when Ok(l)  then l
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid pipeline layout handle")
  end
  rp = match contexts[ctx_idx].render_passes.get_clone(handle.HeliosHandle.from_raw(rp_raw))
    when Ok(p)  then p
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid render pass handle")
  end
  mut vk_h: UInt64 = 0_u64
  if vk_dev.alive? && vs.vk_handle != 0_u64 && fs.vk_handle != 0_u64 && pl.vk_handle != 0_u64 && rp.vk_handle != 0_u64
    vk_h = match vk_dev.create_graphics_pipeline!(vs.vk_handle, fs.vk_handle, entry, pl.vk_handle, rp.vk_handle)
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
      if vk_dev.alive? && p.vk_handle != 0_u64 then vk_dev.destroy_pipeline!(p.vk_handle) end
      sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    when Err(e) then sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid pipeline handle")
  end
end

def dispatch_vk_create_render_pass!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  vk_fmt = match r.read_u32! when Ok(v) then v when Err(_) then vk_exec.VK_FORMAT_R8G8B8A8_UNORM end
  final_lay = match r.read_u32! when Ok(v) then v when Err(_) then vk_exec.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL end
  mut vk_h: UInt64 = 0_u64
  if vk_dev.alive?
    vk_h = match vk_dev.create_color_render_pass!(vk_fmt, final_lay)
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
  mut vk_h: UInt64 = 0_u64
  if vk_dev.alive? && rp.vk_handle != 0_u64 && iv.vk_handle != 0_u64
    vk_h = match vk_dev.create_framebuffer!(rp.vk_handle, iv.vk_handle, width, height)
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
      if vk_dev.alive? && fb.vk_handle != 0_u64 then vk_dev.destroy_framebuffer!(fb.vk_handle) end
      sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    when Err(e) then sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid framebuffer handle")
  end
end

# ============================================================================
# 3. Shaders, Fences, Semaphores, QueryPools & QueueSubmit2
# ============================================================================

pub def dispatch_vk_create_shader!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  payload: Bytes,
  mut spirv_cas: cache.SpirvCas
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

def dispatch_vk_create_fence!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  if contexts[ctx_idx].icd_wire_mode
    fence_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
    signaled = match r.read_bool! when Ok(v) then v when Err(_) then false end
    _sync_slot = match r.read_u16! when Ok(v) then v when Err(_) then 0xFFFF_u16 end
    mut vk_f: UInt64 = 0_u64
    if vk_dev.alive?
      vk_f = match vk_dev.create_fence!(signaled)
        when Ok(f)   then f
        when Err(rc) then return vk_result_ok_reply(rc)
      end
    end
    contexts[ctx_idx].icd_fences.push!(res.IcdFenceEntry.new(guest_handle: fence_h, alive: true, signaled: signaled, vk_handle: vk_f))
    return vk_result_ok_reply(gpu.VK_SUCCESS)
  end
  flags = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  signaled = (flags & 1_u32) != 0_u32
  mut vk_f: UInt64 = 0_u64
  if vk_dev.alive?
    vk_f = match vk_dev.create_fence!(signaled)
      when Ok(f)   then f
      when Err(rc) then return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateFence failed")
    end
  end
  match contexts[ctx_idx].fences.insert!(res.FenceResource.new(signaled: signaled, vk_handle: vk_f))
    when Ok(h)
      mut w = codec.BinWriter.create
      w.write_u64!(h.raw)
      sa.DispatchOutcome.ok_reply(w.to_array)
    when Err(e)
      if vk_dev.alive? && vk_f != 0_u64 then vk_dev.destroy_fence!(vk_f) end
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "fence handle cap exceeded")
  end
end

def dispatch_vk_destroy_fence!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  if contexts[ctx_idx].icd_wire_mode
    raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
    for fi in 0_u64...contexts[ctx_idx].icd_fences.size.to_u64
      if contexts[ctx_idx].icd_fences[fi].alive && contexts[ctx_idx].icd_fences[fi].guest_handle == raw_h
        vh = contexts[ctx_idx].icd_fences[fi].vk_handle
        contexts[ctx_idx].icd_fences[fi].alive = false
        if vk_dev.alive? && vh != 0_u64 then vk_dev.destroy_fence!(vh) end
        break
      end
    end
    return vk_result_ok_reply(gpu.VK_SUCCESS)
  end
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyFence missing handle") end
  match contexts[ctx_idx].fences.remove!(handle.HeliosHandle.from_raw(raw_h))
    when Ok(f)
      if vk_dev.alive? && f.vk_handle != 0_u64 then vk_dev.destroy_fence!(f.vk_handle) end
      sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    when Err(e) then sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid fence handle")
  end
end

def dispatch_vk_reset_fences!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "ResetFences missing handle") end
  fh = handle.HeliosHandle.from_raw(raw_h)
  mut f = match contexts[ctx_idx].fences.get_clone(fh)
    when Ok(v)  then v
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid fence handle")
  end
  rc = if vk_dev.alive? && f.vk_handle != 0_u64 then vk_dev.reset_fence!(f.vk_handle) else gpu.VK_SUCCESS end
  f.signaled = false
  _ = contexts[ctx_idx].fences.replace!(fh, take f)
  vk_result_ok_reply(rc)
end

def dispatch_vk_get_fence_status!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "GetFenceStatus missing handle") end
  f = match contexts[ctx_idx].fences.get_clone(handle.HeliosHandle.from_raw(raw_h))
    when Ok(v)  then v
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid fence handle")
  end
  rc = if vk_dev.alive? && f.vk_handle != 0_u64 then vk_dev.get_fence_status(f.vk_handle) elsif f.signaled then gpu.VK_SUCCESS else vk_exec.VK_NOT_READY end
  if vk_dev.alive? then _ = vk_dev.retire_completed_submits! end
  vk_result_ok_reply(rc)
end

def dispatch_vk_wait_for_fences!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  if contexts[ctx_idx].icd_wire_mode
    f_cnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
    return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) if f_cnt > 64_u32
    mut f_handles = Array[UInt64].with_capacity(f_cnt.to_u64)
    for _i in 0_u32...f_cnt
      fh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
      f_handles.push!(fh)
    end
    _wait_all = match r.read_bool! when Ok(v) then v when Err(_) then true end
    timeout_ns = match r.read_u64! when Ok(v) then v when Err(_) then 1_000_000_000_u64 end
    for hi in 0_u64...f_handles.size.to_u64
      target = f_handles[hi]
      for fi in 0_u64...contexts[ctx_idx].icd_fences.size.to_u64
        if contexts[ctx_idx].icd_fences[fi].alive && contexts[ctx_idx].icd_fences[fi].guest_handle == target
          vh = contexts[ctx_idx].icd_fences[fi].vk_handle
          rc = if vk_dev.alive? && vh != 0_u64 then vk_dev.wait_for_fence!(vh, timeout_ns) elsif contexts[ctx_idx].icd_fences[fi].signaled then gpu.VK_SUCCESS else vk_exec.VK_TIMEOUT end
          return vk_result_ok_reply(rc) if rc != gpu.VK_SUCCESS
          break
        end
      end
    end
    if vk_dev.alive? then _ = vk_dev.retire_completed_submits! end
    return vk_result_ok_reply(gpu.VK_SUCCESS)
  end
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "WaitForFences missing handle") end
  timeout_ns = match r.read_u64! when Ok(v) then v when Err(_) then 1_000_000_000_u64 end
  f = match contexts[ctx_idx].fences.get_clone(handle.HeliosHandle.from_raw(raw_h))
    when Ok(v)  then v
    when Err(e) then return sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid fence handle")
  end
  rc = if vk_dev.alive? && f.vk_handle != 0_u64 then vk_dev.wait_for_fence!(f.vk_handle, timeout_ns) elsif f.signaled then gpu.VK_SUCCESS else vk_exec.VK_TIMEOUT end
  if vk_dev.alive? then _ = vk_dev.retire_completed_submits! end
  vk_result_ok_reply(rc)
end

def dispatch_vk_create_semaphore!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice) -> sa.DispatchOutcome
  mut vk_h: UInt64 = 0_u64
  if vk_dev.alive?
    vk_h = match vk_dev.create_semaphore!
      when Ok(s)   then s
      when Err(rc) then return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateSemaphore failed")
    end
  end
  match contexts[ctx_idx].semaphores.insert!(res.VkObjResource.new(vk_handle: vk_h))
    when Ok(h)
      mut w = codec.BinWriter.create
      w.write_u64!(h.raw)
      sa.DispatchOutcome.ok_reply(w.to_array)
    when Err(e)
      if vk_dev.alive? && vk_h != 0_u64 then vk_dev.destroy_semaphore!(vk_h) end
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "semaphore handle cap exceeded")
  end
end

def dispatch_vk_destroy_semaphore!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroySemaphore missing handle") end
  match contexts[ctx_idx].semaphores.remove!(handle.HeliosHandle.from_raw(raw_h))
    when Ok(s)
      if vk_dev.alive? && s.vk_handle != 0_u64 then vk_dev.destroy_semaphore!(s.vk_handle) end
      sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    when Err(e) then sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid semaphore handle")
  end
end

def dispatch_vk_create_query_pool!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  qcnt = match r.read_u32! when Ok(v) then v when Err(_) then 2_u32 end
  mut vk_h: UInt64 = 0_u64
  if vk_dev.alive?
    vk_h = match vk_dev.create_timestamp_query_pool!(qcnt)
      when Ok(qp)  then qp
      when Err(rc) then return sa.DispatchOutcome.err_reply(rc, op.HeliosErrorCode::UnsupportedFeature, "vkCreateQueryPool failed or timestamps unsupported")
    end
  end
  match contexts[ctx_idx].query_pools.insert!(res.VkObjResource.new(vk_handle: vk_h))
    when Ok(h)
      if vk_h != 0_u64 then contexts[ctx_idx].replay_table.add_query_pool!(h.raw, vk_h) end
      mut w = codec.BinWriter.create
      w.write_u64!(h.raw)
      sa.DispatchOutcome.ok_reply(w.to_array)
    when Err(e)
      if vk_dev.alive? && vk_h != 0_u64 then vk_dev.destroy_query_pool!(vk_h) end
      sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "query pool handle cap exceeded")
  end
end

def dispatch_vk_destroy_query_pool!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyQueryPool missing handle") end
  match contexts[ctx_idx].query_pools.remove!(handle.HeliosHandle.from_raw(raw_h))
    when Ok(qp)
      if vk_dev.alive? && qp.vk_handle != 0_u64 then vk_dev.destroy_query_pool!(qp.vk_handle) end
      sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    when Err(e) then sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid query pool handle")
  end
end

def count_hcmd_records_dry_run(stream: Bytes) -> Result[UInt64, Int32]
  mut sr = match cmd_stream.CmdStreamReader.from_bytes(stream)
    when Ok(s)  then s
    when Err(_) then return Err(slab.VK_ERROR_UNKNOWN)
  end
  mut recs: UInt64 = 0_u64
  while recs < sa.MAX_HCMD_RECORDS_PER_SUBMIT
    match sr.next_record!
      when Ok(opt)
        match opt
          when Some(_) then recs += 1_u64
          when None    then break
        end
      when Err(_) then return Err(slab.VK_ERROR_UNKNOWN)
    end
  end
  Ok(recs)
end

def dispatch_vk_queue_submit_icd!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  _qf_idx = match r.read_u32! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
  _q_idx = match r.read_u32! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
  fence_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
  _fence_epoch = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  wait_cnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) if wait_cnt > 64_u32
  for _wi in 0_u32...wait_cnt
    _ = r.read_exact!(24_u64)
  end
  sig_cnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) if sig_cnt > 64_u32
  for _si in 0_u32...sig_cnt
    _ = r.read_exact!(24_u64)
  end
  cs_cnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
  return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) if cs_cnt > 64_u32

  mut fence_vk: UInt64 = 0_u64
  mut fence_idx_opt: Option[UInt64] = None
  if fence_h != 0_u64
    for fi in 0_u64...contexts[ctx_idx].icd_fences.size.to_u64
      if contexts[ctx_idx].icd_fences[fi].alive && contexts[ctx_idx].icd_fences[fi].guest_handle == fence_h
        fence_vk = contexts[ctx_idx].icd_fences[fi].vk_handle
        fence_idx_opt = Some(fi)
        break
      end
    end
  end

  mut streams = Array[Bytes].with_capacity(cs_cnt.to_u64)
  for _ci in 0_u32...cs_cnt
    cs_bytes = match r.read_bytes_capped!(sa.MAX_SHADER_UPLOAD_BYTES)
      when Ok(b)  then b
      when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN)
    end
    streams.push!(cs_bytes)
  end

  mut total_recs: UInt64 = 0_u64
  if vk_dev.alive?
    stats = vk_dev.replay_hcmd_batch_async!(streams, contexts[ctx_idx].replay_table, fence_vk)
    if stats.vk_result != gpu.VK_SUCCESS
      log_vk_failure(contexts[ctx_idx].context_id, "vkQueueSubmit2(ICD)", stats.vk_result, "async HCMD replay failed")
      return vk_result_ok_reply(stats.vk_result)
    end
    total_recs = stats.records_replayed
  else
    for si in 0_u64...streams.size.to_u64
      match count_hcmd_records_dry_run(streams[si])
        when Ok(n)  then total_recs += n
        when Err(e) then return vk_result_ok_reply(e)
      end
    end
  end
  match fence_idx_opt
    when Some(fi) then contexts[ctx_idx].icd_fences[fi].signaled = true
    when None     then ()
  end
  contexts[ctx_idx].submitted_batches += 1_u64
  contexts[ctx_idx].submitted_records += total_recs
  vk_result_ok_reply(gpu.VK_SUCCESS)
end

pub def dispatch_vk_queue_submit_inner!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  payload: Bytes,
  throttle_ns: Int64
) -> sa.DispatchOutcome
  if contexts[ctx_idx].icd_wire_mode
    return dispatch_vk_queue_submit_icd!(mut contexts, ctx_idx, mut vk_dev, payload)
  end
  mut rec_count: UInt64 = 0_u64
  if vk_dev.alive?
    stats = vk_dev.replay_hcmd_and_submit!(payload, contexts[ctx_idx].replay_table)
    if stats.vk_result != gpu.VK_SUCCESS
      log_vk_failure(contexts[ctx_idx].context_id, "vkQueueSubmit2", stats.vk_result, "HCMD replay/submit failed")
      return sa.DispatchOutcome.err_reply(stats.vk_result, op.HeliosErrorCode::DeviceLost, "vkQueueSubmit2 failed")
    end
    rec_count = stats.records_replayed
  else
    match count_hcmd_records_dry_run(payload)
      when Ok(n)  then rec_count = n
      when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "malformed HCMD stream")
    end
  end
  contexts[ctx_idx].submitted_batches += 1_u64
  contexts[ctx_idx].submitted_records += rec_count
  mut w = codec.BinWriter.create
  w.write_u64!(rec_count)
  w.write_i64!(throttle_ns)
  sa.DispatchOutcome.ok_reply(w.to_array)
end

# Dispatches lock-free Vulkan object/pipeline/sync ops.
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
  elsif opcode == op.OP_VK_CREATE_FENCE then Some(dispatch_vk_create_fence!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_FENCE then Some(dispatch_vk_destroy_fence!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_RESET_FENCES then Some(dispatch_vk_reset_fences!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_WAIT_FOR_FENCES then Some(dispatch_vk_wait_for_fences!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_GET_FENCE_STATUS then Some(dispatch_vk_get_fence_status!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_CREATE_SEMAPHORE then Some(dispatch_vk_create_semaphore!(mut contexts, ctx_idx, mut vk_dev))
  elsif opcode == op.OP_VK_DESTROY_SEMAPHORE then Some(dispatch_vk_destroy_semaphore!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_CREATE_QUERY_POOL then Some(dispatch_vk_create_query_pool!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_QUERY_POOL then Some(dispatch_vk_destroy_query_pool!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_QUEUE_WAIT_IDLE
    rc = if vk_dev.alive? then vk_dev.queue_wait_idle! else gpu.VK_SUCCESS end
    Some(vk_result_ok_reply(rc))
  elsif opcode == op.OP_VK_DEVICE_WAIT_IDLE
    rc = if vk_dev.alive? then vk_dev.device_wait_idle! else gpu.VK_SUCCESS end
    Some(vk_result_ok_reply(rc))
  else
    None
  end
end

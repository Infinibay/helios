# Helios Host — DXVK 2.6+ Resource, Image, View, Sampler & COHERENT_SHM Handlers
# Owns:    dxvk_proto_mode dispatch for RegisterShmMemory, Buffer/Image MemReqs, Images, Views, Samplers, BindImageMemory2
# Flow:    session -> vk_dxvk_res -> vk_dxvk_ffi / vk_exec / session_resources
# Failure: returns canonical VkResultResp (4B) / MemoryRequirementsResp (24B) / ImageSubresourceLayoutResp (44B)
# Debug:   HELIOS_DEBUG=gpu traces DXVK image/view/sampler/SHM errors via helios_proto.debug_trace

module HeliosHostVkDxvkRes

import std.core.endian as endian
import std.os.ffi as ffi
import helios_proto.opcodes as op
import helios_proto.codec as codec
import helios_proto.debug_trace as dt
import helios_shm.geometry as shm_geom
import gpu_backend as gpu
import slab as slab
import vk_abi as abi
import vk_exec as vk_exec
import vk_dxvk_ffi as dffi
import vk_dxvk_state as dxstate
import session_auth as sa
import session_resources as res

def vk_res_reply(rc: Int32) -> sa.DispatchOutcome
  mut w = codec.BinWriter.create
  w.write_i32!(rc)
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def log_err(ctx_id: UInt64, label: StrView, rc: Int32, detail: StrView)
  dt.log_error_line(dt.format_vk_error("helios-host/dxvk-res", ctx_id, label, rc, detail))
end

struct DxvkImageSpec
  handle: UInt64
  flags: UInt32
  image_type: Int32
  format: Int32
  width: UInt32
  height: UInt32
  depth: UInt32
  mip_levels: UInt32
  array_layers: UInt32
  samples: UInt32
  tiling: Int32
  usage: UInt32
  initial_layout: Int32
  sharing_mode: UInt32
  view_formats: Array[Int32]
  stencil_usage: UInt32
end

def decode_dxvk_image_spec!(mut r: codec.BinReader) -> Result[DxvkImageSpec, String]
  ih = match r.read_u64! when Ok(v) then v when Err(_) then return Err("missing image_handle") end
  flags = match r.read_u32! when Ok(v) then v when Err(_) then return Err("missing flags") end
  itype = match r.read_i32! when Ok(v) then v when Err(_) then return Err("missing image_type") end
  fmt = match r.read_i32! when Ok(v) then v when Err(_) then return Err("missing format") end
  w = match r.read_u32! when Ok(v) then v when Err(_) then return Err("missing width") end
  h = match r.read_u32! when Ok(v) then v when Err(_) then return Err("missing height") end
  d = match r.read_u32! when Ok(v) then v when Err(_) then return Err("missing depth") end
  mips = match r.read_u32! when Ok(v) then v when Err(_) then return Err("missing mip_levels") end
  layers = match r.read_u32! when Ok(v) then v when Err(_) then return Err("missing array_layers") end
  samps = match r.read_u32! when Ok(v) then v when Err(_) then return Err("missing samples") end
  til = match r.read_i32! when Ok(v) then v when Err(_) then return Err("missing tiling") end
  usage = match r.read_u32! when Ok(v) then v when Err(_) then return Err("missing usage") end
  init_lay = match r.read_i32! when Ok(v) then v when Err(_) then return Err("missing initial_layout") end
  mut sm: UInt32 = 0_u32
  mut vfmts = Array[Int32].new
  mut st_usage: UInt32 = 0_u32
  if r.remaining >= 4_u64
    sm = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    qcnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    return Err("qfi_len exceeded") if qcnt > 16_u32
    for _qi in 0_u32...qcnt
      _ = r.read_u32!
    end
    vcnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    return Err("view_formats exceeded") if vcnt > 64_u32
    for _vi in 0_u32...vcnt
      vf = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
      vfmts.push!(vf)
    end
    if r.remaining >= 4_u64
      st_usage = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    end
  end
  Ok(DxvkImageSpec.new(
    handle: ih, flags: flags, image_type: itype, format: fmt, width: w, height: h, depth: d,
    mip_levels: mips, array_layers: layers, samples: samps, tiling: til, usage: usage,
    initial_layout: init_lay, sharing_mode: sm, view_formats: take vfmts, stencil_usage: st_usage
  ))
end

def build_dxvk_image_ci(spec: DxvkImageSpec, mut vf_buf: Array[UInt8], mut fl_ci: Array[UInt8], mut st_ci: Array[UInt8]) -> Array[UInt8]
  mut p_next: UInt64 = 0_u64
  if spec.stencil_usage != 0_u32
    abi.put_u32!(mut st_ci, abi.VK_OFF_STYPE, dffi.STYPE_IMAGE_STENCIL_USAGE_CREATE_INFO)
    abi.put_u64!(mut st_ci, abi.VK_OFF_PNEXT, p_next)
    abi.put_u32!(mut st_ci, 16, spec.stencil_usage)
    p_next = ffi.ptr_to_u64(st_ci.as_ptr)
  end
  if spec.view_formats.size > 0_u64
    for i in 0_u64...spec.view_formats.size
      abi.put_u32!(mut vf_buf, i.to_int * 4, spec.view_formats[i].to_u32)
    end
    abi.put_u32!(mut fl_ci, abi.VK_OFF_STYPE, dffi.STYPE_IMAGE_FORMAT_LIST_CREATE_INFO)
    abi.put_u64!(mut fl_ci, abi.VK_OFF_PNEXT, p_next)
    abi.put_u32!(mut fl_ci, 16, spec.view_formats.size.to_u32)
    abi.put_u64!(mut fl_ci, 24, ffi.ptr_to_u64(vf_buf.as_ptr))
    p_next = ffi.ptr_to_u64(fl_ci.as_ptr)
  end
  mut ci = Array[UInt8].filled(88_u64, 0_u8)
  abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_IMAGE_CREATE_INFO)
  abi.put_u64!(mut ci, abi.VK_OFF_PNEXT, p_next)
  abi.put_u32!(mut ci, 16, spec.flags)
  abi.put_u32!(mut ci, 20, spec.image_type.to_u32)
  abi.put_u32!(mut ci, 24, spec.format.to_u32)
  abi.put_u32!(mut ci, 28, if spec.width == 0_u32 then 1_u32 else spec.width end)
  abi.put_u32!(mut ci, 32, if spec.height == 0_u32 then 1_u32 else spec.height end)
  abi.put_u32!(mut ci, 36, if spec.depth == 0_u32 then 1_u32 else spec.depth end)
  abi.put_u32!(mut ci, 40, if spec.mip_levels == 0_u32 then 1_u32 else spec.mip_levels end)
  abi.put_u32!(mut ci, 44, if spec.array_layers == 0_u32 then 1_u32 else spec.array_layers end)
  abi.put_u32!(mut ci, 48, if spec.samples == 0_u32 then 1_u32 else spec.samples end)
  abi.put_u32!(mut ci, 52, spec.tiling.to_u32)
  # Ensure non-transient color attachments can be copied into HPRS scanout on OP_WDDM_PRESENT_PRIMARY (0x0B04).
  eff_usage = if (spec.usage & abi.VK_IMAGE_USAGE_COLOR_ATTACHMENT) != 0_u32 && (spec.usage & 0x40_u32) == 0_u32
    spec.usage | abi.VK_IMAGE_USAGE_TRANSFER_SRC
  else
    spec.usage
  end
  abi.put_u32!(mut ci, 56, eff_usage)
  abi.put_u32!(mut ci, 60, 0_u32)
  abi.put_u32!(mut ci, 80, spec.initial_layout.to_u32)
  ci
end

# Lazily imports super-slab `slab_id` once via VK_EXT_external_memory_host and registers O(1) suballoc.
pub def dispatch_dxvk_register_shm_memory!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  bda_allowed: Bool,
  shm_base_addr: UInt64,
  shm_coherent_heap_off: UInt64,
  shm_region_len: UInt64,
  payload: Bytes
) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  mem_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  slab_id = match r.read_u16! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  slab_off = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  sz = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  coh_sz = if shm_region_len > shm_coherent_heap_off then shm_region_len - shm_coherent_heap_off else 0_u64 end
  ss = shm_geom.compute_super_slab_geometry(coh_sz)
  return vk_res_reply(-2_i32) if sz == 0_u64 || ss.slab_size == 0_u64 || slab_id.to_u32 >= ss.slab_count || slab_off > ss.slab_size || sz > (ss.slab_size - slab_off)
  mut slab_vk: UInt64 = 0_u64
  match contexts[ctx_idx].dxvk.find_shm_slab(slab_id)
    when Some(existing) then slab_vk = existing
    when None
      bar2_off = shm_coherent_heap_off + slab_id.to_u64 * ss.slab_size
      host_ptr = vk_exec.vk_resolve_shm_host_ptr(shm_base_addr, shm_coherent_heap_off, shm_region_len, bar2_off, ss.slab_size)
      return vk_res_reply(-2_i32) if host_ptr == 0_u64
      if vk_dev.alive?
        eff_bits = match vk_dev.query_host_pointer_memory_type_bits(host_ptr)
          when Ok(bits) then bits
          when Err(rc)
            log_err(contexts[ctx_idx].context_id, "vkGetMemoryHostPointerPropertiesEXT(DXVK)", rc, "slab query failed")
            return vk_res_reply(rc)
        end
        a_flags = if bda_allowed then 2_u32 else 0_u32 end
        slab_vk = match vk_dev.allocate_memory_with_flags!(ss.slab_size, eff_bits, vk_exec.VK_MEM_PROP_HOST_VISIBLE | vk_exec.VK_MEM_PROP_HOST_COHERENT, host_ptr, a_flags)
          when Ok(m) then m
          when Err(rc)
            log_err(contexts[ctx_idx].context_id, "vkAllocateMemory(DXVK SHM slab)", rc, "super-slab import failed")
            return vk_res_reply(rc)
        end
      end
      contexts[ctx_idx].dxvk.shm_slabs.push!(dxstate.DxvkShmSlabEntry.new(super_slab_id: slab_id, vk_memory: slab_vk, size: ss.slab_size))
  end
  entry_sub = res.IcdMemoryEntry.new(
    guest_handle: mem_h, alive: true, size: sz, is_device_local: false,
    is_host_visible: true, zero_initialized: false, is_shm_suballoc: true,
    shm_slab_offset: slab_off, vk_handle: slab_vk, owned_by_shared: false
  )
  mut placed_sub = false
  for mi in 0_u64...contexts[ctx_idx].icd_memories.size.to_u64
    if !contexts[ctx_idx].icd_memories[mi].alive
      contexts[ctx_idx].icd_memories[mi] = entry_sub
      placed_sub = true
      break
    end
  end
  if !placed_sub then contexts[ctx_idx].icd_memories.push!(entry_sub) end
  vk_res_reply(gpu.VK_SUCCESS)
end

def dispatch_dxvk_get_buffer_mem_reqs(contexts: Array[res.VmContextEntry], ctx_idx: UInt64, vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "GetBufferMemReqs missing handle") end
  mut buf_vk: UInt64 = 0_u64
  mut buf_sz: UInt64 = 0_u64
  mut found = false
  for bi in 0_u64...contexts[ctx_idx].icd_buffers.size
    if contexts[ctx_idx].icd_buffers[bi].alive && contexts[ctx_idx].icd_buffers[bi].guest_handle == raw_h
      buf_vk = contexts[ctx_idx].icd_buffers[bi].vk_handle
      buf_sz = contexts[ctx_idx].icd_buffers[bi].size
      found = true
      break
    end
  end
  return sa.DispatchOutcome.err_reply(-3_i32, op.HeliosErrorCode::InvalidHandle, "unknown buffer handle") if !found
  mut w = codec.BinWriter.create
  w.write_i32!(gpu.VK_SUCCESS)
  if vk_dev.alive? && buf_vk != 0_u64
    reqs = vk_dev.get_buffer_mem_reqs(buf_vk)
    w.write_u64!(reqs.size); w.write_u64!(reqs.alignment); w.write_u32!(reqs.memory_type_bits)
  else
    aligned = if buf_sz == 0_u64 then 256_u64 else ((buf_sz + 255_u64) / 256_u64) * 256_u64 end
    w.write_u64!(aligned); w.write_u64!(256_u64); w.write_u32!(0xFFFF_FFFF_u32)
  end
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def dispatch_dxvk_get_bda(contexts: Array[res.VmContextEntry], ctx_idx: UInt64, vk_dev: vk_exec.VkExecDevice, bda_allowed: Bool, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "GetBDA missing handle") end
  buf_vk = contexts[ctx_idx].replay_table.buffers.get(raw_h)
  addr = if bda_allowed && vk_dev.alive? && buf_vk != 0_u64 then vk_dev.get_buffer_device_address(buf_vk) else 0_u64 end
  mut w = codec.BinWriter.create
  w.write_i32!(gpu.VK_SUCCESS)
  w.write_u64!(addr)
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def dispatch_dxvk_create_buffer_view!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  vh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  flags = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  bh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  fmt = match r.read_i32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  off = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  rng = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  buf_vk = contexts[ctx_idx].replay_table.buffers.get(bh)
  mut vk_bv: UInt64 = 0_u64
  if vk_dev.alive? && buf_vk != 0_u64
    vk_bv = match dffi.create_buffer_view_raw!(vk_dev.device_ptr, flags, buf_vk, fmt, off, rng)
      when Ok(v) then v
      when Err(rc)
        log_err(contexts[ctx_idx].context_id, "vkCreateBufferView", rc, "buffer view creation failed")
        return vk_res_reply(rc)
    end
  end
  contexts[ctx_idx].dxvk.buffer_views.put!(vh, vk_bv)
  contexts[ctx_idx].replay_table.add_buffer_view!(vh, vk_bv)
  vk_res_reply(gpu.VK_SUCCESS)
end

def dispatch_dxvk_create_image!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  spec = match decode_dxvk_image_spec!(mut r) when Ok(s) then s when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  mut vk_img: UInt64 = 0_u64
  if vk_dev.alive?
    mut vf_buf = Array[UInt8].filled(if spec.view_formats.size == 0_u64 then 4_u64 else spec.view_formats.size * 4_u64 end, 0_u8)
    mut fl_ci = Array[UInt8].filled(32_u64, 0_u8)
    mut st_ci = Array[UInt8].filled(24_u64, 0_u8)
    ci = build_dxvk_image_ci(spec, mut vf_buf, mut fl_ci, mut st_ci)
    vk_img = match dffi.create_image_raw!(vk_dev.device_ptr, ci.as_ptr)
      when Ok(im) then im
      when Err(rc)
        log_err(contexts[ctx_idx].context_id, "vkCreateImage(DXVK)", rc, "image creation failed")
        return vk_res_reply(rc)
    end
  end
  contexts[ctx_idx].dxvk.images.put!(spec.handle, vk_img)
  if vk_img != 0_u64 then contexts[ctx_idx].replay_table.add_image!(spec.handle, vk_img) end
  vk_res_reply(gpu.VK_SUCCESS)
end

def dispatch_dxvk_get_image_mem_reqs(contexts: Array[res.VmContextEntry], ctx_idx: UInt64, vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  ih = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "GetImageMemReqs missing handle") end
  vk_img = contexts[ctx_idx].dxvk.images.get(ih)
  mut w = codec.BinWriter.create
  w.write_i32!(gpu.VK_SUCCESS)
  if vk_dev.alive? && vk_img != 0_u64
    reqs = vk_dev.get_image_mem_reqs(vk_img)
    w.write_u64!(reqs.size); w.write_u64!(reqs.alignment); w.write_u32!(reqs.memory_type_bits)
  else
    w.write_u64!(4096_u64); w.write_u64!(4096_u64); w.write_u32!(0xFFFF_FFFF_u32)
  end
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def dispatch_dxvk_get_dev_image_mem_reqs(vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  spec = match decode_dxvk_image_spec!(mut r) when Ok(s) then s when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "GetDeviceImageMemReqs malformed") end
  mut w = codec.BinWriter.create
  w.write_i32!(gpu.VK_SUCCESS)
  if vk_dev.alive?
    mut vf_buf = Array[UInt8].filled(if spec.view_formats.size == 0_u64 then 4_u64 else spec.view_formats.size * 4_u64 end, 0_u8)
    mut fl_ci = Array[UInt8].filled(32_u64, 0_u8)
    mut st_ci = Array[UInt8].filled(24_u64, 0_u8)
    ci = build_dxvk_image_ci(spec, mut vf_buf, mut fl_ci, mut st_ci)
    reqs = dffi.get_dev_image_mem_reqs_raw(vk_dev.device_ptr, ci.as_ptr)
    w.write_u64!(reqs.size); w.write_u64!(reqs.alignment); w.write_u32!(reqs.memory_type_bits)
  else
    w.write_u64!(4096_u64); w.write_u64!(4096_u64); w.write_u32!(0xFFFF_FFFF_u32)
  end
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def dispatch_dxvk_get_image_subresource_layout(contexts: Array[res.VmContextEntry], ctx_idx: UInt64, vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  ih = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "GetImgSubresLayout missing handle") end
  asp = match r.read_u32! when Ok(v) then v when Err(_) then 1_u32 end
  mip = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  lay = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  vk_img = contexts[ctx_idx].dxvk.images.get(ih)
  vals = if vk_dev.alive? && vk_img != 0_u64 then dffi.get_image_subresource_layout_raw(vk_dev.device_ptr, vk_img, asp, mip, lay) else Array[UInt64].filled(5_u64, 0_u64) end
  mut w = codec.BinWriter.create
  w.write_i32!(gpu.VK_SUCCESS)
  for i in 0_u64...5_u64
    w.write_u64!(vals[i])
  end
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def dispatch_dxvk_get_dev_image_subresource_layout(vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  spec = match decode_dxvk_image_spec!(mut r) when Ok(s) then s when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "GetDevImgSubresLayout malformed") end
  asp = match r.read_u32! when Ok(v) then v when Err(_) then 1_u32 end
  mip = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  lay = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  mut vals = Array[UInt64].filled(5_u64, 0_u64)
  if vk_dev.alive?
    mut vf_buf = Array[UInt8].filled(if spec.view_formats.size == 0_u64 then 4_u64 else spec.view_formats.size * 4_u64 end, 0_u8)
    mut fl_ci = Array[UInt8].filled(32_u64, 0_u8)
    mut st_ci = Array[UInt8].filled(24_u64, 0_u8)
    ci = build_dxvk_image_ci(spec, mut vf_buf, mut fl_ci, mut st_ci)
    vals = dffi.get_dev_image_subresource_layout_raw(vk_dev.device_ptr, ci.as_ptr, asp, mip, lay)
  end
  mut w = codec.BinWriter.create
  w.write_i32!(gpu.VK_SUCCESS)
  for i in 0_u64...5_u64
    w.write_u64!(vals[i])
  end
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def dispatch_dxvk_bind_image_memory2!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  cnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  return vk_res_reply(slab.VK_ERROR_UNKNOWN) if cnt > 4096_u32
  for _bi in 0_u32...cnt
    ih = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    mh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    off = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    vk_img = contexts[ctx_idx].dxvk.images.get(ih)
    mut mem_vk: UInt64 = 0_u64
    mut eff_off: UInt64 = off
    mut bound_vk: UInt64 = 0_u64
    mut bound_vram: UInt64 = 0_u64
    for mi in 0_u64...contexts[ctx_idx].icd_memories.size
      if contexts[ctx_idx].icd_memories[mi].alive && contexts[ctx_idx].icd_memories[mi].guest_handle == mh
        mem_vk = contexts[ctx_idx].icd_memories[mi].vk_handle
        if contexts[ctx_idx].icd_memories[mi].is_shm_suballoc
          eff_off = contexts[ctx_idx].icd_memories[mi].shm_slab_offset + off
        else
          bound_vk = mem_vk
          if contexts[ctx_idx].icd_memories[mi].is_device_local then bound_vram = contexts[ctx_idx].icd_memories[mi].size end
        end
        break
      end
    end
    if vk_dev.alive? && vk_img != 0_u64 && mem_vk != 0_u64
      rc = vk_dev.bind_image_memory2!(vk_img, mem_vk, eff_off)
      if rc != gpu.VK_SUCCESS
        log_err(contexts[ctx_idx].context_id, "vkBindImageMemory2(DXVK)", rc, "image bind failed")
        return vk_res_reply(rc)
      end
    end
    if bound_vk != 0_u64
      contexts[ctx_idx].dxvk.image_bound_mems.put!(ih, bound_vk)
      contexts[ctx_idx].dxvk.image_bound_mem_sizes.put!(ih, bound_vram)
    end
  end
  vk_res_reply(gpu.VK_SUCCESS)
end

def dispatch_dxvk_create_image_view!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  vh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  flags = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  ih = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  vtype = match r.read_i32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  fmt = match r.read_i32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  c0 = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  c1 = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  c2 = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  c3 = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  asp = match r.read_u32! when Ok(v) then v when Err(_) then 1_u32 end
  bmip = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  lcnt = match r.read_u32! when Ok(v) then v when Err(_) then 1_u32 end
  blay = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  acnt = match r.read_u32! when Ok(v) then v when Err(_) then 1_u32 end
  vusage = if r.remaining >= 4_u64 then match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end else 0_u32 end
  min_lod = if r.remaining >= 4_u64 then match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end else 0_u32 end
  ycbcr_h = if r.remaining >= 8_u64 then match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end else 0_u64 end
  vk_img = contexts[ctx_idx].dxvk.images.get(ih)
  vk_ycbcr = if ycbcr_h != 0_u64 then contexts[ctx_idx].dxvk.ycbcr_conversions.get(ycbcr_h) else 0_u64 end
  mut vk_iv: UInt64 = 0_u64
  if vk_dev.alive? && vk_img != 0_u64
    mut u_ci = Array[UInt8].filled(24_u64, 0_u8)
    mut ml_ci = Array[UInt8].filled(24_u64, 0_u8)
    mut yc_ci = Array[UInt8].filled(24_u64, 0_u8)
    mut p_next: UInt64 = 0_u64
    if vusage != 0_u32
      abi.put_u32!(mut u_ci, abi.VK_OFF_STYPE, dffi.STYPE_IMAGE_VIEW_USAGE_CREATE_INFO)
      abi.put_u32!(mut u_ci, 16, vusage)
      p_next = ffi.ptr_to_u64(u_ci.as_ptr)
    end
    if min_lod != 0_u32
      abi.put_u32!(mut ml_ci, abi.VK_OFF_STYPE, dffi.STYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT)
      abi.put_u64!(mut ml_ci, abi.VK_OFF_PNEXT, p_next)
      abi.put_u32!(mut ml_ci, 16, min_lod)
      p_next = ffi.ptr_to_u64(ml_ci.as_ptr)
    end
    if vk_ycbcr != 0_u64
      abi.put_u32!(mut yc_ci, abi.VK_OFF_STYPE, dffi.STYPE_SAMPLER_YCBCR_CONVERSION_INFO)
      abi.put_u64!(mut yc_ci, abi.VK_OFF_PNEXT, p_next)
      abi.put_u64!(mut yc_ci, 16, vk_ycbcr)
      p_next = ffi.ptr_to_u64(yc_ci.as_ptr)
    end
    mut ci = Array[UInt8].filled(80_u64, 0_u8)
    abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_IMAGE_VIEW_CREATE_INFO)
    abi.put_u64!(mut ci, abi.VK_OFF_PNEXT, p_next)
    abi.put_u32!(mut ci, 16, flags)
    abi.put_u64!(mut ci, 24, vk_img)
    abi.put_u32!(mut ci, 32, vtype.to_u32)
    abi.put_u32!(mut ci, 36, fmt.to_u32)
    abi.put_u32!(mut ci, 40, c0.to_u32); abi.put_u32!(mut ci, 44, c1.to_u32)
    abi.put_u32!(mut ci, 48, c2.to_u32); abi.put_u32!(mut ci, 52, c3.to_u32)
    abi.put_u32!(mut ci, 56, asp); abi.put_u32!(mut ci, 60, bmip); abi.put_u32!(mut ci, 64, lcnt)
    abi.put_u32!(mut ci, 68, blay); abi.put_u32!(mut ci, 72, acnt)
    vk_iv = match dffi.create_image_view_raw!(vk_dev.device_ptr, ci.as_ptr)
      when Ok(v) then v
      when Err(rc)
        log_err(contexts[ctx_idx].context_id, "vkCreateImageView(DXVK)", rc, "image view failed")
        return vk_res_reply(rc)
    end
  end
  contexts[ctx_idx].dxvk.image_views.put!(vh, vk_iv)
  if vk_iv != 0_u64 then contexts[ctx_idx].replay_table.add_image_view!(vh, vk_iv) end
  vk_res_reply(gpu.VK_SUCCESS)
end

def dispatch_dxvk_create_sampler!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  sh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  flags = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  mag = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  min_f = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  mm = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  au = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  av = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  aw = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  bias = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  aniso = match r.read_bool! when Ok(v) then v when Err(_) then false end
  max_a = match r.read_u32! when Ok(v) then v when Err(_) then abi.F32_ONE_BITS end
  cmp_en = match r.read_bool! when Ok(v) then v when Err(_) then false end
  cmp_op = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  min_l = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  max_l = match r.read_u32! when Ok(v) then v when Err(_) then 0x447A_0000_u32 end
  bc = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  unnorm = match r.read_bool! when Ok(v) then v when Err(_) then false end
  has_cbc = if r.remaining > 0_u64 then match r.read_bool! when Ok(v) then v when Err(_) then false end else false end
  mut cbc_ci = Array[UInt8].filled(40_u64, 0_u8)
  mut red_ci = Array[UInt8].filled(24_u64, 0_u8)
  mut swz_ci = Array[UInt8].filled(40_u64, 0_u8)
  mut yc_ci = Array[UInt8].filled(24_u64, 0_u8)
  mut p_next: UInt64 = 0_u64
  if has_cbc
    abi.put_u32!(mut cbc_ci, abi.VK_OFF_STYPE, dffi.STYPE_SAMPLER_CUSTOM_BORDER_COLOR_EXT)
    for ci_i in 0...4
      abi.put_u32!(mut cbc_ci, 16 + ci_i * 4, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
    end
    abi.put_u32!(mut cbc_ci, 32, (match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end).to_u32)
    p_next = ffi.ptr_to_u64(cbc_ci.as_ptr)
  end
  red_m = if r.remaining >= 4_u64 then match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end else 0_i32 end
  if red_m != 0_i32
    abi.put_u32!(mut red_ci, abi.VK_OFF_STYPE, dffi.STYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO)
    abi.put_u64!(mut red_ci, abi.VK_OFF_PNEXT, p_next)
    abi.put_u32!(mut red_ci, 16, red_m.to_u32)
    p_next = ffi.ptr_to_u64(red_ci.as_ptr)
  end
  has_swz = if r.remaining > 0_u64 then match r.read_bool! when Ok(v) then v when Err(_) then false end else false end
  if has_swz
    abi.put_u32!(mut swz_ci, abi.VK_OFF_STYPE, dffi.STYPE_SAMPLER_BORDER_COLOR_COMP_MAP_EXT)
    abi.put_u64!(mut swz_ci, abi.VK_OFF_PNEXT, p_next)
    for si in 0...4
      abi.put_u32!(mut swz_ci, 16 + si * 4, (match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end).to_u32)
    end
    srgb = match r.read_bool! when Ok(v) then v when Err(_) then false end
    abi.put_u32!(mut swz_ci, 32, if srgb then 1_u32 else 0_u32 end)
    p_next = ffi.ptr_to_u64(swz_ci.as_ptr)
  end
  if r.remaining >= 8_u64
    yc_h = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    vk_yc = if yc_h != 0_u64 then contexts[ctx_idx].dxvk.ycbcr_conversions.get(yc_h) else 0_u64 end
    if vk_yc != 0_u64
      abi.put_u32!(mut yc_ci, abi.VK_OFF_STYPE, dffi.STYPE_SAMPLER_YCBCR_CONVERSION_INFO)
      abi.put_u64!(mut yc_ci, abi.VK_OFF_PNEXT, p_next)
      abi.put_u64!(mut yc_ci, 16, vk_yc)
      p_next = ffi.ptr_to_u64(yc_ci.as_ptr)
    end
  end
  mut vk_s: UInt64 = 0_u64
  if vk_dev.alive?
    mut ci = Array[UInt8].filled(80_u64, 0_u8)
    abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_SAMPLER_CREATE_INFO)
    abi.put_u64!(mut ci, abi.VK_OFF_PNEXT, p_next)
    abi.put_u32!(mut ci, 16, flags); abi.put_u32!(mut ci, 20, mag.to_u32); abi.put_u32!(mut ci, 24, min_f.to_u32)
    abi.put_u32!(mut ci, 28, mm.to_u32); abi.put_u32!(mut ci, 32, au.to_u32); abi.put_u32!(mut ci, 36, av.to_u32)
    abi.put_u32!(mut ci, 40, aw.to_u32); abi.put_u32!(mut ci, 44, bias)
    abi.put_u32!(mut ci, 48, if aniso then 1_u32 else 0_u32 end); abi.put_u32!(mut ci, 52, max_a)
    abi.put_u32!(mut ci, 56, if cmp_en then 1_u32 else 0_u32 end); abi.put_u32!(mut ci, 60, cmp_op.to_u32)
    abi.put_u32!(mut ci, 64, min_l); abi.put_u32!(mut ci, 68, max_l); abi.put_u32!(mut ci, 72, bc.to_u32)
    abi.put_u32!(mut ci, 76, if unnorm then 1_u32 else 0_u32 end)
    vk_s = match dffi.create_sampler_raw!(vk_dev.device_ptr, ci.as_ptr)
      when Ok(v) then v
      when Err(rc)
        log_err(contexts[ctx_idx].context_id, "vkCreateSampler(DXVK)", rc, "sampler failed")
        return vk_res_reply(rc)
    end
  end
  contexts[ctx_idx].dxvk.samplers.put!(sh, vk_s)
  if vk_s != 0_u64 then contexts[ctx_idx].replay_table.add_sampler!(sh, vk_s) end
  vk_res_reply(gpu.VK_SUCCESS)
end

def dispatch_dxvk_create_sampler_ycbcr!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  yh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  fmt = match r.read_i32! when Ok(v) then v when Err(_) then 1000156003_i32 end
  model = match r.read_i32! when Ok(v) then v when Err(_) then 3_i32 end
  rng = match r.read_i32! when Ok(v) then v when Err(_) then 1_i32 end
  c0 = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  c1 = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  c2 = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  c3 = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  xoff = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  yoff = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  flt = match r.read_i32! when Ok(v) then v when Err(_) then 1_i32 end
  expl = match r.read_bool! when Ok(v) then v when Err(_) then false end
  mut vk_yc: UInt64 = 0_u64
  if vk_dev.alive?
    # LP64 VkSamplerYcbcrConversionCreateInfo (64B)
    mut ci = Array[UInt8].filled(64_u64, 0_u8)
    abi.put_u32!(mut ci, abi.VK_OFF_STYPE, dffi.STYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO)
    abi.put_u32!(mut ci, 16, fmt.to_u32); abi.put_u32!(mut ci, 20, model.to_u32); abi.put_u32!(mut ci, 24, rng.to_u32)
    abi.put_u32!(mut ci, 28, c0.to_u32); abi.put_u32!(mut ci, 32, c1.to_u32); abi.put_u32!(mut ci, 36, c2.to_u32); abi.put_u32!(mut ci, 40, c3.to_u32)
    abi.put_u32!(mut ci, 44, xoff.to_u32); abi.put_u32!(mut ci, 48, yoff.to_u32); abi.put_u32!(mut ci, 52, flt.to_u32)
    abi.put_u32!(mut ci, 56, if expl then 1_u32 else 0_u32 end)
    vk_yc = match dffi.create_sampler_ycbcr_conversion_raw!(vk_dev.device_ptr, ci.as_ptr)
      when Ok(v) then v
      when Err(rc)
        log_err(contexts[ctx_idx].context_id, "vkCreateSamplerYcbcrConversion", rc, "YCbCr conversion failed")
        return vk_res_reply(rc)
    end
  end
  contexts[ctx_idx].dxvk.ycbcr_conversions.put!(yh, vk_yc)
  vk_res_reply(gpu.VK_SUCCESS)
end

pub def dispatch_dxvk_res_op!(
  opcode: UInt16,
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  bda_allowed: Bool,
  shm_base_addr: UInt64,
  shm_coherent_heap_off: UInt64,
  shm_region_len: UInt64,
  payload: Bytes
) -> Option[sa.DispatchOutcome]
  if opcode == op.OP_VK_REGISTER_SHM_MEMORY
    Some(dispatch_dxvk_register_shm_memory!(mut contexts, ctx_idx, mut vk_dev, bda_allowed, shm_base_addr, shm_coherent_heap_off, shm_region_len, payload))
  elsif opcode == op.OP_VK_GET_BUFFER_MEM_REQS
    Some(dispatch_dxvk_get_buffer_mem_reqs(contexts, ctx_idx, vk_dev, payload))
  elsif opcode == op.OP_VK_GET_BUFFER_DEVICE_ADDRESS
    Some(dispatch_dxvk_get_bda(contexts, ctx_idx, vk_dev, bda_allowed, payload))
  elsif opcode == op.OP_VK_CREATE_BUFFER_VIEW
    Some(dispatch_dxvk_create_buffer_view!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_BUFFER_VIEW
    mut r = codec.BinReader.from_bytes(payload)
    h = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    old = contexts[ctx_idx].dxvk.buffer_views.remove_val!(h)
    _ = contexts[ctx_idx].replay_table.buffer_views.remove_val!(h)
    if vk_dev.alive? && old != 0_u64 then vk_dev.wait_in_flight_submits_if_busy!; dffi.destroy_buffer_view_raw!(vk_dev.device_ptr, old) end
    Some(vk_res_reply(gpu.VK_SUCCESS))
  elsif opcode == op.OP_VK_CREATE_IMAGE
    Some(dispatch_dxvk_create_image!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_GET_IMAGE_MEM_REQS
    Some(dispatch_dxvk_get_image_mem_reqs(contexts, ctx_idx, vk_dev, payload))
  elsif opcode == op.OP_VK_GET_IMAGE_SUBRESOURCE_LAYOUT
    Some(dispatch_dxvk_get_image_subresource_layout(contexts, ctx_idx, vk_dev, payload))
  elsif opcode == op.OP_VK_BIND_IMAGE_MEMORY2
    Some(dispatch_dxvk_bind_image_memory2!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_CREATE_IMAGE_VIEW
    Some(dispatch_dxvk_create_image_view!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_IMAGE_VIEW
    mut r = codec.BinReader.from_bytes(payload)
    h = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    old = contexts[ctx_idx].dxvk.image_views.remove_val!(h)
    _ = contexts[ctx_idx].replay_table.image_views.remove_val!(h)
    if vk_dev.alive? && old != 0_u64 then vk_dev.destroy_image_view!(old) end
    Some(vk_res_reply(gpu.VK_SUCCESS))
  elsif opcode == op.OP_VK_CREATE_SAMPLER
    Some(dispatch_dxvk_create_sampler!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_SAMPLER
    mut r = codec.BinReader.from_bytes(payload)
    h = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    old = contexts[ctx_idx].dxvk.samplers.remove_val!(h)
    _ = contexts[ctx_idx].replay_table.samplers.remove_val!(h)
    if vk_dev.alive? && old != 0_u64 then vk_dev.destroy_sampler!(old) end
    Some(vk_res_reply(gpu.VK_SUCCESS))
  elsif opcode == op.OP_VK_CREATE_SAMPLER_YCBCR
    Some(dispatch_dxvk_create_sampler_ycbcr!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_SAMPLER_YCBCR
    mut r = codec.BinReader.from_bytes(payload)
    h = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    old = contexts[ctx_idx].dxvk.ycbcr_conversions.remove_val!(h)
    if vk_dev.alive? && old != 0_u64 then dffi.destroy_sampler_ycbcr_conversion_raw!(vk_dev.device_ptr, old) end
    Some(vk_res_reply(gpu.VK_SUCCESS))
  elsif opcode == op.OP_VK_GET_DEVICE_IMAGE_MEM_REQS
    Some(dispatch_dxvk_get_dev_image_mem_reqs(vk_dev, payload))
  elsif opcode == op.OP_VK_GET_DEVICE_IMAGE_SUBRESOURCE_LAYOUT
    Some(dispatch_dxvk_get_dev_image_subresource_layout(vk_dev, payload))
  else
    None
  end
end

# Helios Host — DXVK 2.6+ Pipeline Caches, Compute Pipelines, RenderPass2 & Framebuffers
# Owns:    dxvk_proto_mode dispatch for PipelineCache, ComputePipelines, DestroyPipeline, RenderPass2, Framebuffer
# Flow:    session -> vk_dxvk_pipe -> vk_dxvk_ffi / vk_dxvk_gfx_pipe / vk_exec
# Failure: returns canonical VkResultResp (4B) / GetPipelineCacheDataResp; logs driver failures cleanly
# Debug:   builds full LP64 Vulkan 1.2/1.3 VkRenderPassCreateInfo2 & VkComputePipelineCreateInfo structs

module HeliosHostVkDxvkPipe

import std.os.ffi as ffi
import helios_proto.opcodes as op
import helios_proto.codec as codec
import helios_proto.debug_trace as dt
import gpu_backend as gpu
import slab as slab
import vk_abi as abi
import vk_exec as vk_exec
import vk_dxvk_ffi as dffi
import vk_dxvk_gfx_pipe as gfx_pipe
import session_auth as sa
import session_resources as res

def vk_res_reply(rc: Int32) -> sa.DispatchOutcome
  mut w = codec.BinWriter.create
  w.write_i32!(rc)
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def log_err(ctx_id: UInt64, label: StrView, rc: Int32, detail: StrView)
  dt.log_error_line(dt.format_vk_error("helios-host/dxvk-pipe", ctx_id, label, rc, detail))
end

def make_cstr_bytes(s: StrView) -> Array[UInt8]
  eff = if s.size == 0 then "main" else s end
  mut out = Array[UInt8].with_capacity(eff.size.to_u64 + 1_u64)
  for i in 0...eff.size
    out.push!(eff.byte_at(i))
  end
  out.push!(0_u8)
  out
end

def dispatch_dxvk_create_pipeline_cache!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  ch = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  fl = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  mut vk_pc: UInt64 = 0_u64
  if vk_dev.alive?
    vk_pc = match dffi.create_pipeline_cache_raw!(vk_dev.device_ptr, fl)
      when Ok(p) then p
      when Err(rc) then return vk_res_reply(rc)
    end
  end
  contexts[ctx_idx].dxvk.pipeline_caches.put!(ch, vk_pc)
  vk_res_reply(gpu.VK_SUCCESS)
end

def dispatch_dxvk_merge_pipeline_caches!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  dst_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  cnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  return vk_res_reply(slab.VK_ERROR_UNKNOWN) if cnt > 64_u32
  mut srcs = Array[UInt64].with_capacity(cnt.to_u64)
  for _i in 0_u32...cnt
    sh = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    vs = contexts[ctx_idx].dxvk.pipeline_caches.get(sh)
    if vs != 0_u64 then srcs.push!(vs) end
  end
  dst_vk = contexts[ctx_idx].dxvk.pipeline_caches.get(dst_h)
  rc = if vk_dev.alive? && dst_vk != 0_u64 && srcs.size > 0_u64
    dffi.merge_pipeline_caches_raw!(vk_dev.device_ptr, dst_vk, srcs)
  else gpu.VK_SUCCESS end
  vk_res_reply(rc)
end

def dispatch_dxvk_get_pipeline_cache_data(contexts: Array[res.VmContextEntry], ctx_idx: UInt64, vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  ch = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  max_b = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  sz_only = if r.remaining > 0_u64 then match r.read_bool! when Ok(v) then v when Err(_) then max_b == 0_u32 end else max_b == 0_u32 end
  vk_pc = contexts[ctx_idx].dxvk.pipeline_caches.get(ch)
  mut w = codec.BinWriter.create
  if vk_dev.alive? && vk_pc != 0_u64
    match dffi.get_pipeline_cache_data_raw(vk_dev.device_ptr, vk_pc, max_b, sz_only)
      when Ok((data, total_sz))
        w.write_i32!(gpu.VK_SUCCESS); _ = w.write_bytes!(data.as_bytes); w.write_u64!(total_sz)
      when Err(rc)
        w.write_i32!(rc); w.write_u32!(0_u32); w.write_u64!(0_u64)
    end
  else
    w.write_i32!(gpu.VK_SUCCESS); w.write_u32!(0_u32); w.write_u64!(0_u64)
  end
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def dispatch_dxvk_create_compute_pipelines!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  cache_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  pcnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  return vk_res_reply(slab.VK_ERROR_UNKNOWN) if pcnt > 4096_u32
  vk_cache = contexts[ctx_idx].dxvk.pipeline_caches.get(cache_h)
  for _pi in 0_u32...pcnt
    ph = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    pflags = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    sflags = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    stage = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    mod_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    ename = match r.read_str_capped!(256_u64) when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    mcnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    return vk_res_reply(slab.VK_ERROR_UNKNOWN) if mcnt > 4096_u32
    mut smap = Array[UInt8].filled(if mcnt == 0_u32 then 16_u64 else mcnt.to_u64 * 16_u64 end, 0_u8)
    for mi in 0_u32...mcnt
      cid = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
      off = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
      sz = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
      abi.put_u32!(mut smap, mi.to_int * 16, cid)
      abi.put_u32!(mut smap, mi.to_int * 16 + 4, off)
      abi.put_u64!(mut smap, mi.to_int * 16 + 8, sz.to_u64)
    end
    sdata_b = match r.read_bytes_capped!(65536_u64) when Ok(b) then b when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    req_sg = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    pl_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    _flags2 = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    vk_mod = contexts[ctx_idx].dxvk.shaders.get(mod_h)
    vk_pl = contexts[ctx_idx].dxvk.pipeline_layouts.get(pl_h)
    if vk_dev.alive? && (vk_mod == 0_u64 || vk_pl == 0_u64)
      log_err(contexts[ctx_idx].context_id, "vkCreateComputePipelines(DXVK)", slab.VK_ERROR_UNKNOWN, "null shader module or pipeline layout rejected")
      return vk_res_reply(slab.VK_ERROR_UNKNOWN)
    end
    req_sets = contexts[ctx_idx].dxvk.shader_req_sets.get(mod_h)
    layout_sets = contexts[ctx_idx].dxvk.layout_set_counts.get(pl_h)
    if vk_dev.alive? && req_sets > layout_sets
      log_err(contexts[ctx_idx].context_id, "vkCreateComputePipelines(DXVK)", slab.VK_ERROR_UNKNOWN, "shader DescriptorSet exceeds PipelineLayout setLayoutCount")
      return vk_res_reply(slab.VK_ERROR_UNKNOWN)
    end
    mut vk_p: UInt64 = 0_u64
    if vk_dev.alive? && vk_mod != 0_u64 && vk_pl != 0_u64
      name_z = make_cstr_bytes(ename)
      mut sdata = Array[UInt8].with_capacity(if sdata_b.size == 0_u64 then 4_u64 else sdata_b.size end)
      for k in 0_u64...sdata_b.size
        sdata.push!(sdata_b[k])
      end
      mut spec_info = Array[UInt8].filled(32_u64, 0_u8)
      has_spec = mcnt > 0_u32 && sdata_b.size > 0_u64
      if has_spec
        abi.put_u32!(mut spec_info, 0, mcnt)
        abi.put_u64!(mut spec_info, 8, ffi.ptr_to_u64(smap.as_ptr))
        abi.put_u64!(mut spec_info, 16, sdata_b.size)
        abi.put_u64!(mut spec_info, 24, ffi.ptr_to_u64(sdata.as_ptr))
      end
      mut sg_ci = Array[UInt8].filled(24_u64, 0_u8)
      mut st_pnext: UInt64 = 0_u64
      if req_sg != 0_u32
        abi.put_u32!(mut sg_ci, abi.VK_OFF_STYPE, dffi.STYPE_PIPELINE_SHADER_STAGE_REQ_SUBGROUP_SIZE)
        abi.put_u32!(mut sg_ci, 16, req_sg)
        st_pnext = ffi.ptr_to_u64(sg_ci.as_ptr)
      end
      # VkComputePipelineCreateInfo (96 B LP64): stage embedded at +24 (48 B), layout at +72
      mut ci = Array[UInt8].filled(96_u64, 0_u8)
      abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_COMPUTE_PIPELINE_CREATE_INFO)
      abi.put_u32!(mut ci, 16, pflags)
      abi.put_u32!(mut ci, 24, abi.VK_STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
      abi.put_u64!(mut ci, 32, st_pnext)
      abi.put_u32!(mut ci, 40, sflags)
      abi.put_u32!(mut ci, 44, stage)
      abi.put_u64!(mut ci, 48, vk_mod)
      abi.put_u64!(mut ci, 56, ffi.ptr_to_u64(name_z.as_ptr))
      if has_spec then abi.put_u64!(mut ci, 64, ffi.ptr_to_u64(spec_info.as_ptr)) end
      abi.put_u64!(mut ci, 72, vk_pl)
      abi.put_u32!(mut ci, 88, 0xFFFF_FFFF_u32)
      vk_p = match dffi.create_compute_pipeline_raw!(vk_dev.device_ptr, vk_cache, ci.as_ptr)
        when Ok(p) then p
        when Err(rc)
          log_err(contexts[ctx_idx].context_id, "vkCreateComputePipelines(DXVK)", rc, "compute pipeline failed")
          return vk_res_reply(rc)
      end
    end
    contexts[ctx_idx].dxvk.pipelines.put!(ph, vk_p)
    if vk_p != 0_u64 then contexts[ctx_idx].replay_table.add_pipeline!(ph, vk_p) end
  end
  vk_res_reply(gpu.VK_SUCCESS)
end

def read_att_ref2!(mut r: codec.BinReader, mut buf: Array[UInt8], off: Int64) -> Bool
  att = match r.read_u32! when Ok(v) then v when Err(_) then return false end
  lay = match r.read_i32! when Ok(v) then v when Err(_) then return false end
  asp = match r.read_u32! when Ok(v) then v when Err(_) then return false end
  abi.put_u32!(mut buf, off, dffi.STYPE_ATTACHMENT_REFERENCE_2)
  abi.put_u32!(mut buf, off + 16, att)
  abi.put_u32!(mut buf, off + 20, dffi.sanitize_headless_layout(lay.to_u32))
  abi.put_u32!(mut buf, off + 24, asp)
  true
end

def decode_rp2_subpasses!(mut r: codec.BinReader, scnt: UInt32, mut sub_buf: Array[UInt8], mut keep_refs: Array[Array[UInt8]]) -> Bool
  for i in 0_u32...scnt
    off = i.to_int * 88
    abi.put_u32!(mut sub_buf, off, dffi.STYPE_SUBPASS_DESCRIPTION_2)
    abi.put_u32!(mut sub_buf, off + 16, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
    abi.put_u32!(mut sub_buf, off + 20, (match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end).to_u32)
    abi.put_u32!(mut sub_buf, off + 24, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
    ic = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    return false if ic > 32_u32
    mut ib = Array[UInt8].filled(if ic == 0_u32 then 32_u64 else ic.to_u64 * 32_u64 end, 0_u8)
    for k in 0_u32...ic
      _ = read_att_ref2!(mut r, mut ib, k.to_int * 32)
    end
    abi.put_u32!(mut sub_buf, off + 28, ic)
    if ic > 0_u32 then abi.put_u64!(mut sub_buf, off + 32, ffi.ptr_to_u64(ib.as_ptr)) end
    keep_refs.push!(take ib)
    cc = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    return false if cc > 32_u32
    mut cb = Array[UInt8].filled(if cc == 0_u32 then 32_u64 else cc.to_u64 * 32_u64 end, 0_u8)
    for k in 0_u32...cc
      _ = read_att_ref2!(mut r, mut cb, k.to_int * 32)
    end
    abi.put_u32!(mut sub_buf, off + 40, cc)
    if cc > 0_u32 then abi.put_u64!(mut sub_buf, off + 48, ffi.ptr_to_u64(cb.as_ptr)) end
    keep_refs.push!(take cb)
    rc_cnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    return false if rc_cnt > 32_u32
    mut rb = Array[UInt8].filled(if rc_cnt == 0_u32 then 32_u64 else rc_cnt.to_u64 * 32_u64 end, 0_u8)
    for k in 0_u32...rc_cnt
      _ = read_att_ref2!(mut r, mut rb, k.to_int * 32)
    end
    if rc_cnt > 0_u32 then abi.put_u64!(mut sub_buf, off + 56, ffi.ptr_to_u64(rb.as_ptr)) end
    keep_refs.push!(take rb)
    if match r.read_bool! when Ok(v) then v when Err(_) then false end
      mut dsb = Array[UInt8].filled(32_u64, 0_u8)
      _ = read_att_ref2!(mut r, mut dsb, 0)
      abi.put_u64!(mut sub_buf, off + 64, ffi.ptr_to_u64(dsb.as_ptr))
      keep_refs.push!(take dsb)
    end
    pc = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    return false if pc > 64_u32
    mut pb = Array[UInt8].filled(if pc == 0_u32 then 4_u64 else pc.to_u64 * 4_u64 end, 0_u8)
    for k in 0_u32...pc
      abi.put_u32!(mut pb, k.to_int * 4, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
    end
    abi.put_u32!(mut sub_buf, off + 72, pc)
    if pc > 0_u32 then abi.put_u64!(mut sub_buf, off + 80, ffi.ptr_to_u64(pb.as_ptr)) end
    keep_refs.push!(take pb)
    drm = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    srm = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    if match r.read_bool! when Ok(v) then v when Err(_) then false end
      mut dsrb = Array[UInt8].filled(32_u64, 0_u8)
      _ = read_att_ref2!(mut r, mut dsrb, 0)
      mut dsr_ci = Array[UInt8].filled(32_u64, 0_u8)
      abi.put_u32!(mut dsr_ci, abi.VK_OFF_STYPE, dffi.STYPE_SUBPASS_DESC_DEPTH_STENCIL_RESOLVE)
      abi.put_u32!(mut dsr_ci, 16, drm); abi.put_u32!(mut dsr_ci, 20, srm)
      abi.put_u64!(mut dsr_ci, 24, ffi.ptr_to_u64(dsrb.as_ptr))
      abi.put_u64!(mut sub_buf, off + abi.VK_OFF_PNEXT, ffi.ptr_to_u64(dsr_ci.as_ptr))
      keep_refs.push!(take dsrb); keep_refs.push!(take dsr_ci)
    end
    if match r.read_bool! when Ok(v) then v when Err(_) then false end
      mut tmp_fsr = Array[UInt8].filled(32_u64, 0_u8)
      _ = read_att_ref2!(mut r, mut tmp_fsr, 0)
    end
    _ = r.read_u32!; _ = r.read_u32!
  end
  true
end

def dispatch_dxvk_create_render_pass2!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  rph = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  rp_flags = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  acnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  return vk_res_reply(slab.VK_ERROR_UNKNOWN) if acnt > 64_u32
  mut att_buf = Array[UInt8].filled(if acnt == 0_u32 then 56_u64 else acnt.to_u64 * 56_u64 end, 0_u8)
  for i in 0_u32...acnt
    off = i.to_int * 56
    abi.put_u32!(mut att_buf, off, dffi.STYPE_ATTACHMENT_DESCRIPTION_2)
    abi.put_u32!(mut att_buf, off + 16, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
    abi.put_u32!(mut att_buf, off + 20, (match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end).to_u32)
    abi.put_u32!(mut att_buf, off + 24, match r.read_u32! when Ok(v) then v when Err(_) then 1_u32 end)
    abi.put_u32!(mut att_buf, off + 28, (match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end).to_u32)
    abi.put_u32!(mut att_buf, off + 32, (match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end).to_u32)
    abi.put_u32!(mut att_buf, off + 36, (match r.read_i32! when Ok(v) then v when Err(_) then 2_i32 end).to_u32)
    abi.put_u32!(mut att_buf, off + 40, (match r.read_i32! when Ok(v) then v when Err(_) then 1_i32 end).to_u32)
    abi.put_u32!(mut att_buf, off + 44, dffi.sanitize_headless_layout((match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end).to_u32))
    abi.put_u32!(mut att_buf, off + 48, dffi.sanitize_headless_layout((match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end).to_u32))
  end
  scnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  return vk_res_reply(slab.VK_ERROR_UNKNOWN) if scnt > 64_u32
  mut sub_buf = Array[UInt8].filled(if scnt == 0_u32 then 88_u64 else scnt.to_u64 * 88_u64 end, 0_u8)
  mut keep_refs = Array[Array[UInt8]].new
  return vk_res_reply(slab.VK_ERROR_UNKNOWN) if !decode_rp2_subpasses!(mut r, scnt, mut sub_buf, mut keep_refs)
  dcnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  return vk_res_reply(slab.VK_ERROR_UNKNOWN) if dcnt > 4096_u32
  mut dep_buf = Array[UInt8].filled(if dcnt == 0_u32 then 48_u64 else dcnt.to_u64 * 48_u64 end, 0_u8)
  for i in 0_u32...dcnt
    off = i.to_int * 48
    abi.put_u32!(mut dep_buf, off, dffi.STYPE_SUBPASS_DEPENDENCY_2)
    abi.put_u32!(mut dep_buf, off + 16, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
    abi.put_u32!(mut dep_buf, off + 20, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
    abi.put_u32!(mut dep_buf, off + 24, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
    abi.put_u32!(mut dep_buf, off + 28, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
    abi.put_u32!(mut dep_buf, off + 32, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
    abi.put_u32!(mut dep_buf, off + 36, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
    abi.put_u32!(mut dep_buf, off + 40, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
    abi.put_u32!(mut dep_buf, off + 44, (match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end).to_u32)
  end
  cmcnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  return vk_res_reply(slab.VK_ERROR_UNKNOWN) if cmcnt > 64_u32
  mut cm_buf = Array[UInt8].filled(if cmcnt == 0_u32 then 4_u64 else cmcnt.to_u64 * 4_u64 end, 0_u8)
  for i in 0_u32...cmcnt
    abi.put_u32!(mut cm_buf, i.to_int * 4, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
  end
  mut vk_rp: UInt64 = 0_u64
  if vk_dev.alive?
    mut ci = Array[UInt8].filled(80_u64, 0_u8)
    abi.put_u32!(mut ci, abi.VK_OFF_STYPE, dffi.STYPE_RENDER_PASS_CREATE_INFO_2)
    abi.put_u32!(mut ci, 16, rp_flags); abi.put_u32!(mut ci, 20, acnt)
    if acnt > 0_u32 then abi.put_u64!(mut ci, 24, ffi.ptr_to_u64(att_buf.as_ptr)) end
    abi.put_u32!(mut ci, 32, scnt)
    if scnt > 0_u32 then abi.put_u64!(mut ci, 40, ffi.ptr_to_u64(sub_buf.as_ptr)) end
    abi.put_u32!(mut ci, 48, dcnt)
    if dcnt > 0_u32 then abi.put_u64!(mut ci, 56, ffi.ptr_to_u64(dep_buf.as_ptr)) end
    abi.put_u32!(mut ci, 64, cmcnt)
    if cmcnt > 0_u32 then abi.put_u64!(mut ci, 72, ffi.ptr_to_u64(cm_buf.as_ptr)) end
    vk_rp = match dffi.create_render_pass2_raw!(vk_dev.device_ptr, ci.as_ptr)
      when Ok(p) then p
      when Err(rc)
        log_err(contexts[ctx_idx].context_id, "vkCreateRenderPass2(DXVK)", rc, "render pass failed")
        return vk_res_reply(rc)
    end
  end
  _ = keep_refs.size
  contexts[ctx_idx].dxvk.render_passes.put!(rph, vk_rp)
  if vk_rp != 0_u64 then contexts[ctx_idx].replay_table.add_render_pass!(rph, vk_rp) end
  vk_res_reply(gpu.VK_SUCCESS)
end

def dispatch_dxvk_create_framebuffer!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  fbh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  flags = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  rph = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  acnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  return vk_res_reply(slab.VK_ERROR_UNKNOWN) if acnt > 64_u32
  mut av_buf = Array[UInt8].filled(if acnt == 0_u32 then 8_u64 else acnt.to_u64 * 8_u64 end, 0_u8)
  for i in 0_u32...acnt
    ivh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    abi.put_u64!(mut av_buf, i.to_int * 8, contexts[ctx_idx].dxvk.image_views.get(ivh))
  end
  w = match r.read_u32! when Ok(v) then v when Err(_) then 1_u32 end
  h = match r.read_u32! when Ok(v) then v when Err(_) then 1_u32 end
  layers = match r.read_u32! when Ok(v) then v when Err(_) then 1_u32 end
  vk_rp = contexts[ctx_idx].dxvk.render_passes.get(rph)
  mut vk_fb: UInt64 = 0_u64
  if vk_dev.alive? && vk_rp != 0_u64
    mut ci = Array[UInt8].filled(64_u64, 0_u8)
    abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_FRAMEBUFFER_CREATE_INFO)
    abi.put_u32!(mut ci, 16, flags)
    abi.put_u64!(mut ci, 24, vk_rp)
    abi.put_u32!(mut ci, 32, acnt)
    if acnt > 0_u32 then abi.put_u64!(mut ci, 40, ffi.ptr_to_u64(av_buf.as_ptr)) end
    abi.put_u32!(mut ci, 48, if w == 0_u32 then 1_u32 else w end)
    abi.put_u32!(mut ci, 52, if h == 0_u32 then 1_u32 else h end)
    abi.put_u32!(mut ci, 56, if layers == 0_u32 then 1_u32 else layers end)
    vk_fb = match dffi.create_framebuffer_raw!(vk_dev.device_ptr, ci.as_ptr)
      when Ok(f) then f
      when Err(rc)
        log_err(contexts[ctx_idx].context_id, "vkCreateFramebuffer(DXVK)", rc, "framebuffer failed")
        return vk_res_reply(rc)
    end
  end
  contexts[ctx_idx].dxvk.framebuffers.put!(fbh, vk_fb)
  if vk_fb != 0_u64 then contexts[ctx_idx].replay_table.add_framebuffer!(fbh, vk_fb) end
  vk_res_reply(gpu.VK_SUCCESS)
end

pub def dispatch_dxvk_pipe_op!(
  opcode: UInt16,
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  payload: Bytes
) -> Option[sa.DispatchOutcome]
  if opcode == op.OP_VK_CREATE_PIPELINE_CACHE
    Some(dispatch_dxvk_create_pipeline_cache!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_PIPELINE_CACHE
    mut r = codec.BinReader.from_bytes(payload)
    h = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    old = contexts[ctx_idx].dxvk.pipeline_caches.remove_val!(h)
    if vk_dev.alive? && old != 0_u64 then dffi.destroy_pipeline_cache_raw!(vk_dev.device_ptr, old) end
    Some(vk_res_reply(gpu.VK_SUCCESS))
  elsif opcode == op.OP_VK_MERGE_PIPELINE_CACHES
    Some(dispatch_dxvk_merge_pipeline_caches!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_GET_PIPELINE_CACHE_DATA
    Some(dispatch_dxvk_get_pipeline_cache_data(contexts, ctx_idx, vk_dev, payload))
  elsif opcode == op.OP_VK_CREATE_GRAPHICS_PIPELINES
    Some(gfx_pipe.dispatch_dxvk_create_graphics_pipelines!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_CREATE_COMPUTE_PIPELINES
    Some(dispatch_dxvk_create_compute_pipelines!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_PIPELINE
    mut r = codec.BinReader.from_bytes(payload)
    h = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    old = contexts[ctx_idx].dxvk.pipelines.remove_val!(h)
    _ = contexts[ctx_idx].replay_table.pipelines.remove_val!(h)
    if vk_dev.alive? && old != 0_u64 then vk_dev.destroy_pipeline!(old) end
    Some(vk_res_reply(gpu.VK_SUCCESS))
  elsif opcode == op.OP_VK_CREATE_RENDER_PASS2
    Some(dispatch_dxvk_create_render_pass2!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_RENDER_PASS
    mut r = codec.BinReader.from_bytes(payload)
    h = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    old = contexts[ctx_idx].dxvk.render_passes.remove_val!(h)
    _ = contexts[ctx_idx].replay_table.render_passes.remove_val!(h)
    if vk_dev.alive? && old != 0_u64 then vk_dev.destroy_render_pass!(old) end
    Some(vk_res_reply(gpu.VK_SUCCESS))
  elsif opcode == op.OP_VK_CREATE_FRAMEBUFFER
    Some(dispatch_dxvk_create_framebuffer!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_FRAMEBUFFER
    mut r = codec.BinReader.from_bytes(payload)
    h = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    old = contexts[ctx_idx].dxvk.framebuffers.remove_val!(h)
    _ = contexts[ctx_idx].replay_table.framebuffers.remove_val!(h)
    if vk_dev.alive? && old != 0_u64 then vk_dev.destroy_framebuffer!(old) end
    Some(vk_res_reply(gpu.VK_SUCCESS))
  else
    None
  end
end

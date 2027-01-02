# Helios Host — DXVK 2.6+ Shaders, Descriptor Set Layouts/Pools/Sets & Pipeline Layouts
# Owns:    dxvk_proto_mode dispatch for ShaderModule (full + CAS hash), DescriptorSetLayout, DescriptorPool, DescriptorSets, PipelineLayout
# Flow:    session -> vk_dxvk_desc -> vk_dxvk_ffi / vk_exec / cache.SpirvCas
# Failure: returns canonical VkResultResp (4B); validates SPIR-V bytecode before creating host VkShaderModule
# Debug:   supports flags, binding_flags, immutable_samplers, mutable_descriptor_type, variable_descriptor_counts, inline_uniform_block

module HeliosHostVkDxvkDesc

import std.os.ffi as ffi
import helios_proto.opcodes as op
import helios_proto.codec as codec
import helios_proto.debug_trace as dt
import gpu_backend as gpu
import slab as slab
import cache as cache
import vk_abi as abi
import vk_exec as vk_exec
import vk_dxvk_ffi as dffi
import session_auth as sa
import session_resources as res

def vk_res_reply(rc: Int32) -> sa.DispatchOutcome
  mut w = codec.BinWriter.create
  w.write_i32!(rc)
  sa.DispatchOutcome.ok_reply(w.to_array)
end

def log_err(ctx_id: UInt64, label: StrView, rc: Int32, detail: StrView)
  dt.log_error_line(dt.format_vk_error("helios-host/dxvk-desc", ctx_id, label, rc, detail))
end

# Scans validated SPIR-V words for `OpDecorate (71) DescriptorSet (34)` to return minimum required set count.
pub def spirv_required_descriptor_sets(words: Array[UInt32]) -> UInt64
  n = words.size.to_u64
  return 0_u64 if n < 5_u64 || words[0] != 0x0723_0203_u32
  mut max_sets: UInt64 = 0_u64
  mut i: UInt64 = 5_u64
  while i < n
    w = words[i]
    wc = (w >> 16_u32).to_u64
    opc = w & 0xFFFF_u32
    break if wc == 0_u64 || (i + wc) > n
    if opc == 71_u32 && wc >= 4_u64 && words[i + 2_u64] == 34_u32
      need = words[i + 3_u64].to_u64 + 1_u64
      if need > max_sets then max_sets = need end
    end
    i += wc
  end
  max_sets
end

pub def dispatch_dxvk_create_shader_with_policy!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  payload: Bytes,
  mut spirv_cas: cache.SpirvCas,
  bda_allowed: Bool
) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  sh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  mut h32: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
  for hi in 0...32
    h32[hi] = match r.read_u8! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  end
  spirv = match r.read_bytes_capped!(sa.MAX_SHADER_UPLOAD_BYTES) when Ok(b) then b when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  entry = match spirv_cas.insert_and_validate!(h32, spirv)
    when Ok(e) then e
    when Err(_) then return vk_res_reply(-3_i32)
  end
  if !bda_allowed && cache.spirv_uses_physical_storage_buffer?(entry.words)
    return vk_res_reply(-8_i32)
  end
  mut vk_sm: UInt64 = 0_u64
  if vk_dev.alive?
    vk_sm = match vk_dev.create_shader_module!(spirv)
      when Ok(m) then m
      when Err(rc)
        log_err(contexts[ctx_idx].context_id, "vkCreateShaderModule(DXVK)", rc, "shader creation failed")
        return vk_res_reply(rc)
    end
  end
  contexts[ctx_idx].dxvk.shaders.put!(sh, vk_sm)
  contexts[ctx_idx].dxvk.shader_req_sets.put!(sh, spirv_required_descriptor_sets(entry.words))
  vk_res_reply(gpu.VK_SUCCESS)
end

pub def dispatch_dxvk_create_shader!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  payload: Bytes,
  mut spirv_cas: cache.SpirvCas
) -> sa.DispatchOutcome
  dispatch_dxvk_create_shader_with_policy!(mut contexts, ctx_idx, mut vk_dev, payload, mut spirv_cas, true)
end

def spirv_words_to_le_bytes(words: Array[UInt32]) -> Array[UInt8]
  mut out = Array[UInt8].with_capacity(words.size.to_u64 * 4_u64)
  for i in 0_u64...words.size.to_u64
    w = words[i]
    out.push!((w & 0xFF_u32).to_u8)
    out.push!(((w >> 8_u32) & 0xFF_u32).to_u8)
    out.push!(((w >> 16_u32) & 0xFF_u32).to_u8)
    out.push!(((w >> 24_u32) & 0xFF_u32).to_u8)
  end
  out
end

# Real 32-byte BLAKE3 SpirvCas lookup for OP_VK_CREATE_SHADER_MODULE_BY_HASH (0x0181) (HOST-04).
pub def dispatch_dxvk_create_shader_by_hash_with_policy!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  payload: Bytes,
  spirv_cas: cache.SpirvCas,
  bda_allowed: Bool
) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  sh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  mut h32: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
  for hi in 0...32
    h32[hi] = match r.read_u8! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  end
  validated = match spirv_cas.get(h32)
    when Some(v) then v
    when None    then return vk_res_reply(-3_i32)
  end
  if !bda_allowed && cache.spirv_uses_physical_storage_buffer?(validated.words)
    return vk_res_reply(-8_i32)
  end
  code_bytes = spirv_words_to_le_bytes(validated.words)
  mut vk_sm: UInt64 = 0_u64
  if vk_dev.alive?
    vk_sm = match vk_dev.create_shader_module!(code_bytes.as_bytes)
      when Ok(m) then m
      when Err(rc)
        log_err(contexts[ctx_idx].context_id, "vkCreateShaderModuleByHash(DXVK)", rc, "CAS shader creation failed")
        return vk_res_reply(rc)
    end
  end
  contexts[ctx_idx].dxvk.shaders.put!(sh, vk_sm)
  contexts[ctx_idx].dxvk.shader_req_sets.put!(sh, spirv_required_descriptor_sets(validated.words))
  vk_res_reply(gpu.VK_SUCCESS)
end

pub def dispatch_dxvk_create_shader_by_hash!(
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  payload: Bytes,
  spirv_cas: cache.SpirvCas
) -> sa.DispatchOutcome
  dispatch_dxvk_create_shader_by_hash_with_policy!(mut contexts, ctx_idx, mut vk_dev, payload, spirv_cas, true)
end

def dispatch_dxvk_create_dsl!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  lh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  flags = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  bcnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  return vk_res_reply(slab.VK_ERROR_UNKNOWN) if bcnt > 4096_u32
  mut b_buf = Array[UInt8].filled(if bcnt == 0_u32 then 24_u64 else bcnt.to_u64 * 24_u64 end, 0_u8)
  mut bf_buf = Array[UInt8].filled(if bcnt == 0_u32 then 4_u64 else bcnt.to_u64 * 4_u64 end, 0_u8)
  mut has_bflags = false
  mut imm_samps = Array[Array[UInt8]].with_capacity(bcnt.to_u64)
  for i in 0_u32...bcnt
    b_idx = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    d_ty = match r.read_i32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    d_cnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    stgs = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    bfl = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    scnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    return vk_res_reply(slab.VK_ERROR_UNKNOWN) if scnt > 1024_u32
    mut sbuf = Array[UInt8].filled(if scnt == 0_u32 then 8_u64 else scnt.to_u64 * 8_u64 end, 0_u8)
    for si in 0_u32...scnt
      sh_g = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
      abi.put_u64!(mut sbuf, si.to_int * 8, contexts[ctx_idx].dxvk.samplers.get(sh_g))
    end
    off = i.to_int * 24
    abi.put_u32!(mut b_buf, off, b_idx)
    abi.put_u32!(mut b_buf, off + 4, d_ty.to_u32)
    abi.put_u32!(mut b_buf, off + 8, d_cnt)
    abi.put_u32!(mut b_buf, off + 12, stgs)
    if scnt > 0_u32 then abi.put_u64!(mut b_buf, off + 16, ffi.ptr_to_u64(sbuf.as_ptr)) end
    imm_samps.push!(take sbuf)
    abi.put_u32!(mut bf_buf, i.to_int * 4, bfl)
    if bfl != 0_u32 then has_bflags = true end
  end
  # Optional mutable_descriptor_type_lists
  mut m_lists_buf = Array[UInt8].new
  mut m_type_arrs = Array[Array[UInt8]].new
  mut mcnt: UInt32 = 0_u32
  if r.remaining >= 4_u64
    mcnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    return vk_res_reply(slab.VK_ERROR_UNKNOWN) if mcnt > 4096_u32
    if mcnt > 0_u32
      m_lists_buf = Array[UInt8].filled(mcnt.to_u64 * 16_u64, 0_u8)
      for mi in 0_u32...mcnt
        tc = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
        return vk_res_reply(slab.VK_ERROR_UNKNOWN) if tc > 64_u32
        mut tbuf = Array[UInt8].filled(if tc == 0_u32 then 4_u64 else tc.to_u64 * 4_u64 end, 0_u8)
        for ti in 0_u32...tc
          ty = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
          abi.put_u32!(mut tbuf, ti.to_int * 4, ty.to_u32)
        end
        abi.put_u32!(mut m_lists_buf, mi.to_int * 16, tc)
        if tc > 0_u32 then abi.put_u64!(mut m_lists_buf, mi.to_int * 16 + 8, ffi.ptr_to_u64(tbuf.as_ptr)) end
        m_type_arrs.push!(take tbuf)
      end
    end
  end
  mut vk_dsl: UInt64 = 0_u64
  if vk_dev.alive?
    mut bf_ci = Array[UInt8].filled(32_u64, 0_u8)
    mut mut_ci = Array[UInt8].filled(32_u64, 0_u8)
    mut p_next: UInt64 = 0_u64
    if has_bflags && bcnt > 0_u32
      abi.put_u32!(mut bf_ci, abi.VK_OFF_STYPE, dffi.STYPE_DESC_SET_LAYOUT_BINDING_FLAGS)
      abi.put_u32!(mut bf_ci, 16, bcnt)
      abi.put_u64!(mut bf_ci, 24, ffi.ptr_to_u64(bf_buf.as_ptr))
      p_next = ffi.ptr_to_u64(bf_ci.as_ptr)
    end
    if mcnt > 0_u32
      abi.put_u32!(mut mut_ci, abi.VK_OFF_STYPE, dffi.STYPE_MUTABLE_DESC_TYPE_CREATE_INFO_EXT)
      abi.put_u64!(mut mut_ci, abi.VK_OFF_PNEXT, p_next)
      abi.put_u32!(mut mut_ci, 16, mcnt)
      abi.put_u64!(mut mut_ci, 24, ffi.ptr_to_u64(m_lists_buf.as_ptr))
      p_next = ffi.ptr_to_u64(mut_ci.as_ptr)
    end
    mut ci = Array[UInt8].filled(32_u64, 0_u8)
    abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO)
    abi.put_u64!(mut ci, abi.VK_OFF_PNEXT, p_next)
    abi.put_u32!(mut ci, 16, flags)
    abi.put_u32!(mut ci, 20, bcnt)
    if bcnt > 0_u32 then abi.put_u64!(mut ci, 24, ffi.ptr_to_u64(b_buf.as_ptr)) end
    vk_dsl = match dffi.create_desc_set_layout_raw!(vk_dev.device_ptr, ci.as_ptr)
      when Ok(v) then v
      when Err(rc)
        log_err(contexts[ctx_idx].context_id, "vkCreateDescriptorSetLayout(DXVK)", rc, "DSL failed")
        return vk_res_reply(rc)
    end
  end
  _ = imm_samps.size
  _ = m_type_arrs.size
  contexts[ctx_idx].dxvk.desc_set_layouts.put!(lh, vk_dsl)
  vk_res_reply(gpu.VK_SUCCESS)
end

def dispatch_dxvk_create_desc_pool!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  ph = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  flags = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  max_sets = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  pcnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  return vk_res_reply(slab.VK_ERROR_UNKNOWN) if pcnt > 4096_u32
  mut ps_buf = Array[UInt8].filled(if pcnt == 0_u32 then 8_u64 else pcnt.to_u64 * 8_u64 end, 0_u8)
  for i in 0_u32...pcnt
    dt_v = match r.read_i32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    dc_v = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    abi.put_u32!(mut ps_buf, i.to_int * 8, dt_v.to_u32)
    abi.put_u32!(mut ps_buf, i.to_int * 8 + 4, if dc_v == 0_u32 then 1_u32 else dc_v end)
  end
  mut m_lists_buf = Array[UInt8].new
  mut m_type_arrs = Array[Array[UInt8]].new
  mut mcnt: UInt32 = 0_u32
  if r.remaining >= 4_u64
    mcnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    return vk_res_reply(slab.VK_ERROR_UNKNOWN) if mcnt > 4096_u32
    if mcnt > 0_u32
      m_lists_buf = Array[UInt8].filled(mcnt.to_u64 * 16_u64, 0_u8)
      for mi in 0_u32...mcnt
        tc = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
        return vk_res_reply(slab.VK_ERROR_UNKNOWN) if tc > 64_u32
        mut tbuf = Array[UInt8].filled(if tc == 0_u32 then 4_u64 else tc.to_u64 * 4_u64 end, 0_u8)
        for ti in 0_u32...tc
          ty = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
          abi.put_u32!(mut tbuf, ti.to_int * 4, ty.to_u32)
        end
        abi.put_u32!(mut m_lists_buf, mi.to_int * 16, tc)
        if tc > 0_u32 then abi.put_u64!(mut m_lists_buf, mi.to_int * 16 + 8, ffi.ptr_to_u64(tbuf.as_ptr)) end
        m_type_arrs.push!(take tbuf)
      end
    end
  end
  mut vk_dp: UInt64 = 0_u64
  if vk_dev.alive?
    mut mut_ci = Array[UInt8].filled(32_u64, 0_u8)
    mut p_next: UInt64 = 0_u64
    if mcnt > 0_u32
      abi.put_u32!(mut mut_ci, abi.VK_OFF_STYPE, dffi.STYPE_MUTABLE_DESC_TYPE_CREATE_INFO_EXT)
      abi.put_u32!(mut mut_ci, 16, mcnt)
      abi.put_u64!(mut mut_ci, 24, ffi.ptr_to_u64(m_lists_buf.as_ptr))
      p_next = ffi.ptr_to_u64(mut_ci.as_ptr)
    end
    mut ci = Array[UInt8].filled(40_u64, 0_u8)
    abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_DESCRIPTOR_POOL_CREATE_INFO)
    abi.put_u64!(mut ci, abi.VK_OFF_PNEXT, p_next)
    abi.put_u32!(mut ci, 16, flags)
    abi.put_u32!(mut ci, 20, if max_sets == 0_u32 then 1_u32 else max_sets end)
    abi.put_u32!(mut ci, 24, pcnt)
    if pcnt > 0_u32 then abi.put_u64!(mut ci, 32, ffi.ptr_to_u64(ps_buf.as_ptr)) end
    vk_dp = match dffi.create_desc_pool_raw!(vk_dev.device_ptr, ci.as_ptr)
      when Ok(v) then v
      when Err(rc)
        log_err(contexts[ctx_idx].context_id, "vkCreateDescriptorPool(DXVK)", rc, "DescPool failed")
        return vk_res_reply(rc)
    end
  end
  _ = m_type_arrs.size
  contexts[ctx_idx].dxvk.desc_pools.put!(ph, vk_dp)
  vk_res_reply(gpu.VK_SUCCESS)
end

def dispatch_dxvk_alloc_desc_sets!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  ph = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  scnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  return vk_res_reply(slab.VK_ERROR_UNKNOWN) if scnt > 4096_u32
  mut guest_sets = Array[UInt64].with_capacity(scnt.to_u64)
  for _i in 0_u32...scnt
    guest_sets.push!(match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end)
  end
  lcnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  return vk_res_reply(slab.VK_ERROR_UNKNOWN) if lcnt != scnt
  mut sl_buf = Array[UInt8].filled(if lcnt == 0_u32 then 8_u64 else lcnt.to_u64 * 8_u64 end, 0_u8)
  for i in 0_u32...lcnt
    lh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    abi.put_u64!(mut sl_buf, i.to_int * 8, contexts[ctx_idx].dxvk.desc_set_layouts.get(lh))
  end
  vcnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  return vk_res_reply(slab.VK_ERROR_UNKNOWN) if vcnt > 4096_u32
  mut vc_buf = Array[UInt8].filled(if vcnt == 0_u32 then 4_u64 else vcnt.to_u64 * 4_u64 end, 0_u8)
  for i in 0_u32...vcnt
    abi.put_u32!(mut vc_buf, i.to_int * 4, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
  end
  vk_dp = contexts[ctx_idx].dxvk.desc_pools.get(ph)
  if vk_dev.alive? && vk_dp != 0_u64 && scnt > 0_u32
    mut var_ci = Array[UInt8].filled(32_u64, 0_u8)
    mut p_next: UInt64 = 0_u64
    if vcnt == scnt
      abi.put_u32!(mut var_ci, abi.VK_OFF_STYPE, dffi.STYPE_DESC_SET_VAR_DESC_COUNT_ALLOC)
      abi.put_u32!(mut var_ci, 16, vcnt)
      abi.put_u64!(mut var_ci, 24, ffi.ptr_to_u64(vc_buf.as_ptr))
      p_next = ffi.ptr_to_u64(var_ci.as_ptr)
    end
    mut ai = Array[UInt8].filled(40_u64, 0_u8)
    abi.put_u32!(mut ai, abi.VK_OFF_STYPE, abi.VK_STYPE_DESCRIPTOR_SET_ALLOCATE_INFO)
    abi.put_u64!(mut ai, abi.VK_OFF_PNEXT, p_next)
    abi.put_u64!(mut ai, 16, vk_dp)
    abi.put_u32!(mut ai, 24, scnt)
    abi.put_u64!(mut ai, 32, ffi.ptr_to_u64(sl_buf.as_ptr))
    vk_sets = match dffi.allocate_desc_sets_raw!(vk_dev.device_ptr, ai.as_ptr, scnt)
      when Ok(s) then s
      when Err(rc)
        log_err(contexts[ctx_idx].context_id, "vkAllocateDescriptorSets(DXVK)", rc, "alloc failed")
        return vk_res_reply(rc)
    end
    for i in 0_u64...vk_sets.size
      contexts[ctx_idx].dxvk.desc_sets.put!(guest_sets[i], vk_sets[i])
      contexts[ctx_idx].replay_table.add_desc_set!(guest_sets[i], vk_sets[i])
    end
  else
    for i in 0_u64...guest_sets.size
      contexts[ctx_idx].dxvk.desc_sets.put!(guest_sets[i], 0_u64)
    end
  end
  vk_res_reply(gpu.VK_SUCCESS)
end

def decode_desc_copies!(mut r: codec.BinReader, contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut cp_buf: Array[UInt8]) -> Result[UInt32, Int32]
  ccnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  return Err(slab.VK_ERROR_UNKNOWN) if ccnt > 16384_u32
  if ccnt > 0_u32 then cp_buf = Array[UInt8].filled(ccnt.to_u64 * 56_u64, 0_u8) end
  mut actual_c: UInt32 = 0_u32
  for _ci in 0_u32...ccnt
    ss = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    sb = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    sae = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    ds = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    db = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    dae = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    cnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    vks = contexts[ctx_idx].dxvk.desc_sets.get(ss)
    vkd = contexts[ctx_idx].dxvk.desc_sets.get(ds)
    if vks != 0_u64 && vkd != 0_u64 && cnt > 0_u32
      off = actual_c.to_int * 56
      abi.put_u32!(mut cp_buf, off, dffi.STYPE_COPY_DESCRIPTOR_SET)
      abi.put_u64!(mut cp_buf, off + 16, vks); abi.put_u32!(mut cp_buf, off + 24, sb); abi.put_u32!(mut cp_buf, off + 28, sae)
      abi.put_u64!(mut cp_buf, off + 32, vkd); abi.put_u32!(mut cp_buf, off + 40, db); abi.put_u32!(mut cp_buf, off + 44, dae)
      abi.put_u32!(mut cp_buf, off + 48, cnt)
      actual_c += 1_u32
    end
  end
  Ok(actual_c)
end

def dispatch_dxvk_update_desc_sets!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  wcnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  return vk_res_reply(slab.VK_ERROR_UNKNOWN) if wcnt > 16384_u32
  mut wr_buf = Array[UInt8].filled(if wcnt == 0_u32 then 64_u64 else wcnt.to_u64 * 64_u64 end, 0_u8)
  mut keep_imgs = Array[Array[UInt8]].with_capacity(wcnt.to_u64)
  mut keep_bufs = Array[Array[UInt8]].with_capacity(wcnt.to_u64)
  mut keep_bvs = Array[Array[UInt8]].with_capacity(wcnt.to_u64)
  mut keep_iubs = Array[Array[UInt8]].with_capacity(wcnt.to_u64)
  mut keep_iub_data = Array[Array[UInt8]].with_capacity(wcnt.to_u64)
  mut actual_w: UInt32 = 0_u32
  for _wi in 0_u32...wcnt
    dst_s = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    dst_b = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    dst_ae = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    dcnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    dty = match r.read_i32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    icnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    return vk_res_reply(slab.VK_ERROR_UNKNOWN) if icnt > 4096_u32
    mut ibuf = Array[UInt8].filled(if icnt == 0_u32 then 24_u64 else icnt.to_u64 * 24_u64 end, 0_u8)
    for ii in 0_u32...icnt
      sh_g = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
      iv_g = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
      ilay = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
      abi.put_u64!(mut ibuf, ii.to_int * 24, contexts[ctx_idx].dxvk.samplers.get(sh_g))
      abi.put_u64!(mut ibuf, ii.to_int * 24 + 8, contexts[ctx_idx].dxvk.image_views.get(iv_g))
      abi.put_u32!(mut ibuf, ii.to_int * 24 + 16, ilay.to_u32)
    end
    bcnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    return vk_res_reply(slab.VK_ERROR_UNKNOWN) if bcnt > 4096_u32
    mut bbuf = Array[UInt8].filled(if bcnt == 0_u32 then 24_u64 else bcnt.to_u64 * 24_u64 end, 0_u8)
    for bi in 0_u32...bcnt
      bh_g = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
      boff = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
      brng = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
      abi.put_u64!(mut bbuf, bi.to_int * 24, contexts[ctx_idx].replay_table.buffers.get(bh_g))
      abi.put_u64!(mut bbuf, bi.to_int * 24 + 8, boff)
      abi.put_u64!(mut bbuf, bi.to_int * 24 + 16, brng)
    end
    tcnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    return vk_res_reply(slab.VK_ERROR_UNKNOWN) if tcnt > 4096_u32
    mut tbuf = Array[UInt8].filled(if tcnt == 0_u32 then 8_u64 else tcnt.to_u64 * 8_u64 end, 0_u8)
    for ti in 0_u32...tcnt
      bvh = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
      abi.put_u64!(mut tbuf, ti.to_int * 8, contexts[ctx_idx].dxvk.buffer_views.get(bvh))
    end
    iub_bytes = match r.read_bytes_capped!(65536_u64) when Ok(b) then b when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    ascnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    return vk_res_reply(slab.VK_ERROR_UNKNOWN) if ascnt > 4096_u32
    for _ai in 0_u32...ascnt
      _ = r.read_u64!
    end
    vk_ds = contexts[ctx_idx].dxvk.desc_sets.get(dst_s)
    if vk_ds != 0_u64 && dcnt > 0_u32
      off = actual_w.to_int * 64
      mut p_next: UInt64 = 0_u64
      if iub_bytes.size > 0_u64
        mut idata = Array[UInt8].with_capacity(iub_bytes.size)
        for k in 0_u64...iub_bytes.size
          idata.push!(iub_bytes[k])
        end
        mut ici = Array[UInt8].filled(32_u64, 0_u8)
        abi.put_u32!(mut ici, abi.VK_OFF_STYPE, dffi.STYPE_WRITE_DESC_SET_INLINE_UNIFORM_BLOCK)
        abi.put_u32!(mut ici, 16, iub_bytes.size.to_u32)
        abi.put_u64!(mut ici, 24, ffi.ptr_to_u64(idata.as_ptr))
        p_next = ffi.ptr_to_u64(ici.as_ptr)
        keep_iub_data.push!(take idata); keep_iubs.push!(take ici)
      end
      abi.put_u32!(mut wr_buf, off + abi.VK_OFF_STYPE, abi.VK_STYPE_WRITE_DESCRIPTOR_SET)
      abi.put_u64!(mut wr_buf, off + abi.VK_OFF_PNEXT, p_next)
      abi.put_u64!(mut wr_buf, off + 16, vk_ds)
      abi.put_u32!(mut wr_buf, off + 24, dst_b); abi.put_u32!(mut wr_buf, off + 28, dst_ae)
      abi.put_u32!(mut wr_buf, off + 32, dcnt); abi.put_u32!(mut wr_buf, off + 36, dty.to_u32)
      if icnt > 0_u32 then abi.put_u64!(mut wr_buf, off + 40, ffi.ptr_to_u64(ibuf.as_ptr)) end
      if bcnt > 0_u32 then abi.put_u64!(mut wr_buf, off + 48, ffi.ptr_to_u64(bbuf.as_ptr)) end
      if tcnt > 0_u32 then abi.put_u64!(mut wr_buf, off + 56, ffi.ptr_to_u64(tbuf.as_ptr)) end
      actual_w += 1_u32
    end
    keep_imgs.push!(take ibuf); keep_bufs.push!(take bbuf); keep_bvs.push!(take tbuf)
  end
  mut cp_buf = Array[UInt8].filled(56_u64, 0_u8)
  actual_c = match decode_desc_copies!(mut r, contexts, ctx_idx, mut cp_buf)
    when Ok(v) then v
    when Err(rc) then return vk_res_reply(rc)
  end
  if vk_dev.alive? && (actual_w > 0_u32 || actual_c > 0_u32)
    pw = if actual_w > 0_u32 then wr_buf.as_ptr else Ffi.null end
    pc = if actual_c > 0_u32 then cp_buf.as_ptr else Ffi.null end
    dffi.update_desc_sets_raw!(vk_dev.device_ptr, actual_w, pw, actual_c, pc)
  end
  _ = keep_imgs.size; _ = keep_bufs.size; _ = keep_bvs.size; _ = keep_iubs.size; _ = keep_iub_data.size
  vk_res_reply(gpu.VK_SUCCESS)
end

def dispatch_dxvk_create_pipeline_layout!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  plh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  flags = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  scnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  return vk_res_reply(slab.VK_ERROR_UNKNOWN) if scnt > 64_u32
  mut sl_buf = Array[UInt8].filled(if scnt == 0_u32 then 8_u64 else scnt.to_u64 * 8_u64 end, 0_u8)
  for i in 0_u32...scnt
    lh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
    abi.put_u64!(mut sl_buf, i.to_int * 8, contexts[ctx_idx].dxvk.desc_set_layouts.get(lh))
  end
  pcnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  return vk_res_reply(slab.VK_ERROR_UNKNOWN) if pcnt > 64_u32
  mut pc_buf = Array[UInt8].filled(if pcnt == 0_u32 then 12_u64 else pcnt.to_u64 * 12_u64 end, 0_u8)
  for i in 0_u32...pcnt
    st = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    off = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    sz = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    abi.put_u32!(mut pc_buf, i.to_int * 12, st)
    abi.put_u32!(mut pc_buf, i.to_int * 12 + 4, off)
    abi.put_u32!(mut pc_buf, i.to_int * 12 + 8, sz)
  end
  mut vk_pl: UInt64 = 0_u64
  if vk_dev.alive?
    mut ci = Array[UInt8].filled(48_u64, 0_u8)
    abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_PIPELINE_LAYOUT_CREATE_INFO)
    abi.put_u32!(mut ci, 16, flags)
    abi.put_u32!(mut ci, 20, scnt)
    if scnt > 0_u32 then abi.put_u64!(mut ci, 24, ffi.ptr_to_u64(sl_buf.as_ptr)) end
    abi.put_u32!(mut ci, 32, pcnt)
    if pcnt > 0_u32 then abi.put_u64!(mut ci, 40, ffi.ptr_to_u64(pc_buf.as_ptr)) end
    vk_pl = match dffi.create_pipeline_layout_raw!(vk_dev.device_ptr, ci.as_ptr)
      when Ok(v) then v
      when Err(rc)
        log_err(contexts[ctx_idx].context_id, "vkCreatePipelineLayout(DXVK)", rc, "PipelineLayout failed")
        return vk_res_reply(rc)
    end
  end
  contexts[ctx_idx].dxvk.pipeline_layouts.put!(plh, vk_pl)
  contexts[ctx_idx].dxvk.layout_set_counts.put!(plh, scnt.to_u64)
  if vk_pl != 0_u64 then contexts[ctx_idx].replay_table.add_pipeline_layout!(plh, vk_pl) end
  vk_res_reply(gpu.VK_SUCCESS)
end

pub def dispatch_dxvk_desc_op!(
  opcode: UInt16,
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  payload: Bytes
) -> Option[sa.DispatchOutcome]
  if opcode == op.OP_VK_GET_DESC_SET_LAYOUT_SUPPORT
    mut w = codec.BinWriter.create; w.write_bool!(true)
    Some(sa.DispatchOutcome.ok_reply(w.to_array))
  elsif opcode == op.OP_VK_DESTROY_SHADER_MODULE
    mut r = codec.BinReader.from_bytes(payload)
    h = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    old = contexts[ctx_idx].dxvk.shaders.remove_val!(h)
    _ = contexts[ctx_idx].dxvk.shader_req_sets.remove_val!(h)
    if vk_dev.alive? && old != 0_u64 then vk_dev.destroy_shader_module!(old) end
    Some(vk_res_reply(gpu.VK_SUCCESS))
  elsif opcode == op.OP_VK_CREATE_DESC_SET_LAYOUT
    Some(dispatch_dxvk_create_dsl!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_DESC_SET_LAYOUT
    mut r = codec.BinReader.from_bytes(payload)
    h = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    old = contexts[ctx_idx].dxvk.desc_set_layouts.remove_val!(h)
    if vk_dev.alive? && old != 0_u64 then vk_dev.destroy_descriptor_set_layout!(old) end
    Some(vk_res_reply(gpu.VK_SUCCESS))
  elsif opcode == op.OP_VK_CREATE_DESC_POOL
    Some(dispatch_dxvk_create_desc_pool!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_DESC_POOL
    mut r = codec.BinReader.from_bytes(payload)
    h = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    old = contexts[ctx_idx].dxvk.desc_pools.remove_val!(h)
    if vk_dev.alive? && old != 0_u64 then vk_dev.destroy_descriptor_pool!(old) end
    Some(vk_res_reply(gpu.VK_SUCCESS))
  elsif opcode == op.OP_VK_RESET_DESC_POOL
    mut r = codec.BinReader.from_bytes(payload)
    h = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    fl = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    dp = contexts[ctx_idx].dxvk.desc_pools.get(h)
    rc = if vk_dev.alive? && dp != 0_u64 then vk_dev.wait_in_flight_submits_if_busy!; dffi.reset_desc_pool_raw!(vk_dev.device_ptr, dp, fl) else gpu.VK_SUCCESS end
    Some(vk_res_reply(rc))
  elsif opcode == op.OP_VK_ALLOCATE_DESC_SETS
    Some(dispatch_dxvk_alloc_desc_sets!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_FREE_DESC_SETS
    mut r = codec.BinReader.from_bytes(payload)
    ph = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    cnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    mut sets = Array[UInt64].new
    if cnt <= 4096_u32
      for _i in 0_u32...cnt
        sh = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
        old = contexts[ctx_idx].dxvk.desc_sets.remove_val!(sh)
        _ = contexts[ctx_idx].replay_table.desc_sets.remove_val!(sh)
        _ = contexts[ctx_idx].replay_table.desc_set_dyn_counts.remove_val!(sh)
        if old != 0_u64 then sets.push!(old) end
      end
    end
    dp = contexts[ctx_idx].dxvk.desc_pools.get(ph)
    rc = if vk_dev.alive? && dp != 0_u64 && sets.size > 0_u64 then vk_dev.wait_in_flight_submits_if_busy!; dffi.free_desc_sets_raw!(vk_dev.device_ptr, dp, sets) else gpu.VK_SUCCESS end
    Some(vk_res_reply(rc))
  elsif opcode == op.OP_VK_UPDATE_DESC_SETS
    Some(dispatch_dxvk_update_desc_sets!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_CREATE_PIPELINE_LAYOUT
    Some(dispatch_dxvk_create_pipeline_layout!(mut contexts, ctx_idx, mut vk_dev, payload))
  elsif opcode == op.OP_VK_DESTROY_PIPELINE_LAYOUT
    mut r = codec.BinReader.from_bytes(payload)
    h = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    old = contexts[ctx_idx].dxvk.pipeline_layouts.remove_val!(h)
    _ = contexts[ctx_idx].dxvk.layout_set_counts.remove_val!(h)
    _ = contexts[ctx_idx].replay_table.pipeline_layouts.remove_val!(h)
    if vk_dev.alive? && old != 0_u64 then vk_dev.destroy_pipeline_layout!(old) end
    Some(vk_res_reply(gpu.VK_SUCCESS))
  else
    None
  end
end

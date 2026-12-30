# Helios Vulkan ICD — Live Graphics & Compute Pipeline State Parsers (`#379` Extended Wire)
# Owns:    Khronos LP64 VkGraphicsPipelineCreateInfo / VkComputePipelineCreateInfo / VkSpecializationInfo extraction
# Flow:    cdylib_vk_sync_objs -> cdylib_vk_pipeline -> vk_session.encode_create_{compute,graphics}_pipeline_ext_req
# Failure: falls back cleanly to standard Vulkan 1.0 fixed-function defaults when sub-state pointers are NULL
# Debug:   HELIOS_DEBUG=gpu (verified by tests/cdylib_vk_test.dm & live helios-gpu-suite pipe/fmt/ordering)

module HeliosVkIcdCdylibPipeline

import std.os.ffi as ffi
import vk_session as vks
import vk_struct_offsets as vko

pub struct SpecConstParsed
  triples: Array[UInt32]
  data: Array[UInt8]
end

pub def read_cstr_bounded(cstr_ptr: RawPtr, max_len: Int64) -> String
  return "main" if Ffi.null?(cstr_ptr)
  mut s = String.new
  for i in 0...max_len
    b = Mem.volatile_read_u8(Ffi.ptr_add(cstr_ptr, i))
    break if b == 0_u8
    s.push_byte!(b)
  end
  if s.empty? then "main" else s end
end

pub def parse_spec_info(p_spec_u64: UInt64) -> SpecConstParsed
  mut triples = Array[UInt32].new
  mut data = Array[UInt8].new
  return SpecConstParsed.new(triples: triples, data: data) if p_spec_u64 == 0_u64
  p_spec = trusted(reason: "read VkSpecializationInfo") do ffi.u64_to_ptr(p_spec_u64) end
  cnt = Mem.volatile_read_u32(Ffi.ptr_add(p_spec, vko.VK_SPEC_INFO_OFF_MAP_COUNT))
  p_map_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_spec, vko.VK_SPEC_INFO_OFF_PMAP))
  dsz = Mem.volatile_read_u64(Ffi.ptr_add(p_spec, vko.VK_SPEC_INFO_OFF_DATA_SIZE))
  p_data_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_spec, vko.VK_SPEC_INFO_OFF_PDATA))
  safe_cnt = if cnt > 64_u32 then 64_u32 else cnt end
  if safe_cnt > 0_u32 && p_map_u64 != 0_u64
    p_map = trusted(reason: "read VkSpecializationMapEntry array") do ffi.u64_to_ptr(p_map_u64) end
    for i in 0...safe_cnt.to_i64
      ep = Ffi.ptr_add(p_map, i * vko.VK_SPEC_MAP_ENTRY_STRIDE)
      triples.push!(Mem.volatile_read_u32(Ffi.ptr_add(ep, vko.VK_SPEC_MAP_OFF_CONST_ID)))
      triples.push!(Mem.volatile_read_u32(Ffi.ptr_add(ep, vko.VK_SPEC_MAP_OFF_OFFSET)))
      triples.push!(Mem.volatile_read_u64(Ffi.ptr_add(ep, vko.VK_SPEC_MAP_OFF_SIZE)).to_u32)
    end
  end
  if dsz > 0_u64 && dsz <= 4096_u64 && p_data_u64 != 0_u64
    data.resize!(dsz.to_size)
    trusted(reason: "copy VkSpecializationInfo.pData bytes") do
      ffi.memmove!(data.as_mut_ptr, ffi.u64_to_ptr(p_data_u64), dsz)
    end
  end
  SpecConstParsed.new(triples: triples, data: data)
end

pub def encode_live_compute_pipeline_ci(ci_ptr: RawPtr, off: Int64) -> Result[Array[UInt8], String]
  sh_h = Mem.volatile_read_u64(Ffi.ptr_add(ci_ptr, off + vko.VK_COMPUTE_PIPE_CI_OFF_STAGE_MODULE))
  p_name_u64 = Mem.volatile_read_u64(Ffi.ptr_add(ci_ptr, off + vko.VK_COMPUTE_PIPE_CI_OFF_STAGE_PNAME))
  p_spec_u64 = Mem.volatile_read_u64(Ffi.ptr_add(ci_ptr, off + vko.VK_COMPUTE_PIPE_CI_OFF_STAGE_PSPEC))
  pl_h = Mem.volatile_read_u64(Ffi.ptr_add(ci_ptr, off + vko.VK_COMPUTE_PIPE_CI_OFF_LAYOUT))
  entry = if p_name_u64 != 0_u64
    read_cstr_bounded(trusted(reason: "read compute shader pName") do ffi.u64_to_ptr(p_name_u64) end, 128)
  else
    "main"
  end
  if p_spec_u64 != 0_u64
    sp = parse_spec_info(p_spec_u64)
    return vks.encode_create_compute_pipeline_ext_req(sh_h, pl_h, entry, sp.triples, sp.data.as_bytes)
  end
  vks.encode_create_compute_pipeline_req(sh_h, pl_h, entry)
end

def read_stencil_op_state!(p_st: RawPtr, mut fixed: Array[UInt32], base_idx: Int64)
  fixed[base_idx]     = Mem.volatile_read_u32(Ffi.ptr_add(p_st, vko.VK_STENCIL_OP_OFF_FAIL))
  fixed[base_idx + 1] = Mem.volatile_read_u32(Ffi.ptr_add(p_st, vko.VK_STENCIL_OP_OFF_PASS))
  fixed[base_idx + 2] = Mem.volatile_read_u32(Ffi.ptr_add(p_st, vko.VK_STENCIL_OP_OFF_DFAIL))
  fixed[base_idx + 3] = Mem.volatile_read_u32(Ffi.ptr_add(p_st, vko.VK_STENCIL_OP_OFF_CMP))
  fixed[base_idx + 4] = Mem.volatile_read_u32(Ffi.ptr_add(p_st, vko.VK_STENCIL_OP_OFF_CMASK))
  fixed[base_idx + 5] = Mem.volatile_read_u32(Ffi.ptr_add(p_st, vko.VK_STENCIL_OP_OFF_WMASK))
  fixed[base_idx + 6] = Mem.volatile_read_u32(Ffi.ptr_add(p_st, vko.VK_STENCIL_OP_OFF_REF))
end

def init_default_gfx_fixed_state -> Array[UInt32]
  mut f = Array[UInt32].filled(38_u64, 0_u32)
  f[0] = 3_u32   # topology = TRIANGLE_LIST
  f[9] = 1_u32   # depthCompareOp = LESS
  f[26] = 1_u32  # srcColorBlendFactor = ONE
  f[29] = 1_u32  # srcAlphaBlendFactor = ONE
  f[32] = 0xF_u32 # colorWriteMask = RGBA
  f[37] = 1_u32  # rasterizationSamples = 1
  f
end

def fill_gfx_raster_ds_blend!(ci_ptr: RawPtr, off: Int64, mut f: Array[UInt32])
  p_ia_u64 = Mem.volatile_read_u64(Ffi.ptr_add(ci_ptr, off + vko.VK_GFX_PIPE_CI_OFF_PIA))
  if p_ia_u64 != 0_u64
    p_ia = trusted(reason: "read VkPipelineInputAssemblyStateCreateInfo") do ffi.u64_to_ptr(p_ia_u64) end
    f[0] = Mem.volatile_read_u32(Ffi.ptr_add(p_ia, off + vko.VK_IA_OFF_TOPOLOGY))
  end
  p_rs_u64 = Mem.volatile_read_u64(Ffi.ptr_add(ci_ptr, off + vko.VK_GFX_PIPE_CI_OFF_PRASTER))
  if p_rs_u64 != 0_u64
    p_rs = trusted(reason: "read VkPipelineRasterizationStateCreateInfo") do ffi.u64_to_ptr(p_rs_u64) end
    f[1] = Mem.volatile_read_u32(Ffi.ptr_add(p_rs, off + vko.VK_RASTER_OFF_POLY_MODE))
    f[2] = Mem.volatile_read_u32(Ffi.ptr_add(p_rs, off + vko.VK_RASTER_OFF_CULL_MODE))
    f[3] = Mem.volatile_read_u32(Ffi.ptr_add(p_rs, off + vko.VK_RASTER_OFF_FRONT_FACE))
    f[4] = Mem.volatile_read_u32(Ffi.ptr_add(p_rs, off + vko.VK_RASTER_OFF_DB_ENABLE))
    f[5] = Mem.volatile_read_u32(Ffi.ptr_add(p_rs, off + vko.VK_RASTER_OFF_DB_CONST))
    f[6] = Mem.volatile_read_u32(Ffi.ptr_add(p_rs, off + vko.VK_RASTER_OFF_DB_SLOPE))
  end
  p_ms_u64 = Mem.volatile_read_u64(Ffi.ptr_add(ci_ptr, off + vko.VK_GFX_PIPE_CI_OFF_PMULTISAMPLE))
  if p_ms_u64 != 0_u64
    p_ms = trusted(reason: "read VkPipelineMultisampleStateCreateInfo") do ffi.u64_to_ptr(p_ms_u64) end
    s = Mem.volatile_read_u32(Ffi.ptr_add(p_ms, off + vko.VK_MS_OFF_SAMPLES))
    if s > 0_u32 then f[37] = s end
  end
  p_ds_u64 = Mem.volatile_read_u64(Ffi.ptr_add(ci_ptr, off + vko.VK_GFX_PIPE_CI_OFF_PDEPTH_STENCIL))
  if p_ds_u64 != 0_u64
    p_ds = trusted(reason: "read VkPipelineDepthStencilStateCreateInfo") do ffi.u64_to_ptr(p_ds_u64) end
    f[7]  = Mem.volatile_read_u32(Ffi.ptr_add(p_ds, off + vko.VK_DS_OFF_DEPTH_TEST))
    f[8]  = Mem.volatile_read_u32(Ffi.ptr_add(p_ds, off + vko.VK_DS_OFF_DEPTH_WRITE))
    f[9]  = Mem.volatile_read_u32(Ffi.ptr_add(p_ds, off + vko.VK_DS_OFF_DEPTH_CMP))
    f[10] = Mem.volatile_read_u32(Ffi.ptr_add(p_ds, off + vko.VK_DS_OFF_STENCIL_TEST))
    read_stencil_op_state!(Ffi.ptr_add(p_ds, off + vko.VK_DS_OFF_FRONT), mut f, 11)
    read_stencil_op_state!(Ffi.ptr_add(p_ds, off + vko.VK_DS_OFF_BACK), mut f, 18)
  end
  p_cb_u64 = Mem.volatile_read_u64(Ffi.ptr_add(ci_ptr, off + vko.VK_GFX_PIPE_CI_OFF_PCOLOR_BLEND))
  if p_cb_u64 != 0_u64
    p_cb = trusted(reason: "read VkPipelineColorBlendStateCreateInfo") do ffi.u64_to_ptr(p_cb_u64) end
    acnt = Mem.volatile_read_u32(Ffi.ptr_add(p_cb, off + vko.VK_BLEND_OFF_ATT_CNT))
    patt_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_cb, off + vko.VK_BLEND_OFF_PATT))
    if acnt > 0_u32 && patt_u64 != 0_u64
      pa = trusted(reason: "read first VkPipelineColorBlendAttachmentState") do ffi.u64_to_ptr(patt_u64) end
      f[25] = Mem.volatile_read_u32(Ffi.ptr_add(pa, vko.VK_BLEND_ATT_OFF_ENABLE))
      f[26] = Mem.volatile_read_u32(Ffi.ptr_add(pa, vko.VK_BLEND_ATT_OFF_SRC_COL))
      f[27] = Mem.volatile_read_u32(Ffi.ptr_add(pa, vko.VK_BLEND_ATT_OFF_DST_COL))
      f[28] = Mem.volatile_read_u32(Ffi.ptr_add(pa, vko.VK_BLEND_ATT_OFF_COL_OP))
      f[29] = Mem.volatile_read_u32(Ffi.ptr_add(pa, vko.VK_BLEND_ATT_OFF_SRC_ALP))
      f[30] = Mem.volatile_read_u32(Ffi.ptr_add(pa, vko.VK_BLEND_ATT_OFF_DST_ALP))
      f[31] = Mem.volatile_read_u32(Ffi.ptr_add(pa, vko.VK_BLEND_ATT_OFF_ALP_OP))
      f[32] = Mem.volatile_read_u32(Ffi.ptr_add(pa, vko.VK_BLEND_ATT_OFF_WRITE_MASK))
    end
    for ci in 0...4
      f[33 + ci] = Mem.volatile_read_u32(Ffi.ptr_add(p_cb, off + vko.VK_BLEND_OFF_CONSTS + ci * 4))
    end
  end
end

def read_gfx_vertex_and_dynamic!(
  ci_ptr: RawPtr, off: Int64, mut vbs: Array[UInt32], mut vas: Array[UInt32], mut dyns: Array[UInt32]
)
  p_vi_u64 = Mem.volatile_read_u64(Ffi.ptr_add(ci_ptr, off + vko.VK_GFX_PIPE_CI_OFF_PVTX_IN))
  if p_vi_u64 != 0_u64
    p_vi = trusted(reason: "read VkPipelineVertexInputStateCreateInfo") do ffi.u64_to_ptr(p_vi_u64) end
    bcnt = Mem.volatile_read_u32(Ffi.ptr_add(p_vi, off + vko.VK_VTX_IN_OFF_BIND_CNT))
    pb_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_vi, off + vko.VK_VTX_IN_OFF_PBIND))
    safe_b = if bcnt > 16_u32 then 16_u32 else bcnt end
    if safe_b > 0_u32 && pb_u64 != 0_u64
      pb = trusted(reason: "read VkVertexInputBindingDescription array") do ffi.u64_to_ptr(pb_u64) end
      for bi in 0...safe_b.to_i64
        bp = Ffi.ptr_add(pb, bi * vko.VK_VTX_BIND_STRIDE)
        vbs.push!(Mem.volatile_read_u32(Ffi.ptr_add(bp, vko.VK_VTX_BIND_OFF_BINDING)))
        vbs.push!(Mem.volatile_read_u32(Ffi.ptr_add(bp, vko.VK_VTX_BIND_OFF_STRIDE)))
        vbs.push!(Mem.volatile_read_u32(Ffi.ptr_add(bp, vko.VK_VTX_BIND_OFF_RATE)))
      end
    end
    acnt = Mem.volatile_read_u32(Ffi.ptr_add(p_vi, off + vko.VK_VTX_IN_OFF_ATTR_CNT))
    pa_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_vi, off + vko.VK_VTX_IN_OFF_PATTR))
    safe_a = if acnt > 32_u32 then 32_u32 else acnt end
    if safe_a > 0_u32 && pa_u64 != 0_u64
      pa = trusted(reason: "read VkVertexInputAttributeDescription array") do ffi.u64_to_ptr(pa_u64) end
      for ai in 0...safe_a.to_i64
        ap = Ffi.ptr_add(pa, ai * vko.VK_VTX_ATTR_STRIDE)
        vas.push!(Mem.volatile_read_u32(Ffi.ptr_add(ap, vko.VK_VTX_ATTR_OFF_LOC)))
        vas.push!(Mem.volatile_read_u32(Ffi.ptr_add(ap, vko.VK_VTX_ATTR_OFF_BINDING)))
        vas.push!(Mem.volatile_read_u32(Ffi.ptr_add(ap, vko.VK_VTX_ATTR_OFF_FMT)))
        vas.push!(Mem.volatile_read_u32(Ffi.ptr_add(ap, vko.VK_VTX_ATTR_OFF_OFFSET)))
      end
    end
  end
  p_dn_u64 = Mem.volatile_read_u64(Ffi.ptr_add(ci_ptr, off + vko.VK_GFX_PIPE_CI_OFF_PDYNAMIC))
  if p_dn_u64 != 0_u64
    p_dn = trusted(reason: "read VkPipelineDynamicStateCreateInfo") do ffi.u64_to_ptr(p_dn_u64) end
    dcnt = Mem.volatile_read_u32(Ffi.ptr_add(p_dn, off + vko.VK_DYN_OFF_CNT))
    pd_u64 = Mem.volatile_read_u64(Ffi.ptr_add(p_dn, off + vko.VK_DYN_OFF_PSTATES))
    safe_d = if dcnt > 32_u32 then 32_u32 else dcnt end
    if safe_d > 0_u32 && pd_u64 != 0_u64
      pd = trusted(reason: "read VkDynamicState array") do ffi.u64_to_ptr(pd_u64) end
      for di in 0...safe_d.to_i64
        dyns.push!(Mem.volatile_read_u32(Ffi.ptr_add(pd, di * 4)))
      end
    end
  end
end

pub def encode_live_graphics_pipeline_ci(ci_ptr: RawPtr, off: Int64) -> Option[Array[UInt8]]
  scnt = Mem.volatile_read_u32(Ffi.ptr_add(ci_ptr, off + vko.VK_GFX_PIPE_CI_OFF_STAGE_COUNT))
  p_st_u64 = Mem.volatile_read_u64(Ffi.ptr_add(ci_ptr, off + vko.VK_GFX_PIPE_CI_OFF_PSTAGES))
  pl_h = Mem.volatile_read_u64(Ffi.ptr_add(ci_ptr, off + vko.VK_GFX_PIPE_CI_OFF_LAYOUT))
  rp_h = Mem.volatile_read_u64(Ffi.ptr_add(ci_ptr, off + vko.VK_GFX_PIPE_CI_OFF_RP))
  mut vs_h: UInt64 = 0_u64
  mut fs_h: UInt64 = 0_u64
  mut entry = "main".to_string
  mut spec_ptr: UInt64 = 0_u64
  if scnt > 0_u32 && p_st_u64 != 0_u64
    p_st = trusted(reason: "read VkGraphicsPipelineCreateInfo.pStages") do ffi.u64_to_ptr(p_st_u64) end
    safe_sc = if scnt > 8_u32 then 8_u32 else scnt end
    for si in 0...safe_sc.to_i64
      sp = Ffi.ptr_add(p_st, si * vko.VK_SHADER_STAGE_CI_STRIDE)
      stage_bit = Mem.volatile_read_u32(Ffi.ptr_add(sp, vko.VK_SHADER_STAGE_CI_OFF_STAGE))
      mod_h = Mem.volatile_read_u64(Ffi.ptr_add(sp, vko.VK_SHADER_STAGE_CI_OFF_MODULE))
      p_sp = Mem.volatile_read_u64(Ffi.ptr_add(sp, vko.VK_SHADER_STAGE_CI_OFF_PSPEC))
      if p_sp != 0_u64 && spec_ptr == 0_u64 then spec_ptr = p_sp end
      if stage_bit == 1_u32
        vs_h = mod_h
        pn = Mem.volatile_read_u64(Ffi.ptr_add(sp, vko.VK_SHADER_STAGE_CI_OFF_PNAME))
        if pn != 0_u64
          entry = read_cstr_bounded(trusted(reason: "read VS pName") do ffi.u64_to_ptr(pn) end, 128)
        end
      elsif stage_bit == 16_u32
        fs_h = mod_h
      end
    end
  end
  return None if vs_h == 0_u64 || pl_h == 0_u64 || rp_h == 0_u64
  mut fixed = init_default_gfx_fixed_state
  fill_gfx_raster_ds_blend!(ci_ptr, off, mut fixed)
  mut vbs = Array[UInt32].new
  mut vas = Array[UInt32].new
  mut dyns = Array[UInt32].new
  read_gfx_vertex_and_dynamic!(ci_ptr, off, mut vbs, mut vas, mut dyns)
  sp_parsed = parse_spec_info(spec_ptr)
  match vks.encode_create_graphics_pipeline_ext_req(vs_h, fs_h, pl_h, rp_h, entry, fixed, vbs, vas, dyns, sp_parsed.triples, sp_parsed.data.as_bytes)
    when Ok(req) then Some(req)
    when Err(_)  then None
  end
end

# Helios Host — DXVK 2.6+ Full Graphics Pipeline Decoder & Vulkan 1.3 Builder
# Owns:    CreateGraphicsPipelinesReq decoding + full LP64 VkGraphicsPipelineCreateInfo with dynamic rendering & extensions
# Flow:    vk_dxvk_pipe -> vk_dxvk_gfx_pipe.dispatch_dxvk_create_graphics_pipelines! -> vk_dxvk_ffi
# Failure: returns canonical VkResultResp (4B); keeps every helper <= 100 non-blank LOC
# Debug:   supports multi-stage shaders, specialization, vertex divisors, tessellation, depth clip, line state, dynamic rendering

module HeliosHostVkDxvkGfxPipe

import std.os.ffi as ffi
import helios_proto.codec as codec
import helios_proto.debug_trace as dt
import gpu_backend as gpu
import slab as slab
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

def make_cstr_bytes(s: StrView) -> Array[UInt8]
  eff = if s.size == 0 then "main" else s end
  mut out = Array[UInt8].with_capacity(eff.size.to_u64 + 1_u64)
  for i in 0...eff.size
    out.push!(eff.byte_at(i))
  end
  out.push!(0_u8)
  out
end

def write_stencil_op_state!(mut r: codec.BinReader, mut ds_ci: Array[UInt8], off: Int64)
  for k in 0...7
    abi.put_u32!(mut ds_ci, off + k * 4, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
  end
end

struct ParsedGfxStages
  count: UInt32
  max_req_sets: UInt64
  buf: Array[UInt8]
  keep: Array[Array[UInt8]]
  ok: Bool
end

def decode_gfx_stages!(mut r: codec.BinReader, contexts: Array[res.VmContextEntry], ctx_idx: UInt64, vk_dev_alive: Bool) -> ParsedGfxStages
  scnt = match r.read_u32! when Ok(v) then v when Err(_) then return ParsedGfxStages.new(count: 0_u32, max_req_sets: 0_u64, buf: Array[UInt8].new, keep: Array[Array[UInt8]].new, ok: false) end
  if scnt == 0_u32 || scnt > 16_u32 then return ParsedGfxStages.new(count: 0_u32, max_req_sets: 0_u64, buf: Array[UInt8].new, keep: Array[Array[UInt8]].new, ok: false) end
  mut buf = Array[UInt8].filled(scnt.to_u64 * 48_u64, 0_u8)
  mut keep = Array[Array[UInt8]].new
  mut max_req_sets: UInt64 = 0_u64
  for i in 0_u32...scnt
    sflags = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    stage = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    mod_h = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    ename = match r.read_str_capped!(256_u64) when Ok(v) then v when Err(_) then "main" end
    mcnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    if mcnt > 4096_u32 then return ParsedGfxStages.new(count: 0_u32, max_req_sets: 0_u64, buf: take buf, keep: take keep, ok: false) end
    mut smap = Array[UInt8].filled(if mcnt == 0_u32 then 16_u64 else mcnt.to_u64 * 16_u64 end, 0_u8)
    for mi in 0_u32...mcnt
      cid = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
      off = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
      sz = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
      abi.put_u32!(mut smap, mi.to_int * 16, cid)
      abi.put_u32!(mut smap, mi.to_int * 16 + 4, off)
      abi.put_u64!(mut smap, mi.to_int * 16 + 8, sz.to_u64)
    end
    sdata_b = match r.read_bytes_capped!(65536_u64) when Ok(b) then b when Err(_) then return ParsedGfxStages.new(count: 0_u32, max_req_sets: 0_u64, buf: take buf, keep: take keep, ok: false) end
    req_sg = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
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
    mut pnext: UInt64 = 0_u64
    if req_sg != 0_u32
      mut sg_ci = Array[UInt8].filled(24_u64, 0_u8)
      abi.put_u32!(mut sg_ci, abi.VK_OFF_STYPE, dffi.STYPE_PIPELINE_SHADER_STAGE_REQ_SUBGROUP_SIZE)
      abi.put_u32!(mut sg_ci, 16, req_sg)
      pnext = ffi.ptr_to_u64(sg_ci.as_ptr)
      keep.push!(take sg_ci)
    end
    vk_mod = contexts[ctx_idx].dxvk.shaders.get(mod_h)
    if vk_dev_alive && vk_mod == 0_u64
      dt.log_error_line(dt.format_vk_error("helios-host/dxvk-gfx", contexts[ctx_idx].context_id, "vkCreateGraphicsPipelines(DXVK)", slab.VK_ERROR_UNKNOWN, "null shader module handle rejected"))
      return ParsedGfxStages.new(count: 0_u32, max_req_sets: 0_u64, buf: take buf, keep: take keep, ok: false)
    end
    req_s = contexts[ctx_idx].dxvk.shader_req_sets.get(mod_h)
    if req_s > max_req_sets then max_req_sets = req_s end
    so = i.to_int * 48
    abi.put_u32!(mut buf, so, abi.VK_STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
    abi.put_u64!(mut buf, so + 8, pnext)
    abi.put_u32!(mut buf, so + 16, sflags)
    abi.put_u32!(mut buf, so + 20, stage)
    abi.put_u64!(mut buf, so + 24, vk_mod)
    abi.put_u64!(mut buf, so + 32, ffi.ptr_to_u64(name_z.as_ptr))
    if has_spec then abi.put_u64!(mut buf, so + 40, ffi.ptr_to_u64(spec_info.as_ptr)) end
    keep.push!(take name_z); keep.push!(take smap); keep.push!(take sdata); keep.push!(take spec_info)
  end
  ParsedGfxStages.new(count: scnt, max_req_sets: max_req_sets, buf: take buf, keep: take keep, ok: true)
end

struct ParsedGfxTail
  layout_h: UInt64
  rp_h: UInt64
  subpass: UInt32
  view_mask: UInt32
  color_fmts: Array[Int32]
  depth_fmt: Int32
  stencil_fmt: Int32
  divisors: Array[UInt8]
  div_cnt: UInt32
  has_dclip: Bool
  dclip_en: Bool
  has_tdom: Bool
  tdom: Int32
  has_rstream: Bool
  rstream: UInt32
  neg_one: Bool
  has_prov: Bool
  prov_mode: Int32
  has_line: Bool
  line_mode: Int32
  stip_en: Bool
  stip_fac: UInt32
  stip_pat: UInt16
  cw_enables: Array[UInt32]
  has_tess: Bool
  has_vi: Bool
  has_ia: Bool
  has_cons_rast: Bool
  cons_rast_mode: Int32
  cons_overest_bits: UInt32
end

def decode_gfx_tail!(mut r: codec.BinReader) -> Result[ParsedGfxTail, String]
  layout_h = match r.read_u64! when Ok(v) then v when Err(_) then return Err("layout") end
  rp_h = match r.read_u64! when Ok(v) then v when Err(_) then return Err("rp") end
  subpass = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  view_mask = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  cfcnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  return Err("cfcnt") if cfcnt > 32_u32
  mut cfmts = Array[Int32].with_capacity(cfcnt.to_u64)
  for _i in 0_u32...cfcnt
    cfmts.push!(match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end)
  end
  dfmt = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  sfmt = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  dcnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  return Err("dcnt") if dcnt > 64_u32
  mut divs = Array[UInt8].filled(if dcnt == 0_u32 then 8_u64 else dcnt.to_u64 * 8_u64 end, 0_u8)
  for i in 0_u32...dcnt
    abi.put_u32!(mut divs, i.to_int * 8, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
    abi.put_u32!(mut divs, i.to_int * 8 + 4, match r.read_u32! when Ok(v) then v when Err(_) then 1_u32 end)
  end
  has_dclip = match r.read_bool! when Ok(v) then v when Err(_) then false end
  dclip_en = match r.read_bool! when Ok(v) then v when Err(_) then false end
  has_tdom = match r.read_bool! when Ok(v) then v when Err(_) then false end
  tdom = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  has_rstream = match r.read_bool! when Ok(v) then v when Err(_) then false end
  rstream = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  neg_one = match r.read_bool! when Ok(v) then v when Err(_) then false end
  has_prov = match r.read_bool! when Ok(v) then v when Err(_) then false end
  prov_mode = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  has_line = match r.read_bool! when Ok(v) then v when Err(_) then false end
  line_mode = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  stip_en = match r.read_bool! when Ok(v) then v when Err(_) then false end
  stip_fac = match r.read_u32! when Ok(v) then v when Err(_) then 1_u32 end
  stip_pat = match r.read_u16! when Ok(v) then v when Err(_) then 0_u16 end
  cwcnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  return Err("cwcnt") if cwcnt > 32_u32
  mut cws = Array[UInt32].with_capacity(cwcnt.to_u64)
  for _i in 0_u32...cwcnt
    cws.push!(match r.read_u32! when Ok(v) then v when Err(_) then 1_u32 end)
  end
  has_tess = match r.read_bool! when Ok(v) then v when Err(_) then false end
  _flags2 = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
  has_vi = match r.read_bool! when Ok(v) then v when Err(_) then true end
  has_ia = match r.read_bool! when Ok(v) then v when Err(_) then true end
  # Trailing optional conservative rast / FSR / dynamic rendering local read fields (HOST-08).
  has_cons_rast = match r.read_bool! when Ok(v) then v when Err(_) then false end
  cons_rast_mode = match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end
  cons_overest_bits = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  _ = r.read_bool!; _ = r.read_u32!; _ = r.read_u32!; _ = r.read_i32!; _ = r.read_i32!
  _ = r.read_bool!
  rl_cnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  return Err("rl_cnt") if rl_cnt > 64_u32
  for _i in 0_u32...rl_cnt
    _ = r.read_u32!
  end
  _ = r.read_bool!
  ri_cnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  return Err("ri_cnt") if ri_cnt > 64_u32
  for _i in 0_u32...ri_cnt
    _ = r.read_u32!
  end
  if match r.read_bool! when Ok(v) then v when Err(_) then false end then _ = r.read_u32! end
  if match r.read_bool! when Ok(v) then v when Err(_) then false end then _ = r.read_u32! end
  Ok(ParsedGfxTail.new(
    layout_h: layout_h, rp_h: rp_h, subpass: subpass, view_mask: view_mask,
    color_fmts: take cfmts, depth_fmt: dfmt, stencil_fmt: sfmt, divisors: take divs, div_cnt: dcnt,
    has_dclip: has_dclip, dclip_en: dclip_en, has_tdom: has_tdom, tdom: tdom,
    has_rstream: has_rstream, rstream: rstream, neg_one: neg_one, has_prov: has_prov, prov_mode: prov_mode,
    has_line: has_line, line_mode: line_mode, stip_en: stip_en, stip_fac: stip_fac, stip_pat: stip_pat,
    cw_enables: take cws, has_tess: has_tess, has_vi: has_vi, has_ia: has_ia,
    has_cons_rast: has_cons_rast, cons_rast_mode: cons_rast_mode, cons_overest_bits: cons_overest_bits
  ))
end

struct ParsedGfxStates
  vbcnt: UInt32
  vb_buf: Array[UInt8]
  vacnt: UInt32
  va_buf: Array[UInt8]
  topo: Int32
  prim_rest: Bool
  patch_cp: UInt32
  vpcnt: UInt32
  vp_buf: Array[UInt8]
  sccnt: UInt32
  sc_buf: Array[UInt8]
  vp_total: UInt32
  sc_total: UInt32
  rast: Array[UInt8]
  ms: Array[UInt8]
  sm_buf: Array[UInt8]
  ds: Array[UInt8]
  cb: Array[UInt8]
  cba_buf: Array[UInt8]
  dyncnt: UInt32
  dyn_buf: Array[UInt8]
end

def decode_gfx_fixed_states!(mut r: codec.BinReader) -> Result[ParsedGfxStates, String]
  vbcnt = match r.read_u32! when Ok(v) then v when Err(_) then return Err("vbcnt") end
  return Err("vbcnt") if vbcnt > 64_u32
  mut vb_buf = Array[UInt8].filled(if vbcnt == 0_u32 then 12_u64 else vbcnt.to_u64 * 12_u64 end, 0_u8)
  for i in 0_u32...vbcnt
    abi.put_u32!(mut vb_buf, i.to_int * 12, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
    abi.put_u32!(mut vb_buf, i.to_int * 12 + 4, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
    abi.put_u32!(mut vb_buf, i.to_int * 12 + 8, (match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end).to_u32)
  end
  vacnt = match r.read_u32! when Ok(v) then v when Err(_) then return Err("vacnt") end
  return Err("vacnt") if vacnt > 128_u32
  mut va_buf = Array[UInt8].filled(if vacnt == 0_u32 then 16_u64 else vacnt.to_u64 * 16_u64 end, 0_u8)
  for i in 0_u32...vacnt
    abi.put_u32!(mut va_buf, i.to_int * 16, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
    abi.put_u32!(mut va_buf, i.to_int * 16 + 4, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
    abi.put_u32!(mut va_buf, i.to_int * 16 + 8, (match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end).to_u32)
    abi.put_u32!(mut va_buf, i.to_int * 16 + 12, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
  end
  topo = match r.read_i32! when Ok(v) then v when Err(_) then 3_i32 end
  prim_rest = match r.read_bool! when Ok(v) then v when Err(_) then false end
  patch_cp = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  vpcnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  return Err("vpcnt") if vpcnt > 32_u32
  mut vp_buf = Array[UInt8].filled(if vpcnt == 0_u32 then 24_u64 else vpcnt.to_u64 * 24_u64 end, 0_u8)
  for i in 0_u32...vpcnt
    for k in 0...6
      abi.put_u32!(mut vp_buf, i.to_int * 24 + k * 4, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
    end
  end
  sccnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  return Err("sccnt") if sccnt > 32_u32
  mut sc_buf = Array[UInt8].filled(if sccnt == 0_u32 then 16_u64 else sccnt.to_u64 * 16_u64 end, 0_u8)
  for i in 0_u32...sccnt
    for k in 0...4
      abi.put_u32!(mut sc_buf, i.to_int * 16 + k * 4, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
    end
  end
  vp_total = match r.read_u32! when Ok(v) then v when Err(_) then vpcnt end
  sc_total = match r.read_u32! when Ok(v) then v when Err(_) then sccnt end
  mut rast = Array[UInt8].filled(64_u64, 0_u8)
  abi.put_u32!(mut rast, 0, abi.VK_STYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO)
  abi.put_u32!(mut rast, 20, if match r.read_bool! when Ok(v) then v when Err(_) then false end then 1_u32 else 0_u32 end)
  abi.put_u32!(mut rast, 24, if match r.read_bool! when Ok(v) then v when Err(_) then false end then 1_u32 else 0_u32 end)
  abi.put_u32!(mut rast, 28, (match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end).to_u32)
  abi.put_u32!(mut rast, 32, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
  abi.put_u32!(mut rast, 36, (match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end).to_u32)
  abi.put_u32!(mut rast, 40, if match r.read_bool! when Ok(v) then v when Err(_) then false end then 1_u32 else 0_u32 end)
  abi.put_u32!(mut rast, 44, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
  abi.put_u32!(mut rast, 48, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
  abi.put_u32!(mut rast, 52, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
  lw = match r.read_u32! when Ok(v) then v when Err(_) then abi.F32_ONE_BITS end
  abi.put_u32!(mut rast, 56, if lw == 0_u32 then abi.F32_ONE_BITS else lw end)
  (ms, sm_buf, ds, cb, cba_buf, dyncnt, dyn_buf) = match decode_gfx_ms_ds_cb!(mut r) when Ok(x) then x when Err(e) then return Err(e) end
  Ok(ParsedGfxStates.new(
    vbcnt: vbcnt, vb_buf: take vb_buf, vacnt: vacnt, va_buf: take va_buf, topo: topo, prim_rest: prim_rest,
    patch_cp: patch_cp, vpcnt: vpcnt, vp_buf: take vp_buf, sccnt: sccnt, sc_buf: take sc_buf, vp_total: vp_total,
    sc_total: sc_total, rast: take rast, ms: take ms, sm_buf: take sm_buf, ds: take ds, cb: take cb,
    cba_buf: take cba_buf, dyncnt: dyncnt, dyn_buf: take dyn_buf
  ))
end

def decode_gfx_ms_ds_cb!(mut r: codec.BinReader) -> Result[(Array[UInt8], Array[UInt8], Array[UInt8], Array[UInt8], Array[UInt8], UInt32, Array[UInt8]), String]
  mut ms = Array[UInt8].filled(48_u64, 0_u8)
  abi.put_u32!(mut ms, 0, abi.VK_STYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO)
  rs = match r.read_u32! when Ok(v) then v when Err(_) then 1_u32 end
  abi.put_u32!(mut ms, 20, if rs == 0_u32 then 1_u32 else rs end)
  abi.put_u32!(mut ms, 24, if match r.read_bool! when Ok(v) then v when Err(_) then false end then 1_u32 else 0_u32 end)
  abi.put_u32!(mut ms, 28, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
  smcnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  return Err("smcnt") if smcnt > 8_u32
  mut sm_buf = Array[UInt8].filled(if smcnt == 0_u32 then 4_u64 else smcnt.to_u64 * 4_u64 end, 0_u8)
  for i in 0_u32...smcnt
    abi.put_u32!(mut sm_buf, i.to_int * 4, match r.read_u32! when Ok(v) then v when Err(_) then 0xFFFF_FFFF_u32 end)
  end
  if smcnt > 0_u32 then abi.put_u64!(mut ms, 32, ffi.ptr_to_u64(sm_buf.as_ptr)) end
  abi.put_u32!(mut ms, 40, if match r.read_bool! when Ok(v) then v when Err(_) then false end then 1_u32 else 0_u32 end)
  abi.put_u32!(mut ms, 44, if match r.read_bool! when Ok(v) then v when Err(_) then false end then 1_u32 else 0_u32 end)
  mut ds = Array[UInt8].filled(104_u64, 0_u8)
  abi.put_u32!(mut ds, 0, abi.VK_STYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO)
  abi.put_u32!(mut ds, 20, if match r.read_bool! when Ok(v) then v when Err(_) then false end then 1_u32 else 0_u32 end)
  abi.put_u32!(mut ds, 24, if match r.read_bool! when Ok(v) then v when Err(_) then false end then 1_u32 else 0_u32 end)
  abi.put_u32!(mut ds, 28, (match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end).to_u32)
  abi.put_u32!(mut ds, 32, if match r.read_bool! when Ok(v) then v when Err(_) then false end then 1_u32 else 0_u32 end)
  abi.put_u32!(mut ds, 36, if match r.read_bool! when Ok(v) then v when Err(_) then false end then 1_u32 else 0_u32 end)
  write_stencil_op_state!(mut r, mut ds, 40)
  write_stencil_op_state!(mut r, mut ds, 68)
  abi.put_u32!(mut ds, 96, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
  abi.put_u32!(mut ds, 100, match r.read_u32! when Ok(v) then v when Err(_) then abi.F32_ONE_BITS end)
  mut cb = Array[UInt8].filled(56_u64, 0_u8)
  abi.put_u32!(mut cb, 0, abi.VK_STYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO)
  abi.put_u32!(mut cb, 20, if match r.read_bool! when Ok(v) then v when Err(_) then false end then 1_u32 else 0_u32 end)
  abi.put_u32!(mut cb, 24, (match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end).to_u32)
  cbcnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  return Err("cbcnt") if cbcnt > 32_u32
  mut cba_buf = Array[UInt8].filled(if cbcnt == 0_u32 then 32_u64 else cbcnt.to_u64 * 32_u64 end, 0_u8)
  for i in 0_u32...cbcnt
    off = i.to_int * 32
    abi.put_u32!(mut cba_buf, off, if match r.read_bool! when Ok(v) then v when Err(_) then false end then 1_u32 else 0_u32 end)
    for k in 1...8
      abi.put_u32!(mut cba_buf, off + k * 4, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
    end
  end
  abi.put_u32!(mut cb, 28, cbcnt)
  if cbcnt > 0_u32 then abi.put_u64!(mut cb, 32, ffi.ptr_to_u64(cba_buf.as_ptr)) end
  for k in 0...4
    abi.put_u32!(mut cb, 40 + k * 4, match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end)
  end
  dyncnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
  return Err("dyncnt") if dyncnt > 64_u32
  mut dyn_buf = Array[UInt8].filled(if dyncnt == 0_u32 then 4_u64 else dyncnt.to_u64 * 4_u64 end, 0_u8)
  for i in 0_u32...dyncnt
    abi.put_u32!(mut dyn_buf, i.to_int * 4, (match r.read_i32! when Ok(v) then v when Err(_) then 0_i32 end).to_u32)
  end
  Ok((take ms, take sm_buf, take ds, take cb, take cba_buf, dyncnt, take dyn_buf))
end

def build_rast_and_cb_pnext!(tail: ParsedGfxTail, mut st: ParsedGfxStates, mut keep: Array[Array[UInt8]])
  mut rast_pnext: UInt64 = 0_u64
  if tail.has_dclip
    mut dclip_ci = Array[UInt8].filled(24_u64, 0_u8)
    abi.put_u32!(mut dclip_ci, 0, dffi.STYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_EXT)
    abi.put_u32!(mut dclip_ci, 20, if tail.dclip_en then 1_u32 else 0_u32 end)
    rast_pnext = ffi.ptr_to_u64(dclip_ci.as_ptr)
    keep.push!(take dclip_ci)
  end
  if tail.has_prov
    mut prov_ci = Array[UInt8].filled(24_u64, 0_u8)
    abi.put_u32!(mut prov_ci, 0, dffi.STYPE_PIPELINE_RAST_PROVOKING_VERTEX_EXT)
    abi.put_u64!(mut prov_ci, 8, rast_pnext)
    abi.put_u32!(mut prov_ci, 16, tail.prov_mode.to_u32)
    rast_pnext = ffi.ptr_to_u64(prov_ci.as_ptr)
    keep.push!(take prov_ci)
  end
  if tail.has_line
    mut line_ci = Array[UInt8].filled(32_u64, 0_u8)
    abi.put_u32!(mut line_ci, 0, dffi.STYPE_PIPELINE_RAST_LINE_STATE_KHR)
    abi.put_u64!(mut line_ci, 8, rast_pnext)
    abi.put_u32!(mut line_ci, 16, tail.line_mode.to_u32)
    abi.put_u32!(mut line_ci, 20, if tail.stip_en then 1_u32 else 0_u32 end)
    abi.put_u32!(mut line_ci, 24, tail.stip_fac)
    line_ci[28] = (tail.stip_pat & 0xFF_u16).to_u8
    line_ci[29] = ((tail.stip_pat >> 8_u16) & 0xFF_u16).to_u8
    rast_pnext = ffi.ptr_to_u64(line_ci.as_ptr)
    keep.push!(take line_ci)
  end
  if tail.has_rstream
    mut rs_ci = Array[UInt8].filled(24_u64, 0_u8)
    abi.put_u32!(mut rs_ci, 0, dffi.STYPE_PIPELINE_RAST_STATE_STREAM_EXT)
    abi.put_u64!(mut rs_ci, 8, rast_pnext)
    abi.put_u32!(mut rs_ci, 20, tail.rstream)
    rast_pnext = ffi.ptr_to_u64(rs_ci.as_ptr)
    keep.push!(take rs_ci)
  end
  if tail.has_cons_rast
    mut cr_ci = Array[UInt8].filled(32_u64, 0_u8)
    abi.put_u32!(mut cr_ci, 0, dffi.STYPE_PIPELINE_RAST_CONSERVATIVE_STATE_EXT)
    abi.put_u64!(mut cr_ci, 8, rast_pnext)
    abi.put_u32!(mut cr_ci, 20, tail.cons_rast_mode.to_u32)
    abi.put_u32!(mut cr_ci, 24, tail.cons_overest_bits)
    rast_pnext = ffi.ptr_to_u64(cr_ci.as_ptr)
    keep.push!(take cr_ci)
  end
  abi.put_u64!(mut st.rast, 8, rast_pnext)
  if tail.cw_enables.size > 0_u64
    mut cw_buf = Array[UInt8].filled(tail.cw_enables.size * 4_u64, 0_u8)
    for ci_i in 0_u64...tail.cw_enables.size
      abi.put_u32!(mut cw_buf, ci_i.to_int * 4, tail.cw_enables[ci_i])
    end
    mut cw_ci = Array[UInt8].filled(32_u64, 0_u8)
    abi.put_u32!(mut cw_ci, 0, dffi.STYPE_PIPELINE_COLOR_WRITE_CREATE_INFO_EXT)
    abi.put_u32!(mut cw_ci, 16, tail.cw_enables.size.to_u32)
    abi.put_u64!(mut cw_ci, 24, ffi.ptr_to_u64(cw_buf.as_ptr))
    abi.put_u64!(mut st.cb, 8, ffi.ptr_to_u64(cw_ci.as_ptr))
    keep.push!(take cw_buf); keep.push!(take cw_ci)
  end
end

def create_gfx_pipe_vk!(
  dev_ptr: RawPtr,
  ctx_id: UInt64,
  vk_cache: UInt64,
  vk_pl: UInt64,
  vk_rp: UInt64,
  pflags: UInt32,
  stages: ParsedGfxStages,
  mut st: ParsedGfxStates,
  tail: ParsedGfxTail
) -> Result[UInt64, Int32]
  return Err(slab.VK_ERROR_UNKNOWN) if stages.count == 0_u32 || vk_pl == 0_u64
  mut keep = Array[Array[UInt8]].new
  mut vi = Array[UInt8].filled(48_u64, 0_u8)
  abi.put_u32!(mut vi, 0, abi.VK_STYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO)
  if tail.div_cnt > 0_u32
    mut div_ci = Array[UInt8].filled(32_u64, 0_u8)
    abi.put_u32!(mut div_ci, 0, dffi.STYPE_PIPELINE_VERTEX_INPUT_DIVISOR_KHR)
    abi.put_u32!(mut div_ci, 16, tail.div_cnt)
    abi.put_u64!(mut div_ci, 24, ffi.ptr_to_u64(tail.divisors.as_ptr))
    abi.put_u64!(mut vi, 8, ffi.ptr_to_u64(div_ci.as_ptr))
    keep.push!(take div_ci)
  end
  abi.put_u32!(mut vi, 20, st.vbcnt); if st.vbcnt > 0_u32 then abi.put_u64!(mut vi, 24, ffi.ptr_to_u64(st.vb_buf.as_ptr)) end
  abi.put_u32!(mut vi, 32, st.vacnt); if st.vacnt > 0_u32 then abi.put_u64!(mut vi, 40, ffi.ptr_to_u64(st.va_buf.as_ptr)) end
  mut ia = Array[UInt8].filled(32_u64, 0_u8)
  abi.put_u32!(mut ia, 0, abi.VK_STYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO)
  abi.put_u32!(mut ia, 20, st.topo.to_u32); abi.put_u32!(mut ia, 24, if st.prim_rest then 1_u32 else 0_u32 end)
  mut tess = Array[UInt8].filled(24_u64, 0_u8)
  if tail.has_tess
    abi.put_u32!(mut tess, 0, dffi.STYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO)
    abi.put_u32!(mut tess, 20, if st.patch_cp == 0_u32 then 1_u32 else st.patch_cp end)
    if tail.has_tdom
      mut tdom_ci = Array[UInt8].filled(24_u64, 0_u8)
      abi.put_u32!(mut tdom_ci, 0, dffi.STYPE_PIPELINE_TESSELLATION_DOMAIN_ORIGIN)
      abi.put_u32!(mut tdom_ci, 16, tail.tdom.to_u32)
      abi.put_u64!(mut tess, 8, ffi.ptr_to_u64(tdom_ci.as_ptr))
      keep.push!(take tdom_ci)
    end
  end
  mut vp_ci = Array[UInt8].filled(48_u64, 0_u8)
  abi.put_u32!(mut vp_ci, 0, abi.VK_STYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO)
  if tail.neg_one
    mut dcc_ci = Array[UInt8].filled(24_u64, 0_u8)
    abi.put_u32!(mut dcc_ci, 0, dffi.STYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_EXT)
    abi.put_u32!(mut dcc_ci, 16, 1_u32)
    abi.put_u64!(mut vp_ci, 8, ffi.ptr_to_u64(dcc_ci.as_ptr))
    keep.push!(take dcc_ci)
  end
  abi.put_u32!(mut vp_ci, 20, st.vp_total); if st.vpcnt > 0_u32 then abi.put_u64!(mut vp_ci, 24, ffi.ptr_to_u64(st.vp_buf.as_ptr)) end
  abi.put_u32!(mut vp_ci, 32, st.sc_total); if st.sccnt > 0_u32 then abi.put_u64!(mut vp_ci, 40, ffi.ptr_to_u64(st.sc_buf.as_ptr)) end
  build_rast_and_cb_pnext!(tail, mut st, mut keep)
  mut dyn_ci = Array[UInt8].filled(32_u64, 0_u8)
  abi.put_u32!(mut dyn_ci, 0, abi.VK_STYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO)
  abi.put_u32!(mut dyn_ci, 20, st.dyncnt); if st.dyncnt > 0_u32 then abi.put_u64!(mut dyn_ci, 24, ffi.ptr_to_u64(st.dyn_buf.as_ptr)) end
  mut gp_pnext: UInt64 = 0_u64
  if vk_rp == 0_u64
    mut cfmt_buf = Array[UInt8].filled(if tail.color_fmts.size == 0_u64 then 4_u64 else tail.color_fmts.size * 4_u64 end, 0_u8)
    for fi in 0_u64...tail.color_fmts.size
      abi.put_u32!(mut cfmt_buf, fi.to_int * 4, tail.color_fmts[fi].to_u32)
    end
    mut ren_ci = Array[UInt8].filled(40_u64, 0_u8)
    abi.put_u32!(mut ren_ci, 0, dffi.STYPE_PIPELINE_RENDERING_CREATE_INFO)
    abi.put_u32!(mut ren_ci, 16, tail.view_mask); abi.put_u32!(mut ren_ci, 20, tail.color_fmts.size.to_u32)
    if tail.color_fmts.size > 0_u64 then abi.put_u64!(mut ren_ci, 24, ffi.ptr_to_u64(cfmt_buf.as_ptr)) end
    abi.put_u32!(mut ren_ci, 32, tail.depth_fmt.to_u32); abi.put_u32!(mut ren_ci, 36, tail.stencil_fmt.to_u32)
    gp_pnext = ffi.ptr_to_u64(ren_ci.as_ptr)
    keep.push!(take cfmt_buf); keep.push!(take ren_ci)
  end
  mut gp = Array[UInt8].filled(144_u64, 0_u8)
  abi.put_u32!(mut gp, 0, abi.VK_STYPE_GRAPHICS_PIPELINE_CREATE_INFO); abi.put_u64!(mut gp, 8, gp_pnext)
  abi.put_u32!(mut gp, 16, pflags); abi.put_u32!(mut gp, 20, stages.count); abi.put_u64!(mut gp, 24, ffi.ptr_to_u64(stages.buf.as_ptr))
  if tail.has_vi then abi.put_u64!(mut gp, 32, ffi.ptr_to_u64(vi.as_ptr)) end
  if tail.has_ia then abi.put_u64!(mut gp, 40, ffi.ptr_to_u64(ia.as_ptr)) end
  if tail.has_tess then abi.put_u64!(mut gp, 48, ffi.ptr_to_u64(tess.as_ptr)) end
  abi.put_u64!(mut gp, 56, ffi.ptr_to_u64(vp_ci.as_ptr)); abi.put_u64!(mut gp, 64, ffi.ptr_to_u64(st.rast.as_ptr))
  abi.put_u64!(mut gp, 72, ffi.ptr_to_u64(st.ms.as_ptr)); abi.put_u64!(mut gp, 80, ffi.ptr_to_u64(st.ds.as_ptr))
  abi.put_u64!(mut gp, 88, ffi.ptr_to_u64(st.cb.as_ptr))
  if st.dyncnt > 0_u32 then abi.put_u64!(mut gp, 96, ffi.ptr_to_u64(dyn_ci.as_ptr)) end
  abi.put_u64!(mut gp, 104, vk_pl); abi.put_u64!(mut gp, 112, vk_rp); abi.put_u32!(mut gp, 120, tail.subpass); abi.put_u32!(mut gp, 136, 0xFFFF_FFFF_u32)
  res = dffi.create_graphics_pipeline_raw!(dev_ptr, vk_cache, gp.as_ptr)
  _ = keep.size; _ = st.sm_buf.size; _ = st.cba_buf.size
  match res
    when Ok(p) then Ok(p)
    when Err(rc)
      dt.log_error_line(dt.format_vk_error("helios-host/dxvk-gfx", ctx_id, "vkCreateGraphicsPipelines(DXVK)", rc, "gfx pipeline failed"))
      Err(rc)
  end
end

def decode_and_create_one_gfx_pipe!(
  mut r: codec.BinReader,
  mut contexts: Array[res.VmContextEntry],
  ctx_idx: UInt64,
  mut vk_dev: vk_exec.VkExecDevice,
  vk_cache: UInt64
) -> Int32
  ph = match r.read_u64! when Ok(v) then v when Err(_) then return slab.VK_ERROR_UNKNOWN end
  pflags = match r.read_u32! when Ok(v) then v when Err(_) then return slab.VK_ERROR_UNKNOWN end
  stages = decode_gfx_stages!(mut r, contexts, ctx_idx, vk_dev.alive?)
  return slab.VK_ERROR_UNKNOWN if !stages.ok || stages.count == 0_u32
  mut st = match decode_gfx_fixed_states!(mut r) when Ok(s) then s when Err(_) then return slab.VK_ERROR_UNKNOWN end
  tail = match decode_gfx_tail!(mut r) when Ok(t) then t when Err(_) then return slab.VK_ERROR_UNKNOWN end
  vk_pl = contexts[ctx_idx].dxvk.pipeline_layouts.get(tail.layout_h)
  vk_rp = contexts[ctx_idx].dxvk.render_passes.get(tail.rp_h)
  layout_sets = contexts[ctx_idx].dxvk.layout_set_counts.get(tail.layout_h)
  if vk_dev.alive? && stages.max_req_sets > layout_sets
    dt.log_error_line(dt.format_vk_error("helios-host/dxvk-gfx", contexts[ctx_idx].context_id, "vkCreateGraphicsPipelines(DXVK)", slab.VK_ERROR_UNKNOWN, "shader DescriptorSet exceeds PipelineLayout setLayoutCount"))
    return slab.VK_ERROR_UNKNOWN
  end
  mut vk_p: UInt64 = 0_u64
  if vk_dev.alive? && vk_pl != 0_u64
    vk_p = match create_gfx_pipe_vk!(vk_dev.device_ptr, contexts[ctx_idx].context_id, vk_cache, vk_pl, vk_rp, pflags, stages, mut st, tail)
      when Ok(p) then p
      when Err(rc) then return rc
    end
  end
  _ = stages.keep.size
  contexts[ctx_idx].dxvk.pipelines.put!(ph, vk_p)
  if vk_p != 0_u64 then contexts[ctx_idx].replay_table.add_pipeline!(ph, vk_p) end
  gpu.VK_SUCCESS
end

pub def dispatch_dxvk_create_graphics_pipelines!(mut contexts: Array[res.VmContextEntry], ctx_idx: UInt64, mut vk_dev: vk_exec.VkExecDevice, payload: Bytes) -> sa.DispatchOutcome
  mut r = codec.BinReader.from_bytes(payload)
  cache_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  pcnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_res_reply(slab.VK_ERROR_UNKNOWN) end
  return vk_res_reply(slab.VK_ERROR_UNKNOWN) if pcnt > 4096_u32
  vk_cache = contexts[ctx_idx].dxvk.pipeline_caches.get(cache_h)
  for _pi in 0_u32...pcnt
    rc = decode_and_create_one_gfx_pipe!(mut r, mut contexts, ctx_idx, mut vk_dev, vk_cache)
    return vk_res_reply(rc) if rc != gpu.VK_SUCCESS
  end
  vk_res_reply(gpu.VK_SUCCESS)
end

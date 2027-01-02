# Helios UMD11 — Shader Compiler Integration Bridge (helios-shader-compiler + 32B BLAKE3 CAS)
# Owns:    DXBC -> Logical SPIR-V 1.5/1.6 compilation via helios_shader_compiler,
#          OP_VK_CREATE_SHADER_MODULE_BY_HASH (0x0181) wire encoding, and binding ABI alignment
# Flow:    UMD11 shader creation -> shader_bridge -> helios_shader_compiler -> hcmd_bridge

module HeliosUmd11ShaderBridge

import helios_shader_compiler.main as sc_main
import helios_shader_compiler.shader_cache as sc_cache
import helios_shader_compiler.binding_abi as sc_abi
import helios_shader_compiler.spirv_ops as sc_ops
import helios_shader_compiler.dxbc_lower_t2 as sc_t2
import helios_client_core.win_heap as cc_heap
import ddi_abi as u_ddi
import hcmd_bridge as u_hcmd

pub struct Umd11CompiledShader
  guest_handle: UInt64
  stage: UInt32
  descriptor_set: UInt32
  spirv_bytes: Array[UInt8]
  blake3_cas_hash: FixedArray[UInt8, 32]
  by_hash_wire_req: u_hcmd.ShaderByHashWireReq
  from_cache: Bool
end

pub struct RawCompiledSpirv
  spirv_bytes: Array[UInt8]
  blake3_cas_hash: FixedArray[UInt8, 32]
end

def sb_push_u32!(mut out: Array[UInt8], v: UInt32)
  out.push!((v & 0xFF_u32).to_u8)
  out.push!(((v >> 8_u32) & 0xFF_u32).to_u8)
  out.push!(((v >> 16_u32) & 0xFF_u32).to_u8)
  out.push!(((v >> 24_u32) & 0xFF_u32).to_u8)
end

# Builds a canonical DXBC ISGN or OSGN chunk body from D3D11_1DDIARG_SIGNATURE_ENTRY2[count] (20B/entry).
# Honors RegisterComponentType (1=UINT32, 2=SINT32, 3=FLOAT32) directly from the Win11 WDDM 2.0 DDI,
# with sint_in_mask / uint_in_mask overrides for VS InputLayout parity when needed.
trusted def build_sig_chunk_bytes(
  p_entries: RawPtr,
  raw_count: UInt32,
  is_ps_output: Bool,
  sint_in_mask: UInt32,
  uint_in_mask: UInt32
) -> Array[UInt8]
  cnt = if Ffi.null?(p_entries) then 0_u32 elsif raw_count > 64_u32 then 64_u32 else raw_count end
  # Put compact null-terminated semantic names right after header (8B) + entries (cnt * 24B):
  #   +0:  "ATTR\0"        (5B)
  #   +5:  "SV_POSITION\0" (12B)
  #   +17: "SV_TARGET\0"   (10B)
  str_base = 8_u32 + cnt * 24_u32
  off_attr = str_base
  off_pos = str_base + 5_u32
  off_tgt = str_base + 17_u32
  mut out = Array[UInt8].with_capacity((str_base + 28_u32).to_u64)
  sb_push_u32!(mut out, cnt)
  sb_push_u32!(mut out, 8_u32)
  stride = Mem.size_of[u_ddi.D3d11_1DdiArgSignatureEntry2]()
  mut i: UInt32 = 0_u32
  while i < cnt
    ep = Ffi.ptr_add(p_entries, i.to_u64 * stride)
    raw_sv = u_hcmd.read_u32_at(ep, Mem.offset_of[u_ddi.D3d11_1DdiArgSignatureEntry2, :SystemValue]())
    reg = u_hcmd.read_u32_at(ep, Mem.offset_of[u_ddi.D3d11_1DdiArgSignatureEntry2, :Register]())
    raw_mask = trusted(reason: "read D3D11_1DDIARG_SIGNATURE_ENTRY2.Mask byte") do
      Mem.volatile_read_u8(Ffi.ptr_add(ep, Mem.offset_of[u_ddi.D3d11_1DdiArgSignatureEntry2, :Mask]())).to_u32
    end
    raw_comp_ty = u_hcmd.read_u32_at(ep, Mem.offset_of[u_ddi.D3d11_1DdiArgSignatureEntry2, :RegisterComponentType]())
    eff_sv = if is_ps_output && raw_sv == 0_u32 then 64_u32 else raw_sv end
    name_off = if eff_sv == 1_u32 then off_pos elsif eff_sv == 64_u32 then off_tgt else off_attr end
    comp_ty = if eff_sv == 6_u32 || eff_sv == 7_u32 || eff_sv == 8_u32 || eff_sv == 9_u32 || eff_sv == 10_u32 || eff_sv == 66_u32
      1_u32
    elsif !is_ps_output && eff_sv == 0_u32 && reg < 32_u32 && (sint_in_mask & (1_u32 << reg)) != 0_u32
      2_u32
    elsif !is_ps_output && eff_sv == 0_u32 && reg < 32_u32 && (uint_in_mask & (1_u32 << reg)) != 0_u32
      1_u32
    elsif raw_comp_ty >= 1_u32 && raw_comp_ty <= 3_u32
      raw_comp_ty
    else
      3_u32
    end
    m4 = if (raw_mask & 0x0F_u32) != 0_u32 then (raw_mask & 0x0F_u32) else 0x0F_u32 end
    mask_word = m4 | (m4 << 8_u32)
    sb_push_u32!(mut out, name_off)
    sb_push_u32!(mut out, reg)
    sb_push_u32!(mut out, eff_sv)
    sb_push_u32!(mut out, comp_ty)
    sb_push_u32!(mut out, reg)
    sb_push_u32!(mut out, mask_word)
    i += 1_u32
  end
  # "ATTR\0"
  out.push!(65_u8); out.push!(84_u8); out.push!(84_u8); out.push!(82_u8); out.push!(0_u8)
  # "SV_POSITION\0"
  out.push!(83_u8); out.push!(86_u8); out.push!(95_u8); out.push!(80_u8); out.push!(79_u8); out.push!(83_u8)
  out.push!(73_u8); out.push!(84_u8); out.push!(73_u8); out.push!(79_u8); out.push!(78_u8); out.push!(0_u8)
  # "SV_TARGET\0" + 1 pad byte -> 4B aligned
  out.push!(83_u8); out.push!(86_u8); out.push!(95_u8); out.push!(84_u8); out.push!(65_u8); out.push!(82_u8)
  out.push!(71_u8); out.push!(69_u8); out.push!(84_u8); out.push!(0_u8); out.push!(0_u8)
  out
end

# Wraps D3D11 UMD (pCode SM4/SM5 DWORD stream + pSignatures) into a canonical DXBC container
# and compiles it to verified Logical SPIR-V 1.5 + 32-byte BLAKE3 CAS hash via helios-shader-compiler!
pub trusted def compile_raw_sm4_for_umd11_typed!(
  p_code: RawPtr,
  p_sigs: RawPtr,
  stage: UInt32,
  sint_in_mask: UInt32,
  uint_in_mask: UInt32
) -> Option[RawCompiledSpirv]
  return None if Ffi.null?(p_code)
  ver_tok = u_hcmd.read_u32_at(p_code, 0_u64)
  total_dwords = u_hcmd.read_u32_at(p_code, 4_u64)
  return None if total_dwords < 2_u32 || total_dwords > 262144_u32
  shdr_bytes = total_dwords * 4_u32

  mut p_in = Ffi.null
  mut n_in: UInt32 = 0_u32
  mut p_out = Ffi.null
  mut n_out: UInt32 = 0_u32
  if !Ffi.null?(p_sigs)
    p_in = u_hcmd.read_ptr_at(p_sigs, Mem.offset_of[u_ddi.D3d10DdiArgStageIoSignatures, :pInputSignature]())
    n_in = u_hcmd.read_u32_at(p_sigs, Mem.offset_of[u_ddi.D3d10DdiArgStageIoSignatures, :NumInputSignatureEntries]())
    p_out = u_hcmd.read_ptr_at(p_sigs, Mem.offset_of[u_ddi.D3d10DdiArgStageIoSignatures, :pOutputSignature]())
    n_out = u_hcmd.read_u32_at(p_sigs, Mem.offset_of[u_ddi.D3d10DdiArgStageIoSignatures, :NumOutputSignatureEntries]())
  end

  eff_sint = if stage == u_hcmd.STAGE_VS then sint_in_mask else 0_u32 end
  eff_uint = if stage == u_hcmd.STAGE_VS then uint_in_mask else 0_u32 end
  isgn = build_sig_chunk_bytes(p_in, n_in, false, eff_sint, eff_uint)
  osgn = build_sig_chunk_bytes(p_out, n_out, stage == u_hcmd.STAGE_PS, 0_u32, 0_u32)

  # 3 chunks: ISGN, OSGN, SHDR/SHEX
  hdr_sz: UInt32 = 32_u32 + 12_u32
  off0 = hdr_sz
  off1 = off0 + 8_u32 + isgn.size.to_u32
  off2 = off1 + 8_u32 + osgn.size.to_u32
  total_sz = off2 + 8_u32 + shdr_bytes

  mut dxbc = Array[UInt8].with_capacity(total_sz.to_u64)
  sb_push_u32!(mut dxbc, 0x43425844_u32) # "DXBC"
  sb_push_u32!(mut dxbc, 0_u32); sb_push_u32!(mut dxbc, 0_u32); sb_push_u32!(mut dxbc, 0_u32); sb_push_u32!(mut dxbc, 0_u32)
  sb_push_u32!(mut dxbc, 1_u32)
  sb_push_u32!(mut dxbc, total_sz)
  sb_push_u32!(mut dxbc, 3_u32)
  sb_push_u32!(mut dxbc, off0)
  sb_push_u32!(mut dxbc, off1)
  sb_push_u32!(mut dxbc, off2)

  # Chunk 0: ISGN
  sb_push_u32!(mut dxbc, 0x4E475349_u32)
  sb_push_u32!(mut dxbc, isgn.size.to_u32)
  for b in isgn
    dxbc.push!(b)
  end
  # Chunk 1: OSGN
  sb_push_u32!(mut dxbc, 0x4E47534F_u32)
  sb_push_u32!(mut dxbc, osgn.size.to_u32)
  for b in osgn
    dxbc.push!(b)
  end
  # Chunk 2: SHDR (SM4) or SHEX (SM5)
  major = (ver_tok >> 4_u32) & 0x0F_u32
  fourcc = if major >= 5_u32 then 0x58454853_u32 else 0x52444853_u32 end
  sb_push_u32!(mut dxbc, fourcc)
  sb_push_u32!(mut dxbc, shdr_bytes)
  mut wi: UInt32 = 0_u32
  while wi < total_dwords
    sb_push_u32!(mut dxbc, u_hcmd.read_u32_at(p_code, wi.to_u64 * 4_u64))
    wi += 1_u32
  end

  ps_a8_swiz = stage == u_hcmd.STAGE_PS && sint_in_mask != 0_u32
  lowered = match sc_t2.compile_dxbc_full(dxbc.as_bytes, sc_ops.SPIRV_VERSION_1_5, stage == u_hcmd.STAGE_PS, ps_a8_swiz)
    when Ok(v)  then v
    when Err(_) then return None
  end
  cas_hash = sc_cache.compute_host_spirv_cas_hash(lowered.spirv_bytes.as_bytes)
  Some(RawCompiledSpirv.new(
    spirv_bytes: take lowered.spirv_bytes,
    blake3_cas_hash: cas_hash
  ))
end

pub trusted def compile_raw_sm4_for_umd11!(
  p_code: RawPtr,
  p_sigs: RawPtr,
  stage: UInt32
) -> Option[RawCompiledSpirv]
  compile_raw_sm4_for_umd11_typed!(p_code, p_sigs, stage, 0_u32, 0_u32)
end

trusted def write_compiled_spirv_out!(
  res: RawCompiledSpirv,
  p_out_spv_ptr: RawPtr,
  p_out_spv_len: RawPtr,
  p_out_hash32: RawPtr
) -> Int32
  spv_len = res.spirv_bytes.size.to_u64
  return 0_i32 if spv_len < 20_u64 || (spv_len % 4_u64) != 0_u64
  out_buf = cc_heap.win_heap_alloc(spv_len, 16_u64)
  return 0_i32 if Ffi.null?(out_buf)
  cc_heap.fs_copy_bytes!(out_buf, res.spirv_bytes.as_ptr, spv_len)
  u_hcmd.write_ptr_at!(p_out_spv_ptr, 0_u64, out_buf)
  u_hcmd.write_u32_at!(p_out_spv_len, 0_u64, spv_len.to_u32)
  if !Ffi.null?(p_out_hash32)
    mut hi: UInt64 = 0_u64
    while hi < 32_u64
      trusted(reason: "write BLAKE3 SPIR-V CAS hash byte into caller 32B buffer") do
        Mem.volatile_write_u8(Ffi.ptr_add(p_out_hash32, hi), res.blake3_cas_hash[hi])
      end
      hi += 1_u64
    end
  end
  1_i32
end

# C-ABI callback registered by win32_dll.dm & tests so no_alloc DDI modules invoke real
# helios-shader-compiler (DXBC SM4/SM5 -> Logical SPIR-V 1.5 + 32B BLAKE3 CAS hash).
# Caller frees `*p_out_spv_ptr` with `cc_heap.win_heap_free(ptr, len, 16_u64)`.
#[extern_c(no_unwind, system)]
pub trusted def umd11_compile_sm4_to_spirv_cb(
  p_code: RawPtr,
  p_sigs: RawPtr,
  stage: UInt32,
  p_out_spv_ptr: RawPtr,
  p_out_spv_len: RawPtr,
  p_out_hash32: RawPtr
) -> Int32
  return 0_i32 if Ffi.null?(p_code) || Ffi.null?(p_out_spv_ptr) || Ffi.null?(p_out_spv_len)
  match compile_raw_sm4_for_umd11_typed!(p_code, p_sigs, stage, 0_u32, 0_u32)
    when None then 0_i32
    when Some(res) then write_compiled_spirv_out!(res, p_out_spv_ptr, p_out_spv_len, p_out_hash32)
  end
end

# Typed C-ABI callback accepting a single ShaderCompileTypedReq pointer (x64 & x86-32 safe).
#[extern_c(no_unwind, system)]
pub trusted def umd11_compile_sm4_to_spirv_typed_cb(p_req: RawPtr) -> Int32
  return 0_i32 if Ffi.null?(p_req)
  p_code = u_hcmd.read_ptr_at(p_req, Mem.offset_of[u_hcmd.ShaderCompileTypedReq, :p_code]())
  p_sigs = u_hcmd.read_ptr_at(p_req, Mem.offset_of[u_hcmd.ShaderCompileTypedReq, :p_sigs]())
  stage = u_hcmd.read_u32_at(p_req, Mem.offset_of[u_hcmd.ShaderCompileTypedReq, :stage]())
  sint_mask = u_hcmd.read_u32_at(p_req, Mem.offset_of[u_hcmd.ShaderCompileTypedReq, :sint_in_mask]())
  uint_mask = u_hcmd.read_u32_at(p_req, Mem.offset_of[u_hcmd.ShaderCompileTypedReq, :uint_in_mask]())
  p_out_ptr = u_hcmd.read_ptr_at(p_req, Mem.offset_of[u_hcmd.ShaderCompileTypedReq, :p_out_spv_ptr]())
  p_out_len = u_hcmd.read_ptr_at(p_req, Mem.offset_of[u_hcmd.ShaderCompileTypedReq, :p_out_spv_len]())
  p_out_h32 = u_hcmd.read_ptr_at(p_req, Mem.offset_of[u_hcmd.ShaderCompileTypedReq, :p_out_hash32]())
  return 0_i32 if Ffi.null?(p_code) || Ffi.null?(p_out_ptr) || Ffi.null?(p_out_len)
  match compile_raw_sm4_for_umd11_typed!(p_code, p_sigs, stage, sint_mask, uint_mask)
    when None then 0_i32
    when Some(res) then write_compiled_spirv_out!(res, p_out_ptr, p_out_len, p_out_h32)
  end
end

# Verifies UMD11's descriptor set mapping agrees 100% with helios-shader-compiler's binding_abi!
pub verified total def verify_shader_abi_parity?(stage: UInt32) -> res: Bool
  requires stage <= 5_u32
  ensures  res == true

  u_hcmd.umd11_stage_descriptor_set(stage) == sc_abi.dxbc_descriptor_set(stage) &&
  u_hcmd.umd11_stage_descriptor_set(stage) < 4_u32
end

# Compiles DXBC bytecode via helios-shader-compiler (Tier-1 LRU + 32B BLAKE3 CAS) and encodes
# the exact 40-byte OP_VK_CREATE_SHADER_MODULE_BY_HASH (0x0181) packet for helios-host.
pub def compile_dxbc_for_umd11!(
  mut lru: sc_cache.MemoryShaderCache,
  guest_handle: UInt64,
  stage: UInt32,
  dxbc_bytes: Bytes
) -> Result[Umd11CompiledShader, sc_t0.LowerError]
  compiled = try sc_main.compile_dxbc_cached!(mut lru, dxbc_bytes, sc_ops.SPIRV_VERSION_1_5, 0_u64, 0_u64)
  cas_hash = compiled.spirv_cas_hash
  was_cached = compiled.from_cache
  spv = compiled.spirv_bytes
  wire_req = u_hcmd.encode_shader_by_hash_req(guest_handle, cas_hash)
  safe_stage = if stage <= 5_u32 then stage else u_hcmd.STAGE_PS end
  set_idx = u_hcmd.umd11_stage_descriptor_set(safe_stage)
  Ok(Umd11CompiledShader.new(
    guest_handle: guest_handle,
    stage: safe_stage,
    descriptor_set: set_idx,
    spirv_bytes: take spv,
    blake3_cas_hash: cas_hash,
    by_hash_wire_req: wire_req,
    from_cache: was_cached
  ))
end

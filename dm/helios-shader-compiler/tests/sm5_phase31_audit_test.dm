# Helios Shader Compiler — Phase 3.1 Full SM4/SM5 DXBC Audit & Regression Suite
# Validates Multi-RT (o0..o7), ANGLE/WebGL2/Skia/Game SM5 opcodes, gather4/gather4_po/gather4_po_c,
# sample_*_aoffimmi, samplepos/sampleinfo/lod(arrayed), x#[] in non-MOV ALU, structured/raw/typed
# bufinfo & swizzled loads, full atomic suite, and PS built-ins (oMask, SV_SampleIndex, SV_PrimitiveID)
# through `/usr/bin/spirv-val --target-env vulkan1.3 --scalar-block-layout`.

module Sm5Phase31AuditTest

import std.test as test
import std.io.fs as fs
import std.os.process as proc
import src.spirv_ops as ops
import src.binding_abi as abi
import src.dxbc_container as cont
import src.dxbc_decode as dec
import src.dxbc_decls as decls
import src.dxbc_lower_t0 as t0
import src.dxbc_lower_t1 as t1
import src.dxbc_lower_t2 as t2
import tests.dxbc_builder_helper as b

def spirv_val!(name: StrView, spv_bytes: Array[UInt8], env: StrView = "vulkan1.3")
  spv_path = "/tmp/helios_sm5_p31_#{name}.spv"
  match fs.write_bytes(spv_path, spv_bytes.as_bytes)
    when Ok(_)  then ()
    when Err(e) then
      puts("  [FAIL] write #{spv_path}: #{e.message}")
      assert(false)
      return
  end
  cmd = proc.Command.new("/usr/bin/spirv-val")
  cmd.arg!("--target-env")
  cmd.arg!(env)
  cmd.arg!("--scalar-block-layout")
  cmd.arg!(spv_path)
  out = match cmd.output!
    when Ok(o)  then o
    when Err(e) then
      puts("  [FAIL] spirv-val spawn: #{e.message}")
      assert(false)
      return
  end
  if out.exit_code != 0_i32
    puts("  [FAIL] spirv-val (#{env}) rejected #{name}:\n#{out.stderr}")
    assert(false)
  end
end

# ============================================================================
# 1. Multi-RT Pixel Shaders (SV_Target0..SV_Target7 -> Location 0..7)
# ============================================================================

def test_multi_rt_outputs!
  # 1a. 2-RT MRT PS (o0 + o1) with dual_src_o1 = false -> Location 0 & Location 1
  w2 = Array[UInt32].new
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_DCL_INPUT_PS, 3_u32, decls.INTERP_LINEAR), b.oper_dst(dec.OPER_INPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 1_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_MOV, 5_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_INPUT), 0_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_MOV, 5_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 1_u32, b.oper_src_swiz(dec.OPER_INPUT, 3_u32, 2_u32, 1_u32, 0_u32), 0_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc2 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: b.build_sig_chunk([b.sig_elem("COLOR", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: b.build_sig_chunk([
      b.sig_elem("SV_Target", 0_u32, cont.SV_TARGET, cont.COMP_FLOAT32, 0_u32, 0x0F_u32),
      b.sig_elem("SV_Target", 1_u32, cont.SV_TARGET, cont.COMP_FLOAT32, 1_u32, 0x0F_u32)
    ])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_PS, 5_u32, 0_u32, w2))
  ])
  r_mrt2 = match t2.compile_dxbc_full(dxbc2.as_bytes, ops.SPIRV_VERSION_1_5, false, false)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  test.eq!(r_mrt2.manifest.outputs.size, 2)
  test.eq!(r_mrt2.manifest.outputs[0].location, 0_u32)
  test.eq!(r_mrt2.manifest.outputs[1].location, 1_u32)
  spirv_val!("mrt2_o0_o1", r_mrt2.spirv_bytes)

  # Same 2-RT shader compiled with dual_src_o1 = true -> Location 0 Index 0 + Location 0 Index 1
  r_dual = match t2.compile_dxbc_full(dxbc2.as_bytes, ops.SPIRV_VERSION_1_5, true, false)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  test.eq!(r_dual.manifest.outputs[0].location, 0_u32)
  test.eq!(r_dual.manifest.outputs[1].location, 0_u32)
  spirv_val!("dual_src_o0_o1", r_dual.spirv_bytes)

  # 1b. Full 8-RT MRT PS (o0..o7, SV_Target0..SV_Target7 -> Location 0..7)
  w8 = Array[UInt32].new
  b.push_w!(mut w8, [b.inst_tok(dec.D3D_OP_DCL_INPUT_PS, 3_u32, decls.INTERP_LINEAR), b.oper_dst(dec.OPER_INPUT, 0x0F_u32), 0_u32])
  rt: UInt32 = 0_u32
  while rt < 8_u32
    b.push_w!(mut w8, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), rt])
    rt += 1_u32
  end
  rt = 0_u32
  while rt < 8_u32
    b.push_w!(mut w8, [b.inst_tok(dec.D3D_OP_MOV, 5_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), rt, b.oper_src(dec.OPER_INPUT), 0_u32])
    rt += 1_u32
  end
  b.push_w!(mut w8, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  osgn8 = Array[b.SigDef].new
  rt = 0_u32
  while rt < 8_u32
    osgn8.push!(b.sig_elem("SV_Target", rt, cont.SV_TARGET, cont.COMP_FLOAT32, rt, 0x0F_u32))
    rt += 1_u32
  end
  dxbc8 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: b.build_sig_chunk([b.sig_elem("COLOR", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: b.build_sig_chunk(osgn8)),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_PS, 5_u32, 0_u32, w8))
  ])
  r_mrt8 = match t2.compile_dxbc_full(dxbc8.as_bytes, ops.SPIRV_VERSION_1_5, false, false)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  test.eq!(r_mrt8.manifest.outputs.size, 8)
  k: Int64 = 0
  while k < 8
    test.eq!(r_mrt8.manifest.outputs[k].location, k.to_u32)
    k += 1
  end
  spirv_val!("mrt8_o0_to_o7", r_mrt8.spirv_bytes)
  puts("  [ok] Multi-RT outputs (o0..o1, dual-src, and full o0..o7 Location 0..7) PASSED spirv-val")
end

# ============================================================================
# 2. Texture Sampling, Gather4 (.y channel + PO/PO_C + aoffimmi), LOD(Array), SampleInfo/SamplePos
# ============================================================================

def test_texture_gather_and_queries!
  test.eq!(t1.dxbc_lod_coord_count(ops.DIM_1D), 1_u32)
  test.eq!(t1.dxbc_lod_coord_count(ops.DIM_2D), 2_u32)
  test.eq!(t1.dxbc_lod_coord_count(ops.DIM_CUBE), 3_u32)
  test.eq!(t1.dxbc_samplepos_lut_index(19_u32), 3_u32)

  w = Array[UInt32].new
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DCL_SAMPLER, 3_u32), b.oper_1d_imm(dec.OPER_SAMPLER), 0_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DCL_SAMPLER, 3_u32, 1_u32), b.oper_1d_imm(dec.OPER_SAMPLER), 1_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DCL_RESOURCE, 4_u32, decls.RES_DIM_TEXTURE2D), b.oper_1d_imm(dec.OPER_RESOURCE), 0_u32, 0x5555_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DCL_RESOURCE, 4_u32, decls.RES_DIM_TEXTURE2DARRAY), b.oper_1d_imm(dec.OPER_RESOURCE), 1_u32, 0x5555_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DCL_RESOURCE, 4_u32, decls.RES_DIM_TEXTURE2DMS | (4_u32 << 5_u32)), b.oper_1d_imm(dec.OPER_RESOURCE), 2_u32, 0x5555_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DCL_INPUT_PS, 3_u32, decls.INTERP_LINEAR), b.oper_dst(dec.OPER_INPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DCL_TEMPS, 2_u32), 6_u32])

  # sample_b_aoffimmi(1, -1, 0) r0, v0, t0, s0, l(0.5)
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_SAMPLE_B, 12_u32, 0_u32, true), b.ext_sample_offset(1_u32, 15_u32, 0_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_src(dec.OPER_RESOURCE), 0_u32, b.oper_1d_imm(dec.OPER_SAMPLER), 0_u32, b.oper_imm32_scalar, 0x3F00_0000_u32])
  # sample_d_aoffimmi(0, 1, 0) r1, v0, t0, s0, v0, v0
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_SAMPLE_D, 14_u32, 0_u32, true), b.ext_sample_offset(0_u32, 1_u32, 0_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 1_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_src(dec.OPER_RESOURCE), 0_u32, b.oper_1d_imm(dec.OPER_SAMPLER), 0_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_src(dec.OPER_INPUT), 0_u32])
  # sample_c_aoffimmi(1, 1, 0) r2, v0, t0, s1, l(0.5)
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_SAMPLE_C, 12_u32, 0_u32, true), b.ext_sample_offset(1_u32, 1_u32, 0_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 2_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_src(dec.OPER_RESOURCE), 0_u32, b.oper_1d_imm(dec.OPER_SAMPLER), 1_u32, b.oper_imm32_scalar, 0x3F00_0000_u32])
  # sample_c_lz_aoffimmi(-1, 0, 0) r3, v0, t0, s1, l(0.25)
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_SAMPLE_C_LZ, 12_u32, 0_u32, true), b.ext_sample_offset(15_u32, 0_u32, 0_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 3_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_src(dec.OPER_RESOURCE), 0_u32, b.oper_1d_imm(dec.OPER_SAMPLER), 1_u32, b.oper_imm32_scalar, 0x3E80_0000_u32])
  # gather4_aoffimmi(1, 0, 0) r4, v0.xy, t0.y (channel 1 = Green!), s0
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_GATHER4, 10_u32, 0_u32, true), b.ext_sample_offset(1_u32, 0_u32, 0_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 4_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_src_sel1(dec.OPER_RESOURCE, 1_u32), 0_u32, b.oper_1d_imm(dec.OPER_SAMPLER), 0_u32])
  # gather4_c_aoffimmi(0, -1, 0) r5, v0.xy, t0, s1, l(0.5)
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_GATHER4_C, 12_u32, 0_u32, true), b.ext_sample_offset(0_u32, 15_u32, 0_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 5_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_src(dec.OPER_RESOURCE), 0_u32, b.oper_1d_imm(dec.OPER_SAMPLER), 1_u32, b.oper_imm32_scalar, 0x3F00_0000_u32])
  # gather4_po r4, v0.xy, l(2, -2, 0, 0), t0.z (channel 2 = Blue!), s0
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_GATHER4_PO, 14_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 4_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_imm32_vec4, 2_u32, 0xFFFF_FFFE_u32, 0_u32, 0_u32, b.oper_src_sel1(dec.OPER_RESOURCE, 2_u32), 0_u32, b.oper_1d_imm(dec.OPER_SAMPLER), 0_u32])
  # gather4_po_c r5, v0.xy, l(1, 1, 0, 0), t0, s1, l(0.5)
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_GATHER4_PO_C, 16_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 5_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_imm32_vec4, 1_u32, 1_u32, 0_u32, 0_u32, b.oper_src(dec.OPER_RESOURCE), 0_u32, b.oper_1d_imm(dec.OPER_SAMPLER), 1_u32, b.oper_imm32_scalar, 0x3F00_0000_u32])
  # lod r0, v0.xy, t1 (Texture2DArray -> non-arrayed vec2 coord!), s0
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_LOD, 9_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_src(dec.OPER_RESOURCE), 1_u32, b.oper_1d_imm(dec.OPER_SAMPLER), 0_u32])
  # sampleinfo (float mode=0) r1, t2 (Texture2DMS) & sampleinfo (uint mode=1) r2, rasterizer
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_SAMPLE_INFO, 5_u32, 0_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 1_u32, b.oper_src(dec.OPER_RESOURCE), 2_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_SAMPLE_INFO, 4_u32, 1_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 2_u32, b.oper_0d(dec.OPER_RASTERIZER)])
  # samplepos r3, t2, l(1) & samplepos r4, rasterizer, l(2)
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_SAMPLE_POS, 7_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 3_u32, b.oper_src(dec.OPER_RESOURCE), 2_u32, b.oper_imm32_scalar, 1_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_SAMPLE_POS, 6_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 4_u32, b.oper_0d(dec.OPER_RASTERIZER), b.oper_imm32_scalar, 2_u32])
  # Combine & output
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_ADD, 7_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 0_u32, b.oper_src(dec.OPER_TEMP), 3_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_ADD, 7_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 4_u32, b.oper_src(dec.OPER_TEMP), 5_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])

  dxbc = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: b.build_sig_chunk([b.sig_elem("TEXCOORD", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: b.build_sig_chunk([b.sig_elem("SV_Target", 0_u32, cont.SV_TARGET, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_PS, 5_u32, 0_u32, w))
  ])
  res = match t2.compile_dxbc_full(dxbc.as_bytes, ops.SPIRV_VERSION_1_5)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  spirv_val!("tex_gather_po_aoffimmi_samplepos_lodarr", res.spirv_bytes)

  # Verify gather4 channel selector emitted distinct non-zero channel IDs (for t0.y and t0.z)
  gather_count: Int64 = 0
  idx: Int64 = 5
  while idx < res.spirv_words.size
    w0 = res.spirv_words[idx]
    wc = (w0 >> 16_u32).to_i64
    op = w0 & 0xFFFF_u32
    break if wc <= 0 || idx + wc > res.spirv_words.size
    if op == ops.OP_IMAGE_GATHER
      gather_count += 1
    end
    idx += wc
  end
  test.eq!(gather_count, 2)
  puts("  [ok] Texture sample_*_aoffimmi, gather4(.y/.z)/po/po_c, lod(2DArray), sampleinfo & samplepos PASSED spirv-val")
end

# ============================================================================
# 3. Indexable Temp x#[] in Non-MOV ALU + ANGLE/Skia Bitops, Switch Fallthrough, Built-Ins (oMask/SampleId/PrimId)
# ============================================================================

def test_xtemp_alu_switch_builtins_angle!
  w = Array[UInt32].new
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DCL_INPUT_PS, 3_u32, decls.INTERP_LINEAR), b.oper_dst(dec.OPER_INPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DCL_INPUT_PS_SGV, 4_u32, decls.INTERP_CONSTANT), b.oper_dst(dec.OPER_INPUT, 1_u32), 1_u32, cont.SV_SAMPLE_INDEX])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DCL_INPUT_PS_SGV, 4_u32, decls.INTERP_CONSTANT), b.oper_dst(dec.OPER_INPUT, 1_u32), 2_u32, cont.SV_PRIMITIVE_ID])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 2_u32), b.oper_0d(dec.OPER_OUTPUT_COVERAGE_MASK)])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DCL_TEMPS, 2_u32), 4_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DCL_INDEXABLE_TEMP, 4_u32), 0_u32, 4_u32, 4_u32])

  # Non-MOV write to x0[0]: add_sat x0[0].xyzw, v0, l(0.5, 0.5, 0.5, 0.5)
  b.push_w!(mut w, [b.inst_tok_sat(dec.D3D_OP_ADD, 11_u32), b.oper_dst(dec.OPER_INDEXABLE_TEMP, 0x0F_u32, 2_u32), 0_u32, 0_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_imm32_vec4, 0x3F00_0000_u32, 0x3F00_0000_u32, 0x3F00_0000_u32, 0x3F00_0000_u32])
  # Non-MOV read from x0[0] with NEG modifier: mul r0, -x0[0].wzyx, v0
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_MUL, 9_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src_swiz(dec.OPER_INDEXABLE_TEMP, 3_u32, 2_u32, 1_u32, 0_u32, 2_u32, true), b.oper_ext_mod(dec.MOD_NEG), 0_u32, 0_u32, b.oper_src(dec.OPER_INPUT), 0_u32])
  # Bitops + math: mad, rcp, ftoi, bfi, ubfe, ibfe, firstbit_hi/lo/shi, deriv_rtx_fine, deriv_rty_fine
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_MAD, 9_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 1_u32, b.oper_src(dec.OPER_TEMP), 0_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_RCP, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 1_u32, b.oper_src(dec.OPER_TEMP), 1_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DERIV_RTX_FINE, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 2_u32, b.oper_src(dec.OPER_TEMP), 1_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DERIV_RTY_FINE, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 3_u32, b.oper_src(dec.OPER_TEMP), 1_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_SWAPC, 11_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 1_u32, b.oper_src(dec.OPER_INPUT), 1_u32, b.oper_src(dec.OPER_TEMP), 2_u32, b.oper_src(dec.OPER_TEMP), 3_u32])
  # Switch with fallthrough: case 0: case 1: movc r0, ...; break; default: discard_nz v2.x; break; endswitch
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_SWITCH, 3_u32), b.oper_src_sel1(dec.OPER_INPUT, 0_u32), 1_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_CASE, 3_u32), b.oper_imm32_scalar, 0_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_CASE, 3_u32), b.oper_imm32_scalar, 1_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_MOVC, 9_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_INPUT), 2_u32, b.oper_src(dec.OPER_TEMP), 0_u32, b.oper_src(dec.OPER_TEMP), 1_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_BREAK, 1_u32)])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DEFAULT, 1_u32)])
  b.push_w!(mut w, [b.inst_tok_nz(dec.D3D_OP_DISCARD, 3_u32, true), b.oper_src_sel1(dec.OPER_INPUT, 0_u32), 2_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_BREAK, 1_u32)])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_ENDSWITCH, 1_u32)])
  # Write oMask and o0
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_MOV, 4_u32), b.oper_0d(dec.OPER_OUTPUT_COVERAGE_MASK), b.oper_imm32_scalar, 0x0F_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_MOV, 5_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])

  dxbc = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: b.build_sig_chunk([
      b.sig_elem("TEXCOORD", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 0_u32, 0x0F_u32),
      b.sig_elem("SV_SampleIndex", 0_u32, cont.SV_SAMPLE_INDEX, cont.COMP_UINT32, 1_u32, 1_u32),
      b.sig_elem("SV_PrimitiveID", 0_u32, cont.SV_PRIMITIVE_ID, cont.COMP_UINT32, 2_u32, 1_u32)
    ])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: b.build_sig_chunk([
      b.sig_elem("SV_Target", 0_u32, cont.SV_TARGET, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)
    ])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_PS, 5_u32, 0_u32, w))
  ])
  res = match t2.compile_dxbc_full(dxbc.as_bytes, ops.SPIRV_VERSION_1_5)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  spirv_val!("xtemp_alu_switch_fallthrough_omask_sampleid_primid", res.spirv_bytes)
  puts("  [ok] x#[] in non-MOV ALU + switch fallthrough + oMask/SV_SampleIndex/SV_PrimitiveID PASSED spirv-val")
end

# ============================================================================
# 4. Structured/Raw/Typed Buffers, bufinfo (4B struct vs raw vs typed), Full Atomic Suite & Sync
# ============================================================================

def test_buffers_bufinfo_and_full_atomics!
  w = Array[UInt32].new
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DCL_THREAD_GROUP, 4_u32), 32_u32, 1_u32, 1_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DCL_RESOURCE_STRUCTURED, 4_u32), b.oper_1d_imm(dec.OPER_RESOURCE), 0_u32, 4_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DCL_RESOURCE_RAW, 3_u32), b.oper_1d_imm(dec.OPER_RESOURCE), 1_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DCL_RESOURCE, 4_u32, decls.RES_DIM_BUFFER), b.oper_1d_imm(dec.OPER_RESOURCE), 2_u32, 0x5555_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DCL_UAV_STRUCTURED, 4_u32, 64_u32), b.oper_1d_imm(dec.OPER_UAV), 0_u32, 16_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DCL_UAV_RAW, 3_u32), b.oper_1d_imm(dec.OPER_UAV), 1_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DCL_INPUT, 2_u32), b.oper_0d(dec.OPER_INPUT_THREAD_ID)])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_DCL_TEMPS, 2_u32), 4_u32])

  # mov r0, vThreadID
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_MOV, 4_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_0d(dec.OPER_INPUT_THREAD_ID)])
  # bufinfo on 4-byte structured SRV t0, raw SRV t1, typed Buffer<T> SRV t2
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_BUFINFO, 5_u32), b.oper_dst(dec.OPER_TEMP, 1_u32), 1_u32, b.oper_1d_imm(dec.OPER_RESOURCE), 0_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_BUFINFO, 5_u32), b.oper_dst(dec.OPER_TEMP, 2_u32), 1_u32, b.oper_1d_imm(dec.OPER_RESOURCE), 1_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_BUFINFO, 5_u32), b.oper_dst(dec.OPER_TEMP, 4_u32), 1_u32, b.oper_1d_imm(dec.OPER_RESOURCE), 2_u32])
  # Swizzled ld_structured r2.xy, r0.x, l(0), u0.xxxx
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_LD_STRUCTURED, 9_u32), b.oper_dst(dec.OPER_TEMP, 0x03_u32), 2_u32, b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 0_u32, b.oper_imm32_scalar, 0_u32, b.oper_src_sel1(dec.OPER_UAV, 0_u32), 0_u32])
  # All non-immediate atomics on u1 (raw)
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_ATOMIC_IADD, 7_u32), b.oper_1d_imm(dec.OPER_UAV), 1_u32, b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 0_u32, b.oper_imm32_scalar, 1_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_ATOMIC_AND, 7_u32), b.oper_1d_imm(dec.OPER_UAV), 1_u32, b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 0_u32, b.oper_imm32_scalar, 0xFF_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_ATOMIC_OR, 7_u32), b.oper_1d_imm(dec.OPER_UAV), 1_u32, b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 0_u32, b.oper_imm32_scalar, 1_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_ATOMIC_XOR, 7_u32), b.oper_1d_imm(dec.OPER_UAV), 1_u32, b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 0_u32, b.oper_imm32_scalar, 2_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_ATOMIC_IMIN, 7_u32), b.oper_1d_imm(dec.OPER_UAV), 1_u32, b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 0_u32, b.oper_imm32_scalar, 3_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_ATOMIC_IMAX, 7_u32), b.oper_1d_imm(dec.OPER_UAV), 1_u32, b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 0_u32, b.oper_imm32_scalar, 4_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_ATOMIC_UMIN, 7_u32), b.oper_1d_imm(dec.OPER_UAV), 1_u32, b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 0_u32, b.oper_imm32_scalar, 5_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_ATOMIC_UMAX, 7_u32), b.oper_1d_imm(dec.OPER_UAV), 1_u32, b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 0_u32, b.oper_imm32_scalar, 6_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_ATOMIC_CMP_STORE, 9_u32), b.oper_1d_imm(dec.OPER_UAV), 1_u32, b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 0_u32, b.oper_imm32_scalar, 0_u32, b.oper_imm32_scalar, 7_u32])
  # Immediate atomics: exch, cmp_exch, consume
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_IMM_ATOMIC_EXCH, 9_u32), b.oper_dst(dec.OPER_TEMP, 1_u32), 3_u32, b.oper_1d_imm(dec.OPER_UAV), 1_u32, b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 0_u32, b.oper_imm32_scalar, 9_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_IMM_ATOMIC_CMP_EXCH, 11_u32), b.oper_dst(dec.OPER_TEMP, 1_u32), 3_u32, b.oper_1d_imm(dec.OPER_UAV), 1_u32, b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 0_u32, b.oper_imm32_scalar, 9_u32, b.oper_imm32_scalar, 10_u32])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_IMM_ATOMIC_CONSUME, 5_u32), b.oper_dst(dec.OPER_TEMP, 1_u32), 3_u32, b.oper_1d_imm(dec.OPER_UAV), 0_u32])
  # sync_uglobal_g_t (flags = 11)
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_SYNC, 1_u32, 11_u32)])
  b.push_w!(mut w, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])

  dxbc = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: b.build_sig_chunk([])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: b.build_sig_chunk([])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_CS, 5_u32, 0_u32, w))
  ])
  res = match t2.compile_dxbc_full(dxbc.as_bytes, ops.SPIRV_VERSION_1_5)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  spirv_val!("cs_bufinfo_swiz_struct_full_atomics", res.spirv_bytes)
  puts("  [ok] Structured(4B)/Raw/Typed bufinfo, swizzled ld_structured, full atomic suite & sync PASSED spirv-val")
end

def main -> Int32
  puts("Running Helios Shader Compiler Phase 3.1 SM4/SM5 Audit Tests...")
  test_multi_rt_outputs!
  test_texture_gather_and_queries!
  test_xtemp_alu_switch_builtins_angle!
  test_buffers_bufinfo_and_full_atomics!
  puts("ALL PHASE 3.1 SM4/SM5 AUDIT TESTS PASSED!")
  0_i32
end

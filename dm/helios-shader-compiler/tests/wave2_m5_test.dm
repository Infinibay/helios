# Helios Shader Compiler — Wave 2 (M5) Test Suite: Suite B (ANGLE/WebGL2) & Suite C (Compute/UAV/GS/HS/DS/f64)
# Validates EVERY emitted shader through `/usr/bin/spirv-val --target-env vulkan1.3 --scalar-block-layout`

module Wave2M5Test

import std.test as test
import std.io.fs as fs
import std.os.process as proc
import src.spirv_ops as ops
import src.binding_abi as abi
import src.dxbc_container as cont
import src.dxbc_decode as dec
import src.dxbc_decls as decls
import src.dxbc_lower_t0 as t0
import src.dxbc_lower_t2 as t2
import tests.dxbc_builder_helper as b

const SUITE_B_DIR: StrView = "/home/andres/Proyects/Infinibay/helios/tests/shader-corpus/suite_b_angle"
const SUITE_C_DIR: StrView = "/home/andres/Proyects/Infinibay/helios/tests/shader-corpus/suite_c_compute_t2"

def validate_spv!(dir: StrView, name: StrView, dxbc: Array[UInt8]) -> t0.LoweredShader
  res = match t2.compile_dxbc_full(dxbc.as_bytes, ops.SPIRV_VERSION_1_5)
    when Ok(r)  then r
    when Err(_) then
      puts("  [FAIL] compile_dxbc_full failed for #{name}")
      assert(false)
      return t0.LoweredShader.new(spirv_words: Array[UInt32].new, spirv_bytes: Array[UInt8].new, manifest: abi.ShaderBindingManifest.create(0_u32, 0_u32))
  end
  _ = fs.mkdir_all(dir, 493_i32)
  spv_path = "#{dir}/#{name}.spv"
  match fs.write_bytes(spv_path, res.spirv_bytes.as_bytes)
    when Ok(_)  then ()
    when Err(e) then
      puts("  [FAIL] write #{spv_path}: #{e.message}")
      assert(false)
      return res
  end
  cmd = proc.Command.new("/usr/bin/spirv-val")
  cmd.arg!("--target-env")
  cmd.arg!("vulkan1.3")
  cmd.arg!("--scalar-block-layout")
  cmd.arg!(spv_path)
  out = match cmd.output!
    when Ok(o)  then o
    when Err(e) then
      puts("  [FAIL] spirv-val spawn failed: #{e.message}")
      assert(false)
      return res
  end
  if out.exit_code != 0_i32
    puts("  [FAIL] spirv-val rejected #{name}:\n#{out.stderr}")
    assert(false)
  end
  res
end

# ============================================================================
# Suite B — Chromium / ANGLE / WebGL2 / Skia Tier-1 Shaders (8 Shaders)
# ============================================================================

def test_suite_b_angle_webgl2!
  osgn_t0 = b.build_sig_chunk([b.sig_elem("SV_Target", 0_u32, cont.SV_TARGET, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])
  isgn_v0 = b.build_sig_chunk([b.sig_elem("TEXCOORD", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])

  # B01: Integer ALU (iadd, ineg, imul 2-dest, udiv div-by-zero guard, ishl/ishr/ushr & 31, uaddc/usubb)
  w1 = Array[UInt32].new
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_DCL_INPUT_PS, 3_u32, decls.INTERP_LINEAR), b.oper_dst(dec.OPER_INPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_DCL_TEMPS, 2_u32), 4_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_FTOI, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_INPUT), 0_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_IADD, 7_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 1_u32, b.oper_src(dec.OPER_TEMP), 0_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_IMUL, 8_u32), b.oper_0d(dec.OPER_NULL), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 2_u32, b.oper_src(dec.OPER_TEMP), 0_u32, b.oper_src(dec.OPER_TEMP), 1_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_UDIV, 9_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 3_u32, b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 1_u32, b.oper_src(dec.OPER_TEMP), 2_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_ISHL, 7_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 3_u32, b.oper_src(dec.OPER_TEMP), 3_u32, b.oper_src(dec.OPER_TEMP), 1_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_ISHR, 7_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 3_u32, b.oper_src(dec.OPER_TEMP), 3_u32, b.oper_src(dec.OPER_TEMP), 1_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_USHR, 7_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 3_u32, b.oper_src(dec.OPER_TEMP), 3_u32, b.oper_src(dec.OPER_TEMP), 1_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_UADDC, 9_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 1_u32, b.oper_src(dec.OPER_TEMP), 3_u32, b.oper_src(dec.OPER_TEMP), 2_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_USUBB, 9_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 1_u32, b.oper_src(dec.OPER_TEMP), 0_u32, b.oper_src(dec.OPER_TEMP), 1_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_ITOF, 5_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc1 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: b.build_sig_chunk([b.sig_elem("TEXCOORD", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: b.build_sig_chunk([b.sig_elem("SV_Target", 0_u32, cont.SV_TARGET, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_PS, 5_u32, 0_u32, w1))
  ])
  _ = validate_spv!(SUITE_B_DIR, "b01_angle_int_alu_udiv", dxbc1)

  # B02: Bitwise & Bit-Manipulation (bfi, ibfe, ubfe, bfrev, countbits, firstbit_lo/hi/shi, and/or/xor/not)
  w2 = Array[UInt32].new
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_DCL_INPUT_PS, 3_u32, decls.INTERP_LINEAR), b.oper_dst(dec.OPER_INPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_DCL_TEMPS, 2_u32), 3_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_FTOU, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_INPUT), 0_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_BFREV, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 1_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_COUNTBITS, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 2_u32, b.oper_src(dec.OPER_TEMP), 1_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_FIRSTBIT_LO, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 1_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_FIRSTBIT_HI, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 2_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_FIRSTBIT_SHI, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 2_u32, b.oper_src(dec.OPER_TEMP), 1_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_BFI, 11_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 1_u32, b.oper_src(dec.OPER_TEMP), 2_u32, b.oper_src(dec.OPER_TEMP), 0_u32, b.oper_src(dec.OPER_TEMP), 1_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_IBFE, 9_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 1_u32, b.oper_src(dec.OPER_TEMP), 2_u32, b.oper_src(dec.OPER_TEMP), 1_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_UBFE, 9_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 2_u32, b.oper_src(dec.OPER_TEMP), 1_u32, b.oper_src(dec.OPER_TEMP), 2_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_XOR, 7_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 1_u32, b.oper_src(dec.OPER_TEMP), 2_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_NOT, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_UTOF, 5_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc2 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: b.build_sig_chunk([b.sig_elem("TEXCOORD", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: b.build_sig_chunk([b.sig_elem("SV_Target", 0_u32, cont.SV_TARGET, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_PS, 5_u32, 0_u32, w2))
  ])
  _ = validate_spv!(SUITE_B_DIR, "b02_angle_bitops", dxbc2)

  # B03: Transcendentals, FP16 pack/unpack & Derivatives (sincos, log2, exp2, round_*, frc, f32tof16, f16tof32, deriv_*_fine/coarse)
  w3 = Array[UInt32].new
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_DCL_INPUT_PS, 3_u32, decls.INTERP_LINEAR), b.oper_dst(dec.OPER_INPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_DCL_TEMPS, 2_u32), 3_u32])
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_SINCOS, 7_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 1_u32, b.oper_src(dec.OPER_INPUT), 0_u32])
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_LOG, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_EXP, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_ROUND_NE, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 2_u32, b.oper_src(dec.OPER_TEMP), 1_u32])
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_FRC, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 1_u32, b.oper_src(dec.OPER_TEMP), 2_u32])
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_F32TOF16, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 2_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_F16TOF32, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 2_u32])
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_DERIV_RTX_FINE, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 1_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_DERIV_RTY_COARSE, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 2_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_ADD, 7_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 1_u32, b.oper_src(dec.OPER_TEMP), 2_u32])
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc3 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: b.build_sig_chunk([b.sig_elem("TEXCOORD", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: b.build_sig_chunk([b.sig_elem("SV_Target", 0_u32, cont.SV_TARGET, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_PS, 5_u32, 0_u32, w3))
  ])
  _ = validate_spv!(SUITE_B_DIR, "b03_angle_transcendentals_fp16_derivs", dxbc3)

  # B04: Extended Texture Sampling & Queries (sample_b, sample_d, sample_c_lz, gather4, resinfo, lod)
  w4 = Array[UInt32].new
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_DCL_SAMPLER, 3_u32), b.oper_1d_imm(dec.OPER_SAMPLER), 0_u32])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_DCL_SAMPLER, 3_u32, 1_u32), b.oper_1d_imm(dec.OPER_SAMPLER), 1_u32])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_DCL_RESOURCE, 4_u32, decls.RES_DIM_TEXTURE2D), b.oper_1d_imm(dec.OPER_RESOURCE), 0_u32, 0x5555_u32])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_DCL_INPUT_PS, 3_u32, decls.INTERP_LINEAR), b.oper_dst(dec.OPER_INPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_DCL_TEMPS, 2_u32), 3_u32])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_SAMPLE_B, 11_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_src(dec.OPER_RESOURCE), 0_u32, b.oper_1d_imm(dec.OPER_SAMPLER), 0_u32, b.oper_imm32_scalar, 0x3F80_0000_u32])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_SAMPLE_C_LZ, 11_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 1_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_src(dec.OPER_RESOURCE), 0_u32, b.oper_1d_imm(dec.OPER_SAMPLER), 1_u32, b.oper_imm32_scalar, 0x3F00_0000_u32])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_GATHER4, 9_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 2_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_src(dec.OPER_RESOURCE), 0_u32, b.oper_src_sel1(dec.OPER_SAMPLER, 0_u32), 0_u32])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_RESINFO, 7_u32, 0_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 1_u32, b.oper_imm32_scalar, 0_u32, b.oper_src(dec.OPER_RESOURCE), 0_u32])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_LOD, 9_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 2_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_src(dec.OPER_RESOURCE), 0_u32, b.oper_1d_imm(dec.OPER_SAMPLER), 0_u32])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_ADD, 7_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 0_u32, b.oper_src(dec.OPER_TEMP), 2_u32])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc4 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: take isgn_v0),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: take osgn_t0),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_PS, 5_u32, 0_u32, w4))
  ])
  _ = validate_spv!(SUITE_B_DIR, "b04_angle_ext_texture_queries", dxbc4)

  # B05: Structured switch / case / default / endswitch + Indexable Temp x0[4]
  w5 = Array[UInt32].new
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_DCL_INPUT_PS, 3_u32, decls.INTERP_CONSTANT), b.oper_dst(dec.OPER_INPUT, 1_u32), 0_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_DCL_TEMPS, 2_u32), 1_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_DCL_INDEXABLE_TEMP, 4_u32), 0_u32, 4_u32, 4_u32])
  # mov x0[0], l(1,0,0,1)
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_MOV, 9_u32), b.oper_dst(dec.OPER_INDEXABLE_TEMP, 0x0F_u32, 2_u32), 0_u32, 0_u32, b.oper_imm32_vec4, 0x3F80_0000_u32, 0_u32, 0_u32, 0x3F80_0000_u32])
  # switch v0.x; case 0: mov r0, x0[0]; break; case 1: mov r0, l(0,1,0,1); break; default: mov r0, l(0,0,1,1); break; endswitch
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_SWITCH, 3_u32), b.oper_src_sel1(dec.OPER_INPUT, 0_u32), 0_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_CASE, 3_u32), b.oper_imm32_scalar, 0_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_MOV, 6_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_INDEXABLE_TEMP, 2_u32), 0_u32, 0_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_BREAK, 1_u32)])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_CASE, 3_u32), b.oper_imm32_scalar, 1_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_MOV, 8_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_imm32_vec4, 0_u32, 0x3F80_0000_u32, 0_u32, 0x3F80_0000_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_BREAK, 1_u32)])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_DEFAULT, 1_u32)])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_MOV, 8_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_imm32_vec4, 0_u32, 0_u32, 0x3F80_0000_u32, 0x3F80_0000_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_BREAK, 1_u32)])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_ENDSWITCH, 1_u32)])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_MOV, 5_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc5 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: b.build_sig_chunk([b.sig_elem("BLENDINDICES", 0_u32, cont.SV_UNDEFINED, cont.COMP_UINT32, 0_u32, 1_u32)])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: b.build_sig_chunk([b.sig_elem("SV_Target", 0_u32, cont.SV_TARGET, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_PS, 5_u32, 0_u32, w5))
  ])
  _ = validate_spv!(SUITE_B_DIR, "b05_angle_switch_and_xtemp", dxbc5)
  puts("  [ok] All 5 Suite B (ANGLE/WebGL2/Skia Tier-1) shaders PASSED spirv-val")
end

# ============================================================================
# Suite C — DX11 Games & Compute Tier-2 Shaders (Compute/UAV/Atomics/GS/HS/DS/f64)
# ============================================================================

def test_suite_c_compute_and_tier2!
  # C01: Compute Shader — Raw & Structured UAV SSBOs + TGSM + sync barrier + atomics + imm_atomic_alloc + bufinfo
  w1 = Array[UInt32].new
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_DCL_THREAD_GROUP, 4_u32), 64_u32, 1_u32, 1_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_DCL_UAV_RAW, 3_u32, 32_u32), b.oper_1d_imm(dec.OPER_UAV), 0_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_DCL_UAV_STRUCTURED, 4_u32, 64_u32), b.oper_1d_imm(dec.OPER_UAV), 1_u32, 16_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_DCL_TGSM_RAW, 4_u32), b.oper_1d_imm(dec.OPER_TGSM), 0_u32, 256_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_DCL_INPUT, 2_u32), b.oper_0d(dec.OPER_INPUT_THREAD_ID)])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_DCL_INPUT, 2_u32), b.oper_0d(dec.OPER_INPUT_THREAD_ID_IN_GROUP_FLATTENED)])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_DCL_TEMPS, 2_u32), 4_u32])
  # mov r0, vThreadID; ld_raw r1.x, r0.x, u0; store_raw g0.x, r0.x, r1.x; sync_g_t (flags = 3)
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_MOV, 4_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_0d(dec.OPER_INPUT_THREAD_ID)])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_LD_RAW, 7_u32), b.oper_dst(dec.OPER_TEMP, 1_u32), 1_u32, b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 0_u32, b.oper_1d_imm(dec.OPER_UAV), 0_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_STORE_RAW, 7_u32), b.oper_dst(dec.OPER_TGSM, 1_u32), 0_u32, b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 0_u32, b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 1_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_SYNC, 1_u32, 3_u32)])
  # imm_atomic_alloc r2.x, u1; imm_atomic_iadd r3.x, u0, r0.x, l(1); store_structured u1.x, r2.x, l(0), r3.x; bufinfo r2.x, u1
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_IMM_ATOMIC_ALLOC, 5_u32), b.oper_dst(dec.OPER_TEMP, 1_u32), 2_u32, b.oper_1d_imm(dec.OPER_UAV), 1_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_IMM_ATOMIC_IADD, 9_u32), b.oper_dst(dec.OPER_TEMP, 1_u32), 3_u32, b.oper_1d_imm(dec.OPER_UAV), 0_u32, b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 0_u32, b.oper_imm32_scalar, 1_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_STORE_STRUCTURED, 9_u32), b.oper_dst(dec.OPER_UAV, 1_u32), 1_u32, b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 2_u32, b.oper_imm32_scalar, 0_u32, b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 3_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_BUFINFO, 5_u32), b.oper_dst(dec.OPER_TEMP, 1_u32), 2_u32, b.oper_1d_imm(dec.OPER_UAV), 1_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc1 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: b.build_sig_chunk([])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: b.build_sig_chunk([])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_CS, 5_u32, 0_u32, w1))
  ])
  r1 = validate_spv!(SUITE_C_DIR, "c01_cs_uav_ssbo_tgsm_atomics", dxbc1)
  test.eq!(r1.manifest.workgroup_x, 64_u32)
  test.eq!(r1.manifest.used_set_mask, 1_u32) # Set 0 ONLY for DxbcCs!

  # C02: Compute Shader — Typed UAV StorageImage load/store (ld_uav_typed / store_uav_typed) + msad4
  w2 = Array[UInt32].new
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_DCL_THREAD_GROUP, 4_u32), 8_u32, 8_u32, 1_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_DCL_UAV_TYPED, 4_u32, decls.RES_DIM_TEXTURE2D), b.oper_1d_imm(dec.OPER_UAV), 0_u32, 0x5555_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_DCL_INPUT, 2_u32), b.oper_0d(dec.OPER_INPUT_THREAD_ID)])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_DCL_TEMPS, 2_u32), 2_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_MOV, 4_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_0d(dec.OPER_INPUT_THREAD_ID)])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_LD_UAV_TYPED, 7_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 1_u32, b.oper_src(dec.OPER_TEMP), 0_u32, b.oper_1d_imm(dec.OPER_UAV), 0_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_MSAD, 9_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 1_u32, b.oper_src(dec.OPER_TEMP), 0_u32, b.oper_src(dec.OPER_TEMP), 1_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_STORE_UAV_TYPED, 7_u32), b.oper_1d_imm(dec.OPER_UAV), 0_u32, b.oper_src(dec.OPER_TEMP), 0_u32, b.oper_src(dec.OPER_TEMP), 1_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc2 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: b.build_sig_chunk([])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: b.build_sig_chunk([])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_CS, 5_u32, 0_u32, w2))
  ])
  _ = validate_spv!(SUITE_C_DIR, "c02_cs_typed_uav_and_msad4", dxbc2)

  # C03: Geometry Shader — emit / cut + Set 2 GS binding (offset 512)
  w3 = Array[UInt32].new
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_DCL_GS_INPUT_PRIMITIVE, 1_u32, 1_u32)]) # point
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_DCL_GS_OUTPUT_PRIM_TOPOLOGY, 1_u32, 5_u32)]) # tristrip
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_DCL_MAX_OUTPUT_VERTEX_COUNT, 2_u32), 3_u32])
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_DCL_CONSTANT_BUFFER, 4_u32), b.oper_src(dec.OPER_CONSTANT_BUFFER, 2_u32), 0_u32, 1_u32])
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_MOV, 6_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_CONSTANT_BUFFER, 2_u32), 0_u32, 0_u32])
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_EMIT, 1_u32)])
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_CUT, 1_u32)])
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc3 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: b.build_sig_chunk([])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: b.build_sig_chunk([b.sig_elem("COLOR", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_GS, 5_u32, 0_u32, w3))
  ])
  r3 = validate_spv!(SUITE_C_DIR, "c03_gs_emit_cut", dxbc3)
  test.eq!(r3.manifest.bindings[0].set_idx, 2_u32)
  test.eq!(r3.manifest.bindings[0].binding_idx, 512_u32)

  # C03b: Geometry Shader — point-to-triangle with 2D v[1][0] SV_Position input + SV_Position & COLOR0 outputs (Fase 2.5 regression!)
  w3b = Array[UInt32].new
  b.push_w!(mut w3b, [b.inst_tok(dec.D3D_OP_DCL_GS_INPUT_PRIMITIVE, 1_u32, 1_u32)]) # point
  b.push_w!(mut w3b, [b.inst_tok(dec.D3D_OP_DCL_GS_OUTPUT_PRIM_TOPOLOGY, 1_u32, 5_u32)]) # tristrip
  b.push_w!(mut w3b, [b.inst_tok(dec.D3D_OP_DCL_MAX_OUTPUT_VERTEX_COUNT, 2_u32), 3_u32])
  # dcl_input_siv v[1][0].xyzw, position (index_dim=2: idx0=1, idx1=0, sysval=1)
  op_in2d = (2_u32) | (0_u32 << 2_u32) | (0x0F_u32 << 4_u32) | (dec.OPER_INPUT << 12_u32) | (2_u32 << 20_u32)
  b.push_w!(mut w3b, [b.inst_tok(dec.D3D_OP_DCL_INPUT_SIV, 5_u32), op_in2d, 1_u32, 0_u32, cont.SV_POSITION])
  b.push_w!(mut w3b, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT_SIV, 4_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, cont.SV_POSITION])
  b.push_w!(mut w3b, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 1_u32])
  b.push_w!(mut w3b, [b.inst_tok(dec.D3D_OP_MOV, 8_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, b.oper_imm32_vec4, 0xBF80_0000_u32, 0xBF80_0000_u32, 0_u32, 0x3F80_0000_u32])
  b.push_w!(mut w3b, [b.inst_tok(dec.D3D_OP_MOV, 8_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 1_u32, b.oper_imm32_vec4, 0x3F66_6666_u32, 0x3E99_999A_u32, 0x3E4C_CCCD_u32, 0x3F80_0000_u32])
  b.push_w!(mut w3b, [b.inst_tok(dec.D3D_OP_EMIT, 1_u32)])
  b.push_w!(mut w3b, [b.inst_tok(dec.D3D_OP_CUT, 1_u32)])
  b.push_w!(mut w3b, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc3b = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: b.build_sig_chunk([b.sig_elem("SV_POSITION", 0_u32, cont.SV_POSITION, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: b.build_sig_chunk([
      b.sig_elem("SV_POSITION", 0_u32, cont.SV_POSITION, cont.COMP_FLOAT32, 0_u32, 0x0F_u32),
      b.sig_elem("COLOR", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 1_u32, 0x0F_u32)
    ])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_GS, 5_u32, 0_u32, w3b))
  ])
  _ = validate_spv!(SUITE_C_DIR, "c03b_gs_point_to_triangle_sv_pos", dxbc3b)

  # C04: Hull Shader (Unified TCS with OpControlBarrier between control_point & fork phases)
  w4 = Array[UInt32].new
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_HS_DECLS, 1_u32)])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT_CONTROL_POINT_COUNT, 1_u32, 3_u32)])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_DCL_CONSTANT_BUFFER, 4_u32), b.oper_src(dec.OPER_CONSTANT_BUFFER, 2_u32), 0_u32, 1_u32])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_HS_CONTROL_POINT_PHASE, 1_u32)])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_DCL_TEMPS, 2_u32), 1_u32])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_MOV, 6_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_CONSTANT_BUFFER, 2_u32), 0_u32, 0_u32])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_HS_FORK_PHASE, 1_u32)])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_NOP, 1_u32)])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc4 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: b.build_sig_chunk([])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: b.build_sig_chunk([])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_HS, 5_u32, 0_u32, w4))
  ])
  r4 = validate_spv!(SUITE_C_DIR, "c04_hs_unified_tcs_barrier", dxbc4)
  test.eq!(r4.manifest.patch_control_points, 3_u32)
  test.eq!(r4.manifest.bindings[0].set_idx, 2_u32)
  test.eq!(r4.manifest.bindings[0].binding_idx, 0_u32)

  # C05: Domain Shader (TessCoord + Set 2 DS binding offset 256) + f64 Double Ops (ftod, dadd, dmul, dtof)
  w5 = Array[UInt32].new
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_DCL_TESS_DOMAIN, 1_u32, 2_u32)]) # tri
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_DCL_TESS_PARTITIONING, 1_u32, 1_u32)]) # equal
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_DCL_TESS_OUTPUT_PRIMITIVE, 1_u32, 3_u32)]) # cw
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_DCL_CONSTANT_BUFFER, 4_u32), b.oper_src(dec.OPER_CONSTANT_BUFFER, 2_u32), 0_u32, 1_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_DCL_INPUT, 2_u32), b.oper_0d(dec.OPER_INPUT_DOMAIN_POINT)])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_DCL_TEMPS, 2_u32), 3_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_MOV, 4_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_0d(dec.OPER_INPUT_DOMAIN_POINT)])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_FTOD, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x03_u32), 1_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_DADD, 7_u32), b.oper_dst(dec.OPER_TEMP, 0x03_u32), 2_u32, b.oper_src(dec.OPER_TEMP), 1_u32, b.oper_src(dec.OPER_TEMP), 1_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_DMUL, 7_u32), b.oper_dst(dec.OPER_TEMP, 0x03_u32), 2_u32, b.oper_src(dec.OPER_TEMP), 2_u32, b.oper_src(dec.OPER_TEMP), 1_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_DTOF, 5_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 2_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc5 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: b.build_sig_chunk([])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: b.build_sig_chunk([b.sig_elem("COLOR", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_DS, 5_u32, 0_u32, w5))
  ])
  r5 = validate_spv!(SUITE_C_DIR, "c05_ds_tess_and_f64", dxbc5)
  test.eq!(r5.manifest.bindings[0].set_idx, 2_u32)
  test.eq!(r5.manifest.bindings[0].binding_idx, 256_u32)
  puts("  [ok] All 5 Suite C (Compute/UAV/Atomics/GS/HS/DS/f64 Tier-2) shaders PASSED spirv-val")
end

def main -> Int32
  puts("Running Helios Shader Compiler Wave 2 (M5) Tests...")
  test_suite_b_angle_webgl2!
  test_suite_c_compute_and_tier2!
  puts("ALL WAVE 2 (M5) TESTS PASSED!")
  0_i32
end

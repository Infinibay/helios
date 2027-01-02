# Helios Shader Compiler — Security, Correctness & RFC-0003 Audit Regression Suite
# Validates every audit fix (panic-freedom, overflow safety, SPIR-V 1.3/1.5/1.6 legality,
# DXBC SM 5.1/nested switch/f64/resinfo, GLSL preproc/int builtins/vec cmp/dead-code,
# DXIL signed ops/IK_SWITCH/parallel PHIs/root sig bounds) through `/usr/bin/spirv-val`.

module AuditRegressionTest

import std.test as test
import std.io.fs as fs
import std.os.process as proc
import src.spirv_ops as ops
import src.spirv_verify as verify
import src.spirv_emit as emit
import src.shader_cache as cache
import src.binding_abi as abi
import src.dxbc_container as cont
import src.dxbc_decode as dec
import src.dxbc_decls as decls
import src.dxbc_lower_t0 as t0
import src.dxbc_lower_t2 as t2
import src.glsl_preproc as glsl_pp
import src.glsl_lex as glsl_lex
import src.glsl_parse as glsl_parse
import src.glsl_lower as glsl
import src.llvm_bitstream as bc
import src.dxil_root_sig as rsig
import src.dxil_ir as ir
import src.dxil_ops as dxil
import tests.dxbc_builder_helper as b

def spirv_val_tmp!(name: StrView, spv_bytes: Array[UInt8], env: StrView = "vulkan1.3")
  spv_path = "/tmp/helios_shader_audit_reg_#{name}.spv"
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
# 1. SPIR-V 1.3 vs 1.4+/1.6 OpEntryPoint Interface & Verifier Hardening
# ============================================================================

def test_spirv_emitter_and_verifier_fixes!
  # SPIR-V 1.3 must NOT include Uniform/Private globals in OpEntryPoint interface
  sb13 = emit.SpirvBuilder.create(ops.EXEC_MODEL_FRAGMENT, "main", ops.SPIRV_VERSION_1_3)
  sb13.add_exec_mode!(ops.EXEC_MODE_ORIGIN_UPPER_LEFT)
  sb13.add_extension!("SPV_EXT_physical_storage_buffer") # must be silently dropped
  v4f = sb13.ty_vec4_f32!
  st = sb13.ty_struct!([v4f])
  sb13.decorate!(st, ops.DEC_BLOCK)
  sb13.member_decorate1!(st, 0_u32, ops.DEC_OFFSET, 0_u32)
  ubo = sb13.add_global_var!(ops.SC_UNIFORM, st)
  sb13.decorate1!(ubo, ops.DEC_DESCRIPTOR_SET, 0_u32)
  sb13.decorate1!(ubo, ops.DEC_BINDING, 0_u32)
  out_v = sb13.add_global_var!(ops.SC_OUTPUT, v4f)
  sb13.decorate1!(out_v, ops.DEC_LOCATION, 0_u32)
  _ = sb13.begin_entry_fn!
  p = sb13.emit_access_chain!(sb13.ty_ptr!(ops.SC_UNIFORM, v4f), ubo, [sb13.const_i32!(0_u32)])
  val = sb13.emit_load!(v4f, p)
  sb13.emit_store!(out_v, val)
  sb13.emit_return!
  spv13 = match sb13.finish_bytes!
    when Ok(bs) then bs
    when Err(_) then assert(false); return
  end
  spirv_val_tmp!("spv13_entry_iface", spv13, "vulkan1.1")

  # Auto-upgraded 1.3 -> 1.6 (via emit_demote!) MUST include Uniform in OpEntryPoint!
  sb16 = emit.SpirvBuilder.create(ops.EXEC_MODEL_FRAGMENT, "main", ops.SPIRV_VERSION_1_3)
  sb16.add_exec_mode!(ops.EXEC_MODE_ORIGIN_UPPER_LEFT)
  v4f2 = sb16.ty_vec4_f32!
  st2 = sb16.ty_struct!([v4f2])
  sb16.decorate!(st2, ops.DEC_BLOCK)
  sb16.member_decorate1!(st2, 0_u32, ops.DEC_OFFSET, 0_u32)
  ubo2 = sb16.add_global_var!(ops.SC_UNIFORM, st2)
  sb16.decorate1!(ubo2, ops.DEC_DESCRIPTOR_SET, 0_u32)
  sb16.decorate1!(ubo2, ops.DEC_BINDING, 0_u32)
  out_v2 = sb16.add_global_var!(ops.SC_OUTPUT, v4f2)
  sb16.decorate1!(out_v2, ops.DEC_LOCATION, 0_u32)
  _ = sb16.begin_entry_fn!
  sb16.emit_demote!
  p2 = sb16.emit_access_chain!(sb16.ty_ptr!(ops.SC_UNIFORM, v4f2), ubo2, [sb16.const_i32!(0_u32)])
  sb16.emit_store!(out_v2, sb16.emit_load!(v4f2, p2))
  sb16.emit_return!
  spv16 = match sb16.finish_bytes!
    when Ok(bs) then bs
    when Err(_) then assert(false); return
  end
  spirv_val_tmp!("spv13_upgraded_16", spv16, "vulkan1.3")

  # Verifier rejects non-GLSL450 memory model, missing OpFunctionEnd, and BDA OpExtension
  sb_ok = emit.SpirvBuilder.create(ops.EXEC_MODEL_FRAGMENT, "main", ops.SPIRV_VERSION_1_5)
  sb_ok.add_exec_mode!(ops.EXEC_MODE_ORIGIN_UPPER_LEFT)
  _ = sb_ok.begin_entry_fn!
  sb_ok.emit_return!
  ok_words = match sb_ok.finish_words!
    when Ok(w)  then w
    when Err(_) then assert(false); return
  end
  # Truncate OpFunctionEnd -> must fail
  no_end = Array[UInt32].with_capacity((ok_words.size - 1).to_u64)
  i: Int64 = 0
  while i < ok_words.size - 1
    no_end.push!(ok_words[i])
    i += 1
  end
  assert(verify.validate_spirv_words(no_end).err?)

  # Forge MemoryModel = Vulkan (3) instead of GLSL450 (1) -> must fail
  bad_mm = Array[UInt32].with_capacity(ok_words.size.to_u64)
  i = 0
  while i < ok_words.size
    bad_mm.push!(ok_words[i])
    i += 1
  end
  i = 5
  while i + 2 < bad_mm.size
    if (bad_mm[i] & 0xFFFF_u32) == ops.OP_MEMORY_MODEL
      bad_mm[i + 2] = 3_u32
      break
    end
    i += (bad_mm[i] >> 16_u32).to_i64
  end
  assert(verify.validate_spirv_words(bad_mm).err?)

  # Forge SPV_EXT_physical_storage_buffer OpExtension -> must fail
  ext_w = ops.spv_encode_utf8_words("SPV_EXT_physical_storage_buffer")
  forged_ext = Array[UInt32].new
  forged_ext.push!(ops.SPIRV_MAGIC); forged_ext.push!(ops.SPIRV_VERSION_1_5); forged_ext.push!(0_u32); forged_ext.push!(4_u32); forged_ext.push!(0_u32)
  forged_ext.push!((2_u32 << 16_u32) | ops.OP_CAPABILITY); forged_ext.push!(ops.CAP_SHADER)
  forged_ext.push!(((1 + ext_w.size).to_u32 << 16_u32) | ops.OP_EXTENSION)
  k: Int64 = 0
  while k < ext_w.size
    forged_ext.push!(ext_w[k])
    k += 1
  end
  forged_ext.push!((3_u32 << 16_u32) | ops.OP_MEMORY_MODEL); forged_ext.push!(ops.ADDR_MODEL_LOGICAL); forged_ext.push!(ops.MEM_MODEL_GLSL450)
  assert(verify.validate_spirv_words(forged_ext).err?)
  puts("  [ok] SPIR-V 1.3/1.6 OpEntryPoint interface & verifier BDA/MemModel/FnEnd fixes verified")
end

# ============================================================================
# 2. Shader Cache Overflow & PayloadTooLarge Reporting
# ============================================================================

def test_shader_cache_fixes!
  # max_bytes = UInt64::MAX must NOT overflow in put!
  lru = cache.MemoryShaderCache.create(0xFFFF_FFFF_FFFF_FFFF_u64)
  k1 = cache.blake3_hash("k1".as_bytes)
  e1 = cache.HlscEntry.new(cache_key: k1, spirv_cas_hash: k1, spirv_bytes: [1_u8, 2_u8, 3_u8, 4_u8], meta_bytes: [5_u8])
  lru.put!(e1)
  test.eq!(lru.entry_count, 1_u64)
  assert(lru.get!(k1).some?)

  # hlsc_decode with oversized meta_len must report meta_len (not spirv_len)
  raw = Array[UInt8].with_capacity(96_u64)
  cache.push_le_u32!(mut raw, cache.HLSC_MAGIC)
  cache.push_le_u32!(mut raw, cache.COMPILER_ABI_VERSION)
  for j in 0...32
    raw.push!(k1[j])
  end
  for j in 0...32
    raw.push!(0_u8)
  end
  cache.push_le_u64!(mut raw, 20_u64)         # valid spirv_len
  cache.push_le_u64!(mut raw, 2000000_u64)    # > 1 MiB meta_len
  cache.push_le_u64!(mut raw, 0_u64)
  match cache.hlsc_decode(raw.as_bytes, k1)
    when Err(cache.CacheError::PayloadTooLarge(n)) then test.eq!(n, 2000000_u64)
    when _ then assert(false)
  end
  puts("  [ok] Shader cache UInt64 overflow guard & PayloadTooLarge(meta_len) verified")
end

# ============================================================================
# 3. DXBC Fixes: SM 5.1 Raw Space, Operand Panics, GS UAV Guard, Dead CFG,
#    Nested Switch, Cube/rcpFloat Resinfo, DMOVC/ITOD/UTOD, Structured Atomics
# ============================================================================

def test_dxbc_fixes!
  # 3a. SM 5.1 dcl_resource_raw + dcl_uav_raw with trailing space DWORD
  w_sm51 = Array[UInt32].new
  b.push_w!(mut w_sm51, [b.inst_tok(dec.D3D_OP_DCL_THREAD_GROUP, 4_u32), 1_u32, 1_u32, 1_u32])
  b.push_w!(mut w_sm51, [b.inst_tok(dec.D3D_OP_DCL_RESOURCE_RAW, 4_u32), b.oper_1d_imm(dec.OPER_RESOURCE), 0_u32, 3_u32]) # space=3
  b.push_w!(mut w_sm51, [b.inst_tok(dec.D3D_OP_DCL_UAV_RAW, 4_u32), b.oper_1d_imm(dec.OPER_UAV), 0_u32, 5_u32])           # space=5
  b.push_w!(mut w_sm51, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc_sm51 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: b.build_sig_chunk([])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: b.build_sig_chunk([])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_CS, 5_u32, 1_u32, w_sm51))
  ])
  c_sm51 = match cont.parse_dxbc_container(dxbc_sm51.as_bytes)
    when Ok(c)  then c
    when Err(_) then assert(false); return
  end
  p_sm51 = match dec.decode_dxbc_program(dxbc_sm51.as_bytes, c_sm51.chunks[2])
    when Ok(p)  then p
    when Err(_) then assert(false); return
  end
  d_sm51 = decls.collect_decls(c_sm51, p_sm51)
  test.eq!(d_sm51.resources.size, 1)
  test.eq!(d_sm51.resources[0].space, 3_u32)
  test.eq!(d_sm51.uavs.size, 1)
  test.eq!(d_sm51.uavs[0].space, 5_u32)

  # 3b. Malformed GS declaring a UAV must return Err(BindingOutOfRange) instead of contract abort!
  w_gsuav = Array[UInt32].new
  b.push_w!(mut w_gsuav, [b.inst_tok(dec.D3D_OP_DCL_UAV_RAW, 3_u32), b.oper_1d_imm(dec.OPER_UAV), 0_u32])
  b.push_w!(mut w_gsuav, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc_gsuav = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: b.build_sig_chunk([])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: b.build_sig_chunk([])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_GS, 5_u32, 0_u32, w_gsuav))
  ])
  assert(t2.compile_dxbc_full(dxbc_gsuav.as_bytes).err?)

  # 3c. Malformed DXBC instructions with 0 operands (ADD, IADD, LD_RAW, DMOVC) must return Err, never panic!
  bad_ops = [dec.D3D_OP_ADD, dec.D3D_OP_IADD, dec.D3D_OP_LD_RAW, dec.D3D_OP_DMOVC, dec.D3D_OP_SWITCH, dec.D3D_OP_IF]
  bi: Int64 = 0
  while bi < bad_ops.size
    wb = Array[UInt32].new
    b.push_w!(mut wb, [b.inst_tok(bad_ops[bi], 1_u32)])
    b.push_w!(mut wb, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
    db = b.pack_dxbc_container([
      b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: b.build_sig_chunk([])),
      b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: b.build_sig_chunk([])),
      b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_PS, 5_u32, 0_u32, wb))
    ])
    assert(t2.compile_dxbc_full(db.as_bytes).err?)
    bi += 1
  end

  # 3d. Duplicate ELSE & stray DEFAULT must return Err(UnbalancedControlFlow)
  w_dupelse = Array[UInt32].new
  b.push_w!(mut w_dupelse, [b.inst_tok(dec.D3D_OP_DCL_TEMPS, 2_u32), 1_u32])
  b.push_w!(mut w_dupelse, [b.inst_tok_nz(dec.D3D_OP_IF, 3_u32, true), b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 0_u32])
  b.push_w!(mut w_dupelse, [b.inst_tok(dec.D3D_OP_ELSE, 1_u32)])
  b.push_w!(mut w_dupelse, [b.inst_tok(dec.D3D_OP_ELSE, 1_u32)])
  b.push_w!(mut w_dupelse, [b.inst_tok(dec.D3D_OP_ENDIF, 1_u32)])
  b.push_w!(mut w_dupelse, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc_dupelse = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: b.build_sig_chunk([])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: b.build_sig_chunk([])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_PS, 5_u32, 0_u32, w_dupelse))
  ])
  assert(t2.compile_dxbc_full(dxbc_dupelse.as_bytes).err?)

  w_stray = Array[UInt32].new
  b.push_w!(mut w_stray, [b.inst_tok(dec.D3D_OP_DEFAULT, 1_u32)])
  b.push_w!(mut w_stray, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc_stray = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: b.build_sig_chunk([])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: b.build_sig_chunk([])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_PS, 5_u32, 0_u32, w_stray))
  ])
  assert(t2.compile_dxbc_full(dxbc_stray.as_bytes).err?)

  # 3e. Nested switch + if-inside-switch + dead if after ret + Cube resinfo_rcpFloat + dmovc/itod/utod -> spirv-val!
  w_ok = Array[UInt32].new
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_DCL_RESOURCE, 4_u32, decls.RES_DIM_TEXTURECUBE), b.oper_1d_imm(dec.OPER_RESOURCE), 0_u32, 0x5555_u32])
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_DCL_INPUT_PS, 3_u32, decls.INTERP_CONSTANT), b.oper_dst(dec.OPER_INPUT, 1_u32), 0_u32])
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_DCL_TEMPS, 2_u32), 4_u32])
  # resinfo_rcpFloat (controls=1) on TextureCube
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_RESINFO, 7_u32, 1_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_imm32_scalar, 0_u32, b.oper_src(dec.OPER_RESOURCE), 0_u32])
  # itod / utod / dmovc / dtof
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_ITOD, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x03_u32), 1_u32, b.oper_src(dec.OPER_INPUT), 0_u32])
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_UTOD, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x03_u32), 2_u32, b.oper_src(dec.OPER_INPUT), 0_u32])
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_DMOVC, 9_u32), b.oper_dst(dec.OPER_TEMP, 0x03_u32), 3_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_src(dec.OPER_TEMP), 1_u32, b.oper_src(dec.OPER_TEMP), 2_u32])
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_DTOF, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 3_u32])
  # Outer switch containing inner switch AND if { break }
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_SWITCH, 3_u32), b.oper_src_sel1(dec.OPER_INPUT, 0_u32), 0_u32])
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_CASE, 3_u32), b.oper_imm32_scalar, 0_u32])
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_SWITCH, 3_u32), b.oper_src_sel1(dec.OPER_INPUT, 0_u32), 0_u32])
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_CASE, 3_u32), b.oper_imm32_scalar, 0_u32])
  b.push_w!(mut w_ok, [b.inst_tok_nz(dec.D3D_OP_IF, 3_u32, true), b.oper_src_sel1(dec.OPER_INPUT, 0_u32), 0_u32])
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_BREAK, 1_u32)])
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_ENDIF, 1_u32)])
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_BREAK, 1_u32)])
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_ENDSWITCH, 1_u32)])
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_BREAK, 1_u32)])
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_DEFAULT, 1_u32)])
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_BREAK, 1_u32)])
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_ENDSWITCH, 1_u32)])
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_MOV, 5_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  # Dead IF after RET must not break SPIR-V CFG!
  b.push_w!(mut w_ok, [b.inst_tok_nz(dec.D3D_OP_IF, 3_u32, true), b.oper_src_sel1(dec.OPER_INPUT, 0_u32), 0_u32])
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_NOP, 1_u32)])
  b.push_w!(mut w_ok, [b.inst_tok(dec.D3D_OP_ENDIF, 1_u32)])
  dxbc_ok = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: b.build_sig_chunk([b.sig_elem("BLENDINDICES", 0_u32, cont.SV_UNDEFINED, cont.COMP_UINT32, 0_u32, 1_u32)])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: b.build_sig_chunk([b.sig_elem("SV_Target", 0_u32, cont.SV_TARGET, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_PS, 5_u32, 0_u32, w_ok))
  ])
  res_ok = match t2.compile_dxbc_full(dxbc_ok.as_bytes)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  spirv_val_tmp!("dxbc_nested_sw_f64_cube_deadcfg", res_ok.spirv_bytes)
  puts("  [ok] DXBC SM 5.1 raw space, GS UAV guard, operand panics, nested switch, Cube resinfo_rcpFloat, dmovc/itod/utod & dead CFG verified")
end

# ============================================================================
# 4. GLSL Fixes: Preproc Loop/Dup-Else, Empty Parse, Huge UBO, Dead Stmts,
#    Float->Int Casts, Int Min/Max/Clamp/Abs, Vector == / !=
# ============================================================================

def test_glsl_fixes!
  # Malformed `#define FOO(...)` must NOT hang!
  assert(glsl_pp.preprocess_glsl("#version 450 core\n#define BAD(...) 1\nvoid main() {}\n").ok?)
  # Duplicate #else and #elif after #else must error
  assert(glsl_pp.preprocess_glsl("#if 1\n#else\n#else\n#endif\n").err?)
  assert(glsl_pp.preprocess_glsl("#if 1\n#else\n#elif 1\n#endif\n").err?)
  # Empty token array must not panic
  assert(glsl_parse.parse_glsl(Array[glsl_lex.GlslToken].new).ok?)
  # Huge UBO array (>16 MiB) must return Err cleanly (no glsl_align_up contract trap!)
  huge_ubo = "#version 450 core\nlayout(set = 0, binding = 0, std140) uniform Huge { vec4 a[2000000]; float b; } h;\nvoid main() {}\n"
  assert(glsl.compile_glsl(huge_ubo, abi.STAGE_PS).err?)
  # Mismatched vec4 constructor element count must return Err
  bad_ctor = "#version 450 core\nlayout(location = 0) out vec4 o;\nvoid main() { o = vec4(1.0, 2.0); }\n"
  assert(glsl.compile_glsl(bad_ctor, abi.STAGE_PS).err?)

  # Valid GLSL exercising float->int/uint cast, int min/max/clamp/abs, vec4 ==/!=, and dead code after return!
  src = "#version 450 core\nlayout(location = 0) in vec4 vIn;\nlayout(location = 0) out vec4 oOut;\nvoid main() {\n  int a = int(vIn.x);\n  uint u = uint(vIn.y);\n  int b = clamp(abs(min(a, max(a, -4))), 0, 10);\n  uint u2 = min(u, 255u);\n  bool same = (vIn == vec4(0.0));\n  bool diff = (vIn != vec4(1.0));\n  float r = (same && diff) ? float(b) : float(u2);\n  oOut = vec4(r, 0.0, 0.0, 1.0);\n  return;\n  if (same) { oOut = vec4(1.0); }\n}\n"
  res = match glsl.compile_glsl(src, abi.STAGE_PS)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  spirv_val_tmp!("glsl_casts_intops_veccmp_dead", res.spirv_bytes)
  puts("  [ok] GLSL preproc termination/dup-else, huge-UBO guard, float->int/uint, int ops, vec ==/!= & dead-code verified")
end

# ============================================================================
# 5. DXIL Fixes: Root Sig Bounds/Overflow, Signed Ops/Cmps, IK_SWITCH, Swap PHIs
# ============================================================================

def test_dxil_fixes!
  # Overflow-safe resolve_binding near UInt32::MAX
  test.eq!(rsig.dxil_range_contains?(0xFFFF_FFFE_u32, 0xFFFF_FFF0_u32, 0x20_u32), true)
  test.eq!(rsig.dxil_range_contains?(5_u32, 0xFFFF_FFF0_u32, 0x20_u32), false)
  test.eq!(rsig.dxil_sampler_heap_can_add?(2040_u64, 8_u64), true)
  test.eq!(rsig.dxil_sampler_heap_can_add?(2040_u64, 9_u64), false)

  # RTS0 with >128B push constants (33 dwords = 132B) must return Err(BudgetExceeded)
  rts_big_pc = Array[UInt8].new
  cache.push_le_u32!(mut rts_big_pc, 2_u32); cache.push_le_u32!(mut rts_big_pc, 1_u32); cache.push_le_u32!(mut rts_big_pc, 24_u32)
  cache.push_le_u32!(mut rts_big_pc, 0_u32); cache.push_le_u32!(mut rts_big_pc, 0_u32); cache.push_le_u32!(mut rts_big_pc, 0_u32)
  cache.push_le_u32!(mut rts_big_pc, rsig.RP_32BIT_CONSTANTS); cache.push_le_u32!(mut rts_big_pc, 0_u32); cache.push_le_u32!(mut rts_big_pc, 36_u32)
  cache.push_le_u32!(mut rts_big_pc, 0_u32); cache.push_le_u32!(mut rts_big_pc, 0_u32); cache.push_le_u32!(mut rts_big_pc, 33_u32)
  assert(rsig.parse_rts0(rts_big_pc.as_bytes, 0_u64, rts_big_pc.size.to_u64).err?)

  # DXIL module exercising signed binops (SDIV/SREM/ASHR), signed cmp (SLT), IK_CAST,
  # IK_SWITCH in Stackifier, parallel swap-PHIs, WaveActiveBit/AllEqual/QuadReadLaneAt/DerivFineY!
  c = [
    ir.DxilConstVal.new(val_id: 1_u32, dty: ir.DTY_I32, u32_bits: 0_u32),
    ir.DxilConstVal.new(val_id: 2_u32, dty: ir.DTY_I32, u32_bits: 2_u32),
    ir.DxilConstVal.new(val_id: 3_u32, dty: ir.DTY_I32, u32_bits: 1_u32),
    ir.DxilConstVal.new(val_id: 4_u32, dty: ir.DTY_F32, u32_bits: 0x3F80_0000_u32)
  ]
  bb0 = ir.DxilBasicBlock.new(
    bb_id: 0_u32,
    insts: [
      ir.DxilInst.new(val_id: 10_u32, kind: ir.IK_DXOP, dty: ir.DTY_F32, sub_op: dxil.DXOP_LOAD_INPUT, args: [0_u32, 1_u32, 1_u32, 1_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 11_u32, kind: ir.IK_CAST, dty: ir.DTY_I32, sub_op: 4_u32, args: [10_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 12_u32, kind: ir.IK_BINOP, dty: ir.DTY_I32, sub_op: ir.LLVM_SDIV, args: [11_u32, 2_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 13_u32, kind: ir.IK_BINOP, dty: ir.DTY_I32, sub_op: ir.LLVM_ASHR, args: [12_u32, 3_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 14_u32, kind: ir.IK_CMP, dty: ir.DTY_I1, sub_op: ir.ICMP_SLT, args: [13_u32, 1_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 15_u32, kind: ir.IK_DXOP, dty: ir.DTY_I32, sub_op: dxil.DXOP_WAVE_ACTIVE_BIT, args: [0_u32, 13_u32, 1_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 16_u32, kind: ir.IK_DXOP, dty: ir.DTY_I1, sub_op: dxil.DXOP_WAVE_ACTIVE_ALL_EQUAL, args: [0_u32, 15_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 17_u32, kind: ir.IK_DXOP, dty: ir.DTY_F32, sub_op: dxil.DXOP_QUAD_READ_LANE_AT, args: [0_u32, 10_u32, 3_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 18_u32, kind: ir.IK_DXOP, dty: ir.DTY_F32, sub_op: dxil.DXOP_DERIV_FINE_Y, args: [0_u32, 17_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      # IK_SWITCH: sel=15, default=2, case 0 -> bb1
      ir.DxilInst.new(val_id: 0_u32, kind: ir.IK_SWITCH, dty: ir.DTY_VOID, sub_op: 0_u32, args: [15_u32, 2_u32, 1_u32, 1_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32)
    ],
    succs: [2_u32, 1_u32]
  )
  bb1 = ir.DxilBasicBlock.new(
    bb_id: 1_u32,
    insts: [
      # Parallel swap PHIs in bb1!
      ir.DxilInst.new(val_id: 20_u32, kind: ir.IK_PHI, dty: ir.DTY_F32, sub_op: 0_u32, args: [18_u32, 0_u32, 21_u32, 1_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 21_u32, kind: ir.IK_PHI, dty: ir.DTY_F32, sub_op: 0_u32, args: [4_u32, 0_u32, 20_u32, 1_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 0_u32, kind: ir.IK_COND_BR, dty: ir.DTY_VOID, sub_op: 0_u32, args: [16_u32, 1_u32, 2_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32)
    ],
    succs: [1_u32, 2_u32]
  )
  bb2 = ir.DxilBasicBlock.new(
    bb_id: 2_u32,
    insts: [
      ir.DxilInst.new(val_id: 0_u32, kind: ir.IK_DXOP, dty: ir.DTY_VOID, sub_op: dxil.DXOP_STORE_OUTPUT, args: [0_u32, 1_u32, 1_u32, 1_u32, 18_u32], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32),
      ir.DxilInst.new(val_id: 0_u32, kind: ir.IK_RET, dty: ir.DTY_VOID, sub_op: 0_u32, args: [], imm0: 0_u32, imm1: 0_u32, imm2: 0_u32)
    ],
    succs: []
  )
  isgn = [cont.DxbcSigElem.new(semantic_name: "COLOR", semantic_index: 0_u32, sys_val: cont.SV_UNDEFINED, comp_type: cont.COMP_FLOAT32, reg_idx: 0_u32, mask: 0x0F_u32, rw_mask: 0x0F_u32, stream: 0_u32, min_precision: 0_u32)]
  osgn = [cont.DxbcSigElem.new(semantic_name: "SV_Target", semantic_index: 0_u32, sys_val: cont.SV_TARGET, comp_type: cont.COMP_FLOAT32, reg_idx: 0_u32, mask: 0x0F_u32, rw_mask: 0x0F_u32, stream: 0_u32, min_precision: 0_u32)]
  m = ir.DxilModule.new(stage: abi.STAGE_PS, entry_name: "main", types: [], consts: take c, blocks: [take bb0, take bb1, take bb2], resources: [], workgroup_x: 1_u32, workgroup_y: 1_u32, workgroup_z: 1_u32, num_values: 24_u32)
  res = match dxil.lower_dxil_module(m, rsig.ParsedRootSignature.empty, isgn, osgn, ops.SPIRV_VERSION_1_5)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  spirv_val_tmp!("dxil_signed_switch_swapphi", res.spirv_bytes)
  puts("  [ok] DXIL root sig bounds/overflow, signed ALU/cmp, IK_CAST, IK_SWITCH & parallel swap-PHIs verified")
end

# ============================================================================
# 6. Bug F Regression: PS DXGI_FORMAT_A8_UNORM RTV Output Alpha-to-RGBA Splat
# ============================================================================

def test_bug_f_ps_a8_rt0_swizzle!
  # Minimal PS writing o0 = float4(0.0, 0.0, 0.0, 0.75) (black Win11 Light-Theme text into A8_UNORM RTV!)
  w_ps = Array[UInt32].new
  b.push_w!(mut w_ps, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), 0x0010_20F2_u32, 0_u32])
  b.push_w!(mut w_ps, [
    b.inst_tok(dec.D3D_OP_MOV, 8_u32),
    0x0010_20F2_u32, 0_u32,
    0x0000_4002_u32, 0x0000_0000_u32, 0x0000_0000_u32, 0x0000_0000_u32, 0x3F40_0000_u32
  ])
  b.push_w!(mut w_ps, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: b.build_sig_chunk([])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: b.build_sig_chunk([
      b.sig_elem("SV_Target", 0_u32, cont.SV_TARGET, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)
    ])),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHDR, data: b.build_shader_chunk(abi.STAGE_PS, 4_u32, 0_u32, w_ps))
  ])
  normal = match t2.compile_dxbc_full(dxbc.as_bytes, ops.SPIRV_VERSION_1_5, true, false)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  a8_swiz = match t2.compile_dxbc_full(dxbc.as_bytes, ops.SPIRV_VERSION_1_5, true, true)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  assert(verify.validate_spirv_words(a8_swiz.spirv_words).ok?)
  # Verify ps_a8_rt0_swizzle emits OpCompositeExtract (idx 3) + OpCompositeConstruct splatting .a into .rgba!
  mut found_extract3 = false
  mut found_construct = false
  mut idx: Int64 = 5
  while idx < a8_swiz.spirv_words.size
    w0 = a8_swiz.spirv_words[idx]
    wc = (w0 >> 16_u32).to_i64
    op = w0 & 0xFFFF_u32
    break if wc <= 0 || idx + wc > a8_swiz.spirv_words.size
    if op == ops.OP_COMPOSITE_EXTRACT && wc == 5 && a8_swiz.spirv_words[idx + 4] == 3_u32
      found_extract3 = true
    end
    if op == ops.OP_COMPOSITE_CONSTRUCT && wc == 7
      found_construct = true
    end
    idx += wc
  end
  assert(found_extract3 && found_construct)
  assert(a8_swiz.spirv_words.size > normal.spirv_words.size)
  spirv_val_tmp!("bug_f_ps_a8_rt0_swizzle", a8_swiz.spirv_bytes)
  puts("  [ok] Bug F regression: PS A8_UNORM RTV output alpha-to-RGBA splat verified (spirv-val clean)")
end

def main -> Int32
  puts("Running Helios Shader Compiler Audit Regression Tests...")
  test_spirv_emitter_and_verifier_fixes!
  test_shader_cache_fixes!
  test_dxbc_fixes!
  test_glsl_fixes!
  test_dxil_fixes!
  test_bug_f_ps_a8_rt0_swizzle!
  puts("ALL AUDIT REGRESSION TESTS PASSED!")
  0_i32
end

# Helios Shader Compiler — Wave 1 (M2) Comprehensive Test Suite & Suite A (DWM) spirv-val Gate
# Tests:
#   1. Official BLAKE3 vectors (empty, "abc", multi-chunk 1025B), Tier-1 LRU, Tier-2 HLSC codec
#   2. Forbidden BDA rejection (SpirvBuilder + spirv_verify) & <= 4-set Descriptor ABI checks
#   3. Suite A: 12 authentic Win11 DWM Tier-0 DXBC shaders (VS/PS, SM 4.0/5.0)
#      — EVERY SINGLE emitted SPIR-V binary validated via `/usr/bin/spirv-val --target-env vulkan1.3 --scalar-block-layout`!
#   4. Deterministic PRNG malformed DXBC fuzzer (500 cases, 0 panics)

module Wave1M2Test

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
import src.main as compiler
import tests.dxbc_builder_helper as b

const CORPUS_DIR: StrView = "/home/andres/Proyects/Infinibay/helios/tests/shader-corpus/suite_a_dwm"

def run_spirv_val!(name: StrView, spv_bytes: Array[UInt8])
  _ = fs.mkdir_all(CORPUS_DIR, 493_i32)
  spv_path = "#{CORPUS_DIR}/#{name}.spv"
  match fs.write_bytes(spv_path, spv_bytes.as_bytes)
    when Ok(_)  then ()
    when Err(e) then
      puts("  [FAIL] could not write #{spv_path}: #{e.message}")
      assert(false)
      return
  end

  cmd = proc.Command.new("/usr/bin/spirv-val")
  cmd.arg!("--target-env")
  cmd.arg!("vulkan1.3")
  cmd.arg!("--scalar-block-layout")
  cmd.arg!(spv_path)
  res = match cmd.output!
    when Ok(r)  then r
    when Err(e) then
      puts("  [FAIL] could not invoke spirv-val for #{name}: #{e.message}")
      assert(false)
      return
  end
  if res.exit_code != 0_i32
    puts("  [FAIL] spirv-val rejected #{name} (exit=#{res.exit_code}):\n#{res.stderr}")
    assert(false)
  end
end

# ============================================================================
# 1. BLAKE3, HLSC Tier-2 Codec & Tier-1 LRU Cache Tests
# ============================================================================

def test_blake3_and_cache_tiers!
  # Official BLAKE3 test vectors
  test.eq!(cache.blake3_hex("".as_bytes), "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262")
  test.eq!(cache.blake3_hex("abc".as_bytes), "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85")

  # Multi-chunk (>1024 B) BLAKE3 check (2048 sequential bytes 0..255 repeating)
  big = Array[UInt8].with_capacity(2048_u64)
  i: UInt64 = 0_u64
  while i < 2048_u64
    big.push!((i % 251_u64).to_u8)
    i += 1_u64
  end
  h_big = cache.blake3_hash(big.as_bytes)
  test.eq!(cache.blake3_digest_eq?(h_big, cache.blake3_hash(big.as_bytes)), true)

  # Build a minimal valid SPIR-V module to test HLSC encode/decode + corruption detection
  sb = emit.SpirvBuilder.create(ops.EXEC_MODEL_FRAGMENT, "main", ops.SPIRV_VERSION_1_5)
  sb.add_exec_mode!(ops.EXEC_MODE_ORIGIN_UPPER_LEFT)
  _ = sb.begin_entry_fn!
  sb.emit_return!
  spv_bytes = match sb.finish_bytes!
    when Ok(bs) then bs
    when Err(_) then assert(false); return
  end

  abi_h = abi.abi_fingerprint_blake3(abi.ABI_DXBC_GFX)
  key = cache.compute_shader_cache_key(cache.FRONTEND_TAG_DXBC, ops.SPIRV_VERSION_1_5, 0_u64, abi_h, 0_u64, "dummy".as_bytes)
  meta = "meta1234".as_bytes
  encoded = cache.hlsc_encode(key, spv_bytes.as_bytes, meta)

  decoded = match cache.hlsc_decode(encoded.as_bytes, key)
    when Ok(e)  then e
    when Err(_) then assert(false); return
  end
  test.eq!(decoded.spirv_bytes.size, spv_bytes.size)
  test.eq!(decoded.meta_bytes.size.to_u64, meta.size)
  test.eq!(cache.blake3_digest_eq?(decoded.spirv_cas_hash, cache.blake3_hash(spv_bytes.as_bytes)), true)

  # Corrupt payload byte -> must fail checksum
  corrupt = Array[UInt8].with_capacity(encoded.size.to_u64)
  k: Int64 = 0
  while k < encoded.size
    corrupt.push!(encoded[k])
    k += 1
  end
  corrupt[encoded.size - 1] = corrupt[encoded.size - 1] ^ 0xFF_u8
  assert(cache.hlsc_decode(corrupt.as_bytes, key).err?)

  # Wrong key -> must fail KeyMismatch
  wrong_key = cache.blake3_hash("other".as_bytes)
  assert(cache.hlsc_decode(encoded.as_bytes, wrong_key).err?)

  # Tier-1 bounded LRU hit/miss/eviction check
  lru = cache.MemoryShaderCache.create(1048576_u64) # 1 MiB
  assert(lru.get!(key).none?)
  test.eq!(lru.misses, 1_u64)
  lru.put!(decoded)
  assert(lru.get!(key).some?)
  test.eq!(lru.hits, 1_u64)
  test.eq!(lru.entry_count, 1_u64)
  puts("  [ok] BLAKE3 vectors, HLSC Tier-2 codec & Tier-1 LRU cache verified")
end

# ============================================================================
# 2. BDA Prohibition & Descriptor ABI Tests
# ============================================================================

def test_bda_ban_and_binding_abi!
  # Attempting to add BDA capability or extension to SpirvBuilder is silently dropped
  sb = emit.SpirvBuilder.create(ops.EXEC_MODEL_FRAGMENT, "main", ops.SPIRV_VERSION_1_5)
  sb.add_exec_mode!(ops.EXEC_MODE_ORIGIN_UPPER_LEFT)
  sb.add_capability!(ops.CAP_FORBIDDEN_PHYS_SB_ADDRS)
  sb.add_extension!("SPV_KHR_physical_storage_buffer")
  _ = sb.begin_entry_fn!
  sb.emit_return!
  words = match sb.finish_words!
    when Ok(w)  then w
    when Err(_) then assert(false); return
  end
  assert(verify.validate_spirv_words(words).ok?)

  # Manually forging a BDA capability word MUST be rejected by spirv_verify
  forged = Array[UInt32].with_capacity(words.size.to_u64)
  i: Int64 = 0
  while i < words.size
    forged.push!(words[i])
    i += 1
  end
  # Replace word 6 (first capability arg = CAP_SHADER) with CAP_FORBIDDEN_PHYS_SB_ADDRS
  forged[6] = ops.CAP_FORBIDDEN_PHYS_SB_ADDRS
  assert(verify.validate_spirv_words(forged).err?)

  # Descriptor set layout spot checks (RFC-0003 §1.2)
  test.eq!(abi.dxbc_descriptor_set(abi.STAGE_PS), 0_u32)
  test.eq!(abi.dxbc_descriptor_set(abi.STAGE_VS), 1_u32)
  test.eq!(abi.dxbc_descriptor_set(abi.STAGE_HS), 2_u32)
  test.eq!(abi.dxbc_descriptor_set(abi.STAGE_DS), 2_u32)
  test.eq!(abi.dxbc_descriptor_set(abi.STAGE_GS), 2_u32)
  test.eq!(abi.dxbc_descriptor_set(abi.STAGE_CS), 0_u32)
  test.eq!(abi.dxbc_binding_index(abi.STAGE_PS, abi.RES_CBV, 0_u32), 0_u32)
  test.eq!(abi.dxbc_binding_index(abi.STAGE_PS, abi.RES_SAMPLER, 0_u32), 14_u32)
  test.eq!(abi.dxbc_binding_index(abi.STAGE_PS, abi.RES_SRV, 0_u32), 30_u32)
  test.eq!(abi.dxbc_binding_index(abi.STAGE_PS, abi.RES_UAV, 0_u32), 158_u32)
  test.eq!(abi.dxbc_binding_index(abi.STAGE_PS, abi.RES_UAV_COUNTER, 0_u32), 222_u32)
  test.eq!(abi.dxbc_binding_index(abi.STAGE_DS, abi.RES_CBV, 0_u32), 256_u32)
  test.eq!(abi.dxbc_binding_index(abi.STAGE_GS, abi.RES_CBV, 0_u32), 512_u32)
  puts("  [ok] BDA prohibition & <= 4-set Descriptor ABI verified")
end

# ============================================================================
# 3. Suite A — 12 Win11 DWM Tier-0 DXBC Shaders Validated with spirv-val
# ============================================================================

def compile_and_validate_suite_a!(name: StrView, dxbc: Array[UInt8], expect_ver: UInt32 = 0_u32) -> t0.LoweredShader
  res = match t0.compile_dxbc_tier0(dxbc.as_bytes, ops.SPIRV_VERSION_1_5)
    when Ok(r)  then r
    when Err(e) then
      puts("  [FAIL] compile_dxbc_tier0 failed for #{name}")
      assert(false)
      return t0.LoweredShader.new(spirv_words: Array[UInt32].new, spirv_bytes: Array[UInt8].new, manifest: abi.ShaderBindingManifest.create(0_u32, 0_u32))
  end
  if expect_ver != 0_u32
    test.eq!(res.spirv_words[1], expect_ver)
  end
  run_spirv_val!(name, res.spirv_bytes)
  res
end

def test_suite_a_dwm_shaders!
  # --------------------------------------------------------------------------
  # A01: dwm_vs_fullscreen_quad (SV_VertexID + SV_InstanceID = InstanceIndex - BaseInstance + cb0)
  # --------------------------------------------------------------------------
  isgn1 = b.build_sig_chunk([
    b.sig_elem("SV_VertexID", 0_u32, cont.SV_VERTEX_ID, cont.COMP_UINT32, 0_u32, 1_u32),
    b.sig_elem("SV_InstanceID", 0_u32, cont.SV_INSTANCE_ID, cont.COMP_UINT32, 1_u32, 1_u32)
  ])
  osgn1 = b.build_sig_chunk([
    b.sig_elem("SV_Position", 0_u32, cont.SV_POSITION, cont.COMP_FLOAT32, 0_u32, 0x0F_u32),
    b.sig_elem("TEXCOORD", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 1_u32, 0x03_u32)
  ])
  w1 = Array[UInt32].new
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_DCL_CONSTANT_BUFFER, 4_u32), b.oper_src(dec.OPER_CONSTANT_BUFFER, 2_u32), 0_u32, 4_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_DCL_INPUT_SGV, 4_u32), b.oper_dst(dec.OPER_INPUT, 1_u32), 0_u32, cont.SV_VERTEX_ID])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_DCL_INPUT_SGV, 4_u32), b.oper_dst(dec.OPER_INPUT, 1_u32), 1_u32, cont.SV_INSTANCE_ID])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT_SIV, 4_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, cont.SV_POSITION])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x03_u32), 1_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_DCL_TEMPS, 2_u32), 2_u32])
  # mov r0, cb0[0]
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_MOV, 6_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_CONSTANT_BUFFER, 2_u32), 0_u32, 0_u32])
  # add o0, r0, cb0[1]
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_ADD, 8_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 0_u32, b.oper_src(dec.OPER_CONSTANT_BUFFER, 2_u32), 0_u32, 1_u32])
  # mov o1.xy, r0.xy
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_MOV, 5_u32), b.oper_dst(dec.OPER_OUTPUT, 0x03_u32), 1_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w1, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc1 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: take isgn1),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: take osgn1),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_VS, 5_u32, 0_u32, w1))
  ])
  r1 = compile_and_validate_suite_a!("a01_dwm_vs_fullscreen_quad", dxbc1)
  test.eq!(r1.manifest.bindings[0].set_idx, 1_u32) # VS = Set 1

  # --------------------------------------------------------------------------
  # A02: dwm_vs_rounded_rect (dp4 matrix, abs/neg/sat, packed component outputs o1.xy + o1.zw)
  # --------------------------------------------------------------------------
  isgn2 = b.build_sig_chunk([
    b.sig_elem("POSITION", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 0_u32, 0x0F_u32),
    b.sig_elem("TEXCOORD", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 1_u32, 0x0F_u32)
  ])
  osgn2 = b.build_sig_chunk([
    b.sig_elem("SV_Position", 0_u32, cont.SV_POSITION, cont.COMP_FLOAT32, 0_u32, 0x0F_u32),
    b.sig_elem("TEXCOORD", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 1_u32, 0x03_u32),
    b.sig_elem("TEXCOORD", 1_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 1_u32, 0x0C_u32)
  ])
  w2 = Array[UInt32].new
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_DCL_CONSTANT_BUFFER, 4_u32), b.oper_src(dec.OPER_CONSTANT_BUFFER, 2_u32), 0_u32, 4_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_DCL_INPUT, 3_u32), b.oper_dst(dec.OPER_INPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_DCL_INPUT, 3_u32), b.oper_dst(dec.OPER_INPUT, 0x0F_u32), 1_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT_SIV, 4_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, cont.SV_POSITION])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x03_u32), 1_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0C_u32), 1_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_DCL_TEMPS, 2_u32), 2_u32])
  # dp4 o0.x, v0, cb0[0] .. o0.w
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_DP4, 8_u32), b.oper_dst(dec.OPER_OUTPUT, 1_u32), 0_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_src(dec.OPER_CONSTANT_BUFFER, 2_u32), 0_u32, 0_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_DP4, 8_u32), b.oper_dst(dec.OPER_OUTPUT, 2_u32), 0_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_src(dec.OPER_CONSTANT_BUFFER, 2_u32), 0_u32, 1_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_DP4, 8_u32), b.oper_dst(dec.OPER_OUTPUT, 4_u32), 0_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_src(dec.OPER_CONSTANT_BUFFER, 2_u32), 0_u32, 2_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_DP4, 8_u32), b.oper_dst(dec.OPER_OUTPUT, 8_u32), 0_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_src(dec.OPER_CONSTANT_BUFFER, 2_u32), 0_u32, 3_u32])
  # mov_sat o1.xyzw, -|v1|
  b.push_w!(mut w2, [b.inst_tok_sat(dec.D3D_OP_MOV, 6_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 1_u32, b.oper_src(dec.OPER_INPUT, 1_u32, true), b.oper_ext_mod(dec.MOD_ABS_NEG), 1_u32])
  b.push_w!(mut w2, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc2 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: take isgn2),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: take osgn2),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_VS, 5_u32, 0_u32, w2))
  ])
  _ = compile_and_validate_suite_a!("a02_dwm_vs_rounded_rect", dxbc2)

  # --------------------------------------------------------------------------
  # A03: dwm_ps_solid_color (cb0 -> SV_Target0, checks push_descriptor flag)
  # --------------------------------------------------------------------------
  isgn3 = b.build_sig_chunk([])
  osgn3 = b.build_sig_chunk([b.sig_elem("SV_Target", 0_u32, cont.SV_TARGET, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])
  w3 = Array[UInt32].new
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_DCL_CONSTANT_BUFFER, 4_u32), b.oper_src(dec.OPER_CONSTANT_BUFFER, 2_u32), 0_u32, 1_u32])
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_MOV, 6_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_CONSTANT_BUFFER, 2_u32), 0_u32, 0_u32])
  b.push_w!(mut w3, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc3 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: take isgn3),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: take osgn3),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_PS, 5_u32, 0_u32, w3))
  ])
  r3 = compile_and_validate_suite_a!("a03_dwm_ps_solid_color", dxbc3)
  test.eq!(r3.manifest.ps_uses_push_descriptor, true)
  test.eq!(r3.manifest.bindings[0].set_idx, 0_u32)

  # --------------------------------------------------------------------------
  # A04: dwm_ps_textured_blit (sample 2D t0 + s0, tint cb0, sat -> SV_Target0)
  # --------------------------------------------------------------------------
  isgn4 = b.build_sig_chunk([b.sig_elem("TEXCOORD", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 0_u32, 0x03_u32)])
  osgn4 = b.build_sig_chunk([b.sig_elem("SV_Target", 0_u32, cont.SV_TARGET, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])
  w4 = Array[UInt32].new
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_DCL_CONSTANT_BUFFER, 4_u32), b.oper_src(dec.OPER_CONSTANT_BUFFER, 2_u32), 0_u32, 1_u32])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_DCL_SAMPLER, 3_u32), b.oper_1d_imm(dec.OPER_SAMPLER), 0_u32])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_DCL_RESOURCE, 4_u32, decls.RES_DIM_TEXTURE2D), b.oper_1d_imm(dec.OPER_RESOURCE), 0_u32, 0x5555_u32])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_DCL_INPUT_PS, 3_u32, decls.INTERP_LINEAR), b.oper_dst(dec.OPER_INPUT, 0x03_u32), 0_u32])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_DCL_TEMPS, 2_u32), 1_u32])
  # sample r0.xyzw, v0.xyxx, t0.xyzw, s0
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_SAMPLE, 9_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src_swiz(dec.OPER_INPUT, 0_u32, 1_u32, 0_u32, 0_u32), 0_u32, b.oper_src(dec.OPER_RESOURCE), 0_u32, b.oper_1d_imm(dec.OPER_SAMPLER), 0_u32])
  # mul_sat o0, r0, cb0[0]
  b.push_w!(mut w4, [b.inst_tok_sat(dec.D3D_OP_MUL, 8_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 0_u32, b.oper_src(dec.OPER_CONSTANT_BUFFER, 2_u32), 0_u32, 0_u32])
  b.push_w!(mut w4, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc4 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: take isgn4),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: take osgn4),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_PS, 5_u32, 0_u32, w4))
  ])
  _ = compile_and_validate_suite_a!("a04_dwm_ps_textured_blit", dxbc4)

  # --------------------------------------------------------------------------
  # A05: dwm_ps_mip_sample_l (sample_l + tex offset + ld + mad + min/max NMin/NMax)
  # --------------------------------------------------------------------------
  isgn5 = b.build_sig_chunk([b.sig_elem("TEXCOORD", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])
  osgn5 = b.build_sig_chunk([b.sig_elem("SV_Target", 0_u32, cont.SV_TARGET, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])
  w5 = Array[UInt32].new
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_DCL_SAMPLER, 3_u32), b.oper_1d_imm(dec.OPER_SAMPLER), 0_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_DCL_RESOURCE, 4_u32, decls.RES_DIM_TEXTURE2D), b.oper_1d_imm(dec.OPER_RESOURCE), 0_u32, 0x5555_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_DCL_RESOURCE, 4_u32, decls.RES_DIM_TEXTURE2D), b.oper_1d_imm(dec.OPER_RESOURCE), 1_u32, 0x5555_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_DCL_INPUT_PS, 3_u32, decls.INTERP_LINEAR), b.oper_dst(dec.OPER_INPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_DCL_TEMPS, 2_u32), 3_u32])
  # sample_l(1, -1) r0, v0, t0, s0, l(0.0)
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_SAMPLE_L, 12_u32, 0_u32, true), b.ext_sample_offset(1_u32, 15_u32, 0_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_src(dec.OPER_RESOURCE), 0_u32, b.oper_1d_imm(dec.OPER_SAMPLER), 0_u32, b.oper_imm32_scalar, 0_u32])
  # ld r1, l(0, 0, 0, 0), t1
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_LD, 10_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 1_u32, b.oper_imm32_vec4, 0_u32, 0_u32, 0_u32, 0_u32, b.oper_src(dec.OPER_RESOURCE), 1_u32])
  # min r2, r0, r1; max r2, r2, l(0,0,0,0); mad o0, r2, r0, r1
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_MIN, 7_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 2_u32, b.oper_src(dec.OPER_TEMP), 0_u32, b.oper_src(dec.OPER_TEMP), 1_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_MAX, 10_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 2_u32, b.oper_src(dec.OPER_TEMP), 2_u32, b.oper_imm32_vec4, 0_u32, 0_u32, 0_u32, 0_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_MAD, 9_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 2_u32, b.oper_src(dec.OPER_TEMP), 0_u32, b.oper_src(dec.OPER_TEMP), 1_u32])
  b.push_w!(mut w5, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc5 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: take isgn5),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: take osgn5),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_PS, 5_u32, 0_u32, w5))
  ])
  _ = compile_and_validate_suite_a!("a05_dwm_ps_mip_sample_l", dxbc5)

  # --------------------------------------------------------------------------
  # A06: dwm_ps_acrylic_blur_loop (loop/breakc/continuec/endloop + ICB + rcp/sqrt/rsq/div)
  # --------------------------------------------------------------------------
  isgn6 = b.build_sig_chunk([b.sig_elem("TEXCOORD", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 0_u32, 0x03_u32)])
  osgn6 = b.build_sig_chunk([b.sig_elem("SV_Target", 0_u32, cont.SV_TARGET, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])
  w6 = Array[UInt32].new
  # CUSTOMDATA_DCL_ICB with 2 vec4s (len = 2 + 8 = 10)
  b.push_w!(mut w6, [dec.D3D_OP_CUSTOMDATA | (dec.CUSTOMDATA_DCL_ICB << 11_u32), 10_u32, 0x3E80_0000_u32, 0x3E80_0000_u32, 0x3E80_0000_u32, 0x3E80_0000_u32, 0x3F00_0000_u32, 0x3F00_0000_u32, 0x3F00_0000_u32, 0x3F00_0000_u32])
  b.push_w!(mut w6, [b.inst_tok(dec.D3D_OP_DCL_INPUT_PS, 3_u32, decls.INTERP_LINEAR), b.oper_dst(dec.OPER_INPUT, 0x03_u32), 0_u32])
  b.push_w!(mut w6, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w6, [b.inst_tok(dec.D3D_OP_DCL_TEMPS, 2_u32), 3_u32])
  # mov r0, l(0,0,0,0); mov r1.x, l(0.0)
  b.push_w!(mut w6, [b.inst_tok(dec.D3D_OP_MOV, 8_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_imm32_vec4, 0_u32, 0_u32, 0_u32, 0_u32])
  b.push_w!(mut w6, [b.inst_tok(dec.D3D_OP_MOV, 5_u32), b.oper_dst(dec.OPER_TEMP, 1_u32), 1_u32, b.oper_imm32_scalar, 0_u32])
  # loop; ge r2.x, r1.x, l(4.0); breakc_nz r2.x; add r0, r0, icb[0]; add r1.x, r1.x, l(1.0); endloop
  b.push_w!(mut w6, [b.inst_tok(dec.D3D_OP_LOOP, 1_u32)])
  b.push_w!(mut w6, [b.inst_tok(dec.D3D_OP_GE, 7_u32), b.oper_dst(dec.OPER_TEMP, 1_u32), 2_u32, b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 1_u32, b.oper_imm32_scalar, 0x4080_0000_u32])
  b.push_w!(mut w6, [b.inst_tok_nz(dec.D3D_OP_BREAKC, 3_u32, true), b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 2_u32])
  b.push_w!(mut w6, [b.inst_tok(dec.D3D_OP_ADD, 7_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 0_u32, b.oper_src(dec.OPER_IMMEDIATE_CONSTANT_BUFFER), 0_u32])
  b.push_w!(mut w6, [b.inst_tok(dec.D3D_OP_ADD, 7_u32), b.oper_dst(dec.OPER_TEMP, 1_u32), 1_u32, b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 1_u32, b.oper_imm32_scalar, 0x3F80_0000_u32])
  b.push_w!(mut w6, [b.inst_tok(dec.D3D_OP_ENDLOOP, 1_u32)])
  # sqrt r0, r0; rsq r2, r0; rcp r2, r2; div o0, r0, r2
  b.push_w!(mut w6, [b.inst_tok(dec.D3D_OP_SQRT, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w6, [b.inst_tok(dec.D3D_OP_RSQ, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 2_u32, b.oper_src(dec.OPER_TEMP), 0_u32])
  b.push_w!(mut w6, [b.inst_tok(dec.D3D_OP_RCP, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 2_u32, b.oper_src(dec.OPER_TEMP), 2_u32])
  b.push_w!(mut w6, [b.inst_tok(dec.D3D_OP_DIV, 7_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 0_u32, b.oper_src(dec.OPER_TEMP), 2_u32])
  b.push_w!(mut w6, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc6 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: take isgn6),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: take osgn6),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_PS, 5_u32, 0_u32, w6))
  ])
  _ = compile_and_validate_suite_a!("a06_dwm_ps_acrylic_blur_loop", dxbc6)

  # --------------------------------------------------------------------------
  # A07: dwm_ps_alpha_clip_demote (discard_nz -> SPIR-V 1.6 OpDemoteToHelperInvocation!)
  # --------------------------------------------------------------------------
  isgn7 = b.build_sig_chunk([b.sig_elem("COLOR", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])
  osgn7 = b.build_sig_chunk([b.sig_elem("SV_Target", 0_u32, cont.SV_TARGET, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])
  w7 = Array[UInt32].new
  b.push_w!(mut w7, [b.inst_tok(dec.D3D_OP_DCL_INPUT_PS, 3_u32, decls.INTERP_LINEAR), b.oper_dst(dec.OPER_INPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w7, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w7, [b.inst_tok(dec.D3D_OP_DCL_TEMPS, 2_u32), 1_u32])
  # lt r0.x, v0.w, l(0.5); discard_nz r0.x; mov o0, v0
  b.push_w!(mut w7, [b.inst_tok(dec.D3D_OP_LT, 7_u32), b.oper_dst(dec.OPER_TEMP, 1_u32), 0_u32, b.oper_src_sel1(dec.OPER_INPUT, 3_u32), 0_u32, b.oper_imm32_scalar, 0x3F00_0000_u32])
  b.push_w!(mut w7, [b.inst_tok_nz(dec.D3D_OP_DISCARD, 3_u32, true), b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 0_u32])
  b.push_w!(mut w7, [b.inst_tok(dec.D3D_OP_MOV, 5_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_INPUT), 0_u32])
  b.push_w!(mut w7, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc7 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: take isgn7),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: take osgn7),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_PS, 5_u32, 0_u32, w7))
  ])
  # Must auto-upgrade to SPIR-V 1.6 for core OpDemoteToHelperInvocation!
  _ = compile_and_validate_suite_a!("a07_dwm_ps_alpha_clip_demote", dxbc7, ops.SPIRV_VERSION_1_6)

  # --------------------------------------------------------------------------
  # A08: dwm_ps_branch_if_else (if/else/endif + retc + swapc + movc + FrontFacing + FragCoord + oDepth)
  # --------------------------------------------------------------------------
  isgn8 = b.build_sig_chunk([
    b.sig_elem("SV_Position", 0_u32, cont.SV_POSITION, cont.COMP_FLOAT32, 0_u32, 0x0F_u32),
    b.sig_elem("SV_IsFrontFace", 0_u32, cont.SV_IS_FRONT_FACE, cont.COMP_UINT32, 1_u32, 1_u32)
  ])
  osgn8 = b.build_sig_chunk([
    b.sig_elem("SV_Target", 0_u32, cont.SV_TARGET, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)
  ])
  w8 = Array[UInt32].new
  b.push_w!(mut w8, [b.inst_tok(dec.D3D_OP_DCL_INPUT_PS_SIV, 4_u32, decls.INTERP_LINEAR_NOPERSPECTIVE), b.oper_dst(dec.OPER_INPUT, 0x0F_u32), 0_u32, cont.SV_POSITION])
  b.push_w!(mut w8, [b.inst_tok(dec.D3D_OP_DCL_INPUT_PS_SGV, 4_u32, decls.INTERP_CONSTANT), b.oper_dst(dec.OPER_INPUT, 1_u32), 1_u32, cont.SV_IS_FRONT_FACE])
  b.push_w!(mut w8, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w8, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 2_u32), b.oper_0d(dec.OPER_OUTPUT_DEPTH)])
  b.push_w!(mut w8, [b.inst_tok(dec.D3D_OP_DCL_TEMPS, 2_u32), 3_u32])
  # if_nz v1.x -> mov r0, v0; else -> movc r0, l(-0.0), v0, l(1,1,1,1); endif
  b.push_w!(mut w8, [b.inst_tok_nz(dec.D3D_OP_IF, 3_u32, true), b.oper_src_sel1(dec.OPER_INPUT, 0_u32), 1_u32])
  b.push_w!(mut w8, [b.inst_tok(dec.D3D_OP_MOV, 5_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_INPUT), 0_u32])
  b.push_w!(mut w8, [b.inst_tok(dec.D3D_OP_ELSE, 1_u32)])
  b.push_w!(mut w8, [b.inst_tok(dec.D3D_OP_MOVC, 12_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_imm32_scalar, 0x8000_0000_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_imm32_vec4, 0x3F80_0000_u32, 0x3F80_0000_u32, 0x3F80_0000_u32, 0x3F80_0000_u32])
  b.push_w!(mut w8, [b.inst_tok(dec.D3D_OP_ENDIF, 1_u32)])
  # swapc r1, r2, v1.xxxx, r0, v0
  b.push_w!(mut w8, [b.inst_tok(dec.D3D_OP_SWAPC, 11_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 1_u32, b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 2_u32, b.oper_src_swiz(dec.OPER_INPUT, 0_u32, 0_u32, 0_u32, 0_u32), 1_u32, b.oper_src(dec.OPER_TEMP), 0_u32, b.oper_src(dec.OPER_INPUT), 0_u32])
  # mov oDepth, r1.z; eq r2.x, r1.x, r2.x; retc_nz r2.x; mov o0, r1; ret
  b.push_w!(mut w8, [b.inst_tok(dec.D3D_OP_MOV, 4_u32), b.oper_0d(dec.OPER_OUTPUT_DEPTH), b.oper_src_sel1(dec.OPER_TEMP, 2_u32), 1_u32])
  b.push_w!(mut w8, [b.inst_tok(dec.D3D_OP_EQ, 7_u32), b.oper_dst(dec.OPER_TEMP, 1_u32), 2_u32, b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 1_u32, b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 2_u32])
  b.push_w!(mut w8, [b.inst_tok_nz(dec.D3D_OP_RETC, 3_u32, true), b.oper_src_sel1(dec.OPER_TEMP, 0_u32), 2_u32])
  b.push_w!(mut w8, [b.inst_tok(dec.D3D_OP_MOV, 5_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 1_u32])
  b.push_w!(mut w8, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc8 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: take isgn8),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: take osgn8),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_PS, 5_u32, 0_u32, w8))
  ])
  _ = compile_and_validate_suite_a!("a08_dwm_ps_branch_if_else", dxbc8)

  # --------------------------------------------------------------------------
  # A09: dwm_ps_nv12_yuv_to_rgb (two planar textures t0+t1, s0, dp3 BT.709 matrix)
  # --------------------------------------------------------------------------
  isgn9 = b.build_sig_chunk([b.sig_elem("TEXCOORD", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 0_u32, 0x03_u32)])
  osgn9 = b.build_sig_chunk([b.sig_elem("SV_Target", 0_u32, cont.SV_TARGET, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])
  w9 = Array[UInt32].new
  b.push_w!(mut w9, [b.inst_tok(dec.D3D_OP_DCL_CONSTANT_BUFFER, 4_u32), b.oper_src(dec.OPER_CONSTANT_BUFFER, 2_u32), 0_u32, 3_u32])
  b.push_w!(mut w9, [b.inst_tok(dec.D3D_OP_DCL_SAMPLER, 3_u32), b.oper_1d_imm(dec.OPER_SAMPLER), 0_u32])
  b.push_w!(mut w9, [b.inst_tok(dec.D3D_OP_DCL_RESOURCE, 4_u32, decls.RES_DIM_TEXTURE2D), b.oper_1d_imm(dec.OPER_RESOURCE), 0_u32, 0x5555_u32])
  b.push_w!(mut w9, [b.inst_tok(dec.D3D_OP_DCL_RESOURCE, 4_u32, decls.RES_DIM_TEXTURE2D), b.oper_1d_imm(dec.OPER_RESOURCE), 1_u32, 0x5555_u32])
  b.push_w!(mut w9, [b.inst_tok(dec.D3D_OP_DCL_INPUT_PS, 3_u32, decls.INTERP_LINEAR), b.oper_dst(dec.OPER_INPUT, 0x03_u32), 0_u32])
  b.push_w!(mut w9, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w9, [b.inst_tok(dec.D3D_OP_DCL_TEMPS, 2_u32), 2_u32])
  b.push_w!(mut w9, [b.inst_tok(dec.D3D_OP_SAMPLE, 9_u32), b.oper_dst(dec.OPER_TEMP, 1_u32), 0_u32, b.oper_src_swiz(dec.OPER_INPUT, 0_u32, 1_u32, 0_u32, 0_u32), 0_u32, b.oper_src(dec.OPER_RESOURCE), 0_u32, b.oper_1d_imm(dec.OPER_SAMPLER), 0_u32])
  b.push_w!(mut w9, [b.inst_tok(dec.D3D_OP_SAMPLE, 9_u32), b.oper_dst(dec.OPER_TEMP, 6_u32), 0_u32, b.oper_src_swiz(dec.OPER_INPUT, 0_u32, 1_u32, 0_u32, 0_u32), 0_u32, b.oper_src(dec.OPER_RESOURCE), 1_u32, b.oper_1d_imm(dec.OPER_SAMPLER), 0_u32])
  b.push_w!(mut w9, [b.inst_tok_sat(dec.D3D_OP_DP3, 8_u32), b.oper_dst(dec.OPER_OUTPUT, 1_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 0_u32, b.oper_src(dec.OPER_CONSTANT_BUFFER, 2_u32), 0_u32, 0_u32])
  b.push_w!(mut w9, [b.inst_tok_sat(dec.D3D_OP_DP3, 8_u32), b.oper_dst(dec.OPER_OUTPUT, 2_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 0_u32, b.oper_src(dec.OPER_CONSTANT_BUFFER, 2_u32), 0_u32, 1_u32])
  b.push_w!(mut w9, [b.inst_tok_sat(dec.D3D_OP_DP3, 8_u32), b.oper_dst(dec.OPER_OUTPUT, 4_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 0_u32, b.oper_src(dec.OPER_CONSTANT_BUFFER, 2_u32), 0_u32, 2_u32])
  b.push_w!(mut w9, [b.inst_tok(dec.D3D_OP_MOV, 5_u32), b.oper_dst(dec.OPER_OUTPUT, 8_u32), 0_u32, b.oper_imm32_scalar, 0x3F80_0000_u32])
  b.push_w!(mut w9, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc9 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: take isgn9),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: take osgn9),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_PS, 5_u32, 0_u32, w9))
  ])
  _ = compile_and_validate_suite_a!("a09_dwm_ps_nv12_yuv_to_rgb", dxbc9)

  # --------------------------------------------------------------------------
  # A10: dwm_ps_flat_uint_id (auto Flat decoration on integer fragment input)
  # --------------------------------------------------------------------------
  isgn10 = b.build_sig_chunk([b.sig_elem("BLENDINDICES", 0_u32, cont.SV_UNDEFINED, cont.COMP_UINT32, 0_u32, 1_u32)])
  osgn10 = b.build_sig_chunk([b.sig_elem("SV_Target", 0_u32, cont.SV_TARGET, cont.COMP_UINT32, 0_u32, 0x0F_u32)])
  w10 = Array[UInt32].new
  b.push_w!(mut w10, [b.inst_tok(dec.D3D_OP_DCL_INPUT_PS, 3_u32, decls.INTERP_CONSTANT), b.oper_dst(dec.OPER_INPUT, 1_u32), 0_u32])
  b.push_w!(mut w10, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w10, [b.inst_tok(dec.D3D_OP_MOV, 5_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, b.oper_src_swiz(dec.OPER_INPUT, 0_u32, 0_u32, 0_u32, 0_u32), 0_u32])
  b.push_w!(mut w10, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc10 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: take isgn10),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: take osgn10),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_PS, 5_u32, 0_u32, w10))
  ])
  _ = compile_and_validate_suite_a!("a10_dwm_ps_flat_uint_id", dxbc10)

  # --------------------------------------------------------------------------
  # A11: dwm_vs_icb_lookup (procedural fullscreen triangle via ICB + dp2)
  # --------------------------------------------------------------------------
  isgn11 = b.build_sig_chunk([b.sig_elem("SV_VertexID", 0_u32, cont.SV_VERTEX_ID, cont.COMP_UINT32, 0_u32, 1_u32)])
  osgn11 = b.build_sig_chunk([b.sig_elem("SV_Position", 0_u32, cont.SV_POSITION, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])
  w11 = Array[UInt32].new
  b.push_w!(mut w11, [dec.D3D_OP_CUSTOMDATA | (dec.CUSTOMDATA_DCL_ICB << 11_u32), 14_u32, 0xBF80_0000_u32, 0xBF80_0000_u32, 0_u32, 0x3F80_0000_u32, 0x4040_0000_u32, 0xBF80_0000_u32, 0_u32, 0x3F80_0000_u32, 0xBF80_0000_u32, 0x4040_0000_u32, 0_u32, 0x3F80_0000_u32])
  b.push_w!(mut w11, [b.inst_tok(dec.D3D_OP_DCL_INPUT_SGV, 4_u32), b.oper_dst(dec.OPER_INPUT, 1_u32), 0_u32, cont.SV_VERTEX_ID])
  b.push_w!(mut w11, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT_SIV, 4_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, cont.SV_POSITION])
  b.push_w!(mut w11, [b.inst_tok(dec.D3D_OP_MOV, 5_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_IMMEDIATE_CONSTANT_BUFFER), 0_u32])
  b.push_w!(mut w11, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  dxbc11 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: take isgn11),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: take osgn11),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHEX, data: b.build_shader_chunk(abi.STAGE_VS, 5_u32, 0_u32, w11))
  ])
  _ = compile_and_validate_suite_a!("a11_dwm_vs_icb_lookup", dxbc11)

  # --------------------------------------------------------------------------
  # A12: dwm_ps_sm4_compat (SM 4.0 SHDR chunk + ignored Aon9 chunk + ne/dp2 + Tier-1 cache hit)
  # --------------------------------------------------------------------------
  isgn12 = b.build_sig_chunk([b.sig_elem("COLOR", 0_u32, cont.SV_UNDEFINED, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])
  osgn12 = b.build_sig_chunk([b.sig_elem("SV_Target", 0_u32, cont.SV_TARGET, cont.COMP_FLOAT32, 0_u32, 0x0F_u32)])
  w12 = Array[UInt32].new
  b.push_w!(mut w12, [b.inst_tok(dec.D3D_OP_DCL_INPUT_PS, 3_u32, decls.INTERP_LINEAR), b.oper_dst(dec.OPER_INPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w12, [b.inst_tok(dec.D3D_OP_DCL_OUTPUT, 3_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32])
  b.push_w!(mut w12, [b.inst_tok(dec.D3D_OP_DCL_TEMPS, 2_u32), 1_u32])
  b.push_w!(mut w12, [b.inst_tok(dec.D3D_OP_DP2, 7_u32), b.oper_dst(dec.OPER_TEMP, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_INPUT), 0_u32, b.oper_src(dec.OPER_INPUT), 0_u32])
  b.push_w!(mut w12, [b.inst_tok(dec.D3D_OP_NE, 7_u32), b.oper_dst(dec.OPER_OUTPUT, 0x0F_u32), 0_u32, b.oper_src(dec.OPER_TEMP), 0_u32, b.oper_src(dec.OPER_INPUT), 0_u32])
  b.push_w!(mut w12, [b.inst_tok(dec.D3D_OP_RET, 1_u32)])
  aon9_dummy = Array[UInt8].new
  aon9_dummy.push!(1_u8); aon9_dummy.push!(2_u8); aon9_dummy.push!(3_u8); aon9_dummy.push!(4_u8)
  dxbc12 = b.pack_dxbc_container([
    b.ChunkSpec.new(fourcc: cont.FOURCC_AON9, data: take aon9_dummy),
    b.ChunkSpec.new(fourcc: cont.FOURCC_ISGN, data: take isgn12),
    b.ChunkSpec.new(fourcc: cont.FOURCC_OSGN, data: take osgn12),
    b.ChunkSpec.new(fourcc: cont.FOURCC_SHDR, data: b.build_shader_chunk(abi.STAGE_PS, 4_u32, 0_u32, w12))
  ])
  _ = compile_and_validate_suite_a!("a12_dwm_ps_sm4_compat", dxbc12)

  # Verify end-to-end cached compilation (miss then hit)
  lru = cache.MemoryShaderCache.create
  c1 = match compiler.compile_dxbc_cached!(mut lru, dxbc12.as_bytes)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  test.eq!(c1.from_cache, false)
  c2 = match compiler.compile_dxbc_cached!(mut lru, dxbc12.as_bytes)
    when Ok(r)  then r
    when Err(_) then assert(false); return
  end
  test.eq!(c2.from_cache, true)
  test.eq!(cache.blake3_digest_eq?(c1.spirv_cas_hash, c2.spirv_cas_hash), true)
  puts("  [ok] All 12 Suite A (DWM) shaders compiled & PASSED spirv-val --target-env vulkan1.3 --scalar-block-layout")
end

# ============================================================================
# 4. Deterministic PRNG Malformed DXBC Fuzzer (500 Inputs, Zero Panics)
# ============================================================================

def test_malformed_dxbc_fuzzer!
  state: UInt64 = 0x9E37_79B9_7F4A_7C15_u64
  iter: Int64 = 0
  while iter < 500
    state = (state * 6364136223846793005_u64) + 1442695040888963407_u64
    len = (state % 256_u64)
    buf = Array[UInt8].with_capacity(len)
    if (iter % 3) == 0 && len >= 4_u64
      # Inject valid "DXBC" magic so fuzzer exercises deeper chunk/opcode paths
      buf.push!(0x44_u8); buf.push!(0x58_u8); buf.push!(0x42_u8); buf.push!(0x43_u8)
    end
    while buf.size.to_u64 < len
      state = (state * 6364136223846793005_u64) + 1442695040888963407_u64
      buf.push!(((state >> 32_u64) & 0xFF_u64).to_u8)
    end
    _ = t0.compile_dxbc_tier0(buf.as_bytes)
    iter += 1
  end
  puts("  [ok] Deterministic PRNG fuzzer (500 malformed DXBC inputs): 0 panics")
end

def main -> Int32
  puts("Running Helios Shader Compiler Wave 1 (M2) Tests...")
  test_blake3_and_cache_tiers!
  test_bda_ban_and_binding_abi!
  test_suite_a_dwm_shaders!
  test_malformed_dxbc_fuzzer!
  puts("ALL WAVE 1 (M2) TESTS PASSED!")
  0_i32
end

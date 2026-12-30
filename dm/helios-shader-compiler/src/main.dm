# Helios Shader Compiler — Package Entrypoint & Cross-Module Formal Verification Theorems
# Owns:    Public shader compiler facade, cached compile API, and specs.lock composition theorems
# Flow:    UMD11 / OGL / UMD12 / CI -> HeliosShaderCompiler -> DXBC / GLSL / DXIL -> Logical SPIR-V
# Safety:  100% pure Demantoid (ZERO Ffi/Unsafe/Fs/Net/Process — dm audit --strict-ffi --check-caps clean)

module HeliosShaderCompiler

import spirv_ops as ops
import spirv_verify as verify
import spirv_types as types
import spirv_emit as emit
import shader_cache as cache
import binding_abi as abi
import dxbc_container as dxbc_cont
import dxbc_decode as dxbc_dec
import dxbc_decls as dxbc_decls
import dxbc_lower_t0 as dxbc_t0
import dxbc_lower_t1 as dxbc_t1
import dxbc_lower_t2 as dxbc_t2
import glsl_preproc as glsl_pp
import glsl_lex as glsl_lex
import glsl_layout as glsl_lay
import glsl_parse as glsl_parse
import glsl_sema as glsl_sema
import glsl_lower as glsl_low
import llvm_bitstream as llvm_bc
import dxil_container as dxil_cont
import dxil_root_sig as dxil_rsig
import dxil_ir as dxil_ir
import dxil_cfg_structurize as dxil_cfg
import dxil_ops as dxil_ops

# ============================================================================
# 1. Cross-Module Formally Verified Composition Theorems (Locked in specs.lock)
# ============================================================================

# Proves SPIR-V word packing + UTF-8 literal padding + §2.4 section monotonicity + BDA ban composition.
pub verified total def verify_spirv_emitter_core_invariants?(
  opcode: UInt32,
  word_count: UInt32,
  str_bytes: UInt64,
  id: UInt32,
  id_bound: UInt32
) -> res: Bool
  requires word_count >= 1_u32 && word_count <= 65535_u32
  requires opcode <= 65535_u32
  requires str_bytes <= 1048576_u64
  requires id >= 1_u32 && id < id_bound
  ensures  res == true

  w0 = ops.spv_pack_word0(word_count, opcode)
  nw = ops.spv_utf8_word_count(str_bytes)
  sec_cap = verify.spirv_section_rank(ops.OP_CAPABILITY, false)
  sec_mm = verify.spirv_section_rank(ops.OP_MEMORY_MODEL, false)
  sec_ep = verify.spirv_section_rank(ops.OP_ENTRY_POINT, false)
  (w0 / 65536_u32) == word_count &&
  (w0 % 65536_u32) == opcode &&
  nw * 4_u64 > str_bytes &&
  verify.spirv_id_in_bound?(id, id_bound) &&
  verify.spirv_section_monotonic?(sec_cap, sec_mm) &&
  verify.spirv_section_monotonic?(sec_mm, sec_ep) &&
  !verify.spirv_inst_forbids_bda?(ops.OP_MEMORY_MODEL, ops.ADDR_MODEL_LOGICAL) &&
  verify.spirv_inst_forbids_bda?(ops.OP_CAPABILITY, ops.CAP_FORBIDDEN_PHYS_SB_ADDRS)
end

# Proves descriptor binding injectivity & <= 4-set guarantee across all DXBC stages and ABIs.
pub verified total def verify_descriptor_abi_composition?(
  s1: UInt32, k1: UInt32, r1: UInt32,
  s2: UInt32, k2: UInt32, r2: UInt32,
  abi_tag: UInt32
) -> res: Bool
  requires s1 <= 4_u32 && s2 <= 4_u32
  requires abi.dxbc_reg_in_range?(k1, r1) && abi.dxbc_reg_in_range?(k2, r2)
  requires (s1 >= 2_u32 ==> k1 <= 2_u32) && (s2 >= 2_u32 ==> k2 <= 2_u32)
  requires !(s1 == s2 && k1 == k2 && r1 == r2)
  requires abi_tag <= 3_u32
  ensures  res == true

  abi.verify_dxbc_gfx_binding_injective?(s1, k1, r1, s2, k2, r2) &&
  abi.dxbc_descriptor_set(s1) < 4_u32 &&
  abi.dxbc_descriptor_set(s2) < 4_u32 &&
  abi.abi_max_sets(abi_tag) <= 4_u32
end

# Proves DXBC container bounds, instruction stepping, and HLSC/LRU cache byte accounting compose safely.
pub verified total def verify_dxbc_and_cache_bounds?(
  total_dwords: UInt64,
  pos: UInt64,
  inst_len: UInt64,
  spirv_len: UInt64,
  meta_len: UInt64
) -> res: Bool
  requires total_dwords <= 4194304_u64 && pos <= total_dwords
  requires inst_len >= 1_u64 && inst_len <= total_dwords - pos
  requires spirv_len >= 20_u64 && spirv_len <= 16777216_u64 && (spirv_len % 4_u64) == 0_u64
  requires meta_len <= 1048576_u64
  ensures  res == true

  step_ok = dxbc_dec.dxbc_inst_step_valid?(pos, inst_len, total_dwords)
  spv_ok = verify.spirv_byte_len_valid?(spirv_len)
  hlsc_sz = cache.hlsc_total_bytes(spirv_len, meta_len)
  cap = cache.lru_clamp_capacity(67108864_u64)
  step_ok && spv_ok && hlsc_sz == 96_u64 + spirv_len + meta_len && cap == 67108864_u64
end

# Proves Wave 2 Tier-1/Tier-2 arithmetic, shift mask, udiv div-by-zero, sync & structured stride composition.
pub verified total def verify_dxbc_tier12_invariants?(
  raw_shift: UInt32,
  divisor: UInt32,
  struct_idx: UInt32,
  stride_bytes: UInt32,
  byte_offset: UInt32,
  cp: UInt32
) -> res: Bool
  requires stride_bytes >= 4_u32 && stride_bytes <= 2048_u32 && (stride_bytes % 4_u32) == 0_u32
  requires struct_idx <= 1048576_u32 && byte_offset <= 2048_u32
  ensures  res == true

  sh = dxbc_t1.dxbc_shift_mask31(raw_shift)
  sd = dxbc_t1.dxbc_safe_udiv_divisor(divisor)
  dw = dxbc_t2.dxbc_structured_dword_index(struct_idx, stride_bytes, byte_offset)
  ccp = dxbc_t2.dxbc_clamp_tess_cp(cp)
  sem = dxbc_t2.dxbc_sync_mem_semantics(10_u32) # bit1 (TGSM) | bit3 (UAV global)
  sh < 32_u32 && sd >= 1_u32 && dw == struct_idx * (stride_bytes / 4_u32) + byte_offset / 4_u32 &&
  ccp >= 1_u32 && ccp <= 32_u32 && (sem & 0x0140_u32) == 0x0140_u32
end

# Proves Wave 3 GLSL std140 / std430 layout alignment & strict monotonic member placement.
pub verified total def verify_glsl_layout_invariants?(
  cursor: UInt64,
  al: UInt64,
  sz: UInt64
) -> res: Bool
  requires cursor <= 8388608_u64
  requires al == 4_u64 || al == 8_u64 || al == 16_u64
  requires sz >= 4_u64 && sz <= 64_u64
  ensures  res == true

  off = glsl_lay.glsl_place_member_offset(cursor, al)
  nxt = glsl_lay.glsl_place_member_next(cursor, al, sz)
  st140 = glsl_lay.glsl_array_stride_from(sz, al, glsl_lay.LAYOUT_STD140)
  off >= cursor && nxt > cursor && (off % al) == 0_u64 && (st140 % 16_u64) == 0_u64
end

# Proves Wave 4 LLVM 3.7 bit-cursor, DXIL 4-set root signature & CFG structurizer invariants compose safely.
pub verified total def verify_dxil_bitstream_and_cfg_invariants?(
  bit_pos: UInt64,
  total_bits: UInt64,
  rs_kind: UInt32,
  num_blocks: UInt32,
  rpo_pos: UInt32
) -> res: Bool
  requires bit_pos <= total_bits && total_bits <= 134217728_u64
  requires rs_kind <= 3_u32
  requires num_blocks >= 1_u32 && num_blocks <= 65535_u32 && rpo_pos < num_blocks
  ensures  res == true

  al_pos = llvm_bc.bit_cursor_align32(bit_pos)
  vbr_p = llvm_bc.vbr_payload_bits(6_u32)
  vk_set = dxil_rsig.dxil_root_sig_set_for_kind(rs_kind)
  pc_ok = dxil_rsig.dxil_push_const_bytes_valid?(128_u32)
  rpo_ok = dxil_cfg.cfg_rpo_index_valid?(rpo_pos, num_blocks)
  irred = dxil_cfg.cfg_scc_is_irreducible?(2_u32)
  (al_pos % 32_u64) == 0_u64 && vbr_p == 5_u32 && vk_set < 4_u32 && pc_ok && rpo_ok && irred
end

# ============================================================================
# 2. Public Compiler Entrypoints (Tier-1 Cached & Uncached)
# ============================================================================

pub struct CompiledShaderResult
  cache_key: FixedArray[UInt8, 32]
  spirv_cas_hash: FixedArray[UInt8, 32]
  spirv_bytes: Array[UInt8]
  manifest_bytes: Array[UInt8]
  from_cache: Bool
end

pub def compile_dxbc_cached!(
  mut lru: cache.MemoryShaderCache,
  dxbc_bytes: Bytes,
  spirv_ver: UInt32 = ops.SPIRV_VERSION_1_5,
  caps_mask: UInt64 = 0_u64,
  compile_options: UInt64 = 0_u64
) -> Result[CompiledShaderResult, dxbc_t0.LowerError]
  abi_hash = abi.abi_fingerprint_blake3(abi.ABI_DXBC_GFX)
  key = cache.compute_shader_cache_key(
    cache.FRONTEND_TAG_DXBC,
    spirv_ver,
    caps_mask,
    abi_hash,
    compile_options,
    dxbc_bytes
  )

  match lru.get!(key)
    when Some(hit)
      ck = hit.cache_key
      ch = hit.spirv_cas_hash
      sb = hit.spirv_bytes
      mb = hit.meta_bytes
      return Ok(CompiledShaderResult.new(
        cache_key: ck,
        spirv_cas_hash: ch,
        spirv_bytes: take sb,
        manifest_bytes: take mb,
        from_cache: true
      ))
    when None then ()
  end

  lowered = try dxbc_t2.compile_dxbc_full(dxbc_bytes, spirv_ver)
  meta = lowered.manifest.to_le_bytes
  cas_hash = cache.compute_host_spirv_cas_hash(lowered.spirv_bytes.as_bytes)

  entry = cache.HlscEntry.new(
    cache_key: key,
    spirv_cas_hash: cas_hash,
    spirv_bytes: take lowered.spirv_bytes,
    meta_bytes: take meta
  )
  lru.put!(entry)

  eb = entry.spirv_bytes
  em = entry.meta_bytes
  Ok(CompiledShaderResult.new(
    cache_key: key,
    spirv_cas_hash: cas_hash,
    spirv_bytes: take eb,
    manifest_bytes: take em,
    from_cache: false
  ))
end

pub def compile_glsl_cached!(
  mut lru: cache.MemoryShaderCache,
  source: StrView,
  stage: UInt32,
  opts: glsl_low.GlslCompileOptions = glsl_low.GlslCompileOptions.default,
  caps_mask: UInt64 = 0_u64
) -> Result[CompiledShaderResult, glsl_low.GlslCompileError]
  abi_hash = abi.abi_fingerprint_blake3(abi.ABI_GLSL)
  opt_bits: UInt64 = stage.to_u64 |
    (if opts.remap_depth_neg1_to_01 then 16_u64 else 0_u64 end) |
    (if opts.flip_y_default_fbo then 32_u64 else 0_u64 end) |
    (if opts.emit_default_point_size then 64_u64 else 0_u64 end)
  key = cache.compute_shader_cache_key(
    cache.FRONTEND_TAG_GLSL,
    opts.spirv_ver,
    caps_mask,
    abi_hash,
    opt_bits,
    source.as_bytes
  )

  match lru.get!(key)
    when Some(hit)
      ck = hit.cache_key
      ch = hit.spirv_cas_hash
      sb = hit.spirv_bytes
      mb = hit.meta_bytes
      return Ok(CompiledShaderResult.new(
        cache_key: ck,
        spirv_cas_hash: ch,
        spirv_bytes: take sb,
        manifest_bytes: take mb,
        from_cache: true
      ))
    when None then ()
  end

  compiled = try glsl_low.compile_glsl(source, stage, opts)
  meta = compiled.manifest.to_le_bytes
  cas_hash = cache.compute_host_spirv_cas_hash(compiled.spirv_bytes.as_bytes)

  entry = cache.HlscEntry.new(
    cache_key: key,
    spirv_cas_hash: cas_hash,
    spirv_bytes: take compiled.spirv_bytes,
    meta_bytes: take meta
  )
  lru.put!(entry)

  eb = entry.spirv_bytes
  em = entry.meta_bytes
  Ok(CompiledShaderResult.new(
    cache_key: key,
    spirv_cas_hash: cas_hash,
    spirv_bytes: take eb,
    manifest_bytes: take em,
    from_cache: false
  ))
end

pub def compile_dxil_cached!(
  mut lru: cache.MemoryShaderCache,
  dxil_bytes: Bytes,
  spirv_ver: UInt32 = ops.SPIRV_VERSION_1_5,
  caps_mask: UInt64 = 0_u64,
  compile_options: UInt64 = 0_u64
) -> Result[CompiledShaderResult, dxil_ops.DxilCompileError]
  abi_hash = abi.abi_fingerprint_blake3(abi.ABI_DXIL_ROOT_SIG)
  key = cache.compute_shader_cache_key(
    cache.FRONTEND_TAG_DXIL,
    spirv_ver,
    caps_mask,
    abi_hash,
    compile_options,
    dxil_bytes
  )

  match lru.get!(key)
    when Some(hit)
      ck = hit.cache_key
      ch = hit.spirv_cas_hash
      sb = hit.spirv_bytes
      mb = hit.meta_bytes
      return Ok(CompiledShaderResult.new(
        cache_key: ck,
        spirv_cas_hash: ch,
        spirv_bytes: take sb,
        manifest_bytes: take mb,
        from_cache: true
      ))
    when None then ()
  end

  compiled = try dxil_ops.compile_dxil(dxil_bytes, spirv_ver)
  meta = compiled.manifest.to_le_bytes
  cas_hash = cache.compute_host_spirv_cas_hash(compiled.spirv_bytes.as_bytes)

  entry = cache.HlscEntry.new(
    cache_key: key,
    spirv_cas_hash: cas_hash,
    spirv_bytes: take compiled.spirv_bytes,
    meta_bytes: take meta
  )
  lru.put!(entry)

  eb = entry.spirv_bytes
  em = entry.meta_bytes
  Ok(CompiledShaderResult.new(
    cache_key: key,
    spirv_cas_hash: cas_hash,
    spirv_bytes: take eb,
    manifest_bytes: take em,
    from_cache: false
  ))
end

#[cfg(not(test))]
def main -> Int32
  ok = verify_spirv_emitter_core_invariants?(ops.OP_F_ADD, 5_u32, 4_u64, 1_u32, 16_u32) &&
       verify_descriptor_abi_composition?(abi.STAGE_PS, abi.RES_SRV, 0_u32, abi.STAGE_VS, abi.RES_SRV, 0_u32, abi.ABI_DXBC_GFX) &&
       verify_dxbc_and_cache_bounds?(100_u64, 2_u64, 4_u64, 256_u64, 64_u64) &&
       verify_dxbc_tier12_invariants?(37_u32, 0_u32, 4_u32, 16_u32, 8_u32, 3_u32) &&
       verify_glsl_layout_invariants?(12_u64, 16_u64, 16_u64) &&
       verify_dxil_bitstream_and_cfg_invariants?(17_u64, 1024_u64, 2_u32, 4_u32, 3_u32)
  if !ok
    puts("helios-shader-compiler: self-check failed")
    return 1_i32
  end
  # Quick BLAKE3 empty-input official vector check:
  # af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262
  h0 = cache.blake3_hex("".as_bytes)
  if h0 != "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
    puts("helios-shader-compiler: BLAKE3 empty vector mismatch: #{h0}")
    return 1_i32
  end
  puts("helios-shader-compiler v0.1.0 (pure Demantoid): SPIR-V emitter, DXBC T0, ABI & BLAKE3 OK")
  0_i32
end

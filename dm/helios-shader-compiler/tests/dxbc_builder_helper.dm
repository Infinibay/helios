# Test Helper — Spec-Exact DXBC SM 4.0/5.0/5.1 Binary Assembler for Golden Shader Suites A/B/C
# Owns:    Encodes authentic DXBC headers, ISGN/ISG1/OSGN/OSG1, SHDR/SHEX, Aon9 chunks & tokens

module DxbcTestBuilder

import src.shader_cache as cache
import src.dxbc_container as cont
import src.dxbc_decode as dec

pub struct SigDef
  name: String
  sem_idx: UInt32
  sys_val: UInt32
  comp_type: UInt32
  reg: UInt32
  mask: UInt32
end

pub def sig_elem(name: StrView, sem_idx: UInt32, sys_val: UInt32, comp_type: UInt32, reg: UInt32, mask: UInt32) -> SigDef
  SigDef.new(name: name.to_string, sem_idx: sem_idx, sys_val: sys_val, comp_type: comp_type, reg: reg, mask: mask)
end

pub def build_sig_chunk(elems: Array[SigDef]) -> Array[UInt8]
  # ISGN/OSGN v0 format: u32 count, u32 8, then count * 24B entries, then null-terminated string table
  hdr_and_entries: UInt32 = 8_u32 + elems.size.to_u32 * 24_u32
  str_tbl = Array[UInt8].new
  name_offs = Array[UInt32].with_capacity(elems.size.to_u64)

  i: Int64 = 0
  while i < elems.size
    name_offs.push!(hdr_and_entries + str_tbl.size.to_u32)
    nm = elems[i].name
    k: Int64 = 0
    while k < nm.byte_len
      str_tbl.push!(nm[k])
      k += 1
    end
    str_tbl.push!(0_u8)
    i += 1
  end
  # Pad string table to 4-byte boundary
  while (str_tbl.size % 4) != 0
    str_tbl.push!(0_u8)
  end

  out = Array[UInt8].with_capacity((hdr_and_entries + str_tbl.size.to_u32).to_u64)
  cache.push_le_u32!(mut out, elems.size.to_u32)
  cache.push_le_u32!(mut out, 8_u32)
  i = 0
  while i < elems.size
    e = elems[i]
    cache.push_le_u32!(mut out, name_offs[i])
    cache.push_le_u32!(mut out, e.sem_idx)
    cache.push_le_u32!(mut out, e.sys_val)
    cache.push_le_u32!(mut out, e.comp_type)
    cache.push_le_u32!(mut out, e.reg)
    cache.push_le_u32!(mut out, (e.mask & 0x0F_u32) | ((e.mask & 0x0F_u32) << 8_u32))
    i += 1
  end
  i = 0
  while i < str_tbl.size
    out.push!(str_tbl[i])
    i += 1
  end
  out
end

pub def build_shader_chunk(shader_type: UInt32, major: UInt32, minor: UInt32, inst_words: Array[UInt32]) -> Array[UInt8]
  total_dwords = 2_u32 + inst_words.size.to_u32
  ver_tok = (shader_type << 16_u32) | (major << 4_u32) | minor
  out = Array[UInt8].with_capacity((total_dwords * 4_u32).to_u64)
  cache.push_le_u32!(mut out, ver_tok)
  cache.push_le_u32!(mut out, total_dwords)
  i: Int64 = 0
  while i < inst_words.size
    cache.push_le_u32!(mut out, inst_words[i])
    i += 1
  end
  out
end

pub struct ChunkSpec
  fourcc: UInt32
  data: Array[UInt8]
end

pub def pack_dxbc_container(chunks: Array[ChunkSpec]) -> Array[UInt8]
  n = chunks.size.to_u32
  first_off = 32_u32 + n * 4_u32
  offs = Array[UInt32].with_capacity(n.to_u64)
  cur = first_off
  i: Int64 = 0
  while i < chunks.size
    offs.push!(cur)
    cur += 8_u32 + chunks[i].data.size.to_u32
    i += 1
  end
  total_size = cur

  out = Array[UInt8].with_capacity(total_size.to_u64)
  cache.push_le_u32!(mut out, cont.DXBC_MAGIC)
  # 16-byte checksum placeholder
  for k in 0...16
    out.push!(0_u8)
  end
  cache.push_le_u32!(mut out, 1_u32)
  cache.push_le_u32!(mut out, total_size)
  cache.push_le_u32!(mut out, n)
  i = 0
  while i < offs.size
    cache.push_le_u32!(mut out, offs[i])
    i += 1
  end
  i = 0
  while i < chunks.size
    cache.push_le_u32!(mut out, chunks[i].fourcc)
    cache.push_le_u32!(mut out, chunks[i].data.size.to_u32)
    d = chunks[i].data
    j: Int64 = 0
    while j < d.size
      out.push!(d[j])
      j += 1
    end
    i += 1
  end
  out
end

# ============================================================================
# Instruction & Operand Token Encoders
# ============================================================================

pub def inst_tok(opcode: UInt32, length: UInt32, controls: UInt32 = 0_u32, ext: Bool = false) -> UInt32
  e: UInt32 = if ext then 0x8000_0000_u32 else 0_u32 end
  (opcode & 0x7FF_u32) | ((controls & 0x1FFF_u32) << 11_u32) | ((length & 0x7F_u32) << 24_u32) | e
end

pub def inst_tok_sat(opcode: UInt32, length: UInt32) -> UInt32
  inst_tok(opcode, length, 4_u32, false) # bit 13 = bit 2 of controls (11+2=13)
end

pub def inst_tok_nz(opcode: UInt32, length: UInt32, nonzero: Bool) -> UInt32
  ctrl: UInt32 = if nonzero then 128_u32 else 0_u32 end # bit 18 = bit 7 of controls (11+7=18)
  inst_tok(opcode, length, ctrl, false)
end

pub def ext_sample_offset(u: UInt32, v: UInt32, w: UInt32) -> UInt32
  1_u32 | ((u & 0x0F_u32) << 9_u32) | ((v & 0x0F_u32) << 13_u32) | ((w & 0x0F_u32) << 17_u32)
end

pub def oper_dst(oper_type: UInt32, mask: UInt32, index_dim: UInt32 = 1_u32) -> UInt32
  # num_comps=2 (4-comp), sel_mode=0 (MASK), idx_rep=0 (IMM32)
  2_u32 | ((mask & 0x0F_u32) << 4_u32) | ((oper_type & 0xFF_u32) << 12_u32) | ((index_dim & 0x3_u32) << 20_u32)
end

pub def oper_src_swiz(oper_type: UInt32, s0: UInt32, s1: UInt32, s2: UInt32, s3: UInt32, index_dim: UInt32 = 1_u32, ext: Bool = false) -> UInt32
  e: UInt32 = if ext then 0x8000_0000_u32 else 0_u32 end
  sw = (s0 & 3_u32) | ((s1 & 3_u32) << 2_u32) | ((s2 & 3_u32) << 4_u32) | ((s3 & 3_u32) << 6_u32)
  2_u32 | (1_u32 << 2_u32) | (sw << 4_u32) | ((oper_type & 0xFF_u32) << 12_u32) | ((index_dim & 0x3_u32) << 20_u32) | e
end

pub def oper_src(oper_type: UInt32, index_dim: UInt32 = 1_u32, ext: Bool = false) -> UInt32
  oper_src_swiz(oper_type, 0_u32, 1_u32, 2_u32, 3_u32, index_dim, ext)
end

pub def oper_src_sel1(oper_type: UInt32, comp: UInt32, index_dim: UInt32 = 1_u32) -> UInt32
  2_u32 | (2_u32 << 2_u32) | ((comp & 3_u32) << 4_u32) | ((oper_type & 0xFF_u32) << 12_u32) | ((index_dim & 0x3_u32) << 20_u32)
end

pub def oper_ext_mod(modifier: UInt32) -> UInt32
  1_u32 | ((modifier & 0xFF_u32) << 6_u32)
end

pub def oper_imm32_vec4 -> UInt32
  2_u32 | (dec.OPER_IMMEDIATE32 << 12_u32)
end

pub def oper_imm32_scalar -> UInt32
  1_u32 | (dec.OPER_IMMEDIATE32 << 12_u32)
end

pub def oper_0d(oper_type: UInt32) -> UInt32
  # 0-comp 0D operand (e.g., oDepth, null, etc.)
  (oper_type & 0xFF_u32) << 12_u32
end

pub def oper_1d_imm(oper_type: UInt32) -> UInt32
  # 0-comp 1D operand (e.g. dcl_sampler s0, dcl_resource t0)
  ((oper_type & 0xFF_u32) << 12_u32) | (1_u32 << 20_u32)
end

pub def push_w!(mut dst: Array[UInt32], ws: Array[UInt32])
  i: Int64 = 0
  while i < ws.size
    dst.push!(ws[i])
    i += 1
  end
end

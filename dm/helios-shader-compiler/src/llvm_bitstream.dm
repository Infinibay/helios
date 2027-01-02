# Helios Shader Compiler — LLVM 3.7 LSB-First Bitstream Reader (DXIL Frontend)
# Owns:    Formally verified bit-cursor bounds & VBR termination, LLVM 3.7 bitcode container/wrapper,
#          BLOCKINFO abbrev inheritance, FIXED/VBR/ARRAY/CHAR6/BLOB operand decoding
# Safety:  100% pure Demantoid (zero FFI/Unsafe/Fs); malformed bitcode returns Err cleanly (0 panics)

module HeliosShaderLlvmBitstream

import shader_cache as cache

pub const LLVM_BC_MAGIC: UInt32 = 0xDEC0_4342_u32     # "BC\xC0\xDE"
pub const LLVM_WRAPPER_MAGIC: UInt32 = 0x0B17_C0DE_u32

# Standard LLVM bitstream abbreviation IDs
pub const ABBREV_END_BLOCK: UInt32 = 0_u32
pub const ABBREV_ENTER_SUBBLOCK: UInt32 = 1_u32
pub const ABBREV_DEFINE_ABBREV: UInt32 = 2_u32
pub const ABBREV_UNABBREV_RECORD: UInt32 = 3_u32
pub const ABBREV_FIRST_USER: UInt32 = 4_u32

# Abbreviation operand encodings
pub const ENC_FIXED: UInt32 = 1_u32
pub const ENC_VBR: UInt32 = 2_u32
pub const ENC_ARRAY: UInt32 = 3_u32
pub const ENC_CHAR6: UInt32 = 4_u32
pub const ENC_BLOB: UInt32 = 5_u32

# Standard LLVM 3.7 Block IDs
pub const BLOCK_BLOCKINFO: UInt32 = 0_u32
pub const BLOCK_MODULE: UInt32 = 8_u32
pub const BLOCK_PARAMATTR: UInt32 = 9_u32
pub const BLOCK_CONSTANTS: UInt32 = 11_u32
pub const BLOCK_FUNCTION: UInt32 = 12_u32
pub const BLOCK_VALUE_SYMTAB: UInt32 = 14_u32
pub const BLOCK_METADATA: UInt32 = 15_u32
pub const BLOCK_METADATA_ATTACHMENT: UInt32 = 16_u32
pub const BLOCK_TYPE: UInt32 = 17_u32

pub enum BitstreamError =
  | TruncatedStream
  | BadBitcodeMagic(UInt32)
  | InvalidAbbrevId(UInt32)
  | InvalidBitWidth(UInt32)
  | VbrOverflow
  | BlockDepthExceeded
  | UnexpectedEof

# ============================================================================
# 1. Formally Verified Bit-Cursor Bounds & VBR Kernels (<60 LOC each)
# ============================================================================

pub verified total def bit_cursor_can_read?(bit_pos: UInt64, width: UInt64, total_bits: UInt64) -> res: Bool
  requires bit_pos <= total_bits && total_bits <= 134217728_u64
  ensures  res == (width <= 64_u64 && width <= total_bits - bit_pos)

  width <= 64_u64 && width <= total_bits - bit_pos
end

pub verified total def bit_cursor_align32(bit_pos: UInt64) -> res: UInt64
  requires bit_pos <= 134217728_u64
  ensures  res >= bit_pos
  ensures  res < bit_pos + 32_u64
  ensures  (res % 32_u64) == 0_u64

  rem = bit_pos % 32_u64
  if rem == 0_u64 then bit_pos else bit_pos + (32_u64 - rem) end
end

pub verified total def vbr_payload_bits(width: UInt32) -> res: UInt32
  requires width >= 2_u32 && width <= 32_u32
  ensures  res == width - 1_u32
  ensures  res >= 1_u32 && res <= 31_u32

  width - 1_u32
end

# Verified VBR step bound: proves every VBR iteration advances bit_pos by `width >= 2` bits
# and terminates in at most `max_chunks <= 16` chunks.
pub verified total def vbr_chunks_bounded(bit_pos: UInt64, width: UInt64, total_bits: UInt64) -> res: UInt64
  requires bit_pos <= total_bits && total_bits <= 134217728_u64
  requires width >= 2_u64 && width <= 32_u64
  ensures  res <= 16_u64

  pos = bit_pos
  chunks: UInt64 = 0_u64
  while chunks < 16_u64 && bit_cursor_can_read?(pos, width, total_bits)
    invariant chunks <= 16_u64
    invariant pos <= total_bits
    decreases 16_u64 - chunks

    pos += width
    chunks += 1_u64
  end
  chunks
end

pub verified total def svbr_to_i64(raw: Int64) -> res: Int64
  requires raw >= 0 && raw <= 4294967295
  ensures  ((raw % 2) == 0 ==> res == raw / 2 && res >= 0)
  ensures  ((raw % 2) != 0 ==> res == -(raw / 2) && res <= 0)

  mag = raw / 2
  if (raw % 2) == 0
    mag
  else
    0 - mag
  end
end

# ============================================================================
# 2. Bitstream Data Structures (Flat Block & Record Tree)
# ============================================================================

pub struct AbbrevOp
  is_literal: Bool
  lit_val: UInt64
  encoding: UInt32
  data: UInt64
end

pub struct AbbrevDef
  ops: Array[AbbrevOp]
end

pub struct BitcodeRecord
  code: UInt32
  ops: Array[UInt64]
  blob: Array[UInt8]
end

pub struct BitcodeBlock
  block_id: UInt32
  records: Array[BitcodeRecord]
  subblocks: Array[Int64]   # Indices into BitcodeTree.blocks arena
end

pub struct BitcodeTree
  blocks: Array[BitcodeBlock]
  root_blocks: Array[Int64]
end

struct BlockInfoEntry
  target_block_id: UInt32
  abbrevs: Array[AbbrevDef]
end

struct BitReader
  data: Array[UInt8]
  bit_pos: UInt64
  total_bits: UInt64
end

def decode_char6(v: UInt64) -> UInt64
  if v <= 25_u64 then 97_u64 + v              # a-z
  elsif v <= 51_u64 then 65_u64 + (v - 26_u64) # A-Z
  elsif v <= 61_u64 then 48_u64 + (v - 52_u64) # 0-9
  elsif v == 62_u64 then 46_u64               # '.'
  else 95_u64                                 # '_'
  end
end

impl BitReader
  pub def read_bits!(width: UInt32) -> Result[UInt64, BitstreamError]
    return Ok(0_u64) if width == 0_u32
    if width > 64_u32
      return Err(BitstreamError::InvalidBitWidth(width))
    end
    w64 = width.to_u64
    if !bit_cursor_can_read?(@bit_pos, w64, @total_bits)
      return Err(BitstreamError::UnexpectedEof)
    end
    val: UInt64 = 0_u64
    k: UInt64 = 0_u64
    while k < w64
      bp = @bit_pos + k
      byte_idx = (bp >> 3_u64).to_i64
      bit_off = (bp & 7_u64)
      bit = ((@data[byte_idx].to_u64 >> bit_off) & 1_u64)
      val = val | (bit << k)
      k += 1_u64
    end
    @bit_pos += w64
    Ok(val)
  end

  pub def read_vbr!(width: UInt32) -> Result[UInt64, BitstreamError]
    if width < 2_u32 || width > 32_u32
      return Err(BitstreamError::InvalidBitWidth(width))
    end
    payload = vbr_payload_bits(width)
    cont_mask = 1_u64 << payload.to_u64
    data_mask = cont_mask - 1_u64

    val: UInt64 = 0_u64
    shift: UInt64 = 0_u64
    chunks: UInt32 = 0_u32
    while chunks < 16_u32
      piece = try read_bits!(width)
      if shift < 64_u64
        val = val | ((piece & data_mask) << shift)
      end
      if (piece & cont_mask) == 0_u64
        return Ok(val)
      end
      shift += payload.to_u64
      chunks += 1_u32
    end
    Err(BitstreamError::VbrOverflow)
  end

  pub def align32! -> Result[Unit, BitstreamError]
    aligned = bit_cursor_align32(@bit_pos)
    if aligned > @total_bits
      return Err(BitstreamError::UnexpectedEof)
    end
    @bit_pos = aligned
    Ok(Unit)
  end
end

def clone_abbrevs_for_block(bi: Array[BlockInfoEntry], block_id: UInt32) -> Array[AbbrevDef]
  out = Array[AbbrevDef].new
  i: Int64 = 0
  while i < bi.size
    if bi[i].target_block_id == block_id
      j: Int64 = 0
      while j < bi[i].abbrevs.size
        src = bi[i].abbrevs[j]
        ops_copy = Array[AbbrevOp].with_capacity(src.ops.size.to_u64)
        k: Int64 = 0
        while k < src.ops.size
          ops_copy.push!(src.ops[k])
          k += 1
        end
        out.push!(AbbrevDef.new(ops: take ops_copy))
        j += 1
      end
    end
    i += 1
  end
  out
end

def parse_define_abbrev!(mut r: BitReader) -> Result[AbbrevDef, BitstreamError]
  num_ops = try r.read_vbr!(5_u32)
  if num_ops > 256_u64
    return Err(BitstreamError::VbrOverflow)
  end
  ops = Array[AbbrevOp].with_capacity(num_ops)
  i: UInt64 = 0_u64
  while i < num_ops
    is_lit = (try r.read_bits!(1_u32)) != 0_u64
    if is_lit
      lv = try r.read_vbr!(8_u32)
      ops.push!(AbbrevOp.new(is_literal: true, lit_val: lv, encoding: 0_u32, data: 0_u64))
    else
      enc = (try r.read_bits!(3_u32)).to_u32
      d: UInt64 = if enc == ENC_FIXED || enc == ENC_VBR
        try r.read_vbr!(5_u32)
      else
        0_u64
      end
      ops.push!(AbbrevOp.new(is_literal: false, lit_val: 0_u64, encoding: enc, data: d))
    end
    i += 1_u64
  end
  Ok(AbbrevDef.new(ops: take ops))
end

def read_abbrev_scalar!(mut r: BitReader, op: AbbrevOp) -> Result[UInt64, BitstreamError]
  if op.is_literal
    Ok(op.lit_val)
  elsif op.encoding == ENC_FIXED
    r.read_bits!(op.data.to_u32)
  elsif op.encoding == ENC_VBR
    r.read_vbr!(op.data.to_u32)
  elsif op.encoding == ENC_CHAR6
    v = try r.read_bits!(6_u32)
    Ok(decode_char6(v))
  else
    Ok(0_u64)
  end
end

def decode_abbrev_record!(mut r: BitReader, ab: AbbrevDef) -> Result[BitcodeRecord, BitstreamError]
  if ab.ops.empty?
    return Err(BitstreamError::InvalidAbbrevId(0_u32))
  end
  code = (try read_abbrev_scalar!(mut r, ab.ops[0])).to_u32
  vals = Array[UInt64].new
  blob = Array[UInt8].new

  i: Int64 = 1
  while i < ab.ops.size
    op = ab.ops[i]
    if !op.is_literal && op.encoding == ENC_ARRAY && i + 1 < ab.ops.size
      elem_op = ab.ops[i + 1]
      cnt = try r.read_vbr!(6_u32)
      if cnt > 65536_u64
        return Err(BitstreamError::VbrOverflow)
      end
      k: UInt64 = 0_u64
      while k < cnt
        v = try read_abbrev_scalar!(mut r, elem_op)
        vals.push!(v)
        k += 1_u64
      end
      i += 2
    elsif !op.is_literal && op.encoding == ENC_BLOB
      blen = try r.read_vbr!(6_u32)
      _ = try r.align32!
      if blen > 4194304_u64
        return Err(BitstreamError::VbrOverflow)
      end
      k: UInt64 = 0_u64
      while k < blen
        bv = try r.read_bits!(8_u32)
        blob.push!(bv.to_u8)
        k += 1_u64
      end
      _ = try r.align32!
      i += 1
    else
      v = try read_abbrev_scalar!(mut r, op)
      vals.push!(v)
      i += 1
    end
  end
  Ok(BitcodeRecord.new(code: code, ops: take vals, blob: take blob))
end

def parse_block!(
  mut r: BitReader,
  mut tree: BitcodeTree,
  mut blockinfo: Array[BlockInfoEntry],
  block_id: UInt32,
  abbrev_len: UInt32,
  depth: UInt32
) -> Result[Int64, BitstreamError]
  if depth > 16_u32
    return Err(BitstreamError::BlockDepthExceeded)
  end
  local_abbrevs = clone_abbrevs_for_block(blockinfo, block_id)
  recs = Array[BitcodeRecord].new
  subs = Array[Int64].new
  bi_cur_target: UInt32 = 0_u32

  while r.bit_pos < r.total_bits
    aid = (try r.read_bits!(abbrev_len)).to_u32
    if aid == ABBREV_END_BLOCK
      _ = try r.align32!
      break
    elsif aid == ABBREV_ENTER_SUBBLOCK
      sub_id = (try r.read_vbr!(8_u32)).to_u32
      sub_alen = (try r.read_vbr!(4_u32)).to_u32
      _ = try r.align32!
      sub_len_words = try r.read_bits!(32_u32)
      sub_end = r.bit_pos + sub_len_words * 32_u64
      if sub_alen < 2_u32 || sub_alen > 32_u32 || sub_end > r.total_bits
        return Err(BitstreamError::TruncatedStream)
      end
      saved_total = r.total_bits
      r.total_bits = sub_end
      sub_idx = try parse_block!(mut r, mut tree, mut blockinfo, sub_id, sub_alen, depth + 1_u32)
      r.total_bits = saved_total
      r.bit_pos = sub_end
      if sub_id != BLOCK_BLOCKINFO
        subs.push!(sub_idx)
      end
    elsif aid == ABBREV_DEFINE_ABBREV
      ab = try parse_define_abbrev!(mut r)
      if block_id == BLOCK_BLOCKINFO
        # Register abbreviation in BLOCKINFO table for `bi_cur_target`
        found = false
        k: Int64 = 0
        while k < blockinfo.size
          if blockinfo[k].target_block_id == bi_cur_target
            blockinfo[k].abbrevs.push!(ab)
            found = true
            break
          end
          k += 1
        end
        if !found
          arr = Array[AbbrevDef].new
          arr.push!(ab)
          blockinfo.push!(BlockInfoEntry.new(target_block_id: bi_cur_target, abbrevs: take arr))
        end
      else
        local_abbrevs.push!(take ab)
      end
    elsif aid == ABBREV_UNABBREV_RECORD
      code = (try r.read_vbr!(6_u32)).to_u32
      num_ops = try r.read_vbr!(6_u32)
      if num_ops > 65536_u64
        return Err(BitstreamError::VbrOverflow)
      end
      ops = Array[UInt64].with_capacity(num_ops)
      k: UInt64 = 0_u64
      while k < num_ops
        ops.push!(try r.read_vbr!(6_u32))
        k += 1_u64
      end
      if block_id == BLOCK_BLOCKINFO && code == 1_u32 && !ops.empty? # SETBID
        bi_cur_target = ops[0].to_u32
      else
        recs.push!(BitcodeRecord.new(code: code, ops: take ops, blob: Array[UInt8].new))
      end
    else
      u_idx = (aid - ABBREV_FIRST_USER).to_i64
      if u_idx < 0 || u_idx >= local_abbrevs.size
        return Err(BitstreamError::InvalidAbbrevId(aid))
      end
      rec = try decode_abbrev_record!(mut r, local_abbrevs[u_idx])
      recs.push!(take rec)
    end
  end

  b_idx = tree.blocks.size
  tree.blocks.push!(BitcodeBlock.new(block_id: block_id, records: take recs, subblocks: take subs))
  Ok(b_idx)
end

pub def parse_llvm_bitcode(raw: Bytes) -> Result[BitcodeTree, BitstreamError]
  if raw.size < 8_u64 || raw.size > 16777216_u64
    return Err(BitstreamError::TruncatedStream)
  end
  start_off: UInt64 = 0_u64
  end_off = raw.size
  m0 = cache.read_le_u32_bytes(raw, 0_u64)
  if m0 == LLVM_WRAPPER_MAGIC
    if raw.size < 20_u64
      return Err(BitstreamError::TruncatedStream)
    end
    bc_off = cache.read_le_u32_bytes(raw, 8_u64).to_u64
    bc_len = cache.read_le_u32_bytes(raw, 12_u64).to_u64
    if bc_off + bc_len > raw.size || bc_len < 4_u64
      return Err(BitstreamError::TruncatedStream)
    end
    start_off = bc_off
    end_off = bc_off + bc_len
    m0 = cache.read_le_u32_bytes(raw, start_off)
  end
  if m0 != LLVM_BC_MAGIC
    return Err(BitstreamError::BadBitcodeMagic(m0))
  end

  # Copy bitcode payload after 4-byte "BC\xC0\xDE" magic into BitReader
  payload_len = end_off - (start_off + 4_u64)
  buf = Array[UInt8].with_capacity(payload_len)
  i: UInt64 = 0_u64
  while i < payload_len
    buf.push!(raw[start_off + 4_u64 + i])
    i += 1_u64
  end

  r = BitReader.new(data: take buf, bit_pos: 0_u64, total_bits: payload_len * 8_u64)
  tree = BitcodeTree.new(blocks: Array[BitcodeBlock].new, root_blocks: Array[Int64].new)
  blockinfo = Array[BlockInfoEntry].new

  while r.bit_pos + 2_u64 <= r.total_bits
    aid = (try r.read_bits!(2_u32)).to_u32
    if aid == ABBREV_ENTER_SUBBLOCK
      sub_id = (try r.read_vbr!(8_u32)).to_u32
      sub_alen = (try r.read_vbr!(4_u32)).to_u32
      _ = try r.align32!
      sub_len_words = try r.read_bits!(32_u32)
      sub_end = r.bit_pos + sub_len_words * 32_u64
      if sub_alen < 2_u32 || sub_alen > 32_u32 || sub_end > r.total_bits
        return Err(BitstreamError::TruncatedStream)
      end
      saved_total = r.total_bits
      r.total_bits = sub_end
      b_idx = try parse_block!(mut r, mut tree, mut blockinfo, sub_id, sub_alen, 0_u32)
      r.total_bits = saved_total
      r.bit_pos = sub_end
      tree.root_blocks.push!(b_idx)
    elsif aid == ABBREV_END_BLOCK
      break
    else
      return Err(BitstreamError::InvalidAbbrevId(aid))
    end
  end

  Ok(tree)
end

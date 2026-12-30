# Helios Shader Compiler — DXBC Container & Signature (ISGN/OSGN/PCSG) Parser
# Owns:    "DXBC" header parsing, chunk table bounds verification, FourCC dispatch,
#          ISGN/ISG1/OSGN/OSG1/PCSG/PSG1 signature decoding, SFI0/RDEF/STAT/DXIL/PSV0/RTS0 lookup
# Safety:  100% pure Demantoid; malformed/truncated DXBC never panics (returns Err)

module HeliosShaderDxbcContainer

import shader_cache as cache

pub const DXBC_MAGIC: UInt32 = 0x4342_5844_u32       # "DXBC"
pub const DXBC_HEADER_BYTES: UInt64 = 32_u64
pub const DXBC_MAX_CHUNKS: UInt64 = 64_u64
pub const DXBC_MAX_CONTAINER_BYTES: UInt64 = 16777216_u64

# Canonical DXBC FourCC constants (little-endian)
pub const FOURCC_SHDR: UInt32 = 0x5244_4853_u32      # "SHDR" (SM 4.0)
pub const FOURCC_SHEX: UInt32 = 0x5845_4853_u32      # "SHEX" (SM 5.0 / 5.1)
pub const FOURCC_ISGN: UInt32 = 0x4E47_5349_u32      # "ISGN"
pub const FOURCC_ISG1: UInt32 = 0x3147_5349_u32      # "ISG1"
pub const FOURCC_OSGN: UInt32 = 0x4E47_534F_u32      # "OSGN"
pub const FOURCC_OSG1: UInt32 = 0x3147_534F_u32      # "OSG1"
pub const FOURCC_PCSG: UInt32 = 0x4753_4350_u32      # "PCSG"
pub const FOURCC_PSG1: UInt32 = 0x3147_5350_u32      # "PSG1"
pub const FOURCC_RDEF: UInt32 = 0x4645_4452_u32      # "RDEF"
pub const FOURCC_STAT: UInt32 = 0x5441_5453_u32      # "STAT"
pub const FOURCC_SFI0: UInt32 = 0x3049_4653_u32      # "SFI0"
pub const FOURCC_AON9: UInt32 = 0x396E_6F41_u32      # "Aon9" (ignored gracefully)
pub const FOURCC_DXIL: UInt32 = 0x4C49_5844_u32      # "DXIL" (Wave 4)
pub const FOURCC_PSV0: UInt32 = 0x3056_5350_u32      # "PSV0" (Wave 4)
pub const FOURCC_RTS0: UInt32 = 0x3053_5452_u32      # "RTS0" (Wave 4)

# D3D_NAME system value enums
pub const SV_UNDEFINED: UInt32 = 0_u32
pub const SV_POSITION: UInt32 = 1_u32
pub const SV_CLIP_DISTANCE: UInt32 = 2_u32
pub const SV_CULL_DISTANCE: UInt32 = 3_u32
pub const SV_RENDER_TARGET_ARRAY_INDEX: UInt32 = 4_u32
pub const SV_VIEWPORT_ARRAY_INDEX: UInt32 = 5_u32
pub const SV_VERTEX_ID: UInt32 = 6_u32
pub const SV_PRIMITIVE_ID: UInt32 = 7_u32
pub const SV_INSTANCE_ID: UInt32 = 8_u32
pub const SV_IS_FRONT_FACE: UInt32 = 9_u32
pub const SV_SAMPLE_INDEX: UInt32 = 10_u32
pub const SV_TARGET: UInt32 = 64_u32
pub const SV_DEPTH: UInt32 = 65_u32
pub const SV_COVERAGE: UInt32 = 66_u32
pub const SV_DEPTH_GREATER_EQUAL: UInt32 = 67_u32
pub const SV_DEPTH_LESS_EQUAL: UInt32 = 68_u32
pub const SV_STENCIL_REF: UInt32 = 69_u32

# D3D_REGISTER_COMPONENT_TYPE
pub const COMP_UNKNOWN: UInt32 = 0_u32
pub const COMP_UINT32: UInt32 = 1_u32
pub const COMP_SINT32: UInt32 = 2_u32
pub const COMP_FLOAT32: UInt32 = 3_u32

pub enum DxbcError =
  | TruncatedContainer
  | BadMagic(UInt32)
  | BadVersion(UInt32)
  | SizeMismatch(UInt64, UInt64)
  | TooManyChunks(UInt32)
  | ChunkOutOfBounds(UInt64)
  | MissingShaderChunk
  | MalformedSignature
  | InvalidShaderBytecode

# ============================================================================
# 1. Formally Verified DXBC Container Bounds Kernels (<60 LOC each)
# ============================================================================

pub verified total def dxbc_header_valid?(
  total_bytes: UInt64,
  declared_size: UInt64,
  chunk_count: UInt64
) -> res: Bool
  ensures res == (total_bytes >= 32_u64 && total_bytes <= 16777216_u64 && declared_size <= total_bytes && chunk_count <= 64_u64 && 32_u64 + chunk_count * 4_u64 <= declared_size)

  total_bytes >= DXBC_HEADER_BYTES &&
  total_bytes <= DXBC_MAX_CONTAINER_BYTES &&
  declared_size <= total_bytes &&
  chunk_count <= DXBC_MAX_CHUNKS &&
  DXBC_HEADER_BYTES + chunk_count * 4_u64 <= declared_size
end

pub verified total def dxbc_chunk_bounds_valid?(
  chunk_off: UInt64,
  chunk_size: UInt64,
  container_size: UInt64
) -> res: Bool
  requires container_size <= 16777216_u64
  ensures  res == (chunk_off <= container_size && container_size - chunk_off >= 8_u64 && chunk_size <= container_size - chunk_off - 8_u64)

  chunk_off <= container_size &&
  container_size - chunk_off >= 8_u64 &&
  chunk_size <= container_size - chunk_off - 8_u64
end

pub verified total def dxbc_sig_entry_stride(is_v1: Bool) -> res: UInt64
  ensures (is_v1 ==> res == 32_u64)
  ensures (!is_v1 ==> res == 24_u64)

  if is_v1 then 32_u64 else 24_u64 end
end

# ============================================================================
# 2. Parsed DXBC Container & Signature Structures
# ============================================================================

pub struct DxbcChunkRef
  fourcc: UInt32
  data_offset: UInt64
  data_size: UInt64
end

pub struct DxbcSigElem
  semantic_name: String
  semantic_index: UInt32
  sys_val: UInt32
  comp_type: UInt32
  reg_idx: UInt32
  mask: UInt32
  rw_mask: UInt32
  stream: UInt32
  min_precision: UInt32
end

pub struct DxbcContainer
  digest: FixedArray[UInt8, 16]
  total_size: UInt64
  chunks: Array[DxbcChunkRef]
  shader_chunk_idx: Option[Int64]
  dxil_chunk_idx: Option[Int64]
  isgn: Array[DxbcSigElem]
  osgn: Array[DxbcSigElem]
  pcsg: Array[DxbcSigElem]
  sfi0_flags: UInt64
end

def read_cstr_bounded(data: Bytes, base: UInt64, limit: UInt64, rel_off: UInt64) -> String
  if rel_off >= limit
    return ""
  end
  out = String.with_capacity(16)
  pos = base + rel_off
  end_pos = base + limit
  max_len: UInt64 = 128_u64
  n: UInt64 = 0_u64
  while pos < end_pos && n < max_len
    ch = data[pos]
    break if ch == 0_u8
    out.push_byte!(ch)
    pos += 1_u64
    n += 1_u64
  end
  out
end

def parse_sig_chunk(data: Bytes, chunk: DxbcChunkRef, is_v1: Bool) -> Result[Array[DxbcSigElem], DxbcError]
  if chunk.data_size < 8_u64
    return Err(DxbcError::MalformedSignature)
  end
  count = cache.read_le_u32_bytes(data, chunk.data_offset).to_u64
  if count > 256_u64
    return Err(DxbcError::MalformedSignature)
  end
  stride = dxbc_sig_entry_stride(is_v1)
  if 8_u64 + count * stride > chunk.data_size
    return Err(DxbcError::MalformedSignature)
  end

  out = Array[DxbcSigElem].with_capacity(count)
  i: UInt64 = 0_u64
  while i < count
    eoff = chunk.data_offset + 8_u64 + i * stride
    stream: UInt32 = if is_v1 then cache.read_le_u32_bytes(data, eoff) else 0_u32 end
    base = if is_v1 then eoff + 4_u64 else eoff end
    name_off = cache.read_le_u32_bytes(data, base).to_u64
    sem_idx = cache.read_le_u32_bytes(data, base + 4_u64)
    sys_val = cache.read_le_u32_bytes(data, base + 8_u64)
    comp_ty = cache.read_le_u32_bytes(data, base + 12_u64)
    reg_idx = cache.read_le_u32_bytes(data, base + 16_u64)
    mask_word = cache.read_le_u32_bytes(data, base + 20_u64)
    mask = mask_word & 0x0F_u32
    rw_mask = (mask_word >> 8_u32) & 0x0F_u32
    min_prec: UInt32 = if is_v1 then cache.read_le_u32_bytes(data, base + 24_u64) else 0_u32 end

    sem_name = read_cstr_bounded(data, chunk.data_offset, chunk.data_size, name_off)
    out.push!(DxbcSigElem.new(
      semantic_name: take sem_name,
      semantic_index: sem_idx,
      sys_val: sys_val,
      comp_type: comp_ty,
      reg_idx: reg_idx,
      mask: mask,
      rw_mask: rw_mask,
      stream: stream,
      min_precision: min_prec
    ))
    i += 1_u64
  end
  Ok(out)
end

pub def parse_dxbc_container(data: Bytes) -> Result[DxbcContainer, DxbcError]
  if data.size < DXBC_HEADER_BYTES
    return Err(DxbcError::TruncatedContainer)
  end
  magic = cache.read_le_u32_bytes(data, 0_u64)
  if magic != DXBC_MAGIC
    return Err(DxbcError::BadMagic(magic))
  end
  ver = cache.read_le_u32_bytes(data, 20_u64)
  if ver != 1_u32
    return Err(DxbcError::BadVersion(ver))
  end
  declared_size = cache.read_le_u32_bytes(data, 24_u64).to_u64
  chunk_count_u32 = cache.read_le_u32_bytes(data, 28_u64)
  chunk_count = chunk_count_u32.to_u64
  if chunk_count > DXBC_MAX_CHUNKS
    return Err(DxbcError::TooManyChunks(chunk_count_u32))
  end
  if !dxbc_header_valid?(data.size, declared_size, chunk_count)
    return Err(DxbcError::SizeMismatch(declared_size, data.size))
  end

  digest: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  for k in 0...16
    digest[k] = data[4_u64 + k.to_u64]
  end

  chunks = Array[DxbcChunkRef].with_capacity(chunk_count)
  shader_idx: Option[Int64] = None
  dxil_idx: Option[Int64] = None
  isgn = Array[DxbcSigElem].new
  osgn = Array[DxbcSigElem].new
  pcsg = Array[DxbcSigElem].new
  sfi0_flags: UInt64 = 0_u64

  c: UInt64 = 0_u64
  while c < chunk_count
    off = cache.read_le_u32_bytes(data, DXBC_HEADER_BYTES + c * 4_u64).to_u64
    if off > declared_size || declared_size - off < 8_u64
      return Err(DxbcError::ChunkOutOfBounds(off))
    end
    fourcc = cache.read_le_u32_bytes(data, off)
    csize = cache.read_le_u32_bytes(data, off + 4_u64).to_u64
    if !dxbc_chunk_bounds_valid?(off, csize, declared_size)
      return Err(DxbcError::ChunkOutOfBounds(off))
    end
    cref = DxbcChunkRef.new(fourcc: fourcc, data_offset: off + 8_u64, data_size: csize)
    idx = chunks.size
    chunks.push!(cref)

    if fourcc == FOURCC_SHEX || fourcc == FOURCC_SHDR
      shader_idx = Some(idx)
    elsif fourcc == FOURCC_DXIL
      dxil_idx = Some(idx)
    elsif fourcc == FOURCC_ISGN
      isgn = try parse_sig_chunk(data, cref, false)
    elsif fourcc == FOURCC_ISG1
      isgn = try parse_sig_chunk(data, cref, true)
    elsif fourcc == FOURCC_OSGN
      osgn = try parse_sig_chunk(data, cref, false)
    elsif fourcc == FOURCC_OSG1
      osgn = try parse_sig_chunk(data, cref, true)
    elsif fourcc == FOURCC_PCSG
      pcsg = try parse_sig_chunk(data, cref, false)
    elsif fourcc == FOURCC_PSG1
      pcsg = try parse_sig_chunk(data, cref, true)
    elsif fourcc == FOURCC_SFI0 && csize >= 8_u64
      sfi0_flags = cache.read_le_u64_bytes(data, off + 8_u64)
    end
    # Aon9 / RDEF / STAT / PSV0 / RTS0 are retained in `chunks` and ignored if not needed yet.
    c += 1_u64
  end

  Ok(DxbcContainer.new(
    digest: digest,
    total_size: declared_size,
    chunks: take chunks,
    shader_chunk_idx: shader_idx,
    dxil_chunk_idx: dxil_idx,
    isgn: take isgn,
    osgn: take osgn,
    pcsg: take pcsg,
    sfi0_flags: sfi0_flags
  ))
end

impl DxbcContainer
  pub def find_chunk(fourcc: UInt32) -> Option[DxbcChunkRef]
    i: Int64 = 0
    while i < @chunks.size
      if @chunks[i].fourcc == fourcc
        return Some(@chunks[i])
      end
      i += 1
    end
    None
  end
end

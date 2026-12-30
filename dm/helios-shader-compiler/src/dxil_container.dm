# Helios Shader Compiler — DXIL Container, PSV0 & RTS0 Chunk Extractor
# Owns:    Extracts DXIL program header + embedded LLVM 3.7 bitcode slice, PSV0 metadata, RTS0 root sig
# Safety:  100% pure Demantoid (zero FFI/Unsafe/Fs)

module HeliosShaderDxilContainer

import shader_cache as cache
import dxbc_container as cont

pub const DXIL_PROGRAM_HEADER_BYTES: UInt64 = 24_u64
pub const DXIL_FOURCC_MAGIC: UInt32 = 0x4C49_5844_u32  # "DXIL"

pub enum DxilContainerError =
  | ContainerErr(cont.DxbcError)
  | MissingDxilChunk
  | TruncatedDxilHeader
  | BadDxilMagic(UInt32)
  | BitcodeOutOfBounds

pub struct Psv0Info
  has_psv0: Bool
  shader_stage: UInt32
  min_wave_lane_count: UInt32
  max_wave_lane_count: UInt32
  sig_input_elems: UInt32
  sig_output_elems: UInt32
end

pub struct DxilContainer
  shader_type: UInt32    # 0=PS, 1=VS, 2=GS, 3=HS, 4=DS, 5=CS
  major: UInt32
  minor: UInt32
  dxil_major: UInt32
  dxil_minor: UInt32
  bitcode_offset: UInt64
  bitcode_size: UInt64
  rts0_offset: UInt64
  rts0_size: UInt64
  has_rts0: Bool
  psv0: Psv0Info
  isgn: Array[cont.DxbcSigElem]
  osgn: Array[cont.DxbcSigElem]
end

pub verified total def dxil_bitcode_slice_valid?(
  dxil_chunk_size: UInt64,
  bc_rel_off: UInt64,
  bc_size: UInt64
) -> res: Bool
  requires dxil_chunk_size <= 16777216_u64
  ensures  res == (dxil_chunk_size >= 24_u64 && bc_rel_off <= dxil_chunk_size && bc_size >= 4_u64 && bc_size <= dxil_chunk_size - bc_rel_off)

  dxil_chunk_size >= DXIL_PROGRAM_HEADER_BYTES &&
  bc_rel_off <= dxil_chunk_size &&
  bc_size >= 4_u64 &&
  bc_size <= dxil_chunk_size - bc_rel_off
end

pub def parse_dxil_container(raw: Bytes) -> Result[DxilContainer, DxilContainerError]
  base = match cont.parse_dxbc_container(raw)
    when Ok(c)  then c
    when Err(e) then return Err(DxilContainerError::ContainerErr(e))
  end

  dxil_idx = match base.dxil_chunk_idx
    when Some(i) then i
    when None    then return Err(DxilContainerError::MissingDxilChunk)
  end
  dc = base.chunks[dxil_idx]
  if dc.data_size < DXIL_PROGRAM_HEADER_BYTES
    return Err(DxilContainerError::TruncatedDxilHeader)
  end

  # DxilProgramHeader (24 bytes):
  #   [0..4]   ProgramVersion: (shader_type << 16) | (major << 4) | minor
  #   [4..8]   SizeInUint32
  #   [8..12]  DxilMagic ("DXIL")
  #   [12..16] DxilVersion: (dxil_major << 8) | dxil_minor
  #   [16..20] BitcodeOffset (relative to byte 8, i.e., start of DxilMagic!)
  #   [20..24] BitcodeSize
  ver_w = cache.read_le_u32_bytes(raw, dc.data_offset)
  shader_type = (ver_w >> 16_u32) & 0xFFFF_u32
  major = (ver_w >> 4_u32) & 0x0F_u32
  minor = ver_w & 0x0F_u32

  magic = cache.read_le_u32_bytes(raw, dc.data_offset + 8_u64)
  if magic != DXIL_FOURCC_MAGIC
    return Err(DxilContainerError::BadDxilMagic(magic))
  end
  dxil_ver = cache.read_le_u32_bytes(raw, dc.data_offset + 12_u64)
  bc_off_from_magic = cache.read_le_u32_bytes(raw, dc.data_offset + 16_u64).to_u64
  bc_size = cache.read_le_u32_bytes(raw, dc.data_offset + 20_u64).to_u64
  bc_rel = 8_u64 + bc_off_from_magic

  if !dxil_bitcode_slice_valid?(dc.data_size, bc_rel, bc_size)
    return Err(DxilContainerError::BitcodeOutOfBounds)
  end

  # Optional PSV0 chunk
  mut psv = Psv0Info.new(
    has_psv0: false, shader_stage: shader_type,
    min_wave_lane_count: 0_u32, max_wave_lane_count: 0_u32,
    sig_input_elems: base.isgn.size.to_u32, sig_output_elems: base.osgn.size.to_u32
  )
  match base.find_chunk(cont.FOURCC_PSV0)
    when Some(pc)
      if pc.data_size >= 28_u64
        psv.has_psv0 = true
        psv.min_wave_lane_count = cache.read_le_u32_bytes(raw, pc.data_offset + 16_u64)
        psv.max_wave_lane_count = cache.read_le_u32_bytes(raw, pc.data_offset + 20_u64)
      end
    when None then ()
  end

  # Optional RTS0 chunk
  rts_off: UInt64 = 0_u64
  rts_sz: UInt64 = 0_u64
  has_rts = false
  match base.find_chunk(cont.FOURCC_RTS0)
    when Some(rc)
      rts_off = rc.data_offset
      rts_sz = rc.data_size
      has_rts = true
    when None then ()
  end

  Ok(DxilContainer.new(
    shader_type: shader_type,
    major: major,
    minor: minor,
    dxil_major: (dxil_ver >> 8_u32) & 0xFF_u32,
    dxil_minor: dxil_ver & 0xFF_u32,
    bitcode_offset: dc.data_offset + bc_rel,
    bitcode_size: bc_size,
    rts0_offset: rts_off,
    rts0_size: rts_sz,
    has_rts0: has_rts,
    psv0: psv,
    isgn: take base.isgn,
    osgn: take base.osgn
  ))
end

# Helios CUDA Driver API Shim — ELF64 Cubin, CUDA Fatbin & PTX Module Image Parser (`pure`)
#
# Faithfully ports `helios/crates/helios-cuda-icd/src/module_parse.rs`:
# - Exact little-endian ELF64 cubin byte-length calculation (PHDR + SHDR skipping `SHT_NOBITS=8`)
# - Raw CUDA fatbin header length calculation (`0xBA55ED50` modern / `0x1EE55A01` legacy)
# - `__fatBinC_Wrapper_t` detection (`0x466243B1`) and NUL-terminated PTX extraction
# - Every offset/size guarded by verified `cuda_core` overflow & `MAX_MODULE_IMAGE_BYTES` bounds!

module HeliosCudaIcdModuleParser

import std.core.endian as endian
import cuda_core as cc

pub const MOD_FMT_INVALID: UInt32 = 0_u32
pub const MOD_FMT_ELF64_CUBIN: UInt32 = 1_u32
pub const MOD_FMT_FATBIN: UInt32 = 2_u32
pub const MOD_FMT_FATBIN_WRAPPER: UInt32 = 3_u32
pub const MOD_FMT_PTX_TEXT: UInt32 = 4_u32

# Detects module binary format from the first 4 bytes.
pub def detect_module_format(buf: Bytes) -> UInt32
  return MOD_FMT_INVALID if buf.size == 0_u64
  if buf.size >= 4_u64
    b0 = buf.byte_at(0_u64)
    b1 = buf.byte_at(1_u64)
    b2 = buf.byte_at(2_u64)
    b3 = buf.byte_at(3_u64)
    if b0 == 0x7F_u8 && b1 == 0x45_u8 && b2 == 0x4C_u8 && b3 == 0x46_u8
      return MOD_FMT_ELF64_CUBIN
    end
    magic = endian.read_le_u32(buf, 0_u64)
    if magic == cc.FATBIN_MAGIC_MODERN || magic == cc.FATBIN_MAGIC_LEGACY
      return MOD_FMT_FATBIN
    elsif magic == cc.FATBIN_WRAPPER_MAGIC
      return MOD_FMT_FATBIN_WRAPPER
    end
  end
  MOD_FMT_PTX_TEXT
end

# Computes the exact byte length of a raw CUDA fatbin (`0xBA55ED50` / `0x1EE55A01`) from its 16B header.
pub def parse_fatbin_header_len(header: Bytes) -> Option[UInt64]
  return None if header.size < 16_u64
  magic = endian.read_le_u32(header, 0_u64)
  header_size = endian.read_le_u16(header, 6_u64).to_u64
  fat_size = endian.read_le_u64(header, 8_u64)
  cc.cuda_fatbin_total_len_verified(magic, header_size, fat_size)
end

# Computes the exact byte length of a little-endian ELF64 cubin from `buf`.
pub def parse_elf64_cubin_len(buf: Bytes) -> Option[UInt64]
  return None if buf.size < 64_u64
  if buf.byte_at(0_u64) != 0x7F_u8 || buf.byte_at(1_u64) != 0x45_u8 ||
     buf.byte_at(2_u64) != 0x4C_u8 || buf.byte_at(3_u64) != 0x46_u8 ||
     buf.byte_at(4_u64) != 2_u8 || buf.byte_at(5_u64) != 1_u8
    return None
  end

  e_phoff = endian.read_le_u64(buf, 32_u64)
  e_shoff = endian.read_le_u64(buf, 40_u64)
  e_phentsize = endian.read_le_u16(buf, 54_u64).to_u64
  e_phnum = endian.read_le_u16(buf, 56_u64).to_u64
  e_shentsize = endian.read_le_u16(buf, 58_u64).to_u64
  e_shnum = endian.read_le_u16(buf, 60_u64).to_u64

  max_end: UInt64 = 64_u64

  if e_phoff > 0_u64 && e_phnum > 0_u64 && e_phentsize >= 56_u64 && e_phnum <= 4096_u64
    ph_bytes = e_phnum * e_phentsize
    ph_end = match cc.cuda_elf64_range_end_verified(e_phoff, ph_bytes)
      when Some(v) then v
      when None    then return None
    end
    return None if ph_end > buf.size
    if ph_end > max_end
      max_end = ph_end
    end
    i: UInt64 = 0_u64
    while i < e_phnum
      off = e_phoff + i * e_phentsize
      p_offset = endian.read_le_u64(buf, off + 8_u64)
      p_filesz = endian.read_le_u64(buf, off + 32_u64)
      if seg_end = cc.cuda_elf64_range_end_verified(p_offset, p_filesz)
        if seg_end > max_end
          max_end = seg_end
        end
      end
      i += 1_u64
    end
  end

  if e_shoff > 0_u64 && e_shnum > 0_u64 && e_shentsize >= 64_u64 && e_shnum <= 65535_u64
    sh_bytes = e_shnum * e_shentsize
    sh_end = match cc.cuda_elf64_range_end_verified(e_shoff, sh_bytes)
      when Some(v) then v
      when None    then return None
    end
    return None if sh_end > buf.size
    if sh_end > max_end
      max_end = sh_end
    end
    j: UInt64 = 0_u64
    while j < e_shnum
      off = e_shoff + j * e_shentsize
      sh_type = endian.read_le_u32(buf, off + 4_u64)
      sh_offset = endian.read_le_u64(buf, off + 24_u64)
      sh_size = endian.read_le_u64(buf, off + 32_u64)
      # Skip SHT_NOBITS (8) which occupies no file bytes
      if sh_type != 8_u32
        if sec_end = cc.cuda_elf64_range_end_verified(sh_offset, sh_size)
          if sec_end > max_end
            max_end = sec_end
          end
        end
      end
      j += 1_u64
    end
  end

  if max_end >= 64_u64 && max_end <= cc.MAX_MODULE_IMAGE_BYTES
    Some(max_end)
  else
    None
  end
end

# Extracts exact module bytes (ELF64 cubin, raw fatbin, or NUL-terminated PTX) from `buf`.
pub def extract_module_payload(buf: Bytes) -> Result[Array[UInt8], UInt32]
  fmt = detect_module_format(buf)
  return Err(cc.CUDA_ERROR_INVALID_VALUE) if fmt == MOD_FMT_INVALID || fmt == MOD_FMT_FATBIN_WRAPPER

  exact_len: UInt64 = if fmt == MOD_FMT_ELF64_CUBIN
    match parse_elf64_cubin_len(buf)
      when Some(l) then l
      when None    then return Err(cc.CUDA_ERROR_INVALID_VALUE)
    end
  elsif fmt == MOD_FMT_FATBIN
    match parse_fatbin_header_len(buf)
      when Some(l) then l
      when None    then return Err(cc.CUDA_ERROR_INVALID_VALUE)
    end
  else
    # NUL-terminated PTX string
    nul_pos: UInt64 = 0_u64
    found_nul = false
    k: UInt64 = 0_u64
    while k < buf.size && k < cc.MAX_MODULE_IMAGE_BYTES
      if buf.byte_at(k) == 0_u8
        nul_pos = k + 1_u64
        found_nul = true
        break
      end
      k += 1_u64
    end
    return Err(cc.CUDA_ERROR_INVALID_VALUE) if !found_nul || nul_pos <= 1_u64
    nul_pos
  end

  return Err(cc.CUDA_ERROR_INVALID_VALUE) if exact_len > buf.size
  mut out = Array[UInt8].with_capacity(exact_len.to_size)
  i: UInt64 = 0_u64
  while i < exact_len
    out.push!(buf.byte_at(i))
    i += 1_u64
  end
  Ok(out)
end

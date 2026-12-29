# Helios Control (`helios-ctl`) — Safe PE32 / PE32+ Parser (`pure`, 0 TCB)
#
# Faithfully ports `helios/crates/helios-ctl/src/pe.rs`:
# - Architecture detection (`x64` / `x32`)
# - Static IAT imports + Delay-Load imports
# - D3D12 Agility SDK export detection (`D3D12SDKVersion`)
# - Dynamic ASCII & UTF-16LE `LoadLibrary` graphics DLL reference scanning

module HeliosCtlPe

import std.core.endian as endian
import std.io.fs as fs
import policy as pol

pub struct PeSectionHeader
  virtual_address: UInt32
  virtual_size: UInt32
  size_of_raw_data: UInt32
  pointer_to_raw_data: UInt32
  characteristics: UInt32
end

pub struct PeInfo
  arch: UInt32
  imports: Array[String]
  dynamic_refs: Array[String]
  exports_d3d12_agility: Bool
end

def ascii_lower_byte(b: UInt8) -> UInt8
  if b >= 65_u8 && b <= 90_u8 then b + 32_u8 else b end
end

pub def ascii_eq_ci?(a: StrView, b: StrView) -> Bool
  n = a.size
  return false if n != b.size
  i = 0
  while i < n
    return false if ascii_lower_byte(a.byte_at(i)) != ascii_lower_byte(b.byte_at(i))
    i += 1
  end
  true
end

def is_directx_dll?(name: StrView) -> Bool
  ascii_eq_ci?(name, "dxgi.dll") ||
  ascii_eq_ci?(name, "d3d12.dll") ||
  ascii_eq_ci?(name, "d3d11.dll") ||
  ascii_eq_ci?(name, "d3d10core.dll") ||
  ascii_eq_ci?(name, "d3d10.dll") ||
  ascii_eq_ci?(name, "d3d10_1.dll") ||
  ascii_eq_ci?(name, "d3d9.dll") ||
  ascii_eq_ci?(name, "d3d8.dll") ||
  ascii_eq_ci?(name, "sl.interposer.dll")
end

impl PeInfo
  pub def imports_directx? -> Bool
    return true if @exports_d3d12_agility
    i: Size = 0_u64
    while i < @imports.size
      return true if is_directx_dll?(@imports[i])
      i += 1_u64
    end
    j: Size = 0_u64
    while j < @dynamic_refs.size
      return true if is_directx_dll?(@dynamic_refs[j])
      j += 1_u64
    end
    false
  end

  pub def imports_vulkan? -> Bool
    i: Size = 0_u64
    while i < @imports.size
      return true if ascii_eq_ci?(@imports[i], "vulkan-1.dll")
      i += 1_u64
    end
    j: Size = 0_u64
    while j < @dynamic_refs.size
      return true if ascii_eq_ci?(@dynamic_refs[j], "vulkan-1.dll")
      j += 1_u64
    end
    false
  end

  pub def imports_opengl? -> Bool
    i: Size = 0_u64
    while i < @imports.size
      return true if ascii_eq_ci?(@imports[i], "opengl32.dll")
      i += 1_u64
    end
    false
  end

  pub def imports_graphics_api? -> Bool
    imports_directx? || imports_vulkan? || imports_opengl?
  end
end

def push_unique_ci!(mut out: Array[String], name: StrView)
  i: Size = 0_u64
  while i < out.size
    return if ascii_eq_ci?(out[i], name)
    i += 1_u64
  end
  out.push!(name.to_string)
end

def read_cstr_at(buf: Bytes, off: UInt64) -> Option[String]
  return None if off >= buf.size
  rem = buf.size - off
  limit = if rem < 512_u64 then rem else 512_u64 end
  nul: UInt64 = 0_u64
  found = false
  i: UInt64 = 0_u64
  while i < limit
    if buf.byte_at(off + i) == 0_u8
      nul = i
      found = true
      break
    end
    i += 1_u64
  end
  return None if !found || nul == 0_u64
  mut out = String.new
  k: UInt64 = 0_u64
  while k < nul
    b = buf.byte_at(off + k)
    if b >= 32_u8 && b <= 126_u8
      out.push_byte!(b)
    end
    k += 1_u64
  end
  return None if out.empty?
  Some(out)
end

def rva_to_file_offset(sections: Array[PeSectionHeader], rva: UInt32, file_len: UInt64) -> Option[UInt64]
  return None if rva == 0_u32 || file_len > pol.MAX_PE_FILE_BYTES
  i: Size = 0_u64
  while i < sections.size
    s = sections[i]
    if off = pol.pe_rva_in_section_verified(
      rva.to_u64,
      s.virtual_address.to_u64,
      s.virtual_size.to_u64,
      s.size_of_raw_data.to_u64,
      s.pointer_to_raw_data.to_u64,
      file_len
    )
      return Some(off)
    end
    i += 1_u64
  end
  None
end

def is_token_boundary?(b: UInt8) -> Bool
  is_alnum = (b >= 48_u8 && b <= 57_u8) || (b >= 65_u8 && b <= 90_u8) || (b >= 97_u8 && b <= 122_u8)
  !(is_alnum || b == 95_u8 || b == 45_u8 || b == 46_u8)
end

def scan_one_dynamic_dll!(data: Bytes, start: UInt64, end_pos: UInt64, dll: StrView, mut out: Array[String])
  n = dll.size.to_u64
  return if end_pos <= start || end_pos - start <= n
  # 1. ASCII NUL-terminated match
  last_i = end_pos - n - 1_u64
  i = start
  while i <= last_i
    if data.byte_at(i + n) == 0_u8
      boundary_ok = if i == start then true else is_token_boundary?(data.byte_at(i - 1_u64)) end
      if boundary_ok
        matched = true
        k: UInt64 = 0_u64
        while k < n
          if ascii_lower_byte(data.byte_at(i + k)) != ascii_lower_byte(dll.byte_at(k.to_i64))
            matched = false
            break
          end
          k += 1_u64
        end
        if matched
          push_unique_ci!(mut out, dll)
          return
        end
      end
    end
    i += 1_u64
  end

  # 2. UTF-16LE NUL-terminated match
  wide_len = n * 2_u64
  return if end_pos - start < wide_len + 2_u64
  last_w = end_pos - wide_len - 2_u64
  w = start
  while w <= last_w
    if data.byte_at(w + wide_len) == 0_u8 && data.byte_at(w + wide_len + 1_u64) == 0_u8
      wb_ok = if w < start + 2_u64
        true
      elsif data.byte_at(w - 1_u64) == 0_u8
        is_token_boundary?(data.byte_at(w - 2_u64))
      else
        true
      end
      if wb_ok
        matched_w = true
        k: UInt64 = 0_u64
        while k < n
          lo = data.byte_at(w + k * 2_u64)
          hi = data.byte_at(w + k * 2_u64 + 1_u64)
          if hi != 0_u8 || ascii_lower_byte(lo) != ascii_lower_byte(dll.byte_at(k.to_i64))
            matched_w = false
            break
          end
          k += 1_u64
        end
        if matched_w
          push_unique_ci!(mut out, dll)
          return
        end
      end
    end
    w += 1_u64
  end
end

# Parses a PE32 / PE32+ binary buffer and extracts architecture, static/delay imports,
# dynamic `LoadLibrary` graphics DLL references, and D3D12 Agility SDK exports.
pub def parse_pe_bytes(data: Bytes) -> Option[PeInfo]
  file_len = data.size
  return None if file_len < 64_u64 || file_len > pol.MAX_PE_FILE_BYTES
  return None if data.byte_at(0_u64) != 0x4D_u8 || data.byte_at(1_u64) != 0x5A_u8 # "MZ"

  pe_off = endian.read_le_u32(data, 0x3C_u64).to_u64
  return None if pe_off > file_len - 24_u64
  if data.byte_at(pe_off) != 0x50_u8 || data.byte_at(pe_off + 1_u64) != 0x45_u8 ||
     data.byte_at(pe_off + 2_u64) != 0_u8 || data.byte_at(pe_off + 3_u64) != 0_u8
    return None
  end

  coff_off = pe_off + 4_u64
  machine = endian.read_le_u16(data, coff_off)
  arch = match pol.pe_machine_to_arch_verified(machine)
    when Some(a) then a
    when None    then return None
  end

  num_sections = endian.read_le_u16(data, coff_off + 2_u64).to_u64
  opt_hdr_size = endian.read_le_u16(data, coff_off + 16_u64).to_u64
  return None if !pol.pe_coff_header_in_bounds?(pe_off, num_sections, opt_hdr_size, file_len)

  opt_off = coff_off + 20_u64
  mut import_dir_rva: UInt32 = 0_u32
  mut delay_dir_rva: UInt32 = 0_u32
  mut export_dir_rva: UInt32 = 0_u32

  if opt_hdr_size >= 2_u64
    magic = endian.read_le_u16(data, opt_off)
    dd_rel: UInt64 = if magic == pol.PE32_OPTIONAL_MAGIC
      96_u64
    elsif magic == pol.PE32PLUS_OPTIONAL_MAGIC
      112_u64
    else
      0_u64
    end
    if dd_rel > 0_u64 && opt_hdr_size >= dd_rel + 16_u64
      export_dir_rva = endian.read_le_u32(data, opt_off + dd_rel)
      import_dir_rva = endian.read_le_u32(data, opt_off + dd_rel + 8_u64)
    end
    if dd_rel > 0_u64 && opt_hdr_size >= dd_rel + 112_u64
      delay_dir_rva = endian.read_le_u32(data, opt_off + dd_rel + 104_u64)
    end
  end

  sec_table_off = opt_off + opt_hdr_size
  mut sections = Array[PeSectionHeader].with_capacity(num_sections.to_size)
  s_idx: UInt64 = 0_u64
  while s_idx < num_sections
    so = sec_table_off + s_idx * 40_u64
    sections.push!(PeSectionHeader.new(
      virtual_address: endian.read_le_u32(data, so + 12_u64),
      virtual_size: endian.read_le_u32(data, so + 8_u64),
      size_of_raw_data: endian.read_le_u32(data, so + 16_u64),
      pointer_to_raw_data: endian.read_le_u32(data, so + 20_u64),
      characteristics: endian.read_le_u32(data, so + 36_u64)
    ))
    s_idx += 1_u64
  end

  mut imports = Array[String].new

  # 1. Static IAT imports (IMAGE_IMPORT_DESCRIPTOR = 20B, Name RVA at +12)
  if import_dir_rva != 0_u32
    if imp_off = rva_to_file_offset(sections, import_dir_rva, file_len)
      d_idx: UInt64 = 0_u64
      while d_idx < 256_u64 && imp_off + d_idx * 20_u64 + 20_u64 <= file_len
        desc = imp_off + d_idx * 20_u64
        name_rva = endian.read_le_u32(data, desc + 12_u64)
        first_thunk = endian.read_le_u32(data, desc + 16_u64)
        break if name_rva == 0_u32 && first_thunk == 0_u32
        if name_off = rva_to_file_offset(sections, name_rva, file_len)
          if name_str = read_cstr_at(data, name_off)
            push_unique_ci!(mut imports, name_str)
          end
        end
        d_idx += 1_u64
      end
    end
  end

  # 2. Delay-load imports (ImgDelayDescr = 32B, szName RVA at +4)
  if delay_dir_rva != 0_u32
    if del_off = rva_to_file_offset(sections, delay_dir_rva, file_len)
      dl_idx: UInt64 = 0_u64
      while dl_idx < 256_u64 && del_off + dl_idx * 32_u64 + 32_u64 <= file_len
        desc = del_off + dl_idx * 32_u64
        name_rva = endian.read_le_u32(data, desc + 4_u64)
        break if name_rva == 0_u32
        if name_off = rva_to_file_offset(sections, name_rva, file_len)
          if name_str = read_cstr_at(data, name_off)
            push_unique_ci!(mut imports, name_str)
          end
        end
        dl_idx += 1_u64
      end
    end
  end

  # 3. Export table check for D3D12 Agility SDK (`D3D12SDKVersion`)
  exports_agility = false
  if export_dir_rva != 0_u32
    if exp_off = rva_to_file_offset(sections, export_dir_rva, file_len)
      if exp_off + 40_u64 <= file_len
        num_names = endian.read_le_u32(data, exp_off + 24_u64).to_u64
        names_rva = endian.read_le_u32(data, exp_off + 32_u64)
        if names_off = rva_to_file_offset(sections, names_rva, file_len)
          limit_names = if num_names < 512_u64 then num_names else 512_u64 end
          e_i: UInt64 = 0_u64
          while e_i < limit_names && names_off + e_i * 4_u64 + 4_u64 <= file_len
            n_rva = endian.read_le_u32(data, names_off + e_i * 4_u64)
            if n_off = rva_to_file_offset(sections, n_rva, file_len)
              if sym = read_cstr_at(data, n_off)
                if ascii_eq_ci?(sym, "D3D12SDKVersion") || ascii_eq_ci?(sym, "D3D12SDKPath")
                  exports_agility = true
                  break
                end
              end
            end
            e_i += 1_u64
          end
        end
      end
    end
  end

  # 4. Dynamic `LoadLibrary` scan in non-code data sections
  mut dynamic_refs = Array[String].new
  sc_i: Size = 0_u64
  while sc_i < sections.size
    sec = sections[sc_i]
    is_code = (sec.characteristics & 0x0000_0020_u32) != 0_u32
    if !is_code && sec.size_of_raw_data > 0_u32 && sec.size_of_raw_data.to_u64 <= 33554432_u64
      s_start = sec.pointer_to_raw_data.to_u64
      s_end = s_start + sec.size_of_raw_data.to_u64
      if s_start < file_len && s_end <= file_len
        scan_one_dynamic_dll!(data, s_start, s_end, "vulkan-1.dll", mut dynamic_refs)
        scan_one_dynamic_dll!(data, s_start, s_end, "dxgi.dll", mut dynamic_refs)
        scan_one_dynamic_dll!(data, s_start, s_end, "d3d12.dll", mut dynamic_refs)
        scan_one_dynamic_dll!(data, s_start, s_end, "d3d11.dll", mut dynamic_refs)
        scan_one_dynamic_dll!(data, s_start, s_end, "d3d10core.dll", mut dynamic_refs)
      end
    end
    sc_i += 1_u64
  end

  Some(PeInfo.new(
    arch: arch,
    imports: imports,
    dynamic_refs: dynamic_refs,
    exports_d3d12_agility: exports_agility
  ))
end

pub def inspect_pe_file(file_path: StrView) -> Option[PeInfo]
  return None if !pol.is_path_traversal_free?(file_path)
  raw = match fs.read_bytes(file_path)
    when Ok(b)  then b
    when Err(_) then return None
  end
  parse_pe_bytes(raw.as_bytes)
end

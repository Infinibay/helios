# Helios Control (`helios-ctl`) — Policy Kernels, PE32/PE32+ Parser & Main Theorems Test Suite

module HeliosCtlPolicyPeTest

import std.test as test
import std.core.endian as endian
import std.io.fs as fs
import std.os as os
import src.policy as pol
import src.pe as pe
import src.main as m

def write_u16!(mut buf: Array[UInt8], off: Size, v: UInt16)
  b = endian.write_le_u16(v)
  buf[off] = b[0]; buf[off + 1_u64] = b[1]
end

def write_u32!(mut buf: Array[UInt8], off: Size, v: UInt32)
  b = endian.write_le_u32(v)
  buf[off] = b[0]; buf[off + 1_u64] = b[1]; buf[off + 2_u64] = b[2]; buf[off + 3_u64] = b[3]
end

def write_str_nul!(mut buf: Array[UInt8], off: Size, s: StrView)
  i = 0
  while i < s.size
    buf[off + i.to_u64] = s.byte_at(i)
    i += 1
  end
  buf[off + s.size.to_u64] = 0_u8
end

def build_synthetic_pe(machine: UInt16, import_dll: StrView, dynamic_str: StrView) -> Array[UInt8]
  mut buf = Array[UInt8].with_capacity(2048_u64)
  i = 0
  while i < 2048
    buf.push!(0_u8)
    i += 1
  end
  # DOS header: "MZ" + e_lfanew = 0x80 (128)
  buf[0] = 0x4D_u8; buf[1] = 0x5A_u8
  write_u32!(mut buf, 0x3C_u64, 128_u32)
  # PE signature "PE\0\0"
  buf[128] = 0x50_u8; buf[129] = 0x45_u8
  # COFF header at 132: machine, num_sections=1, opt_hdr_size=240
  write_u16!(mut buf, 132_u64, machine)
  write_u16!(mut buf, 134_u64, 1_u16)
  write_u16!(mut buf, 148_u64, 240_u16)
  # Optional header at 152 (PE32+ or PE32)
  opt_magic = if machine == pol.IMAGE_FILE_MACHINE_AMD64 then pol.PE32PLUS_OPTIONAL_MAGIC else pol.PE32_OPTIONAL_MAGIC end
  dd_rel: UInt64 = if machine == pol.IMAGE_FILE_MACHINE_AMD64 then 112_u64 else 96_u64 end
  write_u16!(mut buf, 152_u64, opt_magic)
  # Import directory RVA = 0x2000 (at dd_rel + 8)
  if !import_dll.empty?
    write_u32!(mut buf, 152_u64 + dd_rel + 8_u64, 0x2000_u32)
    write_u32!(mut buf, 152_u64 + dd_rel + 12_u64, 40_u32)
  end
  # Section table at 152 + 240 = 392 (40B): .rdata at vaddr=0x2000, raw_ptr=512, raw_size=1024
  write_u32!(mut buf, 392_u64 + 8_u64, 1024_u32)    # VirtualSize
  write_u32!(mut buf, 392_u64 + 12_u64, 0x2000_u32) # VirtualAddress
  write_u32!(mut buf, 392_u64 + 16_u64, 1024_u32)   # SizeOfRawData
  write_u32!(mut buf, 392_u64 + 20_u64, 512_u32)    # PointerToRawData
  write_u32!(mut buf, 392_u64 + 36_u64, 0x40000040_u32) # INITIALIZED_DATA | READ (non-code!)

  # Import descriptor at file offset 512 (RVA 0x2000): Name RVA = 0x2040 (file off 576)
  if !import_dll.empty?
    write_u32!(mut buf, 512_u64 + 12_u64, 0x2040_u32)
    write_u32!(mut buf, 512_u64 + 16_u64, 0x2080_u32)
    write_str_nul!(mut buf, 576_u64, import_dll)
  end
  if !dynamic_str.empty?
    write_str_nul!(mut buf, 700_u64, dynamic_str)
  end
  buf
end

def test_policy_kernels_and_path_safety!
  match pol.pe_machine_to_arch_verified(pol.IMAGE_FILE_MACHINE_AMD64)
    when Some(a) then test.eq!(a, pol.ARCH_X64)
    when None    then assert(false)
  end
  match pol.pe_machine_to_arch_verified(pol.IMAGE_FILE_MACHINE_I386)
    when Some(a) then test.eq!(a, pol.ARCH_X32)
    when None    then assert(false)
  end
  assert(pol.pe_machine_to_arch_verified(0xAA64_u16).none?)

  assert(pol.pe_coff_header_in_bounds?(128_u64, 4_u64, 240_u64, 4096_u64))
  assert(!pol.pe_coff_header_in_bounds?(128_u64, 97_u64, 240_u64, 65536_u64))
  match pol.pe_rva_in_section_verified(0x2010_u64, 0x2000_u64, 1024_u64, 1024_u64, 512_u64, 4096_u64)
    when Some(off) then test.eq!(off, 528_u64)
    when None      then assert(false)
  end
  assert(pol.pe_rva_in_section_verified(0_u64, 0x2000_u64, 1024_u64, 1024_u64, 512_u64, 4096_u64).none?)

  assert(pol.api_profile_valid?(pol.API_DX))
  assert(!pol.api_profile_valid?(0_u32))
  assert(!pol.api_profile_valid?(8_u32))
  test.eq!(pol.api_profile_dll_count_verified(pol.API_DX, true, false), 7_u64)
  test.eq!(pol.api_profile_dll_count_verified(pol.API_DX, true, true), 5_u64)
  test.eq!(pol.api_profile_dll_count_verified(pol.API_ALL, false, false), 9_u64)
  test.eq!(pol.api_profile_dll_count_verified(pol.API_ALL, false, true), 7_u64)
  assert(pol.binding_d3d9_suppressed?(pol.API_DX9, false, true, true))
  assert(!pol.binding_d3d9_suppressed?(pol.API_DX9, false, false, true))

  assert(pol.path_len_and_depth_safe?(128_u64, 4_u64))
  assert(!pol.path_len_and_depth_safe?(0_u64, 0_u64))
  assert(pol.ledger_version_valid?(1_u32))
  assert(!pol.ledger_version_valid?(9_u32))

  test.eq!(pol.effective_api_for_dir_kind(pol.API_DX, pol.DIR_GFX_VULKAN_ONLY), pol.API_DXGI)
  test.eq!(pol.effective_api_for_dir_kind(pol.API_DX12, pol.DIR_GFX_VULKAN_ONLY), pol.API_DXGI)
  test.eq!(pol.effective_api_for_dir_kind(pol.API_GL, pol.DIR_GFX_VULKAN_ONLY), pol.API_GL)
  test.eq!(pol.effective_api_for_dir_kind(pol.API_DX, pol.DIR_GFX_DIRECTX), pol.API_DX)
  assert(!pol.effective_with_d3d9_for_dir_kind(pol.API_DX, true, pol.DIR_GFX_VULKAN_ONLY))
  assert(pol.effective_with_d3d9_for_dir_kind(pol.API_DX, true, pol.DIR_GFX_DIRECTX))
  assert(pol.pe_section_table_span_verified(392_u64, 8_u64, 65536_u64))
  assert(!pol.pe_section_table_span_verified(65500_u64, 4_u64, 65536_u64))
  test.eq!(pol.discover_depth_steps_verified(4_u64, 32_u64), 28_u64)
  test.eq!(pol.batch_dll_placement_total_verified(10_u64, pol.API_DX, false, false), 50_u64)
  test.eq!(pol.batch_dll_placement_total_verified(10_u64, pol.API_ALL, false, true), 70_u64)

  assert(pol.path_is_safe_rel_name?("dxgi.dll"))
  assert(!pol.path_is_safe_rel_name?("../dxgi.dll"))
  assert(!pol.path_is_safe_rel_name?(".hidden"))
  assert(!pol.path_is_safe_rel_name?("a/b.dll"))
  assert(pol.is_path_traversal_free?("/tmp/helios/game/bin"))
  assert(!pol.is_path_traversal_free?("/tmp/helios/../etc/passwd"))
  assert(!pol.is_path_traversal_free?(".."))
end

def test_pe_parser_x64_x32_and_file_inspection!
  assert(pe.ascii_eq_ci?("DXGI.DLL", "dxgi.dll"))
  assert(!pe.ascii_eq_ci?("dxgi.dll", "d3d11.dll"))

  # x64 DirectX static import PE
  dx_pe = build_synthetic_pe(pol.IMAGE_FILE_MACHINE_AMD64, "D3D12.DLL", "")
  info_dx = pe.parse_pe_bytes(dx_pe.as_bytes) or do assert(false); return end
  test.eq!(info_dx.arch, pol.ARCH_X64)
  assert(info_dx.imports_directx?)
  assert(!info_dx.imports_vulkan?)
  assert(!info_dx.imports_opengl?)
  assert(info_dx.imports_graphics_api?)

  # x32 OpenGL static import + dynamic Vulkan LoadLibrary PE
  gl_vk_pe = build_synthetic_pe(pol.IMAGE_FILE_MACHINE_I386, "opengl32.dll", "vulkan-1.dll")
  info_gl = pe.parse_pe_bytes(gl_vk_pe.as_bytes) or do assert(false); return end
  test.eq!(info_gl.arch, pol.ARCH_X32)
  assert(info_gl.imports_opengl?)
  assert(info_gl.imports_vulkan?)
  assert(info_gl.imports_graphics_api?)

  # File inspection on disk
  pid = os.pid
  tmp_exe = "/tmp/helios-ctl-test-#{pid}.exe"
  match fs.write_bytes(tmp_exe, dx_pe.as_bytes)
    when Ok(_)  then
    when Err(_) then assert(false)
  end
  info_file = pe.inspect_pe_file(tmp_exe) or do assert(false); return end
  test.eq!(info_file.arch, pol.ARCH_X64)
  assert(info_file.imports_directx?)
  _ = fs.remove_file(tmp_exe)

  # Direct calls to all main.dm pub defs
  assert(m.verify_pe_rva_section_walk(8_u64, 131072_u64))
  assert(m.verify_ui_d3d9_suppression_policy)
  assert(m.verify_path_and_ledger_bounds(256_u64, 5_u64))
  assert(m.verify_vulkan_only_narrowing_policy)
  assert(m.verify_recursive_pe_batch_policy(8_u64, 4_u64))
  assert(m.run_cli_self_test)
end

def main -> Int32
  test_policy_kernels_and_path_safety!
  test_pe_parser_x64_x32_and_file_inspection!
  0_i32
end

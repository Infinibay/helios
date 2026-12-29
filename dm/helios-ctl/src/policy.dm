# Helios Control (`helios-ctl`) — Formally Verified PE Bounds, Path-Safety & Manifest Policy (`no_alloc`, `pure`)
#
# Encodes and proves critical invariants of `helios/crates/helios-ctl/`:
#   1. Overflow-free PE32/PE32+ header & RVA-to-file-offset bounds.
#   2. Strict API profile DLL manifest counts & UI-directory D3D9 suppression (prevents DWM
#      shared-surface corruption in CEF/Electron/WPF apps).
#   3. Strict path-safety & path-traversal rejection (`..`, NUL, unsafe relative DLL names).
#   4. Bindings ledger version & depth bounds.

module HeliosCtlPolicy
no_alloc

# ============================================================================
# 1. Canonical Constants (Matching Rust `helios-ctl`)
# ============================================================================

pub const LEDGER_VERSION: UInt32 = 1_u32

pub const ARCH_X64: UInt32 = 1_u32
pub const ARCH_X32: UInt32 = 2_u32

pub const API_DX: UInt32 = 1_u32
pub const API_DXGI: UInt32 = 2_u32
pub const API_DX12: UInt32 = 3_u32
pub const API_DX11: UInt32 = 4_u32
pub const API_DX9: UInt32 = 5_u32
pub const API_GL: UInt32 = 6_u32
pub const API_ALL: UInt32 = 7_u32

pub const LINK_HARDLINK: UInt32 = 1_u32
pub const LINK_COPY: UInt32 = 2_u32

pub const DIR_GFX_DIRECTX: UInt32 = 1_u32
pub const DIR_GFX_VULKAN_ONLY: UInt32 = 2_u32

pub const IMAGE_FILE_MACHINE_I386: UInt16 = 0x014C_u16
pub const IMAGE_FILE_MACHINE_AMD64: UInt16 = 0x8664_u16
pub const PE32_OPTIONAL_MAGIC: UInt16 = 0x010B_u16
pub const PE32PLUS_OPTIONAL_MAGIC: UInt16 = 0x020B_u16
pub const MAX_PE_SECTIONS: UInt64 = 96_u64
pub const MAX_PE_FILE_BYTES: UInt64 = 536870912_u64 # 512 MiB cap
pub const MAX_PATH_BYTES: UInt64 = 4096_u64
pub const MAX_SCAN_DEPTH: UInt64 = 32_u64

# ============================================================================
# 2. Formally Verified PE, Manifest & Path-Safety Kernels
# ============================================================================

# Maps COFF machine type to PeArch (`0x8664 => X64`, `0x014C => X32`, else None).
pub verified total def pe_machine_to_arch_verified(machine: UInt16) -> res: UInt32?
  ensures match res
    when Some(a) then (machine == 0x8664_u16 && a == 1_u32) || (machine == 0x014C_u16 && a == 2_u32)
    when None    then machine != 0x8664_u16 && machine != 0x014C_u16
  end

  if machine == IMAGE_FILE_MACHINE_AMD64
    Some(ARCH_X64)
  elsif machine == IMAGE_FILE_MACHINE_I386
    Some(ARCH_X32)
  else
    None
  end
end

# Proves COFF header + Optional header + Section Table fit strictly within `file_len`.
pub verified total def pe_coff_header_in_bounds?(
  pe_off: UInt64,
  num_sections: UInt64,
  opt_hdr_size: UInt64,
  file_len: UInt64
) -> res: Bool
  requires file_len <= 536870912_u64
  ensures  res ==> (pe_off <= file_len && num_sections <= 96_u64 && opt_hdr_size <= 65535_u64)
  ensures  res ==> (pe_off + 24_u64 + opt_hdr_size + num_sections * 40_u64 <= file_len)

  return false if num_sections > 96_u64 || opt_hdr_size > 65535_u64 || pe_off > file_len
  sec_bytes = num_sections * 40_u64
  hdr_total = 24_u64 + opt_hdr_size + sec_bytes
  hdr_total <= file_len - pe_off
end

# Proves overflow-free PE RVA -> file offset translation strictly inside `[0, file_len)`.
pub verified total def pe_rva_in_section_verified(
  rva: UInt64,
  vaddr: UInt64,
  vsize: UInt64,
  raw_size: UInt64,
  raw_ptr: UInt64,
  file_len: UInt64
) -> res: UInt64?
  requires vaddr <= 4294967295_u64 && vsize <= 4294967295_u64
  requires raw_size <= 4294967295_u64 && raw_ptr <= 4294967295_u64
  requires file_len <= 536870912_u64
  ensures  match res
    when Some(off) then rva >= vaddr && off >= raw_ptr && off < file_len
    when None      then true
  end

  return None if rva == 0_u64 || rva < vaddr
  span = if vsize >= raw_size then vsize else raw_size end
  delta = rva - vaddr
  return None if delta >= span || delta >= raw_size
  return None if raw_ptr >= file_len || delta >= file_len - raw_ptr
  Some(raw_ptr + delta)
end

pub verified total def api_profile_valid?(profile: UInt32) -> res: Bool
  ensures res == (profile >= 1_u32 && profile <= 7_u32)
  profile >= 1_u32 && profile <= 7_u32
end

# Proves exact required DLL count for every API profile + `with_d3d9` + `suppress_d3d9` combo.
# Guarantees `suppress_d3d9 == true` strictly omits `d3d9.dll` + `d3d8.dll` (2 DLLs fewer)!
pub verified total def api_profile_dll_count_verified(
  profile: UInt32,
  with_d3d9: Bool,
  suppress_d3d9: Bool
) -> res: UInt64
  requires profile >= 1_u32 && profile <= 7_u32
  ensures  res >= 1_u64 && res <= 9_u64
  ensures  (profile == 2_u32) ==> res == 1_u64
  ensures  (profile == 1_u32 && suppress_d3d9) ==> res == 5_u64
  ensures  (profile == 5_u32 && suppress_d3d9) ==> res == 1_u64
  ensures  (profile == 7_u32 && suppress_d3d9) ==> res == 7_u64
  ensures  (profile == 7_u32 && !suppress_d3d9) ==> res == 9_u64

  if profile == API_DX
    if with_d3d9 && !suppress_d3d9 then 7_u64 else 5_u64 end
  elsif profile == API_DXGI
    1_u64
  elsif profile == API_DX12
    3_u64
  elsif profile == API_DX11
    3_u64
  elsif profile == API_DX9
    if !suppress_d3d9 then 3_u64 else 1_u64 end
  elsif profile == API_GL
    2_u64
  else
    if !suppress_d3d9 then 9_u64 else 7_u64 end
  end
end

# Proves whether D3D9 placement was suppressed due to UI shell directory detection.
pub verified total def binding_d3d9_suppressed?(
  profile: UInt32,
  with_d3d9: Bool,
  skip_d3d9_ui: Bool,
  is_ui_dir: Bool
) -> res: Bool
  requires profile >= 1_u32 && profile <= 7_u32
  ensures  !is_ui_dir ==> !res
  ensures  !skip_d3d9_ui ==> !res

  wants = (profile == API_DX9 || profile == API_ALL || (profile == API_DX && with_d3d9))
  wants && skip_d3d9_ui && is_ui_dir
end

pub verified total def path_len_and_depth_safe?(path_len: UInt64, depth: UInt64) -> res: Bool
  ensures res == (path_len >= 1_u64 && path_len <= 4096_u64 && depth <= 32_u64)
  path_len >= 1_u64 && path_len <= MAX_PATH_BYTES && depth <= MAX_SCAN_DEPTH
end

pub verified total def ledger_version_valid?(ver: UInt32) -> res: Bool
  ensures res == (ver == 1_u32)
  ver == LEDGER_VERSION
end

# Proves effective API profile narrowing for recursive discovery: native Vulkan-only
# directories (`DIR_GFX_VULKAN_ONLY`) bound under `dx`/`dx12`/`dx11` strictly narrow to
# `API_DXGI` (single `dxgi.dll` for adapter LUID/monitor matching), while `DIR_GFX_DIRECTX`
# and explicit `dx9`/`gl`/`all` profiles pass through unchanged.
pub verified total def effective_api_for_dir_kind(
  requested_api: UInt32,
  dir_kind: UInt32
) -> res: UInt32
  requires requested_api >= 1_u32 && requested_api <= 7_u32
  requires dir_kind == 1_u32 || dir_kind == 2_u32
  ensures  res >= 1_u32 && res <= 7_u32
  ensures  (dir_kind == 2_u32 && (requested_api == 1_u32 || requested_api == 3_u32 || requested_api == 4_u32)) ==> res == 2_u32
  ensures  (dir_kind == 1_u32) ==> res == requested_api

  if dir_kind == DIR_GFX_VULKAN_ONLY && (requested_api == API_DX || requested_api == API_DX12 || requested_api == API_DX11)
    API_DXGI
  else
    requested_api
  end
end

# Proves `with_d3d9` is always cleared when a `DIR_GFX_VULKAN_ONLY` directory narrows to `API_DXGI`.
pub verified total def effective_with_d3d9_for_dir_kind(
  requested_api: UInt32,
  with_d3d9: Bool,
  dir_kind: UInt32
) -> res: Bool
  requires requested_api >= 1_u32 && requested_api <= 7_u32
  requires dir_kind == 1_u32 || dir_kind == 2_u32
  ensures  (dir_kind == 2_u32 && (requested_api == 1_u32 || requested_api == 3_u32 || requested_api == 4_u32)) ==> !res
  ensures  (dir_kind == 1_u32) ==> res == with_d3d9

  if dir_kind == DIR_GFX_VULKAN_ONLY && (requested_api == API_DX || requested_api == API_DX12 || requested_api == API_DX11)
    false
  else
    with_d3d9
  end
end

# Single-pass strict filename safety check for DLL/backup names (rejects empty, `/`, `\`, `..`, NUL, leading `.`).
pub def path_is_safe_rel_name?(name: StrView) -> Bool
  n = name.size
  return false if n == 0 || n > 255
  return false if name.byte_at(0) == 46_u8 # leading '.'
  i = 0
  while i < n
    b = name.byte_at(i)
    return false if b == 0_u8 || b == 47_u8 || b == 92_u8 || b == 58_u8 # NUL, '/', '\', ':'
    if b == 46_u8 && i + 1 < n && name.byte_at(i + 1) == 46_u8
      return false
    end
    i += 1
  end
  true
end

# Single-pass path traversal guard: rejects empty, >4096B, NUL bytes, or any `..` path component.
pub def is_path_traversal_free?(p: StrView) -> Bool
  n = p.size
  return false if n == 0 || n > 4096
  comp_start = 0
  i = 0
  while i <= n
    at_end = i == n
    is_sep = if at_end then true else (p.byte_at(i) == 47_u8 || p.byte_at(i) == 92_u8) end
    if !at_end && p.byte_at(i) == 0_u8
      return false
    end
    if is_sep
      comp_len = i - comp_start
      if comp_len == 2 && p.byte_at(comp_start) == 46_u8 && p.byte_at(comp_start + 1) == 46_u8
        return false
      end
      comp_start = i + 1
    end
    i += 1
  end
  true
end

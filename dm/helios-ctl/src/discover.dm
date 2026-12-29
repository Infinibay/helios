# Helios Control (`helios-ctl`) — Recursive PE Discovery & Graphics-API Classification (`pure`, 0 TCB)
#
# Faithfully ports `helios/crates/helios-ctl/src/discover.rs`:
# - Inspects `.exe` PEs and sibling engine `.dll`s (e.g., Unity `UnityPlayer.dll`), ignoring
#   Helios's own managed translation DLLs and UI shell markers so prior bindings never bias classification.
# - Distinguishes `DIR_GFX_DIRECTX` vs `DIR_GFX_VULKAN_ONLY` (e.g., native Vulkan apps that
#   dynamically load `dxgi.dll` for adapter LUID / monitor matching).
# - Walks subdirectories deterministically up to `policy.MAX_SCAN_DEPTH`, skipping `d3d12/`,
#   `.git/`, `node_modules/`, and `__pycache__/`.

module HeliosCtlDiscover

import std.io.fs as fs
import std.io.path as path
import policy as pol
import pe as pe

pub struct ExePeEntry
  file_path: String
  info: pe.PeInfo
end

pub struct ClassifiedDir
  arch: UInt32
  gfx_kind: UInt32
end

pub struct DiscoveredTarget
  dir_path: String
  arch: UInt32
  gfx_kind: UInt32
end

pub def is_ui_shell_marker?(name: StrView) -> Bool
  pe.ascii_eq_ci?(name, "libcef.dll") ||
  pe.ascii_eq_ci?(name, "chrome_elf.dll") ||
  pe.ascii_eq_ci?(name, "wpfgfx_v0400.dll") ||
  pe.ascii_eq_ci?(name, "wpfgfx_cor3.dll") ||
  pe.ascii_eq_ci?(name, "3dmark.exe") ||
  pe.ascii_eq_ci?(name, "3dmarkui.exe") ||
  pe.ascii_eq_ci?(name, "steamwebhelper.exe")
end

pub def is_helios_managed_dll?(name: StrView) -> Bool
  pe.ascii_eq_ci?(name, "dxgi.dll") ||
  pe.ascii_eq_ci?(name, "d3d12.dll") ||
  pe.ascii_eq_ci?(name, "d3d12core.dll") ||
  pe.ascii_eq_ci?(name, "d3d11.dll") ||
  pe.ascii_eq_ci?(name, "d3d10core.dll") ||
  pe.ascii_eq_ci?(name, "d3d9.dll") ||
  pe.ascii_eq_ci?(name, "d3d8.dll") ||
  pe.ascii_eq_ci?(name, "opengl32.dll") ||
  pe.ascii_eq_ci?(name, "libgallium_wgl.dll")
end

pub def should_skip_subdir?(name: StrView) -> Bool
  pe.ascii_eq_ci?(name, "d3d12") ||
  pe.ascii_eq_ci?(name, ".git") ||
  pe.ascii_eq_ci?(name, "node_modules") ||
  pe.ascii_eq_ci?(name, "__pycache__")
end

pub def has_ext_ci?(name: StrView, ext_no_dot: StrView) -> Bool
  n = name.size
  en = ext_no_dot.size
  return false if en == 0 || n <= en + 1
  dot_idx = n - en - 1
  return false if name.byte_at(dot_idx) != 46_u8 # '.'
  tail = name.slice(dot_idx + 1, n)
  pe.ascii_eq_ci?(tail, ext_no_dot)
end

pub def is_dir_ui_shell?(dir_path: StrView) -> Bool
  entries = match fs.read_dir(dir_path)
    when Ok(list) then list
    when Err(_)   then return false
  end
  i: Size = 0_u64
  while i < entries.size
    if is_ui_shell_marker?(entries[i].name)
      return true
    end
    i += 1_u64
  end
  false
end

def str_lt?(a: StrView, b: StrView) -> Bool
  na = a.size
  nb = b.size
  lim = if na < nb then na else nb end
  i = 0
  while i < lim
    ba = a.byte_at(i)
    bb = b.byte_at(i)
    return ba < bb if ba != bb
    i += 1
  end
  na < nb
end

def sort_strings_in_place!(mut arr: Array[String])
  n = arr.size
  return if n <= 1_u64
  i: Size = 1_u64
  while i < n
    j = i
    while j > 0_u64 && str_lt?(arr[j], arr[j - 1_u64])
      tmp = arr[j]
      arr[j] = arr[j - 1_u64]
      arr[j - 1_u64] = tmp
      j -= 1_u64
    end
    i += 1_u64
  end
end

def sort_exe_entries!(mut arr: Array[ExePeEntry])
  n = arr.size
  return if n <= 1_u64
  i: Size = 1_u64
  while i < n
    j = i
    while j > 0_u64 && str_lt?(arr[j].file_path, arr[j - 1_u64].file_path)
      tmp = arr[j]
      arr[j] = arr[j - 1_u64]
      arr[j - 1_u64] = tmp
      j -= 1_u64
    end
    i += 1_u64
  end
end

# Inspects all `.exe` files directly inside `dir_path`, returning sorted `(file_path, PeInfo)` entries.
pub def inspect_exes_in_dir(dir_path: StrView) -> Result[Array[ExePeEntry], String]
  return Err("unsafe directory path") if !pol.is_path_traversal_free?(dir_path)
  entries = match fs.read_dir(dir_path)
    when Ok(list) then list
    when Err(_)   then return Err("failed to read directory: #{dir_path}")
  end
  mut found = Array[ExePeEntry].new
  i: Size = 0_u64
  while i < entries.size
    e = entries[i]
    if e.is_file? && has_ext_ci?(e.name, "exe")
      if info = pe.inspect_pe_file(e.path)
        found.push!(ExePeEntry.new(file_path: e.path, info: info))
      end
    end
    i += 1_u64
  end
  sort_exe_entries!(mut found)
  Ok(found)
end

# Selects target PE architecture for a directory, preferring graphics-importing executables.
pub def choose_arch_for_dir(exes: Array[ExePeEntry], prefer_graphics: Bool) -> Option[UInt32]
  mut x64_gfx: UInt64 = 0_u64
  mut x32_gfx: UInt64 = 0_u64
  mut x64_any: UInt64 = 0_u64
  mut x32_any: UInt64 = 0_u64

  i: Size = 0_u64
  while i < exes.size
    info = exes[i].info
    if info.arch == pol.ARCH_X64
      x64_any += 1_u64
      if info.imports_graphics_api?
        x64_gfx += 1_u64
      end
    else
      x32_any += 1_u64
      if info.imports_graphics_api?
        x32_gfx += 1_u64
      end
    end
    i += 1_u64
  end

  if x64_gfx > 0_u64 || x32_gfx > 0_u64
    return Some(if x64_gfx >= x32_gfx then pol.ARCH_X64 else pol.ARCH_X32 end)
  end
  if prefer_graphics
    return None
  end
  if x64_any > 0_u64
    Some(pol.ARCH_X64)
  elsif x32_any > 0_u64
    Some(pol.ARCH_X32)
  else
    None
  end
end

# Inspects sibling engine DLLs (e.g. Unity `UnityPlayer.dll`), ignoring Helios-managed DLLs,
# UI shell markers, and `vulkan-1.dll`.
pub def inspect_sibling_engine_dlls(dir_path: StrView) -> Result[Array[pe.PeInfo], String]
  return Err("unsafe directory path") if !pol.is_path_traversal_free?(dir_path)
  entries = match fs.read_dir(dir_path)
    when Ok(list) then list
    when Err(_)   then return Err("failed to read directory: #{dir_path}")
  end
  mut found = Array[pe.PeInfo].new
  i: Size = 0_u64
  while i < entries.size
    e = entries[i]
    if e.is_file? && has_ext_ci?(e.name, "dll")
      if !is_helios_managed_dll?(e.name) && !is_ui_shell_marker?(e.name) && !pe.ascii_eq_ci?(e.name, "vulkan-1.dll")
        if info = pe.inspect_pe_file(e.path)
          if info.imports_graphics_api?
            found.push!(info)
          end
        end
      end
    end
    i += 1_u64
  end
  Ok(found)
end

# Classifies a directory for recursive binding into `(arch, DIR_GFX_DIRECTX | DIR_GFX_VULKAN_ONLY)`.
pub def classify_dir_for_recursive_bind(
  dir_path: StrView,
  exes: Array[ExePeEntry],
  all_exes: Bool
) -> Result[Option[ClassifiedDir], String]
  return Ok(None) if exes.empty?

  mut x64_dx: UInt64 = 0_u64
  mut x32_dx: UInt64 = 0_u64
  mut x64_vk: UInt64 = 0_u64
  mut x32_vk: UInt64 = 0_u64
  mut x64_any: UInt64 = 0_u64
  mut x32_any: UInt64 = 0_u64

  i: Size = 0_u64
  while i < exes.size
    info = exes[i].info
    if info.arch == pol.ARCH_X64
      x64_any += 1_u64
      if info.imports_directx? || info.imports_opengl?
        x64_dx += 1_u64
      elsif info.imports_vulkan?
        x64_vk += 1_u64
      end
    else
      x32_any += 1_u64
      if info.imports_directx? || info.imports_opengl?
        x32_dx += 1_u64
      elsif info.imports_vulkan?
        x32_vk += 1_u64
      end
    end
    i += 1_u64
  end

  # Fallback to sibling engine DLLs when no `.exe` directly references a graphics API
  # (e.g., Unity launcher stub + `UnityPlayer.dll`).
  if x64_dx == 0_u64 && x32_dx == 0_u64 && x64_vk == 0_u64 && x32_vk == 0_u64
    dlls = try inspect_sibling_engine_dlls(dir_path)
    j: Size = 0_u64
    while j < dlls.size
      dinfo = dlls[j]
      if dinfo.arch == pol.ARCH_X64
        if dinfo.imports_directx? || dinfo.imports_opengl?
          x64_dx += 1_u64
        elsif dinfo.imports_vulkan?
          x64_vk += 1_u64
        end
      else
        if dinfo.imports_directx? || dinfo.imports_opengl?
          x32_dx += 1_u64
        elsif dinfo.imports_vulkan?
          x32_vk += 1_u64
        end
      end
      j += 1_u64
    end
  end

  if x64_dx > 0_u64 || x32_dx > 0_u64
    arch = if x64_dx >= x32_dx then pol.ARCH_X64 else pol.ARCH_X32 end
    return Ok(Some(ClassifiedDir.new(arch: arch, gfx_kind: pol.DIR_GFX_DIRECTX)))
  end
  if x64_vk > 0_u64 || x32_vk > 0_u64
    arch = if x64_vk >= x32_vk then pol.ARCH_X64 else pol.ARCH_X32 end
    return Ok(Some(ClassifiedDir.new(arch: arch, gfx_kind: pol.DIR_GFX_VULKAN_ONLY)))
  end
  if all_exes
    arch = if x64_any >= x32_any then pol.ARCH_X64 else pol.ARCH_X32 end
    return Ok(Some(ClassifiedDir.new(arch: arch, gfx_kind: pol.DIR_GFX_DIRECTX)))
  end
  Ok(None)
end

def discover_walk!(
  dir_path: StrView,
  depth: UInt64,
  all_exes: Bool,
  arch_override: Option[UInt32],
  mut out: Array[DiscoveredTarget]
) -> Result[Unit, String]
  return Ok(Unit) if !pol.path_len_and_depth_safe?(dir_path.size.to_u64, depth)

  exes = try inspect_exes_in_dir(dir_path)
  cls_opt = try classify_dir_for_recursive_bind(dir_path, exes, all_exes)
  if cls = cls_opt
    chosen_arch = match arch_override
      when Some(ov) then ov
      when None     then cls.arch
    end
    out.push!(DiscoveredTarget.new(
      dir_path: dir_path.to_string,
      arch: chosen_arch,
      gfx_kind: cls.gfx_kind
    ))
  end

  entries = match fs.read_dir(dir_path)
    when Ok(list) then list
    when Err(_)   then return Ok(Unit)
  end
  mut subdirs = Array[String].new
  i: Size = 0_u64
  while i < entries.size
    e = entries[i]
    if e.is_dir? && !should_skip_subdir?(e.name)
      subdirs.push!(e.path)
    end
    i += 1_u64
  end
  sort_strings_in_place!(mut subdirs)

  k: Size = 0_u64
  while k < subdirs.size
    try discover_walk!(subdirs[k], depth + 1_u64, all_exes, arch_override, mut out)
    k += 1_u64
  end
  Ok(Unit)
end

# Recursively discovers all bindable directories under `root_dir`, sorted deterministically.
pub def discover_recursive_targets(
  root_dir: StrView,
  all_exes: Bool,
  arch_override: Option[UInt32]
) -> Result[Array[DiscoveredTarget], String]
  return Err("unsafe root path") if !pol.is_path_traversal_free?(root_dir)
  mut out = Array[DiscoveredTarget].new
  try discover_walk!(root_dir, 0_u64, all_exes, arch_override, mut out)
  Ok(out)
end

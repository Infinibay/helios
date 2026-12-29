# Helios Control (`helios-ctl`) — Manifest Binder, Unbinder, Rebinder, Status,
# Launcher Env Builder & Steam `libraryfolders.vdf` Parser

module HeliosCtlBinder

import std.io.fs as fs
import std.io.path as path
import std.os as os
import policy as pol
import pe as pe
import ledger as led

pub struct DllSpec
  layer: String
  dll_name: String
end

pub struct BindOptions
  recursive: Bool
  api: UInt32
  with_d3d9: Bool
  skip_d3d9_ui: Bool
  all_exes: Bool
  arch_override: Option[UInt32]
  dry_run: Bool
  only_new: Bool
end

impl BindOptions
  pub def default -> BindOptions
    BindOptions.new(
      recursive: false,
      api: pol.API_DX,
      with_d3d9: false,
      skip_d3d9_ui: true,
      all_exes: false,
      arch_override: None,
      dry_run: false,
      only_new: false
    )
  end
end

pub struct BindOutcome
  target_dir: String
  arch: UInt32
  api_profile: UInt32
  placed: UInt64
  copied: UInt64
  backed_up: UInt64
  missing_sources: Array[String]
  skipped_d3d9_for_ui: Bool
  skipped_already_bound: Bool
  dry_run: Bool
end

pub struct UnbindOutcome
  unbound_dirs: UInt64
  removed_files: UInt64
  restored_backups: UInt64
end

pub struct RebindOutcome
  rebound_dirs: UInt64
  pruned_dirs: UInt64
  placed_files: UInt64
end

pub struct StatusSummary
  helios_dir: String
  ledger_path: String
  dxvk_conf_present: Bool
  active_bindings: UInt64
  healthy_bindings: UInt64
end

pub struct LaunchEnvEntry
  key: String
  value: String
end

pub def default_helios_dir -> String
  if env_dir = os.env("HELIOS_INSTALL_DIR")
    return env_dir if !env_dir.empty?
  end
  "/usr/local/share/helios".to_string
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

pub def should_skip_subdir?(name: StrView) -> Bool
  pe.ascii_eq_ci?(name, "d3d12") ||
  pe.ascii_eq_ci?(name, ".git") ||
  pe.ascii_eq_ci?(name, "node_modules") ||
  pe.ascii_eq_ci?(name, "__pycache__")
end

pub def should_skip_steam_common?(name: StrView) -> Bool
  pe.ascii_eq_ci?(name, "steamworks shared") ||
  pe.ascii_eq_ci?(name, "steamlinuxruntime") ||
  pe.ascii_eq_ci?(name, "steam controller configs") ||
  pe.ascii_eq_ci?(name, "steamvr") ||
  name.starts_with?("Proton ") ||
  name.starts_with?("Proton-") ||
  name.starts_with?("proton ") ||
  name.starts_with?("proton-")
end

# Returns `(layer_subdir, dll_name)` pairs required for `(api, with_d3d9, suppress_d3d9)`.
# Exact parity with `helios-ctl/src/binder.rs:120-183` and `policy.api_profile_dll_count_verified`.
pub def required_dll_specs(
  api: UInt32,
  with_d3d9: Bool,
  suppress_d3d9: Bool
) -> Array[DllSpec]
  mut specs = Array[DllSpec].new
  if api == pol.API_DX
    specs.push!(DllSpec.new(layer: "dxvk".to_string, dll_name: "dxgi.dll".to_string))
    specs.push!(DllSpec.new(layer: "dxvk".to_string, dll_name: "d3d11.dll".to_string))
    specs.push!(DllSpec.new(layer: "dxvk".to_string, dll_name: "d3d10core.dll".to_string))
    specs.push!(DllSpec.new(layer: "vkd3d".to_string, dll_name: "d3d12.dll".to_string))
    specs.push!(DllSpec.new(layer: "vkd3d".to_string, dll_name: "d3d12core.dll".to_string))
    if with_d3d9 && !suppress_d3d9
      specs.push!(DllSpec.new(layer: "dxvk".to_string, dll_name: "d3d9.dll".to_string))
      specs.push!(DllSpec.new(layer: "dxvk".to_string, dll_name: "d3d8.dll".to_string))
    end
  elsif api == pol.API_DXGI
    specs.push!(DllSpec.new(layer: "dxvk".to_string, dll_name: "dxgi.dll".to_string))
  elsif api == pol.API_DX12
    specs.push!(DllSpec.new(layer: "dxvk".to_string, dll_name: "dxgi.dll".to_string))
    specs.push!(DllSpec.new(layer: "vkd3d".to_string, dll_name: "d3d12.dll".to_string))
    specs.push!(DllSpec.new(layer: "vkd3d".to_string, dll_name: "d3d12core.dll".to_string))
  elsif api == pol.API_DX11
    specs.push!(DllSpec.new(layer: "dxvk".to_string, dll_name: "dxgi.dll".to_string))
    specs.push!(DllSpec.new(layer: "dxvk".to_string, dll_name: "d3d11.dll".to_string))
    specs.push!(DllSpec.new(layer: "dxvk".to_string, dll_name: "d3d10core.dll".to_string))
  elsif api == pol.API_DX9
    specs.push!(DllSpec.new(layer: "dxvk".to_string, dll_name: "dxgi.dll".to_string))
    if !suppress_d3d9
      specs.push!(DllSpec.new(layer: "dxvk".to_string, dll_name: "d3d9.dll".to_string))
      specs.push!(DllSpec.new(layer: "dxvk".to_string, dll_name: "d3d8.dll".to_string))
    end
  elsif api == pol.API_GL
    specs.push!(DllSpec.new(layer: "zink".to_string, dll_name: "opengl32.dll".to_string))
    specs.push!(DllSpec.new(layer: "zink".to_string, dll_name: "libgallium_wgl.dll".to_string))
  else
    specs.push!(DllSpec.new(layer: "dxvk".to_string, dll_name: "dxgi.dll".to_string))
    specs.push!(DllSpec.new(layer: "dxvk".to_string, dll_name: "d3d11.dll".to_string))
    specs.push!(DllSpec.new(layer: "dxvk".to_string, dll_name: "d3d10core.dll".to_string))
    specs.push!(DllSpec.new(layer: "vkd3d".to_string, dll_name: "d3d12.dll".to_string))
    specs.push!(DllSpec.new(layer: "vkd3d".to_string, dll_name: "d3d12core.dll".to_string))
    if !suppress_d3d9
      specs.push!(DllSpec.new(layer: "dxvk".to_string, dll_name: "d3d9.dll".to_string))
      specs.push!(DllSpec.new(layer: "dxvk".to_string, dll_name: "d3d8.dll".to_string))
    end
    specs.push!(DllSpec.new(layer: "zink".to_string, dll_name: "opengl32.dll".to_string))
    specs.push!(DllSpec.new(layer: "zink".to_string, dll_name: "libgallium_wgl.dll".to_string))
  end
  specs
end

pub def backup_path_for(dest_path: StrView) -> String
  "#{dest_path}.helios-bak"
end

def is_dir_ui_shell?(dir_path: StrView) -> Bool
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

def is_binding_healthy?(b: led.DirBinding) -> Bool
  return false if b.files.empty?
  i: Size = 0_u64
  while i < b.files.size
    return false if !fs.exists?(b.files[i].dest_path)
    i += 1_u64
  end
  true
end

def copy_file_bytes!(src: StrView, dst: StrView) -> Result[Unit, String]
  bytes = match fs.read_bytes(src)
    when Ok(b)  then b
    when Err(_) then return Err("failed to read #{src}")
  end
  match fs.write_bytes(dst, bytes.as_bytes)
    when Ok(_)  then Ok(Unit)
    when Err(_) then Err("failed to write #{dst}")
  end
end

# Binds a single directory to arch-matched Helios DXVK/VKD3D/Zink DLLs and records into `ledger`.
pub def bind_single_dir!(
  helios_dir: StrView,
  target_dir: StrView,
  arch: UInt32,
  opts: BindOptions,
  mut ledger: led.BindingsLedger
) -> Result[BindOutcome, String]
  return Err("unsafe helios_dir path") if !pol.is_path_traversal_free?(helios_dir)
  return Err("unsafe target_dir path") if !pol.is_path_traversal_free?(target_dir)
  return Err("invalid API profile") if !pol.api_profile_valid?(opts.api)
  return Err("target directory does not exist: #{target_dir}") if !fs.exists?(target_dir)

  dir_key = led.normalize_dir_key(target_dir)
  ui_dir = is_dir_ui_shell?(target_dir)
  suppress_d3d9 = opts.skip_d3d9_ui && ui_dir
  skipped_d3d9 = pol.binding_d3d9_suppressed?(opts.api, opts.with_d3d9, opts.skip_d3d9_ui, ui_dir)

  if opts.only_new
    if idx = ledger.find_dir_index(dir_key)
      if is_binding_healthy?(ledger.bindings[idx])
        return Ok(BindOutcome.new(
          target_dir: dir_key,
          arch: ledger.bindings[idx].arch,
          api_profile: ledger.bindings[idx].api_profile,
          placed: 0_u64,
          copied: 0_u64,
          backed_up: 0_u64,
          missing_sources: Array[String].new,
          skipped_d3d9_for_ui: skipped_d3d9,
          skipped_already_bound: true,
          dry_run: opts.dry_run
        ))
      end
    end
  end

  specs = required_dll_specs(opts.api, opts.with_d3d9, suppress_d3d9)
  arch_sub = led.arch_dir_name(arch)
  mut placed: UInt64 = 0_u64
  mut copied: UInt64 = 0_u64
  mut backed_up: UInt64 = 0_u64
  mut missing = Array[String].new
  mut bound_files = Array[led.BoundFile].new

  i: Size = 0_u64
  while i < specs.size
    sp = specs[i]
    if !pol.path_is_safe_rel_name?(sp.dll_name)
      return Err("unsafe DLL filename: #{sp.dll_name}")
    end
    src = path.join(path.join(path.join(helios_dir, sp.layer), arch_sub), sp.dll_name)
    if !fs.exists?(src)
      missing.push!(src)
      i += 1_u64
      next
    end
    dst = path.join(target_dir, sp.dll_name)
    if opts.dry_run
      placed += 1_u64
      i += 1_u64
      next
    end

    mut bak_opt: Option[String] = None
    already_managed = false
    if prev_idx = ledger.find_dir_index(dir_key)
      prev_b = ledger.bindings[prev_idx]
      pf_i: Size = 0_u64
      while pf_i < prev_b.files.size
        if pe.ascii_eq_ci?(prev_b.files[pf_i].dll_name, sp.dll_name)
          already_managed = true
          bak_opt = prev_b.files[pf_i].backup_path
          break
        end
        pf_i += 1_u64
      end
    end

    if fs.exists?(dst)
      if already_managed
        _ = fs.remove_file(dst)
      else
        bak = backup_path_for(dst)
        if !fs.exists?(bak)
          _ = try fs.rename(dst, bak).map_err { |_e| "failed to backup #{dst}" }
          backed_up += 1_u64
        else
          _ = fs.remove_file(dst)
        end
        bak_opt = Some(bak)
      end
    end

    try copy_file_bytes!(src, dst)
    placed += 1_u64
    copied += 1_u64
    bound_files.push!(led.BoundFile.new(
      dll_name: sp.dll_name,
      source_path: src,
      dest_path: dst,
      backup_path: bak_opt,
      mode: pol.LINK_COPY
    ))
    i += 1_u64
  end

  if !opts.dry_run && !bound_files.empty?
    ledger.upsert!(led.DirBinding.new(
      target_dir: dir_key,
      arch: arch,
      api_profile: opts.api,
      with_d3d9: opts.with_d3d9,
      skip_d3d9_ui: opts.skip_d3d9_ui,
      files: bound_files
    ))
  end

  Ok(BindOutcome.new(
    target_dir: dir_key,
    arch: arch,
    api_profile: opts.api,
    placed: placed,
    copied: copied,
    backed_up: backed_up,
    missing_sources: missing,
    skipped_d3d9_for_ui: skipped_d3d9,
    skipped_already_bound: false,
    dry_run: opts.dry_run
  ))
end

# Unbinds Helios-placed DLLs under `target_opt` (or all bindings if `None`) and restores `.helios-bak` backups.
pub def unbind_path!(
  ledger_path: StrView,
  target_opt: Option[StrView]
) -> Result[UnbindOutcome, String]
  mut ledger = try led.BindingsLedger.load_file(ledger_path)
  mut kept = Array[led.DirBinding].new
  mut unbound_dirs: UInt64 = 0_u64
  mut removed_files: UInt64 = 0_u64
  mut restored_backups: UInt64 = 0_u64

  i: Size = 0_u64
  while i < ledger.bindings.size
    b = ledger.bindings[i]
    should_unbind = match target_opt
      when Some(root) then led.is_same_or_subpath?(b.target_dir, root)
      when None       then true
    end
    if should_unbind
      unbound_dirs += 1_u64
      j: Size = 0_u64
      while j < b.files.size
        f = b.files[j]
        if pol.is_path_traversal_free?(f.dest_path) && fs.exists?(f.dest_path)
          _ = fs.remove_file(f.dest_path)
          removed_files += 1_u64
        end
        if bp = f.backup_path
          if pol.is_path_traversal_free?(bp) && fs.exists?(bp)
            _ = fs.rename(bp, f.dest_path)
            restored_backups += 1_u64
          end
        end
        j += 1_u64
      end
    else
      kept.push!(b)
    end
    i += 1_u64
  end

  ledger.bindings = kept
  try ledger.save_file!(ledger_path)
  Ok(UnbindOutcome.new(
    unbound_dirs: unbound_dirs,
    removed_files: removed_files,
    restored_backups: restored_backups
  ))
end

# Refreshes all recorded bindings from `helios_dir`, pruning vanished target directories.
pub def rebind_all!(
  helios_dir: StrView,
  ledger_path: StrView
) -> Result[RebindOutcome, String]
  mut old_ledger = try led.BindingsLedger.load_file(ledger_path)
  mut new_ledger = led.BindingsLedger.create
  mut rebound_dirs: UInt64 = 0_u64
  mut pruned_dirs: UInt64 = 0_u64
  mut placed_files: UInt64 = 0_u64

  i: Size = 0_u64
  while i < old_ledger.bindings.size
    b = old_ledger.bindings[i]
    if !fs.exists?(b.target_dir)
      pruned_dirs += 1_u64
      i += 1_u64
      next
    end
    # Extract metadata BEFORE moving `b` into `new_ledger` so `bind_single_dir!` preserves
    # original `.helios-bak` ownership and never backs up Helios's own DLLs on rebind!
    tdir = b.target_dir.to_string
    arch = b.arch
    opts = BindOptions.new(
      recursive: false,
      api: b.api_profile,
      with_d3d9: b.with_d3d9,
      skip_d3d9_ui: b.skip_d3d9_ui,
      all_exes: false,
      arch_override: Some(b.arch),
      dry_run: false,
      only_new: false
    )
    new_ledger.upsert!(take b)
    out = try bind_single_dir!(helios_dir, tdir, arch, opts, mut new_ledger)
    rebound_dirs += 1_u64
    placed_files += out.placed
    i += 1_u64
  end

  try new_ledger.save_file!(ledger_path)
  Ok(RebindOutcome.new(
    rebound_dirs: rebound_dirs,
    pruned_dirs: pruned_dirs,
    placed_files: placed_files
  ))
end

pub def inspect_status(helios_dir: StrView, ledger_path: StrView) -> Result[StatusSummary, String]
  ledger = try led.BindingsLedger.load_file(ledger_path)
  dxvk_conf = path.join(path.join(helios_dir, "dxvk"), "dxvk.conf")
  mut healthy: UInt64 = 0_u64
  i: Size = 0_u64
  while i < ledger.bindings.size
    if is_binding_healthy?(ledger.bindings[i])
      healthy += 1_u64
    end
    i += 1_u64
  end
  Ok(StatusSummary.new(
    helios_dir: helios_dir.to_string,
    ledger_path: ledger_path.to_string,
    dxvk_conf_present: fs.exists?(dxvk_conf),
    active_bindings: ledger.binding_count,
    healthy_bindings: healthy
  ))
end

# Computes launch environment overrides (`DXVK_CONFIG_FILE`, `HELIOS_TRANSPORT`).
pub def build_launch_env(
  helios_dir: StrView,
  transport_opt: Option[StrView]
) -> Array[LaunchEnvEntry]
  mut env_list = Array[LaunchEnvEntry].new
  dxvk_conf = path.join(path.join(helios_dir, "dxvk"), "dxvk.conf")
  if fs.exists?(dxvk_conf)
    env_list.push!(LaunchEnvEntry.new(key: "DXVK_CONFIG_FILE".to_string, value: dxvk_conf))
  end
  if tr = transport_opt
    if !tr.empty?
      env_list.push!(LaunchEnvEntry.new(key: "HELIOS_TRANSPORT".to_string, value: tr.to_string))
    end
  end
  env_list
end

# ============================================================================
# Valve Steam `libraryfolders.vdf` Parser (Modern Nested + Legacy Flat VDF)
# ============================================================================

def is_all_ascii_digits?(s: StrView) -> Bool
  return false if s.empty?
  i = 0
  while i < s.size
    b = s.byte_at(i)
    return false if b < 48_u8 || b > 57_u8
    i += 1
  end
  true
end

def tokenize_vdf(input: StrView) -> Array[String]
  mut tokens = Array[String].new
  n = input.size
  i = 0
  while i < n
    b = input.byte_at(i)
    if b == 32_u8 || b == 9_u8 || b == 10_u8 || b == 13_u8
      i += 1
      next
    end
    # Skip `//` line comments
    if b == 47_u8 && i + 1 < n && input.byte_at(i + 1) == 47_u8
      while i < n && input.byte_at(i) != 10_u8
        i += 1
      end
      next
    end
    if b == 123_u8
      tokens.push!("{".to_string)
      i += 1
      next
    elsif b == 125_u8
      tokens.push!("}".to_string)
      i += 1
      next
    elsif b == 34_u8
      i += 1
      mut s = String.new
      while i < n
        c = input.byte_at(i)
        if c == 92_u8 && i + 1 < n
          nxt = input.byte_at(i + 1)
          if nxt == 92_u8
            s.push_byte!(92_u8)
          elsif nxt == 34_u8
            s.push_byte!(34_u8)
          elsif nxt == 110_u8
            s.push_byte!(10_u8)
          elsif nxt == 116_u8
            s.push_byte!(9_u8)
          else
            s.push_byte!(92_u8)
            s.push_byte!(nxt)
          end
          i += 2
          next
        elsif c == 34_u8
          i += 1
          break
        end
        s.push_byte!(c)
        i += 1
      end
      tokens.push!(s)
      next
    end
    mut u = String.new
    while i < n
      c = input.byte_at(i)
      break if c == 32_u8 || c == 9_u8 || c == 10_u8 || c == 13_u8 || c == 123_u8 || c == 125_u8 || c == 34_u8
      u.push_byte!(c)
      i += 1
    end
    if !u.empty?
      tokens.push!(u)
    end
  end
  tokens
end

# Parses Valve's `libraryfolders.vdf` (modern nested & legacy flat formats) and returns unique library paths.
pub def parse_library_folders_vdf(vdf_text: StrView) -> Array[String]
  tokens = tokenize_vdf(vdf_text)
  mut paths = Array[String].new
  depth: UInt64 = 0_u64
  i: Size = 0_u64
  while i < tokens.size
    tok = tokens[i]
    if tok == "{"
      depth += 1_u64
      i += 1_u64
    elsif tok == "}"
      if depth > 0_u64
        depth -= 1_u64
      end
      i += 1_u64
    else
      if i + 1_u64 < tokens.size
        val = tokens[i + 1_u64]
        if val != "{" && val != "}"
          is_modern = depth >= 2_u64 && pe.ascii_eq_ci?(tok, "path")
          is_legacy = depth == 1_u64 && is_all_ascii_digits?(tok)
          if (is_modern || is_legacy) && !val.empty? && pol.is_path_traversal_free?(val)
            # Push unique
            dup = false
            k: Size = 0_u64
            while k < paths.size
              if led.paths_equal?(paths[k], val)
                dup = true
                break
              end
              k += 1_u64
            end
            if !dup
              paths.push!(val)
            end
          end
          i += 2_u64
          next
        end
      end
      i += 1_u64
    end
  end
  paths
end

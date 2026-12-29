# Helios Control (`helios-ctl`) — Manifest Binder, Unbinder, Rebinder, Status,
# Hardlink Placement, Steam Auto-Discovery & Ephemeral Process Launcher

module HeliosCtlBinder

import std.io.fs as fs
import std.io.path as path
import std.os as os
import std.os.process as proc
import policy as pol
import pe as pe
import ledger as led
import discover as disc

#[cfg(not(windows))]
extern_spec("libc", allocator: :none)
  def c_hardlink(borrows oldpath: RawPtr, borrows newpath: RawPtr) -> Int32 as "link"
end

#[cfg(windows)]
extern_spec("kernel32", link: "kernel32", allocator: :none)
  def win_create_hard_link_a(borrows dst: RawPtr, borrows src: RawPtr, sec: RawPtr) -> Int32 as "CreateHardLinkA"
end

#[cfg(windows)]
extern_spec("advapi32", link: "advapi32", allocator: :none)
  def win_reg_open_key_ex_a(
    hkey: UInt64,
    borrows subkey: RawPtr,
    opts: UInt32,
    sam: UInt32,
    borrows_mut out_hkey: RawPtr
  ) -> Int32 as "RegOpenKeyExA"
  def win_reg_query_value_ex_a(
    hkey: UInt64,
    borrows val_name: RawPtr,
    reserved: RawPtr,
    borrows_mut out_type: RawPtr,
    borrows_mut out_data: RawPtr,
    borrows_mut out_len: RawPtr
  ) -> Int32 as "RegQueryValueExA"
  def win_reg_close_key(hkey: UInt64) -> Int32 as "RegCloseKey"
end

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
  hardlinked: UInt64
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

pub struct RuntimeLayerStatus
  layer: String
  arch: UInt32
  present_dlls: Array[String]
  missing_dlls: Array[String]
end

pub struct BindingHealthEntry
  target_dir: String
  arch: UInt32
  api_profile: UInt32
  dir_exists: Bool
  present_files: UInt64
  total_files: UInt64
end

pub struct StatusSummary
  helios_dir: String
  ledger_path: String
  icd_x64_present: Bool
  icd_x86_present: Bool
  dxvk_conf_present: Bool
  runtimes: Array[RuntimeLayerStatus]
  bindings: Array[BindingHealthEntry]
  active_bindings: UInt64
  healthy_bindings: UInt64
end

pub struct LaunchEnvEntry
  key: String
  value: String
end

pub struct LaunchOptions
  bind: BindOptions
  transport: Option[String]
  ephemeral: Bool
end

impl LaunchOptions
  pub def default -> LaunchOptions
    LaunchOptions.new(
      bind: BindOptions.default,
      transport: None,
      ephemeral: false
    )
  end
end

pub struct SteamBindSummary
  steam_roots: Array[String]
  library_roots: Array[String]
  game_dirs_scanned: UInt64
  outcomes: Array[BindOutcome]
end

#[cfg(windows)]
pub def default_helios_dir -> String
  if env_dir = os.env("HELIOS_INSTALL_DIR")
    return env_dir if !env_dir.empty?
  end
  "C:\\Program Files\\Infinibay\\Helios".to_string
end

#[cfg(not(windows))]
pub def default_helios_dir -> String
  if env_dir = os.env("HELIOS_INSTALL_DIR")
    return env_dir if !env_dir.empty?
  end
  "/usr/local/share/helios".to_string
end

pub def is_ui_shell_marker?(name: StrView) -> Bool
  disc.is_ui_shell_marker?(name)
end

pub def should_skip_subdir?(name: StrView) -> Bool
  disc.should_skip_subdir?(name)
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
# Exact parity with `helios-ctl/src/binder.rs` and `policy.api_profile_dll_count_verified`.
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

def to_nul_bytes(s: StrView) -> Array[UInt8]
  mut buf = Array[UInt8].with_capacity((s.size + 1).to_size)
  i = 0
  while i < s.size
    buf.push!(s.byte_at(i))
    i += 1
  end
  buf.push!(0_u8)
  buf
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

#[cfg(not(windows))]
def try_native_hardlink!(src: StrView, dst: StrView) -> Bool
  src_c = to_nul_bytes(src)
  dst_c = to_nul_bytes(dst)
  rc = trusted(reason: "src_c and dst_c are NUL-terminated path buffers valid for the synchronous POSIX link(2) call") do
    libc.c_hardlink(src_c.as_ptr, dst_c.as_ptr)
  end
  rc == 0_i32
end

#[cfg(windows)]
def try_native_hardlink!(src: StrView, dst: StrView) -> Bool
  src_c = to_nul_bytes(src)
  dst_c = to_nul_bytes(dst)
  rc = trusted(reason: "src_c and dst_c are NUL-terminated path buffers valid for synchronous Win32 CreateHardLinkA") do
    kernel32.win_create_hard_link_a(dst_c.as_ptr, src_c.as_ptr, Ffi.null)
  end
  rc != 0_i32
end

# Places `src` at `dst` using a filesystem hardlink first, falling back to a full byte copy
# across mount/volume boundaries (`EXDEV`) or filesystems without hardlink support.
pub def link_or_copy!(src: StrView, dst: StrView) -> Result[UInt32, String]
  return Err("unsafe source path") if !pol.is_path_traversal_free?(src)
  return Err("unsafe destination path") if !pol.is_path_traversal_free?(dst)
  if try_native_hardlink!(src, dst)
    return Ok(pol.LINK_HARDLINK)
  end
  try copy_file_bytes!(src, dst)
  Ok(pol.LINK_COPY)
end

def find_existing_ci(dir_path: StrView, file_name: StrView) -> Option[String]
  exact = path.join(dir_path, file_name)
  return Some(exact) if fs.exists?(exact)
  entries = match fs.read_dir(dir_path)
    when Ok(list) then list
    when Err(_)   then return None
  end
  i: Size = 0_u64
  while i < entries.size
    if pe.ascii_eq_ci?(entries[i].name, file_name)
      return Some(entries[i].path)
    end
    i += 1_u64
  end
  None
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
  ui_dir = disc.is_dir_ui_shell?(target_dir)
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
          hardlinked: 0_u64,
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
  mut hardlinked: UInt64 = 0_u64
  mut copied: UInt64 = 0_u64
  mut backed_up: UInt64 = 0_u64
  mut missing = Array[String].new
  mut bound_files = Array[led.BoundFile].new

  # Snapshot prior managed file metadata so re-binding preserves original `.helios-bak`
  # pointers and removes any obsolete Helios DLLs when narrowing an API profile.
  mut prev_dlls = Array[String].new
  mut prev_dests = Array[String].new
  mut prev_baks = Array[Option[String]].new
  mut prev_kept = Array[Bool].new
  if prev_idx = ledger.find_dir_index(dir_key)
    prev_b = ledger.bindings[prev_idx]
    pi: Size = 0_u64
    while pi < prev_b.files.size
      prev_dlls.push!(prev_b.files[pi].dll_name.to_string)
      prev_dests.push!(prev_b.files[pi].dest_path.to_string)
      bak_copy: Option[String] = match prev_b.files[pi].backup_path
        when Some(s) then Some(s.to_string)
        when None    then None
      end
      prev_baks.push!(bak_copy)
      prev_kept.push!(false)
      pi += 1_u64
    end
  end

  i: Size = 0_u64
  while i < specs.size
    sp = specs[i]
    if !pol.path_is_safe_rel_name?(sp.dll_name)
      return Err("unsafe DLL filename: #{sp.dll_name}")
    end
    src_dir = path.join(path.join(helios_dir, sp.layer), arch_sub)
    src = match find_existing_ci(src_dir, sp.dll_name)
      when Some(found_src) then found_src
      when None then
        missing.push!("#{sp.layer}/#{arch_sub}/#{sp.dll_name}")
        i += 1_u64
        next
    end
    if opts.dry_run
      placed += 1_u64
      i += 1_u64
      next
    end

    dst = path.join(target_dir, sp.dll_name)
    mut bak_opt: Option[String] = None
    already_managed = false
    pf_i: Size = 0_u64
    while pf_i < prev_dlls.size
      if pe.ascii_eq_ci?(prev_dlls[pf_i], sp.dll_name)
        already_managed = true
        prev_kept[pf_i] = true
        bak_opt = match prev_baks[pf_i]
          when Some(s) then Some(s.to_string)
          when None    then None
        end
        break
      end
      pf_i += 1_u64
    end

    if existing_dst = find_existing_ci(target_dir, sp.dll_name)
      if already_managed
        _ = fs.remove_file(existing_dst)
      else
        bak = backup_path_for(existing_dst)
        if !fs.exists?(bak)
          _ = try fs.rename(existing_dst, bak).map_err { |_e| "failed to backup #{existing_dst}" }
          backed_up += 1_u64
        else
          _ = fs.remove_file(existing_dst)
        end
        bak_opt = Some(bak)
      end
    end

    mode = try link_or_copy!(src, dst)
    placed += 1_u64
    if mode == pol.LINK_HARDLINK
      hardlinked += 1_u64
    else
      copied += 1_u64
    end
    bound_files.push!(led.BoundFile.new(
      dll_name: sp.dll_name,
      source_path: src,
      dest_path: dst,
      backup_path: bak_opt,
      mode: mode
    ))
    i += 1_u64
  end

  if !opts.dry_run
    # Remove previously Helios-placed DLLs no longer required by the new profile & restore backups.
    ob_i: Size = 0_u64
    while ob_i < prev_dlls.size
      if !prev_kept[ob_i]
        ob_dst = prev_dests[ob_i]
        if pol.is_path_traversal_free?(ob_dst) && fs.exists?(ob_dst)
          _ = fs.remove_file(ob_dst)
        end
        if bp = prev_baks[ob_i]
          if pol.is_path_traversal_free?(bp) && fs.exists?(bp)
            _ = fs.rename(bp, ob_dst)
          end
        end
      end
      ob_i += 1_u64
    end

    if !bound_files.empty?
      ledger.upsert!(led.DirBinding.new(
        target_dir: dir_key,
        arch: arch,
        api_profile: opts.api,
        with_d3d9: opts.with_d3d9,
        skip_d3d9_ui: opts.skip_d3d9_ui,
        files: bound_files
      ))
    end
  end

  Ok(BindOutcome.new(
    target_dir: dir_key,
    arch: arch,
    api_profile: opts.api,
    placed: placed,
    hardlinked: hardlinked,
    copied: copied,
    backed_up: backed_up,
    missing_sources: missing,
    skipped_d3d9_for_ui: skipped_d3d9,
    skipped_already_bound: false,
    dry_run: opts.dry_run
  ))
end

# Binds a single `.exe` file, a single directory, or recursively binds all graphics-importing
# executable directories under `target_path`.
pub def bind_path!(
  helios_dir: StrView,
  ledger_path: StrView,
  target_path: StrView,
  opts: BindOptions
) -> Result[Array[BindOutcome], String]
  return Err("unsafe helios_dir path") if !pol.is_path_traversal_free?(helios_dir)
  return Err("unsafe target path") if !pol.is_path_traversal_free?(target_path)
  return Err("invalid API profile") if !pol.api_profile_valid?(opts.api)
  return Err("target path does not exist: #{target_path}") if !fs.exists?(target_path)

  mut targets = Array[disc.DiscoveredTarget].new
  if fs.is_file?(target_path)
    parent = path.dirname(target_path)
    return Err("target file has no parent directory") if parent.empty?
    detected_arch: Option[UInt32] = match pe.inspect_pe_file(target_path)
      when Some(info) then Some(info.arch)
      when None       then None
    end
    arch = match opts.arch_override
      when Some(ov) then ov
      when None then
        match detected_arch
          when Some(da) then da
          when None     then pol.ARCH_X64
        end
    end
    targets.push!(disc.DiscoveredTarget.new(
      dir_path: parent.to_string,
      arch: arch,
      gfx_kind: pol.DIR_GFX_DIRECTX
    ))
  elsif opts.recursive
    targets = try disc.discover_recursive_targets(target_path, opts.all_exes, opts.arch_override)
  else
    exes = try disc.inspect_exes_in_dir(target_path)
    detected_arch = disc.choose_arch_for_dir(exes, false)
    arch = match opts.arch_override
      when Some(ov) then ov
      when None then
        match detected_arch
          when Some(da) then da
          when None     then pol.ARCH_X64
        end
    end
    targets.push!(disc.DiscoveredTarget.new(
      dir_path: target_path.to_string,
      arch: arch,
      gfx_kind: pol.DIR_GFX_DIRECTX
    ))
  end

  mut ledger = try led.BindingsLedger.load_file(ledger_path)
  mut outcomes = Array[BindOutcome].with_capacity(targets.size)
  mut mutated = false

  i: Size = 0_u64
  while i < targets.size
    t = targets[i]
    eff_api = pol.effective_api_for_dir_kind(opts.api, t.gfx_kind)
    eff_d3d9 = pol.effective_with_d3d9_for_dir_kind(opts.api, opts.with_d3d9, t.gfx_kind)
    eff_opts = BindOptions.new(
      recursive: opts.recursive,
      api: eff_api,
      with_d3d9: eff_d3d9,
      skip_d3d9_ui: opts.skip_d3d9_ui,
      all_exes: opts.all_exes,
      arch_override: opts.arch_override,
      dry_run: opts.dry_run,
      only_new: opts.only_new
    )
    out = try bind_single_dir!(helios_dir, t.dir_path, t.arch, eff_opts, mut ledger)
    if !out.dry_run && !out.skipped_already_bound && out.placed > 0_u64
      mutated = true
    end
    outcomes.push!(out)
    i += 1_u64
  end

  if mutated && !opts.dry_run
    try ledger.save_file!(ledger_path)
  end
  Ok(outcomes)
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

def inspect_runtime_layer(helios_dir: StrView, layer: StrView, arch: UInt32, expected: Array[String]) -> RuntimeLayerStatus
  arch_sub = led.arch_dir_name(arch)
  dir = path.join(path.join(helios_dir, layer), arch_sub)
  mut present = Array[String].new
  mut missing = Array[String].new
  i: Size = 0_u64
  while i < expected.size
    dll = expected[i]
    if find_existing_ci(dir, dll).some?
      present.push!(dll.to_string)
    else
      missing.push!(dll.to_string)
    end
    i += 1_u64
  end
  RuntimeLayerStatus.new(
    layer: layer.to_string,
    arch: arch,
    present_dlls: present,
    missing_dlls: missing
  )
end

pub def inspect_status(helios_dir: StrView, ledger_path: StrView) -> Result[StatusSummary, String]
  ledger = try led.BindingsLedger.load_file(ledger_path)
  dxvk_conf = path.join(path.join(helios_dir, "dxvk"), "dxvk.conf")
  icd_x64 = fs.is_file?(path.join(helios_dir, "helios_vk_icd.dll"))
  icd_x86 = fs.is_file?(path.join(helios_dir, "helios_vk_icd32.dll"))

  mut dxvk_expected = Array[String].new
  dxvk_expected.push!("dxgi.dll".to_string)
  dxvk_expected.push!("d3d11.dll".to_string)
  dxvk_expected.push!("d3d10core.dll".to_string)
  dxvk_expected.push!("d3d9.dll".to_string)
  mut vkd3d_expected = Array[String].new
  vkd3d_expected.push!("d3d12.dll".to_string)
  vkd3d_expected.push!("d3d12core.dll".to_string)
  mut zink_expected = Array[String].new
  zink_expected.push!("opengl32.dll".to_string)
  zink_expected.push!("libgallium_wgl.dll".to_string)

  mut runtimes = Array[RuntimeLayerStatus].new
  runtimes.push!(inspect_runtime_layer(helios_dir, "dxvk", pol.ARCH_X64, dxvk_expected))
  runtimes.push!(inspect_runtime_layer(helios_dir, "dxvk", pol.ARCH_X32, dxvk_expected))
  runtimes.push!(inspect_runtime_layer(helios_dir, "vkd3d", pol.ARCH_X64, vkd3d_expected))
  runtimes.push!(inspect_runtime_layer(helios_dir, "vkd3d", pol.ARCH_X32, vkd3d_expected))
  runtimes.push!(inspect_runtime_layer(helios_dir, "zink", pol.ARCH_X64, zink_expected))
  runtimes.push!(inspect_runtime_layer(helios_dir, "zink", pol.ARCH_X32, zink_expected))

  mut healthy: UInt64 = 0_u64
  mut binding_entries = Array[BindingHealthEntry].new
  i: Size = 0_u64
  while i < ledger.bindings.size
    b = ledger.bindings[i]
    dir_ok = fs.is_dir?(b.target_dir)
    mut present_cnt: UInt64 = 0_u64
    j: Size = 0_u64
    while j < b.files.size
      if fs.exists?(b.files[j].dest_path)
        present_cnt += 1_u64
      end
      j += 1_u64
    end
    total_cnt = b.files.size.to_u64
    if dir_ok && total_cnt > 0_u64 && present_cnt == total_cnt
      healthy += 1_u64
    end
    binding_entries.push!(BindingHealthEntry.new(
      target_dir: b.target_dir.to_string,
      arch: b.arch,
      api_profile: b.api_profile,
      dir_exists: dir_ok,
      present_files: present_cnt,
      total_files: total_cnt
    ))
    i += 1_u64
  end

  Ok(StatusSummary.new(
    helios_dir: helios_dir.to_string,
    ledger_path: ledger_path.to_string,
    icd_x64_present: icd_x64,
    icd_x86_present: icd_x86,
    dxvk_conf_present: fs.exists?(dxvk_conf),
    runtimes: runtimes,
    bindings: binding_entries,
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

# Ensures `exe_path`'s directory is bound, sets DXVK/Helios env vars, executes `exe_path` with
# `child_args`, and (when `opts.ephemeral` is true and this call created the binding) unbinds
# deterministically on exit via `defer`.
pub def launch_exe!(
  helios_dir: StrView,
  ledger_path: StrView,
  exe_path: StrView,
  child_args: Array[String],
  opts: LaunchOptions
) -> Result[Int32, String]
  return Err("unsafe executable path") if !pol.is_path_traversal_free?(exe_path)
  return Err("executable not found: #{exe_path}") if !fs.is_file?(exe_path)

  parent_dir = path.dirname(exe_path)
  return Err("executable has no parent directory") if parent_dir.empty?

  ledger = try led.BindingsLedger.load_file(ledger_path)
  dir_key = led.normalize_dir_key(parent_dir)
  was_already_bound = ledger.find_dir_index(dir_key).some?

  if !was_already_bound
    _ = try bind_path!(helios_dir, ledger_path, exe_path, opts.bind)
  end

  defer do
    if opts.ephemeral && !was_already_bound
      _ = unbind_path!(ledger_path, Some(parent_dir))
    end
  end

  mut cmd = proc.Command.new(exe_path)
  cmd.args!(child_args)
  cmd.cwd!(parent_dir)
  cmd.pipe_stdio!(false, false, false)

  dxvk_conf = path.join(path.join(helios_dir, "dxvk"), "dxvk.conf")
  if fs.is_file?(dxvk_conf) && os.env("DXVK_CONFIG_FILE").none?
    cmd.env!("DXVK_CONFIG_FILE", dxvk_conf)
  end
  if tr = opts.transport
    if !tr.empty?
      cmd.env!("HELIOS_TRANSPORT", tr)
    end
  end

  mut child = match cmd.spawn!
    when Ok(c)  then c
    when Err(_) then return Err("failed to spawn executable: #{exe_path}")
  end
  match child.wait!
    when Ok(code) then Ok(code)
    when Err(_)   then Err("failed waiting for executable: #{exe_path}")
  end
end

# ============================================================================
# Valve Steam Discovery, Windows Registry Helper & `libraryfolders.vdf` Parser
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

def trim_ascii_ws(s: StrView) -> StrView
  lo = 0
  hi = s.size
  while lo < hi
    b = s.byte_at(lo)
    break if b != 32_u8 && b != 9_u8 && b != 10_u8 && b != 13_u8 && b != 0_u8
    lo += 1
  end
  while hi > lo
    b = s.byte_at(hi - 1)
    break if b != 32_u8 && b != 9_u8 && b != 10_u8 && b != 13_u8 && b != 0_u8
    hi -= 1
  end
  s.slice(lo, hi)
end

# Parses and normalizes a Windows Registry Steam path value (`SteamPath` / `InstallPath`),
# converting forward slashes to backslashes for Windows drive paths and rejecting traversal.
pub def parse_win_reg_steam_value(raw: StrView) -> Option[String]
  trimmed = trim_ascii_ws(raw)
  return None if trimmed.empty? || !pol.is_path_traversal_free?(trimmed)
  has_drive = trimmed.size >= 2 && trimmed.byte_at(1) == 58_u8 # ':'
  mut out = String.with_capacity(trimmed.size)
  i = 0
  while i < trimmed.size
    b = trimmed.byte_at(i)
    if has_drive && b == 47_u8
      out.push_byte!(92_u8)
    else
      out.push_byte!(b)
    end
    i += 1
  end
  Some(out)
end

def push_unique_path!(mut list: Array[String], p: StrView)
  return if p.empty?
  i: Size = 0_u64
  while i < list.size
    return if led.paths_equal?(list[i], p)
    i += 1_u64
  end
  list.push!(p.to_string)
end

#[cfg(windows)]
def read_win_reg_string(hive: UInt64, subkey: StrView, value_name: StrView) -> Option[String]
  sub_c = to_nul_bytes(subkey)
  val_c = to_nul_bytes(value_name)
  mut hkey_slot = Array[UInt64].with_capacity(1_u64)
  hkey_slot.push!(0_u64)
  rc = trusted(reason: "sub_c is NUL-terminated and hkey_slot has 1 UInt64 slot for Win32 RegOpenKeyExA") do
    advapi32.win_reg_open_key_ex_a(hive, sub_c.as_ptr, 0_u32, 0x0002_0019_u32, hkey_slot.as_mut_ptr)
  end
  hkey = hkey_slot[0]
  return None if rc != 0_i32 || hkey == 0_u64

  defer do
    trusted(reason: "closing opened Win32 registry key handle once via RegCloseKey") do
      _ = advapi32.win_reg_close_key(hkey)
    end
  end

  mut reg_type = Array[UInt32].with_capacity(1_u64)
  reg_type.push!(0_u32)
  mut byte_len = Array[UInt32].with_capacity(1_u64)
  byte_len.push!(1024_u32)
  mut buf = Array[UInt8].with_capacity(1024_u64)
  bi = 0
  while bi < 1024
    buf.push!(0_u8)
    bi += 1
  end
  rc_q = trusted(reason: "buf has 1024B capacity matching byte_len for synchronous Win32 RegQueryValueExA") do
    advapi32.win_reg_query_value_ex_a(
      hkey,
      val_c.as_ptr,
      Ffi.null,
      reg_type.as_mut_ptr,
      buf.as_mut_ptr,
      byte_len.as_mut_ptr
    )
  end
  return None if rc_q != 0_i32
  rt = reg_type[0]
  return None if rt != 1_u32 && rt != 2_u32 # REG_SZ / REG_EXPAND_SZ

  blen = byte_len[0].to_u64
  limit = if blen < 1024_u64 then blen else 1024_u64 end
  mut raw_s = String.new
  k: UInt64 = 0_u64
  while k < limit
    b = buf[k.to_size]
    break if b == 0_u8
    raw_s.push_byte!(b)
    k += 1_u64
  end
  parse_win_reg_steam_value(raw_s)
end

#[cfg(windows)]
def platform_steam_roots -> Array[String]
  mut roots = Array[String].new
  hkcu: UInt64 = 0xFFFF_FFFF_8000_0001_u64
  hklm: UInt64 = 0xFFFF_FFFF_8000_0002_u64
  if p1 = read_win_reg_string(hkcu, "Software\\Valve\\Steam", "SteamPath")
    push_unique_path!(mut roots, p1) if fs.is_dir?(p1)
  end
  if p2 = read_win_reg_string(hklm, "SOFTWARE\\WOW6432Node\\Valve\\Steam", "InstallPath")
    push_unique_path!(mut roots, p2) if fs.is_dir?(p2)
  end
  if p3 = read_win_reg_string(hklm, "SOFTWARE\\Valve\\Steam", "InstallPath")
    push_unique_path!(mut roots, p3) if fs.is_dir?(p3)
  end
  if fs.is_dir?("C:\\Program Files (x86)\\Steam")
    push_unique_path!(mut roots, "C:\\Program Files (x86)\\Steam")
  end
  if fs.is_dir?("C:\\Program Files\\Steam")
    push_unique_path!(mut roots, "C:\\Program Files\\Steam")
  end
  roots
end

#[cfg(not(windows))]
def platform_steam_roots -> Array[String]
  Array[String].new
end

# Discovers Steam installation roots (explicit `--steam-root`, `HELIOS_STEAM_ROOT`, or Windows Registry).
pub def discover_steam_roots(explicit_root: Option[StrView]) -> Array[String]
  mut roots = Array[String].new
  if root = explicit_root
    if pol.is_path_traversal_free?(root) && fs.is_dir?(root)
      push_unique_path!(mut roots, root)
    end
    return roots
  end
  if env_root = os.env("HELIOS_STEAM_ROOT")
    trimmed = trim_ascii_ws(env_root)
    if !trimmed.empty? && pol.is_path_traversal_free?(trimmed) && fs.is_dir?(trimmed)
      push_unique_path!(mut roots, trimmed)
    end
  end
  plat = platform_steam_roots
  i: Size = 0_u64
  while i < plat.size
    push_unique_path!(mut roots, plat[i])
    i += 1_u64
  end
  roots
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
          trimmed = trim_ascii_ws(val)
          is_modern = depth >= 2_u64 && pe.ascii_eq_ci?(tok, "path")
          is_legacy = depth == 1_u64 && is_all_ascii_digits?(tok)
          if (is_modern || is_legacy) && !trimmed.empty? && pol.is_path_traversal_free?(trimmed)
            push_unique_path!(mut paths, trimmed)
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

def find_steamapps_dir(library_root: StrView) -> Option[String]
  c1 = path.join(library_root, "steamapps")
  return Some(c1) if fs.is_dir?(c1)
  c2 = path.join(library_root, "SteamApps")
  return Some(c2) if fs.is_dir?(c2)
  None
end

# Expands Steam install roots into all library roots via `libraryfolders.vdf`.
pub def discover_steam_libraries(steam_roots: Array[String]) -> Array[String]
  mut libs = Array[String].new
  i: Size = 0_u64
  while i < steam_roots.size
    root = steam_roots[i]
    if fs.is_dir?(root)
      push_unique_path!(mut libs, root)
    end
    mut cands = Array[String].new
    cands.push!(path.join(path.join(root, "steamapps"), "libraryfolders.vdf"))
    cands.push!(path.join(path.join(root, "SteamApps"), "libraryfolders.vdf"))
    cands.push!(path.join(path.join(root, "config"), "libraryfolders.vdf"))
    ci: Size = 0_u64
    while ci < cands.size
      match fs.read_string(cands[ci])
        when Ok(vdf_text) then
          parsed = parse_library_folders_vdf(vdf_text)
          pi: Size = 0_u64
          while pi < parsed.size
            if fs.is_dir?(parsed[pi])
              push_unique_path!(mut libs, parsed[pi])
            end
            pi += 1_u64
          end
        when Err(_) then
      end
      ci += 1_u64
    end
    i += 1_u64
  end
  libs
end

def str_lt_local?(a: StrView, b: StrView) -> Bool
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

def sort_strings_local!(mut arr: Array[String])
  n = arr.size
  return if n <= 1_u64
  i: Size = 1_u64
  while i < n
    j = i
    while j > 0_u64 && str_lt_local?(arr[j], arr[j - 1_u64])
      tmp = arr[j]
      arr[j] = arr[j - 1_u64]
      arr[j - 1_u64] = tmp
      j -= 1_u64
    end
    i += 1_u64
  end
end

# Enumerates all installed game directories (`<library>/steamapps/common/<Game>`),
# skipping non-game Steam runtime/Proton folders.
pub def discover_steam_game_dirs(library_roots: Array[String]) -> Array[String]
  mut games = Array[String].new
  i: Size = 0_u64
  while i < library_roots.size
    if sa = find_steamapps_dir(library_roots[i])
      common = path.join(sa, "common")
      match fs.read_dir(common)
        when Ok(entries) then
          mut local_games = Array[String].new
          ei: Size = 0_u64
          while ei < entries.size
            e = entries[ei]
            if e.is_dir? && !should_skip_steam_common?(e.name)
              local_games.push!(e.path)
            end
            ei += 1_u64
          end
          sort_strings_local!(mut local_games)
          gi: Size = 0_u64
          while gi < local_games.size
            push_unique_path!(mut games, local_games[gi])
            gi += 1_u64
          end
        when Err(_) then
      end
    end
    i += 1_u64
  end
  games
end

# Discovers all Steam libraries and recursively binds every DirectX/Vulkan game directory.
pub def bind_steam_libraries!(
  helios_dir: StrView,
  ledger_path: StrView,
  explicit_root: Option[StrView],
  opts: BindOptions
) -> Result[SteamBindSummary, String]
  steam_roots = discover_steam_roots(explicit_root)
  library_roots = discover_steam_libraries(steam_roots)
  game_dirs = discover_steam_game_dirs(library_roots)

  rec_opts = BindOptions.new(
    recursive: true,
    api: opts.api,
    with_d3d9: opts.with_d3d9,
    skip_d3d9_ui: opts.skip_d3d9_ui,
    all_exes: opts.all_exes,
    arch_override: opts.arch_override,
    dry_run: opts.dry_run,
    only_new: opts.only_new
  )

  mut all_outcomes = Array[BindOutcome].new
  i: Size = 0_u64
  while i < game_dirs.size
    outs = try bind_path!(helios_dir, ledger_path, game_dirs[i], rec_opts)
    oi: Size = 0_u64
    while oi < outs.size
      all_outcomes.push!(outs[oi])
      oi += 1_u64
    end
    i += 1_u64
  end

  Ok(SteamBindSummary.new(
    steam_roots: steam_roots,
    library_roots: library_roots,
    game_dirs_scanned: game_dirs.size.to_u64,
    outcomes: all_outcomes
  ))
end

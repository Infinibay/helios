# Helios Control CLI — Manifest Binder, Unbinder, Rebinder, Status & Ephemeral Launcher
# Owns:    DLL hardlink/copy placement, ledger updates, runtime layer health checks, Steam binding orchestration
# Flow:    helios-ctl main -> binder -> steam_vdf, discover, pe, policy, ledger -> std.io.fs
# Failure: returns Err(String) without leaving partial/corrupted DLL bindings; backs up original DLLs
# Debug:   `helios-ctl --self-test` verifies PE scan, path guard, VDF parser & D3D9 UI guard

module HeliosCtlBinder

import std.io.fs as fs
import std.io.path as path
import std.os as os
import std.os.process as proc
import policy as pol
import pe as pe
import ledger as led
import discover as disc
import steam_vdf as svdf

#[cfg(not(windows))]
extern_spec("libc", allocator: :none)
  def c_hardlink(borrows oldpath: RawPtr, borrows newpath: RawPtr) -> Int32 as "link"
end

#[cfg(windows)]
extern_spec("kernel32", link: "kernel32", allocator: :none)
  def win_create_hard_link_a(borrows dst: RawPtr, borrows src: RawPtr, sec: RawPtr) -> Int32 as "CreateHardLinkA"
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
  for i in 0...s.size
    buf.push!(s.byte_at(i))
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
  for i in 0...entries.size
    if pe.ascii_eq_ci?(entries[i].name, file_name)
      return Some(entries[i].path)
    end
  end
  None
end

def is_binding_healthy?(b: led.DirBinding) -> Bool
  return false if b.files.empty?
  for i in 0...b.files.size
    return false if !fs.exists?(b.files[i].dest_path)
  end
  true
end

struct PriorBindingSnapshot
  dlls: Array[String]
  dests: Array[String]
  baks: Array[Option[String]]
  kept: Array[Bool]
end

def snapshot_prior_binding(ledger: led.BindingsLedger, dir_key: StrView) -> PriorBindingSnapshot
  mut dlls = Array[String].new
  mut dests = Array[String].new
  mut baks = Array[Option[String]].new
  mut kept = Array[Bool].new
  if prev_idx = ledger.find_dir_index(dir_key)
    prev_b = ledger.bindings[prev_idx]
    for pi in 0...prev_b.files.size
      dlls.push!(prev_b.files[pi].dll_name.to_string)
      dests.push!(prev_b.files[pi].dest_path.to_string)
      bak_copy: Option[String] = match prev_b.files[pi].backup_path
        when Some(s) then Some(s.to_string)
        when None    then None
      end
      baks.push!(bak_copy)
      kept.push!(false)
    end
  end
  PriorBindingSnapshot.new(dlls: dlls, dests: dests, baks: baks, kept: kept)
end

# Prepares `target_dir/dll_name` for placement, preserving prior `.helios-bak` pointers or
# backing up a newly discovered game DLL. Returns `(backup_path_opt, created_new_backup)`.
def prepare_target_dll_slot!(
  target_dir: StrView,
  dll_name: StrView,
  mut prior: PriorBindingSnapshot
) -> Result[(Option[String], Bool), String]
  mut bak_opt: Option[String] = None
  already_managed = false
  for pf_i in 0...prior.dlls.size
    if pe.ascii_eq_ci?(prior.dlls[pf_i], dll_name)
      already_managed = true
      prior.kept[pf_i] = true
      bak_opt = match prior.baks[pf_i]
        when Some(s) then Some(s.to_string)
        when None    then None
      end
      break
    end
  end

  created_backup = false
  if existing_dst = find_existing_ci(target_dir, dll_name)
    if already_managed
      _ = fs.remove_file(existing_dst)
    else
      bak = backup_path_for(existing_dst)
      if !fs.exists?(bak)
        _ = try fs.rename(existing_dst, bak).map_err { |_e| "failed to backup #{existing_dst}" }
        created_backup = true
      else
        _ = fs.remove_file(existing_dst)
      end
      bak_opt = Some(bak)
    end
  end
  Ok((bak_opt, created_backup))
end

def cleanup_obsolete_bindings!(prior: PriorBindingSnapshot)
  for ob_i in 0...prior.dlls.size
    if !prior.kept[ob_i]
      ob_dst = prior.dests[ob_i]
      if pol.is_path_traversal_free?(ob_dst) && fs.exists?(ob_dst)
        _ = fs.remove_file(ob_dst)
      end
      if bp = prior.baks[ob_i]
        if pol.is_path_traversal_free?(bp) && fs.exists?(bp)
          _ = fs.rename(bp, ob_dst)
        end
      end
    end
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
  ui_dir = disc.is_dir_ui_shell?(target_dir)
  suppress_d3d9 = opts.skip_d3d9_ui && ui_dir
  skipped_d3d9 = pol.binding_d3d9_suppressed?(opts.api, opts.with_d3d9, opts.skip_d3d9_ui, ui_dir)

  if opts.only_new
    if idx = ledger.find_dir_index(dir_key)
      if is_binding_healthy?(ledger.bindings[idx])
        return Ok(BindOutcome.new(
          target_dir: dir_key, arch: ledger.bindings[idx].arch, api_profile: ledger.bindings[idx].api_profile,
          placed: 0_u64, hardlinked: 0_u64, copied: 0_u64, backed_up: 0_u64,
          missing_sources: Array[String].new, skipped_d3d9_for_ui: skipped_d3d9,
          skipped_already_bound: true, dry_run: opts.dry_run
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
  mut prior = snapshot_prior_binding(ledger, dir_key)

  for i in 0...specs.size
    sp = specs[i]
    return Err("unsafe DLL filename: #{sp.dll_name}") if !pol.path_is_safe_rel_name?(sp.dll_name)
    src_dir = path.join(path.join(helios_dir, sp.layer), arch_sub)
    src = match find_existing_ci(src_dir, sp.dll_name)
      when Some(found_src) then found_src
      when None then
        missing.push!("#{sp.layer}/#{arch_sub}/#{sp.dll_name}")
        next
    end
    if opts.dry_run
      placed += 1_u64
      next
    end

    dst = path.join(target_dir, sp.dll_name)
    (bak_opt, did_bak) = try prepare_target_dll_slot!(target_dir, sp.dll_name, mut prior)
    backed_up += 1_u64 if did_bak

    mode = match link_or_copy!(src, dst)
      when Ok(m) then m
      when Err(e)
        # Restore backup for the failed slot and roll back any files already placed in this dir
        if bp = bak_opt
          if fs.exists?(bp) then _ = fs.rename(bp, dst) end
        end
        mut rb_i = bound_files.size
        while rb_i > 0_u64
          rb_i -= 1_u64
          bf = bound_files[rb_i]
          if fs.exists?(bf.dest_path) then _ = fs.remove_file(bf.dest_path) end
          if bbp = bf.backup_path
            if fs.exists?(bbp) then _ = fs.rename(bbp, bf.dest_path) end
          end
        end
        return Err(e)
    end
    placed += 1_u64
    if mode == pol.LINK_HARDLINK then hardlinked += 1_u64 else copied += 1_u64 end
    bound_files.push!(led.BoundFile.new(
      dll_name: sp.dll_name, source_path: src, dest_path: dst, backup_path: bak_opt, mode: mode
    ))
  end

  if !opts.dry_run
    cleanup_obsolete_bindings!(prior)
    if !bound_files.empty?
      ledger.upsert!(led.DirBinding.new(
        target_dir: dir_key, arch: arch, api_profile: opts.api,
        with_d3d9: opts.with_d3d9, skip_d3d9_ui: opts.skip_d3d9_ui, files: bound_files
      ))
    end
  end

  Ok(BindOutcome.new(
    target_dir: dir_key, arch: arch, api_profile: opts.api,
    placed: placed, hardlinked: hardlinked, copied: copied, backed_up: backed_up,
    missing_sources: missing, skipped_d3d9_for_ui: skipped_d3d9,
    skipped_already_bound: false, dry_run: opts.dry_run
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
      mut remaining_files = Array[led.BoundFile].new
      j: Size = 0_u64
      while j < b.files.size
        f = b.files[j]
        mut file_ok = true
        if pol.is_path_traversal_free?(f.dest_path) && fs.exists?(f.dest_path)
          match fs.remove_file(f.dest_path)
            when Ok(_)  then removed_files += 1_u64
            when Err(_) then file_ok = false
          end
        end
        if file_ok
          if bp = f.backup_path
            if pol.is_path_traversal_free?(bp) && fs.exists?(bp)
              match fs.rename(bp, f.dest_path)
                when Ok(_)  then restored_backups += 1_u64
                when Err(_) then file_ok = false
              end
            end
          end
        end
        if !file_ok
          remaining_files.push!(f)
        end
        j += 1_u64
      end
      if remaining_files.empty?
        unbound_dirs += 1_u64
      else
        kept.push!(led.DirBinding.new(
          target_dir: b.target_dir, arch: b.arch, api_profile: b.api_profile,
          with_d3d9: b.with_d3d9, skip_d3d9_ui: b.skip_d3d9_ui, files: remaining_files
        ))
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
# (Delegated to `steam_vdf.dm` for clean single-responsibility modularity)
# ============================================================================

pub def parse_win_reg_steam_value(raw: StrView) -> Option[String]
  svdf.parse_win_reg_steam_value(raw)
end

pub def discover_steam_roots(explicit_root: Option[StrView]) -> Array[String]
  svdf.discover_steam_roots(explicit_root)
end

pub def parse_library_folders_vdf(vdf_text: StrView) -> Array[String]
  svdf.parse_library_folders_vdf(vdf_text)
end

pub def discover_steam_libraries(steam_roots: Array[String]) -> Array[String]
  svdf.discover_steam_libraries(steam_roots)
end

pub def discover_steam_game_dirs(library_roots: Array[String]) -> Array[String]
  svdf.discover_steam_game_dirs(library_roots)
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

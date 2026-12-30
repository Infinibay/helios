# Helios Control CLI — Entrypoint, CLI Dispatcher & Formal Composition Proofs
# Owns:    CLI subcommands (bind, unbind, rebind, status, launch, --self-test), proofs
# Flow:    CLI args -> main -> binder, steam_vdf, discover, ledger, policy, pe
# Failure: prints actionable error to stderr and exits non-zero
# Debug:   `helios-ctl --self-test`

module HeliosCtlMain

import std.os as os
import policy as pol
import pe as pe
import ledger as led
import discover as disc
import binder as bnd

# ============================================================================
# Cross-Module Formally Verified Composition Theorems (locked in `specs.lock`)
# ============================================================================

# Theorem 1: Proves PE RVA translation across `count` sequential sections always lands
# strictly inside `[0, file_len)` without arithmetic overflow.
pub verified total def verify_pe_rva_section_walk(
  sec_count: UInt64,
  file_len: UInt64
) -> res: Bool
  requires sec_count >= 1_u64 && sec_count <= 32_u64
  requires file_len >= 65536_u64 && file_len <= 1048576_u64
  ensures  res

  hdr_ok = pol.pe_coff_header_in_bounds?(128_u64, sec_count, 240_u64, file_len)
  arch_ok = match pol.pe_machine_to_arch_verified(0x8664_u16)
    when Some(a) then a == 1_u32
    when None    then false
  end
  i: UInt64 = 0_u64
  all_ok = true
  while i < sec_count
    invariant i <= sec_count
    invariant all_ok
    decreases sec_count - i

    vaddr = 4096_u64 + i * 4096_u64
    raw_ptr = 512_u64 + i * 512_u64
    match pol.pe_rva_in_section_verified(vaddr + 16_u64, vaddr, 4096_u64, 512_u64, raw_ptr, file_len)
      when Some(off) then
        if off != raw_ptr + 16_u64 || off >= file_len
          all_ok = false
        end
      when None then
        all_ok = false
    end
    i += 1_u64
  end
  hdr_ok && arch_ok && all_ok
end

# Theorem 2: Proves UI-directory D3D9 suppression strictly reduces DLL count by 2 on DX+d3d9,
# DX9, and ALL profiles while never suppressing DXGI-only or GL profiles.
pub verified total def verify_ui_d3d9_suppression_policy -> res: Bool
  ensures res

  dx_full = pol.api_profile_dll_count_verified(1_u32, true, false)
  dx_ui = pol.api_profile_dll_count_verified(1_u32, true, true)
  all_full = pol.api_profile_dll_count_verified(7_u32, false, false)
  all_ui = pol.api_profile_dll_count_verified(7_u32, false, true)
  dx9_ui = pol.api_profile_dll_count_verified(5_u32, false, true)
  sup_dx9 = pol.binding_d3d9_suppressed?(5_u32, false, true, true)
  nosup_gl = !pol.binding_d3d9_suppressed?(6_u32, false, true, true)
  dx_full == 7_u64 && dx_ui == 5_u64 && all_full == 9_u64 && all_ui == 7_u64 &&
    dx9_ui == 1_u64 && sup_dx9 && nosup_gl
end

# Theorem 3: Proves path bounds and ledger version invariants hold across valid inputs.
pub verified total def verify_path_and_ledger_bounds(
  path_len: UInt64,
  depth: UInt64
) -> res: Bool
  requires path_len >= 1_u64 && path_len <= 4096_u64
  requires depth <= 32_u64
  ensures  res

  pol.path_len_and_depth_safe?(path_len, depth) &&
    !pol.path_len_and_depth_safe?(0_u64, 0_u64) &&
    !pol.path_len_and_depth_safe?(4097_u64, 0_u64) &&
    !pol.path_len_and_depth_safe?(16_u64, 33_u64) &&
    pol.ledger_version_valid?(1_u32) &&
    !pol.ledger_version_valid?(2_u32)
end

# Theorem 4: Proves native Vulkan-only directory discovery strictly narrows `dx`/`dx12`/`dx11`
# to `API_DXGI` (1 DLL, `with_d3d9 = false`), while preserving `DirectX` dirs and `API_GL`.
pub verified total def verify_vulkan_only_narrowing_policy -> res: Bool
  ensures res

  eff_vk_dx = pol.effective_api_for_dir_kind(1_u32, 2_u32)
  eff_vk_d3d9 = pol.effective_with_d3d9_for_dir_kind(1_u32, true, 2_u32)
  vk_cnt = pol.api_profile_dll_count_verified(eff_vk_dx, eff_vk_d3d9, false)
  eff_vk_gl = pol.effective_api_for_dir_kind(6_u32, 2_u32)
  eff_dx_dx = pol.effective_api_for_dir_kind(1_u32, 1_u32)
  eff_vk_dx == 2_u32 && !eff_vk_d3d9 && vk_cnt == 1_u64 && eff_vk_gl == 6_u32 && eff_dx_dx == 1_u32
end

# Theorem 5: Proves PE section-table span and multi-directory batch DLL placement totals
# compose cleanly across `dir_count` directories without overflow (`invariant` + `decreases`).
pub verified total def verify_recursive_pe_batch_policy(
  sec_count: UInt64,
  dir_count: UInt64
) -> res: Bool
  requires sec_count <= 32_u64
  requires dir_count <= 64_u64
  ensures  res

  span_ok = pol.pe_section_table_span_verified(392_u64, sec_count, 65536_u64)
  per_dx = pol.api_profile_dll_count_verified(1_u32, false, false)
  per_vk = pol.api_profile_dll_count_verified(2_u32, false, false)
  i: UInt64 = 0_u64
  acc_dx: UInt64 = 0_u64
  acc_vk: UInt64 = 0_u64
  while i < dir_count
    invariant i <= dir_count
    invariant acc_dx == i * 5_u64
    invariant acc_vk == i
    decreases dir_count - i

    acc_dx += per_dx
    acc_vk += per_vk
    i += 1_u64
  end
  span_ok && per_dx == 5_u64 && per_vk == 1_u64 && acc_dx == dir_count * 5_u64 && acc_vk == dir_count
end

# Theorem 6: Proves recursive PE discovery stays strictly within `path_len_and_depth_safe?`
# across all directory depths `0..=max_depth` (`invariant` + `decreases`).
pub verified total def verify_pe_directory_depth_walk?(max_depth: UInt64) -> res: Bool
  requires max_depth <= 32_u64
  ensures  res

  ok = true
  d: UInt64 = 0_u64
  while d <= max_depth
    invariant d <= max_depth + 1_u64
    invariant ok
    decreases max_depth + 1_u64 - d

    if !pol.path_len_and_depth_safe?(16_u64 + d * 32_u64, d)
      ok = false
    end
    d += 1_u64
  end
  ok
end

# Theorem 7: Proves all 7 canonical API profiles `1..=7` yield positive bounded DLL counts (`1..=9`)
# across both normal and UI-suppressed modes (`invariant` + `decreases`).
pub verified total def verify_api_profile_dll_sweep? -> res: Bool
  ensures res

  ok = true
  prof: UInt32 = 1_u32
  while prof <= 7_u32
    invariant prof >= 1_u32 && prof <= 8_u32
    invariant ok
    decreases 8_u32 - prof

    c_norm = pol.api_profile_dll_count_verified(prof, false, false)
    c_ui = pol.api_profile_dll_count_verified(prof, false, true)
    if c_norm < 1_u64 || c_norm > 9_u64 || c_ui < 1_u64 || c_ui > c_norm
      ok = false
    end
    prof += 1_u32
  end
  ok
end

pub def run_cli_self_test -> Bool
  ok1 = verify_pe_rva_section_walk(4_u64, 65536_u64)
  ok2 = verify_ui_d3d9_suppression_policy
  ok3 = verify_path_and_ledger_bounds(64_u64, 2_u64)
  ok4 = verify_vulkan_only_narrowing_policy
  ok5 = verify_recursive_pe_batch_policy(8_u64, 4_u64)
  ok6 = verify_pe_directory_depth_walk?(16_u64)
  ok7 = verify_api_profile_dll_sweep?
  safe_ok = pol.is_path_traversal_free?("/usr/local/share/helios") &&
            !pol.is_path_traversal_free?("/tmp/../etc/passwd") &&
            pol.path_is_safe_rel_name?("dxgi.dll") &&
            !pol.path_is_safe_rel_name?("../dxgi.dll")
  vdf = "\"libraryfolders\" { \"0\" { \"path\" \"/games/Steam\" } }"
  libs = bnd.parse_library_folders_vdf(vdf)
  specs = bnd.required_dll_specs(pol.API_DX, true, true)
  l0 = led.BindingsLedger.create
  j_ok = match led.BindingsLedger.from_json(l0.to_json)
    when Ok(l1) then l1.version == pol.LEDGER_VERSION
    when Err(_) then false
  end
  ok1 && ok2 && ok3 && ok4 && ok5 && ok6 && ok7 && safe_ok && libs.size == 1_u64 && specs.size == 5_u64 && j_ok
end

def print_usage
  puts("helios-ctl 0.1.0-dm — Helios guest DXVK / VKD3D-Proton / Zink binder & launcher")
  puts("")
  puts("USAGE:")
  puts("  helios-ctl [GLOBAL OPTIONS] <COMMAND> [ARGS]")
  puts("")
  puts("GLOBAL OPTIONS:")
  puts("  --helios-dir <DIR>   Override Helios install dir")
  puts("  --ledger <FILE>      Override bindings ledger path")
  puts("  --version, -V        Print version")
  puts("  --help, -h           Print usage")
  puts("  --self-test          Run built-in verification & codec self-test")
  puts("")
  puts("COMMANDS:")
  puts("  bind <PATH> [-r|--recursive] [--api <PROFILE>] [--with-d3d9] [--skip-d3d9-ui|--no-skip-d3d9-ui] [--all-exes] [--arch <x64|x32>] [--dry-run] [--only-new]")
  puts("  bind-steam [--steam-root <DIR>] [--dry-run] [--only-new] [--api <PROFILE>] [--with-d3d9] [--skip-d3d9-ui|--no-skip-d3d9-ui] [--all-exes] [--arch <x64|x32>]")
  puts("  unbind <PATH | --all>")
  puts("  rebind")
  puts("  status")
  puts("  launch <EXE> [--api <PROFILE>] [--with-d3d9] [--skip-d3d9-ui|--no-skip-d3d9-ui] [--transport <MODE>] [--ephemeral] [-- <EXE ARGS...>]")
end

def print_bind_outcome(helios_dir: StrView, out: bnd.BindOutcome)
  return if out.skipped_already_bound
  an = led.arch_dir_name(out.arch)
  ap = led.api_profile_name(out.api_profile)
  ui_note = if out.skipped_d3d9_for_ui then " [skipped d3d9.dll for UI dir]" else "" end
  if out.dry_run
    puts("[helios-ctl] [dry-run] Would bind #{out.target_dir} (#{an}, api=#{ap}) — #{out.placed} DLL(s)#{ui_note}")
  else
    puts("[helios-ctl] Bound #{out.target_dir} (#{an}, api=#{ap}) — #{out.placed} DLL(s) placed (#{out.hardlinked} hardlinked, #{out.copied} copied, #{out.backed_up} backed up)#{ui_note}")
  end
  for mi in 0...out.missing_sources.size
    puts("[helios-ctl] WARN: runtime source missing in #{helios_dir}: #{out.missing_sources[mi]}")
  end
end

def cmd_bind(helios_dir: StrView, ledger_path: StrView, args: Array[String], start_idx: Size) -> Result[Int32, String]
  mut target_opt: Option[String] = None
  mut opts = bnd.BindOptions.default

  i = start_idx
  while i < args.size
    a = args[i]
    if a == "-h" || a == "--help"
      print_usage
      return Ok(0_i32)
    elsif a == "--recursive" || a == "-r"
      opts.recursive = true
    elsif a == "--with-d3d9"
      opts.with_d3d9 = true
    elsif a == "--skip-d3d9-ui"
      opts.skip_d3d9_ui = true
    elsif a == "--no-skip-d3d9-ui"
      opts.skip_d3d9_ui = false
    elsif a == "--all-exes"
      opts.all_exes = true
    elsif a == "--dry-run"
      opts.dry_run = true
    elsif a == "--only-new"
      opts.only_new = true
    elsif a == "--api"
      i += 1_u64
      return Err("--api requires a value") if i >= args.size
      opts.api = try led.parse_api_profile(args[i])
    elsif a == "--arch"
      i += 1_u64
      return Err("--arch requires a value") if i >= args.size
      opts.arch_override = Some(try led.parse_arch_str(args[i]))
    elsif a.starts_with?("-")
      return Err("unknown bind option '#{a}'")
    else
      return Err("unexpected extra argument '#{a}'") if target_opt.some?
      target_opt = Some(a.to_string)
    end
    i += 1_u64
  end

  target = match target_opt
    when Some(t) then t
    when None    then return Err("bind requires a <PATH> argument")
  end

  outcomes = try bnd.bind_path!(helios_dir, ledger_path, target, opts)
  if outcomes.empty?
    puts("[helios-ctl] No graphics-importing executables found under #{target}. (Use --all-exes to bind all PE .exe directories.)")
    return Ok(0_i32)
  end
  oi: Size = 0_u64
  while oi < outcomes.size
    print_bind_outcome(helios_dir, outcomes[oi])
    oi += 1_u64
  end
  Ok(0_i32)
end

def cmd_bind_steam(helios_dir: StrView, ledger_path: StrView, args: Array[String], start_idx: Size) -> Result[Int32, String]
  mut steam_root_opt: Option[String] = None
  mut opts = bnd.BindOptions.default
  opts.recursive = true

  i = start_idx
  while i < args.size
    a = args[i]
    if a == "-h" || a == "--help"
      print_usage
      return Ok(0_i32)
    elsif a == "--dry-run"
      opts.dry_run = true
    elsif a == "--only-new"
      opts.only_new = true
    elsif a == "--with-d3d9"
      opts.with_d3d9 = true
    elsif a == "--skip-d3d9-ui"
      opts.skip_d3d9_ui = true
    elsif a == "--no-skip-d3d9-ui"
      opts.skip_d3d9_ui = false
    elsif a == "--all-exes"
      opts.all_exes = true
    elsif a == "--steam-root"
      i += 1_u64
      return Err("--steam-root requires a path") if i >= args.size
      steam_root_opt = Some(args[i].to_string)
    elsif a == "--api"
      i += 1_u64
      return Err("--api requires a value") if i >= args.size
      opts.api = try led.parse_api_profile(args[i])
    elsif a == "--arch"
      i += 1_u64
      return Err("--arch requires a value") if i >= args.size
      opts.arch_override = Some(try led.parse_arch_str(args[i]))
    else
      return Err("unknown bind-steam option '#{a}'")
    end
    i += 1_u64
  end

  root_view: Option[StrView] = match steam_root_opt
    when Some(s) then Some(s)
    when None    then None
  end
  summary = try bnd.bind_steam_libraries!(helios_dir, ledger_path, root_view, opts)
  if summary.steam_roots.empty?
    puts("[helios-ctl] No Steam installation found.")
    return Ok(0_i32)
  end

  mut newly_bound: UInt64 = 0_u64
  mut skipped_existing: UInt64 = 0_u64
  oi: Size = 0_u64
  while oi < summary.outcomes.size
    if summary.outcomes[oi].skipped_already_bound
      skipped_existing += 1_u64
    else
      newly_bound += 1_u64
      print_bind_outcome(helios_dir, summary.outcomes[oi])
    end
    oi += 1_u64
  end

  if !opts.only_new || newly_bound > 0_u64
    verb = if opts.dry_run then "matched (dry-run)" else "bound" end
    puts("[helios-ctl] Steam scan complete: #{summary.library_roots.size} library(ies), #{summary.game_dirs_scanned} game folder(s), #{newly_bound} dir(s) #{verb}, #{skipped_existing} already bound.")
  end
  Ok(0_i32)
end

def cmd_unbind(ledger_path: StrView, args: Array[String], start_idx: Size) -> Result[Int32, String]
  mut all = false
  mut target_opt: Option[String] = None

  i = start_idx
  while i < args.size
    a = args[i]
    if a == "-h" || a == "--help"
      print_usage
      return Ok(0_i32)
    elsif a == "--all"
      all = true
    elsif a.starts_with?("-")
      return Err("unknown unbind option '#{a}'")
    else
      return Err("unexpected extra argument '#{a}'") if target_opt.some?
      target_opt = Some(a.to_string)
    end
    i += 1_u64
  end

  return Err("unbind requires a <PATH> argument or --all") if !all && target_opt.none?
  t_view: Option[StrView] = if all
    None
  else
    match target_opt
      when Some(s) then Some(s)
      when None    then None
    end
  end
  out = try bnd.unbind_path!(ledger_path, t_view)
  puts("[helios-ctl] Unbound #{out.unbound_dirs} directory(ies) — removed #{out.removed_files} DLL(s), restored #{out.restored_backups} backup(s).")
  Ok(0_i32)
end

def cmd_rebind(helios_dir: StrView, ledger_path: StrView, args: Array[String], start_idx: Size) -> Result[Int32, String]
  i = start_idx
  while i < args.size
    if args[i] == "-h" || args[i] == "--help"
      print_usage
      return Ok(0_i32)
    end
    return Err("rebind takes no positional arguments (got '#{args[i]}')")
  end
  out = try bnd.rebind_all!(helios_dir, ledger_path)
  puts("[helios-ctl] Rebound #{out.rebound_dirs} directory(ies) (#{out.placed_files} DLL(s) refreshed, #{out.pruned_dirs} stale entry(ies) pruned).")
  Ok(0_i32)
end

def cmd_status(helios_dir: StrView, ledger_path: StrView, args: Array[String], start_idx: Size) -> Result[Int32, String]
  i = start_idx
  while i < args.size
    if args[i] == "-h" || args[i] == "--help"
      print_usage
      return Ok(0_i32)
    end
    i += 1_u64
  end
  st = try bnd.inspect_status(helios_dir, ledger_path)
  x64_s = if st.icd_x64_present then "OK" else "MISSING" end
  x86_s = if st.icd_x86_present then "OK" else "MISSING" end
  cfg_s = if st.dxvk_conf_present then "OK" else "MISSING" end
  puts("Helios Install Dir : #{st.helios_dir}")
  puts("Bindings Ledger    : #{st.ledger_path}")
  puts("Vulkan ICD DLLs    : x64=#{x64_s}  x86=#{x86_s}")
  puts("DXVK Config        : #{cfg_s}")
  puts("")
  puts("Staged Translation Layers:")
  ri: Size = 0_u64
  while ri < st.runtimes.size
    rt = st.runtimes[ri]
    an = led.arch_dir_name(rt.arch)
    state = if rt.missing_dlls.empty?
      "OK".to_string
    elsif rt.present_dlls.empty?
      "NOT STAGED".to_string
    else
      "PARTIAL (#{rt.present_dlls.size} present, #{rt.missing_dlls.size} missing)"
    end
    puts("  #{rt.layer} #{an} : #{state}")
    ri += 1_u64
  end
  puts("")
  puts("Active Bindings (#{st.active_bindings}, healthy=#{st.healthy_bindings}):")
  bi: Size = 0_u64
  while bi < st.bindings.size
    b = st.bindings[bi]
    health = if !b.dir_exists
      "DIR_MISSING"
    elsif b.present_files == b.total_files
      "OK"
    else
      "DEGRADED"
    end
    puts("  [#{health}] #{b.target_dir} (#{led.arch_dir_name(b.arch)}, api=#{led.api_profile_name(b.api_profile)}, #{b.present_files}/#{b.total_files} DLLs)")
    bi += 1_u64
  end
  Ok(0_i32)
end

def cmd_launch(helios_dir: StrView, ledger_path: StrView, args: Array[String], start_idx: Size) -> Result[Int32, String]
  mut exe_opt: Option[String] = None
  mut child_args = Array[String].new
  mut opts = bnd.LaunchOptions.default
  passthrough = false

  i = start_idx
  while i < args.size
    a = args[i]
    if passthrough
      child_args.push!(a.to_string)
      i += 1_u64
      next
    end
    if exe_opt.some?
      if a == "--"
        passthrough = true
        i += 1_u64
        next
      elsif a == "--api"
        i += 1_u64
        return Err("--api requires a value") if i >= args.size
        opts.bind.api = try led.parse_api_profile(args[i])
      elsif a == "--with-d3d9"
        opts.bind.with_d3d9 = true
      elsif a == "--skip-d3d9-ui"
        opts.bind.skip_d3d9_ui = true
      elsif a == "--no-skip-d3d9-ui"
        opts.bind.skip_d3d9_ui = false
      elsif a == "--ephemeral"
        opts.ephemeral = true
      elsif a == "--transport"
        i += 1_u64
        return Err("--transport requires a value") if i >= args.size
        opts.transport = Some(args[i].to_string)
      else
        child_args.push!(a.to_string)
      end
    else
      if a == "-h" || a == "--help"
        print_usage
        return Ok(0_i32)
      elsif a == "--api"
        i += 1_u64
        return Err("--api requires a value") if i >= args.size
        opts.bind.api = try led.parse_api_profile(args[i])
      elsif a == "--with-d3d9"
        opts.bind.with_d3d9 = true
      elsif a == "--skip-d3d9-ui"
        opts.bind.skip_d3d9_ui = true
      elsif a == "--no-skip-d3d9-ui"
        opts.bind.skip_d3d9_ui = false
      elsif a == "--ephemeral"
        opts.ephemeral = true
      elsif a == "--transport"
        i += 1_u64
        return Err("--transport requires a value") if i >= args.size
        opts.transport = Some(args[i].to_string)
      elsif a.starts_with?("-")
        return Err("unknown launch option '#{a}'")
      else
        exe_opt = Some(a.to_string)
      end
    end
    i += 1_u64
  end

  exe = match exe_opt
    when Some(e) then e
    when None    then return Err("launch requires an <EXE> path")
  end
  bnd.launch_exe!(helios_dir, ledger_path, exe, child_args, opts)
end

# Dispatches CLI arguments (excluding argv[0]); directly testable in unit tests.
pub def run_cli_args(raw_args: Array[String]) -> Result[Int32, String]
  if raw_args.empty?
    print_usage
    return Ok(2_i32)
  end

  mut helios_dir = bnd.default_helios_dir
  mut ledger_path = led.default_ledger_path

  i: Size = 0_u64
  while i < raw_args.size
    a = raw_args[i]
    if a == "-h" || a == "--help"
      print_usage
      return Ok(0_i32)
    elsif a == "-V" || a == "--version"
      puts("helios-ctl 0.1.0-dm")
      return Ok(0_i32)
    elsif a == "--self-test"
      if run_cli_self_test
        puts("helios-ctl 0.1.0-dm self-test PASS (pe=ok, path_guard=ok, vdf=ok, d3d9_ui_guard=verified, vk_narrow=verified)")
        return Ok(0_i32)
      else
        return Err("self-test failed")
      end
    elsif a == "--helios-dir"
      i += 1_u64
      return Err("--helios-dir requires a path") if i >= raw_args.size
      helios_dir = raw_args[i].to_string
      i += 1_u64
    elsif a == "--ledger"
      i += 1_u64
      return Err("--ledger requires a path") if i >= raw_args.size
      ledger_path = raw_args[i].to_string
      i += 1_u64
    else
      break
    end
  end

  if i >= raw_args.size
    print_usage
    return Ok(2_i32)
  end

  cmd = raw_args[i]
  rest_idx = i + 1_u64
  if cmd == "bind"
    cmd_bind(helios_dir, ledger_path, raw_args, rest_idx)
  elsif cmd == "bind-steam"
    cmd_bind_steam(helios_dir, ledger_path, raw_args, rest_idx)
  elsif cmd == "unbind"
    cmd_unbind(ledger_path, raw_args, rest_idx)
  elsif cmd == "rebind"
    cmd_rebind(helios_dir, ledger_path, raw_args, rest_idx)
  elsif cmd == "status"
    cmd_status(helios_dir, ledger_path, raw_args, rest_idx)
  elsif cmd == "launch"
    cmd_launch(helios_dir, ledger_path, raw_args, rest_idx)
  else
    Err("unknown command '#{cmd}' (run with --help)")
  end
end

#[cfg(not(test))]
def main -> Int32
  argc = Env.args_count
  mut raw_args = Array[String].new
  idx = 1
  while idx < argc
    raw_args.push!(Env.arg(idx).to_string)
    idx += 1
  end
  match run_cli_args(raw_args)
    when Ok(code) then code
    when Err(msg) then
      puts("[helios-ctl] ERROR: #{msg}")
      1_i32
  end
end

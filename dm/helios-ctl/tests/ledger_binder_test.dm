# Helios Control (`helios-ctl`) — Ledger JSON Round-Trip, Real Filesystem Bind/Backup/
# Status/Rebind/Unbind, Launch Env & Steam `libraryfolders.vdf` Test Suite

module HeliosCtlLedgerBinderTest

import std.test as test
import std.io.fs as fs
import std.io.path as path
import std.os as os
import src.policy as pol
import src.ledger as led
import src.binder as bnd

def test_ledger_helpers_and_json_roundtrip!
  match led.parse_api_profile("dx12")
    when Ok(p)  then test.eq!(p, pol.API_DX12)
    when Err(_) then assert(false)
  end
  test.eq!(led.api_profile_name(pol.API_DX12), "dx12")
  assert(led.parse_api_profile("invalid").err?)

  match led.parse_arch_str("amd64")
    when Ok(a)  then test.eq!(a, pol.ARCH_X64)
    when Err(_) then assert(false)
  end
  match led.parse_arch_str("i386")
    when Ok(a)  then test.eq!(a, pol.ARCH_X32)
    when Err(_) then assert(false)
  end
  test.eq!(led.arch_dir_name(pol.ARCH_X64), "x64")
  test.eq!(led.arch_dir_name(pol.ARCH_X32), "x32")

  test.eq!(led.normalize_dir_key("/tmp/game///"), "/tmp/game")
  assert(led.paths_equal?("/tmp/game/", "/tmp/game"))
  assert(led.is_same_or_subpath?("/tmp/game/bin", "/tmp/game"))
  assert(!led.is_same_or_subpath?("/tmp/game2/bin", "/tmp/game"))
  assert(!led.default_ledger_path.empty?)

  # Upsert, find, JSON round-trip, remove
  mut l = led.BindingsLedger.create
  mut files = Array[led.BoundFile].new
  files.push!(led.BoundFile.new(
    dll_name: "dxgi.dll".to_string,
    source_path: "/opt/helios/dxvk/x64/dxgi.dll".to_string,
    dest_path: "/tmp/app/dxgi.dll".to_string,
    backup_path: Some("/tmp/app/dxgi.dll.helios-bak".to_string),
    mode: pol.LINK_COPY
  ))
  l.upsert!(led.DirBinding.new(
    target_dir: "/tmp/app".to_string,
    arch: pol.ARCH_X64,
    api_profile: pol.API_DX,
    with_d3d9: false,
    skip_d3d9_ui: true,
    files: files
  ))
  test.eq!(l.binding_count, 1_u64)
  assert(l.find_dir_index("/tmp/app/").some?)

  json = l.to_json
  l2 = led.BindingsLedger.from_json(json) or do assert(false); return end
  test.eq!(l2.binding_count, 1_u64)
  test.eq!(l2.bindings[0].files.size, 1_u64)
  test.eq!(l2.bindings[0].files[0].dll_name, "dxgi.dll")
  assert(l2.bindings[0].files[0].backup_path.some?)
  assert(l2.remove_dir!("/tmp/app"))
  test.eq!(l2.binding_count, 0_u64)
end

def test_real_fs_bind_backup_status_rebind_unbind_and_vdf!
  assert(!bnd.default_helios_dir.empty?)
  assert(bnd.is_ui_shell_marker?("libcef.dll"))
  assert(!bnd.is_ui_shell_marker?("game.exe"))
  assert(bnd.should_skip_subdir?("D3D12"))
  assert(!bnd.should_skip_subdir?("Binaries"))
  assert(bnd.should_skip_steam_common?("Steamworks Shared"))
  assert(bnd.should_skip_steam_common?("Proton 9.0"))
  assert(!bnd.should_skip_steam_common?("Cyberpunk 2077"))
  test.eq!(bnd.backup_path_for("/tmp/dxgi.dll"), "/tmp/dxgi.dll.helios-bak")

  # Verify required_dll_specs matches verified api_profile_dll_count_verified across ALL 7 profiles!
  p: UInt32 = 1_u32
  while p <= 7_u32
    test.eq!(bnd.required_dll_specs(p, true, false).size.to_u64, pol.api_profile_dll_count_verified(p, true, false))
    test.eq!(bnd.required_dll_specs(p, true, true).size.to_u64, pol.api_profile_dll_count_verified(p, true, true))
    p += 1_u32
  end

  # Steam VDF parser (modern nested + legacy flat + comments)
  vdf = "// comment\n\"libraryfolders\"\n{\n  \"0\"\n  {\n    \"path\" \"C:\\\\Program Files (x86)\\\\Steam\"\n  }\n  \"1\" \"D:\\\\SteamLibrary\"\n}\n"
  libs = bnd.parse_library_folders_vdf(vdf)
  test.eq!(libs.size, 2_u64)

  # Real filesystem lifecycle test under /tmp/helios-ctl-e2e-<pid>/
  pid = os.pid
  root = "/tmp/helios-ctl-e2e-#{pid}"
  hdir = "#{root}/helios"
  appdir = "#{root}/app"
  lpath = "#{root}/bindings.json"
  _ = fs.mkdir_all("#{hdir}/dxvk/x64", 0o755_i32)
  _ = fs.mkdir_all("#{hdir}/vkd3d/x64", 0o755_i32)
  _ = fs.mkdir_all(appdir, 0o755_i32)

  # Seed Helios runtime DLLs + dxvk.conf + pre-existing original dxgi.dll + CEF UI marker!
  _ = fs.write_string("#{hdir}/dxvk/dxvk.conf", "dxvk.enableAsync = True\n")
  _ = fs.write_string("#{hdir}/dxvk/x64/dxgi.dll", "HELIOS_DXGI")
  _ = fs.write_string("#{hdir}/dxvk/x64/d3d11.dll", "HELIOS_D3D11")
  _ = fs.write_string("#{hdir}/dxvk/x64/d3d10core.dll", "HELIOS_D3D10")
  _ = fs.write_string("#{hdir}/dxvk/x64/d3d9.dll", "HELIOS_D3D9")
  _ = fs.write_string("#{hdir}/vkd3d/x64/d3d12.dll", "HELIOS_D3D12")
  _ = fs.write_string("#{hdir}/vkd3d/x64/d3d12core.dll", "HELIOS_D3D12CORE")
  _ = fs.write_string("#{appdir}/dxgi.dll", "ORIGINAL_APP_DXGI")
  _ = fs.write_string("#{appdir}/libcef.dll", "CEF_MARKER")

  # Launch env check
  env_list = bnd.build_launch_env(hdir, Some("shm"))
  test.eq!(env_list.size, 2_u64)
  test.eq!(env_list[0].key, "DXVK_CONFIG_FILE")
  test.eq!(env_list[1].key, "HELIOS_TRANSPORT")

  # 1. Bind with `with_d3d9 = true` + `skip_d3d9_ui = true` -> MUST skip d3d9.dll because libcef.dll exists,
  #    and MUST back up original dxgi.dll to dxgi.dll.helios-bak!
  mut ledger = led.BindingsLedger.load_file(lpath) or do assert(false); return end
  mut opts = bnd.BindOptions.default
  opts.with_d3d9 = true
  out = bnd.bind_single_dir!(hdir, appdir, pol.ARCH_X64, opts, mut ledger) or do assert(false); return end
  test.eq!(out.placed, 5_u64)
  test.eq!(out.backed_up, 1_u64)
  assert(out.skipped_d3d9_for_ui)
  assert(!fs.exists?("#{appdir}/d3d9.dll"))
  assert(fs.exists?("#{appdir}/dxgi.dll.helios-bak"))
  match ledger.save_file!(lpath)
    when Ok(_)  then
    when Err(_) then assert(false)
  end

  # 2. Inspect status
  st = bnd.inspect_status(hdir, lpath) or do assert(false); return end
  assert(st.dxvk_conf_present)
  test.eq!(st.active_bindings, 1_u64)
  test.eq!(st.healthy_bindings, 1_u64)

  # 3. Rebind refreshes all 5 files
  rb = bnd.rebind_all!(hdir, lpath) or do assert(false); return end
  test.eq!(rb.rebound_dirs, 1_u64)
  test.eq!(rb.placed_files, 5_u64)

  # 4. Unbind removes Helios DLLs and restores ORIGINAL_APP_DXGI from .helios-bak!
  ub = bnd.unbind_path!(lpath, Some(appdir)) or do assert(false); return end
  test.eq!(ub.unbound_dirs, 1_u64)
  test.eq!(ub.removed_files, 5_u64)
  test.eq!(ub.restored_backups, 1_u64)
  restored = fs.read_string("#{appdir}/dxgi.dll") or do assert(false); return end
  test.eq!(restored, "ORIGINAL_APP_DXGI")
  assert(!fs.exists?("#{appdir}/d3d12.dll"))

  # Cleanup temp tree
  _ = fs.remove_file("#{appdir}/dxgi.dll")
  _ = fs.remove_file("#{appdir}/libcef.dll")
  _ = fs.remove_file(lpath)
  _ = fs.remove_file("#{hdir}/dxvk/dxvk.conf")
  _ = fs.remove_file("#{hdir}/dxvk/x64/dxgi.dll")
  _ = fs.remove_file("#{hdir}/dxvk/x64/d3d11.dll")
  _ = fs.remove_file("#{hdir}/dxvk/x64/d3d10core.dll")
  _ = fs.remove_file("#{hdir}/dxvk/x64/d3d9.dll")
  _ = fs.remove_file("#{hdir}/vkd3d/x64/d3d12.dll")
  _ = fs.remove_file("#{hdir}/vkd3d/x64/d3d12core.dll")
end

def test_json_special_chars_and_path_separator_regressions!
  # Paths containing ']', '{', '}', '\t' MUST survive JSON round-trip without truncating "files" array
  mut l = led.BindingsLedger.create
  mut fs_list = Array[led.BoundFile].new
  fs_list.push!(led.BoundFile.new(
    dll_name: "dxgi.dll".to_string,
    source_path: "C:\\Helios\\dxvk\\x64\\dxgi.dll".to_string,
    dest_path: "C:\\Games\\[Mod]{v1}\\bin\t1\\dxgi.dll".to_string,
    backup_path: Some("C:\\Games\\[Mod]{v1}\\bin\t1\\dxgi.dll.helios-bak".to_string),
    mode: pol.LINK_COPY
  ))
  l.upsert!(led.DirBinding.new(
    target_dir: "C:\\Games\\[Mod]{v1}\\bin\t1".to_string,
    arch: pol.ARCH_X64,
    api_profile: pol.API_DX,
    with_d3d9: false,
    skip_d3d9_ui: true,
    files: fs_list
  ))
  json = l.to_json
  dec = led.BindingsLedger.from_json(json) or do assert(false); return end
  test.eq!(dec.bindings.size, 1_u64)
  test.eq!(dec.bindings[0].target_dir, "C:\\Games\\[Mod]{v1}\\bin\t1")
  test.eq!(dec.bindings[0].files.size, 1_u64)
  test.eq!(dec.bindings[0].files[0].dest_path, "C:\\Games\\[Mod]{v1}\\bin\t1\\dxgi.dll")

  # Mixed '/' and '\' separators compare equal and subpath-match cleanly
  assert(led.paths_equal?("C:/Games/App/", "C:\\Games\\App"))
  assert(led.is_same_or_subpath?("C:/Games/App/bin", "C:\\Games\\App"))
end

def main -> Int32
  test_ledger_helpers_and_json_roundtrip!
  test_real_fs_bind_backup_status_rebind_unbind_and_vdf!
  test_json_special_chars_and_path_separator_regressions!
  0_i32
end

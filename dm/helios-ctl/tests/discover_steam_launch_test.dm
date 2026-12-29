# Helios Control (`helios-ctl`) — Recursive PE Discovery, Hardlinks, Steam Libraries,
# Live Ephemeral Launcher & Full CLI Dispatch Test Suite

module HeliosCtlDiscoverSteamLaunchTest

import std.test as test
import std.core.endian as endian
import std.io.fs as fs
import std.os as os
import src.policy as pol
import src.pe as pe
import src.ledger as led
import src.discover as disc
import src.binder as bnd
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

def build_pe(machine: UInt16, import_dll: StrView, dynamic_str: StrView) -> Array[UInt8]
  mut buf = Array[UInt8].with_capacity(2048_u64)
  i = 0
  while i < 2048
    buf.push!(0_u8)
    i += 1
  end
  buf[0] = 0x4D_u8; buf[1] = 0x5A_u8
  write_u32!(mut buf, 0x3C_u64, 128_u32)
  buf[128] = 0x50_u8; buf[129] = 0x45_u8
  write_u16!(mut buf, 132_u64, machine)
  write_u16!(mut buf, 134_u64, 1_u16)
  write_u16!(mut buf, 148_u64, 240_u16)
  opt_magic = if machine == pol.IMAGE_FILE_MACHINE_AMD64 then pol.PE32PLUS_OPTIONAL_MAGIC else pol.PE32_OPTIONAL_MAGIC end
  dd_rel: UInt64 = if machine == pol.IMAGE_FILE_MACHINE_AMD64 then 112_u64 else 96_u64 end
  write_u16!(mut buf, 152_u64, opt_magic)
  if !import_dll.empty?
    write_u32!(mut buf, 152_u64 + dd_rel + 8_u64, 0x2000_u32)
    write_u32!(mut buf, 152_u64 + dd_rel + 12_u64, 40_u32)
  end
  write_u32!(mut buf, 392_u64 + 8_u64, 1024_u32)
  write_u32!(mut buf, 392_u64 + 12_u64, 0x2000_u32)
  write_u32!(mut buf, 392_u64 + 16_u64, 1024_u32)
  write_u32!(mut buf, 392_u64 + 20_u64, 512_u32)
  write_u32!(mut buf, 392_u64 + 36_u64, 0x40000040_u32)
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

def seed_helios_runtime!(hdir: StrView)
  _ = fs.mkdir_all("#{hdir}/dxvk/x64", 0o755_i32)
  _ = fs.mkdir_all("#{hdir}/dxvk/x32", 0o755_i32)
  _ = fs.mkdir_all("#{hdir}/vkd3d/x64", 0o755_i32)
  _ = fs.mkdir_all("#{hdir}/vkd3d/x32", 0o755_i32)
  _ = fs.write_string("#{hdir}/dxvk/dxvk.conf", "dxvk.enableAsync = True\n")
  _ = fs.write_string("#{hdir}/helios_vk_icd.dll", "ICD64")
  _ = fs.write_string("#{hdir}/dxvk/x64/dxgi.dll", "DXGI64")
  _ = fs.write_string("#{hdir}/dxvk/x64/d3d11.dll", "D3D11_64")
  _ = fs.write_string("#{hdir}/dxvk/x64/d3d10core.dll", "D3D10_64")
  _ = fs.write_string("#{hdir}/dxvk/x64/d3d9.dll", "D3D9_64")
  _ = fs.write_string("#{hdir}/dxvk/x64/d3d8.dll", "D3D8_64")
  _ = fs.write_string("#{hdir}/vkd3d/x64/d3d12.dll", "D3D12_64")
  _ = fs.write_string("#{hdir}/vkd3d/x64/d3d12core.dll", "D3D12CORE_64")
  _ = fs.write_string("#{hdir}/dxvk/x32/dxgi.dll", "DXGI32")
  _ = fs.write_string("#{hdir}/dxvk/x32/d3d11.dll", "D3D11_32")
  _ = fs.write_string("#{hdir}/dxvk/x32/d3d10core.dll", "D3D10_32")
  _ = fs.write_string("#{hdir}/vkd3d/x32/d3d12.dll", "D3D12_32")
  _ = fs.write_string("#{hdir}/vkd3d/x32/d3d12core.dll", "D3D12CORE_32")
end

def test_discover_and_hardlinks_and_narrowing!
  assert(disc.is_helios_managed_dll?("DXGI.DLL"))
  assert(!disc.is_helios_managed_dll?("UnityPlayer.dll"))
  assert(disc.is_ui_shell_marker?("chrome_elf.dll"))
  assert(disc.should_skip_subdir?("D3D12"))
  assert(disc.should_skip_subdir?(".git"))
  assert(disc.has_ext_ci?("Game.EXE", "exe"))
  assert(!disc.has_ext_ci?("README", "exe"))

  # Windows registry Steam path parser
  match bnd.parse_win_reg_steam_value("  C:/Program Files (x86)/Steam  ")
    when Some(p) then test.eq!(p, "C:\\Program Files (x86)\\Steam")
    when None    then assert(false)
  end
  assert(bnd.parse_win_reg_steam_value("   ").none?)
  assert(bnd.parse_win_reg_steam_value("C:/../Windows").none?)

  pid = os.pid
  root = "/tmp/helios-ctl-disc-#{pid}"
  assert(m.verify_pe_directory_depth_walk?(16_u64))
  assert(m.verify_api_profile_dll_sweep?)
  _ = fs.remove_dir_all(root)
  hdir = "#{root}/helios"
  lpath = "#{root}/bindings.json"
  seed_helios_runtime!(hdir)

  # Direct hardlink verification (same inode!)
  hl_dst = "#{root}/hl_dxgi.dll"
  hl_mode = bnd.link_or_copy!("#{hdir}/dxvk/x64/dxgi.dll", hl_dst) or do assert(false); return end
  test.eq!(hl_mode, pol.LINK_HARDLINK)
  st_src = fs.stat("#{hdir}/dxvk/x64/dxgi.dll") or do assert(false); return end
  st_dst = fs.stat(hl_dst) or do assert(false); return end
  test.eq!(st_src.inode, st_dst.inode)

  # Build synthetic recursive game tree:
  #   tree/dx_game/game.exe              (x64 D3D12 -> DIR_GFX_DIRECTX)
  #   tree/dx_game/D3D12/helper.exe      (inside skipped D3D12/ -> MUST BE SKIPPED)
  #   tree/unity_game/stub.exe           (x64 kernel32-only + UnityPlayer.dll importing d3d11.dll -> DIR_GFX_DIRECTX)
  #   tree/vk_game/solar.exe             (x64 vulkan-1.dll only -> DIR_GFX_VULKAN_ONLY -> narrowed to API_DXGI!)
  #   tree/util_only/tool.exe            (x32 kernel32-only -> skipped unless --all-exes)
  tree = "#{root}/tree"
  _ = fs.mkdir_all("#{tree}/dx_game/D3D12", 0o755_i32)
  _ = fs.mkdir_all("#{tree}/unity_game", 0o755_i32)
  _ = fs.mkdir_all("#{tree}/vk_game", 0o755_i32)
  _ = fs.mkdir_all("#{tree}/util_only", 0o755_i32)

  dx_pe = build_pe(pol.IMAGE_FILE_MACHINE_AMD64, "d3d12.dll", "")
  unity_stub = build_pe(pol.IMAGE_FILE_MACHINE_AMD64, "kernel32.dll", "")
  unity_dll = build_pe(pol.IMAGE_FILE_MACHINE_AMD64, "d3d11.dll", "")
  vk_pe = build_pe(pol.IMAGE_FILE_MACHINE_AMD64, "vulkan-1.dll", "")
  tool_pe = build_pe(pol.IMAGE_FILE_MACHINE_I386, "kernel32.dll", "")

  _ = fs.write_bytes("#{tree}/dx_game/game.exe", dx_pe.as_bytes)
  _ = fs.write_bytes("#{tree}/dx_game/D3D12/helper.exe", dx_pe.as_bytes)
  _ = fs.write_bytes("#{tree}/unity_game/stub.exe", unity_stub.as_bytes)
  _ = fs.write_bytes("#{tree}/unity_game/UnityPlayer.dll", unity_dll.as_bytes)
  _ = fs.write_bytes("#{tree}/vk_game/solar.exe", vk_pe.as_bytes)
  _ = fs.write_bytes("#{tree}/util_only/tool.exe", tool_pe.as_bytes)

  # Direct calls to discover functions
  assert(!disc.is_dir_ui_shell?("#{tree}/dx_game"))
  exes_dx = disc.inspect_exes_in_dir("#{tree}/dx_game") or do assert(false); return end
  test.eq!(exes_dx.size, 1_u64)
  match disc.choose_arch_for_dir(exes_dx, true)
    when Some(a) then test.eq!(a, pol.ARCH_X64)
    when None    then assert(false)
  end
  sibs = disc.inspect_sibling_engine_dlls("#{tree}/unity_game") or do assert(false); return end
  test.eq!(sibs.size, 1_u64)
  exes_u = disc.inspect_exes_in_dir("#{tree}/unity_game") or do assert(false); return end
  cls_u = disc.classify_dir_for_recursive_bind("#{tree}/unity_game", exes_u, false) or do assert(false); return end
  match cls_u
    when Some(c) then
      test.eq!(c.arch, pol.ARCH_X64)
      test.eq!(c.gfx_kind, pol.DIR_GFX_DIRECTX)
    when None then assert(false)
  end

  targets = disc.discover_recursive_targets(tree, false, None) or do assert(false); return end
  test.eq!(targets.size, 3_u64)
  # Sorted order: dx_game (DirectX), unity_game (DirectX), vk_game (VulkanOnly)
  test.eq!(targets[0].gfx_kind, pol.DIR_GFX_DIRECTX)
  test.eq!(targets[1].gfx_kind, pol.DIR_GFX_DIRECTX)
  test.eq!(targets[2].gfx_kind, pol.DIR_GFX_VULKAN_ONLY)

  # Recursive bind_path! — dx_game & unity_game get 5 hardlinked DLLs, vk_game narrows to 1 dxgi.dll!
  mut rec_opts = bnd.BindOptions.default
  rec_opts.recursive = true
  outs = bnd.bind_path!(hdir, lpath, tree, rec_opts) or do assert(false); return end
  test.eq!(outs.size, 3_u64)
  test.eq!(outs[0].placed, 5_u64)
  test.eq!(outs[0].hardlinked, 5_u64)
  test.eq!(outs[1].placed, 5_u64)
  test.eq!(outs[2].api_profile, pol.API_DXGI)
  test.eq!(outs[2].placed, 1_u64)
  assert(fs.exists?("#{tree}/vk_game/dxgi.dll"))
  assert(!fs.exists?("#{tree}/vk_game/d3d11.dll"))
  assert(!fs.exists?("#{tree}/dx_game/D3D12/dxgi.dll"))

  # Profile narrowing re-bind on dx_game (`dx` -> `dxgi`): removes d3d11/d3d12 cleanly!
  mut narrow_opts = bnd.BindOptions.default
  narrow_opts.api = pol.API_DXGI
  n_outs = bnd.bind_path!(hdir, lpath, "#{tree}/dx_game/game.exe", narrow_opts) or do assert(false); return end
  test.eq!(n_outs.size, 1_u64)
  test.eq!(n_outs[0].placed, 1_u64)
  assert(fs.exists?("#{tree}/dx_game/dxgi.dll"))
  assert(!fs.exists?("#{tree}/dx_game/d3d12.dll"))

  assert(m.verify_pe_directory_depth_walk?(16_u64))
  assert(m.verify_api_profile_dll_sweep?)
  _ = fs.remove_dir_all(root)
end

def test_steam_bind_live_ephemeral_launch_and_cli!
  pid = os.pid
  root = "/tmp/helios-ctl-steam-#{pid}"
  assert(m.verify_pe_directory_depth_walk?(16_u64))
  assert(m.verify_api_profile_dll_sweep?)
  _ = fs.remove_dir_all(root)
  hdir = "#{root}/helios"
  lpath = "#{root}/bindings.json"
  seed_helios_runtime!(hdir)

  # Build synthetic Steam root + secondary Steam library via libraryfolders.vdf
  steam1 = "#{root}/Steam"
  steam2 = "#{root}/SteamLib2"
  _ = fs.mkdir_all("#{steam1}/steamapps/common/GameAlpha", 0o755_i32)
  _ = fs.mkdir_all("#{steam1}/steamapps/common/Proton 9.0", 0o755_i32)
  _ = fs.mkdir_all("#{steam2}/steamapps/common/GameBeta", 0o755_i32)

  vdf = "\"libraryfolders\"\n{\n  \"0\" { \"path\" \"#{steam1}\" }\n  \"1\" { \"path\" \"#{steam2}\" }\n}\n"
  _ = fs.write_string("#{steam1}/steamapps/libraryfolders.vdf", vdf)
  dx_pe = build_pe(pol.IMAGE_FILE_MACHINE_AMD64, "d3d11.dll", "")
  _ = fs.write_bytes("#{steam1}/steamapps/common/GameAlpha/alpha.exe", dx_pe.as_bytes)
  _ = fs.write_bytes("#{steam1}/steamapps/common/Proton 9.0/proton.exe", dx_pe.as_bytes)
  _ = fs.write_bytes("#{steam2}/steamapps/common/GameBeta/beta.exe", dx_pe.as_bytes)

  roots = bnd.discover_steam_roots(Some(steam1))
  test.eq!(roots.size, 1_u64)
  libs = bnd.discover_steam_libraries(roots)
  test.eq!(libs.size, 2_u64)
  games = bnd.discover_steam_game_dirs(libs)
  test.eq!(games.size, 2_u64)

  sum = bnd.bind_steam_libraries!(hdir, lpath, Some(steam1), bnd.BindOptions.default) or do assert(false); return end
  test.eq!(sum.library_roots.size, 2_u64)
  test.eq!(sum.game_dirs_scanned, 2_u64)
  test.eq!(sum.outcomes.size, 2_u64)
  assert(fs.exists?("#{steam1}/steamapps/common/GameAlpha/dxgi.dll"))
  assert(fs.exists?("#{steam2}/steamapps/common/GameBeta/dxgi.dll"))
  assert(!fs.exists?("#{steam1}/steamapps/common/Proton 9.0/dxgi.dll"))

  # Live `launch_exe!` with `--ephemeral`: create an executable POSIX script that verifies
  # dxgi.dll was bound before execution AND `HELIOS_TRANSPORT=shm` + `DXVK_CONFIG_FILE` were set!
  l_dir = "#{root}/launch_app"
  _ = fs.mkdir_all(l_dir, 0o755_i32)
  script_path = "#{l_dir}/probe.sh"
  script_body = "#!/bin/sh\ntest -f ./dxgi.dll || exit 11\ntest \"$HELIOS_TRANSPORT\" = \"shm\" || exit 12\ntest -n \"$DXVK_CONFIG_FILE\" || exit 13\ntest \"$1\" = \"--ok\" || exit 14\nexit 0\n"
  _ = fs.write_string(script_path, script_body)
  _ = fs.chmod(script_path, 0o755_i32)

  mut l_opts = bnd.LaunchOptions.default
  l_opts.ephemeral = true
  l_opts.transport = Some("shm".to_string)
  mut cargs = Array[String].new
  cargs.push!("--ok".to_string)
  exit_code = bnd.launch_exe!(hdir, lpath, script_path, cargs, l_opts) or do assert(false); return end
  test.eq!(exit_code, 0_i32)
  # Because `--ephemeral` was set, dxgi.dll MUST have been unbound on exit!
  assert(!fs.exists?("#{l_dir}/dxgi.dll"))

  # Direct CLI dispatch tests via `m.run_cli_args`
  mut a_ver = Array[String].new; a_ver.push!("--version".to_string)
  match m.run_cli_args(a_ver)
    when Ok(c)  then test.eq!(c, 0_i32)
    when Err(_) then assert(false)
  end

  mut a_st = Array[String].new
  a_st.push!("--helios-dir".to_string); a_st.push!(hdir)
  a_st.push!("--ledger".to_string); a_st.push!(lpath)
  a_st.push!("status".to_string)
  match m.run_cli_args(a_st)
    when Ok(c)  then test.eq!(c, 0_i32)
    when Err(_) then assert(false)
  end

  mut a_bs = Array[String].new
  a_bs.push!("--helios-dir".to_string); a_bs.push!(hdir)
  a_bs.push!("--ledger".to_string); a_bs.push!(lpath)
  a_bs.push!("bind-steam".to_string); a_bs.push!("--steam-root".to_string); a_bs.push!(steam1); a_bs.push!("--only-new".to_string)
  match m.run_cli_args(a_bs)
    when Ok(c)  then test.eq!(c, 0_i32)
    when Err(_) then assert(false)
  end

  mut a_ln = Array[String].new
  a_ln.push!("--helios-dir".to_string); a_ln.push!(hdir)
  a_ln.push!("--ledger".to_string); a_ln.push!(lpath)
  a_ln.push!("launch".to_string); a_ln.push!(script_path)
  a_ln.push!("--transport".to_string); a_ln.push!("shm".to_string)
  a_ln.push!("--ephemeral".to_string); a_ln.push!("--".to_string); a_ln.push!("--ok".to_string)
  match m.run_cli_args(a_ln)
    when Ok(c)  then test.eq!(c, 0_i32)
    when Err(_) then assert(false)
  end

  mut a_ub = Array[String].new
  a_ub.push!("--ledger".to_string); a_ub.push!(lpath)
  a_ub.push!("unbind".to_string); a_ub.push!("--all".to_string)
  match m.run_cli_args(a_ub)
    when Ok(c)  then test.eq!(c, 0_i32)
    when Err(_) then assert(false)
  end

  assert(m.verify_pe_directory_depth_walk?(16_u64))
  assert(m.verify_api_profile_dll_sweep?)
  _ = fs.remove_dir_all(root)
end

def main -> Int32
  test_discover_and_hardlinks_and_narrowing!
  test_steam_bind_live_ephemeral_launch_and_cli!
  0_i32
end

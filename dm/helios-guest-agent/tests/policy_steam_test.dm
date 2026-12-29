# Helios Guest Agent — Overflow Policy, Steam Watcher, MTRR & CMSG Test Suite

module HeliosGuestAgentPolicySteamTest

import std.test as test
import std.os as os
import std.io.fs as fs
import std.io.path as path
import src.policy as policy
import src.steam_watch as sw
import src.reclaim as reclaim
import src.unix_server as unix_srv

def test_windows_overflow_policy!
  b1 = policy.extract_exe_basename(r"C:\Program Files (x86)\Steam\steamapps\common\3DMark\bin\x64\3DMark.exe") or do assert(false); return end
  test.eq!(b1, "3dmark.exe")
  b2 = policy.extract_exe_basename(r"\Device\HarddiskVolume3\Apps\DXR_info.exe") or do assert(false); return end
  test.eq!(b2, "dxr_info.exe")
  b3 = policy.extract_exe_basename("\"/usr/local/bin/GameClient.EXE\"") or do assert(false); return end
  test.eq!(b3, "gameclient.exe")
  assert(policy.extract_exe_basename("").none?)
  assert(policy.extract_exe_basename("   \"\"  ").none?)
  assert(policy.extract_exe_basename(r"C:\Games\").none?)

  def_pol = policy.OverflowPolicy.default
  assert(def_pol.should_overflow?(r"C:\Program Files (x86)\Steam\steamapps\common\3DMark\bin\x64\3DMark.exe"))
  assert(def_pol.should_overflow?("DXR_info.exe"))
  assert(def_pol.should_overflow?("adapter_info.exe"))
  assert(def_pol.should_overflow?("steamwebhelper.exe"))
  assert(def_pol.should_overflow?("msedgewebview2.exe"))
  assert(!def_pol.should_overflow?(r"C:\Program Files (x86)\Steam\steamapps\common\3DMark\dlc\speed-way-test\windows\bin\x64\3DMarkSpeedWay.exe"))
  assert(!def_pol.should_overflow?("3DMarkSolarBay.exe"))
  assert(!def_pol.should_overflow?(""))
  test.eq!(def_pol.len, 17_u64)

  cfg_text = "# Route custom launcher UI to AF_VSOCK\nMyLauncherUI.exe # inline comment\n-3dmark.exe\n"
  custom = policy.OverflowPolicy.from_sources(Some(cfg_text), Some("extra_probe.exe; +cef_helper.exe"))
  assert(custom.should_overflow?("mylauncherui.exe"))
  assert(custom.should_overflow?("extra_probe.exe"))
  assert(custom.should_overflow?("cef_helper.exe"))
  assert(!custom.should_overflow?("3dmark.exe"))

  minimal = policy.OverflowPolicy.from_sources(Some("!clear-defaults\nonly_this.exe\n"), None)
  test.eq!(minimal.len, 1_u64)
  assert(minimal.should_overflow?("only_this.exe"))
  assert(!minimal.should_overflow?("steamwebhelper.exe"))

  cfg_path = policy.OverflowPolicy.default_config_path
  assert(cfg_path.ends_with?("shm-broker-overflow.txt"))
  loaded = policy.OverflowPolicy.load_default
  assert(loaded.len >= 1_u64)
  puts("  [ok] OverflowPolicy defaults, overrides, !clear-defaults & basename extraction")
end

def test_steam_watch_fingerprint_vdf_and_ctl!
  assert(sw.is_auto_bind_enabled?(None))
  assert(sw.is_auto_bind_enabled?(Some("1")))
  assert(sw.is_auto_bind_enabled?(Some("true")))
  assert(!sw.is_auto_bind_enabled?(Some("0")))
  assert(!sw.is_auto_bind_enabled?(Some("false")))
  assert(!sw.is_auto_bind_enabled?(Some("off")))
  assert(!sw.is_auto_bind_enabled?(Some("no")))

  qs = sw.parse_quoted_strings("\"path\" \"C:\\\\Games\\\\Steam\" // comment")
  test.eq!(qs.size, 2_u64)
  test.eq!(qs[0], "path")
  test.eq!(qs[1], r"C:\Games\Steam")

  pid = os.pid
  root = "/tmp/helios-dm-steam-watch-#{pid}"
  _ = fs.remove_dir_all(root)
  roots = Array[String].new
  roots.push!(root.clone)
  assert(sw.compute_steam_fingerprint(roots).none?)

  common = path.join(path.join(root, "steamapps"), "common")
  _ = fs.mkdir_all(path.join(common, "3DMark"), 0o755_i32)
  _ = fs.write_string(path.join(path.join(root, "steamapps"), "appmanifest_223850.acf"), "manifest1")

  fp1 = sw.compute_steam_fingerprint(roots) or do assert(false); return end
  fp2 = sw.compute_steam_fingerprint(roots) or do assert(false); return end
  test.eq!(fp1, fp2)

  # Adding a new Steam game changes the fingerprint immediately
  _ = fs.mkdir_all(path.join(common, "7 Days To Die"), 0o755_i32)
  fp3 = sw.compute_steam_fingerprint(roots) or do assert(false); return end
  assert(fp1 != fp3)

  # Multi-library VDF (modern + legacy + comments)
  lib2 = path.join(root, "Lib2")
  _ = fs.mkdir_all(path.join(path.join(lib2, "steamapps"), "common"), 0o755_i32)
  _ = fs.mkdir_all(path.join(path.join(path.join(lib2, "steamapps"), "common"), "CyberGame"), 0o755_i32)
  vdf = "\"libraryfolders\"\n{\n  // comment\n  \"0\"\n  {\n    \"path\" \"#{root}\"\n  }\n  \"1\" \"#{lib2}\"\n}\n"
  extracted = sw.extract_vdf_paths(vdf)
  test.eq!(extracted.size, 2_u64)
  _ = fs.write_string(path.join(path.join(root, "steamapps"), "libraryfolders.vdf"), vdf)
  fp_vdf = sw.compute_steam_fingerprint(roots) or do assert(false); return end
  assert(fp_vdf.size > fp3.size)

  # sibling_helios_ctl resolution
  fake_agent = path.join(root, "helios-guest-agent.exe")
  assert(sw.sibling_helios_ctl(fake_agent).none?)
  ctl_path = path.join(root, "helios-ctl.exe")
  _ = fs.write_string(ctl_path, "MZ")
  found_ctl = sw.sibling_helios_ctl(fake_agent) or do assert(false); return end
  test.eq!(found_ctl, ctl_path)
  _ = fs.remove_dir_all(root)
  puts("  [ok] Steam watch fingerprint, VDF extraction & sibling helios-ctl")
end

def test_mtrr_pci_cmsg_and_reclaim_bounds!
  # Verified CMSG 64-bit alignment & control buffer sizing
  test.eq!(unix_srv.cmsg_align_64(4_u64), 8_u64)
  test.eq!(unix_srv.cmsg_align_64(8_u64), 8_u64)
  test.eq!(unix_srv.cmsg_len_for_payload(4_u64), 20_u64)
  test.eq!(unix_srv.cmsg_space_for_payload(4_u64), 24_u64)
  assert(unix_srv.cmsg_fits_control_buf?(4_u64, 64_u64))
  assert(!unix_srv.cmsg_fits_control_buf?(4_u64, 16_u64))

  # Verified reclaim queue end clamping
  test.eq!(reclaim.reclaim_end_queue(0_u64, 1_u64), 1_u64)
  test.eq!(reclaim.reclaim_end_queue(60_u64, 10_u64), 64_u64)

  # Hex / dec parsers, PCI BAR2 resource parser & /proc/mtrr uncachable matcher
  test.eq!(unix_srv.parse_hex_u64("0x380000000000").unwrap_or(0_u64), 0x380000000000_u64)
  assert(unix_srv.parse_hex_u64("0xZZZ").none?)
  test.eq!(unix_srv.parse_dec_u64("8388608").unwrap_or(0_u64), 8388608_u64)
  assert(unix_srv.parse_dec_u64("abc").none?)

  pci_res = "0x00000000fe000000 0x00000000fe0000ff 0x0000000000040200\n0x0000000000000000 0x0000000000000000 0x0000000000000000\n0x0000380000000000 0x000038003fffffff 0x000000000014220c\n"
  test.eq!(unix_srv.parse_pci_bar2_phys(pci_res).unwrap_or(0_u64), 0x0000380000000000_u64)
  assert(unix_srv.parse_pci_bar2_phys("line0\nline1\n0x0000000080000000 0x0 0x0\n").none?)

  mtrr_line = "reg01: base=0x380000000000 (58720256MB), size=8388608MB, count=1: uncachable"
  test.eq!(unix_srv.parse_mtrr_uncachable_reg(mtrr_line, 0x380000000000_u64).unwrap_or(99_u32), 1_u32)
  assert(unix_srv.parse_mtrr_uncachable_reg(mtrr_line, 0x100000000_u64).none?)
  assert(unix_srv.parse_mtrr_uncachable_reg("reg00: base=0x000000000 (0MB), size=4096MB, count=1: write-back", 0x380000000000_u64).none?)
  puts("  [ok] CMSG alignment, reclaim bounds, PCI BAR2 & MTRR parsers exact")
end

def main
  puts("=== Helios Guest Agent Policy, Steam Watch & MTRR Test Suite ===")
  test_windows_overflow_policy!
  test_steam_watch_fingerprint_vdf_and_ctl!
  test_mtrr_pci_cmsg_and_reclaim_bounds!
  puts("OK all policy, steam watch & MTRR tests passed")
end

# Helios Guest Agent — Windows Named Pipe, SCM, `helios_shm.sys` IOCTL ABI &
# Live Steam Watcher Background Loop Test Suite

module HeliosGuestAgentWindowsSteamWatchTest

import std.test as test
import std.io.fs as fs
import std.os as os
import std.os.ffi as ffi
import src.windows_server as win
import src.steam_watch as sw
import src.main as m

def test_windows_ioctl_abi_scm_and_pipe_validation!
  # Byte-exact ABI struct sizes matching `helios_shm_win.rs` & Win64 SDK
  test.eq!(Mem.size_of[win.HeliosShmInfo](), 24_u64)
  test.eq!(Mem.size_of[win.HeliosShmMapResp](), 24_u64)
  test.eq!(Mem.size_of[win.WinSecurityAttributes](), 24_u64)
  test.eq!(Mem.size_of[win.WinServiceStatus](), 28_u64)
  test.eq!(Mem.size_of[win.WinServiceTableEntryA](), 16_u64)

  # Verified IOCTL & SCM & Pipe kernels
  assert(win.helios_shm_info_valid?(win.HELIOS_SHM_DRIVER_MAGIC, 1_u32, win.HELIOS_SHM_CACHE_WB, 67108864_u64))
  assert(!win.helios_shm_info_valid?(0xDEADBEEF_u32, 1_u32, win.HELIOS_SHM_CACHE_WB, 67108864_u64))
  assert(!win.helios_shm_info_valid?(win.HELIOS_SHM_DRIVER_MAGIC, 1_u32, 9_u32, 67108864_u64))
  assert(!win.helios_shm_info_valid?(win.HELIOS_SHM_DRIVER_MAGIC, 1_u32, win.HELIOS_SHM_CACHE_WB, 4096_u64))

  assert(win.helios_shm_map_valid?(0x0000_2000_0000_u64, 134217728_u64, win.HELIOS_SHM_CACHE_WC))
  assert(!win.helios_shm_map_valid?(0_u64, 134217728_u64, win.HELIOS_SHM_CACHE_WB))
  assert(!win.helios_shm_map_valid?(0x1001_u64, 134217728_u64, win.HELIOS_SHM_CACHE_WB))

  test.eq!(win.scm_controls_accepted_for_state(win.SERVICE_RUNNING), 5_u32)
  test.eq!(win.scm_controls_accepted_for_state(win.SERVICE_START_PENDING), 0_u32)
  test.eq!(win.scm_wait_hint_for_state(win.SERVICE_START_PENDING), 3000_u32)
  test.eq!(win.scm_wait_hint_for_state(win.SERVICE_RUNNING), 0_u32)
  assert(win.win_pipe_len_valid?(26_u64))
  assert(!win.win_pipe_len_valid?(5_u64))

  # HeliosShmInfo 24-byte LE round-trip
  info = win.HeliosShmInfo.new(
    magic: win.HELIOS_SHM_DRIVER_MAGIC,
    version: win.HELIOS_SHM_DRIVER_VERSION,
    cache_mode: win.HELIOS_SHM_CACHE_WB,
    reserved: 0_u32,
    bar2_size: 268435456_u64
  )
  assert(info.valid?)
  ib = info.to_le_bytes
  mut iarr = Array[UInt8].with_capacity(24_u64)
  i = 0; while i < 24; iarr.push!(ib[i]); i += 1; end
  info2 = win.HeliosShmInfo.from_le_bytes(iarr.as_bytes) or do assert(false); return end
  test.eq!(info2.magic, win.HELIOS_SHM_DRIVER_MAGIC)
  test.eq!(info2.bar2_size, 268435456_u64)
  assert(info2.valid?)

  # HeliosShmMapResp 24-byte LE round-trip
  mr = win.HeliosShmMapResp.new(
    ptr: 0x0000_1000_0000_u64,
    size: 134217728_u64,
    cache_mode: win.HELIOS_SHM_CACHE_WC,
    reserved: 0_u32
  )
  assert(mr.valid?)
  mb = mr.to_le_bytes
  mut marr = Array[UInt8].with_capacity(24_u64)
  k = 0; while k < 24; marr.push!(mb[k]); k += 1; end
  mr2 = win.HeliosShmMapResp.from_le_bytes(marr.as_bytes) or do assert(false); return end
  test.eq!(mr2.ptr, 0x0000_1000_0000_u64)
  test.eq!(mr2.size, 134217728_u64)
  test.eq!(mr2.cache_mode, win.HELIOS_SHM_CACHE_WC)
  assert(mr2.valid?)

  # Win32 SCM status builder, cache mode label, Named Pipe path & UTF-16LE encoder
  st_run = win.build_service_status(win.SERVICE_RUNNING, 0_u32)
  test.eq!(st_run.dw_controls_accepted, 5_u32)
  test.eq!(st_run.dw_wait_hint, 0_u32)
  st_start = win.build_service_status(win.SERVICE_START_PENDING, 0_u32)
  test.eq!(st_start.dw_wait_hint, 3000_u32)

  test.eq!(win.cache_mode_label(win.HELIOS_SHM_CACHE_WB), "WB/MmCached")
  test.eq!(win.cache_mode_label(win.HELIOS_SHM_CACHE_WC), "WC/MmWriteCombined")
  test.eq!(win.cache_mode_label(99_u32), "Unknown")

  assert(win.is_valid_win_pipe_path?(win.DEFAULT_WINDOWS_PIPE))
  assert(!win.is_valid_win_pipe_path?("/run/helios/guest-broker.sock"))
  assert(!win.is_valid_win_pipe_path?("\\\\.\\pipe\\"))

  w16 = win.encode_utf16le_nul("Helios")
  test.eq!(w16.size, 7_u64)
  test.eq!(w16[0], 72_u16)
  test.eq!(w16[6], 0_u16)

  # Non-Windows stubs return clean deterministic None/Err & close! is safe
  assert(win.probe_helios_shm_driver.none?)
  assert(win.map_helios_shm_driver.err?)
  mut dummy_h = win.HeliosShmWinHandle.new(device_handle: 1, bar2_ptr: 0_u64, bar2_size: 0_u64, cache_mode: 1_u32)
  dummy_h.close!
  test.eq!(dummy_h.device_handle, -1)
  assert(win.run_windows_pipe_broker(win.DEFAULT_WINDOWS_PIPE).err?)
  assert(win.run_service_or_console(win.DEFAULT_WINDOWS_PIPE).err?)

  # All cross-module verified theorems & CLI arg parser in main.dm
  assert(m.verify_broker_wire_packing?(1_u64, 0_u64, 42_u64, 3_u64, 2_u64))
  assert(m.verify_chunk_run_tiling?(12582912_u64, 33554432_u64))
  assert(m.verify_quota_lifecycle_and_reclaim?(12_u64, 10_u64, 1_u64, 1_u64, 0_u64, 1_u64))
  assert(m.verify_cmsg_scm_rights_layout?)
  assert(m.verify_windows_driver_and_scm_invariants?(67108864_u64))
  mut argv = Array[String].new
  argv.push!("helios-guest-agent".to_string)
  argv.push!("--self-check".to_string)
  match m.parse_cli_args(argv)
    when m.CliAction::SelfCheck then
    when _                      then assert(false)
  end
end

def test_live_steam_watcher_poll_and_loop!
  pid = os.pid
  root = "/tmp/helios-ga-steam-watch-#{pid}"
  # Also verify formal loop-invariant conservation theorems in src/main.dm
  assert(m.verify_lease_queue_conservation_steps?(12_u64, 16_u64))
  assert(m.verify_slab_chunk_allocation_sweep?(16_u64))
  _ = fs.remove_dir_all(root)
  steam = "#{root}/Steam"
  marker = "#{root}/bound_args.txt"
  ctl_script = "#{root}/helios-ctl"
  _ = fs.mkdir_all("#{steam}/steamapps/common/TestGame", 0o755_i32)
  _ = fs.write_string("#{steam}/steamapps/appmanifest_1234.acf", "\"AppState\" { \"appid\" \"1234\" }\n")
  _ = fs.write_string(ctl_script, "#!/bin/sh\necho \"$*\" >> \"#{marker}\"\nexit 0\n")
  _ = fs.chmod(ctl_script, 0o755_i32)

  mut roots = Array[String].new
  roots.push!(steam)

  # 1. Poll once -> fingerprint changes from None -> invokes `helios-ctl bind-steam --only-new`!
  mut state = sw.SteamWatcherState.create
  triggered1 = sw.poll_steam_watcher_once!(mut state, roots, Some(ctl_script))
  assert(triggered1)
  test.eq!(state.polls, 1_u64)
  test.eq!(state.binds_triggered, 1_u64)

  # 2. Poll again without changes -> fingerprint unchanged -> NO duplicate bind!
  triggered2 = sw.poll_steam_watcher_once!(mut state, roots, Some(ctl_script))
  assert(!triggered2)
  test.eq!(state.binds_triggered, 1_u64)

  # 3. Add a new game folder -> fingerprint changes -> triggers second bind!
  _ = fs.mkdir_all("#{steam}/steamapps/common/NewGame", 0o755_i32)
  triggered3 = sw.poll_steam_watcher_once!(mut state, roots, Some(ctl_script))
  assert(triggered3)
  test.eq!(state.binds_triggered, 2_u64)

  # Verify the script actually received `bind-steam --only-new`
  recorded = fs.read_string(marker) or do assert(false); return end
  assert(recorded.starts_with?("bind-steam --only-new"))

  # 4. Bounded background watcher loop (`max_iterations = 2`)
  mut stop_flag: Int32 = 0_i32
  stop_addr = ffi.ptr_to_u64(Mem.addr_of(mut stop_flag))
  _ = os.set_env!("HELIOS_AUTO_BIND_STEAM", "1")
  runs = sw.run_steam_watcher_loop!(roots, Some(ctl_script), 10, stop_addr, 2_u64)
  test.eq!(runs, 1_u64)

  # Also verify formal loop-invariant conservation theorems in src/main.dm
  assert(m.verify_lease_queue_conservation_steps?(12_u64, 16_u64))
  assert(m.verify_slab_chunk_allocation_sweep?(16_u64))
  _ = fs.remove_dir_all(root)
end

def main -> Int32
  test_windows_ioctl_abi_scm_and_pipe_validation!
  test_live_steam_watcher_poll_and_loop!
  0_i32
end

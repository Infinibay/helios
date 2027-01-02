# Helios Guest Agent — Windows Named Pipe & `helios_shm.sys` IOCTL Broker Server
# Owns:    Win32 Named Pipe server, SCM service hooks, BAR2 IOCTL mapping helpers
# Flow:    Windows guest ICDs -> windows_server -> lease.dm & helios_shm.sys
# Failure: cleans up pipe handles and reclaims leases on client disconnect
# Debug:   HELIOS_DEBUG=shm (verified by tests/server_e2e_test.dm)

module HeliosGuestAgentWindowsServer

import std.os as os
import std.sync.thread as sthread
import std.core.endian as endian
import protocol as proto
import lease as lease
import policy as pol
import steam_watch as sw

# ============================================================================
# 1. Canonical Windows Named Pipe, SCM & `helios_shm.sys` IOCTL Constants
# ============================================================================

pub const DEFAULT_WINDOWS_PIPE: StrView = "\\\\.\\pipe\\helios-shm-broker"
pub const HELIOS_SHM_WIN_DEVICE_PATH: StrView = "\\\\.\\HeliosShm"
pub const HELIOS_WIN_OWNER_MUTEX: StrView = "Global\\HeliosShmOwner"
pub const HELIOS_WIN_SERVICE_NAME: StrView = "HeliosGuestAgent"
pub const PIPE_SDDL_ACL: StrView = "D:(A;;GRGW;;;AU)(A;;GA;;;SY)(A;;GA;;;BA)"

# `helios_shm.sys` driver IOCTL ABI (exact parity with `helios-shm/src/region/helios_shm_win.rs`)
pub const HELIOS_SHM_DRIVER_MAGIC: UInt32 = 0x5348_4C48_u32 # "HLHS"
pub const HELIOS_SHM_DRIVER_VERSION: UInt32 = 1_u32
pub const HELIOS_SHM_CACHE_WB: UInt32 = 1_u32
pub const HELIOS_SHM_CACHE_WC: UInt32 = 2_u32
pub const MIN_HELIOS_SHM_BAR2_SIZE: UInt64 = 67108864_u64   # 64 MiB
pub const IOCTL_HELIOS_SHM_GET_INFO: UInt32 = 0x8000_2000_u32
pub const IOCTL_HELIOS_SHM_MAP: UInt32 = 0x8000_2004_u32
pub const IOCTL_HELIOS_SHM_UNMAP: UInt32 = 0x8000_2008_u32

# Win32 Named Pipe & SCM constants
pub const PIPE_ACCESS_DUPLEX: UInt32 = 0x0000_0003_u32
pub const PIPE_TYPE_BYTE: UInt32 = 0x0000_0000_u32
pub const PIPE_READMODE_BYTE: UInt32 = 0x0000_0000_u32
pub const PIPE_WAIT: UInt32 = 0x0000_0000_u32
pub const PIPE_UNLIMITED_INSTANCES: UInt32 = 255_u32
pub const ERROR_PIPE_CONNECTED: UInt32 = 535_u32
pub const SDDL_REVISION_1: UInt32 = 1_u32
pub const GENERIC_READ: UInt32 = 0x8000_0000_u32
pub const GENERIC_WRITE: UInt32 = 0x4000_0000_u32
pub const FILE_SHARE_READ: UInt32 = 0x0000_0001_u32
pub const FILE_SHARE_WRITE: UInt32 = 0x0000_0002_u32
pub const OPEN_EXISTING: UInt32 = 3_u32
pub const PROCESS_QUERY_LIMITED_INFORMATION: UInt32 = 0x0000_1000_u32

pub const SERVICE_WIN32_OWN_PROCESS: UInt32 = 0x0000_0010_u32
pub const SERVICE_STOPPED: UInt32 = 0x0000_0001_u32
pub const SERVICE_START_PENDING: UInt32 = 0x0000_0002_u32
pub const SERVICE_STOP_PENDING: UInt32 = 0x0000_0003_u32
pub const SERVICE_RUNNING: UInt32 = 0x0000_0004_u32
pub const SERVICE_ACCEPT_STOP: UInt32 = 0x0000_0001_u32
pub const SERVICE_ACCEPT_SHUTDOWN: UInt32 = 0x0000_0004_u32
pub const SERVICE_CONTROL_STOP: UInt32 = 0x0000_0001_u32
pub const SERVICE_CONTROL_SHUTDOWN: UInt32 = 0x0000_0005_u32
pub const ERROR_FAILED_SERVICE_CONTROLLER_CONNECT: UInt32 = 1063_u32
pub const ERROR_ALREADY_EXISTS: UInt32 = 183_u32

# ============================================================================
# 2. Byte-Exact `#[repr(C)]` Windows Kernel IOCTL, Named Pipe & SCM Structs
# ============================================================================

# Exact 24-byte response returned by `IOCTL_HELIOS_SHM_GET_INFO`.
#[repr(C)]
pub struct HeliosShmInfo
  magic: UInt32
  version: UInt32
  cache_mode: UInt32
  reserved: UInt32
  bar2_size: UInt64
end

# Exact 24-byte response returned by `IOCTL_HELIOS_SHM_MAP`.
#[repr(C)]
pub struct HeliosShmMapResp
  ptr: UInt64
  size: UInt64
  cache_mode: UInt32
  reserved: UInt32
end

# Exact 24-byte Win64 `SECURITY_ATTRIBUTES`.
#[repr(C)]
pub struct WinSecurityAttributes
  n_length: UInt32
  _pad0: UInt32
  lp_security_descriptor: RawPtr
  b_inherit_handle: Int32
  _pad1: UInt32
end

# Exact 28-byte Win32 `SERVICE_STATUS`.
#[repr(C)]
pub struct WinServiceStatus
  dw_service_type: UInt32
  dw_current_state: UInt32
  dw_controls_accepted: UInt32
  dw_win32_exit_code: UInt32
  dw_service_specific_exit_code: UInt32
  dw_check_point: UInt32
  dw_wait_hint: UInt32
end

# Exact 16-byte Win64 `SERVICE_TABLE_ENTRYA`.
#[repr(C)]
pub struct WinServiceTableEntryA
  lp_service_name: RawPtr
  lp_service_proc: RawPtr
end

pub struct HeliosShmWinHandle
  device_handle: Int64
  bar2_ptr: UInt64
  bar2_size: UInt64
  cache_mode: UInt32
end

# ============================================================================
# 3. Formally Verified Windows IOCTL, SCM & Named Pipe Policy Kernels
# ============================================================================

pub verified total def helios_shm_info_valid?(
  magic: UInt32,
  version: UInt32,
  cache_mode: UInt32,
  bar2_size: UInt64
) -> res: Bool
  ensures res == (magic == 0x5348_4C48_u32 && version == 1_u32 && (cache_mode == 1_u32 || cache_mode == 2_u32) && bar2_size >= 67108864_u64 && (bar2_size % 4096_u64) == 0_u64)

  magic == HELIOS_SHM_DRIVER_MAGIC &&
    version == HELIOS_SHM_DRIVER_VERSION &&
    (cache_mode == HELIOS_SHM_CACHE_WB || cache_mode == HELIOS_SHM_CACHE_WC) &&
    bar2_size >= MIN_HELIOS_SHM_BAR2_SIZE &&
    (bar2_size % 4096_u64) == 0_u64
end

pub verified total def helios_shm_map_valid?(
  ptr: UInt64,
  size: UInt64,
  cache_mode: UInt32
) -> res: Bool
  ensures res == (ptr != 0_u64 && (ptr % 4096_u64) == 0_u64 && size >= 67108864_u64 && (size % 4096_u64) == 0_u64 && (cache_mode == 1_u32 || cache_mode == 2_u32))

  ptr != 0_u64 &&
    (ptr % 4096_u64) == 0_u64 &&
    size >= MIN_HELIOS_SHM_BAR2_SIZE &&
    (size % 4096_u64) == 0_u64 &&
    (cache_mode == HELIOS_SHM_CACHE_WB || cache_mode == HELIOS_SHM_CACHE_WC)
end

pub verified total def scm_controls_accepted_for_state(state: UInt32) -> res: UInt32
  ensures (state == 4_u32) ==> res == 5_u32
  ensures (state != 4_u32) ==> res == 0_u32

  if state == SERVICE_RUNNING
    SERVICE_ACCEPT_STOP | SERVICE_ACCEPT_SHUTDOWN
  else
    0_u32
  end
end

pub verified total def scm_wait_hint_for_state(state: UInt32) -> res: UInt32
  ensures (state == 2_u32) ==> res == 3000_u32
  ensures (state != 2_u32) ==> res == 0_u32

  if state == SERVICE_START_PENDING then 3000_u32 else 0_u32 end
end

pub verified total def win_pipe_len_valid?(byte_len: UInt64) -> res: Bool
  ensures res == (byte_len >= 10_u64 && byte_len <= 256_u64)
  byte_len >= 10_u64 && byte_len <= 256_u64
end

# ============================================================================
# 4. Cross-Platform Codec, UTF-16LE & Policy Helpers (100% Testable on Linux)
# ============================================================================

const SHM_INFO_OFF_MAGIC: UInt64      = 0_u64
const SHM_INFO_OFF_VERSION: UInt64    = 4_u64
const SHM_INFO_OFF_CACHE_MODE: UInt64 = 8_u64
const SHM_INFO_OFF_RESERVED: UInt64   = 12_u64
const SHM_INFO_OFF_BAR2_SIZE: UInt64  = 16_u64

const SHM_MAP_OFF_PTR: UInt64         = 0_u64
const SHM_MAP_OFF_SIZE: UInt64        = 8_u64
const SHM_MAP_OFF_CACHE_MODE: UInt64  = 16_u64
const SHM_MAP_OFF_RESERVED: UInt64    = 20_u64

impl HeliosShmInfo
  pub def valid? -> Bool
    helios_shm_info_valid?(@magic, @version, @cache_mode, @bar2_size)
  end

  pub def to_le_bytes -> FixedArray[UInt8, 24]
    out: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
    m = endian.write_le_u32(@magic)
    v = endian.write_le_u32(@version)
    c = endian.write_le_u32(@cache_mode)
    r = endian.write_le_u32(@reserved)
    s = endian.write_le_u64(@bar2_size)
    i = 0
    while i < 4
      out[i] = m[i]
      out[4 + i] = v[i]
      out[8 + i] = c[i]
      out[12 + i] = r[i]
      i += 1
    end
    k = 0
    while k < 8
      out[16 + k] = s[k]
      k += 1
    end
    out
  end

  pub def from_le_bytes(b: Bytes) -> Option[HeliosShmInfo]
    return None if b.size < 24_u64
    Some(HeliosShmInfo.new(
      magic: endian.read_le_u32(b, SHM_INFO_OFF_MAGIC),
      version: endian.read_le_u32(b, SHM_INFO_OFF_VERSION),
      cache_mode: endian.read_le_u32(b, SHM_INFO_OFF_CACHE_MODE),
      reserved: endian.read_le_u32(b, SHM_INFO_OFF_RESERVED),
      bar2_size: endian.read_le_u64(b, SHM_INFO_OFF_BAR2_SIZE)
    ))
  end
end

impl HeliosShmMapResp
  pub def valid? -> Bool
    helios_shm_map_valid?(@ptr, @size, @cache_mode)
  end

  pub def to_le_bytes -> FixedArray[UInt8, 24]
    out: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
    p = endian.write_le_u64(@ptr)
    s = endian.write_le_u64(@size)
    c = endian.write_le_u32(@cache_mode)
    r = endian.write_le_u32(@reserved)
    k = 0
    while k < 8
      out[k] = p[k]
      out[8 + k] = s[k]
      k += 1
    end
    i = 0
    while i < 4
      out[16 + i] = c[i]
      out[20 + i] = r[i]
      i += 1
    end
    out
  end

  pub def from_le_bytes(b: Bytes) -> Option[HeliosShmMapResp]
    return None if b.size < 24_u64
    Some(HeliosShmMapResp.new(
      ptr: endian.read_le_u64(b, SHM_MAP_OFF_PTR),
      size: endian.read_le_u64(b, SHM_MAP_OFF_SIZE),
      cache_mode: endian.read_le_u32(b, SHM_MAP_OFF_CACHE_MODE),
      reserved: endian.read_le_u32(b, SHM_MAP_OFF_RESERVED)
    ))
  end
end

pub def build_service_status(state: UInt32, exit_code: UInt32) -> WinServiceStatus
  WinServiceStatus.new(
    dw_service_type: SERVICE_WIN32_OWN_PROCESS,
    dw_current_state: state,
    dw_controls_accepted: scm_controls_accepted_for_state(state),
    dw_win32_exit_code: exit_code,
    dw_service_specific_exit_code: 0_u32,
    dw_check_point: 0_u32,
    dw_wait_hint: scm_wait_hint_for_state(state)
  )
end

pub def cache_mode_label(cache_mode: UInt32) -> StrView
  if cache_mode == HELIOS_SHM_CACHE_WB
    "WB/MmCached"
  elsif cache_mode == HELIOS_SHM_CACHE_WC
    "WC/MmWriteCombined"
  else
    "Unknown"
  end
end

pub def is_valid_win_pipe_path?(pipe_name: StrView) -> Bool
  return false if !win_pipe_len_valid?(pipe_name.size.to_u64)
  return false if !pipe_name.starts_with?("\\\\.\\pipe\\")
  i = 0
  while i < pipe_name.size
    return false if pipe_name.byte_at(i) == 0_u8
    i += 1
  end
  true
end

pub def encode_utf16le_nul(s: StrView) -> Array[UInt16]
  mut out = Array[UInt16].with_capacity((s.size + 1).to_size)
  i = 0
  while i < s.size
    out.push!(s.byte_at(i).to_u16)
    i += 1
  end
  out.push!(0_u16)
  out
end

def to_nul_cstr(s: StrView) -> Array[UInt8]
  mut out = Array[UInt8].with_capacity((s.size + 1).to_size)
  i = 0
  while i < s.size
    out.push!(s.byte_at(i))
    i += 1
  end
  out.push!(0_u8)
  out
end

# ============================================================================
# 5. Native Win32 `kernel32` & `advapi32` Bindings (`#[cfg(windows)]`)
# ============================================================================

#[cfg(windows)]
extern_spec("kernel32", link: "kernel32", allocator: :none)
  def win_create_file_a(
    borrows name: RawPtr,
    access: UInt32,
    share: UInt32,
    sec: RawPtr,
    disp: UInt32,
    flags: UInt32,
    tmpl: Int64
  ) -> Int64 as "CreateFileA"
  def win_device_io_control(
    h_dev: Int64,
    ioctl_code: UInt32,
    in_buf: RawPtr,
    in_len: UInt32,
    out_buf: RawPtr,
    out_len: UInt32,
    bytes_ret: RawPtr,
    overlapped: RawPtr
  ) -> Int32 as "DeviceIoControl"
  def win_create_named_pipe_a(
    borrows name: RawPtr,
    open_mode: UInt32,
    pipe_mode: UInt32,
    max_inst: UInt32,
    out_buf: UInt32,
    in_buf: UInt32,
    timeout: UInt32,
    sec_attr: RawPtr
  ) -> Int64 as "CreateNamedPipeA"
  def win_connect_named_pipe(h_pipe: Int64, overlapped: RawPtr) -> Int32 as "ConnectNamedPipe"
  def win_disconnect_named_pipe(h_pipe: Int64) -> Int32 as "DisconnectNamedPipe"
  def win_read_file(h_file: Int64, buf: RawPtr, to_read: UInt32, read_out: RawPtr, overlapped: RawPtr) -> Int32 as "ReadFile"
  def win_write_file(h_file: Int64, buf: RawPtr, to_write: UInt32, written_out: RawPtr, overlapped: RawPtr) -> Int32 as "WriteFile"
  def win_flush_file_buffers(h_file: Int64) -> Int32 as "FlushFileBuffers"
  def win_close_handle(h_obj: Int64) -> Int32 as "CloseHandle"
  def win_get_last_error -> UInt32 as "GetLastError"
  def win_local_free(h_mem: RawPtr) -> RawPtr as "LocalFree"
  def win_create_mutex_a(sec: RawPtr, initial_owner: Int32, borrows name: RawPtr) -> Int64 as "CreateMutexA"
  def win_get_pipe_client_pid(h_pipe: Int64, pid_out: RawPtr) -> Int32 as "GetNamedPipeClientProcessId"
  def win_open_process(access: UInt32, inherit: Int32, pid: UInt32) -> Int64 as "OpenProcess"
  def win_query_proc_image_a(h_proc: Int64, flags: UInt32, buf: RawPtr, size_inout: RawPtr) -> Int32 as "QueryFullProcessImageNameA"
end

#[cfg(windows)]
extern_spec("advapi32", link: "advapi32", allocator: :none)
  def win_convert_sddl_a(
    borrows sddl: RawPtr,
    rev: UInt32,
    out_sd: RawPtr,
    out_sd_len: RawPtr
  ) -> Int32 as "ConvertStringSecurityDescriptorToSecurityDescriptorA"
  def win_start_service_ctrl_dispatcher_a(table: RawPtr) -> Int32 as "StartServiceCtrlDispatcherA"
  def win_register_service_ctrl_handler_a(borrows name: RawPtr, handler: RawPtr) -> Int64 as "RegisterServiceCtrlHandlerA"
  def win_set_service_status(h_status: Int64, status_ptr: RawPtr) -> Int32 as "SetServiceStatus"
end

#[cfg(windows)]
static mut G_WIN_SCM_STATUS_HANDLE: Int64 = 0
#[cfg(windows)]
static mut G_WIN_STOP_REQUESTED: Int32 = 0_i32

#[cfg(windows)]
def win_report_scm_status(state: UInt32, exit_code: UInt32)
  h = trusted(reason: "read Win32 SCM status handle") do
    Mem.volatile_read_u64(Mem.addr_of(G_WIN_SCM_STATUS_HANDLE)).to_i64
  end
  return if h == 0
  st = build_service_status(state, exit_code)
  trusted(reason: "report SERVICE_STATUS to Win32 SCM via SetServiceStatus") do
    _ = advapi32.win_set_service_status(h, Mem.addr_of(st))
  end
end

#[cfg(windows)]
#[extern_c(no_unwind)]
def win_scm_ctrl_handler(ctrl: UInt32)
  if ctrl == SERVICE_CONTROL_STOP || ctrl == SERVICE_CONTROL_SHUTDOWN
    trusted(reason: "signal Win32 service stop flag") do
      Mem.volatile_write_u32(Mem.addr_of(G_WIN_STOP_REQUESTED), 1_u32)
    end
    win_report_scm_status(SERVICE_STOP_PENDING, 0_u32)
    pipe_c = to_nul_cstr(DEFAULT_WINDOWS_PIPE)
    trusted(reason: "poke Named Pipe to wake blocking ConnectNamedPipe on SCM stop") do
      poke = kernel32.win_create_file_a(pipe_c.as_ptr, GENERIC_READ | GENERIC_WRITE, 0_u32, Ffi.null, OPEN_EXISTING, 0_u32, 0)
      if poke != -1 && poke != 0
        _ = kernel32.win_close_handle(poke)
      end
    end
  end
end

#[cfg(windows)]
#[extern_c(no_unwind)]
def win_scm_service_main(_argc: UInt32, _argv: RawPtr)
  svc_c = to_nul_cstr(HELIOS_WIN_SERVICE_NAME)
  h = trusted(reason: "register Win32 SCM control handler for HeliosGuestAgent") do
    advapi32.win_register_service_ctrl_handler_a(svc_c.as_ptr, Ffi.ptr_add(win_scm_ctrl_handler, 0))
  end
  return if h == 0
  trusted(reason: "store Win32 SCM status handle") do
    Mem.volatile_write_u64(Mem.addr_of(G_WIN_SCM_STATUS_HANDLE), h.to_u64)
  end
  win_report_scm_status(SERVICE_START_PENDING, 0_u32)
  win_report_scm_status(SERVICE_RUNNING, 0_u32)
  rc: UInt32 = match run_windows_pipe_broker(DEFAULT_WINDOWS_PIPE)
    when Ok(_)  then 0_u32
    when Err(_) then 1_u32
  end
  win_report_scm_status(SERVICE_STOPPED, rc)
end

#[cfg(windows)]
pub def probe_helios_shm_driver -> Option[HeliosShmInfo]
  dev_c = to_nul_cstr(HELIOS_SHM_WIN_DEVICE_PATH)
  h = trusted(reason: "open \\\\.\\HeliosShm driver symlink via Win32 CreateFileA") do
    kernel32.win_create_file_a(dev_c.as_ptr, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, Ffi.null, OPEN_EXISTING, 0_u32, 0)
  end
  return None if h == -1 || h == 0
  defer do
    trusted(reason: "close opened \\\\.\\HeliosShm device handle") do
      _ = kernel32.win_close_handle(h)
    end
  end

  mut out_buf = Array[UInt8].with_capacity(24_u64)
  i = 0; while i < 24; out_buf.push!(0_u8); i += 1; end
  mut bytes_ret = Array[UInt32].with_capacity(1_u64)
  bytes_ret.push!(0_u32)
  ok = trusted(reason: "query 24-byte HeliosShmInfo via IOCTL_HELIOS_SHM_GET_INFO") do
    kernel32.win_device_io_control(h, IOCTL_HELIOS_SHM_GET_INFO, Ffi.null, 0_u32, out_buf.as_mut_ptr, 24_u32, bytes_ret.as_mut_ptr, Ffi.null)
  end
  return None if ok == 0_i32 || bytes_ret[0] < 24_u32
  info = HeliosShmInfo.from_le_bytes(out_buf.as_bytes) or return None
  if info.valid? then Some(info) else None end
end

#[cfg(not(windows))]
pub def probe_helios_shm_driver -> Option[HeliosShmInfo]
  None
end

#[cfg(windows)]
pub def map_helios_shm_driver -> Result[HeliosShmWinHandle, String]
  dev_c = to_nul_cstr(HELIOS_SHM_WIN_DEVICE_PATH)
  h = trusted(reason: "open \\\\.\\HeliosShm driver symlink via Win32 CreateFileA") do
    kernel32.win_create_file_a(dev_c.as_ptr, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, Ffi.null, OPEN_EXISTING, 0_u32, 0)
  end
  return Err("failed to open \\\\.\\HeliosShm") if h == -1 || h == 0

  mut resp_buf = Array[UInt8].with_capacity(24_u64)
  i = 0; while i < 24; resp_buf.push!(0_u8); i += 1; end
  mut bytes_ret = Array[UInt32].with_capacity(1_u64)
  bytes_ret.push!(0_u32)
  ok = trusted(reason: "map BAR2 via IOCTL_HELIOS_SHM_MAP into 24-byte HeliosShmMapResp") do
    kernel32.win_device_io_control(h, IOCTL_HELIOS_SHM_MAP, Ffi.null, 0_u32, resp_buf.as_mut_ptr, 24_u32, bytes_ret.as_mut_ptr, Ffi.null)
  end
  if ok == 0_i32 || bytes_ret[0] < 24_u32
    trusted(reason: "close \\\\.\\HeliosShm handle after failed IOCTL_HELIOS_SHM_MAP") do
      _ = kernel32.win_close_handle(h)
    end
    return Err("IOCTL_HELIOS_SHM_MAP failed")
  end
  mr = match HeliosShmMapResp.from_le_bytes(resp_buf.as_bytes)
    when Some(r) then r
    when None    then
      trusted(reason: "close handle on malformed map response") do _ = kernel32.win_close_handle(h) end
      return Err("short HeliosShmMapResp")
  end
  if !mr.valid?
    trusted(reason: "close handle on invalid HeliosShmMapResp") do _ = kernel32.win_close_handle(h) end
    return Err("invalid HeliosShmMapResp from helios_shm.sys")
  end
  Ok(HeliosShmWinHandle.new(
    device_handle: h,
    bar2_ptr: mr.ptr,
    bar2_size: mr.size,
    cache_mode: mr.cache_mode
  ))
end

#[cfg(not(windows))]
pub def map_helios_shm_driver -> Result[HeliosShmWinHandle, String]
  Err("helios_shm.sys driver IOCTL requires Windows target")
end

impl HeliosShmWinHandle
  #[cfg(windows)]
  pub def close!
    return if @device_handle == -1 || @device_handle == 0
    h = @device_handle
    @device_handle = -1
    mut bytes_ret = Array[UInt32].with_capacity(1_u64)
    bytes_ret.push!(0_u32)
    trusted(reason: "unmap BAR2 via IOCTL_HELIOS_SHM_UNMAP and close \\\\.\\HeliosShm handle") do
      _ = kernel32.win_device_io_control(h, IOCTL_HELIOS_SHM_UNMAP, Ffi.null, 0_u32, Ffi.null, 0_u32, bytes_ret.as_mut_ptr, Ffi.null)
      _ = kernel32.win_close_handle(h)
    end
  end

  #[cfg(not(windows))]
  pub def close!
    @device_handle = -1
  end
end

#[cfg(windows)]
def win_write_pipe_all(h_pipe: Int64, data: Bytes) -> Bool
  total = data.size
  mut off: Size = 0_u64
  mut written = Array[UInt32].with_capacity(1_u64)
  written.push!(0_u32)
  while off < total
    rem = (total - off).to_u32
    slice = data.slice(off, total)
    ok = trusted(reason: "write valid Bytes slice to connected Win32 Named Pipe") do
      kernel32.win_write_file(h_pipe, slice.as_ptr, rem, written.as_mut_ptr, Ffi.null)
    end
    return false if ok == 0_i32 || written[0] == 0_u32
    off += written[0].to_u64
  end
  trusted(reason: "flush connected Win32 Named Pipe buffers") do
    _ = kernel32.win_flush_file_buffers(h_pipe)
  end
  true
end

#[cfg(windows)]
def win_read_pipe_16(h_pipe: Int64, mut out: FixedArray[UInt8, 16]) -> Bool
  mut tmp = Array[UInt8].with_capacity(16_u64)
  i = 0; while i < 16; tmp.push!(0_u8); i += 1; end
  mut got: Size = 0_u64
  mut rd = Array[UInt32].with_capacity(1_u64)
  rd.push!(0_u32)
  while got < 16_u64
    rem = (16_u64 - got).to_u32
    ok = trusted(reason: "read exact 16-byte BrokerChunkReq from connected Win32 Named Pipe") do
      kernel32.win_read_file(h_pipe, Ffi.ptr_add(tmp.as_mut_ptr, got.to_i64), rem, rd.as_mut_ptr, Ffi.null)
    end
    return false if ok == 0_i32 || rd[0] == 0_u32
    got += rd[0].to_u64
  end
  k = 0
  while k < 16
    out[k] = tmp[k.to_size]
    k += 1
  end
  true
end

#[cfg(windows)]
def win_query_client_exe(h_pipe: Int64) -> Option[String]
  mut pid_box = Array[UInt32].with_capacity(1_u64)
  pid_box.push!(0_u32)
  ok = trusted(reason: "query Named Pipe client PID") do
    kernel32.win_get_pipe_client_pid(h_pipe, pid_box.as_mut_ptr)
  end
  return None if ok == 0_i32 || pid_box[0] == 0_u32
  hp = trusted(reason: "open client process with PROCESS_QUERY_LIMITED_INFORMATION") do
    kernel32.win_open_process(PROCESS_QUERY_LIMITED_INFORMATION, 0_i32, pid_box[0])
  end
  return None if hp == 0 || hp == -1
  defer do
    trusted(reason: "close queried process handle") do _ = kernel32.win_close_handle(hp) end
  end
  mut buf = Array[UInt8].with_capacity(512_u64)
  i = 0; while i < 512; buf.push!(0_u8); i += 1; end
  mut sz = Array[UInt32].with_capacity(1_u64)
  sz.push!(512_u32)
  nok = trusted(reason: "query full process image path into 512B buffer") do
    kernel32.win_query_proc_image_a(hp, 0_u32, buf.as_mut_ptr, sz.as_mut_ptr)
  end
  return None if nok == 0_i32 || sz[0] == 0_u32
  n = if sz[0].to_u64 < 512_u64 then sz[0].to_u64 else 512_u64 end
  mut full = String.with_capacity(n.to_i64)
  k: UInt64 = 0_u64
  while k < n
    b = buf[k.to_size]
    break if b == 0_u8
    full.push_byte!(b)
    k += 1_u64
  end
  pol.extract_exe_basename(full)
end

#[cfg(windows)]
def win_write_fixed_32(h_pipe: Int64, bytes: FixedArray[UInt8, 32]) -> Bool
  mut arr = Array[UInt8].with_capacity(32_u64)
  i = 0
  while i < 32
    arr.push!(bytes[i])
    i += 1
  end
  win_write_pipe_all(h_pipe, arr.as_bytes)
end

#[cfg(windows)]
def win_write_fixed_16(h_pipe: Int64, bytes: FixedArray[UInt8, 16]) -> Bool
  mut arr = Array[UInt8].with_capacity(16_u64)
  i = 0
  while i < 16
    arr.push!(bytes[i])
    i += 1
  end
  win_write_pipe_all(h_pipe, arr.as_bytes)
end

#[cfg(windows)]
def win_build_pipe_security_descriptor -> Ffi.RawPtr
  sddl_c = to_nul_cstr(PIPE_SDDL_ACL)
  mut sd_slot = Array[UInt64].with_capacity(1_u64)
  sd_slot.push!(0_u64)
  sd_ok = trusted(reason: "convert SDDL string into Win32 SECURITY_DESCRIPTOR") do
    advapi32.win_convert_sddl_a(sddl_c.as_ptr, SDDL_REVISION_1, sd_slot.as_mut_ptr, Ffi.null)
  end
  if sd_ok != 0_i32 && sd_slot[0] != 0_u64
    Ffi.ptr_add(Ffi.null, sd_slot[0].to_i64)
  else
    Ffi.null
  end
end

#[cfg(windows)]
def win_serve_connected_pipe_client!(
  h_pipe: Int64,
  shm_len: UInt64,
  mut mgr: lease.LeaseManager,
  overflow_pol: pol.OverflowPolicy
)
  # Route desktop UI shell processes to AF_VSOCK overflow
  routed_overflow = match win_query_client_exe(h_pipe)
    when Some(exe) then overflow_pol.should_overflow?(exe)
    when None      then false
  end
  if routed_overflow
    ov = proto.BrokerLeaseReply.overflow(shm_len)
    _ = win_write_fixed_32(h_pipe, ov.to_le_bytes)
    return
  end

  grant = mgr.acquire_ondemand!
  if win_write_fixed_32(h_pipe, grant.reply.to_le_bytes)
    if lid = grant.lease_id
      mut req_raw: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
      while win_read_pipe_16(h_pipe, mut req_raw)
        req = proto.BrokerChunkReq.from_le_bytes(req_raw)
        next if !req.valid_magic?
        resp = mgr.handle_chunk_request!(lid, req)
        break if !win_write_fixed_16(h_pipe, resp.to_le_bytes)
      end
      mgr.release!(lid)
    end
  else
    if lid = grant.lease_id
      mgr.release!(lid)
    end
  end
end

# Runs the Windows Named Pipe broker (`\\.\pipe\helios-shm-broker`), opening `\\.\HeliosShm`
# via `IOCTL_HELIOS_SHM_MAP`, serving 32B `BrokerLeaseReply` + 16B `BrokerChunkReq`/`Resp`
# RPCs, and enforcing `OverflowPolicy`.
#[cfg(windows)]
pub def run_windows_pipe_broker(pipe_name: StrView) -> Result[Unit, String]
  return Err("invalid Windows Named Pipe path: #{pipe_name}") if !is_valid_win_pipe_path?(pipe_name)

  mtx_c = to_nul_cstr(HELIOS_WIN_OWNER_MUTEX)
  h_mtx = trusted(reason: "acquire Global\\HeliosShmOwner exclusive broker mutex") do
    kernel32.win_create_mutex_a(Ffi.null, 1_i32, mtx_c.as_ptr)
  end
  return Err("CreateMutexA failed for Global\\HeliosShmOwner") if h_mtx == 0 || h_mtx == -1
  last_err = trusted(reason: "read Win32 GetLastError after CreateMutexA") do kernel32.win_get_last_error end
  if last_err == ERROR_ALREADY_EXISTS
    trusted(reason: "close duplicate mutex handle") do _ = kernel32.win_close_handle(h_mtx) end
    return Err("another Helios Windows broker already owns SHM")
  end
  defer do
    trusted(reason: "release Global\\HeliosShmOwner mutex handle") do _ = kernel32.win_close_handle(h_mtx) end
  end

  mut shm_handle_opt: Option[HeliosShmWinHandle] = match map_helios_shm_driver
    when Ok(h)  then Some(h)
    when Err(_) then None
  end
  shm_len: UInt64 = match shm_handle_opt
    when Some(h) then h.bar2_size
    when None    then MIN_HELIOS_SHM_BAR2_SIZE
  end
  defer do
    if sh_val = shm_handle_opt
      mut sh = sh_val
      sh.close!
    end
  end

  sd_ptr = win_build_pipe_security_descriptor
  defer do
    if !Ffi.null?(sd_ptr)
      trusted(reason: "free SECURITY_DESCRIPTOR allocated by ConvertStringSecurityDescriptorToSecurityDescriptorA") do
        _ = kernel32.win_local_free(sd_ptr)
      end
    end
  end

  sa = WinSecurityAttributes.new(
    n_length: Mem.size_of[WinSecurityAttributes]().to_u32,
    _pad0: 0_u32,
    lp_security_descriptor: sd_ptr,
    b_inherit_handle: 0_i32,
    _pad1: 0_u32
  )
  sa_ptr = if !Ffi.null?(sd_ptr) then Mem.addr_of(sa) else Ffi.null end
  pipe_c = to_nul_cstr(pipe_name)
  mut mgr = lease.LeaseManager.create_with_slab_size(12_u32, 4_u32, proto.SUB_SLAB_CHUNK_SIZE * 4_u64, shm_len)
  overflow_pol = pol.OverflowPolicy.load_default

  while trusted(reason: "check Win32 SCM stop flag") do Mem.volatile_read_u32(Mem.addr_of(G_WIN_STOP_REQUESTED)) end == 0_u32
    h_pipe = trusted(reason: "create Win32 Named Pipe server instance") do
      kernel32.win_create_named_pipe_a(
        pipe_c.as_ptr,
        PIPE_ACCESS_DUPLEX,
        PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
        PIPE_UNLIMITED_INSTANCES,
        4096_u32,
        4096_u32,
        0_u32,
        sa_ptr
      )
    end
    return Err("CreateNamedPipeA failed") if h_pipe == -1

    connected = trusted(reason: "wait for client on Win32 Named Pipe") do
      ok = kernel32.win_connect_named_pipe(h_pipe, Ffi.null)
      ok != 0_i32 || kernel32.win_get_last_error == ERROR_PIPE_CONNECTED
    end
    stop_now = trusted(reason: "check Win32 stop flag after ConnectNamedPipe") do
      Mem.volatile_read_u32(Mem.addr_of(G_WIN_STOP_REQUESTED)) != 0_u32
    end
    if !connected || stop_now
      trusted(reason: "close unused Named Pipe handle") do _ = kernel32.win_close_handle(h_pipe) end
      break if stop_now
      next
    end

    win_serve_connected_pipe_client!(h_pipe, shm_len, mut mgr, overflow_pol)
    trusted(reason: "disconnect and close Named Pipe client handle") do
      _ = kernel32.win_disconnect_named_pipe(h_pipe)
      _ = kernel32.win_close_handle(h_pipe)
    end
  end
  Ok(Unit)
end

#[cfg(not(windows))]
pub def run_windows_pipe_broker(pipe_name: StrView) -> Result[Unit, String]
  return Err("invalid Windows Named Pipe path: #{pipe_name}") if !is_valid_win_pipe_path?(pipe_name)
  Err("Windows Named Pipe broker requires Windows target")
end

# Starts as a Windows SCM Service (`HeliosGuestAgent`) when launched by SCM, or falls back
# transparently to foreground console mode when invoked manually (`ERROR_FAILED_SERVICE_CONTROLLER_CONNECT`).
#[cfg(windows)]
pub def run_service_or_console(pipe_name: StrView) -> Result[Unit, String]
  return Err("invalid Windows Named Pipe path: #{pipe_name}") if !is_valid_win_pipe_path?(pipe_name)
  svc_c = to_nul_cstr(HELIOS_WIN_SERVICE_NAME)
  mut table = Array[WinServiceTableEntryA].with_capacity(2_u64)
  table.push!(WinServiceTableEntryA.new(
    lp_service_name: svc_c.as_ptr,
    lp_service_proc: Ffi.ptr_add(win_scm_service_main, 0)
  ))
  table.push!(WinServiceTableEntryA.new(
    lp_service_name: Ffi.null,
    lp_service_proc: Ffi.null
  ))
  ok = trusted(reason: "dispatch Win32 SCM service table via StartServiceCtrlDispatcherA") do
    advapi32.win_start_service_ctrl_dispatcher_a(table.as_ptr)
  end
  return Ok(Unit) if ok != 0_i32
  err = trusted(reason: "read GetLastError after StartServiceCtrlDispatcherA") do
    kernel32.win_get_last_error
  end
  if err == ERROR_FAILED_SERVICE_CONTROLLER_CONNECT
    run_windows_pipe_broker(pipe_name)
  else
    Err("StartServiceCtrlDispatcherA failed with error #{err}")
  end
end

#[cfg(not(windows))]
pub def run_service_or_console(pipe_name: StrView) -> Result[Unit, String]
  return Err("invalid Windows Named Pipe path: #{pipe_name}") if !is_valid_win_pipe_path?(pipe_name)
  Err("Windows SCM service entry requires Windows target")
end

# Helios Host — Configuration, Sandbox Mode, Multi-Vendor GPU Classification & CLI/Env Parsing
# Owns:    HostConfig defaults/env/CLI parsing, SandboxMode, GpuVendor, verified VM-ID & SHM/queue clamping contracts
# Flow:    main -> config.HostConfig.from_env_and_args -> control_api / transport / session
# Failure: malformed numeric env/CLI flags fall back safely to clamped defaults; invalid vm_id rejected before path join
# Debug:   HELIOS_DEBUG=rpc,shm,gpu,wsi controls runtime tracing; --help prints CLI options

module HeliosHostConfig

import std.os as os
import std.io.path as path

# ============================================================================
# 1. Constants & Bounds (Parity with Rust `helios-host/src/main.rs` & `control_api.rs`)
# ============================================================================

pub const DEFAULT_TCP_BIND: StrView = "0.0.0.0:9456"
pub const DEFAULT_VSOCK_PORT: UInt32 = 9455_u32
pub const DEFAULT_CONTROL_BIND: StrView = "127.0.0.1:9454"
pub const DEFAULT_PRESENT_SOCK: StrView = "/run/helios/present.sock"
pub const DEFAULT_SHM_DIR: StrView = "/dev/shm/helios"
pub const DEFAULT_CACHE_DIR: StrView = "/var/cache/helios"
pub const DEFAULT_VM_ID: StrView = "default-vm"

pub const MIN_SHM_SIZE_MIB: UInt64 = 64_u64
pub const MAX_SHM_SIZE_MIB: UInt64 = 4096_u64
pub const DEFAULT_SHM_SIZE_MIB: UInt64 = 256_u64

pub const MIN_QUEUE_COUNT: UInt32 = 1_u32
pub const MAX_QUEUE_COUNT: UInt32 = 32_u32
pub const DEFAULT_QUEUE_COUNT: UInt32 = 16_u32

pub const DEFAULT_VRAM_HARD_MIB: UInt64 = 4096_u64
pub const DEFAULT_VRAM_SOFT_MIB: UInt64 = 3072_u64
pub const MAX_VM_ID_LEN: UInt64 = 64_u64

pub const VENDOR_ID_AMD: UInt32 = 0x1002_u32
pub const VENDOR_ID_NVIDIA: UInt32 = 0x10DE_u32
pub const VENDOR_ID_INTEL: UInt32 = 0x8086_u32
pub const VENDOR_ID_MESA_CPU: UInt32 = 0x10005_u32

# ============================================================================
# 2. Formally Verified Configuration Kernels
# ============================================================================

pub verified total def clamp_shm_size_mib(mib: UInt64) -> res: UInt64
  ensures res >= 64_u64 && res <= 4096_u64
  ensures (mib >= 64_u64 && mib <= 4096_u64 ==> res == mib)
  ensures (mib < 64_u64 ==> res == 64_u64)
  ensures (mib > 4096_u64 ==> res == 4096_u64)

  if mib < MIN_SHM_SIZE_MIB
    MIN_SHM_SIZE_MIB
  elsif mib > MAX_SHM_SIZE_MIB
    MAX_SHM_SIZE_MIB
  else
    mib
  end
end

pub verified total def clamp_queue_count(q: UInt32) -> res: UInt32
  ensures res >= 1_u32 && res <= 32_u32
  ensures (q >= 1_u32 && q <= 32_u32 ==> res == q)
  ensures (q < 1_u32 ==> res == 1_u32)
  ensures (q > 32_u32 ==> res == 32_u32)

  if q < MIN_QUEUE_COUNT
    MIN_QUEUE_COUNT
  elsif q > MAX_QUEUE_COUNT
    MAX_QUEUE_COUNT
  else
    q
  end
end

pub verified total def shm_mib_to_bytes(mib: UInt64) -> res: UInt64
  requires mib >= 64_u64 && mib <= 4096_u64
  ensures  res >= 67108864_u64 && res <= 4294967296_u64
  ensures  res == mib * 1048576_u64
  ensures  (res % 4096_u64) == 0_u64

  mib * 1048576_u64
end

pub verified total def vm_id_byte_allowed?(b: UInt8) -> res: Bool
  ensures res == ((b >= 48_u8 && b <= 57_u8) || (b >= 65_u8 && b <= 90_u8) || (b >= 97_u8 && b <= 122_u8) || b == 45_u8 || b == 95_u8 || b == 46_u8)

  (b >= 48_u8 && b <= 57_u8) || (b >= 65_u8 && b <= 90_u8) || (b >= 97_u8 && b <= 122_u8) || b == 45_u8 || b == 95_u8 || b == 46_u8
end

pub verified total def vm_id_len_valid?(len: UInt64) -> res: Bool
  ensures res == (len >= 1_u64 && len <= 64_u64)

  len >= 1_u64 && len <= MAX_VM_ID_LEN
end

# Verified BDA policy: bufferDeviceAddress is forbidden only in multi-tenant in-process mode.
pub verified total def bda_policy_allowed?(is_process_per_vm: Bool, multi_tenant: Bool) -> res: Bool
  ensures (is_process_per_vm ==> res == true)
  ensures (!multi_tenant ==> res == true)
  ensures ((!is_process_per_vm && multi_tenant) ==> res == false)

  if is_process_per_vm
    true
  else
    !multi_tenant
  end
end

pub verified total def vendor_code_from_pci(vendor_id: UInt32) -> res: UInt8
  ensures res <= 4_u8
  ensures (vendor_id == 0x10DE_u32 ==> res == 1_u8)
  ensures (vendor_id == 0x1002_u32 ==> res == 2_u8)
  ensures (vendor_id == 0x8086_u32 ==> res == 3_u8)
  ensures (vendor_id == 0x10005_u32 ==> res == 4_u8)

  if vendor_id == VENDOR_ID_NVIDIA
    1_u8
  elsif vendor_id == VENDOR_ID_AMD
    2_u8
  elsif vendor_id == VENDOR_ID_INTEL
    3_u8
  elsif vendor_id == VENDOR_ID_MESA_CPU
    4_u8
  else
    0_u8
  end
end

# Formally verified VM ID byte-array validator (`1..=64` allowed ASCII bytes, `forall` proof).
pub verified total def vm_id_bytes_valid?(buf: FixedArray[UInt8, 64], len: Size) -> res: Bool
  requires len <= 64_u64
  ensures  res == (len >= 1_u64 && (forall k in 0_u64...len: vm_id_byte_allowed?(buf[k])))

  return false if len == 0_u64
  mut i: Size = 0_u64
  while i < len
    invariant i <= len
    invariant forall k in 0_u64...i: vm_id_byte_allowed?(buf[k])
    decreases len - i

    if !vm_id_byte_allowed?(buf[i])
      return false
    end
    i += 1_u64
  end
  true
end

# ============================================================================
# 3. Enums & Runtime Structs
# ============================================================================

pub enum SandboxMode = InProcess | ProcessPerVm

pub enum GpuVendor = Other | Nvidia | Amd | Intel | Cpu

pub def sandbox_mode_parse(s: StrView) -> SandboxMode
  if s == "process-per-vm" || s == "process_per_vm" || s == "worker"
    SandboxMode::ProcessPerVm
  else
    SandboxMode::InProcess
  end
end

pub def sandbox_mode_name(mode: SandboxMode) -> StrView
  match mode
    when SandboxMode::InProcess then "in-process"
    when SandboxMode::ProcessPerVm then "process-per-vm"
  end
end

pub def sandbox_mode_is_process?(mode: SandboxMode) -> Bool
  match mode
    when SandboxMode::ProcessPerVm then true
    when SandboxMode::InProcess then false
  end
end

pub def gpu_vendor_from_id(vendor_id: UInt32) -> GpuVendor
  code = vendor_code_from_pci(vendor_id)
  match code
    when 1_u8 then GpuVendor::Nvidia
    when 2_u8 then GpuVendor::Amd
    when 3_u8 then GpuVendor::Intel
    when 4_u8 then GpuVendor::Cpu
    when _    then GpuVendor::Other
  end
end

pub def gpu_vendor_name(v: GpuVendor) -> StrView
  match v
    when GpuVendor::Nvidia then "Nvidia"
    when GpuVendor::Amd    then "Amd"
    when GpuVendor::Intel  then "Intel"
    when GpuVendor::Cpu    then "Cpu"
    when GpuVendor::Other  then "Other"
  end
end

pub def is_valid_shm_path?(p: StrView) -> Bool
  n = p.size
  return false if n < 2 || n > 255
  # Must be an absolute POSIX path without NUL bytes or ".." traversal components
  return false if p.byte_at(0) != 47_u8
  for i in 0...n
    b = p.byte_at(i)
    return false if b == 0_u8
    if b == 46_u8 && (i + 1) < n && p.byte_at(i + 1) == 46_u8
      return false
    end
  end
  true
end

pub def is_valid_vm_id?(id: StrView) -> Bool
  len = id.size.to_u64
  return false if !vm_id_len_valid?(len)
  return false if id == "." || id == ".."
  # Reject path traversal substrings ("..") as in Rust control_api.rs
  n = id.size
  for i in 0...n
    b = id.byte_at(i)
    return false if !vm_id_byte_allowed?(b)
    if b == 46_u8 && (i + 1) < n && id.byte_at(i + 1) == 46_u8
      return false
    end
  end
  true
end

pub struct HostPort
  host: String
  port: Int64
end

pub def parse_host_port(bind: StrView) -> Option[HostPort]
  n = bind.size
  return None if n < 3
  # Find last ':' so IPv6 bracketed hosts work cleanly
  mut colon: Int64 = -1
  mut i: Int64 = n - 1
  while i >= 0
    if bind.byte_at(i) == 58_u8
      colon = i
      break
    end
    i -= 1
  end
  return None if colon <= 0 || colon + 1 >= n
  mut host_sv = bind.slice(0, colon)
  if host_sv.size >= 2 && host_sv.byte_at(0) == 91_u8 && host_sv.byte_at(host_sv.size - 1) == 93_u8
    host_sv = host_sv.slice(1, host_sv.size - 1)
  end
  port_sv = bind.slice(colon + 1, n)
  mut port: Int64 = 0
  for j in 0...port_sv.size
    ch = port_sv.byte_at(j)
    return None if ch < 48_u8 || ch > 57_u8
    port = port * 10 + (ch - 48_u8).to_i64
    return None if port > 65535
  end
  return None if port < 0 || port > 65535
  Some(HostPort.new(host: host_sv.to_string, port: port))
end

pub def parse_u64_decimal(s: StrView) -> Option[UInt64]
  n = s.size
  return None if n == 0 || n > 20
  mut acc: UInt64 = 0_u64
  for i in 0...n
    b = s.byte_at(i)
    return None if b < 48_u8 || b > 57_u8
    d = (b - 48_u8).to_u64
    return None if acc > (UInt64::MAX - d) / 10_u64
    acc = acc * 10_u64 + d
  end
  Some(acc)
end

def env_truthy?(s: StrView) -> Bool
  s == "1" || s == "true" || s == "yes"
end

def env_is_none?(s: StrView) -> Bool
  s.empty? || s == "none" || s == "off"
end

pub struct HostConfig
  tcp_bind: String
  vsock_port: UInt32
  control_bind: String
  auth_secret: String
  control_secret: String
  sandbox_mode: SandboxMode
  multi_tenant: Bool
  gpu_index: Option[UInt32]
  present_sock: Option[String]
  shm_dir: String
  cache_dir: Option[String]
  shm_path: Option[String]
  vm_id: String
  shm_size_mib: UInt64
  queue_count: UInt32
  vram_hard_mib: UInt64
  vram_soft_mib: UInt64
  worker_vm_id: Option[String]
  probe_only: Bool
  show_help: Bool
end

def clone_opt_string(opt: Option[String]) -> Option[String]
  match opt
    when Some(s) then Some(s.clone)
    when None    then None
  end
end

impl Clone for HostConfig
  def clone -> HostConfig
    HostConfig.new(
      tcp_bind: @tcp_bind.clone,
      vsock_port: @vsock_port,
      control_bind: @control_bind.clone,
      auth_secret: @auth_secret.clone,
      control_secret: @control_secret.clone,
      sandbox_mode: @sandbox_mode,
      multi_tenant: @multi_tenant,
      gpu_index: @gpu_index,
      present_sock: clone_opt_string(@present_sock),
      shm_dir: @shm_dir.clone,
      cache_dir: clone_opt_string(@cache_dir),
      shm_path: clone_opt_string(@shm_path),
      vm_id: @vm_id.clone,
      shm_size_mib: @shm_size_mib,
      queue_count: @queue_count,
      vram_hard_mib: @vram_hard_mib,
      vram_soft_mib: @vram_soft_mib,
      worker_vm_id: clone_opt_string(@worker_vm_id),
      probe_only: @probe_only,
      show_help: @show_help
    )
  end
end

impl HostConfig
  pub def defaults -> HostConfig
    HostConfig.new(
      tcp_bind: DEFAULT_TCP_BIND.to_string,
      vsock_port: DEFAULT_VSOCK_PORT,
      control_bind: DEFAULT_CONTROL_BIND.to_string,
      auth_secret: "",
      control_secret: "",
      sandbox_mode: SandboxMode::InProcess,
      multi_tenant: false,
      gpu_index: None,
      present_sock: Some(DEFAULT_PRESENT_SOCK.to_string),
      shm_dir: DEFAULT_SHM_DIR.to_string,
      cache_dir: Some(DEFAULT_CACHE_DIR.to_string),
      shm_path: None,
      vm_id: DEFAULT_VM_ID.to_string,
      shm_size_mib: DEFAULT_SHM_SIZE_MIB,
      queue_count: DEFAULT_QUEUE_COUNT,
      vram_hard_mib: DEFAULT_VRAM_HARD_MIB,
      vram_soft_mib: DEFAULT_VRAM_SOFT_MIB,
      worker_vm_id: None,
      probe_only: false,
      show_help: false
    )
  end

  def apply_env_overrides!(mut cfg: HostConfig)
    if os.env_has?("HELIOS_TCP_BIND") then cfg.tcp_bind = os.env_or("HELIOS_TCP_BIND", DEFAULT_TCP_BIND) end
    if os.env_has?("HELIOS_VSOCK_PORT")
      match parse_u64_decimal(os.env_or("HELIOS_VSOCK_PORT", ""))
        when Some(p)
          if p <= 4294967295_u64 then cfg.vsock_port = p.to_u32 end
        when None then ()
      end
    end
    if os.env_has?("HELIOS_CONTROL_BIND") then cfg.control_bind = os.env_or("HELIOS_CONTROL_BIND", DEFAULT_CONTROL_BIND) end
    if os.env_has?("HELIOS_AUTH_SECRET") then cfg.auth_secret = os.env_or("HELIOS_AUTH_SECRET", "") end
    if os.env_has?("HELIOS_SECRET")
      cfg.control_secret = os.env_or("HELIOS_SECRET", "")
    elsif cfg.auth_secret.size > 0
      cfg.control_secret = cfg.auth_secret.clone
    end
    if os.env_has?("HELIOS_SANDBOX_MODE") then cfg.sandbox_mode = sandbox_mode_parse(os.env_or("HELIOS_SANDBOX_MODE", "")) end
    if os.env_has?("HELIOS_MULTI_TENANT") then cfg.multi_tenant = env_truthy?(os.env_or("HELIOS_MULTI_TENANT", "")) end
    if os.env_has?("HELIOS_GPU_INDEX")
      match parse_u64_decimal(os.env_or("HELIOS_GPU_INDEX", ""))
        when Some(idx)
          if idx <= 64_u64 then cfg.gpu_index = Some(idx.to_u32) end
        when None then ()
      end
    end
    if os.env_has?("HELIOS_PRESENT_SOCK")
      ps_env = os.env_or("HELIOS_PRESENT_SOCK", "")
      cfg.present_sock = if env_is_none?(ps_env) then None else Some(ps_env) end
    end
    if os.env_has?("HELIOS_SHM_DIR")
      sd = os.env_or("HELIOS_SHM_DIR", "")
      if !sd.empty? then cfg.shm_dir = sd end
    end
    if os.env_has?("HELIOS_PIPELINE_CACHE_DIR")
      cd = os.env_or("HELIOS_PIPELINE_CACHE_DIR", "")
      cfg.cache_dir = if env_is_none?(cd) then None else Some(cd) end
    end
  end

  def apply_cli_args!(mut cfg: HostConfig, args: Array[String])
    mut i: Int64 = 0
    n = args.size.to_i64
    while i < n
      arg = args[i]
      if arg == "--help" || arg == "-h" then cfg.show_help = true
      elsif arg == "--probe-gpus" || arg == "--self-test" then cfg.probe_only = true
      elsif arg == "--multi-tenant" then cfg.multi_tenant = true
      elsif (i + 1) < n
        if arg == "--tcp-bind"
          i += 1
          cfg.tcp_bind = args[i].clone
        elsif arg == "--control-bind"
          i += 1
          cfg.control_bind = args[i].clone
        elsif arg == "--sandbox-mode"
          i += 1
          cfg.sandbox_mode = sandbox_mode_parse(args[i])
        elsif arg == "--shm-path"
          i += 1
          cfg.shm_path = Some(args[i].clone)
        elsif arg == "--vm-id"
          i += 1
          cfg.vm_id = args[i].clone
        elsif arg == "--worker-vm"
          i += 1
          cfg.worker_vm_id = Some(args[i].clone)
        elsif arg == "--shm-size-mib"
          i += 1
          match parse_u64_decimal(args[i])
            when Some(num_mib) then cfg.shm_size_mib = clamp_shm_size_mib(num_mib)
            when None then ()
          end
        elsif arg == "--queues"
          i += 1
          match parse_u64_decimal(args[i])
            when Some(num_q)
              if num_q <= 4294967295_u64 then cfg.queue_count = clamp_queue_count(num_q.to_u32) end
            when None then ()
          end
        elsif arg == "--gpu-index"
          i += 1
          match parse_u64_decimal(args[i])
            when Some(num_gpu)
              if num_gpu <= 64_u64 then cfg.gpu_index = Some(num_gpu.to_u32) end
            when None then ()
          end
        elsif arg == "--vram-hard-mib"
          i += 1
          match parse_u64_decimal(args[i])
            when Some(num_hard) then cfg.vram_hard_mib = num_hard
            when None then ()
          end
        elsif arg == "--vram-soft-mib"
          i += 1
          match parse_u64_decimal(args[i])
            when Some(num_soft) then cfg.vram_soft_mib = num_soft
            when None then ()
          end
        elsif arg == "--present-sock"
          i += 1
          ps = args[i].clone
          cfg.present_sock = if ps == "none" || ps.empty? then None else Some(ps) end
        end
      end
      i += 1
    end
  end

  pub def from_env_and_args(args: Array[String]) -> HostConfig
    mut cfg = HostConfig.defaults
    apply_env_overrides!(mut cfg)
    apply_cli_args!(mut cfg, args)
    cfg.shm_size_mib = clamp_shm_size_mib(cfg.shm_size_mib)
    cfg.queue_count = clamp_queue_count(cfg.queue_count)
    cfg
  end

  pub def bda_allowed? -> Bool
    bda_policy_allowed?(sandbox_mode_is_process?(@sandbox_mode), @multi_tenant)
  end

  pub def shm_file_for_vm(vm_id: StrView) -> String
    path.join(@shm_dir, "helios-#{vm_id}.shm")
  end
end

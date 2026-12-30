# Helios Host — Phase 2 Zero-PII Diagnostics, Atomic Daemon-Meta Heartbeat & Bounded Debug Trace Ring
# Owns:    /run/helios/daemon-meta.json heartbeat, VmDebugTraceTable (256-entry ring + TTL), /v1/diag/{gpu-caps,active-probe}
# Flow:    main -> daemon-meta heartbeat; control_api -> diag_probe.{VmDebugTraceTable, render_diag_gpu_caps_json, run_active_probe_json!}
# Failure: unreadable /proc or unwritable /run returns safe defaults / false without crashing; active-probe never touches live VMs
# Debug:   strictly Zero-PII allowlisted JSON only (no hostnames, no VM names, no GPU UUIDs, no PCI BDFs)

module HeliosHostDiagProbe

import std.data.json as json
import std.io.fs as fs
import std.os.time as time
import config as cfg
import cache as cache
import gpu_backend as gpu
import vram_ledger as ledger

pub const DAEMON_META_DEFAULT_PATH: StrView = "/run/helios/daemon-meta.json"
pub const HELIOS_DAEMON_VERSION: StrView = "0.3.0-dm"
pub const HELIOS_PROTO_VERSION: UInt32 = 1_u32
pub const DIAG_TRACE_MIN_TTL_SEC: UInt32 = 60_u32
pub const DIAG_TRACE_MAX_TTL_SEC: UInt32 = 7200_u32
pub const DIAG_TRACE_DEFAULT_TTL_SEC: UInt32 = 1800_u32
pub const DIAG_TRACE_RING_CAP: UInt32 = 256_u32
pub const DIAG_EPHEMERAL_VM_ID: StrView = "__diag_ephemeral__"

const POSIX_AF_VSOCK: Int32 = 40_i32
const POSIX_SOCK_STREAM: Int32 = 1_i32
const POSIX_SOCK_CLOEXEC: Int32 = 524288_i32

extern_spec("libc")
  def diag_c_socket(domain: Int32, sock_type: Int32, protocol: Int32) -> Int32 as "socket"
  def diag_c_close(fd: Int32) -> Int32 as "close"
end

# ============================================================================
# 1. Formally Verified Pure Helpers (Locked in `specs.lock`)
# ============================================================================

pub verified total def clamp_debug_trace_ttl_sec(raw_sec: UInt32) -> res: UInt32
  ensures res >= 60_u32 && res <= 7200_u32
  ensures (raw_sec == 0_u32 ==> res == 1800_u32)
  ensures (raw_sec > 0_u32 && raw_sec < 60_u32 ==> res == 60_u32)
  ensures (raw_sec > 7200_u32 ==> res == 7200_u32)
  ensures (raw_sec >= 60_u32 && raw_sec <= 7200_u32 ==> res == raw_sec)

  if raw_sec == 0_u32
    DIAG_TRACE_DEFAULT_TTL_SEC
  elsif raw_sec < DIAG_TRACE_MIN_TTL_SEC
    DIAG_TRACE_MIN_TTL_SEC
  elsif raw_sec > DIAG_TRACE_MAX_TTL_SEC
    DIAG_TRACE_MAX_TTL_SEC
  else
    raw_sec
  end
end

pub verified total def diag_trace_ring_capacity -> res: UInt32
  ensures res == 256_u32

  DIAG_TRACE_RING_CAP
end

pub verified total def diag_meta_age_fresh?(now_unix: UInt64, ts_unix: UInt64, max_age_s: UInt64) -> res: Bool
  ensures (ts_unix > now_unix ==> res == false)
  ensures (ts_unix <= now_unix ==> res == ((now_unix - ts_unix) <= max_age_s))

  ts_unix <= now_unix && (now_unix - ts_unix) <= max_age_s
end

# ============================================================================
# 2. Procfs Namespace, FD Count, Seccomp & AF_VSOCK Probing (Zero-PII)
# ============================================================================

# Parses Linux `/proc/self/ns/{net,pid}` symlink target `"net:[4026531992]"` -> `4026531992`.
pub def parse_proc_ns_inode(link_target: StrView) -> UInt64
  mut lb: Int64 = -1
  mut rb: Int64 = -1
  for i in 0...link_target.size
    b = link_target.byte_at(i)
    if b == 91_u8 && lb < 0
      lb = i
    elsif b == 93_u8 && lb >= 0
      rb = i
      break
    end
  end
  return 0_u64 if lb < 0 || rb <= lb + 1
  match cfg.parse_u64_decimal(link_target.slice(lb + 1, rb))
    when Some(v) then v
    when None    then 0_u64
  end
end

pub def read_proc_ns_inode(path: StrView) -> UInt64
  match fs.read_link(path)
    when Ok(target) then parse_proc_ns_inode(target)
    when Err(_)     then 0_u64
  end
end

pub def count_open_fds -> UInt64
  match fs.read_dir("/proc/self/fd")
    when Ok(entries) then entries.size.to_u64
    when Err(_)      then 0_u64
  end
end

# Parses `"Seccomp:\t2"` from `/proc/self/status` text -> `0 | 1 | 2`.
pub def parse_seccomp_mode(proc_status: StrView) -> UInt32
  mut pos: Int64 = 0
  n = proc_status.size
  while pos < n
    mut nl = pos
    while nl < n && proc_status.byte_at(nl) != 10_u8
      nl += 1
    end
    line = proc_status.slice(pos, nl)
    if line.size >= 8 && line.slice(0, 8) == "Seccomp:"
      mut s: Int64 = 8
      while s < line.size && (line.byte_at(s) == 32_u8 || line.byte_at(s) == 9_u8)
        s += 1
      end
      mut e = s
      while e < line.size && line.byte_at(e) >= 48_u8 && line.byte_at(e) <= 57_u8
        e += 1
      end
      if e > s
        match cfg.parse_u64_decimal(line.slice(s, e))
          when Some(v)
            val = if v <= 2_u64 then v.to_u32 else 0_u32 end
            return val
          when None then return 0_u32
        end
      end
    end
    pos = nl + 1
  end
  0_u32
end

pub def read_seccomp_mode -> UInt32
  match fs.read_string("/proc/self/status")
    when Ok(txt) then parse_seccomp_mode(txt)
    when Err(_)  then 0_u32
  end
end

pub def probe_af_vsock_available? -> Bool
  fd = trusted(reason: "non-destructive AF_VSOCK socket availability probe (closed immediately)") do
    libc.diag_c_socket(POSIX_AF_VSOCK, POSIX_SOCK_STREAM | POSIX_SOCK_CLOEXEC, 0_i32)
  end
  if fd >= 0_i32
    trusted(reason: "closing AF_VSOCK probe fd") do
      _ = libc.diag_c_close(fd)
    end
    return true
  end
  false
end

def parent_dir(path: StrView) -> StrView
  mut last_slash: Int64 = -1
  for i in 0...path.size
    if path.byte_at(i) == 47_u8
      last_slash = i
    end
  end
  if last_slash <= 0 then "" else path.slice(0, last_slash) end
end

# ============================================================================
# 3. Atomic `/run/helios/daemon-meta.json` Heartbeat (Zero-PII)
# ============================================================================

pub def write_daemon_meta_json!(
  path: StrView,
  proto_ver: UInt32,
  version: StrView,
  gpu_count: UInt64,
  vm_count: UInt64
) -> Bool
  return false if path.empty?
  pdir = parent_dir(path)
  if !pdir.empty?
    _ = fs.mkdir_all(pdir, 0o755_i32)
  end
  netns_ino = read_proc_ns_inode("/proc/self/ns/net")
  pidns_ino = read_proc_ns_inode("/proc/self/ns/pid")
  fds = count_open_fds
  now_s = time.now_secs
  ts_u64 = if now_s > 0 then now_s.to_u64 else 0_u64 end

  mut jb = json.JsonBuilder.object
  jb.kv_str!("daemon", "helios-host")
  jb.kv_i64!("proto_ver", proto_ver.to_i64)
  jb.kv_str!("version", version)
  jb.kv_i64!("netns_inode", netns_ino.to_i64)
  jb.kv_i64!("pidns_inode", pidns_ino.to_i64)
  jb.kv_i64!("fd_count", fds.to_i64)
  jb.kv_i64!("gpus", gpu_count.to_i64)
  jb.kv_i64!("vms", vm_count.to_i64)
  jb.kv_i64!("ts_unix", ts_u64.to_i64)
  payload = jb.finish_object!

  tmp_path = "#{path}.tmp"
  match fs.write_string(tmp_path, payload)
    when Err(_) then return false
    when Ok(_)  then ()
  end
  match fs.rename(tmp_path, path)
    when Ok(_)  then true
    when Err(_)
      _ = fs.remove_file(tmp_path)
      false
  end
end

# ============================================================================
# 4. Bounded Per-VM Debug Trace Ring (256 entries max, TTL auto-expiry, Zero-PII)
# ============================================================================

pub struct DebugTraceEntry
  ts_ms: UInt64
  opcode: UInt16
  code: Int32
  counter: UInt64
end

pub struct VmDebugTraceState
  vm_id: String
  enabled: Bool
  ttl_sec: UInt32
  expires_mono_ms: UInt64
  next_idx: UInt32
  entries: Array[DebugTraceEntry]
end

pub struct DebugTraceToggleResult
  enabled: Bool
  ttl_sec: UInt32
  remaining_sec: UInt64
  entries_count: UInt32
end

pub struct VmDebugTraceTable
  slots: Array[VmDebugTraceState]
end

def push_bounded_entry!(mut st: VmDebugTraceState, entry: DebugTraceEntry)
  cap = diag_trace_ring_capacity.to_u64
  if st.entries.size.to_u64 < cap
    st.entries.push!(entry)
  else
    pos = (st.next_idx.to_u64 % cap).to_i64
    st.entries[pos] = entry
  end
  st.next_idx = (st.next_idx + 1_u32) % diag_trace_ring_capacity
end

def expire_slot_if_due!(mut st: VmDebugTraceState, now_mono_ms: UInt64)
  if st.enabled && now_mono_ms >= st.expires_mono_ms
    st.enabled = false
    st.ttl_sec = 0_u32
    st.expires_mono_ms = 0_u64
    st.next_idx = 0_u32
    st.entries = Array[DebugTraceEntry].new
  end
end

def remaining_secs_for(st: VmDebugTraceState, now_mono_ms: UInt64) -> UInt64
  if !st.enabled || now_mono_ms >= st.expires_mono_ms
    0_u64
  else
    (st.expires_mono_ms - now_mono_ms + 999_u64) / 1000_u64
  end
end

impl VmDebugTraceTable
  pub def create -> VmDebugTraceTable
    VmDebugTraceTable.new(slots: Array[VmDebugTraceState].new)
  end

  def find_slot(vm_id: StrView) -> Option[UInt64]
    for i in 0_u64...@slots.size.to_u64
      if @slots[i].vm_id == vm_id
        return Some(i)
      end
    end
    None
  end

  pub def set_trace!(vm_id: StrView, enabled: Bool, raw_ttl_sec: UInt32, now_mono_ms: UInt64) -> DebugTraceToggleResult
    eff_ttl = if enabled then clamp_debug_trace_ttl_sec(raw_ttl_sec) else 0_u32 end
    exp_ms = if enabled then now_mono_ms + eff_ttl.to_u64 * 1000_u64 else 0_u64 end
    idx = match find_slot(vm_id)
      when Some(i) then i
      when None
        @slots.push!(VmDebugTraceState.new(
          vm_id: vm_id.to_string, enabled: false, ttl_sec: 0_u32,
          expires_mono_ms: 0_u64, next_idx: 0_u32, entries: Array[DebugTraceEntry].new
        ))
        @slots.size.to_u64 - 1_u64
    end
    if enabled
      @slots[idx].enabled = true
      @slots[idx].ttl_sec = eff_ttl
      @slots[idx].expires_mono_ms = exp_ms
      push_bounded_entry!(mut @slots[idx], DebugTraceEntry.new(
        ts_ms: now_mono_ms, opcode: 0x0001_u16, code: 0_i32, counter: eff_ttl.to_u64
      ))
    else
      @slots[idx].enabled = false
      @slots[idx].ttl_sec = 0_u32
      @slots[idx].expires_mono_ms = 0_u64
      @slots[idx].next_idx = 0_u32
      @slots[idx].entries = Array[DebugTraceEntry].new
    end
    DebugTraceToggleResult.new(
      enabled: @slots[idx].enabled,
      ttl_sec: @slots[idx].ttl_sec,
      remaining_sec: remaining_secs_for(@slots[idx], now_mono_ms),
      entries_count: @slots[idx].entries.size.to_u32
    )
  end

  pub def record_event!(vm_id: StrView, opcode: UInt16, code: Int32, counter: UInt64, now_mono_ms: UInt64)
    idx = match find_slot(vm_id)
      when Some(i) then i
      when None    then return ()
    end
    expire_slot_if_due!(mut @slots[idx], now_mono_ms)
    return if !@slots[idx].enabled
    push_bounded_entry!(mut @slots[idx], DebugTraceEntry.new(
      ts_ms: now_mono_ms, opcode: opcode, code: code, counter: counter
    ))
  end

  pub def remove_vm!(vm_id: StrView)
    match find_slot(vm_id)
      when None then ()
      when Some(idx)
        last = @slots.size.to_u64 - 1_u64
        if idx != last
          mut moved = Array[DebugTraceEntry].new
          for ei in 0_u64...@slots[last].entries.size.to_u64
            moved.push!(@slots[last].entries[ei])
          end
          @slots[idx] = VmDebugTraceState.new(
            vm_id: @slots[last].vm_id.clone,
            enabled: @slots[last].enabled,
            ttl_sec: @slots[last].ttl_sec,
            expires_mono_ms: @slots[last].expires_mono_ms,
            next_idx: @slots[last].next_idx,
            entries: take moved
          )
        end
        _ = @slots.pop!
    end
  end

  pub def render_trace_get_json!(vm_id: StrView, now_mono_ms: UInt64) -> String
    mut jb = json.JsonBuilder.object
    match find_slot(vm_id)
      when None
        jb.kv_bool!("enabled", false)
        jb.kv_i64!("remaining_sec", 0)
        jb.kv_raw!("entries", "[]")
        return jb.finish_object!
      when Some(idx)
        expire_slot_if_due!(mut @slots[idx], now_mono_ms)
        st = @slots[idx]
        jb.kv_bool!("enabled", st.enabled)
        jb.kv_i64!("remaining_sec", remaining_secs_for(st, now_mono_ms).to_i64)
        mut arr = json.JsonArrayBuilder.new
        n = st.entries.size.to_u64
        cap = diag_trace_ring_capacity.to_u64
        start = if n == cap then st.next_idx.to_u64 % cap else 0_u64 end
        for k in 0_u64...n
          e = st.entries[((start + k) % n).to_i64]
          mut eb = json.JsonBuilder.object
          eb.kv_i64!("ts_ms", e.ts_ms.to_i64)
          eb.kv_i64!("opcode", e.opcode.to_i64)
          eb.kv_i64!("code", e.code.to_i64)
          eb.kv_i64!("counter", e.counter.to_i64)
          arr.push_raw!(eb.finish_object!)
        end
        jb.kv_raw!("entries", arr.finish!)
        jb.finish_object!
    end
  end
end

pub def render_trace_post_json(vm_id_registered: Bool, r: DebugTraceToggleResult) -> String
  mut jb = json.JsonBuilder.object
  jb.kv_bool!("vm_id_registered", vm_id_registered)
  jb.kv_bool!("enabled", r.enabled)
  jb.kv_i64!("ttl_sec", r.ttl_sec.to_i64)
  jb.kv_i64!("remaining_sec", r.remaining_sec.to_i64)
  jb.kv_i64!("entries_count", r.entries_count.to_i64)
  jb.finish_object!
end

# ============================================================================
# 5. Zero-PII `GET /v1/diag/gpu-caps` & Non-Destructive `POST /v1/diag/active-probe`
# ============================================================================

def vendor_lowercase(v: cfg.GpuVendor) -> StrView
  match v
    when cfg.GpuVendor::Nvidia then "nvidia"
    when cfg.GpuVendor::Amd    then "amd"
    when cfg.GpuVendor::Intel  then "intel"
    when cfg.GpuVendor::Cpu    then "cpu"
    when cfg.GpuVendor::Other  then "other"
  end
end

def format_gpu_pseudo(idx: UInt64) -> String
  if idx < 10_u64 then "gpu-0#{idx}" else "gpu-#{idx}" end
end

pub def render_diag_gpu_caps_json(
  gpus: Array[gpu.HostGpuInfo],
  bda_allowed: Bool,
  active_vms: UInt64,
  total_vram_used_bytes: UInt64
) -> String
  mut arr = json.JsonArrayBuilder.new
  for i in 0_u64...gpus.size.to_u64
    g = gpus[i]
    tot_mb = g.vram_total_bytes / 1048576_u64
    used_mb = total_vram_used_bytes / 1048576_u64
    free_mb = if tot_mb > used_mb then tot_mb - used_mb else 0_u64 end
    mut gb = json.JsonBuilder.object
    gb.kv_str!("gpu_pseudo", format_gpu_pseudo(i))
    gb.kv_str!("vendor", vendor_lowercase(g.vendor))
    gb.kv_str!("api_version_str", gpu.format_vk_version(g.api_version))
    gb.kv_i64!("vram_total_mb", tot_mb.to_i64)
    gb.kv_i64!("vram_free_mb", free_mb.to_i64)
    gb.kv_bool!("ext_mem_host", g.supports_external_memory_host)
    gb.kv_bool!("robustness2", g.supports_robustness2)
    gb.kv_bool!("bda_allowed", bda_allowed)
    arr.push_raw!(gb.finish_object!)
  end
  mut root = json.JsonBuilder.object
  root.kv_str!("status", "ok")
  root.kv_i64!("proto_ver", HELIOS_PROTO_VERSION.to_i64)
  root.kv_str!("version", HELIOS_DAEMON_VERSION)
  root.kv_i64!("gpu_count", gpus.size.to_i64)
  root.kv_raw!("gpus", arr.finish!)
  root.kv_i64!("seccomp_mode", read_seccomp_mode.to_i64)
  root.kv_bool!("af_vsock_ok", probe_af_vsock_available?)
  root.kv_i64!("active_vms", active_vms.to_i64)
  root.finish_object!
end

def build_minimal_valid_spirv -> Array[UInt8]
  # Valid 20-byte SPIR-V 1.0 header: magic, version 1.0, generator 0, bound 1, schema 0
  mut out = Array[UInt8].with_capacity(20_u64)
  out.push!(0x03_u8); out.push!(0x02_u8); out.push!(0x23_u8); out.push!(0x07_u8)
  out.push!(0x00_u8); out.push!(0x00_u8); out.push!(0x01_u8); out.push!(0x00_u8)
  out.push!(0x00_u8); out.push!(0x00_u8); out.push!(0x00_u8); out.push!(0x00_u8)
  out.push!(0x01_u8); out.push!(0x00_u8); out.push!(0x00_u8); out.push!(0x00_u8)
  out.push!(0x00_u8); out.push!(0x00_u8); out.push!(0x00_u8); out.push!(0x00_u8)
  out
end

# Non-destructive isolated active probe: validates Vulkan enumeration, SPIR-V CAS integrity,
# and VRAM ledger reserve/release delta == 0 on synthetic `__diag_ephemeral__` (never touches live VMs).
pub def run_active_probe_json!(
  registered_gpu_count: UInt64,
  mut vram: ledger.HeliosVramLedger
) -> String
  t0_ns = Clock.monotonic_ns

  # 1. Verify Vulkan device enumeration (fast read-only check; live probe if registry empty).
  probed_cnt = if registered_gpu_count > 0_u64
    registered_gpu_count
  else
    gpu.probe_host_gpus.size.to_u64
  end
  vk_ok = probed_cnt > 0_u64

  # 2. Verify SPIR-V CAS integrity on an isolated ephemeral CAS (never pollutes live CAS).
  spv = build_minimal_valid_spirv
  digest = cache.blake3_hash(spv.as_bytes)
  mut eph_cas = cache.SpirvCas.create(4096_u64)
  cas_ok = match eph_cas.insert_and_validate!(digest, spv.as_bytes)
    when Ok(_)  then eph_cas.get(digest).some?
    when Err(_) then false
  end

  # 3. Verify VRAM ledger reserve/release delta == 0 on synthetic `__diag_ephemeral__` VM ID.
  before_alloc = vram.total_allocated
  vram.register_vm!(ledger.VmVramPolicy.new(
    vm_id: DIAG_EPHEMERAL_VM_ID.to_string,
    hard_limit_bytes: 16_777_216_u64,
    soft_limit_bytes: 8_388_608_u64,
    overcommit_allowed: false
  ))
  mut res_ok = false
  match vram.try_reserve!(DIAG_EPHEMERAL_VM_ID, 4096_u64)
    when Ok(_)
      _ = vram.release!(DIAG_EPHEMERAL_VM_ID, 4096_u64)
      res_ok = true
    when Err(_) then ()
  end
  _ = vram.unregister_vm!(DIAG_EPHEMERAL_VM_ID)
  after_alloc = vram.total_allocated
  delta_bytes = if after_alloc >= before_alloc then after_alloc - before_alloc else before_alloc - after_alloc end

  elapsed_ns = Clock.monotonic_ns - t0_ns
  dur_ms = if elapsed_ns > 0 then (elapsed_ns / 1000000).to_u64 else 0_u64 end
  all_ok = vk_ok && cas_ok && res_ok && delta_bytes == 0_u64

  mut jb = json.JsonBuilder.object
  jb.kv_bool!("ok", all_ok)
  jb.kv_bool!("vk_ok", vk_ok)
  jb.kv_i64!("vram_delta_bytes", delta_bytes.to_i64)
  jb.kv_bool!("cas_ok", cas_ok)
  jb.kv_i64!("gpu_count", probed_cnt.to_i64)
  jb.kv_i64!("duration_ms", dur_ms.to_i64)
  jb.finish_object!
end

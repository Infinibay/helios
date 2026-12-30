# Helios Host — Phase 2 Diagnostics, Atomic daemon-meta.json & Bounded Debug Trace Tests
# Owns:    Unit + HTTP route tests for diag_probe.dm (verified TTL/age/cap, atomic heartbeat, gpu-caps, debug-trace, active-probe)
# Flow:    dm test -> diag_probe_test -> diag_probe / control_api -> asserts Zero-PII & vram_delta_bytes == 0
# Failure: panics on any wrong HTTP status, PII leak, TTL clamp/expiry error, or VRAM delta != 0
# Debug:   DM_ALLOC_DEBUG=1 dm test verifies zero heap leaks across trace ring wrap-around and active probe

module HeliosHostDiagProbeTest

import std.test as t
import std.data.json as json
import std.io.fs as fs
import std.os as os
import config as cfg
import gpu_backend as gpu
import control_api as api
import diag_probe as diag

def test_verified_diag_kernels
  # clamp_debug_trace_ttl_sec
  t.eq!(diag.clamp_debug_trace_ttl_sec(0_u32), 1800_u32)
  t.eq!(diag.clamp_debug_trace_ttl_sec(1_u32), 60_u32)
  t.eq!(diag.clamp_debug_trace_ttl_sec(59_u32), 60_u32)
  t.eq!(diag.clamp_debug_trace_ttl_sec(60_u32), 60_u32)
  t.eq!(diag.clamp_debug_trace_ttl_sec(900_u32), 900_u32)
  t.eq!(diag.clamp_debug_trace_ttl_sec(7200_u32), 7200_u32)
  t.eq!(diag.clamp_debug_trace_ttl_sec(99999_u32), 7200_u32)
  # diag_trace_ring_capacity
  t.eq!(diag.diag_trace_ring_capacity, 256_u32)
  # diag_meta_age_fresh?
  assert(diag.diag_meta_age_fresh?(1000_u64, 980_u64, 30_u64))
  assert(diag.diag_meta_age_fresh?(1000_u64, 970_u64, 30_u64))
  assert(!diag.diag_meta_age_fresh?(1000_u64, 969_u64, 30_u64))
  assert(!diag.diag_meta_age_fresh?(1000_u64, 1001_u64, 30_u64))
end

def test_procfs_parsers_and_daemon_meta_atomic_write
  t.eq!(diag.parse_proc_ns_inode("net:[4026531992]"), 4026531992_u64)
  t.eq!(diag.parse_proc_ns_inode("pid:[4026531836]"), 4026531836_u64)
  t.eq!(diag.parse_proc_ns_inode("invalid"), 0_u64)
  t.eq!(diag.parse_proc_ns_inode("net:[]"), 0_u64)

  t.eq!(diag.parse_seccomp_mode("Name:\thelios-host\nSeccomp:\t2\nNoNewPrivs:\t1\n"), 2_u32)
  t.eq!(diag.parse_seccomp_mode("Seccomp:   0\n"), 0_u32)
  t.eq!(diag.parse_seccomp_mode("NoSeccompHere: 1\n"), 0_u32)

  # Live Linux procfs smoke
  assert(diag.read_proc_ns_inode("/proc/self/ns/net") > 0_u64)
  assert(diag.read_proc_ns_inode("/proc/self/ns/pid") > 0_u64)
  assert(diag.count_open_fds > 0_u64)
  _ = diag.read_seccomp_mode
  _ = diag.probe_af_vsock_available?

  # Atomic write + rename test in /tmp
  pid_val = os.pid
  tmp_dir = "/tmp/helios-diag-meta-test-#{pid_val}"
  meta_path = "#{tmp_dir}/daemon-meta.json"
  ok = diag.write_daemon_meta_json!(meta_path, diag.HELIOS_PROTO_VERSION, diag.HELIOS_DAEMON_VERSION, 2_u64, 3_u64)
  assert(ok)
  assert(!fs.exists?("#{meta_path}.tmp"))
  raw = match fs.read_string(meta_path) when Ok(s) then s when Err(_) then assert(false); "" end
  assert(json.valid?(raw))
  t.eq!(json.get_str(raw, "daemon").unwrap_or(""), "helios-host")
  t.eq!(json.get_i64(raw, "proto_ver").unwrap_or(-1), 1)
  t.eq!(json.get_str(raw, "version").unwrap_or(""), "0.3.0-dm")
  assert(json.get_i64(raw, "netns_inode").unwrap_or(0) > 0)
  assert(json.get_i64(raw, "pidns_inode").unwrap_or(0) > 0)
  assert(json.get_i64(raw, "fd_count").unwrap_or(0) > 0)
  t.eq!(json.get_i64(raw, "gpus").unwrap_or(-1), 2)
  t.eq!(json.get_i64(raw, "vms").unwrap_or(-1), 3)
  assert(json.get_i64(raw, "ts_unix").unwrap_or(0) > 1700000000)
  _ = fs.remove_dir_all(tmp_dir)
end

def test_debug_trace_ring_bounds_and_ttl_expiry
  mut tbl = diag.VmDebugTraceTable.create
  # Enable with raw TTL 10s -> clamped to 60s
  r0 = tbl.set_trace!("canary-vm-secret", true, 10_u32, 100_000_u64)
  assert(r0.enabled)
  t.eq!(r0.ttl_sec, 60_u32)
  t.eq!(r0.remaining_sec, 60_u64)
  t.eq!(r0.entries_count, 1_u32)

  # Push 300 events -> ring MUST stay strictly bounded at 256 entries!
  for k in 0_u64...300_u64
    tbl.record_event!("canary-vm-secret", 0x0120_u16, 0_i32, k + 1_u64, 100_000_u64 + k)
  end
  body_live = tbl.render_trace_get_json!("canary-vm-secret", 105_000_u64)
  assert(json.valid?(body_live))
  assert(json.get_bool(body_live, "enabled").unwrap_or(false))
  t.eq!(json.get_i64(body_live, "remaining_sec").unwrap_or(-1), 55)
  assert(!body_live.contains?("canary-vm-secret")) # Strictly Zero-PII!
  entries_raw = json.get_raw(body_live, "entries").unwrap_or("[]")
  t.eq!(json.array_len(entries_raw), 256)

  # Advance monotonic clock past expiry (100_000 + 60_000 = 160_000) -> auto-expires & frees entries!
  body_exp = tbl.render_trace_get_json!("canary-vm-secret", 160_001_u64)
  assert(!json.get_bool(body_exp, "enabled").unwrap_or(true))
  t.eq!(json.get_i64(body_exp, "remaining_sec").unwrap_or(-1), 0)
  t.eq!(json.array_len(json.get_raw(body_exp, "entries").unwrap_or("")), 0)

  # Re-enable + remove_vm! cleans slot cleanly
  _ = tbl.set_trace!("canary-vm-secret", true, 0_u32, 200_000_u64)
  tbl.remove_vm!("canary-vm-secret")
  body_gone = tbl.render_trace_get_json!("canary-vm-secret", 200_001_u64)
  assert(!json.get_bool(body_gone, "enabled").unwrap_or(true))
end

def test_http_diag_routes_auth_and_zero_pii
  mut host_cfg = cfg.HostConfig.defaults
  host_cfg.control_secret = "super-secret-token"
  mut gpus = Array[gpu.HostGpuInfo].new
  mut fake_uuid: FixedArray[UInt8, 16] = FixedArray.filled(0xAB_u8)
  gpus.push!(gpu.HostGpuInfo.new(
    index: 0_u32, name: "CANARY-GPU-NAME-PII", vendor: cfg.GpuVendor::Nvidia,
    vendor_id: 0x10DE_u32, device_id: 0x2231_u32, device_type: 2_u32,
    api_version: (1_u32 << 22_u32) | (3_u32 << 12_u32) | 290_u32,
    driver_version: 1_u32, vram_total_bytes: 24_146_608_128_u64,
    pipeline_cache_uuid: fake_uuid, has_graphics_queue: true, has_compute_queue: true,
    has_timestamps: true, supports_external_memory_host: true, supports_robustness2: true,
    supports_device_fault: true, cuda_available: true
  ))
  mut reg = api.VmRegistry.create(take host_cfg, take gpus)

  # 1. GET /v1/diag/gpu-caps (Zero-PII: no raw GPU name, no UUID, no PCI BDF!)
  caps_req = api.HttpRequest.new(method: "GET", path: "/v1/diag/gpu-caps", secret_header: None, body: "")
  caps_resp = api.handle_http_request!(mut reg, take caps_req)
  t.eq!(caps_resp.status, 200_u16)
  assert(json.valid?(caps_resp.body_json))
  t.eq!(json.get_str(caps_resp.body_json, "status").unwrap_or(""), "ok")
  t.eq!(json.get_i64(caps_resp.body_json, "proto_ver").unwrap_or(-1), 1)
  t.eq!(json.get_i64(caps_resp.body_json, "gpu_count").unwrap_or(-1), 1)
  t.eq!(json.get_i64(caps_resp.body_json, "active_vms").unwrap_or(-1), 0)
  assert(caps_resp.body_json.contains?("\"gpu-00\""))
  assert(caps_resp.body_json.contains?("\"nvidia\""))
  assert(caps_resp.body_json.contains?("\"1.3.290\""))
  assert(!caps_resp.body_json.contains?("CANARY-GPU-NAME-PII"))
  assert(!caps_resp.body_json.contains?("super-secret-token"))

  # 2. Auth enforcement on mutating diag routes (401 without X-Helios-Secret!)
  unauth_probe = api.HttpRequest.new(method: "POST", path: "/v1/diag/active-probe", secret_header: None, body: "{}")
  t.eq!(api.handle_http_request!(mut reg, take unauth_probe).status, 401_u16)
  unauth_trace = api.HttpRequest.new(method: "POST", path: "/v1/vms/vm-alpha/debug-trace", secret_header: None, body: "{\"enabled\":true}")
  t.eq!(api.handle_http_request!(mut reg, take unauth_trace).status, 401_u16)

  # 3. POST /v1/diag/active-probe with valid secret -> ok=true, vram_delta_bytes==0, cas_ok=true!
  probe_req = api.HttpRequest.new(method: "POST", path: "/v1/diag/active-probe", secret_header: Some("super-secret-token"), body: "{}")
  probe_resp = api.handle_http_request!(mut reg, take probe_req)
  t.eq!(probe_resp.status, 200_u16)
  assert(json.valid?(probe_resp.body_json))
  assert(json.get_bool(probe_resp.body_json, "ok").unwrap_or(false))
  assert(json.get_bool(probe_resp.body_json, "vk_ok").unwrap_or(false))
  assert(json.get_bool(probe_resp.body_json, "cas_ok").unwrap_or(false))
  t.eq!(json.get_i64(probe_resp.body_json, "vram_delta_bytes").unwrap_or(-1), 0)
  t.eq!(json.get_i64(probe_resp.body_json, "gpu_count").unwrap_or(-1), 1)
  t.eq!(reg.services.vram_ledger.total_allocated, 0_u64)

  # 4. POST & GET /v1/vms/:id/debug-trace (Zero-PII + disable clears ring!)
  tr_on = api.HttpRequest.new(method: "POST", path: "/v1/vms/vm-alpha/debug-trace", secret_header: Some("super-secret-token"), body: "{\"enabled\":true,\"ttl_sec\":120}")
  tr_on_resp = api.handle_http_request!(mut reg, take tr_on)
  t.eq!(tr_on_resp.status, 200_u16)
  assert(json.get_bool(tr_on_resp.body_json, "enabled").unwrap_or(false))
  t.eq!(json.get_i64(tr_on_resp.body_json, "ttl_sec").unwrap_or(-1), 120)
  assert(!tr_on_resp.body_json.contains?("vm-alpha"))

  tr_get = api.HttpRequest.new(method: "GET", path: "/v1/vms/vm-alpha/debug-trace", secret_header: None, body: "")
  tr_get_resp = api.handle_http_request!(mut reg, take tr_get)
  t.eq!(tr_get_resp.status, 200_u16)
  assert(json.get_bool(tr_get_resp.body_json, "enabled").unwrap_or(false))
  assert(!tr_get_resp.body_json.contains?("vm-alpha"))

  tr_off = api.HttpRequest.new(method: "POST", path: "/v1/vms/vm-alpha/debug-trace", secret_header: Some("super-secret-token"), body: "{\"enabled\":false,\"ttl_sec\":0}")
  tr_off_resp = api.handle_http_request!(mut reg, take tr_off)
  t.eq!(tr_off_resp.status, 200_u16)
  assert(!json.get_bool(tr_off_resp.body_json, "enabled").unwrap_or(true))
  t.eq!(json.get_i64(tr_off_resp.body_json, "entries_count").unwrap_or(-1), 0)
end

def main
  test_verified_diag_kernels
  test_procfs_parsers_and_daemon_meta_atomic_write
  test_debug_trace_ring_bounds_and_ttl_expiry
  test_http_diag_routes_auth_and_zero_pii
  puts "diag_probe_test: ALL PASS"
end

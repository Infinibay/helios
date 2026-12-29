# Helios Host — Standalone Multi-Vendor GPU Virtualization Daemon Entrypoint
# & Cross-Module Formally Verified Proofs (locked in `specs.lock`).

module HeliosHostMain

import std.os as os
import std.net as net
import std.sync.mutex as sync_mu
import config as cfg
import slab as slab
import vram_ledger as ledger
import scheduler as sched
import cache as cache
import present_ipc as pipc
import gpu_backend as gpu
import session as sess
import control_api as api
import transport as xport
import helios_proto.opcodes as op
import helios_proto.handle as handle

# ============================================================================
# 1. Cross-Module Formally Verified Invariants (Locked in `specs.lock`)
# ============================================================================

# End-to-end VM provisioning invariant: clamped SHM size is page-aligned and within [64 MiB, 4 GiB].
pub verified total def host_provision_shm_bytes(requested_mib: UInt64) -> res: UInt64
  ensures res >= 67108864_u64 && res <= 4294967296_u64
  ensures (res % 4096_u64) == 0_u64

  clamped = cfg.clamp_shm_size_mib(requested_mib)
  cfg.shm_mib_to_bytes(clamped)
end

# End-to-end handle slab coordinate round-trip invariant across chunk/local decomposition.
pub verified total def host_slab_slot_roundtrip(slot: UInt64) -> res: UInt64
  requires slot < 1048576_u64
  ensures  res == slot

  c_idx = slab.slab_chunk_index(slot)
  l_idx = slab.slab_local_index(slot)
  slab.slab_slot_from_coords(c_idx, l_idx)
end

# End-to-end VRAM conservation proof: reserve followed by release of the exact same size
# restores both VM usage and host total usage identically.
pub verified total def host_vram_reserve_release_roundtrip(
  vm_used: UInt64,
  vm_hard: UInt64,
  bytes: UInt64
) -> res: UInt64
  requires vm_used <= vm_hard
  requires bytes <= vm_hard - vm_used
  ensures  res == vm_used

  after_res = ledger.vram_reserve_used(vm_used, vm_hard, bytes)
  ledger.vram_release_used(after_res, bytes)
end

# End-to-end VRAM soft/hard pressure monotonicity: reaching 100% of a non-zero hard limit
# ALWAYS triggers Critical pressure (code 2).
pub verified total def host_vram_full_is_critical(soft_limit: UInt64, hard_limit: UInt64) -> res: UInt32
  requires hard_limit >= 100_u64 && hard_limit <= 1099511627776_u64
  requires soft_limit <= hard_limit
  ensures  res == 2_u32

  ledger.compute_pressure_code(hard_limit, soft_limit, hard_limit)
end

# End-to-end DRR scheduler fairness proof: refilling then charging a valid cost
# always keeps deficit strictly inside [-16ms, +16ms].
pub verified total def host_drr_step_bounds(
  cur_deficit: Int64,
  raw_weight: UInt32,
  cost_ns: Int64
) -> res: Int64
  requires cur_deficit >= -16000000 && cur_deficit <= 16000000
  requires cost_ns >= 0 && cost_ns <= 50000000
  ensures  res >= -16000000 && res <= 16000000

  w = sched.drr_clamp_weight(raw_weight)
  refilled = sched.drr_refill_deficit(cur_deficit, w)
  sched.drr_charge_deficit(refilled, cost_ns)
end

# End-to-end DRR multi-step EWMA convergence stability: repeated updates stay in [50us, 50ms].
pub verified total def host_drr_ewma_two_steps(prev_ns: UInt64, s1: UInt64, s2: UInt64) -> res: UInt64
  requires prev_ns >= 50000_u64 && prev_ns <= 50000000_u64
  ensures  res >= 50000_u64 && res <= 50000000_u64

  mid = sched.drr_update_ewma(prev_ns, s1)
  sched.drr_update_ewma(mid, s2)
end

# End-to-end `helios-ops` buffer usage & BDA policy proof: in multi-tenant in-process mode
# with conditional rendering disabled, both forbidden bits are guaranteed cleared.
pub verified total def host_multi_tenant_buffer_usage(usage: UInt32) -> res: UInt32
  ensures res <= usage
  ensures ((res / 512_u32) % 2_u32) == 0_u32
  ensures ((res / 131072_u32) % 2_u32) == 0_u32

  bda = cfg.bda_policy_allowed?(false, true)
  gpu.sanitize_buffer_usage(usage, false, bda)
end

# End-to-end WSI present mode fallback proof: when direct IPC is unavailable and SHM heap exists,
# DirectZeroCopy falls back deterministically to ReadbackShm (1).
pub verified total def host_wsi_fallback_mode(has_shm_heap: Bool) -> res: UInt32
  ensures (has_shm_heap ==> res == 1_u32)
  ensures (!has_shm_heap ==> res == 2_u32)

  pipc.effective_present_mode_code(0_u32, false, has_shm_heap)
end

# End-to-end SPIR-V + HLPC cache file size proof: valid SPIR-V payloads always fit inside HLPC framing.
pub verified total def host_hlpc_framed_size(payload_len: UInt64) -> res: UInt64
  requires payload_len >= 20_u64 && payload_len <= 16777216_u64
  ensures  res >= 100_u64 && res <= 16777296_u64
  ensures  res - payload_len == 80_u64

  cache.hlpc_total_file_bytes(payload_len)
end

# End-to-end stream transport packet cap upgrade proof: auth transitions 16 KiB -> 64 MiB.
pub verified total def host_stream_cap_upgrade(pre_auth: Bool) -> res: UInt32
  ensures (pre_auth ==> res == 16384_u32)
  ensures (!pre_auth ==> res == 67108864_u32)

  xport.stream_active_packet_limit(!pre_auth)
end

# End-to-end SHM security proof: OP_CTRL_SHUTDOWN is ALWAYS rejected on shared SHM queues.
pub verified total def host_shm_shutdown_blocked(authenticated: Bool) -> res: Bool
  ensures res == false

  sess.shutdown_allowed_on_transport?(true, authenticated)
end

# End-to-end control API security proof: mutating routes with a configured secret ALWAYS require auth.
pub verified total def host_control_mutation_guarded(secret_configured: Bool) -> res: Bool
  ensures res == secret_configured

  api.mutating_http_method_requires_secret?(true, secret_configured)
end

# End-to-end queue barrier proof: self-referential OP_CTRL_WAIT_QUEUE_SEQ is ALWAYS rejected.
pub verified total def host_wait_queue_self_rejected(qid: UInt16, queue_count: UInt32) -> res: Bool
  ensures res == false

  xport.wait_queue_seq_target_valid?(qid, qid, queue_count)
end

# ============================================================================
# 2. CLI Help, Self-Test / Live GPU Probe, and Control-Plane Daemon Loop
# ============================================================================

pub def print_usage
  puts "helios-host (Demantoid v0.3.0 — formally verified multi-vendor GPU daemon)"
  puts "Usage: helios-host [OPTIONS]"
  puts "  --help, -h                Show this help text"
  puts "  --probe-gpus              Probe host Vulkan/CUDA GPUs and print JSON"
  puts "  --self-test               Run live GPU probe + internal subsystem check"
  puts "  --control-bind ADDR:PORT  HTTP control plane bind (default 127.0.0.1:9454)"
  puts "  --tcp-bind ADDR:PORT      Helios TCP stream bind (default 0.0.0.0:9456)"
  puts "  --sandbox-mode MODE       in-process | process-per-vm"
  puts "  --multi-tenant            Enable strict multi-tenant BDA restrictions"
  puts "  --gpu-index N             Pin default physical GPU index"
  puts "  --shm-path PATH           Attach dedicated SHM backing file"
  puts "  --vm-id ID                VM identifier for standalone SHM mode"
  puts "  --shm-size-mib N          SHM backing size in MiB (64..=4096)"
  puts "  --queues N                Queue pair count (1..=32)"
end

pub def run_self_test(host_cfg: cfg.HostConfig) -> Int32
  gpus = gpu.probe_host_gpus
  mut reg = api.VmRegistry.create(host_cfg.clone, take gpus)

  # Probe GET /v1/health & GET /v1/gpus via the real HTTP router
  h_req = api.HttpRequest.new(method: "GET", path: "/v1/health", secret_header: None, body: "")
  h_resp = api.handle_http_request!(mut reg, take h_req)
  g_req = api.HttpRequest.new(method: "GET", path: "/v1/gpus", secret_header: None, body: "")
  g_resp = api.handle_http_request!(mut reg, take g_req)

  puts "helios-host health: #{h_resp.body_json}"
  puts "helios-host gpus:   #{g_resp.body_json}"

  # Verify ALL 13 cross-layer proofs hold at runtime
  if host_provision_shm_bytes(256_u64) != 268435456_u64 then return 1_i32 end
  if host_slab_slot_roundtrip(2049_u64) != 2049_u64 then return 1_i32 end
  if host_vram_reserve_release_roundtrip(1024_u64, 4096_u64, 2048_u64) != 1024_u64 then return 1_i32 end
  if host_vram_full_is_critical(3000_u64, 4000_u64) != 2_u32 then return 1_i32 end
  if host_drr_step_bounds(0, 2_u32, 1000000) != 3000000 then return 1_i32 end
  if host_drr_ewma_two_steps(500000_u64, 900000_u64, 900000_u64) != 675000_u64 then return 1_i32 end
  if host_multi_tenant_buffer_usage(0x0002_0203_u32) != 0x0000_0003_u32 then return 1_i32 end
  if host_wsi_fallback_mode(true) != 1_u32 || host_wsi_fallback_mode(false) != 2_u32 then return 1_i32 end
  if host_hlpc_framed_size(20_u64) != 100_u64 then return 1_i32 end
  if host_stream_cap_upgrade(true) != 16384_u32 || host_stream_cap_upgrade(false) != 67108864_u32 then return 1_i32 end
  if host_shm_shutdown_blocked(true) || host_shm_shutdown_blocked(false) then return 1_i32 end
  if !host_control_mutation_guarded(true) || host_control_mutation_guarded(false) then return 1_i32 end
  if host_wait_queue_self_rejected(1_u16, 4_u32) then return 1_i32 end
  if h_resp.status != 200_u16 || g_resp.status != 200_u16 then return 1_i32 end
  0_i32
end

#[cfg(not(test))]
def main -> Int32
  args = os.args
  host_cfg = cfg.HostConfig.from_env_and_args(args)

  if host_cfg.show_help
    print_usage
    return 0_i32
  end

  if host_cfg.probe_only
    return run_self_test(host_cfg)
  end

  gpus = gpu.probe_host_gpus
  gpu_n = gpus.size
  bind_str = host_cfg.control_bind.clone
  tcp_bind_str = host_cfg.tcp_bind.clone
  reg = api.VmRegistry.create(take host_cfg, take gpus)
  mut shared_reg = sync_mu.Locked[api.VmRegistry].new(take reg)

  host_port = match cfg.parse_host_port(bind_str)
    when Some(hp) then hp
    when None
      puts "helios-host: invalid --control-bind address: #{bind_str}"
      return 2_i32
  end
  bind_host = host_port.host.clone
  bind_port = host_port.port

  http_listener = match net.TcpListener.bind(bind_host, bind_port)
    when Ok(l) then l
    when Err(e)
      puts "helios-host: failed to bind control plane on #{bind_str}: #{e.message}"
      return 1_i32
  end

  tcp_hp = match cfg.parse_host_port(tcp_bind_str)
    when Some(hp) then hp
    when None
      puts "helios-host: invalid --tcp-bind address: #{tcp_bind_str}"
      return 2_i32
  end
  tcp_host = tcp_hp.host.clone
  tcp_port = tcp_hp.port

  tcp_listener = match net.TcpListener.bind(tcp_host, tcp_port)
    when Ok(l) then l
    when Err(e)
      puts "helios-host: failed to bind TCP stream listener on #{tcp_bind_str}: #{e.message}"
      return 1_i32
  end

  puts "helios-host listening on http://#{bind_host}:#{bind_port} and tcp://#{tcp_host}:#{tcp_port} (gpus=#{gpu_n})"
  task_scope do |scope|
    _t_tcp = scope.spawn(take tcp_listener) do |mut tl|
      task_scope do |tcp_scope|
        while true
          match tl.accept!
            when Ok((conn0, _peer))
              _c = tcp_scope.spawn(take conn0) do |mut s_tcp|
                _ = xport.serve_tcp_stream_session_locked!(mut s_tcp, "tcp-client", true, mut shared_reg)
                s_tcp.close!
              end
            when Err(_)
              break
          end
        end
      end
    end

    # Concurrent HTTP control plane accept loop (never holds lock across socket I/O)
    while true
      match http_listener.accept!
        when Ok((stream0, _peer))
          _h = scope.spawn(take stream0) do |mut s_http|
            _ = api.serve_http_connection_locked!(mut s_http, mut shared_reg)
          end
        when Err(_)
          break
      end
    end
  end
  0_i32
end

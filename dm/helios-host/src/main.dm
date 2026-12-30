# Helios Host — Standalone Multi-Vendor GPU Virtualization Daemon Entrypoint
# Owns:    Cross-module verified theorems (specs.lock), --self-test harness, HTTP/TCP/SHM server supervisor
# Flow:    main -> config -> gpu_backend -> control_api + transport + shm_poller -> session -> {vk_exec, cuda_exec}
# Failure: validates bind addresses before starting threads and returns non-zero exit codes with explicit error messages
# Debug:   HELIOS_DEBUG=rpc,shm,gpu,wsi | --self-test | --probe-gpus | --help

module HeliosHostMain

import std.os as os
import std.net as net
import std.sync.mutex as sync_mu
import std.sync.thread as sthread
import config as cfg
import slab as slab
import vram_ledger as ledger
import scheduler as sched
import cache as cache
import present_ipc as pipc
import gpu_backend as gpu
import session as sess
import session_auth as sa
import control_api as api
import control_http as chttp
import diag_probe as diag
import shared_res as shres
import wddm_dispatch as wddm
import transport as xport
import shm_poller as sp
import vk_abi as vk_abi
import vk_exec as vk_exec
import cuda_abi as cuda_abi
import cuda_exec as cuda_exec
import helios_proto.opcodes as op
import helios_proto.handle as handle
import helios_shm.constants as shm_c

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

  sa.shutdown_allowed_on_transport?(true, authenticated)
end

# End-to-end control API security proof: mutating routes with a configured secret ALWAYS require auth.
pub verified total def host_control_mutation_guarded(secret_configured: Bool) -> res: Bool
  ensures res == secret_configured

  chttp.mutating_http_method_requires_secret?(true, secret_configured)
end

# End-to-end queue barrier proof: self-referential OP_CTRL_WAIT_QUEUE_SEQ is ALWAYS rejected.
pub verified total def host_wait_queue_self_rejected(qid: UInt16, queue_count: UInt32) -> res: Bool
  ensures res == false

  sp.wait_queue_seq_target_valid?(qid, qid, queue_count)
end

# End-to-end WSI GPU readback staging proof: format bpp + readback buffer size never overflow.
pub verified total def host_wsi_readback_bytes(width: UInt32, height: UInt32, vk_format: Int32) -> res: UInt64
  requires width >= 1_u32 && width <= 8192_u32
  requires height >= 1_u32 && height <= 8192_u32
  ensures  res >= 2_u64 && res <= 1073741824_u64

  bpp = pipc.vk_format_bpp(vk_format)
  vk_abi.vk_readback_buffer_bytes(width, height, bpp)
end

# End-to-end Vulkan compute dispatch bounds proof: zero-dimension dispatches are ALWAYS rejected.
pub verified total def host_vk_zero_dispatch_rejected(gx: UInt32, gy: UInt32) -> res: Bool
  ensures res == false

  vk_abi.vk_dispatch_groups_valid?(gx, gy, 0_u32)
end

# End-to-end CUDA kernel launch bounds proof: block threads > 1024 or zero grid is ALWAYS rejected.
pub verified total def host_cuda_oversized_block_rejected(gx: UInt32, bx: UInt32) -> res: Bool
  requires bx > 1024_u32
  ensures  res == false

  cuda_abi.cuda_launch_dims_valid?(gx, 1_u32, 1_u32, bx, 1_u32, 1_u32)
end

# End-to-end CUDA response tag & memsetD32 byte sizing proof.
pub verified total def host_cuda_memset_d32_within_1gib(count: UInt64) -> res: UInt64
  requires count <= 268435456_u64
  ensures  res == count * 4_u64 && res <= 1073741824_u64

  cuda_abi.cuda_memset_d32_bytes(count)
end

# End-to-end verified loop composition: multi-round DRR fairness stays in [-16ms, +16ms].
pub verified total def host_drr_multi_round_bounded(
  init_deficit: Int64,
  raw_weight: UInt32,
  cost_ns: Int64,
  rounds: UInt64
) -> res: Int64
  requires init_deficit >= -16000000 && init_deficit <= 16000000
  requires cost_ns >= 0 && cost_ns <= 50000000
  requires rounds <= 1000_u64
  ensures  res >= -16000000 && res <= 16000000

  w = sched.drr_clamp_weight(raw_weight)
  mut def_ns = init_deficit
  mut i: UInt64 = 0_u64
  while i < rounds
    invariant i <= rounds
    invariant def_ns >= -16000000 && def_ns <= 16000000
    decreases rounds - i

    refilled = sched.drr_refill_deficit(def_ns, w)
    def_ns = sched.drr_charge_deficit(refilled, cost_ns)
    i += 1_u64
  end
  def_ns
end

# End-to-end verified loop composition: multi-slot slab reservation preserves live <= cap.
pub verified total def host_slab_batch_reserve_bounded(
  initial_live: UInt64,
  count: UInt64,
  cap: UInt64
) -> res: UInt64
  requires cap >= 1_u64 && cap <= 1048576_u64
  requires initial_live <= cap
  requires count <= cap - initial_live
  ensures  res == initial_live + count
  ensures  res <= cap

  mut live = initial_live
  mut i: UInt64 = 0_u64
  while i < count
    invariant i <= count
    invariant live == initial_live + i
    invariant live <= cap
    decreases count - i

    live = slab.slab_next_live_after_insert(live, cap)
    i += 1_u64
  end
  live
end

# End-to-end verified loop composition: multi-chunk VRAM reservation preserves ledger cap.
pub verified total def host_vram_batch_reserve_bounded(
  initial_used: UInt64,
  count: UInt64,
  chunk_bytes: UInt64,
  limit: UInt64
) -> res: UInt64
  requires count <= 4096_u64
  requires chunk_bytes >= 1_u64 && chunk_bytes <= 1048576_u64
  requires initial_used <= limit
  requires count * 1048576_u64 <= limit - initial_used
  ensures  res >= initial_used && res <= limit

  mut cur = initial_used
  mut i: UInt64 = 0_u64
  while i < count
    invariant i <= count
    invariant cur >= initial_used
    invariant cur <= initial_used + i * 1048576_u64
    invariant cur <= limit
    decreases count - i

    cur = ledger.vram_reserve_used(cur, limit, chunk_bytes)
    i += 1_u64
  end
  cur
end

# End-to-end verified loop composition: Vulkan memory-type selection always satisfies type & flag bits.
pub verified total def host_vk_mem_type_select_matches(
  type_bits: UInt32,
  props: FixedArray[UInt32, 32],
  type_count: Size,
  req_flags: UInt32
) -> res: Option[Size]
  ensures match res
    when Some(idx)
      idx < 32_u64 && idx < type_count &&
      vk_abi.vk_memory_type_matches?(type_bits, idx.to_u32, props[idx], req_flags)
    when None
      true
  end

  limit: Size = if type_count > 32_u64 then 32_u64 else type_count end
  mut i: Size = 0_u64
  while i < limit
    invariant i <= limit
    invariant limit <= 32_u64
    invariant limit <= type_count
    decreases limit - i

    if vk_abi.vk_memory_type_matches?(type_bits, i.to_u32, props[i], req_flags)
      return Some(i)
    end
    i += 1_u64
  end
  None
end

# End-to-end verified loop composition: CUDA 64 MiB chunked transfer always covers total_bytes.
pub verified total def host_cuda_chunk_transfer_covers(total_bytes: UInt64) -> res: UInt64
  requires total_bytes <= 1073741824_u64
  ensures  (total_bytes == 0_u64 ==> res == 0_u64)
  ensures  (total_bytes > 0_u64 ==> res >= 1_u64)
  ensures  res <= 16_u64 && res * 67108864_u64 >= total_bytes

  mut rem = total_bytes
  mut steps: UInt64 = 0_u64
  while rem > 0_u64
    invariant rem <= total_bytes
    invariant (total_bytes == 0_u64 ==> steps == 0_u64)
    invariant (rem > 0_u64 ==> steps * 67108864_u64 + rem == total_bytes)
    invariant (rem == 0_u64 ==> steps <= 16_u64 && steps * 67108864_u64 >= total_bytes)
    invariant (rem < total_bytes ==> steps >= 1_u64)
    decreases rem

    step = if rem > cuda_exec.CUDA_MAX_TRANSFER_BYTES then cuda_exec.CUDA_MAX_TRANSFER_BYTES else rem end
    rem -= step
    steps += 1_u64
  end
  steps
end

# End-to-end Phase 2 diagnostic TTL clamp & heartbeat freshness invariant.
pub verified total def host_diag_ttl_clamped(raw_sec: UInt32) -> res: UInt32
  ensures res >= 60_u32 && res <= 7200_u32

  diag.clamp_debug_trace_ttl_sec(raw_sec)
end

# End-to-end RFC-0003 WDDM shared refcount conservation, coalesced IRQ, and KMD sync slot invariant.
pub verified total def host_wddm_shared_refs_and_irq_safe?(kmd_refs: UInt32, ctx_refs: UInt32) -> res: Bool
  requires kmd_refs < 0xFFFF_FFFE_u32 && ctx_refs < 0xFFFF_FFFE_u32
  ensures  res == true

  shres.shared_ref_roundtrip_conserved?(kmd_refs, ctx_refs) &&
  shm_c.sync_slot_partition(320_u16) == 1_u8 &&
  wddm.wddm_hirq_header_valid?(0x51524948_u32, 1_u32, 3_u32) &&
  !wddm.wddm_should_pulse_fence_irq?(false, true)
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
  if host_wsi_readback_bytes(64_u32, 64_u32, pipc.VK_FORMAT_R8G8B8A8_UNORM) != 16384_u64 then return 1_i32 end
  if host_vk_zero_dispatch_rejected(1_u32, 1_u32) then return 1_i32 end
  if host_cuda_oversized_block_rejected(1_u32, 2048_u32) then return 1_i32 end
  if host_cuda_memset_d32_within_1gib(256_u64) != 1024_u64 then return 1_i32 end
  if host_diag_ttl_clamped(0_u32) != 1800_u32 then return 1_i32 end
  if !host_wddm_shared_refs_and_irq_safe?(1_u32, 2_u32) then return 1_i32 end
  if h_resp.status != 200_u16 || g_resp.status != 200_u16 then return 1_i32 end
  0_i32
end

#[cfg(not(test))]
def run_shm_supervisor!(mut shared_reg: sync_mu.Locked[api.VmRegistry])
  task_scope do |shm_scope|
    while true
      pending_opt = shared_reg.lock! do |mut reg|
        reg.take_pending_shm_worker!
      end
      match take pending_opt
        when Some(pw)
          _w = shm_scope.spawn(take pw) do |w_job|
            w_vm = w_job.vm_id.clone
            w_gpu = w_job.gpu_index
            _ = xport.serve_vm_shm_session_locked!(w_vm, take w_job.host_sess, w_gpu, mut shared_reg)
          end
        when None
          sthread.sleep_ns(5_000_000)
      end
    end
  end
end

#[cfg(not(test))]
def run_tcp_accept_loop!(mut tl: net.TcpListener, mut shared_reg: sync_mu.Locked[api.VmRegistry])
  task_scope do |tcp_scope|
    while true
      match tl.accept!
        when Ok((conn0, _peer))
          _c = tcp_scope.spawn(take conn0) do |mut s_tcp|
            _ = xport.serve_tcp_stream_session_locked!(mut s_tcp, "tcp-client", true, mut shared_reg)
            s_tcp.close!
          end
        when Err(_) then break
      end
    end
  end
end

#[cfg(not(test))]
def run_daemon_meta_heartbeat!(mut shared_reg: sync_mu.Locked[api.VmRegistry])
  while true
    sthread.sleep_ns(10_000_000_000)
    (g_cnt, v_cnt) = shared_reg.lock! do |reg|
      (reg.gpu_count, reg.vm_count)
    end
    _ = diag.write_daemon_meta_json!(diag.DAEMON_META_DEFAULT_PATH, diag.HELIOS_PROTO_VERSION, diag.HELIOS_DAEMON_VERSION, g_cnt, v_cnt)
  end
end

#[cfg(not(test))]
def main -> Int32
  host_cfg = cfg.HostConfig.from_env_and_args(os.args)
  if host_cfg.show_help
    print_usage
    return 0_i32
  end
  return run_self_test(host_cfg) if host_cfg.probe_only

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
  _ = diag.write_daemon_meta_json!(diag.DAEMON_META_DEFAULT_PATH, diag.HELIOS_PROTO_VERSION, diag.HELIOS_DAEMON_VERSION, gpu_n.to_u64, 0_u64)
  task_scope do |scope|
    _t_meta = scope.spawn do
      run_daemon_meta_heartbeat!(mut shared_reg)
    end
    _t_shm = scope.spawn do
      run_shm_supervisor!(mut shared_reg)
    end
    _t_tcp = scope.spawn(take tcp_listener) do |mut tl|
      run_tcp_accept_loop!(mut tl, mut shared_reg)
    end
    while true
      match http_listener.accept!
        when Ok((stream0, _peer))
          _h = scope.spawn(take stream0) do |mut s_http|
            _ = s_http.set_nodelay!(true)
            _ = api.serve_http_connection_locked!(mut s_http, mut shared_reg)
          end
        when Err(_) then break
      end
    end
  end
  0_i32
end

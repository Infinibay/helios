# Helios Host — VM Registry, SHM Diagnostics (`ShmDiagSnapshot`), & HTTP/1.1 JSON Control Plane
#
# Exact parity with `helios/crates/helios-host/src/control_api.rs` and `server/shm_diag.rs`:
# - `GET  /v1/health`
# - `GET  /v1/gpus`
# - `GET  /v1/vms`
# - `GET  /v1/vms/<id>/shm-diag`
# - `POST /v1/vms/<id>/register` (idempotent re-register preserving `vsock_cid` and existing worker)
# - `POST /v1/vms/<id>/vram-policy`
# - `DELETE /v1/vms/<id>`
# - Strict `64 KiB` HTTP request cap
# - Constant-time `X-Helios-Secret` verification (`std.crypto.ct_eq?`) on mutating routes

module HeliosHostControlApi

import std.crypto as crypto
import std.data.json as json
import std.net as net
import std.os as os
import std.sync.mutex as sync_mu
import config as cfg
import vram_ledger as ledger
import scheduler as sched
import cache as cache
import gpu_backend as gpu
import session as sess
import helios_shm.constants as shm_c
import helios_shm.layout as shm_layout

# ============================================================================
# 1. Constants & Verified HTTP / Secret / Route Kernels
# ============================================================================

pub const MAX_HTTP_REQUEST_BYTES: UInt64 = 65536_u64   # 64 KiB
pub const MAX_REGISTERED_VMS: UInt64 = 256_u64
pub const MAX_VRAM_POLICY_MIB: UInt64 = 1048576_u64    # 1 TiB cap (prevents mib * 1 MiB overflow)
pub const MAX_CONCURRENT_STREAM_CONNS: UInt64 = 64_u64

pub verified total def http_request_len_allowed?(len: UInt64) -> res: Bool
  ensures res == (len > 0_u64 && len <= 65536_u64)

  len > 0_u64 && len <= MAX_HTTP_REQUEST_BYTES
end

pub verified total def vram_mib_to_bytes_capped(mib: UInt64) -> res: UInt64
  ensures res <= 1099511627776_u64
  ensures (res % 1048576_u64) == 0_u64
  ensures (mib <= 1048576_u64 ==> res == mib * 1048576_u64)
  ensures (mib > 1048576_u64 ==> res == 1099511627776_u64)

  clamped = if mib > MAX_VRAM_POLICY_MIB then MAX_VRAM_POLICY_MIB else mib end
  clamped * 1048576_u64
end

pub verified total def vm_registry_can_add?(current_vms: UInt64) -> res: Bool
  ensures res == (current_vms < 256_u64)

  current_vms < MAX_REGISTERED_VMS
end

pub verified total def control_status_is_success?(status: UInt16) -> res: Bool
  ensures res == (status >= 200_u16 && status < 300_u16)

  status >= 200_u16 && status < 300_u16
end

pub verified total def mutating_http_method_requires_secret?(is_mutating: Bool, secret_configured: Bool) -> res: Bool
  ensures (!is_mutating ==> res == false)
  ensures (!secret_configured ==> res == false)
  ensures (is_mutating && secret_configured ==> res == true)

  is_mutating && secret_configured
end

# ============================================================================
# 2. Registered VM Entry & SHM Diagnostic Snapshot
# ============================================================================

pub struct RegisteredVm
  vm_id: String
  shm_path: String
  shm_size_mib: UInt64
  queue_count: UInt32
  gpu_index: UInt32
  vsock_cid: Option[UInt32]
  sandbox_mode: cfg.SandboxMode
  worker_pid: Option[Int64]
  vram_hard_mib: UInt64
  vram_soft_mib: UInt64
  drr_weight: UInt32
end

impl Clone for RegisteredVm
  pub def clone -> RegisteredVm
    RegisteredVm.new(
      vm_id: @vm_id.clone,
      shm_path: @shm_path.clone,
      shm_size_mib: @shm_size_mib,
      queue_count: @queue_count,
      gpu_index: @gpu_index,
      vsock_cid: @vsock_cid,
      sandbox_mode: @sandbox_mode,
      worker_pid: @worker_pid,
      vram_hard_mib: @vram_hard_mib,
      vram_soft_mib: @vram_soft_mib,
      drr_weight: @drr_weight
    )
  end
end

pub struct QueueDiagRecord
  queue_id: UInt16
  cmd_head: UInt64
  cmd_tail: UInt64
  cmd_pending_bytes: UInt64
  produced_cmd_seq: UInt64
  consumed_cmd_seq: UInt64
  comp_head: UInt64
  comp_tail: UInt64
  comp_pending_bytes: UInt64
  produced_comp_seq: UInt64
  consumed_comp_seq: UInt64
end

impl Clone for QueueDiagRecord
  pub def clone -> QueueDiagRecord
    QueueDiagRecord.new(
      queue_id: @queue_id,
      cmd_head: @cmd_head,
      cmd_tail: @cmd_tail,
      cmd_pending_bytes: @cmd_pending_bytes,
      produced_cmd_seq: @produced_cmd_seq,
      consumed_cmd_seq: @consumed_cmd_seq,
      comp_head: @comp_head,
      comp_tail: @comp_tail,
      comp_pending_bytes: @comp_pending_bytes,
      produced_comp_seq: @produced_comp_seq,
      consumed_comp_seq: @consumed_comp_seq
    )
  end
end

pub struct ShmDiagRecord
  vm_id: String
  now_monotonic_ms: UInt64
  host_state: UInt32
  guest_state: UInt32
  queue_count: UInt32
  session_epoch: UInt64
  active_features: UInt64
  host_heartbeat_ns: UInt64
  sticky_device_lost: UInt32
  first_async_error_vk_result: Int32
  first_async_error_seq: UInt64
  first_async_error_queue_op: UInt32
  async_error_count: UInt32
  vram_used_bytes: UInt64
  vram_pressure_level: UInt32
  last_present_complete_id: UInt64
  last_present_timestamp_ns: UInt64
  encoder_queue_depth: UInt32
  last_encode_us: UInt32
  queues: Array[QueueDiagRecord]
end

impl Clone for ShmDiagRecord
  pub def clone -> ShmDiagRecord
    mut q_copy = Array[QueueDiagRecord].with_capacity(@queues.size)
    mut i: UInt64 = 0_u64
    while i < @queues.size.to_u64
      q_copy.push!(@queues[i].clone)
      i += 1_u64
    end
    ShmDiagRecord.new(
      vm_id: @vm_id.clone,
      now_monotonic_ms: @now_monotonic_ms,
      host_state: @host_state,
      guest_state: @guest_state,
      queue_count: @queue_count,
      session_epoch: @session_epoch,
      active_features: @active_features,
      host_heartbeat_ns: @host_heartbeat_ns,
      sticky_device_lost: @sticky_device_lost,
      first_async_error_vk_result: @first_async_error_vk_result,
      first_async_error_seq: @first_async_error_seq,
      first_async_error_queue_op: @first_async_error_queue_op,
      async_error_count: @async_error_count,
      vram_used_bytes: @vram_used_bytes,
      vram_pressure_level: @vram_pressure_level,
      last_present_complete_id: @last_present_complete_id,
      last_present_timestamp_ns: @last_present_timestamp_ns,
      encoder_queue_depth: @encoder_queue_depth,
      last_encode_us: @last_encode_us,
      queues: take q_copy
    )
  end
end

pub def read_shm_diag_from_views(
  vm_id: StrView,
  sb_view: shm_layout.SuperblockView,
  status_view: shm_layout.StatusBlockView
) -> ShmDiagRecord
  q_cnt = sb_view.queue_count
  q_off = sb_view.queue_table_offset
  q_stride = sb_view.queue_ctrl_stride.to_u64
  base = sb_view.addr
  mut q_list = Array[QueueDiagRecord].new
  mut q: UInt32 = 0_u32
  max_q = if q_cnt > 32_u32 then 32_u32 else q_cnt end
  if q_stride >= 512_u64
    while q < max_q
      ctrl = base + q_off + q.to_u64 * q_stride
      cmd_h = Atomic.load_u64_acquire(ctrl + shm_c.QPC_OFF_CMD_HEAD)
      cmd_t = Atomic.load_u64_acquire(ctrl + shm_c.QPC_OFF_CMD_TAIL)
      p_cmd = Atomic.load_u64_acquire(ctrl + shm_c.QPC_OFF_PRODUCED_CMD_SEQ)
      c_cmd = Atomic.load_u64_acquire(ctrl + shm_c.QPC_OFF_CONSUMED_CMD_SEQ)
      comp_h = Atomic.load_u64_acquire(ctrl + shm_c.QPC_OFF_COMP_HEAD)
      comp_t = Atomic.load_u64_acquire(ctrl + shm_c.QPC_OFF_COMP_TAIL)
      p_comp = Atomic.load_u64_acquire(ctrl + shm_c.QPC_OFF_PRODUCED_COMP_SEQ)
      c_comp = Atomic.load_u64_acquire(ctrl + shm_c.QPC_OFF_CONSUMED_COMP_SEQ)
      cmd_pend = if cmd_h >= cmd_t then cmd_h - cmd_t else 0_u64 end
      comp_pend = if comp_h >= comp_t then comp_h - comp_t else 0_u64 end
      q_list.push!(QueueDiagRecord.new(
        queue_id: q.to_u16,
        cmd_head: cmd_h,
        cmd_tail: cmd_t,
        cmd_pending_bytes: cmd_pend,
        produced_cmd_seq: p_cmd,
        consumed_cmd_seq: c_cmd,
        comp_head: comp_h,
        comp_tail: comp_t,
        comp_pending_bytes: comp_pend,
        produced_comp_seq: p_comp,
        consumed_comp_seq: c_comp
      ))
      q += 1_u32
    end
  end
  ShmDiagRecord.new(
    vm_id: vm_id.to_string,
    now_monotonic_ms: (Clock.monotonic_ns / 1000000).to_u64,
    host_state: sb_view.load_host_state,
    guest_state: sb_view.load_guest_state,
    queue_count: q_cnt,
    session_epoch: sb_view.session_epoch,
    active_features: sb_view.load_active_features,
    host_heartbeat_ns: status_view.load_heartbeat_ns,
    sticky_device_lost: if status_view.device_lost? then 1_u32 else 0_u32 end,
    first_async_error_vk_result: status_view.first_async_error_vk_result,
    first_async_error_seq: status_view.first_async_error_seq,
    first_async_error_queue_op: status_view.first_async_error_queue_op,
    async_error_count: status_view.async_error_count,
    vram_used_bytes: status_view.vram_used_bytes,
    vram_pressure_level: status_view.vram_pressure_level,
    last_present_complete_id: status_view.last_present_complete_id,
    last_present_timestamp_ns: status_view.last_present_timestamp_ns,
    encoder_queue_depth: status_view.encoder_queue_depth,
    last_encode_us: status_view.last_encode_us,
    queues: take q_list
  )
end

# ============================================================================
# 3. `VmRegistry` — Host Control-Plane State
# ============================================================================

pub struct RegisterVmParams
  shm_path: Option[String]
  shm_size_mib: UInt64
  queue_count: UInt32
  gpu_index: Option[UInt32]
  vsock_cid: Option[UInt32]
  vram_hard_mib: UInt64
  vram_soft_mib: UInt64
  drr_weight: UInt32
end

pub struct VmRegistry
  host_cfg: cfg.HostConfig
  gpus: Array[gpu.HostGpuInfo]
  vms: Array[RegisteredVm]
  diags: Array[ShmDiagRecord]
  services: sess.HostServices
  active_stream_conns: UInt64
  cuda_available: Bool
end

impl VmRegistry
  pub def create(take host_cfg: cfg.HostConfig, take gpus: Array[gpu.HostGpuInfo]) -> VmRegistry
    mut total_vram: UInt64 = 0_u64
    mut any_cuda = false
    mut g_i: UInt64 = 0_u64
    while g_i < gpus.size.to_u64
      if gpus[g_i].cuda_available
        any_cuda = true
      end
      g_i += 1_u64
    end
    match gpu.select_best_gpu_index(gpus, host_cfg.gpu_index)
      when Some(sel)
        mut i: UInt64 = 0_u64
        while i < gpus.size.to_u64
          if gpus[i].index == sel
            total_vram = gpus[i].vram_total_bytes
            break
          end
          i += 1_u64
        end
      when None then ()
    end
    if total_vram == 0_u64
      total_vram = 8589934592_u64 # 8 GiB virtual fallback when headless/no GPU attached
    end
    reserve = ledger.VRAM_DEFAULT_RESERVE_MIB * 1048576_u64
    auth_sec = host_cfg.auth_secret.clone
    VmRegistry.new(
      host_cfg: take host_cfg,
      gpus: take gpus,
      vms: Array[RegisteredVm].new,
      diags: Array[ShmDiagRecord].new,
      services: sess.HostServices.create(auth_sec, total_vram, reserve),
      active_stream_conns: 0_u64,
      cuda_available: any_cuda
    )
  end

  pub def vm_count -> UInt64 = @vms.size.to_u64
  pub def gpu_count -> UInt64 = @gpus.size.to_u64
  pub def active_stream_conns -> UInt64 = @active_stream_conns

  pub def try_acquire_stream_slot! -> Bool
    if @active_stream_conns >= MAX_CONCURRENT_STREAM_CONNS
      return false
    end
    @active_stream_conns += 1_u64
    true
  end

  pub def release_stream_slot!
    if @active_stream_conns > 0_u64
      @active_stream_conns -= 1_u64
    end
  end

  def find_vm_idx(vm_id: StrView) -> Option[UInt64]
    mut i: UInt64 = 0_u64
    n = @vms.size.to_u64
    while i < n
      if @vms[i].vm_id == vm_id
        return Some(i)
      end
      i += 1_u64
    end
    None
  end

  pub def find_vm(vm_id: StrView) -> Option[RegisteredVm]
    match find_vm_idx(vm_id)
      when Some(i) then Some(@vms[i].clone)
      when None    then None
    end
  end

  pub def set_shm_diag!(diag: ShmDiagRecord)
    mut i: UInt64 = 0_u64
    n = @diags.size.to_u64
    while i < n
      if @diags[i].vm_id == diag.vm_id
        @diags[i] = diag.clone
        return
      end
      i += 1_u64
    end
    @diags.push!(diag.clone)
  end

  pub def get_shm_diag(vm_id: StrView) -> Option[ShmDiagRecord]
    mut i: UInt64 = 0_u64
    n = @diags.size.to_u64
    while i < n
      if @diags[i].vm_id == vm_id
        return Some(@diags[i].clone)
      end
      i += 1_u64
    end
    None
  end

  # Idempotent VM registration: preserves existing `vsock_cid` when re-registered without a new CID.
  pub def register_vm!(vm_id: StrView, params: RegisterVmParams) -> Result[RegisteredVm, String]
    if !cfg.is_valid_vm_id?(vm_id)
      return Err("invalid vm_id")
    end

    shm_mib = cfg.clamp_shm_size_mib(params.shm_size_mib)
    q_cnt = cfg.clamp_queue_count(params.queue_count)
    weight = sched.drr_clamp_weight(params.drr_weight)
    raw_hard_mib = if params.vram_hard_mib == 0_u64 then @host_cfg.vram_hard_mib else params.vram_hard_mib end
    hard_mib = if raw_hard_mib > MAX_VRAM_POLICY_MIB then MAX_VRAM_POLICY_MIB else raw_hard_mib end
    raw_soft_mib = if params.vram_soft_mib == 0_u64 then @host_cfg.vram_soft_mib else params.vram_soft_mib end
    soft_mib = ledger.clamp_soft_limit(raw_soft_mib, hard_mib)
    hard_bytes = vram_mib_to_bytes_capped(hard_mib)
    soft_bytes = vram_mib_to_bytes_capped(soft_mib)

    selected_gpu = match gpu.select_best_gpu_index(@gpus, params.gpu_index)
      when Some(idx) then idx
      when None      then 0_u32
    end

    resolved_shm = match params.shm_path
      when Some(p) then if p.empty? then @host_cfg.shm_file_for_vm(vm_id) else p.clone end
      when None    then @host_cfg.shm_file_for_vm(vm_id)
    end
    if !cfg.is_valid_shm_path?(resolved_shm)
      return Err("invalid shm_path")
    end

    @services.vram_ledger.register_vm!(ledger.VmVramPolicy.new(
      vm_id: vm_id.to_string,
      hard_limit_bytes: hard_bytes,
      soft_limit_bytes: soft_bytes,
      overcommit_allowed: false
    ))
    @services.drr.register_vm!(vm_id, weight)

    match find_vm_idx(vm_id)
      when Some(idx)
        # Preserve existing vsock_cid when re-register omits it (parity with control_api.rs)
        kept_cid = match params.vsock_cid
          when Some(c) then Some(c)
          when None    then @vms[idx].vsock_cid
        end
        @vms[idx].vsock_cid = kept_cid
        @vms[idx].vram_hard_mib = hard_mib
        @vms[idx].vram_soft_mib = soft_mib
        @vms[idx].drr_weight = weight
        return Ok(@vms[idx].clone)
      when None
        if !vm_registry_can_add?(@vms.size.to_u64)
          return Err("max registered VMs reached")
        end
        entry = RegisteredVm.new(
          vm_id: vm_id.to_string,
          shm_path: take resolved_shm,
          shm_size_mib: shm_mib,
          queue_count: q_cnt,
          gpu_index: selected_gpu,
          vsock_cid: params.vsock_cid,
          sandbox_mode: @host_cfg.sandbox_mode,
          worker_pid: None,
          vram_hard_mib: hard_mib,
          vram_soft_mib: soft_mib,
          drr_weight: weight
        )
        @vms.push!(entry.clone)
        Ok(entry)
    end
  end

  pub def update_vram_policy!(vm_id: StrView, hard_mib_in: UInt64, soft_mib_in: UInt64) -> Result[ledger.VmVramSnapshot, String]
    if !cfg.is_valid_vm_id?(vm_id)
      return Err("invalid vm_id")
    end
    idx = match find_vm_idx(vm_id)
      when Some(i) then i
      when None    then return Err("vm not found")
    end
    hard_mib = if hard_mib_in > MAX_VRAM_POLICY_MIB then MAX_VRAM_POLICY_MIB else hard_mib_in end
    soft_mib = ledger.clamp_soft_limit(soft_mib_in, hard_mib)
    @vms[idx].vram_hard_mib = hard_mib
    @vms[idx].vram_soft_mib = soft_mib
    _ = @services.vram_ledger.update_vm_policy!(vm_id, vram_mib_to_bytes_capped(hard_mib), vram_mib_to_bytes_capped(soft_mib), false)
    match @services.vram_ledger.snapshot(vm_id)
      when Some(snap) then Ok(snap)
      when None       then Err("vram snapshot unavailable")
    end
  end

  pub def unregister_vm!(vm_id: StrView) -> Bool
    match find_vm_idx(vm_id)
      when None then false
      when Some(idx)
        last = @vms.size.to_u64 - 1_u64
        if idx != last
          @vms[idx] = @vms[last].clone
        end
        _ = @vms.pop!
        _ = @services.vram_ledger.unregister_vm!(vm_id)
        _ = @services.drr.unregister_vm!(vm_id)
        # Remove diag entry if present
        mut di: UInt64 = 0_u64
        while di < @diags.size.to_u64
          if @diags[di].vm_id == vm_id
            dl = @diags.size.to_u64 - 1_u64
            if di != dl
              @diags[di] = @diags[dl].clone
            end
            _ = @diags.pop!
            break
          end
          di += 1_u64
        end
        true
    end
  end
end

# ============================================================================
# 4. HTTP/1.1 Request Parser, Constant-Time Auth & JSON Route Dispatcher
# ============================================================================

pub struct HttpRequest
  method: String
  path: String
  secret_header: Option[String]
  body: String
end

pub struct HttpResponse
  status: UInt16
  reason: String
  body_json: String
end

impl HttpResponse
  pub def json(status: UInt16, reason: StrView, body: StrView) -> HttpResponse
    HttpResponse.new(status: status, reason: reason.to_string, body_json: body.to_string)
  end

  pub def error(status: UInt16, reason: StrView, msg: StrView) -> HttpResponse
    mut jb = json.JsonBuilder.object
    jb.kv_str!("error", msg)
    HttpResponse.new(status: status, reason: reason.to_string, body_json: jb.finish_object!)
  end

  pub def to_http_wire -> String
    body_len = @body_json.size
    "HTTP/1.1 #{@status} #{@reason}\r\nContent-Type: application/json\r\nContent-Length: #{body_len}\r\nConnection: close\r\n\r\n#{@body_json}"
  end
end

def ascii_lower_byte(b: UInt8) -> UInt8
  if b >= 65_u8 && b <= 90_u8 then b + 32_u8 else b end
end

def ascii_eq_ignore_case?(a: StrView, b: StrView) -> Bool
  return false if a.size != b.size
  mut i: Int64 = 0
  n = a.size
  while i < n
    return false if ascii_lower_byte(a.byte_at(i)) != ascii_lower_byte(b.byte_at(i))
    i += 1
  end
  true
end

def trim_ascii(s: StrView) -> StrView
  mut lo: Int64 = 0
  mut hi: Int64 = s.size
  while lo < hi && (s.byte_at(lo) == 32_u8 || s.byte_at(lo) == 9_u8 || s.byte_at(lo) == 13_u8 || s.byte_at(lo) == 10_u8)
    lo += 1
  end
  while hi > lo && (s.byte_at(hi - 1) == 32_u8 || s.byte_at(hi - 1) == 9_u8 || s.byte_at(hi - 1) == 13_u8 || s.byte_at(hi - 1) == 10_u8)
    hi -= 1
  end
  s.slice(lo, hi)
end

def find_header_body_split(raw: StrView) -> Int64
  n = raw.size
  mut i: Int64 = 0
  while i + 3 < n
    if raw.byte_at(i) == 13_u8 && raw.byte_at(i + 1) == 10_u8 && raw.byte_at(i + 2) == 13_u8 && raw.byte_at(i + 3) == 10_u8
      return i
    end
    i += 1
  end
  -1
end

pub def parse_http_request(raw: StrView) -> Result[HttpRequest, String]
  if !http_request_len_allowed?(raw.size.to_u64)
    return Err("HTTP request size out of bounds (max 64 KiB)")
  end
  split = find_header_body_split(raw)
  head = if split >= 0 then raw.slice(0, split) else raw end
  body = if split >= 0 && split + 4 <= raw.size then raw.slice(split + 4, raw.size).to_string else "" end

  # Split request line
  mut first_nl: Int64 = head.size
  mut i: Int64 = 0
  while i < head.size
    if head.byte_at(i) == 10_u8
      first_nl = i
      break
    end
    i += 1
  end
  req_line = trim_ascii(head.slice(0, first_nl))

  # Parse METHOD SP PATH SP HTTP/...
  mut sp1: Int64 = -1
  mut sp2: Int64 = -1
  mut k: Int64 = 0
  while k < req_line.size
    if req_line.byte_at(k) == 32_u8
      if sp1 < 0
        sp1 = k
      elsif sp2 < 0
        sp2 = k
        break
      end
    end
    k += 1
  end
  if sp1 <= 0
    return Err("malformed HTTP request line")
  end
  method = req_line.slice(0, sp1).to_string
  raw_path = if sp2 > sp1 then req_line.slice(sp1 + 1, sp2) else req_line.slice(sp1 + 1, req_line.size) end
  # Strip query string if any
  mut q_pos: Int64 = raw_path.size
  mut qi: Int64 = 0
  while qi < raw_path.size
    if raw_path.byte_at(qi) == 63_u8
      q_pos = qi
      break
    end
    qi += 1
  end
  path_str = raw_path.slice(0, q_pos).to_string

  # Scan headers for X-Helios-Secret
  mut secret_hdr: Option[String] = None
  mut pos: Int64 = first_nl + 1
  while pos < head.size
    mut nl: Int64 = head.size
    mut p: Int64 = pos
    while p < head.size
      if head.byte_at(p) == 10_u8
        nl = p
        break
      end
      p += 1
    end
    line = trim_ascii(head.slice(pos, nl))
    mut colon: Int64 = -1
    mut c: Int64 = 0
    while c < line.size
      if line.byte_at(c) == 58_u8
        colon = c
        break
      end
      c += 1
    end
    if colon > 0
      h_name = trim_ascii(line.slice(0, colon))
      h_val = trim_ascii(line.slice(colon + 1, line.size))
      if ascii_eq_ignore_case?(h_name, "x-helios-secret")
        secret_hdr = Some(h_val.to_string)
      end
    end
    pos = nl + 1
  end

  Ok(HttpRequest.new(
    method: take method,
    path: take path_str,
    secret_header: take secret_hdr,
    body: take body
  ))
end

pub def verify_control_secret?(expected_secret: StrView, provided_header: Option[String]) -> Bool
  return true if expected_secret.empty?
  match provided_header
    when None      then false
    when Some(val) then crypto.ct_eq?(expected_secret.as_bytes, val.as_bytes)
  end
end

def render_health_json(reg: VmRegistry) -> String
  mut any_cuda = false
  mut i: UInt64 = 0_u64
  while i < reg.gpus.size.to_u64
    if reg.gpus[i].cuda_available
      any_cuda = true
      break
    end
    i += 1_u64
  end
  mut jb = json.JsonBuilder.object
  jb.kv_str!("status", "ok")
  jb.kv_i64!("gpu_count", reg.gpus.size.to_i64)
  jb.kv_i64!("active_vms", reg.vms.size.to_i64)
  jb.kv_str!("sandbox_mode", cfg.sandbox_mode_name(reg.host_cfg.sandbox_mode))
  jb.kv_bool!("cuda_available", any_cuda)
  jb.finish_object!
end

def render_gpus_json(reg: VmRegistry) -> String
  bda_ok = reg.host_cfg.bda_allowed?
  mut arr = json.JsonArrayBuilder.new
  mut i: UInt64 = 0_u64
  while i < reg.gpus.size.to_u64
    g = reg.gpus[i]
    mut gb = json.JsonBuilder.object
    gb.kv_i64!("gpu_index", g.index.to_i64)
    gb.kv_null!("pci_bus")
    gb.kv_str!("device_name", g.name)
    gb.kv_str!("vendor", cfg.gpu_vendor_name(g.vendor))
    gb.kv_i64!("vendor_id", g.vendor_id.to_i64)
    gb.kv_i64!("device_id", g.device_id.to_i64)
    gb.kv_i64!("api_version", g.api_version.to_i64)
    gb.kv_i64!("vram_bytes", g.vram_total_bytes.to_i64)
    gb.kv_bool!("supports_external_memory_host", g.supports_external_memory_host)
    gb.kv_bool!("supports_robustness2", g.supports_robustness2)
    gb.kv_bool!("supports_device_fault", g.supports_device_fault)
    gb.kv_bool!("bda_allowed", bda_ok)
    arr.push_raw!(gb.finish_object!)
    i += 1_u64
  end
  arr.finish!
end

def render_vm_json(vm: RegisteredVm, reg: VmRegistry) -> String
  mut vb = json.JsonBuilder.object
  vb.kv_str!("vm_id", vm.vm_id)
  vb.kv_str!("shm_path", vm.shm_path)
  vb.kv_i64!("shm_size_mib", vm.shm_size_mib.to_i64)
  match vm.vsock_cid
    when Some(cid) then vb.kv_i64!("vsock_cid", cid.to_i64)
    when None      then vb.kv_null!("vsock_cid")
  end
  vb.kv_i64!("gpu_index", vm.gpu_index.to_i64)
  vb.kv_str!("mode", cfg.sandbox_mode_name(vm.sandbox_mode))
  match vm.worker_pid
    when Some(p) then vb.kv_i64!("pid", p)
    when None    then vb.kv_i64!("pid", os.pid)
  end
  match reg.services.vram_ledger.snapshot(vm.vm_id)
    when Some(snap)
      vb.kv_i64!("vram_used_bytes", snap.used_bytes.to_i64)
      vb.kv_i64!("vram_soft_limit_bytes", snap.soft_limit_bytes.to_i64)
      vb.kv_i64!("vram_hard_limit_bytes", snap.hard_limit_bytes.to_i64)
      vb.kv_i64!("pressure_level", snap.pressure_level_u32.to_i64)
    when None
      vb.kv_i64!("vram_used_bytes", 0)
      vb.kv_i64!("vram_soft_limit_bytes", (vm.vram_soft_mib * 1048576_u64).to_i64)
      vb.kv_i64!("vram_hard_limit_bytes", (vm.vram_hard_mib * 1048576_u64).to_i64)
      vb.kv_i64!("pressure_level", 0)
  end
  vb.finish_object!
end

def render_vms_json(reg: VmRegistry) -> String
  mut arr = json.JsonArrayBuilder.new
  mut i: UInt64 = 0_u64
  while i < reg.vms.size.to_u64
    arr.push_raw!(render_vm_json(reg.vms[i], reg))
    i += 1_u64
  end
  arr.finish!
end

def render_shm_diag_json(d: ShmDiagRecord) -> String
  mut sb = json.JsonBuilder.object
  sb.kv_i64!("host_heartbeat_ns", d.host_heartbeat_ns.to_i64)
  sb.kv_i64!("sticky_device_lost", d.sticky_device_lost.to_i64)
  sb.kv_i64!("first_async_error_vk_result", d.first_async_error_vk_result.to_i64)
  sb.kv_i64!("first_async_error_seq", d.first_async_error_seq.to_i64)
  sb.kv_i64!("first_async_error_queue_op", d.first_async_error_queue_op.to_i64)
  sb.kv_i64!("async_error_count", d.async_error_count.to_i64)
  sb.kv_i64!("vram_used_bytes", d.vram_used_bytes.to_i64)
  sb.kv_i64!("vram_pressure_level", d.vram_pressure_level.to_i64)
  sb.kv_i64!("last_present_complete_id", d.last_present_complete_id.to_i64)
  sb.kv_i64!("last_present_timestamp_ns", d.last_present_timestamp_ns.to_i64)
  sb.kv_i64!("encoder_queue_depth", d.encoder_queue_depth.to_i64)
  sb.kv_i64!("last_encode_us", d.last_encode_us.to_i64)

  mut q_arr = json.JsonArrayBuilder.new
  mut qi: UInt64 = 0_u64
  while qi < d.queues.size.to_u64
    q = d.queues[qi]
    mut qb = json.JsonBuilder.object
    qb.kv_i64!("queue_id", q.queue_id.to_i64)
    qb.kv_i64!("cmd_head", q.cmd_head.to_i64)
    qb.kv_i64!("cmd_tail", q.cmd_tail.to_i64)
    qb.kv_i64!("cmd_pending_bytes", q.cmd_pending_bytes.to_i64)
    qb.kv_i64!("produced_cmd_seq", q.produced_cmd_seq.to_i64)
    qb.kv_i64!("consumed_cmd_seq", q.consumed_cmd_seq.to_i64)
    qb.kv_i64!("comp_head", q.comp_head.to_i64)
    qb.kv_i64!("comp_tail", q.comp_tail.to_i64)
    qb.kv_i64!("comp_pending_bytes", q.comp_pending_bytes.to_i64)
    qb.kv_i64!("produced_comp_seq", q.produced_comp_seq.to_i64)
    qb.kv_i64!("consumed_comp_seq", q.consumed_comp_seq.to_i64)
    q_arr.push_raw!(qb.finish_object!)
    qi += 1_u64
  end

  mut root = json.JsonBuilder.object
  root.kv_str!("vm_id", d.vm_id)
  root.kv_i64!("now_monotonic_ms", d.now_monotonic_ms.to_i64)
  root.kv_i64!("host_state", d.host_state.to_i64)
  root.kv_i64!("guest_state", d.guest_state.to_i64)
  root.kv_i64!("queue_count", d.queue_count.to_i64)
  root.kv_i64!("session_epoch", d.session_epoch.to_i64)
  root.kv_i64!("active_features", d.active_features.to_i64)
  root.kv_raw!("status_block", sb.finish_object!)
  root.kv_raw!("queues", q_arr.finish!)
  root.finish_object!
end

pub def handle_http_request!(mut reg: VmRegistry, req: HttpRequest) -> HttpResponse
  is_mutating = req.method == "POST" || req.method == "DELETE" || req.method == "PUT"
  if mutating_http_method_requires_secret?(is_mutating, reg.host_cfg.control_secret.size > 0)
    if !verify_control_secret?(reg.host_cfg.control_secret, req.secret_header)
      return HttpResponse.error(401_u16, "Unauthorized", "missing or invalid X-Helios-Secret")
    end
  end

  if req.method == "GET" && req.path == "/v1/health"
    return HttpResponse.json(200_u16, "OK", render_health_json(reg))
  end

  if req.method == "GET" && req.path == "/v1/gpus"
    return HttpResponse.json(200_u16, "OK", render_gpus_json(reg))
  end

  if req.method == "GET" && req.path == "/v1/vms"
    return HttpResponse.json(200_u16, "OK", render_vms_json(reg))
  end

  # Routes under `/v1/vms/<id>[/<action>]`
  prefix = "/v1/vms/"
  if req.path.starts_with?(prefix)
    rest = req.path.slice(prefix.size, req.path.size)
    mut slash: Int64 = -1
    mut i: Int64 = 0
    while i < rest.size
      if rest.byte_at(i) == 47_u8
        slash = i
        break
      end
      i += 1
    end

    vm_id = if slash >= 0 then rest.slice(0, slash) else rest end
    action = if slash >= 0 then rest.slice(slash + 1, rest.size) else "" end

    if !cfg.is_valid_vm_id?(vm_id)
      return HttpResponse.error(400_u16, "Bad Request", "invalid vm_id")
    end

    if req.method == "GET" && action == "shm-diag"
      match reg.get_shm_diag(vm_id)
        when Some(d) then return HttpResponse.json(200_u16, "OK", render_shm_diag_json(d))
        when None    then return HttpResponse.error(404_u16, "Not Found", "no SHM diagnostics for vm")
      end
    end

    if req.method == "POST" && action == "register"
      shm_path_opt = json.get_str(req.body, "shm_path")
      shm_mib = match json.get_i64(req.body, "shm_size_mib")
        when Some(v) then if v > 0 then v.to_u64 else reg.host_cfg.shm_size_mib end
        when None    then reg.host_cfg.shm_size_mib
      end
      q_cnt = match json.get_i64(req.body, "queues")
        when Some(v) then if v > 0 && v <= 32 then v.to_u32 else reg.host_cfg.queue_count end
        when None
          match json.get_i64(req.body, "queue_count")
            when Some(v) then if v > 0 && v <= 32 then v.to_u32 else reg.host_cfg.queue_count end
            when None    then reg.host_cfg.queue_count
          end
      end
      gpu_idx = match json.get_i64(req.body, "gpu_index")
        when Some(v) then if v >= 0 && v <= 64 then Some(v.to_u32) else None end
        when None    then None
      end
      cid = match json.get_i64(req.body, "vsock_cid")
        when Some(v) then if v > 0 && v <= 4294967295 then Some(v.to_u32) else None end
        when None    then None
      end
      hard_mib = match json.get_i64(req.body, "vram_hard_mb")
        when Some(v) then if v > 0 then v.to_u64 else reg.host_cfg.vram_hard_mib end
        when None
          match json.get_i64(req.body, "vram_hard_mib")
            when Some(v) then if v > 0 then v.to_u64 else reg.host_cfg.vram_hard_mib end
            when None    then reg.host_cfg.vram_hard_mib
          end
      end
      soft_mib = match json.get_i64(req.body, "vram_soft_mb")
        when Some(v) then if v > 0 then v.to_u64 else reg.host_cfg.vram_soft_mib end
        when None
          match json.get_i64(req.body, "vram_soft_mib")
            when Some(v) then if v > 0 then v.to_u64 else reg.host_cfg.vram_soft_mib end
            when None    then reg.host_cfg.vram_soft_mib
          end
      end
      weight = match json.get_i64(req.body, "drr_weight")
        when Some(v) then if v >= 1 && v <= 16 then v.to_u32 else 1_u32 end
        when None    then 1_u32
      end
      params = RegisterVmParams.new(
        shm_path: take shm_path_opt,
        shm_size_mib: shm_mib,
        queue_count: q_cnt,
        gpu_index: gpu_idx,
        vsock_cid: cid,
        vram_hard_mib: hard_mib,
        vram_soft_mib: soft_mib,
        drr_weight: weight
      )
      match reg.register_vm!(vm_id, take params)
        when Ok(vm)   then return HttpResponse.json(200_u16, "OK", render_vm_json(vm, reg))
        when Err(msg) then return HttpResponse.error(400_u16, "Bad Request", msg)
      end
    end

    if req.method == "POST" && action == "vram-policy"
      hard_mib = match json.get_i64(req.body, "vram_hard_mb")
        when Some(v) then if v > 0 then v.to_u64 else 0_u64 end
        when None
          match json.get_i64(req.body, "hard_limit_mib")
            when Some(v) then if v > 0 then v.to_u64 else 0_u64 end
            when None    then 0_u64
          end
      end
      soft_mib = match json.get_i64(req.body, "vram_soft_mb")
        when Some(v) then if v > 0 then v.to_u64 else 0_u64 end
        when None
          match json.get_i64(req.body, "soft_limit_mib")
            when Some(v) then if v > 0 then v.to_u64 else 0_u64 end
            when None    then 0_u64
          end
      end
      if hard_mib == 0_u64
        return HttpResponse.error(400_u16, "Bad Request", "hard_limit_mib must be > 0")
      end
      match reg.update_vram_policy!(vm_id, hard_mib, soft_mib)
        when Ok(snap)
          mut jb = json.JsonBuilder.object
          jb.kv_str!("vm_id", snap.vm_id)
          jb.kv_i64!("used_bytes", snap.used_bytes.to_i64)
          jb.kv_i64!("soft_limit_bytes", snap.soft_limit_bytes.to_i64)
          jb.kv_i64!("hard_limit_bytes", snap.hard_limit_bytes.to_i64)
          jb.kv_i64!("pressure_level", snap.pressure_level_u32.to_i64)
          return HttpResponse.json(200_u16, "OK", jb.finish_object!)
        when Err(msg)
          return HttpResponse.error(404_u16, "Not Found", msg)
      end
    end

    if req.method == "DELETE" && action.empty?
      if reg.unregister_vm!(vm_id)
        mut jb = json.JsonBuilder.object
        jb.kv_str!("deleted", vm_id)
        return HttpResponse.json(200_u16, "OK", jb.finish_object!)
      else
        return HttpResponse.error(404_u16, "Not Found", "vm not found")
      end
    end
  end

  HttpResponse.error(404_u16, "Not Found", "unknown route")
end

enum HttpReadOutcome =
  | Raw(String)
  | PayloadTooLarge

def read_http_request_bounded!(mut stream: net.TcpStream) -> HttpReadOutcome
  _ = stream.set_timeouts!(5000, 5000)
  mut raw_buf = Array[UInt8].new
  mut chunk = Array[UInt8].new
  mut done = false
  # Allow reading up to MAX_HTTP_REQUEST_BYTES + 1 so oversized payloads trigger 413 cleanly
  max_read_bytes = MAX_HTTP_REQUEST_BYTES + 1_u64
  while !done && raw_buf.size.to_u64 < max_read_bytes
    rem = (max_read_bytes - raw_buf.size.to_u64).to_i64
    want = if rem > 4096 then 4096 else rem end
    n = match stream.read!(mut chunk, want)
      when Ok(k)  then k
      when Err(_) then break
    end
    break if n <= 0
    mut i: Int64 = 0
    while i < n
      raw_buf.push!(chunk[i])
      i += 1
    end
    if raw_buf.size.to_u64 > MAX_HTTP_REQUEST_BYTES
      return HttpReadOutcome::PayloadTooLarge
    end
    mut cur_str = String.with_capacity(raw_buf.size.to_i64)
    mut s: UInt64 = 0_u64
    while s < raw_buf.size.to_u64
      cur_str.push_byte!(raw_buf[s])
      s += 1_u64
    end
    split = find_header_body_split(cur_str)
    if split >= 0
      mut expected_body: UInt64 = 0_u64
      head_sv = cur_str.slice(0, split)
      mut p: Int64 = 0
      while p < head_sv.size
        mut nl: Int64 = head_sv.size
        mut q: Int64 = p
        while q < head_sv.size
          if head_sv.byte_at(q) == 10_u8
            nl = q
            break
          end
          q += 1
        end
        line = trim_ascii(head_sv.slice(p, nl))
        if line.size > 15 && ascii_eq_ignore_case?(line.slice(0, 15), "content-length:")
          val_sv = trim_ascii(line.slice(15, line.size))
          match cfg.parse_u64_decimal(val_sv)
            when Some(cl)
              hdr_len = (split + 4).to_u64
              if cl > MAX_HTTP_REQUEST_BYTES || hdr_len + cl > MAX_HTTP_REQUEST_BYTES
                return HttpReadOutcome::PayloadTooLarge
              end
              expected_body = cl
            when None
              return HttpReadOutcome::PayloadTooLarge
          end
        end
        p = nl + 1
      end
      have_body = (cur_str.size - (split + 4)).to_u64
      if have_body >= expected_body
        done = true
      end
    end
  end
  if raw_buf.size.to_u64 > MAX_HTTP_REQUEST_BYTES
    return HttpReadOutcome::PayloadTooLarge
  end
  mut full = String.with_capacity(raw_buf.size.to_i64)
  mut k: UInt64 = 0_u64
  while k < raw_buf.size.to_u64
    full.push_byte!(raw_buf[k])
    k += 1_u64
  end
  HttpReadOutcome::Raw(take full)
end

# Serves a single accepted HTTP/1.1 connection cleanly (used by both daemon loop and live loopback tests).
pub def serve_http_connection!(mut stream: net.TcpStream, mut reg: VmRegistry) -> Result[UInt16, String]
  resp = match read_http_request_bounded!(mut stream)
    when HttpReadOutcome::PayloadTooLarge
      HttpResponse.error(413_u16, "Payload Too Large", "HTTP request exceeds 64 KiB limit")
    when HttpReadOutcome::Raw(full)
      match parse_http_request(full)
        when Ok(req)  then handle_http_request!(mut reg, take req)
        when Err(msg) then HttpResponse.error(400_u16, "Bad Request", msg)
      end
  end
  wire = resp.to_http_wire
  match stream.write_all_str!(wire)
    when Ok(_)  then Ok(resp.status)
    when Err(e) then Err("http write failed: #{e.message}")
  end
end

# Non-blocking-lock HTTP handler: reads HTTP bytes and writes response OUTSIDE `locked_reg.lock!`,
# acquiring the mutex ONLY for the microsecond JSON route dispatch.
pub def serve_http_connection_locked!(
  mut stream: net.TcpStream,
  mut locked_reg: sync_mu.Locked[VmRegistry]
) -> Result[UInt16, String]
  resp = match read_http_request_bounded!(mut stream)
    when HttpReadOutcome::PayloadTooLarge
      HttpResponse.error(413_u16, "Payload Too Large", "HTTP request exceeds 64 KiB limit")
    when HttpReadOutcome::Raw(full)
      match parse_http_request(full)
        when Ok(req)
          locked_reg.lock! do |mut reg|
            handle_http_request!(mut reg, take req)
          end
        when Err(msg)
          HttpResponse.error(400_u16, "Bad Request", msg)
      end
  end
  wire = resp.to_http_wire
  res = match stream.write_all_str!(wire)
    when Ok(_)  then Ok(resp.status)
    when Err(e) then Err("http write failed: #{e.message}")
  end
  stream.close!
  res
end

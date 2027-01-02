# Helios Host — VM Registry, SHM Diagnostics (`ShmDiagSnapshot`) & HTTP/1.1 Control-Plane Routes
# Owns:    VmRegistry lifecycle (register/unregister/vram-policy/shm-diag), live SHM worker queue, JSON route dispatch
# Flow:    TCP control listener -> control_http.read_http_request_bounded! -> control_api.handle_http_request! -> VmRegistry
# Failure: invalid vm_id/body returns HTTP 400; missing X-Helios-Secret returns 401; unknown VM/route returns 404; >64 KiB returns 413
# Debug:   HELIOS_DEBUG=shm|rpc logs VM registration, SHM formatting errors, and route failures via helios_proto.debug_trace

module HeliosHostControlApi

import std.data.json as json
import std.io.fs as fs
import std.net as net
import std.os as os
import std.sync.mutex as sync_mu
import config as cfg
import control_http as chttp
import vram_ledger as ledger
import scheduler as sched
import cache as cache
import gpu_backend as gpu
import session as sess
import diag_probe as diag
import helios_proto.debug_trace as dt
import helios_shm.constants as shm_c
import helios_shm.geometry as shm_geom
import helios_shm.layout as shm_layout
import helios_shm.region as shm_region

# ============================================================================
# 1. Constants, Re-Exports & Verified Registry Kernels
# ============================================================================

pub const MAX_HTTP_REQUEST_BYTES: UInt64 = chttp.MAX_HTTP_REQUEST_BYTES
pub const MAX_REGISTERED_VMS: UInt64 = 256_u64
pub const MAX_VRAM_POLICY_MIB: UInt64 = 1048576_u64    # 1 TiB cap (prevents mib * 1 MiB overflow)
pub const MAX_CONCURRENT_STREAM_CONNS: UInt64 = 64_u64

pub type HttpRequest = chttp.HttpRequest
pub type HttpResponse = chttp.HttpResponse

pub def http_request_len_allowed?(len: UInt64) -> Bool = chttp.http_request_len_allowed?(len)
pub def control_status_is_success?(status: UInt16) -> Bool = chttp.control_status_is_success?(status)
pub def mutating_http_method_requires_secret?(is_mutating: Bool, secret_configured: Bool) -> Bool = chttp.mutating_http_method_requires_secret?(is_mutating, secret_configured)
pub def parse_http_request(raw: StrView) -> Result[HttpRequest, String] = chttp.parse_http_request(raw)
pub def verify_control_secret?(expected_secret: StrView, provided_header: Option[String]) -> Bool = chttp.verify_control_secret?(expected_secret, provided_header)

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
  irq_sock_path: Option[String]
  wddm_mode: Bool
  gpu_counters: sess.GpuExecCounters
end

impl Clone for RegisteredVm
  pub def clone -> RegisteredVm
    irq_copy = match @irq_sock_path
      when Some(p) then Some(p.clone)
      when None    then None
    end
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
      drr_weight: @drr_weight,
      irq_sock_path: take irq_copy,
      wddm_mode: @wddm_mode,
      gpu_counters: @gpu_counters.clone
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
  faulted_queues_mask: UInt64
  active_contexts: UInt64
  max_contexts: UInt64
  context_cap_rejections: UInt64
  queues: Array[QueueDiagRecord]
end

impl Clone for ShmDiagRecord
  pub def clone -> ShmDiagRecord
    mut q_copy = Array[QueueDiagRecord].with_capacity(@queues.size)
    for i in 0_u64...@queues.size.to_u64
      q_copy.push!(@queues[i].clone)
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
      faulted_queues_mask: @faulted_queues_mask,
      active_contexts: @active_contexts,
      max_contexts: @max_contexts,
      context_cap_rejections: @context_cap_rejections,
      queues: take q_copy
    )
  end
end

pub def read_shm_diag_from_views_with_faults(
  vm_id: StrView,
  sb_view: shm_layout.SuperblockView,
  status_view: shm_layout.StatusBlockView,
  faulted_queues_mask: UInt64
) -> ShmDiagRecord
  q_cnt = sb_view.queue_count
  q_off = sb_view.queue_table_offset
  q_stride = sb_view.queue_ctrl_stride.to_u64
  base = sb_view.addr
  mut q_list = Array[QueueDiagRecord].new
  max_q = if q_cnt > 64_u32 then 64_u32 else q_cnt end
  if q_stride >= 512_u64
    for q in 0_u32...max_q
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
    faulted_queues_mask: faulted_queues_mask,
    active_contexts: 0_u64,
    max_contexts: sess.MAX_VM_CONTEXTS,
    context_cap_rejections: 0_u64,
    queues: take q_list
  )
end

pub def read_shm_diag_from_views(
  vm_id: StrView,
  sb_view: shm_layout.SuperblockView,
  status_view: shm_layout.StatusBlockView
) -> ShmDiagRecord
  read_shm_diag_from_views_with_faults(vm_id, sb_view, status_view, 0_u64)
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
  irq_sock_path: Option[String]
  wddm_mode: Bool
end

pub struct PendingShmWorker
  vm_id: String
  shm_path: String
  gpu_index: UInt32
  queue_count: UInt32
  session_epoch: UInt64
  host_sess: shm_region.ShmHostSession
end

struct ActiveShmWorker
  vm_id: String
  session_epoch: UInt64
  stop_requested: Bool
end

def parent_dir_of(path: StrView) -> StrView
  mut last_slash: Int64 = -1
  for i in 0...path.size
    if path.byte_at(i) == 47_u8
      last_slash = i
    end
  end
  if last_slash <= 0 then "" else path.slice(0, last_slash) end
end

# Computes a valid `ShmLayoutConfig` for any clamped `(shm_bytes, queue_count)` with unique
# `session_epoch`, gating `FEAT_CUDA_PROXY` on `cuda_available` (never advertising CUDA on AMD/Intel).
pub def build_shm_layout_config_for_caps(shm_bytes: UInt64, queue_count: UInt32, cuda_available: Bool) -> shm_geom.ShmLayoutConfig
  q_cnt = cfg.clamp_queue_count(queue_count)
  cuda_bit = if cuda_available then shm_c.FEAT_CUDA_PROXY else 0_u64 end
  feats = shm_c.FEAT_COHERENT_SHM |
          shm_c.FEAT_MULTI_QUEUE |
          shm_c.FEAT_ZERO_COPY_PRESENT |
          shm_c.FEAT_VRAM_PRESSURE |
          shm_c.FEAT_TIMELINE_SLOTS |
          cuda_bit |
          shm_c.FEAT_BULK_ARENA
  epoch = shm_region.generate_unique_session_epoch
  q_u64 = q_cnt.to_u64

  # Select largest ring + bulk tier that leaves headroom for COHERENT_SHM heap
  mut cmd_cap = shm_c.DEFAULT_CMD_RING_CAP   # 2 MiB
  mut comp_cap = shm_c.DEFAULT_COMP_RING_CAP # 256 KiB
  mut bulk_per_q = shm_c.DEFAULT_BULK_PER_QUEUE # 8 MiB
  mut coh_align = shm_c.HUGE_PAGE_SIZE.to_u32

  if shm_bytes < 16_777_216_u64 || (q_u64 * (cmd_cap + comp_cap + bulk_per_q) + 16_777_216_u64) > shm_bytes
    bulk_per_q = 2_097_152_u64 # 2 MiB
  end
  if (q_u64 * (cmd_cap + comp_cap + bulk_per_q) + 8_388_608_u64) > shm_bytes
    cmd_cap = 262_144_u64      # 256 KiB
    comp_cap = 65_536_u64      # 64 KiB
    bulk_per_q = 524_288_u64   # 512 KiB
    coh_align = shm_c.PAGE_SIZE.to_u32
  end
  if (q_u64 * (cmd_cap + comp_cap + bulk_per_q) + 4_194_304_u64) > shm_bytes
    cmd_cap = shm_c.MIN_RING_CAPACITY
    comp_cap = shm_c.MIN_RING_CAPACITY
    bulk_per_q = 262_144_u64   # 256 KiB
    coh_align = shm_c.PAGE_SIZE.to_u32
  end

  shm_geom.ShmLayoutConfig.new(
    total_shm_size: shm_bytes,
    queue_count: q_cnt,
    cmd_ring_capacity: cmd_cap,
    comp_ring_capacity: comp_cap,
    bulk_per_queue_bytes: bulk_per_q,
    coherent_heap_align: coh_align,
    host_features: feats,
    doorbell_mode: shm_c.DOORBELL_MODE_SPIN_POLL,
    spin_budget_ns: shm_c.DEFAULT_SPIN_BUDGET_NS,
    session_epoch: epoch
  )
end

pub def build_shm_layout_config(shm_bytes: UInt64, queue_count: UInt32) -> shm_geom.ShmLayoutConfig
  build_shm_layout_config_for_caps(shm_bytes, queue_count, true)
end

pub struct VmRegistry
  host_cfg: cfg.HostConfig
  gpus: Array[gpu.HostGpuInfo]
  vms: Array[RegisteredVm]
  diags: Array[ShmDiagRecord]
  pending_shm_workers: Array[PendingShmWorker]
  active_shm_workers: Array[ActiveShmWorker]
  services: sess.HostServices
  debug_traces: diag.VmDebugTraceTable
  active_stream_conns: UInt64
  cuda_available: Bool
end

impl VmRegistry
  pub def create(take host_cfg: cfg.HostConfig, take gpus: Array[gpu.HostGpuInfo]) -> VmRegistry
    mut total_vram: UInt64 = 0_u64
    mut any_cuda = false
    for g_i in 0_u64...gpus.size.to_u64
      if gpus[g_i].cuda_available
        any_cuda = true
      end
    end
    match gpu.select_best_gpu_index(gpus, host_cfg.gpu_index)
      when Some(sel)
        for i in 0_u64...gpus.size.to_u64
          if gpus[i].index == sel
            total_vram = gpus[i].vram_total_bytes
            break
          end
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
      pending_shm_workers: Array[PendingShmWorker].new,
      active_shm_workers: Array[ActiveShmWorker].new,
      services: sess.HostServices.create(auth_sec, total_vram, reserve),
      debug_traces: diag.VmDebugTraceTable.create,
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
    for i in 0_u64...@vms.size.to_u64
      if @vms[i].vm_id == vm_id
        return Some(i)
      end
    end
    None
  end

  pub def find_vm(vm_id: StrView) -> Option[RegisteredVm]
    match find_vm_idx(vm_id)
      when Some(i) then Some(@vms[i].clone)
      when None    then None
    end
  end

  pub def set_vm_gpu_counters!(vm_id: StrView, c: sess.GpuExecCounters)
    match find_vm_idx(vm_id)
      when Some(idx) then @vms[idx].gpu_counters = c.clone
      when None      then ()
    end
  end

  pub def set_shm_diag!(diag: ShmDiagRecord)
    for i in 0_u64...@diags.size.to_u64
      if @diags[i].vm_id == diag.vm_id
        @diags[i] = diag.clone
        return
      end
    end
    @diags.push!(diag.clone)
  end

  pub def get_shm_diag(vm_id: StrView) -> Option[ShmDiagRecord]
    for i in 0_u64...@diags.size.to_u64
      if @diags[i].vm_id == vm_id
        return Some(@diags[i].clone)
      end
    end
    None
  end

  def has_active_shm_worker?(vm_id: StrView) -> Bool
    for i in 0_u64...@active_shm_workers.size.to_u64
      if @active_shm_workers[i].vm_id == vm_id && !@active_shm_workers[i].stop_requested
        return true
      end
    end
    false
  end

  # Pops the next formatted `PendingShmWorker` for the SHM supervisor thread to spawn.
  pub def take_pending_shm_worker! -> Option[PendingShmWorker]
    return None if @pending_shm_workers.empty?
    @pending_shm_workers.pop!
  end

  # Returns true once `DELETE /v1/vms/<id>` has requested shutdown of `(vm_id, session_epoch)`.
  pub def shm_worker_should_stop?(vm_id: StrView, session_epoch: UInt64) -> Bool
    for i in 0_u64...@active_shm_workers.size.to_u64
      if @active_shm_workers[i].vm_id == vm_id && @active_shm_workers[i].session_epoch == session_epoch
        return @active_shm_workers[i].stop_requested
      end
    end
    true
  end

  # Removes the tracking entry once a per-VM SHM poller thread has finished teardown.
  pub def mark_shm_worker_exited!(vm_id: StrView, session_epoch: UInt64)
    for i in 0_u64...@active_shm_workers.size.to_u64
      if @active_shm_workers[i].vm_id == vm_id && @active_shm_workers[i].session_epoch == session_epoch
        last = @active_shm_workers.size.to_u64 - 1_u64
        if i != last
          @active_shm_workers[i] = ActiveShmWorker.new(
            vm_id: @active_shm_workers[last].vm_id.clone,
            session_epoch: @active_shm_workers[last].session_epoch,
            stop_requested: @active_shm_workers[last].stop_requested
          )
        end
        _ = @active_shm_workers.pop!
        return
      end
    end
  end

  # Formats the backing SHM file (`"HLOS"` superblock + queues + BulkArena + StatusBlock)
  # synchronously (preserving existing inode/mmap when size already matches so Hyperion's
  # IVSHMEM BAR2 mapping stays live!) and queues a `PendingShmWorker` for background polling.
  def provision_vm_shm!(
    vm_id: StrView,
    shm_path: StrView,
    shm_mib: UInt64,
    q_cnt: UInt32,
    gpu_index: UInt32
  ) -> Result[Unit, String]
    return Ok(Unit) if has_active_shm_worker?(vm_id)

    parent = parent_dir_of(shm_path)
    if !parent.empty?
      _ = fs.mkdir_all(parent, 0o750_i32)
    end

    shm_bytes = cfg.shm_mib_to_bytes(shm_mib)
    # Prefer in-place open when Hyperion/backend pre-created a matching-size SHM file (no O_TRUNC!).
    mut region_opt: Option[shm_region.ShmRegion] = None
    match shm_region.ShmRegion.open_file(shm_path)
      when Ok(existing)
        if existing.len == shm_bytes
          region_opt = Some(take existing)
        end
      when Err(_) then ()
    end

    region = match take region_opt
      when Some(r) then r
      when None
        match shm_region.ShmRegion.create_file(shm_path, shm_bytes)
          when Ok(r)  then r
          when Err(_) then return Err("failed to create/map SHM backing file at #{shm_path}")
        end
    end

    layout_cfg = build_shm_layout_config_for_caps(shm_bytes, q_cnt, @cuda_available)
    host_sess = match shm_region.ShmHostSession.init(take region, layout_cfg)
      when Ok(s)  then s
      when Err(_) then return Err("failed to format HLOS SHM superblock at #{shm_path}")
    end

    epoch = host_sess.session_epoch
    # Populate initial SHM diagnostics immediately so GET /v1/vms/<id>/shm-diag returns 200 OK!
    set_shm_diag!(read_shm_diag_from_views(vm_id, host_sess.superblock, host_sess.status_block))
    @active_shm_workers.push!(ActiveShmWorker.new(
      vm_id: vm_id.to_string,
      session_epoch: epoch,
      stop_requested: false
    ))
    @pending_shm_workers.push!(PendingShmWorker.new(
      vm_id: vm_id.to_string,
      shm_path: shm_path.to_string,
      gpu_index: gpu_index,
      queue_count: q_cnt,
      session_epoch: epoch,
      host_sess: take host_sess
    ))
    Ok(Unit)
  end

  # Idempotent VM registration: preserves existing `vsock_cid` when re-registered without a new CID,
  # synchronously formats the `"HLOS"` SHM region, and queues a live SHM poller worker.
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
        match params.irq_sock_path
          when Some(p) then @vms[idx].irq_sock_path = Some(p.clone)
          when None    then ()
        end
        if params.wddm_mode then @vms[idx].wddm_mode = true end
        @services.vram_ledger.register_vm!(ledger.VmVramPolicy.new(
          vm_id: vm_id.to_string,
          hard_limit_bytes: hard_bytes,
          soft_limit_bytes: soft_bytes,
          overcommit_allowed: false
        ))
        @services.drr.register_vm!(vm_id, weight)
        if !has_active_shm_worker?(vm_id)
          shm_p_existing = @vms[idx].shm_path.clone
          shm_m_existing = @vms[idx].shm_size_mib
          q_existing = @vms[idx].queue_count
          gpu_existing = @vms[idx].gpu_index
          match provision_vm_shm!(vm_id, shm_p_existing, shm_m_existing, q_existing, gpu_existing)
            when Ok(_)    then ()
            when Err(msg) then return Err(msg)
          end
        end
        return Ok(@vms[idx].clone)
      when None
        if !vm_registry_can_add?(@vms.size.to_u64)
          return Err("max registered VMs reached")
        end
        match provision_vm_shm!(vm_id, resolved_shm, shm_mib, q_cnt, selected_gpu)
          when Ok(_)    then ()
          when Err(msg) then return Err(msg)
        end
        @services.vram_ledger.register_vm!(ledger.VmVramPolicy.new(
          vm_id: vm_id.to_string,
          hard_limit_bytes: hard_bytes,
          soft_limit_bytes: soft_bytes,
          overcommit_allowed: false
        ))
        @services.drr.register_vm!(vm_id, weight)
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
          drr_weight: weight,
          irq_sock_path: params.irq_sock_path,
          wddm_mode: params.wddm_mode,
          gpu_counters: sess.GpuExecCounters.zero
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
        @debug_traces.remove_vm!(vm_id)
        # Signal any active SHM poller worker for this VM to shut down cleanly
        for wi in 0_u64...@active_shm_workers.size.to_u64
          if @active_shm_workers[wi].vm_id == vm_id
            @active_shm_workers[wi].stop_requested = true
          end
        end
        # Mark any not-yet-spawned pending SHM session as shut down
        for pi in 0_u64...@pending_shm_workers.size.to_u64
          if @pending_shm_workers[pi].vm_id == vm_id
            @pending_shm_workers[pi].host_sess.mark_shutdown!
          end
        end
        # Remove diag entry if present
        for di in 0_u64...@diags.size.to_u64
          if @diags[di].vm_id == vm_id
            dl = @diags.size.to_u64 - 1_u64
            if di != dl
              @diags[di] = @diags[dl].clone
            end
            _ = @diags.pop!
            break
          end
        end
        true
    end
  end
end

# ============================================================================
# 4. JSON Serializers & Focused Route Handlers
# ============================================================================

def render_health_json(reg: VmRegistry) -> String
  mut any_cuda = false
  for i in 0_u64...reg.gpus.size.to_u64
    if reg.gpus[i].cuda_available
      any_cuda = true
      break
    end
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
  for i in 0_u64...reg.gpus.size.to_u64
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
  vb.kv_bool!("wddm_mode", vm.wddm_mode)
  match vm.irq_sock_path
    when Some(p) then vb.kv_str!("irq_sock_path", p)
    when None    then vb.kv_null!("irq_sock_path")
  end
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
  vb.kv_i64!("shaders_created", vm.gpu_counters.shaders_created.to_i64)
  vb.kv_i64!("pipelines_created", vm.gpu_counters.pipelines_created.to_i64)
  vb.kv_i64!("draws_executed", vm.gpu_counters.draws_executed.to_i64)
  vb.kv_i64!("dispatches_executed", vm.gpu_counters.dispatches_executed.to_i64)
  vb.kv_i64!("copies_executed", vm.gpu_counters.copies_executed.to_i64)
  vb.kv_i64!("gpu_readbacks_executed", vm.gpu_counters.gpu_readbacks_executed.to_i64)
  vb.kv_i64!("queue_submits", vm.gpu_counters.queue_submits.to_i64)
  vb.kv_i64!("wddm_presents_executed", vm.gpu_counters.wddm_presents_executed.to_i64)
  vb.kv_i64!("active_contexts", vm.gpu_counters.active_contexts.to_i64)
  vb.kv_i64!("max_contexts", vm.gpu_counters.max_contexts.to_i64)
  vb.kv_i64!("context_cap_rejections", vm.gpu_counters.context_cap_rejections.to_i64)
  fault_mask = match reg.get_shm_diag(vm.vm_id)
    when Some(sd) then sd.faulted_queues_mask
    when None     then 0_u64
  end
  vb.kv_i64!("faulted_queues_mask", fault_mask.to_i64)
  vb.finish_object!
end

def render_vms_json(reg: VmRegistry) -> String
  mut arr = json.JsonArrayBuilder.new
  for i in 0_u64...reg.vms.size.to_u64
    arr.push_raw!(render_vm_json(reg.vms[i], reg))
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
  for qi in 0_u64...d.queues.size.to_u64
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
  end

  mut root = json.JsonBuilder.object
  root.kv_str!("vm_id", d.vm_id)
  root.kv_i64!("now_monotonic_ms", d.now_monotonic_ms.to_i64)
  root.kv_i64!("host_state", d.host_state.to_i64)
  root.kv_i64!("guest_state", d.guest_state.to_i64)
  root.kv_i64!("queue_count", d.queue_count.to_i64)
  root.kv_i64!("session_epoch", d.session_epoch.to_i64)
  root.kv_i64!("active_features", d.active_features.to_i64)
  root.kv_i64!("faulted_queues_mask", d.faulted_queues_mask.to_i64)
  root.kv_i64!("active_contexts", d.active_contexts.to_i64)
  root.kv_i64!("max_contexts", d.max_contexts.to_i64)
  root.kv_i64!("context_cap_rejections", d.context_cap_rejections.to_i64)
  root.kv_raw!("status_block", sb.finish_object!)
  root.kv_raw!("queues", q_arr.finish!)
  root.finish_object!
end

def json_pos_u64_fallback(body: StrView, k1: StrView, k2: StrView, def_val: UInt64) -> UInt64
  match json.get_i64(body, k1)
    when Some(v) then if v > 0 then v.to_u64 else def_val end
    when None
      match json.get_i64(body, k2)
        when Some(v) then if v > 0 then v.to_u64 else def_val end
        when None    then def_val
      end
  end
end

def parse_register_vm_params(body: StrView, host_cfg: cfg.HostConfig) -> RegisterVmParams
  shm_path_opt = json.get_str(body, "shm_path")
  shm_mib = match json.get_i64(body, "shm_size_mib")
    when Some(v) then if v > 0 then v.to_u64 else host_cfg.shm_size_mib end
    when None    then host_cfg.shm_size_mib
  end
  q_cnt_u64 = json_pos_u64_fallback(body, "queues", "queue_count", host_cfg.queue_count.to_u64)
  q_cnt = if q_cnt_u64 > 0_u64 && q_cnt_u64 <= 64_u64 then q_cnt_u64.to_u32 else host_cfg.queue_count end
  gpu_idx = match json.get_i64(body, "gpu_index")
    when Some(v) then if v >= 0 && v <= 64 then Some(v.to_u32) else None end
    when None    then None
  end
  cid = match json.get_i64(body, "vsock_cid")
    when Some(v) then if v > 0 && v <= 4294967295 then Some(v.to_u32) else None end
    when None    then None
  end
  hard_mib = json_pos_u64_fallback(body, "vram_hard_mb", "vram_hard_mib", host_cfg.vram_hard_mib)
  soft_mib = json_pos_u64_fallback(body, "vram_soft_mb", "vram_soft_mib", host_cfg.vram_soft_mib)
  weight = match json.get_i64(body, "drr_weight")
    when Some(v) then if v >= 1 && v <= 16 then v.to_u32 else 1_u32 end
    when None    then 1_u32
  end
  irq_sock_opt = json.get_str(body, "irq_sock_path")
  wddm_flag = match json.get_bool(body, "wddm_mode") when Some(b) then b when None then false end
  RegisterVmParams.new(
    shm_path: take shm_path_opt, shm_size_mib: shm_mib, queue_count: q_cnt,
    gpu_index: gpu_idx, vsock_cid: cid, vram_hard_mib: hard_mib,
    vram_soft_mib: soft_mib, drr_weight: weight,
    irq_sock_path: take irq_sock_opt, wddm_mode: wddm_flag
  )
end

def handle_vm_post_vram_policy!(mut reg: VmRegistry, vm_id: StrView, body: StrView) -> HttpResponse
  hard_mib = json_pos_u64_fallback(body, "vram_hard_mb", "hard_limit_mib", 0_u64)
  soft_mib = json_pos_u64_fallback(body, "vram_soft_mb", "soft_limit_mib", 0_u64)
  return HttpResponse.error(400_u16, "Bad Request", "hard_limit_mib must be > 0") if hard_mib == 0_u64
  match reg.update_vram_policy!(vm_id, hard_mib, soft_mib)
    when Ok(snap)
      mut jb = json.JsonBuilder.object
      jb.kv_str!("vm_id", snap.vm_id)
      jb.kv_i64!("used_bytes", snap.used_bytes.to_i64)
      jb.kv_i64!("soft_limit_bytes", snap.soft_limit_bytes.to_i64)
      jb.kv_i64!("hard_limit_bytes", snap.hard_limit_bytes.to_i64)
      jb.kv_i64!("pressure_level", snap.pressure_level_u32.to_i64)
      HttpResponse.json(200_u16, "OK", jb.finish_object!)
    when Err(msg)
      HttpResponse.error(404_u16, "Not Found", msg)
  end
end

def handle_vm_route!(mut reg: VmRegistry, req: HttpRequest) -> HttpResponse
  prefix = "/v1/vms/"
  rest = req.path.slice(prefix.size, req.path.size)
  mut slash: Int64 = -1
  for i in 0...rest.size
    if rest.byte_at(i) == 47_u8
      slash = i
      break
    end
  end
  vm_id = if slash >= 0 then rest.slice(0, slash) else rest end
  action = if slash >= 0 then rest.slice(slash + 1, rest.size) else "" end
  return HttpResponse.error(400_u16, "Bad Request", "invalid vm_id") if !cfg.is_valid_vm_id?(vm_id)

  if req.method == "GET" && action == "shm-diag"
    return match reg.get_shm_diag(vm_id)
      when Some(d) then HttpResponse.json(200_u16, "OK", render_shm_diag_json(d))
      when None    then HttpResponse.error(404_u16, "Not Found", "no SHM diagnostics for vm")
    end
  elsif req.method == "POST" && action == "register"
    params = parse_register_vm_params(req.body, reg.host_cfg)
    return match reg.register_vm!(vm_id, take params)
      when Ok(vm)   then HttpResponse.json(200_u16, "OK", render_vm_json(vm, reg))
      when Err(msg)
        dt.log_error_line("[ERROR] helios-host [control POST /v1/vms/#{vm_id}/register]: #{msg}")
        HttpResponse.error(400_u16, "Bad Request", msg)
    end
  elsif req.method == "POST" && action == "vram-policy"
    return handle_vm_post_vram_policy!(mut reg, vm_id, req.body)
  elsif req.method == "POST" && action == "debug-trace"
    enabled = match json.get_bool(req.body, "enabled") when Some(b) then b when None then true end
    raw_ttl = match json.get_i64(req.body, "ttl_sec")
      when Some(v) then if v > 0 && v <= 86400 then v.to_u32 elsif v > 86400 then 86400_u32 else 0_u32 end
      when None    then 0_u32
    end
    now_ms = (Clock.monotonic_ns / 1000000).to_u64
    res = reg.debug_traces.set_trace!(vm_id, enabled, raw_ttl, now_ms)
    reg_flag = reg.find_vm(vm_id).some?
    return HttpResponse.json(200_u16, "OK", diag.render_trace_post_json(reg_flag, res))
  elsif req.method == "GET" && action == "debug-trace"
    now_ms = (Clock.monotonic_ns / 1000000).to_u64
    return HttpResponse.json(200_u16, "OK", reg.debug_traces.render_trace_get_json!(vm_id, now_ms))
  elsif req.method == "DELETE" && action.empty?
    if reg.unregister_vm!(vm_id)
      mut jb = json.JsonBuilder.object
      jb.kv_str!("deleted", vm_id)
      return HttpResponse.json(200_u16, "OK", jb.finish_object!)
    end
    return HttpResponse.error(404_u16, "Not Found", "vm not found")
  end
  HttpResponse.error(404_u16, "Not Found", "unknown route")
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
  elsif req.method == "GET" && req.path == "/v1/gpus"
    return HttpResponse.json(200_u16, "OK", render_gpus_json(reg))
  elsif req.method == "GET" && req.path == "/v1/vms"
    return HttpResponse.json(200_u16, "OK", render_vms_json(reg))
  elsif req.method == "POST" && (req.path == "/v1/vms" || req.path == "/vms")
    vm_id = match json.get_str(req.body, "vm_id")
      when Some(v) then v
      when None    then return HttpResponse.error(400_u16, "Bad Request", "missing vm_id")
    end
    params = parse_register_vm_params(req.body, reg.host_cfg)
    return match reg.register_vm!(vm_id, take params)
      when Ok(vm)   then HttpResponse.json(200_u16, "OK", render_vm_json(vm, reg))
      when Err(msg) then HttpResponse.error(400_u16, "Bad Request", msg)
    end
  elsif req.method == "GET" && req.path == "/v1/diag/gpu-caps"
    body = diag.render_diag_gpu_caps_json(reg.gpus, reg.host_cfg.bda_allowed?, reg.vms.size.to_u64, reg.services.vram_ledger.total_allocated)
    return HttpResponse.json(200_u16, "OK", body)
  elsif req.method == "POST" && req.path == "/v1/diag/active-probe"
    g_cnt = reg.gpus.size.to_u64
    body = diag.run_active_probe_json!(g_cnt, mut reg.services.vram_ledger)
    return HttpResponse.json(200_u16, "OK", body)
  elsif req.path.starts_with?("/v1/vms/")
    return handle_vm_route!(mut reg, req)
  end
  HttpResponse.error(404_u16, "Not Found", "unknown route")
end

# Serves a single accepted HTTP/1.1 connection cleanly (used by both daemon loop and live loopback tests).
pub def serve_http_connection!(mut stream: net.TcpStream, mut reg: VmRegistry) -> Result[UInt16, String]
  resp = match chttp.read_http_request_bounded!(mut stream)
    when chttp.HttpReadOutcome::PayloadTooLarge
      HttpResponse.error(413_u16, "Payload Too Large", "HTTP request exceeds 64 KiB limit")
    when chttp.HttpReadOutcome::Raw(full)
      match chttp.parse_http_request(full)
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
  resp = match chttp.read_http_request_bounded!(mut stream)
    when chttp.HttpReadOutcome::PayloadTooLarge
      HttpResponse.error(413_u16, "Payload Too Large", "HTTP request exceeds 64 KiB limit")
    when chttp.HttpReadOutcome::Raw(full)
      match chttp.parse_http_request(full)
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

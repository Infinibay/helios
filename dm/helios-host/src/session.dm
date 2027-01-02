# Helios Host — Per-VM Session Lifecycle & Unified Protocol Dispatcher (`VmSession`)
# Owns:    VmSession facade, control/auth/context lifecycle, bulk fast path, CUDA/Vulkan/WSI routing
# Flow:    shm_poller / transport -> session.VmSession -> {session_auth, session_resources, session_vk_mem, session_vk_objs, session_vk_sync, session_wsi, cuda_exec}
# Failure: rejects unauthenticated/Viewer/cross-queue/SHM-shutdown requests with explicit HeliosErrorCode and structured debug_trace logs
# Debug:   HELIOS_DEBUG=rpc,gpu,wsi traces auth rejections, context reclamation, and GPU/WSI dispatch errors

module HeliosHostSession

import helios_proto.opcodes as op
import helios_proto.handle as handle
import helios_proto.codec as codec
import helios_proto.auth as auth
import helios_proto.events as events
import helios_proto.debug_trace as dt
import helios_shm.geometry as shm_geom
import helios_shm.layout as shm_layout
import std.core.endian as endian
import std.os.ffi as ffi
import slab as slab
import vram_ledger as ledger
import scheduler as sched
import cache as cache
import gpu_backend as gpu
import present_ipc as pipc
import vk_exec as vk_exec
import cuda_exec as cuda_exec
import session_auth as sa
import session_resources as res
import session_vk_mem as vk_mem
import session_vk_objs as vk_objs
import session_vk_sync as vk_sync
import session_wsi as wsi
import vk_dxvk_res as dxres
import vk_dxvk_desc as dxdesc
import vk_dxvk_pipe as dxpipe
import vk_dxvk_sync_wsi as dxsync
import shared_res as shres
import wddm_dispatch as wddm
import cuda_abi as cabi

# ============================================================================
# 1. Public Facade Re-Exports (`session_auth` + `session_resources`)
# ============================================================================

pub const MAX_USED_JTI_ENTRIES: UInt64 = sa.MAX_USED_JTI_ENTRIES
pub const RECLAIM_QUEUE_CONTEXT_ID: UInt64 = sa.RECLAIM_QUEUE_CONTEXT_ID
pub const RECLAIM_ALL_VM_QUEUES_ID: UInt64 = sa.RECLAIM_ALL_VM_QUEUES_ID
pub const SHM_KMD_OWNER_GROUP_ID: UInt64 = sa.SHM_KMD_OWNER_GROUP_ID
pub const MAX_VM_CONTEXTS: UInt64 = sa.MAX_VM_CONTEXTS
pub const MAX_SHADER_UPLOAD_BYTES: UInt64 = sa.MAX_SHADER_UPLOAD_BYTES
pub const MAX_HCMD_RECORDS_PER_SUBMIT: UInt64 = sa.MAX_HCMD_RECORDS_PER_SUBMIT
pub const HOST_ADVERTISED_FEATURES: UInt64 = sa.HOST_ADVERTISED_FEATURES

pub type AuthManager = sa.AuthManager
pub type AuthVerdict = sa.AuthVerdict
pub type HostServices = sa.HostServices
pub type GpuExecCounters = sa.GpuExecCounters
pub type AsyncEventPacket = sa.AsyncEventPacket
pub type DispatchOutcome = sa.DispatchOutcome

pub type BufferResource = res.BufferResource
pub type MemoryResource = res.MemoryResource
pub type ShaderResource = res.ShaderResource
pub type ImageResource = res.ImageResource
pub type FenceResource = res.FenceResource
pub type VkObjResource = res.VkObjResource
pub type IcdBufferEntry = res.IcdBufferEntry
pub type IcdMemoryEntry = res.IcdMemoryEntry
pub type IcdFenceEntry = res.IcdFenceEntry
pub type VmContextEntry = res.VmContextEntry

pub def auth_jti_store_has_room?(live_entries: UInt64) -> Bool = sa.auth_jti_store_has_room?(live_entries)
pub def auth_ticket_not_expired?(expires_unix_s: UInt64, now_unix_s: UInt64) -> Bool = sa.auth_ticket_not_expired?(expires_unix_s, now_unix_s)
pub def negotiated_features_mask(requested: UInt64, supported: UInt64) -> UInt64 = sa.negotiated_features_mask(requested, supported)
pub def shutdown_allowed_on_transport?(is_shm_queue: Bool, is_authenticated: Bool) -> Bool = sa.shutdown_allowed_on_transport?(is_shm_queue, is_authenticated)
pub def context_slot_available?(active_contexts: UInt64) -> Bool = sa.context_slot_available?(active_contexts)
pub def is_reclaim_context_sentinel?(context_id: UInt64) -> Bool = sa.is_reclaim_context_sentinel?(context_id)
pub def shm_queue_to_owner_group(queue_id: UInt64) -> UInt64 = sa.shm_queue_to_owner_group(queue_id)
pub def is_kmd_delegated_reclaim_allowed?(owner_group_id: UInt64, is_shm_queue: Bool) -> Bool = sa.is_kmd_delegated_reclaim_allowed?(owner_group_id, is_shm_queue)
pub def encode_error_payload(vk_result: Int32, code: op.HeliosErrorCode, msg: StrView) -> Array[UInt8] = sa.encode_error_payload(vk_result, code, msg)

# Zero-alloc H2G `BulkArena` fast-path reply descriptor (header + pinned/mapped raw payload pointer).
pub struct FastH2gBulkReply
  header_bytes: Array[UInt8]
  payload_ptr: RawPtr
  payload_len: UInt64
end

# ============================================================================
# 2. `VmSession` — Lifecycle, Auth, Control & Unified Dispatch
# ============================================================================

pub struct VmSession
  vm_id: String
  authenticated: Bool
  shm_hypervisor_bound: Bool
  active_features: UInt64
  shutdown_requested: Bool
  bda_allowed: Bool
  conditional_rendering_enabled: Bool
  has_shm_heap: Bool
  shm_base_addr: UInt64
  shm_coherent_heap_off: UInt64
  shm_region_len: UInt64
  status_block_addr: UInt64
  cuda_available: Bool
  debug_mask: UInt32
  next_context_id: UInt64
  contexts: Array[res.VmContextEntry]
  vk_dev: vk_exec.VkExecDevice
  cuda_engine: cuda_exec.CudaSessionEngine
  present_ipc: pipc.PresentIpcClient
  wsi_pool: pipc.WsiSyncSlotPool
  shared_res: shres.SharedResourceTable
  shared_syncs: shres.SharedSyncTable
  wddm_scanout: wddm.WddmScanoutState
  wddm_irq: wddm.WddmIrqLink
  wddm_irq_sock_path: Option[String]
  last_pressure_ack_seq: UInt64
  total_packets: UInt64
  boot_reset_occurred: Bool
  gpu_counters: sa.GpuExecCounters
end

impl VmSession
  pub def create(vm_id: StrView, bda_allowed: Bool, has_shm_heap: Bool, cuda_available: Bool) -> VmSession
    VmSession.new(
      vm_id: vm_id.to_string,
      authenticated: false,
      shm_hypervisor_bound: false,
      active_features: 0_u64,
      shutdown_requested: false,
      bda_allowed: bda_allowed,
      conditional_rendering_enabled: false,
      has_shm_heap: has_shm_heap,
      shm_base_addr: 0_u64,
      shm_coherent_heap_off: 0_u64,
      shm_region_len: 0_u64,
      status_block_addr: 0_u64,
      cuda_available: cuda_available,
      debug_mask: dt.debug_mask_from_env,
      next_context_id: 1_u64,
      contexts: Array[res.VmContextEntry].new,
      vk_dev: vk_exec.VkExecDevice.empty,
      cuda_engine: cuda_exec.CudaSessionEngine.create(cuda_available),
      present_ipc: pipc.PresentIpcClient.connect_optional(None),
      wsi_pool: pipc.WsiSyncSlotPool.create,
      shared_res: shres.SharedResourceTable.create,
      shared_syncs: shres.SharedSyncTable.create,
      wddm_scanout: wddm.WddmScanoutState.empty,
      wddm_irq: wddm.WddmIrqLink.empty,
      wddm_irq_sock_path: None,
      last_pressure_ack_seq: 0_u64,
      total_packets: 0_u64,
      boot_reset_occurred: false,
      gpu_counters: sa.GpuExecCounters.zero
    )
  end

  pub def enable_real_vulkan!(preferred_gpu: Option[UInt32]) -> Result[Int32, Int32]
    return Ok(0_i32) if @vk_dev.alive?
    dev = match vk_exec.VkExecDevice.open(preferred_gpu, @bda_allowed)
      when Ok(d)   then d
      when Err(rc) then return Err(rc)
    end
    @vk_dev = take dev
    @conditional_rendering_enabled = @vk_dev.supports_conditional_rendering?
    Ok(0_i32)
  end

  pub def has_real_vulkan? -> Bool = @vk_dev.alive?

  pub def register_pinned_shm!(base_ptr: RawPtr, byte_len: UInt64) -> Bool
    if Ffi.null?(base_ptr) || byte_len == 0_u64
      @shm_base_addr = 0_u64
      @shm_region_len = 0_u64
      return false
    end
    @shm_base_addr = ffi.ptr_to_u64(base_ptr)
    @shm_region_len = byte_len
    @cuda_engine.register_pinned_shm!(base_ptr, byte_len)
  end

  pub def set_shm_coherent_heap_offset!(min_off: UInt64)
    @shm_coherent_heap_off = min_off
  end

  pub def set_status_block_addr!(sb_addr: UInt64)
    @status_block_addr = sb_addr
  end

  def resolve_sb(sb: Option[shm_layout.StatusBlockView]) -> Option[shm_layout.StatusBlockView]
    match sb
      when Some(v) then Some(v)
      when None    then if @status_block_addr != 0_u64 then Some(shm_layout.StatusBlockView.from_addr(@status_block_addr)) else None end
    end
  end

  pub def poll_pending_sync_slots!(sb: Option[shm_layout.StatusBlockView])
    eff_sb = resolve_sb(sb)
    for i in 0_u64...@contexts.size.to_u64
      if @contexts[i].alive && @contexts[i].dxvk.pending_retires.size > 0_u64
        vk_sync.poll_context_sync_slots!(mut @contexts, i, mut @vk_dev, eff_sb)
      end
    end
  end

  pub def unregister_pinned_shm!
    @shm_base_addr = 0_u64
    @shm_coherent_heap_off = 0_u64
    @shm_region_len = 0_u64
    @status_block_addr = 0_u64
    @cuda_engine.unregister_pinned_shm!
  end

  pub def vm_id -> StrView = @vm_id

  pub def attach_present_ipc!(socket_path: Option[String])
    @present_ipc.close!
    @present_ipc = pipc.PresentIpcClient.connect_optional(socket_path)
  end

  pub def attach_wddm_irq_sock!(irq_sock_path: Option[String]) -> Bool
    @wddm_irq.close!
    @wddm_irq_sock_path = match irq_sock_path
      when Some(p) then Some(p.clone)
      when None    then None
    end
    ensure_wddm_irq_connected_ex!(true)
  end

  pub def ensure_wddm_irq_connected! -> Bool
    ensure_wddm_irq_connected_ex!(false)
  end

  pub def ensure_wddm_irq_connected_ex!(force_recheck: Bool) -> Bool
    match @wddm_irq_sock_path
      when None then @wddm_irq.connected?
      when Some(p)
        return true if !@wddm_irq.needs_reconnect!(p, force_recheck)
        @wddm_irq.close!
        match wddm.WddmIrqLink.connect_hirq(p)
          when Ok(lnk) then @wddm_irq = take lnk; true
          when Err(_)  then false
        end
    end
  end

  pub def attach_wddm_irq_fds!(kmd_db: Int32, present_db: Int32, fence_efd: Int32)
    @wddm_irq.close!
    @wddm_irq = wddm.WddmIrqLink.from_fds(kmd_db, present_db, fence_efd)
  end

  pub def wddm_irq_connected? -> Bool = @wddm_irq.connected?
  pub def poll_wddm_doorbells!(timeout_ms: Int32) -> Bool = @wddm_irq.poll_and_drain_doorbells!(timeout_ms)

  pub def poll_dirql_present_flip!(sb: Option[shm_layout.StatusBlockView]) -> Bool
    if wddm.poll_dirql_present_flip!(@vm_id, mut @vk_dev, mut @present_ipc, @shared_res, mut @wddm_scanout, resolve_sb(sb))
      @gpu_counters.wddm_presents_executed += 1_u64
      true
    else
      false
    end
  end

  pub def set_shm_hypervisor_bound!(bound: Bool)
    @shm_hypervisor_bound = bound
    if bound
      @authenticated = true
      @active_features = sa.HOST_ADVERTISED_FEATURES
    end
  end

  pub def is_authenticated? -> Bool = @authenticated
  pub def shutdown_requested? -> Bool = @shutdown_requested
  pub def cuda_alloc_count -> UInt64 = @cuda_engine.live_alloc_count
  pub def gpu_counters -> sa.GpuExecCounters = @gpu_counters.clone

  pub def context_count -> UInt64
    mut cnt: UInt64 = 0_u64
    for i in 0_u64...@contexts.size.to_u64
      if @contexts[i].alive then cnt += 1_u64 end
    end
    cnt
  end

  pub def context_table_len -> UInt64 = @contexts.size.to_u64

  pub def take_boot_reset_occurred! -> Bool
    was = @boot_reset_occurred
    @boot_reset_occurred = false
    was
  end

  def sync_context_counters!
    @gpu_counters.active_contexts = context_count
    @gpu_counters.max_contexts = sa.MAX_VM_CONTEXTS
  end

  def insert_context_entry!(take entry: res.VmContextEntry)
    for i in 0_u64...@contexts.size.to_u64
      if !@contexts[i].alive
        @contexts[i] = take entry
        sync_context_counters!
        return
      end
    end
    @contexts.push!(take entry)
    sync_context_counters!
  end

  def find_context_idx(context_id: UInt64) -> Option[UInt64]
    for i in 0_u64...@contexts.size.to_u64
      return Some(i) if @contexts[i].alive && @contexts[i].context_id == context_id
    end
    None
  end

  # Zero-alloc H2G `BulkArena` fast path for large `OP_CUDA_MEMCPY_DTOH*` and `OP_VK_READ_MEMORY_RANGE` replies.
  pub def try_fast_h2g_bulk_reply!(
    opcode: UInt16,
    context_id: UInt64,
    owner_group_id: UInt64,
    payload: Bytes,
    comp_max_inline: UInt64,
    max_bulk_slice: UInt64
  ) -> Option[FastH2gBulkReply]
    return None if !@authenticated || comp_max_inline < 32_u64
    if opcode == op.OP_CUDA_MEMCPY_DTOH || opcode == op.OP_CUDA_MEMCPY_DTOH_ASYNC
      return None if !@cuda_available || !@cuda_engine.available?
      mut r = codec.BinReader.from_bytes(payload)
      cid = match r.read_u64! when Ok(v) then v when Err(_) then return None end
      src = match r.read_u64! when Ok(v) then v when Err(_) then return None end
      sid = if opcode == op.OP_CUDA_MEMCPY_DTOH_ASYNC
        match r.read_u64! when Ok(v) then v when Err(_) then return None end
      else
        0_u64
      end
      sz = match r.read_u64! when Ok(v) then v when Err(_) then return None end
      return None if sz == 0_u64 || 9_u64 + sz <= comp_max_inline - 32_u64 || 9_u64 + sz > max_bulk_slice
      p_res = if opcode == op.OP_CUDA_MEMCPY_DTOH_ASYNC
        @cuda_engine.memcpy_dtoh_async_pinned_raw!(cid, src, sid, sz)
      else
        @cuda_engine.memcpy_dtoh_pinned_raw!(cid, src, sz)
      end
      p_addr = match p_res
        when Ok(a)  then a
        when Err(_) then return None
      end
      mut hw = codec.BinWriter.create
      hw.write_u8!(cabi.CUDA_RESP_TAG_DATA)
      hw.write_u32!(gpu.CUDA_SUCCESS)
      hw.write_u32!(sz.to_u32)
      @total_packets += 1_u64
      raw_p = trusted(reason: "passing validated pinned DtoH staging address to H2G BulkArena writer") do ffi.u64_to_ptr(p_addr) end
      return Some(FastH2gBulkReply.new(header_bytes: hw.to_array, payload_ptr: raw_p, payload_len: sz))
    elsif opcode == op.OP_VK_READ_MEMORY_RANGE
      ctx_idx = match find_context_idx(context_id) when Some(idx) then idx when None then return None end
      return None if @contexts[ctx_idx].owner_group_id != owner_group_id
      match vk_mem.try_fast_h2g_vk_read_memory!(mut @contexts, ctx_idx, mut @vk_dev, payload, comp_max_inline, max_bulk_slice)
        when Some((hdr, raw_p, sz))
          @total_packets += 1_u64
          @gpu_counters.gpu_readbacks_executed += 1_u64
          return Some(FastH2gBulkReply.new(header_bytes: take hdr, payload_ptr: raw_p, payload_len: sz))
        when None then return None
      end
    end
    None
  end

  def vk_result_ok_reply(rc: Int32) -> sa.DispatchOutcome
    mut w = codec.BinWriter.create
    w.write_i32!(rc)
    sa.DispatchOutcome.ok_reply(w.to_array)
  end

  pub def reclaim_owner_group!(
    owner_group_id: UInt64,
    mut vram: ledger.HeliosVramLedger,
    sb: Option[shm_layout.StatusBlockView]
  ) -> UInt64
    mut reclaimed: UInt64 = 0_u64
    for i in 0_u64...@contexts.size.to_u64
      if @contexts[i].alive && @contexts[i].owner_group_id == owner_group_id
        release_ctx_shared_refs!(i, mut vram)
        res.release_vm_context!(@vm_id, mut @contexts, i, mut @vk_dev, mut @present_ipc, mut @wsi_pool, mut vram, sb)
        reclaimed += 1_u64
      end
    end
    reclaimed += @cuda_engine.reclaim_owner_group!(@vm_id, owner_group_id, mut vram, sb)
    sync_context_counters!
    match sb
      when Some(status_view) then _ = vram.mirror_to_status_block(@vm_id, status_view)
      when None              then ()
    end
    reclaimed
  end

  # Full guest soft-reboot session reset: reclaims ALL prior-boot contexts, shared WDDM/DXGI surfaces,
  # shared timeline semaphores, CUDA allocations, scanout surface, and VRAM quotas while keeping the
  # live host Vulkan device, HPRS IPC link, HIRQ link, and pinned SHM mapping intact for the new boot.
  pub def reset_guest_boot_session!(
    mut vram: ledger.HeliosVramLedger,
    sb: Option[shm_layout.StatusBlockView]
  ) -> UInt64
    if @vk_dev.alive?
      _ = @vk_dev.device_wait_idle!
    end
    mut reclaimed: UInt64 = 0_u64
    for i in 0_u64...@contexts.size.to_u64
      if @contexts[i].alive
        release_ctx_shared_refs!(i, mut vram)
        res.release_vm_context!(@vm_id, mut @contexts, i, mut @vk_dev, mut @present_ipc, mut @wsi_pool, mut vram, sb)
        reclaimed += 1_u64
      end
    end
    @contexts = Array[res.VmContextEntry].new
    @wddm_scanout.teardown!(mut @vk_dev, mut @present_ipc)
    @wddm_scanout.engine0_fence = 0_u64
    @wddm_scanout.engine1_fence = 0_u64
    @shared_res.destroy_all!(@vm_id, mut @vk_dev, mut vram)
    @shared_syncs.destroy_all!(mut @vk_dev)
    @cuda_engine.teardown!(@vm_id, mut vram, sb)
    @cuda_engine = cuda_exec.CudaSessionEngine.create(@cuda_available)
    if @shm_base_addr != 0_u64 && @shm_region_len > 0_u64
      base_p = trusted(reason: "re-registering pinned SHM after guest boot reset") do ffi.u64_to_ptr(@shm_base_addr) end
      _ = @cuda_engine.register_pinned_shm!(base_p, @shm_region_len)
    end
    @boot_reset_occurred = true
    sync_context_counters!
    eff_sb = resolve_sb(sb)
    match eff_sb
      when Some(sv)
        mut s = sv
        s.store_kmd_fence_completed!(0_u64)
        s.store_kmd_fence_node1_completed!(0_u64)
        s.store_kmd_active_primary_surface_id!(0_u32)
        s.store_kmd_active_present_id!(0_u64)
        _ = vram.mirror_to_status_block(@vm_id, sv)
      when None then ()
    end
    dt.trace_category_line(@debug_mask, dt.TRACE_SHM, "helios-host", "boot_reset", "vm=#{@vm_id} reclaimed_contexts=#{reclaimed}")
    reclaimed
  end

  def release_ctx_shared_refs!(ctx_idx: UInt64, mut vram: ledger.HeliosVramLedger)
    # Detach imported shared image/semaphore handles from context tables so destroy_all_dxvk_tables!
    # never double-destroys Vulkan handles owned by VM-wide SharedResourceTable / SharedSyncTable.
    for ii in 0_u64...@contexts[ctx_idx].dxvk.imported_shared_img_handles.size.to_u64
      gh = @contexts[ctx_idx].dxvk.imported_shared_img_handles[ii]
      _ = @contexts[ctx_idx].dxvk.images.remove_val!(gh)
      _ = @contexts[ctx_idx].replay_table.images.remove_val!(gh)
      _ = @contexts[ctx_idx].images.remove!(handle.HeliosHandle.from_raw(gh))
    end
    @contexts[ctx_idx].dxvk.imported_shared_img_handles = Array[UInt64].new
    for smi in 0_u64...@contexts[ctx_idx].dxvk.imported_shared_sem_handles.size.to_u64
      old_s = @contexts[ctx_idx].dxvk.semaphores.remove_val!(@contexts[ctx_idx].dxvk.imported_shared_sem_handles[smi])
      @contexts[ctx_idx].dxvk.scrub_pending_semaphore!(old_s)
    end
    @contexts[ctx_idx].dxvk.imported_shared_sem_handles = Array[UInt64].new
    for si in 0_u64...@contexts[ctx_idx].dxvk.imported_shared_surfs.size.to_u64
      gid = @contexts[ctx_idx].dxvk.imported_shared_surfs[si]
      match @shared_res.release_ctx_ref!(gid)
        when Some(act)
          if act.owns_vk_image && @vk_dev.alive?
            if act.vk_image != 0_u64 then @vk_dev.destroy_image!(act.vk_image) end
            if act.vk_memory != 0_u64 then @vk_dev.free_memory!(act.vk_memory) end
          end
          if act.mem_size_bytes > 0_u64 then _ = vram.release!(@vm_id, act.mem_size_bytes) end
        when None then ()
      end
    end
    @contexts[ctx_idx].dxvk.imported_shared_surfs = Array[UInt64].new
  end

  pub def teardown!(
    mut vram: ledger.HeliosVramLedger,
    sb: Option[shm_layout.StatusBlockView]
  )
    for i in 0_u64...@contexts.size.to_u64
      if @contexts[i].alive
        release_ctx_shared_refs!(i, mut vram)
        res.release_vm_context!(@vm_id, mut @contexts, i, mut @vk_dev, mut @present_ipc, mut @wsi_pool, mut vram, sb)
      end
    end
    @wddm_scanout.teardown!(mut @vk_dev, mut @present_ipc)
    @shared_res.destroy_all!(@vm_id, mut @vk_dev, mut vram)
    @shared_syncs.destroy_all!(mut @vk_dev)
    @wddm_irq.close!
    @wddm_irq_sock_path = None
    @cuda_engine.teardown!(@vm_id, mut vram, sb)
    @vk_dev.destroy!
    @present_ipc.close!
    match sb
      when Some(status_view) then _ = vram.mirror_to_status_block(@vm_id, status_view)
      when None              then ()
    end
  end

  def handle_auth_hello!(
    is_shm_queue: Bool,
    payload: Bytes,
    now_unix_s: UInt64,
    mut auth_mgr: sa.AuthManager
  ) -> sa.DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    req = match auth.AuthHelloReq.decode(mut r)
      when Ok(v)  then v
      when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "malformed AuthHelloReq")
    end
    expected = if @shm_hypervisor_bound && !is_shm_queue then Some(@vm_id.clone) else None end
    match auth_mgr.verify_hello!(req, expected, now_unix_s, @shm_hypervisor_bound)
      when sa.AuthVerdict::Accepted(feats)
        @authenticated = true
        @active_features = feats
        if !@shm_hypervisor_bound then @vm_id = req.vm_id.clone end
        mut w = codec.BinWriter.create
        ack = auth.AuthAckResp.new(accepted: true, active_features: feats, error_code: 0_u32, message: "ok")
        _ = ack.encode(mut w)
        sa.DispatchOutcome.ok_reply(w.to_array)
      when sa.AuthVerdict::Rejected(code, msg)
        dt.trace_rpc_line(@debug_mask, "helios-host/session", 0_u64, op.OP_CTRL_AUTH_HELLO, 0_u64, "auth rejected: #{msg}")
        mut w = codec.BinWriter.create
        ack = auth.AuthAckResp.new(accepted: false, active_features: 0_u64, error_code: op.helios_error_code_to_u32(code), message: msg)
        _ = ack.encode(mut w)
        sa.DispatchOutcome.new(has_reply: true, reply_flags: op.FLAG_ERROR, reply_payload: w.to_array, async_event: None)
    end
  end

  def handle_create_context_or_instance!(opcode: UInt16, owner_group_id: UInt64, payload: Bytes) -> sa.DispatchOutcome
    if !sa.context_slot_available?(context_count)
      @gpu_counters.context_cap_rejections += 1_u64
      sync_context_counters!
      return sa.DispatchOutcome.err_reply(slab.VK_ERROR_OUT_OF_HOST_MEMORY, op.HeliosErrorCode::HandleCapExceeded, "max VM contexts exceeded")
    end
    mut r = codec.BinReader.from_bytes(payload)
    req = match auth.CreateContextReq.decode(mut r)
      when Ok(v)  then v
      when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "malformed CreateContextReq")
    end
    cid = @next_context_id
    @next_context_id += 1_u64
    dev_slot = ((cid - 1_u64) % 256_u64).to_u8
    mut entry = res.VmContextEntry.create(cid, dev_slot, owner_group_id, req.app_name, req.api_version)
    entry.icd_wire_mode = (opcode == op.OP_VK_CREATE_INSTANCE)
    entry.created_via_ctrl_context = (opcode == op.OP_CTRL_CREATE_CONTEXT)
    insert_context_entry!(take entry)
    mut w = codec.BinWriter.create
    w.write_u64!(cid)
    @vk_dev.encode_physical_device_snapshot(mut w, @has_shm_heap)
    sa.DispatchOutcome.ok_reply(w.to_array)
  end

  def handle_vk_create_device!(context_id: UInt64, owner_group_id: UInt64, payload: Bytes) -> sa.DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    dev_handle_raw = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateDevice missing device_handle") end
    _phys_idx = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateDevice missing physical_device_index") end
    ext_len = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateDevice missing enabled_extensions len") end
    return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "too many device extensions") if ext_len > 256_u32
    for _ei in 0_u32...ext_len
      _ = match r.read_str_capped!(256_u64) when Ok(_) then () when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateDevice truncated extension") end
    end
    qf_len = match r.read_u32! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateDevice missing queue_families len") end
    return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "too many queue families") if qf_len > 64_u32
    for _qi in 0_u32...qf_len
      _ = match r.read_u32! when Ok(_) then () when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateDevice truncated qfi") end
      _ = match r.read_u32! when Ok(_) then () when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateDevice truncated qcnt") end
    end
    request_bda = match r.read_bool! when Ok(v) then v when Err(_) then false end
    dev_slot = handle.HeliosHandle.from_raw(dev_handle_raw).device_slot
    return sa.DispatchOutcome.err_reply(-3_i32, op.HeliosErrorCode::InvalidHandle, "CreateDevice device_slot must be in 1..=255") if dev_slot == 0_u8
    mut parent_is_dxvk = false
    parent_cid = context_id / 256_u64
    if parent_cid > 0_u64
      match find_context_idx(parent_cid)
        when Some(pidx) then parent_is_dxvk = @contexts[pidx].created_via_ctrl_context
        when None       then ()
      end
    end
    match find_context_idx(context_id)
      when Some(existing_idx)
        return sa.DispatchOutcome.err_reply(-3_i32, op.HeliosErrorCode::AuthRejected, "CreateDevice target key belongs to another queue") if @contexts[existing_idx].owner_group_id != owner_group_id
        @contexts[existing_idx].icd_wire_mode = true
        if @contexts[existing_idx].created_via_ctrl_context || parent_is_dxvk then @contexts[existing_idx].dxvk_proto_mode = true end
      when None
        if !sa.context_slot_available?(context_count)
          @gpu_counters.context_cap_rejections += 1_u64
          sync_context_counters!
          return sa.DispatchOutcome.err_reply(slab.VK_ERROR_OUT_OF_HOST_MEMORY, op.HeliosErrorCode::HandleCapExceeded, "max VM contexts exceeded")
        end
        mut dev_entry = res.VmContextEntry.create(context_id, dev_slot, owner_group_id, "vk-device", gpu.VK_API_VERSION_1_3)
        dev_entry.icd_wire_mode = true
        dev_entry.dxvk_proto_mode = parent_is_dxvk
        insert_context_entry!(take dev_entry)
    end
    coh_active = @has_shm_heap && @vk_dev.supports_external_memory_host?
    coh_sz = if coh_active && @shm_region_len > @shm_coherent_heap_off then @shm_region_len - @shm_coherent_heap_off else 0_u64 end
    ss = shm_geom.compute_super_slab_geometry(coh_sz)
    mut w = codec.BinWriter.create
    w.write_i32!(gpu.VK_SUCCESS)
    w.write_bool!(coh_active)
    w.write_u64!(if coh_active then ss.slab_size else 0_u64 end)
    w.write_u32!(if coh_active then ss.slab_count else 0_u32 end)
    w.write_bool!(@bda_allowed && request_bda)
    # Trailing BufferMemoryReqTable (required by Windows helios_vk_icd.dll; ignored by Linux prefix decoder).
    w.write_u64!(256_u64)
    w.write_u64!(64_u64)
    w.write_u32!(0_u32)
    sa.DispatchOutcome.ok_reply(w.to_array)
  end

  def handle_destroy_context_or_instance!(
    opcode: UInt16,
    context_id: UInt64,
    owner_group_id: UInt64,
    is_shm_queue: Bool,
    payload: Bytes,
    mut vram: ledger.HeliosVramLedger,
    sb: Option[shm_layout.StatusBlockView]
  ) -> sa.DispatchOutcome
    if sa.is_reclaim_context_sentinel?(context_id)
      reclaimed = if sa.is_kmd_delegated_reclaim_allowed?(owner_group_id, is_shm_queue) && payload.size >= 8_u64
        target_q = endian.read_le_u64(payload, 0_u64)
        if target_q == sa.RECLAIM_ALL_VM_QUEUES_ID
          reset_guest_boot_session!(mut vram, sb)
        elsif target_q >= 1_u64 && target_q < 64_u64
          reclaim_owner_group!(sa.shm_queue_to_owner_group(target_q), mut vram, sb)
        else
          0_u64
        end
      else
        reclaim_owner_group!(owner_group_id, mut vram, sb)
      end
      mut w = codec.BinWriter.create
      w.write_u64!(reclaimed)
      return sa.DispatchOutcome.ok_reply(w.to_array)
    end
    if opcode == op.OP_VK_DESTROY_INSTANCE
      for ci in 0_u64...@contexts.size.to_u64
        if @contexts[ci].alive && @contexts[ci].owner_group_id == owner_group_id
          c = @contexts[ci].context_id
          if c == context_id || (context_id != 0_u64 && (c / 256_u64) == context_id)
            release_ctx_shared_refs!(ci, mut vram)
            res.release_vm_context!(@vm_id, mut @contexts, ci, mut @vk_dev, mut @present_ipc, mut @wsi_pool, mut vram, sb)
          end
        end
      end
      sync_context_counters!
      return vk_result_ok_reply(gpu.VK_SUCCESS)
    end
    if opcode == op.OP_VK_DESTROY_DEVICE
      match find_context_idx(context_id)
        when Some(idx)
          if @contexts[idx].owner_group_id == owner_group_id
            release_ctx_shared_refs!(idx, mut vram)
            res.release_vm_context!(@vm_id, mut @contexts, idx, mut @vk_dev, mut @present_ipc, mut @wsi_pool, mut vram, sb)
            sync_context_counters!
          end
        when None then ()
      end
      return vk_result_ok_reply(gpu.VK_SUCCESS)
    end
    match find_context_idx(context_id)
      when None
        sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::InvalidHandle, "unknown context_id")
      when Some(idx)
        return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::AuthRejected, "cross-owner context destroy rejected") if @contexts[idx].owner_group_id != owner_group_id
        release_ctx_shared_refs!(idx, mut vram)
        res.release_vm_context!(@vm_id, mut @contexts, idx, mut @vk_dev, mut @present_ipc, mut @wsi_pool, mut vram, sb)
        sync_context_counters!
        sa.DispatchOutcome.ok_reply(Array[UInt8].new)
    end
  end

  # Zero-copy pinned `BulkArena` fast path for CUDA HtoD and Vulkan WriteMemoryRange.
  pub def dispatch_bulk_raw_fast_path!(
    opcode: UInt16,
    context_id: UInt64,
    owner_group_id: UInt64,
    slice_addr: UInt64,
    slice_len: UInt64
  ) -> Option[sa.DispatchOutcome]
    return None if !@authenticated || slice_addr == 0_u64
    if opcode == op.OP_CUDA_MEMCPY_HTOD
      return None if slice_len < 20_u64
      @total_packets += 1_u64
      return Some(sa.DispatchOutcome.ok_reply(cuda_exec.encode_cuda_resp_status(gpu.CUDA_ERROR_NO_DEVICE))) if !@cuda_available
      cid = Mem.volatile_read_u64(slice_addr)
      dst = Mem.volatile_read_u64(slice_addr + 8_u64)
      dlen = Mem.volatile_read_u32(slice_addr + 16_u64).to_u64
      return Some(sa.DispatchOutcome.ok_reply(cuda_exec.encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE))) if dlen > (slice_len - 20_u64)
      src_ptr = trusted(reason: "converting validated BulkArenaSlice G2H data address to RawPtr for cuMemcpyHtoD") do ffi.u64_to_ptr(slice_addr + 20_u64) end
      resp = @cuda_engine.memcpy_htod_raw!(cid, dst, src_ptr, dlen)
      return Some(sa.DispatchOutcome.ok_reply(take resp))
    elsif opcode == op.OP_CUDA_MEMCPY_HTOD_ASYNC
      return None if slice_len < 28_u64
      @total_packets += 1_u64
      return Some(sa.DispatchOutcome.ok_reply(cuda_exec.encode_cuda_resp_status(gpu.CUDA_ERROR_NO_DEVICE))) if !@cuda_available
      cid = Mem.volatile_read_u64(slice_addr)
      dst = Mem.volatile_read_u64(slice_addr + 8_u64)
      sid = Mem.volatile_read_u64(slice_addr + 16_u64)
      dlen = Mem.volatile_read_u32(slice_addr + 24_u64).to_u64
      return Some(sa.DispatchOutcome.ok_reply(cuda_exec.encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE))) if dlen > (slice_len - 28_u64)
      src_ptr = trusted(reason: "converting validated BulkArenaSlice G2H data address to RawPtr for cuMemcpyHtoDAsync") do ffi.u64_to_ptr(slice_addr + 28_u64) end
      resp = @cuda_engine.memcpy_htod_async_raw!(cid, dst, sid, src_ptr, dlen)
      return Some(sa.DispatchOutcome.ok_reply(take resp))
    elsif opcode == op.OP_VK_WRITE_MEMORY_RANGE
      ctx_idx = match find_context_idx(context_id) when Some(idx) then idx when None then return None end
      return None if @contexts[ctx_idx].owner_group_id != owner_group_id
      match vk_mem.dispatch_bulk_vk_write_raw!(mut @contexts, ctx_idx, mut @vk_dev, slice_addr, slice_len)
        when Some(out)
          @total_packets += 1_u64
          return Some(take out)
        when None then return None
      end
    end
    None
  end

  def dispatch_control_local_op!(
    opcode: UInt16,
    context_id: UInt64,
    owner_group_id: UInt64,
    is_shm_queue: Bool,
    payload: Bytes
  ) -> Option[sa.DispatchOutcome]
    if opcode == op.OP_CTRL_PING
      mut echo = Array[UInt8].with_capacity(payload.size)
      for i in 0_u64...payload.size
        echo.push!(payload[i])
      end
      Some(sa.DispatchOutcome.ok_reply(take echo))
    elsif opcode == op.OP_CTRL_SHUTDOWN
      if !sa.shutdown_allowed_on_transport?(is_shm_queue, @authenticated)
        return Some(sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::AuthRejected, "OP_CTRL_SHUTDOWN forbidden on shared SHM queue"))
      end
      @shutdown_requested = true
      Some(sa.DispatchOutcome.ok_reply(Array[UInt8].new))
    elsif opcode == op.OP_CTRL_CREATE_CONTEXT || opcode == op.OP_VK_CREATE_INSTANCE
      Some(handle_create_context_or_instance!(opcode, owner_group_id, payload))
    elsif opcode == op.OP_VK_CREATE_DEVICE
      Some(handle_vk_create_device!(context_id, owner_group_id, payload))
    elsif opcode == op.OP_VK_GET_FORMAT_PROPS || opcode == op.OP_VK_GET_IMAGE_FORMAT_PROPS
      wddm.dispatch_format_props_op!(opcode, @vk_dev, payload)
    elsif opcode == op.OP_WSI_SET_CURSOR && context_id == 0_u64 && payload.size == 20_u64
      surf_id = endian.read_le_u64(payload, 0_u64)
      cx = endian.read_le_u32(payload, 8_u64)
      cy = endian.read_le_u32(payload, 12_u64)
      cflags = endian.read_le_u32(payload, 16_u64)
      if @present_ipc.connected?
        hflags = if (cflags & 1_u32) != 0_u32 then present.CURSOR_FLAG_VISIBLE else 0_u16 end
        hdr = present.set_cursor_header_new(hflags, 0_u64, surf_id, 0_u16, 0_u16, (cx & 0xFFFF_u32).to_u16, (cy & 0xFFFF_u32).to_u16)
        _ = @present_ipc.send_set_cursor!(hdr, Array[UInt8].new.as_bytes)
      end
      mut w = codec.BinWriter.create
      w.write_i32!(gpu.VK_SUCCESS)
      Some(sa.DispatchOutcome.ok_reply(w.to_array))
    elsif opcode == op.OP_EVT_VRAM_PRESSURE_ACK
      match events.VramPressureAck.from_le_bytes(payload)
        when Ok(ack)
          @last_pressure_ack_seq = ack.pressure_seq
          Some(sa.DispatchOutcome.none)
        when Err(_)
          Some(sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "malformed VramPressureAck"))
      end
    else
      None
    end
  end

  def outcome_vk_ok?(ctx_idx: UInt64, out: sa.DispatchOutcome) -> Bool
    return false if (out.reply_flags & op.FLAG_ERROR) != 0_u16
    if @contexts[ctx_idx].icd_wire_mode
      return out.reply_payload.size >= 4_u64 && endian.read_le_i32(out.reply_payload.as_bytes, 0_u64) == 0_i32
    end
    true
  end

  def record_vk_local_counter!(ctx_idx: UInt64, opcode: UInt16, out: sa.DispatchOutcome)
    return if !outcome_vk_ok?(ctx_idx, out)
    if opcode == op.OP_VK_CREATE_GRAPHICS_PIPELINES || opcode == op.OP_VK_CREATE_COMPUTE_PIPELINES
      @gpu_counters.pipelines_created += 1_u64
    elsif opcode == op.OP_VK_READ_MEMORY_RANGE
      @gpu_counters.gpu_readbacks_executed += 1_u64
    end
  end

  def record_wddm_counter!(opcode: UInt16, out: sa.DispatchOutcome)
    if opcode == op.OP_WDDM_PRESENT_PRIMARY && (out.reply_flags & op.FLAG_ERROR) == 0_u16 && out.reply_payload.size >= 4_u64 && endian.read_le_i32(out.reply_payload.as_bytes, 0_u64) == 0_i32
      @gpu_counters.wddm_presents_executed += 1_u64
    end
  end

  def dispatch_context_vk_local_op!(ctx_idx: UInt64, opcode: UInt16, sb: Option[shm_layout.StatusBlockView], payload: Bytes) -> sa.DispatchOutcome
    eff_sb = resolve_sb(sb)
    if @contexts[ctx_idx].dxvk_proto_mode
      match dxres.dispatch_dxvk_res_op!(opcode, mut @contexts, ctx_idx, mut @vk_dev, @bda_allowed, @shm_base_addr, @shm_coherent_heap_off, @shm_region_len, payload)
        when Some(out) then return out
        when None      then ()
      end
      match dxdesc.dispatch_dxvk_desc_op!(opcode, mut @contexts, ctx_idx, mut @vk_dev, payload)
        when Some(out) then return out
        when None      then ()
      end
      match dxpipe.dispatch_dxvk_pipe_op!(opcode, mut @contexts, ctx_idx, mut @vk_dev, payload)
        when Some(out)
          record_vk_local_counter!(ctx_idx, opcode, out)
          return out
        when None      then ()
      end
      match dxsync.dispatch_dxvk_sync_op!(opcode, mut @contexts, ctx_idx, mut @vk_dev, eff_sb, payload)
        when Some(out) then return out
        when None      then ()
      end
      match dxsync.dispatch_dxvk_wsi_op!(opcode, mut @contexts, ctx_idx, mut @vk_dev, mut @present_ipc, eff_sb, payload)
        when Some(out) then return out
        when None      then ()
      end
    end
    match vk_mem.dispatch_vk_mem_local_op!(opcode, mut @contexts, ctx_idx, mut @vk_dev, @conditional_rendering_enabled, @bda_allowed, @shm_base_addr, @shm_coherent_heap_off, @shm_region_len, payload)
      when Some(out)
        record_vk_local_counter!(ctx_idx, opcode, out)
        return out
      when None      then ()
    end
    match shres.dispatch_shared_vk_op!(opcode, mut @contexts, ctx_idx, mut @vk_dev, mut @shared_res, mut @shared_syncs, eff_sb, payload)
      when Some(out) then return out
      when None      then ()
    end
    match vk_objs.dispatch_vk_obj_local_op!(opcode, mut @contexts, ctx_idx, mut @vk_dev, payload)
      when Some(out)
        record_vk_local_counter!(ctx_idx, opcode, out)
        return out
      when None      then ()
    end
    match vk_sync.dispatch_vk_sync_local_op!(opcode, mut @contexts, ctx_idx, mut @vk_dev, eff_sb, payload)
      when Some(out) then return out
      when None      then ()
    end
    match wsi.dispatch_wsi_op!(opcode, @vm_id, mut @contexts, ctx_idx, mut @vk_dev, mut @present_ipc, mut @wsi_pool, @has_shm_heap, @debug_mask, payload)
      when Some(out) then return out
      when None      then ()
    end
    sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::UnknownOpcode, "unhandled opcode")
  end

  # Lock-free hot-path dispatcher for opcodes that do NOT touch shared `HostServices`.
  pub def dispatch_local_no_services!(
    opcode: UInt16,
    context_id: UInt64,
    owner_group_id: UInt64,
    is_shm_queue: Bool,
    payload: Bytes
  ) -> Option[sa.DispatchOutcome]
    return None if opcode == op.OP_CTRL_AUTH_HELLO
    if !@authenticated
      @total_packets += 1_u64
      return Some(sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::AuthRejected, "session not authenticated"))
    end
    if opcode == op.OP_CTRL_DESTROY_CONTEXT || opcode == op.OP_VK_DESTROY_INSTANCE ||
       opcode == op.OP_VK_DESTROY_DEVICE || opcode == op.OP_VK_ALLOCATE_MEMORY ||
       opcode == op.OP_VK_FREE_MEMORY || opcode == op.OP_VK_DESTROY_IMAGE ||
       opcode == op.OP_VK_CREATE_SHADER_MODULE ||
       opcode == op.OP_VK_CREATE_SHADER_MODULE_BY_HASH ||
       opcode == op.OP_VK_QUEUE_SUBMIT2 || opcode == op.OP_WSI_CREATE_SWAPCHAIN ||
       opcode == op.OP_WSI_DESTROY_SWAPCHAIN ||
       opcode == op.OP_WDDM_CREATE_STANDARD_SURFACE || opcode == op.OP_WDDM_RELEASE_SHARED_SURFACE
      return None
    end
    if opcode >= op.OP_WDDM_RANGE_START && opcode <= op.OP_WDDM_RANGE_END
      force_irq = opcode == op.OP_WDDM_RESET_ENGINE || opcode == op.OP_WDDM_SET_SCANOUT_MODE
      _ = ensure_wddm_irq_connected_ex!(force_irq)
      mut dummy_vram = ledger.HeliosVramLedger.create(0_u64, 0_u64)
      match wddm.dispatch_wddm_op!(opcode, @vm_id, mut @vk_dev, mut @present_ipc, mut @shared_res, @shared_syncs, mut @wddm_scanout, mut @wddm_irq, mut dummy_vram, resolve_sb(None), payload)
        when Some(out)
          @total_packets += 1_u64
          record_wddm_counter!(opcode, out)
          return Some(take out)
        when None then return None
      end
    end
    match dispatch_control_local_op!(opcode, context_id, owner_group_id, is_shm_queue, payload)
      when Some(out)
        @total_packets += 1_u64
        return Some(take out)
      when None then ()
    end
    if opcode >= op.OP_CUDA_RANGE_START && opcode <= op.OP_CUDA_RANGE_END
      if !@cuda_available
        @total_packets += 1_u64
        return Some(sa.DispatchOutcome.ok_reply(cuda_exec.encode_cuda_resp_status(gpu.CUDA_ERROR_NO_DEVICE)))
      end
      match @cuda_engine.dispatch_no_vram_op!(opcode, owner_group_id, payload)
        when Some(resp)
          @total_packets += 1_u64
          return Some(sa.DispatchOutcome.ok_reply(take resp))
        when None then return None
      end
    end
    @total_packets += 1_u64
    ctx_idx = match find_context_idx(context_id)
      when Some(idx) then idx
      when None      then return Some(sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::InvalidHandle, "unknown Vulkan context_id"))
    end
    if @contexts[ctx_idx].owner_group_id != owner_group_id
      return Some(sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::AuthRejected, "cross-queue context access denied"))
    end
    Some(dispatch_context_vk_local_op!(ctx_idx, opcode, None, payload))
  end

  pub def dispatch_vk_queue_submit_with_throttle!(
    context_id: UInt64,
    owner_group_id: UInt64,
    payload: Bytes,
    throttle_ns: Int64
  ) -> sa.DispatchOutcome
    @total_packets += 1_u64
    return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::AuthRejected, "session not authenticated") if !@authenticated
    ctx_idx = match find_context_idx(context_id)
      when Some(idx) then idx
      when None      then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::InvalidHandle, "unknown Vulkan context_id")
    end
    return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::AuthRejected, "cross-queue context access denied") if @contexts[ctx_idx].owner_group_id != owner_group_id
    extra_w = @shared_res.collect_pending_waits(@contexts[ctx_idx].dxvk.imported_shared_surfs)
    vk_sync.dispatch_vk_queue_submit_with_waits!(mut @contexts, ctx_idx, mut @vk_dev, resolve_sb(None), extra_w, mut @gpu_counters, payload, throttle_ns)
  end

  def dispatch_cuda!(
    opcode: UInt16,
    owner_group_id: UInt64,
    payload: Bytes,
    mut vram: ledger.HeliosVramLedger,
    sb: Option[shm_layout.StatusBlockView]
  ) -> sa.DispatchOutcome
    return sa.DispatchOutcome.ok_reply(cuda_exec.encode_cuda_resp_status(gpu.CUDA_ERROR_NO_DEVICE)) if !@cuda_available
    res_cuda = @cuda_engine.dispatch_op!(opcode, @vm_id, owner_group_id, payload, mut vram, sb)
    match res_cuda.pressure_event
      when Some(evt) then sa.DispatchOutcome.ok_reply_with_event(res_cuda.payload, op.OP_EVT_VRAM_PRESSURE, sa.pressure_event_to_array(evt))
      when None      then sa.DispatchOutcome.ok_reply(res_cuda.payload)
    end
  end

  def handle_vk_destroy_image!(
    ctx_idx: UInt64,
    payload: Bytes,
    mut vram: ledger.HeliosVramLedger,
    sb: Option[shm_layout.StatusBlockView]
  ) -> sa.DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    if @contexts[ctx_idx].dxvk_proto_mode
      h = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
      old = @contexts[ctx_idx].dxvk.images.remove_val!(h)
      _ = @contexts[ctx_idx].dxvk.image_bound_mems.remove_val!(h)
      _ = @contexts[ctx_idx].dxvk.image_bound_mem_sizes.remove_val!(h)
      _ = @contexts[ctx_idx].replay_table.images.remove_val!(h)
      shres.destroy_image_with_shared_check!(@vm_id, mut @contexts, ctx_idx, mut @vk_dev, mut @shared_res, mut vram, resolve_sb(sb), h, old)
      return vk_result_ok_reply(gpu.VK_SUCCESS)
    end
    raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyImage missing handle") end
    match @contexts[ctx_idx].images.remove!(handle.HeliosHandle.from_raw(raw_h))
      when Ok(entry)
        _ = @contexts[ctx_idx].dxvk.image_bound_mems.remove_val!(raw_h)
        _ = @contexts[ctx_idx].dxvk.image_bound_mem_sizes.remove_val!(raw_h)
        _ = @contexts[ctx_idx].replay_table.images.remove_val!(raw_h)
        shres.destroy_image_with_shared_check!(@vm_id, mut @contexts, ctx_idx, mut @vk_dev, mut @shared_res, mut vram, resolve_sb(sb), raw_h, entry.vk_handle)
        sa.DispatchOutcome.ok_reply(Array[UInt8].new)
      when Err(e) then sa.DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid image handle")
    end
  end

  def lookup_owned_context(context_id: UInt64, owner_group_id: UInt64) -> Result[UInt64, sa.DispatchOutcome]
    ctx_idx = match find_context_idx(context_id)
      when Some(idx) then idx
      when None      then return Err(sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::InvalidHandle, "unknown Vulkan context_id"))
    end
    if @contexts[ctx_idx].owner_group_id != owner_group_id
      return Err(sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::AuthRejected, "cross-queue context access denied"))
    end
    Ok(ctx_idx)
  end

  # Single-mutable-borrow entry point for `Locked[VmRegistry]` / `HostServices` (zero MVS aliasing).
  pub def dispatch_with_services!(
    opcode: UInt16,
    context_id: UInt64,
    owner_group_id: UInt64,
    is_shm_queue: Bool,
    payload: Bytes,
    now_unix_s: UInt64,
    now_mono_ns: UInt64,
    mut svc: sa.HostServices,
    sb: Option[shm_layout.StatusBlockView]
  ) -> sa.DispatchOutcome
    @total_packets += 1_u64
    return handle_auth_hello!(is_shm_queue, payload, now_unix_s, mut svc.auth_mgr) if opcode == op.OP_CTRL_AUTH_HELLO
    return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::AuthRejected, "session not authenticated") if !@authenticated
    match dispatch_control_local_op!(opcode, context_id, owner_group_id, is_shm_queue, payload)
      when Some(out) then return out
      when None      then ()
    end
    if opcode == op.OP_CTRL_DESTROY_CONTEXT || opcode == op.OP_VK_DESTROY_INSTANCE || opcode == op.OP_VK_DESTROY_DEVICE
      return handle_destroy_context_or_instance!(opcode, context_id, owner_group_id, is_shm_queue, payload, mut svc.vram_ledger, sb)
    end
    return dispatch_cuda!(opcode, owner_group_id, payload, mut svc.vram_ledger, sb) if opcode >= op.OP_CUDA_RANGE_START && opcode <= op.OP_CUDA_RANGE_END
    if opcode >= op.OP_WDDM_RANGE_START && opcode <= op.OP_WDDM_RANGE_END
      force_irq = opcode == op.OP_WDDM_RESET_ENGINE || opcode == op.OP_WDDM_SET_SCANOUT_MODE
      _ = ensure_wddm_irq_connected_ex!(force_irq)
      match wddm.dispatch_wddm_op!(opcode, @vm_id, mut @vk_dev, mut @present_ipc, mut @shared_res, @shared_syncs, mut @wddm_scanout, mut @wddm_irq, mut svc.vram_ledger, resolve_sb(sb), payload)
        when Some(out)
          record_wddm_counter!(opcode, out)
          return out
        when None      then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::UnknownOpcode, "unhandled WDDM opcode")
      end
    end
    ctx_idx = match lookup_owned_context(context_id, owner_group_id)
      when Ok(idx)  then idx
      when Err(out) then return out
    end
    match vk_mem.dispatch_vk_mem_service_op!(opcode, @vm_id, mut @contexts, ctx_idx, mut @vk_dev, payload, mut svc.vram_ledger, sb)
      when Some(out) then return out
      when None      then ()
    end
    if opcode == op.OP_VK_DESTROY_IMAGE
      return handle_vk_destroy_image!(ctx_idx, payload, mut svc.vram_ledger, sb)
    end
    if @contexts[ctx_idx].dxvk_proto_mode
      match dxsync.dispatch_dxvk_wsi_service_op!(opcode, @vm_id, mut @contexts, ctx_idx, mut @vk_dev, mut @present_ipc, mut @wsi_pool, mut svc.vram_ledger, sb, @has_shm_heap, payload)
        when Some(out) then return out
        when None      then ()
      end
    end
    if opcode == op.OP_VK_CREATE_SHADER_MODULE
      out = if @contexts[ctx_idx].dxvk_proto_mode
        dxdesc.dispatch_dxvk_create_shader_with_policy!(mut @contexts, ctx_idx, mut @vk_dev, payload, mut svc.spirv_cas, @bda_allowed)
      else
        vk_objs.dispatch_vk_create_shader_with_policy!(mut @contexts, ctx_idx, mut @vk_dev, payload, mut svc.spirv_cas, @bda_allowed)
      end
      if outcome_vk_ok?(ctx_idx, out) then @gpu_counters.shaders_created += 1_u64 end
      out
    elsif opcode == op.OP_VK_CREATE_SHADER_MODULE_BY_HASH
      out = if @contexts[ctx_idx].dxvk_proto_mode
        dxdesc.dispatch_dxvk_create_shader_by_hash_with_policy!(mut @contexts, ctx_idx, mut @vk_dev, payload, svc.spirv_cas, @bda_allowed)
      else
        vk_objs.dispatch_vk_create_shader_by_hash_with_policy!(mut @contexts, ctx_idx, mut @vk_dev, payload, svc.spirv_cas, @bda_allowed)
      end
      if outcome_vk_ok?(ctx_idx, out) then @gpu_counters.shaders_created += 1_u64 end
      out
    elsif opcode == op.OP_VK_QUEUE_SUBMIT2
      decision = svc.drr.admit_submission!(@vm_id, now_mono_ns)
      extra_w = @shared_res.collect_pending_waits(@contexts[ctx_idx].dxvk.imported_shared_surfs)
      vk_sync.dispatch_vk_queue_submit_with_waits!(mut @contexts, ctx_idx, mut @vk_dev, resolve_sb(sb), extra_w, mut @gpu_counters, payload, decision.throttle_ns)
    else
      dispatch_context_vk_local_op!(ctx_idx, opcode, sb, payload)
    end
  end

  pub def dispatch_packet!(
    opcode: UInt16,
    context_id: UInt64,
    owner_group_id: UInt64,
    is_shm_queue: Bool,
    payload: Bytes,
    now_unix_s: UInt64,
    now_mono_ns: UInt64,
    mut auth_mgr: sa.AuthManager,
    mut vram: ledger.HeliosVramLedger,
    mut drr: sched.DrrScheduler,
    mut spirv_cas: cache.SpirvCas,
    sb: Option[shm_layout.StatusBlockView]
  ) -> sa.DispatchOutcome
    @total_packets += 1_u64
    return handle_auth_hello!(is_shm_queue, payload, now_unix_s, mut auth_mgr) if opcode == op.OP_CTRL_AUTH_HELLO
    return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::AuthRejected, "session not authenticated") if !@authenticated
    match dispatch_control_local_op!(opcode, context_id, owner_group_id, is_shm_queue, payload)
      when Some(out) then return out
      when None      then ()
    end
    if opcode == op.OP_CTRL_DESTROY_CONTEXT || opcode == op.OP_VK_DESTROY_INSTANCE || opcode == op.OP_VK_DESTROY_DEVICE
      return handle_destroy_context_or_instance!(opcode, context_id, owner_group_id, is_shm_queue, payload, mut vram, sb)
    end
    return dispatch_cuda!(opcode, owner_group_id, payload, mut vram, sb) if opcode >= op.OP_CUDA_RANGE_START && opcode <= op.OP_CUDA_RANGE_END
    if opcode >= op.OP_WDDM_RANGE_START && opcode <= op.OP_WDDM_RANGE_END
      force_irq = opcode == op.OP_WDDM_RESET_ENGINE || opcode == op.OP_WDDM_SET_SCANOUT_MODE
      _ = ensure_wddm_irq_connected_ex!(force_irq)
      match wddm.dispatch_wddm_op!(opcode, @vm_id, mut @vk_dev, mut @present_ipc, mut @shared_res, @shared_syncs, mut @wddm_scanout, mut @wddm_irq, mut vram, resolve_sb(sb), payload)
        when Some(out)
          record_wddm_counter!(opcode, out)
          return out
        when None      then return sa.DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::UnknownOpcode, "unhandled WDDM opcode")
      end
    end
    ctx_idx = match lookup_owned_context(context_id, owner_group_id)
      when Ok(idx)  then idx
      when Err(out) then return out
    end
    match vk_mem.dispatch_vk_mem_service_op!(opcode, @vm_id, mut @contexts, ctx_idx, mut @vk_dev, payload, mut vram, sb)
      when Some(out) then return out
      when None      then ()
    end
    if opcode == op.OP_VK_DESTROY_IMAGE
      return handle_vk_destroy_image!(ctx_idx, payload, mut vram, sb)
    end
    if @contexts[ctx_idx].dxvk_proto_mode
      match dxsync.dispatch_dxvk_wsi_service_op!(opcode, @vm_id, mut @contexts, ctx_idx, mut @vk_dev, mut @present_ipc, mut @wsi_pool, mut vram, sb, @has_shm_heap, payload)
        when Some(out) then return out
        when None      then ()
      end
    end
    if opcode == op.OP_VK_CREATE_SHADER_MODULE
      out = if @contexts[ctx_idx].dxvk_proto_mode
        dxdesc.dispatch_dxvk_create_shader_with_policy!(mut @contexts, ctx_idx, mut @vk_dev, payload, mut spirv_cas, @bda_allowed)
      else
        vk_objs.dispatch_vk_create_shader_with_policy!(mut @contexts, ctx_idx, mut @vk_dev, payload, mut spirv_cas, @bda_allowed)
      end
      if outcome_vk_ok?(ctx_idx, out) then @gpu_counters.shaders_created += 1_u64 end
      out
    elsif opcode == op.OP_VK_CREATE_SHADER_MODULE_BY_HASH
      out = if @contexts[ctx_idx].dxvk_proto_mode
        dxdesc.dispatch_dxvk_create_shader_by_hash_with_policy!(mut @contexts, ctx_idx, mut @vk_dev, payload, spirv_cas, @bda_allowed)
      else
        vk_objs.dispatch_vk_create_shader_by_hash_with_policy!(mut @contexts, ctx_idx, mut @vk_dev, payload, spirv_cas, @bda_allowed)
      end
      if outcome_vk_ok?(ctx_idx, out) then @gpu_counters.shaders_created += 1_u64 end
      out
    elsif opcode == op.OP_VK_QUEUE_SUBMIT2
      decision = drr.admit_submission!(@vm_id, now_mono_ns)
      extra_w = @shared_res.collect_pending_waits(@contexts[ctx_idx].dxvk.imported_shared_surfs)
      vk_sync.dispatch_vk_queue_submit_with_waits!(mut @contexts, ctx_idx, mut @vk_dev, resolve_sb(sb), extra_w, mut @gpu_counters, payload, decision.throttle_ns)
    else
      dispatch_context_vk_local_op!(ctx_idx, opcode, sb, payload)
    end
  end
end

# Helios Host — Authentication (`AuthManager`), Per-VM Context Table & Packet Dispatcher (`VmSession`)
#
# Exact parity with `helios/crates/helios-host/src/server/mod.rs`, `session/mod.rs`,
# `session/dispatch.rs`, and `cuda/mod.rs`:
# - Single-use `jti` replay protection capped at `65_536` (expired-only eviction; never evicts
#   unexpired JTIs so replay resistance cannot be defeated by flooding)
# - Strict `ClientKind::Viewer` rejection (`HeliosErrorCode::ViewerClientRejected`)
# - Hypervisor-bound SHM bypass (`shm_hypervisor_bound`) when transport is trusted host-provisioned SHM
# - Per-queue `owner_group_id` isolation & `RECLAIM_QUEUE_CONTEXT_ID = u64::MAX` crash cleanup
# - Rejects `OP_CTRL_SHUTDOWN` on shared SHM queues (prevents rogue guest app killing host VM session)
# - Full dispatch for `OP_CTRL_*`, `OP_VK_*` (buffers, memory via `HeliosVramLedger`, SPIR-V via
#   `SpirvCas`, HCMD command stream validation + DRR admission), `OP_WSI_*` (`WsiSyncSlotPool` +
#   `HostSwapchainEntry`), `OP_EVT_VRAM_PRESSURE_ACK`, and `OP_CUDA_*` (shared `HeliosVramLedger`)

module HeliosHostSession

import helios_proto.opcodes as op
import helios_proto.handle as handle
import helios_proto.codec as codec
import helios_proto.auth as auth
import helios_proto.events as events
import helios_proto.present as present
import helios_proto.cmd_stream as cmd_stream
import helios_shm.layout as shm_layout
import config as cfg
import slab as slab
import vram_ledger as ledger
import scheduler as sched
import cache as cache
import gpu_backend as gpu
import present_ipc as pipc

# ============================================================================
# 1. Constants & Verified Auth/Dispatch Invariants
# ============================================================================

pub const MAX_USED_JTI_ENTRIES: UInt64 = 65536_u64
pub const RECLAIM_QUEUE_CONTEXT_ID: UInt64 = 0xFFFF_FFFF_FFFF_FFFF_u64
pub const MAX_VM_CONTEXTS: UInt64 = 64_u64
pub const MAX_SHADER_UPLOAD_BYTES: UInt64 = 16777216_u64
pub const MAX_HCMD_RECORDS_PER_SUBMIT: UInt64 = 65536_u64

pub const HOST_ADVERTISED_FEATURES: UInt64 =
  op.FEAT_COHERENT_SHM | op.FEAT_MULTI_QUEUE | op.FEAT_DOORBELL_EVENTFD |
  op.FEAT_ZERO_COPY_PRESENT | op.FEAT_VRAM_PRESSURE | op.FEAT_TIMELINE_SLOTS |
  op.FEAT_CUDA_PROXY | op.FEAT_BULK_ARENA

pub verified total def auth_jti_store_has_room?(live_entries: UInt64) -> res: Bool
  ensures res == (live_entries < 65536_u64)

  live_entries < MAX_USED_JTI_ENTRIES
end

pub verified total def auth_ticket_not_expired?(expires_unix_s: UInt64, now_unix_s: UInt64) -> res: Bool
  ensures res == (expires_unix_s > now_unix_s)

  expires_unix_s > now_unix_s
end

pub verified total def negotiated_features_mask(requested: UInt64, supported: UInt64) -> res: UInt64
  ensures res <= requested && res <= supported

  requested & supported
end

pub verified total def shutdown_allowed_on_transport?(is_shm_queue: Bool, is_authenticated: Bool) -> res: Bool
  ensures (is_shm_queue ==> res == false)
  ensures (!is_authenticated ==> res == false)
  ensures (!is_shm_queue && is_authenticated ==> res == true)

  !is_shm_queue && is_authenticated
end

pub verified total def context_slot_available?(active_contexts: UInt64) -> res: Bool
  ensures res == (active_contexts < 64_u64)

  active_contexts < MAX_VM_CONTEXTS
end

pub verified total def is_reclaim_context_sentinel?(context_id: UInt64) -> res: Bool
  ensures res == (context_id == 0xFFFF_FFFF_FFFF_FFFF_u64)

  context_id == RECLAIM_QUEUE_CONTEXT_ID
end

# ============================================================================
# 2. `AuthManager` — Single-Use `jti` Replay Protection + Constant-Time HMAC
# ============================================================================

struct JtiRecord
  jti: String
  expires_unix_s: UInt64
end

impl Clone for JtiRecord
  def clone -> JtiRecord
    JtiRecord.new(jti: @jti.clone, expires_unix_s: @expires_unix_s)
  end
end

pub struct AuthManager
  secret: String
  used_jtis: Array[JtiRecord]
end

pub enum AuthVerdict =
  | Accepted(UInt64)                     # negotiated features
  | Rejected(op.HeliosErrorCode, String)

impl AuthManager
  pub def create(secret: StrView) -> AuthManager
    AuthManager.new(
      secret: secret.to_string,
      used_jtis: Array[JtiRecord].new
    )
  end

  pub def requires_auth? -> Bool
    @secret.size > 0
  end

  pub def tracked_jti_count -> UInt64 = @used_jtis.size.to_u64

  def prune_expired!(now_unix_s: UInt64)
    mut kept = Array[JtiRecord].new
    mut i: UInt64 = 0_u64
    n = @used_jtis.size.to_u64
    while i < n
      if @used_jtis[i].expires_unix_s > now_unix_s
        kept.push!(@used_jtis[i].clone)
      end
      i += 1_u64
    end
    @used_jtis = take kept
  end

  def jti_already_used?(jti: StrView) -> Bool
    mut i: UInt64 = 0_u64
    n = @used_jtis.size.to_u64
    while i < n
      if @used_jtis[i].jti == jti
        return true
      end
      i += 1_u64
    end
    false
  end

  pub def verify_hello!(
    req: auth.AuthHelloReq,
    expected_vm_id: Option[String],
    now_unix_s: UInt64,
    hypervisor_bound: Bool
  ) -> AuthVerdict
    # Always reject Viewer clients trying to speak the Helios GPU protocol!
    match req.client_kind
      when auth.ClientKind::Viewer
        return AuthVerdict::Rejected(op.HeliosErrorCode::ViewerClientRejected, "viewer clients cannot connect to helios GPU endpoint")
      when auth.ClientKind::GpuGuest then ()
    end

    if req.protocol_version != op.HELIOS_PROTO_VERSION
      return AuthVerdict::Rejected(op.HeliosErrorCode::UnsupportedFeature, "unsupported protocol version")
    end

    if !cfg.is_valid_vm_id?(req.vm_id)
      return AuthVerdict::Rejected(op.HeliosErrorCode::AuthRejected, "invalid vm_id in AuthHelloReq")
    end

    match expected_vm_id
      when Some(exp)
        if exp != req.vm_id
          return AuthVerdict::Rejected(op.HeliosErrorCode::AuthRejected, "vm_id mismatch for bound session")
        end
      when None then ()
    end

    active_feats = negotiated_features_mask(req.requested_features, HOST_ADVERTISED_FEATURES)

    # Hypervisor-bound SHM or unauthenticated dev mode bypasses ticket signature
    if hypervisor_bound || !requires_auth?
      return AuthVerdict::Accepted(active_feats)
    end

    if req.jti.empty?
      return AuthVerdict::Rejected(op.HeliosErrorCode::AuthRejected, "missing jti")
    end

    if !auth_ticket_not_expired?(req.expires_unix_s, now_unix_s)
      return AuthVerdict::Rejected(op.HeliosErrorCode::AuthRejected, "auth ticket expired")
    end

    if !auth.verify_auth_ticket(@secret.as_bytes, req.vm_id, req.jti, req.expires_unix_s, req.ticket_hmac_hex)
      return AuthVerdict::Rejected(op.HeliosErrorCode::AuthRejected, "invalid auth ticket HMAC")
    end

    # Replay protection: prune expired entries only; never evict unexpired JTIs!
    if !auth_jti_store_has_room?(@used_jtis.size.to_u64)
      prune_expired!(now_unix_s)
    end
    if jti_already_used?(req.jti)
      return AuthVerdict::Rejected(op.HeliosErrorCode::AuthRejected, "replayed auth ticket jti")
    end
    if !auth_jti_store_has_room?(@used_jtis.size.to_u64)
      return AuthVerdict::Rejected(op.HeliosErrorCode::AuthRejected, "replay protection table full")
    end

    @used_jtis.push!(JtiRecord.new(jti: req.jti.clone, expires_unix_s: req.expires_unix_s))
    AuthVerdict::Accepted(active_feats)
  end
end

# ============================================================================
# 3. `DispatchOutcome` & Wire Error Encoding
# ============================================================================

pub struct AsyncEventPacket
  opcode: UInt16
  payload: Array[UInt8]
end

pub struct DispatchOutcome
  has_reply: Bool
  reply_flags: UInt16
  reply_payload: Array[UInt8]
  async_event: Option[AsyncEventPacket]
end

pub def encode_error_payload(vk_result: Int32, code: op.HeliosErrorCode, msg: StrView) -> Array[UInt8]
  mut w = codec.BinWriter.create
  err = events.ErrorReplyPayload.new(
    vk_result: vk_result,
    helios_err: op.helios_error_code_to_u32(code),
    message: msg.to_string
  )
  _ = err.encode(mut w)
  w.to_array
end

impl DispatchOutcome
  pub def none -> DispatchOutcome
    DispatchOutcome.new(
      has_reply: false,
      reply_flags: 0_u16,
      reply_payload: Array[UInt8].new,
      async_event: None
    )
  end

  pub def ok_reply(payload: Array[UInt8]) -> DispatchOutcome
    DispatchOutcome.new(
      has_reply: true,
      reply_flags: 0_u16,
      reply_payload: take payload,
      async_event: None
    )
  end

  pub def ok_reply_with_event(payload: Array[UInt8], evt_opcode: UInt16, evt_payload: Array[UInt8]) -> DispatchOutcome
    DispatchOutcome.new(
      has_reply: true,
      reply_flags: 0_u16,
      reply_payload: take payload,
      async_event: Some(AsyncEventPacket.new(opcode: evt_opcode, payload: take evt_payload))
    )
  end

  pub def err_reply(vk_result: Int32, code: op.HeliosErrorCode, msg: StrView) -> DispatchOutcome
    DispatchOutcome.new(
      has_reply: true,
      reply_flags: op.FLAG_ERROR,
      reply_payload: encode_error_payload(vk_result, code, msg),
      async_event: None
    )
  end
end

# ============================================================================
# 4. Per-Context Virtual GPU Resource Table (`VmContextEntry`)
# ============================================================================

pub struct BufferResource
  size: UInt64
  sanitized_usage: UInt32
  flags: UInt32
  bound_memory: UInt64
end

impl Clone for BufferResource
  pub def clone -> BufferResource
    BufferResource.new(
      size: @size,
      sanitized_usage: @sanitized_usage,
      flags: @flags,
      bound_memory: @bound_memory
    )
  end
end

pub struct MemoryResource
  size: UInt64
  is_device_local: Bool
  is_host_visible: Bool
  zero_initialized: Bool
end

impl Clone for MemoryResource
  pub def clone -> MemoryResource
    MemoryResource.new(
      size: @size,
      is_device_local: @is_device_local,
      is_host_visible: @is_host_visible,
      zero_initialized: @zero_initialized
    )
  end
end

pub struct ShaderResource
  blake3_hash: FixedArray[UInt8, 32]
  word_count: UInt64
end

impl Clone for ShaderResource
  pub def clone -> ShaderResource
    ShaderResource.new(
      blake3_hash: @blake3_hash,
      word_count: @word_count
    )
  end
end

pub struct CudaAllocResource
  device_ptr: UInt64
  size: UInt64
  owner_group_id: UInt64
end

impl Clone for CudaAllocResource
  pub def clone -> CudaAllocResource
    CudaAllocResource.new(
      device_ptr: @device_ptr,
      size: @size,
      owner_group_id: @owner_group_id
    )
  end
end

pub struct VmContextEntry
  alive: Bool
  context_id: UInt64
  device_slot: UInt8
  owner_group_id: UInt64
  app_name: String
  api_version: UInt32
  buffers: slab.GenSlab[BufferResource]
  memories: slab.GenSlab[MemoryResource]
  shaders: slab.GenSlab[ShaderResource]
  swapchains: slab.GenSlab[pipc.HostSwapchainEntry]
  submitted_batches: UInt64
  submitted_records: UInt64
end

impl VmContextEntry
  pub def create(context_id: UInt64, device_slot: UInt8, owner_group_id: UInt64, app_name: StrView, api_version: UInt32) -> VmContextEntry
    VmContextEntry.new(
      alive: true,
      context_id: context_id,
      device_slot: device_slot,
      owner_group_id: owner_group_id,
      app_name: app_name.to_string,
      api_version: api_version,
      buffers: slab.GenSlab[BufferResource].create_default(handle.HandleType::Buffer, device_slot),
      memories: slab.GenSlab[MemoryResource].create_default(handle.HandleType::DeviceMemory, device_slot),
      shaders: slab.GenSlab[ShaderResource].create_default(handle.HandleType::ShaderModule, device_slot),
      swapchains: slab.GenSlab[pipc.HostSwapchainEntry].create_default(handle.HandleType::Swapchain, device_slot),
      submitted_batches: 0_u64,
      submitted_records: 0_u64
    )
  end
end

# ============================================================================
# 5. `HostServices` & `VmSession` — Full Protocol & Resource Dispatcher
# ============================================================================

pub struct HostServices
  auth_mgr: AuthManager
  vram_ledger: ledger.HeliosVramLedger
  drr: sched.DrrScheduler
  spirv_cas: cache.SpirvCas
end

impl HostServices
  pub def create(auth_secret: StrView, total_vram_bytes: UInt64, reserve_bytes: UInt64) -> HostServices
    HostServices.new(
      auth_mgr: AuthManager.create(auth_secret),
      vram_ledger: ledger.HeliosVramLedger.create(total_vram_bytes, reserve_bytes),
      drr: sched.DrrScheduler.create,
      spirv_cas: cache.SpirvCas.create(16777216_u64)
    )
  end
end

pub struct VmSession
  vm_id: String
  authenticated: Bool
  shm_hypervisor_bound: Bool
  active_features: UInt64
  shutdown_requested: Bool
  bda_allowed: Bool
  conditional_rendering_enabled: Bool
  has_shm_heap: Bool
  cuda_available: Bool
  next_context_id: UInt64
  next_cuda_ptr: UInt64
  contexts: Array[VmContextEntry]
  cuda_allocs: Array[CudaAllocResource]
  wsi_pool: pipc.WsiSyncSlotPool
  last_pressure_ack_seq: UInt64
  total_packets: UInt64
end

def pressure_event_to_array(evt: events.VramPressureEvent) -> Array[UInt8]
  arr = evt.to_le_bytes
  mut out = Array[UInt8].with_capacity(48_u64)
  mut i: Int64 = 0
  while i < 48
    out.push!(arr[i])
    i += 1
  end
  out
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
      cuda_available: cuda_available,
      next_context_id: 1_u64,
      next_cuda_ptr: 0x0000_7000_0000_0000_u64,
      contexts: Array[VmContextEntry].new,
      cuda_allocs: Array[CudaAllocResource].new,
      wsi_pool: pipc.WsiSyncSlotPool.create,
      last_pressure_ack_seq: 0_u64,
      total_packets: 0_u64
    )
  end

  pub def set_shm_hypervisor_bound!(bound: Bool)
    @shm_hypervisor_bound = bound
    if bound
      @authenticated = true
      @active_features = HOST_ADVERTISED_FEATURES
    end
  end

  pub def is_authenticated? -> Bool = @authenticated
  pub def shutdown_requested? -> Bool = @shutdown_requested
  pub def context_count -> UInt64
    mut cnt: UInt64 = 0_u64
    mut i: UInt64 = 0_u64
    n = @contexts.size.to_u64
    while i < n
      if @contexts[i].alive
        cnt += 1_u64
      end
      i += 1_u64
    end
    cnt
  end
  pub def cuda_alloc_count -> UInt64 = @cuda_allocs.size.to_u64

  def find_context_idx(context_id: UInt64) -> Option[UInt64]
    mut i: UInt64 = 0_u64
    n = @contexts.size.to_u64
    while i < n
      if @contexts[i].alive && @contexts[i].context_id == context_id
        return Some(i)
      end
      i += 1_u64
    end
    None
  end

  def release_context_at!(
    idx: UInt64,
    mut vram: ledger.HeliosVramLedger,
    sb: Option[shm_layout.StatusBlockView]
  )
    return if !@contexts[idx].alive
    @contexts[idx].alive = false
    # Release all DEVICE_LOCAL memories back into HeliosVramLedger
    mems = @contexts[idx].memories.drain_live!
    mut mi: UInt64 = 0_u64
    while mi < mems.size.to_u64
      if mems[mi].value.is_device_local
        _ = vram.release!(@vm_id, mems[mi].value.size)
      end
      mi += 1_u64
    end
    # Return WSI sync slots back to WsiSyncSlotPool
    swaps = @contexts[idx].swapchains.drain_live!
    mut si: UInt64 = 0_u64
    while si < swaps.size.to_u64
      e = swaps[si].value
      _ = @wsi_pool.free_pair!(pipc.WsiSyncPair.new(acquire_slot: e.acquire_sync_slot, present_slot: e.present_sync_slot))
      si += 1_u64
    end
    _ = @contexts[idx].buffers.drain_live!
    _ = @contexts[idx].shaders.drain_live!
    match sb
      when Some(status_view) then _ = vram.mirror_to_status_block(@vm_id, status_view)
      when None              then ()
    end
  end

  pub def reclaim_owner_group!(
    owner_group_id: UInt64,
    mut vram: ledger.HeliosVramLedger,
    sb: Option[shm_layout.StatusBlockView]
  ) -> UInt64
    mut reclaimed: UInt64 = 0_u64
    mut i: UInt64 = 0_u64
    n = @contexts.size.to_u64
    while i < n
      if @contexts[i].alive && @contexts[i].owner_group_id == owner_group_id
        release_context_at!(i, mut vram, sb)
        reclaimed += 1_u64
      end
      i += 1_u64
    end

    # Also reclaim CUDA allocations owned by this group
    mut kept_cuda = Array[CudaAllocResource].new
    mut ci: UInt64 = 0_u64
    while ci < @cuda_allocs.size.to_u64
      if @cuda_allocs[ci].owner_group_id == owner_group_id
        _ = vram.release!(@vm_id, @cuda_allocs[ci].size)
        reclaimed += 1_u64
      else
        kept_cuda.push!(@cuda_allocs[ci].clone)
      end
      ci += 1_u64
    end
    @cuda_allocs = take kept_cuda
    match sb
      when Some(status_view) then _ = vram.mirror_to_status_block(@vm_id, status_view)
      when None              then ()
    end
    reclaimed
  end

  pub def teardown!(
    mut vram: ledger.HeliosVramLedger,
    sb: Option[shm_layout.StatusBlockView]
  )
    mut i: UInt64 = 0_u64
    n = @contexts.size.to_u64
    while i < n
      if @contexts[i].alive
        release_context_at!(i, mut vram, sb)
      end
      i += 1_u64
    end

    mut ci: UInt64 = 0_u64
    while ci < @cuda_allocs.size.to_u64
      _ = vram.release!(@vm_id, @cuda_allocs[ci].size)
      ci += 1_u64
    end
    @cuda_allocs = Array[CudaAllocResource].new
    match sb
      when Some(status_view) then _ = vram.mirror_to_status_block(@vm_id, status_view)
      when None              then ()
    end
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
    mut svc: HostServices,
    sb: Option[shm_layout.StatusBlockView]
  ) -> DispatchOutcome
    @total_packets += 1_u64

    if opcode == op.OP_CTRL_AUTH_HELLO
      mut r = codec.BinReader.from_bytes(payload)
      req = match auth.AuthHelloReq.decode(mut r)
        when Ok(v)  then v
        when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "malformed AuthHelloReq")
      end
      expected = if @shm_hypervisor_bound then Some(@vm_id.clone) else None end
      match svc.auth_mgr.verify_hello!(req, expected, now_unix_s, @shm_hypervisor_bound)
        when AuthVerdict::Accepted(feats)
          @authenticated = true
          @active_features = feats
          if !@shm_hypervisor_bound
            @vm_id = req.vm_id.clone
          end
          mut w = codec.BinWriter.create
          ack = auth.AuthAckResp.new(accepted: true, active_features: feats, error_code: 0_u32, message: "ok")
          _ = ack.encode(mut w)
          return DispatchOutcome.ok_reply(w.to_array)
        when AuthVerdict::Rejected(code, msg)
          mut w = codec.BinWriter.create
          ack = auth.AuthAckResp.new(accepted: false, active_features: 0_u64, error_code: op.helios_error_code_to_u32(code), message: msg)
          _ = ack.encode(mut w)
          return DispatchOutcome.new(has_reply: true, reply_flags: op.FLAG_ERROR, reply_payload: w.to_array, async_event: None)
      end
    end

    if !@authenticated
      return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::AuthRejected, "session not authenticated")
    end

    if opcode == op.OP_CTRL_PING
      mut echo = Array[UInt8].with_capacity(payload.size)
      mut i: UInt64 = 0_u64
      while i < payload.size
        echo.push!(payload[i])
        i += 1_u64
      end
      return DispatchOutcome.ok_reply(take echo)
    end

    if opcode == op.OP_CTRL_SHUTDOWN
      if !shutdown_allowed_on_transport?(is_shm_queue, @authenticated)
        return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::AuthRejected, "OP_CTRL_SHUTDOWN forbidden on shared SHM queue")
      end
      @shutdown_requested = true
      return DispatchOutcome.ok_reply(Array[UInt8].new)
    end

    if opcode == op.OP_CTRL_CREATE_CONTEXT
      if !context_slot_available?(context_count)
        return DispatchOutcome.err_reply(slab.VK_ERROR_OUT_OF_HOST_MEMORY, op.HeliosErrorCode::HandleCapExceeded, "max VM contexts exceeded")
      end
      mut r = codec.BinReader.from_bytes(payload)
      req = match auth.CreateContextReq.decode(mut r)
        when Ok(v)  then v
        when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "malformed CreateContextReq")
      end
      cid = @next_context_id
      @next_context_id += 1_u64
      dev_slot = ((cid - 1_u64) % 256_u64).to_u8
      @contexts.push!(VmContextEntry.create(cid, dev_slot, owner_group_id, req.app_name, req.api_version))
      mut w = codec.BinWriter.create
      w.write_u64!(cid)
      w.write_u8!(dev_slot)
      return DispatchOutcome.ok_reply(w.to_array)
    end

    if opcode == op.OP_CTRL_DESTROY_CONTEXT
      if is_reclaim_context_sentinel?(context_id)
        reclaimed = reclaim_owner_group!(owner_group_id, mut svc.vram_ledger, sb)
        mut w = codec.BinWriter.create
        w.write_u64!(reclaimed)
        return DispatchOutcome.ok_reply(w.to_array)
      end
      match find_context_idx(context_id)
        when None
          return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::InvalidHandle, "unknown context_id")
        when Some(idx)
          if @contexts[idx].owner_group_id != owner_group_id
            return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::AuthRejected, "cross-owner context destroy rejected")
          end
          release_context_at!(idx, mut svc.vram_ledger, sb)
          return DispatchOutcome.ok_reply(Array[UInt8].new)
      end
    end

    if opcode == op.OP_EVT_VRAM_PRESSURE_ACK
      match events.VramPressureAck.from_le_bytes(payload)
        when Ok(ack)
          @last_pressure_ack_seq = ack.pressure_seq
          return DispatchOutcome.none
        when Err(_)
          return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "malformed VramPressureAck")
      end
    end

    if opcode >= op.OP_CUDA_RANGE_START && opcode <= op.OP_CUDA_RANGE_END
      return dispatch_cuda!(opcode, owner_group_id, payload, mut svc.vram_ledger, sb)
    end

    ctx_idx = match find_context_idx(context_id)
      when Some(idx) then idx
      when None
        return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::InvalidHandle, "unknown Vulkan context_id")
    end
    if @contexts[ctx_idx].owner_group_id != owner_group_id
      return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::AuthRejected, "cross-queue context access denied")
    end

    if opcode == op.OP_VK_CREATE_BUFFER
      dispatch_vk_create_buffer!(ctx_idx, payload)
    elsif opcode == op.OP_VK_DESTROY_BUFFER
      dispatch_vk_destroy_buffer!(ctx_idx, payload)
    elsif opcode == op.OP_VK_ALLOCATE_MEMORY
      dispatch_vk_allocate_memory!(ctx_idx, payload, mut svc.vram_ledger, sb)
    elsif opcode == op.OP_VK_FREE_MEMORY
      dispatch_vk_free_memory!(ctx_idx, payload, mut svc.vram_ledger, sb)
    elsif opcode == op.OP_VK_CREATE_SHADER_MODULE
      dispatch_vk_create_shader!(ctx_idx, payload, mut svc.spirv_cas)
    elsif opcode == op.OP_VK_QUEUE_SUBMIT2
      dispatch_vk_queue_submit!(ctx_idx, payload, now_mono_ns, mut svc.drr)
    elsif opcode == op.OP_WSI_CREATE_SWAPCHAIN
      dispatch_wsi_create_swapchain!(ctx_idx, payload)
    elsif opcode == op.OP_WSI_DESTROY_SWAPCHAIN
      dispatch_wsi_destroy_swapchain!(ctx_idx, payload)
    elsif opcode == op.OP_WSI_PRESENT
      dispatch_wsi_present!(ctx_idx, payload)
    else
      DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::UnknownOpcode, "unhandled opcode")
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
    mut auth_mgr: AuthManager,
    mut vram: ledger.HeliosVramLedger,
    mut drr: sched.DrrScheduler,
    mut spirv_cas: cache.SpirvCas,
    sb: Option[shm_layout.StatusBlockView]
  ) -> DispatchOutcome
    @total_packets += 1_u64

    # 1. Authentication handshake (`OP_CTRL_AUTH_HELLO`)
    if opcode == op.OP_CTRL_AUTH_HELLO
      mut r = codec.BinReader.from_bytes(payload)
      req = match auth.AuthHelloReq.decode(mut r)
        when Ok(v)  then v
        when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "malformed AuthHelloReq")
      end
      expected = if @shm_hypervisor_bound then Some(@vm_id.clone) else None end
      match auth_mgr.verify_hello!(req, expected, now_unix_s, @shm_hypervisor_bound)
        when AuthVerdict::Accepted(feats)
          @authenticated = true
          @active_features = feats
          if !@shm_hypervisor_bound
            @vm_id = req.vm_id.clone
          end
          mut w = codec.BinWriter.create
          ack = auth.AuthAckResp.new(accepted: true, active_features: feats, error_code: 0_u32, message: "ok")
          _ = ack.encode(mut w)
          return DispatchOutcome.ok_reply(w.to_array)
        when AuthVerdict::Rejected(code, msg)
          mut w = codec.BinWriter.create
          ack = auth.AuthAckResp.new(accepted: false, active_features: 0_u64, error_code: op.helios_error_code_to_u32(code), message: msg)
          _ = ack.encode(mut w)
          return DispatchOutcome.new(has_reply: true, reply_flags: op.FLAG_ERROR, reply_payload: w.to_array, async_event: None)
      end
    end

    # Require authentication for all other opcodes
    if !@authenticated
      return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::AuthRejected, "session not authenticated")
    end

    # 2. Control opcodes
    if opcode == op.OP_CTRL_PING
      mut echo = Array[UInt8].with_capacity(payload.size)
      mut i: UInt64 = 0_u64
      while i < payload.size
        echo.push!(payload[i])
        i += 1_u64
      end
      return DispatchOutcome.ok_reply(take echo)
    end

    if opcode == op.OP_CTRL_SHUTDOWN
      if !shutdown_allowed_on_transport?(is_shm_queue, @authenticated)
        return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::AuthRejected, "OP_CTRL_SHUTDOWN forbidden on shared SHM queue")
      end
      @shutdown_requested = true
      return DispatchOutcome.ok_reply(Array[UInt8].new)
    end

    if opcode == op.OP_CTRL_CREATE_CONTEXT
      if !context_slot_available?(context_count)
        return DispatchOutcome.err_reply(slab.VK_ERROR_OUT_OF_HOST_MEMORY, op.HeliosErrorCode::HandleCapExceeded, "max VM contexts exceeded")
      end
      mut r = codec.BinReader.from_bytes(payload)
      req = match auth.CreateContextReq.decode(mut r)
        when Ok(v)  then v
        when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "malformed CreateContextReq")
      end
      cid = @next_context_id
      @next_context_id += 1_u64
      dev_slot = ((cid - 1_u64) % 256_u64).to_u8
      @contexts.push!(VmContextEntry.create(cid, dev_slot, owner_group_id, req.app_name, req.api_version))
      mut w = codec.BinWriter.create
      w.write_u64!(cid)
      w.write_u8!(dev_slot)
      return DispatchOutcome.ok_reply(w.to_array)
    end

    if opcode == op.OP_CTRL_DESTROY_CONTEXT
      if is_reclaim_context_sentinel?(context_id)
        reclaimed = reclaim_owner_group!(owner_group_id, mut vram, sb)
        mut w = codec.BinWriter.create
        w.write_u64!(reclaimed)
        return DispatchOutcome.ok_reply(w.to_array)
      end
      match find_context_idx(context_id)
        when None
          return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::InvalidHandle, "unknown context_id")
        when Some(idx)
          if @contexts[idx].owner_group_id != owner_group_id
            return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::AuthRejected, "cross-owner context destroy rejected")
          end
          release_context_at!(idx, mut vram, sb)
          return DispatchOutcome.ok_reply(Array[UInt8].new)
      end
    end

    # 3. Event ACK (`OP_EVT_VRAM_PRESSURE_ACK`)
    if opcode == op.OP_EVT_VRAM_PRESSURE_ACK
      match events.VramPressureAck.from_le_bytes(payload)
        when Ok(ack)
          @last_pressure_ack_seq = ack.pressure_seq
          return DispatchOutcome.none
        when Err(_)
          return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "malformed VramPressureAck")
      end
    end

    # 4. CUDA Proxy Opcodes (`0x0A00..=0x0AFF`)
    if opcode >= op.OP_CUDA_RANGE_START && opcode <= op.OP_CUDA_RANGE_END
      return dispatch_cuda!(opcode, owner_group_id, payload, mut vram, sb)
    end

    # 5. Context-Scoped Vulkan & WSI Opcodes
    ctx_idx = match find_context_idx(context_id)
      when Some(idx) then idx
      when None
        return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::InvalidHandle, "unknown Vulkan context_id")
    end
    if @contexts[ctx_idx].owner_group_id != owner_group_id
      return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::AuthRejected, "cross-queue context access denied")
    end

    if opcode == op.OP_VK_CREATE_BUFFER
      return dispatch_vk_create_buffer!(ctx_idx, payload)
    elsif opcode == op.OP_VK_DESTROY_BUFFER
      return dispatch_vk_destroy_buffer!(ctx_idx, payload)
    elsif opcode == op.OP_VK_ALLOCATE_MEMORY
      return dispatch_vk_allocate_memory!(ctx_idx, payload, mut vram, sb)
    elsif opcode == op.OP_VK_FREE_MEMORY
      return dispatch_vk_free_memory!(ctx_idx, payload, mut vram, sb)
    elsif opcode == op.OP_VK_CREATE_SHADER_MODULE
      return dispatch_vk_create_shader!(ctx_idx, payload, mut spirv_cas)
    elsif opcode == op.OP_VK_QUEUE_SUBMIT2
      return dispatch_vk_queue_submit!(ctx_idx, payload, now_mono_ns, mut drr)
    elsif opcode == op.OP_WSI_CREATE_SWAPCHAIN
      return dispatch_wsi_create_swapchain!(ctx_idx, payload)
    elsif opcode == op.OP_WSI_DESTROY_SWAPCHAIN
      return dispatch_wsi_destroy_swapchain!(ctx_idx, payload)
    elsif opcode == op.OP_WSI_PRESENT
      return dispatch_wsi_present!(ctx_idx, payload)
    else
      DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::UnknownOpcode, "unhandled opcode")
    end
  end

  def dispatch_vk_create_buffer!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    size = match r.read_u64!
      when Ok(v)  then v
      when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateBuffer missing size")
    end
    usage = match r.read_u32!
      when Ok(v)  then v
      when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateBuffer missing usage")
    end
    flags = match r.read_u32!
      when Ok(v)  then v
      when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateBuffer missing flags")
    end
    sanitized = gpu.sanitize_buffer_usage(usage, @conditional_rendering_enabled, @bda_allowed)
    res = BufferResource.new(size: size, sanitized_usage: sanitized, flags: flags, bound_memory: 0_u64)
    match @contexts[ctx_idx].buffers.insert!(res)
      when Ok(h)
        mut w = codec.BinWriter.create
        w.write_u64!(h.raw)
        w.write_u32!(sanitized)
        DispatchOutcome.ok_reply(w.to_array)
      when Err(e)
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "buffer handle cap exceeded")
    end
  end

  def dispatch_vk_destroy_buffer!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    raw_h = match r.read_u64!
      when Ok(v)  then v
      when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyBuffer missing handle")
    end
    h = handle.HeliosHandle.from_raw(raw_h)
    match @contexts[ctx_idx].buffers.remove!(h)
      when Ok(_)  then DispatchOutcome.ok_reply(Array[UInt8].new)
      when Err(e) then DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid buffer handle")
    end
  end

  def dispatch_vk_allocate_memory!(
    ctx_idx: UInt64,
    payload: Bytes,
    mut vram: ledger.HeliosVramLedger,
    sb: Option[shm_layout.StatusBlockView]
  ) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    size = match r.read_u64!
      when Ok(v)  then v
      when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "AllocateMemory missing size")
    end
    prop_flags = match r.read_u32!
      when Ok(v)  then v
      when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "AllocateMemory missing prop_flags")
    end
    is_dev_local = (prop_flags & gpu.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0_u32
    is_host_vis = (prop_flags & gpu.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0_u32
    zero_init = gpu.memory_requires_zero_init?(is_host_vis, false)

    mut pressure_evt: Option[events.VramPressureEvent] = None
    if is_dev_local
      match vram.try_reserve!(@vm_id, size)
        when Ok(outcome)
          pressure_evt = outcome.pressure_event
        when Err(_)
          return DispatchOutcome.err_reply(-2_i32, op.HeliosErrorCode::VramQuotaExceeded, "VM VRAM quota exceeded")
      end
    end

    mem = MemoryResource.new(
      size: size,
      is_device_local: is_dev_local,
      is_host_visible: is_host_vis,
      zero_initialized: zero_init
    )
    match @contexts[ctx_idx].memories.insert!(mem)
      when Ok(h)
        match sb
          when Some(status_view) then _ = vram.mirror_to_status_block(@vm_id, status_view)
          when None              then ()
        end
        mut w = codec.BinWriter.create
        w.write_u64!(h.raw)
        w.write_bool!(zero_init)
        match pressure_evt
          when Some(evt)
            DispatchOutcome.ok_reply_with_event(w.to_array, op.OP_EVT_VRAM_PRESSURE, pressure_event_to_array(evt))
          when None
            DispatchOutcome.ok_reply(w.to_array)
        end
      when Err(e)
        if is_dev_local
          _ = vram.release!(@vm_id, size)
        end
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "device memory handle cap exceeded")
    end
  end

  def dispatch_vk_free_memory!(
    ctx_idx: UInt64,
    payload: Bytes,
    mut vram: ledger.HeliosVramLedger,
    sb: Option[shm_layout.StatusBlockView]
  ) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    raw_h = match r.read_u64!
      when Ok(v)  then v
      when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "FreeMemory missing handle")
    end
    h = handle.HeliosHandle.from_raw(raw_h)
    match @contexts[ctx_idx].memories.remove!(h)
      when Ok(mem)
        if mem.is_device_local
          _ = vram.release!(@vm_id, mem.size)
          match sb
            when Some(status_view) then _ = vram.mirror_to_status_block(@vm_id, status_view)
            when None              then ()
          end
        end
        DispatchOutcome.ok_reply(Array[UInt8].new)
      when Err(e)
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid device memory handle")
    end
  end

  def dispatch_vk_create_shader!(ctx_idx: UInt64, payload: Bytes, mut spirv_cas: cache.SpirvCas) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    code = match r.read_bytes_capped!(MAX_SHADER_UPLOAD_BYTES)
      when Ok(b)  then b
      when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateShaderModule malformed bytes")
    end
    zero_hash: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
    validated = match spirv_cas.insert_and_validate!(zero_hash, code)
      when Ok(v)  then v
      when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::SpirvValidationFailed, "SPIR-V structural validation failed")
    end
    shader = ShaderResource.new(blake3_hash: validated.blake3_hash, word_count: validated.words.size.to_u64)
    match @contexts[ctx_idx].shaders.insert!(shader)
      when Ok(h)
        mut w = codec.BinWriter.create
        w.write_u64!(h.raw)
        w.write_u64!(validated.words.size.to_u64)
        DispatchOutcome.ok_reply(w.to_array)
      when Err(e)
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "shader handle cap exceeded")
    end
  end

  def dispatch_vk_queue_submit!(
    ctx_idx: UInt64,
    payload: Bytes,
    now_mono_ns: UInt64,
    mut drr: sched.DrrScheduler
  ) -> DispatchOutcome
    decision = drr.admit_submission!(@vm_id, now_mono_ns)
    mut stream_reader = match cmd_stream.CmdStreamReader.from_bytes(payload)
      when Ok(sr) then sr
      when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "malformed HCMD stream")
    end
    mut rec_count: UInt64 = 0_u64
    while rec_count < MAX_HCMD_RECORDS_PER_SUBMIT
      match stream_reader.next_record!
        when Ok(opt)
          match opt
            when Some(_) then rec_count += 1_u64
            when None    then break
          end
        when Err(_)
          return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "corrupted HCMD record")
      end
    end
    @contexts[ctx_idx].submitted_batches += 1_u64
    @contexts[ctx_idx].submitted_records += rec_count
    mut w = codec.BinWriter.create
    w.write_u64!(rec_count)
    w.write_i64!(decision.throttle_ns)
    DispatchOutcome.ok_reply(w.to_array)
  end

  def dispatch_wsi_create_swapchain!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    req = match present.WsiCreateSwapchainReq.decode(mut r)
      when Ok(v)  then v
      when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "malformed WsiCreateSwapchainReq")
    end
    sync_pair = match @wsi_pool.alloc_pair!
      when Some(p) then p
      when None    then return DispatchOutcome.err_reply(slab.VK_ERROR_OUT_OF_HOST_MEMORY, op.HeliosErrorCode::HandleCapExceeded, "WSI sync slot pool exhausted")
    end
    surface_id = @wsi_pool.alloc_surface_id!
    req_mode_u32 = present.present_mode_to_u8(req.helios_present_mode).to_u32
    eff_code = pipc.effective_present_mode_code(req_mode_u32, false, @has_shm_heap)
    eff_mode = match present.present_mode_from_u8(eff_code.to_u8)
      when Ok(m)  then m
      when Err(_) then present.PresentMode::ReadbackStream
    end
    img_cnt = req.image_handles.size.to_u32
    entry = pipc.HostSwapchainEntry.create(
      surface_id,
      req.width,
      req.height,
      req.vk_format,
      img_cnt,
      eff_mode,
      sync_pair
    )
    match @contexts[ctx_idx].swapchains.insert!(take entry)
      when Ok(h)
        resp = present.WsiCreateSwapchainResp.new(
          vk_result: 0_i32,
          timeline_sync_slot: sync_pair.acquire_slot,
          present_id_sync_slot: sync_pair.present_slot,
          image_count: img_cnt,
          direct_present_capable: eff_code == 0_u32
        )
        mut w = codec.BinWriter.create
        resp.encode(mut w)
        w.write_u64!(h.raw)
        DispatchOutcome.ok_reply(w.to_array)
      when Err(e)
        _ = @wsi_pool.free_pair!(sync_pair)
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "swapchain handle cap exceeded")
    end
  end

  def dispatch_wsi_destroy_swapchain!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    req = match present.WsiDestroySwapchainReq.decode(mut r)
      when Ok(v)  then v
      when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "malformed WsiDestroySwapchainReq")
    end
    match @contexts[ctx_idx].swapchains.remove!(req.swapchain_handle)
      when Ok(entry)
        _ = @wsi_pool.free_pair!(pipc.WsiSyncPair.new(acquire_slot: entry.acquire_sync_slot, present_slot: entry.present_sync_slot))
        DispatchOutcome.ok_reply(Array[UInt8].new)
      when Err(e)
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid swapchain handle")
    end
  end

  def dispatch_wsi_present!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    req = match present.WsiPresentReq.decode(mut r)
      when Ok(v)  then v
      when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "malformed WsiPresentReq")
    end
    mut entry = match @contexts[ctx_idx].swapchains.get_clone(req.swapchain_handle)
      when Ok(e)  then e
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid swapchain handle")
    end
    pid = if req.present_id > 0_u64 then req.present_id else entry.alloc_present_id! end
    entry.last_completed_present_id = pid
    w_px = entry.width
    h_px = entry.height
    bpp = pipc.vk_format_bpp(entry.vk_format)
    stride = w_px * bpp
    _ = @contexts[ctx_idx].swapchains.replace!(req.swapchain_handle, take entry)

    resp = present.WsiPresentResp.new(
      vk_result: 0_i32,
      width: w_px,
      height: h_px,
      stride: stride,
      stream_pixels: Array[UInt8].new,
      pixel_encoding: present.PIXEL_ENCODING_RAW,
      dirty_y_start: 0_u32,
      dirty_y_end: 0_u32,
      shm_payload_len: 0_u32
    )
    mut w = codec.BinWriter.create
    _ = resp.encode(mut w)
    DispatchOutcome.ok_reply(w.to_array)
  end

  def dispatch_cuda!(
    opcode: UInt16,
    owner_group_id: UInt64,
    payload: Bytes,
    mut vram: ledger.HeliosVramLedger,
    sb: Option[shm_layout.StatusBlockView]
  ) -> DispatchOutcome
    if !@cuda_available
      mut w = codec.BinWriter.create
      w.write_u32!(gpu.CUDA_ERROR_NO_DEVICE)
      return DispatchOutcome.ok_reply(w.to_array)
    end

    if opcode == op.OP_CUDA_INIT
      mut w = codec.BinWriter.create
      w.write_u32!(gpu.CUDA_SUCCESS)
      return DispatchOutcome.ok_reply(w.to_array)
    elsif opcode == op.OP_CUDA_DEVICE_GET_COUNT
      mut w = codec.BinWriter.create
      w.write_u32!(gpu.CUDA_SUCCESS)
      w.write_i32!(1_i32)
      return DispatchOutcome.ok_reply(w.to_array)
    elsif opcode == op.OP_CUDA_MEM_ALLOC
      mut r = codec.BinReader.from_bytes(payload)
      bytes = match r.read_u64!
        when Ok(v)  then v
        when Err(_)
          mut w = codec.BinWriter.create
          w.write_u32!(gpu.CUDA_ERROR_INVALID_VALUE)
          return DispatchOutcome.ok_reply(w.to_array)
      end
      match vram.try_reserve!(@vm_id, bytes)
        when Err(_)
          mut w = codec.BinWriter.create
          w.write_u32!(gpu.CUDA_ERROR_OUT_OF_MEMORY)
          return DispatchOutcome.ok_reply(w.to_array)
        when Ok(outcome)
          dptr = @next_cuda_ptr
          @next_cuda_ptr += if bytes == 0_u64 then 4096_u64 else ((bytes + 4095_u64) / 4096_u64) * 4096_u64 end
          @cuda_allocs.push!(CudaAllocResource.new(device_ptr: dptr, size: bytes, owner_group_id: owner_group_id))
          match sb
            when Some(status_view) then _ = vram.mirror_to_status_block(@vm_id, status_view)
            when None              then ()
          end
          mut w = codec.BinWriter.create
          w.write_u32!(gpu.CUDA_SUCCESS)
          w.write_u64!(dptr)
          match outcome.pressure_event
            when Some(evt)
              return DispatchOutcome.ok_reply_with_event(w.to_array, op.OP_EVT_VRAM_PRESSURE, pressure_event_to_array(evt))
            when None
              return DispatchOutcome.ok_reply(w.to_array)
          end
      end
    elsif opcode == op.OP_CUDA_MEM_FREE
      mut r = codec.BinReader.from_bytes(payload)
      dptr = match r.read_u64!
        when Ok(v)  then v
        when Err(_)
          mut w = codec.BinWriter.create
          w.write_u32!(gpu.CUDA_ERROR_INVALID_VALUE)
          return DispatchOutcome.ok_reply(w.to_array)
      end
      mut i: UInt64 = 0_u64
      n = @cuda_allocs.size.to_u64
      while i < n
        if @cuda_allocs[i].device_ptr == dptr && @cuda_allocs[i].owner_group_id == owner_group_id
          freed = @cuda_allocs[i].size
          last = n - 1_u64
          if i != last
            @cuda_allocs[i] = @cuda_allocs[last].clone
          end
          _ = @cuda_allocs.pop!
          _ = vram.release!(@vm_id, freed)
          match sb
            when Some(status_view) then _ = vram.mirror_to_status_block(@vm_id, status_view)
            when None              then ()
          end
          mut w = codec.BinWriter.create
          w.write_u32!(gpu.CUDA_SUCCESS)
          return DispatchOutcome.ok_reply(w.to_array)
        end
        i += 1_u64
      end
      mut w = codec.BinWriter.create
      w.write_u32!(gpu.CUDA_ERROR_INVALID_HANDLE)
      return DispatchOutcome.ok_reply(w.to_array)
    else
      mut w = codec.BinWriter.create
      w.write_u32!(gpu.CUDA_ERROR_NOT_SUPPORTED)
      return DispatchOutcome.ok_reply(w.to_array)
    end
  end
end

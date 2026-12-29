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
import std.os.ffi as ffi
import config as cfg
import slab as slab
import vram_ledger as ledger
import scheduler as sched
import cache as cache
import gpu_backend as gpu
import present_ipc as pipc
import vk_exec as vk_exec
import cuda_exec as cuda_exec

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
    for i in 0_u64...@used_jtis.size.to_u64
      if @used_jtis[i].expires_unix_s > now_unix_s
        kept.push!(@used_jtis[i].clone)
      end
    end
    @used_jtis = take kept
  end

  def jti_already_used?(jti: StrView) -> Bool
    for i in 0_u64...@used_jtis.size.to_u64
      if @used_jtis[i].jti == jti
        return true
      end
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
      reply_payload: payload,
      async_event: None
    )
  end

  pub def ok_reply_with_event(payload: Array[UInt8], evt_opcode: UInt16, evt_payload: Array[UInt8]) -> DispatchOutcome
    DispatchOutcome.new(
      has_reply: true,
      reply_flags: 0_u16,
      reply_payload: payload,
      async_event: Some(AsyncEventPacket.new(opcode: evt_opcode, payload: evt_payload))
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
  vk_handle: UInt64
end

impl Clone for BufferResource
  pub def clone -> BufferResource
    BufferResource.new(
      size: @size,
      sanitized_usage: @sanitized_usage,
      flags: @flags,
      bound_memory: @bound_memory,
      vk_handle: @vk_handle
    )
  end
end

pub struct MemoryResource
  size: UInt64
  is_device_local: Bool
  is_host_visible: Bool
  zero_initialized: Bool
  vk_handle: UInt64
end

impl Clone for MemoryResource
  pub def clone -> MemoryResource
    MemoryResource.new(
      size: @size,
      is_device_local: @is_device_local,
      is_host_visible: @is_host_visible,
      zero_initialized: @zero_initialized,
      vk_handle: @vk_handle
    )
  end
end

pub struct ShaderResource
  blake3_hash: FixedArray[UInt8, 32]
  word_count: UInt64
  vk_handle: UInt64
end

impl Clone for ShaderResource
  pub def clone -> ShaderResource
    ShaderResource.new(
      blake3_hash: @blake3_hash,
      word_count: @word_count,
      vk_handle: @vk_handle
    )
  end
end

pub struct ImageResource
  width: UInt32
  height: UInt32
  vk_format: UInt32
  usage: UInt32
  bound_memory: UInt64
  vk_handle: UInt64
end

impl Clone for ImageResource
  pub def clone -> ImageResource
    ImageResource.new(
      width: @width,
      height: @height,
      vk_format: @vk_format,
      usage: @usage,
      bound_memory: @bound_memory,
      vk_handle: @vk_handle
    )
  end
end

pub struct FenceResource
  signaled: Bool
  vk_handle: UInt64
end

impl Clone for FenceResource
  pub def clone -> FenceResource
    FenceResource.new(
      signaled: @signaled,
      vk_handle: @vk_handle
    )
  end
end

pub struct VkObjResource
  vk_handle: UInt64
end

impl Clone for VkObjResource
  pub def clone -> VkObjResource
    VkObjResource.new(vk_handle: @vk_handle)
  end
end

pub struct IcdBufferEntry
  guest_handle: UInt64
  alive: Bool
  size: UInt64
  sanitized_usage: UInt32
  bound_memory: UInt64
  vk_handle: UInt64
end

pub struct IcdMemoryEntry
  guest_handle: UInt64
  alive: Bool
  size: UInt64
  is_device_local: Bool
  is_host_visible: Bool
  zero_initialized: Bool
  vk_handle: UInt64
end

pub struct IcdFenceEntry
  guest_handle: UInt64
  alive: Bool
  signaled: Bool
  vk_handle: UInt64
end

pub struct VmContextEntry
  alive: Bool
  icd_wire_mode: Bool
  context_id: UInt64
  device_slot: UInt8
  owner_group_id: UInt64
  app_name: String
  api_version: UInt32
  buffers: slab.GenSlab[BufferResource]
  memories: slab.GenSlab[MemoryResource]
  images: slab.GenSlab[ImageResource]
  image_views: slab.GenSlab[VkObjResource]
  samplers: slab.GenSlab[VkObjResource]
  shaders: slab.GenSlab[ShaderResource]
  desc_set_layouts: slab.GenSlab[VkObjResource]
  desc_pools: slab.GenSlab[VkObjResource]
  desc_sets: slab.GenSlab[VkObjResource]
  pipeline_layouts: slab.GenSlab[VkObjResource]
  pipelines: slab.GenSlab[VkObjResource]
  render_passes: slab.GenSlab[VkObjResource]
  framebuffers: slab.GenSlab[VkObjResource]
  fences: slab.GenSlab[FenceResource]
  semaphores: slab.GenSlab[VkObjResource]
  query_pools: slab.GenSlab[VkObjResource]
  swapchains: slab.GenSlab[pipc.HostSwapchainEntry]
  icd_buffers: Array[IcdBufferEntry]
  icd_memories: Array[IcdMemoryEntry]
  icd_fences: Array[IcdFenceEntry]
  replay_table: vk_exec.VkReplayTable
  wsi_vk_image: UInt64
  wsi_export_buf: UInt64
  wsi_export_mem: UInt64
  wsi_export_surface_id: UInt64
  submitted_batches: UInt64
  submitted_records: UInt64
end

impl VmContextEntry
  pub def create(context_id: UInt64, device_slot: UInt8, owner_group_id: UInt64, app_name: StrView, api_version: UInt32) -> VmContextEntry
    VmContextEntry.new(
      alive: true,
      icd_wire_mode: false,
      context_id: context_id,
      device_slot: device_slot,
      owner_group_id: owner_group_id,
      app_name: app_name.to_string,
      api_version: api_version,
      buffers: slab.GenSlab[BufferResource].create_default(handle.HandleType::Buffer, device_slot),
      memories: slab.GenSlab[MemoryResource].create_default(handle.HandleType::DeviceMemory, device_slot),
      images: slab.GenSlab[ImageResource].create_default(handle.HandleType::Image, device_slot),
      image_views: slab.GenSlab[VkObjResource].create_default(handle.HandleType::ImageView, device_slot),
      samplers: slab.GenSlab[VkObjResource].create_default(handle.HandleType::Sampler, device_slot),
      shaders: slab.GenSlab[ShaderResource].create_default(handle.HandleType::ShaderModule, device_slot),
      desc_set_layouts: slab.GenSlab[VkObjResource].create_default(handle.HandleType::DescriptorSetLayout, device_slot),
      desc_pools: slab.GenSlab[VkObjResource].create_default(handle.HandleType::DescriptorPool, device_slot),
      desc_sets: slab.GenSlab[VkObjResource].create_default(handle.HandleType::DescriptorSet, device_slot),
      pipeline_layouts: slab.GenSlab[VkObjResource].create_default(handle.HandleType::PipelineLayout, device_slot),
      pipelines: slab.GenSlab[VkObjResource].create_default(handle.HandleType::Pipeline, device_slot),
      render_passes: slab.GenSlab[VkObjResource].create_default(handle.HandleType::RenderPass, device_slot),
      framebuffers: slab.GenSlab[VkObjResource].create_default(handle.HandleType::Framebuffer, device_slot),
      fences: slab.GenSlab[FenceResource].create_default(handle.HandleType::Fence, device_slot),
      semaphores: slab.GenSlab[VkObjResource].create_default(handle.HandleType::Semaphore, device_slot),
      query_pools: slab.GenSlab[VkObjResource].create_default(handle.HandleType::QueryPool, device_slot),
      swapchains: slab.GenSlab[pipc.HostSwapchainEntry].create_default(handle.HandleType::Swapchain, device_slot),
      icd_buffers: Array[IcdBufferEntry].new,
      icd_memories: Array[IcdMemoryEntry].new,
      icd_fences: Array[IcdFenceEntry].new,
      replay_table: vk_exec.VkReplayTable.create,
      wsi_vk_image: 0_u64,
      wsi_export_buf: 0_u64,
      wsi_export_mem: 0_u64,
      wsi_export_surface_id: 0_u64,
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
  contexts: Array[VmContextEntry]
  vk_dev: vk_exec.VkExecDevice
  cuda_engine: cuda_exec.CudaSessionEngine
  present_ipc: pipc.PresentIpcClient
  wsi_pool: pipc.WsiSyncSlotPool
  last_pressure_ack_seq: UInt64
  total_packets: UInt64
end

def pressure_event_to_array(evt: events.VramPressureEvent) -> Array[UInt8]
  arr = evt.to_le_bytes
  mut out = Array[UInt8].with_capacity(48_u64)
  for i in 0...48
    out.push!(arr[i])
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
      contexts: Array[VmContextEntry].new,
      vk_dev: vk_exec.VkExecDevice.empty,
      cuda_engine: cuda_exec.CudaSessionEngine.create(cuda_available),
      present_ipc: pipc.PresentIpcClient.connect_optional(None),
      wsi_pool: pipc.WsiSyncSlotPool.create,
      last_pressure_ack_seq: 0_u64,
      total_packets: 0_u64
    )
  end

  # Activates the real physical headless Vulkan 1.3 execution engine (`libvulkan.so.1`) on this VM session.
  pub def enable_real_vulkan!(preferred_gpu: Option[UInt32]) -> Result[Int32, Int32]
    if @vk_dev.alive?
      return Ok(0_i32)
    end
    dev = match vk_exec.VkExecDevice.open(preferred_gpu, @bda_allowed)
      when Ok(d)   then d
      when Err(rc) then return Err(rc)
    end
    @vk_dev = take dev
    Ok(0_i32)
  end

  pub def has_real_vulkan? -> Bool = @vk_dev.alive?

  pub def register_pinned_shm!(base_ptr: RawPtr, byte_len: UInt64) -> Bool
    @cuda_engine.register_pinned_shm!(base_ptr, byte_len)
  end

  pub def unregister_pinned_shm!
    @cuda_engine.unregister_pinned_shm!
  end

  pub def vm_id -> StrView = @vm_id

  pub def attach_present_ipc!(socket_path: Option[String])
    @present_ipc.close!
    @present_ipc = pipc.PresentIpcClient.connect_optional(socket_path)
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
    for i in 0_u64...@contexts.size.to_u64
      if @contexts[i].alive
        cnt += 1_u64
      end
    end
    cnt
  end
  pub def cuda_alloc_count -> UInt64 = @cuda_engine.live_alloc_count

  def find_context_idx(context_id: UInt64) -> Option[UInt64]
    for i in 0_u64...@contexts.size.to_u64
      if @contexts[i].alive && @contexts[i].context_id == context_id
        return Some(i)
      end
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
    if @vk_dev.alive?
      _ = @vk_dev.device_wait_idle!
    end
    # Destroy native Vulkan objects in strict dependency order before freeing bound memory
    fbs = @contexts[idx].framebuffers.drain_live!
    for fbi in 0_u64...fbs.size.to_u64
      if @vk_dev.alive? && fbs[fbi].value.vk_handle != 0_u64 then @vk_dev.destroy_framebuffer!(fbs[fbi].value.vk_handle) end
    end
    pipes = @contexts[idx].pipelines.drain_live!
    for pi in 0_u64...pipes.size.to_u64
      if @vk_dev.alive? && pipes[pi].value.vk_handle != 0_u64 then @vk_dev.destroy_pipeline!(pipes[pi].value.vk_handle) end
    end
    plays = @contexts[idx].pipeline_layouts.drain_live!
    for pli in 0_u64...plays.size.to_u64
      if @vk_dev.alive? && plays[pli].value.vk_handle != 0_u64 then @vk_dev.destroy_pipeline_layout!(plays[pli].value.vk_handle) end
    end
    rps = @contexts[idx].render_passes.drain_live!
    for rpi in 0_u64...rps.size.to_u64
      if @vk_dev.alive? && rps[rpi].value.vk_handle != 0_u64 then @vk_dev.destroy_render_pass!(rps[rpi].value.vk_handle) end
    end
    _ = @contexts[idx].desc_sets.drain_live!
    dpools = @contexts[idx].desc_pools.drain_live!
    for dpi in 0_u64...dpools.size.to_u64
      if @vk_dev.alive? && dpools[dpi].value.vk_handle != 0_u64 then @vk_dev.destroy_descriptor_pool!(dpools[dpi].value.vk_handle) end
    end
    dsls = @contexts[idx].desc_set_layouts.drain_live!
    for dli in 0_u64...dsls.size.to_u64
      if @vk_dev.alive? && dsls[dli].value.vk_handle != 0_u64 then @vk_dev.destroy_descriptor_set_layout!(dsls[dli].value.vk_handle) end
    end
    iviews = @contexts[idx].image_views.drain_live!
    for ivi in 0_u64...iviews.size.to_u64
      if @vk_dev.alive? && iviews[ivi].value.vk_handle != 0_u64 then @vk_dev.destroy_image_view!(iviews[ivi].value.vk_handle) end
    end
    samps = @contexts[idx].samplers.drain_live!
    for smpi in 0_u64...samps.size.to_u64
      if @vk_dev.alive? && samps[smpi].value.vk_handle != 0_u64 then @vk_dev.destroy_sampler!(samps[smpi].value.vk_handle) end
    end
    shs = @contexts[idx].shaders.drain_live!
    for shi in 0_u64...shs.size.to_u64
      if @vk_dev.alive? && shs[shi].value.vk_handle != 0_u64 then @vk_dev.destroy_shader_module!(shs[shi].value.vk_handle) end
    end
    bufs = @contexts[idx].buffers.drain_live!
    for bi in 0_u64...bufs.size.to_u64
      if @vk_dev.alive? && bufs[bi].value.vk_handle != 0_u64 then @vk_dev.destroy_buffer!(bufs[bi].value.vk_handle) end
    end
    imgs = @contexts[idx].images.drain_live!
    for ii in 0_u64...imgs.size.to_u64
      if @vk_dev.alive? && imgs[ii].value.vk_handle != 0_u64 then @vk_dev.destroy_image!(imgs[ii].value.vk_handle) end
    end
    qps = @contexts[idx].query_pools.drain_live!
    for qpi in 0_u64...qps.size.to_u64
      if @vk_dev.alive? && qps[qpi].value.vk_handle != 0_u64 then @vk_dev.destroy_query_pool!(qps[qpi].value.vk_handle) end
    end
    fns = @contexts[idx].fences.drain_live!
    for fi in 0_u64...fns.size.to_u64
      if @vk_dev.alive? && fns[fi].value.vk_handle != 0_u64 then @vk_dev.destroy_fence!(fns[fi].value.vk_handle) end
    end
    sems = @contexts[idx].semaphores.drain_live!
    for smi in 0_u64...sems.size.to_u64
      if @vk_dev.alive? && sems[smi].value.vk_handle != 0_u64 then @vk_dev.destroy_semaphore!(sems[smi].value.vk_handle) end
    end
    # Release all DEVICE_LOCAL memories back into HeliosVramLedger & free native VkDeviceMemory
    mems = @contexts[idx].memories.drain_live!
    for mi in 0_u64...mems.size.to_u64
      if @vk_dev.alive? && mems[mi].value.vk_handle != 0_u64
        @vk_dev.free_memory!(mems[mi].value.vk_handle)
      end
      if mems[mi].value.is_device_local
        _ = vram.release!(@vm_id, mems[mi].value.size)
      end
    end
    # Release ICD client-handle GPU resources in dependency order (buffers/fences before memories)
    for ibi in 0_u64...@contexts[idx].icd_buffers.size.to_u64
      if @contexts[idx].icd_buffers[ibi].alive
        vh = @contexts[idx].icd_buffers[ibi].vk_handle
        @contexts[idx].icd_buffers[ibi].alive = false
        if @vk_dev.alive? && vh != 0_u64 then @vk_dev.destroy_buffer!(vh) end
      end
    end
    for ifi in 0_u64...@contexts[idx].icd_fences.size.to_u64
      if @contexts[idx].icd_fences[ifi].alive
        vh = @contexts[idx].icd_fences[ifi].vk_handle
        @contexts[idx].icd_fences[ifi].alive = false
        if @vk_dev.alive? && vh != 0_u64 then @vk_dev.destroy_fence!(vh) end
      end
    end
    for imi in 0_u64...@contexts[idx].icd_memories.size.to_u64
      if @contexts[idx].icd_memories[imi].alive
        vh = @contexts[idx].icd_memories[imi].vk_handle
        is_dl = @contexts[idx].icd_memories[imi].is_device_local
        msz = @contexts[idx].icd_memories[imi].size
        @contexts[idx].icd_memories[imi].alive = false
        if @vk_dev.alive? && vh != 0_u64 then @vk_dev.free_memory!(vh) end
        if is_dl then _ = vram.release!(@vm_id, msz) end
      end
    end
    # Return WSI sync slots back to WsiSyncSlotPool & notify PresentIPC
    swaps = @contexts[idx].swapchains.drain_live!
    for si in 0_u64...swaps.size.to_u64
      e = swaps[si].value
      if @present_ipc.connected?
        _ = @present_ipc.send_unregister_surface!(present.unregister_surface_new(0_u16, @contexts[idx].context_id, e.surface_id))
      end
      _ = @wsi_pool.free_pair!(pipc.WsiSyncPair.new(acquire_slot: e.acquire_sync_slot, present_slot: e.present_sync_slot))
    end
    @contexts[idx].wsi_vk_image = 0_u64
    if @contexts[idx].wsi_export_buf != 0_u64 || @contexts[idx].wsi_export_mem != 0_u64
      if @vk_dev.alive?
        @vk_dev.destroy_exported_linear_surface!(@contexts[idx].wsi_export_buf, @contexts[idx].wsi_export_mem)
      end
      @contexts[idx].wsi_export_buf = 0_u64
      @contexts[idx].wsi_export_mem = 0_u64
      @contexts[idx].wsi_export_surface_id = 0_u64
    end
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
    for i in 0_u64...@contexts.size.to_u64
      if @contexts[i].alive && @contexts[i].owner_group_id == owner_group_id
        release_context_at!(i, mut vram, sb)
        reclaimed += 1_u64
      end
    end

    # Also reclaim real CUDA contexts/allocations/streams/events/modules owned by this group
    reclaimed += @cuda_engine.reclaim_owner_group!(@vm_id, owner_group_id, mut vram, sb)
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
    for i in 0_u64...@contexts.size.to_u64
      if @contexts[i].alive
        release_context_at!(i, mut vram, sb)
      end
    end

    @cuda_engine.teardown!(@vm_id, mut vram, sb)
    @vk_dev.destroy!
    @present_ipc.close!
    match sb
      when Some(status_view) then _ = vram.mirror_to_status_block(@vm_id, status_view)
      when None              then ()
    end
  end

  def vk_result_ok_reply(rc: Int32) -> DispatchOutcome
    mut w = codec.BinWriter.create
    w.write_i32!(rc)
    DispatchOutcome.ok_reply(w.to_array)
  end

  def handle_create_context_or_instance!(
    opcode: UInt16,
    owner_group_id: UInt64,
    payload: Bytes
  ) -> DispatchOutcome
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
    mut entry = VmContextEntry.create(cid, dev_slot, owner_group_id, req.app_name, req.api_version)
    entry.icd_wire_mode = (opcode == op.OP_VK_CREATE_INSTANCE)
    @contexts.push!(take entry)
    mut w = codec.BinWriter.create
    w.write_u64!(cid)
    @vk_dev.encode_physical_device_snapshot(mut w, @has_shm_heap)
    DispatchOutcome.ok_reply(w.to_array)
  end

  def handle_vk_create_device!(
    context_id: UInt64,
    owner_group_id: UInt64,
    payload: Bytes
  ) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    dev_handle_raw = match r.read_u64!
      when Ok(v)  then v
      when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateDevice missing device_handle")
    end
    _phys_idx = match r.read_u32!
      when Ok(v)  then v
      when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateDevice missing physical_device_index")
    end
    ext_len = match r.read_u32!
      when Ok(v)  then v
      when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateDevice missing enabled_extensions len")
    end
    return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "too many device extensions") if ext_len > 256_u32
    for _ei in 0_u32...ext_len
      _ = match r.read_str_capped!(256_u64)
        when Ok(_)  then ()
        when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateDevice truncated extension")
      end
    end
    qf_len = match r.read_u32!
      when Ok(v)  then v
      when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateDevice missing queue_families len")
    end
    return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "too many queue families") if qf_len > 64_u32
    for _qi in 0_u32...qf_len
      _ = match r.read_u32! when Ok(_) then () when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateDevice truncated qfi") end
      _ = match r.read_u32! when Ok(_) then () when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateDevice truncated qcnt") end
    end
    request_bda = match r.read_bool!
      when Ok(v)  then v
      when Err(_) then false
    end
    dev_slot = handle.HeliosHandle.from_raw(dev_handle_raw).device_slot
    if dev_slot == 0_u8
      return DispatchOutcome.err_reply(-3_i32, op.HeliosErrorCode::InvalidHandle, "CreateDevice device_slot must be in 1..=255")
    end
    match find_context_idx(context_id)
      when Some(existing_idx)
        if @contexts[existing_idx].owner_group_id != owner_group_id
          return DispatchOutcome.err_reply(-3_i32, op.HeliosErrorCode::AuthRejected, "CreateDevice target key belongs to another queue")
        end
        @contexts[existing_idx].icd_wire_mode = true
      when None
        if !context_slot_available?(context_count)
          return DispatchOutcome.err_reply(slab.VK_ERROR_OUT_OF_HOST_MEMORY, op.HeliosErrorCode::HandleCapExceeded, "max VM contexts exceeded")
        end
        mut dev_entry = VmContextEntry.create(context_id, dev_slot, owner_group_id, "vk-device", gpu.VK_API_VERSION_1_3)
        dev_entry.icd_wire_mode = true
        @contexts.push!(take dev_entry)
    end
    mut w = codec.BinWriter.create
    w.write_i32!(gpu.VK_SUCCESS)
    w.write_bool!(@has_shm_heap && @vk_dev.supports_external_memory_host?)
    w.write_u64!(0_u64) # super_slab_size
    w.write_u32!(0_u32) # super_slab_count
    w.write_bool!(@bda_allowed && request_bda)
    DispatchOutcome.ok_reply(w.to_array)
  end

  def handle_destroy_context_or_instance!(
    opcode: UInt16,
    context_id: UInt64,
    owner_group_id: UInt64,
    mut vram: ledger.HeliosVramLedger,
    sb: Option[shm_layout.StatusBlockView]
  ) -> DispatchOutcome
    if is_reclaim_context_sentinel?(context_id)
      reclaimed = reclaim_owner_group!(owner_group_id, mut vram, sb)
      mut w = codec.BinWriter.create
      w.write_u64!(reclaimed)
      return DispatchOutcome.ok_reply(w.to_array)
    end
    if opcode == op.OP_VK_DESTROY_INSTANCE
      for ci in 0_u64...@contexts.size.to_u64
        if @contexts[ci].alive && @contexts[ci].owner_group_id == owner_group_id
          c = @contexts[ci].context_id
          if c == context_id || (context_id != 0_u64 && (c / 256_u64) == context_id)
            release_context_at!(ci, mut vram, sb)
          end
        end
      end
      return vk_result_ok_reply(gpu.VK_SUCCESS)
    end
    if opcode == op.OP_VK_DESTROY_DEVICE
      match find_context_idx(context_id)
        when Some(idx)
          if @contexts[idx].owner_group_id == owner_group_id
            release_context_at!(idx, mut vram, sb)
          end
        when None then ()
      end
      return vk_result_ok_reply(gpu.VK_SUCCESS)
    end
    match find_context_idx(context_id)
      when None
        DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::InvalidHandle, "unknown context_id")
      when Some(idx)
        if @contexts[idx].owner_group_id != owner_group_id
          return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::AuthRejected, "cross-owner context destroy rejected")
        end
        release_context_at!(idx, mut vram, sb)
        DispatchOutcome.ok_reply(Array[UInt8].new)
    end
  end

  # Zero-copy pinned `BulkArena` fast path for bulk HtoD / Vulkan memory uploads:
  # reads header fields directly from `slice_addr` and DMAs/copies straight from pinned SHM
  # without allocating or copying into an intermediate `bulk_buf`!
  pub def dispatch_bulk_raw_fast_path!(
    opcode: UInt16,
    context_id: UInt64,
    owner_group_id: UInt64,
    slice_addr: UInt64,
    slice_len: UInt64
  ) -> Option[DispatchOutcome]
    return None if !@authenticated || slice_addr == 0_u64

    if opcode == op.OP_CUDA_MEMCPY_HTOD
      return None if slice_len < 20_u64
      @total_packets += 1_u64
      if !@cuda_available
        return Some(DispatchOutcome.ok_reply(cuda_exec.encode_cuda_resp_status(gpu.CUDA_ERROR_NO_DEVICE)))
      end
      cid = Mem.volatile_read_u64(slice_addr)
      dst = Mem.volatile_read_u64(slice_addr + 8_u64)
      dlen = Mem.volatile_read_u32(slice_addr + 16_u64).to_u64
      if dlen > (slice_len - 20_u64)
        return Some(DispatchOutcome.ok_reply(cuda_exec.encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)))
      end
      src_ptr = trusted(reason: "converting validated BulkArenaSlice G2H data address to RawPtr for cuMemcpyHtoD") do
        ffi.u64_to_ptr(slice_addr + 20_u64)
      end
      resp = @cuda_engine.memcpy_htod_raw!(cid, dst, src_ptr, dlen)
      return Some(DispatchOutcome.ok_reply(take resp))

    elsif opcode == op.OP_CUDA_MEMCPY_HTOD_ASYNC
      return None if slice_len < 28_u64
      @total_packets += 1_u64
      if !@cuda_available
        return Some(DispatchOutcome.ok_reply(cuda_exec.encode_cuda_resp_status(gpu.CUDA_ERROR_NO_DEVICE)))
      end
      cid = Mem.volatile_read_u64(slice_addr)
      dst = Mem.volatile_read_u64(slice_addr + 8_u64)
      sid = Mem.volatile_read_u64(slice_addr + 16_u64)
      dlen = Mem.volatile_read_u32(slice_addr + 24_u64).to_u64
      if dlen > (slice_len - 28_u64)
        return Some(DispatchOutcome.ok_reply(cuda_exec.encode_cuda_resp_status(gpu.CUDA_ERROR_INVALID_VALUE)))
      end
      src_ptr = trusted(reason: "converting validated BulkArenaSlice G2H data address to RawPtr for cuMemcpyHtoDAsync") do
        ffi.u64_to_ptr(slice_addr + 28_u64)
      end
      resp = @cuda_engine.memcpy_htod_async_raw!(cid, dst, sid, src_ptr, dlen)
      return Some(DispatchOutcome.ok_reply(take resp))

    elsif opcode == op.OP_VK_WRITE_MEMORY_RANGE
      return None if slice_len < 20_u64
      ctx_idx = match find_context_idx(context_id)
        when Some(idx) then idx
        when None      then return None
      end
      if @contexts[ctx_idx].owner_group_id != owner_group_id
        return None
      end
      mem_h = Mem.volatile_read_u64(slice_addr)
      off = Mem.volatile_read_u64(slice_addr + 8_u64)
      dlen = Mem.volatile_read_u32(slice_addr + 16_u64).to_u64
      if dlen > MAX_SHADER_UPLOAD_BYTES || dlen > (slice_len - 20_u64)
        return None
      end
      @total_packets += 1_u64
      src_ptr = trusted(reason: "converting validated BulkArenaSlice G2H data address to RawPtr for vk write_memory_range_raw") do
        ffi.u64_to_ptr(slice_addr + 20_u64)
      end
      if @contexts[ctx_idx].icd_wire_mode
        for mi in 0_u64...@contexts[ctx_idx].icd_memories.size.to_u64
          if @contexts[ctx_idx].icd_memories[mi].alive && @contexts[ctx_idx].icd_memories[mi].guest_handle == mem_h
            msz = @contexts[ctx_idx].icd_memories[mi].size
            if !@contexts[ctx_idx].icd_memories[mi].is_host_visible || off > msz || dlen > (msz - off)
              return Some(vk_result_ok_reply(slab.VK_ERROR_UNKNOWN))
            end
            vh = @contexts[ctx_idx].icd_memories[mi].vk_handle
            if @vk_dev.alive? && vh != 0_u64
              rc = @vk_dev.write_memory_range_raw!(vh, off, src_ptr, dlen)
              return Some(vk_result_ok_reply(rc))
            end
            return Some(vk_result_ok_reply(gpu.VK_SUCCESS))
          end
        end
        return Some(vk_result_ok_reply(slab.VK_ERROR_UNKNOWN))
      else
        mem = match @contexts[ctx_idx].memories.get_clone(handle.HeliosHandle.from_raw(mem_h))
          when Ok(m)  then m
          when Err(e) then return Some(DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid memory handle"))
        end
        if !mem.is_host_visible || off > mem.size || dlen > (mem.size - off)
          return Some(DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "WriteMemoryRange out of bounds"))
        end
        if @vk_dev.alive? && mem.vk_handle != 0_u64
          rc = @vk_dev.write_memory_range_raw!(mem.vk_handle, off, src_ptr, dlen)
          if rc != gpu.VK_SUCCESS
            return Some(DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkMapMemory/write failed"))
          end
        end
        return Some(DispatchOutcome.ok_reply(Array[UInt8].new))
      end
    end
    None
  end

  # Lock-free hot-path dispatcher for opcodes that do NOT touch shared `HostServices`
  # (`AuthManager`, `HeliosVramLedger`, `DrrScheduler`, `SpirvCas`). Returns `None` ONLY
  # for opcodes requiring `HostServices` (so `transport.dm` never locks `Locked[VmRegistry]`
  # on hot GPU submissions, memory writes/reads, fences, WSI presents, or CUDA kernels/DMAs!).
  pub def dispatch_local_no_services!(
    opcode: UInt16,
    context_id: UInt64,
    owner_group_id: UInt64,
    is_shm_queue: Bool,
    payload: Bytes
  ) -> Option[DispatchOutcome]
    return None if opcode == op.OP_CTRL_AUTH_HELLO
    if !@authenticated
      @total_packets += 1_u64
      return Some(DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::AuthRejected, "session not authenticated"))
    end

    if opcode == op.OP_CTRL_DESTROY_CONTEXT || opcode == op.OP_VK_DESTROY_INSTANCE ||
       opcode == op.OP_VK_DESTROY_DEVICE || opcode == op.OP_VK_ALLOCATE_MEMORY ||
       opcode == op.OP_VK_FREE_MEMORY || opcode == op.OP_VK_CREATE_SHADER_MODULE ||
       opcode == op.OP_VK_QUEUE_SUBMIT2
      return None
    end

    if opcode == op.OP_CTRL_PING
      @total_packets += 1_u64
      mut echo = Array[UInt8].with_capacity(payload.size)
      for i in 0_u64...payload.size
        echo.push!(payload[i])
      end
      return Some(DispatchOutcome.ok_reply(take echo))
    end

    if opcode == op.OP_CTRL_SHUTDOWN
      @total_packets += 1_u64
      if !shutdown_allowed_on_transport?(is_shm_queue, @authenticated)
        return Some(DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::AuthRejected, "OP_CTRL_SHUTDOWN forbidden on shared SHM queue"))
      end
      @shutdown_requested = true
      return Some(DispatchOutcome.ok_reply(Array[UInt8].new))
    end

    if opcode == op.OP_CTRL_CREATE_CONTEXT || opcode == op.OP_VK_CREATE_INSTANCE
      @total_packets += 1_u64
      return Some(handle_create_context_or_instance!(opcode, owner_group_id, payload))
    end

    if opcode == op.OP_VK_CREATE_DEVICE
      @total_packets += 1_u64
      return Some(handle_vk_create_device!(context_id, owner_group_id, payload))
    end

    if opcode == op.OP_EVT_VRAM_PRESSURE_ACK
      @total_packets += 1_u64
      match events.VramPressureAck.from_le_bytes(payload)
        when Ok(ack)
          @last_pressure_ack_seq = ack.pressure_seq
          return Some(DispatchOutcome.none)
        when Err(_)
          return Some(DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "malformed VramPressureAck"))
      end
    end

    if opcode >= op.OP_CUDA_RANGE_START && opcode <= op.OP_CUDA_RANGE_END
      if !@cuda_available
        @total_packets += 1_u64
        return Some(DispatchOutcome.ok_reply(cuda_exec.encode_cuda_resp_status(gpu.CUDA_ERROR_NO_DEVICE)))
      end
      match @cuda_engine.dispatch_no_vram_op!(opcode, owner_group_id, payload)
        when Some(resp)
          @total_packets += 1_u64
          return Some(DispatchOutcome.ok_reply(take resp))
        when None
          return None
      end
    end

    @total_packets += 1_u64
    ctx_idx = match find_context_idx(context_id)
      when Some(idx) then idx
      when None
        return Some(DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::InvalidHandle, "unknown Vulkan context_id"))
    end
    if @contexts[ctx_idx].owner_group_id != owner_group_id
      return Some(DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::AuthRejected, "cross-queue context access denied"))
    end
    Some(dispatch_context_vk_local_op!(ctx_idx, opcode, payload))
  end

  # Lock-free Vulkan queue submission entry point after brief DRR admission under `Locked[VmRegistry]`.
  pub def dispatch_vk_queue_submit_with_throttle!(
    context_id: UInt64,
    owner_group_id: UInt64,
    payload: Bytes,
    throttle_ns: Int64
  ) -> DispatchOutcome
    @total_packets += 1_u64
    if !@authenticated
      return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::AuthRejected, "session not authenticated")
    end
    ctx_idx = match find_context_idx(context_id)
      when Some(idx) then idx
      when None
        return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::InvalidHandle, "unknown Vulkan context_id")
    end
    if @contexts[ctx_idx].owner_group_id != owner_group_id
      return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::AuthRejected, "cross-queue context access denied")
    end
    dispatch_vk_queue_submit_inner!(ctx_idx, payload, throttle_ns)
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
      # Hypervisor-bound SHM already isolates the backing BAR2 file to this VM; accept any valid guest vm_id idempotently.
      expected = if @shm_hypervisor_bound && !is_shm_queue then Some(@vm_id.clone) else None end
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
      for i in 0_u64...payload.size
        echo.push!(payload[i])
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

    if opcode == op.OP_CTRL_CREATE_CONTEXT || opcode == op.OP_VK_CREATE_INSTANCE
      return handle_create_context_or_instance!(opcode, owner_group_id, payload)
    end

    if opcode == op.OP_VK_CREATE_DEVICE
      return handle_vk_create_device!(context_id, owner_group_id, payload)
    end

    if opcode == op.OP_CTRL_DESTROY_CONTEXT || opcode == op.OP_VK_DESTROY_INSTANCE || opcode == op.OP_VK_DESTROY_DEVICE
      return handle_destroy_context_or_instance!(opcode, context_id, owner_group_id, mut svc.vram_ledger, sb)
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

    if opcode == op.OP_VK_ALLOCATE_MEMORY
      dispatch_vk_allocate_memory!(ctx_idx, payload, mut svc.vram_ledger, sb)
    elsif opcode == op.OP_VK_FREE_MEMORY
      dispatch_vk_free_memory!(ctx_idx, payload, mut svc.vram_ledger, sb)
    elsif opcode == op.OP_VK_CREATE_SHADER_MODULE
      dispatch_vk_create_shader!(ctx_idx, payload, mut svc.spirv_cas)
    elsif opcode == op.OP_VK_QUEUE_SUBMIT2
      dispatch_vk_queue_submit!(ctx_idx, payload, now_mono_ns, mut svc.drr)
    else
      dispatch_context_vk_local_op!(ctx_idx, opcode, payload)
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
      expected = if @shm_hypervisor_bound && !is_shm_queue then Some(@vm_id.clone) else None end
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
      for i in 0_u64...payload.size
        echo.push!(payload[i])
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

    if opcode == op.OP_CTRL_CREATE_CONTEXT || opcode == op.OP_VK_CREATE_INSTANCE
      return handle_create_context_or_instance!(opcode, owner_group_id, payload)
    end

    if opcode == op.OP_VK_CREATE_DEVICE
      return handle_vk_create_device!(context_id, owner_group_id, payload)
    end

    if opcode == op.OP_CTRL_DESTROY_CONTEXT || opcode == op.OP_VK_DESTROY_INSTANCE || opcode == op.OP_VK_DESTROY_DEVICE
      return handle_destroy_context_or_instance!(opcode, context_id, owner_group_id, mut vram, sb)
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

    if opcode == op.OP_VK_ALLOCATE_MEMORY
      dispatch_vk_allocate_memory!(ctx_idx, payload, mut vram, sb)
    elsif opcode == op.OP_VK_FREE_MEMORY
      dispatch_vk_free_memory!(ctx_idx, payload, mut vram, sb)
    elsif opcode == op.OP_VK_CREATE_SHADER_MODULE
      dispatch_vk_create_shader!(ctx_idx, payload, mut spirv_cas)
    elsif opcode == op.OP_VK_QUEUE_SUBMIT2
      dispatch_vk_queue_submit!(ctx_idx, payload, now_mono_ns, mut drr)
    else
      dispatch_context_vk_local_op!(ctx_idx, opcode, payload)
    end
  end

  def dispatch_context_vk_local_op!(
    ctx_idx: UInt64,
    opcode: UInt16,
    payload: Bytes
  ) -> DispatchOutcome
    if opcode == op.OP_VK_CREATE_BUFFER
      dispatch_vk_create_buffer!(ctx_idx, payload)
    elsif opcode == op.OP_VK_DESTROY_BUFFER
      dispatch_vk_destroy_buffer!(ctx_idx, payload)
    elsif opcode == op.OP_VK_GET_BUFFER_MEM_REQS
      dispatch_vk_get_buffer_mem_reqs!(ctx_idx, payload)
    elsif opcode == op.OP_VK_BIND_BUFFER_MEMORY2
      dispatch_vk_bind_buffer_memory!(ctx_idx, payload)
    elsif opcode == op.OP_VK_REGISTER_SHM_MEMORY
      dispatch_vk_register_shm_memory!(ctx_idx, payload)
    elsif opcode == op.OP_VK_WRITE_MEMORY_RANGE
      dispatch_vk_write_memory_range!(ctx_idx, payload)
    elsif opcode == op.OP_VK_READ_MEMORY_RANGE
      dispatch_vk_read_memory_range!(ctx_idx, payload)
    elsif opcode == op.OP_VK_CREATE_IMAGE
      dispatch_vk_create_image!(ctx_idx, payload)
    elsif opcode == op.OP_VK_DESTROY_IMAGE
      dispatch_vk_destroy_image!(ctx_idx, payload)
    elsif opcode == op.OP_VK_GET_IMAGE_MEM_REQS
      dispatch_vk_get_image_mem_reqs!(ctx_idx, payload)
    elsif opcode == op.OP_VK_BIND_IMAGE_MEMORY2
      dispatch_vk_bind_image_memory!(ctx_idx, payload)
    elsif opcode == op.OP_VK_CREATE_IMAGE_VIEW
      dispatch_vk_create_image_view!(ctx_idx, payload)
    elsif opcode == op.OP_VK_DESTROY_IMAGE_VIEW
      dispatch_vk_destroy_image_view!(ctx_idx, payload)
    elsif opcode == op.OP_VK_CREATE_SAMPLER
      dispatch_vk_create_sampler!(ctx_idx, payload)
    elsif opcode == op.OP_VK_DESTROY_SAMPLER
      dispatch_vk_destroy_sampler!(ctx_idx, payload)
    elsif opcode == op.OP_VK_DESTROY_SHADER_MODULE
      dispatch_vk_destroy_shader!(ctx_idx, payload)
    elsif opcode == op.OP_VK_CREATE_DESC_SET_LAYOUT
      dispatch_vk_create_desc_set_layout!(ctx_idx, payload)
    elsif opcode == op.OP_VK_DESTROY_DESC_SET_LAYOUT
      dispatch_vk_destroy_desc_set_layout!(ctx_idx, payload)
    elsif opcode == op.OP_VK_CREATE_DESC_POOL
      dispatch_vk_create_desc_pool!(ctx_idx, payload)
    elsif opcode == op.OP_VK_DESTROY_DESC_POOL
      dispatch_vk_destroy_desc_pool!(ctx_idx, payload)
    elsif opcode == op.OP_VK_RESET_DESC_POOL
      dispatch_vk_reset_desc_pool!(ctx_idx, payload)
    elsif opcode == op.OP_VK_ALLOCATE_DESC_SETS
      dispatch_vk_allocate_desc_sets!(ctx_idx, payload)
    elsif opcode == op.OP_VK_UPDATE_DESC_SETS
      dispatch_vk_update_desc_sets!(ctx_idx, payload)
    elsif opcode == op.OP_VK_CREATE_PIPELINE_LAYOUT
      dispatch_vk_create_pipeline_layout!(ctx_idx, payload)
    elsif opcode == op.OP_VK_DESTROY_PIPELINE_LAYOUT
      dispatch_vk_destroy_pipeline_layout!(ctx_idx, payload)
    elsif opcode == op.OP_VK_CREATE_COMPUTE_PIPELINES
      dispatch_vk_create_compute_pipeline!(ctx_idx, payload)
    elsif opcode == op.OP_VK_CREATE_GRAPHICS_PIPELINES
      dispatch_vk_create_graphics_pipeline!(ctx_idx, payload)
    elsif opcode == op.OP_VK_DESTROY_PIPELINE
      dispatch_vk_destroy_pipeline!(ctx_idx, payload)
    elsif opcode == op.OP_VK_CREATE_RENDER_PASS2
      dispatch_vk_create_render_pass!(ctx_idx, payload)
    elsif opcode == op.OP_VK_DESTROY_RENDER_PASS
      dispatch_vk_destroy_render_pass!(ctx_idx, payload)
    elsif opcode == op.OP_VK_CREATE_FRAMEBUFFER
      dispatch_vk_create_framebuffer!(ctx_idx, payload)
    elsif opcode == op.OP_VK_DESTROY_FRAMEBUFFER
      dispatch_vk_destroy_framebuffer!(ctx_idx, payload)
    elsif opcode == op.OP_VK_CREATE_FENCE
      dispatch_vk_create_fence!(ctx_idx, payload)
    elsif opcode == op.OP_VK_DESTROY_FENCE
      dispatch_vk_destroy_fence!(ctx_idx, payload)
    elsif opcode == op.OP_VK_RESET_FENCES
      dispatch_vk_reset_fences!(ctx_idx, payload)
    elsif opcode == op.OP_VK_WAIT_FOR_FENCES
      dispatch_vk_wait_for_fences!(ctx_idx, payload)
    elsif opcode == op.OP_VK_GET_FENCE_STATUS
      dispatch_vk_get_fence_status!(ctx_idx, payload)
    elsif opcode == op.OP_VK_CREATE_SEMAPHORE
      dispatch_vk_create_semaphore!(ctx_idx, payload)
    elsif opcode == op.OP_VK_DESTROY_SEMAPHORE
      dispatch_vk_destroy_semaphore!(ctx_idx, payload)
    elsif opcode == op.OP_VK_CREATE_QUERY_POOL
      dispatch_vk_create_query_pool!(ctx_idx, payload)
    elsif opcode == op.OP_VK_DESTROY_QUERY_POOL
      dispatch_vk_destroy_query_pool!(ctx_idx, payload)
    elsif opcode == op.OP_VK_QUEUE_WAIT_IDLE
      dispatch_vk_queue_wait_idle!
    elsif opcode == op.OP_VK_DEVICE_WAIT_IDLE
      dispatch_vk_device_wait_idle!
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

  def dispatch_vk_create_buffer!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    if @contexts[ctx_idx].icd_wire_mode
      mut r = codec.BinReader.from_bytes(payload)
      buf_h = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateBuffer(ICD) missing handle") end
      flags = match r.read_u32! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateBuffer(ICD) missing flags") end
      size = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateBuffer(ICD) missing size") end
      usage = match r.read_u32! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateBuffer(ICD) missing usage") end
      _sharing = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
      qfi_len = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
      if qfi_len > 64_u32 then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateBuffer(ICD) qfi_len exceeded") end
      for _qi in 0_u32...qfi_len
        _ = r.read_u32!
      end
      sanitized = gpu.sanitize_buffer_usage(usage, @conditional_rendering_enabled, @bda_allowed)
      mut vk_h: UInt64 = 0_u64
      if @vk_dev.alive?
        vk_h = match @vk_dev.create_buffer!(size, sanitized, flags)
          when Ok(b)   then b
          when Err(rc) then return vk_result_ok_reply(rc)
        end
      end
      @contexts[ctx_idx].icd_buffers.push!(IcdBufferEntry.new(
        guest_handle: buf_h,
        alive: true,
        size: size,
        sanitized_usage: sanitized,
        bound_memory: 0_u64,
        vk_handle: vk_h
      ))
      if vk_h != 0_u64
        @contexts[ctx_idx].replay_table.add_buffer!(buf_h, vk_h)
      end
      return vk_result_ok_reply(gpu.VK_SUCCESS)
    end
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
    mut vk_h: UInt64 = 0_u64
    if @vk_dev.alive?
      vk_h = match @vk_dev.create_buffer!(size, sanitized, flags)
        when Ok(b)   then b
        when Err(rc) then return DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateBuffer failed")
      end
    end
    res = BufferResource.new(size: size, sanitized_usage: sanitized, flags: flags, bound_memory: 0_u64, vk_handle: vk_h)
    match @contexts[ctx_idx].buffers.insert!(res)
      when Ok(h)
        if vk_h != 0_u64
          @contexts[ctx_idx].replay_table.add_buffer!(h.raw, vk_h)
        end
        mut w = codec.BinWriter.create
        w.write_u64!(h.raw)
        w.write_u32!(sanitized)
        DispatchOutcome.ok_reply(w.to_array)
      when Err(e)
        if @vk_dev.alive? && vk_h != 0_u64
          @vk_dev.destroy_buffer!(vk_h)
        end
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "buffer handle cap exceeded")
    end
  end

  def dispatch_vk_destroy_buffer!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    if @contexts[ctx_idx].icd_wire_mode
      mut r = codec.BinReader.from_bytes(payload)
      raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
      for bi in 0_u64...@contexts[ctx_idx].icd_buffers.size.to_u64
        if @contexts[ctx_idx].icd_buffers[bi].alive && @contexts[ctx_idx].icd_buffers[bi].guest_handle == raw_h
          vh = @contexts[ctx_idx].icd_buffers[bi].vk_handle
          @contexts[ctx_idx].icd_buffers[bi].alive = false
          if @vk_dev.alive? && vh != 0_u64 then @vk_dev.destroy_buffer!(vh) end
          break
        end
      end
      return vk_result_ok_reply(gpu.VK_SUCCESS)
    end
    mut r = codec.BinReader.from_bytes(payload)
    raw_h = match r.read_u64!
      when Ok(v)  then v
      when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyBuffer missing handle")
    end
    h = handle.HeliosHandle.from_raw(raw_h)
    match @contexts[ctx_idx].buffers.remove!(h)
      when Ok(res)
        if @vk_dev.alive? && res.vk_handle != 0_u64
          @vk_dev.destroy_buffer!(res.vk_handle)
        end
        DispatchOutcome.ok_reply(Array[UInt8].new)
      when Err(e) then DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid buffer handle")
    end
  end

  def dispatch_vk_get_buffer_mem_reqs!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    raw_h = match r.read_u64!
      when Ok(v)  then v
      when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "GetBufferMemReqs missing handle")
    end
    buf = match @contexts[ctx_idx].buffers.get_clone(handle.HeliosHandle.from_raw(raw_h))
      when Ok(b)  then b
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid buffer handle")
    end
    mut w = codec.BinWriter.create
    if @vk_dev.alive? && buf.vk_handle != 0_u64
      reqs = @vk_dev.get_buffer_mem_reqs(buf.vk_handle)
      w.write_u64!(reqs.size)
      w.write_u64!(reqs.alignment)
      w.write_u32!(reqs.memory_type_bits)
    else
      aligned = if buf.size == 0_u64 then 256_u64 else ((buf.size + 255_u64) / 256_u64) * 256_u64 end
      w.write_u64!(aligned)
      w.write_u64!(256_u64)
      w.write_u32!(0xFFFF_FFFF_u32)
    end
    DispatchOutcome.ok_reply(w.to_array)
  end

  def dispatch_vk_bind_buffer_memory!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    if @contexts[ctx_idx].icd_wire_mode
      mut r = codec.BinReader.from_bytes(payload)
      binds_len = match r.read_u32! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
      return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) if binds_len > 256_u32
      for _bi in 0_u32...binds_len
        buf_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
        mem_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
        off = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
        mut found_buf = false
        mut buf_idx: UInt64 = 0_u64
        mut buf_vk: UInt64 = 0_u64
        for j in 0_u64...@contexts[ctx_idx].icd_buffers.size.to_u64
          if @contexts[ctx_idx].icd_buffers[j].alive && @contexts[ctx_idx].icd_buffers[j].guest_handle == buf_h
            found_buf = true
            buf_idx = j
            buf_vk = @contexts[ctx_idx].icd_buffers[j].vk_handle
            break
          end
        end
        mut found_mem = false
        mut mem_vk: UInt64 = 0_u64
        for k in 0_u64...@contexts[ctx_idx].icd_memories.size.to_u64
          if @contexts[ctx_idx].icd_memories[k].alive && @contexts[ctx_idx].icd_memories[k].guest_handle == mem_h
            found_mem = true
            mem_vk = @contexts[ctx_idx].icd_memories[k].vk_handle
            break
          end
        end
        if !found_buf || !found_mem
          return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN)
        end
        if @vk_dev.alive? && buf_vk != 0_u64 && mem_vk != 0_u64
          rc = @vk_dev.bind_buffer_memory2!(buf_vk, mem_vk, off)
          if rc != gpu.VK_SUCCESS then return vk_result_ok_reply(rc) end
        end
        @contexts[ctx_idx].icd_buffers[buf_idx].bound_memory = mem_h
      end
      return vk_result_ok_reply(gpu.VK_SUCCESS)
    end
    mut r = codec.BinReader.from_bytes(payload)
    buf_h_raw = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "BindBufferMemory missing buffer") end
    mem_h_raw = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "BindBufferMemory missing memory") end
    off = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "BindBufferMemory missing offset") end
    buf_h = handle.HeliosHandle.from_raw(buf_h_raw)
    mem_h = handle.HeliosHandle.from_raw(mem_h_raw)
    mut buf = match @contexts[ctx_idx].buffers.get_clone(buf_h)
      when Ok(b)  then b
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid buffer handle")
    end
    mem = match @contexts[ctx_idx].memories.get_clone(mem_h)
      when Ok(m)  then m
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid memory handle")
    end
    if @vk_dev.alive? && buf.vk_handle != 0_u64 && mem.vk_handle != 0_u64
      rc = @vk_dev.bind_buffer_memory2!(buf.vk_handle, mem.vk_handle, off)
      if rc != gpu.VK_SUCCESS
        return DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkBindBufferMemory2 failed")
      end
    end
    buf.bound_memory = mem_h_raw
    _ = @contexts[ctx_idx].buffers.replace!(buf_h, take buf)
    DispatchOutcome.ok_reply(Array[UInt8].new)
  end

  def dispatch_vk_allocate_memory!(
    ctx_idx: UInt64,
    payload: Bytes,
    mut vram: ledger.HeliosVramLedger,
    sb: Option[shm_layout.StatusBlockView]
  ) -> DispatchOutcome
    if @contexts[ctx_idx].icd_wire_mode
      mut r = codec.BinReader.from_bytes(payload)
      mem_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
      alloc_sz = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
      mt_idx = match r.read_u32! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
      _alloc_flags = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
      _ded_img = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
      _ded_buf = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
      prop_flags = @vk_dev.memory_type_flags(mt_idx)
      is_dev_local = (prop_flags & gpu.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0_u32
      is_host_vis = (prop_flags & gpu.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0_u32
      zero_init = gpu.memory_requires_zero_init?(is_host_vis, false)
      mut pressure_evt: Option[events.VramPressureEvent] = None
      if is_dev_local
        match vram.try_reserve!(@vm_id, alloc_sz)
          when Ok(outcome) then pressure_evt = outcome.pressure_event
          when Err(_)      then return vk_result_ok_reply(-2_i32)
        end
      end
      mut vk_mem: UInt64 = 0_u64
      if @vk_dev.alive?
        vk_mem = match @vk_dev.allocate_memory_by_type!(alloc_sz, mt_idx)
          when Ok(m) then m
          when Err(rc)
            if is_dev_local then _ = vram.release!(@vm_id, alloc_sz) end
            return vk_result_ok_reply(rc)
        end
      end
      @contexts[ctx_idx].icd_memories.push!(IcdMemoryEntry.new(
        guest_handle: mem_h,
        alive: true,
        size: alloc_sz,
        is_device_local: is_dev_local,
        is_host_visible: is_host_vis,
        zero_initialized: zero_init,
        vk_handle: vk_mem
      ))
      match sb
        when Some(status_view) then _ = vram.mirror_to_status_block(@vm_id, status_view)
        when None              then ()
      end
      mut w = codec.BinWriter.create
      w.write_i32!(gpu.VK_SUCCESS)
      match pressure_evt
        when Some(evt)
          return DispatchOutcome.ok_reply_with_event(w.to_array, op.OP_EVT_VRAM_PRESSURE, pressure_event_to_array(evt))
        when None
          return DispatchOutcome.ok_reply(w.to_array)
      end
    end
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

    mut vk_mem: UInt64 = 0_u64
    if @vk_dev.alive?
      req_props = if is_host_vis then (vk_exec.VK_MEM_PROP_HOST_VISIBLE | vk_exec.VK_MEM_PROP_HOST_COHERENT) else prop_flags end
      vk_mem = match @vk_dev.allocate_memory!(size, 0xFFFF_FFFF_u32, req_props, 0_u64)
        when Ok(m) then m
        when Err(rc)
          if is_dev_local then _ = vram.release!(@vm_id, size) end
          return DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkAllocateMemory failed")
      end
    end

    mem = MemoryResource.new(
      size: size,
      is_device_local: is_dev_local,
      is_host_visible: is_host_vis,
      zero_initialized: zero_init,
      vk_handle: vk_mem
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
        if @vk_dev.alive? && vk_mem != 0_u64
          @vk_dev.free_memory!(vk_mem)
        end
        if is_dev_local
          _ = vram.release!(@vm_id, size)
        end
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "device memory handle cap exceeded")
    end
  end

  def dispatch_vk_register_shm_memory!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    size = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "RegisterShmMemory missing size") end
    host_ptr = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "RegisterShmMemory missing host_ptr") end
    type_bits = match r.read_u32! when Ok(v) then v when Err(_) then 0xFFFF_FFFF_u32 end
    if !vk_exec.vk_host_ptr_aligned?(host_ptr, 4096_u64)
      return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "RegisterShmMemory requires 4 KiB-aligned host pointer")
    end
    mut vk_mem: UInt64 = 0_u64
    if @vk_dev.alive?
      eff_bits = match @vk_dev.query_host_pointer_memory_type_bits(host_ptr)
        when Ok(bits)
          masked = bits & type_bits
          if masked == 0_u32
            return DispatchOutcome.err_reply(-1000072003_i32, op.HeliosErrorCode::InternalError, "COHERENT_SHM host pointer incompatible with requested memoryTypeBits")
          end
          masked
        when Err(_)
          type_bits
      end
      vk_mem = match @vk_dev.allocate_memory!(size, eff_bits, vk_exec.VK_MEM_PROP_HOST_VISIBLE | vk_exec.VK_MEM_PROP_HOST_COHERENT, host_ptr)
        when Ok(m)   then m
        when Err(rc) then return DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "COHERENT_SHM host-pointer vkAllocateMemory failed")
      end
    end
    # COHERENT_SHM allocations are NEVER zero-filled (`memory_requires_zero_init?(true, true) == false`)
    zero_init = gpu.memory_requires_zero_init?(true, true)
    mem = MemoryResource.new(size: size, is_device_local: false, is_host_visible: true, zero_initialized: zero_init, vk_handle: vk_mem)
    match @contexts[ctx_idx].memories.insert!(mem)
      when Ok(h)
        mut w = codec.BinWriter.create
        w.write_u64!(h.raw)
        w.write_bool!(zero_init)
        DispatchOutcome.ok_reply(w.to_array)
      when Err(e)
        if @vk_dev.alive? && vk_mem != 0_u64 then @vk_dev.free_memory!(vk_mem) end
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "device memory handle cap exceeded")
    end
  end

  def dispatch_vk_free_memory!(
    ctx_idx: UInt64,
    payload: Bytes,
    mut vram: ledger.HeliosVramLedger,
    sb: Option[shm_layout.StatusBlockView]
  ) -> DispatchOutcome
    if @contexts[ctx_idx].icd_wire_mode
      mut r = codec.BinReader.from_bytes(payload)
      raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
      for mi in 0_u64...@contexts[ctx_idx].icd_memories.size.to_u64
        if @contexts[ctx_idx].icd_memories[mi].alive && @contexts[ctx_idx].icd_memories[mi].guest_handle == raw_h
          vh = @contexts[ctx_idx].icd_memories[mi].vk_handle
          is_dl = @contexts[ctx_idx].icd_memories[mi].is_device_local
          msz = @contexts[ctx_idx].icd_memories[mi].size
          @contexts[ctx_idx].icd_memories[mi].alive = false
          if @vk_dev.alive? && vh != 0_u64 then @vk_dev.free_memory!(vh) end
          if is_dl
            _ = vram.release!(@vm_id, msz)
            match sb
              when Some(status_view) then _ = vram.mirror_to_status_block(@vm_id, status_view)
              when None              then ()
            end
          end
          break
        end
      end
      return vk_result_ok_reply(gpu.VK_SUCCESS)
    end
    mut r = codec.BinReader.from_bytes(payload)
    raw_h = match r.read_u64!
      when Ok(v)  then v
      when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "FreeMemory missing handle")
    end
    h = handle.HeliosHandle.from_raw(raw_h)
    match @contexts[ctx_idx].memories.remove!(h)
      when Ok(mem)
        if @vk_dev.alive? && mem.vk_handle != 0_u64
          @vk_dev.free_memory!(mem.vk_handle)
        end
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

  def dispatch_vk_write_memory_range!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    if @contexts[ctx_idx].icd_wire_mode
      mut r = codec.BinReader.from_bytes(payload)
      mem_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
      off = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
      data = match r.read_bytes_capped!(MAX_SHADER_UPLOAD_BYTES) when Ok(b) then b when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
      for mi in 0_u64...@contexts[ctx_idx].icd_memories.size.to_u64
        if @contexts[ctx_idx].icd_memories[mi].alive && @contexts[ctx_idx].icd_memories[mi].guest_handle == mem_h
          msz = @contexts[ctx_idx].icd_memories[mi].size
          if !@contexts[ctx_idx].icd_memories[mi].is_host_visible || off > msz || data.size > (msz - off)
            return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN)
          end
          vh = @contexts[ctx_idx].icd_memories[mi].vk_handle
          if @vk_dev.alive? && vh != 0_u64
            rc = @vk_dev.write_memory_range!(vh, off, data)
            return vk_result_ok_reply(rc)
          end
          return vk_result_ok_reply(gpu.VK_SUCCESS)
        end
      end
      return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN)
    end
    mut r = codec.BinReader.from_bytes(payload)
    mem_h_raw = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "WriteMemoryRange missing handle") end
    off = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "WriteMemoryRange missing offset") end
    data = match r.read_bytes_capped!(MAX_SHADER_UPLOAD_BYTES) when Ok(b) then b when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "WriteMemoryRange missing data") end
    mem = match @contexts[ctx_idx].memories.get_clone(handle.HeliosHandle.from_raw(mem_h_raw))
      when Ok(m)  then m
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid memory handle")
    end
    if !mem.is_host_visible || off > mem.size || data.size > (mem.size - off)
      return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "WriteMemoryRange out of bounds")
    end
    if @vk_dev.alive? && mem.vk_handle != 0_u64
      rc = @vk_dev.write_memory_range!(mem.vk_handle, off, data)
      if rc != gpu.VK_SUCCESS
        return DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkMapMemory/write failed")
      end
    end
    DispatchOutcome.ok_reply(Array[UInt8].new)
  end

  def dispatch_vk_read_memory_range!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    if @contexts[ctx_idx].icd_wire_mode
      mut r = codec.BinReader.from_bytes(payload)
      mem_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
      off = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
      sz = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
      for mi in 0_u64...@contexts[ctx_idx].icd_memories.size.to_u64
        if @contexts[ctx_idx].icd_memories[mi].alive && @contexts[ctx_idx].icd_memories[mi].guest_handle == mem_h
          msz = @contexts[ctx_idx].icd_memories[mi].size
          if !@contexts[ctx_idx].icd_memories[mi].is_host_visible || sz > MAX_SHADER_UPLOAD_BYTES || off > msz || sz > (msz - off)
            mut ew = codec.BinWriter.create
            ew.write_i32!(slab.VK_ERROR_UNKNOWN)
            _ = ew.write_bytes!("".as_bytes)
            return DispatchOutcome.ok_reply(ew.to_array)
          end
          vh = @contexts[ctx_idx].icd_memories[mi].vk_handle
          mut w = codec.BinWriter.create
          if @vk_dev.alive? && vh != 0_u64
            match @vk_dev.read_memory_range!(vh, off, sz)
              when Ok(bytes)
                w.write_i32!(gpu.VK_SUCCESS)
                _ = w.write_bytes!(bytes.as_bytes)
                return DispatchOutcome.ok_reply(w.to_array)
              when Err(rc)
                w.write_i32!(rc)
                _ = w.write_bytes!("".as_bytes)
                return DispatchOutcome.ok_reply(w.to_array)
            end
          end
          zeros = Array[UInt8].filled(sz, 0_u8)
          w.write_i32!(gpu.VK_SUCCESS)
          _ = w.write_bytes!(zeros.as_bytes)
          return DispatchOutcome.ok_reply(w.to_array)
        end
      end
      mut ew2 = codec.BinWriter.create
      ew2.write_i32!(slab.VK_ERROR_UNKNOWN)
      _ = ew2.write_bytes!("".as_bytes)
      return DispatchOutcome.ok_reply(ew2.to_array)
    end
    mut r = codec.BinReader.from_bytes(payload)
    mem_h_raw = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "ReadMemoryRange missing handle") end
    off = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "ReadMemoryRange missing offset") end
    sz = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "ReadMemoryRange missing size") end
    mem = match @contexts[ctx_idx].memories.get_clone(handle.HeliosHandle.from_raw(mem_h_raw))
      when Ok(m)  then m
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid memory handle")
    end
    if !mem.is_host_visible || sz > MAX_SHADER_UPLOAD_BYTES || off > mem.size || sz > (mem.size - off)
      return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "ReadMemoryRange out of bounds")
    end
    if @vk_dev.alive? && mem.vk_handle != 0_u64
      match @vk_dev.read_memory_range!(mem.vk_handle, off, sz)
        when Ok(bytes) then return DispatchOutcome.ok_reply(take bytes)
        when Err(rc)   then return DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkMapMemory/read failed")
      end
    end
    DispatchOutcome.ok_reply(Array[UInt8].filled(sz, 0_u8))
  end

  def dispatch_vk_create_image!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    width = match r.read_u32! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateImage missing width") end
    height = match r.read_u32! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateImage missing height") end
    vk_fmt = match r.read_u32! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateImage missing format") end
    usage = match r.read_u32! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateImage missing usage") end
    if !vk_exec.vk_image_extent_valid?(width, height, 1_u32)
      return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateImage invalid extent")
    end
    mut vk_img: UInt64 = 0_u64
    if @vk_dev.alive?
      vk_img = match @vk_dev.create_image_2d!(width, height, vk_fmt, usage, vk_exec.VK_IMAGE_TILING_OPTIMAL)
        when Ok(img) then img
        when Err(rc) then return DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateImage failed")
      end
    end
    res = ImageResource.new(width: width, height: height, vk_format: vk_fmt, usage: usage, bound_memory: 0_u64, vk_handle: vk_img)
    match @contexts[ctx_idx].images.insert!(res)
      when Ok(h)
        if vk_img != 0_u64
          @contexts[ctx_idx].replay_table.add_image!(h.raw, vk_img)
        end
        mut w = codec.BinWriter.create
        w.write_u64!(h.raw)
        DispatchOutcome.ok_reply(w.to_array)
      when Err(e)
        if @vk_dev.alive? && vk_img != 0_u64 then @vk_dev.destroy_image!(vk_img) end
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "image handle cap exceeded")
    end
  end

  def dispatch_vk_destroy_image!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyImage missing handle") end
    match @contexts[ctx_idx].images.remove!(handle.HeliosHandle.from_raw(raw_h))
      when Ok(res)
        if @vk_dev.alive? && res.vk_handle != 0_u64 then @vk_dev.destroy_image!(res.vk_handle) end
        DispatchOutcome.ok_reply(Array[UInt8].new)
      when Err(e) then DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid image handle")
    end
  end

  def dispatch_vk_get_image_mem_reqs!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "GetImageMemReqs missing handle") end
    img = match @contexts[ctx_idx].images.get_clone(handle.HeliosHandle.from_raw(raw_h))
      when Ok(im) then im
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid image handle")
    end
    mut w = codec.BinWriter.create
    if @vk_dev.alive? && img.vk_handle != 0_u64
      reqs = @vk_dev.get_image_mem_reqs(img.vk_handle)
      w.write_u64!(reqs.size)
      w.write_u64!(reqs.alignment)
      w.write_u32!(reqs.memory_type_bits)
    else
      bpp = pipc.vk_format_bpp(img.vk_format.to_i32)
      sz = img.width.to_u64 * img.height.to_u64 * bpp.to_u64
      w.write_u64!(sz)
      w.write_u64!(4096_u64)
      w.write_u32!(0xFFFF_FFFF_u32)
    end
    DispatchOutcome.ok_reply(w.to_array)
  end

  def dispatch_vk_bind_image_memory!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    img_h_raw = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "BindImageMemory missing image") end
    mem_h_raw = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "BindImageMemory missing memory") end
    off = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "BindImageMemory missing offset") end
    img_h = handle.HeliosHandle.from_raw(img_h_raw)
    mut img = match @contexts[ctx_idx].images.get_clone(img_h)
      when Ok(im) then im
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid image handle")
    end
    mem = match @contexts[ctx_idx].memories.get_clone(handle.HeliosHandle.from_raw(mem_h_raw))
      when Ok(m)  then m
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid memory handle")
    end
    if @vk_dev.alive? && img.vk_handle != 0_u64 && mem.vk_handle != 0_u64
      rc = @vk_dev.bind_image_memory2!(img.vk_handle, mem.vk_handle, off)
      if rc != gpu.VK_SUCCESS
        return DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkBindImageMemory2 failed")
      end
    end
    img.bound_memory = mem_h_raw
    _ = @contexts[ctx_idx].images.replace!(img_h, take img)
    DispatchOutcome.ok_reply(Array[UInt8].new)
  end

  def dispatch_vk_create_image_view!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    img_raw = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateImageView missing image") end
    vk_fmt = match r.read_u32! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateImageView missing format") end
    aspect = match r.read_u32! when Ok(v) then v when Err(_) then vk_exec.VK_IMAGE_ASPECT_COLOR_BIT end
    img = match @contexts[ctx_idx].images.get_clone(handle.HeliosHandle.from_raw(img_raw))
      when Ok(im) then im
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid image handle")
    end
    mut vk_h: UInt64 = 0_u64
    if @vk_dev.alive? && img.vk_handle != 0_u64
      vk_h = match @vk_dev.create_image_view_2d!(img.vk_handle, vk_fmt, aspect)
        when Ok(v)   then v
        when Err(rc) then return DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateImageView failed")
      end
    end
    match @contexts[ctx_idx].image_views.insert!(VkObjResource.new(vk_handle: vk_h))
      when Ok(h)
        mut w = codec.BinWriter.create
        w.write_u64!(h.raw)
        DispatchOutcome.ok_reply(w.to_array)
      when Err(e)
        if @vk_dev.alive? && vk_h != 0_u64 then @vk_dev.destroy_image_view!(vk_h) end
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "image view handle cap exceeded")
    end
  end

  def dispatch_vk_destroy_image_view!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyImageView missing handle") end
    match @contexts[ctx_idx].image_views.remove!(handle.HeliosHandle.from_raw(raw_h))
      when Ok(v)
        if @vk_dev.alive? && v.vk_handle != 0_u64 then @vk_dev.destroy_image_view!(v.vk_handle) end
        DispatchOutcome.ok_reply(Array[UInt8].new)
      when Err(e) then DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid image view handle")
    end
  end

  def dispatch_vk_create_sampler!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    mag = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    min_f = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    addr = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    mut vk_h: UInt64 = 0_u64
    if @vk_dev.alive?
      vk_h = match @vk_dev.create_sampler_basic!(mag, min_f, addr)
        when Ok(s)   then s
        when Err(rc) then return DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateSampler failed")
      end
    end
    match @contexts[ctx_idx].samplers.insert!(VkObjResource.new(vk_handle: vk_h))
      when Ok(h)
        mut w = codec.BinWriter.create
        w.write_u64!(h.raw)
        DispatchOutcome.ok_reply(w.to_array)
      when Err(e)
        if @vk_dev.alive? && vk_h != 0_u64 then @vk_dev.destroy_sampler!(vk_h) end
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "sampler handle cap exceeded")
    end
  end

  def dispatch_vk_destroy_sampler!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroySampler missing handle") end
    match @contexts[ctx_idx].samplers.remove!(handle.HeliosHandle.from_raw(raw_h))
      when Ok(s)
        if @vk_dev.alive? && s.vk_handle != 0_u64 then @vk_dev.destroy_sampler!(s.vk_handle) end
        DispatchOutcome.ok_reply(Array[UInt8].new)
      when Err(e) then DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid sampler handle")
    end
  end

  def dispatch_vk_create_desc_set_layout!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    cnt = match r.read_u32! when Ok(v) then v.to_u64 when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateDescSetLayout missing count") end
    if cnt > 64_u64 then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "too many descriptor bindings") end
    mut bindings = Array[vk_exec.VkDescLayoutBinding].with_capacity(cnt)
    for i in 0_u64...cnt
      b = match r.read_u32! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "truncated binding") end
      dt = match r.read_u32! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "truncated desc_type") end
      dc = match r.read_u32! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "truncated desc_count") end
      sf = match r.read_u32! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "truncated stage_flags") end
      bindings.push!(vk_exec.VkDescLayoutBinding.new(binding: b, descriptor_type: dt, descriptor_count: dc, stage_flags: sf))
    end
    mut vk_h: UInt64 = 0_u64
    if @vk_dev.alive?
      vk_h = match @vk_dev.create_descriptor_set_layout!(bindings)
        when Ok(l)   then l
        when Err(rc) then return DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateDescriptorSetLayout failed")
      end
    end
    match @contexts[ctx_idx].desc_set_layouts.insert!(VkObjResource.new(vk_handle: vk_h))
      when Ok(h)
        mut w = codec.BinWriter.create
        w.write_u64!(h.raw)
        DispatchOutcome.ok_reply(w.to_array)
      when Err(e)
        if @vk_dev.alive? && vk_h != 0_u64 then @vk_dev.destroy_descriptor_set_layout!(vk_h) end
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "descriptor set layout handle cap exceeded")
    end
  end

  def dispatch_vk_destroy_desc_set_layout!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyDescSetLayout missing handle") end
    match @contexts[ctx_idx].desc_set_layouts.remove!(handle.HeliosHandle.from_raw(raw_h))
      when Ok(l)
        if @vk_dev.alive? && l.vk_handle != 0_u64 then @vk_dev.destroy_descriptor_set_layout!(l.vk_handle) end
        DispatchOutcome.ok_reply(Array[UInt8].new)
      when Err(e) then DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid descriptor set layout handle")
    end
  end

  def dispatch_vk_create_desc_pool!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    max_sets = match r.read_u32! when Ok(v) then v when Err(_) then 4_u32 end
    dtype = match r.read_u32! when Ok(v) then v when Err(_) then vk_exec.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER end
    dcnt = match r.read_u32! when Ok(v) then v when Err(_) then 4_u32 end
    mut vk_h: UInt64 = 0_u64
    if @vk_dev.alive?
      vk_h = match @vk_dev.create_descriptor_pool!(max_sets, dtype, dcnt)
        when Ok(p)   then p
        when Err(rc) then return DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateDescriptorPool failed")
      end
    end
    match @contexts[ctx_idx].desc_pools.insert!(VkObjResource.new(vk_handle: vk_h))
      when Ok(h)
        mut w = codec.BinWriter.create
        w.write_u64!(h.raw)
        DispatchOutcome.ok_reply(w.to_array)
      when Err(e)
        if @vk_dev.alive? && vk_h != 0_u64 then @vk_dev.destroy_descriptor_pool!(vk_h) end
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "descriptor pool handle cap exceeded")
    end
  end

  def dispatch_vk_destroy_desc_pool!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyDescPool missing handle") end
    match @contexts[ctx_idx].desc_pools.remove!(handle.HeliosHandle.from_raw(raw_h))
      when Ok(p)
        if @vk_dev.alive? && p.vk_handle != 0_u64 then @vk_dev.destroy_descriptor_pool!(p.vk_handle) end
        DispatchOutcome.ok_reply(Array[UInt8].new)
      when Err(e) then DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid descriptor pool handle")
    end
  end

  def dispatch_vk_reset_desc_pool!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "ResetDescPool missing handle") end
    pool = match @contexts[ctx_idx].desc_pools.get_clone(handle.HeliosHandle.from_raw(raw_h))
      when Ok(p)  then p
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid descriptor pool handle")
    end
    rc = if @vk_dev.alive? && pool.vk_handle != 0_u64 then @vk_dev.reset_descriptor_pool!(pool.vk_handle) else gpu.VK_SUCCESS end
    mut w = codec.BinWriter.create
    w.write_i32!(rc)
    DispatchOutcome.ok_reply(w.to_array)
  end

  def dispatch_vk_allocate_desc_sets!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    pool_raw = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "AllocateDescSets missing pool") end
    dsl_raw = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "AllocateDescSets missing layout") end
    pool = match @contexts[ctx_idx].desc_pools.get_clone(handle.HeliosHandle.from_raw(pool_raw))
      when Ok(p)  then p
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid descriptor pool handle")
    end
    dsl = match @contexts[ctx_idx].desc_set_layouts.get_clone(handle.HeliosHandle.from_raw(dsl_raw))
      when Ok(l)  then l
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid descriptor set layout handle")
    end
    mut vk_h: UInt64 = 0_u64
    if @vk_dev.alive? && pool.vk_handle != 0_u64 && dsl.vk_handle != 0_u64
      vk_h = match @vk_dev.allocate_descriptor_set!(pool.vk_handle, dsl.vk_handle)
        when Ok(ds)  then ds
        when Err(rc) then return DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkAllocateDescriptorSets failed")
      end
    end
    match @contexts[ctx_idx].desc_sets.insert!(VkObjResource.new(vk_handle: vk_h))
      when Ok(h)
        if vk_h != 0_u64 then @contexts[ctx_idx].replay_table.add_desc_set!(h.raw, vk_h) end
        mut w = codec.BinWriter.create
        w.write_u64!(h.raw)
        DispatchOutcome.ok_reply(w.to_array)
      when Err(e)
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "descriptor set handle cap exceeded")
    end
  end

  def dispatch_vk_update_desc_sets!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    ds_raw = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "UpdateDescSets missing set") end
    binding = match r.read_u32! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "UpdateDescSets missing binding") end
    dtype = match r.read_u32! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "UpdateDescSets missing desc_type") end
    buf_raw = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "UpdateDescSets missing buffer") end
    off = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
    rng = match r.read_u64! when Ok(v) then v when Err(_) then vk_exec.VK_WHOLE_SIZE end
    ds = match @contexts[ctx_idx].desc_sets.get_clone(handle.HeliosHandle.from_raw(ds_raw))
      when Ok(s)  then s
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid descriptor set handle")
    end
    buf = match @contexts[ctx_idx].buffers.get_clone(handle.HeliosHandle.from_raw(buf_raw))
      when Ok(b)  then b
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid buffer handle")
    end
    if @vk_dev.alive? && ds.vk_handle != 0_u64 && buf.vk_handle != 0_u64
      @vk_dev.update_descriptor_set_buffer!(ds.vk_handle, binding, dtype, buf.vk_handle, off, rng)
    end
    DispatchOutcome.ok_reply(Array[UInt8].new)
  end

  def dispatch_vk_create_pipeline_layout!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    cnt = match r.read_u32! when Ok(v) then v.to_u64 when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreatePipelineLayout missing count") end
    if cnt > 16_u64 then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "too many set layouts") end
    mut host_dsls = Array[UInt64].with_capacity(cnt)
    for i in 0_u64...cnt
      dsl_raw = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "truncated set layout") end
      dsl = match @contexts[ctx_idx].desc_set_layouts.get_clone(handle.HeliosHandle.from_raw(dsl_raw))
        when Ok(l)  then l
        when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid descriptor set layout handle")
      end
      host_dsls.push!(dsl.vk_handle)
    end
    push_stages = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    push_size = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    mut vk_h: UInt64 = 0_u64
    if @vk_dev.alive?
      vk_h = match @vk_dev.create_pipeline_layout!(host_dsls, push_stages, push_size)
        when Ok(pl)  then pl
        when Err(rc) then return DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreatePipelineLayout failed")
      end
    end
    match @contexts[ctx_idx].pipeline_layouts.insert!(VkObjResource.new(vk_handle: vk_h))
      when Ok(h)
        if vk_h != 0_u64 then @contexts[ctx_idx].replay_table.add_pipeline_layout!(h.raw, vk_h) end
        mut w = codec.BinWriter.create
        w.write_u64!(h.raw)
        DispatchOutcome.ok_reply(w.to_array)
      when Err(e)
        if @vk_dev.alive? && vk_h != 0_u64 then @vk_dev.destroy_pipeline_layout!(vk_h) end
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "pipeline layout handle cap exceeded")
    end
  end

  def dispatch_vk_destroy_pipeline_layout!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyPipelineLayout missing handle") end
    match @contexts[ctx_idx].pipeline_layouts.remove!(handle.HeliosHandle.from_raw(raw_h))
      when Ok(pl)
        if @vk_dev.alive? && pl.vk_handle != 0_u64 then @vk_dev.destroy_pipeline_layout!(pl.vk_handle) end
        DispatchOutcome.ok_reply(Array[UInt8].new)
      when Err(e) then DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid pipeline layout handle")
    end
  end

  def dispatch_vk_create_compute_pipeline!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    sh_raw = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateComputePipeline missing shader") end
    pl_raw = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateComputePipeline missing layout") end
    entry = match r.read_str_capped!(256_u64) when Ok(s) then s when Err(_) then "main" end
    sh = match @contexts[ctx_idx].shaders.get_clone(handle.HeliosHandle.from_raw(sh_raw))
      when Ok(s)  then s
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid shader handle")
    end
    pl = match @contexts[ctx_idx].pipeline_layouts.get_clone(handle.HeliosHandle.from_raw(pl_raw))
      when Ok(l)  then l
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid pipeline layout handle")
    end
    mut vk_h: UInt64 = 0_u64
    if @vk_dev.alive? && sh.vk_handle != 0_u64 && pl.vk_handle != 0_u64
      vk_h = match @vk_dev.create_compute_pipeline!(sh.vk_handle, entry, pl.vk_handle)
        when Ok(p)   then p
        when Err(rc) then return DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateComputePipelines failed")
      end
    end
    match @contexts[ctx_idx].pipelines.insert!(VkObjResource.new(vk_handle: vk_h))
      when Ok(h)
        if vk_h != 0_u64 then @contexts[ctx_idx].replay_table.add_pipeline!(h.raw, vk_h) end
        mut w = codec.BinWriter.create
        w.write_u64!(h.raw)
        DispatchOutcome.ok_reply(w.to_array)
      when Err(e)
        if @vk_dev.alive? && vk_h != 0_u64 then @vk_dev.destroy_pipeline!(vk_h) end
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "pipeline handle cap exceeded")
    end
  end

  def dispatch_vk_create_graphics_pipeline!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    vs_raw = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateGraphicsPipeline missing vs") end
    fs_raw = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateGraphicsPipeline missing fs") end
    pl_raw = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateGraphicsPipeline missing layout") end
    rp_raw = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateGraphicsPipeline missing render_pass") end
    entry = match r.read_str_capped!(256_u64) when Ok(s) then s when Err(_) then "main" end
    vs = match @contexts[ctx_idx].shaders.get_clone(handle.HeliosHandle.from_raw(vs_raw))
      when Ok(s)  then s
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid vert shader handle")
    end
    fs = match @contexts[ctx_idx].shaders.get_clone(handle.HeliosHandle.from_raw(fs_raw))
      when Ok(s)  then s
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid frag shader handle")
    end
    pl = match @contexts[ctx_idx].pipeline_layouts.get_clone(handle.HeliosHandle.from_raw(pl_raw))
      when Ok(l)  then l
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid pipeline layout handle")
    end
    rp = match @contexts[ctx_idx].render_passes.get_clone(handle.HeliosHandle.from_raw(rp_raw))
      when Ok(p)  then p
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid render pass handle")
    end
    mut vk_h: UInt64 = 0_u64
    if @vk_dev.alive? && vs.vk_handle != 0_u64 && fs.vk_handle != 0_u64 && pl.vk_handle != 0_u64 && rp.vk_handle != 0_u64
      vk_h = match @vk_dev.create_graphics_pipeline!(vs.vk_handle, fs.vk_handle, entry, pl.vk_handle, rp.vk_handle)
        when Ok(p)   then p
        when Err(rc) then return DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateGraphicsPipelines failed")
      end
    end
    match @contexts[ctx_idx].pipelines.insert!(VkObjResource.new(vk_handle: vk_h))
      when Ok(h)
        if vk_h != 0_u64 then @contexts[ctx_idx].replay_table.add_pipeline!(h.raw, vk_h) end
        mut w = codec.BinWriter.create
        w.write_u64!(h.raw)
        DispatchOutcome.ok_reply(w.to_array)
      when Err(e)
        if @vk_dev.alive? && vk_h != 0_u64 then @vk_dev.destroy_pipeline!(vk_h) end
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "pipeline handle cap exceeded")
    end
  end

  def dispatch_vk_destroy_pipeline!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyPipeline missing handle") end
    match @contexts[ctx_idx].pipelines.remove!(handle.HeliosHandle.from_raw(raw_h))
      when Ok(p)
        if @vk_dev.alive? && p.vk_handle != 0_u64 then @vk_dev.destroy_pipeline!(p.vk_handle) end
        DispatchOutcome.ok_reply(Array[UInt8].new)
      when Err(e) then DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid pipeline handle")
    end
  end

  def dispatch_vk_create_render_pass!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    vk_fmt = match r.read_u32! when Ok(v) then v when Err(_) then vk_exec.VK_FORMAT_R8G8B8A8_UNORM end
    final_lay = match r.read_u32! when Ok(v) then v when Err(_) then vk_exec.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL end
    mut vk_h: UInt64 = 0_u64
    if @vk_dev.alive?
      vk_h = match @vk_dev.create_color_render_pass!(vk_fmt, final_lay)
        when Ok(rp)  then rp
        when Err(rc) then return DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateRenderPass failed")
      end
    end
    match @contexts[ctx_idx].render_passes.insert!(VkObjResource.new(vk_handle: vk_h))
      when Ok(h)
        if vk_h != 0_u64 then @contexts[ctx_idx].replay_table.add_render_pass!(h.raw, vk_h) end
        mut w = codec.BinWriter.create
        w.write_u64!(h.raw)
        DispatchOutcome.ok_reply(w.to_array)
      when Err(e)
        if @vk_dev.alive? && vk_h != 0_u64 then @vk_dev.destroy_render_pass!(vk_h) end
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "render pass handle cap exceeded")
    end
  end

  def dispatch_vk_destroy_render_pass!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyRenderPass missing handle") end
    match @contexts[ctx_idx].render_passes.remove!(handle.HeliosHandle.from_raw(raw_h))
      when Ok(rp)
        if @vk_dev.alive? && rp.vk_handle != 0_u64 then @vk_dev.destroy_render_pass!(rp.vk_handle) end
        DispatchOutcome.ok_reply(Array[UInt8].new)
      when Err(e) then DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid render pass handle")
    end
  end

  def dispatch_vk_create_framebuffer!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    rp_raw = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateFramebuffer missing render_pass") end
    iv_raw = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateFramebuffer missing image_view") end
    width = match r.read_u32! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateFramebuffer missing width") end
    height = match r.read_u32! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "CreateFramebuffer missing height") end
    rp = match @contexts[ctx_idx].render_passes.get_clone(handle.HeliosHandle.from_raw(rp_raw))
      when Ok(p)  then p
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid render pass handle")
    end
    iv = match @contexts[ctx_idx].image_views.get_clone(handle.HeliosHandle.from_raw(iv_raw))
      when Ok(v)  then v
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid image view handle")
    end
    mut vk_h: UInt64 = 0_u64
    if @vk_dev.alive? && rp.vk_handle != 0_u64 && iv.vk_handle != 0_u64
      vk_h = match @vk_dev.create_framebuffer!(rp.vk_handle, iv.vk_handle, width, height)
        when Ok(fb)  then fb
        when Err(rc) then return DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateFramebuffer failed")
      end
    end
    match @contexts[ctx_idx].framebuffers.insert!(VkObjResource.new(vk_handle: vk_h))
      when Ok(h)
        if vk_h != 0_u64 then @contexts[ctx_idx].replay_table.add_framebuffer!(h.raw, vk_h) end
        mut w = codec.BinWriter.create
        w.write_u64!(h.raw)
        DispatchOutcome.ok_reply(w.to_array)
      when Err(e)
        if @vk_dev.alive? && vk_h != 0_u64 then @vk_dev.destroy_framebuffer!(vk_h) end
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "framebuffer handle cap exceeded")
    end
  end

  def dispatch_vk_destroy_framebuffer!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyFramebuffer missing handle") end
    match @contexts[ctx_idx].framebuffers.remove!(handle.HeliosHandle.from_raw(raw_h))
      when Ok(fb)
        if @vk_dev.alive? && fb.vk_handle != 0_u64 then @vk_dev.destroy_framebuffer!(fb.vk_handle) end
        DispatchOutcome.ok_reply(Array[UInt8].new)
      when Err(e) then DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid framebuffer handle")
    end
  end

  def dispatch_vk_reset_fences!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "ResetFences missing handle") end
    fh = handle.HeliosHandle.from_raw(raw_h)
    mut f = match @contexts[ctx_idx].fences.get_clone(fh)
      when Ok(v)  then v
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid fence handle")
    end
    rc = if @vk_dev.alive? && f.vk_handle != 0_u64 then @vk_dev.reset_fence!(f.vk_handle) else gpu.VK_SUCCESS end
    f.signaled = false
    _ = @contexts[ctx_idx].fences.replace!(fh, take f)
    mut w = codec.BinWriter.create
    w.write_i32!(rc)
    DispatchOutcome.ok_reply(w.to_array)
  end

  def dispatch_vk_get_fence_status!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "GetFenceStatus missing handle") end
    f = match @contexts[ctx_idx].fences.get_clone(handle.HeliosHandle.from_raw(raw_h))
      when Ok(v)  then v
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid fence handle")
    end
    rc = if @vk_dev.alive? && f.vk_handle != 0_u64
      @vk_dev.get_fence_status(f.vk_handle)
    else
      if f.signaled then gpu.VK_SUCCESS else vk_exec.VK_NOT_READY end
    end
    if @vk_dev.alive?
      _ = @vk_dev.retire_completed_submits!
    end
    mut w = codec.BinWriter.create
    w.write_i32!(rc)
    DispatchOutcome.ok_reply(w.to_array)
  end

  def dispatch_vk_create_semaphore!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    _ = payload
    mut vk_h: UInt64 = 0_u64
    if @vk_dev.alive?
      vk_h = match @vk_dev.create_semaphore!
        when Ok(s)   then s
        when Err(rc) then return DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateSemaphore failed")
      end
    end
    match @contexts[ctx_idx].semaphores.insert!(VkObjResource.new(vk_handle: vk_h))
      when Ok(h)
        mut w = codec.BinWriter.create
        w.write_u64!(h.raw)
        DispatchOutcome.ok_reply(w.to_array)
      when Err(e)
        if @vk_dev.alive? && vk_h != 0_u64 then @vk_dev.destroy_semaphore!(vk_h) end
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "semaphore handle cap exceeded")
    end
  end

  def dispatch_vk_destroy_semaphore!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroySemaphore missing handle") end
    match @contexts[ctx_idx].semaphores.remove!(handle.HeliosHandle.from_raw(raw_h))
      when Ok(s)
        if @vk_dev.alive? && s.vk_handle != 0_u64 then @vk_dev.destroy_semaphore!(s.vk_handle) end
        DispatchOutcome.ok_reply(Array[UInt8].new)
      when Err(e) then DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid semaphore handle")
    end
  end

  def dispatch_vk_create_query_pool!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    qcnt = match r.read_u32! when Ok(v) then v when Err(_) then 2_u32 end
    mut vk_h: UInt64 = 0_u64
    if @vk_dev.alive?
      vk_h = match @vk_dev.create_timestamp_query_pool!(qcnt)
        when Ok(qp)  then qp
        when Err(rc) then return DispatchOutcome.err_reply(rc, op.HeliosErrorCode::UnsupportedFeature, "vkCreateQueryPool failed or timestamps unsupported")
      end
    end
    match @contexts[ctx_idx].query_pools.insert!(VkObjResource.new(vk_handle: vk_h))
      when Ok(h)
        if vk_h != 0_u64 then @contexts[ctx_idx].replay_table.add_query_pool!(h.raw, vk_h) end
        mut w = codec.BinWriter.create
        w.write_u64!(h.raw)
        DispatchOutcome.ok_reply(w.to_array)
      when Err(e)
        if @vk_dev.alive? && vk_h != 0_u64 then @vk_dev.destroy_query_pool!(vk_h) end
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "query pool handle cap exceeded")
    end
  end

  def dispatch_vk_destroy_query_pool!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyQueryPool missing handle") end
    match @contexts[ctx_idx].query_pools.remove!(handle.HeliosHandle.from_raw(raw_h))
      when Ok(qp)
        if @vk_dev.alive? && qp.vk_handle != 0_u64 then @vk_dev.destroy_query_pool!(qp.vk_handle) end
        DispatchOutcome.ok_reply(Array[UInt8].new)
      when Err(e) then DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid query pool handle")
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
    mut vk_sm: UInt64 = 0_u64
    if @vk_dev.alive?
      vk_sm = match @vk_dev.create_shader_module!(code)
        when Ok(sm)  then sm
        when Err(rc) then return DispatchOutcome.err_reply(rc, op.HeliosErrorCode::SpirvValidationFailed, "vkCreateShaderModule failed")
      end
    end
    shader = ShaderResource.new(blake3_hash: validated.blake3_hash, word_count: validated.words.size.to_u64, vk_handle: vk_sm)
    match @contexts[ctx_idx].shaders.insert!(shader)
      when Ok(h)
        mut w = codec.BinWriter.create
        w.write_u64!(h.raw)
        w.write_u64!(validated.words.size.to_u64)
        DispatchOutcome.ok_reply(w.to_array)
      when Err(e)
        if @vk_dev.alive? && vk_sm != 0_u64 then @vk_dev.destroy_shader_module!(vk_sm) end
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "shader handle cap exceeded")
    end
  end

  def dispatch_vk_destroy_shader!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    mut r = codec.BinReader.from_bytes(payload)
    raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyShaderModule missing handle") end
    match @contexts[ctx_idx].shaders.remove!(handle.HeliosHandle.from_raw(raw_h))
      when Ok(sh)
        if @vk_dev.alive? && sh.vk_handle != 0_u64 then @vk_dev.destroy_shader_module!(sh.vk_handle) end
        DispatchOutcome.ok_reply(Array[UInt8].new)
      when Err(e) then DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid shader handle")
    end
  end

  def dispatch_vk_create_fence!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    if @contexts[ctx_idx].icd_wire_mode
      mut r = codec.BinReader.from_bytes(payload)
      fence_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
      signaled = match r.read_bool! when Ok(v) then v when Err(_) then false end
      _sync_slot = match r.read_u16! when Ok(v) then v when Err(_) then 0xFFFF_u16 end
      mut vk_f: UInt64 = 0_u64
      if @vk_dev.alive?
        vk_f = match @vk_dev.create_fence!(signaled)
          when Ok(f)   then f
          when Err(rc) then return vk_result_ok_reply(rc)
        end
      end
      @contexts[ctx_idx].icd_fences.push!(IcdFenceEntry.new(
        guest_handle: fence_h,
        alive: true,
        signaled: signaled,
        vk_handle: vk_f
      ))
      return vk_result_ok_reply(gpu.VK_SUCCESS)
    end
    mut r = codec.BinReader.from_bytes(payload)
    flags = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
    signaled = (flags & 1_u32) != 0_u32
    mut vk_f: UInt64 = 0_u64
    if @vk_dev.alive?
      vk_f = match @vk_dev.create_fence!(signaled)
        when Ok(f)   then f
        when Err(rc) then return DispatchOutcome.err_reply(rc, op.HeliosErrorCode::InternalError, "vkCreateFence failed")
      end
    end
    match @contexts[ctx_idx].fences.insert!(FenceResource.new(signaled: signaled, vk_handle: vk_f))
      when Ok(h)
        mut w = codec.BinWriter.create
        w.write_u64!(h.raw)
        DispatchOutcome.ok_reply(w.to_array)
      when Err(e)
        if @vk_dev.alive? && vk_f != 0_u64 then @vk_dev.destroy_fence!(vk_f) end
        DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::HandleCapExceeded, "fence handle cap exceeded")
    end
  end

  def dispatch_vk_destroy_fence!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    if @contexts[ctx_idx].icd_wire_mode
      mut r = codec.BinReader.from_bytes(payload)
      raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
      for fi in 0_u64...@contexts[ctx_idx].icd_fences.size.to_u64
        if @contexts[ctx_idx].icd_fences[fi].alive && @contexts[ctx_idx].icd_fences[fi].guest_handle == raw_h
          vh = @contexts[ctx_idx].icd_fences[fi].vk_handle
          @contexts[ctx_idx].icd_fences[fi].alive = false
          if @vk_dev.alive? && vh != 0_u64 then @vk_dev.destroy_fence!(vh) end
          break
        end
      end
      return vk_result_ok_reply(gpu.VK_SUCCESS)
    end
    mut r = codec.BinReader.from_bytes(payload)
    raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "DestroyFence missing handle") end
    match @contexts[ctx_idx].fences.remove!(handle.HeliosHandle.from_raw(raw_h))
      when Ok(f)
        if @vk_dev.alive? && f.vk_handle != 0_u64 then @vk_dev.destroy_fence!(f.vk_handle) end
        DispatchOutcome.ok_reply(Array[UInt8].new)
      when Err(e) then DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid fence handle")
    end
  end

  def dispatch_vk_wait_for_fences!(ctx_idx: UInt64, payload: Bytes) -> DispatchOutcome
    if @contexts[ctx_idx].icd_wire_mode
      mut r = codec.BinReader.from_bytes(payload)
      f_cnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
      return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) if f_cnt > 64_u32
      mut f_handles = Array[UInt64].with_capacity(f_cnt.to_u64)
      for _i in 0_u32...f_cnt
        fh = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
        f_handles.push!(fh)
      end
      _wait_all = match r.read_bool! when Ok(v) then v when Err(_) then true end
      timeout_ns = match r.read_u64! when Ok(v) then v when Err(_) then 1_000_000_000_u64 end
      for hi in 0_u64...f_handles.size.to_u64
        target = f_handles[hi]
        for fi in 0_u64...@contexts[ctx_idx].icd_fences.size.to_u64
          if @contexts[ctx_idx].icd_fences[fi].alive && @contexts[ctx_idx].icd_fences[fi].guest_handle == target
            vh = @contexts[ctx_idx].icd_fences[fi].vk_handle
            rc = if @vk_dev.alive? && vh != 0_u64
              @vk_dev.wait_for_fence!(vh, timeout_ns)
            else
              if @contexts[ctx_idx].icd_fences[fi].signaled then gpu.VK_SUCCESS else vk_exec.VK_TIMEOUT end
            end
            if rc != gpu.VK_SUCCESS then return vk_result_ok_reply(rc) end
            break
          end
        end
      end
      if @vk_dev.alive?
        _ = @vk_dev.retire_completed_submits!
      end
      return vk_result_ok_reply(gpu.VK_SUCCESS)
    end
    mut r = codec.BinReader.from_bytes(payload)
    raw_h = match r.read_u64! when Ok(v) then v when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "WaitForFences missing handle") end
    timeout_ns = match r.read_u64! when Ok(v) then v when Err(_) then 1_000_000_000_u64 end
    f = match @contexts[ctx_idx].fences.get_clone(handle.HeliosHandle.from_raw(raw_h))
      when Ok(v)  then v
      when Err(e) then return DispatchOutcome.err_reply(slab.slab_error_vk_result(e), op.HeliosErrorCode::InvalidHandle, "invalid fence handle")
    end
    rc = if @vk_dev.alive? && f.vk_handle != 0_u64
      @vk_dev.wait_for_fence!(f.vk_handle, timeout_ns)
    else
      if f.signaled then gpu.VK_SUCCESS else vk_exec.VK_TIMEOUT end
    end
    if @vk_dev.alive?
      _ = @vk_dev.retire_completed_submits!
    end
    mut w = codec.BinWriter.create
    w.write_i32!(rc)
    DispatchOutcome.ok_reply(w.to_array)
  end

  def dispatch_vk_queue_submit!(
    ctx_idx: UInt64,
    payload: Bytes,
    now_mono_ns: UInt64,
    mut drr: sched.DrrScheduler
  ) -> DispatchOutcome
    decision = drr.admit_submission!(@vm_id, now_mono_ns)
    dispatch_vk_queue_submit_inner!(ctx_idx, payload, decision.throttle_ns)
  end

  def dispatch_vk_queue_submit_inner!(
    ctx_idx: UInt64,
    payload: Bytes,
    throttle_ns: Int64
  ) -> DispatchOutcome
    if @contexts[ctx_idx].icd_wire_mode
      mut r = codec.BinReader.from_bytes(payload)
      _qf_idx = match r.read_u32! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
      _q_idx = match r.read_u32! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
      fence_h = match r.read_u64! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
      _fence_epoch = match r.read_u64! when Ok(v) then v when Err(_) then 0_u64 end
      wait_cnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
      return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) if wait_cnt > 64_u32
      for _wi in 0_u32...wait_cnt
        _ = r.read_exact!(24_u64) # SemaphoreSubmitInfo (handle:u64 + value:u64 + stage_mask:u64)
      end
      sig_cnt = match r.read_u32! when Ok(v) then v when Err(_) then 0_u32 end
      return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) if sig_cnt > 64_u32
      for _si in 0_u32...sig_cnt
        _ = r.read_exact!(24_u64)
      end
      cs_cnt = match r.read_u32! when Ok(v) then v when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) end
      return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN) if cs_cnt > 64_u32

      mut fence_vk: UInt64 = 0_u64
      mut fence_idx_opt: Option[UInt64] = None
      if fence_h != 0_u64
        for fi in 0_u64...@contexts[ctx_idx].icd_fences.size.to_u64
          if @contexts[ctx_idx].icd_fences[fi].alive && @contexts[ctx_idx].icd_fences[fi].guest_handle == fence_h
            fence_vk = @contexts[ctx_idx].icd_fences[fi].vk_handle
            fence_idx_opt = Some(fi)
            break
          end
        end
      end

      mut streams = Array[Bytes].with_capacity(cs_cnt.to_u64)
      for _ci in 0_u32...cs_cnt
        cs_bytes = match r.read_bytes_capped!(MAX_SHADER_UPLOAD_BYTES)
          when Ok(b)  then b
          when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN)
        end
        streams.push!(cs_bytes)
      end

      mut total_recs: UInt64 = 0_u64
      if @vk_dev.alive?
        # Non-blocking batched submission via 16-slot reusable CB/fence ring (0 CPU wait!)
        stats = @vk_dev.replay_hcmd_batch_async!(streams, @contexts[ctx_idx].replay_table, fence_vk)
        if stats.vk_result != gpu.VK_SUCCESS
          return vk_result_ok_reply(stats.vk_result)
        end
        total_recs = stats.records_replayed
      else
        for si in 0_u64...streams.size.to_u64
          mut sr = match cmd_stream.CmdStreamReader.from_bytes(streams[si])
            when Ok(s)  then s
            when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN)
          end
          while total_recs < MAX_HCMD_RECORDS_PER_SUBMIT
            match sr.next_record!
              when Ok(opt)
                match opt
                  when Some(_) then total_recs += 1_u64
                  when None    then break
                end
              when Err(_) then return vk_result_ok_reply(slab.VK_ERROR_UNKNOWN)
            end
          end
        end
      end
      match fence_idx_opt
        when Some(fi) then @contexts[ctx_idx].icd_fences[fi].signaled = true
        when None     then ()
      end
      @contexts[ctx_idx].submitted_batches += 1_u64
      @contexts[ctx_idx].submitted_records += total_recs
      return vk_result_ok_reply(gpu.VK_SUCCESS)
    end
    mut rec_count: UInt64 = 0_u64
    if @vk_dev.alive?
      stats = @vk_dev.replay_hcmd_and_submit!(payload, @contexts[ctx_idx].replay_table)
      if stats.vk_result != gpu.VK_SUCCESS
        return DispatchOutcome.err_reply(stats.vk_result, op.HeliosErrorCode::DeviceLost, "vkQueueSubmit2 failed")
      end
      rec_count = stats.records_replayed
    else
      mut stream_reader = match cmd_stream.CmdStreamReader.from_bytes(payload)
        when Ok(sr) then sr
        when Err(_) then return DispatchOutcome.err_reply(slab.VK_ERROR_UNKNOWN, op.HeliosErrorCode::MalformedPayload, "malformed HCMD stream")
      end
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
    end
    @contexts[ctx_idx].submitted_batches += 1_u64
    @contexts[ctx_idx].submitted_records += rec_count
    mut w = codec.BinWriter.create
    w.write_u64!(rec_count)
    w.write_i64!(throttle_ns)
    DispatchOutcome.ok_reply(w.to_array)
  end

  def dispatch_vk_queue_wait_idle! -> DispatchOutcome
    rc = if @vk_dev.alive? then @vk_dev.queue_wait_idle! else gpu.VK_SUCCESS end
    mut w = codec.BinWriter.create
    w.write_i32!(rc)
    DispatchOutcome.ok_reply(w.to_array)
  end

  def dispatch_vk_device_wait_idle! -> DispatchOutcome
    rc = if @vk_dev.alive? then @vk_dev.device_wait_idle! else gpu.VK_SUCCESS end
    mut w = codec.BinWriter.create
    w.write_i32!(rc)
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
    direct_ipc_ok = @present_ipc.connected?
    eff_code = pipc.effective_present_mode_code(req_mode_u32, direct_ipc_ok, @has_shm_heap)
    eff_mode = match present.present_mode_from_u8(eff_code.to_u8)
      when Ok(m)  then m
      when Err(_) then present.PresentMode::ReadbackStream
    end
    img_cnt = req.image_handles.size.to_u32
    # Bind first valid real VkImage handle (if present in context images slab) for GPU readback
    if req.image_handles.size > 0_u64
      match @contexts[ctx_idx].images.get_clone(req.image_handles[0])
        when Ok(im)
          if im.vk_handle != 0_u64
            @contexts[ctx_idx].wsi_vk_image = im.vk_handle
          end
        when Err(_) then ()
      end
    end
    # Zero-copy DirectPresent HPRS linear VRAM surface export via VK_KHR_external_memory_fd + SCM_RIGHTS
    mut direct_exported = false
    if eff_code == 0_u32 && @vk_dev.alive? && @vk_dev.supports_external_memory_fd? && req.width >= 1_u32 && req.height >= 1_u32
      if @contexts[ctx_idx].wsi_export_buf != 0_u64 || @contexts[ctx_idx].wsi_export_mem != 0_u64
        @vk_dev.destroy_exported_linear_surface!(@contexts[ctx_idx].wsi_export_buf, @contexts[ctx_idx].wsi_export_mem)
        @contexts[ctx_idx].wsi_export_buf = 0_u64
        @contexts[ctx_idx].wsi_export_mem = 0_u64
        @contexts[ctx_idx].wsi_export_surface_id = 0_u64
      end
      bpp_exp = pipc.vk_format_bpp(req.vk_format)
      match @vk_dev.create_exported_linear_surface!(req.width, req.height, bpp_exp)
        when Ok(exp)
          mut magic: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
          magic[0] = present.HELIOS_PRESENT_MAGIC_0
          magic[1] = present.HELIOS_PRESENT_MAGIC_1
          magic[2] = present.HELIOS_PRESENT_MAGIC_2
          magic[3] = present.HELIOS_PRESENT_MAGIC_3
          mut vm_id_fixed: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
          vn = if @vm_id.size < 63 then @vm_id.size else 63 end
          for vi in 0...vn
            vm_id_fixed[vi] = @vm_id.byte_at(vi)
          end
          pad3: FixedArray[UInt8, 3] = FixedArray.filled(0_u8)
          reg_msg = shm_layout.RegisterSwapchainImage.new(
            magic: magic,
            msg_type: present.HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE,
            flags: present.REG_FLAG_OPAQUE_FD | present.REG_FLAG_HAS_DEVICE_UUID,
            vm_id_hash: @contexts[ctx_idx].context_id,
            vm_id: vm_id_fixed,
            surface_id: surface_id,
            image_index: 0_u32,
            width: req.width,
            height: req.height,
            vk_format: req.vk_format,
            drm_fourcc: pipc.vk_format_to_drm_fourcc(req.vk_format),
            _pad_fourcc: 0_u32,
            drm_modifier: 0_u64,
            stride: exp.stride,
            plane_count: 1_u8,
            _pad_stride: pad3,
            offset: 0_u64,
            allocation_size: exp.allocation_size,
            memory_type_index: exp.memory_type_index,
            gpu_index: @vk_dev.gpu_index,
            device_uuid: @vk_dev.device_uuid
          )
          send_res = @present_ipc.send_register_swapchain_image!(reg_msg, exp.fd)
          pipc.close_exported_fd!(exp.fd)
          match send_res
            when Ok(_)
              @contexts[ctx_idx].wsi_export_buf = exp.buf
              @contexts[ctx_idx].wsi_export_mem = exp.mem
              @contexts[ctx_idx].wsi_export_surface_id = surface_id
              direct_exported = true
            when Err(_)
              @vk_dev.destroy_exported_linear_surface!(exp.buf, exp.mem)
          end
        when Err(_) then ()
      end
    end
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
          direct_present_capable: eff_code == 0_u32 || direct_exported
        )
        mut w = codec.BinWriter.create
        resp.encode(mut w)
        w.write_u64!(h.raw)
        DispatchOutcome.ok_reply(w.to_array)
      when Err(e)
        if @contexts[ctx_idx].wsi_export_buf != 0_u64 || @contexts[ctx_idx].wsi_export_mem != 0_u64
          if @vk_dev.alive?
            @vk_dev.destroy_exported_linear_surface!(@contexts[ctx_idx].wsi_export_buf, @contexts[ctx_idx].wsi_export_mem)
          end
          @contexts[ctx_idx].wsi_export_buf = 0_u64
          @contexts[ctx_idx].wsi_export_mem = 0_u64
          @contexts[ctx_idx].wsi_export_surface_id = 0_u64
        end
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
        if @present_ipc.connected?
          _ = @present_ipc.send_unregister_surface!(present.unregister_surface_new(0_u16, @contexts[ctx_idx].context_id, entry.surface_id))
        end
        if @contexts[ctx_idx].wsi_export_buf != 0_u64 || @contexts[ctx_idx].wsi_export_mem != 0_u64
          if @vk_dev.alive?
            @vk_dev.destroy_exported_linear_surface!(@contexts[ctx_idx].wsi_export_buf, @contexts[ctx_idx].wsi_export_mem)
          end
          @contexts[ctx_idx].wsi_export_buf = 0_u64
          @contexts[ctx_idx].wsi_export_mem = 0_u64
          @contexts[ctx_idx].wsi_export_surface_id = 0_u64
        end
        _ = @wsi_pool.free_pair!(pipc.WsiSyncPair.new(acquire_slot: entry.acquire_sync_slot, present_slot: entry.present_sync_slot))
        @contexts[ctx_idx].wsi_vk_image = 0_u64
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
    surface_id = entry.surface_id
    w_px = entry.width
    h_px = entry.height
    vk_fmt = entry.vk_format
    bpp = pipc.vk_format_bpp(vk_fmt)
    stride = w_px * bpp
    _ = @contexts[ctx_idx].swapchains.replace!(req.swapchain_handle, take entry)

    # Zero-copy DirectPresent fast path: GPU-to-GPU VRAM copy into exported linear surface + PresentSlot.
    # When infinigpu-host ACKs status == 0 (PRESENT_ACK_STATUS_OK), SKIP PCIe readback completely!
    mut direct_present_acked = false
    if @present_ipc.connected?
      exp_buf = @contexts[ctx_idx].wsi_export_buf
      if @vk_dev.alive? && @contexts[ctx_idx].wsi_vk_image != 0_u64 && exp_buf != 0_u64
        _ = @vk_dev.copy_image_to_exported_surface!(
          @contexts[ctx_idx].wsi_vk_image,
          exp_buf,
          w_px,
          h_px,
          vk_exec.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
        )
      end
      slot_msg = present.present_slot_new(0_u16, @contexts[ctx_idx].context_id, surface_id, req.image_index, 0_u64, pid, pid, 0_u64)
      match @present_ipc.send_present_slot!(slot_msg)
        when Ok(ack_opt)
          match ack_opt
            when Some(ack)
              if ack.status == present.PRESENT_ACK_STATUS_OK && exp_buf != 0_u64
                direct_present_acked = true
              end
            when None then ()
          end
        when Err(_) then ()
      end
    end

    # Read back real GPU-rendered RGBA/BGRA pixels ONLY when DirectPresent did not consume the VRAM surface
    mut pixels = Array[UInt8].new
    if !direct_present_acked && @vk_dev.alive? && @contexts[ctx_idx].wsi_vk_image != 0_u64
      match @vk_dev.readback_image_rgba!(@contexts[ctx_idx].wsi_vk_image, w_px, h_px, bpp, vk_exec.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
        when Ok(px) then pixels = take px
        when Err(_) then ()
      end
    end

    resp = present.WsiPresentResp.new(
      vk_result: 0_i32,
      width: w_px,
      height: h_px,
      stride: stride,
      stream_pixels: take pixels,
      pixel_encoding: present.PIXEL_ENCODING_RAW,
      dirty_y_start: 0_u32,
      dirty_y_end: if h_px > 0_u32 then h_px else 0_u32 end,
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
      return DispatchOutcome.ok_reply(cuda_exec.encode_cuda_resp_status(gpu.CUDA_ERROR_NO_DEVICE))
    end
    res = @cuda_engine.dispatch_op!(opcode, @vm_id, owner_group_id, payload, mut vram, sb)
    match res.pressure_event
      when Some(evt)
        DispatchOutcome.ok_reply_with_event(res.payload, op.OP_EVT_VRAM_PRESSURE, pressure_event_to_array(evt))
      when None
        DispatchOutcome.ok_reply(res.payload)
    end
  end
end

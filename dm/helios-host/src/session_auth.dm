# Helios Host — Authentication (`AuthManager`), `HostServices` & Wire `DispatchOutcome`
# Owns:    Single-use JTI replay protection (cap 65,536), Viewer client rejection, HostServices bundle, DispatchOutcome wire replies
# Flow:    transport / shm_poller -> session -> session_auth.{AuthManager, HostServices, DispatchOutcome}
# Failure: expired/replayed/Viewer tickets return AuthVerdict::Rejected with explicit HeliosErrorCode; never evicts unexpired JTIs
# Debug:   HELIOS_DEBUG=rpc traces rejected authentication handshakes and error replies via helios_proto.debug_trace

module HeliosHostSessionAuth

import helios_proto.opcodes as op
import helios_proto.codec as codec
import helios_proto.auth as auth
import helios_proto.events as events
import config as cfg
import vram_ledger as ledger
import scheduler as sched
import cache as cache

pub const MAX_USED_JTI_ENTRIES: UInt64 = 65536_u64
pub const RECLAIM_QUEUE_CONTEXT_ID: UInt64 = 0xFFFF_FFFF_FFFF_FFFF_u64
pub const RECLAIM_ALL_VM_QUEUES_ID: UInt64 = 0xFFFF_FFFF_FFFF_FFFF_u64
pub const SHM_KMD_OWNER_GROUP_ID: UInt64 = 1_u64
pub const MAX_VM_CONTEXTS: UInt64 = 512_u64
pub const MAX_SHADER_UPLOAD_BYTES: UInt64 = 16777216_u64
pub const MAX_HCMD_RECORDS_PER_SUBMIT: UInt64 = 65536_u64

pub const HOST_ADVERTISED_FEATURES: UInt64 =
  op.FEAT_COHERENT_SHM | op.FEAT_MULTI_QUEUE | op.FEAT_DOORBELL_EVENTFD |
  op.FEAT_ZERO_COPY_PRESENT | op.FEAT_VRAM_PRESSURE | op.FEAT_TIMELINE_SLOTS |
  op.FEAT_CUDA_PROXY | op.FEAT_BULK_ARENA

# ============================================================================
# 1. Formally Verified Auth & Session Invariants
# ============================================================================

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
  ensures res == (active_contexts < 512_u64)

  active_contexts < MAX_VM_CONTEXTS
end

pub verified total def is_reclaim_context_sentinel?(context_id: UInt64) -> res: Bool
  ensures res == (context_id == 0xFFFF_FFFF_FFFF_FFFF_u64)

  context_id == RECLAIM_QUEUE_CONTEXT_ID
end

pub verified total def shm_queue_to_owner_group(queue_id: UInt64) -> res: UInt64
  requires queue_id < 64_u64
  ensures  res == queue_id + 1_u64
  ensures  res >= 1_u64 && res <= 64_u64

  queue_id + 1_u64
end

pub verified total def is_kmd_delegated_reclaim_allowed?(owner_group_id: UInt64, is_shm_queue: Bool) -> res: Bool
  ensures res == (owner_group_id == 1_u64 && is_shm_queue)
  ensures (!is_shm_queue ==> res == false)
  ensures (owner_group_id != 1_u64 ==> res == false)

  owner_group_id == SHM_KMD_OWNER_GROUP_ID && is_shm_queue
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
    AuthManager.new(secret: secret.to_string, used_jtis: Array[JtiRecord].new)
  end

  pub def requires_auth? -> Bool = @secret.size > 0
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
      return true if @used_jtis[i].jti == jti
    end
    false
  end

  pub def verify_hello!(
    req: auth.AuthHelloReq,
    expected_vm_id: Option[String],
    now_unix_s: UInt64,
    hypervisor_bound: Bool
  ) -> AuthVerdict
    match req.client_kind
      when auth.ClientKind::Viewer
        return AuthVerdict::Rejected(op.HeliosErrorCode::ViewerClientRejected, "viewer clients cannot connect to helios GPU endpoint")
      when auth.ClientKind::GpuGuest then ()
    end
    return AuthVerdict::Rejected(op.HeliosErrorCode::UnsupportedFeature, "unsupported protocol version") if req.protocol_version != op.HELIOS_PROTO_VERSION
    return AuthVerdict::Rejected(op.HeliosErrorCode::AuthRejected, "invalid vm_id in AuthHelloReq") if !cfg.is_valid_vm_id?(req.vm_id)

    match expected_vm_id
      when Some(exp)
        return AuthVerdict::Rejected(op.HeliosErrorCode::AuthRejected, "vm_id mismatch for bound session") if exp != req.vm_id
      when None then ()
    end

    active_feats = negotiated_features_mask(req.requested_features, HOST_ADVERTISED_FEATURES)
    return AuthVerdict::Accepted(active_feats) if hypervisor_bound || !requires_auth?

    return AuthVerdict::Rejected(op.HeliosErrorCode::AuthRejected, "missing jti") if req.jti.empty?
    return AuthVerdict::Rejected(op.HeliosErrorCode::AuthRejected, "auth ticket expired") if !auth_ticket_not_expired?(req.expires_unix_s, now_unix_s)
    if !auth.verify_auth_ticket(@secret.as_bytes, req.vm_id, req.jti, req.expires_unix_s, req.ticket_hmac_hex)
      return AuthVerdict::Rejected(op.HeliosErrorCode::AuthRejected, "invalid auth ticket HMAC")
    end

    if !auth_jti_store_has_room?(@used_jtis.size.to_u64) then prune_expired!(now_unix_s) end
    return AuthVerdict::Rejected(op.HeliosErrorCode::AuthRejected, "replayed auth ticket jti") if jti_already_used?(req.jti)
    return AuthVerdict::Rejected(op.HeliosErrorCode::AuthRejected, "replay protection table full") if !auth_jti_store_has_room?(@used_jtis.size.to_u64)

    @used_jtis.push!(JtiRecord.new(jti: req.jti.clone, expires_unix_s: req.expires_unix_s))
    AuthVerdict::Accepted(active_feats)
  end
end

# ============================================================================
# 3. `HostServices`, `AsyncEventPacket` & `DispatchOutcome`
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

pub def pressure_event_to_array(evt: events.VramPressureEvent) -> Array[UInt8]
  arr = evt.to_le_bytes
  mut out = Array[UInt8].with_capacity(48_u64)
  for i in 0...48
    out.push!(arr[i])
  end
  out
end

impl DispatchOutcome
  pub def none -> DispatchOutcome
    DispatchOutcome.new(has_reply: false, reply_flags: 0_u16, reply_payload: Array[UInt8].new, async_event: None)
  end

  pub def ok_reply(payload: Array[UInt8]) -> DispatchOutcome
    DispatchOutcome.new(has_reply: true, reply_flags: 0_u16, reply_payload: payload, async_event: None)
  end

  pub def ok_reply_with_event(payload: Array[UInt8], evt_opcode: UInt16, evt_payload: Array[UInt8]) -> DispatchOutcome
    DispatchOutcome.new(
      has_reply: true, reply_flags: 0_u16, reply_payload: payload,
      async_event: Some(AsyncEventPacket.new(opcode: evt_opcode, payload: evt_payload))
    )
  end

  pub def err_reply(vk_result: Int32, code: op.HeliosErrorCode, msg: StrView) -> DispatchOutcome
    DispatchOutcome.new(
      has_reply: true, reply_flags: op.FLAG_ERROR,
      reply_payload: encode_error_payload(vk_result, code, msg), async_event: None
    )
  end
end

# Zero-PII per-VM real-GPU execution counters exposed on `/v1/vms`.
pub struct GpuExecCounters
  shaders_created: UInt64
  pipelines_created: UInt64
  draws_executed: UInt64
  dispatches_executed: UInt64
  copies_executed: UInt64
  gpu_readbacks_executed: UInt64
  queue_submits: UInt64
  wddm_presents_executed: UInt64
  active_contexts: UInt64
  max_contexts: UInt64
  context_cap_rejections: UInt64
end

impl GpuExecCounters
  pub def zero -> GpuExecCounters
    GpuExecCounters.new(
      shaders_created: 0_u64,
      pipelines_created: 0_u64,
      draws_executed: 0_u64,
      dispatches_executed: 0_u64,
      copies_executed: 0_u64,
      gpu_readbacks_executed: 0_u64,
      queue_submits: 0_u64,
      wddm_presents_executed: 0_u64,
      active_contexts: 0_u64,
      max_contexts: MAX_VM_CONTEXTS,
      context_cap_rejections: 0_u64
    )
  end
end

impl Clone for GpuExecCounters
  pub def clone -> GpuExecCounters
    GpuExecCounters.new(
      shaders_created: @shaders_created,
      pipelines_created: @pipelines_created,
      draws_executed: @draws_executed,
      dispatches_executed: @dispatches_executed,
      copies_executed: @copies_executed,
      gpu_readbacks_executed: @gpu_readbacks_executed,
      queue_submits: @queue_submits,
      wddm_presents_executed: @wddm_presents_executed,
      active_contexts: @active_contexts,
      max_contexts: @max_contexts,
      context_cap_rejections: @context_cap_rejections
    )
  end
end

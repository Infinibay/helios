//! Multi-threaded `helios-host` server runtime (SHM + `AF_VSOCK` + TCP/TLS 1.3 + Auth +
//! `--sandbox-mode=in-process|process-per-vm`, Specs 02, 03, 04, 05).

use crate::cache::{PipelineCas, SpirvCas};
use crate::capabilities::{HostVulkanInstance, SandboxMode};
use crate::cuda::CudaSessionDispatcher;
use crate::device::{partition_for_caps, DispatchOutcome, VmVkDevice, WsiSyncSlotPool};
use crate::present::{monotonic_ns, PresentIpcClient};
use crate::scheduler::{AdmitDecision, DrrScheduler, DEFAULT_QUANTUM_NS};
use crate::vram_ledger::{mirror_snapshot, HeliosVramLedger};
use helios_proto::codec::{BinReader, BinWriter};
use helios_proto::events::ErrorReplyPayload;
use helios_proto::opcodes::{
    self as op, decode_bulk_ref, encode_bulk_ref, HeliosErrorCode, WaitQueueSeqPayload,
};
use helios_proto::stream::{
    read_stream_packet, write_stream_packet, DEFAULT_POST_AUTH_LIMIT, DEFAULT_PRE_AUTH_LIMIT,
};
use helios_proto::vulkan::{
    verify_auth_ticket, AuthAckResp, AuthHelloReq, ClientKind, CreateContextReq,
    CreateContextResp, CreateDeviceReq, VkResultResp,
};
use helios_shm::layout::{
    QueuePairControl, FEAT_BULK_ARENA, FEAT_COHERENT_SHM, FEAT_DOORBELL_EVENTFD, FEAT_MULTI_QUEUE,
    FEAT_TIMELINE_SLOTS, FEAT_VRAM_PRESSURE, FEAT_ZERO_COPY_PRESENT, HELIOS_PROTO_VERSION,
    QUEUE_PAIR_CONTROL_STRIDE,
};

const FEAT_ALL_V1: u64 = FEAT_COHERENT_SHM
    | FEAT_MULTI_QUEUE
    | FEAT_DOORBELL_EVENTFD
    | FEAT_ZERO_COPY_PRESENT
    | FEAT_VRAM_PRESSURE
    | FEAT_TIMELINE_SLOTS
    | FEAT_BULK_ARENA;
const MAX_STREAM_CONNS: usize = 256;

use helios_shm::{
    HostQueueChannel, ShmHostSession, ShmLayoutConfig, ShmRegion, StatusBlockRef, FLAG_ASYNC_EVENT,
    FLAG_BULK_REF, FLAG_ERROR, FLAG_SYNC_REPLY,
};
use parking_lot::{Mutex, RwLock};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Runtime configuration for `helios-host`.
#[derive(Clone, Debug)]
pub struct HostConfig {
    pub gpu_index: u32,
    pub shm_path: Option<PathBuf>,
    pub shm_size_bytes: u64,
    pub shm_queues: u32,
    pub tcp_bind: Option<String>,
    pub vsock_port: Option<u32>,
    pub control_bind: Option<String>,
    pub worker_vm: Option<String>,
    pub require_tls: bool,
    pub tls_cert_path: Option<PathBuf>,
    pub tls_key_path: Option<PathBuf>,
    pub auth_secret: Option<Vec<u8>>,
    pub sandbox_mode: SandboxMode,
    pub multi_tenant: bool,
    pub vram_soft_limit_bytes: u64,
    pub vram_hard_limit_bytes: u64,
    pub present_sock_path: Option<PathBuf>,
    pub cache_root: Option<PathBuf>,
    pub vm_id: String,
}

impl Default for HostConfig {
    fn default() -> Self {
        Self {
            gpu_index: 0,
            shm_path: None,
            shm_size_bytes: 256 * 1024 * 1024, // Canonical 256 MiB default
            shm_queues: 12,
            tcp_bind: Some("127.0.0.1:9456".to_owned()),
            vsock_port: Some(9455),
            control_bind: Some("127.0.0.1:9454".to_owned()),
            worker_vm: None,
            require_tls: false,
            tls_cert_path: None,
            tls_key_path: None,
            auth_secret: None,
            sandbox_mode: SandboxMode::InProcess,
            multi_tenant: false,
            vram_soft_limit_bytes: 4 * 1024 * 1024 * 1024,
            vram_hard_limit_bytes: 8 * 1024 * 1024 * 1024,
            present_sock_path: Some(PathBuf::from("/run/helios/present.sock")),
            cache_root: None,
            vm_id: "default-vm".to_owned(),
        }
    }
}

/// Validates single-use HMAC-SHA256 `jti` tickets and strictly rejects `ClientKind::Viewer`.
///
/// H6: Stores `jti -> expires_unix_s` and evicts ONLY expired entries; if still at cap (65_536),
/// rejects new logins cleanly instead of clearing active replay protection!
pub struct AuthManager {
    secret: Option<Vec<u8>>,
    used_jtis: Mutex<HashMap<String, u64>>,
}

impl AuthManager {
    pub fn new(secret: Option<Vec<u8>>) -> Self {
        Self {
            secret,
            used_jtis: Mutex::new(HashMap::new()),
        }
    }

    pub fn requires_auth(&self) -> bool {
        self.secret.is_some()
    }

    /// Hypervisor-bound SHM (`ivshmem-plain`) verification: enforces `ClientKind::GpuGuest`
    /// (strictly rejecting `ClientKind::Viewer`) and protocol major version without requiring
    /// the host's `TOKENKEY` HMAC inside the untrusted guest VM (REAL-VM BUG #1).
    pub fn verify_hello_hypervisor_bound(
        &self,
        req: &AuthHelloReq,
    ) -> Result<(), (HeliosErrorCode, String)> {
        if req.client_kind == ClientKind::Viewer {
            return Err((
                HeliosErrorCode::ViewerClientRejected,
                "viewer clients are strictly rejected on guest GPU sockets".to_owned(),
            ));
        }
        if (req.protocol_version >> 16) != (HELIOS_PROTO_VERSION >> 16) {
            return Err((
                HeliosErrorCode::UnsupportedFeature,
                format!("unsupported protocol version 0x{:08x}", req.protocol_version),
            ));
        }
        Ok(())
    }

    pub fn verify_hello(&self, req: &AuthHelloReq) -> Result<(), (HeliosErrorCode, String)> {
        if req.client_kind == ClientKind::Viewer {
            return Err((
                HeliosErrorCode::ViewerClientRejected,
                "viewer clients are strictly rejected on guest GPU sockets".to_owned(),
            ));
        }
        if (req.protocol_version >> 16) != (HELIOS_PROTO_VERSION >> 16) {
            return Err((
                HeliosErrorCode::UnsupportedFeature,
                format!("unsupported protocol version 0x{:08x}", req.protocol_version),
            ));
        }
        if let Some(secret) = &self.secret {
            let now_s = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            if req.expires_unix_s < now_s {
                return Err((HeliosErrorCode::AuthRejected, "auth ticket expired".to_owned()));
            }
            if !verify_auth_ticket(
                secret,
                &req.vm_id,
                &req.jti,
                req.expires_unix_s,
                &req.ticket_hmac_hex,
            ) {
                return Err((HeliosErrorCode::AuthRejected, "invalid HMAC auth ticket".to_owned()));
            }
            let mut seen = self.used_jtis.lock();
            if seen.contains_key(&req.jti) {
                return Err((
                    HeliosErrorCode::AuthRejected,
                    "replayed single-use jti ticket".to_owned(),
                ));
            }
            if seen.len() >= 65_536 {
                seen.retain(|_, &mut exp| exp >= now_s);
                if seen.len() >= 65_536 {
                    return Err((
                        HeliosErrorCode::AuthRejected,
                        "auth replay table full".to_owned(),
                    ));
                }
            }
            seen.insert(req.jti.clone(), req.expires_unix_s);
        }
        Ok(())
    }
}

/// Shared host-wide services across all VM sessions.
pub struct HostServices {
    pub vk_instance: Arc<HostVulkanInstance>,
    pub vram_ledger: Arc<HeliosVramLedger>,
    pub scheduler: Arc<DrrScheduler>,
    pub spirv_cas: Arc<SpirvCas>,
    pub pipeline_cas: Arc<PipelineCas>,
    pub auth: Arc<AuthManager>,
    pub cfg: HostConfig,
    /// Maps registered AF_VSOCK guest CIDs to canonical `vm_id`s (populated via HTTP Control API).
    pub vsock_cid_map: Mutex<HashMap<u32, String>>,
    /// Active stream connection counter capped at `MAX_STREAM_CONNS` (H6).
    pub active_stream_conns: Arc<AtomicUsize>,
}

impl HostServices {
    pub fn new(cfg: HostConfig) -> Result<Arc<Self>, String> {
        let vk_instance = Arc::new(HostVulkanInstance::new()?);
        let caps = vk_instance.select_gpu(cfg.gpu_index);
        let vram_ledger = Arc::new(HeliosVramLedger::new(caps.device_local_vram_bytes));
        let scheduler = Arc::new(DrrScheduler::new(DEFAULT_QUANTUM_NS));
        let spirv_cas = Arc::new(SpirvCas::new(512 * 1024 * 1024));
        let part = partition_for_caps(caps);
        let pipeline_cas = Arc::new(PipelineCas::new(
            &part,
            cfg.cache_root.as_deref(),
            256 * 1024 * 1024,
        ));
        let auth = Arc::new(AuthManager::new(cfg.auth_secret.clone()));
        Ok(Arc::new(Self {
            vk_instance,
            vram_ledger,
            scheduler,
            spirv_cas,
            pipeline_cas,
            auth,
            cfg,
            vsock_cid_map: Mutex::new(HashMap::new()),
            active_stream_conns: Arc::new(AtomicUsize::new(0)),
        }))
    }
}

/// Wrapper tracking which client ownership group owns a `VmVkDevice` and synchronizing concurrent
/// blocking operations (`vkWaitForFences`, `vkWaitSemaphores`, `vkQueueWaitIdle`, `vkDeviceWaitIdle`,
/// `PresentIpcClient::send_present_slot`, `vkCreate*Pipelines`) against resource destruction
/// without holding a global session mutex.
///
/// Lock hierarchy (strictly ordered to prevent deadlock):
/// `VmSession.devices` -> `OwnedVmDevice.alive` -> `sync_destroy_lock` / `pipeline_dep_lock` -> `dev`.
struct OwnedVmDevice {
    owner_group_id: u64,
    alive: RwLock<bool>,
    sync_destroy_lock: RwLock<()>,
    pipeline_dep_lock: RwLock<()>,
    dev: Mutex<VmVkDevice>,
}

impl OwnedVmDevice {
    fn new(owner_group_id: u64, dev: VmVkDevice) -> Self {
        Self {
            owner_group_id,
            alive: RwLock::new(true),
            sync_destroy_lock: RwLock::new(()),
            pipeline_dep_lock: RwLock::new(()),
            dev: Mutex::new(dev),
        }
    }

    fn destroy(&self, status_block: Option<StatusBlockRef<'_>>) {
        let mut alive = self.alive.write();
        if !*alive {
            return;
        }
        *alive = false;
        let _sync_guard = self.sync_destroy_lock.write();
        let _pipe_guard = self.pipeline_dep_lock.write();
        self.dev.lock().destroy(status_block);
    }
}

/// Sentinel `context_id` sent by `helios-guest-agent` with `OP_CTRL_DESTROY_CONTEXT` when a
/// brokered client disconnects (even after SIGKILL/crash) to reclaim all devices on `queue_id`.
pub const RECLAIM_QUEUE_CONTEXT_ID: u64 = u64::MAX;

/// Per-VM session state wrapping auth, multi-device Vulkan map (C1), and unified CUDA dispatcher.
///
/// Uses fine-grained interior mutability (`RwLock<HashMap<_, Arc<OwnedVmDevice>>>` + lock-free
/// `AtomicBool` shutdown flag) so concurrent queues never deadlock or block the SHM heartbeat.
pub struct VmSession {
    vm_id: String,
    services: Arc<HostServices>,
    authenticated: AtomicBool,
    /// True ONLY for hypervisor-bound per-VM `ivshmem-plain` / registered `AF_VSOCK` sessions,
    /// strictly false on TCP/TLS or unregistered stream listeners (REAL-VM BUG #1).
    shm_hypervisor_bound: AtomicBool,
    next_context_id: AtomicU64,
    next_owner_group: AtomicU64,
    /// Maps `queue_id -> owner_group_id`. Queues that authenticate with the same unguessable
    /// client `jti` join the same `owner_group_id` so multi-queue clients (e.g. Windows exclusive
    /// BAR2 leasing 12 queues) can stripe commands across all of their own queues while remaining
    /// strictly isolated from other guest processes. Unregistered queues default to `queue_id as u64`.
    queue_groups: RwLock<HashMap<u16, u64>>,
    shm_jti_groups: Mutex<HashMap<String, u64>>,
    shm_attachment: Option<(ShmRegion, u64, u64)>,
    /// Keyed by `(device_context_id, device_slot)` so concurrent guest processes (each starting
    /// at `device_slot = 1`) and multiple `VkDevice`s per instance never overwrite each other.
    devices: RwLock<HashMap<(u64, u8), Arc<OwnedVmDevice>>>,
    active_device_key: Mutex<Option<(u64, u8)>>,
    wsi_pool: Arc<Mutex<WsiSyncSlotPool>>,
    cuda: CudaSessionDispatcher,
    shutdown_requested: Arc<AtomicBool>,
    detached: AtomicBool,
}

impl VmSession {
    pub fn new(
        vm_id: impl Into<String>,
        services: Arc<HostServices>,
        shm_attachment: Option<(ShmRegion, u64, u64)>,
    ) -> Self {
        let vm_id = vm_id.into();
        let snap = services.vram_ledger.attach_session(
            vm_id.clone(),
            services.cfg.vram_soft_limit_bytes,
            services.cfg.vram_hard_limit_bytes,
        );
        services.scheduler.attach_session(vm_id.clone(), 1);
        if let Some((ref reg, _, _)) = shm_attachment {
            mirror_snapshot(reg.status_block(), &snap);
        }
        let assigned_gpu = {
            let g = services.vk_instance.select_gpu(services.cfg.gpu_index);
            Some((g.gpu_index, g.device_uuid))
        };
        let cuda = CudaSessionDispatcher::with_assigned_gpu(
            vm_id.clone(),
            Arc::clone(&services.vram_ledger),
            assigned_gpu,
        );
        Self {
            vm_id,
            services,
            authenticated: AtomicBool::new(false),
            shm_hypervisor_bound: AtomicBool::new(false),
            next_context_id: AtomicU64::new(1),
            next_owner_group: AtomicU64::new(1u64 << 32),
            queue_groups: RwLock::new(HashMap::new()),
            shm_jti_groups: Mutex::new(HashMap::new()),
            shm_attachment,
            devices: RwLock::new(HashMap::new()),
            active_device_key: Mutex::new(None),
            wsi_pool: Arc::new(Mutex::new(WsiSyncSlotPool::default())),
            cuda,
            shutdown_requested: Arc::new(AtomicBool::new(false)),
            detached: AtomicBool::new(false),
        }
    }

    /// Marks this session as backed by a hypervisor-bound per-VM `ivshmem-plain` region.
    pub fn set_shm_hypervisor_bound(&self, bound: bool) {
        self.shm_hypervisor_bound.store(bound, Ordering::Release);
    }

    pub fn vm_id(&self) -> &str {
        &self.vm_id
    }

    pub fn is_authenticated(&self) -> bool {
        self.authenticated.load(Ordering::Acquire)
    }

    pub fn shutdown_requested(&self) -> bool {
        self.shutdown_requested.load(Ordering::Acquire)
    }

    pub fn shutdown_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shutdown_requested)
    }

    pub fn device_count(&self) -> usize {
        self.devices.read().len()
    }

    #[inline]
    fn owner_group_for_queue(&self, queue_id: u16) -> u64 {
        self.queue_groups
            .read()
            .get(&queue_id)
            .copied()
            .unwrap_or(queue_id as u64)
    }

    fn reclaim_owner_group(&self, owner_group_id: u64, status_block: Option<StatusBlockRef<'_>>) {
        let removed: Vec<((u64, u8), Arc<OwnedVmDevice>)> = {
            let mut devs = self.devices.write();
            let stale_keys: Vec<(u64, u8)> = devs
                .iter()
                .filter_map(|(&k, o)| (o.owner_group_id == owner_group_id).then_some(k))
                .collect();
            let mut out = Vec::with_capacity(stale_keys.len());
            for k in stale_keys {
                if let Some(owned) = devs.remove(&k) {
                    out.push((k, owned));
                }
            }
            let mut active = self.active_device_key.lock();
            if active.is_some_and(|ak| !devs.contains_key(&ak)) {
                *active = devs.keys().next().copied();
            }
            out
        };
        for (k, owned) in removed {
            log::debug!(
                "reclaiming orphaned VkDevice key={k:?} for group {owner_group_id} on vm {}",
                self.vm_id
            );
            owned.destroy(status_block);
        }
        self.cuda.reclaim_for_group(owner_group_id, status_block);
    }

    /// Binds `queue_id` to the client ownership group for `jti` on hypervisor-bound SHM sessions.
    /// If `queue_id` previously belonged to a DIFFERENT client group (e.g. a crashed process),
    /// reclaims that stale group's devices and detaches all of its stale queue mappings first.
    fn bind_queue_to_auth_jti(
        &self,
        queue_id: u16,
        jti: &str,
        status_block: Option<StatusBlockRef<'_>>,
    ) {
        let new_group = if jti.is_empty() {
            self.next_owner_group.fetch_add(1, Ordering::Relaxed)
        } else {
            let mut jtis = self.shm_jti_groups.lock();
            if let Some(&existing) = jtis.get(jti) {
                existing
            } else {
                let g = self.next_owner_group.fetch_add(1, Ordering::Relaxed);
                jtis.insert(jti.to_owned(), g);
                g
            }
        };

        let stale_group = {
            let mut groups = self.queue_groups.write();
            let prev = groups.get(&queue_id).copied();
            if let Some(old_group) = prev {
                if old_group != new_group {
                    groups.retain(|_, &mut g| g != old_group);
                    groups.insert(queue_id, new_group);
                    Some(old_group)
                } else {
                    None
                }
            } else {
                groups.insert(queue_id, new_group);
                Some(queue_id as u64)
            }
        };

        if let Some(old_group) = stale_group {
            {
                let mut jtis = self.shm_jti_groups.lock();
                jtis.retain(|_, &mut g| g != old_group);
            }
            self.reclaim_owner_group(old_group, status_block);
        }
    }

    pub fn reclaim_devices_for_queue(
        &self,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) {
        let group = {
            let mut groups = self.queue_groups.write();
            let g = groups.get(&queue_id).copied().unwrap_or(queue_id as u64);
            groups.retain(|_, &mut mapped| mapped != g);
            g
        };
        {
            let mut jtis = self.shm_jti_groups.lock();
            jtis.retain(|_, &mut mapped| mapped != group);
        }
        self.reclaim_owner_group(group, status_block);
    }

    fn resolve_target_key(
        &self,
        context_id: u64,
        queue_id: u16,
    ) -> Option<((u64, u8), Arc<OwnedVmDevice>)> {
        let owner_group = self.owner_group_for_queue(queue_id);
        let devs = self.devices.read();
        if context_id != 0 {
            let slot_hint = (context_id & 0xFF) as u8;
            // 1. Canonical `(inst_ctx << 8) | dev_slot` fast path (O(1) exact match).
            if slot_hint != 0 {
                let exact = (context_id, slot_hint);
                if let Some(owned) = devs.get(&exact) {
                    if owned.owner_group_id == owner_group {
                        return Some((exact, Arc::clone(owned)));
                    }
                    return None;
                }
            }
            // 2. Plain `inst_ctx` match (e.g. callers passing unshifted `context_id`).
            if let Some((&k, owned)) = devs
                .iter()
                .find(|(&(ctx, _), o)| ctx == context_id && o.owner_group_id == owner_group)
            {
                return Some((k, Arc::clone(owned)));
            }
            // 3. Legacy `(0, slot_hint)` match for single-context callers passing raw `device_slot`.
            if slot_hint != 0 && (context_id >> 8) == 0 {
                let legacy = (0, slot_hint);
                if let Some(owned) = devs.get(&legacy) {
                    if owned.owner_group_id == owner_group {
                        return Some((legacy, Arc::clone(owned)));
                    }
                }
            }
            return None;
        }
        // When `context_id == 0`, NEVER fall back to a device owned by a different client group!
        if let Some(k) = *self.active_device_key.lock() {
            if let Some(owned) = devs.get(&k) {
                if owned.owner_group_id == owner_group {
                    return Some((k, Arc::clone(owned)));
                }
            }
        }
        devs.iter()
            .find(|(_, o)| o.owner_group_id == owner_group)
            .map(|(&k, o)| (k, Arc::clone(o)))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn handle_packet(
        &self,
        opcode: u16,
        flags: u16,
        seq_id: u64,
        queue_id: u16,
        payload: &[u8],
        bulk_data: Option<&[u8]>,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        self.handle_packet_with_drr(
            opcode,
            flags,
            seq_id,
            queue_id,
            0,
            payload,
            bulk_data,
            status_block,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn handle_packet_with_drr(
        &self,
        opcode: u16,
        flags: u16,
        seq_id: u64,
        queue_id: u16,
        context_id: u64,
        payload: &[u8],
        bulk_data: Option<&[u8]>,
        status_block: Option<StatusBlockRef<'_>>,
        pre_admitted_drr_ns: Option<u64>,
    ) -> DispatchOutcome {
        let wants_reply = (flags & FLAG_SYNC_REPLY) != 0;
        let mut r = BinReader::new(payload);

        // Pre-auth gate: only AUTH_HELLO and PING allowed prior to auth when auth_secret is set.
        if !self.authenticated.load(Ordering::Acquire)
            && self.services.auth.requires_auth()
            && opcode != op::OP_CTRL_AUTH_HELLO
            && opcode != op::OP_CTRL_PING
        {
            return DispatchOutcome {
                reply: Some((
                    FLAG_ERROR,
                    encode_error(
                        -3,
                        HeliosErrorCode::AuthRejected,
                        "unauthenticated packet rejected",
                    ),
                )),
                async_event: None,
            };
        }

        // Unified CUDA Driver API proxy (`0x0A00..=0x0AFF`) sharing `HeliosVramLedger`!
        if (op::OP_CUDA_RANGE_START..=op::OP_CUDA_RANGE_END).contains(&opcode) {
            let owner_group = self.owner_group_for_queue(queue_id);
            let out = self.cuda.dispatch(opcode, owner_group, payload, status_block);
            let async_event = out
                .pressure_event
                .map(|pe| (op::OP_EVT_VRAM_PRESSURE, bytemuck::bytes_of(&pe).to_vec()));
            return DispatchOutcome {
                reply: Some((0, out.reply_payload)),
                async_event,
            };
        }

        match opcode {
            op::OP_CTRL_AUTH_HELLO => {
                let Ok(req) = AuthHelloReq::decode(&mut r) else {
                    return error_outcome(-3, HeliosErrorCode::MalformedPayload, "bad AuthHello");
                };
                let auth_res = if self.shm_hypervisor_bound.load(Ordering::Acquire) {
                    self.services.auth.verify_hello_hypervisor_bound(&req)
                } else {
                    self.services.auth.verify_hello(&req)
                };
                match auth_res {
                    Ok(()) => {
                        self.authenticated.store(true, Ordering::Release);
                        // Bind this SHM queue to the client's `jti` ownership group so all queues
                        // belonging to the same process share its VkDevices & CUDA contexts while
                        // reclaiming any orphaned resources from a previous process on this queue.
                        if self.shm_attachment.is_some()
                            || self.shm_hypervisor_bound.load(Ordering::Acquire)
                        {
                            self.bind_queue_to_auth_jti(queue_id, &req.jti, status_block);
                        }
                        let resp = AuthAckResp {
                            accepted: true,
                            active_features: req.requested_features & FEAT_ALL_V1,
                            error_code: HeliosErrorCode::Ok as u32,
                            message: "ok".to_owned(),
                        };
                        let mut w = BinWriter::new();
                        let _ = resp.encode(&mut w);
                        DispatchOutcome {
                            reply: Some((0, w.into_vec())),
                            async_event: None,
                        }
                    }
                    Err((code, msg)) => {
                        let resp = AuthAckResp {
                            accepted: false,
                            active_features: 0,
                            error_code: code as u32,
                            message: msg,
                        };
                        let mut w = BinWriter::new();
                        let _ = resp.encode(&mut w);
                        DispatchOutcome {
                            reply: Some((FLAG_ERROR, w.into_vec())),
                            async_event: None,
                        }
                    }
                }
            }
            op::OP_CTRL_PING => {
                if wants_reply {
                    DispatchOutcome {
                        reply: Some((0, payload.to_vec())),
                        async_event: None,
                    }
                } else {
                    DispatchOutcome {
                        reply: None,
                        async_event: None,
                    }
                }
            }
            op::OP_CTRL_CREATE_CONTEXT | op::OP_VK_CREATE_INSTANCE => {
                let _ = CreateContextReq::decode(&mut r);
                let ctx_id = self.next_context_id.fetch_add(1, Ordering::Relaxed);
                let caps = self
                    .services
                    .vk_instance
                    .select_gpu(self.services.cfg.gpu_index);
                let coherent_size = self
                    .shm_attachment
                    .as_ref()
                    .map_or(0, |(_, _, sz)| *sz);
                let coherent_ok =
                    caps.supports_external_memory_host && coherent_size >= 16 * 1024 * 1024;
                let snapshot = caps.build_guest_snapshot(
                    self.services.vk_instance.instance(),
                    self.services.cfg.vram_hard_limit_bytes,
                    coherent_size,
                    coherent_ok,
                    true,
                    self.services.cfg.sandbox_mode,
                    self.services.cfg.multi_tenant,
                );
                let resp = CreateContextResp {
                    context_id: ctx_id,
                    snapshot,
                };
                let mut w = BinWriter::new();
                let _ = resp.encode(&mut w);
                DispatchOutcome {
                    reply: Some((0, w.into_vec())),
                    async_event: None,
                }
            }
            op::OP_CTRL_DESTROY_CONTEXT | op::OP_VK_DESTROY_INSTANCE => {
                if context_id == RECLAIM_QUEUE_CONTEXT_ID {
                    self.reclaim_devices_for_queue(queue_id, status_block);
                } else {
                    // Only destroy devices owned by BOTH `context_id` AND `owner_group` so one guest
                    // process can NEVER tear down another concurrent process's VkDevice!
                    let owner_group = self.owner_group_for_queue(queue_id);
                    let to_destroy: Vec<Arc<OwnedVmDevice>> = {
                        let mut devs = self.devices.write();
                        let keys_to_remove: Vec<(u64, u8)> = devs
                            .iter()
                            .filter_map(|(&(ctx, slot), o)| {
                                let ctx_match = if context_id == 0 {
                                    ctx == 0
                                } else {
                                    ctx == context_id || (ctx >> 8) == context_id
                                };
                                (ctx_match && o.owner_group_id == owner_group)
                                    .then_some((ctx, slot))
                            })
                            .collect();
                        let mut out = Vec::with_capacity(keys_to_remove.len());
                        for k in keys_to_remove {
                            if let Some(owned) = devs.remove(&k) {
                                out.push(owned);
                            }
                        }
                        let mut active = self.active_device_key.lock();
                        if active.is_some_and(|ak| !devs.contains_key(&ak)) {
                            *active = devs.keys().next().copied();
                        }
                        out
                    };
                    for owned in to_destroy {
                        owned.destroy(status_block);
                    }
                }
                if wants_reply {
                    let mut w = BinWriter::new();
                    VkResultResp { vk_result: 0 }.encode(&mut w);
                    DispatchOutcome {
                        reply: Some((0, w.into_vec())),
                        async_event: None,
                    }
                } else {
                    DispatchOutcome {
                        reply: None,
                        async_event: None,
                    }
                }
            }
            op::OP_CTRL_SHUTDOWN => {
                // Multi-process isolation: NEVER allow an untrusted guest SHM queue to kill the
                // entire VM SHM session! Only single-client non-SHM streams may request shutdown.
                if self.shm_attachment.is_some() || self.shm_hypervisor_bound.load(Ordering::Acquire)
                {
                    log::warn!(
                        "rejecting OP_CTRL_SHUTDOWN from guest queue {queue_id} on shared VM session '{}'",
                        self.vm_id
                    );
                    return error_outcome(
                        -3,
                        HeliosErrorCode::AuthRejected,
                        "OP_CTRL_SHUTDOWN is not permitted on shared guest queues",
                    );
                }
                self.shutdown_requested.store(true, Ordering::Release);
                let drained: Vec<Arc<OwnedVmDevice>> = {
                    let mut devs = self.devices.write();
                    *self.active_device_key.lock() = None;
                    devs.drain().map(|(_, o)| o).collect()
                };
                for owned in drained {
                    owned.destroy(status_block);
                }
                self.cuda.destroy_all(status_block);
                if wants_reply {
                    let mut w = BinWriter::new();
                    VkResultResp { vk_result: 0 }.encode(&mut w);
                    DispatchOutcome {
                        reply: Some((0, w.into_vec())),
                        async_event: None,
                    }
                } else {
                    DispatchOutcome {
                        reply: None,
                        async_event: None,
                    }
                }
            }
            op::OP_VK_CREATE_DEVICE => {
                let Ok(req) = CreateDeviceReq::decode(&mut r) else {
                    return error_outcome(-3, HeliosErrorCode::MalformedPayload, "bad CreateDevice");
                };
                // C1: Reject device_slot == 0 instead of silently remapping!
                let dev_slot = req.device_handle.device_slot();
                if dev_slot == 0 {
                    return error_outcome(
                        -3,
                        HeliosErrorCode::InvalidHandle,
                        "CreateDevice device_slot must be in 1..=255",
                    );
                }
                let dev_key = (context_id, dev_slot);
                let owner_group = self.owner_group_for_queue(queue_id);
                // Ensure we do not overwrite a live device belonging to a DIFFERENT client group.
                let prev_owned = {
                    let mut devs = self.devices.write();
                    if let Some(existing) = devs.get(&dev_key) {
                        if existing.owner_group_id != owner_group {
                            return error_outcome(
                                -3,
                                HeliosErrorCode::AuthRejected,
                                "CreateDevice target key belongs to another queue",
                            );
                        }
                        devs.remove(&dev_key)
                    } else {
                        None
                    }
                };
                if let Some(prev) = prev_owned {
                    prev.destroy(status_block);
                }
                let present_ipc = PresentIpcClient::connect_optional(
                    self.services.cfg.present_sock_path.as_deref(),
                );
                match VmVkDevice::new_with_extensions(
                    self.vm_id.clone(),
                    dev_slot,
                    Arc::clone(&self.services.vk_instance),
                    self.services.cfg.gpu_index,
                    self.services.cfg.sandbox_mode,
                    self.services.cfg.multi_tenant,
                    req.request_bda,
                    &req.enabled_extensions,
                    Arc::clone(&self.services.vram_ledger),
                    Arc::clone(&self.services.scheduler),
                    Arc::clone(&self.services.spirv_cas),
                    Arc::clone(&self.services.pipeline_cas),
                    present_ipc,
                    self.shm_attachment.clone(),
                ) {
                    Ok(mut dev) => {
                        dev.set_wsi_pool(Arc::clone(&self.wsi_pool));
                        let resp = dev.create_device_response();
                        let owned = Arc::new(OwnedVmDevice::new(owner_group, dev));
                        {
                            let mut devs = self.devices.write();
                            devs.insert(dev_key, owned);
                            *self.active_device_key.lock() = Some(dev_key);
                        }
                        let mut w = BinWriter::new();
                        let _ = resp.encode(&mut w);
                        DispatchOutcome {
                            reply: Some((0, w.into_vec())),
                            async_event: None,
                        }
                    }
                    Err(e) => error_outcome(
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("vkCreateDevice failed: {e:?}"),
                    ),
                }
            }
            op::OP_VK_DESTROY_DEVICE => {
                let Some((key, owned)) = self.resolve_target_key(context_id, queue_id) else {
                    return if wants_reply {
                        let mut w = BinWriter::new();
                        VkResultResp { vk_result: 0 }.encode(&mut w);
                        DispatchOutcome {
                            reply: Some((0, w.into_vec())),
                            async_event: None,
                        }
                    } else {
                        DispatchOutcome::none()
                    };
                };
                {
                    let mut devs = self.devices.write();
                    devs.remove(&key);
                    let mut active = self.active_device_key.lock();
                    if *active == Some(key) {
                        *active = devs.keys().next().copied();
                    }
                }
                owned.destroy(status_block);
                if wants_reply {
                    let mut w = BinWriter::new();
                    VkResultResp { vk_result: 0 }.encode(&mut w);
                    DispatchOutcome {
                        reply: Some((0, w.into_vec())),
                        async_event: None,
                    }
                } else {
                    DispatchOutcome::none()
                }
            }
            _ => {
                let Some((_key, owned)) = self.resolve_target_key(context_id, queue_id) else {
                    if wants_reply {
                        return error_outcome(
                            -3,
                            HeliosErrorCode::InvalidHandle,
                            "no active VkDevice for session",
                        );
                    }
                    return DispatchOutcome {
                        reply: None,
                        async_event: None,
                    };
                };
                let alive = owned.alive.read();
                if !*alive {
                    return if wants_reply {
                        error_outcome(
                            -3,
                            HeliosErrorCode::InvalidHandle,
                            "VkDevice already destroyed",
                        )
                    } else {
                        DispatchOutcome::none()
                    };
                }
                match opcode {
                    op::OP_VK_WAIT_FOR_FENCES
                    | op::OP_VK_WAIT_SEMAPHORES
                    | op::OP_VK_QUEUE_WAIT_IDLE
                    | op::OP_VK_DEVICE_WAIT_IDLE => {
                        let _sync_rd = owned.sync_destroy_lock.read();
                        VmVkDevice::dispatch_with_mutex(
                            &owned.dev,
                            opcode,
                            flags,
                            seq_id,
                            queue_id,
                            payload,
                            bulk_data,
                            status_block,
                            pre_admitted_drr_ns,
                        )
                    }
                    op::OP_VK_DESTROY_FENCE | op::OP_VK_DESTROY_SEMAPHORE => {
                        let _sync_wr = owned.sync_destroy_lock.write();
                        VmVkDevice::dispatch_with_mutex(
                            &owned.dev,
                            opcode,
                            flags,
                            seq_id,
                            queue_id,
                            payload,
                            bulk_data,
                            status_block,
                            pre_admitted_drr_ns,
                        )
                    }
                    op::OP_VK_CREATE_GRAPHICS_PIPELINES | op::OP_VK_CREATE_COMPUTE_PIPELINES => {
                        let _pipe_rd = owned.pipeline_dep_lock.read();
                        VmVkDevice::dispatch_with_mutex(
                            &owned.dev,
                            opcode,
                            flags,
                            seq_id,
                            queue_id,
                            payload,
                            bulk_data,
                            status_block,
                            pre_admitted_drr_ns,
                        )
                    }
                    op::OP_VK_DESTROY_SHADER_MODULE
                    | op::OP_VK_DESTROY_PIPELINE_LAYOUT
                    | op::OP_VK_DESTROY_RENDER_PASS
                    | op::OP_VK_DESTROY_PIPELINE_CACHE => {
                        let _pipe_wr = owned.pipeline_dep_lock.write();
                        VmVkDevice::dispatch_with_mutex(
                            &owned.dev,
                            opcode,
                            flags,
                            seq_id,
                            queue_id,
                            payload,
                            bulk_data,
                            status_block,
                            pre_admitted_drr_ns,
                        )
                    }
                    _ => VmVkDevice::dispatch_with_mutex(
                        &owned.dev,
                        opcode,
                        flags,
                        seq_id,
                        queue_id,
                        payload,
                        bulk_data,
                        status_block,
                        pre_admitted_drr_ns,
                    ),
                }
            }
        }
    }

    pub fn teardown(&self, status_block: Option<StatusBlockRef<'_>>) {
        let drained: Vec<Arc<OwnedVmDevice>> = {
            let mut devs = self.devices.write();
            *self.active_device_key.lock() = None;
            devs.drain().map(|(_, o)| o).collect()
        };
        for owned in drained {
            owned.destroy(status_block);
        }
        self.cuda.destroy_all(status_block);
        if !self.detached.swap(true, Ordering::AcqRel) {
            self.services.vram_ledger.detach_session(&self.vm_id);
            self.services.scheduler.detach_session(&self.vm_id);
        }
    }
}

impl Drop for VmSession {
    fn drop(&mut self) {
        self.teardown(None);
    }
}

fn encode_error(vk_result: i32, code: HeliosErrorCode, msg: impl Into<String>) -> Vec<u8> {
    let mut w = BinWriter::new();
    let _ = ErrorReplyPayload {
        vk_result,
        helios_err: code as u32,
        message: msg.into(),
    }
    .encode(&mut w);
    w.into_vec()
}

fn error_outcome(vk_result: i32, code: HeliosErrorCode, msg: impl Into<String>) -> DispatchOutcome {
    DispatchOutcome {
        reply: Some((FLAG_ERROR, encode_error(vk_result, code, msg))),
        async_event: None,
    }
}

// ---------------------------------------------------------------------------
// SHM Multi-Queue Session Runner (Supports `OP_CTRL_WAIT_QUEUE_SEQ`!)
// ---------------------------------------------------------------------------

/// Runs a `ShmHostSession` across `1..N` queue worker threads until `stop` is signaled or
/// `OP_CTRL_SHUTDOWN` is received.
pub fn run_shm_session(
    mut shm_host: ShmHostSession,
    vm_id: String,
    services: Arc<HostServices>,
    stop: Arc<AtomicBool>,
) -> Result<(), String> {
    let region = shm_host.region().clone();
    let geom = shm_host.geometry().clone();
    let shm_attachment = shm_host
        .coherent_heap_raw()
        .map(|(_, off, len)| (region.clone(), off, len as u64));

    let vm_sess = VmSession::new(
        vm_id.clone(),
        Arc::clone(&services),
        shm_attachment,
    );
    vm_sess.set_shm_hypervisor_bound(true);
    let session = Arc::new(vm_sess);
    let shutdown_flag = session.shutdown_flag();

    // Wait for guest handshake (or stop signal).
    while !stop.load(Ordering::Acquire) {
        if shm_host.poll_guest_handshake().is_some() {
            break;
        }
        thread::sleep(Duration::from_micros(200));
    }
    if stop.load(Ordering::Acquire) {
        shm_host.mark_shutdown();
        session.teardown(Some(region.status_block()));
        return Ok(());
    }

    // Spawn 1 worker thread per queue pair.
    let mut handles = Vec::with_capacity(geom.queue_count as usize);
    for qid in 0..geom.queue_count {
        let ch = shm_host
            .take_queue_channel(qid, None)
            .map_err(|e| format!("failed to claim host queue {qid}: {e}"))?;
        let sess = Arc::clone(&session);
        let svc = Arc::clone(&services);
        let id = vm_id.clone();
        let reg = region.clone();
        let stop_flag = Arc::clone(&stop);
        let q_table_off = geom.queue_table_offset;
        let q_count = geom.queue_count;
        handles.push(thread::spawn(move || {
            run_shm_queue_worker(ch, sess, svc, id, reg, q_table_off, q_count, stop_flag);
        }));
    }

    // Heartbeat loop (refreshes `HostStatusBlock.host_heartbeat_ns` every 50 ms).
    // Lock-free: NEVER touches any session or device mutex so heavy GPU waits cannot stall heartbeat!
    while !stop.load(Ordering::Acquire) {
        region
            .status_block()
            .host_heartbeat_ns()
            .store(monotonic_ns(), Ordering::Release);
        if shutdown_flag.load(Ordering::Acquire) {
            stop.store(true, Ordering::Release);
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }

    shm_host.mark_shutdown();
    for h in handles {
        let _ = h.join();
    }
    session.teardown(Some(region.status_block()));
    Ok(())
}

fn read_queue_consumed_seq(region: &ShmRegion, queue_table_offset: u64, target_q: u16) -> u64 {
    let off = queue_table_offset as usize + (target_q as usize) * QUEUE_PAIR_CONTROL_STRIDE as usize;
    // SAFETY: `target_q < q_count` verified by caller; project ONLY the `AtomicU64` field via
    // `addr_of!` without ever forming `&QueuePairControl` over concurrent SHM (C5).
    unsafe {
        let ctrl_ptr = region.base_ptr().add(off).cast::<QueuePairControl>();
        (*core::ptr::addr_of!((*ctrl_ptr).consumed_cmd_seq)).load(Ordering::Acquire)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_shm_queue_worker(
    mut ch: HostQueueChannel,
    session: Arc<VmSession>,
    services: Arc<HostServices>,
    vm_id: String,
    region: ShmRegion,
    queue_table_offset: u64,
    queue_count: u32,
    stop: Arc<AtomicBool>,
) {
    let mut payload_buf = Vec::with_capacity(4096);
    let mut bulk_buf = Vec::new();
    let mut g2h_assembled: Vec<u8> = Vec::new();
    let qid = ch.queue_id as u16;
    let max_inline_reply_payload = (ch.comp_tx.max_inline_packet_bytes() as usize)
        .saturating_sub(helios_shm::HeliosPacketHeader::SIZE);

    while !stop.load(Ordering::Acquire) {
        let hdr = match ch
            .cmd_rx
            .pop_blocking(&mut payload_buf, Some(Duration::from_millis(20)))
        {
            Ok(Some(h)) => h,
            Ok(None) => continue,
            Err(e) => {
                g2h_assembled.clear();
                if queue_count <= 1 {
                    log::warn!("SHM queue {qid} read fault: {e}");
                    region.status_block().set_device_lost();
                    break;
                }
                log::warn!(
                    "SHM queue {qid} read fault (isolated to queue {qid}; reclaiming & resyncing): {e}"
                );
                session.reclaim_devices_for_queue(qid, Some(region.status_block()));
                ch.cmd_rx.resync_drop_pending();
                if let Some(ref mut bulk_rx) = ch.bulk_rx {
                    bulk_rx.resync_drop_pending();
                }
                thread::sleep(Duration::from_millis(20));
                continue;
            }
        };

        // `RingConsumer::pop_blocking` stores `[0..32]` header + `[32..32 + payload_len]` payload.
        let payload_start = helios_shm::HeliosPacketHeader::SIZE;
        let payload_end = payload_start + hdr.payload_len as usize;
        let pkt_payload = &payload_buf[payload_start..payload_end];

        // Cross-queue causal dependency barrier (`OP_CTRL_WAIT_QUEUE_SEQ`, 16-byte payload).
        // Reject self-wait (`target_queue == qid`) to prevent self-deadlock, decode via
        // `pod_read_unaligned`, and use adaptive spin -> yield -> short sleep instead of 5s busy-spin.
        if hdr.opcode == op::OP_CTRL_WAIT_QUEUE_SEQ {
            if pkt_payload.len() == core::mem::size_of::<WaitQueueSeqPayload>() {
                let wait_req: WaitQueueSeqPayload = bytemuck::pod_read_unaligned(pkt_payload);
                if wait_req.target_queue == qid {
                    log::warn!(
                        "SHM queue {qid} ignoring self-referential OP_CTRL_WAIT_QUEUE_SEQ"
                    );
                } else if (wait_req.target_queue as u32) < queue_count {
                    let deadline = Instant::now() + Duration::from_secs(5);
                    let mut iters = 0u32;
                    while read_queue_consumed_seq(&region, queue_table_offset, wait_req.target_queue)
                        < wait_req.target_seq
                        && !stop.load(Ordering::Acquire)
                        && Instant::now() < deadline
                    {
                        if iters < 64 {
                            core::hint::spin_loop();
                        } else if iters < 96 {
                            thread::yield_now();
                        } else {
                            thread::sleep(Duration::from_micros(100));
                        }
                        iters = iters.saturating_add(1);
                    }
                }
            }
            ch.cmd_rx.publish_consumed_seq(hdr.seq_id);
            continue;
        }

        // Canonical C2 Bulk Arena contract (G2H): when `FLAG_BULK_REF` is set, the ring packet
        // payload is strictly the 16-byte `BulkArenaRef` and the FULL serialized RPC payload
        // resides in the G2H Bulk Arena (copied out once for TOCTOU safety).
        let eff_payload: &[u8] = if (hdr.flags & FLAG_BULK_REF) != 0 {
            let Ok(bref) = decode_bulk_ref(pkt_payload) else {
                log::warn!("SHM queue {qid} invalid FLAG_BULK_REF packet length");
                ch.cmd_rx.publish_consumed_seq(hdr.seq_id);
                continue;
            };
            let Some(ref mut bulk_rx) = ch.bulk_rx else {
                ch.cmd_rx.publish_consumed_seq(hdr.seq_id);
                continue;
            };
            if let Err(e) = bulk_rx.read_copy_out(&bref, &mut bulk_buf) {
                g2h_assembled.clear();
                if queue_count <= 1 {
                    log::warn!("SHM queue {qid} forged BulkArenaRef rejected: {e}");
                    region.status_block().set_device_lost();
                    break;
                }
                log::warn!(
                    "SHM queue {qid} BulkArenaRef fault (isolated to queue {qid}; reclaiming & resyncing): {e}"
                );
                session.reclaim_devices_for_queue(qid, Some(region.status_block()));
                bulk_rx.resync_drop_pending();
                ch.cmd_rx.publish_consumed_seq(hdr.seq_id);
                continue;
            }
            bulk_buf.as_slice()
        } else {
            pkt_payload
        };

        // Symmetric Multi-Chunk G2H Reassembly (`FLAG_MORE_FRAGMENTS`): allows arbitrarily large
        // guest-to-host RPCs (e.g. >1 MiB `OP_VK_QUEUE_SUBMIT2` command streams, large SPIR-V
        // shaders, or pipeline caches) to stream over a bounded G2H bulk arena without ever failing
        // with `PacketTooLarge`!
        let max_g2h_bytes = helios_shm::layout::MAX_STREAM_PACKET_LEN as usize;
        if (hdr.flags & helios_shm::layout::FLAG_MORE_FRAGMENTS) != 0 {
            if g2h_assembled.len().saturating_add(eff_payload.len()) > max_g2h_bytes {
                log::warn!(
                    "SHM queue {qid} multi-chunk G2H packet exceeds max {max_g2h_bytes} bytes; dropping"
                );
                g2h_assembled.clear();
                ch.cmd_rx.publish_consumed_seq(hdr.seq_id);
                continue;
            }
            g2h_assembled.extend_from_slice(eff_payload);
            continue;
        }
        let final_payload: &[u8] = if g2h_assembled.is_empty() {
            eff_payload
        } else {
            if g2h_assembled.len().saturating_add(eff_payload.len()) > max_g2h_bytes {
                log::warn!(
                    "SHM queue {qid} final G2H fragment exceeds max {max_g2h_bytes} bytes; dropping"
                );
                g2h_assembled.clear();
                ch.cmd_rx.publish_consumed_seq(hdr.seq_id);
                continue;
            }
            g2h_assembled.extend_from_slice(eff_payload);
            g2h_assembled.as_slice()
        };

        // H5: Perform work-conserving DRR admission & throttle sleep outside any device lock!
        let pre_admitted_drr_ns = if hdr.opcode == op::OP_VK_QUEUE_SUBMIT2 {
            let (decision, prov) = services.scheduler.admit_submission(&vm_id);
            if let AdmitDecision::Throttle(delay) = decision {
                thread::sleep(delay);
            }
            Some(prov)
        } else {
            None
        };

        let outcome = session.handle_packet_with_drr(
            hdr.opcode,
            hdr.flags,
            hdr.seq_id,
            qid,
            hdr.context_id,
            final_payload,
            None,
            Some(region.status_block()),
            pre_admitted_drr_ns,
        );
        if !g2h_assembled.is_empty() {
            g2h_assembled.clear();
        }

        // Advance `QueuePairControl[qid].consumed_cmd_seq` with Release ordering AFTER execution!
        ch.cmd_rx.publish_consumed_seq(hdr.seq_id);

        if let Some((evt_op, evt_bytes)) = outcome.async_event {
            let _ = ch.comp_tx.push_blocking(
                evt_op,
                FLAG_ASYNC_EVENT,
                0,
                hdr.context_id,
                &evt_bytes,
                Some(Duration::from_millis(100)),
            );
        }

        if let Some((reply_flags, reply_bytes)) = outcome.reply {
            // Canonical C2 H2G Bulk Arena spillover: replies exceeding inline ring limit spill
            // into `ch.bulk_tx` and push ONLY the 16-byte `BulkArenaRef` with `FLAG_BULK_REF`.
            // Replies larger than `bulk_tx.max_slice_len()` (e.g. 1080p/4K readback frames or
            // multi-MiB blobs) stream seamlessly as `FLAG_MORE_FRAGMENTS` chunks on the same
            // `seq_id`, so arbitrary reply sizes NEVER fail with `PacketTooLarge`!
            if reply_bytes.len() > max_inline_reply_payload {
                if let Some(ref mut bulk_tx) = ch.bulk_tx {
                    let max_slice = (bulk_tx.max_slice_len() as usize).max(4096);
                    if reply_bytes.len() <= max_slice {
                        match bulk_tx.write_blocking(&reply_bytes, Some(Duration::from_secs(2))) {
                            Ok(bref) => {
                                let ref_bytes = encode_bulk_ref(&bref);
                                let _ = ch.comp_tx.push_blocking(
                                    hdr.opcode,
                                    reply_flags | FLAG_BULK_REF,
                                    hdr.seq_id,
                                    hdr.context_id,
                                    &ref_bytes,
                                    Some(Duration::from_secs(2)),
                                );
                            }
                            Err(e) => {
                                log::warn!("SHM queue {qid} H2G bulk spillover failed: {e}");
                                let err_bytes = encode_error(
                                    -1,
                                    HeliosErrorCode::InternalError,
                                    format!("H2G bulk arena write failed: {e}"),
                                );
                                let _ = ch.comp_tx.push_blocking(
                                    hdr.opcode,
                                    FLAG_ERROR,
                                    hdr.seq_id,
                                    hdr.context_id,
                                    &err_bytes,
                                    Some(Duration::from_secs(2)),
                                );
                            }
                        }
                    } else {
                        // Stream in <= 512 KiB chunks so the 1 MiB H2G bulk arena drains cleanly
                        // as the guest pops each fragment without ever deadlocking.
                        let chunk_len = (max_slice / 2).clamp(64 * 1024, 512 * 1024);
                        let total_chunks = reply_bytes.len().div_ceil(chunk_len);
                        let mut stream_err: Option<String> = None;
                        for (idx, chunk) in reply_bytes.chunks(chunk_len).enumerate() {
                            let is_last = idx + 1 == total_chunks;
                            let frag_flag = if is_last {
                                0
                            } else {
                                helios_shm::layout::FLAG_MORE_FRAGMENTS
                            };
                            match bulk_tx.write_blocking(chunk, Some(Duration::from_secs(5))) {
                                Ok(bref) => {
                                    let ref_bytes = encode_bulk_ref(&bref);
                                    if let Err(e) = ch.comp_tx.push_blocking(
                                        hdr.opcode,
                                        reply_flags | FLAG_BULK_REF | frag_flag,
                                        hdr.seq_id,
                                        hdr.context_id,
                                        &ref_bytes,
                                        Some(Duration::from_secs(5)),
                                    ) {
                                        stream_err = Some(format!("comp_tx push failed: {e}"));
                                        break;
                                    }
                                }
                                Err(e) => {
                                    stream_err = Some(format!("{e}"));
                                    break;
                                }
                            }
                        }
                        if let Some(e) = stream_err {
                            log::warn!(
                                "SHM queue {qid} H2G chunked spillover failed ({} bytes): {e}",
                                reply_bytes.len()
                            );
                            let err_bytes = encode_error(
                                -1,
                                HeliosErrorCode::InternalError,
                                format!("H2G chunked bulk write failed: {e}"),
                            );
                            let _ = ch.comp_tx.push_blocking(
                                hdr.opcode,
                                FLAG_ERROR,
                                hdr.seq_id,
                                hdr.context_id,
                                &err_bytes,
                                Some(Duration::from_secs(2)),
                            );
                        }
                    }
                } else {
                    let err_bytes = encode_error(
                        -1,
                        HeliosErrorCode::InternalError,
                        "reply exceeds inline ring capacity and no H2G bulk arena is configured",
                    );
                    let _ = ch.comp_tx.push_blocking(
                        hdr.opcode,
                        FLAG_ERROR,
                        hdr.seq_id,
                        hdr.context_id,
                        &err_bytes,
                        Some(Duration::from_secs(2)),
                    );
                }
            } else {
                let _ = ch.comp_tx.push_blocking(
                    hdr.opcode,
                    reply_flags,
                    hdr.seq_id,
                    hdr.context_id,
                    &reply_bytes,
                    Some(Duration::from_secs(2)),
                );
            }
        }

        if session.shutdown_requested() {
            stop.store(true, Ordering::Release);
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// Wire-Compatible Stream Transport (`TCP + Optional TLS 1.3` & `AF_VSOCK`)
// ---------------------------------------------------------------------------

struct StreamConnGuard(Arc<AtomicUsize>);

impl Drop for StreamConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn try_acquire_stream_slot(counter: &Arc<AtomicUsize>) -> Option<StreamConnGuard> {
    let prev = counter.fetch_add(1, Ordering::AcqRel);
    if prev >= MAX_STREAM_CONNS {
        counter.fetch_sub(1, Ordering::AcqRel);
        return None;
    }
    Some(StreamConnGuard(Arc::clone(counter)))
}

/// Runs a single stream connection (TCP, TLS 1.3 over TCP, or `AF_VSOCK`) using the identical
/// 32-byte `HeliosPacketHeader` wire framing (`helios_proto::stream`).
pub fn run_stream_connection<S: Read + Write>(
    stream: S,
    vm_id: String,
    services: Arc<HostServices>,
) {
    run_stream_connection_with_hook(stream, vm_id, services, |_| {});
}

fn run_stream_connection_with_hook<S: Read + Write>(
    stream: S,
    vm_id: String,
    services: Arc<HostServices>,
    on_authenticated: impl FnMut(&mut S),
) {
    run_stream_connection_with_trust(stream, vm_id, services, false, on_authenticated);
}

fn run_stream_connection_with_trust<S: Read + Write>(
    mut stream: S,
    vm_id: String,
    services: Arc<HostServices>,
    hypervisor_bound: bool,
    mut on_authenticated: impl FnMut(&mut S),
) {
    let requires_auth = services.auth.requires_auth();
    let sess = VmSession::new(vm_id, services, None);
    sess.set_shm_hypervisor_bound(hypervisor_bound);
    let mut payload = Vec::with_capacity(4096);
    let mut auth_hook_fired = false;

    if !requires_auth {
        on_authenticated(&mut stream);
        auth_hook_fired = true;
    }

    loop {
        let limit = if sess.is_authenticated() || !requires_auth {
            DEFAULT_POST_AUTH_LIMIT
        } else {
            DEFAULT_PRE_AUTH_LIMIT
        };
        let hdr = match read_stream_packet(&mut stream, limit, false, &mut payload) {
            Ok(h) => h,
            Err(_) => break,
        };
        let outcome = sess.handle_packet_with_drr(
            hdr.opcode,
            hdr.flags,
            hdr.seq_id,
            0,
            hdr.context_id,
            &payload,
            None,
            None,
            None,
        );
        if !auth_hook_fired && sess.is_authenticated() {
            on_authenticated(&mut stream);
            auth_hook_fired = true;
        }
        // H6: Deliver unsolicited async events (`OP_EVT_*`) over stream transports too!
        if let Some((evt_op, evt_bytes)) = outcome.async_event {
            if write_stream_packet(
                &mut stream,
                evt_op,
                FLAG_ASYNC_EVENT,
                0,
                hdr.context_id,
                &evt_bytes,
                false,
            )
            .is_err()
            {
                break;
            }
        }
        if let Some((reply_flags, reply_bytes)) = outcome.reply {
            if write_stream_packet(
                &mut stream,
                hdr.opcode,
                reply_flags,
                hdr.seq_id,
                hdr.context_id,
                &reply_bytes,
                false,
            )
            .is_err()
            {
                break;
            }
            let _ = stream.flush();
        }
        if sess.shutdown_requested() {
            break;
        }
    }
    sess.teardown(None);
}

/// Loads a `rustls::ServerConfig` (TLS 1.3 / 1.2) from PEM cert + key files.
pub fn load_tls_server_config(
    cert_path: &Path,
    key_path: &Path,
) -> Result<Arc<rustls::ServerConfig>, String> {
    let cert_file =
        std::fs::File::open(cert_path).map_err(|e| format!("open TLS cert failed: {e}"))?;
    let mut cert_reader = std::io::BufReader::new(cert_file);
    let certs: Vec<_> = rustls_pemfile::certs(&mut cert_reader)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("parse TLS certs failed: {e}"))?;

    let key_file =
        std::fs::File::open(key_path).map_err(|e| format!("open TLS key failed: {e}"))?;
    let mut key_reader = std::io::BufReader::new(key_file);
    let key = rustls_pemfile::private_key(&mut key_reader)
        .map_err(|e| format!("parse TLS key failed: {e}"))?
        .ok_or_else(|| "no private key found in TLS key PEM".to_owned())?;

    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let cfg = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| format!("TLS protocol versions error: {e}"))?
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .map_err(|e| format!("TLS single cert config error: {e}"))?;
    Ok(Arc::new(cfg))
}

/// Starts the TCP (optional TLS 1.3) listener enforcing non-loopback TLS policy (Spec 02 §8 / 05).
pub fn spawn_tcp_listener(
    bind_addr: &str,
    services: Arc<HostServices>,
    stop: Arc<AtomicBool>,
) -> Result<thread::JoinHandle<()>, String> {
    let addr: SocketAddr = bind_addr
        .parse()
        .map_err(|e| format!("invalid TCP bind address '{bind_addr}': {e}"))?;
    let is_loopback = match addr.ip() {
        IpAddr::V4(v4) => v4.is_loopback(),
        IpAddr::V6(v6) => v6.is_loopback(),
    };
    let tls_cfg = match (&services.cfg.tls_cert_path, &services.cfg.tls_key_path) {
        (Some(c), Some(k)) => Some(load_tls_server_config(c, k)?),
        _ => None,
    };
    if (!is_loopback || services.cfg.require_tls) && tls_cfg.is_none() {
        return Err(format!(
            "refusing plaintext non-loopback/TLS-required TCP listener on {bind_addr}: set HELIOS_TLS_CERT and HELIOS_TLS_KEY"
        ));
    }

    let listener = TcpListener::bind(addr).map_err(|e| format!("TCP bind {addr} failed: {e}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("TCP set_nonblocking failed: {e}"))?;

    log::info!(
        "helios-host TCP listener active on {addr} (tls={})",
        tls_cfg.is_some()
    );

    Ok(thread::spawn(move || {
        let mut conn_id = 0u64;
        while !stop.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((stream, peer)) => {
                    let Some(guard) = try_acquire_stream_slot(&services.active_stream_conns) else {
                        log::warn!("TCP connection from {peer} rejected: max concurrent limit ({MAX_STREAM_CONNS}) reached");
                        continue;
                    };
                    conn_id += 1;
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_nodelay(true);
                    // H6: Enforce 5s pre-auth read timeout on both TLS and plaintext TCP!
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    let svc = Arc::clone(&services);
                    let tls = tls_cfg.clone();
                    let vm_id = format!("tcp-{peer}-{conn_id}");
                    thread::spawn(move || {
                        let _guard = guard;
                        handle_accepted_tcp(stream, vm_id, svc, tls);
                    });
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {
                    continue;
                }
                Err(e) => {
                    log::warn!("TCP accept transient error (backing off): {e}");
                    thread::sleep(Duration::from_millis(50));
                }
            }
        }
    }))
}

fn handle_accepted_tcp(
    stream: TcpStream,
    vm_id: String,
    services: Arc<HostServices>,
    tls_cfg: Option<Arc<rustls::ServerConfig>>,
) {
    if let Some(cfg) = tls_cfg {
        let Ok(conn) = rustls::ServerConnection::new(cfg) else {
            return;
        };
        let tls_stream = rustls::StreamOwned::new(conn, stream);
        run_stream_connection_with_hook(tls_stream, vm_id, services, |s| {
            let _ = s.get_ref().set_read_timeout(None);
        });
    } else {
        // H6: Keep 5s pre-auth timeout active until authentication succeeds!
        run_stream_connection_with_hook(stream, vm_id, services, |s| {
            let _ = s.set_read_timeout(None);
        });
    }
}

/// Starts an `AF_VSOCK` listener on Linux (guest-only, rejecting `ClientKind::Viewer`).
#[cfg(target_os = "linux")]
pub fn spawn_vsock_listener(
    port: u32,
    services: Arc<HostServices>,
    stop: Arc<AtomicBool>,
) -> Result<thread::JoinHandle<()>, String> {
    use std::os::fd::{FromRawFd, OwnedFd};

    const VMADDR_CID_ANY: u32 = u32::MAX;
    // SAFETY: Standard Linux `socket(AF_VSOCK, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0)`.
    let fd = unsafe {
        libc::socket(
            libc::AF_VSOCK,
            libc::SOCK_STREAM | libc::SOCK_CLOEXEC | libc::SOCK_NONBLOCK,
            0,
        )
    };
    if fd < 0 {
        return Err(format!(
            "AF_VSOCK unavailable: {}",
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: `fd` was just created by `socket`.
    let owned = unsafe { OwnedFd::from_raw_fd(fd) };

    // SAFETY: `libc::sockaddr_vm` is a plain C POD struct where all-zero is a valid initial state.
    let mut addr: libc::sockaddr_vm = unsafe { core::mem::zeroed() };
    addr.svm_family = libc::AF_VSOCK as libc::sa_family_t;
    addr.svm_cid = VMADDR_CID_ANY;
    addr.svm_port = port;
    // SAFETY: `owned` is a valid AF_VSOCK socket and `addr` is initialized.
    let rc = unsafe {
        libc::bind(
            fd,
            (&addr as *const libc::sockaddr_vm).cast(),
            core::mem::size_of::<libc::sockaddr_vm>() as libc::socklen_t,
        )
    };
    if rc != 0 {
        return Err(format!(
            "AF_VSOCK bind port {port} failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    // SAFETY: `fd` is bound.
    if unsafe { libc::listen(fd, 64) } != 0 {
        return Err(format!(
            "AF_VSOCK listen failed: {}",
            std::io::Error::last_os_error()
        ));
    }
    log::info!("helios-host AF_VSOCK listener active on port {port}");

    Ok(thread::spawn(move || {
        use std::os::fd::AsRawFd;
        while !stop.load(Ordering::Acquire) {
            // SAFETY: `libc::sockaddr_vm` is a plain C POD struct where all-zero is valid.
            let mut peer: libc::sockaddr_vm = unsafe { core::mem::zeroed() };
            let mut peer_len = core::mem::size_of::<libc::sockaddr_vm>() as libc::socklen_t;
            // SAFETY: `owned` is a valid listening AF_VSOCK socket.
            let cfd = unsafe {
                libc::accept4(
                    owned.as_raw_fd(),
                    (&mut peer as *mut libc::sockaddr_vm).cast(),
                    &mut peer_len,
                    libc::SOCK_CLOEXEC,
                )
            };
            if cfd < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::WouldBlock {
                    thread::sleep(Duration::from_millis(10));
                    continue;
                }
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                log::warn!("AF_VSOCK accept4 transient error (backing off): {err}");
                thread::sleep(Duration::from_millis(50));
                continue;
            }
            let Some(guard) = try_acquire_stream_slot(&services.active_stream_conns) else {
                // SAFETY: `cfd` was just returned by `accept4`; close immediately when over cap.
                unsafe {
                    libc::close(cfd);
                }
                continue;
            };
            // H6: Enforce 5s pre-auth `SO_RCVTIMEO` on accepted `AF_VSOCK` socket.
            let tv = libc::timeval {
                tv_sec: 5,
                tv_usec: 0,
            };
            // SAFETY: `cfd` is a valid socket FD and `tv` is a stack `timeval`.
            unsafe {
                libc::setsockopt(
                    cfd,
                    libc::SOL_SOCKET,
                    libc::SO_RCVTIMEO,
                    (&tv as *const libc::timeval).cast(),
                    core::mem::size_of::<libc::timeval>() as libc::socklen_t,
                );
            }
            // SAFETY: `cfd` was returned by `accept4`.
            let file = unsafe { std::fs::File::from_raw_fd(cfd) };
            let svc = Arc::clone(&services);
            let registered_vm = services.vsock_cid_map.lock().get(&peer.svm_cid).cloned();
            let hypervisor_bound = registered_vm.is_some();
            let vm_id = registered_vm.unwrap_or_else(|| format!("vsock-cid-{}", peer.svm_cid));
            thread::spawn(move || {
                let _guard = guard;
                run_stream_connection_with_trust(file, vm_id, svc, hypervisor_bound, |f| {
                    let zero_tv = libc::timeval {
                        tv_sec: 0,
                        tv_usec: 0,
                    };
                    // SAFETY: Clear `SO_RCVTIMEO` once authenticated on valid FD `f`.
                    unsafe {
                        libc::setsockopt(
                            f.as_raw_fd(),
                            libc::SOL_SOCKET,
                            libc::SO_RCVTIMEO,
                            (&zero_tv as *const libc::timeval).cast(),
                            core::mem::size_of::<libc::timeval>() as libc::socklen_t,
                        );
                    }
                });
            });
        }
    }))
}

/// Hardens a `process-per-vm` sandbox worker process with `PR_SET_NO_NEW_PRIVS` on Linux.
#[cfg(target_os = "linux")]
pub fn apply_process_sandbox_hardening() {
    // SAFETY: `prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)` is a safe process-local syscall.
    let rc = unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) };
    if rc != 0 {
        log::warn!(
            "PR_SET_NO_NEW_PRIVS failed: {}",
            std::io::Error::last_os_error()
        );
    }
}

/// Initializes a new SHM file (`0600`) and returns a ready `ShmHostSession` (Unix-gated, C6).
pub fn create_shm_host_session(
    path: &Path,
    size_bytes: u64,
    queue_count: u32,
) -> Result<ShmHostSession, String> {
    #[cfg(unix)]
    {
        let region = ShmRegion::create_file(path, size_bytes)
            .map_err(|e| format!("create SHM file '{}' failed: {e}", path.display()))?;
        let cfg = ShmLayoutConfig {
            total_shm_size: size_bytes,
            queue_count: queue_count.clamp(1, helios_shm::layout::MAX_QUEUES),
            session_epoch: helios_shm::region::generate_unique_session_epoch(),
            ..ShmLayoutConfig::default()
        };
        ShmHostSession::init(region, cfg).map_err(|e| format!("ShmHostSession::init failed: {e}"))
    }
    #[cfg(not(unix))]
    {
        let _ = (path, size_bytes, queue_count);
        Err("SHM file creation is only supported on Unix hosts".to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use helios_proto::vulkan::sign_auth_ticket;

    #[test]
    fn auth_manager_rejects_viewer_replayed_jti_and_bad_hmac() {
        let secret = b"helios-test-secret";
        let auth = AuthManager::new(Some(secret.to_vec()));
        let exp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs()
            + 300;
        let ticket = sign_auth_ticket(secret, "vm-1", "jti-unique-1", exp);

        // Viewer client MUST be strictly rejected even with a valid HMAC!
        let viewer_req = AuthHelloReq {
            client_kind: ClientKind::Viewer,
            protocol_version: HELIOS_PROTO_VERSION,
            vm_id: "vm-1".to_owned(),
            jti: "jti-unique-1".to_owned(),
            expires_unix_s: exp,
            ticket_hmac_hex: ticket.clone(),
            requested_features: FEAT_ALL_V1,
        };
        assert_eq!(
            auth.verify_hello(&viewer_req).unwrap_err().0,
            HeliosErrorCode::ViewerClientRejected
        );

        // Valid GpuGuest accepted once, then replay rejected!
        let guest_req = AuthHelloReq {
            client_kind: ClientKind::GpuGuest,
            ..viewer_req
        };
        assert!(auth.verify_hello(&guest_req).is_ok());
        assert_eq!(
            auth.verify_hello(&guest_req).unwrap_err().0,
            HeliosErrorCode::AuthRejected
        );

        // Tampered HMAC rejected!
        let bad_req = AuthHelloReq {
            jti: "jti-unique-2".to_owned(),
            ticket_hmac_hex: "00".repeat(32),
            ..guest_req
        };
        assert_eq!(
            auth.verify_hello(&bad_req).unwrap_err().0,
            HeliosErrorCode::AuthRejected
        );
    }

    #[test]
    fn tcp_listener_refuses_non_loopback_without_tls() {
        let services = HostServices::new(HostConfig {
            cache_root: None,
            present_sock_path: None,
            ..HostConfig::default()
        })
        .expect("HostServices init");
        let stop = Arc::new(AtomicBool::new(false));
        let err = spawn_tcp_listener("0.0.0.0:19456", services, stop).unwrap_err();
        assert!(err.contains("refusing plaintext non-loopback"));
    }

    #[test]
    fn hypervisor_bound_shm_auth_accepts_guest_without_secret_but_rejects_viewer_and_tcp_requires_hmac() {
        let services = HostServices::new(HostConfig {
            auth_secret: Some(b"host-only-tokenkey".to_vec()),
            cache_root: None,
            present_sock_path: None,
            ..HostConfig::default()
        })
        .expect("HostServices init");

        let encode_hello = |kind: ClientKind| {
            let mut w = BinWriter::new();
            AuthHelloReq {
                client_kind: kind,
                protocol_version: HELIOS_PROTO_VERSION,
                vm_id: "vm-guest".to_owned(),
                jti: String::new(),
                expires_unix_s: 0,
                ticket_hmac_hex: String::new(),
                requested_features: FEAT_ALL_V1,
            }
            .encode(&mut w)
            .unwrap();
            w.into_vec()
        };

        // 1. Hypervisor-bound SHM session: rejects Viewer, accepts GpuGuest without TOKENKEY!
        let shm_sess = VmSession::new("vm-shm", Arc::clone(&services), None);
        shm_sess.set_shm_hypervisor_bound(true);

        let viewer_out = shm_sess.handle_packet(
            op::OP_CTRL_AUTH_HELLO,
            FLAG_SYNC_REPLY,
            1,
            0,
            &encode_hello(ClientKind::Viewer),
            None,
            None,
        );
        let (vflags, vbytes) = viewer_out.reply.unwrap();
        assert_ne!(vflags & FLAG_ERROR, 0);
        let vack = AuthAckResp::decode(&mut BinReader::new(&vbytes)).unwrap();
        assert!(!vack.accepted);
        assert_eq!(vack.error_code, HeliosErrorCode::ViewerClientRejected as u32);
        assert!(!shm_sess.is_authenticated());

        let guest_out = shm_sess.handle_packet(
            op::OP_CTRL_AUTH_HELLO,
            FLAG_SYNC_REPLY,
            2,
            0,
            &encode_hello(ClientKind::GpuGuest),
            None,
            None,
        );
        let (gflags, gbytes) = guest_out.reply.unwrap();
        assert_eq!(gflags & FLAG_ERROR, 0);
        let gack = AuthAckResp::decode(&mut BinReader::new(&gbytes)).unwrap();
        assert!(gack.accepted);
        assert!(shm_sess.is_authenticated());

        // 2. Non-SHM stream session (TCP/TLS/AF_VSOCK): STILL strictly rejects missing HMAC!
        let tcp_sess = VmSession::new("vm-tcp", Arc::clone(&services), None);
        let tcp_out = tcp_sess.handle_packet(
            op::OP_CTRL_AUTH_HELLO,
            FLAG_SYNC_REPLY,
            1,
            0,
            &encode_hello(ClientKind::GpuGuest),
            None,
            None,
        );
        let (tflags, tbytes) = tcp_out.reply.unwrap();
        assert_ne!(tflags & FLAG_ERROR, 0);
        let tack = AuthAckResp::decode(&mut BinReader::new(&tbytes)).unwrap();
        assert!(!tack.accepted);
        assert_eq!(tack.error_code, HeliosErrorCode::AuthRejected as u32);
        assert!(!tcp_sess.is_authenticated());
    }

    #[test]
    fn multi_context_devices_do_not_clobber_each_other() {
        let services = HostServices::new(HostConfig {
            present_sock_path: None,
            ..HostConfig::default()
        })
        .expect("HostServices init");
        let sess = VmSession::new("vm-multi-app", Arc::clone(&services), None);
        sess.set_shm_hypervisor_bound(true);

        // Two independent guest processes both allocate `device_slot = 1` under distinct contexts.
        let mut w_ctx = BinWriter::new();
        CreateContextReq {
            app_name: "app1".to_owned(),
            api_version: ash::vk::API_VERSION_1_3,
        }
        .encode(&mut w_ctx)
        .unwrap();
        let (_, r1) = sess
            .handle_packet(op::OP_CTRL_CREATE_CONTEXT, FLAG_SYNC_REPLY, 1, 0, w_ctx.as_slice(), None, None)
            .reply
            .unwrap();
        let ctx1 = CreateContextResp::decode(&mut BinReader::new(&r1)).unwrap().context_id;
        let (_, r2) = sess
            .handle_packet(op::OP_CTRL_CREATE_CONTEXT, FLAG_SYNC_REPLY, 2, 0, w_ctx.as_slice(), None, None)
            .reply
            .unwrap();
        let ctx2 = CreateContextResp::decode(&mut BinReader::new(&r2)).unwrap().context_id;
        assert_ne!(ctx1, ctx2);

        let dev1_ctx = (ctx1 << 8) | 1;
        let dev2_ctx = (ctx2 << 8) | 1;
        let dev_handle = helios_proto::handle::HeliosHandle::pack(
            helios_proto::handle::HandleType::Device,
            1,
            1,
            0,
        );
        let mut w_dev = BinWriter::new();
        CreateDeviceReq {
            device_handle: dev_handle,
            physical_device_index: 0,
            enabled_extensions: Vec::new(),
            queue_families: vec![(0, 1)],
            request_bda: false,
        }
        .encode(&mut w_dev)
        .unwrap();

        let (f1, _) = sess
            .handle_packet_with_drr(
                op::OP_VK_CREATE_DEVICE,
                FLAG_SYNC_REPLY,
                3,
                0,
                dev1_ctx,
                w_dev.as_slice(),
                None,
                None,
                None,
            )
            .reply
            .unwrap();
        assert_eq!(f1 & FLAG_ERROR, 0);

        let (f2, _) = sess
            .handle_packet_with_drr(
                op::OP_VK_CREATE_DEVICE,
                FLAG_SYNC_REPLY,
                4,
                1,
                dev2_ctx,
                w_dev.as_slice(),
                None,
                None,
                None,
            )
            .reply
            .unwrap();
        assert_eq!(f2 & FLAG_ERROR, 0);
        assert_eq!(sess.device_count(), 2);

        // Cross-queue isolation: queue 0 CANNOT access or destroy queue 1's device, and
        // OP_CTRL_SHUTDOWN from a shared guest queue MUST be rejected!
        assert!(sess.resolve_target_key(dev2_ctx, 0).is_none());
        assert!(sess.resolve_target_key(dev1_ctx, 1).is_none());
        let (sf, _) = sess
            .handle_packet_with_drr(
                op::OP_CTRL_SHUTDOWN,
                FLAG_SYNC_REPLY,
                5,
                0,
                0,
                &[],
                None,
                None,
                None,
            )
            .reply
            .unwrap();
        assert_ne!(sf & FLAG_ERROR, 0);
        assert!(!sess.shutdown_requested());
        assert_eq!(sess.device_count(), 2);

        // Queue 0 attempting to destroy ctx2 MUST leave queue 1's VkDevice intact!
        let _ = sess.handle_packet_with_drr(
            op::OP_CTRL_DESTROY_CONTEXT,
            0,
            6,
            0,
            ctx2,
            &[],
            None,
            None,
            None,
        );
        assert_eq!(sess.device_count(), 2);

        // Destroying context 1 on its owning queue (0) MUST leave context 2's VkDevice intact!
        let _ = sess.handle_packet_with_drr(
            op::OP_CTRL_DESTROY_CONTEXT,
            0,
            7,
            0,
            ctx1,
            &[],
            None,
            None,
            None,
        );
        assert_eq!(sess.device_count(), 1);
        assert!(sess.resolve_target_key(dev1_ctx, 0).is_none());
        assert_eq!(
            sess.resolve_target_key(dev2_ctx, 1).map(|(k, _)| k),
            Some((dev2_ctx, 1))
        );
    }

    #[test]
    fn multi_queue_client_shares_device_across_authenticated_queues_while_isolating_peers() {
        let Ok(services) = HostServices::new(HostConfig::default()) else {
            return;
        };
        let sess = VmSession::new("vm-multi-q", services, None);
        sess.set_shm_hypervisor_bound(true);

        let send_hello = |q: u16, jti: &str| {
            let mut w = BinWriter::new();
            AuthHelloReq {
                client_kind: ClientKind::GpuGuest,
                protocol_version: HELIOS_PROTO_VERSION,
                vm_id: "vm-multi-q".to_owned(),
                jti: jti.to_owned(),
                expires_unix_s: u64::MAX,
                ticket_hmac_hex: String::new(),
                requested_features: FEAT_ALL_V1,
            }
            .encode(&mut w)
            .unwrap();
            let (flags, _) = sess
                .handle_packet_with_drr(
                    op::OP_CTRL_AUTH_HELLO,
                    FLAG_SYNC_REPLY,
                    1,
                    q,
                    0,
                    w.as_slice(),
                    None,
                    None,
                    None,
                )
                .reply
                .unwrap();
            assert_eq!(flags & FLAG_ERROR, 0);
        };

        // Client A leases queues 0 and 4; Client B leases queue 1.
        send_hello(0, "client-a-secret-nonce");
        send_hello(4, "client-a-secret-nonce");
        send_hello(1, "client-b-secret-nonce");

        let mut w_ctx = BinWriter::new();
        CreateContextReq {
            app_name: "blender".to_owned(),
            api_version: ash::vk::API_VERSION_1_3,
        }
        .encode(&mut w_ctx)
        .unwrap();
        let (_, r_a) = sess
            .handle_packet(op::OP_CTRL_CREATE_CONTEXT, FLAG_SYNC_REPLY, 2, 0, w_ctx.as_slice(), None, None)
            .reply
            .unwrap();
        let ctx_a = CreateContextResp::decode(&mut BinReader::new(&r_a)).unwrap().context_id;
        let (_, r_b) = sess
            .handle_packet(op::OP_CTRL_CREATE_CONTEXT, FLAG_SYNC_REPLY, 2, 1, w_ctx.as_slice(), None, None)
            .reply
            .unwrap();
        let ctx_b = CreateContextResp::decode(&mut BinReader::new(&r_b)).unwrap().context_id;

        let dev_a_ctx = (ctx_a << 8) | 1;
        let dev_b_ctx = (ctx_b << 8) | 1;
        let dev_handle = helios_proto::handle::HeliosHandle::pack(
            helios_proto::handle::HandleType::Device,
            1,
            1,
            0,
        );
        let mut w_dev = BinWriter::new();
        CreateDeviceReq {
            device_handle: dev_handle,
            physical_device_index: 0,
            enabled_extensions: Vec::new(),
            queue_families: vec![(0, 1)],
            request_bda: false,
        }
        .encode(&mut w_dev)
        .unwrap();

        let (fa, _) = sess
            .handle_packet_with_drr(
                op::OP_VK_CREATE_DEVICE,
                FLAG_SYNC_REPLY,
                3,
                0,
                dev_a_ctx,
                w_dev.as_slice(),
                None,
                None,
                None,
            )
            .reply
            .unwrap();
        assert_eq!(fa & FLAG_ERROR, 0);

        let (fb, _) = sess
            .handle_packet_with_drr(
                op::OP_VK_CREATE_DEVICE,
                FLAG_SYNC_REPLY,
                3,
                1,
                dev_b_ctx,
                w_dev.as_slice(),
                None,
                None,
                None,
            )
            .reply
            .unwrap();
        assert_eq!(fb & FLAG_ERROR, 0);

        // Client A's sibling queue 4 CAN access dev_a, while Client B (queue 1) CANNOT!
        assert_eq!(
            sess.resolve_target_key(dev_a_ctx, 4).map(|(k, _)| k),
            Some((dev_a_ctx, 1))
        );
        assert!(sess.resolve_target_key(dev_a_ctx, 1).is_none());
        assert!(sess.resolve_target_key(dev_b_ctx, 0).is_none());
        assert!(sess.resolve_target_key(dev_b_ctx, 4).is_none());

        // New Client C taking over queue 0 reclaims Client A's device without harming Client B.
        send_hello(0, "client-c-secret-nonce");
        assert!(sess.resolve_target_key(dev_a_ctx, 0).is_none());
        assert!(sess.resolve_target_key(dev_a_ctx, 4).is_none());
        assert_eq!(
            sess.resolve_target_key(dev_b_ctx, 1).map(|(k, _)| k),
            Some((dev_b_ctx, 1))
        );
    }
}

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
    verify_auth_ticket, AuthAckResp, AuthHelloReq, ClientKind, CreateContextReq, CreateContextResp,
    CreateDeviceReq, VkResultResp,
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

mod session;
pub mod shm_diag;
mod shm_runner;
mod stream_runner;
#[cfg(test)]
mod tests;

pub use session::VmSession;
pub use shm_diag::{ShmDiagSnapshot, VmShmDiagHandle};
pub use shm_runner::run_shm_session;
pub use stream_runner::{
    apply_process_sandbox_hardening, create_shm_host_session, load_tls_server_config,
    run_stream_connection, spawn_tcp_listener, spawn_vsock_listener,
};

/// Runtime configuration for `helios-host`.
#[derive(Clone, Debug)]
pub struct HostConfig {
    pub gpu_index: u32,
    /// When `false` (default), `HostServices::new` auto-selects the discrete GPU with the most
    /// free device-local VRAM via `VK_EXT_memory_budget` (tie-breaking within 1 GiB by PCI order).
    /// Set to `true` when `HELIOS_GPU_INDEX` or `--gpu-index <IDX>` is explicitly provided.
    pub gpu_index_explicit: bool,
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
            gpu_index_explicit: false,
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
                format!(
                    "unsupported protocol version 0x{:08x}",
                    req.protocol_version
                ),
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
                format!(
                    "unsupported protocol version 0x{:08x}",
                    req.protocol_version
                ),
            ));
        }
        if let Some(secret) = &self.secret {
            let now_s = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            if req.expires_unix_s < now_s {
                return Err((
                    HeliosErrorCode::AuthRejected,
                    "auth ticket expired".to_owned(),
                ));
            }
            if !verify_auth_ticket(
                secret,
                &req.vm_id,
                &req.jti,
                req.expires_unix_s,
                &req.ticket_hmac_hex,
            ) {
                return Err((
                    HeliosErrorCode::AuthRejected,
                    "invalid HMAC auth ticket".to_owned(),
                ));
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
    /// Active per-VM SHM diagnostic flight recorders (`GET /v1/vms/:id/shm-diag`).
    pub shm_diags: RwLock<HashMap<String, Arc<VmShmDiagHandle>>>,
    /// Per-VM assigned host GPU index (populated via HTTP Control API `register_vm`).
    pub vm_gpu_map: Mutex<HashMap<String, u32>>,
}

impl HostServices {
    /// Returns the assigned host GPU index for `vm_id`, falling back to `self.cfg.gpu_index`.
    pub fn vm_gpu_index(&self, vm_id: &str) -> u32 {
        self.vm_gpu_map
            .lock()
            .get(vm_id)
            .copied()
            .unwrap_or(self.cfg.gpu_index)
    }

    pub fn new(mut cfg: HostConfig) -> Result<Arc<Self>, String> {
        let vk_instance = Arc::new(HostVulkanInstance::new()?);
        if !cfg.gpu_index_explicit {
            cfg.gpu_index = vk_instance.select_best_gpu_index();
        }
        let caps = vk_instance.select_gpu(cfg.gpu_index);
        let vram_ledger = Arc::new(HeliosVramLedger::new(caps.device_local_vram_bytes));
        let scheduler = Arc::new(DrrScheduler::new(DEFAULT_QUANTUM_NS));
        let spirv_cas = Arc::new(SpirvCas::new(512 * 1024 * 1024));
        let part = partition_for_caps(caps);
        let pipeline_cas = Arc::new(PipelineCas::new(
            &part,
            cfg.cache_root.as_deref(),
            32 * 1024 * 1024,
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
            shm_diags: RwLock::new(HashMap::new()),
            vm_gpu_map: Mutex::new(HashMap::new()),
        }))
    }
}

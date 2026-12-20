//! Multi-threaded `helios-host` server runtime (SHM + `AF_VSOCK` + TCP/TLS 1.3 + Auth +
//! `--sandbox-mode=in-process|process-per-vm`, Specs 02, 03, 04, 05).

use crate::cache::{PipelineCas, SpirvCas};
use crate::capabilities::{HostVulkanInstance, SandboxMode};
use crate::device::{partition_for_caps, DispatchOutcome, VmVkDevice};
use crate::present::{monotonic_ns, PresentIpcClient};
use crate::scheduler::{DrrScheduler, DEFAULT_QUANTUM_NS};
use crate::vram_ledger::{mirror_snapshot, HeliosVramLedger};
use helios_proto::codec::{BinReader, BinWriter};
use helios_proto::events::ErrorReplyPayload;
use helios_proto::opcodes::{self as op, HeliosErrorCode, WaitQueueSeqPayload};
use helios_proto::stream::{
    read_stream_packet, write_stream_packet, DEFAULT_POST_AUTH_LIMIT, DEFAULT_PRE_AUTH_LIMIT,
};
use helios_proto::vulkan::{
    AuthAckResp, AuthHelloReq, ClientKind, CreateContextReq, CreateContextResp, CreateDeviceReq,
    VkResultResp, verify_auth_ticket,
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
use helios_shm::{
    BulkArenaRef, HostQueueChannel, HostStatusBlock, ShmHostSession, ShmLayoutConfig, ShmRegion,
    FLAG_ASYNC_EVENT, FLAG_BULK_REF, FLAG_ERROR, FLAG_SYNC_REPLY,
};
use parking_lot::Mutex;
use std::collections::HashSet;
use std::io::{Read, Write};
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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
            shm_queues: 4,
            tcp_bind: Some("127.0.0.1:9456".to_owned()),
            vsock_port: Some(9455),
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
pub struct AuthManager {
    secret: Option<Vec<u8>>,
    used_jtis: Mutex<HashSet<String>>,
}

impl AuthManager {
    pub fn new(secret: Option<Vec<u8>>) -> Self {
        Self {
            secret,
            used_jtis: Mutex::new(HashSet::new()),
        }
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
            if seen.len() > 65_536 {
                seen.clear();
            }
            if !seen.insert(req.jti.clone()) {
                return Err((
                    HeliosErrorCode::AuthRejected,
                    "replayed single-use jti ticket".to_owned(),
                ));
            }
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
        }))
    }
}

/// Per-VM session state wrapping auth, context lifecycle, and `VmVkDevice`.
pub struct VmSession {
    vm_id: String,
    services: Arc<HostServices>,
    authenticated: bool,
    next_context_id: AtomicU64,
    shm_attachment: Option<(ShmRegion, u64, u64)>,
    device: Option<VmVkDevice>,
    shutdown_requested: bool,
}

impl VmSession {
    pub fn new(
        vm_id: impl Into<String>,
        services: Arc<HostServices>,
        shm_attachment: Option<(ShmRegion, u64, u64)>,
    ) -> Self {
        let vm_id = vm_id.into();
        let snap = services.vram_ledger.register_vm(
            vm_id.clone(),
            services.cfg.vram_soft_limit_bytes,
            services.cfg.vram_hard_limit_bytes,
        );
        services.scheduler.register_vm(vm_id.clone(), 1);
        if let Some((ref reg, _, _)) = shm_attachment {
            mirror_snapshot(reg.status_block(), &snap);
        }
        Self {
            vm_id,
            services,
            authenticated: false,
            next_context_id: AtomicU64::new(1),
            shm_attachment,
            device: None,
            shutdown_requested: false,
        }
    }

    pub fn is_authenticated(&self) -> bool {
        self.authenticated
    }

    pub fn shutdown_requested(&self) -> bool {
        self.shutdown_requested
    }

    pub fn device(&self) -> Option<&VmVkDevice> {
        self.device.as_ref()
    }

    pub fn device_mut(&mut self) -> Option<&mut VmVkDevice> {
        self.device.as_mut()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn handle_packet(
        &mut self,
        opcode: u16,
        flags: u16,
        seq_id: u64,
        queue_id: u16,
        payload: &[u8],
        bulk_data: Option<&[u8]>,
        status_block: Option<&HostStatusBlock>,
    ) -> DispatchOutcome {
        let wants_reply = (flags & FLAG_SYNC_REPLY) != 0;
        let mut r = BinReader::new(payload);

        // Pre-auth gate: only AUTH_HELLO and PING allowed prior to auth when auth_secret is set.
        if !self.authenticated
            && self.services.auth.secret.is_some()
            && opcode != op::OP_CTRL_AUTH_HELLO
            && opcode != op::OP_CTRL_PING
        {
            return DispatchOutcome {
                reply: Some((FLAG_ERROR, encode_error(
                    -3,
                    HeliosErrorCode::AuthRejected,
                    "unauthenticated packet rejected",
                ))),
                async_event: None,
            };
        }

        match opcode {
            op::OP_CTRL_AUTH_HELLO => {
                let Ok(req) = AuthHelloReq::decode(&mut r) else {
                    return error_outcome(-3, HeliosErrorCode::MalformedPayload, "bad AuthHello");
                };
                match self.services.auth.verify_hello(&req) {
                    Ok(()) => {
                        self.authenticated = true;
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
                let caps = self.services.vk_instance.select_gpu(self.services.cfg.gpu_index);
                let coherent_size = self
                    .shm_attachment
                    .as_ref()
                    .map_or(0, |(_, _, sz)| *sz);
                let coherent_ok = caps.supports_external_memory_host && coherent_size >= 16 * 1024 * 1024;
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
                if let Some(ref mut dev) = self.device {
                    dev.destroy(status_block);
                }
                self.device = None;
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
                self.shutdown_requested = true;
                if let Some(ref mut dev) = self.device {
                    dev.destroy(status_block);
                }
                self.device = None;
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
                if let Some(ref mut prev) = self.device {
                    prev.destroy(status_block);
                }
                let present_ipc = PresentIpcClient::connect_optional(
                    self.services.cfg.present_sock_path.as_deref(),
                );
                let dev_slot = req.device_handle.device_slot().max(1);
                match VmVkDevice::new(
                    self.vm_id.clone(),
                    dev_slot,
                    Arc::clone(&self.services.vk_instance),
                    self.services.cfg.gpu_index,
                    self.services.cfg.sandbox_mode,
                    self.services.cfg.multi_tenant,
                    req.request_bda,
                    Arc::clone(&self.services.vram_ledger),
                    Arc::clone(&self.services.scheduler),
                    Arc::clone(&self.services.spirv_cas),
                    Arc::clone(&self.services.pipeline_cas),
                    present_ipc,
                    self.shm_attachment.clone(),
                ) {
                    Ok(dev) => {
                        let resp = dev.create_device_response();
                        self.device = Some(dev);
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
            _ => {
                let Some(dev) = self.device.as_mut() else {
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
                let out = dev.dispatch_packet(
                    opcode,
                    flags,
                    seq_id,
                    queue_id,
                    payload,
                    bulk_data,
                    status_block,
                );
                if opcode == op::OP_VK_DESTROY_DEVICE {
                    self.device = None;
                }
                out
            }
        }
    }

    pub fn teardown(&mut self, status_block: Option<&HostStatusBlock>) {
        if let Some(ref mut dev) = self.device {
            dev.destroy(status_block);
        }
        self.device = None;
        self.services.vram_ledger.unregister_vm(&self.vm_id);
        self.services.scheduler.unregister_vm(&self.vm_id);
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

    let session = Arc::new(Mutex::new(VmSession::new(
        vm_id,
        Arc::clone(&services),
        shm_attachment,
    )));

    // Wait for guest handshake (or stop signal).
    while !stop.load(Ordering::Acquire) {
        if shm_host.poll_guest_handshake().is_some() {
            break;
        }
        thread::sleep(Duration::from_micros(200));
    }
    if stop.load(Ordering::Acquire) {
        session.lock().teardown(Some(region.status_block()));
        return Ok(());
    }

    // Spawn 1 worker thread per queue pair.
    let mut handles = Vec::with_capacity(geom.queue_count as usize);
    for qid in 0..geom.queue_count {
        let ch = shm_host
            .take_queue_channel(qid, None)
            .map_err(|e| format!("failed to claim host queue {qid}: {e}"))?;
        let sess = Arc::clone(&session);
        let reg = region.clone();
        let stop_flag = Arc::clone(&stop);
        let q_table_off = geom.queue_table_offset;
        let q_count = geom.queue_count;
        handles.push(thread::spawn(move || {
            run_shm_queue_worker(ch, sess, reg, q_table_off, q_count, stop_flag);
        }));
    }

    // Heartbeat loop (refreshes `HostStatusBlock.host_heartbeat_ns` every 50 ms).
    while !stop.load(Ordering::Acquire) {
        region
            .status_block()
            .host_heartbeat_ns
            .store(monotonic_ns(), Ordering::Release);
        if session.lock().shutdown_requested() {
            stop.store(true, Ordering::Release);
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }

    for h in handles {
        let _ = h.join();
    }
    session.lock().teardown(Some(region.status_block()));
    Ok(())
}

fn read_queue_consumed_seq(region: &ShmRegion, queue_table_offset: u64, target_q: u16) -> u64 {
    let off = queue_table_offset as usize + (target_q as usize) * QUEUE_PAIR_CONTROL_STRIDE as usize;
    // SAFETY: `target_q < q_count` verified by caller; `QueuePairControl` is 64-byte aligned.
    let ctrl = unsafe { &*region.base_ptr().add(off).cast::<QueuePairControl>() };
    ctrl.consumed_cmd_seq.load(Ordering::Acquire)
}

fn run_shm_queue_worker(
    mut ch: HostQueueChannel,
    session: Arc<Mutex<VmSession>>,
    region: ShmRegion,
    queue_table_offset: u64,
    queue_count: u32,
    stop: Arc<AtomicBool>,
) {
    let mut payload_buf = Vec::with_capacity(4096);
    let mut bulk_buf = Vec::new();
    let qid = ch.queue_id as u16;

    while !stop.load(Ordering::Acquire) {
        let hdr = match ch
            .cmd_rx
            .pop_blocking(&mut payload_buf, Some(Duration::from_millis(20)))
        {
            Ok(Some(h)) => h,
            Ok(None) => continue,
            Err(e) => {
                log::warn!("SHM queue {qid} read fault: {e}");
                region.status_block().set_device_lost();
                break;
            }
        };

        // `RingConsumer::pop_blocking` stores `[0..32]` header + `[32..32 + payload_len]` payload.
        let payload_start = helios_shm::HeliosPacketHeader::SIZE;
        let payload_end = payload_start + hdr.payload_len as usize;
        let pkt_payload = &payload_buf[payload_start..payload_end];

        // Cross-queue causal dependency barrier (`OP_CTRL_WAIT_QUEUE_SEQ`, 16-byte payload).
        if hdr.opcode == op::OP_CTRL_WAIT_QUEUE_SEQ {
            if let Ok(wait_req) = bytemuck::try_from_bytes::<WaitQueueSeqPayload>(pkt_payload) {
                if (wait_req.target_queue as u32) < queue_count {
                    let deadline = Instant::now() + Duration::from_secs(5);
                    while read_queue_consumed_seq(&region, queue_table_offset, wait_req.target_queue)
                        < wait_req.target_seq
                        && !stop.load(Ordering::Acquire)
                        && Instant::now() < deadline
                    {
                        core::hint::spin_loop();
                    }
                }
            }
            ch.cmd_rx.publish_consumed_seq(hdr.seq_id);
            continue;
        }

        // Resolve optional Bulk Data Arena slice (copy-before-validate TOCTOU guard!).
        let (eff_payload, bulk_slice): (&[u8], Option<&[u8]>) = if (hdr.flags & FLAG_BULK_REF) != 0
        {
            if pkt_payload.len() < core::mem::size_of::<BulkArenaRef>() {
                ch.cmd_rx.publish_consumed_seq(hdr.seq_id);
                continue;
            }
            let Ok(bref) = bytemuck::try_from_bytes::<BulkArenaRef>(&pkt_payload[..16]) else {
                ch.cmd_rx.publish_consumed_seq(hdr.seq_id);
                continue;
            };
            let Some(ref mut bulk_rx) = ch.bulk_rx else {
                ch.cmd_rx.publish_consumed_seq(hdr.seq_id);
                continue;
            };
            if let Err(e) = bulk_rx.read_copy_out(bref, &mut bulk_buf) {
                log::warn!("SHM queue {qid} forged BulkArenaRef rejected: {e}");
                region.status_block().set_device_lost();
                break;
            }
            (&pkt_payload[16..], Some(bulk_buf.as_slice()))
        } else {
            (pkt_payload, None)
        };

        let outcome = {
            let mut guard = session.lock();
            guard.handle_packet(
                hdr.opcode,
                hdr.flags,
                hdr.seq_id,
                qid,
                eff_payload,
                bulk_slice,
                Some(region.status_block()),
            )
        };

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
            let _ = ch.comp_tx.push_blocking(
                hdr.opcode,
                reply_flags,
                hdr.seq_id,
                hdr.context_id,
                &reply_bytes,
                Some(Duration::from_secs(2)),
            );
        }

        if hdr.opcode == op::OP_CTRL_SHUTDOWN {
            stop.store(true, Ordering::Release);
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// Wire-Compatible Stream Transport (`TCP + Optional TLS 1.3` & `AF_VSOCK`)
// ---------------------------------------------------------------------------

/// Runs a single stream connection (TCP, TLS 1.3 over TCP, or `AF_VSOCK`) using the identical
/// 32-byte `HeliosPacketHeader` wire framing (`helios_proto::stream`).
pub fn run_stream_connection<S: Read + Write>(
    mut stream: S,
    vm_id: String,
    services: Arc<HostServices>,
) {
    let mut sess = VmSession::new(vm_id, services, None);
    let mut payload = Vec::with_capacity(4096);

    loop {
        let limit = if sess.is_authenticated() {
            DEFAULT_POST_AUTH_LIMIT
        } else {
            DEFAULT_PRE_AUTH_LIMIT
        };
        let hdr = match read_stream_packet(&mut stream, limit, false, &mut payload) {
            Ok(h) => h,
            Err(_) => break,
        };
        let outcome = sess.handle_packet(
            hdr.opcode,
            hdr.flags,
            hdr.seq_id,
            0,
            &payload,
            None,
            None,
        );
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
                    conn_id += 1;
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_nodelay(true);
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    let svc = Arc::clone(&services);
                    let tls = tls_cfg.clone();
                    let vm_id = format!("tcp-{peer}-{conn_id}");
                    thread::spawn(move || handle_accepted_tcp(stream, vm_id, svc, tls));
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(10));
                }
                Err(_) => break,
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
        run_stream_connection(tls_stream, vm_id, services);
    } else {
        let _ = stream.set_read_timeout(None);
        run_stream_connection(stream, vm_id, services);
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
                break;
            }
            // SAFETY: `cfd` was returned by `accept4`.
            let file = unsafe { std::fs::File::from_raw_fd(cfd) };
            let svc = Arc::clone(&services);
            let vm_id = format!("vsock-cid-{}", peer.svm_cid);
            thread::spawn(move || run_stream_connection(file, vm_id, svc));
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

/// Initializes a new SHM file (`0600`) and returns a ready `ShmHostSession`.
pub fn create_shm_host_session(
    path: &Path,
    size_bytes: u64,
    queue_count: u32,
) -> Result<ShmHostSession, String> {
    let region = ShmRegion::create_file(path, size_bytes)
        .map_err(|e| format!("create SHM file '{}' failed: {e}", path.display()))?;
    let cfg = ShmLayoutConfig {
        total_shm_size: size_bytes,
        queue_count: queue_count.clamp(1, 8),
        ..ShmLayoutConfig::default()
    };
    ShmHostSession::init(region, cfg).map_err(|e| format!("ShmHostSession::init failed: {e}"))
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
}

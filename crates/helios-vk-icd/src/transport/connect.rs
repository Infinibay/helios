//! Transport connection setup (SHM broker, direct SHM, AF_VSOCK, TCP/TLS) and authentication.

use super::*;

impl TransportClient {
    pub(super) fn from_backend(backend: TransportBackend) -> Self {
        flight_recorder::ensure_watchdog_started();
        let q_range = match &backend {
            TransportBackend::Shm(shm) => shm.leased_queue_range,
            TransportBackend::Stream(_) => None,
        };
        Self {
            backend,
            local_device_lost: AtomicBool::new(false),
            stream_telemetry: StreamTelemetryMirror::default(),
            shared_shm_pool: Mutex::new(None),
            shared_sync_slots: build_sync_slot_pool(q_range),
        }
    }

    /// Returns the single process-wide shared `Arc<TransportClient>`, creating one on demand.
    /// Multiple `VkInstance` / `VkDevice` objects within the same process (e.g. Unity/DXVK +
    /// Wine OpenGL/Zink + DXGI probes) share ONE broker lease (one SHM queue + one 32 MiB slab),
    /// releasing it cleanly back to `helios-guest-agent` as soon as the last instance/device drops.
    pub fn connect_shared() -> Result<std::sync::Arc<Self>, TransportError> {
        let mut guard = PROCESS_SHARED_TRANSPORT.lock();
        if let Some(weak) = guard.as_ref() {
            if let Some(existing) = weak.upgrade() {
                if !existing.is_device_lost() {
                    return Ok(existing);
                }
            }
        }
        let client = std::sync::Arc::new(Self::connect_auto()?);
        *guard = Some(std::sync::Arc::downgrade(&client));
        Ok(client)
    }

    /// Returns the process-shared fence/semaphore `HostStatusBlock::sync_slots` pool.
    pub fn shared_sync_slots(&self) -> std::sync::Arc<Mutex<crate::handles::SharedSyncSlotPool>> {
        std::sync::Arc::clone(&self.shared_sync_slots)
    }

    /// Returns `true` when the broker manages `COHERENT_SHM` via on-demand 8/16/32 MiB sub-slab
    /// chunks (`slab_start == u32::MAX, slab_count == 0` over the persistent broker socket/pipe).
    pub fn supports_ondemand_chunks(&self) -> bool {
        #[cfg(any(unix, target_os = "windows"))]
        {
            matches!(
                &self.backend,
                TransportBackend::Shm(s)
                    if s.leased_slab_range == Some((BROKER_ONDEMAND_SLAB_MARKER, 0))
                        && s._broker_keepalive.is_some()
            )
        }
        #[cfg(not(any(unix, target_os = "windows")))]
        {
            false
        }
    }

    /// Returns (initializing lazily on the first coherent `VkDevice`) the process-shared
    /// `COHERENT_SHM` super-slab buddy pool so sibling `VkDevice`s in the same process never
    /// collide on super-slab offsets.
    pub fn get_or_init_shm_pool(
        &self,
        slab_size: u64,
        slab_id_base: u16,
        slab_count: u32,
        max_coherent_buffer_alignment: u64,
        min_memory_map_alignment: u64,
    ) -> Option<std::sync::Arc<Mutex<crate::memory::SharedShmPool>>> {
        let ondemand = self.supports_ondemand_chunks();
        if slab_size == 0 || (slab_count == 0 && !ondemand) {
            return None;
        }
        let mut guard = self.shared_shm_pool.lock();
        if let Some(ref existing) = *guard {
            return Some(std::sync::Arc::clone(existing));
        }

        #[cfg(any(unix, target_os = "windows"))]
        let (acquirer, releaser): (
            Option<crate::memory::ShmChunkAcquirer>,
            Option<crate::memory::ShmChunkReleaser>,
        ) = if ondemand {
            if let TransportBackend::Shm(ref s) = self.backend {
                if let Some(ref bk) = s._broker_keepalive {
                    let (acq, rel) = build_ondemand_chunk_callbacks(std::sync::Arc::clone(&bk.0));
                    (Some(acq), Some(rel))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };
        #[cfg(not(any(unix, target_os = "windows")))]
        let (acquirer, releaser): (
            Option<crate::memory::ShmChunkAcquirer>,
            Option<crate::memory::ShmChunkReleaser>,
        ) = (None, None);

        let pool = std::sync::Arc::new(Mutex::new(
            crate::memory::SharedShmPool::new_with_dynamic_chunks(
                slab_size,
                slab_id_base,
                slab_count,
                max_coherent_buffer_alignment,
                min_memory_map_alignment,
                acquirer,
                releaser,
            ),
        ));
        *guard = Some(std::sync::Arc::clone(&pool));
        Some(pool)
    }

    /// Connects using `HELIOS_TRANSPORT` (`auto` [default], `shm`, `vsock`, `tcp`).
    pub fn connect_auto() -> Result<Self, TransportError> {
        let mode = std::env::var("HELIOS_TRANSPORT")
            .unwrap_or_else(|_| "auto".to_owned())
            .to_ascii_lowercase();

        match mode.as_str() {
            "shm" => Self::connect_shm(),
            "vsock" => Self::connect_vsock(),
            "tcp" => Self::connect_tcp(),
            _ => Self::connect_shm()
                .or_else(|_| Self::connect_vsock())
                .or_else(|_| Self::connect_tcp())
                .map_err(|_| TransportError::Unavailable),
        }
    }

    /// Wraps an already-attached `ShmGuestSession` (used by unit & live integration tests).
    pub fn from_shm_session(mut session: ShmGuestSession) -> Result<Self, TransportError> {
        let qcount = session.geometry().queue_count;
        let mut queues = Vec::with_capacity(qcount as usize);
        for q in 0..qcount {
            let ch = session.take_queue_channel(q, None)?;
            queues.push(Mutex::new(ch));
        }
        let last_sent_seq = (0..queues.len()).map(|_| AtomicU64::new(0)).collect();
        Ok(Self::from_backend(TransportBackend::Shm(Box::new(
            ShmTransport {
                session,
                queues,
                last_sent_seq,
                leased_slab_range: None,
                leased_queue_range: None,
                _owner_lock: None,
                _broker_keepalive: None,
            },
        ))))
    }

    /// Connects to a Helios SHM file / `ivshmem` PCI BAR2 (`helios-guest-agent` broker first,
    /// falling back to exclusive `ShmOwnerLock` standalone attach; overflows cleanly to `AF_VSOCK`
    /// if busy or running as a 32-bit WOW64 process).
    pub fn connect_shm() -> Result<Self, TransportError> {
        #[cfg(unix)]
        {
            // 1. Prefer `helios-guest-agent` broker lease if active (enables multi-process SHM!).
            if let Some(res) = try_connect_unix_broker() {
                let (region, lease, keepalive) = res?;
                let req_feats = FEAT_COHERENT_SHM
                    | FEAT_BULK_ARENA
                    | FEAT_MULTI_QUEUE
                    | FEAT_TIMELINE_SLOTS
                    | FEAT_VRAM_PRESSURE;
                let mut session =
                    ShmGuestSession::attach_existing(region.clone()).or_else(|_| {
                        ShmGuestSession::attach(
                            region,
                            req_feats,
                            lease.queue_count.max(1),
                            DEFAULT_SHM_HANDSHAKE_TIMEOUT,
                        )
                    })?;
                let total_q = session.geometry().queue_count;
                let q_start = lease.queue_start.min(total_q.saturating_sub(1));
                let q_end = lease
                    .queue_start
                    .saturating_add(lease.queue_count)
                    .min(total_q);
                let mut queues = Vec::new();
                for q in q_start..q_end {
                    queues.push(Mutex::new(session.take_queue_channel(q, None)?));
                }
                if queues.is_empty() {
                    return Err(TransportError::ShmBusyOverflow);
                }
                // Always preserve the brokered slab range (even when `slab_count == 0`) so
                // overflow SHM processes never fall back to claiming all super-slabs!
                let slab_range = Some((lease.slab_start, lease.slab_count));
                let queue_range = Some((q_start, queues.len() as u32, total_q));
                let last_sent_seq = (0..queues.len()).map(|_| AtomicU64::new(0)).collect();
                let client = Self::from_backend(TransportBackend::Shm(Box::new(ShmTransport {
                    session,
                    queues,
                    last_sent_seq,
                    leased_slab_range: slab_range,
                    leased_queue_range: queue_range,
                    _owner_lock: None,
                    _broker_keepalive: Some(keepalive),
                })));
                client.send_auth_hello()?;
                return Ok(client);
            }

            // 2. Standalone unbrokered SHM: refuse fallback whenever the broker socket exists on
            // disk, and enforce the canonical `/run/helios/helios-shm-owner.lock` (`flock`) matching
            // `helios-guest-agent` so two guest processes can NEVER race on the same SPSC `cmd_head`.
            let broker_sock = std::env::var("HELIOS_BROKER_SOCK")
                .unwrap_or_else(|_| "/run/helios/guest-broker.sock".to_owned());
            if std::path::Path::new(&broker_sock).exists() {
                return Err(TransportError::ShmBusyOverflow);
            }
            let path = discover_shm_path().ok_or(TransportError::Unavailable)?;
            let env_lock = std::env::var("HELIOS_SHM_LOCK_PATH").ok();
            let lock_path = resolve_standalone_shm_lock_path(
                env_lock.as_deref(),
                std::path::Path::new("/run/helios").exists(),
            );
            let owner_lock = match ShmOwnerLock::try_acquire(&lock_path) {
                Ok(Some(lock)) => Some(lock),
                Ok(None) => return Err(TransportError::ShmBusyOverflow),
                Err(_) => {
                    // Never bypass an existing canonical lock file (e.g. owned by root broker)
                    // into `/tmp`; only fall back to temp_dir when the canonical lock does not exist.
                    if lock_path.exists() {
                        return Err(TransportError::ShmBusyOverflow);
                    }
                    let fallback = std::env::temp_dir().join("helios-shm-owner.lock");
                    match ShmOwnerLock::try_acquire(&fallback)? {
                        Some(lock) => Some(lock),
                        None => return Err(TransportError::ShmBusyOverflow),
                    }
                }
            };

            let region = ShmRegion::open_file(&path)?;
            let req_feats = FEAT_COHERENT_SHM
                | FEAT_BULK_ARENA
                | FEAT_MULTI_QUEUE
                | FEAT_TIMELINE_SLOTS
                | FEAT_VRAM_PRESSURE;
            let mut session =
                ShmGuestSession::attach(region, req_feats, 4, DEFAULT_SHM_HANDSHAKE_TIMEOUT)?;
            let qcount = session.geometry().queue_count;
            let mut queues = Vec::with_capacity(qcount as usize);
            for q in 0..qcount {
                queues.push(Mutex::new(session.take_queue_channel(q, None)?));
            }
            let last_sent_seq = (0..queues.len()).map(|_| AtomicU64::new(0)).collect();
            let client = Self::from_backend(TransportBackend::Shm(Box::new(ShmTransport {
                session,
                queues,
                last_sent_seq,
                leased_slab_range: None,
                leased_queue_range: None,
                _owner_lock: owner_lock,
                _broker_keepalive: None,
            })));
            client.send_auth_hello()?;
            Ok(client)
        }
        #[cfg(target_os = "windows")]
        {
            // 32-bit WOW64 games/apps skip direct BAR2 mapping and route cleanly to `viosock`/TCP
            // to preserve the 32-bit virtual address space (Spec 04 §4.3).
            if cfg!(target_pointer_width = "32") {
                return Err(TransportError::ShmBusyOverflow);
            }

            // 1. Check optional Windows `helios-guest-agent` Named Pipe lease broker first.
            let mut broker_keepalive = None;
            let mut leased_queue_range: Option<(u32, u32)> = None;
            let mut leased_slab_range: Option<(u32, u32)> = None;
            if let Some(res) = try_query_windows_broker() {
                let (lease, keepalive) = res?;
                if lease.status != BROKER_STATUS_GRANTED || lease.queue_count == 0 {
                    return Err(TransportError::ShmBusyOverflow);
                }
                leased_queue_range = Some((lease.queue_start, lease.queue_count));
                // Always preserve the brokered slab range (even when `slab_count == 0`).
                leased_slab_range = Some((lease.slab_start, lease.slab_count));
                broker_keepalive = Some(keepalive);
            }

            // 2. When unbrokered, acquire `Global\HeliosShmOwner` so secondary processes overflow to viosock.
            let owner_lock = if broker_keepalive.is_none() {
                match ShmOwnerLock::try_acquire_global("Global\\HeliosShmOwner")? {
                    Some(lock) => Some(lock),
                    None => return Err(TransportError::ShmBusyOverflow),
                }
            } else {
                None
            };

            let region = ShmRegion::open_ivshmem()?;
            let req_feats = FEAT_COHERENT_SHM
                | FEAT_BULK_ARENA
                | FEAT_MULTI_QUEUE
                | FEAT_TIMELINE_SLOTS
                | FEAT_VRAM_PRESSURE;
            let mut session = if broker_keepalive.is_some() {
                ShmGuestSession::attach_existing(region.clone()).or_else(|_| {
                    ShmGuestSession::attach(region, req_feats, 8, DEFAULT_SHM_HANDSHAKE_TIMEOUT)
                })?
            } else {
                ShmGuestSession::attach(region, req_feats, 8, DEFAULT_SHM_HANDSHAKE_TIMEOUT)?
            };
            let total_q = session.geometry().queue_count;
            let (q_start, q_end) = match leased_queue_range {
                Some((s, c)) => (
                    s.min(total_q.saturating_sub(1)),
                    s.saturating_add(c).min(total_q),
                ),
                None => (0, total_q),
            };
            let mut queues = Vec::new();
            for q in q_start..q_end {
                queues.push(Mutex::new(session.take_queue_channel(q, None)?));
            }
            if queues.is_empty() {
                return Err(TransportError::ShmBusyOverflow);
            }
            let effective_queue_range =
                leased_queue_range.map(|_| (q_start, queues.len() as u32, total_q));
            let last_sent_seq = (0..queues.len()).map(|_| AtomicU64::new(0)).collect();
            let client = Self::from_backend(TransportBackend::Shm(Box::new(ShmTransport {
                session,
                queues,
                last_sent_seq,
                leased_slab_range,
                leased_queue_range: effective_queue_range,
                _owner_lock: owner_lock,
                _broker_keepalive: broker_keepalive,
            })));
            client.send_auth_hello()?;
            Ok(client)
        }
        #[cfg(not(any(unix, target_os = "windows")))]
        {
            Err(TransportError::Unavailable)
        }
    }

    /// Connects over Linux `AF_VSOCK` or Windows `viosock` (`HELIOS_VSOCK`, default `"2:9455"`).
    pub fn connect_vsock() -> Result<Self, TransportError> {
        let spec = std::env::var("HELIOS_VSOCK").unwrap_or_else(|_| "2:9455".to_owned());
        let (cid_s, port_s) = spec.split_once(':').unwrap_or(("2", &spec));
        let cid: u32 = cid_s.parse().map_err(|_| TransportError::Unavailable)?;
        let port: u32 = port_s.parse().map_err(|_| TransportError::Unavailable)?;

        #[cfg(target_os = "linux")]
        {
            let file = connect_linux_vsock(cid, port)?;
            let client = Self::from_backend(TransportBackend::Stream(StreamTransport {
                stream: Mutex::new(buffered::BufferedStream::new(StreamIo::Vsock(file))),
                next_seq: AtomicU64::new(1),
                broken: AtomicBool::new(false),
            }));
            client.send_auth_hello()?;
            Ok(client)
        }
        #[cfg(target_os = "windows")]
        {
            let sock = win_vsock::WinVsockStream::connect(cid, port)?;
            let client = Self::from_backend(TransportBackend::Stream(StreamTransport {
                stream: Mutex::new(buffered::BufferedStream::new(StreamIo::WinVsock(sock))),
                next_seq: AtomicU64::new(1),
                broken: AtomicBool::new(false),
            }));
            client.send_auth_hello()?;
            Ok(client)
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows")))]
        {
            let _ = (cid, port);
            Err(TransportError::Unavailable)
        }
    }

    /// Connects over `TCP_NODELAY` (`HELIOS_ADDR`, default `"127.0.0.1:9456"`),
    /// upgrading to TLS 1.3 via `rustls` when `HELIOS_TLS=1` or `HELIOS_TLS_CA` is configured.
    pub fn connect_tcp() -> Result<Self, TransportError> {
        let addr = std::env::var("HELIOS_ADDR").unwrap_or_else(|_| "127.0.0.1:9456".to_owned());
        let sock = TcpStream::connect(&addr)?;
        let _ = sock.set_nodelay(true);
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            tune_linux_socket_buffers(sock.as_raw_fd(), false);
        }
        let _ = sock.set_read_timeout(Some(DEFAULT_SYNC_TIMEOUT));
        let _ = sock.set_write_timeout(Some(DEFAULT_SYNC_TIMEOUT));

        let use_tls = std::env::var("HELIOS_TLS_CA").is_ok()
            || matches!(
                std::env::var("HELIOS_TLS")
                    .unwrap_or_default()
                    .trim()
                    .to_ascii_lowercase()
                    .as_str(),
                "1" | "true" | "yes"
            );

        let io = if use_tls {
            let tls_stream = wrap_tcp_with_tls(sock, &addr)?;
            StreamIo::Tls(Box::new(tls_stream))
        } else {
            StreamIo::Tcp(sock)
        };

        let client = Self::from_backend(TransportBackend::Stream(StreamTransport {
            stream: Mutex::new(buffered::BufferedStream::new(io)),
            next_seq: AtomicU64::new(1),
            broken: AtomicBool::new(false),
        }));
        client.send_auth_hello()?;
        Ok(client)
    }

    /// Executes the mandatory pre-auth `OP_CTRL_AUTH_HELLO` (`0x0001`) handshake.
    ///
    /// On multi-queue SHM transports, sends the same unguessable client `jti` on every leased
    /// queue so `helios-host` binds all of this process's queues to a shared ownership group
    /// while remaining strictly isolated from sibling processes on other queues.
    pub fn send_auth_hello(&self) -> Result<AuthAckResp, TransportError> {
        static NEXT_JTI_NONCE: AtomicU64 = AtomicU64::new(1);
        let vm_id = std::env::var("HELIOS_VM_ID").unwrap_or_else(|_| "local-vm".to_owned());
        let now_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let expires_unix_s = now_s.saturating_add(300);
        let jti = std::env::var("HELIOS_JTI").unwrap_or_else(|_| {
            use std::collections::hash_map::RandomState;
            use std::hash::BuildHasher;
            let seq = NEXT_JTI_NONCE.fetch_add(1, Ordering::Relaxed);
            let r1 = RandomState::new().hash_one((std::process::id(), now_s, seq));
            let r2 = RandomState::new().hash_one((r1, seq.wrapping_mul(0x9e37_79b9_7f4a_7c15)));
            format!("icd-{}-{r1:016x}{r2:016x}", std::process::id())
        });
        let ticket_hmac_hex = if let Ok(t) = std::env::var("HELIOS_TICKET") {
            t
        } else {
            let secret = std::env::var("HELIOS_SECRET").unwrap_or_default();
            if secret.is_empty() {
                String::new()
            } else {
                sign_auth_ticket(secret.as_bytes(), &vm_id, &jti, expires_unix_s)
            }
        };

        let req = AuthHelloReq {
            client_kind: ClientKind::GpuGuest,
            protocol_version: HELIOS_PROTO_VERSION,
            vm_id,
            jti,
            expires_unix_s,
            ticket_hmac_hex,
            requested_features: FEAT_COHERENT_SHM
                | FEAT_BULK_ARENA
                | FEAT_MULTI_QUEUE
                | FEAT_TIMELINE_SLOTS
                | FEAT_VRAM_PRESSURE,
        };
        let mut w = BinWriter::with_capacity(256);
        req.encode(&mut w)?;
        let q_count = self.queue_count().max(1);
        let mut last_ack: Option<AuthAckResp> = None;
        for q in 0..q_count {
            let (_, resp_bytes) =
                self.call_sync_on_queue(q as u16, OP_CTRL_AUTH_HELLO, 0, 0, w.as_slice())?;
            let mut r = BinReader::new(&resp_bytes);
            let ack = AuthAckResp::decode(&mut r)?;
            if !ack.accepted {
                return Err(TransportError::AuthRejected(ack.message));
            }
            last_ack = Some(ack);
        }
        Ok(last_ack.expect("q_count >= 1"))
    }
}

fn wrap_tcp_with_tls(
    sock: TcpStream,
    addr: &str,
) -> Result<rustls::StreamOwned<rustls::ClientConnection, TcpStream>, TransportError> {
    let mut roots = rustls::RootCertStore::empty();
    let ca_path = std::env::var("HELIOS_TLS_CA")
        .map_err(|_| TransportError::Tls("HELIOS_TLS=1 requires HELIOS_TLS_CA PEM path".into()))?;
    let ca_file = std::fs::File::open(&ca_path)?;
    let mut reader = std::io::BufReader::new(ca_file);
    let certs: Vec<_> = rustls_pemfile::certs(&mut reader)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| TransportError::Tls(format!("invalid CA PEM '{ca_path}': {e}")))?;
    if certs.is_empty() {
        return Err(TransportError::Tls(format!(
            "no certificates found in '{ca_path}'"
        )));
    }
    for cert in certs {
        roots
            .add(cert)
            .map_err(|e| TransportError::Tls(format!("CA cert rejected: {e}")))?;
    }

    #[allow(deprecated)]
    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let config = rustls::ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])
        .map_err(|e| TransportError::Tls(format!("TLS 1.3 builder failed: {e}")))?
        .with_root_certificates(roots)
        .with_no_client_auth();

    let server_name_str = std::env::var("HELIOS_TLS_SERVER_NAME").unwrap_or_else(|_| {
        addr.rsplit_once(':')
            .map(|(host, _)| host.trim_matches(['[', ']']).to_owned())
            .filter(|h| !h.is_empty())
            .unwrap_or_else(|| "localhost".to_owned())
    });
    let server_name =
        rustls::pki_types::ServerName::try_from(server_name_str.clone()).map_err(|e| {
            TransportError::Tls(format!("invalid server name '{server_name_str}': {e}"))
        })?;
    let conn = rustls::ClientConnection::new(Arc::new(config), server_name)
        .map_err(|e| TransportError::Tls(format!("TLS client init failed: {e}")))?;
    Ok(rustls::StreamOwned::new(conn, sock))
}

#[cfg(unix)]
pub(super) fn resolve_standalone_shm_lock_path(
    env_override: Option<&str>,
    run_dir_exists: bool,
) -> PathBuf {
    if let Some(ov) = env_override.map(str::trim).filter(|s| !s.is_empty()) {
        return PathBuf::from(ov);
    }
    if run_dir_exists {
        PathBuf::from("/run/helios").join("helios-shm-owner.lock")
    } else {
        std::env::temp_dir().join("helios-shm-owner.lock")
    }
}

#[cfg(unix)]
fn discover_shm_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("HELIOS_SHM_PATH") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }
    let dev = PathBuf::from("/dev/helios-shm0");
    if dev.exists() {
        return Some(dev);
    }
    if let Ok(entries) = std::fs::read_dir("/sys/bus/pci/devices") {
        for entry in entries.flatten() {
            let p = entry.path();
            let v = std::fs::read_to_string(p.join("vendor")).unwrap_or_default();
            let d = std::fs::read_to_string(p.join("device")).unwrap_or_default();
            if v.trim().eq_ignore_ascii_case("0x1af4") && d.trim().eq_ignore_ascii_case("0x1110") {
                // Prefer Write-Combining (`resource2_wc`) over uncached `resource2`.
                let res2_wc = p.join("resource2_wc");
                if res2_wc.exists() {
                    return Some(res2_wc);
                }
                let res2 = p.join("resource2");
                if res2.exists() {
                    return Some(res2);
                }
            }
        }
    }
    None
}

/// Attempts to obtain a disjoint SHM queue + super-slab lease and BAR2 FD over `SCM_RIGHTS`
/// from `helios-guest-agent` (`/run/helios/guest-broker.sock` or `HELIOS_BROKER_SOCK`).
/// Returns `None` if no broker socket is present (caller falls back to standalone `ShmOwnerLock`).
#[cfg(unix)]
fn try_connect_unix_broker(
) -> Option<Result<(ShmRegion, BrokerLeaseReply, BrokerKeepalive), TransportError>> {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::net::UnixStream;

    let sock_path = std::env::var("HELIOS_BROKER_SOCK")
        .unwrap_or_else(|_| "/run/helios/guest-broker.sock".to_owned());
    let stream = UnixStream::connect(&sock_path).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));

    let mut reply_buf = [0u8; core::mem::size_of::<BrokerLeaseReply>()];
    let mut iov = libc::iovec {
        iov_base: reply_buf.as_mut_ptr().cast::<libc::c_void>(),
        iov_len: reply_buf.len(),
    };
    let mut cmsg_space = [0u64; 8];
    // SAFETY: Standard POSIX `recvmsg` receiving 32-byte `BrokerLeaseReply` + optional `SCM_RIGHTS` FD.
    let (n, received_fd) = unsafe {
        let mut msg: libc::msghdr = core::mem::zeroed();
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        msg.msg_control = cmsg_space.as_mut_ptr().cast::<libc::c_void>();
        msg.msg_controllen = core::mem::size_of_val(&cmsg_space) as _;
        let n = loop {
            let rc = libc::recvmsg(stream.as_raw_fd(), &mut msg, libc::MSG_CMSG_CLOEXEC);
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Some(Err(TransportError::Io(err)));
            }
            if rc == 0 {
                return Some(Err(TransportError::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "guest broker closed connection before sending lease",
                ))));
            }
            break rc;
        };
        let mut got_fd: Option<OwnedFd> = None;
        let mut cmsg = libc::CMSG_FIRSTHDR(&msg);
        while !cmsg.is_null() {
            if (*cmsg).cmsg_level == libc::SOL_SOCKET && (*cmsg).cmsg_type == libc::SCM_RIGHTS {
                let mut raw_fd: libc::c_int = -1;
                core::ptr::copy_nonoverlapping(
                    libc::CMSG_DATA(cmsg),
                    (&mut raw_fd as *mut libc::c_int).cast::<u8>(),
                    core::mem::size_of::<libc::c_int>(),
                );
                if raw_fd >= 0 {
                    got_fd = Some(OwnedFd::from_raw_fd(raw_fd));
                }
            }
            cmsg = libc::CMSG_NXTHDR(&msg, cmsg);
        }
        (n as usize, got_fd)
    };

    if n < core::mem::size_of::<BrokerLeaseReply>() {
        return Some(Err(TransportError::ShmBusyOverflow));
    }
    let lease: BrokerLeaseReply = bytemuck::pod_read_unaligned(&reply_buf);
    if lease.magic != BROKER_LEASE_MAGIC {
        return Some(Err(TransportError::ShmBusyOverflow));
    }
    if lease.status != BROKER_STATUS_GRANTED {
        return Some(Err(TransportError::ShmBusyOverflow));
    }
    let Some(fd) = received_fd else {
        return Some(Err(TransportError::ShmBusyOverflow));
    };
    let Ok(len) = usize::try_from(lease.shm_len) else {
        return Some(Err(TransportError::ShmBusyOverflow));
    };
    match ShmRegion::from_owned_fd(fd, len) {
        Ok(region) => Some(Ok((
            region,
            lease,
            BrokerKeepalive(std::sync::Arc::new(Mutex::new(Some(stream)))),
        ))),
        Err(e) => Some(Err(TransportError::Shm(e))),
    }
}

#[cfg(target_os = "windows")]
fn try_query_windows_broker() -> Option<Result<(BrokerLeaseReply, BrokerKeepalive), TransportError>>
{
    let pipe_path = std::env::var("HELIOS_BROKER_PIPE")
        .unwrap_or_else(|_| r"\\.\pipe\helios-shm-broker".to_owned());
    let mut pipe = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&pipe_path)
        .ok()?;
    let mut buf = [0u8; core::mem::size_of::<BrokerLeaseReply>()];
    if let Err(e) = pipe.read_exact(&mut buf) {
        return Some(Err(TransportError::Io(e)));
    }
    let lease: BrokerLeaseReply = bytemuck::pod_read_unaligned(&buf);
    if lease.magic != BROKER_LEASE_MAGIC {
        return Some(Err(TransportError::ShmBusyOverflow));
    }
    Some(Ok((
        lease,
        BrokerKeepalive(std::sync::Arc::new(Mutex::new(Some(pipe)))),
    )))
}

/// Builds the on-demand 8/16/32 MiB `COHERENT_SHM` chunk acquire/release callbacks over any
/// persistent bidirectional broker stream (Linux `UnixStream` or Windows Named Pipe `File`).
///
/// Packs a monotonic non-zero `req_id` into bits `16..32` of the request opcode word, validates
/// the echoed opcode + `req_id` in the reply's status word, and immediately poisons/closes the
/// stream (`*st = None`) on any I/O error, timeout, or framing/correlation mismatch so subsequent
/// chunk RPCs never read shifted/stale bytes off a desynchronized stream.
#[cfg(any(unix, target_os = "windows"))]
pub(super) fn build_ondemand_chunk_callbacks<S: Read + Write + Send + 'static>(
    stream: std::sync::Arc<Mutex<Option<S>>>,
) -> (
    crate::memory::ShmChunkAcquirer,
    crate::memory::ShmChunkReleaser,
) {
    use std::sync::atomic::AtomicU16;
    let next_req_id = std::sync::Arc::new(AtomicU16::new(1));
    let alloc_req_id = |ctr: &AtomicU16| -> u16 {
        loop {
            let cur = ctr.fetch_add(1, Ordering::Relaxed);
            if cur != 0 {
                return cur;
            }
        }
    };
    let sock_acq = std::sync::Arc::clone(&stream);
    let id_acq = std::sync::Arc::clone(&next_req_id);
    let sock_rel = stream;
    let id_rel = next_req_id;
    let acq: crate::memory::ShmChunkAcquirer = std::sync::Arc::new(move |min_bytes: u64| {
        let mut guard = sock_acq.lock();
        let Some(st) = guard.as_mut() else {
            return None;
        };
        let req_id = alloc_req_id(&id_acq);
        let op_word = (BROKER_CHUNK_OP_ACQUIRE & 0xFF) | ((req_id as u32) << 16);
        let mut req = [0u8; 16];
        req[0..4].copy_from_slice(&BROKER_CHUNK_MAGIC);
        req[4..8].copy_from_slice(&op_word.to_le_bytes());
        req[8..12].copy_from_slice(&(min_bytes.min(u32::MAX as u64) as u32).to_le_bytes());
        if st.write_all(&req).is_err() || st.flush().is_err() {
            *guard = None;
            return None;
        }
        let mut resp = [0u8; 16];
        if st.read_exact(&mut resp).is_err() {
            *guard = None;
            return None;
        }
        if resp[0..4] != BROKER_CHUNK_MAGIC {
            *guard = None;
            return None;
        }
        let status_word = u32::from_le_bytes([resp[4], resp[5], resp[6], resp[7]]);
        let status = status_word & 0xFF;
        let echoed_op = (status_word >> 8) & 0xFF;
        let echoed_req_id = ((status_word >> 16) & 0xFFFF) as u16;
        if echoed_op != (BROKER_CHUNK_OP_ACQUIRE & 0xFF) || echoed_req_id != req_id {
            *guard = None;
            return None;
        }
        if status != BROKER_CHUNK_STATUS_GRANTED {
            return None;
        }
        let slab_id = u16::from_le_bytes([resp[8], resp[9]]);
        let chunk_count = u16::from_le_bytes([resp[10], resp[11]]);
        let base_offset = u32::from_le_bytes([resp[12], resp[13], resp[14], resp[15]]) as u64;
        let size = (chunk_count as u64).saturating_mul(SUB_SLAB_CHUNK_SIZE);
        (size > 0).then_some((slab_id, base_offset, size))
    });
    let rel: crate::memory::ShmChunkReleaser =
        std::sync::Arc::new(move |slab_id: u16, base_offset: u64, size: u64| {
            let chunk_count = (size / SUB_SLAB_CHUNK_SIZE) as u16;
            if chunk_count == 0 {
                return;
            }
            let mut guard = sock_rel.lock();
            let Some(st) = guard.as_mut() else {
                return;
            };
            let req_id = alloc_req_id(&id_rel);
            let op_word = (BROKER_CHUNK_OP_RELEASE & 0xFF) | ((req_id as u32) << 16);
            let mut req = [0u8; 16];
            req[0..4].copy_from_slice(&BROKER_CHUNK_MAGIC);
            req[4..8].copy_from_slice(&op_word.to_le_bytes());
            let arg0 = (slab_id as u32) | ((chunk_count as u32) << 16);
            req[8..12].copy_from_slice(&arg0.to_le_bytes());
            req[12..16].copy_from_slice(&(base_offset as u32).to_le_bytes());
            if st.write_all(&req).is_err() || st.flush().is_err() {
                *guard = None;
                return;
            }
            let mut resp = [0u8; 16];
            if st.read_exact(&mut resp).is_err() || resp[0..4] != BROKER_CHUNK_MAGIC {
                *guard = None;
                return;
            }
            let status_word = u32::from_le_bytes([resp[4], resp[5], resp[6], resp[7]]);
            let echoed_op = (status_word >> 8) & 0xFF;
            let echoed_req_id = ((status_word >> 16) & 0xFFFF) as u16;
            if echoed_op != (BROKER_CHUNK_OP_RELEASE & 0xFF) || echoed_req_id != req_id {
                *guard = None;
            }
        });
    (acq, rel)
}

#[cfg(target_os = "linux")]
fn tune_linux_socket_buffers(fd: libc::c_int, is_vsock: bool) {
    const SOL_VSOCK: libc::c_int = 287;
    const SO_VM_SOCKETS_BUFFER_SIZE: libc::c_int = 0;
    const SO_VM_SOCKETS_BUFFER_MAX_SIZE: libc::c_int = 2;

    // SAFETY: `fd` is a valid open socket file descriptor.
    unsafe {
        if is_vsock {
            for &level in &[SOL_VSOCK, libc::AF_VSOCK] {
                let mut applied = false;
                for &sz in &[4 * 1024 * 1024u64, 2 * 1024 * 1024, 1024 * 1024] {
                    let _ = libc::setsockopt(
                        fd,
                        level,
                        SO_VM_SOCKETS_BUFFER_MAX_SIZE,
                        (&sz as *const u64).cast(),
                        core::mem::size_of::<u64>() as libc::socklen_t,
                    );
                    if libc::setsockopt(
                        fd,
                        level,
                        SO_VM_SOCKETS_BUFFER_SIZE,
                        (&sz as *const u64).cast(),
                        core::mem::size_of::<u64>() as libc::socklen_t,
                    ) == 0
                    {
                        applied = true;
                        break;
                    }
                }
                if applied {
                    break;
                }
            }
        }
        for &opt in &[libc::SO_SNDBUF, libc::SO_RCVBUF] {
            for &sz in &[4 * 1024 * 1024i32, 2 * 1024 * 1024, 1024 * 1024] {
                if libc::setsockopt(
                    fd,
                    libc::SOL_SOCKET,
                    opt,
                    (&sz as *const i32).cast(),
                    core::mem::size_of::<i32>() as libc::socklen_t,
                ) == 0
                {
                    break;
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn connect_linux_vsock(cid: u32, port: u32) -> Result<std::fs::File, TransportError> {
    use std::os::fd::FromRawFd;

    // SAFETY: Standard Linux `AF_VSOCK` stream socket creation and connect.
    unsafe {
        let fd = libc::socket(libc::AF_VSOCK, libc::SOCK_STREAM | libc::SOCK_CLOEXEC, 0);
        if fd < 0 {
            return Err(TransportError::Io(std::io::Error::last_os_error()));
        }
        tune_linux_socket_buffers(fd, true);
        let mut addr: libc::sockaddr_vm = core::mem::zeroed();
        addr.svm_family = libc::AF_VSOCK as libc::sa_family_t;
        addr.svm_cid = cid;
        addr.svm_port = port;
        let rc = libc::connect(
            fd,
            (&addr as *const libc::sockaddr_vm).cast::<libc::sockaddr>(),
            core::mem::size_of::<libc::sockaddr_vm>() as libc::socklen_t,
        );
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            libc::close(fd);
            return Err(TransportError::Io(err));
        }
        // Apply bounded send timeout so dead host connections don't hang indefinitely.
        let snd_tv = libc::timeval {
            tv_sec: 30,
            tv_usec: 0,
        };
        let _ = libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_SNDTIMEO,
            (&snd_tv as *const libc::timeval).cast(),
            core::mem::size_of::<libc::timeval>() as libc::socklen_t,
        );
        Ok(std::fs::File::from_raw_fd(fd))
    }
}

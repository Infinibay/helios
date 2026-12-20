//! Multi-transport guest client (`helios-shm` primary lock-free ring + guest broker lease +
//! `ShmOwnerLock` + Linux/Windows `AF_VSOCK` + TCP / TLS 1.3 fallback) with thread-striped SPSC
//! queues, canonical C2 Bulk Arena spillover, C3 async event dispatch, cross-queue causal ordering
//! (`OP_CTRL_WAIT_QUEUE_SEQ`), and aliasing-safe ~15 ns `StatusBlockRef` reads (Specs 02, 03, 04).

use helios_proto::codec::{BinReader, BinWriter, ProtoError};
use helios_proto::events::{
    AsyncErrorEventPayload, PresentCompleteEvent, VramPressureAck, VramPressureEvent,
    ASYNC_ERR_SEVERITY_DEVICE_LOST,
};
use helios_proto::opcodes::{
    decode_bulk_ref, encode_bulk_ref, WaitQueueSeqPayload, OP_CTRL_AUTH_HELLO,
    OP_CTRL_WAIT_QUEUE_SEQ, OP_EVT_ASYNC_ERROR, OP_EVT_DEVICE_LOST, OP_EVT_PRESENT_COMPLETE,
    OP_EVT_VRAM_PRESSURE, OP_EVT_VRAM_PRESSURE_ACK,
};
use helios_proto::stream::{read_stream_packet, write_stream_packet, DEFAULT_POST_AUTH_LIMIT};
use helios_proto::vulkan::{sign_auth_ticket, AuthAckResp, AuthHelloReq, ClientKind};
use helios_shm::layout::{
    StatusBlockRef, FEAT_BULK_ARENA, FEAT_COHERENT_SHM, FEAT_MULTI_QUEUE, FEAT_TIMELINE_SLOTS,
    FEAT_VRAM_PRESSURE, FLAG_ASYNC_EVENT, FLAG_BULK_REF, FLAG_ERROR, FLAG_SYNC_REPLY,
    HELIOS_PROTO_VERSION,
};
use helios_shm::region::{GuestQueueChannel, ShmGuestSession, ShmOwnerLock, ShmRegion};
use helios_shm::{HeliosPacketHeader, ShmError};
use parking_lot::Mutex;
use std::io::{Read, Write};
use std::net::TcpStream;
#[cfg(unix)]
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use thiserror::Error;

const DEFAULT_SYNC_TIMEOUT: Duration = Duration::from_secs(10);
const DEFAULT_SHM_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(3);

/// Wire magic for `helios-guest-agent` SHM lease broker replies (`*b"HLBR"`).
pub const BROKER_LEASE_MAGIC: [u8; 4] = *b"HLBR";
pub const BROKER_STATUS_GRANTED: u32 = 0;
pub const BROKER_STATUS_OVERFLOW_VSOCK: u32 = 1;

/// Fixed 32-byte lease grant returned by `helios-guest-agent` over Unix `SCM_RIGHTS`
/// (`/run/helios/guest-broker.sock`) or Windows Named Pipe (`\\.\pipe\helios-shm-broker`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BrokerLeaseReply {
    pub magic: [u8; 4],
    pub status: u32,
    pub queue_start: u32,
    pub queue_count: u32,
    pub slab_start: u32,
    pub slab_count: u32,
    pub shm_len: u64,
}

#[derive(Debug, Error)]
pub enum TransportError {
    #[error("SHM error: {0}")]
    Shm(#[from] ShmError),
    #[error("SHM fault: {0:?}")]
    ShmFault(helios_shm::ShmFault),
    #[error("protocol codec error: {0}")]
    Proto(#[from] ProtoError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("TLS configuration or handshake error: {0}")]
    Tls(String),
    #[error("host rejected auth: {0}")]
    AuthRejected(String),
    #[error("SHM busy or unavailable for this process; overflow to AF_VSOCK/TCP")]
    ShmBusyOverflow,
    #[error("host error reply (opcode={opcode:#06x}, flags={flags:#06x})")]
    HostError {
        opcode: u16,
        flags: u16,
        payload: Vec<u8>,
    },
    #[error("no Helios transport available (tried SHM, AF_VSOCK, TCP)")]
    Unavailable,
    #[error("timed out waiting for host completion")]
    Timeout,
}

/// Snapshot of live VRAM budget read directly from `HostStatusBlock` CL1 (`0x0040..0x0068`).
#[derive(Clone, Copy, Debug, Default)]
pub struct LiveVramBudget {
    pub used_bytes: u64,
    pub soft_limit_bytes: u64,
    pub hard_limit_bytes: u64,
    pub pressure_level: u32,
}

/// Snapshot of live present pacing telemetry read directly from `HostStatusBlock` CL2 (`0x0080..0x00C0`).
#[derive(Clone, Copy, Debug, Default)]
pub struct LivePresentTelemetry {
    pub last_present_complete_id: u64,
    pub last_present_timestamp_ns: u64,
    pub encoder_queue_depth: u32,
    pub target_refresh_mhz: u32,
    pub last_encode_us: u32,
    pub pacing_flags: u32,
    pub pacing_phase_offset_ns: i64,
}

/// Fallback atomic telemetry mirror populated from `OP_EVT_PRESENT_COMPLETE` / `OP_EVT_VRAM_PRESSURE`
/// when running over non-SHM transports (`AF_VSOCK` / TCP).
#[derive(Default)]
struct StreamTelemetryMirror {
    vram_used: AtomicU64,
    vram_soft: AtomicU64,
    vram_hard: AtomicU64,
    vram_pressure: AtomicU32,
    present_id: AtomicU64,
    present_ts_ns: AtomicU64,
    encoder_depth: AtomicU32,
    target_refresh_mhz: AtomicU32,
    last_encode_us: AtomicU32,
    pacing_flags: AtomicU32,
    phase_offset_ns: AtomicI64,
    has_present: AtomicBool,
    has_vram: AtomicBool,
}

#[cfg(unix)]
struct BrokerKeepalive(#[allow(dead_code)] std::os::unix::net::UnixStream);

#[cfg(target_os = "windows")]
struct BrokerKeepalive(#[allow(dead_code)] std::fs::File);

#[cfg(not(any(unix, target_os = "windows")))]
struct BrokerKeepalive;

struct ShmTransport {
    session: ShmGuestSession,
    queues: Vec<Mutex<GuestQueueChannel>>,
    leased_slab_range: Option<(u32, u32)>,
    leased_queue_range: Option<(u32, u32, u32)>,
    _owner_lock: Option<ShmOwnerLock>,
    _broker_keepalive: Option<BrokerKeepalive>,
}

struct StreamTransport {
    stream: Mutex<StreamIo>,
    next_seq: AtomicU64,
}

enum StreamIo {
    Tcp(TcpStream),
    Tls(Box<rustls::StreamOwned<rustls::ClientConnection, TcpStream>>),
    #[cfg(target_os = "linux")]
    Vsock(std::fs::File),
    #[cfg(target_os = "windows")]
    WinVsock(win_vsock::WinVsockStream),
}

impl Read for StreamIo {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Tcp(s) => s.read(buf),
            Self::Tls(s) => s.read(buf),
            #[cfg(target_os = "linux")]
            Self::Vsock(f) => f.read(buf),
            #[cfg(target_os = "windows")]
            Self::WinVsock(s) => s.read(buf),
        }
    }
}

impl Write for StreamIo {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Tcp(s) => s.write(buf),
            Self::Tls(s) => s.write(buf),
            #[cfg(target_os = "linux")]
            Self::Vsock(f) => f.write(buf),
            #[cfg(target_os = "windows")]
            Self::WinVsock(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Tcp(s) => s.flush(),
            Self::Tls(s) => s.flush(),
            #[cfg(target_os = "linux")]
            Self::Vsock(f) => f.flush(),
            #[cfg(target_os = "windows")]
            Self::WinVsock(s) => s.flush(),
        }
    }
}

enum TransportBackend {
    Shm(Box<ShmTransport>),
    Stream(StreamTransport),
}

/// Thread-safe guest transport client shared across a Vulkan instance/device.
pub struct TransportClient {
    backend: TransportBackend,
    local_device_lost: AtomicBool,
    stream_telemetry: StreamTelemetryMirror,
}

impl TransportClient {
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
        Ok(Self {
            backend: TransportBackend::Shm(Box::new(ShmTransport {
                session,
                queues,
                leased_slab_range: None,
                leased_queue_range: None,
                _owner_lock: None,
                _broker_keepalive: None,
            })),
            local_device_lost: AtomicBool::new(false),
            stream_telemetry: StreamTelemetryMirror::default(),
        })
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
                let mut session = ShmGuestSession::attach_existing(region.clone()).or_else(
                    |_| {
                        ShmGuestSession::attach(
                            region,
                            req_feats,
                            lease.queue_count.max(1),
                            DEFAULT_SHM_HANDSHAKE_TIMEOUT,
                        )
                    },
                )?;
                let total_q = session.geometry().queue_count;
                let q_start = lease.queue_start.min(total_q.saturating_sub(1));
                let q_end = lease.queue_start.saturating_add(lease.queue_count).min(total_q);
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
                let client = Self {
                    backend: TransportBackend::Shm(Box::new(ShmTransport {
                        session,
                        queues,
                        leased_slab_range: slab_range,
                        leased_queue_range: queue_range,
                        _owner_lock: None,
                        _broker_keepalive: Some(keepalive),
                    })),
                    local_device_lost: AtomicBool::new(false),
                    stream_telemetry: StreamTelemetryMirror::default(),
                };
                client.send_auth_hello()?;
                return Ok(client);
            }

            // 2. Standalone unbrokered SHM: enforce exclusive `ShmOwnerLock` (`flock`) so two
            // guest processes can NEVER race on the same SPSC `cmd_head` (Spec 02 §7.2).
            let path = discover_shm_path().ok_or(TransportError::Unavailable)?;
            let lock_path = std::env::var("HELIOS_SHM_LOCK_PATH")
                .map(PathBuf::from)
                .unwrap_or_else(|_| {
                    let p = path.clone();
                    let name = p
                        .file_name()
                        .map(|n| format!("{}.helios.lock", n.to_string_lossy()))
                        .unwrap_or_else(|| "helios-shm.lock".to_owned());
                    let run_dir = PathBuf::from("/run/helios");
                    if run_dir.exists() {
                        run_dir.join(name)
                    } else {
                        std::env::temp_dir().join(name)
                    }
                });
            let owner_lock = match ShmOwnerLock::try_acquire(&lock_path) {
                Ok(Some(lock)) => Some(lock),
                Ok(None) => return Err(TransportError::ShmBusyOverflow),
                Err(_) => {
                    // If lock directory isn't writable, fall back to temp dir lock.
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
            let client = Self {
                backend: TransportBackend::Shm(Box::new(ShmTransport {
                    session,
                    queues,
                    leased_slab_range: None,
                    leased_queue_range: None,
                    _owner_lock: owner_lock,
                    _broker_keepalive: None,
                })),
                local_device_lost: AtomicBool::new(false),
                stream_telemetry: StreamTelemetryMirror::default(),
            };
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
                Some((s, c)) => (s.min(total_q.saturating_sub(1)), s.saturating_add(c).min(total_q)),
                None => (0, total_q),
            };
            let mut queues = Vec::new();
            for q in q_start..q_end {
                queues.push(Mutex::new(session.take_queue_channel(q, None)?));
            }
            if queues.is_empty() {
                return Err(TransportError::ShmBusyOverflow);
            }
            let effective_queue_range = leased_queue_range.map(|_| (q_start, queues.len() as u32, total_q));
            let client = Self {
                backend: TransportBackend::Shm(Box::new(ShmTransport {
                    session,
                    queues,
                    leased_slab_range,
                    leased_queue_range: effective_queue_range,
                    _owner_lock: owner_lock,
                    _broker_keepalive: broker_keepalive,
                })),
                local_device_lost: AtomicBool::new(false),
                stream_telemetry: StreamTelemetryMirror::default(),
            };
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
            let client = Self {
                backend: TransportBackend::Stream(StreamTransport {
                    stream: Mutex::new(StreamIo::Vsock(file)),
                    next_seq: AtomicU64::new(1),
                }),
                local_device_lost: AtomicBool::new(false),
                stream_telemetry: StreamTelemetryMirror::default(),
            };
            client.send_auth_hello()?;
            Ok(client)
        }
        #[cfg(target_os = "windows")]
        {
            let sock = win_vsock::WinVsockStream::connect(cid, port)?;
            let client = Self {
                backend: TransportBackend::Stream(StreamTransport {
                    stream: Mutex::new(StreamIo::WinVsock(sock)),
                    next_seq: AtomicU64::new(1),
                }),
                local_device_lost: AtomicBool::new(false),
                stream_telemetry: StreamTelemetryMirror::default(),
            };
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

        let client = Self {
            backend: TransportBackend::Stream(StreamTransport {
                stream: Mutex::new(io),
                next_seq: AtomicU64::new(1),
            }),
            local_device_lost: AtomicBool::new(false),
            stream_telemetry: StreamTelemetryMirror::default(),
        };
        client.send_auth_hello()?;
        Ok(client)
    }

    /// Executes the mandatory pre-auth `OP_CTRL_AUTH_HELLO` (`0x0001`) handshake.
    pub fn send_auth_hello(&self) -> Result<AuthAckResp, TransportError> {
        let vm_id = std::env::var("HELIOS_VM_ID").unwrap_or_else(|_| "local-vm".to_owned());
        let now_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let expires_unix_s = now_s.saturating_add(300);
        let jti = std::env::var("HELIOS_JTI")
            .unwrap_or_else(|_| format!("icd-{}-{}", std::process::id(), now_s));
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
        let (_, resp_bytes) = self.call_sync_on_queue(0, OP_CTRL_AUTH_HELLO, 0, 0, w.as_slice())?;
        let mut r = BinReader::new(&resp_bytes);
        let ack = AuthAckResp::decode(&mut r)?;
        if !ack.accepted {
            return Err(TransportError::AuthRejected(ack.message));
        }
        Ok(ack)
    }

    #[inline]
    pub fn is_shm(&self) -> bool {
        matches!(self.backend, TransportBackend::Shm(_))
    }

    #[inline]
    pub fn queue_count(&self) -> u32 {
        match &self.backend {
            TransportBackend::Shm(s) => s.queues.len() as u32,
            TransportBackend::Stream(_) => 1,
        }
    }

    /// Optional `(slab_start, slab_count)` range leased from `helios-guest-agent`.
    #[inline]
    pub fn leased_slab_range(&self) -> Option<(u32, u32)> {
        match &self.backend {
            TransportBackend::Shm(s) => s.leased_slab_range,
            TransportBackend::Stream(_) => None,
        }
    }

    /// Optional `(queue_start, queue_count, total_queues)` leased from `helios-guest-agent`.
    #[inline]
    pub fn leased_queue_range(&self) -> Option<(u32, u32, u32)> {
        match &self.backend {
            TransportBackend::Shm(s) => s.leased_queue_range,
            TransportBackend::Stream(_) => None,
        }
    }

    /// Selects a striped SPSC queue index for the calling thread.
    pub fn select_thread_queue(&self) -> u16 {
        let count = self.queue_count();
        if count <= 1 {
            return 0;
        }
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        std::thread::current().id().hash(&mut hasher);
        (hasher.finish() % (count as u64)) as u16
    }

    /// Returns `(base_ptr, byte_len)` of the `COHERENT_SHM` heap when backed by SHM.
    pub fn coherent_heap_raw(&self) -> Option<(*mut u8, usize)> {
        match &self.backend {
            TransportBackend::Shm(s) => {
                s.session.coherent_heap_raw().map(|(ptr, _, len)| (ptr, len))
            }
            TransportBackend::Stream(_) => None,
        }
    }

    /// Aliasing-safe `StatusBlockRef<'_>` view over `HostStatusBlock` (C5 fix).
    #[inline]
    pub fn status_block(&self) -> Option<StatusBlockRef<'_>> {
        match &self.backend {
            TransportBackend::Shm(s) => Some(s.session.status_block()),
            TransportBackend::Stream(_) => None,
        }
    }

    #[inline]
    pub fn is_device_lost(&self) -> bool {
        self.local_device_lost.load(Ordering::Acquire)
            || self
                .status_block()
                .map(StatusBlockRef::is_device_lost)
                .unwrap_or(false)
    }

    #[inline]
    pub fn read_sync_slot(&self, slot: u16) -> Option<u64> {
        self.status_block()?.read_sync_slot(slot)
    }

    #[inline]
    pub fn live_vram_budget(&self) -> Option<LiveVramBudget> {
        if let Some(sb) = self.status_block() {
            return Some(LiveVramBudget {
                used_bytes: sb.vram_used_bytes().load(Ordering::Acquire),
                soft_limit_bytes: sb.vram_soft_limit_bytes().load(Ordering::Acquire),
                hard_limit_bytes: sb.vram_hard_limit_bytes().load(Ordering::Acquire),
                pressure_level: sb.vram_pressure_level().load(Ordering::Acquire),
            });
        }
        if self.stream_telemetry.has_vram.load(Ordering::Acquire) {
            return Some(LiveVramBudget {
                used_bytes: self.stream_telemetry.vram_used.load(Ordering::Acquire),
                soft_limit_bytes: self.stream_telemetry.vram_soft.load(Ordering::Acquire),
                hard_limit_bytes: self.stream_telemetry.vram_hard.load(Ordering::Acquire),
                pressure_level: self.stream_telemetry.vram_pressure.load(Ordering::Acquire),
            });
        }
        None
    }

    #[inline]
    pub fn live_present_telemetry(&self) -> Option<LivePresentTelemetry> {
        if let Some(sb) = self.status_block() {
            let id = sb.last_present_complete_id().load(Ordering::Acquire);
            return Some(LivePresentTelemetry {
                last_present_complete_id: id,
                last_present_timestamp_ns: sb.last_present_timestamp_ns().load(Ordering::Acquire),
                encoder_queue_depth: sb.encoder_queue_depth().load(Ordering::Acquire),
                target_refresh_mhz: sb.target_refresh_mhz().load(Ordering::Acquire),
                last_encode_us: sb.last_encode_us().load(Ordering::Acquire),
                pacing_flags: sb.pacing_flags().load(Ordering::Acquire),
                pacing_phase_offset_ns: sb.pacing_phase_offset_ns().load(Ordering::Acquire),
            });
        }
        if self.stream_telemetry.has_present.load(Ordering::Acquire) {
            return Some(LivePresentTelemetry {
                last_present_complete_id: self.stream_telemetry.present_id.load(Ordering::Acquire),
                last_present_timestamp_ns: self
                    .stream_telemetry
                    .present_ts_ns
                    .load(Ordering::Acquire),
                encoder_queue_depth: self.stream_telemetry.encoder_depth.load(Ordering::Acquire),
                target_refresh_mhz: self
                    .stream_telemetry
                    .target_refresh_mhz
                    .load(Ordering::Acquire),
                last_encode_us: self.stream_telemetry.last_encode_us.load(Ordering::Acquire),
                pacing_flags: self.stream_telemetry.pacing_flags.load(Ordering::Acquire),
                pacing_phase_offset_ns: self
                    .stream_telemetry
                    .phase_offset_ns
                    .load(Ordering::Acquire),
            });
        }
        None
    }

    /// Reads `consumed_cmd_seq` for `queue_id` (used for quarantine recycling & cross-queue barriers).
    pub fn consumed_cmd_seq(&self, queue_id: u16) -> u64 {
        match &self.backend {
            TransportBackend::Shm(s) => s
                .queues
                .get(queue_id as usize)
                .map(|m| m.lock().cmd_tx.consumed_seq())
                .unwrap_or(u64::MAX),
            TransportBackend::Stream(_) => u64::MAX,
        }
    }

    /// Emits `OP_CTRL_WAIT_QUEUE_SEQ` (`0x0006`, 16-byte `WaitQueueSeqPayload`) on `queue_id`
    /// if `target_queue != queue_id` and `consumed_cmd_seq(target_queue) < target_seq`.
    pub fn ensure_cross_queue_order(
        &self,
        queue_id: u16,
        context_id: u64,
        target_queue: u16,
        target_seq: u64,
    ) -> Result<(), TransportError> {
        if target_queue == queue_id || target_seq == 0 {
            return Ok(());
        }
        if self.consumed_cmd_seq(target_queue) >= target_seq {
            return Ok(());
        }
        let payload = WaitQueueSeqPayload {
            target_queue,
            _pad: [0; 6],
            target_seq,
        };
        let _ = self.send_async_on_queue(
            queue_id,
            OP_CTRL_WAIT_QUEUE_SEQ,
            0,
            context_id,
            bytemuck::bytes_of(&payload),
        )?;
        Ok(())
    }

    /// Dispatches a host-to-guest out-of-band `FLAG_ASYNC_EVENT` packet (C3 fix) and returns
    /// an optional `VramPressureAck` payload to send back to the host.
    fn handle_async_event(&self, opcode: u16, body: &[u8]) -> Option<VramPressureAck> {
        match opcode {
            OP_EVT_DEVICE_LOST => {
                self.local_device_lost.store(true, Ordering::Release);
                log::error!("helios-vk-icd: host signaled OP_EVT_DEVICE_LOST");
                None
            }
            OP_EVT_ASYNC_ERROR => {
                if body.len() >= core::mem::size_of::<AsyncErrorEventPayload>() {
                    let ev: AsyncErrorEventPayload = bytemuck::pod_read_unaligned(
                        &body[..core::mem::size_of::<AsyncErrorEventPayload>()],
                    );
                    log::warn!(
                        "helios-vk-icd: async error vk_result={} op={:#06x} seq={} handle={:#x}",
                        ev.vk_result,
                        ev.opcode,
                        ev.cmd_seq,
                        ev.failed_handle
                    );
                    if ev.severity >= ASYNC_ERR_SEVERITY_DEVICE_LOST {
                        self.local_device_lost.store(true, Ordering::Release);
                    }
                }
                None
            }
            OP_EVT_VRAM_PRESSURE => {
                if body.len() >= core::mem::size_of::<VramPressureEvent>() {
                    let ev: VramPressureEvent = bytemuck::pod_read_unaligned(
                        &body[..core::mem::size_of::<VramPressureEvent>()],
                    );
                    self.stream_telemetry
                        .vram_used
                        .store(ev.vram_used_bytes, Ordering::Relaxed);
                    self.stream_telemetry
                        .vram_soft
                        .store(ev.vram_soft_limit_bytes, Ordering::Relaxed);
                    self.stream_telemetry
                        .vram_hard
                        .store(ev.vram_hard_limit_bytes, Ordering::Relaxed);
                    self.stream_telemetry
                        .vram_pressure
                        .store(ev.level, Ordering::Relaxed);
                    self.stream_telemetry
                        .has_vram
                        .store(true, Ordering::Release);
                    log::debug!(
                        "helios-vk-icd: VRAM pressure event seq={} level={} used={} soft={}",
                        ev.pressure_seq,
                        ev.level,
                        ev.vram_used_bytes,
                        ev.vram_soft_limit_bytes
                    );
                    return Some(VramPressureAck {
                        pressure_seq: ev.pressure_seq,
                        reclaimed_bytes: 0,
                    });
                }
                None
            }
            OP_EVT_PRESENT_COMPLETE => {
                if body.len() >= core::mem::size_of::<PresentCompleteEvent>() {
                    let ev: PresentCompleteEvent = bytemuck::pod_read_unaligned(
                        &body[..core::mem::size_of::<PresentCompleteEvent>()],
                    );
                    self.stream_telemetry
                        .present_id
                        .store(ev.present_id, Ordering::Relaxed);
                    self.stream_telemetry
                        .present_ts_ns
                        .store(ev.encode_complete_ns, Ordering::Relaxed);
                    self.stream_telemetry
                        .encoder_depth
                        .store(ev.encoder_queue_depth, Ordering::Relaxed);
                    self.stream_telemetry
                        .target_refresh_mhz
                        .store(ev.target_refresh_mhz, Ordering::Relaxed);
                    self.stream_telemetry
                        .last_encode_us
                        .store(ev.last_encode_us, Ordering::Relaxed);
                    self.stream_telemetry
                        .pacing_flags
                        .store(ev.pacing_flags, Ordering::Relaxed);
                    self.stream_telemetry
                        .phase_offset_ns
                        .store(ev.pacing_phase_offset_ns, Ordering::Relaxed);
                    self.stream_telemetry
                        .has_present
                        .store(true, Ordering::Release);
                }
                None
            }
            _ => None,
        }
    }

    /// Enqueues a Class B fire-and-forget command on the specified queue (0 round-trips!).
    /// Returns `(queue_id, seq_id)` for causal dependency & quarantine tracking.
    pub fn send_async_on_queue(
        &self,
        queue_id: u16,
        opcode: u16,
        flags: u16,
        context_id: u64,
        payload: &[u8],
    ) -> Result<(u16, u64), TransportError> {
        match &self.backend {
            TransportBackend::Shm(shm) => {
                let idx = (queue_id as usize) % shm.queues.len();
                let mut ch = shm.queues[idx].lock();
                let seq = ch.cmd_tx.alloc_seq();
                push_shm_packet(&mut ch, opcode, flags, seq, context_id, payload)?;
                Ok((idx as u16, seq))
            }
            TransportBackend::Stream(st) => {
                let seq = st.next_seq.fetch_add(1, Ordering::Relaxed);
                let mut io = st.stream.lock();
                write_stream_packet(&mut *io, opcode, flags, seq, context_id, payload, false)?;
                Ok((0, seq))
            }
        }
    }

    /// Convenience fire-and-forget send on the calling thread's striped queue.
    pub fn send_async(
        &self,
        opcode: u16,
        flags: u16,
        context_id: u64,
        payload: &[u8],
    ) -> Result<(u16, u64), TransportError> {
        let q = self.select_thread_queue();
        self.send_async_on_queue(q, opcode, flags, context_id, payload)
    }

    /// Executes a Class C synchronous round-trip (`FLAG_SYNC_REPLY`) on `queue_id` and waits for
    /// the matching completion packet, properly dispatching out-of-band `FLAG_ASYNC_EVENT` /
    /// `seq_id == 0` events instead of misinterpreting them as the sync reply (C3 fix).
    pub fn call_sync_on_queue(
        &self,
        queue_id: u16,
        opcode: u16,
        extra_flags: u16,
        context_id: u64,
        payload: &[u8],
    ) -> Result<(HeliosPacketHeader, Vec<u8>), TransportError> {
        let flags = extra_flags | FLAG_SYNC_REPLY;
        match &self.backend {
            TransportBackend::Shm(shm) => {
                let idx = (queue_id as usize) % shm.queues.len();
                let mut ch = shm.queues[idx].lock();
                let seq = ch.cmd_tx.alloc_seq();
                push_shm_packet(&mut ch, opcode, flags, seq, context_id, payload)?;

                let mut raw = Vec::new();
                loop {
                    let hdr = ch
                        .comp_rx
                        .pop_blocking(&mut raw, Some(DEFAULT_SYNC_TIMEOUT))
                        .map_err(TransportError::ShmFault)?
                        .ok_or(TransportError::Timeout)?;
                    let body = extract_shm_reply_body(&mut ch, &hdr, &raw)?;
                    // C3 fix: out-of-band async events carry `FLAG_ASYNC_EVENT` or `seq_id == 0`.
                    if (hdr.flags & FLAG_ASYNC_EVENT) != 0 || hdr.seq_id == 0 {
                        if let Some(ack) = self.handle_async_event(hdr.opcode, &body) {
                            let ack_seq = ch.cmd_tx.alloc_seq();
                            let _ = push_shm_packet(
                                &mut ch,
                                OP_EVT_VRAM_PRESSURE_ACK,
                                0,
                                ack_seq,
                                hdr.context_id,
                                bytemuck::bytes_of(&ack),
                            );
                        }
                        continue;
                    }
                    if hdr.seq_id != seq {
                        continue;
                    }
                    if (hdr.flags & FLAG_ERROR) != 0 {
                        return Err(TransportError::HostError {
                            opcode: hdr.opcode,
                            flags: hdr.flags,
                            payload: body,
                        });
                    }
                    return Ok((hdr, body));
                }
            }
            TransportBackend::Stream(st) => {
                let seq = st.next_seq.fetch_add(1, Ordering::Relaxed);
                let mut io = st.stream.lock();
                write_stream_packet(&mut *io, opcode, flags, seq, context_id, payload, false)?;
                let mut body = Vec::new();
                loop {
                    let hdr =
                        read_stream_packet(&mut *io, DEFAULT_POST_AUTH_LIMIT, false, &mut body)
                            .map_err(|e| match e {
                                helios_proto::stream::StreamReadError::Io(ioe) => {
                                    TransportError::Io(ioe)
                                }
                                helios_proto::stream::StreamReadError::Proto(pe) => {
                                    TransportError::Proto(pe)
                                }
                            })?;
                    if (hdr.flags & FLAG_ASYNC_EVENT) != 0 || hdr.seq_id == 0 {
                        if let Some(ack) = self.handle_async_event(hdr.opcode, &body) {
                            let ack_seq = st.next_seq.fetch_add(1, Ordering::Relaxed);
                            let _ = write_stream_packet(
                                &mut *io,
                                OP_EVT_VRAM_PRESSURE_ACK,
                                0,
                                ack_seq,
                                hdr.context_id,
                                bytemuck::bytes_of(&ack),
                                false,
                            );
                        }
                        continue;
                    }
                    if hdr.seq_id != seq {
                        continue;
                    }
                    if (hdr.flags & FLAG_ERROR) != 0 {
                        return Err(TransportError::HostError {
                            opcode: hdr.opcode,
                            flags: hdr.flags,
                            payload: body,
                        });
                    }
                    return Ok((hdr, body));
                }
            }
        }
    }

    pub fn call_sync(
        &self,
        opcode: u16,
        extra_flags: u16,
        context_id: u64,
        payload: &[u8],
    ) -> Result<(HeliosPacketHeader, Vec<u8>), TransportError> {
        let q = self.select_thread_queue();
        self.call_sync_on_queue(q, opcode, extra_flags, context_id, payload)
    }
}

fn push_shm_packet(
    ch: &mut GuestQueueChannel,
    opcode: u16,
    flags: u16,
    seq: u64,
    context_id: u64,
    payload: &[u8],
) -> Result<(), TransportError> {
    let max_inline = ch.cmd_tx.max_inline_packet_bytes() as usize;
    let aligned_total = helios_shm::align_up_8(HeliosPacketHeader::SIZE + payload.len());
    if aligned_total <= max_inline {
        ch.cmd_tx.push_blocking(
            opcode,
            flags,
            seq,
            context_id,
            payload,
            Some(DEFAULT_SYNC_TIMEOUT),
        )?;
        return Ok(());
    }
    // Canonical C2 Bulk Arena spillover: ring payload is strictly the 16-byte `BulkArenaRef`.
    let Some(bulk_tx) = ch.bulk_tx.as_mut() else {
        return Err(TransportError::Shm(ShmError::PacketTooLarge {
            size: aligned_total as u64,
            max: max_inline as u64,
        }));
    };
    let bulk_ref = bulk_tx.write_blocking(payload, Some(DEFAULT_SYNC_TIMEOUT))?;
    let ref_bytes = encode_bulk_ref(&bulk_ref);
    ch.cmd_tx.push_blocking(
        opcode,
        flags | FLAG_BULK_REF,
        seq,
        context_id,
        &ref_bytes,
        Some(DEFAULT_SYNC_TIMEOUT),
    )?;
    Ok(())
}

fn extract_shm_reply_body(
    ch: &mut GuestQueueChannel,
    hdr: &HeliosPacketHeader,
    raw: &[u8],
) -> Result<Vec<u8>, TransportError> {
    let body_slice = raw.get(HeliosPacketHeader::SIZE..).unwrap_or(&[]);
    if (hdr.flags & FLAG_BULK_REF) != 0 {
        let bulk_ref = decode_bulk_ref(body_slice)
            .map_err(|_| TransportError::ShmFault(helios_shm::ShmFault::MalformedPacket))?;
        let Some(bulk_rx) = ch.bulk_rx.as_mut() else {
            return Err(TransportError::ShmFault(
                helios_shm::ShmFault::MalformedPacket,
            ));
        };
        let mut out = Vec::new();
        bulk_rx
            .read_copy_out(&bulk_ref, &mut out)
            .map_err(TransportError::ShmFault)?;
        Ok(out)
    } else {
        Ok(body_slice.to_vec())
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
    let server_name = rustls::pki_types::ServerName::try_from(server_name_str.clone())
        .map_err(|e| TransportError::Tls(format!("invalid server name '{server_name_str}': {e}")))?;
    let conn = rustls::ClientConnection::new(Arc::new(config), server_name)
        .map_err(|e| TransportError::Tls(format!("TLS client init failed: {e}")))?;
    Ok(rustls::StreamOwned::new(conn, sock))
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
        let n = libc::recvmsg(stream.as_raw_fd(), &mut msg, 0);
        if n <= 0 {
            return Some(Err(TransportError::Io(std::io::Error::last_os_error())));
        }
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
        Ok(region) => Some(Ok((region, lease, BrokerKeepalive(stream)))),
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
    Some(Ok((lease, BrokerKeepalive(pipe))))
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
        Ok(std::fs::File::from_raw_fd(fd))
    }
}

/// Windows `virtio-win` `viosock.sys` (`AF_VSOCK`) Winsock2 client (C6 fix).
#[cfg(target_os = "windows")]
mod win_vsock {
    use super::TransportError;
    use std::io::{Read, Write};
    use std::sync::Once;

    const AF_VSOCK_DEFAULT: i32 = 40;
    const SOCK_STREAM: i32 = 1;
    const INVALID_SOCKET: usize = usize::MAX;
    const SOCKET_ERROR: i32 = -1;

    #[repr(C)]
    struct WsaData {
        data: [u8; 512],
    }

    #[repr(C)]
    struct SockAddrVm {
        svm_family: u16,
        svm_reserved1: u16,
        svm_port: u32,
        svm_cid: u32,
    }

    #[link(name = "ws2_32")]
    unsafe extern "system" {
        fn WSAStartup(w_version_requested: u16, lp_wsa_data: *mut WsaData) -> i32;
        fn socket(af: i32, ty: i32, protocol: i32) -> usize;
        fn connect(s: usize, name: *const SockAddrVm, namelen: i32) -> i32;
        fn recv(s: usize, buf: *mut u8, len: i32, flags: i32) -> i32;
        fn send(s: usize, buf: *const u8, len: i32, flags: i32) -> i32;
        fn closesocket(s: usize) -> i32;
        fn WSAGetLastError() -> i32;
    }

    fn ensure_winsock_init() {
        static INIT: Once = Once::new();
        INIT.call_once(|| {
            let mut wsa = WsaData { data: [0u8; 512] };
            // SAFETY: Standard Winsock 2.2 process initialization.
            unsafe {
                let _ = WSAStartup(0x0202, &mut wsa);
            }
        });
    }

    pub struct WinVsockStream {
        sock: usize,
    }

    impl WinVsockStream {
        pub fn connect(cid: u32, port: u32) -> Result<Self, TransportError> {
            ensure_winsock_init();
            let af = std::env::var("HELIOS_VSOCK_AF")
                .ok()
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(AF_VSOCK_DEFAULT);
            // SAFETY: Standard Winsock2 `socket` + `connect` over `viosock.sys` `AF_VSOCK`.
            unsafe {
                let s = socket(af, SOCK_STREAM, 0);
                if s == INVALID_SOCKET {
                    let code = WSAGetLastError();
                    return Err(TransportError::Io(std::io::Error::from_raw_os_error(code)));
                }
                let addr = SockAddrVm {
                    svm_family: af as u16,
                    svm_reserved1: 0,
                    svm_port: port,
                    svm_cid: cid,
                };
                if connect(s, &addr, core::mem::size_of::<SockAddrVm>() as i32) == SOCKET_ERROR {
                    let code = WSAGetLastError();
                    let _ = closesocket(s);
                    return Err(TransportError::Io(std::io::Error::from_raw_os_error(code)));
                }
                Ok(Self { sock: s })
            }
        }
    }

    impl Read for WinVsockStream {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let cap = buf.len().min(i32::MAX as usize) as i32;
            // SAFETY: `buf` is valid for `cap` writable bytes.
            let n = unsafe { recv(self.sock, buf.as_mut_ptr(), cap, 0) };
            if n < 0 {
                let code = unsafe { WSAGetLastError() };
                Err(std::io::Error::from_raw_os_error(code))
            } else {
                Ok(n as usize)
            }
        }
    }

    impl Write for WinVsockStream {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            let cap = buf.len().min(i32::MAX as usize) as i32;
            // SAFETY: `buf` is valid for `cap` readable bytes.
            let n = unsafe { send(self.sock, buf.as_ptr(), cap, 0) };
            if n < 0 {
                let code = unsafe { WSAGetLastError() };
                Err(std::io::Error::from_raw_os_error(code))
            } else {
                Ok(n as usize)
            }
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Drop for WinVsockStream {
        fn drop(&mut self) {
            if self.sock != INVALID_SOCKET {
                // SAFETY: `self.sock` is an owned Winsock2 socket handle.
                unsafe {
                    let _ = closesocket(self.sock);
                }
                self.sock = INVALID_SOCKET;
            }
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use helios_proto::opcodes::OP_CTRL_PING;
    use helios_shm::layout::ShmLayoutConfig;
    use helios_shm::region::ShmHostSession;
    use std::thread;

    #[test]
    fn c3_async_events_do_not_hijack_sync_reply_and_c2_bulk_roundtrip() {
        let mut cfg = ShmLayoutConfig::compact_for_testing(1);
        cfg.total_shm_size = 16 * 1024 * 1024;
        cfg.host_features = FEAT_BULK_ARENA | FEAT_VRAM_PRESSURE;
        let region = ShmRegion::create_memfd("helios-c2-c3-test", cfg.total_shm_size).unwrap();
        let guest_region = region.clone();
        let mut host = ShmHostSession::init(region, cfg).unwrap();

        let host_thread = thread::spawn(move || {
            let _ = host
                .wait_guest_handshake(Duration::from_secs(3))
                .expect("handshake");
            let mut ch = host.take_queue_channel(0, None).unwrap();
            let mut raw = Vec::new();

            // Receive large C2 bulk ping (> max_inline_packet_bytes)
            let hdr = ch
                .cmd_rx
                .pop_blocking(&mut raw, Some(Duration::from_secs(3)))
                .unwrap()
                .unwrap();
            assert_eq!(hdr.opcode, OP_CTRL_PING);
            assert_ne!(hdr.flags & FLAG_BULK_REF, 0);
            let bulk_ref = decode_bulk_ref(&raw[HeliosPacketHeader::SIZE..]).unwrap();
            let mut payload = Vec::new();
            ch.bulk_rx
                .as_mut()
                .unwrap()
                .read_copy_out(&bulk_ref, &mut payload)
                .unwrap();
            assert_eq!(payload.len(), 24_576);

            // Inject an out-of-band `OP_EVT_VRAM_PRESSURE` (seq_id=0, FLAG_ASYNC_EVENT)
            // BEFORE sending the real sync reply!
            let pressure = VramPressureEvent {
                pressure_seq: 99,
                vram_used_bytes: 1_000,
                vram_soft_limit_bytes: 2_000,
                vram_hard_limit_bytes: 4_000,
                target_reclaim_bytes: 500,
                level: 1,
                deadline_ms: 50,
            };
            ch.comp_tx
                .push_blocking(
                    OP_EVT_VRAM_PRESSURE,
                    FLAG_ASYNC_EVENT,
                    0,
                    0,
                    bytemuck::bytes_of(&pressure),
                    None,
                )
                .unwrap();

            // Send large C2 bulk reply back to guest
            let reply_ref = ch
                .bulk_tx
                .as_mut()
                .unwrap()
                .write_blocking(&payload, Some(Duration::from_secs(3)))
                .unwrap();
            let ref_bytes = encode_bulk_ref(&reply_ref);
            ch.comp_tx
                .push_blocking(hdr.opcode, FLAG_BULK_REF, hdr.seq_id, 0, &ref_bytes, None)
                .unwrap();

            // Verify guest sent `OP_EVT_VRAM_PRESSURE_ACK` with `pressure_seq == 99`!
            let ack_hdr = ch
                .cmd_rx
                .pop_blocking(&mut raw, Some(Duration::from_secs(3)))
                .unwrap()
                .unwrap();
            assert_eq!(ack_hdr.opcode, OP_EVT_VRAM_PRESSURE_ACK);
            let ack: VramPressureAck = bytemuck::pod_read_unaligned(
                &raw[HeliosPacketHeader::SIZE
                    ..HeliosPacketHeader::SIZE + core::mem::size_of::<VramPressureAck>()],
            );
            assert_eq!(ack.pressure_seq, 99);
        });

        let guest = ShmGuestSession::attach(
            guest_region,
            FEAT_BULK_ARENA | FEAT_VRAM_PRESSURE,
            1,
            Duration::from_secs(3),
        )
        .unwrap();
        let client = TransportClient::from_shm_session(guest).unwrap();
        let big = vec![0xCDu8; 24_576];
        let (rhdr, rbody) = client
            .call_sync_on_queue(0, OP_CTRL_PING, 0, 0, &big)
            .expect("sync call must skip async event and decode bulk reply");
        assert_eq!(rhdr.opcode, OP_CTRL_PING);
        assert_eq!(rbody.len(), 24_576);
        assert!(rbody.iter().all(|&b| b == 0xCD));

        host_thread.join().unwrap();
    }
}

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
    #[error("host SHM session restarted or shut down (device lost)")]
    DeviceLost,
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
const BROKER_ONDEMAND_SLAB_MARKER: u32 = u32::MAX;
#[cfg(unix)]
const BROKER_CHUNK_MAGIC: [u8; 4] = *b"HLBC";
#[cfg(unix)]
const BROKER_CHUNK_OP_ACQUIRE: u32 = 1;
#[cfg(unix)]
const BROKER_CHUNK_OP_RELEASE: u32 = 2;
#[cfg(unix)]
const BROKER_CHUNK_STATUS_GRANTED: u32 = 0;
#[cfg(unix)]
const SUB_SLAB_CHUNK_SIZE: u64 = 8 * 1024 * 1024;

#[cfg(unix)]
struct BrokerKeepalive(std::sync::Arc<Mutex<std::os::unix::net::UnixStream>>);

#[cfg(target_os = "windows")]
struct BrokerKeepalive(#[allow(dead_code)] std::fs::File);

#[cfg(not(any(unix, target_os = "windows")))]
struct BrokerKeepalive;

struct ShmTransport {
    session: ShmGuestSession,
    queues: Vec<Mutex<GuestQueueChannel>>,
    last_sent_seq: Vec<AtomicU64>,
    leased_slab_range: Option<(u32, u32)>,
    leased_queue_range: Option<(u32, u32, u32)>,
    _owner_lock: Option<ShmOwnerLock>,
    _broker_keepalive: Option<BrokerKeepalive>,
}

struct StreamTransport {
    stream: Mutex<StreamIo>,
    next_seq: AtomicU64,
    broken: AtomicBool,
}

enum StreamIo {
    Tcp(TcpStream),
    Tls(Box<rustls::StreamOwned<rustls::ClientConnection, TcpStream>>),
    #[cfg(target_os = "linux")]
    Vsock(std::fs::File),
    #[cfg(target_os = "windows")]
    WinVsock(win_vsock::WinVsockStream),
}

impl StreamIo {
    fn set_read_timeout(&self, timeout: Option<Duration>) {
        match self {
            Self::Tcp(s) => {
                let _ = s.set_read_timeout(timeout);
            }
            Self::Tls(s) => {
                let _ = s.get_ref().set_read_timeout(timeout);
            }
            #[cfg(target_os = "linux")]
            Self::Vsock(f) => {
                use std::os::fd::AsRawFd;
                let tv = match timeout {
                    Some(d) => libc::timeval {
                        tv_sec: d.as_secs().min(i64::MAX as u64) as libc::time_t,
                        tv_usec: d.subsec_micros() as libc::suseconds_t,
                    },
                    None => libc::timeval {
                        tv_sec: 0,
                        tv_usec: 0,
                    },
                };
                // SAFETY: `f` is a valid AF_VSOCK socket FD.
                unsafe {
                    libc::setsockopt(
                        f.as_raw_fd(),
                        libc::SOL_SOCKET,
                        libc::SO_RCVTIMEO,
                        (&tv as *const libc::timeval).cast(),
                        core::mem::size_of::<libc::timeval>() as libc::socklen_t,
                    );
                }
            }
            #[cfg(target_os = "windows")]
            Self::WinVsock(s) => {
                s.set_read_timeout(timeout);
            }
        }
    }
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

/// Thread-safe guest transport client shared across all Vulkan instances/devices in a process.
pub struct TransportClient {
    backend: TransportBackend,
    local_device_lost: AtomicBool,
    stream_telemetry: StreamTelemetryMirror,
    shared_shm_pool: Mutex<Option<std::sync::Arc<Mutex<crate::memory::SharedShmPool>>>>,
    shared_sync_slots: std::sync::Arc<Mutex<crate::handles::SharedSyncSlotPool>>,
}

static PROCESS_SHARED_TRANSPORT: Mutex<Option<std::sync::Weak<TransportClient>>> = Mutex::new(None);

fn build_sync_slot_pool(
    leased_queue_range: Option<(u32, u32, u32)>,
) -> std::sync::Arc<Mutex<crate::handles::SharedSyncSlotPool>> {
    let (s_start, s_end) = match leased_queue_range {
        Some((q_start, q_count, total_q)) if total_q > 0 => {
            let stride = crate::handles::GUEST_SYNC_SLOT_LIMIT / (total_q as u16).max(1);
            let s_start = (q_start as u16).saturating_mul(stride);
            let s_end = s_start
                .saturating_add((q_count as u16).max(1).saturating_mul(stride))
                .min(crate::handles::GUEST_SYNC_SLOT_LIMIT);
            (s_start, s_end)
        }
        _ => (0, crate::handles::GUEST_SYNC_SLOT_LIMIT),
    };
    std::sync::Arc::new(Mutex::new(crate::handles::SharedSyncSlotPool::new(
        s_start, s_end,
    )))
}

impl TransportClient {
    fn from_backend(backend: TransportBackend) -> Self {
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
    /// chunks (`slab_start == u32::MAX, slab_count == 0` over the persistent broker socket).
    pub fn supports_ondemand_chunks(&self) -> bool {
        #[cfg(unix)]
        {
            matches!(
                &self.backend,
                TransportBackend::Shm(s)
                    if s.leased_slab_range == Some((BROKER_ONDEMAND_SLAB_MARKER, 0))
                        && s._broker_keepalive.is_some()
            )
        }
        #[cfg(not(unix))]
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

        #[cfg(unix)]
        let (acquirer, releaser): (
            Option<crate::memory::ShmChunkAcquirer>,
            Option<crate::memory::ShmChunkReleaser>,
        ) = if ondemand {
            if let TransportBackend::Shm(ref s) = self.backend {
                if let Some(ref bk) = s._broker_keepalive {
                    let sock_acq = std::sync::Arc::clone(&bk.0);
                    let sock_rel = std::sync::Arc::clone(&bk.0);
                    let acq: crate::memory::ShmChunkAcquirer =
                        std::sync::Arc::new(move |min_bytes: u64| {
                            let mut st = sock_acq.lock();
                            let mut req = [0u8; 16];
                            req[0..4].copy_from_slice(&BROKER_CHUNK_MAGIC);
                            req[4..8].copy_from_slice(&BROKER_CHUNK_OP_ACQUIRE.to_le_bytes());
                            req[8..12].copy_from_slice(&(min_bytes.min(u32::MAX as u64) as u32).to_le_bytes());
                            if st.write_all(&req).is_err() {
                                return None;
                            }
                            let mut resp = [0u8; 16];
                            if st.read_exact(&mut resp).is_err() {
                                return None;
                            }
                            if resp[0..4] != BROKER_CHUNK_MAGIC {
                                return None;
                            }
                            let status = u32::from_le_bytes([resp[4], resp[5], resp[6], resp[7]]);
                            if status != BROKER_CHUNK_STATUS_GRANTED {
                                return None;
                            }
                            let slab_id = u16::from_le_bytes([resp[8], resp[9]]);
                            let chunk_count = u16::from_le_bytes([resp[10], resp[11]]);
                            let base_offset =
                                u32::from_le_bytes([resp[12], resp[13], resp[14], resp[15]]) as u64;
                            let size = (chunk_count as u64).saturating_mul(SUB_SLAB_CHUNK_SIZE);
                            (size > 0).then_some((slab_id, base_offset, size))
                        });
                    let rel: crate::memory::ShmChunkReleaser =
                        std::sync::Arc::new(move |slab_id: u16, base_offset: u64, size: u64| {
                            let chunk_count = (size / SUB_SLAB_CHUNK_SIZE) as u16;
                            if chunk_count == 0 {
                                return;
                            }
                            let mut st = sock_rel.lock();
                            let mut req = [0u8; 16];
                            req[0..4].copy_from_slice(&BROKER_CHUNK_MAGIC);
                            req[4..8].copy_from_slice(&BROKER_CHUNK_OP_RELEASE.to_le_bytes());
                            let arg0 = (slab_id as u32) | ((chunk_count as u32) << 16);
                            req[8..12].copy_from_slice(&arg0.to_le_bytes());
                            req[12..16].copy_from_slice(&(base_offset as u32).to_le_bytes());
                            if st.write_all(&req).is_ok() {
                                let mut resp = [0u8; 16];
                                let _ = st.read_exact(&mut resp);
                            }
                        });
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
        #[cfg(not(unix))]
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
        Ok(Self::from_backend(TransportBackend::Shm(Box::new(ShmTransport {
            session,
            queues,
            last_sent_seq,
            leased_slab_range: None,
            leased_queue_range: None,
            _owner_lock: None,
            _broker_keepalive: None,
        }))))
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
                stream: Mutex::new(StreamIo::Vsock(file)),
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
                stream: Mutex::new(StreamIo::WinVsock(sock)),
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
            stream: Mutex::new(io),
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

    /// Translates a process-local queue index into the host's global SHM queue ID
    /// (`q_start + local_queue` when brokered, or `local_queue` when standalone/stream).
    #[inline]
    pub fn global_queue_id(&self, local_queue: u16) -> u16 {
        match self.leased_queue_range() {
            Some((q_start, _, _)) => (q_start as u16).saturating_add(local_queue),
            None => local_queue,
        }
    }

    /// Returns the maximum single-packet payload size supported by this transport (accounting for
    /// SHM G2H/H2G bulk arena capacity vs 16 MiB stream framing).
    #[inline]
    pub fn max_transfer_chunk_bytes(&self) -> usize {
        match &self.backend {
            TransportBackend::Shm(_) => 512 * 1024,
            TransportBackend::Stream(_) => 8 * 1024 * 1024,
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
        if self.local_device_lost.load(Ordering::Acquire) {
            return true;
        }
        if let TransportBackend::Shm(ref s) = self.backend {
            if s.session.is_host_session_stale() || s.session.status_block().is_device_lost() {
                self.local_device_lost.store(true, Ordering::Release);
                return true;
            }
        }
        false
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
    /// Translates local `target_queue` to global SHM queue ID (`q_start + target_queue`) on the wire.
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
        let global_target = self.global_queue_id(target_queue);
        let payload = WaitQueueSeqPayload {
            target_queue: global_target,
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

    /// Emits `OP_CTRL_WAIT_QUEUE_SEQ` on `queue_id` for every other local SHM queue that has
    /// sent commands not yet consumed by the host. Used by `vkQueueWaitIdle` / `vkDeviceWaitIdle`
    /// so all async `vkQueueSubmit` packets striped onto other queues finish before waiting.
    pub fn barrier_all_queues_on(&self, queue_id: u16, context_id: u64) {
        let TransportBackend::Shm(shm) = &self.backend else {
            return;
        };
        let target_idx = (queue_id as usize) % shm.queues.len();
        for (other_idx, seq_atom) in shm.last_sent_seq.iter().enumerate() {
            if other_idx == target_idx {
                continue;
            }
            let last_seq = seq_atom.load(Ordering::Acquire);
            if last_seq > 0 {
                let _ = self.ensure_cross_queue_order(
                    target_idx as u16,
                    context_id,
                    other_idx as u16,
                    last_seq,
                );
            }
        }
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
                if self.is_device_lost() {
                    return Err(TransportError::DeviceLost);
                }
                let idx = (queue_id as usize) % shm.queues.len();
                let mut ch = shm.queues[idx].lock();
                let seq = ch.cmd_tx.alloc_seq();
                push_shm_packet(&shm.session, &mut ch, opcode, flags, seq, context_id, payload)?;
                shm.last_sent_seq[idx].fetch_max(seq, Ordering::Release);
                Ok((idx as u16, seq))
            }
            TransportBackend::Stream(st) => {
                if st.broken.load(Ordering::Acquire) {
                    return Err(TransportError::Io(std::io::Error::new(
                        std::io::ErrorKind::BrokenPipe,
                        "stream transport disconnected",
                    )));
                }
                let seq = st.next_seq.fetch_add(1, Ordering::Relaxed);
                let mut io = st.stream.lock();
                if let Err(e) = write_stream_packet(&mut *io, opcode, flags, seq, context_id, payload, false) {
                    st.broken.store(true, Ordering::Release);
                    self.local_device_lost.store(true, Ordering::Release);
                    return Err(TransportError::Io(e));
                }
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

    /// Executes a Class C synchronous round-trip (`FLAG_SYNC_REPLY`) on `queue_id` with the default
    /// 10-second timeout.
    pub fn call_sync_on_queue(
        &self,
        queue_id: u16,
        opcode: u16,
        extra_flags: u16,
        context_id: u64,
        payload: &[u8],
    ) -> Result<(HeliosPacketHeader, Vec<u8>), TransportError> {
        self.call_sync_on_queue_with_timeout(
            queue_id,
            opcode,
            extra_flags,
            context_id,
            payload,
            Some(DEFAULT_SYNC_TIMEOUT),
        )
    }

    /// Executes a Class C synchronous round-trip (`FLAG_SYNC_REPLY`) on `queue_id` with an explicit
    /// timeout (`None` = infinite wait with periodic host heartbeat / device-lost checks so long
    /// GPU waits like `vkWaitForFences(u64::MAX)` or `vkDeviceWaitIdle` never falsely time out!).
    pub fn call_sync_on_queue_with_timeout(
        &self,
        queue_id: u16,
        opcode: u16,
        extra_flags: u16,
        context_id: u64,
        payload: &[u8],
        timeout: Option<Duration>,
    ) -> Result<(HeliosPacketHeader, Vec<u8>), TransportError> {
        let flags = extra_flags | FLAG_SYNC_REPLY;
        match &self.backend {
            TransportBackend::Shm(shm) => {
                if self.is_device_lost() {
                    return Err(TransportError::DeviceLost);
                }
                let idx = (queue_id as usize) % shm.queues.len();
                let mut ch = shm.queues[idx].lock();
                let seq = ch.cmd_tx.alloc_seq();
                push_shm_packet(&shm.session, &mut ch, opcode, flags, seq, context_id, payload)?;
                shm.last_sent_seq[idx].fetch_max(seq, Ordering::Release);

                let deadline = timeout.and_then(|t| std::time::Instant::now().checked_add(t));
                let mut last_hb = shm
                    .session
                    .status_block()
                    .host_heartbeat_ns()
                    .load(Ordering::Acquire);
                let mut hb_stale_since = std::time::Instant::now();
                let mut raw = Vec::new();
                let mut assembled: Vec<u8> = Vec::new();
                loop {
                    if self.is_device_lost() {
                        return Err(TransportError::DeviceLost);
                    }
                    let poll_slice = match deadline {
                        Some(dl) => {
                            let rem = dl.saturating_duration_since(std::time::Instant::now());
                            if rem.is_zero() {
                                return Err(TransportError::Timeout);
                            }
                            rem.min(Duration::from_millis(25))
                        }
                        None => Duration::from_millis(25),
                    };
                    let maybe_hdr = ch
                        .comp_rx
                        .pop_blocking(&mut raw, Some(poll_slice))
                        .map_err(TransportError::ShmFault)?;
                    let Some(hdr) = maybe_hdr else {
                        if self.is_device_lost() {
                            return Err(TransportError::DeviceLost);
                        }
                        if let Some(dl) = deadline {
                            if std::time::Instant::now() >= dl {
                                return Err(TransportError::Timeout);
                            }
                        } else {
                            // For infinite waits, verify host heartbeat is still ticking (when active).
                            let cur_hb = shm
                                .session
                                .status_block()
                                .host_heartbeat_ns()
                                .load(Ordering::Acquire);
                            if cur_hb != last_hb {
                                last_hb = cur_hb;
                                hb_stale_since = std::time::Instant::now();
                            } else if last_hb != 0
                                && hb_stale_since.elapsed() > Duration::from_secs(15)
                            {
                                self.local_device_lost.store(true, Ordering::Release);
                                return Err(TransportError::Timeout);
                            }
                        }
                        continue;
                    };
                    let body = extract_shm_reply_body(&mut ch, &hdr, &raw)?;
                    // C3 fix: out-of-band async events carry `FLAG_ASYNC_EVENT` or `seq_id == 0`.
                    if (hdr.flags & FLAG_ASYNC_EVENT) != 0 || hdr.seq_id == 0 {
                        if let Some(ack) = self.handle_async_event(hdr.opcode, &body) {
                            let ack_seq = ch.cmd_tx.alloc_seq();
                            let _ = push_shm_packet(
                                &shm.session,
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
                    // Multi-chunk H2G reassembly (`FLAG_MORE_FRAGMENTS`): accumulate chunks until final packet.
                    if (hdr.flags & helios_shm::layout::FLAG_MORE_FRAGMENTS) != 0 {
                        assembled.extend_from_slice(&body);
                        continue;
                    }
                    let final_body = if assembled.is_empty() {
                        body
                    } else {
                        assembled.extend_from_slice(&body);
                        assembled
                    };
                    return Ok((hdr, final_body));
                }
            }
            TransportBackend::Stream(st) => {
                if st.broken.load(Ordering::Acquire) {
                    return Err(TransportError::Io(std::io::Error::new(
                        std::io::ErrorKind::BrokenPipe,
                        "stream transport disconnected",
                    )));
                }
                let seq = st.next_seq.fetch_add(1, Ordering::Relaxed);
                let mut io = st.stream.lock();
                io.set_read_timeout(timeout);
                if let Err(e) = write_stream_packet(&mut *io, opcode, flags, seq, context_id, payload, false) {
                    st.broken.store(true, Ordering::Release);
                    self.local_device_lost.store(true, Ordering::Release);
                    return Err(TransportError::Io(e));
                }
                let mut body = Vec::new();
                loop {
                    let hdr =
                        match read_stream_packet(&mut *io, DEFAULT_POST_AUTH_LIMIT, false, &mut body) {
                            Ok(h) => h,
                            Err(helios_proto::stream::StreamReadError::Io(ioe)) => {
                                // A mid-packet read failure or timeout leaves the TCP/vsock byte stream
                                // out of sync — mark stream broken so subsequent calls fail cleanly.
                                st.broken.store(true, Ordering::Release);
                                self.local_device_lost.store(true, Ordering::Release);
                                return Err(TransportError::Io(ioe));
                            }
                            Err(helios_proto::stream::StreamReadError::Proto(pe)) => {
                                st.broken.store(true, Ordering::Release);
                                self.local_device_lost.store(true, Ordering::Release);
                                return Err(TransportError::Proto(pe));
                            }
                        };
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

fn push_ring_checked(
    session: &ShmGuestSession,
    cmd_tx: &mut helios_shm::ring::RingProducer,
    opcode: u16,
    flags: u16,
    seq: u64,
    context_id: u64,
    payload: &[u8],
) -> Result<(), TransportError> {
    let deadline = std::time::Instant::now() + DEFAULT_SYNC_TIMEOUT;
    loop {
        if session.is_host_session_stale() {
            return Err(TransportError::DeviceLost);
        }
        let rem = deadline.saturating_duration_since(std::time::Instant::now());
        if rem.is_zero() {
            return Err(TransportError::Timeout);
        }
        match cmd_tx.push_blocking(
            opcode,
            flags,
            seq,
            context_id,
            payload,
            Some(rem.min(Duration::from_millis(25))),
        ) {
            Ok(()) => return Ok(()),
            Err(ShmError::Timeout) => continue,
            Err(e) => return Err(TransportError::Shm(e)),
        }
    }
}

fn write_bulk_checked(
    session: &ShmGuestSession,
    bulk_tx: &mut helios_shm::arena::BulkArenaProducer,
    payload: &[u8],
) -> Result<helios_shm::layout::BulkArenaRef, TransportError> {
    let deadline = std::time::Instant::now() + DEFAULT_SYNC_TIMEOUT;
    loop {
        if session.is_host_session_stale() {
            return Err(TransportError::DeviceLost);
        }
        let rem = deadline.saturating_duration_since(std::time::Instant::now());
        if rem.is_zero() {
            return Err(TransportError::Timeout);
        }
        match bulk_tx.write_blocking(payload, Some(rem.min(Duration::from_millis(25)))) {
            Ok(r) => return Ok(r),
            Err(ShmError::Timeout) => continue,
            Err(e) => return Err(TransportError::Shm(e)),
        }
    }
}

fn push_shm_packet(
    session: &ShmGuestSession,
    ch: &mut GuestQueueChannel,
    opcode: u16,
    flags: u16,
    seq: u64,
    context_id: u64,
    payload: &[u8],
) -> Result<(), TransportError> {
    if session.is_host_session_stale() {
        return Err(TransportError::DeviceLost);
    }
    let max_inline = ch.cmd_tx.max_inline_packet_bytes() as usize;
    let aligned_total = helios_shm::align_up_8(HeliosPacketHeader::SIZE + payload.len());
    if aligned_total <= max_inline {
        return push_ring_checked(session, &mut ch.cmd_tx, opcode, flags, seq, context_id, payload);
    }
    // Canonical C2 Bulk Arena spillover: ring payload is strictly the 16-byte `BulkArenaRef`.
    // When a single G2H packet exceeds `bulk_tx.max_slice_len()` (e.g. >1 MiB Vulkan command
    // streams or large SPIR-V shaders / pipeline caches), stream it symmetrically using
    // `FLAG_MORE_FRAGMENTS` chunks on the same `seq` so it NEVER fails with `PacketTooLarge`!
    let Some(bulk_tx) = ch.bulk_tx.as_mut() else {
        return Err(TransportError::Shm(ShmError::PacketTooLarge {
            size: aligned_total as u64,
            max: max_inline as u64,
        }));
    };
    let max_slice = (bulk_tx.max_slice_len() as usize).max(4096);
    if payload.len() <= max_slice {
        let bulk_ref = write_bulk_checked(session, bulk_tx, payload)?;
        let ref_bytes = encode_bulk_ref(&bulk_ref);
        return push_ring_checked(
            session,
            &mut ch.cmd_tx,
            opcode,
            flags | FLAG_BULK_REF,
            seq,
            context_id,
            &ref_bytes,
        );
    }
    let chunk_size = (max_slice / 2).clamp(4096, 512 * 1024);
    let mut off = 0usize;
    while off < payload.len() {
        let end = (off + chunk_size).min(payload.len());
        let is_last = end == payload.len();
        let bulk_ref = write_bulk_checked(session, bulk_tx, &payload[off..end])?;
        let ref_bytes = encode_bulk_ref(&bulk_ref);
        let chunk_flags = if is_last {
            flags | FLAG_BULK_REF
        } else {
            (flags & !FLAG_SYNC_REPLY) | FLAG_BULK_REF | helios_shm::layout::FLAG_MORE_FRAGMENTS
        };
        push_ring_checked(
            session,
            &mut ch.cmd_tx,
            opcode,
            chunk_flags,
            seq,
            context_id,
            &ref_bytes,
        )?;
        off = end;
    }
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
            BrokerKeepalive(std::sync::Arc::new(Mutex::new(stream))),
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

/// Windows `virtio-win` `viosock.sys` (`AF_VSOCK`) Winsock2 client (C6 fix).
#[cfg(target_os = "windows")]
mod win_vsock {
    use super::TransportError;
    use std::io::{Read, Write};
    use std::sync::Once;

    const AF_VSOCK_DEFAULT: i32 = 40;
    const SOCK_STREAM: i32 = 1;
    const SOL_SOCKET: i32 = 0xFFFF;
    const SO_SNDTIMEO: i32 = 0x1005;
    const SO_RCVTIMEO: i32 = 0x1006;
    const INVALID_SOCKET: usize = usize::MAX;
    const SOCKET_ERROR: i32 = -1;
    // Canonical virtio-win viosock.sys IOCTL_GET_AF (vio_sockets.h).
    const IOCTL_GET_AF: u32 = 0x0801_300C;
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 1;
    const FILE_SHARE_WRITE: u32 = 2;
    const OPEN_EXISTING: u32 = 3;
    const INVALID_HANDLE_VALUE: isize = -1;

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
        fn setsockopt(s: usize, level: i32, optname: i32, optval: *const u8, optlen: i32) -> i32;
        fn recv(s: usize, buf: *mut u8, len: i32, flags: i32) -> i32;
        fn send(s: usize, buf: *const u8, len: i32, flags: i32) -> i32;
        fn closesocket(s: usize) -> i32;
        fn WSAGetLastError() -> i32;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileA(
            lp_file_name: *const u8,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *mut core::ffi::c_void,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: isize,
        ) -> isize;
        fn DeviceIoControl(
            h_device: isize,
            dw_io_control_code: u32,
            lp_in_buffer: *mut core::ffi::c_void,
            n_in_buffer_size: u32,
            lp_out_buffer: *mut core::ffi::c_void,
            n_out_buffer_size: u32,
            lp_bytes_returned: *mut u32,
            lp_overlapped: *mut core::ffi::c_void,
        ) -> i32;
        fn CloseHandle(h_object: isize) -> i32;
    }

    fn query_viosock_af() -> Option<i32> {
        let dev_path = b"\\\\.\\Viosock\0";
        // SAFETY: Standard Win32 `CreateFileA` + `DeviceIoControl(IOCTL_GET_AF)` on `\\.\Viosock`.
        unsafe {
            let h = CreateFileA(
                dev_path.as_ptr(),
                GENERIC_READ,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                core::ptr::null_mut(),
                OPEN_EXISTING,
                0,
                0,
            );
            if h == INVALID_HANDLE_VALUE || h == 0 {
                return None;
            }
            let mut af: u32 = 0;
            let mut bytes_ret: u32 = 0;
            let ok = DeviceIoControl(
                h,
                IOCTL_GET_AF,
                core::ptr::null_mut(),
                0,
                (&mut af as *mut u32).cast(),
                core::mem::size_of::<u32>() as u32,
                &mut bytes_ret,
                core::ptr::null_mut(),
            );
            let _ = CloseHandle(h);
            if ok != 0 && bytes_ret as usize >= core::mem::size_of::<u32>() && af > 0 {
                Some(af as i32)
            } else {
                None
            }
        }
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
                .or_else(query_viosock_af)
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
                let snd_ms: u32 = 30_000;
                let _ = setsockopt(
                    s,
                    SOL_SOCKET,
                    SO_SNDTIMEO,
                    (&snd_ms as *const u32).cast(),
                    core::mem::size_of::<u32>() as i32,
                );
                Ok(Self { sock: s })
            }
        }

        pub fn set_read_timeout(&self, timeout: Option<std::time::Duration>) {
            let ms: u32 = match timeout {
                Some(d) => d.as_millis().clamp(1, u32::MAX as u128) as u32,
                None => 0,
            };
            // SAFETY: `self.sock` is an open Winsock2 socket.
            unsafe {
                let _ = setsockopt(
                    self.sock,
                    SOL_SOCKET,
                    SO_RCVTIMEO,
                    (&ms as *const u32).cast(),
                    core::mem::size_of::<u32>() as i32,
                );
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

    #[test]
    fn brokered_global_queue_id_translation_in_wait_queue_seq() {
        let mut cfg = ShmLayoutConfig::compact_for_testing(4);
        cfg.total_shm_size = 16 * 1024 * 1024;
        cfg.host_features = FEAT_MULTI_QUEUE | FEAT_BULK_ARENA;
        let region = ShmRegion::create_memfd("helios-global-q-test", cfg.total_shm_size).unwrap();
        let guest_region = region.clone();
        let mut host = ShmHostSession::init(region, cfg).unwrap();

        let host_thread = thread::spawn(move || {
            let _ = host
                .wait_guest_handshake(Duration::from_secs(3))
                .expect("handshake");
            // Broker leased global queues 2..4 (local queues 0 and 1).
            let mut ch2 = host.take_queue_channel(2, None).unwrap();
            let mut raw = Vec::new();
            let hdr = ch2
                .cmd_rx
                .pop_blocking(&mut raw, Some(Duration::from_secs(3)))
                .unwrap()
                .unwrap();
            assert_eq!(hdr.opcode, OP_CTRL_WAIT_QUEUE_SEQ);
            let payload: WaitQueueSeqPayload = bytemuck::pod_read_unaligned(
                &raw[HeliosPacketHeader::SIZE
                    ..HeliosPacketHeader::SIZE + core::mem::size_of::<WaitQueueSeqPayload>()],
            );
            // Local target_queue=1 with q_start=2 MUST translate to global queue 3!
            assert_eq!(payload.target_queue, 3);
            assert_eq!(payload.target_seq, 42);
        });

        let mut guest = ShmGuestSession::attach(
            guest_region,
            FEAT_MULTI_QUEUE | FEAT_BULK_ARENA,
            4,
            Duration::from_secs(3),
        )
        .unwrap();
        let q2 = Mutex::new(guest.take_queue_channel(2, None).unwrap());
        let q3 = Mutex::new(guest.take_queue_channel(3, None).unwrap());
        let client = TransportClient::from_backend(TransportBackend::Shm(Box::new(ShmTransport {
            session: guest,
            queues: vec![q2, q3],
            last_sent_seq: vec![AtomicU64::new(0), AtomicU64::new(0)],
            leased_slab_range: None,
            leased_queue_range: Some((2, 2, 4)),
            _owner_lock: None,
            _broker_keepalive: None,
        })));
        assert_eq!(client.global_queue_id(0), 2);
        assert_eq!(client.global_queue_id(1), 3);
        client
            .ensure_cross_queue_order(0, 7, 1, 42)
            .expect("emit OP_CTRL_WAIT_QUEUE_SEQ");

        host_thread.join().unwrap();
    }

    #[test]
    fn multi_chunk_h2g_reply_streams_payload_larger_than_bulk_arena() {
        let cfg = ShmLayoutConfig::compact_for_testing(1);
        let region = ShmRegion::create_memfd("helios-h2g-chunk-test", cfg.total_shm_size).unwrap();
        let guest_region = region.clone();
        let mut host = ShmHostSession::init(region, cfg).unwrap();

        // Construct a 1 MiB reply payload that is 8x larger than the 128 KiB compact H2G bulk arena!
        let expected: Vec<u8> = (0..(1024 * 1024))
            .map(|i| ((i * 31 + 17) & 0xFF) as u8)
            .collect();
        let host_payload = expected.clone();

        let host_thread = std::thread::spawn(move || {
            host.wait_guest_handshake(Duration::from_secs(3)).unwrap();
            let mut ch = host.take_queue_channel(0, None).unwrap();
            let mut raw = Vec::new();
            let hdr = ch
                .cmd_rx
                .pop_blocking(&mut raw, Some(Duration::from_secs(3)))
                .unwrap()
                .unwrap();
            let bulk_tx = ch.bulk_tx.as_mut().unwrap();
            let chunk_len = ((bulk_tx.max_slice_len() as usize) / 2).max(4096);
            let total = host_payload.len().div_ceil(chunk_len);
            for (idx, chunk) in host_payload.chunks(chunk_len).enumerate() {
                let bref = bulk_tx
                    .write_blocking(chunk, Some(Duration::from_secs(3)))
                    .unwrap();
                let ref_bytes = bytemuck::bytes_of(&bref);
                let frag_flag = if idx + 1 == total {
                    0
                } else {
                    helios_shm::layout::FLAG_MORE_FRAGMENTS
                };
                ch.comp_tx
                    .push_blocking(
                        hdr.opcode,
                        FLAG_BULK_REF | frag_flag,
                        hdr.seq_id,
                        hdr.context_id,
                        ref_bytes,
                        Some(Duration::from_secs(3)),
                    )
                    .unwrap();
            }
        });

        let guest = ShmGuestSession::attach(
            guest_region,
            FEAT_BULK_ARENA,
            1,
            Duration::from_secs(3),
        )
        .unwrap();
        let client = TransportClient::from_shm_session(guest).unwrap();
        let (_, received) = client
            .call_sync_on_queue(0, 0x0002, 0, 1, b"ping")
            .expect("multi-chunk H2G reply must reassemble cleanly");
        assert_eq!(received.len(), expected.len());
        assert_eq!(received, expected);

        host_thread.join().unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn multi_chunk_g2h_packet_streams_payload_larger_than_bulk_arena() {
        use helios_shm::layout::{ShmLayoutConfig, FEAT_BULK_ARENA, FLAG_MORE_FRAGMENTS};
        use helios_shm::region::{ShmGuestSession, ShmHostSession, ShmRegion};

        let host_region = ShmRegion::create_memfd("helios-g2h-frag-test", 4 * 1024 * 1024).unwrap();
        let guest_region = host_region.clone();
        let cfg = ShmLayoutConfig::compact_for_testing(1);
        let mut host = ShmHostSession::init(host_region, cfg).unwrap();

        // Construct a 512 KiB G2H payload (4× larger than the 128 KiB compact G2H bulk arena!).
        let expected: Vec<u8> = (0..(512 * 1024))
            .map(|i| ((i * 19 + 7) & 0xFF) as u8)
            .collect();

        let host_thread = std::thread::spawn(move || {
            host.wait_guest_handshake(Duration::from_secs(3)).unwrap();
            let mut ch = host.take_queue_channel(0, None).unwrap();
            let mut raw = Vec::new();
            let mut bulk_buf = Vec::new();
            let mut assembled = Vec::new();
            let final_hdr = loop {
                let hdr = ch
                    .cmd_rx
                    .pop_blocking(&mut raw, Some(Duration::from_secs(3)))
                    .unwrap()
                    .unwrap();
                let body = &raw[HeliosPacketHeader::SIZE..HeliosPacketHeader::SIZE + hdr.payload_len as usize];
                let frag = if (hdr.flags & FLAG_BULK_REF) != 0 {
                    let bref = decode_bulk_ref(body).unwrap();
                    ch.bulk_rx.as_mut().unwrap().read_copy_out(&bref, &mut bulk_buf).unwrap();
                    bulk_buf.as_slice()
                } else {
                    body
                };
                assembled.extend_from_slice(frag);
                if (hdr.flags & FLAG_MORE_FRAGMENTS) == 0 {
                    break hdr;
                }
            };
            ch.comp_tx
                .push_blocking(
                    final_hdr.opcode,
                    0,
                    final_hdr.seq_id,
                    final_hdr.context_id,
                    b"ok",
                    Some(Duration::from_secs(3)),
                )
                .unwrap();
            assembled
        });

        let guest = ShmGuestSession::attach(
            guest_region,
            FEAT_BULK_ARENA,
            1,
            Duration::from_secs(3),
        )
        .unwrap();
        let client = TransportClient::from_shm_session(guest).unwrap();
        let (_, ack) = client
            .call_sync_on_queue(0, 0x0002, 0, 1, &expected)
            .expect("multi-chunk G2H packet must stream without PacketTooLarge");
        assert_eq!(ack, b"ok");
        let received = host_thread.join().unwrap();
        assert_eq!(received.len(), expected.len());
        assert_eq!(received, expected);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn shm_transport_aborts_immediately_with_device_lost_on_host_restart() {
        use helios_shm::layout::{ShmLayoutConfig, FEAT_BULK_ARENA};
        use helios_shm::region::{ShmGuestSession, ShmHostSession, ShmRegion};

        let host_region = ShmRegion::create_memfd("helios-epoch-lost-test", 4 * 1024 * 1024).unwrap();
        let guest_region = host_region.clone();
        let restart_region = host_region.clone();
        let mut cfg = ShmLayoutConfig::compact_for_testing(1);
        cfg.session_epoch = 0;
        let host = ShmHostSession::init(host_region, cfg).unwrap();

        let ht = std::thread::spawn(move || {
            host.wait_guest_handshake(Duration::from_secs(3)).unwrap();
            host
        });
        let guest = ShmGuestSession::attach(
            guest_region,
            FEAT_BULK_ARENA,
            1,
            Duration::from_secs(3),
        )
        .unwrap();
        let _host = ht.join().unwrap();
        let client = TransportClient::from_shm_session(guest).unwrap();
        assert!(!client.is_device_lost());

        // Simulate a `helios-host` restart while a synchronous RPC is in-flight!
        let restarter = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(40));
            let mut cfg2 = ShmLayoutConfig::compact_for_testing(2);
            cfg2.session_epoch = 0;
            let _host2 = ShmHostSession::init(restart_region, cfg2).unwrap();
        });

        let t0 = std::time::Instant::now();
        let err = client
            .call_sync_on_queue_with_timeout(
                0,
                0x0002,
                0,
                1,
                b"ping",
                Some(Duration::from_secs(5)),
            )
            .unwrap_err();
        let dt = t0.elapsed();
        restarter.join().unwrap();

        assert!(
            matches!(err, TransportError::DeviceLost),
            "expected DeviceLost on host restart, got {err:?}"
        );
        assert!(
            dt < Duration::from_secs(1),
            "host restart detection took {dt:?}, expected < 1s (not 5s timeout)"
        );
        assert!(client.is_device_lost());
        assert!(matches!(
            client.send_async_on_queue(0, 0x0002, 0, 1, b"after"),
            Err(TransportError::DeviceLost)
        ));
    }
}

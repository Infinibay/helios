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
    QueuePairControl, StatusBlockRef, FEAT_BULK_ARENA, FEAT_COHERENT_SHM, FEAT_MULTI_QUEUE,
    FEAT_TIMELINE_SLOTS, FEAT_VRAM_PRESSURE, FLAG_ASYNC_EVENT, FLAG_BULK_REF, FLAG_ERROR,
    FLAG_SYNC_REPLY, HELIOS_PROTO_VERSION, QUEUE_PAIR_CONTROL_STRIDE,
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

#[cfg(any(unix, target_os = "windows"))]
const BROKER_ONDEMAND_SLAB_MARKER: u32 = u32::MAX;
#[cfg(any(unix, target_os = "windows"))]
const BROKER_CHUNK_MAGIC: [u8; 4] = *b"HLBC";
#[cfg(any(unix, target_os = "windows"))]
const BROKER_CHUNK_OP_ACQUIRE: u32 = 1;
#[cfg(any(unix, target_os = "windows"))]
const BROKER_CHUNK_OP_RELEASE: u32 = 2;
#[cfg(any(unix, target_os = "windows"))]
const BROKER_CHUNK_STATUS_GRANTED: u32 = 0;
#[cfg(any(unix, target_os = "windows"))]
const SUB_SLAB_CHUNK_SIZE: u64 = 8 * 1024 * 1024;

#[cfg(unix)]
struct BrokerKeepalive(std::sync::Arc<Mutex<Option<std::os::unix::net::UnixStream>>>);

#[cfg(target_os = "windows")]
struct BrokerKeepalive(std::sync::Arc<Mutex<Option<std::fs::File>>>);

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
    stream: Mutex<buffered::BufferedStream<StreamIo>>,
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

/// Single synchronous RPC reply `(header, body)`.
pub type SyncReply = (HeliosPacketHeader, Vec<u8>);

/// Pipelined synchronous RPC batch output + mutex wait telemetry.
pub struct SyncBatchResult {
    pub replies: Vec<SyncReply>,
    pub lock_wait_ns: u64,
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

mod buffered;
mod connect;
pub mod flight_recorder;
mod rpc;
mod stream_rpc;
#[cfg(all(test, target_os = "linux"))]
mod tests;
#[cfg(target_os = "windows")]
mod win_vsock;

impl TransportClient {
    #[inline]
    pub fn is_shm(&self) -> bool {
        matches!(self.backend, TransportBackend::Shm(_))
    }

    /// Returns `true` when backed by Write-Back (`MmCached`) shared memory (e.g. Linux
    /// `/dev/helios-shm0` or Windows `helios_shm.sys` WB mode), where single-core cached AVX2
    /// reads achieve 20–30 GB/s without waking multi-threaded BAR2 striping workers.
    #[inline]
    pub fn is_shm_cached_wb(&self) -> bool {
        match &self.backend {
            TransportBackend::Shm(s) => s.session.is_cached_wb(),
            TransportBackend::Stream(_) => false,
        }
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
            TransportBackend::Shm(s) => s
                .session
                .coherent_heap_raw()
                .map(|(ptr, _, len)| (ptr, len)),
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

    /// Lock-free read of `consumed_cmd_seq` for local `queue_id` (used for quarantine recycling,
    /// cross-queue causal barriers, and `vkWaitSemaphores` / `vkWaitForFences` spin loops).
    ///
    /// Projects ONLY `QueuePairControl::consumed_cmd_seq` directly from the mapped SHM queue
    /// table via `addr_of!` (C5 aliasing-safe) without acquiring `s.queues[queue_id]`'s mutex,
    /// eliminating sibling-queue mutex contention during `barrier_all_queues_on` and spin waits.
    #[inline]
    pub fn consumed_cmd_seq(&self, queue_id: u16) -> u64 {
        match &self.backend {
            TransportBackend::Shm(s) => {
                if (queue_id as usize) >= s.queues.len() {
                    return u64::MAX;
                }
                let global_q = self.global_queue_id(queue_id) as usize;
                let geom = s.session.geometry();
                if global_q >= geom.queue_count as usize {
                    return u64::MAX;
                }
                let off = geom.queue_table_offset as usize
                    + global_q * QUEUE_PAIR_CONTROL_STRIDE as usize;
                // SAFETY: `ShmGuestSession::parse_and_validate_geometry` verified that
                // `queue_table_offset + queue_count * QUEUE_PAIR_CONTROL_STRIDE <= region.len()`
                // and 64-byte alignment. Project ONLY the `AtomicU64` field via `addr_of!`
                // without ever forming `&QueuePairControl` over concurrent SHM (C5).
                unsafe {
                    let ctrl_ptr = s
                        .session
                        .region()
                        .base_ptr()
                        .add(off)
                        .cast::<QueuePairControl>();
                    (*core::ptr::addr_of!((*ctrl_ptr).consumed_cmd_seq)).load(Ordering::Acquire)
                }
            }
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
}

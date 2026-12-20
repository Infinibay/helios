//! Multi-transport guest client (`helios-shm` primary lock-free ring + `AF_VSOCK` + TCP fallback)
//! with thread-striped SPSC queues, automatic Bulk Arena spillover, cross-queue causal ordering
//! (`OP_CTRL_WAIT_QUEUE_SEQ`), and ~15 ns `HostStatusBlock` reads (Specs 02, 03, 04).

use helios_proto::codec::{BinReader, BinWriter, ProtoError};
use helios_proto::opcodes::{
    WaitQueueSeqPayload, OP_CTRL_AUTH_HELLO, OP_CTRL_WAIT_QUEUE_SEQ,
};
use helios_proto::stream::{read_stream_packet, write_stream_packet, DEFAULT_POST_AUTH_LIMIT};
use helios_proto::vulkan::{sign_auth_ticket, AuthAckResp, AuthHelloReq, ClientKind};
use helios_shm::layout::{
    BulkArenaRef, HostStatusBlock, FEAT_BULK_ARENA, FEAT_COHERENT_SHM, FEAT_MULTI_QUEUE,
    FEAT_TIMELINE_SLOTS, FEAT_VRAM_PRESSURE, FLAG_BULK_REF, FLAG_ERROR, FLAG_SYNC_REPLY,
    HELIOS_PROTO_VERSION,
};
use helios_shm::region::{GuestQueueChannel, ShmGuestSession, ShmRegion};
use helios_shm::{HeliosPacketHeader, ShmError};
use parking_lot::Mutex;
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use thiserror::Error;

const DEFAULT_SYNC_TIMEOUT: Duration = Duration::from_secs(10);
const DEFAULT_SHM_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(3);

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
    #[error("host rejected auth: {0}")]
    AuthRejected(String),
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

struct ShmTransport {
    session: ShmGuestSession,
    queues: Vec<Mutex<GuestQueueChannel>>,
}

struct StreamTransport {
    stream: Mutex<StreamIo>,
    next_seq: AtomicU64,
}

enum StreamIo {
    Tcp(TcpStream),
    #[cfg(target_os = "linux")]
    Vsock(std::fs::File),
}

impl std::io::Read for StreamIo {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Tcp(s) => s.read(buf),
            #[cfg(target_os = "linux")]
            Self::Vsock(f) => f.read(buf),
        }
    }
}

impl std::io::Write for StreamIo {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Tcp(s) => s.write(buf),
            #[cfg(target_os = "linux")]
            Self::Vsock(f) => f.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Tcp(s) => s.flush(),
            #[cfg(target_os = "linux")]
            Self::Vsock(f) => f.flush(),
        }
    }
}

enum TransportBackend {
    Shm(ShmTransport),
    Stream(StreamTransport),
}

/// Thread-safe guest transport client shared across a Vulkan instance/device.
pub struct TransportClient {
    backend: TransportBackend,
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
            backend: TransportBackend::Shm(ShmTransport { session, queues }),
        })
    }

    /// Connects to a Helios SHM file / `ivshmem` PCI BAR2 (`HELIOS_SHM_PATH` or auto-discovery).
    pub fn connect_shm() -> Result<Self, TransportError> {
        #[cfg(unix)]
        {
            let path = discover_shm_path().ok_or(TransportError::Unavailable)?;
            let region = ShmRegion::open_file(&path)?;
            let req_feats = FEAT_COHERENT_SHM
                | FEAT_BULK_ARENA
                | FEAT_MULTI_QUEUE
                | FEAT_TIMELINE_SLOTS
                | FEAT_VRAM_PRESSURE;
            let session =
                ShmGuestSession::attach(region, req_feats, 4, DEFAULT_SHM_HANDSHAKE_TIMEOUT)?;
            let client = Self::from_shm_session(session)?;
            client.send_auth_hello()?;
            Ok(client)
        }
        #[cfg(not(unix))]
        {
            // On Windows, ivshmem.sys IOCTL_IVSHMEM_REQUEST_MMAP or broker attaches when
            // available; fall back cleanly to AF_VSOCK (viosock) / TCP when absent.
            Err(TransportError::Unavailable)
        }
    }

    /// Connects over Linux `AF_VSOCK` (`HELIOS_VSOCK`, e.g. `"2:9455"`).
    pub fn connect_vsock() -> Result<Self, TransportError> {
        #[cfg(target_os = "linux")]
        {
            let spec = std::env::var("HELIOS_VSOCK").unwrap_or_else(|_| "2:9455".to_owned());
            let (cid_s, port_s) = spec.split_once(':').unwrap_or(("2", &spec));
            let cid: u32 = cid_s.parse().map_err(|_| TransportError::Unavailable)?;
            let port: u32 = port_s.parse().map_err(|_| TransportError::Unavailable)?;
            let file = connect_linux_vsock(cid, port)?;
            let client = Self {
                backend: TransportBackend::Stream(StreamTransport {
                    stream: Mutex::new(StreamIo::Vsock(file)),
                    next_seq: AtomicU64::new(1),
                }),
            };
            client.send_auth_hello()?;
            Ok(client)
        }
        #[cfg(not(target_os = "linux"))]
        {
            Err(TransportError::Unavailable)
        }
    }

    /// Connects over `TCP_NODELAY` (`HELIOS_ADDR`, default `"127.0.0.1:9456"`).
    pub fn connect_tcp() -> Result<Self, TransportError> {
        let addr = std::env::var("HELIOS_ADDR").unwrap_or_else(|_| "127.0.0.1:9456".to_owned());
        let sock = TcpStream::connect(&addr)?;
        let _ = sock.set_nodelay(true);
        let _ = sock.set_read_timeout(Some(DEFAULT_SYNC_TIMEOUT));
        let _ = sock.set_write_timeout(Some(DEFAULT_SYNC_TIMEOUT));
        let client = Self {
            backend: TransportBackend::Stream(StreamTransport {
                stream: Mutex::new(StreamIo::Tcp(sock)),
                next_seq: AtomicU64::new(1),
            }),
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

    /// Selects a striped SPSC queue index for the calling thread.
    pub fn select_thread_queue(&self) -> u16 {
        let count = self.queue_count();
        if count <= 1 {
            return 0;
        }
        // Hash the calling thread ID onto `0..count` cleanly without unsafe.
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        std::thread::current().id().hash(&mut hasher);
        (hasher.finish() % (count as u64)) as u16
    }

    /// Returns `(base_ptr, byte_len)` of the `COHERENT_SHM` heap when backed by SHM.
    pub fn coherent_heap_raw(&self) -> Option<(*mut u8, usize)> {
        match &self.backend {
            TransportBackend::Shm(s) => s.session.coherent_heap_raw().map(|(ptr, _, len)| (ptr, len)),
            TransportBackend::Stream(_) => None,
        }
    }

    #[inline]
    pub fn status_block(&self) -> Option<&HostStatusBlock> {
        match &self.backend {
            TransportBackend::Shm(s) => Some(s.session.status_block()),
            TransportBackend::Stream(_) => None,
        }
    }

    #[inline]
    pub fn is_device_lost(&self) -> bool {
        self.status_block()
            .map(HostStatusBlock::is_device_lost)
            .unwrap_or(false)
    }

    #[inline]
    pub fn read_sync_slot(&self, slot: u16) -> Option<u64> {
        self.status_block()?.read_sync_slot(slot)
    }

    #[inline]
    pub fn live_vram_budget(&self) -> Option<LiveVramBudget> {
        let sb = self.status_block()?;
        Some(LiveVramBudget {
            used_bytes: sb.vram_used_bytes.load(Ordering::Acquire),
            soft_limit_bytes: sb.vram_soft_limit_bytes.load(Ordering::Acquire),
            hard_limit_bytes: sb.vram_hard_limit_bytes.load(Ordering::Acquire),
            pressure_level: sb.vram_pressure_level.load(Ordering::Acquire),
        })
    }

    #[inline]
    pub fn live_present_telemetry(&self) -> Option<LivePresentTelemetry> {
        let sb = self.status_block()?;
        let id = sb.last_present_complete_id.load(Ordering::Acquire);
        Some(LivePresentTelemetry {
            last_present_complete_id: id,
            last_present_timestamp_ns: sb.last_present_timestamp_ns.load(Ordering::Acquire),
            encoder_queue_depth: sb.encoder_queue_depth.load(Ordering::Acquire),
            target_refresh_mhz: sb.target_refresh_mhz.load(Ordering::Acquire),
            last_encode_us: sb.last_encode_us.load(Ordering::Acquire),
            pacing_flags: sb.pacing_flags.load(Ordering::Acquire),
            pacing_phase_offset_ns: sb.pacing_phase_offset_ns.load(Ordering::Acquire),
        })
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
    /// the matching completion packet.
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
                    // Skip out-of-band async notifications while awaiting our sync seq_id.
                    if hdr.seq_id != seq && hdr.seq_id != 0 {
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
                    let hdr = read_stream_packet(&mut *io, DEFAULT_POST_AUTH_LIMIT, false, &mut body)
                        .map_err(|e| match e {
                            helios_proto::stream::StreamReadError::Io(ioe) => TransportError::Io(ioe),
                            helios_proto::stream::StreamReadError::Proto(pe) => {
                                TransportError::Proto(pe)
                            }
                        })?;
                    if hdr.seq_id != seq && hdr.seq_id != 0 {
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
        ch.cmd_tx
            .push_blocking(opcode, flags, seq, context_id, payload, Some(DEFAULT_SYNC_TIMEOUT))?;
        return Ok(());
    }
    // Spill large payload (e.g. SPIR-V or large command stream) into Bulk Arena (`FLAG_BULK_REF`).
    let Some(bulk_tx) = ch.bulk_tx.as_mut() else {
        return Err(TransportError::Shm(ShmError::PacketTooLarge {
            size: aligned_total as u64,
            max: max_inline as u64,
        }));
    };
    let bulk_ref = bulk_tx.write_blocking(payload, Some(DEFAULT_SYNC_TIMEOUT))?;
    ch.cmd_tx.push_blocking(
        opcode,
        flags | FLAG_BULK_REF,
        seq,
        context_id,
        bytemuck::bytes_of(&bulk_ref),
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
        if body_slice.len() < core::mem::size_of::<BulkArenaRef>() {
            return Err(TransportError::ShmFault(helios_shm::ShmFault::MalformedPacket));
        }
        let bulk_ref: BulkArenaRef =
            bytemuck::pod_read_unaligned(&body_slice[..core::mem::size_of::<BulkArenaRef>()]);
        let Some(bulk_rx) = ch.bulk_rx.as_mut() else {
            return Err(TransportError::ShmFault(helios_shm::ShmFault::MalformedPacket));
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
    // Scan PCI sysfs for QEMU ivshmem-plain (vendor 0x1af4, device 0x1110) BAR2 (`resource2`).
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

//! Multi-process SHM queue and `COHERENT_SHM` super-slab lease manager & IPC servers
//! (Linux Unix domain socket + `SCM_RIGHTS` FD passing; Windows Named Pipe broker).

use helios_shm::layout::FLAG_SYNC_REPLY;
use helios_shm::region::{ShmGuestSession, ShmRegion};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Reclaims any orphaned host contexts/devices owned by `queue_start..queue_start + queue_count`,
/// waits for the host completion ack (up to a bounded timeout), and drains/resyncs `comp_rx`
/// and `bulk_rx` before the broker returns the queue range to the free pool.
pub fn reclaim_queues_on_disconnect(region: &ShmRegion, queue_start: u32, queue_count: u32) {
    let Ok(mut sess) = ShmGuestSession::attach_existing(region.clone()) else {
        return;
    };
    let mut rx_buf = Vec::with_capacity(256);
    for q in queue_start..queue_start.saturating_add(queue_count) {
        let Ok(mut ch) = sess.take_queue_channel(q, None) else {
            continue;
        };
        // Drop any unread completions/bulk slices left behind by a crashed client first.
        ch.comp_rx.resync_drop_pending();
        if let Some(ref mut bulk_rx) = ch.bulk_rx {
            bulk_rx.resync_drop_pending();
        }

        let seq = ch.cmd_tx.alloc_seq();
        if ch
            .cmd_tx
            .push_blocking(
                helios_proto::opcodes::OP_CTRL_DESTROY_CONTEXT,
                FLAG_SYNC_REPLY,
                seq,
                u64::MAX,
                &[],
                Some(Duration::from_millis(250)),
            )
            .is_ok()
        {
            let deadline = Instant::now() + Duration::from_millis(500);
            loop {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                match ch.comp_rx.pop_blocking(&mut rx_buf, Some(remaining)) {
                    Ok(Some(hdr)) => {
                        if hdr.seq_id == seq {
                            break;
                        }
                    }
                    Ok(None) | Err(_) => break,
                }
            }
        }

        // Ensure `comp_rx` and `bulk_rx` are cleanly resynced before handing the queue to a new client.
        ch.comp_rx.resync_drop_pending();
        if let Some(ref mut bulk_rx) = ch.bulk_rx {
            bulk_rx.resync_drop_pending();
        }
    }
}

/// Wire magic matching `helios-vk-icd/src/transport.rs` (`*b"HLBR"`).
pub const BROKER_LEASE_MAGIC: [u8; 4] = *b"HLBR";
pub const BROKER_STATUS_GRANTED: u32 = 0;
pub const BROKER_STATUS_OVERFLOW_VSOCK: u32 = 1;

/// Fixed 32-byte little-endian lease grant exchanged between `helios-guest-agent` and `helios-vk-icd`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BrokerLeaseReply {
    pub magic: [u8; 4],
    pub status: u32,
    pub queue_start: u32,
    pub queue_count: u32,
    pub slab_start: u32,
    pub slab_count: u32,
    pub shm_len: u64,
}

impl BrokerLeaseReply {
    pub const SIZE: usize = 32;

    pub fn overflow(shm_len: u64) -> Self {
        Self {
            magic: BROKER_LEASE_MAGIC,
            status: BROKER_STATUS_OVERFLOW_VSOCK,
            queue_start: 0,
            queue_count: 0,
            slab_start: 0,
            slab_count: 0,
            shm_len,
        }
    }

    pub fn to_le_bytes(self) -> [u8; Self::SIZE] {
        let mut out = [0u8; Self::SIZE];
        out[0..4].copy_from_slice(&self.magic);
        out[4..8].copy_from_slice(&self.status.to_le_bytes());
        out[8..12].copy_from_slice(&self.queue_start.to_le_bytes());
        out[12..16].copy_from_slice(&self.queue_count.to_le_bytes());
        out[16..20].copy_from_slice(&self.slab_start.to_le_bytes());
        out[20..24].copy_from_slice(&self.slab_count.to_le_bytes());
        out[24..32].copy_from_slice(&self.shm_len.to_le_bytes());
        out
    }

    #[cfg(test)]
    pub fn from_le_bytes(raw: &[u8; Self::SIZE]) -> Self {
        let mut magic = [0u8; 4];
        magic.copy_from_slice(&raw[0..4]);
        Self {
            magic,
            status: u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
            queue_start: u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
            queue_count: u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
            slab_start: u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]),
            slab_count: u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]),
            shm_len: u64::from_le_bytes([
                raw[24], raw[25], raw[26], raw[27], raw[28], raw[29], raw[30], raw[31],
            ]),
        }
    }
}

/// Computes `(super_slab_size, super_slab_count)` matching Spec 03 §2.1.1 & `helios-vk-icd`.
pub fn compute_super_slab_count(coherent_heap_size: u64) -> u32 {
    const MIN_SLAB: u64 = 16 * 1024 * 1024;
    const MAX_SLAB: u64 = 64 * 1024 * 1024;
    if coherent_heap_size < MIN_SLAB {
        return 0;
    }
    let largest_pow2 = 1u64 << (63 - coherent_heap_size.leading_zeros());
    let slab_size = largest_pow2.clamp(MIN_SLAB, MAX_SLAB);
    (coherent_heap_size / slab_size) as u32
}

#[derive(Clone, Copy, Debug)]
struct ActiveLease {
    queue_id: u32,
    slab_id: Option<u32>,
}

/// Tracks disjoint SPSC queue indices and `COHERENT_SHM` super-slab partitions across guest processes.
#[derive(Debug)]
pub struct LeaseManager {
    shm_len: u64,
    has_slabs: bool,
    next_lease_id: u64,
    free_queues: Vec<u32>,
    free_slabs: Vec<u32>,
    active: HashMap<u64, ActiveLease>,
}

impl LeaseManager {
    pub fn new(total_queues: u32, total_slabs: u32, shm_len: u64) -> Self {
        Self {
            shm_len,
            has_slabs: total_slabs > 0,
            next_lease_id: 1,
            free_queues: (0..total_queues).rev().collect(),
            free_slabs: (0..total_slabs).rev().collect(),
            active: HashMap::new(),
        }
    }

    /// Attempts to grant a disjoint SPSC queue (and a disjoint super-slab when `COHERENT_SHM`
    /// slabs are configured). Returns `(None, overflow_reply)` when SHM queues or super-slabs
    /// are exhausted so overflow clients automatically route over `AF_VSOCK` (16 MiB packets)
    /// rather than hitting small SHM H2G readback limits without a super-slab.
    pub fn acquire(&mut self) -> (Option<u64>, BrokerLeaseReply) {
        if self.free_queues.is_empty() || (self.has_slabs && self.free_slabs.is_empty()) {
            return (None, BrokerLeaseReply::overflow(self.shm_len));
        }
        let Some(queue_id) = self.free_queues.pop() else {
            return (None, BrokerLeaseReply::overflow(self.shm_len));
        };
        let slab_id = self.free_slabs.pop();
        let lease_id = self.next_lease_id;
        self.next_lease_id = self.next_lease_id.saturating_add(1);
        self.active.insert(lease_id, ActiveLease { queue_id, slab_id });
        let reply = BrokerLeaseReply {
            magic: BROKER_LEASE_MAGIC,
            status: BROKER_STATUS_GRANTED,
            queue_start: queue_id,
            queue_count: 1,
            slab_start: slab_id.unwrap_or(0),
            slab_count: u32::from(slab_id.is_some()),
            shm_len: self.shm_len,
        };
        (Some(lease_id), reply)
    }

    /// Reclaims a lease when its client disconnects or crashes.
    pub fn release(&mut self, lease_id: u64) {
        if let Some(lease) = self.active.remove(&lease_id) {
            self.free_queues.push(lease.queue_id);
            self.free_queues.sort_unstable_by(|a, b| b.cmp(a));
            if let Some(s) = lease.slab_id {
                self.free_slabs.push(s);
                self.free_slabs.sort_unstable_by(|a, b| b.cmp(a));
            }
        }
    }

    #[cfg(test)]
    pub fn active_count(&self) -> usize {
        self.active.len()
    }
}

/// RAII lease guard ensuring crashed or exiting client threads always release their SHM queue/slab.
pub struct LeaseGuard {
    mgr: Arc<Mutex<LeaseManager>>,
    lease_id: u64,
}

impl LeaseGuard {
    pub fn acquire(mgr: Arc<Mutex<LeaseManager>>) -> (Option<Self>, BrokerLeaseReply) {
        let (id_opt, reply) = mgr
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .acquire();
        let guard = id_opt.map(|lease_id| Self { mgr, lease_id });
        (guard, reply)
    }
}

impl Drop for LeaseGuard {
    fn drop(&mut self) {
        let mut g = self.mgr.lock().unwrap_or_else(|e| e.into_inner());
        g.release(self.lease_id);
    }
}

// ---------------------------------------------------------------------------
// Linux / Unix Domain Socket Server with `SCM_RIGHTS` BAR2 FD Passing
// ---------------------------------------------------------------------------

#[cfg(unix)]
pub mod unix_server {
    use super::{
        compute_super_slab_count, reclaim_queues_on_disconnect, BrokerLeaseReply, LeaseGuard,
        LeaseManager,
    };
    use helios_shm::layout::{
        FEAT_BULK_ARENA, FEAT_COHERENT_SHM, FEAT_MULTI_QUEUE, FEAT_TIMELINE_SLOTS,
        FEAT_VRAM_PRESSURE,
    };
    use helios_shm::region::{ShmGuestSession, ShmOwnerLock, ShmRegion};
    use std::io::Read;
    use std::os::fd::{AsRawFd, RawFd};
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::Duration;

    pub fn discover_shm_path(explicit: Option<&Path>) -> Option<PathBuf> {
        if let Some(p) = explicit {
            if p.exists() {
                return Some(p.to_path_buf());
            }
        }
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
                if v.trim().eq_ignore_ascii_case("0x1af4")
                    && d.trim().eq_ignore_ascii_case("0x1110")
                {
                    let res2 = p.join("resource2");
                    if res2.exists() {
                        return Some(res2);
                    }
                }
            }
        }
        None
    }

    pub fn send_lease_reply(
        stream: &UnixStream,
        reply: BrokerLeaseReply,
        fd_to_pass: Option<RawFd>,
    ) -> std::io::Result<()> {
        let bytes = reply.to_le_bytes();
        let mut iov = libc::iovec {
            iov_base: bytes.as_ptr() as *mut libc::c_void,
            iov_len: bytes.len(),
        };

        // SAFETY: Standard POSIX `sendmsg` with optional `SCM_RIGHTS` ancillary FD.
        unsafe {
            let mut msg: libc::msghdr = core::mem::zeroed();
            msg.msg_iov = &mut iov;
            msg.msg_iovlen = 1;

            let mut cmsg_space = [0u64; 8];
            if let Some(fd) = fd_to_pass {
                let space = libc::CMSG_SPACE(core::mem::size_of::<RawFd>() as u32) as usize;
                assert!(space <= core::mem::size_of_val(&cmsg_space));
                msg.msg_control = cmsg_space.as_mut_ptr().cast::<libc::c_void>();
                msg.msg_controllen = space as _;
                let cmsg = libc::CMSG_FIRSTHDR(&msg);
                (*cmsg).cmsg_level = libc::SOL_SOCKET;
                (*cmsg).cmsg_type = libc::SCM_RIGHTS;
                (*cmsg).cmsg_len = libc::CMSG_LEN(core::mem::size_of::<RawFd>() as u32) as _;
                core::ptr::copy_nonoverlapping(
                    (&fd as *const RawFd).cast::<u8>(),
                    libc::CMSG_DATA(cmsg),
                    core::mem::size_of::<RawFd>(),
                );
            }

            #[cfg(target_os = "linux")]
            let send_flags: libc::c_int = libc::MSG_NOSIGNAL;
            #[cfg(not(target_os = "linux"))]
            let send_flags: libc::c_int = 0;

            loop {
                let rc = libc::sendmsg(stream.as_raw_fd(), &msg, send_flags);
                if rc >= 0 {
                    break;
                }
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
        }
        Ok(())
    }

    pub fn serve_region(
        socket_path: &Path,
        region: ShmRegion,
        total_queues: u32,
        total_slabs: u32,
        stop: Arc<AtomicBool>,
    ) -> std::io::Result<()> {
        if let Some(parent) = socket_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let _ = std::fs::remove_file(socket_path);
        let listener = UnixListener::bind(socket_path)?;
        // Allow all local guest desktop users to request a disjoint SHM queue/slab lease
        // without requiring manual group relogin (same model as /run/dbus/system_bus_socket).
        let _ = std::fs::set_permissions(socket_path, std::fs::Permissions::from_mode(0o666));
        listener.set_nonblocking(true)?;

        let bar2_fd = region.as_raw_fd();
        let mgr = Arc::new(Mutex::new(LeaseManager::new(
            total_queues,
            total_slabs,
            region.len() as u64,
        )));

        log::info!(
            "helios-guest-agent listening on {} (queues={}, super_slabs={}, shm_bytes={})",
            socket_path.display(),
            total_queues,
            total_slabs,
            region.len()
        );

        while !stop.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    let mgr_clone = mgr.clone();
                    let region_keepalive = region.clone();
                    thread::spawn(move || {
                        let _region = region_keepalive;
                        let (guard, reply) = LeaseGuard::acquire(mgr_clone);
                        let fd_opt = if guard.is_some() { bar2_fd } else { None };
                        if guard.is_some() {
                            log::info!(
                                "helios-guest-agent granted SHM lease: queue={} slab={}..+{}",
                                reply.queue_start,
                                reply.slab_start,
                                reply.slab_count
                            );
                        } else {
                            log::info!(
                                "helios-guest-agent SHM queues saturated; directing client to AF_VSOCK overflow"
                            );
                        }
                        if let Err(e) = send_lease_reply(&stream, reply, fd_opt) {
                            log::warn!("broker send_lease_reply failed: {e}");
                            return;
                        }
                        if guard.is_some() {
                            // Hold lease until client closes socket or exits/crashes (EOF).
                            let mut buf = [0u8; 16];
                            loop {
                                match stream.read(&mut buf) {
                                    Ok(0) => break,
                                    Ok(_) => continue,
                                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {
                                        continue;
                                    }
                                    Err(_) => break,
                                }
                            }
                            // Immediately tell `helios-host` to reclaim any orphaned `VkDevice`s
                            // and CUDA resources owned by this queue (even if the client crashed
                            // or was SIGKILL'd!), wait for ack, and drain/resync rings BEFORE
                            // returning `queue_start` to the free pool.
                            reclaim_queues_on_disconnect(
                                &_region,
                                reply.queue_start,
                                reply.queue_count,
                            );
                            log::info!(
                                "helios-guest-agent reclaimed SHM queue {} (slab={}..+{}) on client disconnect",
                                reply.queue_start,
                                reply.slab_start,
                                reply.slab_count
                            );
                        }
                        drop(guard);
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(e) => {
                    log::warn!("helios-guest-agent accept error: {e}");
                    thread::sleep(Duration::from_millis(25));
                }
            }
        }
        let _ = std::fs::remove_file(socket_path);
        Ok(())
    }

    pub fn run(socket_path: &Path, explicit_shm: Option<&Path>) -> Result<(), String> {
        let shm_path = discover_shm_path(explicit_shm)
            .ok_or_else(|| "no Helios SHM BAR2 or /dev/helios-shm0 found".to_owned())?;
        let lock_path = socket_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("/tmp"))
            .join("helios-shm-owner.lock");
        let _owner_lock = ShmOwnerLock::try_acquire(&lock_path)
            .map_err(|e| format!("failed to acquire SHM owner lock: {e}"))?
            .ok_or_else(|| "another Helios process already owns SHM".to_owned())?;

        let region =
            ShmRegion::open_file(&shm_path).map_err(|e| format!("open SHM failed: {e}"))?;
        let req_feats = FEAT_COHERENT_SHM
            | FEAT_BULK_ARENA
            | FEAT_MULTI_QUEUE
            | FEAT_TIMELINE_SLOTS
            | FEAT_VRAM_PRESSURE;
        let session = ShmGuestSession::attach_existing(region.clone())
            .or_else(|_| {
                ShmGuestSession::attach(region.clone(), req_feats, 8, Duration::from_secs(10))
            })
            .map_err(|e| format!("SHM attach/handshake failed: {e}"))?;
        let total_queues = session.geometry().queue_count;
        let total_slabs = compute_super_slab_count(session.geometry().coherent_heap_size);
        let stop = Arc::new(AtomicBool::new(false));
        serve_region(socket_path, region, total_queues, total_slabs, stop)
            .map_err(|e| format!("broker server error: {e}"))
    }
}

// ---------------------------------------------------------------------------
// Windows Named Pipe Server (`\\.\pipe\helios-shm-broker`)
// ---------------------------------------------------------------------------

#[cfg(target_os = "windows")]
pub mod windows_server {
    use super::{
        compute_super_slab_count, reclaim_queues_on_disconnect, LeaseGuard, LeaseManager,
    };
    use helios_shm::layout::{
        FEAT_BULK_ARENA, FEAT_COHERENT_SHM, FEAT_MULTI_QUEUE, FEAT_TIMELINE_SLOTS,
        FEAT_VRAM_PRESSURE,
    };
    use helios_shm::region::{ShmGuestSession, ShmOwnerLock, ShmRegion};
    use std::ffi::c_void;
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::Duration;

    const PIPE_ACCESS_DUPLEX: u32 = 0x0000_0003;
    const PIPE_TYPE_BYTE: u32 = 0x0000_0000;
    const PIPE_READMODE_BYTE: u32 = 0x0000_0000;
    const PIPE_WAIT: u32 = 0x0000_0000;
    const PIPE_UNLIMITED_INSTANCES: u32 = 255;
    const INVALID_HANDLE_VALUE: isize = -1;
    const ERROR_PIPE_CONNECTED: u32 = 535;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateNamedPipeW(
            lp_name: *const u16,
            dw_open_mode: u32,
            dw_pipe_mode: u32,
            n_max_instances: u32,
            n_out_buffer_size: u32,
            n_in_buffer_size: u32,
            n_default_time_out: u32,
            lp_security_attributes: *const c_void,
        ) -> isize;
        fn ConnectNamedPipe(h_named_pipe: isize, lp_overlapped: *mut c_void) -> i32;
        fn DisconnectNamedPipe(h_named_pipe: isize) -> i32;
        fn WriteFile(
            h_file: isize,
            lp_buffer: *const u8,
            n_number_of_bytes_to_write: u32,
            lp_number_of_bytes_written: *mut u32,
            lp_overlapped: *mut c_void,
        ) -> i32;
        fn ReadFile(
            h_file: isize,
            lp_buffer: *mut u8,
            n_number_of_bytes_to_read: u32,
            lp_number_of_bytes_read: *mut u32,
            lp_overlapped: *mut c_void,
        ) -> i32;
        fn FlushFileBuffers(h_file: isize) -> i32;
        fn CloseHandle(h_object: isize) -> i32;
        fn GetLastError() -> u32;
    }

    pub fn run(pipe_name: &str) -> Result<(), String> {
        let _owner_lock = ShmOwnerLock::try_acquire_global("Global\\HeliosShmOwner")
            .map_err(|e| format!("CreateMutexW failed: {e}"))?
            .ok_or_else(|| "another Helios Windows broker already owns SHM".to_owned())?;

        // Probe ivshmem.sys geometry once so we know exact queue_count and super_slab count.
        let (shm_region, total_queues, total_slabs, shm_len) = match ShmRegion::open_ivshmem() {
            Ok(region) => {
                let req_feats = FEAT_COHERENT_SHM
                    | FEAT_BULK_ARENA
                    | FEAT_MULTI_QUEUE
                    | FEAT_TIMELINE_SLOTS
                    | FEAT_VRAM_PRESSURE;
                let session = ShmGuestSession::attach_existing(region.clone())
                    .or_else(|_| {
                        ShmGuestSession::attach(
                            region.clone(),
                            req_feats,
                            4,
                            Duration::from_secs(10),
                        )
                    })
                    .map_err(|e| format!("ivshmem attach failed: {e}"))?;
                let q = session.geometry().queue_count;
                let s = compute_super_slab_count(session.geometry().coherent_heap_size);
                let len = region.len() as u64;
                (Some(region), q, s, len)
            }
            Err(e) => {
                log::warn!("ivshmem.sys not detected ({e}); directing clients to viosock");
                (None, 0, 0, 0)
            }
        };

        let mgr = Arc::new(Mutex::new(LeaseManager::new(
            total_queues,
            total_slabs,
            shm_len,
        )));
        let wide_name: Vec<u16> = pipe_name.encode_utf16().chain(core::iter::once(0)).collect();
        log::info!(
            "helios-guest-agent Windows Named Pipe broker listening on {pipe_name} (queues={total_queues}, slabs={total_slabs})"
        );

        loop {
            // SAFETY: Standard Win32 Named Pipe server loop.
            let pipe = unsafe {
                CreateNamedPipeW(
                    wide_name.as_ptr(),
                    PIPE_ACCESS_DUPLEX,
                    PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
                    PIPE_UNLIMITED_INSTANCES,
                    256,
                    256,
                    0,
                    core::ptr::null(),
                )
            };
            if pipe == INVALID_HANDLE_VALUE {
                return Err(format!(
                    "CreateNamedPipeW failed: {}",
                    std::io::Error::last_os_error()
                ));
            }
            // SAFETY: `pipe` is a valid named pipe handle.
            let connected = unsafe {
                let ok = ConnectNamedPipe(pipe, core::ptr::null_mut());
                ok != 0 || GetLastError() == ERROR_PIPE_CONNECTED
            };
            if !connected {
                unsafe {
                    let _ = CloseHandle(pipe);
                }
                continue;
            }
            let mgr_clone = mgr.clone();
            let region_clone = shm_region.clone();
            thread::spawn(move || {
                let (guard, reply) = LeaseGuard::acquire(mgr_clone);
                let bytes = reply.to_le_bytes();
                let mut written = 0u32;
                // SAFETY: `pipe` is a connected Win32 Named Pipe handle owned by this thread.
                unsafe {
                    let _ = WriteFile(
                        pipe,
                        bytes.as_ptr(),
                        bytes.len() as u32,
                        &mut written,
                        core::ptr::null_mut(),
                    );
                    let _ = FlushFileBuffers(pipe);
                    if guard.is_some() {
                        let mut buf = [0u8; 16];
                        let mut read_n = 0u32;
                        while ReadFile(
                            pipe,
                            buf.as_mut_ptr(),
                            buf.len() as u32,
                            &mut read_n,
                            core::ptr::null_mut(),
                        ) != 0
                            && read_n > 0
                        {}
                    }
                    let _ = DisconnectNamedPipe(pipe);
                    let _ = CloseHandle(pipe);
                }
                if guard.is_some() {
                    if let Some(ref reg) = region_clone {
                        reclaim_queues_on_disconnect(reg, reply.queue_start, reply.queue_count);
                    }
                }
                drop(guard);
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lease_manager_disjoint_allocation_overflow_and_reclaim() {
        let mgr = Arc::new(Mutex::new(LeaseManager::new(2, 2, 64 * 1024 * 1024)));

        let (g1, r1) = LeaseGuard::acquire(mgr.clone());
        assert!(g1.is_some());
        assert_eq!(r1.status, BROKER_STATUS_GRANTED);
        assert_eq!(r1.queue_start, 0);
        assert_eq!(r1.slab_start, 0);
        assert_eq!(r1.slab_count, 1);

        let (g2, r2) = LeaseGuard::acquire(mgr.clone());
        assert!(g2.is_some());
        assert_eq!(r2.status, BROKER_STATUS_GRANTED);
        assert_eq!(r2.queue_start, 1);
        assert_eq!(r2.slab_start, 1);

        // 3rd client overflows cleanly to AF_VSOCK!
        let (g3, r3) = LeaseGuard::acquire(mgr.clone());
        assert!(g3.is_none());
        assert_eq!(r3.status, BROKER_STATUS_OVERFLOW_VSOCK);
        assert_eq!(r3.queue_count, 0);

        // Drop client 1 -> queue 0 and slab 0 are immediately reclaimed!
        drop(g1);
        let (g4, r4) = LeaseGuard::acquire(mgr.clone());
        assert!(g4.is_some());
        assert_eq!(r4.status, BROKER_STATUS_GRANTED);
        assert_eq!(r4.queue_start, 0);
        assert_eq!(r4.slab_start, 0);
        assert_eq!(mgr.lock().unwrap().active_count(), 2);

        drop(g2);
        drop(g4);
        assert_eq!(mgr.lock().unwrap().active_count(), 0);
    }

    #[test]
    fn broker_lease_reply_le_roundtrip() {
        let orig = BrokerLeaseReply {
            magic: BROKER_LEASE_MAGIC,
            status: BROKER_STATUS_GRANTED,
            queue_start: 2,
            queue_count: 1,
            slab_start: 1,
            slab_count: 1,
            shm_len: 256 * 1024 * 1024,
        };
        let bytes = orig.to_le_bytes();
        assert_eq!(BrokerLeaseReply::from_le_bytes(&bytes), orig);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn unix_broker_scm_rights_passes_fd_and_reclaims_on_disconnect() {
        use helios_shm::region::ShmRegion;
        use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
        use std::os::unix::net::UnixStream;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::thread;
        use std::time::Duration;

        let region = ShmRegion::create_memfd("helios-broker-test", 4 * 1024 * 1024).unwrap();
        let sock_path = std::env::temp_dir().join(format!(
            "helios-guest-broker-test-{}.sock",
            std::process::id()
        ));
        let stop = Arc::new(AtomicBool::new(false));
        let stop_srv = stop.clone();
        let sock_srv = sock_path.clone();

        let srv = thread::spawn(move || {
            unix_server::serve_region(&sock_srv, region, 1, 1, stop_srv).unwrap();
        });

        // Wait briefly for listener bind
        for _ in 0..100 {
            if sock_path.exists() {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }

        let recv_lease = |stream: &UnixStream| -> (BrokerLeaseReply, Option<OwnedFd>) {
            let mut buf = [0u8; BrokerLeaseReply::SIZE];
            let mut iov = libc::iovec {
                iov_base: buf.as_mut_ptr().cast::<libc::c_void>(),
                iov_len: buf.len(),
            };
            let mut cmsg_space = [0u64; 8];
            unsafe {
                let mut msg: libc::msghdr = core::mem::zeroed();
                msg.msg_iov = &mut iov;
                msg.msg_iovlen = 1;
                msg.msg_control = cmsg_space.as_mut_ptr().cast::<libc::c_void>();
                msg.msg_controllen = core::mem::size_of_val(&cmsg_space) as _;
                let n = libc::recvmsg(stream.as_raw_fd(), &mut msg, 0);
                assert_eq!(n as usize, BrokerLeaseReply::SIZE);
                let mut got_fd = None;
                let mut cmsg = libc::CMSG_FIRSTHDR(&msg);
                while !cmsg.is_null() {
                    if (*cmsg).cmsg_level == libc::SOL_SOCKET
                        && (*cmsg).cmsg_type == libc::SCM_RIGHTS
                    {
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
                (BrokerLeaseReply::from_le_bytes(&buf), got_fd)
            }
        };

        // Client 1 gets queue 0 + valid BAR2 FD
        let c1 = UnixStream::connect(&sock_path).unwrap();
        let (r1, fd1) = recv_lease(&c1);
        assert_eq!(r1.status, BROKER_STATUS_GRANTED);
        assert_eq!(r1.queue_start, 0);
        assert!(fd1.is_some());

        // Client 2 overflows to AF_VSOCK while Client 1 is connected
        let c2 = UnixStream::connect(&sock_path).unwrap();
        let (r2, fd2) = recv_lease(&c2);
        assert_eq!(r2.status, BROKER_STATUS_OVERFLOW_VSOCK);
        assert!(fd2.is_none());
        drop(c2);

        // Disconnect Client 1 -> broker reclaims queue 0 for Client 3!
        drop(c1);
        drop(fd1);
        thread::sleep(Duration::from_millis(30));

        let c3 = UnixStream::connect(&sock_path).unwrap();
        let (r3, fd3) = recv_lease(&c3);
        assert_eq!(r3.status, BROKER_STATUS_GRANTED);
        assert_eq!(r3.queue_start, 0);
        assert!(fd3.is_some());
        drop(c3);
        drop(fd3);

        stop.store(true, Ordering::Release);
        srv.join().unwrap();
    }
}

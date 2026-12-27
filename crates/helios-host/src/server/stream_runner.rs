//! Wire-compatible TCP/TLS 1.3 and `AF_VSOCK` stream listeners and sandbox hardening.

use super::*;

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

const HOST_STREAM_BUF_CAP: usize = 256 * 1024;

/// Buffered stream wrapper eliminating double `read()`/`write()` syscalls per framed packet
/// on `AF_VSOCK` and `TCP + TLS 1.3`, bypassing internal buffers on payloads `>= 256 KiB`.
struct HostBufferedStream<S: Write> {
    inner: S,
    rx_buf: Vec<u8>,
    rx_pos: usize,
    rx_len: usize,
    tx_buf: Vec<u8>,
}

impl<S: Write> HostBufferedStream<S> {
    fn new(inner: S) -> Self {
        Self {
            inner,
            rx_buf: vec![0u8; HOST_STREAM_BUF_CAP],
            rx_pos: 0,
            rx_len: 0,
            tx_buf: Vec::with_capacity(HOST_STREAM_BUF_CAP),
        }
    }

    fn inner_mut(&mut self) -> &mut S {
        &mut self.inner
    }

    #[inline]
    fn has_buffered_tx(&self) -> bool {
        !self.tx_buf.is_empty()
    }

    /// Peeks the next packet opcode already buffered in `rx_buf` without blocking on I/O.
    /// `HeliosPacketHeader` stores `opcode: u16` LE at byte offset 4..6.
    #[inline]
    fn peek_next_rx_opcode(&self) -> Option<u16> {
        if self.rx_len.saturating_sub(self.rx_pos) < helios_shm::HeliosPacketHeader::SIZE {
            return None;
        }
        let off = self.rx_pos + 4;
        Some(u16::from_le_bytes([self.rx_buf[off], self.rx_buf[off + 1]]))
    }

    fn flush_tx(&mut self) -> std::io::Result<()> {
        if !self.tx_buf.is_empty() {
            let res = self.inner.write_all(&self.tx_buf);
            self.tx_buf.clear();
            res?;
        }
        Ok(())
    }
}

impl<S: Read + Write> Read for HostBufferedStream<S> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.rx_pos < self.rx_len {
            let avail = self.rx_len - self.rx_pos;
            let n = avail.min(buf.len());
            buf[..n].copy_from_slice(&self.rx_buf[self.rx_pos..self.rx_pos + n]);
            self.rx_pos += n;
            return Ok(n);
        }
        if buf.len() >= self.rx_buf.len() {
            return self.inner.read(buf);
        }
        let n = self.inner.read(&mut self.rx_buf)?;
        if n == 0 {
            return Ok(0);
        }
        let take = n.min(buf.len());
        buf[..take].copy_from_slice(&self.rx_buf[..take]);
        self.rx_pos = take;
        self.rx_len = n;
        Ok(take)
    }
}

impl<S: Write> Write for HostBufferedStream<S> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if buf.len() >= HOST_STREAM_BUF_CAP {
            self.flush_tx()?;
            return self.inner.write(buf);
        }
        if self.tx_buf.len() + buf.len() > HOST_STREAM_BUF_CAP {
            self.flush_tx()?;
        }
        self.tx_buf.extend_from_slice(buf);
        if self.tx_buf.len() >= HOST_STREAM_BUF_CAP {
            self.flush_tx()?;
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.flush_tx()?;
        self.inner.flush()
    }
}

#[cfg(target_os = "linux")]
fn tune_host_socket_buffers(fd: libc::c_int, is_vsock: bool) {
    const SOL_VSOCK: libc::c_int = 287;
    const SO_VM_SOCKETS_BUFFER_SIZE: libc::c_int = 0;
    const SO_VM_SOCKETS_BUFFER_MAX_SIZE: libc::c_int = 2;

    // SAFETY: `fd` is a valid open host socket FD.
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

fn run_stream_connection_with_trust<S: Read + Write>(
    stream: S,
    vm_id: String,
    services: Arc<HostServices>,
    hypervisor_bound: bool,
    mut on_authenticated: impl FnMut(&mut S),
) {
    let mut stream = HostBufferedStream::new(stream);
    let requires_auth = services.auth.requires_auth();
    let vm_id_log = vm_id.clone();
    let sess = VmSession::new(vm_id, services, None);
    sess.set_shm_hypervisor_bound(hypervisor_bound);
    let mut payload = Vec::with_capacity(4096);
    let mut decomp_buf = Vec::new();
    let mut auth_hook_fired = false;
    let mut pkt_count: u64 = 0;
    let mut last_op: u16 = 0;
    log::info!(
        "stream_runner: connected vm_id={} hypervisor_bound={} requires_auth={}",
        vm_id_log,
        hypervisor_bound,
        requires_auth
    );

    if !requires_auth || hypervisor_bound {
        on_authenticated(stream.inner_mut());
        auth_hook_fired = true;
    }

    loop {
        if stream.has_buffered_tx() && stream.peek_next_rx_opcode().is_none() {
            if let Err(e) = stream.flush() {
                log::warn!("stream_runner: vm_id={} tx flush err after {} pkts (last_op={:#06x}): {}", vm_id_log, pkt_count, last_op, e);
                break;
            }
        }
        let authenticated = sess.is_authenticated() || !requires_auth || hypervisor_bound;
        let limit = if authenticated {
            DEFAULT_POST_AUTH_LIMIT
        } else {
            DEFAULT_PRE_AUTH_LIMIT
        };
        let hdr = match read_stream_packet(&mut stream, limit, false, &mut payload) {
            Ok(h) => {
                pkt_count += 1;
                last_op = h.opcode;
                h
            }
            Err(e) => {
                log::info!("stream_runner: vm_id={} read closed/err after {} pkts (last_op={:#06x}): {}", vm_id_log, pkt_count, last_op, e);
                break;
            }
        };
        let (eff_flags, dispatch_payload): (u16, &[u8]) =
            if (hdr.flags & helios_shm::layout::FLAG_COMPRESSED) != 0 {
                if !authenticated {
                    break;
                }
                if helios_proto::vulkan::decompress_stream_payload(
                    &payload,
                    DEFAULT_POST_AUTH_LIMIT as usize,
                    &mut decomp_buf,
                )
                .is_err()
                {
                    break;
                }
                (
                    hdr.flags & !helios_shm::layout::FLAG_COMPRESSED,
                    decomp_buf.as_slice(),
                )
            } else {
                (hdr.flags, payload.as_slice())
            };
        let outcome = sess.handle_packet_with_drr(
            hdr.opcode,
            eff_flags,
            hdr.seq_id,
            0,
            hdr.context_id,
            dispatch_payload,
            None,
            None,
            None,
        );
        if decomp_buf.capacity() > 8 * 1024 * 1024 {
            decomp_buf.clear();
            decomp_buf.shrink_to(1024 * 1024);
        }
        if payload.capacity() > 8 * 1024 * 1024 {
            payload.clear();
            payload.shrink_to(1024 * 1024);
        }
        if !auth_hook_fired && sess.is_authenticated() {
            on_authenticated(stream.inner_mut());
            auth_hook_fired = true;
        }
        let mut wrote_out = false;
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
            wrote_out = true;
        }
        if let Some((mut reply_flags, reply_bytes)) = outcome.reply {
            let allow_compress = authenticated
                && hdr.opcode != op::OP_CTRL_AUTH_HELLO
                && hdr.opcode != op::OP_WSI_PRESENT
                && (reply_flags & helios_shm::layout::FLAG_COMPRESSED) == 0
                && reply_bytes.len() >= helios_proto::vulkan::STREAM_COMPRESS_MIN_BYTES;
            let compressed = if allow_compress {
                helios_proto::vulkan::compress_stream_payload(&reply_bytes)
            } else {
                None
            };
            let wire_reply = if let Some(ref c) = compressed {
                reply_flags |= helios_shm::layout::FLAG_COMPRESSED;
                c.as_slice()
            } else {
                reply_bytes.as_slice()
            };
            if write_stream_packet(
                &mut stream,
                hdr.opcode,
                reply_flags,
                hdr.seq_id,
                hdr.context_id,
                wire_reply,
                false,
            )
            .is_err()
            {
                break;
            }
            wrote_out = true;
        }
        // Coalesce pipelined `OP_VK_READ_MEMORY_RANGE` replies into a single `write()` syscall
        // when another readback request is already waiting in `rx_buf`; flush immediately for all
        // other opcodes or shutdown.
        let coalesce_pipelined = !sess.shutdown_requested()
            && stream.peek_next_rx_opcode() == Some(op::OP_VK_READ_MEMORY_RANGE);
        if wrote_out && !coalesce_pipelined && stream.flush().is_err() {
            break;
        }
        if sess.shutdown_requested() {
            let _ = stream.flush();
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
                    #[cfg(target_os = "linux")]
                    {
                        use std::os::fd::AsRawFd;
                        tune_host_socket_buffers(stream.as_raw_fd(), false);
                    }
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
    // Widen listening vsock buffer defaults so newly accepted guest connections negotiate a large credit window.
    tune_host_socket_buffers(fd, true);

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
            // Enlarge virtio-vsock credit window + socket buffers on accepted connection.
            tune_host_socket_buffers(cfd, true);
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

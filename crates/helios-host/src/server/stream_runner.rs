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

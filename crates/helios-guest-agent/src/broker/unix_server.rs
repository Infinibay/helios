//! Linux / Unix domain socket broker server with `SCM_RIGHTS` BAR2 FD passing.

use super::{
    compute_super_slab_geometry, reclaim_queues_for_epoch, BrokerChunkReq, BrokerChunkResp,
    BrokerLeaseReply, LeaseGuard, LeaseManager, BROKER_CHUNK_MAGIC, BROKER_CHUNK_OP_ACQUIRE,
    BROKER_CHUNK_OP_RELEASE, BROKER_CHUNK_STATUS_EXHAUSTED, BROKER_CHUNK_STATUS_GRANTED,
    SUB_SLAB_CHUNK_SIZE,
};
use helios_shm::layout::{
    FEAT_BULK_ARENA, FEAT_COHERENT_SHM, FEAT_MULTI_QUEUE, FEAT_TIMELINE_SLOTS, FEAT_VRAM_PRESSURE,
    HOST_STATE_ACTIVE, HOST_STATE_READY,
};
use helios_shm::region::{ShmGuestSession, ShmOwnerLock, ShmRegion};
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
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
            if v.trim().eq_ignore_ascii_case("0x1af4") && d.trim().eq_ignore_ascii_case("0x1110") {
                // Prefer Write-Combining (`resource2_wc`) so COHERENT_SHM writes and
                // VMOVNTDQA streaming reads run at full memory bandwidth (~10-20 GB/s)
                // instead of uncached (`UC-`) ~240 MB/s.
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

#[cfg(test)]
pub fn serve_region(
    socket_path: &Path,
    region: ShmRegion,
    total_queues: u32,
    total_slabs: u32,
    stop: Arc<AtomicBool>,
) -> std::io::Result<()> {
    serve_region_with_slab_size(
        socket_path,
        region,
        total_queues,
        total_slabs,
        32 * 1024 * 1024,
        stop,
    )
}

/// Detects a `helios-host` restart (`HOST_STATE_READY` or a changed `session_epoch` on the SHM
/// superblock), automatically completes the new SHM handshake, re-reads superblock geometry,
/// and resets `LeaseManager` so new clients attach cleanly without restarting `helios-guest-agent`.
fn maybe_reattach_on_host_restart(
    region: &ShmRegion,
    mgr: &Arc<Mutex<LeaseManager>>,
    current_epoch: &mut u64,
    broker_gen: &Arc<AtomicU64>,
    total_slabs_out: &mut u32,
) {
    let sb = region.superblock();
    let state = sb.host_state().load(Ordering::Acquire);
    let epoch = sb.session_epoch();
    let needs_reattach = state == HOST_STATE_READY
        || (state == HOST_STATE_ACTIVE && epoch != 0 && epoch != *current_epoch);
    if !needs_reattach {
        return;
    }
    let req_feats = FEAT_COHERENT_SHM
        | FEAT_BULK_ARENA
        | FEAT_MULTI_QUEUE
        | FEAT_TIMELINE_SLOTS
        | FEAT_VRAM_PRESSURE;
    let session = if state == HOST_STATE_READY {
        ShmGuestSession::attach(region.clone(), req_feats, 12, Duration::from_secs(5))
    } else {
        ShmGuestSession::attach_existing(region.clone())
    };
    match session {
        Ok(sess) => {
            let new_epoch = sess.attached_session_epoch();
            let new_queues = sess.geometry().queue_count;
            let (new_slab_sz, new_slabs) =
                compute_super_slab_geometry(sess.geometry().coherent_heap_size);
            let eff_slab_sz = new_slab_sz.max(SUB_SLAB_CHUNK_SIZE);
            let prev_epoch = *current_epoch;
            *current_epoch = new_epoch;
            *total_slabs_out = new_slabs;
            mgr.lock()
                .unwrap_or_else(|e| e.into_inner())
                .reset_geometry(new_queues, new_slabs, eff_slab_sz);
            broker_gen.fetch_add(1, Ordering::Release);
            let total_chunks =
                new_slabs * ((eff_slab_sz / SUB_SLAB_CHUNK_SIZE).clamp(1, 16) as u32);
            log::warn!(
                    "helios-guest-agent detected helios-host restart (epoch {prev_epoch:#x} -> {new_epoch:#x}); re-attached SHM (queues={new_queues}, super_slabs={new_slabs}, ondemand_8mib_chunks={total_chunks})"
                );
        }
        Err(e) => {
            log::warn!("helios-guest-agent failed to re-attach after host restart: {e}");
        }
    }
}

pub fn serve_region_with_slab_size(
    socket_path: &Path,
    region: ShmRegion,
    total_queues: u32,
    mut total_slabs: u32,
    super_slab_size: u64,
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
    let mgr = Arc::new(Mutex::new(LeaseManager::new_with_slab_size(
        total_queues,
        total_slabs,
        super_slab_size,
        region.len() as u64,
    )));
    let mut current_epoch = region.superblock().session_epoch();
    let broker_gen = Arc::new(AtomicU64::new(1));

    let total_chunks = total_slabs * ((super_slab_size / SUB_SLAB_CHUNK_SIZE).clamp(1, 16) as u32);
    log::info!(
            "helios-guest-agent listening on {} (queues={}, super_slabs={}, ondemand_8mib_chunks={}, shm_bytes={}, session_epoch={:#x})",
            socket_path.display(),
            total_queues,
            total_slabs,
            total_chunks,
            region.len(),
            current_epoch
        );

    while !stop.load(Ordering::Acquire) {
        maybe_reattach_on_host_restart(
            &region,
            &mgr,
            &mut current_epoch,
            &broker_gen,
            &mut total_slabs,
        );
        match listener.accept() {
            Ok((mut stream, _)) => {
                maybe_reattach_on_host_restart(
                    &region,
                    &mgr,
                    &mut current_epoch,
                    &broker_gen,
                    &mut total_slabs,
                );
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));
                let mgr_clone = mgr.clone();
                let region_keepalive = region.clone();
                let my_epoch = current_epoch;
                let my_gen = broker_gen.load(Ordering::Acquire);
                let gen_clone = broker_gen.clone();
                let slabs_enabled = total_slabs > 0;
                thread::spawn(move || {
                    let _region = region_keepalive;
                    let (guard, reply) = LeaseGuard::acquire_ondemand(mgr_clone.clone());
                    let fd_opt = if guard.is_some() { bar2_fd } else { None };
                    if guard.is_some() {
                        log::info!(
                                "helios-guest-agent granted SHM lease: queue={} (on-demand 8 MiB chunks enabled={})",
                                reply.queue_start,
                                slabs_enabled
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
                    if let Some(ref g) = guard {
                        let lease_id = g.lease_id();
                        // Serve on-demand 8/16/32 MiB chunk acquire/release RPCs until the
                        // client closes its socket, exits/crashes (EOF), or `helios-host` restarts.
                        let mut buf = [0u8; BrokerChunkReq::SIZE];
                        let mut host_restarted = false;
                        loop {
                            if gen_clone.load(Ordering::Acquire) != my_gen {
                                host_restarted = true;
                                break;
                            }
                            match stream.read_exact(&mut buf) {
                                Ok(()) => {
                                    if gen_clone.load(Ordering::Acquire) != my_gen {
                                        host_restarted = true;
                                        break;
                                    }
                                    let req = BrokerChunkReq::from_le_bytes(&buf);
                                    if req.magic != BROKER_CHUNK_MAGIC {
                                        continue;
                                    }
                                    let resp = match req.op {
                                        BROKER_CHUNK_OP_ACQUIRE => {
                                            let min_bytes = (req.arg0 as u64).max(1);
                                            let granted = mgr_clone
                                                .lock()
                                                .unwrap_or_else(|e| e.into_inner())
                                                .acquire_chunk(lease_id, min_bytes);
                                            match granted {
                                                Some((slab_id, base_offset, chunk_count)) => {
                                                    BrokerChunkResp {
                                                        magic: BROKER_CHUNK_MAGIC,
                                                        status: BROKER_CHUNK_STATUS_GRANTED,
                                                        slab_id,
                                                        chunk_count,
                                                        base_offset,
                                                    }
                                                }
                                                None => BrokerChunkResp {
                                                    magic: BROKER_CHUNK_MAGIC,
                                                    status: BROKER_CHUNK_STATUS_EXHAUSTED,
                                                    slab_id: 0,
                                                    chunk_count: 0,
                                                    base_offset: 0,
                                                },
                                            }
                                        }
                                        BROKER_CHUNK_OP_RELEASE => {
                                            let slab_id = (req.arg0 & 0xFFFF) as u16;
                                            let chunk_count = ((req.arg0 >> 16) & 0xFFFF) as u16;
                                            let base_offset = req.arg1;
                                            let ok = mgr_clone
                                                .lock()
                                                .unwrap_or_else(|e| e.into_inner())
                                                .release_chunk(
                                                    lease_id,
                                                    slab_id,
                                                    base_offset,
                                                    chunk_count,
                                                );
                                            BrokerChunkResp {
                                                magic: BROKER_CHUNK_MAGIC,
                                                status: if ok {
                                                    BROKER_CHUNK_STATUS_GRANTED
                                                } else {
                                                    BROKER_CHUNK_STATUS_EXHAUSTED
                                                },
                                                slab_id,
                                                chunk_count,
                                                base_offset,
                                            }
                                        }
                                        _ => BrokerChunkResp {
                                            magic: BROKER_CHUNK_MAGIC,
                                            status: BROKER_CHUNK_STATUS_EXHAUSTED,
                                            slab_id: 0,
                                            chunk_count: 0,
                                            base_offset: 0,
                                        },
                                    };
                                    if stream.write_all(&resp.to_le_bytes()).is_err() {
                                        break;
                                    }
                                }
                                Err(e)
                                    if e.kind() == std::io::ErrorKind::Interrupted
                                        || e.kind() == std::io::ErrorKind::WouldBlock
                                        || e.kind() == std::io::ErrorKind::TimedOut =>
                                {
                                    continue;
                                }
                                Err(_) => break,
                            }
                        }
                        if !host_restarted && gen_clone.load(Ordering::Acquire) == my_gen {
                            // Immediately tell `helios-host` to reclaim any orphaned `VkDevice`s
                            // and CUDA resources owned by this queue (even if the client crashed
                            // or was SIGKILL'd!), wait for ack, and drain/resync rings BEFORE
                            // returning `queue_start` and all chunks to the free pool.
                            reclaim_queues_for_epoch(
                                &_region,
                                reply.queue_start,
                                reply.queue_count,
                                Some(my_epoch),
                            );
                            log::info!(
                                    "helios-guest-agent reclaimed SHM queue {} and dynamic chunks on client disconnect",
                                    reply.queue_start,
                                );
                        }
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

/// On x86_64 OVMF KVM VMs, firmware installs a blanket `uncachable` MTRR over the
/// 64-bit PCI aperture (`base >= 4 GiB`), which overrides PAT `Write-Back` on
/// `/dev/helios-shm0` (dropping BAR2 read bandwidth from ~18 GB/s to ~240 MB/s).
/// All standard Linux PCI MMIO drivers already request explicit PAT `UC-` via `ioremap()`,
/// so disabling a 64-bit `uncachable` MTRR covering ivshmem BAR2 is safe and enables
/// hardware-coherent Write-Back caching for `/dev/helios-shm0`.
#[cfg(target_os = "linux")]
fn ensure_writeback_mtrr_for_ivshmem() {
    let Ok(entries) = std::fs::read_dir("/sys/bus/pci/devices") else {
        return;
    };
    let mut bar2_phys: Option<u64> = None;
    for entry in entries.flatten() {
        let p = entry.path();
        let v = std::fs::read_to_string(p.join("vendor")).unwrap_or_default();
        let d = std::fs::read_to_string(p.join("device")).unwrap_or_default();
        if v.trim().eq_ignore_ascii_case("0x1af4") && d.trim().eq_ignore_ascii_case("0x1110") {
            if let Ok(res_txt) = std::fs::read_to_string(p.join("resource")) {
                if let Some(line) = res_txt.lines().nth(2) {
                    if let Some(start_hex) = line.split_whitespace().next() {
                        if let Ok(addr) =
                            u64::from_str_radix(start_hex.trim_start_matches("0x"), 16)
                        {
                            if addr >= (1u64 << 32) {
                                bar2_phys = Some(addr);
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    let Some(bar2_addr) = bar2_phys else {
        return;
    };
    let Ok(mtrr_txt) = std::fs::read_to_string("/proc/mtrr") else {
        return;
    };
    for line in mtrr_txt.lines() {
        if !line.contains("uncachable") {
            continue;
        }
        // Format: `reg01: base=0x380000000000 (58720256MB), size=8388608MB, count=1: uncachable`
        let Some(reg_part) = line.strip_prefix("reg").and_then(|s| s.split(':').next()) else {
            continue;
        };
        let Ok(reg_num) = reg_part.trim().parse::<u32>() else {
            continue;
        };
        let Some(base_str) = line
            .split("base=0x")
            .nth(1)
            .and_then(|s| s.split_whitespace().next())
        else {
            continue;
        };
        let Ok(base) = u64::from_str_radix(base_str, 16) else {
            continue;
        };
        if base < (1u64 << 32) {
            continue;
        }
        let Some(size_mb_str) = line
            .split("size=")
            .nth(1)
            .and_then(|s| s.split("MB").next())
        else {
            continue;
        };
        let Ok(size_mb) = size_mb_str.trim().parse::<u64>() else {
            continue;
        };
        let end = base.saturating_add(size_mb.saturating_mul(1024 * 1024));
        if bar2_addr >= base
            && bar2_addr < end
            && std::fs::write("/proc/mtrr", format!("disable={reg_num}\n")).is_ok()
        {
            log::info!(
                    "helios-guest-agent disabled 64-bit uncachable MTRR reg{reg_num:02} (base=0x{base:x}) for Write-Back /dev/helios-shm0"
                );
        }
    }
}

pub fn run(socket_path: &Path, explicit_shm: Option<&Path>) -> Result<(), String> {
    let shm_path = discover_shm_path(explicit_shm)
        .ok_or_else(|| "no Helios SHM BAR2 or /dev/helios-shm0 found".to_owned())?;
    #[cfg(target_os = "linux")]
    if shm_path == Path::new("/dev/helios-shm0") {
        ensure_writeback_mtrr_for_ivshmem();
    }
    let lock_path = socket_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("/tmp"))
        .join("helios-shm-owner.lock");
    let _owner_lock = ShmOwnerLock::try_acquire(&lock_path)
        .map_err(|e| format!("failed to acquire SHM owner lock: {e}"))?
        .ok_or_else(|| "another Helios process already owns SHM".to_owned())?;

    let region = ShmRegion::open_file(&shm_path).map_err(|e| format!("open SHM failed: {e}"))?;
    let req_feats = FEAT_COHERENT_SHM
        | FEAT_BULK_ARENA
        | FEAT_MULTI_QUEUE
        | FEAT_TIMELINE_SLOTS
        | FEAT_VRAM_PRESSURE;
    let session = ShmGuestSession::attach_existing(region.clone())
        .or_else(|_| ShmGuestSession::attach(region.clone(), req_feats, 8, Duration::from_secs(10)))
        .map_err(|e| format!("SHM attach/handshake failed: {e}"))?;
    let total_queues = session.geometry().queue_count;
    let (super_slab_size, total_slabs) =
        compute_super_slab_geometry(session.geometry().coherent_heap_size);
    let stop = Arc::new(AtomicBool::new(false));
    serve_region_with_slab_size(
        socket_path,
        region,
        total_queues,
        total_slabs,
        super_slab_size.max(SUB_SLAB_CHUNK_SIZE),
        stop,
    )
    .map_err(|e| format!("broker server error: {e}"))
}

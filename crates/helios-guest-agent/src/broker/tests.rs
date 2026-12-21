//! Unit tests for `helios-guest-agent::broker`.

use std::sync::{Arc, Mutex};

use super::*;

#[test]
fn lease_manager_disjoint_allocation_overflow_and_reclaim() {
    let mgr = Arc::new(Mutex::new(LeaseManager::new(4, 2, 64 * 1024 * 1024)));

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

    // 3rd client still receives queue 2 with slab_count=0 (decoupled SHM queue!)
    let (g3, r3) = LeaseGuard::acquire(mgr.clone());
    assert!(g3.is_some());
    assert_eq!(r3.status, BROKER_STATUS_GRANTED);
    assert_eq!(r3.queue_start, 2);
    assert_eq!(r3.queue_count, 1);
    assert_eq!(r3.slab_count, 0);

    // 4th client still receives queue 3 with slab_count=0
    let (g4_q, r4_q) = LeaseGuard::acquire(mgr.clone());
    assert!(g4_q.is_some());
    assert_eq!(r4_q.queue_start, 3);
    assert_eq!(r4_q.slab_count, 0);

    // 5th client overflows cleanly to AF_VSOCK once all 4 queues are leased!
    let (g5, r5) = LeaseGuard::acquire(mgr.clone());
    assert!(g5.is_none());
    assert_eq!(r5.status, BROKER_STATUS_OVERFLOW_VSOCK);
    assert_eq!(r5.queue_count, 0);

    // Drop client 1 -> queue 0 and slab 0 are immediately reclaimed!
    drop(g1);
    let (g4, r4) = LeaseGuard::acquire(mgr.clone());
    assert!(g4.is_some());
    assert_eq!(r4.status, BROKER_STATUS_GRANTED);
    assert_eq!(r4.queue_start, 0);
    assert_eq!(r4.slab_start, 0);
    assert_eq!(r4.slab_count, 1);
    assert_eq!(mgr.lock().unwrap().active_count(), 4);

    drop(g2);
    drop(g3);
    drop(g4_q);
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

#[test]
fn ondemand_subslab_chunks_acquire_coalesce_release_and_reclaim() {
    // 5 × 32 MiB super-slabs = 20 × 8 MiB chunks!
    let mgr = Arc::new(Mutex::new(LeaseManager::new_with_slab_size(
        10,
        5,
        32 * 1024 * 1024,
        256 * 1024 * 1024,
    )));

    let (g1, r1) = LeaseGuard::acquire_ondemand(mgr.clone());
    let g1 = g1.unwrap();
    assert_eq!(r1.slab_start, BROKER_ONDEMAND_SLAB_MARKER);
    assert_eq!(r1.slab_count, 0);

    let (g2, _) = LeaseGuard::acquire_ondemand(mgr.clone());
    let g2 = g2.unwrap();

    // Client 1 leases one 8 MiB chunk (slab 0, offset 0) and one 16 MiB aligned run (slab 0, offset 16 MiB).
    let c1 = mgr
        .lock()
        .unwrap()
        .acquire_chunk(g1.lease_id(), 1024)
        .unwrap();
    assert_eq!(c1, (0, 0, 1));
    let c2 = mgr
        .lock()
        .unwrap()
        .acquire_chunk(g1.lease_id(), 12 * 1024 * 1024)
        .unwrap();
    assert_eq!(c2, (0, 16 * 1024 * 1024, 2));

    // Client 2 leases the remaining 8 MiB slot in slab 0 (offset 8 MiB) without colliding!
    let c3 = mgr
        .lock()
        .unwrap()
        .acquire_chunk(g2.lease_id(), 8 * 1024 * 1024)
        .unwrap();
    assert_eq!(c3, (0, 8 * 1024 * 1024, 1));

    // Explicit release of c2 frees slab 0's upper 16 MiB immediately.
    assert!(mgr
        .lock()
        .unwrap()
        .release_chunk(g1.lease_id(), 0, 16 * 1024 * 1024, 2));
    let c4 = mgr
        .lock()
        .unwrap()
        .acquire_chunk(g2.lease_id(), 16 * 1024 * 1024)
        .unwrap();
    assert_eq!(c4, (0, 16 * 1024 * 1024, 2));

    // Dropping g1 and g2 reclaims all chunks so a full 32 MiB run in slab 0 can be leased!
    drop(g1);
    drop(g2);
    let (g3, _) = LeaseGuard::acquire_ondemand(mgr.clone());
    let g3 = g3.unwrap();
    let full = mgr
        .lock()
        .unwrap()
        .acquire_chunk(g3.lease_id(), 32 * 1024 * 1024)
        .unwrap();
    assert_eq!(full, (0, 0, 4));

    // Verify 16-byte wire codec round-trips cleanly.
    let req = BrokerChunkReq {
        magic: BROKER_CHUNK_MAGIC,
        op: BROKER_CHUNK_OP_ACQUIRE,
        arg0: 8 * 1024 * 1024,
        arg1: 0,
    };
    assert_eq!(BrokerChunkReq::from_le_bytes(&req.to_le_bytes()), req);
    let resp = BrokerChunkResp {
        magic: BROKER_CHUNK_MAGIC,
        status: BROKER_CHUNK_STATUS_GRANTED,
        slab_id: 2,
        chunk_count: 1,
        base_offset: 8 * 1024 * 1024,
    };
    assert_eq!(BrokerChunkResp::from_le_bytes(&resp.to_le_bytes()), resp);
}

#[test]
fn lease_manager_reset_after_host_restart_ignores_stale_guard_drops() {
    let mgr = Arc::new(Mutex::new(LeaseManager::new_with_slab_size(
        2,
        1,
        32 * 1024 * 1024,
        64 * 1024 * 1024,
    )));

    // Old epoch client holds queue 0.
    let (stale_guard, r_old) = LeaseGuard::acquire_ondemand(mgr.clone());
    assert_eq!(r_old.queue_start, 0);

    // Host restarts with 4 queues -> broker resets LeaseManager.
    mgr.lock().unwrap().reset_geometry(4, 2, 32 * 1024 * 1024);
    assert_eq!(mgr.lock().unwrap().active_count(), 0);

    // New epoch client receives queue 0 under a strictly newer monotonic lease_id.
    let (fresh_guard, r_new) = LeaseGuard::acquire_ondemand(mgr.clone());
    assert_eq!(r_new.queue_start, 0);
    assert_eq!(mgr.lock().unwrap().active_count(), 1);

    // Late drop of stale_guard from the old epoch MUST NOT release fresh_guard's lease!
    drop(stale_guard);
    assert_eq!(mgr.lock().unwrap().active_count(), 1);

    // Dropping fresh_guard releases it cleanly.
    drop(fresh_guard);
    assert_eq!(mgr.lock().unwrap().active_count(), 0);
}

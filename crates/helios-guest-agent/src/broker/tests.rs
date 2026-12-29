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

    // Verify 16-byte wire codec round-trips cleanly (including packed op + req_id echo).
    let req = BrokerChunkReq {
        magic: BROKER_CHUNK_MAGIC,
        op: BROKER_CHUNK_OP_ACQUIRE | (7u32 << 16),
        arg0: 8 * 1024 * 1024,
        arg1: 0,
    };
    assert_eq!(BrokerChunkReq::from_le_bytes(&req.to_le_bytes()), req);
    assert_eq!(req.opcode(), BROKER_CHUNK_OP_ACQUIRE);
    assert_eq!(req.req_id(), 7);
    let resp = BrokerChunkResp {
        magic: BROKER_CHUNK_MAGIC,
        status: BROKER_CHUNK_STATUS_GRANTED,
        op: BROKER_CHUNK_OP_ACQUIRE as u8,
        req_id: 7,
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

#[test]
fn windows_overflow_policy_defaults_custom_overrides_and_basename_extraction() {
    use super::policy::{extract_exe_basename, OverflowPolicy};

    assert_eq!(
        extract_exe_basename(
            r"C:\Program Files (x86)\Steam\steamapps\common\3DMark\bin\x64\3DMark.exe"
        )
        .as_deref(),
        Some("3dmark.exe")
    );
    assert_eq!(
        extract_exe_basename(r"\Device\HarddiskVolume3\Apps\DXR_info.exe").as_deref(),
        Some("dxr_info.exe")
    );

    // Built-in defaults route launcher UIs & hardware probes to AF_VSOCK while letting real
    // 3D benchmark/game workloads claim the exclusive ivshmem BAR2 SHM lease.
    let def = OverflowPolicy::default();
    assert!(def.should_overflow(
        r"C:\Program Files (x86)\Steam\steamapps\common\3DMark\bin\x64\3DMark.exe"
    ));
    assert!(def.should_overflow("DXR_info.exe"));
    assert!(def.should_overflow("adapter_info.exe"));
    assert!(def.should_overflow("steamwebhelper.exe"));
    assert!(def.should_overflow("msedgewebview2.exe"));
    assert!(!def.should_overflow(
        r"C:\Program Files (x86)\Steam\steamapps\common\3DMark\dlc\speed-way-test\windows\bin\x64\3DMarkSpeedWay.exe"
    ));
    assert!(!def.should_overflow("3DMarkSolarBay.exe"));
    assert!(!def.should_overflow("3DMarkICFDemo.exe"));

    // Config file comments, additions, and `-` negations work alongside env overrides.
    let cfg = "\
        # Route custom launcher UI to AF_VSOCK\n\
        MyLauncherUI.exe # inline comment\n\
        -3dmark.exe\n";
    let custom = OverflowPolicy::from_sources(Some(cfg), Some("extra_probe.exe; +cef_helper.exe"));
    assert!(custom.should_overflow("mylauncherui.exe"));
    assert!(custom.should_overflow("extra_probe.exe"));
    assert!(custom.should_overflow("cef_helper.exe"));
    assert!(!custom.should_overflow("3dmark.exe"));

    // `!clear-defaults` replaces defaults completely with only operator-specified entries.
    let minimal = OverflowPolicy::from_sources(Some("!clear-defaults\nonly_this.exe\n"), None);
    assert_eq!(minimal.len(), 1);
    assert!(minimal.should_overflow("only_this.exe"));
    assert!(!minimal.should_overflow("steamwebhelper.exe"));
}

#[test]
fn steam_watch_fingerprint_detects_new_games_and_env_toggle() {
    use super::steam_watch::{compute_steam_fingerprint, is_auto_bind_enabled};
    use std::fs;

    assert!(is_auto_bind_enabled(None));
    assert!(is_auto_bind_enabled(Some("1")));
    assert!(is_auto_bind_enabled(Some("true")));
    assert!(!is_auto_bind_enabled(Some("0")));
    assert!(!is_auto_bind_enabled(Some("false")));
    assert!(!is_auto_bind_enabled(Some("off")));

    let root = std::env::temp_dir().join(format!("helios-steam-watch-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let common = root.join("steamapps").join("common");
    fs::create_dir_all(common.join("3DMark")).unwrap();
    fs::write(
        root.join("steamapps").join("appmanifest_223850.acf"),
        b"manifest1",
    )
    .unwrap();

    let fp1 = compute_steam_fingerprint(std::slice::from_ref(&root)).expect("fingerprint exists");
    let fp2 = compute_steam_fingerprint(std::slice::from_ref(&root)).expect("fingerprint stable");
    assert_eq!(fp1, fp2);

    // Downloading a new Steam game changes the fingerprint immediately.
    fs::create_dir_all(common.join("7 Days To Die")).unwrap();
    let fp3 = compute_steam_fingerprint(std::slice::from_ref(&root)).expect("fingerprint updated");
    assert_ne!(fp1, fp3);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn shared_chunk_request_dispatcher_handles_acquire_release_and_exhaustion() {
    let mgr = Arc::new(Mutex::new(LeaseManager::new_with_slab_size(
        2,
        1,
        16 * 1024 * 1024,
        64 * 1024 * 1024,
    )));
    let (guard, reply) = LeaseGuard::acquire_ondemand(mgr.clone());
    let guard = guard.expect("lease granted");
    assert_eq!(reply.slab_start, BROKER_ONDEMAND_SLAB_MARKER);
    assert_eq!(reply.slab_count, 0);

    // Acquire 1 × 8 MiB chunk with req_id = 42 and verify echoed op + req_id.
    let acq = handle_chunk_request(
        &mgr,
        guard.lease_id(),
        BrokerChunkReq {
            magic: BROKER_CHUNK_MAGIC,
            op: BROKER_CHUNK_OP_ACQUIRE | (42u32 << 16),
            arg0: 8 * 1024 * 1024,
            arg1: 0,
        },
    );
    assert_eq!(acq.status, BROKER_CHUNK_STATUS_GRANTED);
    assert_eq!(acq.op, BROKER_CHUNK_OP_ACQUIRE as u8);
    assert_eq!(acq.req_id, 42);
    assert_eq!(acq.slab_id, 0);
    assert_eq!(acq.chunk_count, 1);
    assert_eq!(acq.base_offset, 0);

    // Second 16 MiB request exhausts the 16 MiB slab (only 8 MiB remains).
    let exh = handle_chunk_request(
        &mgr,
        guard.lease_id(),
        BrokerChunkReq {
            magic: BROKER_CHUNK_MAGIC,
            op: BROKER_CHUNK_OP_ACQUIRE | (43u32 << 16),
            arg0: 16 * 1024 * 1024,
            arg1: 0,
        },
    );
    assert_eq!(exh.status, BROKER_CHUNK_STATUS_EXHAUSTED);
    assert_eq!(exh.op, BROKER_CHUNK_OP_ACQUIRE as u8);
    assert_eq!(exh.req_id, 43);

    // Release first 8 MiB chunk -> full 16 MiB acquire now succeeds!
    let rel = handle_chunk_request(
        &mgr,
        guard.lease_id(),
        BrokerChunkReq {
            magic: BROKER_CHUNK_MAGIC,
            op: BROKER_CHUNK_OP_RELEASE | (44u32 << 16),
            arg0: (acq.slab_id as u32) | ((acq.chunk_count as u32) << 16),
            arg1: acq.base_offset,
        },
    );
    assert_eq!(rel.status, BROKER_CHUNK_STATUS_GRANTED);
    assert_eq!(rel.op, BROKER_CHUNK_OP_RELEASE as u8);
    assert_eq!(rel.req_id, 44);

    let full = handle_chunk_request(
        &mgr,
        guard.lease_id(),
        BrokerChunkReq {
            magic: BROKER_CHUNK_MAGIC,
            op: BROKER_CHUNK_OP_ACQUIRE,
            arg0: 16 * 1024 * 1024,
            arg1: 0,
        },
    );
    assert_eq!(full.status, BROKER_CHUNK_STATUS_GRANTED);
    assert_eq!(full.chunk_count, 2);
}

#[test]
fn lease_manager_best_fit_preserves_pristine_slabs_and_supports_16_and_32_chunk_slabs() {
    const MIB: u64 = 1024 * 1024;
    // 1. 128 MiB super-slabs (chunks_per_slab = 16, 2048 MiB BAR2 scale).
    let mgr128 = Arc::new(Mutex::new(LeaseManager::new_with_slab_size(
        12,
        3,
        128 * MIB,
        2048 * MIB,
    )));
    let (g1, _) = LeaseGuard::acquire_ondemand(mgr128.clone());
    let g1 = g1.unwrap();
    let (g2, _) = LeaseGuard::acquire_ondemand(mgr128.clone());
    let g2 = g2.unwrap();

    // Acquire 1 × 8 MiB (opens slab 0), then a full 128 MiB (lands on pristine slab 1),
    // then another 8 MiB (packs into partial slab 0, leaving slab 2 pristine!).
    let a0 = mgr128
        .lock()
        .unwrap()
        .acquire_chunk(g1.lease_id(), 8 * MIB)
        .unwrap();
    assert_eq!(a0, (0, 0, 1));
    let full128 = mgr128
        .lock()
        .unwrap()
        .acquire_chunk(g2.lease_id(), 128 * MIB)
        .unwrap();
    assert_eq!(full128, (1, 0, 16));
    let a1 = mgr128
        .lock()
        .unwrap()
        .acquire_chunk(g1.lease_id(), 8 * MIB)
        .unwrap();
    assert_eq!(a1, (0, 8 * MIB as u32, 1));

    // Now make slab 0 pristine again while slab 1 becomes partial (8 MiB taken on slab 1),
    // and verify the next 8 MiB request packs into partial slab 1 INSTEAD of breaking pristine slab 0!
    assert!(mgr128.lock().unwrap().release_chunk(g1.lease_id(), 0, 0, 1));
    assert!(mgr128
        .lock()
        .unwrap()
        .release_chunk(g1.lease_id(), 0, 8 * MIB as u32, 1));
    assert!(mgr128
        .lock()
        .unwrap()
        .release_chunk(g2.lease_id(), 1, 0, 16));
    // Re-open slab 0 with a full 128 MiB, then 8 MiB lands in slab 1, then release slab 0 ->
    // now slab 0 is pristine and slab 1 is partial.
    let s0_full = mgr128
        .lock()
        .unwrap()
        .acquire_chunk(g2.lease_id(), 128 * MIB)
        .unwrap();
    assert_eq!(s0_full, (0, 0, 16));
    let s1_c0 = mgr128
        .lock()
        .unwrap()
        .acquire_chunk(g1.lease_id(), 8 * MIB)
        .unwrap();
    assert_eq!(s1_c0, (1, 0, 1));
    assert!(mgr128
        .lock()
        .unwrap()
        .release_chunk(g2.lease_id(), 0, 0, 16));

    // Slab 0 is pristine; slab 1 is partial -> next 8 MiB MUST pick slab 1!
    let s1_c1 = mgr128
        .lock()
        .unwrap()
        .acquire_chunk(g1.lease_id(), 8 * MIB)
        .unwrap();
    assert_eq!(s1_c1, (1, 8 * MIB as u32, 1));
    // And a full 128 MiB request still succeeds on pristine slab 0!
    let s0_full2 = mgr128
        .lock()
        .unwrap()
        .acquire_chunk(g2.lease_id(), 128 * MIB)
        .unwrap();
    assert_eq!(s0_full2, (0, 0, 16));
    drop(g1);
    drop(g2);

    // 2. 256 MiB super-slab (chunks_per_slab = 32): verify zero shift overflow across full u32 mask!
    let mgr256 = Arc::new(Mutex::new(LeaseManager::new_with_slab_size(
        4,
        1,
        256 * MIB,
        4096 * MIB,
    )));
    let (g3, _) = LeaseGuard::acquire_ondemand(mgr256.clone());
    let g3 = g3.unwrap();
    let full256 = mgr256
        .lock()
        .unwrap()
        .acquire_chunk(g3.lease_id(), 256 * MIB)
        .unwrap();
    assert_eq!(full256, (0, 0, 32));
    assert!(mgr256
        .lock()
        .unwrap()
        .release_chunk(g3.lease_id(), 0, 0, 32));
    // Re-acquire after full 32-bit mask release + drop reclaim
    let full256_again = mgr256
        .lock()
        .unwrap()
        .acquire_chunk(g3.lease_id(), 256 * MIB)
        .unwrap();
    assert_eq!(full256_again, (0, 0, 32));
    drop(g3);
    let (g4, _) = LeaseGuard::acquire_ondemand(mgr256.clone());
    let g4 = g4.unwrap();
    assert_eq!(
        mgr256
            .lock()
            .unwrap()
            .acquire_chunk(g4.lease_id(), 256 * MIB),
        Some((0, 0, 32))
    );
}

#[test]
fn acquire_ondemand_for_generation_aborts_across_host_restart() {
    let mgr = Arc::new(Mutex::new(LeaseManager::new_with_slab_size(
        2,
        1,
        32 * 1024 * 1024,
        64 * 1024 * 1024,
    )));
    let gen1 = mgr.lock().unwrap().generation();
    let (g1, r1) = LeaseGuard::acquire_ondemand_for_generation(mgr.clone(), gen1)
        .expect("matching generation succeeds");
    assert!(g1.is_some());
    assert_eq!(r1.queue_start, 0);

    // Simulate a host restart bumping generation atomically inside `reset_geometry`.
    let gen2 = mgr.lock().unwrap().reset_geometry(2, 1, 32 * 1024 * 1024);
    assert!(gen2 > gen1);

    // Stale client worker attempting to acquire under `gen1` MUST be rejected under the lock
    // without allocating any queue or polluting `active_count()`.
    assert!(LeaseGuard::acquire_ondemand_for_generation(mgr.clone(), gen1).is_none());
    assert_eq!(mgr.lock().unwrap().active_count(), 0);

    // Fresh client worker observing `gen2` acquires queue 0 cleanly without double-leasing.
    let (g2, r2) = LeaseGuard::acquire_ondemand_for_generation(mgr.clone(), gen2)
        .expect("fresh generation succeeds");
    assert!(g2.is_some());
    assert_eq!(r2.queue_start, 0);
    assert_eq!(mgr.lock().unwrap().active_count(), 1);
    drop(g1);
    assert_eq!(mgr.lock().unwrap().active_count(), 1);
    drop(g2);
    assert_eq!(mgr.lock().unwrap().active_count(), 0);
}

#[cfg(target_os = "linux")]
#[test]
fn reclaim_queues_for_epoch_quarantines_unacked_queues_until_host_restart() {
    use helios_shm::layout::{ShmLayoutConfig, FEAT_MULTI_QUEUE};
    use helios_shm::region::{ShmGuestSession, ShmHostSession, ShmRegion};
    use std::time::Duration;

    let mut cfg = ShmLayoutConfig::compact_for_testing(1);
    cfg.total_shm_size = 16 * 1024 * 1024;
    cfg.host_features = FEAT_MULTI_QUEUE;
    let total_shm_size = cfg.total_shm_size;
    let region = ShmRegion::create_memfd("helios-quarantine-test", total_shm_size).unwrap();
    let guest_region = region.clone();

    let host = ShmHostSession::init(region, cfg).unwrap();
    let host_epoch = host.session_epoch();
    let handshake = std::thread::spawn(move || {
        host.wait_guest_handshake(Duration::from_secs(3)).unwrap();
        host
    });
    let _guest = ShmGuestSession::attach(
        guest_region.clone(),
        FEAT_MULTI_QUEUE,
        1,
        Duration::from_secs(3),
    )
    .unwrap();
    let _host = handshake.join().unwrap();
    // Host is alive (epoch matches) but no worker thread replies to `OP_CTRL_DESTROY_CONTEXT`!
    let mgr = Arc::new(Mutex::new(LeaseManager::new_with_slab_size(
        1,
        0,
        32 * 1024 * 1024,
        total_shm_size as u64,
    )));
    let (guard, reply) = LeaseGuard::acquire_ondemand(mgr.clone());
    let mut guard = guard.expect("queue 0 leased");
    assert_eq!(reply.queue_start, 0);

    let failed = reclaim_queues_for_epoch(
        &guest_region,
        reply.queue_start,
        reply.queue_count,
        Some(host_epoch),
    );
    assert_eq!(failed, vec![0], "unacked queue 0 must be quarantined");
    guard.quarantine_queue();
    drop(guard);

    // Queue 0 MUST stay quarantined and NOT be returned to `free_queues`!
    {
        let m = mgr.lock().unwrap();
        assert_eq!(m.quarantined_queues(), &[0]);
        assert_eq!(m.active_count(), 0);
    }
    let (next_guard, next_reply) = LeaseGuard::acquire_ondemand(mgr.clone());
    assert!(next_guard.is_none());
    assert_eq!(next_reply.status, BROKER_STATUS_OVERFLOW_VSOCK);

    // Host restart (`reset_geometry`) clears quarantine and restores queue 0.
    mgr.lock().unwrap().reset_geometry(1, 0, 32 * 1024 * 1024);
    assert!(mgr.lock().unwrap().quarantined_queues().is_empty());
    let (fresh_guard, fresh_reply) = LeaseGuard::acquire_ondemand(mgr.clone());
    assert!(fresh_guard.is_some());
    assert_eq!(fresh_reply.queue_start, 0);
}

#[test]
fn policy_and_steam_watch_and_chunk_edge_cases() {
    use super::policy::{extract_exe_basename, OverflowPolicy};
    use super::steam_watch::{compute_steam_fingerprint, sibling_helios_ctl};
    use std::fs;

    // Basename extraction edge cases
    assert_eq!(extract_exe_basename(""), None);
    assert_eq!(extract_exe_basename("   \"\"  "), None);
    assert_eq!(extract_exe_basename("C:\\Games\\"), None);
    assert_eq!(
        extract_exe_basename("\"/usr/local/bin/GameClient.EXE\"").as_deref(),
        Some("gameclient.exe")
    );
    assert!(!OverflowPolicy::default().should_overflow(""));
    assert!(OverflowPolicy::default_config_path()
        .to_string_lossy()
        .contains("shm-broker-overflow.txt"));

    // Steam watch: missing roots -> None, multi-library VDF (modern + legacy + comments + escaped backslash)
    let root = std::env::temp_dir().join(format!(
        "helios-steam-vdf-test-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    assert_eq!(compute_steam_fingerprint(std::slice::from_ref(&root)), None);

    let lib2 = root.join("Lib2");
    fs::create_dir_all(root.join("steamapps").join("common")).unwrap();
    fs::create_dir_all(lib2.join("steamapps").join("common").join("CyberGame")).unwrap();
    let vdf = format!(
        "\"libraryfolders\"\n{{\n  // comment\n  \"0\"\n  {{\n    \"path\" \"{}\"\n  }}\n  \"1\" \"{}\"\n}}\n",
        root.to_string_lossy().replace('\\', "\\\\"),
        lib2.to_string_lossy().replace('\\', "\\\\"),
    );
    fs::write(root.join("steamapps").join("libraryfolders.vdf"), vdf).unwrap();
    let fp = compute_steam_fingerprint(std::slice::from_ref(&root)).expect("vdf fingerprint");
    assert!(fp.contains("game:cybergame"));

    // sibling_helios_ctl resolution
    let fake_agent = root.join("helios-guest-agent.exe");
    assert!(sibling_helios_ctl(&fake_agent).is_none());
    fs::write(root.join("helios-ctl.exe"), b"MZ").unwrap();
    assert_eq!(
        sibling_helios_ctl(&fake_agent).as_deref(),
        Some(root.join("helios-ctl.exe").as_path())
    );
    let _ = fs::remove_dir_all(&root);

    // LeaseManager & handle_chunk_request error paths
    assert_eq!(lease::compute_super_slab_count(8 * 1024 * 1024), 0);
    assert_eq!(lease::compute_super_slab_count(64 * 1024 * 1024), 2);

    let mgr_no_slabs = Arc::new(Mutex::new(LeaseManager::new(2, 0, 16 * 1024 * 1024)));
    let (g_ns, r_ns) = LeaseGuard::acquire_ondemand(mgr_no_slabs.clone());
    let g_ns = g_ns.unwrap();
    assert_eq!(r_ns.slab_start, 0);
    assert_eq!(
        mgr_no_slabs.lock().unwrap().acquire_chunk(g_ns.lease_id(), 1024),
        None
    );

    let mgr = Arc::new(Mutex::new(LeaseManager::new_with_slab_size(
        2,
        1,
        16 * 1024 * 1024,
        64 * 1024 * 1024,
    )));
    let (g, _) = LeaseGuard::acquire_ondemand(mgr.clone());
    let g = g.unwrap();
    // Request larger than super_slab_size -> None
    assert_eq!(
        mgr.lock().unwrap().acquire_chunk(g.lease_id(), 64 * 1024 * 1024),
        None
    );
    // Unknown lease_id -> None / false
    assert_eq!(mgr.lock().unwrap().acquire_chunk(999_999, 1024), None);
    assert!(!mgr.lock().unwrap().release_chunk(999_999, 0, 0, 1));
    // Unaligned offset -> false
    assert!(!mgr.lock().unwrap().release_chunk(g.lease_id(), 0, 1234, 1));
    // Releasing unowned chunk -> EXHAUSTED
    let bad_rel = handle_chunk_request(
        &mgr,
        g.lease_id(),
        BrokerChunkReq {
            magic: BROKER_CHUNK_MAGIC,
            op: BROKER_CHUNK_OP_RELEASE | (9u32 << 16),
            arg0: 1u32 << 16,
            arg1: 0,
        },
    );
    assert_eq!(bad_rel.status, BROKER_CHUNK_STATUS_EXHAUSTED);
    assert_eq!(bad_rel.req_id, 9);
    // Unknown opcode -> EXHAUSTED
    let bad_op = handle_chunk_request(
        &mgr,
        g.lease_id(),
        BrokerChunkReq {
            magic: BROKER_CHUNK_MAGIC,
            op: 0xEE | (12u32 << 16),
            arg0: 0,
            arg1: 0,
        },
    );
    assert_eq!(bad_op.status, BROKER_CHUNK_STATUS_EXHAUSTED);
    assert_eq!(bad_op.req_id, 12);
}

#[cfg(target_os = "linux")]
#[test]
fn reclaim_queues_succeeds_when_host_acks_and_skips_when_epoch_mismatches() {
    use helios_shm::layout::{ShmLayoutConfig, FEAT_MULTI_QUEUE, FLAG_SYNC_REPLY};
    use helios_shm::region::{ShmGuestSession, ShmHostSession, ShmRegion};
    use std::time::Duration;

    let mut cfg = ShmLayoutConfig::compact_for_testing(1);
    cfg.total_shm_size = 16 * 1024 * 1024;
    cfg.host_features = FEAT_MULTI_QUEUE;
    let region = ShmRegion::create_memfd("helios-reclaim-ok-test", cfg.total_shm_size).unwrap();
    let guest_region = region.clone();

    let mut host = ShmHostSession::init(region, cfg).unwrap();
    let host_epoch = host.session_epoch();
    let host_thread = std::thread::spawn(move || {
        host.wait_guest_handshake(Duration::from_secs(3)).unwrap();
        let mut hq = host.take_queue_channel(0, None).unwrap();
        let mut buf = Vec::new();
        if let Ok(Some(hdr)) = hq.cmd_rx.pop_blocking(&mut buf, Some(Duration::from_secs(2))) {
            assert_eq!(hdr.opcode, helios_proto::opcodes::OP_CTRL_DESTROY_CONTEXT);
            hq.comp_tx
                .push_blocking(
                    hdr.opcode,
                    FLAG_SYNC_REPLY,
                    hdr.seq_id,
                    hdr.context_id,
                    &[],
                    Some(Duration::from_secs(1)),
                )
                .unwrap();
        }
        host
    });
    let _guest = ShmGuestSession::attach(
        guest_region.clone(),
        FEAT_MULTI_QUEUE,
        1,
        Duration::from_secs(3),
    )
    .unwrap();

    // 1. Mismatched epoch returns empty immediately without touching queue 0.
    let stale_res = reclaim_queues_for_epoch(
        &guest_region,
        0,
        1,
        Some(host_epoch.wrapping_add(1)),
    );
    assert!(stale_res.is_empty());

    // 2. Matching epoch sends OP_CTRL_DESTROY_CONTEXT, receives ACK, and returns empty (not quarantined).
    let ok_res = reclaim_queues_for_epoch(&guest_region, 0, 1, Some(host_epoch));
    assert!(ok_res.is_empty());

    let _host = host_thread.join().unwrap();
}

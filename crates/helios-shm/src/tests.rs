use crate::*;
use core::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

fn test_region(size: u64) -> ShmRegion {
    #[cfg(target_os = "linux")]
    {
        ShmRegion::create_memfd("helios-shm-test", size).expect("create_memfd")
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        let p = std::env::temp_dir().join(format!("helios-test-{}.shm", std::process::id()));
        ShmRegion::create_file(&p, size).expect("create_file")
    }
    #[cfg(target_os = "windows")]
    {
        ShmRegion::create_anonymous(size).expect("create_anonymous")
    }
}

#[test]
fn crc32c_known_vector() {
    // Standard Castagnoli (iSCSI) check vector for ASCII "123456789"
    assert_eq!(crc32c(b"123456789"), 0xE306_9283);
    assert_eq!(crc32c(b""), 0x0000_0000);
}

#[test]
fn canonical_geometry_256m_and_64m() {
    let g256 = ComputedShmGeometry::compute(&ShmLayoutConfig::default()).expect("256M geometry");
    assert_eq!(g256.status_block_offset, 0x1000);
    assert_eq!(g256.queue_table_offset, 0x2000);
    assert_eq!(g256.rings_offset, 0x3000);
    assert_eq!(g256.bulk_arena_offset, 0x00A0_0000);
    assert_eq!(
        g256.bulk_arena_size,
        16 * 1024 * 1024 + BULK_ARENA_HEADER_SIZE as u64
    );
    assert_eq!(g256.coherent_heap_offset, 0x01C0_0000);
    assert_eq!(g256.coherent_heap_size, 228 * 1024 * 1024);
    assert_eq!(g256.max_inline_packet_bytes, MAX_INLINE_PACKET_CAP);

    let cfg64 = ShmLayoutConfig {
        total_shm_size: SHM_MIN_SIZE,
        ..ShmLayoutConfig::default()
    };
    let g64 = ComputedShmGeometry::compute(&cfg64).expect("64M geometry");
    assert_eq!(g64.coherent_heap_offset, 0x01C0_0000);
    assert_eq!(g64.coherent_heap_size, 36 * 1024 * 1024);
}

#[test]
fn host_status_block_telemetry_and_fence_epoch_slots() {
    let region = test_region(4 * 1024 * 1024);
    let host = ShmHostSession::init(region.clone(), ShmLayoutConfig::compact_for_testing(2))
        .expect("host init");
    let sb = host.status_block();

    assert!(!sb.is_device_lost());
    sb.mirror_vram_telemetry(
        128 * 1024 * 1024,
        256 * 1024 * 1024,
        512 * 1024 * 1024,
        VRAM_PRESSURE_ELEVATED,
        7,
    );
    assert_eq!(
        sb.vram_used_bytes().load(Ordering::Acquire),
        128 * 1024 * 1024
    );
    assert_eq!(
        sb.vram_pressure_level().load(Ordering::Acquire),
        VRAM_PRESSURE_ELEVATED
    );
    assert_eq!(sb.vram_pressure_seq().load(Ordering::Acquire), 7);

    // Monotonic fence_epoch slot verification (eliminates async vkResetFences ABA)
    assert_eq!(sb.read_sync_slot(42), Some(0));
    assert!(sb.write_sync_slot(42, 1));
    assert_eq!(sb.read_sync_slot(42), Some(1));
    assert!(sb.write_sync_slot(42, 2));
    assert_eq!(sb.read_sync_slot(42), Some(2));
    assert_eq!(sb.read_sync_slot(SYNC_SLOT_COUNT as u16), None);

    sb.mirror_present_pacing(
        100,
        999_999,
        1,
        144_000,
        1_100,
        PACING_FLAG_CLIENT_VRR_ENABLED,
        -250_000,
    );
    assert_eq!(sb.last_present_complete_id().load(Ordering::Acquire), 100);
    assert_eq!(sb.target_refresh_mhz().load(Ordering::Acquire), 144_000);
    assert_eq!(sb.last_encode_us().load(Ordering::Acquire), 1_100);
    assert_eq!(
        sb.pacing_flags().load(Ordering::Acquire),
        PACING_FLAG_CLIENT_VRR_ENABLED
    );
    assert_eq!(
        sb.pacing_phase_offset_ns().load(Ordering::Acquire),
        -250_000
    );

    sb.mirror_async_error(-2, 55, 1, 0x0150, true, 1);
    assert_eq!(sb.first_async_error_vk_result().load(Ordering::Acquire), -2);
    assert_eq!(sb.first_async_error_seq().load(Ordering::Acquire), 55);
    assert_eq!(
        sb.first_async_error_queue_op().load(Ordering::Acquire),
        (1 << 16) | 0x0150
    );
    assert_eq!(sb.async_error_count().load(Ordering::Acquire), 1);

    sb.set_device_lost();
    assert!(sb.is_device_lost());
}

#[test]
fn handshake_and_spsc_wrap_around_exact_boundaries() {
    let region = test_region(4 * 1024 * 1024);
    let mut host = ShmHostSession::init(region.clone(), ShmLayoutConfig::compact_for_testing(2))
        .expect("host init");

    let guest_region = region.clone();
    let guest_thread = thread::spawn(move || {
        ShmGuestSession::attach(
            guest_region,
            FEAT_COHERENT_SHM | FEAT_MULTI_QUEUE | FEAT_BULK_ARENA,
            2,
            Duration::from_secs(2),
        )
        .expect("guest attach")
    });

    let active = host
        .wait_guest_handshake(Duration::from_secs(2))
        .expect("host handshake");
    let mut guest = guest_thread.join().expect("guest join");
    assert_eq!(active, guest.active_features());
    assert_ne!(active & FEAT_BULK_ARENA, 0);

    let mut hq = host.take_queue_channel(0, None).expect("host q0");
    let mut gq = guest.take_queue_channel(0, None).expect("guest q0");
    gq.cmd_tx.set_crc_enabled(true);
    hq.cmd_rx.set_enforce_crc(true);

    // Push packets of varied unaligned payload sizes across multiple full wraps of the 64 KiB ring
    // to hit every wrap remainder (rem == 8, 16, 24, 32, ...) deterministically.
    let mut rx_buf = Vec::new();
    for i in 0..4000u64 {
        let len = ((i * 37 + 1) % 513) as usize;
        let payload: Vec<u8> = (0..len).map(|j| ((i as usize + j) & 0xFF) as u8).collect();
        let seq = gq.cmd_tx.alloc_seq();
        assert!(gq
            .cmd_tx
            .try_push(0x0128, FLAG_INLINE_CMD_BATCH, seq, 42, &payload)
            .expect("try_push"));

        let hdr = hq
            .cmd_rx
            .try_pop(&mut rx_buf)
            .expect("try_pop")
            .expect("some");
        assert_eq!(hdr.opcode, 0x0128);
        assert_eq!(hdr.flags, FLAG_INLINE_CMD_BATCH);
        assert_eq!(hdr.seq_id, seq);
        assert_eq!(hdr.context_id, 42);
        assert_eq!(hdr.payload_len as usize, len);
        assert_eq!(&rx_buf[HeliosPacketHeader::SIZE..], payload.as_slice());
        hq.cmd_rx.publish_consumed_seq(seq);
        assert_eq!(gq.cmd_tx.consumed_seq(), seq);
    }
}

#[test]
fn multithreaded_spsc_stress_with_backpressure_and_futex() {
    let region = test_region(4 * 1024 * 1024);
    assert_eq!(
        ShmLayoutConfig::default().doorbell_mode,
        DOORBELL_MODE_SPIN_POLL
    );
    let mut cfg = ShmLayoutConfig::compact_for_testing(2).with_same_kernel_futex();
    cfg.spin_budget_ns = 1_000; // Short spin to exercise Dekker futex sleep/wake transitions
    let mut host = ShmHostSession::init(region.clone(), cfg).expect("host init");

    let guest_region = region.clone();
    let gt = thread::spawn(move || {
        ShmGuestSession::attach(
            guest_region,
            FEAT_BULK_ARENA | FEAT_MULTI_QUEUE,
            2,
            Duration::from_secs(2),
        )
        .expect("attach")
    });
    host.wait_guest_handshake(Duration::from_secs(2))
        .expect("hs");
    let mut guest = gt.join().unwrap();

    let mut hq = host.take_queue_channel(1, None).unwrap();
    let mut gq = guest.take_queue_channel(1, None).unwrap();

    const COUNT: u64 = 20_000;
    let host_worker = thread::spawn(move || {
        let mut buf = Vec::with_capacity(4096);
        let mut received = 0u64;
        while received < COUNT {
            let hdr = hq
                .cmd_rx
                .pop_blocking(&mut buf, Some(Duration::from_secs(5)))
                .expect("valid packet")
                .expect("not timed out");
            received += 1;
            assert_eq!(hdr.seq_id, received);
            let body = &buf[HeliosPacketHeader::SIZE..];
            assert_eq!(body.len(), (received as usize % 300) + 1);
            assert_eq!(body[0], (received & 0xFF) as u8);
            if (hdr.flags & FLAG_SYNC_REPLY) != 0 {
                hq.comp_tx
                    .push_blocking(
                        hdr.opcode,
                        0,
                        hdr.seq_id,
                        hdr.context_id,
                        &hdr.seq_id.to_le_bytes(),
                        Some(Duration::from_secs(5)),
                    )
                    .expect("comp reply");
            }
        }
        hq.cmd_rx.publish_consumed_seq(received);
    });

    let mut comp_buf = Vec::with_capacity(256);
    for i in 1..=COUNT {
        let len = (i as usize % 300) + 1;
        let payload = vec![(i & 0xFF) as u8; len];
        let flags = if i % 500 == 0 { FLAG_SYNC_REPLY } else { 0 };
        let seq = gq.cmd_tx.alloc_seq();
        assert_eq!(seq, i);
        gq.cmd_tx
            .push_blocking(
                0x0200,
                flags,
                seq,
                1,
                &payload,
                Some(Duration::from_secs(5)),
            )
            .expect("push_blocking");
        if flags != 0 {
            let reply = gq
                .comp_rx
                .pop_blocking(&mut comp_buf, Some(Duration::from_secs(5)))
                .expect("comp pop")
                .expect("comp some");
            assert_eq!(reply.seq_id, seq);
            assert_eq!(&comp_buf[HeliosPacketHeader::SIZE..], &seq.to_le_bytes());
        }
    }

    host_worker.join().expect("host worker");
    assert_eq!(gq.cmd_tx.consumed_seq(), COUNT);
}

#[test]
fn bulk_arena_g2h_h2g_and_underflow_guard() {
    let region = test_region(4 * 1024 * 1024);
    let mut host = ShmHostSession::init(region.clone(), ShmLayoutConfig::compact_for_testing(1))
        .expect("host init");
    let guest_region = region.clone();
    let gt = thread::spawn(move || {
        ShmGuestSession::attach(guest_region, FEAT_BULK_ARENA, 1, Duration::from_secs(2))
            .expect("attach")
    });
    host.wait_guest_handshake(Duration::from_secs(2))
        .expect("hs");
    let mut guest = gt.join().unwrap();

    let mut hq = host.take_queue_channel(0, None).unwrap();
    let mut gq = guest.take_queue_channel(0, None).unwrap();
    let mut g_bulk = gq.bulk_tx.take().unwrap();
    let mut h_bulk = hq.bulk_rx.take().unwrap();

    // Stress wrap-around across the 192 KiB G2H sub-arena
    let mut out = Vec::new();
    for i in 0..200u32 {
        let len = 1024 + ((i as usize * 997) % 32768);
        let data: Vec<u8> = (0..len)
            .map(|j| ((i as usize + j * 3) & 0xFF) as u8)
            .collect();
        let r = g_bulk.try_write(&data).expect("write").expect("space");
        h_bulk.read_copy_out(&r, &mut out).expect("read_copy_out");
        assert_eq!(out, data);
    }

    // CRITICAL SECURITY TEST (Spec 02 §5.4 / §9.1 Step 5):
    // Forge a BulkArenaRef when g2h.head == g2h.tail (used_g2h == 0).
    // Must be rejected with InvalidArenaRef and MUST NOT advance local_tail past head!
    let tail_before = h_bulk.local_tail();
    let forged = BulkArenaRef {
        offset: tail_before % h_bulk.capacity(),
        len: 64,
        arena_epoch: 0,
        flags: 0,
    };
    assert_eq!(
        h_bulk.read_copy_out(&forged, &mut out),
        Err(ShmFault::InvalidArenaRef)
    );
    assert_eq!(h_bulk.local_tail(), tail_before);

    // Forge non-zero flags / unaligned offset / out-of-bounds length
    assert_eq!(
        h_bulk.read_copy_out(
            &BulkArenaRef {
                offset: 0,
                len: 64,
                arena_epoch: 0,
                flags: 1,
            },
            &mut out
        ),
        Err(ShmFault::InvalidArenaRef)
    );
    // L2 fix: forged stale arena_epoch must be rejected even when data is present
    let valid_ref = g_bulk
        .try_write(&[0x5Au8; 64])
        .expect("write")
        .expect("space");
    let mut bad_epoch_ref = valid_ref;
    bad_epoch_ref.arena_epoch = valid_ref.arena_epoch.wrapping_add(1);
    assert_eq!(
        h_bulk.read_copy_out(&bad_epoch_ref, &mut out),
        Err(ShmFault::InvalidArenaRef)
    );
    // Original valid ref still succeeds cleanly
    h_bulk
        .read_copy_out(&valid_ref, &mut out)
        .expect("valid ref");
    assert_eq!(out, vec![0x5Au8; 64]);
}

#[test]
fn l1_misaligned_tail_rejected_and_owner_lock_exclusive() {
    let region = test_region(4 * 1024 * 1024);
    let mut host = ShmHostSession::init(region.clone(), ShmLayoutConfig::compact_for_testing(1))
        .expect("host init");
    let q_off = host.geometry().queue_table_offset as usize;
    // Inject a misaligned cmd_tail (not 8-byte aligned) before claiming queue 0
    unsafe {
        let ctrl = region.base_ptr().add(q_off).cast::<QueuePairControl>();
        (*core::ptr::addr_of!((*ctrl).cmd_tail)).store(3, Ordering::Release);
    }
    assert!(matches!(
        host.take_queue_channel(0, None),
        Err(ShmError::Fault(ShmFault::CorruptCursor))
    ));

    #[cfg(unix)]
    {
        let lock_path = std::env::temp_dir().join(format!(
            "helios-owner-lock-test-{}.lock",
            std::process::id()
        ));
        let _first = ShmOwnerLock::try_acquire(&lock_path)
            .expect("acquire 1")
            .expect("should hold lock");
        let second = ShmOwnerLock::try_acquire(&lock_path).expect("acquire 2");
        assert!(
            second.is_none(),
            "second concurrent owner must fail non-blocking lock"
        );
        drop(_first);
        let third = ShmOwnerLock::try_acquire(&lock_path).expect("acquire 3");
        assert!(third.is_some(), "lock should be acquirable after drop");
        let _ = std::fs::remove_file(&lock_path);
    }
}

#[test]
fn adversarial_corrupt_headers_and_toctou_mutator() {
    let region = test_region(4 * 1024 * 1024);
    let mut host = ShmHostSession::init(region.clone(), ShmLayoutConfig::compact_for_testing(1))
        .expect("host init");
    let geom = host.geometry().clone();
    let mut hq = host.take_queue_channel(0, None).unwrap();
    let mut buf = Vec::new();

    // Pointer to Queue 0 control and ring buffer for adversarial injection
    let ctrl_ptr = unsafe {
        region
            .base_ptr()
            .add(geom.queue_table_offset as usize)
            .cast::<QueuePairControl>()
    };
    let ring_ptr = unsafe {
        region
            .base_ptr()
            .add(geom.queues[0].cmd_ring_offset as usize)
    };

    // 1. Corrupt cmd_head > capacity
    unsafe {
        (*core::ptr::addr_of!((*ctrl_ptr).cmd_head))
            .store(geom.queues[0].cmd_ring_capacity + 64, Ordering::Release)
    };
    assert_eq!(hq.cmd_rx.try_pop(&mut buf), Err(ShmFault::CorruptCursor));

    // 2. Forged OP_NOP_PAD with wrong total_len
    unsafe {
        let mut bad_pad = [0u8; 8];
        bad_pad[0..4].copy_from_slice(&32u32.to_le_bytes()); // rem is 65536, not 32!
        core::ptr::copy_nonoverlapping(bad_pad.as_ptr(), ring_ptr, 8);
        (*core::ptr::addr_of!((*ctrl_ptr).cmd_head)).store(32, Ordering::Release);
    }
    assert_eq!(
        hq.cmd_rx.try_pop(&mut buf),
        Err(ShmFault::InvalidPadSentinel)
    );

    // 3. Forged header with payload_len = u32::MAX (checked u64 overflow guard)
    unsafe {
        let bad = HeliosPacketHeader {
            total_len: 32,
            opcode: 0x0100,
            flags: 0,
            seq_id: 1,
            context_id: 0,
            payload_len: u32::MAX,
            crc32c: 0,
        }
        .to_le_bytes();
        core::ptr::copy_nonoverlapping(bad.as_ptr(), ring_ptr, 32);
        (*core::ptr::addr_of!((*ctrl_ptr).cmd_head)).store(32, Ordering::Release);
    }
    assert_eq!(hq.cmd_rx.try_pop(&mut buf), Err(ShmFault::MalformedPacket));

    // 4. Forged FLAG_COMPRESSED on SHM ring
    let cur_tail = hq.cmd_rx.local_tail();
    let off = (cur_tail & (geom.queues[0].cmd_ring_capacity - 1)) as usize;
    unsafe {
        let bad = HeliosPacketHeader::new_shm(0x0100, FLAG_COMPRESSED, 2, 0, 0, 0).to_le_bytes();
        core::ptr::copy_nonoverlapping(bad.as_ptr(), ring_ptr.add(off), 32);
        (*core::ptr::addr_of!((*ctrl_ptr).cmd_head)).store(cur_tail + 32, Ordering::Release);
    }
    assert_eq!(
        hq.cmd_rx.try_pop(&mut buf),
        Err(ShmFault::ForbiddenCompressedOnShm)
    );

    // 5. Concurrent adversarial TOCTOU mutator thread flipping random bytes in cmd_ring
    // while consumer pops — verifies ZERO panics and ZERO out-of-bounds memory access.
    let stop = Arc::new(AtomicBool::new(false));
    let stop_c = stop.clone();
    let reg_c = region.clone();
    let cmd_off = geom.queues[0].cmd_ring_offset as usize;
    let cmd_cap = geom.queues[0].cmd_ring_capacity as usize;
    let q_off = geom.queue_table_offset as usize;

    let attacker = thread::spawn(move || {
        let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
        let base = reg_c.base_ptr();
        while !stop_c.load(Ordering::Relaxed) {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let idx = ((rng as usize) % (cmd_cap / 8)) * 8;
            // SAFETY: `idx` is 8-byte aligned and `idx + 8 <= cmd_cap` inside valid SHM region.
            unsafe {
                core::ptr::write_volatile(base.add(cmd_off + idx).cast::<u64>(), rng);
                let ctrl = base.add(q_off).cast::<QueuePairControl>();
                let t = (*core::ptr::addr_of!((*ctrl).cmd_tail)).load(Ordering::Relaxed);
                (*core::ptr::addr_of!((*ctrl).cmd_head))
                    .store(t.wrapping_add(((rng >> 16) % 1024) * 8), Ordering::Release);
            }
        }
    });

    for _ in 0..5_000 {
        let _ = hq.cmd_rx.try_pop(&mut buf);
    }
    stop.store(true, Ordering::Relaxed);
    attacker.join().expect("attacker join");
}

#[test]
fn sequential_guest_reattach_and_attach_existing_state_guard() {
    let region = test_region(4 * 1024 * 1024);
    let mut host = ShmHostSession::init(region.clone(), ShmLayoutConfig::compact_for_testing(2))
        .expect("host init");

    // Before first handshake, `attach_existing` must reject HOST_STATE_READY with InvalidState.
    assert!(matches!(
        ShmGuestSession::attach_existing(region.clone()),
        Err(ShmError::InvalidState(HOST_STATE_READY))
    ));

    // Process #1 attaches and completes the initial READY -> ACTIVE handshake.
    let r1 = region.clone();
    let t1 = thread::spawn(move || {
        ShmGuestSession::attach(
            r1,
            FEAT_COHERENT_SHM | FEAT_MULTI_QUEUE | FEAT_BULK_ARENA,
            2,
            Duration::from_secs(2),
        )
        .expect("guest 1 attach")
    });
    let active = host
        .wait_guest_handshake(Duration::from_secs(2))
        .expect("host handshake");
    let mut guest1 = t1.join().expect("guest 1 join");
    let mut hq = host.take_queue_channel(0, None).expect("host q0");
    let mut rx_buf = Vec::new();
    let mut comp_buf = Vec::new();

    {
        let mut gq1 = guest1.take_queue_channel(0, None).expect("guest1 q0");
        let seq1 = gq1.cmd_tx.alloc_seq();
        assert_eq!(seq1, 1);
        gq1.cmd_tx
            .push_blocking(
                0x0003,
                FLAG_SYNC_REPLY,
                seq1,
                0,
                b"proc1",
                Some(Duration::from_secs(2)),
            )
            .expect("proc1 push");
        let h = hq
            .cmd_rx
            .pop_blocking(&mut rx_buf, Some(Duration::from_secs(2)))
            .expect("host pop1")
            .expect("some");
        assert_eq!(h.seq_id, seq1);
        assert_eq!(&rx_buf[HeliosPacketHeader::SIZE..], b"proc1");
        hq.comp_tx
            .push_blocking(0x0003, 0, seq1, 0, b"ack1", Some(Duration::from_secs(2)))
            .expect("host comp1");
        let c = gq1
            .comp_rx
            .pop_blocking(&mut comp_buf, Some(Duration::from_secs(2)))
            .expect("proc1 comp")
            .expect("some");
        assert_eq!(c.seq_id, seq1);
        assert_eq!(&comp_buf[HeliosPacketHeader::SIZE..], b"ack1");
    }
    // Process #1 exits; host stays in HOST_STATE_ACTIVE.
    drop(guest1);
    assert_eq!(
        host.superblock().host_state().load(Ordering::Acquire),
        HOST_STATE_ACTIVE
    );

    // Process #2 attaches directly via `attach()` without needing a new host handshake!
    let mut guest2 = ShmGuestSession::attach(
        region.clone(),
        FEAT_COHERENT_SHM | FEAT_MULTI_QUEUE | FEAT_BULK_ARENA,
        2,
        Duration::from_secs(2),
    )
    .expect("guest 2 re-attach");
    assert_eq!(guest2.active_features(), active);
    assert_eq!(
        host.superblock().guest_state().load(Ordering::Acquire),
        GUEST_STATE_ACTIVE
    );

    let mut gq2 = guest2.take_queue_channel(0, None).expect("guest2 q0");
    let seq2 = gq2.cmd_tx.alloc_seq();
    assert_eq!(seq2, 2);
    gq2.cmd_tx
        .push_blocking(
            0x0003,
            FLAG_SYNC_REPLY,
            seq2,
            0,
            b"proc2",
            Some(Duration::from_secs(2)),
        )
        .expect("proc2 push");
    let h2 = hq
        .cmd_rx
        .pop_blocking(&mut rx_buf, Some(Duration::from_secs(2)))
        .expect("host pop2")
        .expect("some");
    assert_eq!(h2.seq_id, seq2);
    assert_eq!(&rx_buf[HeliosPacketHeader::SIZE..], b"proc2");
    hq.comp_tx
        .push_blocking(0x0003, 0, seq2, 0, b"ack2", Some(Duration::from_secs(2)))
        .expect("host comp2");
    let c2 = gq2
        .comp_rx
        .pop_blocking(&mut comp_buf, Some(Duration::from_secs(2)))
        .expect("proc2 comp")
        .expect("some");
    assert_eq!(c2.seq_id, seq2);
    assert_eq!(&comp_buf[HeliosPacketHeader::SIZE..], b"ack2");

    // `attach_existing` also succeeds once HOST_STATE_ACTIVE.
    assert!(ShmGuestSession::attach_existing(region).is_ok());
}

#[test]
fn sync_slot_fetch_max_monotonic_and_explicit_reset() {
    let region = test_region(4 * 1024 * 1024);
    let host =
        ShmHostSession::init(region, ShmLayoutConfig::compact_for_testing(1)).expect("host init");
    let sb = host.status_block();

    // Monotonic `write_sync_slot` must never regress a slot behind a higher epoch.
    sb.write_sync_slot(3, 10);
    assert_eq!(sb.read_sync_slot(3), Some(10));
    sb.write_sync_slot(3, 5);
    assert_eq!(
        sb.read_sync_slot(3),
        Some(10),
        "write_sync_slot must use fetch_max and never regress"
    );
    sb.write_sync_slot(3, 12);
    assert_eq!(sb.read_sync_slot(3), Some(12));

    // Explicit `reset_sync_slot` resets for initial creation / recycle.
    sb.reset_sync_slot(3, 0);
    assert_eq!(sb.read_sync_slot(3), Some(0));
}

#[test]
fn ring_alignment_resync_and_queue_table_size_validation() {
    let region = test_region(4 * 1024 * 1024);
    let mut host = ShmHostSession::init(region.clone(), ShmLayoutConfig::compact_for_testing(2))
        .expect("host init");
    let geom = host.geometry().clone();

    // 1. Corrupt queue 0 `cmd_head` to an unaligned value (13): `resync_drop_pending` must realign it!
    let ctrl_ptr = unsafe { region.base_ptr().add(geom.queue_table_offset as usize) }
        .cast::<QueuePairControl>();
    let mut hq = host.take_queue_channel(0, None).expect("host q0");
    unsafe {
        (*core::ptr::addr_of!((*ctrl_ptr).cmd_head)).store(13, Ordering::Release);
    }
    let _ = hq.cmd_rx.try_pop(&mut Vec::new());
    hq.cmd_rx.resync_drop_pending();
    let aligned_head =
        unsafe { (*core::ptr::addr_of!((*ctrl_ptr).cmd_head)).load(Ordering::Acquire) };
    let aligned_tail =
        unsafe { (*core::ptr::addr_of!((*ctrl_ptr).cmd_tail)).load(Ordering::Acquire) };
    assert_eq!(aligned_head, 16);
    assert_eq!(aligned_tail, 16);
    assert_eq!(aligned_head & 7, 0);

    // 2. Corrupt queue 1 `cmd_head` unaligned before guest `take_queue_channel`: must reject!
    let ctrl1_ptr = unsafe {
        region
            .base_ptr()
            .add(geom.queue_table_offset as usize + QUEUE_PAIR_CONTROL_STRIDE as usize)
    }
    .cast::<QueuePairControl>();
    unsafe {
        (*core::ptr::addr_of!((*ctrl1_ptr).cmd_head)).store(5, Ordering::Release);
    }
    let sb = host.superblock();
    sb.host_state().store(HOST_STATE_ACTIVE, Ordering::Release);
    let mut guest = ShmGuestSession::attach_existing(region.clone()).expect("attach_existing");
    assert!(matches!(
        guest.take_queue_channel(1, None),
        Err(ShmError::Fault(ShmFault::CorruptCursor))
    ));

    // 3. Truncate `queue_table_size` in superblock so `queue_count * QUEUE_PAIR_CONTROL_STRIDE`
    //    exceeds `queue_table_size`: `ShmGuestSession::attach_existing` must reject it!
    let raw_sb = region.base_ptr().cast::<ShmSuperblock>();
    unsafe {
        (*raw_sb).queue_table_size = QUEUE_PAIR_CONTROL_STRIDE as u64; // too small for 2 queues
    }
    assert!(matches!(
        ShmGuestSession::attach_existing(region),
        Err(ShmError::InvalidSuperblock(_))
    ));
}

#[test]
fn session_epoch_detects_host_shutdown_and_restart_immediately() {
    let region = test_region(4 * 1024 * 1024);
    let mut cfg1 = ShmLayoutConfig::compact_for_testing(2);
    cfg1.session_epoch = 0; // auto-generate unique non-zero epoch
    let host1 = ShmHostSession::init(region.clone(), cfg1).expect("host1 init");
    let epoch1 = host1.session_epoch();
    assert_ne!(epoch1, 0);

    let host_reg = region.clone();
    let t = std::thread::spawn(move || {
        let _ = host1.wait_guest_handshake(Duration::from_secs(2));
        host1
    });
    let guest = ShmGuestSession::attach(
        host_reg,
        FEAT_BULK_ARENA | FEAT_MULTI_QUEUE,
        2,
        Duration::from_secs(2),
    )
    .expect("guest attach");
    let host1 = t.join().unwrap();

    assert_eq!(guest.attached_session_epoch(), epoch1);
    assert!(!guest.is_host_session_stale());

    // 1. Host marks graceful shutdown -> guest sees stale immediately!
    host1.mark_shutdown();
    assert!(guest.is_host_session_stale());

    // 2. New host restarts on the same SHM region with a fresh epoch -> old guest STILL sees stale!
    let mut cfg2 = ShmLayoutConfig::compact_for_testing(4);
    cfg2.session_epoch = 0;
    let host2 = ShmHostSession::init(region.clone(), cfg2).expect("host2 init");
    let epoch2 = host2.session_epoch();
    assert_ne!(epoch2, 0);
    assert_ne!(epoch2, epoch1);
    assert!(guest.is_host_session_stale());

    // 3. New guest attaches cleanly to epoch2 and sees fresh geometry (4 queues) and non-stale state.
    let t2 = std::thread::spawn(move || {
        let _ = host2.wait_guest_handshake(Duration::from_secs(2));
        host2
    });
    let guest2 = ShmGuestSession::attach(
        region.clone(),
        FEAT_BULK_ARENA | FEAT_MULTI_QUEUE,
        4,
        Duration::from_secs(2),
    )
    .expect("guest2 attach");
    let _host2 = t2.join().unwrap();
    assert_eq!(guest2.attached_session_epoch(), epoch2);
    assert_eq!(guest2.geometry().queue_count, 4);
    assert!(!guest2.is_host_session_stale());
    assert!(guest.is_host_session_stale());
}

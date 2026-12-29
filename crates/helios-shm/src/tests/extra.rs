use super::test_region;
use crate::region::helios_shm_win::*;
use crate::*;
use core::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

#[test]
fn alignment_helpers_and_wire_header_roundtrip() {
    assert_eq!(align_up_8_u64(0), 0);
    assert_eq!(align_up_8_u64(1), 8);
    assert_eq!(align_up_8_u64(8), 8);
    assert_eq!(align_up_8_u64(9), 16);
    assert_eq!(align_up_8(0), 0);
    assert_eq!(align_up_8(7), 8);
    assert_eq!(align_up_64_u64(0), 0);
    assert_eq!(align_up_64_u64(1), 64);
    assert_eq!(align_up_64_u64(64), 64);
    assert_eq!(align_up_4096_u64(1), 4096);
    assert_eq!(align_down_4096_u64(4095), 0);
    assert_eq!(align_down_4096_u64(8193), 8192);
    assert_eq!(align_up_u64(1, 256), 256);
    assert_eq!(align_up_u64(256, 256), 256);
    wc_store_fence();

    let hdr_shm = HeliosPacketHeader::new_shm(0x0123, FLAG_SYNC_REPLY, 99, 7, 13, 0xABCD_1234);
    assert_eq!(hdr_shm.total_len, 48); // 32 + 13 -> aligned up to 48
    let bytes = hdr_shm.to_le_bytes();
    assert_eq!(HeliosPacketHeader::from_le_bytes(&bytes), hdr_shm);

    let hdr_stream = HeliosPacketHeader::new_stream(0x0123, 0, 5, 2, 13, 0);
    assert_eq!(hdr_stream.total_len, 45); // stream header is not 8-byte padded
    assert_eq!(
        HeliosPacketHeader::from_le_bytes(&hdr_stream.to_le_bytes()),
        hdr_stream
    );

    let bref = BulkArenaRef {
        offset: 0x1000,
        len: 4096,
        arena_epoch: 3,
        flags: 0,
    };
    assert_eq!(BulkArenaRef::from_le_bytes(&bref.to_le_bytes()), bref);

    // Windows helios_shm.sys IOCTL ABI sanity
    assert_eq!(HELIOS_SHM_DRIVER_MAGIC, u32::from_le_bytes(*b"HLHS"));
    assert_eq!(HELIOS_SHM_DRIVER_VERSION, 1);
    assert_eq!(IOCTL_HELIOS_SHM_GET_INFO, 0x8000_2000);
    assert_eq!(IOCTL_HELIOS_SHM_MAP, 0x8000_2004);
    assert_eq!(IOCTL_HELIOS_SHM_UNMAP, 0x8000_2008);
    assert_eq!(
        HeliosShmInfo {
            magic: HELIOS_SHM_DRIVER_MAGIC,
            version: HELIOS_SHM_DRIVER_VERSION,
            cache_mode: HELIOS_SHM_CACHE_WB,
            reserved: 0,
            bar2_size: MIN_HELIOS_SHM_BAR2_SIZE,
        }
        .cache_mode,
        HELIOS_SHM_CACHE_WB
    );
    assert_eq!(
        HeliosShmMapResp {
            ptr: 0x1000_0000,
            size: MIN_HELIOS_SHM_BAR2_SIZE,
            cache_mode: HELIOS_SHM_CACHE_WC,
            reserved: 0,
        }
        .cache_mode,
        HELIOS_SHM_CACHE_WC
    );
}

#[test]
fn geometry_compute_validation_errors_and_feature_toggles() {
    // queue_count == 0 and > MAX_QUEUES
    let mut cfg = ShmLayoutConfig::compact_for_testing(0);
    assert!(ComputedShmGeometry::compute(&cfg).is_err());
    cfg.queue_count = MAX_QUEUES + 1;
    assert!(ComputedShmGeometry::compute(&cfg).is_err());

    // Non-page-aligned or oversized total_shm_size
    cfg = ShmLayoutConfig::compact_for_testing(1);
    cfg.total_shm_size += 123;
    assert!(ComputedShmGeometry::compute(&cfg).is_err());
    cfg.total_shm_size = SHM_MAX_SIZE + 4096;
    assert!(ComputedShmGeometry::compute(&cfg).is_err());

    // Bad cmd / comp ring capacities
    cfg = ShmLayoutConfig::compact_for_testing(1);
    cfg.cmd_ring_capacity = 48 * 1024; // not power of two
    assert!(ComputedShmGeometry::compute(&cfg).is_err());
    cfg.cmd_ring_capacity = 32 * 1024; // < MIN_RING_CAPACITY
    assert!(ComputedShmGeometry::compute(&cfg).is_err());

    cfg = ShmLayoutConfig::compact_for_testing(1);
    cfg.comp_ring_capacity = 100_000;
    assert!(ComputedShmGeometry::compute(&cfg).is_err());

    // Non-power-of-two coherent_heap_align
    cfg = ShmLayoutConfig::compact_for_testing(1);
    cfg.coherent_heap_align = 6144;
    assert!(ComputedShmGeometry::compute(&cfg).is_err());

    // bulk_per_queue_bytes too small (< 16 KiB)
    cfg = ShmLayoutConfig::compact_for_testing(1);
    cfg.bulk_per_queue_bytes = 8192;
    assert!(ComputedShmGeometry::compute(&cfg).is_err());

    // SHM too small for rings + bulk
    cfg = ShmLayoutConfig::compact_for_testing(4);
    cfg.total_shm_size = 64 * 1024;
    assert!(ComputedShmGeometry::compute(&cfg).is_err());

    // Bulk disabled + COHERENT_SHM disabled yields zeroed offsets/sizes
    cfg = ShmLayoutConfig::compact_for_testing(2);
    cfg.host_features = FEAT_MULTI_QUEUE;
    let g = ComputedShmGeometry::compute(&cfg).expect("no-bulk no-coh");
    assert_eq!(g.bulk_arena_offset, 0);
    assert_eq!(g.bulk_arena_size, 0);
    assert_eq!(g.coherent_heap_offset, 0);
    assert_eq!(g.coherent_heap_size, 0);
    assert_eq!(g.queues[0].queue_role, QUEUE_ROLE_CONTROL);
    assert_eq!(g.queues[1].queue_role, QUEUE_ROLE_GENERAL);
}

#[test]
fn ring_validation_backpressure_crc_faults_and_double_claim() {
    let region = test_region(4 * 1024 * 1024);
    let mut host = ShmHostSession::init(region.clone(), ShmLayoutConfig::compact_for_testing(1))
        .expect("host init");
    let guest_reg = region.clone();
    let gt = thread::spawn(move || {
        ShmGuestSession::attach(guest_reg, FEAT_BULK_ARENA, 1, Duration::from_secs(2))
            .expect("attach")
    });
    host.wait_guest_handshake(Duration::from_secs(2)).expect("hs");
    let mut guest = gt.join().unwrap();

    // Claiming out-of-range queue fails; claiming queue 0 twice fails with QueueAlreadyClaimed
    assert!(host.take_queue_channel(5, None).is_err());
    let mut hq = host.take_queue_channel(0, None).expect("host q0");
    assert!(matches!(
        host.take_queue_channel(0, None),
        Err(ShmError::QueueAlreadyClaimed(0))
    ));
    let mut gq = guest.take_queue_channel(0, None).expect("guest q0");
    assert!(matches!(
        guest.take_queue_channel(0, None),
        Err(ShmError::QueueAlreadyClaimed(0))
    ));

    // Empty ring returns Ok(None) and pop_blocking times out
    let mut buf = Vec::new();
    assert_eq!(hq.cmd_rx.try_pop(&mut buf).unwrap(), None);
    assert_eq!(
        hq.cmd_rx
            .pop_blocking(&mut buf, Some(Duration::from_millis(2)))
            .unwrap(),
        None
    );

    // Invalid producer calls: OP_NOP_PAD, FLAG_COMPRESSED, oversized payload
    assert!(gq.cmd_tx.try_push(OP_NOP_PAD, 0, 1, 0, b"x").is_err());
    assert!(gq
        .cmd_tx
        .try_push(0x0003, FLAG_COMPRESSED, 1, 0, b"x")
        .is_err());
    let too_big = vec![0u8; gq.cmd_tx.max_inline_packet_bytes() as usize + 1];
    assert!(matches!(
        gq.cmd_tx.try_push(0x0003, 0, 1, 0, &too_big),
        Err(ShmError::PacketTooLarge { .. })
    ));

    // Fill the 64 KiB ring until try_push returns Ok(false) and push_blocking times out
    let chunk = vec![0xABu8; 4000];
    let mut pushed = 0usize;
    while gq.cmd_tx.try_push(0x0003, 0, pushed as u64 + 1, 0, &chunk).unwrap() {
        pushed += 1;
        assert!(pushed < 64);
    }
    assert!(pushed >= 10);
    assert!(matches!(
        gq.cmd_tx
            .push_blocking(0x0003, 0, 999, 0, &chunk, Some(Duration::from_millis(2))),
        Err(ShmError::Timeout)
    ));

    // Drain all pushed packets
    for _ in 0..pushed {
        assert!(hq.cmd_rx.try_pop(&mut buf).unwrap().is_some());
    }
    assert_eq!(hq.cmd_rx.try_pop(&mut buf).unwrap(), None);

    // CRC enforcement rejects zero-CRC packet when enforce_crc is enabled
    gq.cmd_tx.set_crc_enabled(false);
    hq.cmd_rx.set_enforce_crc(true);
    assert!(gq.cmd_tx.try_push(0x0003, 0, 100, 0, b"no-crc").unwrap());
    assert!(matches!(
        hq.cmd_rx.try_pop(&mut buf),
        Err(ShmFault::CrcMismatch { .. })
    ));
}

#[test]
fn bulk_arena_error_cases_full_timeout_and_resync() {
    let region = test_region(4 * 1024 * 1024);
    let mut host = ShmHostSession::init(region.clone(), ShmLayoutConfig::compact_for_testing(1))
        .expect("host init");
    let guest_reg = region.clone();
    let gt = thread::spawn(move || {
        ShmGuestSession::attach(guest_reg, FEAT_BULK_ARENA, 1, Duration::from_secs(2))
            .expect("attach")
    });
    host.wait_guest_handshake(Duration::from_secs(2)).expect("hs");
    let mut guest = gt.join().unwrap();

    let mut hq = host.take_queue_channel(0, None).unwrap();
    let mut gq = guest.take_queue_channel(0, None).unwrap();
    let mut prod = gq.bulk_tx.take().unwrap();
    let mut cons = hq.bulk_rx.take().unwrap();

    // Empty slice and oversized slice rejected
    assert!(prod.try_write(&[]).is_err());
    let oversized = vec![0u8; prod.max_slice_len() as usize + 1];
    assert!(matches!(
        prod.try_write(&oversized),
        Err(ShmError::PacketTooLarge { .. })
    ));

    // Fill arena until try_write returns Ok(None) and write_blocking times out
    let block = vec![0x33u8; 32 * 1024];
    let mut refs = Vec::new();
    while let Some(r) = prod.try_write(&block).unwrap() {
        refs.push(r);
        assert!(refs.len() < 16);
    }
    assert!(!refs.is_empty());
    assert!(matches!(
        prod.write_blocking(&block, Some(Duration::from_millis(2))),
        Err(ShmError::Timeout)
    ));

    // Consumer rejects unaligned offset, zero length, oversized length, and out-of-bounds ref
    let mut out = Vec::new();
    assert_eq!(
        cons.read_copy_out(
            &BulkArenaRef {
                offset: 7,
                len: 64,
                arena_epoch: 0,
                flags: 0,
            },
            &mut out
        ),
        Err(ShmFault::InvalidArenaRef)
    );
    assert_eq!(
        cons.read_copy_out(
            &BulkArenaRef {
                offset: 0,
                len: 0,
                arena_epoch: 0,
                flags: 0,
            },
            &mut out
        ),
        Err(ShmFault::InvalidArenaRef)
    );
    assert_eq!(
        cons.read_copy_out(
            &BulkArenaRef {
                offset: cons.capacity(),
                len: 64,
                arena_epoch: 0,
                flags: 0,
            },
            &mut out
        ),
        Err(ShmFault::InvalidArenaRef)
    );

    // resync_drop_pending discards all unread slices and frees arena space immediately
    cons.resync_drop_pending();
    let fresh = prod
        .try_write(b"after-resync-data-0123456789")
        .unwrap()
        .expect("space reclaimed after resync");
    cons.read_copy_out(&fresh, &mut out).unwrap();
    assert_eq!(out, b"after-resync-data-0123456789");
}

#[test]
fn doorbell_kicker_invoked_on_sleeping_consumer_and_file_backing_roundtrip() {
    struct CountingKicker(Arc<AtomicU32>);
    impl DoorbellKicker for CountingKicker {
        fn kick(&self, _queue_id: u32) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
        fn wait_kick(&self, _queue_id: u32, timeout: Duration) {
            thread::sleep(timeout.min(Duration::from_millis(1)));
        }
    }

    let kicks = Arc::new(AtomicU32::new(0));
    let kicker: Arc<dyn DoorbellKicker> = Arc::new(CountingKicker(kicks.clone()));

    let region = test_region(4 * 1024 * 1024);
    let mut cfg = ShmLayoutConfig::compact_for_testing(1);
    cfg.doorbell_mode = DOORBELL_MODE_EVENTFD;
    cfg.spin_budget_ns = 0; // Immediate EventFd sleep so producer must kick!
    let mut host = ShmHostSession::init(region.clone(), cfg).expect("host init");
    let guest_reg = region.clone();
    let gt = thread::spawn(move || {
        ShmGuestSession::attach(guest_reg, FEAT_BULK_ARENA, 1, Duration::from_secs(2))
            .expect("attach")
    });
    host.wait_guest_handshake(Duration::from_secs(2)).expect("hs");
    let mut guest = gt.join().unwrap();

    let mut hq = host.take_queue_channel(0, Some(kicker.clone())).unwrap();
    let mut gq = guest.take_queue_channel(0, Some(kicker)).unwrap();

    let consumer = thread::spawn(move || {
        let mut buf = Vec::new();
        let hdr = hq
            .cmd_rx
            .pop_blocking(&mut buf, Some(Duration::from_secs(2)))
            .unwrap()
            .expect("received packet");
        assert_eq!(hdr.seq_id, 7);
    });
    thread::sleep(Duration::from_millis(5));
    gq.cmd_tx
        .push_blocking(0x0003, 0, 7, 0, b"wake", Some(Duration::from_secs(2)))
        .unwrap();
    consumer.join().unwrap();
    assert!(
        kicks.load(Ordering::Relaxed) >= 1,
        "DoorbellKicker should have been called to wake sleeping consumer"
    );

    // File-backed SHM create_file + open_file + corrupt superblock detection
    #[cfg(unix)]
    {
        let path = std::env::temp_dir().join(format!(
            "helios-shm-file-test-{}-{}.shm",
            std::process::id(),
            kicks.load(Ordering::Relaxed)
        ));
        let created = ShmRegion::create_file(&path, 4 * 1024 * 1024).expect("create_file");
        let host_f = ShmHostSession::init(created.clone(), ShmLayoutConfig::compact_for_testing(1))
            .expect("init file shm");
        host_f
            .superblock()
            .host_state()
            .store(HOST_STATE_ACTIVE, Ordering::Release);
        let opened = ShmRegion::open_file(&path).expect("open_file");
        assert_eq!(opened.len(), 4 * 1024 * 1024);
        assert!(ShmGuestSession::attach_existing(opened.clone()).is_ok());

        // Corrupt superblock magic and verify guest attach rejects it
        unsafe {
            let sb = created.base_ptr().cast::<ShmSuperblock>();
            (*sb).magic = *b"BAD!";
        }
        assert!(matches!(
            ShmGuestSession::attach_existing(opened),
            Err(ShmError::InvalidSuperblock(_))
        ));
        let _ = std::fs::remove_file(&path);
    }
}

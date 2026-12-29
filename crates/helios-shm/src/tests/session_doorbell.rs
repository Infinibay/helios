use super::test_region;
use crate::*;
use core::sync::atomic::Ordering;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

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

#[test]
fn doorbell_win32_due_time_and_spin_budget_policy() {
    // Negative 100 ns relative ticks for Win32 `SetWaitableTimer` (never 0, never overflow).
    assert_eq!(
        doorbell::duration_to_win32_relative_due_time(Duration::from_nanos(1)),
        -1
    );
    assert_eq!(
        doorbell::duration_to_win32_relative_due_time(Duration::from_nanos(100)),
        -1
    );
    assert_eq!(
        doorbell::duration_to_win32_relative_due_time(Duration::from_nanos(101)),
        -2
    );
    assert_eq!(
        doorbell::duration_to_win32_relative_due_time(Duration::from_micros(250)),
        -2_500
    );
    assert_eq!(
        doorbell::duration_to_win32_relative_due_time(Duration::from_millis(1)),
        -10_000
    );
    assert_eq!(
        doorbell::duration_to_win32_relative_due_time(Duration::MAX),
        -i64::MAX
    );

    // Windows guest enforces a 2 ms SpinPoll floor even when Linux host advertises 50 us.
    assert_eq!(
        doorbell::effective_spin_budget_ns(DoorbellMode::SpinPoll, DEFAULT_SPIN_BUDGET_NS, true),
        WINDOWS_DEFAULT_SPIN_BUDGET_NS
    );
    assert_eq!(
        doorbell::effective_spin_budget_ns(DoorbellMode::SpinPoll, 5_000_000, true),
        5_000_000
    );
    assert_eq!(
        doorbell::effective_spin_budget_ns(DoorbellMode::SpinPoll, 0, true),
        0
    );
    assert_eq!(
        doorbell::effective_spin_budget_ns(DoorbellMode::Futex, DEFAULT_SPIN_BUDGET_NS, true),
        DEFAULT_SPIN_BUDGET_NS
    );
    assert_eq!(
        doorbell::effective_spin_budget_ns(DoorbellMode::SpinPoll, DEFAULT_SPIN_BUDGET_NS, false),
        DEFAULT_SPIN_BUDGET_NS
    );

    let cfg = DoorbellConfig::for_guest_session(DoorbellMode::SpinPoll, DEFAULT_SPIN_BUDGET_NS);
    #[cfg(target_os = "windows")]
    assert_eq!(cfg.spin_budget_ns, WINDOWS_DEFAULT_SPIN_BUDGET_NS);
    #[cfg(not(target_os = "windows"))]
    assert_eq!(cfg.spin_budget_ns, DEFAULT_SPIN_BUDGET_NS);
}

#[test]
fn doorbell_sleep_high_res_and_spin_poll_wait_wake() {
    use core::sync::atomic::{AtomicU32, AtomicU64};

    // Zero duration returns immediately without blocking.
    let z0 = std::time::Instant::now();
    sleep_high_res(Duration::ZERO);
    assert!(z0.elapsed() < Duration::from_millis(50));

    // Short high-res sleep completes promptly (well below 15.6 ms tick quantization).
    let t0 = std::time::Instant::now();
    sleep_high_res(Duration::from_micros(250));
    assert!(
        t0.elapsed() < Duration::from_millis(10),
        "sleep_high_res(250us) took {:?}",
        t0.elapsed()
    );

    // Verify SpinPoll wait_for_data timeout and concurrent wake through Phase 3 sleep.
    let head = Arc::new(AtomicU64::new(0));
    let cons_state = Arc::new(AtomicU32::new(CONS_STATE_POLLING));
    let short_cfg = DoorbellConfig {
        mode: DoorbellMode::SpinPoll,
        spin_budget_ns: 1_000,
        yield_iters: 2,
        max_poll_sleep_us: 250,
    };

    assert!(!doorbell::wait_for_data(
        &head,
        0,
        &cons_state,
        &short_cfg,
        0,
        None,
        Some(Duration::from_millis(2)),
    ));
    assert_eq!(cons_state.load(Ordering::Acquire), CONS_STATE_POLLING);

    let head_p = head.clone();
    let producer = thread::spawn(move || {
        sleep_high_res(Duration::from_millis(1));
        head_p.store(64, Ordering::Release);
    });
    assert!(doorbell::wait_for_data(
        &head,
        0,
        &cons_state,
        &short_cfg,
        0,
        None,
        Some(Duration::from_secs(1)),
    ));
    producer.join().expect("producer join");
    assert_eq!(cons_state.load(Ordering::Acquire), CONS_STATE_POLLING);
}

#[test]
fn adaptive_host_doorbell_active_vs_idle_decay() {
    let base = DoorbellConfig {
        mode: DoorbellMode::SpinPoll,
        spin_budget_ns: DEFAULT_SPIN_BUDGET_NS,
        yield_iters: 16,
        max_poll_sleep_us: 1_000,
    };

    // Active Linux SpinPoll expands spin budget to 200 us and caps backoff sleep at 100 us.
    let active_linux = doorbell::adaptive_host_doorbell_config(base, true, false);
    assert_eq!(
        active_linux.spin_budget_ns,
        DoorbellConfig::HOST_ACTIVE_SPIN_BUDGET_NS
    );
    assert_eq!(
        active_linux.max_poll_sleep_us,
        DoorbellConfig::HOST_ACTIVE_MAX_POLL_SLEEP_US
    );

    // Idle decay restores the exact base config (50 us spin / 1 ms max poll sleep).
    let idle_linux = doorbell::adaptive_host_doorbell_config(base, false, false);
    assert_eq!(idle_linux.spin_budget_ns, base.spin_budget_ns);
    assert_eq!(idle_linux.max_poll_sleep_us, base.max_poll_sleep_us);

    // Windows, Futex, and spin=0 configs remain unchanged.
    let win_cfg = doorbell::adaptive_host_doorbell_config(base, true, true);
    assert_eq!(win_cfg.spin_budget_ns, base.spin_budget_ns);
    assert_eq!(win_cfg.max_poll_sleep_us, base.max_poll_sleep_us);

    let futex_base = DoorbellConfig {
        mode: DoorbellMode::Futex,
        ..base
    };
    let futex_active = doorbell::adaptive_host_doorbell_config(futex_base, true, false);
    assert_eq!(futex_active.spin_budget_ns, futex_base.spin_budget_ns);
    assert_eq!(futex_active.max_poll_sleep_us, futex_base.max_poll_sleep_us);

    let zero_spin = DoorbellConfig {
        spin_budget_ns: 0,
        ..base
    };
    let zero_active = doorbell::adaptive_host_doorbell_config(zero_spin, true, false);
    assert_eq!(zero_active.spin_budget_ns, 0);
    assert_eq!(zero_active.max_poll_sleep_us, 1_000);

    // Verify RingConsumer runtime doorbell config getter/setter.
    let region = test_region(4 * 1024 * 1024);
    let mut host =
        ShmHostSession::init(region, ShmLayoutConfig::compact_for_testing(1)).expect("host init");
    let mut hq = host.take_queue_channel(0, None).expect("host q0");
    let initial = hq.cmd_rx.doorbell_config();
    let adapted = DoorbellConfig::for_host_activity(initial, true);
    hq.cmd_rx.set_doorbell_config(adapted);
    assert_eq!(
        hq.cmd_rx.doorbell_config().spin_budget_ns,
        adapted.spin_budget_ns
    );
    assert_eq!(
        hq.cmd_rx.doorbell_config().max_poll_sleep_us,
        adapted.max_poll_sleep_us
    );
}

#[test]
fn spin_poll_ring_publishes_head_and_tail_with_wc_store_fence_ordering() {
    // Exercises `RingProducer::try_push` and `RingConsumer::try_pop` (including OP_NOP_PAD
    // wrap-around and `resync_drop_pending`) strictly under `DoorbellMode::SpinPoll`, where
    // `notify_consumer_if_sleeping` / `notify_producer_if_waiting` emit NO SeqCst fence and
    // WC BAR2 visibility relies on the trailing `wc_store_fence()` after head/tail stores.
    let region = test_region(4 * 1024 * 1024);
    let mut cfg = ShmLayoutConfig::compact_for_testing(1);
    cfg.host_features = FEAT_BULK_ARENA;
    let mut host = ShmHostSession::init(region.clone(), cfg).expect("host init");
    let guest_region = region.clone();

    let ht = thread::spawn(move || {
        let _ = host
            .wait_guest_handshake(Duration::from_secs(3))
            .expect("handshake");
        let mut hq = host.take_queue_channel(0, None).expect("host q0");
        let spin_cfg = DoorbellConfig {
            mode: DoorbellMode::SpinPoll,
            spin_budget_ns: 50_000,
            yield_iters: 8,
            max_poll_sleep_us: 100,
        };
        hq.cmd_rx.set_doorbell_config(spin_cfg);

        // Pop enough 4 KiB packets to wrap the 64 KiB compact ring multiple times (triggering
        // `OP_NOP_PAD` tail advancement + normal packet tail advancement).
        let mut buf = Vec::new();
        for i in 1..=40u64 {
            let hdr = hq
                .cmd_rx
                .pop_blocking(&mut buf, Some(Duration::from_secs(2)))
                .expect("pop ok")
                .expect("packet present");
            assert_eq!(hdr.seq_id, i);
            assert_eq!(hdr.payload_len, 4096);
            assert!(buf[HeliosPacketHeader::SIZE..].iter().all(|&b| b == (i as u8)));
            hq.comp_tx
                .push_blocking(hdr.opcode, 0, i, 1, &[i as u8; 16], Some(Duration::from_secs(2)))
                .expect("comp push");
        }
        hq.cmd_rx.resync_drop_pending();
    });

    let mut guest = ShmGuestSession::attach(
        guest_region,
        FEAT_BULK_ARENA,
        1,
        Duration::from_secs(3),
    )
    .expect("guest attach");
    let mut gq = guest.take_queue_channel(0, None).expect("guest q0");
    let mut reply_buf = Vec::new();
    for i in 1..=40u64 {
        let payload = vec![i as u8; 4096];
        let seq = gq.cmd_tx.alloc_seq();
        assert_eq!(seq, i);
        gq.cmd_tx
            .push_blocking(0x0002, 0, seq, 1, &payload, Some(Duration::from_secs(2)))
            .expect("cmd push");
        let rhdr = gq
            .comp_rx
            .pop_blocking(&mut reply_buf, Some(Duration::from_secs(2)))
            .expect("comp pop ok")
            .expect("comp present");
        assert_eq!(rhdr.seq_id, i);
        assert_eq!(&reply_buf[HeliosPacketHeader::SIZE..], &[i as u8; 16]);
    }
    ht.join().expect("host thread join");
}

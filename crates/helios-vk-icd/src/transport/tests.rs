//! Unit tests for `helios-vk-icd::transport`.

use super::*;
use helios_proto::opcodes::OP_CTRL_PING;
use helios_shm::layout::ShmLayoutConfig;
use helios_shm::region::ShmHostSession;
use std::thread;

#[test]
fn c3_async_events_do_not_hijack_sync_reply_and_c2_bulk_roundtrip() {
    let mut cfg = ShmLayoutConfig::compact_for_testing(1);
    cfg.total_shm_size = 16 * 1024 * 1024;
    cfg.host_features = FEAT_BULK_ARENA | FEAT_VRAM_PRESSURE;
    let region = ShmRegion::create_memfd("helios-c2-c3-test", cfg.total_shm_size).unwrap();
    let guest_region = region.clone();
    let mut host = ShmHostSession::init(region, cfg).unwrap();

    let host_thread = thread::spawn(move || {
        let _ = host
            .wait_guest_handshake(Duration::from_secs(3))
            .expect("handshake");
        let mut ch = host.take_queue_channel(0, None).unwrap();
        let mut raw = Vec::new();

        // Receive large C2 bulk ping (> max_inline_packet_bytes)
        let hdr = ch
            .cmd_rx
            .pop_blocking(&mut raw, Some(Duration::from_secs(3)))
            .unwrap()
            .unwrap();
        assert_eq!(hdr.opcode, OP_CTRL_PING);
        assert_ne!(hdr.flags & FLAG_BULK_REF, 0);
        let bulk_ref = decode_bulk_ref(&raw[HeliosPacketHeader::SIZE..]).unwrap();
        let mut payload = Vec::new();
        ch.bulk_rx
            .as_mut()
            .unwrap()
            .read_copy_out(&bulk_ref, &mut payload)
            .unwrap();
        assert_eq!(payload.len(), 24_576);

        // Inject an out-of-band `OP_EVT_VRAM_PRESSURE` (seq_id=0, FLAG_ASYNC_EVENT)
        // BEFORE sending the real sync reply!
        let pressure = VramPressureEvent {
            pressure_seq: 99,
            vram_used_bytes: 1_000,
            vram_soft_limit_bytes: 2_000,
            vram_hard_limit_bytes: 4_000,
            target_reclaim_bytes: 500,
            level: 1,
            deadline_ms: 50,
        };
        ch.comp_tx
            .push_blocking(
                OP_EVT_VRAM_PRESSURE,
                FLAG_ASYNC_EVENT,
                0,
                0,
                bytemuck::bytes_of(&pressure),
                None,
            )
            .unwrap();

        // Send large C2 bulk reply back to guest
        let reply_ref = ch
            .bulk_tx
            .as_mut()
            .unwrap()
            .write_blocking(&payload, Some(Duration::from_secs(3)))
            .unwrap();
        let ref_bytes = encode_bulk_ref(&reply_ref);
        ch.comp_tx
            .push_blocking(hdr.opcode, FLAG_BULK_REF, hdr.seq_id, 0, &ref_bytes, None)
            .unwrap();

        // Verify guest sent `OP_EVT_VRAM_PRESSURE_ACK` with `pressure_seq == 99`!
        let ack_hdr = ch
            .cmd_rx
            .pop_blocking(&mut raw, Some(Duration::from_secs(3)))
            .unwrap()
            .unwrap();
        assert_eq!(ack_hdr.opcode, OP_EVT_VRAM_PRESSURE_ACK);
        let ack: VramPressureAck = bytemuck::pod_read_unaligned(
            &raw[HeliosPacketHeader::SIZE
                ..HeliosPacketHeader::SIZE + core::mem::size_of::<VramPressureAck>()],
        );
        assert_eq!(ack.pressure_seq, 99);
    });

    let guest = ShmGuestSession::attach(
        guest_region,
        FEAT_BULK_ARENA | FEAT_VRAM_PRESSURE,
        1,
        Duration::from_secs(3),
    )
    .unwrap();
    let client = TransportClient::from_shm_session(guest).unwrap();
    let big = vec![0xCDu8; 24_576];
    let (rhdr, rbody) = client
        .call_sync_on_queue(0, OP_CTRL_PING, 0, 0, &big)
        .expect("sync call must skip async event and decode bulk reply");
    assert_eq!(rhdr.opcode, OP_CTRL_PING);
    assert_eq!(rbody.len(), 24_576);
    assert!(rbody.iter().all(|&b| b == 0xCD));

    host_thread.join().unwrap();
}

#[test]
fn brokered_global_queue_id_translation_in_wait_queue_seq() {
    let mut cfg = ShmLayoutConfig::compact_for_testing(4);
    cfg.total_shm_size = 16 * 1024 * 1024;
    cfg.host_features = FEAT_MULTI_QUEUE | FEAT_BULK_ARENA;
    let region = ShmRegion::create_memfd("helios-global-q-test", cfg.total_shm_size).unwrap();
    let guest_region = region.clone();
    let mut host = ShmHostSession::init(region, cfg).unwrap();

    let host_thread = thread::spawn(move || {
        let _ = host
            .wait_guest_handshake(Duration::from_secs(3))
            .expect("handshake");
        // Broker leased global queues 2..4 (local queues 0 and 1).
        let mut ch2 = host.take_queue_channel(2, None).unwrap();
        let mut raw = Vec::new();
        let hdr = ch2
            .cmd_rx
            .pop_blocking(&mut raw, Some(Duration::from_secs(3)))
            .unwrap()
            .unwrap();
        assert_eq!(hdr.opcode, OP_CTRL_WAIT_QUEUE_SEQ);
        let payload: WaitQueueSeqPayload = bytemuck::pod_read_unaligned(
            &raw[HeliosPacketHeader::SIZE
                ..HeliosPacketHeader::SIZE + core::mem::size_of::<WaitQueueSeqPayload>()],
        );
        // Local target_queue=1 with q_start=2 MUST translate to global queue 3!
        assert_eq!(payload.target_queue, 3);
        assert_eq!(payload.target_seq, 42);
    });

    let mut guest = ShmGuestSession::attach(
        guest_region,
        FEAT_MULTI_QUEUE | FEAT_BULK_ARENA,
        4,
        Duration::from_secs(3),
    )
    .unwrap();
    let q2 = Mutex::new(guest.take_queue_channel(2, None).unwrap());
    let q3 = Mutex::new(guest.take_queue_channel(3, None).unwrap());
    let client = TransportClient::from_backend(TransportBackend::Shm(Box::new(ShmTransport {
        session: guest,
        queues: vec![q2, q3],
        last_sent_seq: vec![AtomicU64::new(0), AtomicU64::new(0)],
        leased_slab_range: None,
        leased_queue_range: Some((2, 2, 4)),
        _owner_lock: None,
        _broker_keepalive: None,
    })));
    assert_eq!(client.global_queue_id(0), 2);
    assert_eq!(client.global_queue_id(1), 3);
    client
        .ensure_cross_queue_order(0, 7, 1, 42)
        .expect("emit OP_CTRL_WAIT_QUEUE_SEQ");

    host_thread.join().unwrap();
}

#[test]
fn multi_chunk_h2g_reply_streams_payload_larger_than_bulk_arena() {
    let cfg = ShmLayoutConfig::compact_for_testing(1);
    let region = ShmRegion::create_memfd("helios-h2g-chunk-test", cfg.total_shm_size).unwrap();
    let guest_region = region.clone();
    let mut host = ShmHostSession::init(region, cfg).unwrap();

    // Construct a 1 MiB reply payload that is 8x larger than the 128 KiB compact H2G bulk arena!
    let expected: Vec<u8> = (0..(1024 * 1024))
        .map(|i| ((i * 31 + 17) & 0xFF) as u8)
        .collect();
    let host_payload = expected.clone();

    let host_thread = std::thread::spawn(move || {
        host.wait_guest_handshake(Duration::from_secs(3)).unwrap();
        let mut ch = host.take_queue_channel(0, None).unwrap();
        let mut raw = Vec::new();
        let hdr = ch
            .cmd_rx
            .pop_blocking(&mut raw, Some(Duration::from_secs(3)))
            .unwrap()
            .unwrap();
        let bulk_tx = ch.bulk_tx.as_mut().unwrap();
        let chunk_len = ((bulk_tx.max_slice_len() as usize) / 2).max(4096);
        let total = host_payload.len().div_ceil(chunk_len);
        for (idx, chunk) in host_payload.chunks(chunk_len).enumerate() {
            let bref = bulk_tx
                .write_blocking(chunk, Some(Duration::from_secs(3)))
                .unwrap();
            let ref_bytes = bytemuck::bytes_of(&bref);
            let frag_flag = if idx + 1 == total {
                0
            } else {
                helios_shm::layout::FLAG_MORE_FRAGMENTS
            };
            ch.comp_tx
                .push_blocking(
                    hdr.opcode,
                    FLAG_BULK_REF | frag_flag,
                    hdr.seq_id,
                    hdr.context_id,
                    ref_bytes,
                    Some(Duration::from_secs(3)),
                )
                .unwrap();
        }
    });

    let guest =
        ShmGuestSession::attach(guest_region, FEAT_BULK_ARENA, 1, Duration::from_secs(3)).unwrap();
    let client = TransportClient::from_shm_session(guest).unwrap();
    let (_, received) = client
        .call_sync_on_queue(0, 0x0002, 0, 1, b"ping")
        .expect("multi-chunk H2G reply must reassemble cleanly");
    assert_eq!(received.len(), expected.len());
    assert_eq!(received, expected);

    host_thread.join().unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn multi_chunk_g2h_packet_streams_payload_larger_than_bulk_arena() {
    use helios_shm::layout::{ShmLayoutConfig, FEAT_BULK_ARENA, FLAG_MORE_FRAGMENTS};
    use helios_shm::region::{ShmGuestSession, ShmHostSession, ShmRegion};

    let host_region = ShmRegion::create_memfd("helios-g2h-frag-test", 4 * 1024 * 1024).unwrap();
    let guest_region = host_region.clone();
    let cfg = ShmLayoutConfig::compact_for_testing(1);
    let mut host = ShmHostSession::init(host_region, cfg).unwrap();

    // Construct a 512 KiB G2H payload (4× larger than the 128 KiB compact G2H bulk arena!).
    let expected: Vec<u8> = (0..(512 * 1024))
        .map(|i| ((i * 19 + 7) & 0xFF) as u8)
        .collect();

    let host_thread = std::thread::spawn(move || {
        host.wait_guest_handshake(Duration::from_secs(3)).unwrap();
        let mut ch = host.take_queue_channel(0, None).unwrap();
        let mut raw = Vec::new();
        let mut bulk_buf = Vec::new();
        let mut assembled = Vec::new();
        let final_hdr = loop {
            let hdr = ch
                .cmd_rx
                .pop_blocking(&mut raw, Some(Duration::from_secs(3)))
                .unwrap()
                .unwrap();
            let body =
                &raw[HeliosPacketHeader::SIZE..HeliosPacketHeader::SIZE + hdr.payload_len as usize];
            let frag = if (hdr.flags & FLAG_BULK_REF) != 0 {
                let bref = decode_bulk_ref(body).unwrap();
                ch.bulk_rx
                    .as_mut()
                    .unwrap()
                    .read_copy_out(&bref, &mut bulk_buf)
                    .unwrap();
                bulk_buf.as_slice()
            } else {
                body
            };
            assembled.extend_from_slice(frag);
            if (hdr.flags & FLAG_MORE_FRAGMENTS) == 0 {
                break hdr;
            }
        };
        ch.comp_tx
            .push_blocking(
                final_hdr.opcode,
                0,
                final_hdr.seq_id,
                final_hdr.context_id,
                b"ok",
                Some(Duration::from_secs(3)),
            )
            .unwrap();
        assembled
    });

    let guest =
        ShmGuestSession::attach(guest_region, FEAT_BULK_ARENA, 1, Duration::from_secs(3)).unwrap();
    let client = TransportClient::from_shm_session(guest).unwrap();
    let (_, ack) = client
        .call_sync_on_queue(0, 0x0002, 0, 1, &expected)
        .expect("multi-chunk G2H packet must stream without PacketTooLarge");
    assert_eq!(ack, b"ok");
    let received = host_thread.join().unwrap();
    assert_eq!(received.len(), expected.len());
    assert_eq!(received, expected);
}

#[cfg(target_os = "linux")]
#[test]
fn shm_transport_aborts_immediately_with_device_lost_on_host_restart() {
    use helios_shm::layout::{ShmLayoutConfig, FEAT_BULK_ARENA};
    use helios_shm::region::{ShmGuestSession, ShmHostSession, ShmRegion};

    let host_region = ShmRegion::create_memfd("helios-epoch-lost-test", 4 * 1024 * 1024).unwrap();
    let guest_region = host_region.clone();
    let restart_region = host_region.clone();
    let mut cfg = ShmLayoutConfig::compact_for_testing(1);
    cfg.session_epoch = 0;
    let host = ShmHostSession::init(host_region, cfg).unwrap();

    let ht = std::thread::spawn(move || {
        host.wait_guest_handshake(Duration::from_secs(3)).unwrap();
        host
    });
    let guest =
        ShmGuestSession::attach(guest_region, FEAT_BULK_ARENA, 1, Duration::from_secs(3)).unwrap();
    let _host = ht.join().unwrap();
    let client = TransportClient::from_shm_session(guest).unwrap();
    assert!(!client.is_device_lost());

    // Simulate a `helios-host` restart while a synchronous RPC is in-flight!
    let restarter = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(40));
        let mut cfg2 = ShmLayoutConfig::compact_for_testing(2);
        cfg2.session_epoch = 0;
        let _host2 = ShmHostSession::init(restart_region, cfg2).unwrap();
    });

    let t0 = std::time::Instant::now();
    let err = client
        .call_sync_on_queue_with_timeout(0, 0x0002, 0, 1, b"ping", Some(Duration::from_secs(5)))
        .unwrap_err();
    let dt = t0.elapsed();
    restarter.join().unwrap();

    assert!(
        matches!(err, TransportError::DeviceLost),
        "expected DeviceLost on host restart, got {err:?}"
    );
    assert!(
        dt < Duration::from_secs(1),
        "host restart detection took {dt:?}, expected < 1s (not 5s timeout)"
    );
    assert!(client.is_device_lost());
    assert!(matches!(
        client.send_async_on_queue(0, 0x0002, 0, 1, b"after"),
        Err(TransportError::DeviceLost)
    ));
}

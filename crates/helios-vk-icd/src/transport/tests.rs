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

#[test]
fn buffered_stream_coalesces_async_writes_and_buffers_small_reads() {
    use helios_proto::opcodes::{OP_VK_CREATE_BUFFER, OP_VK_QUEUE_SUBMIT2};
    use std::io::Cursor;

    struct CountingPipe {
        rx: Cursor<Vec<u8>>,
        tx: Vec<u8>,
        read_calls: usize,
        write_calls: usize,
    }
    impl Read for CountingPipe {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.read_calls += 1;
            self.rx.read(buf)
        }
    }
    impl Write for CountingPipe {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.write_calls += 1;
            self.tx.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let mut wire_in = Vec::new();
    for seq in 1..=20u64 {
        write_stream_packet(&mut wire_in, OP_CTRL_PING, 0, seq, 7, &[0xAB; 64], false).unwrap();
    }
    let pipe = CountingPipe {
        rx: Cursor::new(wire_in),
        tx: Vec::new(),
        read_calls: 0,
        write_calls: 0,
    };
    let mut bs = buffered::BufferedStream::new(pipe);

    // 50 small async packets must coalesce into tx_buf with ZERO underlying write() syscalls until flush!
    assert!(!buffered::should_flush_async_stream_opcode(
        OP_VK_CREATE_BUFFER,
        0
    ));
    assert!(buffered::should_flush_async_stream_opcode(
        OP_VK_QUEUE_SUBMIT2,
        0
    ));
    for seq in 1..=50u64 {
        write_stream_packet(&mut bs, OP_VK_CREATE_BUFFER, 0, seq, 1, &[0x11; 48], false).unwrap();
    }
    assert_eq!(bs.inner_ref().write_calls, 0);
    assert_eq!(bs.tx_buffered_len(), 50 * (32 + 48));
    bs.flush().unwrap();
    assert_eq!(bs.inner_ref().write_calls, 1);
    assert_eq!(bs.inner_ref().tx.len(), 50 * (32 + 48));

    // Reading 20 small framed packets must coalesce into 1 underlying read() syscall (not 40)!
    let mut body = Vec::new();
    for seq in 1..=20u64 {
        let hdr = read_stream_packet(&mut bs, DEFAULT_POST_AUTH_LIMIT, false, &mut body).unwrap();
        assert_eq!(hdr.seq_id, seq);
        assert_eq!(body.len(), 64);
    }
    assert_eq!(bs.inner_ref().read_calls, 1);
}

#[test]
fn stream_lz4_compress_decompress_roundtrip_and_incompressible_bailout() {
    use helios_proto::vulkan::{compress_stream_payload, decompress_stream_payload};

    // 1. Simulated Chromium RGBA UI tile (64 KiB: flat dark background + repeating UI gradient + text glyphs).
    let mut ui_tile = vec![0u8; 64 * 1024];
    for (i, px) in ui_tile.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        if i % 256 < 200 {
            px.copy_from_slice(&[0x1E, 0x22, 0x2A, 0xFF]);
        } else {
            px.copy_from_slice(&[(i & 0xFF) as u8, 0x80, 0xC0, 0xFF]);
        }
    }
    let comp = compress_stream_payload(&ui_tile).expect("UI tile must compress strongly");
    assert!(
        comp.len() < ui_tile.len() / 5,
        "expected >5x compression on UI tile, got {} -> {}",
        ui_tile.len(),
        comp.len()
    );
    let mut decomp = Vec::new();
    decompress_stream_payload(&comp, 1024 * 1024, &mut decomp).unwrap();
    assert_eq!(decomp, ui_tile);

    // 2. Overlapping periodic pattern (offset=3) + RLE (offset=1).
    let mut pattern = Vec::with_capacity(16 * 1024);
    for i in 0..8192 {
        pattern.push([0xAA, 0xBB, 0xCC][i % 3]);
    }
    pattern.resize(16 * 1024, 0x55);
    let comp_pat = compress_stream_payload(&pattern).expect("periodic pattern must compress");
    decompress_stream_payload(&comp_pat, 1024 * 1024, &mut decomp).unwrap();
    assert_eq!(decomp, pattern);

    // 3. Incompressible high-entropy payload must bail out cleanly (`None`).
    let mut x = 0x1234_5678_9ABC_DEF0u64;
    let mut rand_buf = vec![0u8; 16 * 1024];
    for b in &mut rand_buf {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = (x >> 24) as u8;
    }
    assert!(compress_stream_payload(&rand_buf).is_none());

    // 4. Structured zero-padded capability/UBO tables with mid-u64 mismatches followed by zeros
    //    (exact pattern of `CreateContextResp` / `DeviceCapabilitiesSnapshot`!).
    let mut struct_buf = vec![0u8; 24 * 1024];
    for rec in 0..768usize {
        let base = rec * 32;
        // Repeated header + varying mid-word byte + trailing zeros (triggers mid-u64 mismatch!).
        struct_buf[base..base + 6].copy_from_slice(&[0x01, 0x02, 0x03, 0x04, 0x05, 0x06]);
        struct_buf[base + 6] = (rec & 0xFF) as u8;
        struct_buf[base + 7] = ((rec >> 4) & 0x0F) as u8;
        struct_buf[base + 16..base + 20].copy_from_slice(&(rec as u32).to_le_bytes());
    }
    let comp_struct =
        compress_stream_payload(&struct_buf).expect("structured zero-padded payload must compress");
    decompress_stream_payload(&comp_struct, 1024 * 1024, &mut decomp).unwrap();
    assert_eq!(decomp, struct_buf);

    // 5. Property check across 64 mixed-entropy payloads of varying sizes & match alignments.
    let mut rng = 0xCAFE_BABE_DEAD_BEEFu64;
    for case in 0..64usize {
        let len = 1024 + (case * 521) % 12_000;
        let mut payload = vec![0u8; len];
        let mut i = 0usize;
        while i < len {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let run = ((rng & 0x3F) as usize + 1).min(len - i);
            let mode = (rng >> 8) & 3;
            if mode == 0 {
                // Zero-padded struct field with non-zero bytes at mid-u64 positions.
                let val = (rng >> 16) as u8;
                payload[i] = val;
                if run > 5 {
                    payload[i + 5] = val ^ 0x5A;
                }
            } else if mode == 1 && i >= 32 {
                // Repeat earlier slice with a single mid-u64 mutation.
                let back = (((rng >> 16) as usize) % i.min(2048)).max(1);
                for k in 0..run {
                    payload[i + k] = payload[i - back + k];
                }
                if run > 6 {
                    payload[i + 6] ^= 0xFF;
                }
            } else {
                payload[i..i + run].fill((rng >> 24) as u8);
            }
            i += run;
        }
        if let Some(c) = compress_stream_payload(&payload) {
            decompress_stream_payload(&c, 1024 * 1024, &mut decomp).unwrap();
            assert_eq!(
                decomp, payload,
                "mismatch on mixed-entropy case {case} len={len}"
            );
        }
    }

    // 6. Decompression bomb cap must reject oversized claimed length BEFORE allocating.
    let mut bomb = vec![0u8; 8];
    bomb[0..4].copy_from_slice(&(512 * 1024 * 1024u32).to_le_bytes());
    let err = decompress_stream_payload(&bomb, 64 * 1024 * 1024, &mut decomp).unwrap_err();
    assert!(matches!(err, ProtoError::CapExceeded { .. }));
}

#[test]
fn stream_transport_compresses_batches_and_pipelines_sync_readbacks() {
    use helios_proto::opcodes::{
        OP_VK_QUEUE_SUBMIT2, OP_VK_READ_MEMORY_RANGE, OP_VK_WRITE_MEMORY_RANGE,
    };
    use helios_proto::vulkan::{compress_stream_payload, decompress_stream_payload};
    use helios_shm::layout::FLAG_COMPRESSED;
    use std::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();

    let server = thread::spawn(move || {
        let (mut sock, _) = listener.accept().unwrap();
        let mut raw = Vec::new();
        let mut decomp = Vec::new();

        // Expect compressed `OP_VK_WRITE_MEMORY_RANGE` + `OP_VK_QUEUE_SUBMIT2` from async batch.
        let h1 = read_stream_packet(&mut sock, DEFAULT_POST_AUTH_LIMIT, false, &mut raw).unwrap();
        assert_eq!(h1.opcode, OP_VK_WRITE_MEMORY_RANGE);
        assert_ne!(h1.flags & FLAG_COMPRESSED, 0);
        assert!(
            raw.len() < 4096,
            "32 KiB zero/UI write should compress < 4 KiB, got {}",
            raw.len()
        );
        decompress_stream_payload(&raw, DEFAULT_POST_AUTH_LIMIT as usize, &mut decomp).unwrap();
        assert_eq!(decomp.len(), 32 * 1024);

        let h2 = read_stream_packet(&mut sock, DEFAULT_POST_AUTH_LIMIT, false, &mut raw).unwrap();
        assert_eq!(h2.opcode, OP_VK_QUEUE_SUBMIT2);

        // Expect 3 pipelined `OP_VK_READ_MEMORY_RANGE` sync requests.
        let mut req_seqs = Vec::new();
        for _ in 0..3 {
            let h =
                read_stream_packet(&mut sock, DEFAULT_POST_AUTH_LIMIT, false, &mut raw).unwrap();
            assert_eq!(h.opcode, OP_VK_READ_MEMORY_RANGE);
            assert_ne!(h.flags & FLAG_SYNC_REPLY, 0);
            req_seqs.push((h.seq_id, raw.clone()));
        }

        // Inject an out-of-band `OP_EVT_PRESENT_COMPLETE` before the 3 replies, and compress reply #2!
        let evt = PresentCompleteEvent {
            surface_id: 1,
            image_index: 0,
            _pad: 0,
            present_id: 77,
            encode_complete_ns: 1234,
            encoder_queue_depth: 1,
            target_refresh_mhz: 60_000,
            last_encode_us: 500,
            pacing_flags: 0,
            pacing_phase_offset_ns: 0,
        };
        write_stream_packet(
            &mut sock,
            OP_EVT_PRESENT_COMPLETE,
            FLAG_ASYNC_EVENT,
            0,
            1,
            bytemuck::bytes_of(&evt),
            false,
        )
        .unwrap();
        for (idx, (seq, req_body)) in req_seqs.into_iter().enumerate() {
            if idx == 1 {
                let big = vec![0x42u8; 16 * 1024];
                let comp = compress_stream_payload(&big).unwrap();
                write_stream_packet(
                    &mut sock,
                    OP_VK_READ_MEMORY_RANGE,
                    FLAG_COMPRESSED,
                    seq,
                    1,
                    &comp,
                    false,
                )
                .unwrap();
            } else {
                write_stream_packet(
                    &mut sock,
                    OP_VK_READ_MEMORY_RANGE,
                    0,
                    seq,
                    1,
                    &req_body,
                    false,
                )
                .unwrap();
            }
        }
        sock.flush().unwrap();
    });

    let tcp = TcpStream::connect(addr).unwrap();
    let _ = tcp.set_nodelay(true);
    let client = TransportClient::from_backend(TransportBackend::Stream(StreamTransport {
        stream: Mutex::new(buffered::BufferedStream::new(StreamIo::Tcp(tcp))),
        next_seq: AtomicU64::new(1),
        broken: AtomicBool::new(false),
    }));

    let tile = vec![0x1Fu8; 32 * 1024];
    let (_, _, wire_bytes, _) = client
        .send_async_batch_on_queue(
            0,
            &[
                (OP_VK_WRITE_MEMORY_RANGE, 0, 1, &tile),
                (OP_VK_QUEUE_SUBMIT2, 0, 1, b"sub"),
            ],
        )
        .unwrap();
    assert!(wire_bytes < 4096);

    let batch_res = client
        .call_sync_batch_on_queue(
            0,
            &[
                (OP_VK_READ_MEMORY_RANGE, 0, 1, b"r0"),
                (OP_VK_READ_MEMORY_RANGE, 0, 1, b"r1"),
                (OP_VK_READ_MEMORY_RANGE, 0, 1, b"r2"),
            ],
        )
        .unwrap();
    let replies = batch_res.replies;
    assert_eq!(replies.len(), 3);
    assert_eq!(replies[0].1, b"r0");
    assert_eq!(replies[1].1, vec![0x42u8; 16 * 1024]);
    assert_eq!(replies[2].1, b"r2");
    assert_eq!(
        client
            .live_present_telemetry()
            .unwrap()
            .last_present_complete_id,
        77
    );

    server.join().unwrap();
}

#[test]
fn generic_ondemand_chunk_callbacks_roundtrip_acquire_and_release() {
    use std::io::{Read, Write};
    use std::os::unix::net::UnixStream;

    let (client_end, mut server_end) = UnixStream::pair().expect("UnixStream::pair");
    let srv = std::thread::spawn(move || {
        // 1. Expect ACQUIRE for 8 MiB with monotonic non-zero req_id in upper 16 bits
        let mut req = [0u8; 16];
        server_end.read_exact(&mut req).expect("read acquire");
        assert_eq!(&req[0..4], &BROKER_CHUNK_MAGIC);
        let op_word = u32::from_le_bytes([req[4], req[5], req[6], req[7]]);
        assert_eq!(op_word & 0xFF, BROKER_CHUNK_OP_ACQUIRE);
        let acq_req_id = (op_word >> 16) as u16;
        assert_ne!(acq_req_id, 0);
        let min_bytes = u32::from_le_bytes([req[8], req[9], req[10], req[11]]);
        assert_eq!(min_bytes, 8 * 1024 * 1024);

        let mut resp = [0u8; 16];
        resp[0..4].copy_from_slice(&BROKER_CHUNK_MAGIC);
        let acq_status_word = (BROKER_CHUNK_STATUS_GRANTED & 0xFF)
            | ((BROKER_CHUNK_OP_ACQUIRE & 0xFF) << 8)
            | ((acq_req_id as u32) << 16);
        resp[4..8].copy_from_slice(&acq_status_word.to_le_bytes());
        resp[8..10].copy_from_slice(&2u16.to_le_bytes()); // slab_id = 2
        resp[10..12].copy_from_slice(&1u16.to_le_bytes()); // chunk_count = 1 (8 MiB)
        resp[12..16].copy_from_slice(&(8 * 1024 * 1024u32).to_le_bytes()); // base_offset = 8 MiB
        server_end.write_all(&resp).expect("write acquire resp");

        // 2. Expect RELEASE for (slab_id=2, chunk_count=1, base_offset=8 MiB)
        server_end.read_exact(&mut req).expect("read release");
        assert_eq!(&req[0..4], &BROKER_CHUNK_MAGIC);
        let rel_op_word = u32::from_le_bytes([req[4], req[5], req[6], req[7]]);
        assert_eq!(rel_op_word & 0xFF, BROKER_CHUNK_OP_RELEASE);
        let rel_req_id = (rel_op_word >> 16) as u16;
        assert_ne!(rel_req_id, 0);
        assert_ne!(rel_req_id, acq_req_id);
        let arg0 = u32::from_le_bytes([req[8], req[9], req[10], req[11]]);
        assert_eq!(arg0 & 0xFFFF, 2);
        assert_eq!((arg0 >> 16) & 0xFFFF, 1);
        let base_off = u32::from_le_bytes([req[12], req[13], req[14], req[15]]);
        assert_eq!(base_off, 8 * 1024 * 1024);
        let rel_status_word = (BROKER_CHUNK_STATUS_GRANTED & 0xFF)
            | ((BROKER_CHUNK_OP_RELEASE & 0xFF) << 8)
            | ((rel_req_id as u32) << 16);
        resp[4..8].copy_from_slice(&rel_status_word.to_le_bytes());
        server_end.write_all(&resp).expect("write release resp");
    });

    let (acq, rel) =
        connect::build_ondemand_chunk_callbacks(Arc::new(Mutex::new(Some(client_end))));
    let granted = acq(8 * 1024 * 1024).expect("chunk granted");
    assert_eq!(granted, (2, 8 * 1024 * 1024, 8 * 1024 * 1024));
    rel(2, 8 * 1024 * 1024, 8 * 1024 * 1024);
    srv.join().unwrap();
}

#[test]
fn chunk_broker_stream_poisons_and_closes_on_mismatch_or_io_error() {
    use std::io::{Read, Write};
    use std::os::unix::net::UnixStream;

    // 1. Mismatched echoed req_id immediately poisons and closes the broker stream (`*guard = None`).
    let (client_end, mut server_end) = UnixStream::pair().expect("UnixStream::pair");
    let srv = std::thread::spawn(move || {
        let mut req = [0u8; 16];
        server_end.read_exact(&mut req).expect("read acquire");
        let op_word = u32::from_le_bytes([req[4], req[5], req[6], req[7]]);
        let wrong_req_id = ((op_word >> 16) as u16).wrapping_add(1);
        let mut resp = [0u8; 16];
        resp[0..4].copy_from_slice(&BROKER_CHUNK_MAGIC);
        let bad_status = (BROKER_CHUNK_STATUS_GRANTED & 0xFF)
            | ((BROKER_CHUNK_OP_ACQUIRE & 0xFF) << 8)
            | ((wrong_req_id as u32) << 16);
        resp[4..8].copy_from_slice(&bad_status.to_le_bytes());
        resp[10..12].copy_from_slice(&1u16.to_le_bytes());
        server_end.write_all(&resp).expect("write bad resp");
    });
    let stream_arc = Arc::new(Mutex::new(Some(client_end)));
    let (acq, _rel) = connect::build_ondemand_chunk_callbacks(Arc::clone(&stream_arc));
    assert!(acq(8 * 1024 * 1024).is_none());
    assert!(
        stream_arc.lock().is_none(),
        "broker stream must be closed/poisoned on req_id mismatch"
    );
    // Subsequent call short-circuits cleanly without touching any socket.
    assert!(acq(8 * 1024 * 1024).is_none());
    srv.join().unwrap();

    // 2. I/O EOF immediately poisons and closes the broker stream.
    let (client_end2, server_end2) = UnixStream::pair().expect("UnixStream::pair");
    drop(server_end2);
    let stream_arc2 = Arc::new(Mutex::new(Some(client_end2)));
    let (acq2, _rel2) = connect::build_ondemand_chunk_callbacks(Arc::clone(&stream_arc2));
    assert!(acq2(8 * 1024 * 1024).is_none());
    assert!(
        stream_arc2.lock().is_none(),
        "broker stream must be closed/poisoned on I/O error"
    );
}

#[test]
fn canonical_shm_lock_path_matches_guest_agent() {
    assert_eq!(
        connect::resolve_standalone_shm_lock_path(None, true),
        std::path::PathBuf::from("/run/helios/helios-shm-owner.lock")
    );
    assert_eq!(
        connect::resolve_standalone_shm_lock_path(None, false),
        std::env::temp_dir().join("helios-shm-owner.lock")
    );
    assert_eq!(
        connect::resolve_standalone_shm_lock_path(Some("/custom/lock"), true),
        std::path::PathBuf::from("/custom/lock")
    );
}

#[test]
fn push_shm_packet_poisons_device_lost_after_partial_bulk_write_fails() {
    let mut cfg = ShmLayoutConfig::compact_for_testing(1);
    cfg.total_shm_size = 16 * 1024 * 1024;
    cfg.host_features = FEAT_BULK_ARENA;
    let region = ShmRegion::create_memfd("helios-poison-bulk-test", cfg.total_shm_size).unwrap();
    let guest_region = region.clone();
    let host = ShmHostSession::init(region, cfg).unwrap();

    let host_thread = thread::spawn(move || {
        let _ = host
            .wait_guest_handshake(Duration::from_secs(3))
            .expect("handshake");
        host
    });
    let mut guest = ShmGuestSession::attach(
        guest_region,
        FEAT_BULK_ARENA,
        1,
        Duration::from_secs(3),
    )
    .unwrap();
    let host = host_thread.join().unwrap();
    let mut ch = guest.take_queue_channel(0, None).unwrap();
    let device_lost = AtomicBool::new(false);

    // Fill the small command ring completely (first 512 B packets, then empty 0 B packets) so not
    // even a 48 B `BulkArenaRef` packet fits without blocking, then transition host to
    // `HOST_STATE_SHUTDOWN` so `push_ring_checked` fails right after `write_bulk_checked` advances
    // `g2h.head`!
    let mut seq = 1u64;
    let inline_pad = [0u8; 512];
    while ch
        .cmd_tx
        .try_push(
            helios_proto::opcodes::OP_VK_WRITE_MEMORY_RANGE,
            0,
            seq,
            1,
            &inline_pad,
        )
        .unwrap()
    {
        seq += 1;
    }
    while ch
        .cmd_tx
        .try_push(
            helios_proto::opcodes::OP_VK_WRITE_MEMORY_RANGE,
            0,
            seq,
            1,
            &[],
        )
        .unwrap()
    {
        seq += 1;
    }
    let bumper = thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        host.mark_shutdown();
        host
    });
    let max_inline = ch.cmd_tx.max_inline_packet_bytes() as usize;
    let big_payload = vec![0x5Au8; max_inline + 4096];
    let res = rpc::push_shm_packet(
        &guest,
        &device_lost,
        &mut ch,
        helios_proto::opcodes::OP_VK_WRITE_MEMORY_RANGE,
        0,
        seq,
        1,
        &big_payload,
    );
    let _host = bumper.join().unwrap();
    assert!(res.is_err(), "push_shm_packet must fail when ring push fails");
    assert!(
        device_lost.load(Ordering::Acquire),
        "local_device_lost must be poisoned whenever push_ring_checked fails after g2h.head advanced"
    );
}

#[test]
fn consumed_cmd_seq_is_lock_free_while_queue_mutex_held() {
    let mut cfg = ShmLayoutConfig::compact_for_testing(4);
    cfg.total_shm_size = 16 * 1024 * 1024;
    cfg.host_features = FEAT_MULTI_QUEUE | FEAT_BULK_ARENA;
    let region = ShmRegion::create_memfd("helios-lockfree-seq-test", cfg.total_shm_size).unwrap();
    let guest_region = region.clone();
    let mut host = ShmHostSession::init(region, cfg).unwrap();

    let host_thread = thread::spawn(move || {
        let _ = host
            .wait_guest_handshake(Duration::from_secs(3))
            .expect("handshake");
        let ch2 = host.take_queue_channel(2, None).unwrap();
        let ch3 = host.take_queue_channel(3, None).unwrap();
        ch2.cmd_rx.publish_consumed_seq(42);
        ch3.cmd_rx.publish_consumed_seq(99);
        (ch2, ch3)
    });

    let mut guest = ShmGuestSession::attach(
        guest_region,
        FEAT_MULTI_QUEUE | FEAT_BULK_ARENA,
        4,
        Duration::from_secs(3),
    )
    .unwrap();
    let (_ch2, _ch3) = host_thread.join().unwrap();
    // Simulate a brokered client owning global queues [2..4) mapped as local queues [0..2).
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

    // Hold BOTH local queue mutexes simultaneously; `consumed_cmd_seq` MUST read directly from
    // SHM without touching `shm.queues[q]`'s mutex (otherwise this would self-deadlock!).
    let TransportBackend::Shm(ref shm) = client.backend else {
        panic!("expected SHM backend");
    };
    let _g0 = shm.queues[0].lock();
    let _g1 = shm.queues[1].lock();
    assert_eq!(client.consumed_cmd_seq(0), 42);
    assert_eq!(client.consumed_cmd_seq(1), 99);
    assert_eq!(client.consumed_cmd_seq(2), u64::MAX);
}

#[cfg(target_os = "linux")]
#[test]
fn buffered_stream_coalescing_bypass_and_flush_policy() {
    use super::buffered::{
        should_flush_async_stream_opcode, BufferedStream, STREAM_TX_FLUSH_THRESHOLD,
    };
    use helios_proto::opcodes::{
        OP_CTRL_SHUTDOWN, OP_VK_CREATE_BUFFER, OP_VK_QUEUE_SUBMIT2, OP_WSI_PRESENT,
    };
    use helios_shm::layout::FLAG_END_OF_FRAME;
    use std::io::{Cursor, Read, Write};

    assert!(should_flush_async_stream_opcode(OP_VK_QUEUE_SUBMIT2, 0));
    assert!(should_flush_async_stream_opcode(OP_WSI_PRESENT, 0));
    assert!(should_flush_async_stream_opcode(OP_CTRL_SHUTDOWN, 0));
    assert!(should_flush_async_stream_opcode(
        OP_VK_CREATE_BUFFER,
        FLAG_END_OF_FRAME
    ));
    assert!(!should_flush_async_stream_opcode(OP_VK_CREATE_BUFFER, 0));

    let mut bs = BufferedStream::new(Cursor::new(Vec::<u8>::new()));
    bs.write_all(b"hello ").unwrap();
    bs.write_all(b"world").unwrap();
    assert_eq!(bs.tx_buffered_len(), 11);
    assert!(bs.inner_ref().get_ref().is_empty());
    bs.flush().unwrap();
    assert_eq!(bs.tx_buffered_len(), 0);
    assert_eq!(bs.inner_ref().get_ref().as_slice(), b"hello world");

    let big = vec![0x5Au8; STREAM_TX_FLUSH_THRESHOLD];
    bs.write_all(&big).unwrap();
    assert_eq!(bs.tx_buffered_len(), 0);
    assert_eq!(bs.inner_ref().get_ref().len(), 11 + STREAM_TX_FLUSH_THRESHOLD);

    let mut reader = BufferedStream::new(Cursor::new(b"abcdefghij".to_vec()));
    let mut small = [0u8; 4];
    reader.read_exact(&mut small).unwrap();
    assert_eq!(&small, b"abcd");
    reader.read_exact(&mut small).unwrap();
    assert_eq!(&small, b"efgh");
}

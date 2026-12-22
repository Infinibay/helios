use super::*;

#[test]
fn live_shm_session_end_to_end_ping_and_create_context() {
    let shm_size = 64 * 1024 * 1024u64;
    #[cfg(target_os = "linux")]
    let region = ShmRegion::create_memfd("helios-host-sess-e2e", shm_size).unwrap();
    #[cfg(not(target_os = "linux"))]
    let region = ShmRegion::create_anonymous(shm_size).unwrap();

    let cfg = ShmLayoutConfig {
        total_shm_size: shm_size,
        queue_count: 1,
        ..ShmLayoutConfig::default()
    };
    let shm_host = ShmHostSession::init(region.clone(), cfg).unwrap();
    let services = HostServices::new(HostConfig {
        cache_root: None,
        present_sock_path: None,
        ..HostConfig::default()
    })
    .expect("HostServices init");
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let host_thread = std::thread::spawn(move || {
        run_shm_session(shm_host, "e2e-vm".to_owned(), services, stop_bg).unwrap();
    });

    let mut guest = ShmGuestSession::attach(
        region,
        helios_shm::FEAT_COHERENT_SHM
            | helios_shm::FEAT_BULK_ARENA
            | helios_shm::FEAT_TIMELINE_SLOTS,
        1,
        Duration::from_secs(5),
    )
    .unwrap();
    let mut ch = guest.take_queue_channel(0, None).unwrap();

    // Ping over SHM SPSC ring.
    let seq = ch.cmd_tx.alloc_seq();
    let t0 = Instant::now();
    ch.cmd_tx
        .push_blocking(
            op::OP_CTRL_PING,
            FLAG_SYNC_REPLY,
            seq,
            0,
            b"helios!",
            Some(Duration::from_secs(2)),
        )
        .unwrap();
    let mut reply = Vec::new();
    let hdr = ch
        .comp_rx
        .pop_blocking(&mut reply, Some(Duration::from_secs(2)))
        .unwrap()
        .expect("ping reply");
    assert_eq!(hdr.seq_id, seq);
    let p_off = helios_shm::HeliosPacketHeader::SIZE;
    assert_eq!(&reply[p_off..p_off + hdr.payload_len as usize], b"helios!");
    assert!(t0.elapsed() < Duration::from_millis(50));

    // CreateContext -> verify real host GPU snapshot returned!
    let seq2 = ch.cmd_tx.alloc_seq();
    let mut w = BinWriter::new();
    helios_proto::vulkan::CreateContextReq {
        app_name: "e2e-test".to_owned(),
        api_version: vk::API_VERSION_1_3,
    }
    .encode(&mut w)
    .unwrap();
    ch.cmd_tx
        .push_blocking(
            op::OP_CTRL_CREATE_CONTEXT,
            FLAG_SYNC_REPLY,
            seq2,
            0,
            &w.into_vec(),
            Some(Duration::from_secs(2)),
        )
        .unwrap();
    let hdr2 = ch
        .comp_rx
        .pop_blocking(&mut reply, Some(Duration::from_secs(2)))
        .unwrap()
        .expect("context reply");
    assert_eq!(hdr2.seq_id, seq2);
    let ctx_payload = &reply[p_off..p_off + hdr2.payload_len as usize];
    let ctx =
        helios_proto::vulkan::CreateContextResp::decode(&mut BinReader::new(ctx_payload)).unwrap();
    assert!(!ctx.snapshot.device_name.is_empty());

    // Shutdown cleanly.
    let seq3 = ch.cmd_tx.alloc_seq();
    ch.cmd_tx
        .push_blocking(
            op::OP_CTRL_SHUTDOWN,
            FLAG_SYNC_REPLY,
            seq3,
            0,
            &[],
            Some(Duration::from_secs(2)),
        )
        .unwrap();
    let _ = ch
        .comp_rx
        .pop_blocking(&mut reply, Some(Duration::from_secs(2)));
    stop.store(true, Ordering::Release);
    host_thread.join().unwrap();
}

/// Minimal valid SPIR-V 1.0 vertex shader emitting a centered triangle `(-0.5,-0.5),(0.5,-0.5),(0.0,0.5)`.

#[test]
fn live_shm_g2h_and_h2g_bulk_arena_spillover_over_128kib() {
    let shm_size = 64 * 1024 * 1024u64;
    #[cfg(target_os = "linux")]
    let region = ShmRegion::create_memfd("helios-bulk-c2-test", shm_size).unwrap();
    #[cfg(not(target_os = "linux"))]
    let region = ShmRegion::create_anonymous(shm_size).unwrap();

    let cfg = ShmLayoutConfig {
        total_shm_size: shm_size,
        queue_count: 1,
        ..ShmLayoutConfig::default()
    };
    let shm_host = ShmHostSession::init(region.clone(), cfg).unwrap();
    let services = HostServices::new(HostConfig {
        cache_root: None,
        present_sock_path: None,
        ..HostConfig::default()
    })
    .expect("HostServices init");

    let stop = Arc::new(AtomicBool::new(false));
    let _guard = StopGuard(Arc::clone(&stop));
    let stop_bg = Arc::clone(&stop);
    let host_thread = std::thread::spawn(move || {
        run_shm_session(shm_host, "bulk-vm".to_owned(), services, stop_bg).unwrap();
    });

    let mut guest = ShmGuestSession::attach(
        region,
        helios_shm::FEAT_COHERENT_SHM
            | helios_shm::FEAT_BULK_ARENA
            | helios_shm::FEAT_TIMELINE_SLOTS,
        1,
        Duration::from_secs(5),
    )
    .unwrap();
    let mut ch = guest.take_queue_channel(0, None).unwrap();
    let mut reply_buf = Vec::new();
    let mut bulk_out = Vec::new();
    let p_off = helios_shm::HeliosPacketHeader::SIZE;

    // 1. Create logical device on slot 1.
    let dev_h = HeliosHandle::pack(HandleType::Device, 1, 1, 0);
    let mut w = BinWriter::new();
    CreateDeviceReq {
        device_handle: dev_h,
        physical_device_index: 0,
        enabled_extensions: vec![],
        queue_families: vec![(0, 1)],
        request_bda: false,
    }
    .encode(&mut w)
    .unwrap();
    let seq1 = ch.cmd_tx.alloc_seq();
    ch.cmd_tx
        .push_blocking(
            op::OP_VK_CREATE_DEVICE,
            FLAG_SYNC_REPLY,
            seq1,
            1,
            &w.into_vec(),
            Some(Duration::from_secs(2)),
        )
        .unwrap();
    let h1 = ch
        .comp_rx
        .pop_blocking(&mut reply_buf, Some(Duration::from_secs(2)))
        .unwrap()
        .unwrap();
    let cd = CreateDeviceResp::decode(&mut BinReader::new(
        &reply_buf[p_off..p_off + h1.payload_len as usize],
    ))
    .unwrap();
    assert_eq!(cd.vk_result, 0);

    // 2. Allocate 256 KiB fallback HOST_VISIBLE memory (type 1).
    let mem_h = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
    let size = 256 * 1024usize;
    let mut w = BinWriter::new();
    AllocateMemoryReq {
        memory_handle: mem_h,
        allocation_size: size as u64,
        memory_type_index: 1,
        allocate_flags: 0,
        dedicated_image: HeliosHandle::NULL,
        dedicated_buffer: HeliosHandle::NULL,
    }
    .encode(&mut w);
    let seq2 = ch.cmd_tx.alloc_seq();
    ch.cmd_tx
        .push_blocking(
            op::OP_VK_ALLOCATE_MEMORY,
            FLAG_SYNC_REPLY,
            seq2,
            1,
            &w.into_vec(),
            Some(Duration::from_secs(2)),
        )
        .unwrap();
    let h2 = ch
        .comp_rx
        .pop_blocking(&mut reply_buf, Some(Duration::from_secs(2)))
        .unwrap()
        .unwrap();
    assert_eq!(h2.flags & helios_shm::FLAG_ERROR, 0);

    // 3. Write 256 KiB via canonical C2 G2H Bulk Arena spillover (16-byte BulkArenaRef + FLAG_BULK_REF)!
    let pattern: Vec<u8> = (0..size).map(|i| ((i * 31 + 17) & 0xFF) as u8).collect();
    let mut w = BinWriter::with_capacity(size + 32);
    WriteMemoryRangeReq {
        memory_handle: mem_h,
        offset: 0,
        data: pattern.clone(),
    }
    .encode(&mut w)
    .unwrap();
    let full_req = w.into_vec();
    let g2h_ref = ch
        .bulk_tx
        .as_mut()
        .unwrap()
        .write_blocking(&full_req, Some(Duration::from_secs(2)))
        .unwrap();
    let ref_bytes = encode_bulk_ref(&g2h_ref);
    let seq3 = ch.cmd_tx.alloc_seq();
    ch.cmd_tx
        .push_blocking(
            op::OP_VK_WRITE_MEMORY_RANGE,
            FLAG_SYNC_REPLY | FLAG_BULK_REF,
            seq3,
            1,
            &ref_bytes,
            Some(Duration::from_secs(2)),
        )
        .unwrap();
    let h3 = ch
        .comp_rx
        .pop_blocking(&mut reply_buf, Some(Duration::from_secs(2)))
        .unwrap()
        .unwrap();
    assert_eq!(h3.flags & helios_shm::FLAG_ERROR, 0);

    // 4. Read 256 KiB back -> MUST trigger canonical C2 H2G Bulk Arena spillover (`FLAG_BULK_REF`)!
    let mut w = BinWriter::new();
    ReadMemoryRangeReq {
        memory_handle: mem_h,
        offset: 0,
        size: size as u64,
    }
    .encode(&mut w);
    let seq4 = ch.cmd_tx.alloc_seq();
    ch.cmd_tx
        .push_blocking(
            op::OP_VK_READ_MEMORY_RANGE,
            FLAG_SYNC_REPLY,
            seq4,
            1,
            &w.into_vec(),
            Some(Duration::from_secs(2)),
        )
        .unwrap();
    let h4 = ch
        .comp_rx
        .pop_blocking(&mut reply_buf, Some(Duration::from_secs(2)))
        .unwrap()
        .unwrap();
    assert_ne!(
        h4.flags & FLAG_BULK_REF,
        0,
        "256 KiB reply MUST spill to H2G Bulk Arena"
    );
    let h2g_ref = decode_bulk_ref(&reply_buf[p_off..p_off + h4.payload_len as usize]).unwrap();
    ch.bulk_rx
        .as_mut()
        .unwrap()
        .read_copy_out(&h2g_ref, &mut bulk_out)
        .unwrap();
    let read_resp = ReadMemoryRangeResp::decode(&mut BinReader::new(&bulk_out)).unwrap();
    assert_eq!(read_resp.vk_result, 0);
    assert_eq!(read_resp.data, pattern);

    // Clean shutdown.
    let seq5 = ch.cmd_tx.alloc_seq();
    let _ = ch.cmd_tx.push_blocking(
        op::OP_CTRL_SHUTDOWN,
        FLAG_SYNC_REPLY,
        seq5,
        1,
        &[],
        Some(Duration::from_secs(2)),
    );
    let _ = ch
        .comp_rx
        .pop_blocking(&mut reply_buf, Some(Duration::from_secs(2)));
    stop.store(true, Ordering::Release);
    host_thread.join().unwrap();
}

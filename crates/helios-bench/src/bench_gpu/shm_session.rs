//! Live SHM session RPC latency and bulk-arena throughput benchmark.

use super::*;

pub(super) struct LiveShmBenchOut {
    pub(super) gpu_name: String,
    pub(super) coherent_shm_active: bool,
    pub(super) robustness2_enabled: bool,
    pub(super) super_slab_mib: u64,
    pub(super) async_ops_per_sec: f64,
    pub(super) sync_ops_per_sec: f64,
    pub(super) bulk_bytes: usize,
    pub(super) bulk_rtt: LatencyStats,
    pub(super) bulk_gb_per_sec: f64,
}

/// Bench 4a: Live `helios-host` SHM session (`run_shm_session`) measuring:
/// 1. Fire-and-forget async `OP_VK_CREATE_BUFFER` + `DESTROY` vs sync round-trip;
/// 2. Canonical C2 G2H + H2G Bulk Arena spillover (`384 KiB` > `256 KiB` `FLAG_BULK_REF`)
///    via real `WriteMemoryRange` + `ReadMemoryRange` on host Vulkan memory.
pub(super) fn bench_live_shm_session(
    async_ops: usize,
    sync_ops: usize,
    bulk_iters: usize,
) -> Result<LiveShmBenchOut, String> {
    let shm_size = 64 * 1024 * 1024u64;
    let region = create_bench_shm("helios-bench-gpu-shm", shm_size)?;
    let cfg = ShmLayoutConfig {
        total_shm_size: shm_size,
        queue_count: 1,
        ..ShmLayoutConfig::default()
    };
    let shm_host = ShmHostSession::init(region.clone(), cfg)
        .map_err(|e| format!("ShmHostSession::init: {e}"))?;

    let services = HostServices::new(HostConfig {
        cache_root: None,
        present_sock_path: None,
        sandbox_mode: SandboxMode::ProcessPerVm,
        ..HostConfig::default()
    })
    .map_err(|e| format!("HostServices::new: {e}"))?;

    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let host_thread = thread::spawn(move || {
        run_shm_session(shm_host, "bench-shm-vm".to_owned(), services, stop_bg)
    });

    let mut guest = ShmGuestSession::attach(
        region,
        FEAT_COHERENT_SHM | FEAT_BULK_ARENA | FEAT_TIMELINE_SLOTS,
        1,
        Duration::from_secs(5),
    )
    .map_err(|e| format!("ShmGuestSession::attach: {e}"))?;
    let mut ch = guest
        .take_queue_channel(0, None)
        .map_err(|e| format!("take_queue_channel: {e}"))?;

    let mut reply_buf = Vec::with_capacity(8192);
    let p_off = HeliosPacketHeader::SIZE;

    // 1. CreateContext -> query live GPU snapshot.
    let mut w = BinWriter::new();
    CreateContextReq {
        app_name: "helios-bench".to_owned(),
        api_version: VK_API_VERSION_1_3,
    }
    .encode(&mut w)
    .map_err(|e| format!("encode CreateContextReq: {e}"))?;
    let seq = ch.cmd_tx.alloc_seq();
    ch.cmd_tx
        .push_blocking(
            op::OP_CTRL_CREATE_CONTEXT,
            FLAG_SYNC_REPLY,
            seq,
            0,
            &w.into_vec(),
            Some(Duration::from_secs(5)),
        )
        .map_err(|e| format!("push CreateContext: {e}"))?;
    let hdr = ch
        .comp_rx
        .pop_blocking(&mut reply_buf, Some(Duration::from_secs(5)))
        .map_err(|e| format!("pop CreateContext: {e}"))?
        .ok_or_else(|| "timeout waiting CreateContext".to_string())?;
    let ctx_resp = CreateContextResp::decode(&mut BinReader::new(
        &reply_buf[p_off..p_off + hdr.payload_len as usize],
    ))
    .map_err(|e| format!("decode CreateContextResp: {e}"))?;
    let gpu_name = ctx_resp.snapshot.device_name.clone();
    let robustness2 = ctx_resp.snapshot.robustness2_enabled;
    let ctx_id = ctx_resp.context_id;

    // 2. CreateDevice on slot 1 (C1: device_slot >= 1).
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
    .map_err(|e| format!("encode CreateDeviceReq: {e}"))?;
    let seq = ch.cmd_tx.alloc_seq();
    ch.cmd_tx
        .push_blocking(
            op::OP_VK_CREATE_DEVICE,
            FLAG_SYNC_REPLY,
            seq,
            ctx_id,
            &w.into_vec(),
            Some(Duration::from_secs(5)),
        )
        .map_err(|e| format!("push CreateDevice: {e}"))?;
    let hdr = ch
        .comp_rx
        .pop_blocking(&mut reply_buf, Some(Duration::from_secs(5)))
        .map_err(|e| format!("pop CreateDevice: {e}"))?
        .ok_or_else(|| "timeout waiting CreateDevice".to_string())?;
    let dev_resp = CreateDeviceResp::decode(&mut BinReader::new(
        &reply_buf[p_off..p_off + hdr.payload_len as usize],
    ))
    .map_err(|e| format!("decode CreateDeviceResp: {e}"))?;
    if dev_resp.vk_result != 0 {
        return Err(format!(
            "CreateDevice failed: vk_result={}",
            dev_resp.vk_result
        ));
    }

    // 3. Fire-and-forget async CreateBuffer + DestroyBuffer over SHM SPSC ring.
    let t_async = Instant::now();
    for i in 0..async_ops {
        let slot = (i % 1024) as u32;
        let gen = ((i / 1024) as u16).wrapping_add(1).max(1);
        let bh = HeliosHandle::pack(HandleType::Buffer, 1, gen, slot);

        let mut cw = BinWriter::new();
        CreateBufferReq {
            buffer_handle: bh,
            flags: 0,
            size: 4096,
            usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            usage2: 0,
            sharing_mode: 0,
            queue_family_indices: Vec::new(),
        }
        .encode(&mut cw);
        let s1 = ch.cmd_tx.alloc_seq();
        ch.cmd_tx
            .push_blocking(
                op::OP_VK_CREATE_BUFFER,
                0,
                s1,
                ctx_id,
                &cw.into_vec(),
                Some(Duration::from_secs(5)),
            )
            .map_err(|e| format!("async CreateBuffer: {e}"))?;

        let mut dw = BinWriter::new();
        DestroyHandleReq { handle: bh }.encode(&mut dw);
        let s2 = ch.cmd_tx.alloc_seq();
        ch.cmd_tx
            .push_blocking(
                op::OP_VK_DESTROY_BUFFER,
                0,
                s2,
                ctx_id,
                &dw.into_vec(),
                Some(Duration::from_secs(5)),
            )
            .map_err(|e| format!("async DestroyBuffer: {e}"))?;
    }
    let drain_seq = ch.cmd_tx.alloc_seq();
    ch.cmd_tx
        .push_blocking(
            op::OP_CTRL_PING,
            FLAG_SYNC_REPLY,
            drain_seq,
            ctx_id,
            b"sync",
            Some(Duration::from_secs(5)),
        )
        .map_err(|e| format!("drain ping: {e}"))?;
    let _ = ch
        .comp_rx
        .pop_blocking(&mut reply_buf, Some(Duration::from_secs(5)))
        .map_err(|e| format!("drain pop: {e}"))?
        .ok_or_else(|| "drain timeout".to_string())?;
    let async_elapsed_s = t_async.elapsed().as_secs_f64().max(1e-9);
    let async_ops_per_sec = (async_ops as f64 * 2.0) / async_elapsed_s;

    // 4. Synchronous round-trip CreateBuffer + DestroyBuffer (`FLAG_SYNC_REPLY`).
    let t_sync = Instant::now();
    for i in 0..sync_ops {
        let slot = (i % 1024) as u32;
        let gen = ((i / 1024) as u16).wrapping_add(100).max(1);
        let bh = HeliosHandle::pack(HandleType::Buffer, 1, gen, slot);

        let mut cw = BinWriter::new();
        CreateBufferReq {
            buffer_handle: bh,
            flags: 0,
            size: 4096,
            usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            usage2: 0,
            sharing_mode: 0,
            queue_family_indices: Vec::new(),
        }
        .encode(&mut cw);
        let s1 = ch.cmd_tx.alloc_seq();
        ch.cmd_tx
            .push_blocking(
                op::OP_VK_CREATE_BUFFER,
                FLAG_SYNC_REPLY,
                s1,
                ctx_id,
                &cw.into_vec(),
                Some(Duration::from_secs(5)),
            )
            .map_err(|e| format!("sync CreateBuffer: {e}"))?;
        let _ = ch
            .comp_rx
            .pop_blocking(&mut reply_buf, Some(Duration::from_secs(5)))
            .map_err(|e| format!("sync CreateBuffer pop: {e}"))?
            .ok_or_else(|| "sync CreateBuffer timeout".to_string())?;

        let mut dw = BinWriter::new();
        DestroyHandleReq { handle: bh }.encode(&mut dw);
        let s2 = ch.cmd_tx.alloc_seq();
        ch.cmd_tx
            .push_blocking(
                op::OP_VK_DESTROY_BUFFER,
                FLAG_SYNC_REPLY,
                s2,
                ctx_id,
                &dw.into_vec(),
                Some(Duration::from_secs(5)),
            )
            .map_err(|e| format!("sync DestroyBuffer: {e}"))?;
        let _ = ch
            .comp_rx
            .pop_blocking(&mut reply_buf, Some(Duration::from_secs(5)))
            .map_err(|e| format!("sync DestroyBuffer pop: {e}"))?
            .ok_or_else(|| "sync DestroyBuffer timeout".to_string())?;
    }
    let sync_elapsed_s = t_sync.elapsed().as_secs_f64().max(1e-9);
    let sync_ops_per_sec = (sync_ops as f64 * 2.0) / sync_elapsed_s;

    // 5. Live C2 G2H + H2G Bulk Arena spillover (> 256 KiB: 384 KiB Write + Read round-trip).
    let bulk_bytes = 384 * 1024usize;
    let bulk_mem_h = HeliosHandle::pack(HandleType::DeviceMemory, 1, 1, 0);
    let mut aw = BinWriter::new();
    AllocateMemoryReq {
        memory_handle: bulk_mem_h,
        allocation_size: bulk_bytes as u64,
        memory_type_index: 1, // HOST_VISIBLE | HOST_COHERENT
        allocate_flags: 0,
        dedicated_image: HeliosHandle::NULL,
        dedicated_buffer: HeliosHandle::NULL,
    }
    .encode(&mut aw);
    let aseq = ch.cmd_tx.alloc_seq();
    ch.cmd_tx
        .push_blocking(
            op::OP_VK_ALLOCATE_MEMORY,
            FLAG_SYNC_REPLY,
            aseq,
            ctx_id,
            &aw.into_vec(),
            Some(Duration::from_secs(5)),
        )
        .map_err(|e| format!("bulk AllocateMemory: {e}"))?;
    let ahdr = ch
        .comp_rx
        .pop_blocking(&mut reply_buf, Some(Duration::from_secs(5)))
        .map_err(|e| format!("bulk AllocateMemory pop: {e}"))?
        .ok_or_else(|| "bulk AllocateMemory timeout".to_string())?;
    if (ahdr.flags & FLAG_ERROR) != 0 {
        return Err("bulk AllocateMemory returned host error".into());
    }

    let mut pattern: Vec<u8> = (0..bulk_bytes)
        .map(|i| ((i.wrapping_mul(37).wrapping_add(13)) & 0xFF) as u8)
        .collect();
    let mut read_req_w = BinWriter::new();
    ReadMemoryRangeReq {
        memory_handle: bulk_mem_h,
        offset: 0,
        size: bulk_bytes as u64,
    }
    .encode(&mut read_req_w);
    let read_req_bytes = read_req_w.into_vec();

    let bulk_tx = ch
        .bulk_tx
        .as_mut()
        .ok_or_else(|| "guest bulk_tx missing".to_string())?;
    let bulk_rx = ch
        .bulk_rx
        .as_mut()
        .ok_or_else(|| "guest bulk_rx missing".to_string())?;
    let mut h2g_buf = Vec::with_capacity(bulk_bytes + 64);
    let mut bulk_samples = Vec::with_capacity(bulk_iters);

    let t_bulk_total = Instant::now();
    for iter in 0..bulk_iters {
        pattern[0] = (iter & 0xFF) as u8;
        pattern[bulk_bytes - 1] = ((iter.wrapping_mul(7)) & 0xFF) as u8;
        let t0 = Instant::now();

        let mut wr_w = BinWriter::with_capacity(bulk_bytes + 32);
        WriteMemoryRangeReq {
            memory_handle: bulk_mem_h,
            offset: 0,
            data: pattern.clone(),
        }
        .encode(&mut wr_w)
        .map_err(|e| format!("encode bulk WriteMemoryRange: {e}"))?;
        let full_wr = wr_w.into_vec();
        let g2h_ref = bulk_tx
            .write_blocking(&full_wr, Some(Duration::from_secs(5)))
            .map_err(|e| format!("live bulk G2H write: {e}"))?;
        let ref_bytes = encode_bulk_ref(&g2h_ref);
        let wseq = ch.cmd_tx.alloc_seq();
        ch.cmd_tx
            .push_blocking(
                op::OP_VK_WRITE_MEMORY_RANGE,
                FLAG_SYNC_REPLY | FLAG_BULK_REF,
                wseq,
                ctx_id,
                &ref_bytes,
                Some(Duration::from_secs(5)),
            )
            .map_err(|e| format!("live bulk push Write: {e}"))?;
        let whdr = ch
            .comp_rx
            .pop_blocking(&mut reply_buf, Some(Duration::from_secs(5)))
            .map_err(|e| format!("live bulk pop Write: {e}"))?
            .ok_or_else(|| "live bulk Write timeout".to_string())?;
        if (whdr.flags & FLAG_ERROR) != 0 {
            return Err("live bulk WriteMemoryRange failed".into());
        }

        let rseq = ch.cmd_tx.alloc_seq();
        ch.cmd_tx
            .push_blocking(
                op::OP_VK_READ_MEMORY_RANGE,
                FLAG_SYNC_REPLY,
                rseq,
                ctx_id,
                &read_req_bytes,
                Some(Duration::from_secs(5)),
            )
            .map_err(|e| format!("live bulk push Read: {e}"))?;
        let rhdr = ch
            .comp_rx
            .pop_blocking(&mut reply_buf, Some(Duration::from_secs(5)))
            .map_err(|e| format!("live bulk pop Read: {e}"))?
            .ok_or_else(|| "live bulk Read timeout".to_string())?;
        if (rhdr.flags & FLAG_BULK_REF) == 0 {
            return Err("expected H2G FLAG_BULK_REF on 384 KiB ReadMemoryRange reply".into());
        }
        let h2g_ref = decode_bulk_ref(&reply_buf[p_off..p_off + rhdr.payload_len as usize])
            .map_err(|e| format!("decode H2G bulk ref: {e}"))?;
        bulk_rx
            .read_copy_out(&h2g_ref, &mut h2g_buf)
            .map_err(|e| format!("live H2G read_copy_out: {e}"))?;
        let rresp = ReadMemoryRangeResp::decode(&mut BinReader::new(&h2g_buf))
            .map_err(|e| format!("decode ReadMemoryRangeResp: {e}"))?;
        let dt_ns = t0.elapsed().as_nanos() as u64;

        if rresp.vk_result != 0
            || rresp.data.len() != bulk_bytes
            || rresp.data[0] != pattern[0]
            || rresp.data[bulk_bytes - 1] != pattern[bulk_bytes - 1]
        {
            return Err("live C2 G2H+H2G bulk round-trip data mismatch".into());
        }
        bulk_samples.push(dt_ns);
    }
    let bulk_elapsed_s = t_bulk_total.elapsed().as_secs_f64().max(1e-9);
    let bulk_gb_per_sec =
        (2.0 * bulk_bytes as f64 * bulk_iters as f64) / (1024.0 * 1024.0 * 1024.0) / bulk_elapsed_s;

    // Clean shutdown.
    let shut_seq = ch.cmd_tx.alloc_seq();
    let _ = ch.cmd_tx.push_blocking(
        op::OP_CTRL_SHUTDOWN,
        FLAG_SYNC_REPLY,
        shut_seq,
        ctx_id,
        &[],
        Some(Duration::from_secs(2)),
    );
    let _ = ch
        .comp_rx
        .pop_blocking(&mut reply_buf, Some(Duration::from_secs(2)));
    stop.store(true, Ordering::Release);
    host_thread
        .join()
        .map_err(|_| "host SHM thread panicked".to_string())?
        .map_err(|e| format!("host SHM session error: {e}"))?;

    Ok(LiveShmBenchOut {
        gpu_name,
        coherent_shm_active: dev_resp.coherent_shm_active,
        robustness2_enabled: robustness2,
        super_slab_mib: dev_resp.super_slab_size / (1024 * 1024),
        async_ops_per_sec,
        sync_ops_per_sec,
        bulk_bytes,
        bulk_rtt: LatencyStats::from_samples_ns(bulk_samples),
        bulk_gb_per_sec,
    })
}

//! Lock-free SHM multi-queue session runner and per-queue worker threads.

use super::session::encode_error;
use super::shm_diag::{
    VmShmDiagHandle, STAGE_BULK_RX, STAGE_HANDLE_PACKET, STAGE_REPLY_BULK_TX, STAGE_REPLY_COMP_TX,
    STAGE_WAIT_QUEUE_SEQ,
};
use super::*;

// ---------------------------------------------------------------------------
// SHM Multi-Queue Session Runner (Supports `OP_CTRL_WAIT_QUEUE_SEQ`!)
// ---------------------------------------------------------------------------

/// Runs a `ShmHostSession` across `1..N` queue worker threads until `stop` is signaled or
/// `OP_CTRL_SHUTDOWN` is received.
pub fn run_shm_session(
    mut shm_host: ShmHostSession,
    vm_id: String,
    services: Arc<HostServices>,
    stop: Arc<AtomicBool>,
) -> Result<(), String> {
    let region = shm_host.region().clone();
    let geom = shm_host.geometry().clone();
    let shm_attachment = shm_host
        .coherent_heap_raw()
        .map(|(_, off, len)| (region.clone(), off, len as u64));

    let vm_sess = VmSession::new(vm_id.clone(), Arc::clone(&services), shm_attachment);
    vm_sess.set_shm_hypervisor_bound(true);
    let session = Arc::new(vm_sess);
    let shutdown_flag = session.shutdown_flag();

    let diag = VmShmDiagHandle::new(
        vm_id.clone(),
        region.clone(),
        geom.clone(),
        Arc::clone(&session),
    );
    services
        .shm_diags
        .write()
        .insert(vm_id.clone(), Arc::clone(&diag));

    // Wait for guest handshake (or stop signal).
    while !stop.load(Ordering::Acquire) {
        if shm_host.poll_guest_handshake().is_some() {
            break;
        }
        thread::sleep(Duration::from_micros(200));
    }
    if stop.load(Ordering::Acquire) {
        services.shm_diags.write().remove(&vm_id);
        shm_host.mark_shutdown();
        session.teardown(Some(region.status_block()));
        return Ok(());
    }

    // Spawn 1 worker thread per queue pair.
    let mut handles = Vec::with_capacity(geom.queue_count as usize);
    for qid in 0..geom.queue_count {
        let ch = shm_host
            .take_queue_channel(qid, None)
            .map_err(|e| format!("failed to claim host queue {qid}: {e}"))?;
        let sess = Arc::clone(&session);
        let svc = Arc::clone(&services);
        let id = vm_id.clone();
        let reg = region.clone();
        let stop_flag = Arc::clone(&stop);
        let q_table_off = geom.queue_table_offset;
        let q_count = geom.queue_count;
        let diag_bg = Arc::clone(&diag);
        handles.push(thread::spawn(move || {
            run_shm_queue_worker(ch, sess, svc, id, reg, q_table_off, q_count, stop_flag, diag_bg);
        }));
    }

    // Heartbeat + 3-second stall watchdog loop (refreshes `HostStatusBlock.host_heartbeat_ns` every 50 ms).
    // Lock-free: NEVER touches any session or device mutex so heavy GPU waits cannot stall heartbeat!
    while !stop.load(Ordering::Acquire) {
        region
            .status_block()
            .host_heartbeat_ns()
            .store(monotonic_ns(), Ordering::Release);
        diag.check_watchdog();
        if shutdown_flag.load(Ordering::Acquire) {
            stop.store(true, Ordering::Release);
            break;
        }
        thread::sleep(Duration::from_millis(50));
    }

    shm_host.mark_shutdown();
    for h in handles {
        let _ = h.join();
    }
    services.shm_diags.write().remove(&vm_id);
    session.teardown(Some(region.status_block()));
    Ok(())
}

fn read_queue_consumed_seq(region: &ShmRegion, queue_table_offset: u64, target_q: u16) -> u64 {
    let off =
        queue_table_offset as usize + (target_q as usize) * QUEUE_PAIR_CONTROL_STRIDE as usize;
    // SAFETY: `target_q < q_count` verified by caller; project ONLY the `AtomicU64` field via
    // `addr_of!` without ever forming `&QueuePairControl` over concurrent SHM (C5).
    unsafe {
        let ctrl_ptr = region.base_ptr().add(off).cast::<QueuePairControl>();
        (*core::ptr::addr_of!((*ctrl_ptr).consumed_cmd_seq)).load(Ordering::Acquire)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_shm_queue_worker(
    mut ch: HostQueueChannel,
    session: Arc<VmSession>,
    services: Arc<HostServices>,
    vm_id: String,
    region: ShmRegion,
    queue_table_offset: u64,
    queue_count: u32,
    stop: Arc<AtomicBool>,
    diag: Arc<VmShmDiagHandle>,
) {
    let mut payload_buf = Vec::with_capacity(4096);
    let mut bulk_buf = Vec::new();
    let mut g2h_assembled: Vec<u8> = Vec::new();
    let qid = ch.queue_id as u16;
    let max_inline_reply_payload = (ch.comp_tx.max_inline_packet_bytes() as usize)
        .saturating_sub(helios_shm::HeliosPacketHeader::SIZE);

    const MAX_BURST_PACKETS: usize = 64;
    const SHRINK_THRESHOLD_BYTES: usize = 8 * 1024 * 1024;
    const SHRINK_TARGET_BYTES: usize = 4 * 1024 * 1024;

    let idle_doorbell_cfg = ch.cmd_rx.doorbell_config();
    let active_doorbell_cfg =
        helios_shm::DoorbellConfig::for_host_activity(idle_doorbell_cfg, true);
    let mut last_packet_at: Option<Instant> = None;
    let mut is_active_poll = false;

    while !stop.load(Ordering::Acquire) {
        if is_active_poll
            && last_packet_at
                .is_none_or(|t| t.elapsed() >= helios_shm::DoorbellConfig::HOST_ACTIVE_IDLE_DECAY)
        {
            ch.cmd_rx.set_doorbell_config(idle_doorbell_cfg);
            is_active_poll = false;
        }
        let mut next_hdr = match ch
            .cmd_rx
            .pop_blocking(&mut payload_buf, Some(Duration::from_millis(20)))
        {
            Ok(Some(h)) => {
                if !is_active_poll {
                    ch.cmd_rx.set_doorbell_config(active_doorbell_cfg);
                    is_active_poll = true;
                }
                h
            }
            Ok(None) => continue,
            Err(e) => {
                g2h_assembled.clear();
                if queue_count <= 1 {
                    log::warn!("SHM queue {qid} read fault: {e}");
                    region.status_block().set_device_lost();
                    break;
                }
                log::warn!(
                    "SHM queue {qid} read fault (isolated to queue {qid}; reclaiming & resyncing): {e}"
                );
                session.reclaim_devices_for_queue(qid, Some(region.status_block()));
                ch.cmd_rx.resync_drop_pending();
                if let Some(ref mut bulk_rx) = ch.bulk_rx {
                    bulk_rx.resync_drop_pending();
                }
                thread::sleep(Duration::from_millis(20));
                continue;
            }
        };

        // Tight inner burst drain: process queued SHM commands back-to-back via lock-free
        // `try_pop` without re-entering `pop_blocking` or polling `stop` on every tiny packet.
        let mut fatal_fault = false;
        for burst_idx in 0..MAX_BURST_PACKETS {
            let hdr = if burst_idx == 0 {
                next_hdr
            } else {
                match ch.cmd_rx.try_pop(&mut payload_buf) {
                    Ok(Some(h)) => {
                        next_hdr = h;
                        h
                    }
                    Ok(None) => break,
                    Err(e) => {
                        g2h_assembled.clear();
                        if queue_count <= 1 {
                            log::warn!("SHM queue {qid} read fault: {e}");
                            region.status_block().set_device_lost();
                            fatal_fault = true;
                            break;
                        }
                        log::warn!(
                            "SHM queue {qid} read fault (isolated to queue {qid}; reclaiming & resyncing): {e}"
                        );
                        session.reclaim_devices_for_queue(qid, Some(region.status_block()));
                        ch.cmd_rx.resync_drop_pending();
                        if let Some(ref mut bulk_rx) = ch.bulk_rx {
                            bulk_rx.resync_drop_pending();
                        }
                        thread::sleep(Duration::from_millis(20));
                        break;
                    }
                }
            };

            // `RingConsumer::pop_blocking` stores `[0..32]` header + `[32..32 + payload_len]` payload.
            let payload_start = helios_shm::HeliosPacketHeader::SIZE;
            let payload_end = payload_start + hdr.payload_len as usize;
            let pkt_payload = &payload_buf[payload_start..payload_end];

            // Cross-queue causal dependency barrier (`OP_CTRL_WAIT_QUEUE_SEQ`, 16-byte payload).
            // Reject self-wait (`target_queue == qid`) to prevent self-deadlock, decode via
            // `pod_read_unaligned`, and use adaptive spin -> yield -> short sleep instead of 5s busy-spin.
            if hdr.opcode == op::OP_CTRL_WAIT_QUEUE_SEQ {
                let pkt_start_ns = diag.mark_begin(qid, STAGE_WAIT_QUEUE_SEQ, hdr.opcode, hdr.seq_id);
                if pkt_payload.len() == core::mem::size_of::<WaitQueueSeqPayload>() {
                    let wait_req: WaitQueueSeqPayload = bytemuck::pod_read_unaligned(pkt_payload);
                    if wait_req.target_queue == qid {
                        log::warn!(
                            "SHM queue {qid} ignoring self-referential OP_CTRL_WAIT_QUEUE_SEQ"
                        );
                    } else if (wait_req.target_queue as u32) < queue_count {
                        let deadline = Instant::now() + Duration::from_secs(5);
                        let mut iters = 0u32;
                        let mut sleep_us = 25u64;
                        while read_queue_consumed_seq(
                            &region,
                            queue_table_offset,
                            wait_req.target_queue,
                        ) < wait_req.target_seq
                            && !stop.load(Ordering::Acquire)
                        {
                            if iters < 64 {
                                if (iters & 15) == 15 && Instant::now() >= deadline {
                                    break;
                                }
                                core::hint::spin_loop();
                            } else if iters < 96 {
                                if Instant::now() >= deadline {
                                    break;
                                }
                                thread::yield_now();
                            } else {
                                if Instant::now() >= deadline {
                                    break;
                                }
                                thread::sleep(Duration::from_micros(sleep_us));
                                sleep_us = (sleep_us * 2).min(100);
                            }
                            iters = iters.saturating_add(1);
                        }
                    }
                }
                ch.cmd_rx.publish_consumed_seq(hdr.seq_id);
                diag.mark_end(qid, hdr.opcode, hdr.seq_id, hdr.flags, pkt_start_ns, 0);
                continue;
            }

            let pkt_start_ns = diag.mark_begin(qid, STAGE_BULK_RX, hdr.opcode, hdr.seq_id);

            // Canonical C2 Bulk Arena contract (G2H): when `FLAG_BULK_REF` is set, the ring packet
            // payload is strictly the 16-byte `BulkArenaRef` and the FULL serialized RPC payload
            // resides in the G2H Bulk Arena (copied out once for TOCTOU safety).
            let eff_payload: &[u8] = if (hdr.flags & FLAG_BULK_REF) != 0 {
                let Ok(bref) = decode_bulk_ref(pkt_payload) else {
                    log::warn!("SHM queue {qid} invalid FLAG_BULK_REF packet length");
                    ch.cmd_rx.publish_consumed_seq(hdr.seq_id);
                    diag.mark_end(qid, hdr.opcode, hdr.seq_id, hdr.flags, pkt_start_ns, 0);
                    continue;
                };
                let Some(ref mut bulk_rx) = ch.bulk_rx else {
                    ch.cmd_rx.publish_consumed_seq(hdr.seq_id);
                    diag.mark_end(qid, hdr.opcode, hdr.seq_id, hdr.flags, pkt_start_ns, 0);
                    continue;
                };
                if let Err(e) = bulk_rx.read_copy_out(&bref, &mut bulk_buf) {
                    g2h_assembled.clear();
                    if queue_count <= 1 {
                        log::warn!("SHM queue {qid} forged BulkArenaRef rejected: {e}");
                        region.status_block().set_device_lost();
                        diag.mark_end(qid, hdr.opcode, hdr.seq_id, hdr.flags, pkt_start_ns, 0);
                        fatal_fault = true;
                        break;
                    }
                    log::warn!(
                    "SHM queue {qid} BulkArenaRef fault (isolated to queue {qid}; reclaiming & resyncing): {e}"
                );
                    session.reclaim_devices_for_queue(qid, Some(region.status_block()));
                    bulk_rx.resync_drop_pending();
                    ch.cmd_rx.publish_consumed_seq(hdr.seq_id);
                    diag.mark_end(qid, hdr.opcode, hdr.seq_id, hdr.flags, pkt_start_ns, 0);
                    continue;
                }
                bulk_buf.as_slice()
            } else {
                pkt_payload
            };

            // Symmetric Multi-Chunk G2H Reassembly (`FLAG_MORE_FRAGMENTS`): allows arbitrarily large
            // guest-to-host RPCs (e.g. >1 MiB `OP_VK_QUEUE_SUBMIT2` command streams, large SPIR-V
            // shaders, or pipeline caches) to stream over a bounded G2H bulk arena without ever failing
            // with `PacketTooLarge`!
            let max_g2h_bytes = helios_shm::layout::MAX_STREAM_PACKET_LEN as usize;
            if (hdr.flags & helios_shm::layout::FLAG_MORE_FRAGMENTS) != 0 {
                if g2h_assembled.len().saturating_add(eff_payload.len()) > max_g2h_bytes {
                    log::warn!(
                    "SHM queue {qid} multi-chunk G2H packet exceeds max {max_g2h_bytes} bytes; dropping"
                );
                    g2h_assembled.clear();
                    ch.cmd_rx.publish_consumed_seq(hdr.seq_id);
                    diag.mark_end(qid, hdr.opcode, hdr.seq_id, hdr.flags, pkt_start_ns, 0);
                    continue;
                }
                g2h_assembled.extend_from_slice(eff_payload);
                diag.mark_end(qid, hdr.opcode, hdr.seq_id, hdr.flags, pkt_start_ns, 0);
                continue;
            }
            let final_payload: &[u8] = if g2h_assembled.is_empty() {
                eff_payload
            } else {
                if g2h_assembled.len().saturating_add(eff_payload.len()) > max_g2h_bytes {
                    log::warn!(
                    "SHM queue {qid} final G2H fragment exceeds max {max_g2h_bytes} bytes; dropping"
                );
                    g2h_assembled.clear();
                    ch.cmd_rx.publish_consumed_seq(hdr.seq_id);
                    diag.mark_end(qid, hdr.opcode, hdr.seq_id, hdr.flags, pkt_start_ns, 0);
                    continue;
                }
                g2h_assembled.extend_from_slice(eff_payload);
                g2h_assembled.as_slice()
            };

            diag.set_stage(qid, STAGE_HANDLE_PACKET);

            // H5: Perform work-conserving DRR admission & throttle sleep outside any device lock!
            // When only a single VM is active, skip the scheduler mutex completely (work-conserving).
            let pre_admitted_drr_ns = if hdr.opcode == op::OP_VK_QUEUE_SUBMIT2 {
                if services.scheduler.has_multiple_vms() {
                    let (decision, prov) = services.scheduler.admit_submission(&vm_id);
                    if let AdmitDecision::Throttle(delay) = decision {
                        thread::sleep(delay);
                    }
                    Some(prov)
                } else {
                    Some(0)
                }
            } else {
                None
            };

            let outcome = session.handle_packet_with_drr(
                hdr.opcode,
                hdr.flags,
                hdr.seq_id,
                qid,
                hdr.context_id,
                final_payload,
                None,
                Some(region.status_block()),
                pre_admitted_drr_ns,
            );
            if !g2h_assembled.is_empty() {
                g2h_assembled.clear();
                if g2h_assembled.capacity() > SHRINK_THRESHOLD_BYTES {
                    g2h_assembled.shrink_to(SHRINK_TARGET_BYTES);
                }
            }
            if bulk_buf.capacity() > SHRINK_THRESHOLD_BYTES {
                bulk_buf.clear();
                bulk_buf.shrink_to(SHRINK_TARGET_BYTES);
            }

            // Advance `QueuePairControl[qid].consumed_cmd_seq` with Release ordering AFTER execution!
            ch.cmd_rx.publish_consumed_seq(hdr.seq_id);

            if let Some((evt_op, evt_bytes)) = outcome.async_event {
                let _ = ch.comp_tx.push_blocking(
                    evt_op,
                    FLAG_ASYNC_EVENT,
                    0,
                    hdr.context_id,
                    &evt_bytes,
                    Some(Duration::from_millis(100)),
                );
            }

            let mut reply_len_for_diag = 0usize;
            if let Some((reply_flags, reply_bytes)) = outcome.reply {
                reply_len_for_diag = reply_bytes.len();
                // Canonical C2 H2G Bulk Arena spillover: replies exceeding inline ring limit spill
                // into `ch.bulk_tx` and push ONLY the 16-byte `BulkArenaRef` with `FLAG_BULK_REF`.
                // Replies larger than `bulk_tx.max_slice_len()` (e.g. 1080p/4K readback frames or
                // multi-MiB blobs) stream seamlessly as `FLAG_MORE_FRAGMENTS` chunks on the same
                // `seq_id`, so arbitrary reply sizes NEVER fail with `PacketTooLarge`!
                if reply_bytes.len() > max_inline_reply_payload {
                    diag.set_stage(qid, STAGE_REPLY_BULK_TX);
                    if let Some(ref mut bulk_tx) = ch.bulk_tx {
                        let max_slice = (bulk_tx.max_slice_len() as usize).max(4096);
                        if reply_bytes.len() <= max_slice {
                            match bulk_tx.write_blocking(&reply_bytes, Some(Duration::from_secs(2)))
                            {
                                Ok(bref) => {
                                    let ref_bytes = encode_bulk_ref(&bref);
                                    let _ = ch.comp_tx.push_blocking(
                                        hdr.opcode,
                                        reply_flags | FLAG_BULK_REF,
                                        hdr.seq_id,
                                        hdr.context_id,
                                        &ref_bytes,
                                        Some(Duration::from_secs(2)),
                                    );
                                }
                                Err(e) => {
                                    log::warn!("SHM queue {qid} H2G bulk spillover failed: {e}");
                                    let err_bytes = encode_error(
                                        -1,
                                        HeliosErrorCode::InternalError,
                                        format!("H2G bulk arena write failed: {e}"),
                                    );
                                    let _ = ch.comp_tx.push_blocking(
                                        hdr.opcode,
                                        FLAG_ERROR,
                                        hdr.seq_id,
                                        hdr.context_id,
                                        &err_bytes,
                                        Some(Duration::from_secs(2)),
                                    );
                                }
                            }
                        } else {
                            // Stream in <= 512 KiB chunks so the 1 MiB H2G bulk arena drains cleanly
                            // as the guest pops each fragment without ever deadlocking.
                            let chunk_len = (max_slice / 2).clamp(64 * 1024, 512 * 1024);
                            let total_chunks = reply_bytes.len().div_ceil(chunk_len);
                            let mut stream_err: Option<String> = None;
                            for (idx, chunk) in reply_bytes.chunks(chunk_len).enumerate() {
                                let is_last = idx + 1 == total_chunks;
                                let frag_flag = if is_last {
                                    0
                                } else {
                                    helios_shm::layout::FLAG_MORE_FRAGMENTS
                                };
                                match bulk_tx.write_blocking(chunk, Some(Duration::from_secs(5))) {
                                    Ok(bref) => {
                                        let ref_bytes = encode_bulk_ref(&bref);
                                        if let Err(e) = ch.comp_tx.push_blocking(
                                            hdr.opcode,
                                            reply_flags | FLAG_BULK_REF | frag_flag,
                                            hdr.seq_id,
                                            hdr.context_id,
                                            &ref_bytes,
                                            Some(Duration::from_secs(5)),
                                        ) {
                                            stream_err = Some(format!("comp_tx push failed: {e}"));
                                            break;
                                        }
                                    }
                                    Err(e) => {
                                        stream_err = Some(format!("{e}"));
                                        break;
                                    }
                                }
                            }
                            if let Some(e) = stream_err {
                                log::warn!(
                                    "SHM queue {qid} H2G chunked spillover failed ({} bytes): {e}",
                                    reply_bytes.len()
                                );
                                let err_bytes = encode_error(
                                    -1,
                                    HeliosErrorCode::InternalError,
                                    format!("H2G chunked bulk write failed: {e}"),
                                );
                                let _ = ch.comp_tx.push_blocking(
                                    hdr.opcode,
                                    FLAG_ERROR,
                                    hdr.seq_id,
                                    hdr.context_id,
                                    &err_bytes,
                                    Some(Duration::from_secs(2)),
                                );
                            }
                        }
                    } else {
                        let err_bytes = encode_error(
                        -1,
                        HeliosErrorCode::InternalError,
                        "reply exceeds inline ring capacity and no H2G bulk arena is configured",
                    );
                        let _ = ch.comp_tx.push_blocking(
                            hdr.opcode,
                            FLAG_ERROR,
                            hdr.seq_id,
                            hdr.context_id,
                            &err_bytes,
                            Some(Duration::from_secs(2)),
                        );
                    }
                } else {
                    diag.set_stage(qid, STAGE_REPLY_COMP_TX);
                    let _ = ch.comp_tx.push_blocking(
                        hdr.opcode,
                        reply_flags,
                        hdr.seq_id,
                        hdr.context_id,
                        &reply_bytes,
                        Some(Duration::from_secs(2)),
                    );
                }
            }

            diag.mark_end(
                qid,
                hdr.opcode,
                hdr.seq_id,
                hdr.flags,
                pkt_start_ns,
                reply_len_for_diag,
            );

            if session.shutdown_requested() {
                stop.store(true, Ordering::Release);
                break;
            }
        }
        last_packet_at = Some(Instant::now());
        if fatal_fault {
            break;
        }
    }
}

//! Synchronous and asynchronous SHM/stream RPC framing, chunking, and async event handling.

use super::*;

impl TransportClient {
    /// Dispatches a host-to-guest out-of-band `FLAG_ASYNC_EVENT` packet (C3 fix) and returns
    /// an optional `VramPressureAck` payload to send back to the host.
    pub(super) fn handle_async_event(&self, opcode: u16, body: &[u8]) -> Option<VramPressureAck> {
        match opcode {
            OP_EVT_DEVICE_LOST => {
                self.local_device_lost.store(true, Ordering::Release);
                log::error!("helios-vk-icd: host signaled OP_EVT_DEVICE_LOST");
                None
            }
            OP_EVT_ASYNC_ERROR => {
                if body.len() >= core::mem::size_of::<AsyncErrorEventPayload>() {
                    let ev: AsyncErrorEventPayload = bytemuck::pod_read_unaligned(
                        &body[..core::mem::size_of::<AsyncErrorEventPayload>()],
                    );
                    log::warn!(
                        "helios-vk-icd: async error vk_result={} op={:#06x} seq={} handle={:#x}",
                        ev.vk_result,
                        ev.opcode,
                        ev.cmd_seq,
                        ev.failed_handle
                    );
                    if ev.severity >= ASYNC_ERR_SEVERITY_DEVICE_LOST {
                        self.local_device_lost.store(true, Ordering::Release);
                    }
                }
                None
            }
            OP_EVT_VRAM_PRESSURE => {
                if body.len() >= core::mem::size_of::<VramPressureEvent>() {
                    let ev: VramPressureEvent = bytemuck::pod_read_unaligned(
                        &body[..core::mem::size_of::<VramPressureEvent>()],
                    );
                    self.stream_telemetry
                        .vram_used
                        .store(ev.vram_used_bytes, Ordering::Relaxed);
                    self.stream_telemetry
                        .vram_soft
                        .store(ev.vram_soft_limit_bytes, Ordering::Relaxed);
                    self.stream_telemetry
                        .vram_hard
                        .store(ev.vram_hard_limit_bytes, Ordering::Relaxed);
                    self.stream_telemetry
                        .vram_pressure
                        .store(ev.level, Ordering::Relaxed);
                    self.stream_telemetry
                        .has_vram
                        .store(true, Ordering::Release);
                    log::debug!(
                        "helios-vk-icd: VRAM pressure event seq={} level={} used={} soft={}",
                        ev.pressure_seq,
                        ev.level,
                        ev.vram_used_bytes,
                        ev.vram_soft_limit_bytes
                    );
                    return Some(VramPressureAck {
                        pressure_seq: ev.pressure_seq,
                        reclaimed_bytes: 0,
                    });
                }
                None
            }
            OP_EVT_PRESENT_COMPLETE => {
                if body.len() >= core::mem::size_of::<PresentCompleteEvent>() {
                    let ev: PresentCompleteEvent = bytemuck::pod_read_unaligned(
                        &body[..core::mem::size_of::<PresentCompleteEvent>()],
                    );
                    self.stream_telemetry
                        .present_id
                        .store(ev.present_id, Ordering::Relaxed);
                    self.stream_telemetry
                        .present_ts_ns
                        .store(ev.encode_complete_ns, Ordering::Relaxed);
                    self.stream_telemetry
                        .encoder_depth
                        .store(ev.encoder_queue_depth, Ordering::Relaxed);
                    self.stream_telemetry
                        .target_refresh_mhz
                        .store(ev.target_refresh_mhz, Ordering::Relaxed);
                    self.stream_telemetry
                        .last_encode_us
                        .store(ev.last_encode_us, Ordering::Relaxed);
                    self.stream_telemetry
                        .pacing_flags
                        .store(ev.pacing_flags, Ordering::Relaxed);
                    self.stream_telemetry
                        .phase_offset_ns
                        .store(ev.pacing_phase_offset_ns, Ordering::Relaxed);
                    self.stream_telemetry
                        .has_present
                        .store(true, Ordering::Release);
                }
                None
            }
            _ => None,
        }
    }

    /// Enqueues a Class B fire-and-forget command on the specified queue (0 round-trips!).
    /// Returns `(queue_id, seq_id)` for causal dependency & quarantine tracking.
    pub fn send_async_on_queue(
        &self,
        queue_id: u16,
        opcode: u16,
        flags: u16,
        context_id: u64,
        payload: &[u8],
    ) -> Result<(u16, u64), TransportError> {
        match &self.backend {
            TransportBackend::Shm(shm) => {
                if self.is_device_lost() {
                    return Err(TransportError::DeviceLost);
                }
                let idx = (queue_id as usize) % shm.queues.len();
                let fg = flight_recorder::InFlightGuard::enter(
                    flight_recorder::KIND_SHM,
                    flight_recorder::STAGE_LOCK,
                    idx as u16,
                    opcode,
                    0,
                    payload.len() as u64,
                );
                let mut ch = shm.queues[idx].lock();
                let seq = ch.cmd_tx.alloc_seq();
                fg.set_seq(seq);
                fg.set_stage(flight_recorder::STAGE_SEND);
                push_shm_packet(
                    &shm.session,
                    &self.local_device_lost,
                    &mut ch,
                    opcode,
                    flags,
                    seq,
                    context_id,
                    payload,
                )?;
                shm.last_sent_seq[idx].fetch_max(seq, Ordering::Release);
                Ok((idx as u16, seq))
            }
            TransportBackend::Stream(st) => {
                self.stream_send_async(st, opcode, flags, context_id, payload)
            }
        }
    }

    /// Enqueues a batch of Class B fire-and-forget packets on `queue_id`.
    ///
    /// On `StreamTransport`, compresses all eligible payloads **outside** `st.stream.lock()` and
    /// writes the entire batch under a single mutex acquisition without intermediate flushes,
    /// returning `(last_queue, last_seq, total_wire_bytes, lock_wait_ns)`.
    pub fn send_async_batch_on_queue(
        &self,
        queue_id: u16,
        packets: &[(u16, u16, u64, &[u8])],
    ) -> Result<(u16, u64, usize, u64), TransportError> {
        if packets.is_empty() {
            return Ok((queue_id, 0, 0, 0));
        }
        match &self.backend {
            TransportBackend::Shm(_) => {
                let mut last = (queue_id, 0u64);
                let mut total_bytes = 0usize;
                for &(opcode, flags, context_id, payload) in packets {
                    last =
                        self.send_async_on_queue(queue_id, opcode, flags, context_id, payload)?;
                    total_bytes += payload.len();
                }
                Ok((last.0, last.1, total_bytes, 0))
            }
            TransportBackend::Stream(st) => self.stream_send_async_batch(st, packets),
        }
    }

    /// Convenience fire-and-forget send on the calling thread's striped queue.
    pub fn send_async(
        &self,
        opcode: u16,
        flags: u16,
        context_id: u64,
        payload: &[u8],
    ) -> Result<(u16, u64), TransportError> {
        let q = self.select_thread_queue();
        self.send_async_on_queue(q, opcode, flags, context_id, payload)
    }

    /// Executes a Class C synchronous round-trip (`FLAG_SYNC_REPLY`) on `queue_id` with the default
    /// 10-second timeout.
    pub fn call_sync_on_queue(
        &self,
        queue_id: u16,
        opcode: u16,
        extra_flags: u16,
        context_id: u64,
        payload: &[u8],
    ) -> Result<(HeliosPacketHeader, Vec<u8>), TransportError> {
        self.call_sync_on_queue_with_timeout(
            queue_id,
            opcode,
            extra_flags,
            context_id,
            payload,
            Some(DEFAULT_SYNC_TIMEOUT),
        )
    }

    /// Executes a Class C synchronous round-trip (`FLAG_SYNC_REPLY`) on `queue_id` with an explicit
    /// timeout (`None` = infinite wait with periodic host heartbeat / device-lost checks so long
    /// GPU waits like `vkWaitForFences(u64::MAX)` or `vkDeviceWaitIdle` never falsely time out!).
    pub fn call_sync_on_queue_with_timeout(
        &self,
        queue_id: u16,
        opcode: u16,
        extra_flags: u16,
        context_id: u64,
        payload: &[u8],
        timeout: Option<Duration>,
    ) -> Result<(HeliosPacketHeader, Vec<u8>), TransportError> {
        let flags = extra_flags | FLAG_SYNC_REPLY;
        match &self.backend {
            TransportBackend::Shm(shm) => {
                if self.is_device_lost() {
                    return Err(TransportError::DeviceLost);
                }
                let idx = (queue_id as usize) % shm.queues.len();
                let fg = flight_recorder::InFlightGuard::enter(
                    flight_recorder::KIND_SHM,
                    flight_recorder::STAGE_LOCK,
                    idx as u16,
                    opcode,
                    0,
                    payload.len() as u64,
                );
                let mut ch = shm.queues[idx].lock();
                let seq = ch.cmd_tx.alloc_seq();
                fg.set_seq(seq);
                fg.set_stage(flight_recorder::STAGE_SEND);
                push_shm_packet(
                    &shm.session,
                    &self.local_device_lost,
                    &mut ch,
                    opcode,
                    flags,
                    seq,
                    context_id,
                    payload,
                )?;
                shm.last_sent_seq[idx].fetch_max(seq, Ordering::Release);
                fg.set_stage(flight_recorder::STAGE_WAIT_REPLY);

                let deadline = timeout.and_then(|t| std::time::Instant::now().checked_add(t));
                let mut last_hb = shm
                    .session
                    .status_block()
                    .host_heartbeat_ns()
                    .load(Ordering::Acquire);
                let mut hb_stale_since = std::time::Instant::now();
                let mut raw = Vec::new();
                let mut assembled: Vec<u8> = Vec::new();
                loop {
                    if self.is_device_lost() {
                        return Err(TransportError::DeviceLost);
                    }
                    let poll_slice = match deadline {
                        Some(dl) => {
                            let rem = dl.saturating_duration_since(std::time::Instant::now());
                            if rem.is_zero() {
                                return Err(TransportError::Timeout);
                            }
                            rem.min(Duration::from_millis(25))
                        }
                        None => Duration::from_millis(25),
                    };
                    let maybe_hdr = ch
                        .comp_rx
                        .pop_blocking(&mut raw, Some(poll_slice))
                        .map_err(TransportError::ShmFault)?;
                    let Some(hdr) = maybe_hdr else {
                        if self.is_device_lost() {
                            return Err(TransportError::DeviceLost);
                        }
                        if let Some(dl) = deadline {
                            if std::time::Instant::now() >= dl {
                                return Err(TransportError::Timeout);
                            }
                        } else {
                            // For infinite waits, verify host heartbeat is still ticking (when active).
                            let cur_hb = shm
                                .session
                                .status_block()
                                .host_heartbeat_ns()
                                .load(Ordering::Acquire);
                            if cur_hb != last_hb {
                                last_hb = cur_hb;
                                hb_stale_since = std::time::Instant::now();
                            } else if last_hb != 0
                                && hb_stale_since.elapsed() > Duration::from_secs(15)
                            {
                                self.local_device_lost.store(true, Ordering::Release);
                                return Err(TransportError::Timeout);
                            }
                        }
                        continue;
                    };
                    let body = extract_shm_reply_body(&mut ch, &hdr, &raw)?;
                    // C3 fix: out-of-band async events carry `FLAG_ASYNC_EVENT` or `seq_id == 0`.
                    if (hdr.flags & FLAG_ASYNC_EVENT) != 0 || hdr.seq_id == 0 {
                        if let Some(ack) = self.handle_async_event(hdr.opcode, &body) {
                            let ack_seq = ch.cmd_tx.alloc_seq();
                            let _ = push_shm_packet(
                                &shm.session,
                                &self.local_device_lost,
                                &mut ch,
                                OP_EVT_VRAM_PRESSURE_ACK,
                                0,
                                ack_seq,
                                hdr.context_id,
                                bytemuck::bytes_of(&ack),
                            );
                        }
                        continue;
                    }
                    if hdr.seq_id != seq {
                        continue;
                    }
                    if (hdr.flags & FLAG_ERROR) != 0 {
                        return Err(TransportError::HostError {
                            opcode: hdr.opcode,
                            flags: hdr.flags,
                            payload: body,
                        });
                    }
                    // Multi-chunk H2G reassembly (`FLAG_MORE_FRAGMENTS`): accumulate chunks until final packet.
                    if (hdr.flags & helios_shm::layout::FLAG_MORE_FRAGMENTS) != 0 {
                        assembled.extend_from_slice(&body);
                        continue;
                    }
                    let final_body = if assembled.is_empty() {
                        body
                    } else {
                        assembled.extend_from_slice(&body);
                        assembled
                    };
                    return Ok((hdr, final_body));
                }
            }
            TransportBackend::Stream(st) => {
                self.stream_call_sync(st, opcode, flags, context_id, payload, timeout)
            }
        }
    }

    /// Executes a pipelined batch of Class C synchronous RPCs on `queue_id`.
    ///
    /// On `StreamTransport`, all requests are written under a single `st.stream.lock()` and
    /// flushed ONCE, then all replies are read in exact FIFO order — collapsing `N` sequential
    /// `AF_VSOCK` RTTs (e.g. `HostShadow` GPU readbacks) into 1 atomic round-trip!
    pub fn call_sync_batch_on_queue(
        &self,
        queue_id: u16,
        requests: &[(u16, u16, u64, &[u8])],
    ) -> Result<SyncBatchResult, TransportError> {
        if requests.is_empty() {
            return Ok(SyncBatchResult {
                replies: Vec::new(),
                lock_wait_ns: 0,
            });
        }
        match &self.backend {
            TransportBackend::Shm(_) => {
                let mut replies = Vec::with_capacity(requests.len());
                for &(opcode, extra_flags, context_id, payload) in requests {
                    replies.push(self.call_sync_on_queue(
                        queue_id,
                        opcode,
                        extra_flags,
                        context_id,
                        payload,
                    )?);
                }
                Ok(SyncBatchResult {
                    replies,
                    lock_wait_ns: 0,
                })
            }
            TransportBackend::Stream(st) => self.stream_call_sync_batch(st, requests),
        }
    }

    pub fn call_sync(
        &self,
        opcode: u16,
        extra_flags: u16,
        context_id: u64,
        payload: &[u8],
    ) -> Result<(HeliosPacketHeader, Vec<u8>), TransportError> {
        let q = self.select_thread_queue();
        self.call_sync_on_queue(q, opcode, extra_flags, context_id, payload)
    }
}

fn push_ring_checked(
    session: &ShmGuestSession,
    cmd_tx: &mut helios_shm::ring::RingProducer,
    opcode: u16,
    flags: u16,
    seq: u64,
    context_id: u64,
    payload: &[u8],
) -> Result<(), TransportError> {
    let deadline = std::time::Instant::now() + DEFAULT_SYNC_TIMEOUT;
    loop {
        if session.is_host_session_stale() {
            return Err(TransportError::DeviceLost);
        }
        let rem = deadline.saturating_duration_since(std::time::Instant::now());
        if rem.is_zero() {
            return Err(TransportError::Timeout);
        }
        match cmd_tx.push_blocking(
            opcode,
            flags,
            seq,
            context_id,
            payload,
            Some(rem.min(Duration::from_millis(25))),
        ) {
            Ok(()) => return Ok(()),
            Err(ShmError::Timeout) => continue,
            Err(e) => return Err(TransportError::Shm(e)),
        }
    }
}

fn write_bulk_checked(
    session: &ShmGuestSession,
    bulk_tx: &mut helios_shm::arena::BulkArenaProducer,
    payload: &[u8],
) -> Result<helios_shm::layout::BulkArenaRef, TransportError> {
    let deadline = std::time::Instant::now() + DEFAULT_SYNC_TIMEOUT;
    loop {
        if session.is_host_session_stale() {
            return Err(TransportError::DeviceLost);
        }
        let rem = deadline.saturating_duration_since(std::time::Instant::now());
        if rem.is_zero() {
            return Err(TransportError::Timeout);
        }
        match bulk_tx.write_blocking(payload, Some(rem.min(Duration::from_millis(25)))) {
            Ok(r) => return Ok(r),
            Err(ShmError::Timeout) => continue,
            Err(e) => return Err(TransportError::Shm(e)),
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn push_shm_packet(
    session: &ShmGuestSession,
    local_device_lost: &AtomicBool,
    ch: &mut GuestQueueChannel,
    opcode: u16,
    flags: u16,
    seq: u64,
    context_id: u64,
    payload: &[u8],
) -> Result<(), TransportError> {
    if session.is_host_session_stale() {
        local_device_lost.store(true, Ordering::Release);
        return Err(TransportError::DeviceLost);
    }
    let max_inline = ch.cmd_tx.max_inline_packet_bytes() as usize;
    let aligned_total = helios_shm::align_up_8(HeliosPacketHeader::SIZE + payload.len());
    if aligned_total <= max_inline {
        return push_ring_checked(
            session,
            &mut ch.cmd_tx,
            opcode,
            flags,
            seq,
            context_id,
            payload,
        );
    }
    // Canonical C2 Bulk Arena spillover: ring payload is strictly the 16-byte `BulkArenaRef`.
    // When a single G2H packet exceeds `bulk_tx.max_slice_len()` (e.g. >1 MiB Vulkan command
    // streams or large SPIR-V shaders / pipeline caches), stream it symmetrically using
    // `FLAG_MORE_FRAGMENTS` chunks on the same `seq` so it NEVER fails with `PacketTooLarge`!
    let Some(bulk_tx) = ch.bulk_tx.as_mut() else {
        return Err(TransportError::Shm(ShmError::PacketTooLarge {
            size: aligned_total as u64,
            max: max_inline as u64,
        }));
    };
    let max_slice = (bulk_tx.max_slice_len() as usize).max(4096);
    if payload.len() <= max_slice {
        let bulk_ref = write_bulk_checked(session, bulk_tx, payload)?;
        let ref_bytes = encode_bulk_ref(&bulk_ref);
        if let Err(e) = push_ring_checked(
            session,
            &mut ch.cmd_tx,
            opcode,
            flags | FLAG_BULK_REF,
            seq,
            context_id,
            &ref_bytes,
        ) {
            // `g2h` bulk arena head already advanced for `bulk_ref`; poison the transport as
            // DeviceLost so no future packet can desynchronize bulk arena consumer cursors.
            local_device_lost.store(true, Ordering::Release);
            return Err(e);
        }
        return Ok(());
    }
    let chunk_size = (max_slice / 2).clamp(4096, 512 * 1024);
    let mut off = 0usize;
    let mut committed_any = false;
    while off < payload.len() {
        let end = (off + chunk_size).min(payload.len());
        let is_last = end == payload.len();
        let bulk_ref = match write_bulk_checked(session, bulk_tx, &payload[off..end]) {
            Ok(r) => r,
            Err(e) => {
                if committed_any {
                    // Earlier fragments were already committed to `g2h` bulk arena + cmd ring.
                    local_device_lost.store(true, Ordering::Release);
                }
                return Err(e);
            }
        };
        committed_any = true;
        let ref_bytes = encode_bulk_ref(&bulk_ref);
        let chunk_flags = if is_last {
            flags | FLAG_BULK_REF
        } else {
            (flags & !FLAG_SYNC_REPLY) | FLAG_BULK_REF | helios_shm::layout::FLAG_MORE_FRAGMENTS
        };
        if let Err(e) = push_ring_checked(
            session,
            &mut ch.cmd_tx,
            opcode,
            chunk_flags,
            seq,
            context_id,
            &ref_bytes,
        ) {
            // `g2h` bulk arena head already advanced; poison transport immediately.
            local_device_lost.store(true, Ordering::Release);
            return Err(e);
        }
        off = end;
    }
    Ok(())
}

fn extract_shm_reply_body(
    ch: &mut GuestQueueChannel,
    hdr: &HeliosPacketHeader,
    raw: &[u8],
) -> Result<Vec<u8>, TransportError> {
    let body_slice = raw.get(HeliosPacketHeader::SIZE..).unwrap_or(&[]);
    if (hdr.flags & FLAG_BULK_REF) != 0 {
        let bulk_ref = decode_bulk_ref(body_slice)
            .map_err(|_| TransportError::ShmFault(helios_shm::ShmFault::MalformedPacket))?;
        let Some(bulk_rx) = ch.bulk_rx.as_mut() else {
            return Err(TransportError::ShmFault(
                helios_shm::ShmFault::MalformedPacket,
            ));
        };
        let mut out = Vec::new();
        bulk_rx
            .read_copy_out(&bulk_ref, &mut out)
            .map_err(TransportError::ShmFault)?;
        Ok(out)
    } else {
        Ok(body_slice.to_vec())
    }
}

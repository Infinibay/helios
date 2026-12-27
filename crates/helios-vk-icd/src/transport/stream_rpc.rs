//! Stream-transport (`AF_VSOCK` / `TCP + TLS 1.3`) RPC framing with transparent
//! `FLAG_COMPRESSED` LZ4-block compression, single-lock async batching, and pipelined sync batches.

use super::*;
use helios_proto::vulkan::{
    compress_stream_payload, decompress_stream_payload, STREAM_COMPRESS_MIN_BYTES,
};
use helios_shm::layout::FLAG_COMPRESSED;

pub(super) enum StreamWirePayload<'a> {
    Raw(&'a [u8]),
    Compressed(Vec<u8>),
}

impl<'a> StreamWirePayload<'a> {
    #[inline]
    pub(super) fn as_slice(&self) -> &[u8] {
        match self {
            Self::Raw(s) => s,
            Self::Compressed(v) => v.as_slice(),
        }
    }
}

/// Attempts LZ4-block stream compression outside `st.stream.lock()` for eligible post-auth payloads.
#[inline]
pub(super) fn prepare_stream_payload<'a>(
    opcode: u16,
    flags: u16,
    payload: &'a [u8],
) -> (u16, StreamWirePayload<'a>) {
    if opcode != OP_CTRL_AUTH_HELLO
        && (flags & FLAG_COMPRESSED) == 0
        && payload.len() >= STREAM_COMPRESS_MIN_BYTES
    {
        if let Some(comp) = compress_stream_payload(payload) {
            return (flags | FLAG_COMPRESSED, StreamWirePayload::Compressed(comp));
        }
    }
    (flags, StreamWirePayload::Raw(payload))
}

#[inline]
fn decode_stream_reply_body(
    hdr: &mut HeliosPacketHeader,
    body: Vec<u8>,
) -> Result<Vec<u8>, TransportError> {
    if (hdr.flags & FLAG_COMPRESSED) != 0 {
        let mut decomp = Vec::new();
        decompress_stream_payload(&body, DEFAULT_POST_AUTH_LIMIT as usize, &mut decomp)?;
        hdr.flags &= !FLAG_COMPRESSED;
        Ok(decomp)
    } else {
        Ok(body)
    }
}

impl TransportClient {
    /// Reads stream packets from `io` until a reply matching `expected_seq` arrives,
    /// dispatching any out-of-band `FLAG_ASYNC_EVENT` packets along the way.
    fn read_stream_reply_for_seq(
        &self,
        st: &StreamTransport,
        io: &mut buffered::BufferedStream<StreamIo>,
        expected_seq: u64,
        scratch: &mut Vec<u8>,
    ) -> Result<(HeliosPacketHeader, Vec<u8>), TransportError> {
        loop {
            let mut hdr = match read_stream_packet(io, DEFAULT_POST_AUTH_LIMIT, false, scratch) {
                Ok(h) => h,
                Err(helios_proto::stream::StreamReadError::Io(ioe)) => {
                    crate::helios_profile_log(format_args!(
                        "[HELIOS_STREAM] read_stream_reply_for_seq(expected_seq={expected_seq}) IO err: {ioe}"
                    ));
                    st.broken.store(true, Ordering::Release);
                    self.local_device_lost.store(true, Ordering::Release);
                    return Err(TransportError::Io(ioe));
                }
                Err(helios_proto::stream::StreamReadError::Proto(pe)) => {
                    crate::helios_profile_log(format_args!(
                        "[HELIOS_STREAM] read_stream_reply_for_seq(expected_seq={expected_seq}) Proto err: {pe}"
                    ));
                    st.broken.store(true, Ordering::Release);
                    self.local_device_lost.store(true, Ordering::Release);
                    return Err(TransportError::Proto(pe));
                }
            };
            if (hdr.flags & FLAG_ASYNC_EVENT) != 0 || hdr.seq_id == 0 {
                if let Some(ack) = self.handle_async_event(hdr.opcode, scratch) {
                    let ack_seq = st.next_seq.fetch_add(1, Ordering::Relaxed);
                    let _ = write_stream_packet(
                        io,
                        OP_EVT_VRAM_PRESSURE_ACK,
                        0,
                        ack_seq,
                        hdr.context_id,
                        bytemuck::bytes_of(&ack),
                        false,
                    )
                    .and_then(|()| io.flush());
                }
                continue;
            }
            if hdr.seq_id != expected_seq {
                continue;
            }
            let raw_body = std::mem::take(scratch);
            let final_body = match decode_stream_reply_body(&mut hdr, raw_body) {
                Ok(b) => b,
                Err(e) => {
                    crate::helios_profile_log(format_args!(
                        "[HELIOS_STREAM] decode_stream_reply_body(op={:#06x}, seq={expected_seq}) err: {e}",
                        hdr.opcode
                    ));
                    st.broken.store(true, Ordering::Release);
                    self.local_device_lost.store(true, Ordering::Release);
                    return Err(e);
                }
            };
            return Ok((hdr, final_body));
        }
    }

    pub(super) fn stream_send_async(
        &self,
        st: &StreamTransport,
        opcode: u16,
        flags: u16,
        context_id: u64,
        payload: &[u8],
    ) -> Result<(u16, u64), TransportError> {
        if st.broken.load(Ordering::Acquire) {
            return Err(TransportError::Io(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "stream transport disconnected",
            )));
        }
        let (wire_flags, wire_payload) = prepare_stream_payload(opcode, flags, payload);
        let seq = st.next_seq.fetch_add(1, Ordering::Relaxed);
        let fg = flight_recorder::InFlightGuard::enter(
            flight_recorder::KIND_STREAM,
            flight_recorder::STAGE_LOCK,
            0,
            opcode,
            seq,
            wire_payload.as_slice().len() as u64,
        );
        let mut io = st.stream.lock();
        fg.set_stage(flight_recorder::STAGE_SEND);
        let write_res = write_stream_packet(
            &mut *io,
            opcode,
            wire_flags,
            seq,
            context_id,
            wire_payload.as_slice(),
            false,
        )
        .and_then(|()| {
            if buffered::should_flush_async_stream_opcode(opcode, flags) {
                io.flush()
            } else {
                Ok(())
            }
        });
        if let Err(e) = write_res {
            crate::helios_profile_log(format_args!(
                "[HELIOS_STREAM] stream_send_async(op={opcode:#06x}, seq={seq}, len={}, wire_len={}) write err: {e}",
                payload.len(),
                wire_payload.as_slice().len()
            ));
            st.broken.store(true, Ordering::Release);
            self.local_device_lost.store(true, Ordering::Release);
            return Err(TransportError::Io(e));
        }
        Ok((0, seq))
    }

    pub(super) fn stream_send_async_batch(
        &self,
        st: &StreamTransport,
        packets: &[(u16, u16, u64, &[u8])],
    ) -> Result<(u16, u64, usize, u64), TransportError> {
        if st.broken.load(Ordering::Acquire) {
            return Err(TransportError::Io(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "stream transport disconnected",
            )));
        }
        let mut prepared = Vec::with_capacity(packets.len());
        let mut total_wire_bytes = 0usize;
        let mut needs_flush = false;
        for &(opcode, flags, context_id, payload) in packets {
            let (wire_flags, wire_payload) = prepare_stream_payload(opcode, flags, payload);
            total_wire_bytes += wire_payload.as_slice().len();
            needs_flush |= buffered::should_flush_async_stream_opcode(opcode, flags);
            prepared.push((opcode, wire_flags, context_id, wire_payload));
        }
        let t_lock = std::time::Instant::now();
        let first_op = prepared.first().map_or(0, |p| p.0);
        let fg = flight_recorder::InFlightGuard::enter(
            flight_recorder::KIND_STREAM,
            flight_recorder::STAGE_LOCK,
            0,
            first_op,
            0,
            total_wire_bytes as u64,
        );
        let mut io = st.stream.lock();
        fg.set_stage(flight_recorder::STAGE_SEND);
        let lock_wait_ns = t_lock.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        let mut last_seq = 0u64;
        let mut write_res = Ok(());
        for (opcode, wire_flags, context_id, wire_payload) in &prepared {
            let seq = st.next_seq.fetch_add(1, Ordering::Relaxed);
            last_seq = seq;
            if let Err(e) = write_stream_packet(
                &mut *io,
                *opcode,
                *wire_flags,
                seq,
                *context_id,
                wire_payload.as_slice(),
                false,
            ) {
                write_res = Err(e);
                break;
            }
        }
        if write_res.is_ok() && needs_flush {
            write_res = io.flush();
        }
        if let Err(e) = write_res {
            crate::helios_profile_log(format_args!(
                "[HELIOS_STREAM] stream_send_async_batch(count={}, last_seq={last_seq}, total_wire={total_wire_bytes}) write err: {e}",
                prepared.len()
            ));
            st.broken.store(true, Ordering::Release);
            self.local_device_lost.store(true, Ordering::Release);
            return Err(TransportError::Io(e));
        }
        Ok((0, last_seq, total_wire_bytes, lock_wait_ns))
    }

    pub(super) fn stream_call_sync(
        &self,
        st: &StreamTransport,
        opcode: u16,
        flags: u16,
        context_id: u64,
        payload: &[u8],
        timeout: Option<Duration>,
    ) -> Result<(HeliosPacketHeader, Vec<u8>), TransportError> {
        if st.broken.load(Ordering::Acquire) {
            return Err(TransportError::Io(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "stream transport disconnected",
            )));
        }
        let (wire_flags, wire_payload) = prepare_stream_payload(opcode, flags, payload);
        let seq = st.next_seq.fetch_add(1, Ordering::Relaxed);
        let fg = flight_recorder::InFlightGuard::enter(
            flight_recorder::KIND_STREAM,
            flight_recorder::STAGE_LOCK,
            0,
            opcode,
            seq,
            wire_payload.as_slice().len() as u64,
        );
        let mut io = st.stream.lock();
        fg.set_stage(flight_recorder::STAGE_SEND);
        io.set_read_timeout_cached(timeout);
        let write_res = write_stream_packet(
            &mut *io,
            opcode,
            wire_flags,
            seq,
            context_id,
            wire_payload.as_slice(),
            false,
        )
        .and_then(|()| io.flush());
        if let Err(e) = write_res {
            crate::helios_profile_log(format_args!(
                "[HELIOS_STREAM] stream_call_sync(op={opcode:#06x}, seq={seq}, len={}, wire_len={}) write err: {e}",
                payload.len(),
                wire_payload.as_slice().len()
            ));
            st.broken.store(true, Ordering::Release);
            self.local_device_lost.store(true, Ordering::Release);
            return Err(TransportError::Io(e));
        }
        fg.set_stage(flight_recorder::STAGE_WAIT_REPLY);
        let mut scratch = Vec::new();
        let (hdr, final_body) = self.read_stream_reply_for_seq(st, &mut io, seq, &mut scratch)?;
        if (hdr.flags & FLAG_ERROR) != 0 {
            return Err(TransportError::HostError {
                opcode: hdr.opcode,
                flags: hdr.flags,
                payload: final_body,
            });
        }
        Ok((hdr, final_body))
    }

    pub(super) fn stream_call_sync_batch(
        &self,
        st: &StreamTransport,
        requests: &[(u16, u16, u64, &[u8])],
    ) -> Result<SyncBatchResult, TransportError> {
        if st.broken.load(Ordering::Acquire) {
            return Err(TransportError::Io(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "stream transport disconnected",
            )));
        }
        let mut prepared = Vec::with_capacity(requests.len());
        for &(opcode, extra_flags, context_id, payload) in requests {
            let (wire_flags, wire_payload) =
                prepare_stream_payload(opcode, extra_flags | FLAG_SYNC_REPLY, payload);
            prepared.push((opcode, wire_flags, context_id, wire_payload));
        }
        let t_lock = std::time::Instant::now();
        let mut io = st.stream.lock();
        let lock_wait_ns = t_lock.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        io.set_read_timeout_cached(Some(DEFAULT_SYNC_TIMEOUT));
        let mut seqs = Vec::with_capacity(prepared.len());
        let mut write_res = Ok(());
        for (opcode, wire_flags, context_id, wire_payload) in &prepared {
            let seq = st.next_seq.fetch_add(1, Ordering::Relaxed);
            seqs.push(seq);
            if let Err(e) = write_stream_packet(
                &mut *io,
                *opcode,
                *wire_flags,
                seq,
                *context_id,
                wire_payload.as_slice(),
                false,
            ) {
                write_res = Err(e);
                break;
            }
        }
        if write_res.is_ok() {
            write_res = io.flush();
        }
        if let Err(e) = write_res {
            crate::helios_profile_log(format_args!(
                "[HELIOS_STREAM] stream_call_sync_batch(count={}) write err: {e}",
                prepared.len()
            ));
            st.broken.store(true, Ordering::Release);
            self.local_device_lost.store(true, Ordering::Release);
            return Err(TransportError::Io(e));
        }

        let mut replies = Vec::with_capacity(seqs.len());
        let mut first_host_err: Option<TransportError> = None;
        let mut scratch = Vec::new();
        for expected_seq in seqs {
            let (hdr, final_body) =
                self.read_stream_reply_for_seq(st, &mut io, expected_seq, &mut scratch)?;
            if (hdr.flags & FLAG_ERROR) != 0 {
                if first_host_err.is_none() {
                    first_host_err = Some(TransportError::HostError {
                        opcode: hdr.opcode,
                        flags: hdr.flags,
                        payload: final_body,
                    });
                }
            } else {
                replies.push((hdr, final_body));
            }
        }
        if let Some(err) = first_host_err {
            return Err(err);
        }
        Ok(SyncBatchResult {
            replies,
            lock_wait_ns,
        })
    }
}

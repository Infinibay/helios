//! Wire-compatible packet framing over `AF_VSOCK` (`:9455`) and `TCP + TLS 1.3` (`:9456`)
//! using the identical 32-byte `HeliosPacketHeader` (Spec 02 §8.1).

use crate::codec::ProtoError;
use crate::opcodes::OP_NOP_PAD;
use helios_shm::{crc32c, HeliosPacketHeader, FLAG_BULK_REF, PRE_AUTH_MAX_PACKET_LEN};
use std::io::{Read, Write};

/// Post-authentication stream packet cap (64 MiB — accommodates 4K 32bpp `ReadbackStream`
/// frames and large shader/pipeline uploads over `AF_VSOCK` / `TCP + TLS`).
pub const MAX_AUTH_STREAM_PACKET_LEN: u32 = 64 * 1024 * 1024;

/// Maximum payload size coalesced with the 32-byte header on the stack into a single `write_all`.
const STACK_COALESCE_MAX_PAYLOAD: usize = 4096;

/// Writes one framed packet (`32-byte HeliosPacketHeader` + `payload`) to a stream.
/// Rejects `OP_NOP_PAD`, `FLAG_BULK_REF`, and payloads exceeding `MAX_AUTH_STREAM_PACKET_LEN` (64 MiB).
pub fn write_stream_packet<W: Write>(
    writer: &mut W,
    opcode: u16,
    flags: u16,
    seq_id: u64,
    context_id: u64,
    payload: &[u8],
    enable_crc: bool,
) -> std::io::Result<()> {
    if opcode == OP_NOP_PAD {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "OP_NOP_PAD is forbidden on stream transports",
        ));
    }
    if (flags & FLAG_BULK_REF) != 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "FLAG_BULK_REF is forbidden on stream transports",
        ));
    }
    let total = 32usize.saturating_add(payload.len());
    if total > MAX_AUTH_STREAM_PACKET_LEN as usize {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "stream packet {total} exceeds MAX_AUTH_STREAM_PACKET_LEN ({MAX_AUTH_STREAM_PACKET_LEN})"
            ),
        ));
    }
    let crc = if enable_crc { crc32c(payload) } else { 0 };
    let hdr = HeliosPacketHeader::new_stream(
        opcode,
        flags,
        seq_id,
        context_id,
        payload.len() as u32,
        crc,
    );
    let hdr_bytes = hdr.to_le_bytes();
    if payload.is_empty() {
        writer.write_all(&hdr_bytes)?;
    } else if payload.len() <= STACK_COALESCE_MAX_PAYLOAD {
        let mut stack = [0u8; 32 + STACK_COALESCE_MAX_PAYLOAD];
        stack[..32].copy_from_slice(&hdr_bytes);
        stack[32..total].copy_from_slice(payload);
        writer.write_all(&stack[..total])?;
    } else {
        writer.write_all(&hdr_bytes)?;
        writer.write_all(payload)?;
    }
    Ok(())
}

/// Reads and validates one framed packet from a stream (`AF_VSOCK` / `TCP + TLS`).
/// Pass `max_packet_len = PRE_AUTH_MAX_PACKET_LEN` (`16 KiB`) before authentication, and
/// `DEFAULT_POST_AUTH_LIMIT` (`64 MiB`) after authentication.
pub fn read_stream_packet<R: Read>(
    reader: &mut R,
    max_packet_len: u32,
    enforce_crc: bool,
    out_payload: &mut Vec<u8>,
) -> Result<HeliosPacketHeader, StreamReadError> {
    let mut hdr_bytes = [0u8; 32];
    reader.read_exact(&mut hdr_bytes)?;
    let hdr = HeliosPacketHeader::from_le_bytes(&hdr_bytes);

    if hdr.opcode == OP_NOP_PAD {
        return Err(StreamReadError::Proto(ProtoError::StreamFraming(
            "OP_NOP_PAD received on stream transport".into(),
        )));
    }
    if (hdr.flags & FLAG_BULK_REF) != 0 {
        return Err(StreamReadError::Proto(ProtoError::StreamFraming(
            "FLAG_BULK_REF received on stream transport".into(),
        )));
    }
    let cap = max_packet_len.min(MAX_AUTH_STREAM_PACKET_LEN);
    let expected_total = 32u64 + hdr.payload_len as u64;
    if expected_total != hdr.total_len as u64 || expected_total > cap as u64 {
        return Err(StreamReadError::Proto(ProtoError::StreamFraming(format!(
            "invalid stream packet length total={} payload={} cap={cap}",
            hdr.total_len, hdr.payload_len
        ))));
    }

    out_payload.clear();
    out_payload.resize(hdr.payload_len as usize, 0);
    if !out_payload.is_empty() {
        reader.read_exact(out_payload)?;
    }

    if hdr.crc32c != 0 || enforce_crc {
        let actual = crc32c(out_payload);
        if actual != hdr.crc32c {
            return Err(StreamReadError::Proto(ProtoError::StreamFraming(format!(
                "CRC32C mismatch: expected {:#010x}, actual {actual:#010x}",
                hdr.crc32c
            ))));
        }
    }
    Ok(hdr)
}

#[derive(Debug, thiserror::Error)]
pub enum StreamReadError {
    #[error("stream I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("protocol framing error: {0}")]
    Proto(#[from] ProtoError),
}

pub const DEFAULT_PRE_AUTH_LIMIT: u32 = PRE_AUTH_MAX_PACKET_LEN;
pub const DEFAULT_POST_AUTH_LIMIT: u32 = MAX_AUTH_STREAM_PACKET_LEN;

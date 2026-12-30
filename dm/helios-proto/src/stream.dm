# Helios Protocol — Framed TCP/Vsock Stream Packet Codec (32B Header + CRC32C)
# Owns:    encode_stream_packet, decode_stream_packet_view, pre-auth/post-auth caps
# Flow:    guest ICD TCP fallback <-> helios-host stream runner
# Failure: rejects oversized packets, OP_NOP_PAD, FLAG_BULK_REF, and CRC32C mismatches
# Debug:   HELIOS_DEBUG=rpc (verified by tests/codec_stream_test.dm)

module HeliosProtoStream

import std.core.checksum as checksum
import std.core.endian as endian
import helios_shm.layout as shm_layout
import opcodes as opcodes
import codec as codec

# ============================================================================
# Stream Framing Limits
# ============================================================================

pub const DEFAULT_PRE_AUTH_LIMIT: UInt32 = 16_384_u32
pub const DEFAULT_POST_AUTH_LIMIT: UInt32 = 67_108_864_u32

const PKT_OFF_OPCODE: Int64       = 4
const PKT_OFF_FLAGS: Int64        = 6
const PKT_OFF_SEQ_ID: Int64       = 8
const PKT_OFF_CONTEXT_ID: Int64   = 16
const PKT_OFF_PAYLOAD_LEN: Int64  = 24
const PKT_OFF_CRC32C: Int64       = 28
const PKT_UOFF_OPCODE: UInt64     = 4_u64
const PKT_UOFF_FLAGS: UInt64      = 6_u64
const PKT_UOFF_SEQ_ID: UInt64     = 8_u64
const PKT_UOFF_CONTEXT_ID: UInt64 = 16_u64
const PKT_UOFF_PAYLOAD_LEN: UInt64 = 24_u64
const PKT_UOFF_CRC32C: UInt64     = 28_u64

# ============================================================================
# Formally Verified Stream Packet Framing Theorems
# ============================================================================

pub verified total def stream_encode_allowed?(opcode: UInt16, flags: UInt16, payload_len: UInt64) -> res: Bool
  ensures res == (opcode != 0_u16 && (flags & 2_u16) == 0_u16 && payload_len <= 67108832)

  opcode != 0_u16 && (flags & 2_u16) == 0_u16 && payload_len <= 67108832_u64
end

pub verified total def stream_wire_frame_len(payload_len: UInt64) -> res: UInt64
  requires payload_len <= 67108832
  ensures  res == 32 + payload_len
  ensures  res >= 32 && res <= 67108864

  32_u64 + payload_len
end

pub verified total def stream_slice_in_bounds?(wire_len: UInt64, offset: UInt64, total_len: UInt64) -> res: Bool
  ensures res == (total_len >= 32 && offset <= wire_len && total_len <= wire_len - offset)

  total_len >= 32_u64 && offset <= wire_len && total_len <= wire_len - offset
end

# ============================================================================
# Zero-Copy Decoded Stream Frame View (`view struct StreamFrameView`)
# ============================================================================

pub view struct StreamFrameView
  total_len: UInt32
  opcode: UInt16
  flags: UInt16
  seq_id: UInt64
  context_id: UInt64
  payload_len: UInt32
  crc32c: UInt32
  payload: Bytes
end

impl StreamFrameView
  pub def header -> shm_layout.HeliosPacketHeader
    shm_layout.HeliosPacketHeader.new(
      total_len: @total_len,
      opcode: @opcode,
      flags: @flags,
      seq_id: @seq_id,
      context_id: @context_id,
      payload_len: @payload_len,
      crc32c: @crc32c
    )
  end
end

pub view struct StreamStepView
  total_len: UInt32
  opcode: UInt16
  flags: UInt16
  seq_id: UInt64
  context_id: UInt64
  payload_len: UInt32
  crc32c: UInt32
  payload: Bytes
  next_offset: Size
end

impl StreamStepView
  pub def header -> shm_layout.HeliosPacketHeader
    shm_layout.HeliosPacketHeader.new(
      total_len: @total_len,
      opcode: @opcode,
      flags: @flags,
      seq_id: @seq_id,
      context_id: @context_id,
      payload_len: @payload_len,
      crc32c: @crc32c
    )
  end
end

# ============================================================================
# Stream Packet Encoding & Zero-Copy Decoding
# ============================================================================

# Encodes one framed packet (`32-byte HeliosPacketHeader` + `payload`).
# Rejects `OP_NOP_PAD`, `FLAG_BULK_REF`, and packets exceeding `MAX_AUTH_STREAM_PACKET_LEN` (64 MiB).
pub def encode_stream_packet(
  opcode: UInt16,
  flags: UInt16,
  seq_id: UInt64,
  context_id: UInt64,
  payload: Bytes,
  enable_crc: Bool
) -> Result[Array[UInt8], codec.ProtoError]
  if opcode == opcodes.OP_NOP_PAD
    return Err(codec.ProtoError::StreamFraming(codec.FRAME_ERR_NOP_PAD))
  end
  if (flags & opcodes.FLAG_BULK_REF) != 0_u16
    return Err(codec.ProtoError::StreamFraming(codec.FRAME_ERR_BULK_REF))
  end
  plen = payload.size
  if !stream_encode_allowed?(opcode, flags, plen)
    return Err(codec.ProtoError::StreamFraming(codec.FRAME_ERR_LENGTH))
  end

  total = stream_wire_frame_len(plen)
  crc = if enable_crc then checksum.crc32c(payload) else 0_u32 end

  mut out = Array[UInt8].with_capacity(total)
  out.resize!(32_u64)
  dst_ptr = out.as_mut_ptr
  Mem.volatile_write_u32(dst_ptr, total.to_u32)
  Mem.volatile_write_u16(Ffi.ptr_add(dst_ptr, PKT_OFF_OPCODE), opcode)
  Mem.volatile_write_u16(Ffi.ptr_add(dst_ptr, PKT_OFF_FLAGS), flags)
  Mem.volatile_write_u64(Ffi.ptr_add(dst_ptr, PKT_OFF_SEQ_ID), seq_id)
  Mem.volatile_write_u64(Ffi.ptr_add(dst_ptr, PKT_OFF_CONTEXT_ID), context_id)
  Mem.volatile_write_u32(Ffi.ptr_add(dst_ptr, PKT_OFF_PAYLOAD_LEN), plen.to_u32)
  Mem.volatile_write_u32(Ffi.ptr_add(dst_ptr, PKT_OFF_CRC32C), crc)
  if plen > 0_u64
    out.extend_bytes!(payload)
  end
  Ok(out)
end

# Zero-copy decodes and validates one framed packet starting at `offset` in `wire`.
# Pass `max_packet_len = DEFAULT_PRE_AUTH_LIMIT` (16 KiB) before authentication and
# `DEFAULT_POST_AUTH_LIMIT` (64 MiB) after authentication.
pub def decode_stream_packet_at(
  wire: Bytes,
  offset: Size,
  max_packet_len: UInt32,
  enforce_crc: Bool
) -> Result[StreamStepView, codec.ProtoError]
  rem = codec.reader_remaining(wire.size, offset)
  if rem < 32_u64
    return Err(codec.ProtoError::UnexpectedEof(32_u64, rem))
  end

  total_len = endian.read_le_u32(wire, offset)
  opcode = endian.read_le_u16(wire, offset + PKT_UOFF_OPCODE)
  flags = endian.read_le_u16(wire, offset + PKT_UOFF_FLAGS)
  seq_id = endian.read_le_u64(wire, offset + PKT_UOFF_SEQ_ID)
  context_id = endian.read_le_u64(wire, offset + PKT_UOFF_CONTEXT_ID)
  payload_len = endian.read_le_u32(wire, offset + PKT_UOFF_PAYLOAD_LEN)
  hdr_crc = endian.read_le_u32(wire, offset + PKT_UOFF_CRC32C)

  if opcode == opcodes.OP_NOP_PAD
    return Err(codec.ProtoError::StreamFraming(codec.FRAME_ERR_NOP_PAD))
  end
  if (flags & opcodes.FLAG_BULK_REF) != 0_u16
    return Err(codec.ProtoError::StreamFraming(codec.FRAME_ERR_BULK_REF))
  end

  total_u64 = total_len.to_u64
  plen_u64 = payload_len.to_u64
  if !opcodes.stream_header_valid?(total_u64, plen_u64, opcode, flags, max_packet_len.to_u64)
    return Err(codec.ProtoError::StreamFraming(codec.FRAME_ERR_LENGTH))
  end

  if !stream_slice_in_bounds?(wire.size, offset, total_u64)
    return Err(codec.ProtoError::UnexpectedEof(total_u64, rem))
  end

  payload_start = offset + 32_u64
  payload_end = offset + total_u64
  payload = wire[payload_start...payload_end]

  if hdr_crc != 0_u32 || enforce_crc
    actual = checksum.crc32c(payload)
    if actual != hdr_crc
      return Err(codec.ProtoError::StreamFraming(codec.FRAME_ERR_CRC_MISMATCH))
    end
  end

  Ok(StreamStepView.new(
    total_len: total_len,
    opcode: opcode,
    flags: flags,
    seq_id: seq_id,
    context_id: context_id,
    payload_len: payload_len,
    crc32c: hdr_crc,
    payload: payload,
    next_offset: payload_end
  ))
end

# Zero-copy decodes one framed packet at offset 0 of `wire`.
pub def decode_stream_packet_view(
  wire: Bytes,
  max_packet_len: UInt32,
  enforce_crc: Bool
) -> Result[StreamFrameView, codec.ProtoError]
  step = try decode_stream_packet_at(wire, 0_u64, max_packet_len, enforce_crc)
  Ok(StreamFrameView.new(
    total_len: step.total_len,
    opcode: step.opcode,
    flags: step.flags,
    seq_id: step.seq_id,
    context_id: step.context_id,
    payload_len: step.payload_len,
    crc32c: step.crc32c,
    payload: step.payload
  ))
end

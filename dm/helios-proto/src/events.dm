# Helios Protocol — Host-to-Guest Async Events & SPIR-V Cache Blob Framing
# Owns:    VramPressureEvent/Ack, PresentCompleteEvent, AsyncErrorEvent, CacheBlobHeader
# Flow:    helios-host -> CompRing/TCP async frames -> guest ICDs
# Failure: validates exact wire sizes and magic numbers before decoding
# Debug:   HELIOS_DEBUG=rpc,gpu (verified by tests/present_events_auth_test.dm)

module HeliosProtoEvents

import std.core.endian as endian
import codec as codec

# ============================================================================
# Constants
# ============================================================================

pub const VRAM_PRESSURE_NORMAL: UInt32 = 0_u32
pub const VRAM_PRESSURE_ELEVATED: UInt32 = 1_u32
pub const VRAM_PRESSURE_CRITICAL: UInt32 = 2_u32

pub const ASYNC_ERR_SEVERITY_HANDLE_POISONED: UInt8 = 1_u8
pub const ASYNC_ERR_SEVERITY_DEVICE_LOST: UInt8 = 2_u8

# "HLPC" (0x48, 0x4C, 0x50, 0x43)
pub const HELIOS_CACHE_BLOB_MAGIC_0: UInt8 = 0x48_u8
pub const HELIOS_CACHE_BLOB_MAGIC_1: UInt8 = 0x4C_u8
pub const HELIOS_CACHE_BLOB_MAGIC_2: UInt8 = 0x50_u8
pub const HELIOS_CACHE_BLOB_MAGIC_3: UInt8 = 0x43_u8
pub const HELIOS_CACHE_BLOB_ABI: UInt32 = 1_u32

pub const VRAM_PRESSURE_EVENT_SIZE: UInt64 = 48_u64
pub const VRAM_PRESSURE_ACK_SIZE: UInt64 = 16_u64
pub const PRESENT_COMPLETE_EVENT_SIZE: UInt64 = 56_u64
pub const ASYNC_ERROR_EVENT_SIZE: UInt64 = 32_u64
pub const CACHE_BLOB_HEADER_SIZE: UInt64 = 80_u64
pub const ERROR_REPLY_MAX_MSG_LEN: UInt64 = 4_096_u64

const VPE_OFF_PRESSURE_SEQ: UInt64      = 0_u64
const VPE_OFF_VRAM_USED: UInt64         = 8_u64
const VPE_OFF_VRAM_SOFT_LIMIT: UInt64   = 16_u64
const VPE_OFF_VRAM_HARD_LIMIT: UInt64   = 24_u64
const VPE_OFF_TARGET_RECLAIM: UInt64    = 32_u64
const VPE_OFF_LEVEL: UInt64             = 40_u64
const VPE_OFF_DEADLINE_MS: UInt64       = 44_u64

const VPA_OFF_PRESSURE_SEQ: UInt64      = 0_u64
const VPA_OFF_RECLAIMED_BYTES: UInt64   = 8_u64

const PCE_OFF_SURFACE_ID: UInt64        = 0_u64
const PCE_OFF_PRESENT_ID: UInt64        = 8_u64
const PCE_OFF_ENCODE_COMPLETE_NS: UInt64 = 16_u64
const PCE_OFF_PACING_PHASE_NS: UInt64   = 24_u64
const PCE_OFF_IMAGE_INDEX: UInt64       = 32_u64
const PCE_OFF_ENC_QUEUE_DEPTH: UInt64   = 36_u64
const PCE_OFF_TARGET_REFRESH: UInt64    = 40_u64
const PCE_OFF_LAST_ENCODE_US: UInt64    = 44_u64
const PCE_OFF_PACING_FLAGS: UInt64      = 48_u64
const PCE_OFF_PAD: UInt64               = 52_u64

const AEE_OFF_CMD_SEQ: UInt64           = 0_u64
const AEE_OFF_FAILED_HANDLE: UInt64     = 8_u64
const AEE_OFF_VK_RESULT: UInt64         = 16_u64
const AEE_OFF_QUEUE_ID: UInt64          = 20_u64
const AEE_OFF_OPCODE: UInt64            = 22_u64
const AEE_OFF_SEVERITY: UInt64          = 24_u64

const CBH_OFF_ABI: UInt64               = 4_u64
const CBH_OFF_PAYLOAD_LEN: UInt64       = 72_u64

# ============================================================================
# Formally Verified Event & Cache Header Invariants
# ============================================================================

pub verified total def vram_pressure_level_valid?(raw: UInt32) -> res: Bool
  ensures res == (raw <= 2_u32)

  raw <= 2_u32
end

pub verified total def vram_pressure_limits_ordered?(soft_limit: UInt64, hard_limit: UInt64) -> res: Bool
  ensures res == (soft_limit <= hard_limit)

  soft_limit <= hard_limit
end

pub verified total def async_error_severity_valid?(sev: UInt8) -> res: Bool
  ensures res == (sev == 1_u8 || sev == 2_u8)

  sev == 1_u8 || sev == 2_u8
end

pub verified total def cache_blob_header_valid?(m0: UInt8, m1: UInt8, m2: UInt8, m3: UInt8, abi: UInt32) -> res: Bool
  ensures res == (m0 == 0x48_u8 && m1 == 0x4C_u8 && m2 == 0x50_u8 && m3 == 0x43_u8 && abi == 1_u32)

  m0 == 0x48_u8 && m1 == 0x4C_u8 && m2 == 0x50_u8 && m3 == 0x43_u8 && abi == 1_u32
end

pub verified total def cache_blob_total_len(payload_len: UInt64) -> res: UInt64
  requires payload_len <= UInt64::MAX - 80
  ensures  res == 80 + payload_len && res >= 80

  80_u64 + payload_len
end

# ============================================================================
# VramPressureLevel Enum
# ============================================================================

pub enum VramPressureLevel = Normal | Elevated | Critical

pub def vram_pressure_level_from_u32(raw: UInt32) -> Result[VramPressureLevel, codec.ProtoError]
  case raw
  when 0_u32 then Ok(VramPressureLevel::Normal)
  when 1_u32 then Ok(VramPressureLevel::Elevated)
  when 2_u32 then Ok(VramPressureLevel::Critical)
  when _     then Err(codec.ProtoError::InvalidEnumValue(raw.to_u64))
  end
end

pub def vram_pressure_level_to_u32(lvl: VramPressureLevel) -> UInt32
  match lvl
  when VramPressureLevel::Normal   then 0_u32
  when VramPressureLevel::Elevated then 1_u32
  when VramPressureLevel::Critical then 2_u32
  end
end

# ============================================================================
# #[repr(C)] VramPressureEvent (48 B, align 8)
# ============================================================================

#[repr(C)]
pub struct VramPressureEvent
  pressure_seq: UInt64
  vram_used_bytes: UInt64
  vram_soft_limit_bytes: UInt64
  vram_hard_limit_bytes: UInt64
  target_reclaim_bytes: UInt64
  level: UInt32
  deadline_ms: UInt32
end

impl VramPressureEvent
  pub def to_le_bytes -> FixedArray[UInt8, 48]
    out: FixedArray[UInt8, 48] = FixedArray.filled(0_u8)
    b0 = endian.write_le_u64(@pressure_seq)
    b1 = endian.write_le_u64(@vram_used_bytes)
    b2 = endian.write_le_u64(@vram_soft_limit_bytes)
    b3 = endian.write_le_u64(@vram_hard_limit_bytes)
    b4 = endian.write_le_u64(@target_reclaim_bytes)
    b5 = endian.write_le_u32(@level)
    b6 = endian.write_le_u32(@deadline_ms)
    i = 0
    while i < 8
      out[i]      = b0[i]
      out[8 + i]  = b1[i]
      out[16 + i] = b2[i]
      out[24 + i] = b3[i]
      out[32 + i] = b4[i]
      i += 1
    end
    out[40] = b5[0]; out[41] = b5[1]; out[42] = b5[2]; out[43] = b5[3]
    out[44] = b6[0]; out[45] = b6[1]; out[46] = b6[2]; out[47] = b6[3]
    out
  end

  pub def from_le_bytes(b: Bytes) -> Result[VramPressureEvent, codec.ProtoError]
    if b.size < 48_u64
      return Err(codec.ProtoError::UnexpectedEof(48_u64, b.size))
    end
    lvl = endian.read_le_u32(b, VPE_OFF_LEVEL)
    if !vram_pressure_level_valid?(lvl)
      return Err(codec.ProtoError::InvalidEnumValue(lvl.to_u64))
    end
    Ok(VramPressureEvent.new(
      pressure_seq: endian.read_le_u64(b, VPE_OFF_PRESSURE_SEQ),
      vram_used_bytes: endian.read_le_u64(b, VPE_OFF_VRAM_USED),
      vram_soft_limit_bytes: endian.read_le_u64(b, VPE_OFF_VRAM_SOFT_LIMIT),
      vram_hard_limit_bytes: endian.read_le_u64(b, VPE_OFF_VRAM_HARD_LIMIT),
      target_reclaim_bytes: endian.read_le_u64(b, VPE_OFF_TARGET_RECLAIM),
      level: lvl,
      deadline_ms: endian.read_le_u32(b, VPE_OFF_DEADLINE_MS)
    ))
  end
end

# ============================================================================
# #[repr(C)] VramPressureAck (16 B, align 8)
# ============================================================================

#[repr(C)]
pub struct VramPressureAck
  pressure_seq: UInt64
  reclaimed_bytes: UInt64
end

impl VramPressureAck
  pub def to_le_bytes -> FixedArray[UInt8, 16]
    out: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    b0 = endian.write_le_u64(@pressure_seq)
    b1 = endian.write_le_u64(@reclaimed_bytes)
    i = 0
    while i < 8
      out[i]     = b0[i]
      out[8 + i] = b1[i]
      i += 1
    end
    out
  end

  pub def from_le_bytes(b: Bytes) -> Result[VramPressureAck, codec.ProtoError]
    if b.size < 16_u64
      return Err(codec.ProtoError::UnexpectedEof(16_u64, b.size))
    end
    Ok(VramPressureAck.new(
      pressure_seq: endian.read_le_u64(b, VPA_OFF_PRESSURE_SEQ),
      reclaimed_bytes: endian.read_le_u64(b, VPA_OFF_RECLAIMED_BYTES)
    ))
  end
end

# ============================================================================
# #[repr(C)] PresentCompleteEvent (56 B, align 8)
# ============================================================================

#[repr(C)]
pub struct PresentCompleteEvent
  surface_id: UInt64
  present_id: UInt64
  encode_complete_ns: UInt64
  pacing_phase_offset_ns: Int64
  image_index: UInt32
  encoder_queue_depth: UInt32
  target_refresh_mhz: UInt32
  last_encode_us: UInt32
  pacing_flags: UInt32
  _pad: UInt32
end

impl PresentCompleteEvent
  pub def to_le_bytes -> FixedArray[UInt8, 56]
    out: FixedArray[UInt8, 56] = FixedArray.filled(0_u8)
    b0 = endian.write_le_u64(@surface_id)
    b1 = endian.write_le_u64(@present_id)
    b2 = endian.write_le_u64(@encode_complete_ns)
    b3 = endian.write_le_u64(@pacing_phase_offset_ns.to_u64)
    b4 = endian.write_le_u32(@image_index)
    b5 = endian.write_le_u32(@encoder_queue_depth)
    b6 = endian.write_le_u32(@target_refresh_mhz)
    b7 = endian.write_le_u32(@last_encode_us)
    b8 = endian.write_le_u32(@pacing_flags)
    b9 = endian.write_le_u32(@_pad)
    i = 0
    while i < 8
      out[i]      = b0[i]
      out[8 + i]  = b1[i]
      out[16 + i] = b2[i]
      out[24 + i] = b3[i]
      i += 1
    end
    j = 0
    while j < 4
      out[32 + j] = b4[j]
      out[36 + j] = b5[j]
      out[40 + j] = b6[j]
      out[44 + j] = b7[j]
      out[48 + j] = b8[j]
      out[52 + j] = b9[j]
      j += 1
    end
    out
  end

  pub def from_le_bytes(b: Bytes) -> Result[PresentCompleteEvent, codec.ProtoError]
    if b.size < 56_u64
      return Err(codec.ProtoError::UnexpectedEof(56_u64, b.size))
    end
    Ok(PresentCompleteEvent.new(
      surface_id: endian.read_le_u64(b, PCE_OFF_SURFACE_ID),
      present_id: endian.read_le_u64(b, PCE_OFF_PRESENT_ID),
      encode_complete_ns: endian.read_le_u64(b, PCE_OFF_ENCODE_COMPLETE_NS),
      pacing_phase_offset_ns: endian.read_le_i64(b, PCE_OFF_PACING_PHASE_NS),
      image_index: endian.read_le_u32(b, PCE_OFF_IMAGE_INDEX),
      encoder_queue_depth: endian.read_le_u32(b, PCE_OFF_ENC_QUEUE_DEPTH),
      target_refresh_mhz: endian.read_le_u32(b, PCE_OFF_TARGET_REFRESH),
      last_encode_us: endian.read_le_u32(b, PCE_OFF_LAST_ENCODE_US),
      pacing_flags: endian.read_le_u32(b, PCE_OFF_PACING_FLAGS),
      _pad: endian.read_le_u32(b, PCE_OFF_PAD)
    ))
  end
end

# ============================================================================
# #[repr(C)] AsyncErrorEventPayload (32 B, align 8)
# ============================================================================

#[repr(C)]
pub struct AsyncErrorEventPayload
  cmd_seq: UInt64
  failed_handle: UInt64
  vk_result: Int32
  queue_id: UInt16
  opcode: UInt16
  severity: UInt8
  _pad: FixedArray[UInt8, 7]
end

impl AsyncErrorEventPayload
  pub def create(
    cmd_seq: UInt64,
    failed_handle: UInt64,
    vk_result: Int32,
    queue_id: UInt16,
    opcode: UInt16,
    severity: UInt8
  ) -> AsyncErrorEventPayload
    AsyncErrorEventPayload.new(
      cmd_seq: cmd_seq,
      failed_handle: failed_handle,
      vk_result: vk_result,
      queue_id: queue_id,
      opcode: opcode,
      severity: severity,
      _pad: FixedArray.filled(0_u8)
    )
  end

  pub def to_le_bytes -> FixedArray[UInt8, 32]
    out: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
    b0 = endian.write_le_u64(@cmd_seq)
    b1 = endian.write_le_u64(@failed_handle)
    b2 = endian.write_le_u32(@vk_result.to_u32)
    b3 = endian.write_le_u16(@queue_id)
    b4 = endian.write_le_u16(@opcode)
    i = 0
    while i < 8
      out[i]     = b0[i]
      out[8 + i] = b1[i]
      i += 1
    end
    out[16] = b2[0]; out[17] = b2[1]; out[18] = b2[2]; out[19] = b2[3]
    out[20] = b3[0]; out[21] = b3[1]
    out[22] = b4[0]; out[23] = b4[1]
    out[24] = @severity
    out
  end

  pub def from_le_bytes(b: Bytes) -> Result[AsyncErrorEventPayload, codec.ProtoError]
    if b.size < 32_u64
      return Err(codec.ProtoError::UnexpectedEof(32_u64, b.size))
    end
    sev = b.byte_at(AEE_OFF_SEVERITY)
    if !async_error_severity_valid?(sev)
      return Err(codec.ProtoError::InvalidEnumValue(sev.to_u64))
    end
    Ok(AsyncErrorEventPayload.create(
      endian.read_le_u64(b, AEE_OFF_CMD_SEQ),
      endian.read_le_u64(b, AEE_OFF_FAILED_HANDLE),
      endian.read_le_i32(b, AEE_OFF_VK_RESULT),
      endian.read_le_u16(b, AEE_OFF_QUEUE_ID),
      endian.read_le_u16(b, AEE_OFF_OPCODE),
      sev
    ))
  end
end

# ============================================================================
# ErrorReplyPayload (`FLAG_ERROR` completion wire payload)
# ============================================================================

pub struct ErrorReplyPayload
  vk_result: Int32
  helios_err: UInt32
  message: String
end

impl ErrorReplyPayload
  pub def encode(mut w: codec.BinWriter) -> Result[Unit, codec.ProtoError]
    w.write_i32!(@vk_result)
    w.write_u32!(@helios_err)
    w.write_str!(@message)
  end

  pub def decode(mut r: codec.BinReader) -> Result[ErrorReplyPayload, codec.ProtoError]
    vk_result = try r.read_i32!
    helios_err = try r.read_u32!
    message = try r.read_str_capped!(ERROR_REPLY_MAX_MSG_LEN)
    Ok(ErrorReplyPayload.new(vk_result: vk_result, helios_err: helios_err, message: message))
  end
end

# ============================================================================
# #[repr(C)] HeliosCacheBlobHeader (80 B, align 8, Magic "HLPC")
# ============================================================================

#[repr(C)]
pub struct HeliosCacheBlobHeader
  magic: FixedArray[UInt8, 4]
  abi_version: UInt32
  gpu_fingerprint_blake3: FixedArray[UInt8, 32]
  blob_digest_blake3: FixedArray[UInt8, 32]
  payload_len: UInt64
end

impl HeliosCacheBlobHeader
  pub def create(
    gpu_fingerprint_blake3: FixedArray[UInt8, 32],
    blob_digest_blake3: FixedArray[UInt8, 32],
    payload_len: UInt64
  ) -> HeliosCacheBlobHeader
    mut magic: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
    magic[0] = HELIOS_CACHE_BLOB_MAGIC_0
    magic[1] = HELIOS_CACHE_BLOB_MAGIC_1
    magic[2] = HELIOS_CACHE_BLOB_MAGIC_2
    magic[3] = HELIOS_CACHE_BLOB_MAGIC_3
    HeliosCacheBlobHeader.new(
      magic: magic,
      abi_version: HELIOS_CACHE_BLOB_ABI,
      gpu_fingerprint_blake3: gpu_fingerprint_blake3,
      blob_digest_blake3: blob_digest_blake3,
      payload_len: payload_len
    )
  end

  pub def to_le_bytes -> FixedArray[UInt8, 80]
    out: FixedArray[UInt8, 80] = FixedArray.filled(0_u8)
    out[0] = @magic[0]; out[1] = @magic[1]; out[2] = @magic[2]; out[3] = @magic[3]
    b_abi = endian.write_le_u32(@abi_version)
    out[4] = b_abi[0]; out[5] = b_abi[1]; out[6] = b_abi[2]; out[7] = b_abi[3]
    i = 0
    while i < 32
      out[8 + i]  = @gpu_fingerprint_blake3[i]
      out[40 + i] = @blob_digest_blake3[i]
      i += 1
    end
    b_len = endian.write_le_u64(@payload_len)
    j = 0
    while j < 8
      out[72 + j] = b_len[j]
      j += 1
    end
    out
  end

  pub def from_le_bytes(b: Bytes) -> Result[HeliosCacheBlobHeader, codec.ProtoError]
    if b.size < 80_u64
      return Err(codec.ProtoError::UnexpectedEof(80_u64, b.size))
    end
    m0 = b.byte_at(0_u64)
    m1 = b.byte_at(1_u64)
    m2 = b.byte_at(2_u64)
    m3 = b.byte_at(3_u64)
    abi = endian.read_le_u32(b, CBH_OFF_ABI)
    if m0 != HELIOS_CACHE_BLOB_MAGIC_0 || m1 != HELIOS_CACHE_BLOB_MAGIC_1 || m2 != HELIOS_CACHE_BLOB_MAGIC_2 || m3 != HELIOS_CACHE_BLOB_MAGIC_3
      return Err(codec.ProtoError::InvalidMagic)
    end
    if abi != HELIOS_CACHE_BLOB_ABI
      return Err(codec.ProtoError::UnsupportedVersion(abi))
    end
    mut fp: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
    mut dig: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
    i = 0
    while i < 32
      fp[i] = b.byte_at((8 + i).to_size)
      dig[i] = b.byte_at((40 + i).to_size)
      i += 1
    end
    plen = endian.read_le_u64(b, CBH_OFF_PAYLOAD_LEN)
    Ok(HeliosCacheBlobHeader.create(fp, dig, plen))
  end
end

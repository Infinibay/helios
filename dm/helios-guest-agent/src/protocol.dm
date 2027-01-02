# Helios Guest Agent — 16-Byte Broker Handshake & Chunk Lease Wire Protocol (`no_alloc`)
# Owns:    BrokerHello, BrokerGrant, BrokerChunkReq/Resp (16B LE), SUB_SLAB_CHUNK_SIZE (8 MiB)
# Flow:    guest ICDs <-> Unix/NamedPipe broker <-> helios-guest-agent
# Failure: validates magic bytes, req_id matching, and bounded chunk counts
# Debug:   HELIOS_DEBUG=shm (verified by tests/policy_protocol_test.dm)

module HeliosGuestAgentProtocol
no_alloc

import std.core.endian as endian

# ============================================================================
# 1. Wire Magics, Status Codes & Chunk Sizing Constants
# ============================================================================

# Wire magic matching `helios-vk-icd/src/transport.rs` (*b"HLBR" LE).
pub const BROKER_LEASE_MAGIC_U32: UInt32 = 0x52424C48_u32
pub const BROKER_STATUS_GRANTED: UInt32 = 0_u32
pub const BROKER_STATUS_OVERFLOW_VSOCK: UInt32 = 1_u32

# Sentinel `slab_start` in `BrokerLeaseReply` (paired with `slab_count = 0`) signaling
# dynamic 8 MiB on-demand sub-slab chunk leasing over the persistent broker socket/pipe.
pub const BROKER_ONDEMAND_SLAB_MARKER: UInt32 = 0xFFFFFFFF_u32

# Granularity of on-demand sub-slab chunks leased within each host super-slab (8 MiB).
pub const SUB_SLAB_CHUNK_SIZE: UInt64 = 8388608_u64
pub const SUB_SLAB_CHUNK_SIZE_U32: UInt32 = 8388608_u32

# Dynamic chunk RPC wire magic (*b"HLBC" LE), opcodes & status codes.
pub const BROKER_CHUNK_MAGIC_U32: UInt32 = 0x43424C48_u32
pub const BROKER_CHUNK_OP_ACQUIRE: UInt32 = 1_u32
pub const BROKER_CHUNK_OP_RELEASE: UInt32 = 2_u32
pub const BROKER_CHUNK_STATUS_GRANTED: UInt32 = 0_u32
pub const BROKER_CHUNK_STATUS_EXHAUSTED: UInt32 = 1_u32

# Wire frame byte sizes.
pub const BROKER_CHUNK_REQ_SIZE: UInt64 = 16_u64
pub const BROKER_CHUNK_RESP_SIZE: UInt64 = 16_u64
pub const BROKER_LEASE_REPLY_SIZE: UInt64 = 32_u64

pub total def magic_hlbr_bytes -> FixedArray[UInt8, 4]
  out: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
  out[0] = 0x48_u8 # 'H'
  out[1] = 0x4C_u8 # 'L'
  out[2] = 0x42_u8 # 'B'
  out[3] = 0x52_u8 # 'R'
  out
end

pub total def magic_hlbc_bytes -> FixedArray[UInt8, 4]
  out: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
  out[0] = 0x48_u8 # 'H'
  out[1] = 0x4C_u8 # 'L'
  out[2] = 0x42_u8 # 'B'
  out[3] = 0x43_u8 # 'C'
  out
end

pub total def magic4_eq_u32?(b: FixedArray[UInt8, 4], expected_le: UInt32) -> Bool
  v = b[0].to_u32 | (b[1].to_u32 << 8_u32) | (b[2].to_u32 << 16_u32) | (b[3].to_u32 << 24_u32)
  v == expected_le
end

# ============================================================================
# 2. Formally Verified Bit-Field Packing & Wire Codec Kernels
# ============================================================================

# Packs 8-bit chunk opcode (bits 0..8) and 16-bit caller req_id (bits 16..32) into u32 wire word.
pub verified total def pack_chunk_op(opcode: UInt64, req_id: UInt64) -> res: UInt64
  requires opcode <= 255_u64 && req_id <= 65535_u64
  ensures  res <= 4294967295_u64
  ensures  (res % 256_u64) == opcode
  ensures  (res / 65536_u64) == req_id

  opcode + req_id * 65536_u64
end

pub verified total def unpack_chunk_opcode(op_word: UInt64) -> res: UInt64
  requires op_word <= 4294967295_u64
  ensures  res <= 255_u64 && res == (op_word % 256_u64)

  op_word % 256_u64
end

pub verified total def unpack_chunk_req_id(op_word: UInt64) -> res: UInt64
  requires op_word <= 4294967295_u64
  ensures  res <= 65535_u64 && res == (op_word / 65536_u64)

  op_word / 65536_u64
end

# Packs BrokerChunkResp bytes 4..8: status[0..8] | op[8..16] | req_id[16..32].
pub verified total def pack_chunk_status_word(
  status: UInt64,
  op: UInt64,
  req_id: UInt64
) -> res: UInt64
  requires status <= 255_u64 && op <= 255_u64 && req_id <= 65535_u64
  ensures  res <= 4294967295_u64
  ensures  (res % 256_u64) == status
  ensures  ((res / 256_u64) % 256_u64) == op
  ensures  (res / 65536_u64) == req_id

  status + op * 256_u64 + req_id * 65536_u64
end

pub verified total def unpack_status_field(status_word: UInt64) -> res: UInt64
  requires status_word <= 4294967295_u64
  ensures  res <= 255_u64 && res == (status_word % 256_u64)

  status_word % 256_u64
end

pub verified total def unpack_echo_op_field(status_word: UInt64) -> res: UInt64
  requires status_word <= 4294967295_u64
  ensures  res <= 255_u64 && res == ((status_word / 256_u64) % 256_u64)

  (status_word / 256_u64) % 256_u64
end

# Packs BrokerChunkReq release arg0: slab_id[0..16] | chunk_count[16..32].
pub verified total def pack_release_arg0(slab_id: UInt64, chunk_count: UInt64) -> res: UInt64
  requires slab_id <= 65535_u64 && chunk_count <= 65535_u64
  ensures  res <= 4294967295_u64
  ensures  (res % 65536_u64) == slab_id
  ensures  (res / 65536_u64) == chunk_count

  slab_id + chunk_count * 65536_u64
end

pub verified total def unpack_release_slab_id(arg0: UInt64) -> res: UInt64
  requires arg0 <= 4294967295_u64
  ensures  res <= 65535_u64 && res == (arg0 % 65536_u64)

  arg0 % 65536_u64
end

pub verified total def unpack_release_chunk_count(arg0: UInt64) -> res: UInt64
  requires arg0 <= 4294967295_u64
  ensures  res <= 65535_u64 && res == (arg0 / 65536_u64)

  arg0 / 65536_u64
end

# ============================================================================
# 3. Byte-Exact Wire Structs: BrokerChunkReq (16B), BrokerChunkResp (16B), BrokerLeaseReply (32B)
# ============================================================================

#[repr(C)]
pub struct BrokerChunkReq
  magic: FixedArray[UInt8, 4]
  op: UInt32
  arg0: UInt32
  arg1: UInt32
end

impl BrokerChunkReq
  pub def zero -> BrokerChunkReq
    BrokerChunkReq.new(
      magic: FixedArray.filled(0_u8),
      op: 0_u32,
      arg0: 0_u32,
      arg1: 0_u32
    )
  end

  pub def acquire(min_bytes: UInt32, req_id: UInt16) -> BrokerChunkReq
    BrokerChunkReq.new(
      magic: magic_hlbc_bytes,
      op: pack_chunk_op(BROKER_CHUNK_OP_ACQUIRE.to_u64, req_id.to_u64).to_u32,
      arg0: min_bytes,
      arg1: 0_u32
    )
  end

  pub def release(slab_id: UInt16, chunk_count: UInt16, base_offset: UInt32, req_id: UInt16) -> BrokerChunkReq
    BrokerChunkReq.new(
      magic: magic_hlbc_bytes,
      op: pack_chunk_op(BROKER_CHUNK_OP_RELEASE.to_u64, req_id.to_u64).to_u32,
      arg0: pack_release_arg0(slab_id.to_u64, chunk_count.to_u64).to_u32,
      arg1: base_offset
    )
  end

  pub def valid_magic? -> Bool
    magic4_eq_u32?(@magic, BROKER_CHUNK_MAGIC_U32)
  end

  pub def opcode -> UInt32
    unpack_chunk_opcode(@op.to_u64).to_u32
  end

  pub def req_id -> UInt16
    unpack_chunk_req_id(@op.to_u64).to_u16
  end

  pub def eq?(other: BrokerChunkReq) -> Bool
    @magic[0] == other.magic[0] &&
    @magic[1] == other.magic[1] &&
    @magic[2] == other.magic[2] &&
    @magic[3] == other.magic[3] &&
    @op == other.op &&
    @arg0 == other.arg0 &&
    @arg1 == other.arg1
  end

  pub total def to_le_bytes -> FixedArray[UInt8, 16]
    out: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    op_b = endian.write_le_u32(@op)
    a0_b = endian.write_le_u32(@arg0)
    a1_b = endian.write_le_u32(@arg1)
    out[0] = @magic[0]; out[1] = @magic[1]; out[2] = @magic[2]; out[3] = @magic[3]
    out[4] = op_b[0]; out[5] = op_b[1]; out[6] = op_b[2]; out[7] = op_b[3]
    out[8] = a0_b[0]; out[9] = a0_b[1]; out[10] = a0_b[2]; out[11] = a0_b[3]
    out[12] = a1_b[0]; out[13] = a1_b[1]; out[14] = a1_b[2]; out[15] = a1_b[3]
    out
  end

  pub total def from_le_bytes(raw: FixedArray[UInt8, 16]) -> BrokerChunkReq
    m: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
    m[0] = raw[0]; m[1] = raw[1]; m[2] = raw[2]; m[3] = raw[3]
    op_v = endian.pack_le_u32(raw[4].to_u64 & 255_u64, raw[5].to_u64 & 255_u64, raw[6].to_u64 & 255_u64, raw[7].to_u64 & 255_u64).to_u32
    a0_v = endian.pack_le_u32(raw[8].to_u64 & 255_u64, raw[9].to_u64 & 255_u64, raw[10].to_u64 & 255_u64, raw[11].to_u64 & 255_u64).to_u32
    a1_v = endian.pack_le_u32(raw[12].to_u64 & 255_u64, raw[13].to_u64 & 255_u64, raw[14].to_u64 & 255_u64, raw[15].to_u64 & 255_u64).to_u32
    BrokerChunkReq.new(magic: m, op: op_v, arg0: a0_v, arg1: a1_v)
  end
end

# Logical representation of the 16-byte wire `BrokerChunkResp` (serialized via `to_le_bytes`/`from_le_bytes`).
pub struct BrokerChunkResp
  magic: FixedArray[UInt8, 4]
  status: UInt32
  op: UInt8
  req_id: UInt16
  slab_id: UInt16
  chunk_count: UInt16
  base_offset: UInt32
end

impl BrokerChunkResp
  pub def zero -> BrokerChunkResp
    BrokerChunkResp.new(
      magic: FixedArray.filled(0_u8),
      status: 0_u32,
      op: 0_u8,
      req_id: 0_u16,
      slab_id: 0_u16,
      chunk_count: 0_u16,
      base_offset: 0_u32
    )
  end

  pub def valid_magic? -> Bool
    magic4_eq_u32?(@magic, BROKER_CHUNK_MAGIC_U32)
  end

  pub def eq?(other: BrokerChunkResp) -> Bool
    @magic[0] == other.magic[0] &&
    @magic[1] == other.magic[1] &&
    @magic[2] == other.magic[2] &&
    @magic[3] == other.magic[3] &&
    @status == other.status &&
    @op == other.op &&
    @req_id == other.req_id &&
    @slab_id == other.slab_id &&
    @chunk_count == other.chunk_count &&
    @base_offset == other.base_offset
  end

  pub total def to_le_bytes -> FixedArray[UInt8, 16]
    sw = pack_chunk_status_word(@status.to_u64 & 255_u64, @op.to_u64 & 255_u64, @req_id.to_u64 & 65535_u64).to_u32
    out: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    sw_b = endian.write_le_u32(sw)
    sl_b = endian.write_le_u16(@slab_id)
    cc_b = endian.write_le_u16(@chunk_count)
    bo_b = endian.write_le_u32(@base_offset)
    out[0] = @magic[0]; out[1] = @magic[1]; out[2] = @magic[2]; out[3] = @magic[3]
    out[4] = sw_b[0]; out[5] = sw_b[1]; out[6] = sw_b[2]; out[7] = sw_b[3]
    out[8] = sl_b[0]; out[9] = sl_b[1]
    out[10] = cc_b[0]; out[11] = cc_b[1]
    out[12] = bo_b[0]; out[13] = bo_b[1]; out[14] = bo_b[2]; out[15] = bo_b[3]
    out
  end

  pub total def from_le_bytes(raw: FixedArray[UInt8, 16]) -> BrokerChunkResp
    m: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
    m[0] = raw[0]; m[1] = raw[1]; m[2] = raw[2]; m[3] = raw[3]
    sw = endian.pack_le_u32(raw[4].to_u64 & 255_u64, raw[5].to_u64 & 255_u64, raw[6].to_u64 & 255_u64, raw[7].to_u64 & 255_u64)
    st = unpack_status_field(sw).to_u32
    op_v = unpack_echo_op_field(sw).to_u8
    rid = unpack_chunk_req_id(sw).to_u16
    sid = endian.pack_le_u16(raw[8].to_u64 & 255_u64, raw[9].to_u64 & 255_u64).to_u16
    cnt = endian.pack_le_u16(raw[10].to_u64 & 255_u64, raw[11].to_u64 & 255_u64).to_u16
    bo = endian.pack_le_u32(raw[12].to_u64 & 255_u64, raw[13].to_u64 & 255_u64, raw[14].to_u64 & 255_u64, raw[15].to_u64 & 255_u64).to_u32
    BrokerChunkResp.new(
      magic: m,
      status: st,
      op: op_v,
      req_id: rid,
      slab_id: sid,
      chunk_count: cnt,
      base_offset: bo
    )
  end
end

# Fixed 32-byte little-endian lease grant exchanged between `helios-guest-agent` and `helios-vk-icd`.
#[repr(C)]
pub struct BrokerLeaseReply
  magic: FixedArray[UInt8, 4]
  status: UInt32
  queue_start: UInt32
  queue_count: UInt32
  slab_start: UInt32
  slab_count: UInt32
  shm_len: UInt64
end

impl BrokerLeaseReply
  pub def overflow(shm_len: UInt64) -> BrokerLeaseReply
    BrokerLeaseReply.new(
      magic: magic_hlbr_bytes,
      status: BROKER_STATUS_OVERFLOW_VSOCK,
      queue_start: 0_u32,
      queue_count: 0_u32,
      slab_start: 0_u32,
      slab_count: 0_u32,
      shm_len: shm_len
    )
  end

  pub def valid_magic? -> Bool
    magic4_eq_u32?(@magic, BROKER_LEASE_MAGIC_U32)
  end

  pub def eq?(other: BrokerLeaseReply) -> Bool
    @magic[0] == other.magic[0] &&
    @magic[1] == other.magic[1] &&
    @magic[2] == other.magic[2] &&
    @magic[3] == other.magic[3] &&
    @status == other.status &&
    @queue_start == other.queue_start &&
    @queue_count == other.queue_count &&
    @slab_start == other.slab_start &&
    @slab_count == other.slab_count &&
    @shm_len == other.shm_len
  end

  pub total def to_le_bytes -> FixedArray[UInt8, 32]
    out: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
    st_b = endian.write_le_u32(@status)
    qs_b = endian.write_le_u32(@queue_start)
    qc_b = endian.write_le_u32(@queue_count)
    ss_b = endian.write_le_u32(@slab_start)
    sc_b = endian.write_le_u32(@slab_count)
    sl_b = endian.write_le_u64(@shm_len)
    out[0] = @magic[0]; out[1] = @magic[1]; out[2] = @magic[2]; out[3] = @magic[3]
    out[4] = st_b[0]; out[5] = st_b[1]; out[6] = st_b[2]; out[7] = st_b[3]
    out[8] = qs_b[0]; out[9] = qs_b[1]; out[10] = qs_b[2]; out[11] = qs_b[3]
    out[12] = qc_b[0]; out[13] = qc_b[1]; out[14] = qc_b[2]; out[15] = qc_b[3]
    out[16] = ss_b[0]; out[17] = ss_b[1]; out[18] = ss_b[2]; out[19] = ss_b[3]
    out[20] = sc_b[0]; out[21] = sc_b[1]; out[22] = sc_b[2]; out[23] = sc_b[3]
    out[24] = sl_b[0]; out[25] = sl_b[1]; out[26] = sl_b[2]; out[27] = sl_b[3]
    out[28] = sl_b[4]; out[29] = sl_b[5]; out[30] = sl_b[6]; out[31] = sl_b[7]
    out
  end

  pub total def from_le_bytes(raw: FixedArray[UInt8, 32]) -> BrokerLeaseReply
    m: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
    m[0] = raw[0]; m[1] = raw[1]; m[2] = raw[2]; m[3] = raw[3]
    st = endian.pack_le_u32(raw[4].to_u64 & 255_u64, raw[5].to_u64 & 255_u64, raw[6].to_u64 & 255_u64, raw[7].to_u64 & 255_u64).to_u32
    qs = endian.pack_le_u32(raw[8].to_u64 & 255_u64, raw[9].to_u64 & 255_u64, raw[10].to_u64 & 255_u64, raw[11].to_u64 & 255_u64).to_u32
    qc = endian.pack_le_u32(raw[12].to_u64 & 255_u64, raw[13].to_u64 & 255_u64, raw[14].to_u64 & 255_u64, raw[15].to_u64 & 255_u64).to_u32
    ss = endian.pack_le_u32(raw[16].to_u64 & 255_u64, raw[17].to_u64 & 255_u64, raw[18].to_u64 & 255_u64, raw[19].to_u64 & 255_u64).to_u32
    sc = endian.pack_le_u32(raw[20].to_u64 & 255_u64, raw[21].to_u64 & 255_u64, raw[22].to_u64 & 255_u64, raw[23].to_u64 & 255_u64).to_u32
    sl_lo = endian.pack_le_u32(raw[24].to_u64 & 255_u64, raw[25].to_u64 & 255_u64, raw[26].to_u64 & 255_u64, raw[27].to_u64 & 255_u64)
    sl_hi = endian.pack_le_u32(raw[28].to_u64 & 255_u64, raw[29].to_u64 & 255_u64, raw[30].to_u64 & 255_u64, raw[31].to_u64 & 255_u64)
    BrokerLeaseReply.new(
      magic: m,
      status: st,
      queue_start: qs,
      queue_count: qc,
      slab_start: ss,
      slab_count: sc,
      shm_len: sl_lo | (sl_hi << 32_u64)
    )
  end
end

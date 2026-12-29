# Helios CUDA Driver API Shim — Byte-Exact Wire-Compatible `OP_CUDA_*` (`0x0A01..=0x0A28`) RPC Codec
#
# Wire-identical to `helios/crates/helios-proto/src/cuda.rs`:
#   - `CudaRpcResp` tags `0..=8`:
#       0 = Status   { cu_result: u32 }
#       1 = I32      { cu_result: u32, value: i32 }
#       2 = U64      { cu_result: u32, value: u64 }
#       3 = MemInfo  { cu_result: u32, free_bytes: u64, total_bytes: u64 }
#       4 = Name     { cu_result: u32, name: u32 len + UTF-8 bytes }
#       5 = Data     { cu_result: u32, data: u32 len + bytes }
#       6 = F32      { cu_result: u32, value_bits: u32 }
#       7 = I32Pair  { cu_result: u32, a: i32, b: i32 }
#       8 = ParamInfo { cu_result: u32, offsets: u32 len + u32[], sizes: u32 len + u32[] }
#   - `OP_CUDA_LAUNCH_KERNEL` encodes `params: Vec<Vec<u8>>` (`u32 count` + `u32 len + bytes`)
#     BEFORE `extra_buffer` (`u32 len + bytes`).

module HeliosCudaIcdRpcCodec

import std.core.endian as endian
import helios_proto.opcodes as op
import cuda_core as cc

# ============================================================================
# 1. Canonical Response Variant Tags (Exact Parity with `helios-proto/src/cuda.rs:706-766`)
# ============================================================================

pub const RESP_TAG_STATUS: UInt8 = 0_u8
pub const RESP_TAG_I32: UInt8 = 1_u8
pub const RESP_TAG_U64: UInt8 = 2_u8
pub const RESP_TAG_MEM_INFO: UInt8 = 3_u8
pub const RESP_TAG_NAME: UInt8 = 4_u8
pub const RESP_TAG_DATA: UInt8 = 5_u8
pub const RESP_TAG_F32: UInt8 = 6_u8
pub const RESP_TAG_I32_PAIR: UInt8 = 7_u8
pub const RESP_TAG_PARAM_INFO: UInt8 = 8_u8

pub struct CudaWirePacket
  opcode: UInt16
  payload: Array[UInt8]
end

pub struct CudaRpcRespDecoded
  tag: UInt8
  cu_result: UInt32
  val_i32_a: Int32
  val_i32_b: Int32
  val_u64_a: UInt64
  val_u64_b: UInt64
  val_f32_bits: UInt32
  name: String
  data: Array[UInt8]
  param_offsets: Array[UInt32]
  param_sizes: Array[UInt32]
end

def push_u32!(mut out: Array[UInt8], v: UInt32)
  b = endian.write_le_u32(v)
  out.push!(b[0]); out.push!(b[1]); out.push!(b[2]); out.push!(b[3])
end

def push_u64!(mut out: Array[UInt8], v: UInt64)
  b = endian.write_le_u64(v)
  out.push!(b[0]); out.push!(b[1]); out.push!(b[2]); out.push!(b[3])
  out.push!(b[4]); out.push!(b[5]); out.push!(b[6]); out.push!(b[7])
end

# ============================================================================
# 2. Request Encoders (`OP_CUDA_INIT` .. `OP_CUDA_FUNC_GET_PARAM_INFO`)
# ============================================================================

pub def encode_init_req(flags: UInt32) -> CudaWirePacket
  mut p = Array[UInt8].with_capacity(4_u64)
  push_u32!(mut p, flags)
  CudaWirePacket.new(opcode: op.OP_CUDA_INIT, payload: p)
end

pub def encode_device_get_count_req -> CudaWirePacket
  CudaWirePacket.new(opcode: op.OP_CUDA_DEVICE_GET_COUNT, payload: Array[UInt8].new)
end

pub def encode_device_ordinal_req(opcode: UInt16, ordinal: Int32) -> CudaWirePacket
  mut p = Array[UInt8].with_capacity(4_u64)
  push_u32!(mut p, ordinal.to_u32)
  CudaWirePacket.new(opcode: opcode, payload: p)
end

pub def encode_device_get_attribute_req(ordinal: Int32, attribute: Int32) -> CudaWirePacket
  mut p = Array[UInt8].with_capacity(8_u64)
  push_u32!(mut p, ordinal.to_u32)
  push_u32!(mut p, attribute.to_u32)
  CudaWirePacket.new(opcode: op.OP_CUDA_DEVICE_GET_ATTRIBUTE, payload: p)
end

pub def encode_ctx_create_req(ordinal: Int32, flags: UInt32) -> CudaWirePacket
  mut p = Array[UInt8].with_capacity(8_u64)
  push_u32!(mut p, ordinal.to_u32)
  push_u32!(mut p, flags)
  CudaWirePacket.new(opcode: op.OP_CUDA_CTX_CREATE, payload: p)
end

pub def encode_ctx_handle_req(opcode: UInt16, ctx_id: UInt64) -> CudaWirePacket
  mut p = Array[UInt8].with_capacity(8_u64)
  push_u64!(mut p, ctx_id)
  CudaWirePacket.new(opcode: opcode, payload: p)
end

pub def encode_mem_alloc_req(ctx_id: UInt64, byte_size: UInt64) -> CudaWirePacket
  mut p = Array[UInt8].with_capacity(16_u64)
  push_u64!(mut p, ctx_id)
  push_u64!(mut p, byte_size)
  CudaWirePacket.new(opcode: op.OP_CUDA_MEM_ALLOC, payload: p)
end

pub def encode_mem_free_req(ctx_id: UInt64, dptr: UInt64) -> CudaWirePacket
  mut p = Array[UInt8].with_capacity(16_u64)
  push_u64!(mut p, ctx_id)
  push_u64!(mut p, dptr)
  CudaWirePacket.new(opcode: op.OP_CUDA_MEM_FREE, payload: p)
end

pub def encode_memcpy_htod_req(
  ctx_id: UInt64,
  dst_dptr: UInt64,
  stream_id: Option[UInt64],
  data: Bytes
) -> CudaWirePacket
  opcode = if stream_id.some? then op.OP_CUDA_MEMCPY_HTOD_ASYNC else op.OP_CUDA_MEMCPY_HTOD end
  mut p = Array[UInt8].with_capacity(28_u64 + data.size)
  push_u64!(mut p, ctx_id)
  push_u64!(mut p, dst_dptr)
  if sid = stream_id
    push_u64!(mut p, sid)
  end
  push_u32!(mut p, data.size.to_u32)
  i: Size = 0_u64
  while i < data.size
    p.push!(data.byte_at(i))
    i += 1_u64
  end
  CudaWirePacket.new(opcode: opcode, payload: p)
end

pub def encode_memcpy_dtoh_req(
  ctx_id: UInt64,
  src_dptr: UInt64,
  stream_id: Option[UInt64],
  byte_size: UInt64
) -> CudaWirePacket
  opcode = if stream_id.some? then op.OP_CUDA_MEMCPY_DTOH_ASYNC else op.OP_CUDA_MEMCPY_DTOH end
  mut p = Array[UInt8].with_capacity(32_u64)
  push_u64!(mut p, ctx_id)
  push_u64!(mut p, src_dptr)
  if sid = stream_id
    push_u64!(mut p, sid)
  end
  push_u64!(mut p, byte_size)
  CudaWirePacket.new(opcode: opcode, payload: p)
end

# Exact parity with `helios-proto/src/cuda.rs:547-558`:
# writes `params: Vec<Vec<u8>>` (`u32 count` + per-param `u32 len + bytes`) BEFORE `extra_buffer`.
pub def encode_launch_kernel_req(
  ctx_id: UInt64,
  func_id: UInt64,
  gx: UInt32,
  gy: UInt32,
  gz: UInt32,
  bx: UInt32,
  by: UInt32,
  bz: UInt32,
  shared_mem_bytes: UInt32,
  stream_id: UInt64,
  params: Array[Array[UInt8]],
  extra_buf: Bytes
) -> CudaWirePacket
  mut p = Array[UInt8].with_capacity(64_u64 + extra_buf.size)
  push_u64!(mut p, ctx_id)
  push_u64!(mut p, func_id)
  push_u32!(mut p, gx); push_u32!(mut p, gy); push_u32!(mut p, gz)
  push_u32!(mut p, bx); push_u32!(mut p, by); push_u32!(mut p, bz)
  push_u32!(mut p, shared_mem_bytes)
  push_u64!(mut p, stream_id)
  # params: u32 count + per-param (u32 len + bytes)
  push_u32!(mut p, params.size.to_u32)
  pi: Size = 0_u64
  while pi < params.size
    plen = params[pi].size
    push_u32!(mut p, plen.to_u32)
    pj: Size = 0_u64
    while pj < plen
      p.push!(params[pi][pj])
      pj += 1_u64
    end
    pi += 1_u64
  end
  # extra_buffer: u32 len + bytes
  push_u32!(mut p, extra_buf.size.to_u32)
  i: Size = 0_u64
  while i < extra_buf.size
    p.push!(extra_buf.byte_at(i))
    i += 1_u64
  end
  CudaWirePacket.new(opcode: op.OP_CUDA_LAUNCH_KERNEL, payload: p)
end

# ============================================================================
# 3. Response Encoders & Decoders (Exact Parity with `helios-proto/src/cuda.rs:704-819`)
# ============================================================================

pub def encode_resp_status(cu_result: UInt32) -> Array[UInt8]
  mut p = Array[UInt8].with_capacity(5_u64)
  p.push!(RESP_TAG_STATUS)
  push_u32!(mut p, cu_result)
  p
end

pub def encode_resp_i32(cu_result: UInt32, val: Int32) -> Array[UInt8]
  mut p = Array[UInt8].with_capacity(9_u64)
  p.push!(RESP_TAG_I32)
  push_u32!(mut p, cu_result)
  push_u32!(mut p, val.to_u32)
  p
end

pub def encode_resp_u64(cu_result: UInt32, val: UInt64) -> Array[UInt8]
  mut p = Array[UInt8].with_capacity(13_u64)
  p.push!(RESP_TAG_U64)
  push_u32!(mut p, cu_result)
  push_u64!(mut p, val)
  p
end

pub def encode_resp_mem_info(cu_result: UInt32, free_bytes: UInt64, total_bytes: UInt64) -> Array[UInt8]
  mut p = Array[UInt8].with_capacity(21_u64)
  p.push!(RESP_TAG_MEM_INFO)
  push_u32!(mut p, cu_result)
  push_u64!(mut p, free_bytes)
  push_u64!(mut p, total_bytes)
  p
end

pub def encode_resp_name(cu_result: UInt32, name: StrView) -> Array[UInt8]
  mut p = Array[UInt8].with_capacity(9_u64 + name.size.to_u64)
  p.push!(RESP_TAG_NAME)
  push_u32!(mut p, cu_result)
  push_u32!(mut p, name.size.to_u32)
  i = 0
  while i < name.size
    p.push!(name.byte_at(i))
    i += 1
  end
  p
end

pub def encode_resp_data(cu_result: UInt32, data: Bytes) -> Array[UInt8]
  mut p = Array[UInt8].with_capacity(9_u64 + data.size)
  p.push!(RESP_TAG_DATA)
  push_u32!(mut p, cu_result)
  push_u32!(mut p, data.size.to_u32)
  i: Size = 0_u64
  while i < data.size
    p.push!(data.byte_at(i))
    i += 1_u64
  end
  p
end

pub def encode_resp_f32_bits(cu_result: UInt32, f32_bits: UInt32) -> Array[UInt8]
  mut p = Array[UInt8].with_capacity(9_u64)
  p.push!(RESP_TAG_F32)
  push_u32!(mut p, cu_result)
  push_u32!(mut p, f32_bits)
  p
end

pub def encode_resp_i32_pair(cu_result: UInt32, a: Int32, b: Int32) -> Array[UInt8]
  mut p = Array[UInt8].with_capacity(13_u64)
  p.push!(RESP_TAG_I32_PAIR)
  push_u32!(mut p, cu_result)
  push_u32!(mut p, a.to_u32)
  push_u32!(mut p, b.to_u32)
  p
end

pub def encode_resp_param_info(
  cu_result: UInt32,
  offsets: Array[UInt32],
  sizes: Array[UInt32]
) -> Array[UInt8]
  mut p = Array[UInt8].with_capacity(13_u64 + (offsets.size + sizes.size) * 4_u64)
  p.push!(RESP_TAG_PARAM_INFO)
  push_u32!(mut p, cu_result)
  push_u32!(mut p, offsets.size.to_u32)
  i: Size = 0_u64
  while i < offsets.size
    push_u32!(mut p, offsets[i])
    i += 1_u64
  end
  push_u32!(mut p, sizes.size.to_u32)
  j: Size = 0_u64
  while j < sizes.size
    push_u32!(mut p, sizes[j])
    j += 1_u64
  end
  p
end

pub def decode_resp(buf: Bytes) -> Result[CudaRpcRespDecoded, UInt32]
  return Err(cc.CUDA_ERROR_INVALID_VALUE) if buf.size < 5_u64
  tag = buf.byte_at(0_u64)
  rc = endian.read_le_u32(buf, 1_u64)
  mut out = CudaRpcRespDecoded.new(
    tag: tag,
    cu_result: rc,
    val_i32_a: 0_i32,
    val_i32_b: 0_i32,
    val_u64_a: 0_u64,
    val_u64_b: 0_u64,
    val_f32_bits: 0_u32,
    name: "".to_string,
    data: Array[UInt8].new,
    param_offsets: Array[UInt32].new,
    param_sizes: Array[UInt32].new
  )

  if tag == RESP_TAG_STATUS
    Ok(out)
  elsif tag == RESP_TAG_I32
    return Err(cc.CUDA_ERROR_INVALID_VALUE) if buf.size < 9_u64
    out.val_i32_a = endian.read_le_u32(buf, 5_u64).to_i32
    Ok(out)
  elsif tag == RESP_TAG_U64
    return Err(cc.CUDA_ERROR_INVALID_VALUE) if buf.size < 13_u64
    out.val_u64_a = endian.read_le_u64(buf, 5_u64)
    Ok(out)
  elsif tag == RESP_TAG_MEM_INFO
    return Err(cc.CUDA_ERROR_INVALID_VALUE) if buf.size < 21_u64
    out.val_u64_a = endian.read_le_u64(buf, 5_u64)
    out.val_u64_b = endian.read_le_u64(buf, 13_u64)
    Ok(out)
  elsif tag == RESP_TAG_NAME
    return Err(cc.CUDA_ERROR_INVALID_VALUE) if buf.size < 9_u64
    slen = endian.read_le_u32(buf, 5_u64).to_u64
    return Err(cc.CUDA_ERROR_INVALID_VALUE) if slen > 512_u64 || slen > buf.size - 9_u64
    mut s = String.new
    i: UInt64 = 0_u64
    while i < slen
      s.push_byte!(buf.byte_at(9_u64 + i))
      i += 1_u64
    end
    out.name = s
    Ok(out)
  elsif tag == RESP_TAG_DATA
    return Err(cc.CUDA_ERROR_INVALID_VALUE) if buf.size < 9_u64
    dlen = endian.read_le_u32(buf, 5_u64).to_u64
    return Err(cc.CUDA_ERROR_INVALID_VALUE) if dlen > buf.size - 9_u64
    i: UInt64 = 0_u64
    while i < dlen
      out.data.push!(buf.byte_at(9_u64 + i))
      i += 1_u64
    end
    Ok(out)
  elsif tag == RESP_TAG_F32
    return Err(cc.CUDA_ERROR_INVALID_VALUE) if buf.size < 9_u64
    out.val_f32_bits = endian.read_le_u32(buf, 5_u64)
    Ok(out)
  elsif tag == RESP_TAG_I32_PAIR
    return Err(cc.CUDA_ERROR_INVALID_VALUE) if buf.size < 13_u64
    out.val_i32_a = endian.read_le_u32(buf, 5_u64).to_i32
    out.val_i32_b = endian.read_le_u32(buf, 9_u64).to_i32
    Ok(out)
  elsif tag == RESP_TAG_PARAM_INFO
    return Err(cc.CUDA_ERROR_INVALID_VALUE) if buf.size < 9_u64
    off_cnt = endian.read_le_u32(buf, 5_u64).to_u64
    return Err(cc.CUDA_ERROR_INVALID_VALUE) if off_cnt > 256_u64 || 9_u64 + off_cnt * 4_u64 + 4_u64 > buf.size
    k: UInt64 = 0_u64
    while k < off_cnt
      out.param_offsets.push!(endian.read_le_u32(buf, 9_u64 + k * 4_u64))
      k += 1_u64
    end
    sz_off = 9_u64 + off_cnt * 4_u64
    sz_cnt = endian.read_le_u32(buf, sz_off).to_u64
    return Err(cc.CUDA_ERROR_INVALID_VALUE) if sz_cnt > 256_u64 || sz_off + 4_u64 + sz_cnt * 4_u64 > buf.size
    m: UInt64 = 0_u64
    while m < sz_cnt
      out.param_sizes.push!(endian.read_le_u32(buf, sz_off + 4_u64 + m * 4_u64))
      m += 1_u64
    end
    Ok(out)
  else
    Err(cc.CUDA_ERROR_INVALID_VALUE)
  end
end

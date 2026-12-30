# Helios Protocol — Bounded Binary Reader & Writer (Anti-Zip-Bomb Safe)
# Owns:    BinWriter, BinReader, capped allocation hints, LE primitive & byte-slice codecs
# Flow:    all helios-proto, helios-host, and guest ICD wire codecs -> codec
# Failure: returns Err on truncated input or capped length violations; never panics
# Debug:   HELIOS_DEBUG=rpc (verified by tests/codec_stream_test.dm)

module HeliosProtoCodec

import std.core.endian as endian
import std.text.unicode as unicode
import handle as handle

# ============================================================================
# Hard Decoding Caps (Anti-Zip-Bomb Protection)
# ============================================================================

pub const MAX_CODEC_ARRAY_LEN: UInt64 = 65_536_u64
pub const MAX_CODEC_BYTES_LEN: UInt64 = 16_777_216_u64
pub const MAX_CODEC_STRING_LEN: UInt64 = 65_536_u64

# Structured StreamFraming error subcodes
pub const FRAME_ERR_NOP_PAD: UInt32 = 1_u32
pub const FRAME_ERR_BULK_REF: UInt32 = 2_u32
pub const FRAME_ERR_LENGTH: UInt32 = 3_u32
pub const FRAME_ERR_CRC_MISMATCH: UInt32 = 4_u32
pub const FRAME_ERR_BULK_REF_SIZE: UInt32 = 5_u32

# ============================================================================
# Protocol Error Enum
# ============================================================================

pub enum ProtoError = UnexpectedEof(UInt64, UInt64) | TrailingBytes(UInt64) | CapExceeded(UInt64, UInt64) | InvalidUtf8 | InvalidEnumValue(UInt64) | InvalidHandle(UInt64) | InvalidMagic | Unaligned | UnsupportedVersion(UInt32) | StreamFraming(UInt32)

# ============================================================================
# Formally Verified Bounds, Advancement & Anti-Zip-Bomb Allocation Kernels
# ============================================================================

pub verified total def reader_remaining(buf_len: UInt64, pos: UInt64) -> res: UInt64
  ensures (pos <= buf_len ==> res == buf_len - pos)
  ensures (pos > buf_len ==> res == 0)
  ensures res <= buf_len

  if pos >= buf_len
    0_u64
  else
    buf_len - pos
  end
end

pub verified total def reader_can_advance?(buf_len: UInt64, pos: UInt64, n: UInt64) -> res: Bool
  ensures res == (pos <= buf_len && n <= buf_len - pos)

  pos <= buf_len && n <= buf_len - pos
end

pub verified total def reader_advance(buf_len: UInt64, pos: UInt64, n: UInt64) -> res: Option[UInt64]
  ensures match res
    when Some(next_pos) then pos <= buf_len && n <= buf_len - pos && next_pos == pos + n && next_pos <= buf_len
    when None           then !reader_can_advance?(buf_len, pos, n)
  end

  if reader_can_advance?(buf_len, pos, n)
    Some(pos + n)
  else
    None
  end
end

# Proves conservative pre-allocation hint can never exceed count, remaining input bytes, or max_cap.
pub verified total def capped_alloc_hint(count: UInt64, remaining: UInt64, max_cap: UInt64) -> res: Option[UInt64]
  ensures match res
    when Some(hint) then count <= max_cap && hint <= count && hint <= remaining && hint <= max_cap
    when None       then count > max_cap
  end

  return None if count > max_cap
  if count <= remaining
    Some(count)
  else
    Some(remaining)
  end
end

# ============================================================================
# Strict RFC 3629 UTF-8 Validator Over `Bytes` (Zero Heap Allocations)
# ============================================================================

pub def valid_utf8_bytes?(data: Bytes) -> Bool
  n = data.size
  i: Size = 0_u64
  while i < n
    b0 = data.byte_at(i)
    if b0 < 128_u8
      i += 1_u64
    else
      seq_len = unicode.utf8_lead_len(b0)
      return false if seq_len == 0
      need = seq_len.to_u64
      return false if n - i < need
      if seq_len == 2
        b1 = data.byte_at(i + 1_u64)
        return false if b1 < 128_u8 || b1 > 191_u8
        i += 2_u64
      elsif seq_len == 3
        b1 = data.byte_at(i + 1_u64)
        b2 = data.byte_at(i + 2_u64)
        return false if b2 < 128_u8 || b2 > 191_u8
        if b0 == 224_u8
          return false if b1 < 160_u8 || b1 > 191_u8
        elsif b0 == 237_u8
          return false if b1 < 128_u8 || b1 > 159_u8
        else
          return false if b1 < 128_u8 || b1 > 191_u8
        end
        i += 3_u64
      else
        b1 = data.byte_at(i + 1_u64)
        b2 = data.byte_at(i + 2_u64)
        b3 = data.byte_at(i + 3_u64)
        return false if b2 < 128_u8 || b2 > 191_u8 || b3 < 128_u8 || b3 > 191_u8
        if b0 == 240_u8
          return false if b1 < 144_u8 || b1 > 191_u8
        elsif b0 == 244_u8
          return false if b1 < 128_u8 || b1 > 143_u8
        else
          return false if b1 < 128_u8 || b1 > 191_u8
        end
        i += 4_u64
      end
    end
  end
  true
end

pub def bytes_to_owned_string(data: Bytes) -> String
  n = data.size
  return "" if n == 0_u64
  mut s = String.with_capacity(n.to_i64)
  i: Size = 0_u64
  while i < n
    s.push_byte!(data.byte_at(i))
    i += 1_u64
  end
  s
end

# ============================================================================
# Growable Little-Endian Binary Writer (`BinWriter`)
# ============================================================================

pub struct BinWriter
  buf: Array[UInt8]
end

impl BinWriter
  pub def create -> BinWriter
    BinWriter.new(buf: Array[UInt8].new)
  end

  pub def with_capacity(cap: Size) -> BinWriter
    BinWriter.new(buf: Array[UInt8].with_capacity(cap))
  end

  pub def clear!
    @buf.clear!
  end

  pub def len -> Size = @buf.size
  pub def empty? -> Bool = @buf.empty?
  pub def as_bytes -> Bytes = @buf.as_bytes

  pub def to_array -> Array[UInt8]
    @buf.as_bytes.to_array
  end

  pub def write_u8!(v: UInt8)
    @buf.push!(v)
  end

  pub def write_bool!(v: Bool)
    @buf.push!(if v then 1_u8 else 0_u8 end)
  end

  pub def write_u16!(v: UInt16)
    b = endian.write_le_u16(v)
    @buf.push!(b[0])
    @buf.push!(b[1])
  end

  pub def write_u32!(v: UInt32)
    old = @buf.size
    @buf.resize!(old + 4_u64)
    Mem.volatile_write_u32(Ffi.ptr_add(@buf.as_mut_ptr, old.to_i64), v)
  end

  pub def write_i32!(v: Int32)
    write_u32!(v.to_u32)
  end

  pub def write_u64!(v: UInt64)
    old = @buf.size
    @buf.resize!(old + 8_u64)
    Mem.volatile_write_u64(Ffi.ptr_add(@buf.as_mut_ptr, old.to_i64), v)
  end

  pub def write_i64!(v: Int64)
    write_u64!(v.to_u64)
  end

  # Writes IEEE-754 little-endian f32 bit representation.
  pub def write_f32_bits!(bits: UInt32)
    write_u32!(bits)
  end

  pub def write_handle!(h: handle.HeliosHandle)
    write_u64!(h.raw)
  end

  pub def write_raw_bytes!(data: Bytes)
    return if data.size == 0_u64
    @buf.extend_bytes!(data)
  end

  pub def write_bytes!(data: Bytes) -> Result[Unit, ProtoError]
    n = data.size
    if n > 0xFFFF_FFFF_u64
      return Err(ProtoError::CapExceeded(n, 0xFFFF_FFFF_u64))
    end
    write_u32!(n.to_u32)
    write_raw_bytes!(data)
    Ok(Unit)
  end

  pub def write_str!(s: StrView) -> Result[Unit, ProtoError]
    write_bytes!(s.as_bytes)
  end

  pub def write_handle_array!(items: Array[handle.HeliosHandle]) -> Result[Unit, ProtoError]
    n = items.size
    if n > 0xFFFF_FFFF_u64
      return Err(ProtoError::CapExceeded(n, 0xFFFF_FFFF_u64))
    end
    write_u32!(n.to_u32)
    i: Size = 0_u64
    while i < n
      write_handle!(items[i])
      i += 1_u64
    end
    Ok(Unit)
  end

  pub def write_i32_array!(items: Array[Int32]) -> Result[Unit, ProtoError]
    n = items.size
    if n > 0xFFFF_FFFF_u64
      return Err(ProtoError::CapExceeded(n, 0xFFFF_FFFF_u64))
    end
    write_u32!(n.to_u32)
    i: Size = 0_u64
    while i < n
      write_i32!(items[i])
      i += 1_u64
    end
    Ok(Unit)
  end

  pub def write_u32_array!(items: Array[UInt32]) -> Result[Unit, ProtoError]
    n = items.size
    if n > 0xFFFF_FFFF_u64
      return Err(ProtoError::CapExceeded(n, 0xFFFF_FFFF_u64))
    end
    write_u32!(n.to_u32)
    i: Size = 0_u64
    while i < n
      write_u32!(items[i])
      i += 1_u64
    end
    Ok(Unit)
  end
end

# ============================================================================
# Zero-Copy Little-Endian Binary Reader (`view struct BinReader`)
# ============================================================================

pub view struct BinReader
  buf: Bytes
  pos: Size
end

impl BinReader
  pub def from_bytes(b: Bytes) -> BinReader
    BinReader.new(buf: b, pos: 0_u64)
  end

  pub def position -> Size = @pos

  pub def remaining -> Size
    reader_remaining(@buf.size, @pos)
  end

  pub def ensure_eof -> Result[Unit, ProtoError]
    rem = remaining
    if rem == 0_u64
      Ok(Unit)
    else
      Err(ProtoError::TrailingBytes(rem))
    end
  end

  pub def read_exact!(n: Size) -> Result[Bytes, ProtoError]
    rem = remaining
    if !reader_can_advance?(@buf.size, @pos, n)
      return Err(ProtoError::UnexpectedEof(n, rem))
    end
    start = @pos
    @pos = start + n
    Ok(@buf[start...start + n])
  end

  pub def read_u8! -> Result[UInt8, ProtoError]
    s = try read_exact!(1_u64)
    Ok(s.byte_at(0_u64))
  end

  pub def read_bool! -> Result[Bool, ProtoError]
    b = try read_u8!
    case b
    when 0_u8 then Ok(false)
    when 1_u8 then Ok(true)
    when _    then Err(ProtoError::InvalidEnumValue(b.to_u64))
    end
  end

  pub def read_u16! -> Result[UInt16, ProtoError]
    s = try read_exact!(2_u64)
    Ok(endian.read_le_u16(s, 0_u64))
  end

  pub def read_u32! -> Result[UInt32, ProtoError]
    s = try read_exact!(4_u64)
    Ok(endian.read_le_u32(s, 0_u64))
  end

  pub def read_i32! -> Result[Int32, ProtoError]
    s = try read_exact!(4_u64)
    Ok(endian.read_le_i32(s, 0_u64))
  end

  pub def read_u64! -> Result[UInt64, ProtoError]
    s = try read_exact!(8_u64)
    Ok(endian.read_le_u64(s, 0_u64))
  end

  pub def read_i64! -> Result[Int64, ProtoError]
    s = try read_exact!(8_u64)
    Ok(endian.read_le_i64(s, 0_u64))
  end

  pub def read_f32_bits! -> Result[UInt32, ProtoError]
    read_u32!
  end

  pub def read_handle! -> Result[handle.HeliosHandle, ProtoError]
    raw = try read_u64!
    Ok(handle.HeliosHandle.from_raw(raw))
  end

  pub def read_bytes_capped!(max_len: Size) -> Result[Bytes, ProtoError]
    len = (try read_u32!).to_u64
    if len > max_len
      return Err(ProtoError::CapExceeded(len, max_len))
    end
    read_exact!(len)
  end

  pub def read_bytes! -> Result[Bytes, ProtoError]
    read_bytes_capped!(MAX_CODEC_BYTES_LEN)
  end

  pub def read_str_capped!(max_len: Size) -> Result[String, ProtoError]
    raw = try read_bytes_capped!(max_len)
    if !valid_utf8_bytes?(raw)
      return Err(ProtoError::InvalidUtf8)
    end
    Ok(bytes_to_owned_string(raw))
  end

  pub def read_str! -> Result[String, ProtoError]
    read_str_capped!(MAX_CODEC_STRING_LEN)
  end

  pub def read_handle_array_capped!(max_count: Size) -> Result[Array[handle.HeliosHandle], ProtoError]
    count = (try read_u32!).to_u64
    hint = match capped_alloc_hint(count, remaining, max_count)
    when Some(h) then h
    when None    then return Err(ProtoError::CapExceeded(count, max_count))
    end
    mut out = Array[handle.HeliosHandle].with_capacity(hint)
    i: Size = 0_u64
    while i < count
      out.push!(try read_handle!)
      i += 1_u64
    end
    Ok(out)
  end

  pub def read_i32_array_capped!(max_count: Size) -> Result[Array[Int32], ProtoError]
    count = (try read_u32!).to_u64
    hint = match capped_alloc_hint(count, remaining, max_count)
    when Some(h) then h
    when None    then return Err(ProtoError::CapExceeded(count, max_count))
    end
    mut out = Array[Int32].with_capacity(hint)
    i: Size = 0_u64
    while i < count
      out.push!(try read_i32!)
      i += 1_u64
    end
    Ok(out)
  end

  pub def read_u32_array_capped!(max_count: Size) -> Result[Array[UInt32], ProtoError]
    count = (try read_u32!).to_u64
    hint = match capped_alloc_hint(count, remaining, max_count)
    when Some(h) then h
    when None    then return Err(ProtoError::CapExceeded(count, max_count))
    end
    mut out = Array[UInt32].with_capacity(hint)
    i: Size = 0_u64
    while i < count
      out.push!(try read_u32!)
      i += 1_u64
    end
    Ok(out)
  end
end

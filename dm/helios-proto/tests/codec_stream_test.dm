# Helios Protocol — Binary Codec & Stream Framing Test Suite
#
# Achieves 100% coverage of `src/codec.dm` and `src/stream.dm`, including
# primitive/array/string round-trips, strict RFC 3629 UTF-8 validation,
# zip-bomb cap rejection, CRC32C parity, pre-auth/post-auth limits,
# multi-packet streaming cursors, and malformed frame rejections.

module HeliosProtoCodecStreamTest

import std.test as test
import std.core.checksum as checksum
import src.handle as handle
import src.opcodes as opcodes
import src.codec as codec
import src.stream as stream

def test_codec_roundtrip_all_types!
  mut w = codec.BinWriter.with_capacity(128_u64)
  assert(w.empty?)
  test.eq!(w.len, 0_u64)

  h = match handle.HeliosHandle.pack(handle.HandleType::Buffer, 3_u8, 42_u16, 0x0001_ABCD_u32)
  when Some(v) then v
  when None
    assert(false)
    handle.HeliosHandle.null
  end

  w.write_u8!(0xAB_u8)
  w.write_bool!(false)
  w.write_bool!(true)
  w.write_u16!(0x1234_u16)
  w.write_u32!(0xDEAD_BEEF_u32)
  w.write_i32!(-123_456_i32)
  w.write_u64!(0x0102_0304_0506_0708_u64)
  w.write_i64!(-987_654_321_012_i64)
  w.write_f32_bits!(0x3F80_0000_u32) # 1.0f32
  w.write_handle!(h)
  assert(w.write_bytes!("raw-blob".as_bytes).ok?)
  assert(w.write_str!("hello-helios").ok?)

  mut hs = Array[handle.HeliosHandle].new
  hs.push!(h)
  hs.push!(handle.HeliosHandle.null)
  assert(w.write_handle_array!(hs).ok?)

  mut i32s = Array[Int32].new
  i32s.push!(-1_i32)
  i32s.push!(44_i32)
  assert(w.write_i32_array!(i32s).ok?)

  mut u32s = Array[UInt32].new
  u32s.push!(10_u32)
  u32s.push!(20_u32)
  assert(w.write_u32_array!(u32s).ok?)

  assert(!w.empty?)
  copy_arr = w.to_array
  test.eq!(copy_arr.size, w.len)

  mut r = codec.BinReader.from_bytes(copy_arr.as_bytes)
  test.eq!(r.position, 0_u64)
  test.eq!(r.remaining, copy_arr.size)

  match r.read_u8!
  when Ok(v)  then test.eq!(v, 0xAB_u8)
  when Err(_) then assert(false)
  end
  match r.read_bool!
  when Ok(v)  then assert(!v)
  when Err(_) then assert(false)
  end
  match r.read_bool!
  when Ok(v)  then assert(v)
  when Err(_) then assert(false)
  end
  match r.read_u16!
  when Ok(v)  then test.eq!(v, 0x1234_u16)
  when Err(_) then assert(false)
  end
  match r.read_u32!
  when Ok(v)  then test.eq!(v, 0xDEAD_BEEF_u32)
  when Err(_) then assert(false)
  end
  match r.read_i32!
  when Ok(v)  then test.eq!(v, -123_456_i32)
  when Err(_) then assert(false)
  end
  match r.read_u64!
  when Ok(v)  then test.eq!(v, 0x0102_0304_0506_0708_u64)
  when Err(_) then assert(false)
  end
  match r.read_i64!
  when Ok(v)  then test.eq!(v, -987_654_321_012_i64)
  when Err(_) then assert(false)
  end
  match r.read_f32_bits!
  when Ok(v)  then test.eq!(v, 0x3F80_0000_u32)
  when Err(_) then assert(false)
  end
  match r.read_handle!
  when Ok(v)  then test.eq!(v.raw, h.raw)
  when Err(_) then assert(false)
  end
  match r.read_bytes!
  when Ok(v)
    test.eq!(v.size, 8_u64)
    test.eq!(codec.bytes_to_owned_string(v), "raw-blob".to_string)
  when Err(_) then assert(false)
  end
  match r.read_str!
  when Ok(s)  then test.eq!(s, "hello-helios".to_string)
  when Err(_) then assert(false)
  end
  match r.read_handle_array_capped!(16_u64)
  when Ok(arr)
    test.eq!(arr.size, 2_u64)
    test.eq!(arr[0].raw, h.raw)
    assert(arr[1].null?)
  when Err(_) then assert(false)
  end
  match r.read_i32_array_capped!(16_u64)
  when Ok(arr)
    test.eq!(arr.size, 2_u64)
    test.eq!(arr[0], -1_i32)
    test.eq!(arr[1], 44_i32)
  when Err(_) then assert(false)
  end
  match r.read_u32_array_capped!(16_u64)
  when Ok(arr)
    test.eq!(arr.size, 2_u64)
    test.eq!(arr[0], 10_u32)
    test.eq!(arr[1], 20_u32)
  when Err(_) then assert(false)
  end

  assert(r.ensure_eof.ok?)
  test.eq!(r.remaining, 0_u64)

  # clear! resets writer cleanly
  w.clear!
  assert(w.empty?)
  test.eq!(w.len, 0_u64)
  puts("  [ok] codec roundtrip (all primitives, arrays, strings, handles, clear!)")
end

def test_codec_malformed_zip_bomb_and_utf8!
  # Verified helper bounds
  test.eq!(codec.reader_remaining(10_u64, 12_u64), 0_u64)
  test.eq!(codec.reader_remaining(10_u64, 4_u64), 6_u64)
  assert(codec.reader_can_advance?(10_u64, 4_u64, 6_u64))
  assert(!codec.reader_can_advance?(10_u64, 4_u64, 7_u64))
  assert(codec.reader_advance(10_u64, 4_u64, 6_u64).some?)
  assert(codec.reader_advance(10_u64, 4_u64, 7_u64).none?)
  match codec.capped_alloc_hint(500_u64, 4_u64, 1024_u64)
  when Some(h) then test.eq!(h, 4_u64)
  when None    then assert(false)
  end
  assert(codec.capped_alloc_hint(100_000_u64, 4_u64, codec.MAX_CODEC_ARRAY_LEN).none?)

  # 1. Forged zip-bomb array count of 100_000 on 4-byte buffer -> CapExceeded (no OOM)
  mut bw = codec.BinWriter.create
  bw.write_u32!(100_000_u32)
  mut r1 = codec.BinReader.from_bytes(bw.as_bytes)
  match r1.read_u32_array_capped!(codec.MAX_CODEC_ARRAY_LEN)
  when Err(codec.ProtoError::CapExceeded(len, cap))
    test.eq!(len, 100_000_u64)
    test.eq!(cap, codec.MAX_CODEC_ARRAY_LEN)
  when _ then assert(false)
  end

  # Also test handle & i32 array cap rejections
  mut r1b = codec.BinReader.from_bytes(bw.as_bytes)
  assert(r1b.read_handle_array_capped!(16_u64).err?)
  mut r1c = codec.BinReader.from_bytes(bw.as_bytes)
  assert(r1c.read_i32_array_capped!(16_u64).err?)

  # 2. Count under cap but buffer truncated -> UnexpectedEof without big allocation
  bw.clear!
  bw.write_u32!(500_u32)
  mut r2 = codec.BinReader.from_bytes(bw.as_bytes)
  match r2.read_handle_array_capped!(1024_u64)
  when Err(codec.ProtoError::UnexpectedEof(need, have))
    test.eq!(need, 8_u64)
    test.eq!(have, 0_u64)
  when _ then assert(false)
  end

  # 3. TrailingBytes detection
  bw.clear!
  bw.write_u16!(7_u16)
  mut r3 = codec.BinReader.from_bytes(bw.as_bytes)
  assert(r3.read_u8!.ok?)
  match r3.ensure_eof
  when Err(codec.ProtoError::TrailingBytes(rem)) then test.eq!(rem, 1_u64)
  when _ then assert(false)
  end

  # 4. Invalid bool byte (2) -> InvalidEnumValue
  bw.clear!
  bw.write_u8!(2_u8)
  mut r4 = codec.BinReader.from_bytes(bw.as_bytes)
  match r4.read_bool!
  when Err(codec.ProtoError::InvalidEnumValue(v)) then test.eq!(v, 2_u64)
  when _ then assert(false)
  end

  # 5. read_bytes_capped cap exceeded
  bw.clear!
  bw.write_u32!(50_u32)
  mut r5 = codec.BinReader.from_bytes(bw.as_bytes)
  match r5.read_bytes_capped!(16_u64)
  when Err(codec.ProtoError::CapExceeded(len, cap))
    test.eq!(len, 50_u64)
    test.eq!(cap, 16_u64)
  when _ then assert(false)
  end

  # 6. Strict RFC 3629 UTF-8 tests: valid 1/2/3/4-byte sequences & invalid rejections
  # Valid: "A" + U+00E9 (C3 A9) + U+20AC (E2 82 AC) + U+1F600 (F0 9F 98 80)
  mut good_utf8 = Array[UInt8].new
  good_utf8.push!(0x41_u8)
  good_utf8.push!(0xC3_u8); good_utf8.push!(0xA9_u8)
  good_utf8.push!(0xE2_u8); good_utf8.push!(0x82_u8); good_utf8.push!(0xAC_u8)
  good_utf8.push!(0xF0_u8); good_utf8.push!(0x9F_u8); good_utf8.push!(0x98_u8); good_utf8.push!(0x80_u8)
  assert(codec.valid_utf8_bytes?(good_utf8.as_bytes))

  # Invalid lead 0xFF 0xFE 0xFD
  mut bad_utf8 = Array[UInt8].new
  bad_utf8.push!(0xFF_u8); bad_utf8.push!(0xFE_u8); bad_utf8.push!(0xFD_u8)
  assert(!codec.valid_utf8_bytes?(bad_utf8.as_bytes))
  bw.clear!
  assert(bw.write_bytes!(bad_utf8.as_bytes).ok?)
  mut r6 = codec.BinReader.from_bytes(bw.as_bytes)
  match r6.read_str!
  when Err(codec.ProtoError::InvalidUtf8) then assert(true)
  when _ then assert(false)
  end

  # UTF-16 surrogate U+D800 (ED A0 80) must be rejected
  mut surr = Array[UInt8].new
  surr.push!(0xED_u8); surr.push!(0xA0_u8); surr.push!(0x80_u8)
  assert(!codec.valid_utf8_bytes?(surr.as_bytes))

  # Overlong 3-byte (E0 80 80) and 4-byte > U+10FFFF (F4 90 80 80) and truncated 2-byte (C3)
  mut over3 = Array[UInt8].new
  over3.push!(0xE0_u8); over3.push!(0x80_u8); over3.push!(0x80_u8)
  assert(!codec.valid_utf8_bytes?(over3.as_bytes))
  mut hi4 = Array[UInt8].new
  hi4.push!(0xF4_u8); hi4.push!(0x90_u8); hi4.push!(0x80_u8); hi4.push!(0x80_u8)
  assert(!codec.valid_utf8_bytes?(hi4.as_bytes))
  mut trunc2 = Array[UInt8].new
  trunc2.push!(0xC3_u8)
  assert(!codec.valid_utf8_bytes?(trunc2.as_bytes))
  assert(codec.bytes_to_owned_string("".as_bytes) == "".to_string)

  # Direct write_raw_bytes!, read_exact!, read_str_capped! checks
  bw.clear!
  bw.write_raw_bytes!("XYZ".as_bytes)
  assert(bw.write_str!("capped").ok?)
  mut r_dir = codec.BinReader.from_bytes(bw.as_bytes)
  match r_dir.read_exact!(3_u64)
  when Ok(raw3) then test.eq!(codec.bytes_to_owned_string(raw3), "XYZ".to_string)
  when Err(_)   then assert(false)
  end
  match r_dir.read_str_capped!(16_u64)
  when Ok(s)  then test.eq!(s, "capped".to_string)
  when Err(_) then assert(false)
  end
  assert(r_dir.read_exact!(1_u64).err?)

  puts("  [ok] codec malformed/zip-bomb/UTF-8 (CapExceeded, EOF, TrailingBytes, surrogates, overlong)")
end

def test_stream_framing_crc32c_and_rejections!
  # CRC32C check vectors matching Rust `helios_shm::crc32c`
  test.eq!(checksum.crc32c("123456789".as_bytes), 0xE306_9283_u32)
  test.eq!(checksum.crc32c("helios-proto".as_bytes), 0x928A_EFEE_u32)

  # Golden vector stream encode + zero-copy decode
  wire = match stream.encode_stream_packet(
    opcodes.OP_WSI_CREATE_SWAPCHAIN,
    opcodes.FLAG_SYNC_REPLY,
    99_u64,
    1_u64,
    "helios-proto".as_bytes,
    true
  )
  when Ok(v)  then v
  when Err(_)
    assert(false)
    Array[UInt8].new
  end
  test.eq!(wire.size, 44_u64)
  # Verify exact CRC bytes at offsets 28..32 (0x928AEFEE LE = 238, 239, 138, 146)
  test.eq!(wire[28], 238_u8)
  test.eq!(wire[29], 239_u8)
  test.eq!(wire[30], 138_u8)
  test.eq!(wire[31], 146_u8)

  match stream.decode_stream_packet_view(wire.as_bytes, stream.DEFAULT_POST_AUTH_LIMIT, true)
  when Ok(frame)
    hdr = frame.header
    test.eq!(hdr.opcode, opcodes.OP_WSI_CREATE_SWAPCHAIN)
    test.eq!(hdr.flags, opcodes.FLAG_SYNC_REPLY)
    test.eq!(hdr.seq_id, 99_u64)
    test.eq!(hdr.context_id, 1_u64)
    test.eq!(hdr.payload_len, 12_u32)
    test.eq!(hdr.crc32c, 0x928A_EFEE_u32)
    test.eq!(codec.bytes_to_owned_string(frame.payload), "helios-proto".to_string)
  when Err(_) then assert(false)
  end

  # Multi-packet stream decoding via decode_stream_packet_at
  wire2 = match stream.encode_stream_packet(
    opcodes.OP_CTRL_PING,
    0_u16,
    100_u64,
    1_u64,
    "".as_bytes,
    false
  )
  when Ok(v)  then v
  when Err(_)
    assert(false)
    Array[UInt8].new
  end
  mut combined = wire.as_bytes.to_array
  i: Size = 0_u64
  while i < wire2.size
    combined.push!(wire2[i])
    i += 1_u64
  end
  match stream.decode_stream_packet_at(combined.as_bytes, 0_u64, stream.DEFAULT_POST_AUTH_LIMIT, true)
  when Ok(step1)
    test.eq!(step1.header.seq_id, 99_u64)
    test.eq!(step1.next_offset, 44_u64)
    match stream.decode_stream_packet_at(combined.as_bytes, step1.next_offset, stream.DEFAULT_POST_AUTH_LIMIT, false)
    when Ok(step2)
      test.eq!(step2.header.opcode, opcodes.OP_CTRL_PING)
      test.eq!(step2.header.seq_id, 100_u64)
      test.eq!(step2.payload.size, 0_u64)
      test.eq!(step2.next_offset, combined.size)
    when Err(_) then assert(false)
    end
  when Err(_) then assert(false)
  end

  # Corrupt payload byte -> CRC mismatch rejection
  mut bad_crc = wire.as_bytes.to_array
  bad_crc[32] = bad_crc[32] ^ 0xFF_u8
  match stream.decode_stream_packet_view(bad_crc.as_bytes, stream.DEFAULT_POST_AUTH_LIMIT, true)
  when Err(codec.ProtoError::StreamFraming(c)) then test.eq!(c, codec.FRAME_ERR_CRC_MISMATCH)
  when _ then assert(false)
  end

  # Zero CRC with enforce_crc=true on non-empty payload -> CRC mismatch rejection
  nocrc_wire = match stream.encode_stream_packet(
    opcodes.OP_CTRL_PING,
    0_u16,
    5_u64,
    0_u64,
    "abc".as_bytes,
    false
  )
  when Ok(v)  then v
  when Err(_)
    assert(false)
    Array[UInt8].new
  end
  assert(stream.decode_stream_packet_view(nocrc_wire.as_bytes, stream.DEFAULT_POST_AUTH_LIMIT, false).ok?)
  assert(stream.decode_stream_packet_view(nocrc_wire.as_bytes, stream.DEFAULT_POST_AUTH_LIMIT, true).err?)

  # Stream encode forbids OP_NOP_PAD and FLAG_BULK_REF
  match stream.encode_stream_packet(opcodes.OP_NOP_PAD, 0_u16, 1_u64, 0_u64, "".as_bytes, false)
  when Err(codec.ProtoError::StreamFraming(c)) then test.eq!(c, codec.FRAME_ERR_NOP_PAD)
  when _ then assert(false)
  end
  match stream.encode_stream_packet(opcodes.OP_CTRL_PING, opcodes.FLAG_BULK_REF, 1_u64, 0_u64, "".as_bytes, false)
  when Err(codec.ProtoError::StreamFraming(c)) then test.eq!(c, codec.FRAME_ERR_BULK_REF)
  when _ then assert(false)
  end

  # Stream decode forbids OP_NOP_PAD, FLAG_BULK_REF, mismatched total_len, truncated header/payload
  mut forged_nop = wire2.as_bytes.to_array
  forged_nop[4] = 0_u8; forged_nop[5] = 0_u8
  match stream.decode_stream_packet_view(forged_nop.as_bytes, stream.DEFAULT_POST_AUTH_LIMIT, false)
  when Err(codec.ProtoError::StreamFraming(c)) then test.eq!(c, codec.FRAME_ERR_NOP_PAD)
  when _ then assert(false)
  end

  mut forged_bulk = wire2.as_bytes.to_array
  forged_bulk[6] = 2_u8; forged_bulk[7] = 0_u8
  match stream.decode_stream_packet_view(forged_bulk.as_bytes, stream.DEFAULT_POST_AUTH_LIMIT, false)
  when Err(codec.ProtoError::StreamFraming(c)) then test.eq!(c, codec.FRAME_ERR_BULK_REF)
  when _ then assert(false)
  end

  mut forged_len = wire.as_bytes.to_array
  forged_len[0] = 48_u8 # mismatch with 32 + 12 = 44
  match stream.decode_stream_packet_view(forged_len.as_bytes, stream.DEFAULT_POST_AUTH_LIMIT, false)
  when Err(codec.ProtoError::StreamFraming(c)) then test.eq!(c, codec.FRAME_ERR_LENGTH)
  when _ then assert(false)
  end

  # Truncated header (16 bytes) and truncated payload (40 of 44 bytes)
  assert(stream.decode_stream_packet_view(wire.as_bytes[0_u64...16_u64], stream.DEFAULT_POST_AUTH_LIMIT, false).err?)
  assert(stream.decode_stream_packet_view(wire.as_bytes[0_u64...40_u64], stream.DEFAULT_POST_AUTH_LIMIT, false).err?)

  # Pre-auth limit (16 KiB) rejects 20 KiB packet, post-auth limit (64 MiB) accepts it
  mut big_payload = Array[UInt8].new
  big_payload.resize!(20_480_u64)
  big_wire = match stream.encode_stream_packet(
    opcodes.OP_CTRL_AUTH_HELLO,
    0_u16,
    1_u64,
    0_u64,
    big_payload.as_bytes,
    false
  )
  when Ok(v)  then v
  when Err(_)
    assert(false)
    Array[UInt8].new
  end
  assert(stream.decode_stream_packet_view(big_wire.as_bytes, stream.DEFAULT_PRE_AUTH_LIMIT, false).err?)
  assert(stream.decode_stream_packet_view(big_wire.as_bytes, stream.DEFAULT_POST_AUTH_LIMIT, false).ok?)

  # Direct verified stream kernel checks
  assert(stream.stream_encode_allowed?(opcodes.OP_CTRL_PING, 0_u16, 128_u64))
  assert(!stream.stream_encode_allowed?(opcodes.OP_NOP_PAD, 0_u16, 0_u64))
  assert(!stream.stream_encode_allowed?(opcodes.OP_CTRL_PING, opcodes.FLAG_BULK_REF, 0_u64))
  test.eq!(stream.stream_wire_frame_len(12_u64), 44_u64)
  assert(stream.stream_slice_in_bounds?(44_u64, 0_u64, 44_u64))
  assert(!stream.stream_slice_in_bounds?(40_u64, 0_u64, 44_u64))

  puts("  [ok] stream framing (CRC32C golden vector, multi-packet, pre-auth cap, NOP/BULK/EOF rejections)")
end

def main
  puts("=== Helios Protocol Codec & Stream Framing Test Suite ===")
  test_codec_roundtrip_all_types!
  test_codec_malformed_zip_bomb_and_utf8!
  test_stream_framing_crc32c_and_rejections!
  puts("OK all codec & stream tests passed")
end

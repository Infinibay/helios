# Helios Protocol — `HCMD` Zero-Copy Binary Command Stream Test Suite
#
# Achieves 100% coverage of `src/cmd_stream.dm`, including C ABI layout checks,
# golden 40-byte Rust parity vector, primary + secondary stream splicing,
# variable-length viewport/bytes records, verified loop/alignment kernels,
# and all malformed stream rejection paths.

module HeliosProtoCmdStreamTest

import std.test as test
import src.handle as handle
import src.codec as codec
import src.cmd_stream as cmd

def test_hcmd_abi_and_golden_vector!
  test.eq!(Mem.size_of[cmd.CmdStreamHeader](), 16_u64)
  test.eq!(Mem.align_of[cmd.CmdStreamHeader](), 4_u64)
  test.eq!(Mem.size_of[cmd.CmdRecordHeader](), 8_u64)
  test.eq!(Mem.align_of[cmd.CmdRecordHeader](), 4_u64)
  test.eq!(Mem.size_of[cmd.CmdDrawArgs](), 16_u64)
  test.eq!(Mem.size_of[cmd.CmdDrawIndexedArgs](), 24_u64)
  test.eq!(Mem.size_of[cmd.CmdDispatchArgs](), 16_u64)
  test.eq!(Mem.size_of[cmd.CmdBindPipelineArgs](), 16_u64)
  test.eq!(Mem.size_of[cmd.CmdViewportPod](), 24_u64)
  test.eq!(Mem.size_of[cmd.CmdRect2DPod](), 16_u64)

  # Verified helper checks
  assert(cmd.hcmd_magic_valid?(0x48_u8, 0x43_u8, 0x4D_u8, 0x44_u8))
  assert(!cmd.hcmd_magic_valid?(0x48_u8, 0x43_u8, 0x4D_u8, 0x00_u8))
  assert(cmd.hcmd_stream_len_valid?(40_u64, 40_u64))
  assert(!cmd.hcmd_stream_len_valid?(12_u64, 12_u64))
  test.eq!(cmd.hcmd_pad_bytes_8(0_u64), 0_u64)
  test.eq!(cmd.hcmd_pad_bytes_8(3_u64), 5_u64)
  test.eq!(cmd.hcmd_walk_uniform_records(3_u64, 16_u64), 88_u64)
  assert(cmd.hcmd_op_valid?(cmd.CMD_OP_DRAW))
  assert(cmd.hcmd_op_valid?(cmd.CMD_OP_SET_RT_PIPELINE_STACK_SIZE))
  assert(!cmd.hcmd_op_valid?(0_u16))
  assert(!cmd.hcmd_op_valid?(0x007C_u16))
  match cmd.hcmd_slice_advance(0_u64, 5_u64, 16_u64)
  when Some(p) then test.eq!(p, 8_u64)
  when None    then assert(false)
  end
  match cmd.hcmd_slice_advance(0_u64, 5_u64, 6_u64)
  when Some(p) then test.eq!(p, 6_u64)
  when None    then assert(false)
  end
  assert(cmd.hcmd_slice_advance(0_u64, 10_u64, 6_u64).none?)
  match cmd.hcmd_next_record_pos(16_u64, 5_u64, 40_u64)
  when Some(np) then test.eq!(np, 32_u64)
  when None     then assert(false)
  end
  assert(cmd.hcmd_next_record_pos(16_u64, 30_u64, 40_u64).none?)

  # Direct reset!, push_raw_record!, pad_to_8! checks
  mut w_raw = cmd.CmdStreamWriter.create(0_u16)
  w_raw.push_raw_record!(cmd.CMD_OP_END_RENDERING, 0_u16, "abc".as_bytes)
  w_raw.pad_to_8!
  test.eq!(w_raw.cmd_count, 1_u32)
  test.eq!(w_raw.byte_len, 32_u64)
  w_raw.reset!(cmd.HCMD_FLAG_SECONDARY)
  test.eq!(w_raw.cmd_count, 0_u32)
  test.eq!(w_raw.byte_len, 16_u64)

  # Exact 40-byte golden vector matching Rust CmdStreamWriter:
  # flags=HCMD_FLAG_DYNAMIC_RENDERING(2), 1x CmdDrawArgs(36, 2, 0, 1)
  mut w = cmd.CmdStreamWriter.create(cmd.HCMD_FLAG_DYNAMIC_RENDERING)
  w.push_draw!(0_u16, cmd.CmdDrawArgs.new(
    vertex_count: 36_u32,
    instance_count: 2_u32,
    first_vertex: 0_u32,
    first_instance: 1_u32
  ))
  bytes = w.finish!
  test.eq!(bytes.size, 40_u64)

  # Magic "HCMD" (72, 67, 77, 68), version=1, flags=2, cmd_count=1, total_bytes=40
  test.eq!(bytes.byte_at(0_u64), 72_u8)
  test.eq!(bytes.byte_at(1_u64), 67_u8)
  test.eq!(bytes.byte_at(2_u64), 77_u8)
  test.eq!(bytes.byte_at(3_u64), 68_u8)
  test.eq!(bytes.byte_at(4_u64), 1_u8);  test.eq!(bytes.byte_at(5_u64), 0_u8)
  test.eq!(bytes.byte_at(6_u64), 2_u8);  test.eq!(bytes.byte_at(7_u64), 0_u8)
  test.eq!(bytes.byte_at(8_u64), 1_u8);  test.eq!(bytes.byte_at(12_u64), 40_u8)
  # Record header: opcode=1, flags=0, payload_len=16
  test.eq!(bytes.byte_at(16_u64), 1_u8); test.eq!(bytes.byte_at(20_u64), 16_u8)
  # CmdDrawArgs: 36, 2, 0, 1
  test.eq!(bytes.byte_at(24_u64), 36_u8)
  test.eq!(bytes.byte_at(28_u64), 2_u8)
  test.eq!(bytes.byte_at(32_u64), 0_u8)
  test.eq!(bytes.byte_at(36_u64), 1_u8)

  puts("  [ok] hcmd ABI, verified kernels & 40-byte Rust golden vector")
end

def test_hcmd_splice_and_zero_copy_reader!
  # Build secondary stream with DYNAMIC_RENDERING flag + DRAW + DRAW_INDEXED
  mut sec = cmd.CmdStreamWriter.create(cmd.HCMD_FLAG_SECONDARY | cmd.HCMD_FLAG_DYNAMIC_RENDERING)
  sec.push_draw!(0_u16, cmd.CmdDrawArgs.new(
    vertex_count: 36_u32,
    instance_count: 2_u32,
    first_vertex: 0_u32,
    first_instance: 1_u32
  ))
  sec.push_draw_indexed!(1_u16, cmd.CmdDrawIndexedArgs.new(
    index_count: 108_u32,
    instance_count: 1_u32,
    first_index: 6_u32,
    vertex_offset: -4_i32,
    first_instance: 0_u32,
    _pad: 0_u32
  ))
  sec_arr = sec.finish!.to_array
  test.eq!(sec.cmd_count, 2_u32)

  # Build primary stream with BIND_PIPELINE, DISPATCH, SET_VIEWPORT_WITH_COUNT, raw bytes record, and splice
  mut pri = cmd.CmdStreamWriter.create(0_u16)
  pri.mark_flag!(0_u16)
  pipe_h = match handle.HeliosHandle.pack(handle.HandleType::Pipeline, 0_u8, 1_u16, 7_u32)
  when Some(v) then v
  when None
    assert(false)
    handle.HeliosHandle.null
  end
  pri.push_bind_pipeline!(0_u16, cmd.CmdBindPipelineArgs.new(
    pipeline: pipe_h,
    bind_point: 0_u32,
    _pad: 0_u32
  ))
  pri.push_dispatch!(0_u16, cmd.CmdDispatchArgs.new(
    group_count_x: 16_u32,
    group_count_y: 8_u32,
    group_count_z: 1_u32,
    _pad: 0_u32
  ))

  mut vps = Array[cmd.CmdViewportPod].new
  vps.push!(cmd.CmdViewportPod.new(
    x_bits: 0_u32,
    y_bits: 0_u32,
    width_bits: 0x44F0_0000_u32,  # 1920.0f32
    height_bits: 0x4487_0000_u32, # 1080.0f32
    min_depth_bits: 0_u32,
    max_depth_bits: 0x3F80_0000_u32
  ))
  vps.push!(cmd.CmdViewportPod.new(
    x_bits: 0_u32,
    y_bits: 0_u32,
    width_bits: 0x4470_0000_u32,  # 960.0f32
    height_bits: 0x4407_0000_u32, # 540.0f32
    min_depth_bits: 0_u32,
    max_depth_bits: 0x3F80_0000_u32
  ))
  pri.push_viewports!(0_u16, vps)
  pri.push_bytes_record!(cmd.CMD_OP_UPDATE_BUFFER, 0_u16, "hello".as_bytes) # 5 bytes -> padded to 8
  assert(pri.splice_secondary!(sec_arr.as_bytes).ok?)

  finished = pri.finish!.to_array
  test.eq!(pri.cmd_count, 6_u32)
  assert((pri.flags & cmd.HCMD_FLAG_DYNAMIC_RENDERING) != 0_u16)
  test.eq!(pri.byte_len, finished.size)

  # Zero-copy decode all 6 records
  mut reader = match cmd.CmdStreamReader.from_bytes(finished.as_bytes)
  when Ok(r)  then r
  when Err(_)
    assert(false)
    return
  end
  test.eq!(reader.header.cmd_count, 6_u32)
  test.eq!(reader.remaining_cmds, 6_u32)
  assert((reader.header.flags & cmd.HCMD_FLAG_DYNAMIC_RENDERING) != 0_u16)

  # 1. BIND_PIPELINE
  match reader.next_record!
  when Ok(Some(rec))
    test.eq!(rec.header.opcode, cmd.CMD_OP_BIND_PIPELINE)
    mut rr = cmd.CmdRecordReader.from_bytes(rec.payload)
    match rr.read_bind_pipeline_args!
    when Ok(bp)
      test.eq!(bp.pipeline.raw, pipe_h.raw)
      test.eq!(bp.bind_point, 0_u32)
    when Err(_) then assert(false)
    end
  when _ then assert(false)
  end

  # 2. DISPATCH
  match reader.next_record!
  when Ok(Some(rec))
    test.eq!(rec.header.opcode, cmd.CMD_OP_DISPATCH)
    mut rr = cmd.CmdRecordReader.from_bytes(rec.payload)
    match rr.read_dispatch_args!
    when Ok(da)
      test.eq!(da.group_count_x, 16_u32)
      test.eq!(da.group_count_y, 8_u32)
      test.eq!(da.group_count_z, 1_u32)
    when Err(_) then assert(false)
    end
  when _ then assert(false)
  end

  # 3. SET_VIEWPORT_WITH_COUNT
  match reader.next_record!
  when Ok(Some(rec))
    test.eq!(rec.header.opcode, cmd.CMD_OP_SET_VIEWPORT_WITH_COUNT)
    mut rr = cmd.CmdRecordReader.from_bytes(rec.payload)
    match rr.read_viewports!(16_u64)
    when Ok(out_vps)
      test.eq!(out_vps.size, 2_u64)
      test.eq!(out_vps[0].width_bits, 0x44F0_0000_u32)
      test.eq!(out_vps[1].height_bits, 0x4407_0000_u32)
    when Err(_) then assert(false)
    end
  when _ then assert(false)
  end

  # 4. UPDATE_BUFFER raw bytes
  match reader.next_record!
  when Ok(Some(rec))
    test.eq!(rec.header.opcode, cmd.CMD_OP_UPDATE_BUFFER)
    mut rr = cmd.CmdRecordReader.from_bytes(rec.payload)
    match rr.read_bytes!(64_u64)
    when Ok(raw_b)
      test.eq!(codec.bytes_to_owned_string(raw_b), "hello".to_string)
    when Err(_) then assert(false)
    end
  when _ then assert(false)
  end

  # 5. Spliced DRAW
  match reader.next_record!
  when Ok(Some(rec))
    test.eq!(rec.header.opcode, cmd.CMD_OP_DRAW)
    mut rr = cmd.CmdRecordReader.from_bytes(rec.payload)
    match rr.read_draw_args!
    when Ok(d)
      test.eq!(d.vertex_count, 36_u32)
      test.eq!(d.instance_count, 2_u32)
      test.eq!(d.first_instance, 1_u32)
    when Err(_) then assert(false)
    end
  when _ then assert(false)
  end

  # 6. Spliced DRAW_INDEXED
  match reader.next_record!
  when Ok(Some(rec))
    test.eq!(rec.header.opcode, cmd.CMD_OP_DRAW_INDEXED)
    test.eq!(rec.header.flags, 1_u16)
    mut rr = cmd.CmdRecordReader.from_bytes(rec.payload)
    match rr.read_draw_indexed_args!
    when Ok(di)
      test.eq!(di.index_count, 108_u32)
      test.eq!(di.vertex_offset, -4_i32)
    when Err(_) then assert(false)
    end
  when _ then assert(false)
  end

  # EOF reached cleanly
  match reader.next_record!
  when Ok(None) then assert(true)
  when _        then assert(false)
  end

  puts("  [ok] hcmd primary + secondary splice + zero-copy CmdStreamReader/CmdRecordReader")
end

def test_hcmd_malformed_rejections!
  # 1. Too short (< 16 B) & unaligned (20 B)
  mut short_buf = Array[UInt8].new
  short_buf.resize!(8_u64)
  assert(cmd.CmdStreamReader.from_bytes(short_buf.as_bytes).err?)

  mut unaligned = Array[UInt8].new
  unaligned.resize!(20_u64)
  match cmd.CmdStreamReader.from_bytes(unaligned.as_bytes)
  when Err(codec.ProtoError::Unaligned) then assert(true)
  when _ then assert(false)
  end

  # 2. Bad magic
  mut bad_magic = cmd.CmdStreamWriter.create(0_u16).finish!.to_array
  bad_magic[0] = 0x58_u8
  match cmd.CmdStreamReader.from_bytes(bad_magic.as_bytes)
  when Err(codec.ProtoError::InvalidMagic) then assert(true)
  when _ then assert(false)
  end

  # 3. Unsupported version
  mut bad_ver = cmd.CmdStreamWriter.create(0_u16).finish!.to_array
  bad_ver[4] = 9_u8
  match cmd.CmdStreamReader.from_bytes(bad_ver.as_bytes)
  when Err(codec.ProtoError::UnsupportedVersion(v)) then test.eq!(v, 9_u32)
  when _ then assert(false)
  end

  # 4. Mismatched total_bytes
  mut bad_tot = cmd.CmdStreamWriter.create(0_u16).finish!.to_array
  bad_tot[12] = 64_u8
  assert(cmd.CmdStreamReader.from_bytes(bad_tot.as_bytes).err?)

  # 5. Trailing bytes when cmd_count == 0
  mut w_trail = cmd.CmdStreamWriter.create(0_u16)
  w_trail.push_draw!(0_u16, cmd.CmdDrawArgs.new(vertex_count: 3_u32, instance_count: 1_u32, first_vertex: 0_u32, first_instance: 0_u32))
  mut trail_arr = w_trail.finish!.to_array
  trail_arr[8] = 0_u8 # forge cmd_count = 0 while total_bytes = 40
  match cmd.CmdStreamReader.from_bytes(trail_arr.as_bytes)
  when Ok(r0)
    mut r_trail = r0
    match r_trail.next_record!
    when Err(codec.ProtoError::TrailingBytes(rem)) then test.eq!(rem, 24_u64)
    when _ then assert(false)
    end
  when Err(_) then assert(false)
  end

  # 6. Truncated record payload (forged payload_len > remaining)
  mut bad_rec = w_trail.finish!.to_array
  bad_rec[20] = 200_u8 # forge payload_len = 200 inside 40B stream
  match cmd.CmdStreamReader.from_bytes(bad_rec.as_bytes)
  when Ok(r0)
    mut r_bad = r0
    assert(r_bad.next_record!.err?)
  when Err(_) then assert(false)
  end

  # 7. Secondary splice rejections (short, bad magic, bad version, bad total)
  mut target = cmd.CmdStreamWriter.create(0_u16)
  assert(target.splice_secondary!(short_buf.as_bytes).err?)
  assert(target.splice_secondary!(bad_magic.as_bytes).err?)
  assert(target.splice_secondary!(bad_ver.as_bytes).err?)
  assert(target.splice_secondary!(bad_tot.as_bytes).err?)

  # 8. CmdRecordReader short-buffer and CapExceeded rejections
  mut tiny = Array[UInt8].new
  tiny.push!(1_u8); tiny.push!(0_u8)
  mut rr_tiny = cmd.CmdRecordReader.from_bytes(tiny.as_bytes)
  assert(rr_tiny.read_u32!.err?)
  assert(rr_tiny.read_u64!.err?)
  assert(rr_tiny.read_draw_args!.err?)
  assert(rr_tiny.read_draw_indexed_args!.err?)
  assert(rr_tiny.read_dispatch_args!.err?)
  assert(rr_tiny.read_bind_pipeline_args!.err?)
  assert(cmd.CmdStreamHeader.from_le_bytes(tiny.as_bytes).err?)
  assert(cmd.CmdRecordHeader.from_le_bytes(tiny.as_bytes).err?)
  assert(cmd.CmdDrawArgs.from_le_bytes(tiny.as_bytes).err?)
  assert(cmd.CmdDrawIndexedArgs.from_le_bytes(tiny.as_bytes).err?)
  assert(cmd.CmdDispatchArgs.from_le_bytes(tiny.as_bytes).err?)
  assert(cmd.CmdBindPipelineArgs.from_le_bytes(tiny.as_bytes).err?)
  assert(cmd.CmdViewportPod.from_le_bytes(tiny.as_bytes).err?)

  # CapExceeded on read_viewports! and read_bytes!
  mut bw = codec.BinWriter.create
  bw.write_u32!(100_u32)
  bw.write_u32!(0_u32)
  mut rr_cap1 = cmd.CmdRecordReader.from_bytes(bw.as_bytes)
  assert(rr_cap1.read_viewports!(8_u64).err?)
  mut rr_cap2 = cmd.CmdRecordReader.from_bytes(bw.as_bytes)
  assert(rr_cap2.read_bytes!(16_u64).err?)
  # read_u64! success path
  mut rr_u64 = cmd.CmdRecordReader.from_bytes(bw.as_bytes)
  match rr_u64.read_u64!
  when Ok(v)  then test.eq!(v, 100_u64)
  when Err(_) then assert(false)
  end

  puts("  [ok] hcmd malformed stream & record rejections (magic, version, alignment, EOF, cap)")
end

def main
  puts("=== Helios Protocol HCMD Command Stream Test Suite ===")
  test_hcmd_abi_and_golden_vector!
  test_hcmd_splice_and_zero_copy_reader!
  test_hcmd_malformed_rejections!
  puts("OK all HCMD command stream tests passed")
end

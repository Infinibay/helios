# Helios Vulkan 1.3 ICD — Generational Handle Table, Sync Slots & HCMD CmdRecorder Test Suite

module HeliosVkIcdHandlesCmdTest

import std.test as test
import helios_proto.handle as ph
import helios_proto.cmd_stream as cs
import src.shadow_core as sc
import src.handles as h
import src.memory as mem
import src.cmd_recorder as cmd

def make_consumed(q0: UInt64, q1: UInt64) -> Array[UInt64]
  mut c = Array[UInt64].new
  c.push!(q0)
  c.push!(q1)
  c
end

def test_handles_slots_quarantine_and_metadata!
  # H3 fence epoch monotonicity & sync slot bounds
  test.eq!(h.fence_next_expected_epoch(0_u64), 1_u64)
  test.eq!(h.fence_next_expected_epoch(99_u64), 100_u64)
  assert(h.sync_slot_in_range?(10_u64, 0_u64, 384_u64))
  assert(!h.sync_slot_in_range?(384_u64, 0_u64, 384_u64))

  # C1 DeviceSlotAllocator: strictly 1..=255, slot 0 reserved invalid
  mut dsa = h.DeviceSlotAllocator.create
  test.eq!(dsa.active_count, 0_u64)
  i = 0
  while i < 255
    s = dsa.try_alloc! or do assert(false); return end
    assert(s >= 1_u8)
    i += 1
  end
  test.eq!(dsa.active_count, 255_u64)
  assert(dsa.try_alloc!.none?)
  dsa.free!(0_u8) # ignored safely
  test.eq!(dsa.active_count, 255_u64)
  dsa.free!(13_u8)
  test.eq!(dsa.active_count, 254_u64)
  reused = dsa.try_alloc! or do assert(false); return end
  test.eq!(reused, 13_u8)

  # OriginStamp & FenceState
  z = h.OriginStamp.zero
  assert(z.eq?(h.OriginStamp.zero))
  fs = h.FenceState.create(5_u16, 6_u64, true, z)
  test.eq!(fs.sync_slot, 5_u16)
  test.eq!(fs.expected_epoch, 7_u64)

  # TypeAllocator quarantine & generation recycling (proves gen increments 1 -> 2, stale handle rejected!)
  mut ta = h.TypeAllocator.create(ph.HandleType::Buffer, 1_u8, 64_u64)
  c0 = make_consumed(0_u64, 0_u64)
  h1 = ta.alloc!(c0) or do assert(false); return end
  assert(ta.free_quarantined!(h1, 0_u16, 10_u64))
  assert(!ta.free_quarantined!(h1, 0_u16, 11_u64)) # Stale generation rejected!
  test.eq!(ta.quarantined_len, 1_u64)
  ta.drain_quarantine!(make_consumed(9_u64, 0_u64))
  test.eq!(ta.quarantined_len, 1_u64)
  ta.drain_quarantine!(make_consumed(10_u64, 0_u64))
  test.eq!(ta.quarantined_len, 0_u64)
  h2 = ta.alloc!(make_consumed(10_u64, 0_u64)) or do assert(false); return end
  vh2 = h2.validate(ph.HandleType::Buffer, 1_u8) or do assert(false); return end
  test.eq!(vh2.slot_index, 0_u32)
  test.eq!(vh2.generation, 2_u16)

  # SharedSyncSlotPool disjoint ranges (draining at seq=20 recycles slot 16 LIFO!)
  mut sp = h.SharedSyncSlotPool.create(16_u16, 32_u16)
  sl0 = sp.alloc!
  test.eq!(sl0, 16_u16)
  sp.free_quarantined!(sl0, 0_u16, 20_u64)
  sp.drain_quarantine!(make_consumed(19_u64, 0_u64))
  sl1 = sp.alloc_with_consumed!(make_consumed(20_u64, 0_u64))
  test.eq!(sl1, 16_u16)
  sp.free_immediate!(sl1)

  # DeviceHandleTable full lifecycle
  mut tbl_def = h.DeviceHandleTable.create(2_u8)
  test.eq!(tbl_def.device_slot, 2_u8)
  mut tbl = h.DeviceHandleTable.create_with_sync_slot_range(3_u8, 64_u16, 128_u16)
  test.eq!(tbl.device_slot, 3_u8)

  buf_h = tbl.alloc!(ph.HandleType::Buffer, c0) or do assert(false); return end
  tbl.stamp_origin!(buf_h, 0_u16, 42_u64)
  orig = tbl.origin_of(buf_h) or do assert(false); return end
  test.eq!(orig.origin_queue, 0_u16)
  test.eq!(orig.origin_seq, 42_u64)

  tbl.register_buffer!(h.BufferMeta.new(
    handle_raw: buf_h.raw,
    size: 4096_u64,
    usage: 0x20_u32,
    flags: 0_u32,
    bound_memory_raw: 0_u64,
    bound_offset: 0_u64,
    has_device_address: false,
    cached_device_address: 0_u64,
    origin: z
  ))
  assert(tbl.bind_buffer_memory!(buf_h.raw, 999_u64, 256_u64))
  bm = tbl.get_buffer(buf_h.raw) or do assert(false); return end
  test.eq!(bm.bound_memory_raw, 999_u64)
  test.eq!(bm.bound_offset, 256_u64)

  bv_h = tbl.alloc!(ph.HandleType::BufferView, c0) or do assert(false); return end
  tbl.register_buffer_view!(h.BufferViewMeta.new(
    handle_raw: bv_h.raw,
    buffer_raw: buf_h.raw,
    offset: 128_u64,
    range: 512_u64
  ))
  bvm = tbl.get_buffer_view(bv_h.raw) or do assert(false); return end
  test.eq!(bvm.range, 512_u64)

  # Sync slot delegation on DeviceHandleTable (draining at seq=5 recycles slot 64 LIFO!)
  ds0 = tbl.alloc_sync_slot!
  test.eq!(ds0, 64_u16)
  tbl.free_sync_slot_quarantined!(ds0, 0_u16, 5_u64)
  ds1 = tbl.alloc_sync_slot_with_consumed!(make_consumed(5_u64, 0_u64))
  test.eq!(ds1, 64_u16)
  tbl.free_sync_slot!(ds1)

  # Descriptor pool tracking & batch quarantine release
  pool_h = tbl.alloc!(ph.HandleType::DescriptorPool, c0) or do assert(false); return end
  dset_a = tbl.alloc!(ph.HandleType::DescriptorSet, c0) or do assert(false); return end
  dset_b = tbl.alloc!(ph.HandleType::DescriptorSet, c0) or do assert(false); return end
  tbl.track_pool_descriptor_set!(pool_h, dset_a)
  tbl.track_pool_descriptor_set!(pool_h, dset_b)
  released = tbl.release_pool_descriptor_sets!(pool_h, 0_u16, 77_u64)
  test.eq!(released, 2_u64)
  test.eq!(tbl.quarantined_count(ph.HandleType::DescriptorSet), 2_u64)
  assert(tbl.free_quarantined!(ph.HandleType::Buffer, buf_h, 0_u16, 88_u64))
  test.eq!(tbl.quarantined_count(ph.HandleType::Buffer), 1_u64)
end

def test_cmd_recorder_hcmd_write_ranges_and_timestamp_gating!
  # Verified lifecycle transitions
  assert(cmd.cmd_lifecycle_transition_valid?(cmd.CMD_STATE_INITIAL, cmd.CMD_STATE_RECORDING))
  assert(cmd.cmd_lifecycle_transition_valid?(cmd.CMD_STATE_RECORDING, cmd.CMD_STATE_EXECUTABLE))
  assert(cmd.cmd_lifecycle_transition_valid?(cmd.CMD_STATE_EXECUTABLE, cmd.CMD_STATE_PENDING))
  assert(cmd.cmd_lifecycle_transition_valid?(cmd.CMD_STATE_PENDING, cmd.CMD_STATE_EXECUTABLE))
  assert(!cmd.cmd_lifecycle_transition_valid?(cmd.CMD_STATE_INITIAL, cmd.CMD_STATE_PENDING))
  assert(!cmd.cmd_lifecycle_transition_valid?(cmd.CMD_STATE_RECORDING, cmd.CMD_STATE_PENDING))

  # Secondary command buffer recording + splicing into primary
  mut sec = cmd.CmdRecorder.create(true, sc.VK_QUEUE_GRAPHICS_BIT)
  assert(sec.begin!(0_u16))
  assert(sec.fill_buffer!(10_u64, 500_u64, 1024_u64, 256_u64, 0xDEADBEEF_u32))
  sec_bytes = sec.end_recording! or do assert(false); return end
  mut sec_writes = Array[cmd.GpuWriteRange].new
  if sw = sec.gpu_write_range_at(0_u64)
    sec_writes.push!(sw)
  end
  test.eq!(sec_writes.size, 1_u64)

  # Primary command buffer on GRAPHICS queue
  mut rec = cmd.CmdRecorder.create(false, sc.VK_QUEUE_GRAPHICS_BIT)
  test.eq!(rec.state, cmd.CMD_STATE_INITIAL)
  assert(rec.begin!(0_u16))
  test.eq!(rec.state, cmd.CMD_STATE_RECORDING)
  assert(rec.bind_pipeline!(0_u32, 777_u64))
  rec.bind_storage_descriptor_range!(888_u64, 0_u32, 500_u64, 0_u64, 256_u64)
  test.eq!(rec.storage_descriptor_count, 1_u64)

  assert(rec.begin_rendering!(0_u32, 0_i32, 0_i32, 1920_u32, 1080_u32, 1_u32))
  mut vps = Array[cs.CmdViewportPod].new
  vps.push!(cs.CmdViewportPod.new(
    x_bits: 0_u32, y_bits: 0_u32, width_bits: 0x44F00000_u32, height_bits: 0x44870000_u32,
    min_depth_bits: 0_u32, max_depth_bits: 0x3F800000_u32
  ))
  assert(rec.set_viewports!(vps))
  assert(rec.draw!(3_u32, 1_u32, 0_u32, 0_u32))
  assert(rec.draw_indexed!(6_u32, 1_u32, 0_u32, 0_i32, 0_u32))
  assert(rec.end_rendering!)
  assert(rec.dispatch!(8_u32, 8_u32, 1_u32))
  assert(rec.copy_buffer!(1_u64, 2_u64, 500_u64, 0_u64, 256_u64, 256_u64))
  mut upd = Array[UInt8].new
  upd.push!(1_u8); upd.push!(2_u8); upd.push!(3_u8); upd.push!(4_u8)
  assert(rec.update_buffer!(2_u64, 500_u64, 512_u64, upd))
  assert(rec.copy_query_pool_results!(30_u64, 0_u32, 4_u32, 2_u64, 500_u64, 768_u64, 8_u64, 0_u32))
  assert(rec.write_timestamp2!(1_u64, 30_u64, 0_u32))
  test.eq!(rec.timestamps_skipped, 0_u64)

  match rec.splice_secondary!(sec_bytes.as_bytes, sec_writes)
    when Ok(_)  then
    when Err(_) then assert(false)
  end
  rec.record_gpu_write!(500_u64, 2048_u64, 128_u64)
  assert(rec.cmd_count >= 12_u32)
  assert(rec.byte_len >= 16_u64)
  assert((rec.flags & cs.HCMD_FLAG_DYNAMIC_RENDERING) != 0_u16)
  assert(rec.gpu_write_range_count >= 8_u64)

  final_bytes = rec.end_recording! or do assert(false); return end
  hdr = cs.CmdStreamHeader.from_le_bytes(final_bytes.as_bytes) or do assert(false); return end
  assert(cs.hcmd_magic_valid?(hdr.magic[0], hdr.magic[1], hdr.magic[2], hdr.magic[3]))
  test.eq!(hdr.version, cs.HCMD_VERSION)
  test.eq!(hdr.total_bytes.to_u64, final_bytes.size)

  # Apply recorded GPU writes to GuestMemoryManager
  mut mgr = mem.GuestMemoryManager.create
  assert(mgr.allocate_shadow!(500_u64, 4096_u64, true, true))
  applied = rec.apply_recorded_writes_to_memory!(mut mgr)
  test.eq!(applied, rec.gpu_write_range_count)

  # Transition Executable -> Pending -> Executable -> Reset
  assert(rec.transition!(cmd.CMD_STATE_PENDING))
  assert(rec.transition!(cmd.CMD_STATE_EXECUTABLE))
  assert(rec.reset!)
  test.eq!(rec.state, cmd.CMD_STATE_INITIAL)

  # Transfer-only queue MUST skip vkCmdWriteTimestamp2!
  mut xfer = cmd.CmdRecorder.create(false, sc.VK_QUEUE_TRANSFER_BIT)
  assert(xfer.begin!(0_u16))
  assert(!xfer.write_timestamp2!(1_u64, 30_u64, 0_u32))
  test.eq!(xfer.timestamps_skipped, 1_u64)
  test.eq!(xfer.cmd_count, 0_u32)
end

def main -> Int32
  test_handles_slots_quarantine_and_metadata!
  test_cmd_recorder_hcmd_write_ranges_and_timestamp_gating!
  0_i32
end

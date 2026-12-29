# Helios Vulkan 1.3 ICD — HostShadow 256B Coherency, Xid-109 Non-Clobber,
# SuperSlabBuddy, Tier-2 SubPageBin & Cross-Module Composition Test Suite

module HeliosVkIcdShadowMemoryTest

import std.test as test
import std.os.ffi as ffi
import src.shadow_core as sc
import src.memory as mem
import src.main as m

def make_filled(n: UInt64, val: UInt8) -> Array[UInt8]
  mut out = Array[UInt8].with_capacity(n.to_size)
  i: UInt64 = 0_u64
  while i < n
    out.push!(val)
    i += 1_u64
  end
  out
end

def test_shadow_core_verified_kernels_and_table!
  test.eq!(sc.shadow_block_count(0_u64), 0_u64)
  test.eq!(sc.shadow_block_count(1_u64), 1_u64)
  test.eq!(sc.shadow_block_count(256_u64), 1_u64)
  test.eq!(sc.shadow_block_count(257_u64), 2_u64)
  test.eq!(sc.shadow_block_index(0_u64), 0_u64)
  test.eq!(sc.shadow_block_index(255_u64), 0_u64)
  test.eq!(sc.shadow_block_index(256_u64), 1_u64)
  test.eq!(sc.shadow_block_start(3_u64), 768_u64)
  test.eq!(sc.shadow_block_end(0_u64, 100_u64), 100_u64)
  test.eq!(sc.shadow_block_end(0_u64, 512_u64), 256_u64)

  # Effective range length (including VK_WHOLE_SIZE clamping & out-of-bounds None)
  match sc.shadow_effective_range_len(4096_u64, 256_u64, sc.VK_WHOLE_SIZE)
    when Some(v) then test.eq!(v, 3840_u64)
    when None    then assert(false)
  end
  match sc.shadow_effective_range_len(4096_u64, 512_u64, 128_u64)
    when Some(v) then test.eq!(v, 128_u64)
    when None    then assert(false)
  end
  assert(sc.shadow_effective_range_len(4096_u64, 4096_u64, 64_u64).none?)

  # Merge gap forced to 0 when pending GPU readbacks exist
  test.eq!(sc.shadow_effective_merge_gap(4096_u64, 0_u64), 4096_u64)
  test.eq!(sc.shadow_effective_merge_gap(4096_u64, 1_u64), 0_u64)

  # Non-clobber predicate (Xid 109 guard)
  assert(!sc.shadow_should_overwrite_block?(true, true))
  assert(sc.shadow_should_overwrite_block?(true, false))
  assert(sc.shadow_should_overwrite_block?(false, true))

  # Partial OS write-watch page clear safety
  assert(sc.shadow_clear_os_page_safe?(0_u64, 4096_u64, 0_u64, 4096_u64))
  assert(!sc.shadow_clear_os_page_safe?(256_u64, 4096_u64, 0_u64, 4096_u64))
  assert(!sc.shadow_clear_os_page_safe?(0_u64, 3840_u64, 0_u64, 4096_u64))

  # Strict submit order & timestamp gating
  assert(sc.shadow_submit_order_valid?(0_u64, 1_u64))
  assert(sc.shadow_submit_order_valid?(1_u64, 2_u64))
  assert(sc.shadow_submit_order_valid?(2_u64, 3_u64))
  assert(sc.shadow_submit_order_valid?(3_u64, 4_u64))
  assert(sc.shadow_submit_order_valid?(4_u64, 0_u64))
  assert(!sc.shadow_submit_order_valid?(0_u64, 2_u64))
  assert(!sc.shadow_submit_order_valid?(1_u64, 3_u64))
  assert(sc.queue_supports_timestamps?(sc.VK_QUEUE_GRAPHICS_BIT.to_u64))
  assert(sc.queue_supports_timestamps?(sc.VK_QUEUE_COMPUTE_BIT.to_u64))
  assert(!sc.queue_supports_timestamps?(sc.VK_QUEUE_TRANSFER_BIT.to_u64))

  # Verified ShadowBlockStateTable non-clobber & conservation
  mut tbl = sc.ShadowBlockStateTable.create(8_u64)
  test.eq!(tbl.cpu_dirty_count, 0_u64)
  test.eq!(tbl.clean_count, 8_u64)
  assert(tbl.mark_cpu_dirty!(2_u64))
  assert(tbl.mark_cpu_dirty!(5_u64))
  assert(!tbl.mark_cpu_dirty!(8_u64))
  test.eq!(tbl.cpu_dirty_count, 2_u64)
  test.eq!(tbl.clean_count, 6_u64)
  assert(tbl.block_dirty?(2_u64))
  assert(!tbl.block_dirty?(3_u64))

  written = tbl.apply_readback_preserving_dirty!(0_u64, 8_u64, 99_u64)
  test.eq!(written, 6_u64)
  test.eq!(tbl.block_host_version(0_u64), 99_u64)
  test.eq!(tbl.block_host_version(2_u64), 0_u64) # CPU-dirty preserved!
  test.eq!(tbl.block_host_version(5_u64), 0_u64) # CPU-dirty preserved!
  test.eq!(tbl.block_host_version(7_u64), 99_u64)

  assert(tbl.mark_flushed!(2_u64))
  assert(!tbl.block_dirty?(2_u64))
  test.eq!(tbl.cpu_dirty_count, 1_u64)
  test.eq!(tbl.clean_count, 7_u64)

  # Tier-2 min slot, buddy order, ICD version, VK_MAKE_API_VERSION, device slot, pNext guard
  match sc.compute_tier2_min_slot_verified(64_u64, 256_u64)
    when Some(s) then test.eq!(s, 256_u64)
    when None    then assert(false)
  end
  assert(sc.compute_tier2_min_slot_verified(4096_u64, 64_u64).none?)
  test.eq!(sc.buddy_block_size_for_order(0_u64), 4096_u64)
  test.eq!(sc.buddy_block_size_for_order(4_u64), 65536_u64)
  match sc.buddy_order_for_size_verified(5000_u64, 16_u64)
    when Some(o) then test.eq!(o, 1_u64)
    when None    then assert(false)
  end
  match sc.icd_negotiate_version_verified(9_u64)
    when Some(v) then test.eq!(v, 7_u64)
    when None    then assert(false)
  end
  assert(sc.icd_negotiate_version_verified(4_u64).none?)
  test.eq!(sc.vk_make_api_version_verified(0_u64, 1_u64, 3_u64, 296_u64), 4206888_u64)
  assert(sc.device_slot_valid?(1_u64))
  assert(sc.device_slot_valid?(255_u64))
  assert(!sc.device_slot_valid?(0_u64))
  assert(!sc.device_slot_valid?(256_u64))
  assert(sc.pnext_chain_step_safe?(63_u64))
  assert(!sc.pnext_chain_step_safe?(64_u64))

  # Bit-exact hash parity between raw-address `hash_shadow_page_addr` and `hash_shadow_page_bytes`!
  mut raw_buf: FixedArray[UInt8, 256] = FixedArray.filled(0_u8)
  mut arr_buf = make_filled(256_u64, 0_u8)
  i: Size = 0_u64
  while i < 256_u64
    v = ((i * 37_u64 + 13_u64) % 251_u64).to_u8
    raw_buf[i] = v
    arr_buf[i] = v
    i += 1_u64
  end
  addr = ffi.ptr_to_u64(Mem.addr_of(raw_buf))
  h_addr = sc.hash_shadow_page_addr(addr, 256_u64)
  h_bytes = mem.hash_shadow_page_bytes(arr_buf, 0_u64, 256_u64)
  test.eq!(h_addr, h_bytes)
end

def test_byte_ranges_and_xid109_host_shadow_coherency!
  # Range merging & overlap extraction
  mut ranges = Array[mem.ByteRange].new
  mem.merge_byte_range!(mut ranges, mem.ByteRange.create(0_u64, 256_u64), 0_u64)
  mem.merge_byte_range!(mut ranges, mem.ByteRange.create(512_u64, 256_u64), 0_u64)
  test.eq!(ranges.size, 2_u64)
  test.eq!(ranges[0].end_offset, 256_u64)
  mem.merge_byte_range!(mut ranges, mem.ByteRange.create(256_u64, 256_u64), 0_u64)
  test.eq!(ranges.size, 1_u64)
  test.eq!(ranges[0].size, 768_u64)

  taken = mem.take_overlapping_ranges!(mut ranges, 256_u64, 256_u64)
  test.eq!(taken.size, 1_u64)
  test.eq!(taken[0].offset, 256_u64)
  test.eq!(taken[0].size, 256_u64)
  test.eq!(ranges.size, 2_u64) # [0..256) and [512..768) left intact!

  # Hash helpers
  mut b512 = make_filled(512_u64, 0_u8)
  zh = mem.compute_zero_page_hashes(512_u64)
  ph = mem.compute_page_hashes(b512)
  test.eq!(zh.size, 2_u64)
  test.eq!(zh[0], ph[0])
  test.eq!(zh[1], ph[1])
  b512[300] = 0xAA_u8
  mem.update_page_hashes_range!(b512, mut ph, 256_u64, 256_u64)
  test.eq!(ph[0], zh[0])
  assert(ph[1] != zh[1])

  # XID-109 REGRESSION TEST:
  # Frame N GPU writes block 0 (0..256). Simultaneously, CPU writes Frame N+1 UBO into block 1 (256..512).
  # Host readback covering 0..512 MUST update block 0 with GPU bytes while 100% PRESERVING block 1!
  mut sh = mem.ShadowAllocation.create(101_u64, 4096_u64, true, true)
  sh.set_mapped!(true)
  sh.mark_gpu_written!(0_u64, 256_u64)
  test.eq!(sh.pending_readback_count, 1_u64)

  # CPU writes Frame N+1 UBO to block 1 (256..512)
  assert(sh.cpu_write!(256_u64, make_filled(256_u64, 0xCC_u8)))
  assert(sh.os_page_dirty?(0_u64))

  # Frame N host readback arrives with 0x55 across 0..512
  host_readback = make_filled(512_u64, 0x55_u8)
  overwritten = sh.write_range_preserving_cpu_dirty!(0_u64, host_readback, true)
  test.eq!(overwritten, 1_u64) # Only clean block 0 overwritten; CPU-dirty block 1 SKIPPED!

  blk0 = sh.cpu_read(0_u64, 4_u64)
  blk1 = sh.cpu_read(256_u64, 4_u64)
  test.eq!(blk0[0], 0x55_u8) # GPU readback received!
  test.eq!(blk1[0], 0xCC_u8) # Frame N+1 UBO 100% preserved (no Xid 109 corruption)!

  # GAP=0 ENFORCEMENT TEST:
  # Write CPU-dirty block 2 (512..768) while block 0 is pending readback -> block 1 & block 2
  # flush, and if block 0 were clean between two dirty blocks, requested_gap=4096 collapses to 0!
  mut sh2 = mem.ShadowAllocation.create(102_u64, 4096_u64, true, true)
  assert(sh2.cpu_write!(0_u64, make_filled(256_u64, 0x11_u8)))
  assert(sh2.cpu_write!(512_u64, make_filled(256_u64, 0x22_u8)))
  sh2.mark_gpu_written!(256_u64, 256_u64) # Block 1 has pending GPU readback!
  dirty_split = sh2.collect_dirty_ranges!(0_u64, 4096_u64, 4096_u64)
  test.eq!(dirty_split.size, 2_u64) # MUST NOT coalesce across block 1!
  test.eq!(dirty_split[0].offset, 0_u64)
  test.eq!(dirty_split[0].size, 256_u64)
  test.eq!(dirty_split[1].offset, 512_u64)
  test.eq!(dirty_split[1].size, 256_u64)
  taken_rb = sh2.take_pending_readback_ranges!(0_u64, 4096_u64)
  test.eq!(taken_rb.size, 1_u64)
  test.eq!(sh2.pending_readback_count, 0_u64)

  # PARTIAL BOUNDARY OS PAGE PRESERVATION TEST:
  mut sh3 = mem.ShadowAllocation.create(103_u64, 4096_u64, true, true)
  assert(sh3.cpu_write!(0_u64, make_filled(256_u64, 0x77_u8)))
  assert(sh3.cpu_write!(512_u64, make_filled(256_u64, 0x88_u8)))
  _ = sh3.collect_dirty_ranges!(256_u64, 3840_u64, 0_u64) # Partial OS page 0!
  assert(sh3.os_page_dirty?(0_u64)) # MUST remain dirty so block 0 is NOT lost!
  d_rem = sh3.collect_dirty_ranges!(0_u64, 4096_u64, 0_u64)
  test.eq!(d_rem.size, 1_u64)
  test.eq!(d_rem[0].offset, 0_u64)
  assert(!sh3.os_page_dirty?(0_u64)) # Now full OS page was covered -> cleanly cleared!
end

def test_buddy_tier2_shm_pool_and_memory_manager!
  # Tier 1 SuperSlabBuddy split + XOR coalescing
  mut buddy = mem.SuperSlabBuddy.create(65536_u64) or do assert(false); return end
  test.eq!(buddy.capacity_bytes, 65536_u64)
  test.eq!(buddy.max_order, 4_u64)
  test.eq!(buddy.free_bytes, 65536_u64)
  assert(buddy.empty?)
  match buddy.order_for_size(8192_u64, 4096_u64)
    when Some(o) then test.eq!(o, 1_u64)
    when None    then assert(false)
  end

  a0 = buddy.alloc!(16384_u64, 4096_u64) or do assert(false); return end
  a1 = buddy.alloc!(16384_u64, 4096_u64) or do assert(false); return end
  a2 = buddy.alloc!(32768_u64, 4096_u64) or do assert(false); return end
  test.eq!(buddy.used_bytes, 65536_u64)
  test.eq!(buddy.free_bytes, 0_u64)
  assert(buddy.alloc!(4096_u64, 4096_u64).none?)
  assert(buddy.free!(a1, 16384_u64, 4096_u64))
  assert(buddy.free!(a0, 16384_u64, 4096_u64))
  assert(buddy.free!(a2, 32768_u64, 4096_u64))
  assert(buddy.empty?)
  # Coalesced back to single full 64 KiB block!
  full = buddy.alloc!(65536_u64, 4096_u64) or do assert(false); return end
  test.eq!(full, 0_u64)

  # Tier 2 SubPageBin (256 B slots in 4 KiB page)
  mut bin = mem.SubPageBin.create(8192_u64, 256_u64) or do assert(false); return end
  assert(bin.empty?)
  s0 = bin.alloc_slot! or do assert(false); return end
  s1 = bin.alloc_slot! or do assert(false); return end
  test.eq!(s0, 8192_u64)
  test.eq!(s1, 8448_u64)
  test.eq!(bin.used_slots, 2_u64)
  assert(bin.free_slot!(s0))
  assert(bin.free_slot!(s1))
  assert(bin.empty?)

  # SharedShmPool quarantine + warm-2 empty chunk retention
  mut pool = mem.SharedShmPool.create
  assert(pool.add_chunk!(1_u64, 0_u32, 0_u64, 65536_u64))
  assert(pool.add_chunk!(2_u64, 0_u32, 65536_u64, 65536_u64))
  assert(pool.add_chunk!(3_u64, 0_u32, 131072_u64, 65536_u64))
  test.eq!(pool.chunk_count, 3_u64)
  # 3 empty chunks -> keep 2 warm, 1 reclaimable!
  rec0 = pool.reclaimable_empty_chunks
  test.eq!(rec0.size, 1_u64)
  test.eq!(rec0[0], 1_u64)

  sub = pool.alloc!(65536_u64, 4096_u64) or do assert(false); return end
  pool.free_quarantined!(sub, 0_u32, 50_u64)
  test.eq!(pool.quarantined_count, 1_u64)
  test.eq!(pool.drain_quarantine!(0_u32, 49_u64), 0_u64)
  test.eq!(pool.drain_quarantine!(0_u32, 50_u64), 1_u64)
  test.eq!(pool.quarantined_count, 0_u64)

  # GuestMemoryManager strict submit-order state machine
  mut mgr = mem.GuestMemoryManager.create
  test.eq!(mgr.submit_phase, sc.SUBMIT_PHASE_IDLE)
  assert(mgr.allocate_shadow!(7_u64, 4096_u64, true, true))
  test.eq!(mgr.shadow_count, 1_u64)
  assert(mgr.cpu_write_shadow!(7_u64, 0_u64, make_filled(256_u64, 0x33_u8)))
  # Out-of-order transition IDLE -> ENQUEUED_SUBMIT rejected!
  assert(!mgr.advance_submit_phase!(sc.SUBMIT_PHASE_ENQUEUED_SUBMIT))
  # Valid sequence: IDLE(0) -> FLUSHING(1) -> ENQUEUED(2) -> MARKED_GPU(3) -> SYNCING_READBACKS(4) -> IDLE(0)
  flushed = mgr.flush_all_coherent_before_submit!(0_u64) or do assert(false); return end
  test.eq!(flushed, 1_u64)
  assert(mgr.advance_submit_phase!(sc.SUBMIT_PHASE_ENQUEUED_SUBMIT))
  assert(mgr.mark_shadow_gpu_written!(7_u64, 0_u64, 256_u64))
  assert(mgr.advance_submit_phase!(sc.SUBMIT_PHASE_MARKED_GPU_WRITES))
  rb = mgr.apply_post_wait_readback!(7_u64, 0_u64, make_filled(256_u64, 0x99_u8)) or do assert(false); return end
  test.eq!(rb, 1_u64)
  got = mgr.cpu_read_shadow(7_u64, 0_u64, 4_u64) or do assert(false); return end
  test.eq!(got[0], 0x99_u8)
  assert(mgr.advance_submit_phase!(sc.SUBMIT_PHASE_IDLE))
  assert(mgr.free_shadow!(7_u64))
  test.eq!(mgr.shadow_count, 0_u64)

  # Direct calls to all 5 main.dm composition theorems
  assert(m.verify_shadow_non_clobber_composition(4096_u64, 5_u64))
  assert(m.verify_shadow_gap_and_os_page_safety(4096_u64, 2_u64))
  assert(m.verify_submit_order_and_fence_epochs(42_u64, 32_u64))
  assert(m.verify_buddy_and_tier2_bounds(1048576_u64, 15_u64))
  assert(m.verify_icd_version_and_cmd_lifecycle)
end

def main -> Int32
  test_shadow_core_verified_kernels_and_table!
  test_byte_ranges_and_xid109_host_shadow_coherency!
  test_buddy_tier2_shm_pool_and_memory_manager!
  0_i32
end

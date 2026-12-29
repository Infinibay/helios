# Helios SHM — Canonical Geometry, Validation Errors, Adaptive Super-Slab & Lease Pool Tests

module HeliosShmGeometrySlabTest

import std.test as test
import src.constants as c
import src.layout as layout
import src.geometry as geom
import src.doorbell as db
import src.main as shm_main
import src.ring as ring
import src.arena as arena

const MIB: UInt64 = 1048576_u64

def test_canonical_geometry_256m_and_64m!
  g256 = match geom.ComputedShmGeometry.compute(geom.ShmLayoutConfig.default)
    when Ok(g)  then g
    when Err(_) then assert(false); return
  end
  test.eq!(g256.status_block_offset, 0x1000_u64)
  test.eq!(g256.status_block_size, 0x1000_u64)
  test.eq!(g256.queue_table_offset, 0x2000_u64)
  test.eq!(g256.rings_offset, 0x3000_u64)
  test.eq!(g256.bulk_arena_offset, 0x00A00000_u64)
  test.eq!(g256.bulk_arena_size, 16_u64 * MIB + c.BULK_ARENA_HEADER_SIZE)
  test.eq!(g256.coherent_heap_offset, 0x01C00000_u64)
  test.eq!(g256.coherent_heap_size, 228_u64 * MIB)
  test.eq!(g256.max_inline_packet_bytes, c.MAX_INLINE_PACKET_CAP)
  test.eq!(g256.queue_count, 4_u32)

  q0 = g256.queue_at(0_u32) or do assert(false); return end
  q1 = g256.queue_at(1_u32) or do assert(false); return end
  test.eq!(q0.queue_role, c.QUEUE_ROLE_CONTROL)
  test.eq!(q1.queue_role, c.QUEUE_ROLE_GENERAL)
  assert(g256.queue_at(4_u32).none?)

  cfg64 = geom.ShmLayoutConfig.default with { total_shm_size: c.SHM_MIN_SIZE }
  g64 = match geom.ComputedShmGeometry.compute(cfg64)
    when Ok(g)  then g
    when Err(_) then assert(false); return
  end
  test.eq!(g64.coherent_heap_offset, 0x01C00000_u64)
  test.eq!(g64.coherent_heap_size, 36_u64 * MIB)
  puts("  [ok] Canonical 256 MiB & 64 MiB geometry byte-exact")
end

def test_adaptive_super_slab_scaling!
  # 12-queue production VM layout across 256 / 1024 / 2048 / 4096 MiB BAR2
  bar_mibs = [256_u64, 1024_u64, 2048_u64, 4096_u64]
  exp_heap = [178_u64, 946_u64, 1970_u64, 4018_u64]
  exp_slab = [32_u64, 128_u64, 128_u64, 128_u64]
  exp_cnt  = [5_u32, 7_u32, 15_u32, 31_u32]

  i: Size = 0_u64
  while i < 4_u64
    cfg = geom.ShmLayoutConfig.default with { total_shm_size: bar_mibs[i] * MIB, queue_count: 12_u32 }
    g = match geom.ComputedShmGeometry.compute(cfg)
      when Ok(ok_g) then ok_g
      when Err(_)   then assert(false); return
    end
    test.eq!(g.coherent_heap_size, exp_heap[i] * MIB)
    ss = geom.compute_super_slab_geometry(g.coherent_heap_size)
    test.eq!(ss.slab_size, exp_slab[i] * MIB)
    test.eq!(ss.slab_count, exp_cnt[i])
    i += 1_u64
  end

  # Boundary checks around 16 MiB, 512 MiB, and 1024 MiB heaps
  assert(geom.compute_super_slab_geometry(12_u64 * MIB).eq?(geom.SuperSlabGeometry.empty))
  s16 = geom.compute_super_slab_geometry(16_u64 * MIB)
  test.eq!(s16.slab_size, 16_u64 * MIB)
  test.eq!(s16.slab_count, 1_u32)

  s510 = geom.compute_super_slab_geometry(510_u64 * MIB)
  test.eq!(s510.slab_size, 32_u64 * MIB)
  test.eq!(s510.slab_count, 15_u32)

  s512 = geom.compute_super_slab_geometry(512_u64 * MIB)
  test.eq!(s512.slab_size, 128_u64 * MIB)
  test.eq!(s512.slab_count, 4_u32)

  s1024 = geom.compute_super_slab_geometry(1024_u64 * MIB)
  test.eq!(s1024.slab_size, 128_u64 * MIB)
  test.eq!(s1024.slab_count, 8_u32)

  # Alignment exceeding adaptive max slab disables COHERENT_SHM cleanly
  assert(geom.compute_super_slab_geometry_aligned(256_u64 * MIB, 64_u64 * MIB).eq?(geom.SuperSlabGeometry.empty))
  # Zero alignment defaults cleanly to 2 MiB floor
  s_zero_a = geom.compute_super_slab_geometry_aligned(64_u64 * MIB, 0_u64)
  test.eq!(s_zero_a.slab_size, 32_u64 * MIB)
  test.eq!(s_zero_a.slab_count, 2_u32)
  puts("  [ok] Adaptive super-slab geometry scaling (256M..4G) exact")
end

def test_geometry_validation_errors_and_toggles!
  # queue_count == 0 and > MAX_QUEUES
  assert(geom.ComputedShmGeometry.compute(geom.ShmLayoutConfig.compact_for_testing(0_u32)).err?)
  assert(geom.ComputedShmGeometry.compute(geom.ShmLayoutConfig.compact_for_testing(c.MAX_QUEUES + 1_u32)).err?)

  # Non-page-aligned, 0, or oversized total_shm_size
  base = geom.ShmLayoutConfig.compact_for_testing(1_u32)
  assert(geom.ComputedShmGeometry.compute(base with { total_shm_size: base.total_shm_size + 123_u64 }).err?)
  assert(geom.ComputedShmGeometry.compute(base with { total_shm_size: 0_u64 }).err?)
  assert(geom.ComputedShmGeometry.compute(base with { total_shm_size: c.SHM_MAX_SIZE + 4096_u64 }).err?)

  # Bad cmd / comp ring capacities
  assert(geom.ComputedShmGeometry.compute(base with { cmd_ring_capacity: 49152_u64 }).err?)
  assert(geom.ComputedShmGeometry.compute(base with { cmd_ring_capacity: 32768_u64 }).err?)
  assert(geom.ComputedShmGeometry.compute(base with { comp_ring_capacity: 100000_u64 }).err?)

  # Non-power-of-two coherent_heap_align
  assert(geom.ComputedShmGeometry.compute(base with { coherent_heap_align: 6144_u32 }).err?)

  # bulk_per_queue_bytes too small (< 16 KiB)
  assert(geom.ComputedShmGeometry.compute(base with { bulk_per_queue_bytes: 8192_u64 }).err?)

  # SHM too small for rings + bulk
  cfg4 = geom.ShmLayoutConfig.compact_for_testing(4_u32) with { total_shm_size: 65536_u64 }
  assert(geom.ComputedShmGeometry.compute(cfg4).err?)

  # Bulk disabled + COHERENT_SHM disabled yields zeroed offsets/sizes
  cfg_min = geom.ShmLayoutConfig.compact_for_testing(2_u32) with { host_features: c.FEAT_MULTI_QUEUE }
  g = match geom.ComputedShmGeometry.compute(cfg_min)
    when Ok(ok_g) then ok_g
    when Err(_)   then assert(false); return
  end
  test.eq!(g.bulk_arena_offset, 0_u64)
  test.eq!(g.bulk_arena_size, 0_u64)
  test.eq!(g.coherent_heap_offset, 0_u64)
  test.eq!(g.coherent_heap_size, 0_u64)
  test.eq!(g.queues[0].queue_role, c.QUEUE_ROLE_CONTROL)
  test.eq!(g.queues[1].queue_role, c.QUEUE_ROLE_GENERAL)
  puts("  [ok] Geometry validation errors & feature toggles")
end

def test_super_slab_lease_pool_conservation!
  slab_sz = 33554432_u64 # 32 MiB
  heap_off = 0x01C00000_u64
  pool = geom.SuperSlabLeasePool.create(heap_off, slab_sz, 5_u64)

  test.eq!(pool.total_pool_bytes, 5_u64 * slab_sz)
  test.eq!(pool.free_count, 5_u64)
  test.eq!(pool.leased_count, 0_u64)
  test.eq!(pool.leased_bytes, 0_u64)
  test.eq!(pool.free_bytes, 5_u64 * slab_sz)

  # Acquire all 5 slabs, verifying conservation and pairwise non-overlap
  leased_ids = Array[Size].new
  k: Size = 0_u64
  while k < 5_u64
    got = pool.acquire!
    assert(got.some?)
    idx = got or do assert(false); return end
    test.eq!(idx, k)
    assert(pool.leased?(idx))
    test.eq!(pool.slab_offset_for(idx), heap_off + idx * slab_sz)
    test.eq!(pool.leased_count, k + 1_u64)
    test.eq!(pool.free_count, 5_u64 - (k + 1_u64))
    test.eq!(pool.free_bytes + pool.leased_bytes, pool.total_pool_bytes)
    leased_ids.push!(idx)
    k += 1_u64
  end

  # Exhausted pool returns None cleanly without mutating counts
  assert(pool.acquire!.none?)
  test.eq!(pool.free_count, 0_u64)
  test.eq!(pool.leased_count, 5_u64)

  # Verify pairwise disjointness across all pairs
  assert(geom.super_slab_pair_disjoint?(heap_off, slab_sz, 0_u64, 4_u64, 5_u64))
  assert(geom.super_slab_pair_disjoint?(heap_off, slab_sz, 2_u64, 3_u64, 5_u64))

  # Release slot 2 -> double release fails -> OOB release fails -> re-acquire returns slot 2!
  assert(pool.release!(2_u64))
  assert(!pool.leased?(2_u64))
  assert(!pool.release!(2_u64))
  assert(!pool.release!(99_u64))
  assert(!pool.leased?(99_u64))
  test.eq!(pool.free_count, 1_u64)
  test.eq!(pool.leased_count, 4_u64)

  recycled = pool.acquire!
  assert(recycled.some?)
  recycled_idx = recycled or do assert(false); return end
  test.eq!(recycled_idx, 2_u64)
  assert(pool.leased?(2_u64))

  # Exercise all 4 canonical slab sizes in SuperSlabLeasePool & verified kernels
  slab_sizes = [16777216_u64, 33554432_u64, 67108864_u64, 134217728_u64]
  si: Size = 0_u64
  while si < 4_u64
    ssz = slab_sizes[si]
    p_sz = geom.SuperSlabLeasePool.create(0x01C00000_u64, ssz, 4_u64)
    test.eq!(p_sz.total_pool_bytes, 4_u64 * ssz)
    test.eq!(p_sz.free_bytes, 4_u64 * ssz)
    test.eq!(p_sz.leased_bytes, 0_u64)
    test.eq!(p_sz.slab_offset_for(2_u64), 0x01C00000_u64 + 2_u64 * ssz)
    test.eq!(geom.super_slab_count_safe(512_u64 * MIB, ssz), (512_u64 * MIB) / ssz)
    si += 1_u64
  end

  # Exercise verified ring/arena/doorbell/geometry helper kernels across all branches
  test.eq!(geom.max_inline_packet_for_cap(65536_u64), 16384_u64)
  test.eq!(geom.max_inline_packet_for_cap(2097152_u64), 262144_u64)
  assert(geom.regions_non_overlapping?(0_u64, 4096_u64, 4096_u64, 4096_u64))
  assert(!geom.regions_non_overlapping?(0_u64, 4096_u64, 2048_u64, 4096_u64))
  test.eq!(geom.adaptive_max_super_slab_size(268435456_u64), 33554432_u64)
  test.eq!(geom.adaptive_max_super_slab_size(536870912_u64), 134217728_u64)
  test.eq!(geom.super_slab_byte_offset(0x01C00000_u64, 33554432_u64, 3_u64, 5_u64), 0x01C00000_u64 + 3_u64 * 33554432_u64)
  test.eq!(geom.queue_table_bytes(12_u64), 8192_u64)
  test.eq!(layout.queue_ctrl_byte_offset(8192_u64, 11_u64), 8192_u64 + 11_u64 * 512_u64)
  test.eq!(geom.queue_ring_cmd_offset(16384_u64, 2_u64, 65536_u64, 65536_u64), 16384_u64 + 2_u64 * 131072_u64)
  test.eq!(geom.queue_ring_cmd_offset(16384_u64, 1_u64, 65536_u64, 262144_u64), 16384_u64 + 327680_u64)
  test.eq!(geom.queue_ring_cmd_offset(16384_u64, 1_u64, 262144_u64, 65536_u64), 16384_u64 + 327680_u64)
  test.eq!(geom.queue_ring_cmd_offset(16384_u64, 1_u64, 262144_u64, 262144_u64), 16384_u64 + 524288_u64)
  test.eq!(geom.queue_ring_cmd_offset(16384_u64, 1_u64, 2097152_u64, 65536_u64), 16384_u64 + 2162688_u64)
  test.eq!(geom.queue_ring_comp_offset(16384_u64, 1_u64, 2097152_u64, 262144_u64), 16384_u64 + 2359296_u64 + 2097152_u64)
  test.eq!(ring.ring_mask(65536_u64), 65535_u64)
  test.eq!(ring.ring_offset_aligned(65528_u64, 65536_u64), 65528_u64)
  test.eq!(ring.ring_offset_aligned(262152_u64, 262144_u64), 8_u64)
  test.eq!(ring.ring_offset_aligned(1048584_u64, 1048576_u64), 8_u64)
  test.eq!(ring.ring_offset_aligned(2097160_u64, 2097152_u64), 8_u64)
  test.eq!(ring.ring_offset_aligned(4194312_u64, 4194304_u64), 8_u64)
  test.eq!(ring.ring_tail_rem(65528_u64, 65536_u64), 8_u64)
  test.eq!(ring.ring_push_needed(65528_u64, 136_u64, 65536_u64), 144_u64)
  test.eq!(ring.ring_free_space(1000_u64, 65536_u64), 64536_u64)
  assert(ring.ring_has_space?(1000_u64, 65536_u64, 64536_u64))
  assert(!ring.ring_has_space?(1000_u64, 65536_u64, 64537_u64))
  assert(ring.ring_validate_pad_sentinel?(0_u64, 16_u64, 16_u64, 32_u64))
  assert(!ring.ring_validate_pad_sentinel?(1_u64, 16_u64, 16_u64, 32_u64))
  assert(ring.ring_validate_packet_prefix?(64_u64, 16384_u64, 128_u64, 0_u64, 65536_u64))
  assert(!ring.ring_validate_packet_prefix?(63_u64, 16384_u64, 128_u64, 0_u64, 65536_u64))
  test.eq!(ring.ring_next_seq(UInt64::MAX), 1_u64)
  assert(ring.ring_push_wraps?(65528_u64, 64_u64, 65536_u64))
  assert(!ring.ring_push_wraps?(0_u64, 64_u64, 65536_u64))
  test.eq!(arena.arena_max_slice_len(131072_u64), 65536_u64)
  test.eq!(arena.arena_alloc_len(1_u64), 64_u64)
  assert(arena.arena_underflow_safe?(64_u64, 128_u64, 131072_u64))
  assert(!arena.arena_underflow_safe?(256_u64, 128_u64, 131072_u64))
  test.eq!(arena.arena_write_offset(130944_u64, 256_u64, 131072_u64), 0_u64)
  test.eq!(arena.arena_write_needed(130944_u64, 256_u64, 131072_u64), 384_u64)
  assert(arena.arena_fifo_advance(0_u64, 130944_u64, 256_u64, 131072_u64).some?)
  assert(arena.arena_fifo_advance(128_u64, 0_u64, 256_u64, 131072_u64).none?)
  test.eq!(layout.sync_slot_byte_offset(479_u64), 256_u64 + 479_u64 * 8_u64)
  test.eq!(db.duration_ns_to_win32_relative_due_time(250000_u64), -2500)
  test.eq!(db.adaptive_host_spin_budget_ns(50000_u64, true, false, 0_u32), 200000_u64)
  test.eq!(db.adaptive_host_spin_budget_ns(50000_u64, false, false, 0_u32), 50000_u64)
  test.eq!(db.adaptive_host_max_sleep_us(1000_u64, 50000_u64, true, false, 0_u32), 100_u64)
  test.eq!(db.adaptive_host_max_sleep_us(1000_u64, 50000_u64, false, false, 0_u32), 1000_u64)
  assert(db.space_available?(100_u64, 1000_u64, 900_u64))
  assert(!db.space_available?(100_u64, 1000_u64, 901_u64))
  test.eq!(db.initial_poll_backoff_us(0_u64, false), 1_u64)
  test.eq!(db.initial_poll_backoff_us(1000_u64, true), 250_u64)
  test.eq!(db.next_poll_backoff_us(50_u64, 1000_u64), 100_u64)
  test.eq!(db.next_poll_backoff_us(600_u64, 1000_u64), 1000_u64)
  assert(shm_main.verify_queue_ring_disjoint?(12_u64, 5_u64, 2097152_u64, 262144_u64))
  assert(shm_main.verify_ring_push_wrap_invariants?(65528_u64, 100_u64, 65536_u64))
  assert(shm_main.verify_arena_fifo_wrap_safe?(130944_u64, 200_u64, 131072_u64))
  assert(shm_main.verify_super_slab_tiling?(0x01C00000_u64, 268435456_u64, 33554432_u64, 0_u64, 1_u64))
  assert(shm_main.verify_status_and_doorbell_invariants?(42_u64, 50000_u64, 250000_u64))
  assert(shm_main.verify_all_queues_disjoint_loop?(12_u64, 2097152_u64, 262144_u64))
  assert(shm_main.verify_ring_push_sequence_aligned?(32_u64, 100_u64, 65536_u64))
  puts("  [ok] SuperSlabLeasePool conservation, recycling & verified kernels")
end

def main
  puts("=== Helios SHM Geometry & Super-Slab Test Suite ===")
  test_canonical_geometry_256m_and_64m!
  test_adaptive_super_slab_scaling!
  test_geometry_validation_errors_and_toggles!
  test_super_slab_lease_pool_conservation!
  puts("OK all geometry & super-slab tests passed")
end

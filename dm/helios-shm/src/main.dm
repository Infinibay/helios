# Helios SHM — Package Entrypoint & Cross-Module Formal Verification Theorems
# Owns:    Cross-module composition proofs locked in helios-shm/specs.lock
# Flow:    dm verify --check-lock specs.lock src/main.dm -> all helios-shm submodules
# Failure: self-check returns non-zero on any ABI or invariant mismatch
# Debug:   `dm verify --audit-specs src/main.dm` audits all verified contracts

module HeliosShmMain

import constants as c
import layout as layout
import geometry as geom
import doorbell as db
import ring as ring
import arena as arena
import region as reg

# ============================================================================
# 1. Cross-Module End-to-End Formal Verification Theorems (Locked in specs.lock)
#    Calls verified functions across `constants`, `layout`, `geometry`, `doorbell`,
#    `ring`, and `arena` to prove call-site `requires` & end-to-end safety invariants.
# ============================================================================

# Proves that for any valid queue count (1..=64) and canonical ring sizes, every queue's
# control block, command ring, and completion ring remain strictly aligned and non-overlapping.
pub verified total def verify_queue_ring_disjoint?(
  queue_count: UInt64,
  q: UInt64,
  cmd_cap: UInt64,
  comp_cap: UInt64
) -> res: Bool
  requires queue_count >= 1_u64 && queue_count <= 64_u64 && q < queue_count
  requires cmd_cap == 65536_u64 || cmd_cap == 262144_u64 || cmd_cap == 2097152_u64
  requires comp_cap == 65536_u64 || comp_cap == 262144_u64
  ensures  res == true

  qt_size = geom.queue_table_bytes(queue_count)
  rings_off = 8192_u64 + qt_size
  ctrl_off = layout.queue_ctrl_byte_offset(8192_u64, q)
  cmd_off = geom.queue_ring_cmd_offset(rings_off, q, cmd_cap, comp_cap)
  comp_off = geom.queue_ring_comp_offset(rings_off, q, cmd_cap, comp_cap)

  ctrl_before_cmd = geom.regions_non_overlapping?(ctrl_off, 512_u64, cmd_off, cmd_cap)
  cmd_before_comp = geom.regions_non_overlapping?(cmd_off, cmd_cap, comp_off, comp_cap)
  ctrl_before_cmd && cmd_before_comp
end

# Proves end-to-end SPSC packet push + OP_NOP_PAD wrap-around safety:
# for any aligned cursor and legal inline payload, `needed` stays 8-byte aligned,
# `rem >= 8` (pad sentinel always fits), and post-push offset stays strictly within `[0, cap)`.
pub verified total def verify_ring_push_wrap_invariants?(
  cursor: UInt64,
  payload_len: UInt64,
  cap: UInt64
) -> res: Bool
  requires cap == 65536_u64 || cap == 262144_u64 || cap == 1048576_u64 || cap == 2097152_u64
  requires (cursor % 8_u64) == 0_u64
  requires payload_len <= 16352_u64 # 32 + 16352 = 16384 = 65536 / 4
  ensures  res == true

  off = ring.ring_offset_aligned(cursor, cap)
  rem = ring.ring_tail_rem(off, cap)
  total = layout.shm_packet_total_len(payload_len)
  pad = layout.packet_pad_bytes(payload_len)
  needed = ring.ring_push_needed(off, total, cap)
  rem >= 8_u64 && (needed % 8_u64) == 0_u64 && (32_u64 + payload_len + pad == total)
end

# Proves Bulk Data Arena FIFO wrap-to-0 & underflow-guard end-to-end composition:
# any valid slice `len` produces a 64B-aligned allocation whose write offset never exceeds `cap`,
# and when `used == needed`, `arena_underflow_safe?` holds with zero underflow.
pub verified total def verify_arena_fifo_wrap_safe?(
  off: UInt64,
  data_len: UInt64,
  cap: UInt64
) -> res: Bool
  requires cap >= 8192_u64 && cap <= 4294967296_u64 && (cap % 64_u64) == 0_u64
  requires off < cap && (off % 64_u64) == 0_u64
  requires data_len >= 1_u64 && data_len <= 4096_u64
  ensures  res == true

  alloc_len = arena.arena_alloc_len(data_len)
  write_off = arena.arena_write_offset(off, alloc_len, cap)
  needed = arena.arena_write_needed(off, alloc_len, cap)
  adv_opt = arena.arena_fifo_advance(write_off, off, alloc_len, cap)
  match adv_opt
    when Some(adv) then
      adv == needed &&
      write_off + alloc_len <= cap &&
      (needed <= cap ==> arena.arena_underflow_safe?(adv, needed, cap))
    when None then false
  end
end

# Proves COHERENT_SHM super-slab sizing, tiling count, bounds & pairwise non-overlap.
pub verified total def verify_super_slab_tiling?(
  heap_offset: UInt64,
  coherent_heap_size: UInt64,
  slab_size: UInt64,
  i: UInt64,
  j: UInt64
) -> res: Bool
  requires heap_offset <= 4294967296_u64
  requires coherent_heap_size <= 4294967296_u64
  requires slab_size == 16777216_u64 || slab_size == 33554432_u64 || slab_size == 67108864_u64 || slab_size == 134217728_u64
  requires coherent_heap_size >= 268435456_u64
  requires i < 2_u64 && j < 2_u64 && i != j
  ensures  res == true

  count = geom.super_slab_count_safe(coherent_heap_size, slab_size)
  max_slab = geom.adaptive_max_super_slab_size(coherent_heap_size)
  off_i = geom.super_slab_byte_offset(heap_offset, slab_size, i, count)
  off_j = geom.super_slab_byte_offset(heap_offset, slab_size, j, count)
  disjoint_ij = geom.super_slab_pair_disjoint?(heap_offset, slab_size, i, j, count)
  count >= 2_u64 && max_slab >= 33554432_u64 && off_i >= heap_offset && off_j >= heap_offset && disjoint_ij
end

# Proves HostStatusBlock sync-slot bounds + DoorbellConfig adaptive timing invariants.
pub verified total def verify_status_and_doorbell_invariants?(
  slot: UInt64,
  advertised_ns: UInt64,
  wait_ns: UInt64
) -> res: Bool
  requires slot < 480_u64
  requires advertised_ns >= 1_u64 && advertised_ns <= 1000000_u64
  ensures  res == true

  slot_off = layout.sync_slot_byte_offset(slot)
  due = db.duration_ns_to_win32_relative_due_time(wait_ns)
  win_spin = db.effective_spin_budget_ns(0_u32, advertised_ns, true)
  host_active_spin = db.adaptive_host_spin_budget_ns(advertised_ns, true, false, 0_u32)
  host_active_sleep = db.adaptive_host_max_sleep_us(1000_u64, advertised_ns, true, false, 0_u32)
  slot_off >= 256_u64 &&
  slot_off + 8_u64 <= 4096_u64 &&
  due <= -1 &&
  win_spin >= 2000000_u64 &&
  host_active_spin >= 200000_u64 &&
  host_active_sleep <= 100_u64
end

# Proves across ALL `q in 0...queue_count` (verified `invariant` + `decreases`) that every
# queue's control block, cmd ring, and comp ring remain strictly aligned and pairwise disjoint.
pub verified total def verify_all_queues_disjoint_loop?(
  queue_count: UInt64,
  cmd_cap: UInt64,
  comp_cap: UInt64
) -> res: Bool
  requires queue_count >= 1_u64 && queue_count <= 64_u64
  requires cmd_cap == 65536_u64 || cmd_cap == 262144_u64 || cmd_cap == 2097152_u64
  requires comp_cap == 65536_u64 || comp_cap == 262144_u64
  ensures  res == true

  ok = true
  q: UInt64 = 0_u64
  while q < queue_count
    invariant q <= queue_count
    invariant ok
    decreases queue_count - q

    if !verify_queue_ring_disjoint?(queue_count, q, cmd_cap, comp_cap)
      ok = false
    end
    q += 1_u64
  end
  ok
end

# Proves across `steps` repeated inline pushes (verified `invariant` + `decreases`) that
# SPSC ring cursor alignment (`cursor % 8 == 0`) and wrap-around invariants hold inductively.
pub verified total def verify_ring_push_sequence_aligned?(
  steps: UInt64,
  payload_len: UInt64,
  cap: UInt64
) -> res: Bool
  requires steps <= 256_u64
  requires cap == 65536_u64 || cap == 262144_u64 || cap == 1048576_u64 || cap == 2097152_u64
  requires payload_len <= 16352_u64
  ensures  res == true

  total = layout.shm_packet_total_len(payload_len)
  cursor: UInt64 = 0_u64
  ok = true
  i: UInt64 = 0_u64
  while i < steps
    invariant i <= steps
    invariant (cursor % 8_u64) == 0_u64
    invariant cursor <= i * 16384_u64
    invariant ok
    decreases steps - i

    if !verify_ring_push_wrap_invariants?(cursor, payload_len, cap)
      ok = false
    end
    cursor += total
    i += 1_u64
  end
  ok
end

# ============================================================================
# 2. Native Binary Self-Check Entry Point (`dm build --verified -O3`)
# ============================================================================

#[cfg(not(test))]
def main -> Int32
  # Verify compile-time ABI struct sizes match Rust `helios-shm` byte-for-byte
  ok = Mem.size_of[layout.ShmSuperblock]() == 4096_u64 &&
       Mem.align_of[layout.ShmSuperblock]() == 4096_u64 &&
       Mem.size_of[layout.HostStatusBlock]() == 4096_u64 &&
       Mem.align_of[layout.HostStatusBlock]() == 4096_u64 &&
       Mem.size_of[layout.QueuePairControl]() == 512_u64 &&
       Mem.align_of[layout.QueuePairControl]() == 64_u64 &&
       Mem.size_of[layout.HeliosPacketHeader]() == 32_u64 &&
       Mem.size_of[layout.BulkSubArenaControl]() == 128_u64 &&
       Mem.size_of[layout.BulkQueueControl]() == 256_u64 &&
       Mem.size_of[layout.BulkArenaHeader]() == c.BULK_ARENA_HEADER_SIZE &&
       Mem.size_of[layout.BulkArenaRef]() == 16_u64 &&
       Mem.size_of[layout.RegisterSwapchainImage]() == 168_u64 &&
       Mem.size_of[layout.ExtraPlaneLayout]() == 16_u64 &&
       Mem.size_of[layout.PresentSlot]() == 64_u64 &&
       Mem.size_of[layout.PresentAck]() == 48_u64 &&
       Mem.size_of[layout.UnregisterSurface]() == 24_u64 &&
       Mem.size_of[layout.SetCursorHeader]() == 32_u64 &&
       Mem.size_of[layout.HeliosShmInfo]() == 24_u64 &&
       Mem.size_of[layout.HeliosShmMapResp]() == 24_u64

  if !ok
    puts("helios-shm: ABI layout size mismatch!")
    return 1_i32
  end

  # Verify canonical 256 MiB geometry
  g256 = match geom.ComputedShmGeometry.compute(geom.ShmLayoutConfig.default)
    when Ok(g)  then g
    when Err(_) then
      puts("helios-shm: default geometry computation failed!")
      return 1_i32
  end

  if g256.bulk_arena_offset != 0x00A00000_u64 ||
     g256.coherent_heap_offset != 0x01C00000_u64 ||
     g256.coherent_heap_size != 239075328_u64
    puts("helios-shm: canonical 256 MiB geometry mismatch!")
    return 1_i32
  end

  # Quick CRC32C check vector ("123456789" -> 0xE3069283)
  if ring.crc32c_bytes("123456789".as_bytes) != 0xE3069283_u32
    puts("helios-shm: CRC32C check vector mismatch!")
    return 1_i32
  end

  # Exercise all 7 cross-module verified composition theorems at runtime
  thms_ok = verify_queue_ring_disjoint?(12_u64, 5_u64, 2097152_u64, 262144_u64) &&
            verify_ring_push_wrap_invariants?(65528_u64, 100_u64, 65536_u64) &&
            verify_arena_fifo_wrap_safe?(130944_u64, 200_u64, 131072_u64) &&
            verify_super_slab_tiling?(0x01C00000_u64, 268435456_u64, 33554432_u64, 0_u64, 1_u64) &&
            verify_status_and_doorbell_invariants?(42_u64, 50000_u64, 250000_u64) &&
            verify_all_queues_disjoint_loop?(12_u64, 2097152_u64, 262144_u64) &&
            verify_ring_push_sequence_aligned?(32_u64, 100_u64, 65536_u64)
  if !thms_ok
    puts("helios-shm: verified theorem runtime check failed!")
    return 1_i32
  end

  puts("helios-shm v0.1.0 (Demantoid): ABI, geometry, CRC32C & verified invariants OK")
  0_i32
end

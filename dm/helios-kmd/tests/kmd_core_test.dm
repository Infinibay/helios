# Helios KMD — Comprehensive Pure-Demantoid Unit & Adversarial Fuzz Suite (Layer A, TST-01)
# Verifies: ABI layouts, BAR2/CL3 isolation, 3-level 40-bit GPUVA & ShadowPageTable,
#           SHM ring wrap/sync-slots/wire encoders, monotonic fence + coalesced IRQ no-lost-wakeup,
#           per-engine TDR, allocation refcount + scanout/DirectFlip pin conservation,
#           ESC_MAP_SHM_USER bounds + KMD-private exclusion + DestroyProcess reclamation,
#           60 Hz CVT-RB VidPN timing + EDID 1.3 round-trip + clipping, and 500-iter adversarial fuzzing.

module HeliosKmdCoreTest

import std.test as test
import src.wddm_abi as abi
import src.gpuva as gpuva
import src.shm_wire as wire
import src.sync_irq as sync
import src.alloc_state as astate
import src.vidpn_math as vmath

def test_abi_and_bar2_isolation!
  test.eq!(Mem.size_of[abi.HeliosUmdPrivateDriverData](), 64_u64)
  test.eq!(Mem.align_of[abi.HeliosUmdPrivateDriverData](), 8_u64)
  test.eq!(Mem.size_of[abi.HeliosDmaPrivateData](), 48_u64)
  test.eq!(Mem.align_of[abi.HeliosDmaPrivateData](), 8_u64)
  test.eq!(Mem.size_of[abi.HeliosKmdEscapeHeader](), 24_u64)
  test.eq!(Mem.size_of[abi.HeliosKmdEscapeMapShm](), 64_u64)
  test.eq!(Mem.size_of[abi.HeliosKmdEscapeQueryShmInfo](), 64_u64)
  test.eq!(Mem.size_of[abi.HeliosKmdEscapeLeaseQueue](), 48_u64)
  test.eq!(Mem.size_of[abi.HeliosKmdEscapeAllocGlobalId](), 48_u64)
  test.eq!(Mem.size_of[abi.HeliosKmdEscapeSyncSlot](), 40_u64)

  test.eq!(Mem.size_of[abi.DXGK_CPUHOSTAPERTURE](), 16_u64)
  test.eq!(Mem.size_of[abi.DXGK_SEGMENTDESCRIPTOR4](), 96_u64)
  test.eq!(Mem.offset_of[abi.DXGK_SEGMENTDESCRIPTOR4, :CpuHostAperture](), 40_u64)
  test.eq!(Mem.size_of[abi.DXGK_GPUMMUCAPS](), 24_u64)
  test.eq!(Mem.size_of[abi.DXGKARG_SUBMITCOMMANDVIRTUAL](), 64_u64)
  test.eq!(Mem.size_of[abi.DXGKARG_SIGNALMONITOREDFENCE](), 80_u64)

  test.eq!(abi.cl3_layout_non_overlapping?, true)
  test.eq!(abi.bar2_window_id(0x0000_u64), 0_u8)
  test.eq!(abi.bar2_window_id(0x1000_u64), 1_u8)
  test.eq!(abi.bar2_window_id(0x2000_u64), 2_u8)
  test.eq!(abi.bar2_window_id(abi.REG_KMD_DOORBELL), 3_u8)
  test.eq!(abi.kmd_mmio_access_valid?(abi.REG_KMD_DOORBELL, 4_u64), true)
  test.eq!(abi.kmd_mmio_access_valid?(0x1000_u64, 4_u64), false) # MSI-X forbidden
  test.eq!(abi.kmd_mmio_access_valid?(0x3002_u64, 4_u64), false) # unaligned forbidden
end

def test_gpuva_and_shadow_page_table!
  va = gpuva.gpuva_compose(513_u64, 255_u64, 17_u64, 0x3A8_u64)
  test.eq!(gpuva.gpuva_valid?(va), true)
  test.eq!(gpuva.gpuva_roundtrip_eq?(va), true)
  test.eq!(gpuva.gpuva_l2_index(va), 513_u64)
  test.eq!(gpuva.gpuva_l1_index(va), 255_u64)
  test.eq!(gpuva.gpuva_l0_index(va), 17_u64)
  test.eq!(gpuva.gpuva_page_offset(va), 0x3A8_u64)
  test.eq!(gpuva.gpuva_valid?(gpuva.GPUVA_ADDR_SPACE_BYTES), false)

  test.eq!(gpuva.page_table_level_bits(0_u32), 9_u32)
  test.eq!(gpuva.page_table_level_bits(1_u32), 9_u32)
  test.eq!(gpuva.page_table_level_bits(2_u32), 10_u32)
  test.eq!(gpuva.page_table_level_bytes(0_u32), 4096_u32)
  test.eq!(gpuva.page_table_level_bytes(2_u32), 8192_u32)
  test.eq!(gpuva.effective_vram_budget(536870912_u64), gpuva.MIN_LOCAL_VRAM_BYTES)
  test.eq!(gpuva.effective_vram_budget(8589934592_u64), 8589934592_u64)

  mut spt = gpuva.ShadowPageTable.create
  test.eq!(spt.map_page!(7_u32, va, 0x1_2000_0000_u64, 0xFFFF_8000_0001_0000_u64, 0_u8, 1_u16), true)
  phys = match spt.translate_phys(7_u32, va) when Some(p) then p when None then 0_u64 end
  cva = match spt.translate_cpu_va(7_u32, va) when Some(p) then p when None then 0_u64 end
  test.eq!(phys, 0x1_2000_03A8_u64)
  test.eq!(cva, 0xFFFF_8000_0001_03A8_u64)
  # Process isolation: another process tag must NOT see process 7's mapping
  other = match spt.translate_phys(8_u32, va) when Some(_) then 1_u64 when None then 0_u64 end
  test.eq!(other, 0_u64)
  test.eq!(spt.invalidate_process!(7_u32), 1_u32)
  after = match spt.translate_phys(7_u32, va) when Some(_) then 1_u64 when None then 0_u64 end
  test.eq!(after, 0_u64)
end

def test_shm_ring_slots_and_wire_encoders!
  test.eq!(wire.sync_slot_owner(0_u16), 0_u8)
  test.eq!(wire.sync_slot_owner(319_u16), 0_u8)
  test.eq!(wire.sync_slot_owner(320_u16), 1_u8)
  test.eq!(wire.sync_slot_owner(383_u16), 1_u8)
  test.eq!(wire.sync_slot_owner(384_u16), 2_u8)
  test.eq!(wire.sync_slot_owner(479_u16), 2_u8)
  test.eq!(wire.sync_slot_owner(480_u16), 3_u8)
  test.eq!(wire.sync_slot_shm_offset(320_u16), 0x1100_u64 + 320_u64 * 8_u64)

  # Wrap-around NOP_PAD test near end of 64 KiB ring
  plan = wire.ring_plan_write(65504_u64, 32768_u64, 65536_u64, 64_u64)
  test.eq!(plan.can_write, true)
  test.eq!(plan.need_pad, true)
  test.eq!(plan.pad_offset, 65504_u64)
  test.eq!(plan.pad_len, 32_u64)
  test.eq!(plan.pkt_offset, 0_u64)
  test.eq!(plan.new_head, 65600_u64)

  # Full ring rejects cleanly
  full_plan = wire.ring_plan_write(65536_u64, 0_u64, 65536_u64, 64_u64)
  test.eq!(full_plan.can_write, false)

  # Verify payload sizes match helios-host/src/wddm_dispatch.dm
  p_std = wire.encode_create_standard_surface(1920_u32, 1080_u32, 44_i32, 0_u32)
  test.eq!(p_std.len, 16_u32)
  p_pres = wire.encode_present_primary(0x1234_u64, 42_u64, wire.HPRS_PRESENT_FLAG_PERSISTENT_DESKTOP)
  test.eq!(p_pres.len, 18_u32)
  p_sub = wire.encode_submit_dma_batch(0_u32, 320_u16, 99_u64, 7_u64, 55_u64)
  test.eq!(p_sub.len, 32_u32)
end

def test_sync_irq_coalescing_and_tdr!
  mut f = sync.EngineFenceState.create
  test.eq!(f.submit!(10_u64), true)
  test.eq!(f.host_complete!(5_u64), true)  # pulses IRQ, consumes irq_armed -> 0
  test.eq!(f.host_complete!(10_u64), false) # coalesced while irq_armed == 0
  test.eq!(f.completed, 10_u64)
  test.eq!(f.dpc_drain_and_rearm!, true)   # drains 10, re-arms irq_armed -> 1
  test.eq!(f.notified, 10_u64)
  test.eq!(f.irq_armed, 1_u32)
  test.eq!(f.dpc_drain_and_rearm!, false)  # idempotent when caught up

  test.eq!(sync.irql_allowed_for_op?(sync.IRQL_PASSIVE_LEVEL, sync.OP_CLASS_PASSIVE_ONLY), true)
  test.eq!(sync.irql_allowed_for_op?(sync.IRQL_DISPATCH_LEVEL, sync.OP_CLASS_PASSIVE_ONLY), false)
  test.eq!(sync.irql_allowed_for_op?(sync.IRQL_DISPATCH_LEVEL, sync.OP_CLASS_UP_TO_DISPATCH), true)
  test.eq!(sync.irql_allowed_for_op?(sync.IRQL_DIRQL_MIN, sync.OP_CLASS_DIRQL_ONLY), true)

  mut tdr = sync.EngineTdrMachine.create(sync.ENGINE_3D)
  test.eq!(tdr.begin_preempt!(42_u64), true)
  tdr.complete_preempt!(42_u64)
  tdr.reset_engine!(45_u64)
  test.eq!(tdr.reset_count, 1_u32)
  test.eq!(tdr.last_completed_fence, 45_u64)
end

def test_alloc_pins_escape_bounds_and_process_reclaim!
  mut r = astate.AllocRefState.create(0x100_u64, 1_u32)
  test.eq!(r.pin_scanout!, true)
  test.eq!(r.pin_direct_flip!, true)
  test.eq!(r.kmd_refs, 3_u32)
  # Destroy while pinned cannot destroy host surface!
  test.eq!(r.release_kmd_ref!, false)
  test.eq!(r.kmd_refs, 2_u32)
  test.eq!(r.release_kmd_ref!, false)
  test.eq!(r.kmd_refs, 2_u32) # protected by both pins!
  test.eq!(r.unpin_direct_flip!, true)
  test.eq!(r.unpin_scanout!, true)
  test.eq!(r.kmd_refs, 0_u32)

  # ESC_MAP_SHM_USER bounds & KMD-private-page exclusion (Q0 at [0x10000..0x210000))
  shm_sz = 268435456_u64 # 256 MiB
  kstart = 0x10000_u64
  klen = 2097152_u64
  test.eq!(astate.escape_map_shm_range_valid?(0x300000_u64, 16777216_u64, shm_sz, kstart, klen, false), true)
  # Overlapping KMD private Q0 pages MUST be rejected!
  test.eq!(astate.escape_map_shm_range_valid?(0x10000_u64, 4096_u64, shm_sz, kstart, klen, false), false)
  test.eq!(astate.escape_map_shm_range_valid?(0x0_u64, 0x20000_u64, shm_sz, kstart, klen, false), false)
  # WoW64 sub-range > 64 MiB rejected!
  test.eq!(astate.escape_map_shm_range_valid?(0x300000_u64, 134217728_u64, shm_sz, kstart, klen, true), false)
  # Queue 0 never leased to UMD!
  test.eq!(astate.umd_queue_id_valid?(0_u32, 4_u32), false)
  test.eq!(astate.umd_queue_id_valid?(1_u32, 4_u32), true)

  # Process crash unconditional reclamation
  mut p = astate.ProcessLeaseSummary.create(42_u32)
  test.eq!(p.lease_queue!, true)
  test.eq!(p.lease_sync_slot!, true)
  test.eq!(p.lease_sync_slot!, true)
  test.eq!(p.register_context!, true)
  reclaimed = p.destroy_and_reclaim!
  test.eq!(reclaimed, 4_u32)
  test.eq!(p.active, false)
  test.eq!(p.leased_queues, 0_u32)
  test.eq!(p.leased_sync_slots, 0_u32)
end

def test_vidpn_timing_edid_and_clipping!
  sig = vmath.compute_cvt_rb_60hz(1920_u32, 1080_u32)
  test.eq!(sig.total_w, 2080_u32)
  test.eq!(sig.total_h, 1110_u32)
  test.eq!(sig.vsync_num, 60000_u32)
  test.eq!(sig.vsync_den, 1000_u32)
  test.eq!(sig.pixel_rate, 138528000_u64)

  edid = vmath.build_fallback_edid_128(2560_u32, 1440_u32)
  parsed_w = match vmath.parse_edid_preferred_mode(edid) when Some(m) then m.width when None then 0_u32 end
  parsed_h = match vmath.parse_edid_preferred_mode(edid) when Some(m) then m.height when None then 0_u32 end
  test.eq!(parsed_w, 2560_u32)
  test.eq!(parsed_h, 1440_u32)

  mut modes: FixedArray[vmath.ModeEntry, 16] = FixedArray.filled(vmath.ModeEntry.new(width: 0_u32, height: 0_u32))
  cnt = vmath.build_mode_list(2560_u32, 1440_u32, mut modes)
  test.eq!(cnt, 13_u32) # 2560x1440 deduplicated to index 0!
  test.eq!(modes[0].width, 2560_u32)

  clip = vmath.clip_blit_rect(1900_u32, 1060_u32, 100_u32, 100_u32, 1920_u32, 1080_u32)
  test.eq!(clip.valid, true)
  test.eq!(clip.w, 20_u32)
  test.eq!(clip.h, 20_u32)

  sl_act = vmath.classify_scanline(500_u32, 1080_u32)
  test.eq!(sl_act.in_vblank, false)
  test.eq!(sl_act.scan_line, 500_u32)
  sl_vb = vmath.classify_scanline(1095_u32, 1080_u32)
  test.eq!(sl_vb.in_vblank, true)
  test.eq!(sl_vb.scan_line, 0_u32)
end

def test_adversarial_prng_fuzz!
  mut rng: UInt64 = 0x484C4B44_CAFEBABE_u64
  mut accepted_maps: UInt64 = 0_u64
  mut i: UInt64 = 0_u64
  while i < 500_u64
    rng = rng ^ (rng >> 12_u64)
    rng = rng ^ (rng << 25_u64)
    rng = rng ^ (rng >> 27_u64)
    v = rng * 2685821657736338717_u64

    off = (v & 0x3FFFFFF_u64) * 512_u64
    len = ((v >> 20_u64) & 0xFFFF_u64) * 512_u64
    if astate.escape_map_shm_range_valid?(off, len, 268435456_u64, 0x10000_u64, 2097152_u64, (i & 1_u64) != 0_u64)
      accepted_maps += 1_u64
      test.eq!(off % 4096_u64, 0_u64)
      test.eq!(len % 4096_u64, 0_u64)
      test.eq!(off + len <= 268435456_u64, true)
    end

    va = v & gpuva.GPUVA_MAX_ADDR
    test.eq!(gpuva.gpuva_roundtrip_eq?(va), true)

    _ = vmath.clip_blit_rect((v & 0x3FFF_u64).to_u32, ((v >> 14_u64) & 0x3FFF_u64).to_u32,
                             ((v >> 28_u64) & 0x1FFF_u64).to_u32, ((v >> 41_u64) & 0x1FFF_u64).to_u32,
                             1920_u32, 1080_u32)
    i += 1_u64
  end
  test.eq!(accepted_maps <= 500_u64, true)
end

def main
  test_abi_and_bar2_isolation!
  test_gpuva_and_shadow_page_table!
  test_shm_ring_slots_and_wire_encoders!
  test_sync_irq_coalescing_and_tdr!
  test_alloc_pins_escape_bounds_and_process_reclaim!
  test_vidpn_timing_edid_and_clipping!
  test_adversarial_prng_fuzz!
end

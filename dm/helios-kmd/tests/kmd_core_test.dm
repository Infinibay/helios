# Helios KMD — Comprehensive Pure-Demantoid Unit & Adversarial Fuzz Suite (Layer A, TST-01)
# Verifies: ABI layouts, BAR2/CL3 isolation, 3-level 40-bit GPUVA & ShadowPageTable,
#           SHM ring wrap/sync-slots/wire encoders, monotonic fence + coalesced IRQ no-lost-wakeup,
#           per-engine TDR, allocation refcount + scanout/DirectFlip pin conservation,
#           ESC_MAP_SHM_USER bounds + KMD-private exclusion + DestroyProcess reclamation,
#           60 Hz CVT-RB VidPN timing + EDID 1.3 round-trip + clipping, and 500-iter adversarial fuzzing.

module HeliosKmdCoreTest

import std.test as test
import std.io.fs as fs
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
  # WoW64 sub-range up to 128 MiB accepted (Q0..Q15 fit), > 128 MiB rejected!
  test.eq!(astate.escape_map_shm_range_valid?(0x300000_u64, 134217728_u64, shm_sz, kstart, klen, true), true)
  test.eq!(astate.escape_map_shm_range_valid?(0x300000_u64, 134221824_u64, shm_sz, kstart, klen, true), false)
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

def test_driver_init_data_wddm20_layout!
  # Ground-truth Win11 dxgkrnl.sys (10.0.26100) DXGKARG_SUBMITCOMMAND x64 layout (0x60 = 96 B)
  test.eq!(Mem.size_of[abi.DXGKARG_SUBMITCOMMAND](), 0x60_u64)
  test.eq!(Mem.offset_of[abi.DXGKARG_SUBMITCOMMAND, :DmaBufferPhysicalAddress](), 0x10_u64)
  test.eq!(Mem.offset_of[abi.DXGKARG_SUBMITCOMMAND, :pDmaBufferPrivateData](), 0x28_u64)
  test.eq!(Mem.offset_of[abi.DXGKARG_SUBMITCOMMAND, :DmaBufferPrivateDataSize](), 0x30_u64)
  test.eq!(Mem.offset_of[abi.DXGKARG_SUBMITCOMMAND, :SubmissionFenceId](), 0x3C_u64)
  test.eq!(Mem.offset_of[abi.DXGKARG_SUBMITCOMMAND, :NodeOrdinal](), 0x58_u64)

  # Ground-truth Win11 dxgkrnl.sys (10.0.26100) DRIVER_INITIALIZATION_DATA for WDDM 2.0 (0x5023)
  test.eq!(Mem.size_of[abi.DriverInitializationData](), 0x340_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :version](), 0x000_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_add_device](), 0x008_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_set_display_private_driver_format](), 0x1E8_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_render_km](), 0x220_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_query_vidpn_hw_capability](), 0x230_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_set_power_component_f_state](), 0x238_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_query_dependent_engine_group](), 0x240_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_query_engine_status](), 0x248_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_reset_engine](), 0x250_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_stop_device_and_release_post_display_ownership](), 0x258_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_system_display_enable](), 0x260_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_system_display_write](), 0x268_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_cancel_command](), 0x270_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_notify_surprise_removal](), 0x290_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_get_node_metadata](), 0x298_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_control_interrupt2](), 0x2A8_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_calibrate_gpu_clock](), 0x2B8_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_format_history_buffer](), 0x2C0_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_submit_command_virtual](), 0x2D0_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_set_root_page_table](), 0x2D8_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_get_root_page_table_size](), 0x2E0_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_create_process](), 0x300_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_destroy_process](), 0x308_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_power_runtime_set_device_handle](), 0x328_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_set_stable_power_state](), 0x330_u64)
  test.eq!(Mem.offset_of[abi.DriverInitializationData, :dxgk_ddi_set_video_protected_region](), 0x338_u64)
end

def test_segment4_stride_win10_and_win11!
  desc_sz = Mem.size_of[abi.DXGK_SEGMENTDESCRIPTOR4]()
  test.eq!(desc_sz, 0x60_u64)
  # Pass 1 zeroed input -> falls back to 0x60 (96 B)
  test.eq!(gpuva.effective_segment_descriptor_stride(0_u64, desc_sz), 0x60_u64)
  # Win10 dxgmms2.sys incoming stride (0x60 = 96 B)
  test.eq!(gpuva.effective_segment_descriptor_stride(0x60_u64, desc_sz), 0x60_u64)
  # Win11 26100/26300 dxgmms2.sys incoming stride (0x68 = 104 B): Segment 2 sits at desc_ptr + 0x68!
  s11 = gpuva.effective_segment_descriptor_stride(0x68_u64, desc_sz)
  test.eq!(s11, 0x68_u64)
  # Malformed / unaligned / too-small / huge stack garbage -> safely clamped to 0x60
  test.eq!(gpuva.effective_segment_descriptor_stride(0x58_u64, desc_sz), 0x60_u64)
  test.eq!(gpuva.effective_segment_descriptor_stride(0x64_u64, desc_sz), 0x60_u64)
  test.eq!(gpuva.effective_segment_descriptor_stride(0xFFFFFFFF_u64, desc_sz), 0x60_u64)
end

def test_kmd_compring_sync_reply_u64!
  # Synthetic SHM buffer: Q0 ctrl at 0x2000, CompRing at 0x3000 (64 KiB)
  shm_sz: UInt64 = 0x13000_u64
  mut buf: FixedArray[UInt8, 77824] = FixedArray.filled(0_u8)
  base = trusted(reason: "obtain test synthetic SHM address") do
    mut p: RawPtr = Mem.addr_of(buf)
    Mem.volatile_read_u64(Mem.addr_of(p))
  end
  q_ctrl = base + 0x2000_u64
  comp_off: UInt64 = 0x3000_u64
  comp_cap: UInt64 = 65536_u64
  ring = base + comp_off

  # Packet 0: OP_NOP_PAD (32 B)
  wire.shm_write_pkt_header(ring + 0_u64, 32_u32, wire.OP_NOP_PAD, 0_u16, 0_u64, 0_u64, 0_u32)
  # Packet 1: Async event carrying seq 42 (MUST be ignored!) (48 B)
  wire.shm_write_pkt_header(ring + 32_u64, 48_u32, wire.OP_WDDM_CREATE_STANDARD_SURFACE, wire.FLAG_ASYNC_EVENT, 42_u64, 0_u64, 12_u32)
  Mem.volatile_write_u32(ring + 32_u64 + 32_u64, 0_u32)
  Mem.volatile_write_u32(ring + 32_u64 + 36_u64, 999_u32)
  Mem.volatile_write_u32(ring + 32_u64 + 40_u64, 0_u32)
  # Packet 2: Matching seq 42 reply with rc=0, gid=0x0000_0001_0000_0042 (48 B)
  wire.shm_write_pkt_header(ring + 80_u64, 48_u32, wire.OP_WDDM_CREATE_STANDARD_SURFACE, 0_u16, 42_u64, 0_u64, 12_u32)
  Mem.volatile_write_u32(ring + 80_u64 + 32_u64, 0_u32)          # rc = VK_SUCCESS (0)
  Mem.volatile_write_u32(ring + 80_u64 + 36_u64, 0x00000042_u32) # gid lo
  Mem.volatile_write_u32(ring + 80_u64 + 40_u64, 0x00000001_u32) # gid hi
  # Packet 3: Matching seq 43 reply with FLAG_ERROR -> rc=-1, val=0 (48 B)
  wire.shm_write_pkt_header(ring + 128_u64, 48_u32, wire.OP_WDDM_CREATE_STANDARD_SURFACE, wire.FLAG_ERROR, 43_u64, 0_u64, 12_u32)
  Mem.volatile_write_u32(ring + 128_u64 + 32_u64, 0_u32)
  Mem.volatile_write_u32(ring + 128_u64 + 36_u64, 777_u32)
  Mem.volatile_write_u32(ring + 128_u64 + 40_u64, 0_u32)
  Atomic.store_u64_release(q_ctrl + wire.QPC_OFF_COMP_TAIL, 0_u64)
  Atomic.store_u64_release(q_ctrl + wire.QPC_OFF_COMP_HEAD, 176_u64)

  rep = wire.shm_try_pop_kmd_reply_u64(base, shm_sz, q_ctrl, comp_off, comp_cap, 42_u64)
  test.eq!(rep.found, true)
  test.eq!(rep.rc, 0_i32)
  test.eq!(rep.val, 0x0000_0001_0000_0042_u64)
  test.eq!(Atomic.load_u64_acquire(q_ctrl + wire.QPC_OFF_COMP_TAIL), 128_u64)
  test.eq!(Atomic.load_u64_acquire(q_ctrl + wire.QPC_OFF_CONSUMED_COMP_SEQ), 42_u64)

  rep_err = wire.shm_try_pop_kmd_reply_u64(base, shm_sz, q_ctrl, comp_off, comp_cap, 43_u64)
  test.eq!(rep_err.found, true)
  test.eq!(rep_err.rc, -1_i32)
  test.eq!(rep_err.val, 0_u64)
  test.eq!(Atomic.load_u64_acquire(q_ctrl + wire.QPC_OFF_COMP_TAIL), 176_u64)

  # Empty ring -> not found
  rep2 = wire.shm_try_pop_kmd_reply_u64(base, shm_sz, q_ctrl, comp_off, comp_cap, 44_u64)
  test.eq!(rep2.found, false)
end

def test_ring_wrap_8_16_24_guard_bytes!
  # Synthetic SHM: Q0 ctrl at 0x2000, Ring at 0x3000 (64 KiB = 0x10000), 64 guard bytes at 0x13000..0x13040
  shm_sz: UInt64 = 0x13040_u64
  mut buf: FixedArray[UInt8, 77888] = FixedArray.filled(0_u8)
  base = trusted(reason: "obtain test synthetic SHM address for 8/16/24 wrap test") do
    mut p: RawPtr = Mem.addr_of(buf)
    Mem.volatile_read_u64(Mem.addr_of(p))
  end
  q_ctrl = base + 0x2000_u64
  ring_off: UInt64 = 0x3000_u64
  ring_cap: UInt64 = 65536_u64
  ring = base + ring_off
  guard = ring + ring_cap
  pay = wire.encode_surface_id(0x12345678_u64) # 8 B payload -> 40 B packet

  # Test CmdRing wrap at rem = 8, 16, 24: must write ONLY 8-byte OP_NOP_PAD and NEVER overwrite guard bytes!
  mut rems: FixedArray[UInt64, 3] = FixedArray.filled(0_u64)
  rems[0] = 8_u64
  rems[1] = 16_u64
  rems[2] = 24_u64
  mut idx: Size = 0
  while idx < 3
    rem = rems[idx]
    # Fill 32 guard bytes immediately after ring end with 0xA5
    mut g: UInt64 = 0_u64
    while g < 32_u64
      Mem.volatile_write_u8(guard + g, 0xA5_u8)
      g += 1_u64
    end
    start_pos = ring_cap - rem
    Atomic.store_u64_release(q_ctrl + wire.QPC_OFF_CMD_HEAD, start_pos)
    Atomic.store_u64_release(q_ctrl + wire.QPC_OFF_CMD_TAIL, start_pos)

    ok = wire.shm_enqueue_kmd_packet(base, shm_sz, q_ctrl, ring_off, ring_cap, wire.OP_WDDM_PIN_SHARED_SURFACE, 0_u16, 100_u64 + idx.to_u64, 0_u64, pay)
    test.eq!(ok, true)
    # Verify 8-byte OP_NOP_PAD sentinel at ring_cap - rem
    test.eq!(Mem.volatile_read_u32(ring + start_pos), rem.to_u32)
    test.eq!(Mem.volatile_read_u16(ring + start_pos + 4_u64), wire.OP_NOP_PAD)
    test.eq!(Mem.volatile_read_u16(ring + start_pos + 6_u64), 0_u16)
    # Verify wrapped real packet sits at offset 0
    test.eq!(Mem.volatile_read_u16(ring + 4_u64), wire.OP_WDDM_PIN_SHARED_SURFACE)
    test.eq!(Mem.volatile_read_u64(ring + 8_u64), 100_u64 + idx.to_u64)
    test.eq!(Atomic.load_u64_acquire(q_ctrl + wire.QPC_OFF_CMD_HEAD), ring_cap + 40_u64)
    # Verify ZERO OOB writes into guard bytes immediately after ring end!
    g = 0_u64
    while g < 32_u64
      test.eq!(Mem.volatile_read_u8(guard + g), 0xA5_u8)
      g += 1_u64
    end

    # Now test CompRing wrap at exact same rem = 8, 16, 24 with 8-byte OP_NOP_PAD + real reply at offset 0!
    wire.shm_write_nop_pad(ring + start_pos, rem.to_u32)
    seq_r = 200_u64 + idx.to_u64
    wire.shm_write_pkt_header(ring + 0_u64, 48_u32, wire.OP_WDDM_CREATE_STANDARD_SURFACE, 0_u16, seq_r, 0_u64, 12_u32)
    Mem.volatile_write_u32(ring + 32_u64, 0_u32)
    Mem.volatile_write_u32(ring + 36_u64, (0x5000_u64 + rem).to_u32)
    Mem.volatile_write_u32(ring + 40_u64, 0x2_u32)
    Atomic.store_u64_release(q_ctrl + wire.QPC_OFF_COMP_TAIL, start_pos)
    Atomic.store_u64_release(q_ctrl + wire.QPC_OFF_COMP_HEAD, ring_cap + 48_u64)

    rep = wire.shm_try_pop_kmd_reply_u64(base, shm_sz, q_ctrl, ring_off, ring_cap, seq_r)
    test.eq!(rep.found, true)
    test.eq!(rep.rc, 0_i32)
    test.eq!(rep.val, (0x0000_0002_0000_5000_u64 + rem))
    test.eq!(Atomic.load_u64_acquire(q_ctrl + wire.QPC_OFF_COMP_TAIL), ring_cap + 48_u64)
    idx += 1
  end
end

def test_allocation_segment_sets_wddm20!
  # Staging / CpuVisible: Aperture-only (0x2), PreferredSegment = 2, EvictionSegmentSet = 0
  test.eq!(gpuva.allocation_preferred_segment(true), gpuva.SEG_ID_APERTURE)
  test.eq!(gpuva.allocation_supported_segment_set(true), 0x2_u32)
  # Non-staging VRAM: PreferredSegment = 1, SupportedSegmentSet = 0x3, EvictionSegmentSet = 0
  test.eq!(gpuva.allocation_preferred_segment(false), gpuva.SEG_ID_LOCAL_VRAM)
  test.eq!(gpuva.allocation_supported_segment_set(false), 0x3_u32)
  # EvictionSegmentSet must never specify an aperture segment (0 = system memory)
  test.eq!(gpuva.allocation_eviction_segment_set(), 0_u32)
  # Exact live Win11 26100 dxgkrnl.sys DXGKRNL_INTERFACE WDDM 2.0 handle callback offsets
  test.eq!(Mem.offset_of[abi.DxgkrnlInterface, :dxgk_cb_get_handle_data](), 0x68_u64)
  test.eq!(Mem.offset_of[abi.DxgkrnlInterface, :dxgk_cb_notify_interrupt](), 0x80_u64)
  test.eq!(Mem.offset_of[abi.DxgkrnlInterface, :dxgk_cb_acquire_handle_data](), 0x120_u64)
  test.eq!(Mem.offset_of[abi.DxgkrnlInterface, :dxgk_cb_release_handle_data](), 0x128_u64)
  # Standard allocation CpuVisible requirement (SHADOW/STAGING/GDI -> CpuVisible Seg 2; SHAREDPRIMARY -> VRAM Seg 1)
  test.eq!(gpuva.standard_allocation_requires_cpu_visible?(abi.D3DKMDT_STANDARDALLOCATION_SHAREDPRIMARYSURFACE), false)
  test.eq!(gpuva.standard_allocation_requires_cpu_visible?(abi.D3DKMDT_STANDARDALLOCATION_SHADOWSURFACE), true)
  test.eq!(gpuva.standard_allocation_requires_cpu_visible?(abi.D3DKMDT_STANDARDALLOCATION_STAGINGSURFACE), true)
  test.eq!(gpuva.standard_allocation_requires_cpu_visible?(abi.D3DKMDT_STANDARDALLOCATION_GDISURFACE), true)
end

def extract_fn_section(src: String, start_marker: StrView, end_marker: StrView) -> String
  match src.find(start_marker)
    when Some(s_idx)
      tail = src.slice(s_idx, src.len).to_string
      match tail.find(end_marker)
        when Some(e_idx) then tail.slice(0, e_idx).to_string
        when None then tail
      end
    when None then "".to_string
  end
end

def test_wddm_submit_fence_clamp_and_irql_regressions!
  # 1. Regression (Bug 1): synthetic 96-byte DXGKARG_SUBMITCOMMAND buffer read/write at exact Win11 x64 offsets
  mut submit_buf: FixedArray[UInt8, 96] = FixedArray.filled(0_u8)
  s_addr = trusted(reason: "obtain synthetic DXGKARG_SUBMITCOMMAND stack buffer address") do
    mut p: RawPtr = Mem.addr_of(submit_buf)
    Mem.volatile_read_u64(Mem.addr_of(p))
  end
  Mem.volatile_write_u64(s_addr + 0x28_u64, 0xFFFF_9000_0000_1234_u64) # pDmaBufferPrivateData
  Mem.volatile_write_u32(s_addr + 0x30_u64, 48_u32)                    # DmaBufferPrivateDataSize
  Mem.volatile_write_u32(s_addr + 0x3C_u64, 0x0000_002A_u32)           # SubmissionFenceId
  Mem.volatile_write_u32(s_addr + 0x58_u64, 1_u32)                     # NodeOrdinal
  test.eq!(Mem.volatile_read_u64(s_addr + Mem.offset_of[abi.DXGKARG_SUBMITCOMMAND, :pDmaBufferPrivateData]()), 0xFFFF_9000_0000_1234_u64)
  test.eq!(Mem.volatile_read_u32(s_addr + Mem.offset_of[abi.DXGKARG_SUBMITCOMMAND, :DmaBufferPrivateDataSize]()), 48_u32)
  test.eq!(Mem.volatile_read_u32(s_addr + Mem.offset_of[abi.DXGKARG_SUBMITCOMMAND, :SubmissionFenceId]()), 42_u32)
  test.eq!(Mem.volatile_read_u32(s_addr + Mem.offset_of[abi.DXGKARG_SUBMITCOMMAND, :NodeOrdinal]()), 1_u32)

  # 2. Regression (Bug 4): Stale SHM CL3 fences across VM reboots MUST be clamped <= last_submitted_fence
  test.eq!(sync.clamp_hw_fence_to_submitted(9999_u64, 0_u64), 0_u64)
  test.eq!(sync.clamp_hw_fence_to_submitted(9999_u64, 3_u64), 3_u64)
  test.eq!(sync.clamp_hw_fence_to_submitted(2_u64, 3_u64), 2_u64)
  test.eq!(sync.compute_reset_aborted_fence(7_u64, 5_u64), 7_u64)
  test.eq!(sync.compute_reset_aborted_fence(0_u64, 0_u64), 0_u64)

  # 3. Structural regression guards on ddi_submit.dm & ddi_pnp.dm (Bugs 1, 2, 3, 4):
  submit_src = match fs.read_string("src/ddi_submit.dm") when Ok(s) then s when Err(_) then "".to_string end
  test.eq!(submit_src.len > 0, true)

  # Bug 2: ddi_signal_monitored_fence MUST write *MonitoredFenceCpuVa directly and NEVER emit OP_WDDM_SIGNAL_FENCE
  smf_body = extract_fn_section(submit_src, "pub trusted def ddi_signal_monitored_fence", "pub trusted def ddi_preempt_command")
  test.eq!(smf_body.len > 0, true)
  test.eq!(smf_body.contains?("Atomic.store_u64_release(target_cpu, fence_val)"), true)
  test.eq!(smf_body.contains?("adapter_send_wddm_cmd"), false)
  test.eq!(smf_body.contains?("wire.OP_WDDM_SIGNAL_FENCE"), false)

  # Bug 3: submit_dma_token_to_host (DISPATCH_LEVEL) MUST send OP_WDDM_PRESENT_PRIMARY async (never sync RPC!)
  sub_body = extract_fn_section(submit_src, "def submit_dma_token_to_host(", "pub trusted def ddi_submit_command_virtual")
  test.eq!(sub_body.len > 0, true)
  test.eq!(sub_body.contains?("wire.OP_WDDM_PRESENT_PRIMARY, wire.FLAG_END_OF_FRAME, ctx_id, pay_p, false)"), true)
  test.eq!(sub_body.contains?("adapter_call_wddm_rpc_u64"), false)

  # Bug 4: ddi_reset_engine MUST compute LastAbortedFenceId from submitted fence (never raw unclamped hw fence)
  rst_body = extract_fn_section(submit_src, "pub trusted def ddi_reset_engine", "pub trusted def ddi_reset_from_timeout")
  test.eq!(rst_body.len > 0, true)
  test.eq!(rst_body.contains?("adapter_read_submitted_fence"), true)
  test.eq!(rst_body.contains?("sync.compute_reset_aborted_fence"), true)
  test.eq!(rst_body.contains?("adapter_read_hw_fence"), false)

  # Bug 4: ddi_pnp.dm MUST reset CL3 fences on boot & complete pending preemptions via DXGK_INTERRUPT_DMA_PREEMPTED
  pnp_src = match fs.read_string("src/ddi_pnp.dm") when Ok(s) then s when Err(_) then "".to_string end
  test.eq!(pnp_src.len > 0, true)
  test.eq!(pnp_src.contains?("adapter_reset_hw_fences"), true)
  test.eq!(pnp_src.contains?("sync.clamp_hw_fence_to_submitted"), true)
  test.eq!(pnp_src.contains?("abi.DXGK_INTERRUPT_DMA_PREEMPTED"), true)

  # Bug 5 (DIRQL spinlock BSOD / WinRE regression):
  # adapter_send_wddm_cmd MUST reject DIRQL (nt.current_irql > 2) BEFORE calling ke_acquire_spin_lock_raise_to_dpc,
  # and ddi_set_vidpn_source_address MUST guard nt.current_irql <= 2 before calling adapter_send_wddm_cmd!
  adp_src = match fs.read_string("src/adapter.dm") when Ok(s) then s when Err(_) then "".to_string end
  test.eq!(adp_src.len > 0, true)
  send_body = extract_fn_section(adp_src, "pub def adapter_send_wddm_cmd(", "pub def adapter_call_wddm_rpc_u64(")
  test.eq!(send_body.len > 0, true)
  test.eq!(send_body.contains?("nt.current_irql > 2_u8"), true)
  svsa_body = extract_fn_section(submit_src, "pub trusted def ddi_set_vidpn_source_address", "pub trusted def ddi_pin_direct_flip_resources")
  test.eq!(svsa_body.len > 0, true)
  test.eq!(svsa_body.contains?("nt.current_irql <= 2_u8"), true)
  test.eq!(svsa_body.contains?("ring_present_doorbell"), true)
  test.eq!(svsa_body.contains?("active_primary_phys_addr"), true)

  # Bug 6 (0x116 VIDEO_TDR_FAILURE regression):
  # DXGK_INTERRUPT_CRTC_VSYNC MUST report CrtcVsync.PhysicalAddress (+16) from active_primary_phys_addr
  # so dxgkrnl retires VSync flips instead of timing out every 2s into BugCheck 0x116, and
  # ddi_reset_from_timeout MUST call adapter_reset_hw_fences!
  isr_body = extract_fn_section(pnp_src, "pub trusted def ddi_interrupt_routine", "pub trusted def ddi_dpc_routine")
  test.eq!(isr_body.len > 0, true)
  test.eq!(isr_body.contains?("active_primary_phys_addr"), true)
  test.eq!(isr_body.contains?("notify_buf + 16_u64"), true)
  rft_body = extract_fn_section(submit_src, "pub trusted def ddi_reset_from_timeout", "pub trusted def ddi_restart_from_timeout")
  test.eq!(rft_body.len > 0, true)
  test.eq!(rft_body.contains?("adapter_reset_hw_fences"), true)

  # Bug 7 (Black DWM standard primary regression):
  # ddi_create_allocation MUST write authoritative host gid back to [IN/OUT] p_priv so OpenResource imports it!
  mem_src = match fs.read_string("src/ddi_memory.dm") when Ok(s) then s when Err(_) then "".to_string end
  ca_body = extract_fn_section(mem_src, "pub trusted def ddi_create_allocation", "pub trusted def ddi_open_allocation")
  test.eq!(ca_body.len > 0, true)
  test.eq!(ca_body.contains?("p_priv + Mem.offset_of[abi.HeliosUmdPrivateDriverData, :global_surf_id]()"), true)

  # Bug 8 (Post-soft-reboot / process-exit black screen regression):
  # 1. StartDevice (init_shm_superblock) MUST seed kmd_seq_counter + reclaim ALL prior-boot contexts/VRAM!
  # 2. ddi_destroy_process & ESC_RELEASE_SHM_QUEUE MUST emit Q0 delegated queue reclaim before freeing slot!
  pay_q7 = wire.encode_reclaim_queue(7_u64)
  test.eq!(pay_q7.len, 8_u32)
  test.eq!(pay_q7.bytes[0], 7_u8)
  test.eq!(pay_q7.bytes[7], 0_u8)
  pay_all = wire.encode_reclaim_queue(wire.RECLAIM_ALL_VM_QUEUES_ID)
  test.eq!(pay_all.len, 8_u32)
  test.eq!(pay_all.bytes[0], 0xFF_u8)
  test.eq!(pay_all.bytes[7], 0xFF_u8)

  init_sb_body = extract_fn_section(pnp_src, "def init_shm_superblock", "pub trusted def hotplug_work_item_routine")
  test.eq!(init_sb_body.len > 0, true)
  test.eq!(init_sb_body.contains?("RECLAIM_ALL_VM_QUEUES_ID"), true)
  test.eq!(init_sb_body.contains?("QPC_OFF_PRODUCED_CMD_SEQ"), true)

  dp_body = extract_fn_section(mem_src, "pub trusted def ddi_destroy_process", "pub trusted def ddi_flush_heap_transitions")
  test.eq!(dp_body.len > 0, true)
  test.eq!(dp_body.contains?("RECLAIM_QUEUE_CONTEXT_ID"), true)
  test.eq!(dp_body.contains?("encode_reclaim_queue"), true)

  lease_body = extract_fn_section(submit_src, "def handle_escape_lease_queue", "def handle_escape_sync_slot")
  test.eq!(lease_body.len > 0, true)
  test.eq!(lease_body.contains?("RECLAIM_QUEUE_CONTEXT_ID"), true)
  test.eq!(lease_body.contains?("Atomic.cas_i32"), true)

  # Bug 9 (Cross-boundary HPRS_PRESENT_FLAG_DEMOTE_DESKTOP parity + Paging fence isolation + Sync slot ownership):
  test.eq!(wire.HPRS_PRESENT_FLAG_DEMOTE_DESKTOP, 16_u16)
  test.eq!(wire.HPRS_PRESENT_FLAG_PERSISTENT_DESKTOP, 32_u16)
  # Paging SIGNAL_MONITORED_FENCE MUST NOT emit OP_WDDM_SIGNAL_FENCE (would clobber Node 0 kmd_fence_completed!)
  bpb_body = extract_fn_section(mem_src, "pub trusted def ddi_build_paging_buffer", "pub trusted def ddi_create_process")
  test.eq!(bpb_body.len > 0, true)
  test.eq!(bpb_body.contains?("OP_WDDM_SIGNAL_FENCE"), false)
  # ESC_FREE_SYNC_SLOT MUST verify process ownership & ESC_ALLOC_SYNC_SLOT MUST use Atomic.cas_i32
  ss_body = extract_fn_section(submit_src, "def handle_escape_sync_slot", "pub trusted def ddi_escape")
  test.eq!(ss_body.len > 0, true)
  test.eq!(ss_body.contains?("STATUS_ACCESS_DENIED"), true)
  test.eq!(ss_body.contains?("Atomic.cas_i32"), true)
end

def main
  test_abi_and_bar2_isolation!
  test_driver_init_data_wddm20_layout!
  test_segment4_stride_win10_and_win11!
  test_allocation_segment_sets_wddm20!
  test_wddm_submit_fence_clamp_and_irql_regressions!
  test_kmd_compring_sync_reply_u64!
  test_ring_wrap_8_16_24_guard_bytes!
  test_gpuva_and_shadow_page_table!
  test_shm_ring_slots_and_wire_encoders!
  test_sync_irq_coalescing_and_tdr!
  test_alloc_pins_escape_bounds_and_process_reclaim!
  test_vidpn_timing_edid_and_clipping!
  test_adversarial_prng_fuzz!
end

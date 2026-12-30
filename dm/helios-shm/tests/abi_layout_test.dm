# Helios SHM — Byte-Exact ABI Layout Parity, Alignment, Wire Codec & CRC32C Test Suite
# Verifies every struct size, alignment, and field byte offset against Rust `helios-shm`.

module HeliosShmAbiLayoutTest

import std.test as test
import std.os.ffi as ffi
import src.constants as c
import src.layout as layout
import src.doorbell as db
import src.ring as ring

def off_of(base: RawPtr, field: RawPtr) -> UInt64
  ffi.ptr_to_u64(field) - ffi.ptr_to_u64(base)
end

def test_superblock_abi!
  test.eq!(Mem.size_of[layout.ShmSuperblock](), 4096_u64)
  test.eq!(Mem.align_of[layout.ShmSuperblock](), 4096_u64)

  # Allocate 4096-byte zeroed instance on heap to avoid large stack frame and inspect exact field offsets
  sb = layout.ShmSuperblock.new(
    magic: FixedArray.filled(0_u8),
    version: 0_u32,
    total_shm_size: 0_u64,
    host_features: 0_u64,
    queue_count: 0_u32,
    queue_ctrl_stride: 0_u32,
    status_block_offset: 0_u64,
    status_block_size: 0_u64,
    queue_table_offset: 0_u64,
    queue_table_size: 0_u64,
    rings_offset: 0_u64,
    rings_size: 0_u64,
    bulk_arena_offset: 0_u64,
    bulk_arena_size: 0_u64,
    coherent_heap_offset: 0_u64,
    coherent_heap_size: 0_u64,
    coherent_heap_align: 0_u32,
    max_inline_packet_bytes: 0_u32,
    session_epoch: 0_u64,
    host_state: 0_u32,
    host_doorbell_mode: 0_u32,
    active_features: 0_u64,
    host_spin_budget_ns: 0_u64,
    _pad_host_handshake: FixedArray.filled(0_u8),
    guest_state: 0_u32,
    guest_requested_queues: 0_u32,
    guest_features: 0_u64,
    guest_pid_hash: 0_u64,
    guest_os_kind: 0_u32,
    _pad_guest_handshake: FixedArray.filled(0_u8),
    _reserved_superblock: FixedArray.filled(0_u8)
  )
  base = Mem.addr_of(sb)
  test.eq!(off_of(base, Mem.addr_of(sb.magic)), c.SB_OFF_MAGIC)
  test.eq!(off_of(base, Mem.addr_of(sb.version)), c.SB_OFF_VERSION)
  test.eq!(off_of(base, Mem.addr_of(sb.total_shm_size)), c.SB_OFF_TOTAL_SHM_SIZE)
  test.eq!(off_of(base, Mem.addr_of(sb.host_features)), c.SB_OFF_HOST_FEATURES)
  test.eq!(off_of(base, Mem.addr_of(sb.queue_count)), c.SB_OFF_QUEUE_COUNT)
  test.eq!(off_of(base, Mem.addr_of(sb.queue_ctrl_stride)), c.SB_OFF_QUEUE_CTRL_STRIDE)
  test.eq!(off_of(base, Mem.addr_of(sb.status_block_offset)), c.SB_OFF_STATUS_BLOCK_OFFSET)
  test.eq!(off_of(base, Mem.addr_of(sb.status_block_size)), c.SB_OFF_STATUS_BLOCK_SIZE)
  test.eq!(off_of(base, Mem.addr_of(sb.queue_table_offset)), c.SB_OFF_QUEUE_TABLE_OFFSET)
  test.eq!(off_of(base, Mem.addr_of(sb.queue_table_size)), c.SB_OFF_QUEUE_TABLE_SIZE)
  test.eq!(off_of(base, Mem.addr_of(sb.rings_offset)), c.SB_OFF_RINGS_OFFSET)
  test.eq!(off_of(base, Mem.addr_of(sb.rings_size)), c.SB_OFF_RINGS_SIZE)
  test.eq!(off_of(base, Mem.addr_of(sb.bulk_arena_offset)), c.SB_OFF_BULK_ARENA_OFFSET)
  test.eq!(off_of(base, Mem.addr_of(sb.bulk_arena_size)), c.SB_OFF_BULK_ARENA_SIZE)
  test.eq!(off_of(base, Mem.addr_of(sb.coherent_heap_offset)), c.SB_OFF_COHERENT_HEAP_OFFSET)
  test.eq!(off_of(base, Mem.addr_of(sb.coherent_heap_size)), c.SB_OFF_COHERENT_HEAP_SIZE)
  test.eq!(off_of(base, Mem.addr_of(sb.coherent_heap_align)), c.SB_OFF_COHERENT_HEAP_ALIGN)
  test.eq!(off_of(base, Mem.addr_of(sb.max_inline_packet_bytes)), c.SB_OFF_MAX_INLINE_PACKET_BYTES)
  test.eq!(off_of(base, Mem.addr_of(sb.session_epoch)), c.SB_OFF_SESSION_EPOCH)
  test.eq!(off_of(base, Mem.addr_of(sb.host_state)), c.SB_OFF_HOST_STATE)
  test.eq!(off_of(base, Mem.addr_of(sb.host_doorbell_mode)), c.SB_OFF_HOST_DOORBELL_MODE)
  test.eq!(off_of(base, Mem.addr_of(sb.active_features)), c.SB_OFF_ACTIVE_FEATURES)
  test.eq!(off_of(base, Mem.addr_of(sb.host_spin_budget_ns)), c.SB_OFF_HOST_SPIN_BUDGET_NS)
  test.eq!(off_of(base, Mem.addr_of(sb.guest_state)), c.SB_OFF_GUEST_STATE)
  test.eq!(off_of(base, Mem.addr_of(sb.guest_requested_queues)), c.SB_OFF_GUEST_REQUESTED_QUEUES)
  test.eq!(off_of(base, Mem.addr_of(sb.guest_features)), c.SB_OFF_GUEST_FEATURES)
  test.eq!(off_of(base, Mem.addr_of(sb.guest_pid_hash)), c.SB_OFF_GUEST_PID_HASH)
  test.eq!(off_of(base, Mem.addr_of(sb.guest_os_kind)), c.SB_OFF_GUEST_OS_KIND)
  test.eq!(off_of(base, Mem.addr_of(sb._reserved_superblock)), c.SB_OFF_RESERVED_SUPERBLOCK)
  puts("  [ok] ShmSuperblock 4096 B / align 4096 / all 29 field offsets exact")
end

def test_status_block_and_queue_ctrl_abi!
  test.eq!(Mem.size_of[layout.HostStatusBlock](), 4096_u64)
  test.eq!(Mem.align_of[layout.HostStatusBlock](), 4096_u64)

  hsb = layout.HostStatusBlock.new(
    host_heartbeat_ns: 0_u64,
    sticky_device_lost: 0_u32,
    first_async_error_vk_result: 0_i32,
    first_async_error_seq: 0_u64,
    first_async_error_queue_op: 0_u32,
    async_error_count: 0_u32,
    _pad_health: FixedArray.filled(0_u8),
    vram_used_bytes: 0_u64,
    vram_soft_limit_bytes: 0_u64,
    vram_hard_limit_bytes: 0_u64,
    vram_pressure_level: 0_u32,
    _pad_vram_align: 0_u32,
    vram_pressure_seq: 0_u64,
    _pad_vram: FixedArray.filled(0_u8),
    last_present_complete_id: 0_u64,
    last_present_timestamp_ns: 0_u64,
    encoder_queue_depth: 0_u32,
    target_refresh_mhz: 0_u32,
    last_encode_us: 0_u32,
    pacing_flags: 0_u32,
    pacing_phase_offset_ns: 0,
    _pad_present: FixedArray.filled(0_u8),
    kmd_fence_completed: 0_u64,
    kmd_fence_node1_completed: 0_u64,
    kmd_vsync_seq: 0_u64,
    kmd_irq_armed: 0_u32,
    kmd_active_primary_surface_id: 0_u32,
    kmd_active_present_id: 0_u64,
    _reserved_kmd: FixedArray.filled(0_u64),
    sync_slots: FixedArray.filled(0_u64)
  )
  hb = Mem.addr_of(hsb)
  test.eq!(off_of(hb, Mem.addr_of(hsb.host_heartbeat_ns)), 0x0000_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.sticky_device_lost)), 0x0008_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.first_async_error_vk_result)), 0x000C_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.first_async_error_seq)), 0x0010_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.first_async_error_queue_op)), 0x0018_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.async_error_count)), 0x001C_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.vram_used_bytes)), 0x0040_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.vram_soft_limit_bytes)), 0x0048_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.vram_hard_limit_bytes)), 0x0050_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.vram_pressure_level)), 0x0058_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.vram_pressure_seq)), 0x0060_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.last_present_complete_id)), 0x0080_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.last_present_timestamp_ns)), 0x0088_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.encoder_queue_depth)), 0x0090_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.target_refresh_mhz)), 0x0094_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.last_encode_us)), 0x0098_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.pacing_flags)), 0x009C_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.pacing_phase_offset_ns)), 0x00A0_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.kmd_fence_completed)), 0x00C0_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.kmd_fence_node1_completed)), 0x00C8_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.kmd_vsync_seq)), 0x00D0_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.kmd_irq_armed)), 0x00D8_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.kmd_active_primary_surface_id)), 0x00DC_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.kmd_active_present_id)), 0x00E0_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb._reserved_kmd)), 0x00E8_u64)
  test.eq!(off_of(hb, Mem.addr_of(hsb.sync_slots)), 0x0100_u64)
  test.eq!(c.sync_slot_partition(0_u16), 0_u8)
  test.eq!(c.sync_slot_partition(319_u16), 0_u8)
  test.eq!(c.sync_slot_partition(320_u16), 1_u8)
  test.eq!(c.sync_slot_partition(383_u16), 1_u8)
  test.eq!(c.sync_slot_partition(384_u16), 2_u8)
  test.eq!(c.sync_slot_partition(479_u16), 2_u8)
  test.eq!(c.sync_slot_partition(480_u16), 3_u8)
  test.eq!(c.HPRS_PRESENT_FLAG_PERSISTENT_DESKTOP, 32_u16)
  test.eq!(c.HPRS_PRESENT_FLAG_DEMOTE_DESKTOP, 64_u16)
  mut sbv = layout.StatusBlockView.from_addr(ffi.ptr_to_u64(hb))
  _ = sbv.advance_kmd_fence_completed!(42_u64)
  _ = sbv.advance_kmd_fence_node1_completed!(7_u64)
  _ = sbv.advance_kmd_vsync_seq!(99_u64)
  sbv.arm_kmd_irq!
  assert(sbv.consume_kmd_irq_armed!)
  assert(!sbv.consume_kmd_irq_armed!)
  sbv.store_kmd_active_primary_surface_id!(123_u32)
  sbv.store_kmd_active_present_id!(456_u64)
  test.eq!(sbv.load_kmd_fence_completed, 42_u64)
  test.eq!(sbv.load_kmd_fence_node1_completed, 7_u64)
  test.eq!(sbv.load_kmd_vsync_seq, 99_u64)
  test.eq!(sbv.load_kmd_active_primary_surface_id, 123_u32)
  test.eq!(sbv.load_kmd_active_present_id, 456_u64)

  test.eq!(Mem.size_of[layout.QueuePairControl](), 512_u64)
  test.eq!(Mem.align_of[layout.QueuePairControl](), 64_u64)
  qpc = layout.QueuePairControl.new(
    queue_id: 0_u32,
    queue_role: 0_u32,
    cmd_ring_offset: 0_u64,
    cmd_ring_capacity: 0_u64,
    comp_ring_offset: 0_u64,
    comp_ring_capacity: 0_u64,
    host_doorbell_vector: 0_u32,
    guest_doorbell_vector: 0_u32,
    _pad_geom: FixedArray.filled(0_u8),
    cmd_head: 0_u64,
    produced_cmd_seq: 0_u64,
    cmd_prod_state: 0_u32,
    _pad_cmd_prod: FixedArray.filled(0_u8),
    cmd_tail: 0_u64,
    consumed_cmd_seq: 0_u64,
    cmd_cons_state: 0_u32,
    _reserved_cmd_cons: 0_u32,
    _pad_cmd_cons: FixedArray.filled(0_u8),
    cmd_doorbell_kicks: 0_u64,
    _pad_cmd_diag: FixedArray.filled(0_u8),
    comp_head: 0_u64,
    produced_comp_seq: 0_u64,
    comp_prod_state: 0_u32,
    _pad_comp_prod: FixedArray.filled(0_u8),
    comp_tail: 0_u64,
    consumed_comp_seq: 0_u64,
    comp_cons_state: 0_u32,
    _reserved_comp_cons: 0_u32,
    _pad_comp_cons: FixedArray.filled(0_u8),
    comp_doorbell_kicks: 0_u64,
    _pad_comp_diag: FixedArray.filled(0_u8),
    _reserved_queue: FixedArray.filled(0_u8)
  )
  qb = Mem.addr_of(qpc)
  test.eq!(off_of(qb, Mem.addr_of(qpc.queue_id)), 0x000_u64)
  test.eq!(off_of(qb, Mem.addr_of(qpc.cmd_ring_offset)), 0x008_u64)
  test.eq!(off_of(qb, Mem.addr_of(qpc.comp_ring_offset)), 0x018_u64)
  test.eq!(off_of(qb, Mem.addr_of(qpc.cmd_head)), 0x040_u64)
  test.eq!(off_of(qb, Mem.addr_of(qpc.produced_cmd_seq)), 0x048_u64)
  test.eq!(off_of(qb, Mem.addr_of(qpc.cmd_prod_state)), 0x050_u64)
  test.eq!(off_of(qb, Mem.addr_of(qpc.cmd_tail)), 0x080_u64)
  test.eq!(off_of(qb, Mem.addr_of(qpc.consumed_cmd_seq)), 0x088_u64)
  test.eq!(off_of(qb, Mem.addr_of(qpc.cmd_cons_state)), 0x090_u64)
  test.eq!(off_of(qb, Mem.addr_of(qpc.cmd_doorbell_kicks)), 0x0C0_u64)
  test.eq!(off_of(qb, Mem.addr_of(qpc.comp_head)), 0x100_u64)
  test.eq!(off_of(qb, Mem.addr_of(qpc.produced_comp_seq)), 0x108_u64)
  test.eq!(off_of(qb, Mem.addr_of(qpc.comp_prod_state)), 0x110_u64)
  test.eq!(off_of(qb, Mem.addr_of(qpc.comp_tail)), 0x140_u64)
  test.eq!(off_of(qb, Mem.addr_of(qpc.consumed_comp_seq)), 0x148_u64)
  test.eq!(off_of(qb, Mem.addr_of(qpc.comp_cons_state)), 0x150_u64)
  test.eq!(off_of(qb, Mem.addr_of(qpc.comp_doorbell_kicks)), 0x180_u64)
  test.eq!(off_of(qb, Mem.addr_of(qpc._reserved_queue)), 0x1C0_u64)
  puts("  [ok] HostStatusBlock (4096 B) & QueuePairControl (512 B) exact offsets")
end

def test_wire_bulk_hprs_and_win_abi!
  # HeliosPacketHeader
  test.eq!(Mem.size_of[layout.HeliosPacketHeader](), 32_u64)
  test.eq!(Mem.align_of[layout.HeliosPacketHeader](), 8_u64)
  hdr = layout.HeliosPacketHeader.zero
  hb = Mem.addr_of(hdr)
  test.eq!(off_of(hb, Mem.addr_of(hdr.total_len)), 0_u64)
  test.eq!(off_of(hb, Mem.addr_of(hdr.opcode)), 4_u64)
  test.eq!(off_of(hb, Mem.addr_of(hdr.flags)), 6_u64)
  test.eq!(off_of(hb, Mem.addr_of(hdr.seq_id)), 8_u64)
  test.eq!(off_of(hb, Mem.addr_of(hdr.context_id)), 16_u64)
  test.eq!(off_of(hb, Mem.addr_of(hdr.payload_len)), 24_u64)
  test.eq!(off_of(hb, Mem.addr_of(hdr.crc32c)), 28_u64)

  # BulkSubArenaControl / BulkQueueControl / BulkArenaHeader / BulkArenaRef
  test.eq!(Mem.size_of[layout.BulkSubArenaControl](), 128_u64)
  test.eq!(Mem.align_of[layout.BulkSubArenaControl](), 64_u64)
  sub = layout.BulkSubArenaControl.new(
    offset: 0_u64, capacity: 0_u64, head: 0_u64,
    _pad_prod: FixedArray.filled(0_u8),
    tail: 0_u64, _pad_cons: FixedArray.filled(0_u8)
  )
  sb = Mem.addr_of(sub)
  test.eq!(off_of(sb, Mem.addr_of(sub.offset)), 0x00_u64)
  test.eq!(off_of(sb, Mem.addr_of(sub.capacity)), 0x08_u64)
  test.eq!(off_of(sb, Mem.addr_of(sub.head)), 0x10_u64)
  test.eq!(off_of(sb, Mem.addr_of(sub.tail)), 0x40_u64)

  test.eq!(Mem.size_of[layout.BulkQueueControl](), 256_u64)
  test.eq!(Mem.align_of[layout.BulkQueueControl](), 64_u64)
  test.eq!(Mem.size_of[layout.BulkArenaHeader](), c.BULK_ARENA_HEADER_SIZE)
  test.eq!(Mem.align_of[layout.BulkArenaHeader](), 4096_u64)
  bah = layout.BulkArenaHeader.new(
    magic: c.magic_hlba_bytes,
    version: 1_u32,
    queue_count: 4_u32,
    max_slice_divisor: 2_u32,
    total_arena_size: 0_u64,
    data_offset_rel: c.BULK_ARENA_HEADER_SIZE,
    _pad_meta: FixedArray.filled(0_u8),
    queues: FixedArray.filled(layout.BulkQueueControl.new(
      g2h: sub,
      h2g: sub
    )),
    _pad_tail: FixedArray.filled(0_u8)
  )
  bah_b = Mem.addr_of(bah)
  test.eq!(off_of(bah_b, Mem.addr_of(bah.magic)), 0_u64)
  test.eq!(off_of(bah_b, Mem.addr_of(bah.version)), 4_u64)
  test.eq!(off_of(bah_b, Mem.addr_of(bah.queue_count)), 8_u64)
  test.eq!(off_of(bah_b, Mem.addr_of(bah.max_slice_divisor)), 12_u64)
  test.eq!(off_of(bah_b, Mem.addr_of(bah.total_arena_size)), 16_u64)
  test.eq!(off_of(bah_b, Mem.addr_of(bah.data_offset_rel)), 24_u64)
  test.eq!(off_of(bah_b, Mem.addr_of(bah.queues)), 64_u64)

  test.eq!(Mem.size_of[layout.BulkArenaRef](), 16_u64)
  test.eq!(Mem.align_of[layout.BulkArenaRef](), 8_u64)
  bref = layout.BulkArenaRef.zero
  bb = Mem.addr_of(bref)
  test.eq!(off_of(bb, Mem.addr_of(bref.offset)), 0_u64)
  test.eq!(off_of(bb, Mem.addr_of(bref.len)), 8_u64)
  test.eq!(off_of(bb, Mem.addr_of(bref.arena_epoch)), 12_u64)
  test.eq!(off_of(bb, Mem.addr_of(bref.flags)), 14_u64)

  # HPRS structs
  test.eq!(Mem.size_of[layout.RegisterSwapchainImage](), 168_u64)
  test.eq!(Mem.align_of[layout.RegisterSwapchainImage](), 8_u64)
  reg_img = layout.RegisterSwapchainImage.new(
    magic: c.magic_hprs_bytes, msg_type: c.HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE,
    flags: c.REG_FLAG_HAS_DEVICE_UUID, vm_id_hash: 0_u64, vm_id: FixedArray.filled(0_u8),
    surface_id: 0_u64, image_index: 0_u32, width: 0_u32, height: 0_u32, vk_format: 0_i32,
    drm_fourcc: 0_u32, _pad_fourcc: 0_u32, drm_modifier: 0_u64, stride: 0_u32,
    plane_count: 0_u8, _pad_stride: FixedArray.filled(0_u8), offset: 0_u64,
    allocation_size: 0_u64, memory_type_index: 0_u32, gpu_index: 0_u32,
    device_uuid: FixedArray.filled(0_u8)
  )
  rb = Mem.addr_of(reg_img)
  test.eq!(off_of(rb, Mem.addr_of(reg_img.magic)), 0_u64)
  test.eq!(off_of(rb, Mem.addr_of(reg_img.msg_type)), 4_u64)
  test.eq!(off_of(rb, Mem.addr_of(reg_img.flags)), 6_u64)
  test.eq!(off_of(rb, Mem.addr_of(reg_img.vm_id_hash)), 8_u64)
  test.eq!(off_of(rb, Mem.addr_of(reg_img.vm_id)), 16_u64)
  test.eq!(off_of(rb, Mem.addr_of(reg_img.surface_id)), 80_u64)
  test.eq!(off_of(rb, Mem.addr_of(reg_img.image_index)), 88_u64)
  test.eq!(off_of(rb, Mem.addr_of(reg_img.width)), 92_u64)
  test.eq!(off_of(rb, Mem.addr_of(reg_img.height)), 96_u64)
  test.eq!(off_of(rb, Mem.addr_of(reg_img.vk_format)), 100_u64)
  test.eq!(off_of(rb, Mem.addr_of(reg_img.drm_fourcc)), 104_u64)
  test.eq!(off_of(rb, Mem.addr_of(reg_img.drm_modifier)), 112_u64)
  test.eq!(off_of(rb, Mem.addr_of(reg_img.stride)), 120_u64)
  test.eq!(off_of(rb, Mem.addr_of(reg_img.plane_count)), 124_u64)
  test.eq!(off_of(rb, Mem.addr_of(reg_img.offset)), 128_u64)
  test.eq!(off_of(rb, Mem.addr_of(reg_img.allocation_size)), 136_u64)
  test.eq!(off_of(rb, Mem.addr_of(reg_img.memory_type_index)), 144_u64)
  test.eq!(off_of(rb, Mem.addr_of(reg_img.gpu_index)), 148_u64)
  test.eq!(off_of(rb, Mem.addr_of(reg_img.device_uuid)), 152_u64)

  test.eq!(Mem.size_of[layout.ExtraPlaneLayout](), 16_u64)
  test.eq!(Mem.align_of[layout.ExtraPlaneLayout](), 8_u64)
  epl = layout.ExtraPlaneLayout.new(offset: 0_u64, stride: 0_u32, _pad: 0_u32)
  eb = Mem.addr_of(epl)
  test.eq!(off_of(eb, Mem.addr_of(epl.offset)), 0_u64)
  test.eq!(off_of(eb, Mem.addr_of(epl.stride)), 8_u64)
  test.eq!(off_of(eb, Mem.addr_of(epl._pad)), 12_u64)

  test.eq!(Mem.size_of[layout.PresentSlot](), 64_u64)
  test.eq!(Mem.align_of[layout.PresentSlot](), 8_u64)
  ps = layout.PresentSlot.new(
    magic: c.magic_hprs_bytes, msg_type: c.HPRS_MSG_PRESENT_SLOT, flags: 0_u16,
    vm_id_hash: 0_u64, surface_id: 0_u64, image_index: 0_u32, reserved: 0_u32,
    wait_timeline_value: 0_u64, signal_timeline_value: 0_u64, present_id: 0_u64, guest_submit_ns: 0_u64
  )
  pb = Mem.addr_of(ps)
  test.eq!(off_of(pb, Mem.addr_of(ps.magic)), 0_u64)
  test.eq!(off_of(pb, Mem.addr_of(ps.msg_type)), 4_u64)
  test.eq!(off_of(pb, Mem.addr_of(ps.flags)), 6_u64)
  test.eq!(off_of(pb, Mem.addr_of(ps.vm_id_hash)), 8_u64)
  test.eq!(off_of(pb, Mem.addr_of(ps.surface_id)), 16_u64)
  test.eq!(off_of(pb, Mem.addr_of(ps.image_index)), 24_u64)
  test.eq!(off_of(pb, Mem.addr_of(ps.reserved)), 28_u64)
  test.eq!(off_of(pb, Mem.addr_of(ps.wait_timeline_value)), 32_u64)
  test.eq!(off_of(pb, Mem.addr_of(ps.signal_timeline_value)), 40_u64)
  test.eq!(off_of(pb, Mem.addr_of(ps.present_id)), 48_u64)
  test.eq!(off_of(pb, Mem.addr_of(ps.guest_submit_ns)), 56_u64)

  test.eq!(Mem.size_of[layout.PresentAck](), 48_u64)
  test.eq!(Mem.align_of[layout.PresentAck](), 8_u64)
  pa = layout.PresentAck.new(
    magic: c.magic_hprs_bytes, msg_type: c.HPRS_MSG_PRESENT_ACK, status: c.PRESENT_ACK_STATUS_OK,
    surface_id: 0_u64, image_index: 0_u32, encoder_queue_depth: 0_u32,
    present_id: 0_u64, encode_complete_ns: 0_u64, target_refresh_mhz: 0_u32, reserved: 0_u32
  )
  pab = Mem.addr_of(pa)
  test.eq!(off_of(pab, Mem.addr_of(pa.magic)), 0_u64)
  test.eq!(off_of(pab, Mem.addr_of(pa.status)), 6_u64)
  test.eq!(off_of(pab, Mem.addr_of(pa.surface_id)), 8_u64)
  test.eq!(off_of(pab, Mem.addr_of(pa.image_index)), 16_u64)
  test.eq!(off_of(pab, Mem.addr_of(pa.encoder_queue_depth)), 20_u64)
  test.eq!(off_of(pab, Mem.addr_of(pa.present_id)), 24_u64)
  test.eq!(off_of(pab, Mem.addr_of(pa.encode_complete_ns)), 32_u64)
  test.eq!(off_of(pab, Mem.addr_of(pa.target_refresh_mhz)), 40_u64)
  test.eq!(off_of(pab, Mem.addr_of(pa.reserved)), 44_u64)

  test.eq!(Mem.size_of[layout.UnregisterSurface](), 24_u64)
  test.eq!(Mem.align_of[layout.UnregisterSurface](), 8_u64)
  us = layout.UnregisterSurface.new(
    magic: c.magic_hprs_bytes, msg_type: c.HPRS_MSG_UNREGISTER_SURFACE,
    flags: 0_u16, vm_id_hash: 0_u64, surface_id: 0_u64
  )
  ub = Mem.addr_of(us)
  test.eq!(off_of(ub, Mem.addr_of(us.vm_id_hash)), 8_u64)
  test.eq!(off_of(ub, Mem.addr_of(us.surface_id)), 16_u64)

  test.eq!(Mem.size_of[layout.SetCursorHeader](), 32_u64)
  test.eq!(Mem.align_of[layout.SetCursorHeader](), 8_u64)
  sc = layout.SetCursorHeader.new(
    magic: c.magic_hprs_bytes, msg_type: c.HPRS_MSG_SET_CURSOR,
    flags: c.CURSOR_FLAG_VISIBLE, vm_id_hash: 0_u64, surface_id: 0_u64,
    width: 32_u16, height: 32_u16, hotspot_x: 1_u16, hotspot_y: 2_u16
  )
  scb = Mem.addr_of(sc)
  test.eq!(off_of(scb, Mem.addr_of(sc.width)), 24_u64)
  test.eq!(off_of(scb, Mem.addr_of(sc.height)), 26_u64)
  test.eq!(off_of(scb, Mem.addr_of(sc.hotspot_x)), 28_u64)
  test.eq!(off_of(scb, Mem.addr_of(sc.hotspot_y)), 30_u64)

  # Windows helios_shm.sys IOCTL ABI structs & codes
  test.eq!(Mem.size_of[layout.HeliosShmInfo](), 24_u64)
  test.eq!(Mem.size_of[layout.HeliosShmMapResp](), 24_u64)
  info = layout.HeliosShmInfo.new(
    magic: c.HELIOS_SHM_DRIVER_MAGIC, version: c.HELIOS_SHM_DRIVER_VERSION,
    cache_mode: c.HELIOS_SHM_CACHE_WB, reserved: 0_u32, bar2_size: c.MIN_HELIOS_SHM_BAR2_SIZE
  )
  ib = Mem.addr_of(info)
  test.eq!(off_of(ib, Mem.addr_of(info.magic)), 0_u64)
  test.eq!(off_of(ib, Mem.addr_of(info.version)), 4_u64)
  test.eq!(off_of(ib, Mem.addr_of(info.cache_mode)), 8_u64)
  test.eq!(off_of(ib, Mem.addr_of(info.reserved)), 12_u64)
  test.eq!(off_of(ib, Mem.addr_of(info.bar2_size)), 16_u64)

  resp = layout.HeliosShmMapResp.new(
    ptr: 0x10000000_u64, size: c.MIN_HELIOS_SHM_BAR2_SIZE,
    cache_mode: c.HELIOS_SHM_CACHE_WC, reserved: 0_u32
  )
  mb = Mem.addr_of(resp)
  test.eq!(off_of(mb, Mem.addr_of(resp.ptr)), 0_u64)
  test.eq!(off_of(mb, Mem.addr_of(resp.size)), 8_u64)
  test.eq!(off_of(mb, Mem.addr_of(resp.cache_mode)), 16_u64)
  test.eq!(off_of(mb, Mem.addr_of(resp.reserved)), 20_u64)

  test.eq!(c.win32_ctl_code(0x8000_u64, 0x800_u64, 0_u64, 0_u64).to_u32, c.IOCTL_HELIOS_SHM_GET_INFO)
  test.eq!(c.win32_ctl_code(0x8000_u64, 0x801_u64, 0_u64, 0_u64).to_u32, c.IOCTL_HELIOS_SHM_MAP)
  test.eq!(c.win32_ctl_code(0x8000_u64, 0x802_u64, 0_u64, 0_u64).to_u32, c.IOCTL_HELIOS_SHM_UNMAP)
  test.eq!(c.HELIOS_SHM_WIN_DEVICE_PATH, r"\\.\HeliosShm")
  assert(c.magic_eq_u32?(c.magic_hlos_bytes, c.HELIOS_SHM_MAGIC_U32))
  assert(!c.magic_eq_u32?(c.magic_hlos_bytes, c.HELIOS_BULK_ARENA_MAGIC_U32))
  assert(c.magic_eq_u32?(c.magic_hlba_bytes, c.HELIOS_BULK_ARENA_MAGIC_U32))
  assert(c.magic_eq_u32?(c.magic_hprs_bytes, c.HELIOS_PRESENT_MAGIC_U32))
  test.eq!(c.pack_proto_version(1_u64, 0_u64).to_u32, c.HELIOS_PROTO_VERSION)
  test.eq!(c.pack_queue_op(3_u64, 0x0123_u64), (3_u64 << 16_u64) | 0x0123_u64)
  test.eq!(c.next_pow2_u64(4097_u64), 8192_u64)
  test.eq!(layout.shm_packet_total_len(0_u64), 32_u64)
  test.eq!(layout.shm_packet_total_len(13_u64), 48_u64)
  test.eq!(layout.stream_packet_total_len(100_u64), 132_u64)
  test.eq!(layout.packet_pad_bytes(0_u64), 0_u64)
  test.eq!(layout.packet_pad_bytes(1_u64), 7_u64)
  test.eq!(layout.bulk_queue_ctrl_byte_offset(3_u64), 64_u64 + 3_u64 * 256_u64)
  test.eq!(layout.clamp_vram_pressure(1_u64), 1_u64)
  test.eq!(layout.clamp_vram_pressure(9_u64), 2_u64)
  puts("  [ok] Wire, BulkArena, HPRS & Win32 helios_shm.sys ABI structs & magics exact")
end

def test_views_atomics_and_volatile_copy!
  # Atomic u32 & u64 helpers
  cell32: UInt32 = 10_u32
  a32 = ffi.ptr_to_u64(Mem.addr_of(mut cell32))
  test.eq!(layout.atomic_load_u32_relaxed(a32), 10_u32)
  layout.atomic_store_u32_relaxed(a32, 20_u32)
  test.eq!(layout.atomic_load_u32_acquire(a32), 20_u32)
  layout.atomic_store_u32_release(a32, 30_u32)
  test.eq!(layout.atomic_load_u32_seq_cst(a32), 30_u32)
  layout.atomic_store_u32_seq_cst(a32, 40_u32)
  assert(!layout.atomic_cas_u32(a32, 30_u32, 50_u32))
  assert(layout.atomic_cas_u32(a32, 40_u32, 50_u32))
  test.eq!(layout.atomic_load_u32_relaxed(a32), 50_u32)

  cell64: UInt64 = 100_u64
  a64 = ffi.ptr_to_u64(Mem.addr_of(mut cell64))
  test.eq!(layout.atomic_fetch_max_u64(a64, 50_u64), 100_u64)
  test.eq!(layout.atomic_fetch_max_u64(a64, 250_u64), 100_u64)
  test.eq!(Atomic.load_u64_acquire(a64), 250_u64)

  # SuperblockView & StatusBlockView direct getter/setter roundtrip
  sb_buf = Array[UInt8].with_capacity(4096_u64)
  sb_buf.resize!(4096_u64)
  sb_addr = ffi.ptr_to_u64(sb_buf.as_ptr)
  ring.volatile_zero_addr(sb_addr, 4096_u64)
  Mem.volatile_write_u32(sb_addr + c.SB_OFF_MAGIC, c.HELIOS_SHM_MAGIC_U32)
  Mem.volatile_write_u32(sb_addr + c.SB_OFF_VERSION, c.HELIOS_PROTO_VERSION)
  Mem.volatile_write_u64(sb_addr + c.SB_OFF_TOTAL_SHM_SIZE, 268435456_u64)
  Mem.volatile_write_u64(sb_addr + c.SB_OFF_HOST_FEATURES, c.FEAT_BULK_ARENA)
  Mem.volatile_write_u32(sb_addr + c.SB_OFF_QUEUE_COUNT, 4_u32)
  Mem.volatile_write_u32(sb_addr + c.SB_OFF_QUEUE_CTRL_STRIDE, c.QUEUE_PAIR_CONTROL_STRIDE)
  Mem.volatile_write_u64(sb_addr + c.SB_OFF_STATUS_BLOCK_OFFSET, 4096_u64)
  Mem.volatile_write_u64(sb_addr + c.SB_OFF_STATUS_BLOCK_SIZE, 4096_u64)
  Mem.volatile_write_u64(sb_addr + c.SB_OFF_QUEUE_TABLE_OFFSET, 8192_u64)
  Mem.volatile_write_u64(sb_addr + c.SB_OFF_QUEUE_TABLE_SIZE, 4096_u64)
  Mem.volatile_write_u64(sb_addr + c.SB_OFF_RINGS_OFFSET, 12288_u64)
  Mem.volatile_write_u64(sb_addr + c.SB_OFF_RINGS_SIZE, 1048576_u64)
  Mem.volatile_write_u64(sb_addr + c.SB_OFF_BULK_ARENA_OFFSET, 2097152_u64)
  Mem.volatile_write_u64(sb_addr + c.SB_OFF_BULK_ARENA_SIZE, 1069056_u64)
  Mem.volatile_write_u64(sb_addr + c.SB_OFF_COHERENT_HEAP_OFFSET, 4194304_u64)
  Mem.volatile_write_u64(sb_addr + c.SB_OFF_COHERENT_HEAP_SIZE, 16777216_u64)
  Mem.volatile_write_u32(sb_addr + c.SB_OFF_COHERENT_HEAP_ALIGN, 2097152_u32)
  Mem.volatile_write_u32(sb_addr + c.SB_OFF_MAX_INLINE_PACKET_BYTES, 262144_u32)
  Mem.volatile_write_u64(sb_addr + c.SB_OFF_SESSION_EPOCH, 0xCAFE_u64)

  sbv = layout.SuperblockView.from_addr(sb_addr)
  test.eq!(sbv.addr, sb_addr)
  test.eq!(sbv.magic_u32, c.HELIOS_SHM_MAGIC_U32)
  test.eq!(sbv.version, c.HELIOS_PROTO_VERSION)
  test.eq!(sbv.total_shm_size, 268435456_u64)
  test.eq!(sbv.host_features, c.FEAT_BULK_ARENA)
  test.eq!(sbv.queue_count, 4_u32)
  test.eq!(sbv.queue_ctrl_stride, c.QUEUE_PAIR_CONTROL_STRIDE)
  test.eq!(sbv.status_block_offset, 4096_u64)
  test.eq!(sbv.status_block_size, 4096_u64)
  test.eq!(sbv.queue_table_offset, 8192_u64)
  test.eq!(sbv.queue_table_size, 4096_u64)
  test.eq!(sbv.rings_offset, 12288_u64)
  test.eq!(sbv.rings_size, 1048576_u64)
  test.eq!(sbv.bulk_arena_offset, 2097152_u64)
  test.eq!(sbv.bulk_arena_size, 1069056_u64)
  test.eq!(sbv.coherent_heap_offset, 4194304_u64)
  test.eq!(sbv.coherent_heap_size, 16777216_u64)
  test.eq!(sbv.coherent_heap_align, 2097152_u32)
  test.eq!(sbv.max_inline_packet_bytes, 262144_u32)
  test.eq!(sbv.session_epoch, 0xCAFE_u64)

  sbv.store_host_state_relaxed!(c.HOST_STATE_READY)
  test.eq!(sbv.load_host_state, c.HOST_STATE_READY)
  sbv.store_host_doorbell_mode_relaxed!(c.DOORBELL_MODE_FUTEX)
  test.eq!(sbv.load_host_doorbell_mode, c.DOORBELL_MODE_FUTEX)
  sbv.store_active_features_relaxed!(c.FEAT_BULK_ARENA | c.FEAT_MULTI_QUEUE)
  test.eq!(sbv.load_active_features, c.FEAT_BULK_ARENA | c.FEAT_MULTI_QUEUE)
  sbv.store_host_spin_budget_ns_relaxed!(50000_u64)
  test.eq!(sbv.load_host_spin_budget_ns, 50000_u64)
  sbv.store_guest_state_release!(c.GUEST_STATE_ACTIVE)
  test.eq!(sbv.load_guest_state, c.GUEST_STATE_ACTIVE)
  sbv.store_guest_requested_queues_relaxed!(4_u32)
  test.eq!(sbv.load_guest_requested_queues, 4_u32)
  sbv.store_guest_features_relaxed!(c.FEAT_COHERENT_SHM)
  test.eq!(sbv.load_guest_features, c.FEAT_COHERENT_SHM)
  sbv.store_guest_pid_hash_relaxed!(0x12345678_u64)
  test.eq!(sbv.load_guest_pid_hash, 0x12345678_u64)
  sbv.store_guest_os_kind_relaxed!(c.GUEST_OS_LINUX)
  test.eq!(sbv.load_guest_os_kind, c.GUEST_OS_LINUX)

  hsb_v = layout.StatusBlockView.from_addr(sb_addr)
  test.eq!(hsb_v.addr, sb_addr)

  # Volatile copy-in / copy-out / zero (aligned 75-byte and unaligned +1-offset paths)
  src_a = Array[UInt8].with_capacity(80_u64)
  dst_a = Array[UInt8].with_capacity(80_u64)
  src_a.resize!(80_u64)
  dst_a.resize!(80_u64)
  k: Size = 0_u64
  while k < 80_u64
    src_a[k] = ((k * 7_u64 + 3_u64) & 255_u64).to_u8
    dst_a[k] = 0xFF_u8
    k += 1_u64
  end
  sa = ffi.ptr_to_u64(src_a.as_ptr)
  da = ffi.ptr_to_u64(dst_a.as_ptr)
  ring.volatile_copy_in_addr(da, sa, 75_u64)
  test.eq!(dst_a[0_u64], src_a[0_u64])
  test.eq!(dst_a[74_u64], src_a[74_u64])
  ring.volatile_zero_addr(da, 80_u64)
  test.eq!(dst_a[0_u64], 0_u8)
  test.eq!(dst_a[74_u64], 0_u8)
  ring.volatile_copy_out_addr(sa + 1_u64, da + 1_u64, 73_u64)
  test.eq!(dst_a[1_u64], src_a[1_u64])
  test.eq!(dst_a[73_u64], src_a[73_u64])
  puts("  [ok] SuperblockView/StatusBlockView, atomic helpers & volatile copy/zero")
end

def test_alignment_wire_codecs_and_crc32c!
  test.eq!(c.align_up_8_u64(0_u64), 0_u64)
  test.eq!(c.align_up_8_u64(1_u64), 8_u64)
  test.eq!(c.align_up_8_u64(8_u64), 8_u64)
  test.eq!(c.align_up_8_u64(9_u64), 16_u64)
  test.eq!(c.align_up_64_u64(0_u64), 0_u64)
  test.eq!(c.align_up_64_u64(1_u64), 64_u64)
  test.eq!(c.align_up_64_u64(64_u64), 64_u64)
  test.eq!(c.align_up_4096_u64(0_u64), 0_u64)
  test.eq!(c.align_up_4096_u64(1_u64), 4096_u64)
  test.eq!(c.align_down_4096_u64(4095_u64), 0_u64)
  test.eq!(c.align_down_4096_u64(8193_u64), 8192_u64)
  test.eq!(c.align_up_2m_u64(1_u64), 2097152_u64)
  test.eq!(c.align_up_u64(1_u64, 256_u64), 256_u64)
  test.eq!(c.align_up_u64(256_u64, 256_u64), 256_u64)
  test.eq!(c.align_down_u64(511_u64, 256_u64), 256_u64)
  test.eq!(c.align_up_8_wrapping(UInt64::MAX), 0_u64)
  test.eq!(c.align_up_8_wrapping(UInt64::MAX - 7_u64), UInt64::MAX - 7_u64)
  test.eq!(c.align_up_8_wrapping(13_u64), 16_u64)
  test.eq!(c.align_up_64_wrapping(0_u64), 0_u64)
  test.eq!(c.align_up_64_wrapping(13_u64), 64_u64)
  test.eq!(c.align_up_64_wrapping(64_u64), 64_u64)
  test.eq!(c.align_up_64_wrapping(UInt64::MAX - 63_u64), UInt64::MAX - 63_u64)
  test.eq!(c.align_up_64_wrapping(UInt64::MAX), 0_u64)
  assert(!c.is_pow2_u64?(0_u64))
  assert(c.is_pow2_u64?(1_u64))
  assert(c.is_pow2_u64?(65536_u64))
  assert(!c.is_pow2_u64?(48000_u64))
  assert(c.valid_ring_capacity?(65536_u64))
  assert(!c.valid_ring_capacity?(32768_u64))
  assert(!c.valid_ring_capacity?(49152_u64))
  test.eq!(c.floor_pow2_u64(0_u64), 0_u64)
  test.eq!(c.floor_pow2_u64(256_u64), 256_u64)
  test.eq!(c.floor_pow2_u64(500_u64), 256_u64)
  db.wc_store_fence

  # Wire header roundtrip
  hdr_shm = layout.HeliosPacketHeader.new_shm(0x0123_u16, c.FLAG_SYNC_REPLY, 99_u64, 7_u64, 13_u32, 0xABCD1234_u32)
  test.eq!(hdr_shm.total_len, 48_u32)
  b32 = hdr_shm.to_le_bytes
  decoded = layout.HeliosPacketHeader.from_le_bytes(b32)
  assert(decoded.eq?(hdr_shm))

  hdr_stream = layout.HeliosPacketHeader.new_stream(0x0123_u16, 0_u16, 5_u64, 2_u64, 13_u32, 0_u32)
  test.eq!(hdr_stream.total_len, 45_u32)
  assert(layout.HeliosPacketHeader.from_le_bytes(hdr_stream.to_le_bytes).eq?(hdr_stream))

  # Saturating stream length
  hdr_sat = layout.HeliosPacketHeader.new_stream(1_u16, 0_u16, 1_u64, 0_u64, 4294967295_u32, 0_u32)
  test.eq!(hdr_sat.total_len, 4294967295_u32)

  # BulkArenaRef roundtrip
  bref = layout.BulkArenaRef.new(offset: 0x1000_u64, len: 4096_u32, arena_epoch: 3_u16, flags: 0_u16)
  assert(layout.BulkArenaRef.from_le_bytes(bref.to_le_bytes).eq?(bref))

  # Castagnoli CRC32C check vectors (both Bytes & raw-address paths)
  test.eq!(ring.crc32c_bytes("123456789".as_bytes), 0xE3069283_u32)
  test.eq!(ring.crc32c_bytes("".as_bytes), 0x00000000_u32)
  vec_bytes = "123456789".as_bytes
  test.eq!(ring.crc32c_addr(ffi.ptr_to_u64(vec_bytes.as_ptr), vec_bytes.size), 0xE3069283_u32)
  test.eq!(ring.crc32c_addr(0_u64, 0_u64), 0x00000000_u32)

  # Larger buffer (> 256 B) consistency between crc32c_bytes and crc32c_addr
  big = Array[UInt8].with_capacity(512_u64)
  i: Size = 0_u64
  while i < 512_u64
    big.push!(((i * 31_u64 + 7_u64) & 255_u64).to_u8)
    i += 1_u64
  end
  c1 = ring.crc32c_bytes(big.as_bytes)
  c2 = ring.crc32c_addr(ffi.ptr_to_u64(big.as_ptr), big.size)
  test.eq!(c1, c2)
  assert(c1 != 0_u32)
  puts("  [ok] Alignment helpers, wire codecs & CRC32C vectors exact")
end

def main
  puts("=== Helios SHM ABI Layout & Codec Test Suite ===")
  test_superblock_abi!
  test_status_block_and_queue_ctrl_abi!
  test_wire_bulk_hprs_and_win_abi!
  test_views_atomics_and_volatile_copy!
  test_alignment_wire_codecs_and_crc32c!
  puts("OK all ABI layout, codec & CRC32C tests passed")
end

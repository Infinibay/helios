# Helios Protocol — Generational Handles & Opcodes/Header Test Suite
#
# Achieves 100% coverage of `src/handle.dm` and `src/opcodes.dm`, including
# C ABI layout assertions, all enum variants, generation wrap-around, domain
# classification, malformed inputs, and Rust byte-exact golden wire vectors.

module HeliosProtoHandleOpcodesTest

import std.test as test
import helios_shm.layout as shm_layout
import src.handle as handle
import src.opcodes as opcodes

def test_handle_abi_and_pack_unpack!
  test.eq!(Mem.size_of[handle.HeliosHandle](), 8_u64)
  test.eq!(Mem.align_of[handle.HeliosHandle](), 8_u64)

  # NULL handle invariants
  n = handle.HeliosHandle.null
  assert(n.null?)
  test.eq!(n.raw, 0_u64)
  test.eq!(n.type_tag_raw, 0_u8)
  test.eq!(n.device_slot, 0_u8)
  test.eq!(n.generation, 0_u16)
  test.eq!(n.slot_index, 0_u32)
  assert(n.validate(handle.HandleType::Buffer, 0_u8).none?)
  assert(handle.HeliosHandle.pack(handle.HandleType::Null, 0_u8, 1_u16, 0_u32).none?)
  assert(handle.HeliosHandle.pack(handle.HandleType::Buffer, 0_u8, 0_u16, 0_u32).none?)

  # Golden vector parity with Rust:
  # HeliosHandle::pack(HandleType::Buffer=0x07, device_slot=3, generation=42, slot_index=0x0001_ABCD)
  # => 0x0703_002A_0001_ABCD
  h = match handle.HeliosHandle.pack(handle.HandleType::Buffer, 3_u8, 42_u16, 0x0001_ABCD_u32)
  when Some(v) then v
  when None
    assert(false)
    handle.HeliosHandle.null
  end
  assert(!h.null?)
  test.eq!(h.raw, 0x0703_002A_0001_ABCD_u64)
  test.eq!(h.type_tag_raw, 0x07_u8)
  match h.handle_type
  when Some(ty) then test.eq!(handle.handle_type_to_u8(ty), 0x07_u8)
  when None     then assert(false)
  end
  test.eq!(h.device_slot, 3_u8)
  test.eq!(h.generation, 42_u16)
  test.eq!(h.slot_index, 0x0001_ABCD_u32)

  # Validation pass & failure paths (wrong type, wrong device, zero generation, Null expected)
  match h.validate(handle.HandleType::Buffer, 3_u8)
  when Some(v)
    test.eq!(v.slot_index, 0x0001_ABCD_u32)
    test.eq!(v.generation, 42_u16)
  when None
    assert(false)
  end
  assert(h.validate(handle.HandleType::Image, 3_u8).none?)
  assert(h.validate(handle.HandleType::Buffer, 2_u8).none?)
  assert(h.validate(handle.HandleType::Null, 3_u8).none?)

  # Zero generation must be rejected even if type + device match
  bad_zero_gen = handle.HeliosHandle.from_raw((0x07_u64 << 56_u64) | 7_u64)
  assert(!bad_zero_gen.null?)
  assert(bad_zero_gen.validate(handle.HandleType::Buffer, 0_u8).none?)
  assert(!handle.handle_raw_valid?(bad_zero_gen.raw, 7_u64, 0_u64))

  # Generation wrap-around 65535 -> 1 (never 0)
  test.eq!(handle.next_generation(1_u16), 2_u16)
  test.eq!(handle.next_generation(65534_u16), 65535_u16)
  test.eq!(handle.next_generation(65535_u16), 1_u16)
  test.eq!(handle.advance_generation_n(65534_u16, 3_u64), 2_u16)
  test.eq!(handle.advance_generation_n(1_u16, 65535_u64), 1_u16)

  # Exhaustive HandleType 0x00..=0x20 round-trip + invalid tags
  mut tag = 0_u32
  while tag <= 32_u32
    t8 = tag.to_u8
    assert(handle.handle_type_valid?(t8))
    if tag == 0_u32
      assert(!handle.handle_type_non_null?(t8))
    else
      assert(handle.handle_type_non_null?(t8))
    end
    match handle.handle_type_from_u8(t8)
    when Some(ht)
      test.eq!(handle.handle_type_to_u8(ht), t8)
      cap = handle.handle_cap_for_type(ht)
      if tag >= 6_u32 && tag != 12_u32 && tag != 27_u32 && tag != 29_u32 && tag != 30_u32
        assert(cap > 0_u64)
        assert(handle.handle_slot_within_cap?(0_u64, cap))
        assert(!handle.handle_slot_within_cap?(cap, cap))
      end
    when None
      assert(false)
    end
    tag += 1_u32
  end
  assert(!handle.handle_type_valid?(0x21_u8))
  assert(!handle.handle_type_non_null?(0x21_u8))
  assert(handle.handle_type_from_u8(0x21_u8).none?)
  assert(handle.handle_type_from_u8(0xFF_u8).none?)

  # Canonical cap constants parity
  test.eq!(handle.MAX_DEVICE_MEMORY, 16_384_u64)
  test.eq!(handle.MAX_BUFFERS, 131_072_u64)
  test.eq!(handle.MAX_SWAPCHAINS, 64_u64)
  test.eq!(handle.MAX_ACCELERATION_STRUCTURES, 65_536_u64)
  test.eq!(handle.MAX_DEFERRED_OPERATIONS, 4_096_u64)
  # Direct verified pack/unpack raw kernel checks
  raw_p = handle.pack_handle_raw(7_u64, 3_u64, 42_u64, 0x0001_ABCD_u64)
  test.eq!(raw_p, 0x0703_002A_0001_ABCD_u64)
  test.eq!(handle.unpack_handle_type(raw_p), 7_u64)
  test.eq!(handle.unpack_handle_device_slot(raw_p), 3_u64)
  test.eq!(handle.unpack_handle_generation(raw_p), 42_u64)
  test.eq!(handle.unpack_handle_slot_index(raw_p), 0x0001_ABCD_u64)

  puts("  [ok] handle (ABI, pack/unpack golden vector, all 33 HandleTypes, gen wrap, caps)")
end

def test_opcodes_headers_and_golden_vectors!
  # C ABI sizes & alignments matching Rust `const _: () = { assert!(size_of/align_of) }`
  test.eq!(Mem.size_of[shm_layout.HeliosPacketHeader](), 32_u64)
  test.eq!(Mem.align_of[shm_layout.HeliosPacketHeader](), 8_u64)
  test.eq!(Mem.size_of[shm_layout.BulkArenaRef](), 16_u64)
  test.eq!(Mem.align_of[shm_layout.BulkArenaRef](), 8_u64)
  test.eq!(Mem.size_of[opcodes.WaitQueueSeqPayload](), 16_u64)
  test.eq!(Mem.align_of[opcodes.WaitQueueSeqPayload](), 8_u64)

  # Alignment & framing theorems
  test.eq!(opcodes.align_up_8(0_u64), 0_u64)
  test.eq!(opcodes.align_up_8(1_u64), 8_u64)
  test.eq!(opcodes.align_up_8(8_u64), 8_u64)
  test.eq!(opcodes.align_up_8(13_u64), 16_u64)
  test.eq!(opcodes.shm_packet_total_len(0_u64), 32_u64)
  test.eq!(opcodes.shm_packet_total_len(5_u64), 40_u64)
  test.eq!(opcodes.stream_packet_total_len(12_u64), 44_u64)
  test.eq!(opcodes.effective_stream_cap(16_384_u64), 16_384_u64)
  test.eq!(opcodes.effective_stream_cap(999_999_999_u64), 67_108_864_u64)

  # stream_header_valid?
  assert(opcodes.stream_header_valid?(44_u64, 12_u64, opcodes.OP_WSI_CREATE_SWAPCHAIN, opcodes.FLAG_SYNC_REPLY, 16_384_u64))
  assert(!opcodes.stream_header_valid?(32_u64, 0_u64, opcodes.OP_NOP_PAD, 0_u16, 16_384_u64))
  assert(!opcodes.stream_header_valid?(48_u64, 16_u64, opcodes.OP_CTRL_PING, opcodes.FLAG_BULK_REF, 16_384_u64))
  assert(!opcodes.stream_header_valid?(45_u64, 12_u64, opcodes.OP_CTRL_PING, 0_u16, 16_384_u64))
  assert(!opcodes.stream_header_valid?(20_000_u64, 19_968_u64, opcodes.OP_CTRL_AUTH_HELLO, 0_u16, 16_384_u64))

  # Opcode domain classification across every domain + gaps
  test.eq!(opcodes.opcode_domain(opcodes.OP_NOP_PAD), opcodes.DOMAIN_NOP_PAD)
  test.eq!(opcodes.opcode_domain(opcodes.OP_CTRL_AUTH_HELLO), opcodes.DOMAIN_CTRL)
  test.eq!(opcodes.opcode_domain(opcodes.OP_CTRL_SHUTDOWN), opcodes.DOMAIN_CTRL)
  test.eq!(opcodes.opcode_domain(opcodes.OP_VK_CREATE_INSTANCE), opcodes.DOMAIN_VULKAN)
  test.eq!(opcodes.opcode_domain(opcodes.OP_VK_QUEUE_SUBMIT2), opcodes.DOMAIN_VULKAN)
  test.eq!(opcodes.opcode_domain(opcodes.OP_VK_CREATE_AS), opcodes.DOMAIN_VULKAN_RT)
  test.eq!(opcodes.opcode_domain(opcodes.OP_VK_GET_RT_SHADER_GROUP_STACK_SIZE), opcodes.DOMAIN_VULKAN_RT)
  test.eq!(opcodes.opcode_domain(opcodes.OP_WSI_CREATE_SWAPCHAIN), opcodes.DOMAIN_WSI)
  test.eq!(opcodes.opcode_domain(opcodes.OP_WSI_SET_CURSOR), opcodes.DOMAIN_WSI)
  test.eq!(opcodes.opcode_domain(opcodes.OP_EVT_VRAM_PRESSURE), opcodes.DOMAIN_EVENT)
  test.eq!(opcodes.opcode_domain(opcodes.OP_EVT_DEVICE_LOST), opcodes.DOMAIN_EVENT)
  test.eq!(opcodes.opcode_domain(opcodes.OP_CUDA_INIT), opcodes.DOMAIN_CUDA)
  test.eq!(opcodes.opcode_domain(opcodes.OP_CUDA_FUNC_GET_PARAM_INFO), opcodes.DOMAIN_CUDA)
  test.eq!(opcodes.opcode_domain(opcodes.OP_VK_EXPORT_SHARED_SURFACE), opcodes.DOMAIN_VULKAN)
  test.eq!(opcodes.opcode_domain(opcodes.OP_VK_IMPORT_SHARED_SYNC), opcodes.DOMAIN_VULKAN)
  test.eq!(opcodes.opcode_domain(opcodes.OP_WDDM_CREATE_STANDARD_SURFACE), opcodes.DOMAIN_WDDM)
  test.eq!(opcodes.opcode_domain(opcodes.OP_WDDM_RESET_ENGINE), opcodes.DOMAIN_WDDM)
  test.eq!(opcodes.opcode_domain(0x0008_u16), opcodes.DOMAIN_UNKNOWN)
  test.eq!(opcodes.opcode_domain(0xFFFF_u16), opcodes.DOMAIN_UNKNOWN)
  assert(!opcodes.opcode_allowed_on_stream?(opcodes.OP_NOP_PAD))
  assert(!opcodes.opcode_allowed_on_stream?(0x0008_u16))
  assert(opcodes.opcode_allowed_on_stream?(opcodes.OP_CTRL_PING))
  assert(opcodes.opcode_allowed_on_stream?(opcodes.OP_WDDM_SUBMIT_DMA_BATCH))
  assert(opcodes.opcode_cuda?(opcodes.OP_CUDA_RANGE_START))
  assert(opcodes.opcode_cuda?(opcodes.OP_CUDA_LAUNCH_KERNEL))
  assert(opcodes.opcode_cuda?(opcodes.OP_CUDA_RANGE_END))
  assert(!opcodes.opcode_cuda?(opcodes.OP_VK_QUEUE_SUBMIT2))
  assert(opcodes.opcode_wddm?(opcodes.OP_WDDM_CREATE_STANDARD_SURFACE))
  assert(opcodes.opcode_wddm?(opcodes.OP_WDDM_RESET_ENGINE))
  assert(!opcodes.opcode_wddm?(opcodes.OP_CUDA_INIT))

  # HeliosPacketHeader exact 32-byte golden vector (Rust parity)
  # total_len=44, opcode=0x0801, flags=1, seq_id=99, context_id=1, payload_len=12, crc32c=0x928AEFEE
  hdr = opcodes.packet_header_new_stream(
    opcodes.OP_WSI_CREATE_SWAPCHAIN,
    opcodes.FLAG_SYNC_REPLY,
    99_u64,
    1_u64,
    12_u32,
    0x928A_EFEE_u32
  )
  hb = opcodes.packet_header_to_le_bytes(hdr)
  mut expected_hdr = Array[UInt8].new
  expected_hdr.push!(44_u8); expected_hdr.push!(0_u8); expected_hdr.push!(0_u8); expected_hdr.push!(0_u8)
  expected_hdr.push!(1_u8);  expected_hdr.push!(8_u8); expected_hdr.push!(1_u8); expected_hdr.push!(0_u8)
  expected_hdr.push!(99_u8); expected_hdr.push!(0_u8); expected_hdr.push!(0_u8); expected_hdr.push!(0_u8)
  expected_hdr.push!(0_u8);  expected_hdr.push!(0_u8); expected_hdr.push!(0_u8); expected_hdr.push!(0_u8)
  expected_hdr.push!(1_u8);  expected_hdr.push!(0_u8); expected_hdr.push!(0_u8); expected_hdr.push!(0_u8)
  expected_hdr.push!(0_u8);  expected_hdr.push!(0_u8); expected_hdr.push!(0_u8); expected_hdr.push!(0_u8)
  expected_hdr.push!(12_u8); expected_hdr.push!(0_u8); expected_hdr.push!(0_u8); expected_hdr.push!(0_u8)
  expected_hdr.push!(238_u8); expected_hdr.push!(239_u8); expected_hdr.push!(138_u8); expected_hdr.push!(146_u8)

  mut hb_arr = Array[UInt8].with_capacity(32_u64)
  i = 0
  while i < 32
    test.eq!(hb[i], expected_hdr[i])
    hb_arr.push!(hb[i])
    i += 1
  end

  match opcodes.packet_header_from_bytes(hb_arr.as_bytes)
  when Some(dec)
    test.eq!(dec.total_len, 44_u32)
    test.eq!(dec.opcode, opcodes.OP_WSI_CREATE_SWAPCHAIN)
    test.eq!(dec.flags, opcodes.FLAG_SYNC_REPLY)
    test.eq!(dec.seq_id, 99_u64)
    test.eq!(dec.context_id, 1_u64)
    test.eq!(dec.payload_len, 12_u32)
    test.eq!(dec.crc32c, 0x928A_EFEE_u32)
  when None
    assert(false)
  end
  # Short buffer rejection
  assert(opcodes.packet_header_from_bytes(hb_arr.as_bytes[0_u64...31_u64]).none?)

  # SHM header rounding
  shm_hdr = opcodes.packet_header_new_shm(opcodes.OP_VK_QUEUE_SUBMIT2, 0_u16, 7_u64, 2_u64, 5_u32, 0_u32)
  test.eq!(shm_hdr.total_len, 40_u32)
  # Saturating stream header near u32::MAX
  sat_hdr = opcodes.packet_header_new_stream(opcodes.OP_CTRL_PING, 0_u16, 0_u64, 0_u64, 0xFFFF_FFF0_u32, 0_u32)
  test.eq!(sat_hdr.total_len, 0xFFFF_FFFF_u32)

  # BulkArenaRef exact 16-byte golden vector: offset=4096, len=300000, epoch=2, flags=1
  bref = shm_layout.BulkArenaRef.new(offset: 4096_u64, len: 300_000_u32, arena_epoch: 2_u16, flags: 1_u16)
  bb = opcodes.encode_bulk_ref(bref)
  mut bb_arr = Array[UInt8].with_capacity(16_u64)
  k = 0
  while k < 16
    bb_arr.push!(bb[k])
    k += 1
  end
  test.eq!(bb[0], 0_u8);   test.eq!(bb[1], 16_u8)
  test.eq!(bb[8], 224_u8); test.eq!(bb[9], 147_u8); test.eq!(bb[10], 4_u8); test.eq!(bb[11], 0_u8)
  test.eq!(bb[12], 2_u8);  test.eq!(bb[13], 0_u8)
  test.eq!(bb[14], 1_u8);  test.eq!(bb[15], 0_u8)

  match opcodes.decode_bulk_ref(bb_arr.as_bytes)
  when Some(dec_br)
    test.eq!(dec_br.offset, 4096_u64)
    test.eq!(dec_br.len, 300_000_u32)
    test.eq!(dec_br.arena_epoch, 2_u16)
    test.eq!(dec_br.flags, 1_u16)
  when None
    assert(false)
  end
  assert(opcodes.decode_bulk_ref(bb_arr.as_bytes[0_u64...12_u64]).none?)
  assert(opcodes.bulk_ref_payload_len_valid?(16_u64))
  assert(!opcodes.bulk_ref_payload_len_valid?(12_u64))
  assert(opcodes.bulk_ref_in_arena?(4096_u64, 300_000_u64, 4_194_304_u64))
  assert(!opcodes.bulk_ref_in_arena?(4096_u64, 0_u64, 4_194_304_u64))
  assert(!opcodes.bulk_ref_in_arena?(4_194_300_u64, 16_u64, 4_194_304_u64))

  # WaitQueueSeqPayload exact 16-byte golden vector: target_queue=3, target_seq=0x0102030405060708
  wqs = opcodes.WaitQueueSeqPayload.create(3_u16, 0x0102_0304_0506_0708_u64)
  wb = wqs.to_le_bytes
  mut wb_arr = Array[UInt8].with_capacity(16_u64)
  m = 0
  while m < 16
    wb_arr.push!(wb[m])
    m += 1
  end
  test.eq!(wb[0], 3_u8); test.eq!(wb[1], 0_u8)
  test.eq!(wb[8], 8_u8); test.eq!(wb[15], 1_u8)
  match opcodes.WaitQueueSeqPayload.from_le_bytes(wb_arr.as_bytes)
  when Some(dw)
    test.eq!(dw.target_queue, 3_u16)
    test.eq!(dw.target_seq, 0x0102_0304_0506_0708_u64)
  when None
    assert(false)
  end
  assert(opcodes.WaitQueueSeqPayload.from_le_bytes(wb_arr.as_bytes[0_u64...8_u64]).none?)

  # HeliosErrorCode exhaustive 0..=12 + unknown fallback -> InternalError(12)
  mut ec = 0_u32
  while ec <= 12_u32
    code = opcodes.helios_error_code_from_raw(ec)
    test.eq!(opcodes.helios_error_code_to_u32(code), ec)
    ec += 1_u32
  end
  test.eq!(opcodes.helios_error_code_to_u32(opcodes.helios_error_code_from_raw(999_u32)), 12_u32)
  puts("  [ok] opcodes (ABI, 32B header golden vector, BulkArenaRef, WaitQueueSeq, domains, error codes)")
end

def main
  puts("=== Helios Protocol Handle & Opcodes Test Suite ===")
  test_handle_abi_and_pack_unpack!
  test_opcodes_headers_and_golden_vectors!
  puts("OK all handle & opcodes tests passed")
end

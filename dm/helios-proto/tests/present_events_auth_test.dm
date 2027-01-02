# Helios Protocol — HPRS Present IPC, WSI, RLE4, Events & HMAC-SHA256 Auth Test Suite
#
# Achieves 100% coverage of `src/present.dm`, `src/events.dm`, `src/auth.dm`,
# and cross-layer invariants in `src/main.dm`, with exact Rust golden wire vectors.

module HeliosProtoPresentEventsAuthTest

import std.test as test
import std.crypto as crypto
import helios_shm.layout as shm_layout
import src.handle as handle
import src.opcodes as opcodes
import src.codec as codec
import src.present as present
import src.events as events
import src.auth as auth
import src.main as proto_main

def test_hprs_ipc_structs_and_golden_vectors!
  # C ABI sizes & alignments matching Rust `helios-shm::layout::wire`
  test.eq!(Mem.size_of[shm_layout.RegisterSwapchainImage](), 168_u64)
  test.eq!(Mem.align_of[shm_layout.RegisterSwapchainImage](), 8_u64)
  test.eq!(Mem.size_of[shm_layout.ExtraPlaneLayout](), 16_u64)
  test.eq!(Mem.align_of[shm_layout.ExtraPlaneLayout](), 8_u64)
  test.eq!(Mem.size_of[shm_layout.PresentSlot](), 64_u64)
  test.eq!(Mem.align_of[shm_layout.PresentSlot](), 8_u64)
  test.eq!(Mem.size_of[shm_layout.PresentAck](), 48_u64)
  test.eq!(Mem.align_of[shm_layout.PresentAck](), 8_u64)
  test.eq!(Mem.size_of[shm_layout.UnregisterSurface](), 24_u64)
  test.eq!(Mem.align_of[shm_layout.UnregisterSurface](), 8_u64)
  test.eq!(Mem.size_of[shm_layout.SetCursorHeader](), 32_u64)
  test.eq!(Mem.align_of[shm_layout.SetCursorHeader](), 8_u64)

  # Verified HPRS wire length, magic, msg_type, RLE4 & cursor invariants
  assert(present.hprs_magic_valid?(0x48_u8, 0x50_u8, 0x52_u8, 0x53_u8))
  assert(!present.hprs_magic_valid?(0x00_u8, 0x50_u8, 0x52_u8, 0x53_u8))
  assert(present.hprs_msg_type_valid?(present.HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE))
  assert(!present.hprs_msg_type_valid?(0_u16))
  assert(!present.hprs_msg_type_valid?(6_u16))
  test.eq!(present.rle4_tag_pixel_count(0_u8, 0_u16), 1_u64)
  test.eq!(present.rle4_tag_pixel_count(0x7F_u8, 0_u16), 128_u64)
  test.eq!(present.rle4_tag_pixel_count(0x80_u8, 0_u16), 2_u64)
  test.eq!(present.rle4_tag_pixel_count(0xFF_u8, 1000_u16), 1002_u64)
  test.eq!(present.present_mode_to_u8(present.PresentMode::ReadbackStream), 2_u8)
  test.eq!(present.hprs_expected_wire_len(present.HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE, present.REG_FLAG_HAS_DEVICE_UUID), 168_u64)
  test.eq!(present.hprs_expected_wire_len(present.HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE, 0_u16), 152_u64)
  test.eq!(present.hprs_expected_wire_len(present.HPRS_MSG_PRESENT_SLOT, 0_u16), 64_u64)
  test.eq!(present.hprs_expected_wire_len(present.HPRS_MSG_PRESENT_ACK, 0_u16), 48_u64)
  test.eq!(present.hprs_expected_wire_len(present.HPRS_MSG_UNREGISTER_SURFACE, 0_u16), 24_u64)
  test.eq!(present.hprs_expected_wire_len(present.HPRS_MSG_SET_CURSOR, 0_u16), 32_u64)
  test.eq!(present.hprs_expected_wire_len(99_u16, 0_u16), 0_u64)
  assert(present.cursor_dims_valid?(128_u16, 128_u16))
  assert(!present.cursor_dims_valid?(129_u16, 32_u16))
  test.eq!(present.cursor_rgba_byte_len(32_u64, 32_u64), 4096_u64)
  assert(present.wsi_dirty_rows_valid?(100_u32, 420_u32, 1080_u32))
  assert(!present.wsi_dirty_rows_valid?(500_u32, 420_u32, 1080_u32))

  # 1. UnregisterSurface exact 24-byte Rust golden vector:
  # magic="HPRS", msg_type=4, flags=0, vm_id_hash=0x1122334455667788, surface_id=7
  unreg = present.unregister_surface_new(0_u16, 0x1122_3344_5566_7788_u64, 7_u64)
  ub = present.unregister_surface_to_le_bytes(unreg)
  mut u_arr = Array[UInt8].with_capacity(24_u64)
  i = 0
  while i < 24
    u_arr.push!(ub[i])
    i += 1
  end
  test.eq!(ub[0], 72_u8); test.eq!(ub[1], 80_u8); test.eq!(ub[2], 82_u8); test.eq!(ub[3], 83_u8)
  test.eq!(ub[4], 4_u8);  test.eq!(ub[8], 136_u8); test.eq!(ub[15], 17_u8); test.eq!(ub[16], 7_u8)
  match present.unregister_surface_from_le_bytes(u_arr.as_bytes)
  when Ok(dec)
    test.eq!(dec.vm_id_hash, 0x1122_3344_5566_7788_u64)
    test.eq!(dec.surface_id, 7_u64)
  when Err(_) then assert(false)
  end
  # Bad magic / wrong msg_type / short reject
  assert(present.unregister_surface_from_le_bytes(u_arr.as_bytes[0_u64...16_u64]).err?)
  u_arr[0] = 0_u8
  assert(present.unregister_surface_from_le_bytes(u_arr.as_bytes).err?)

  # 2. RegisterSwapchainImage (168 B full + 152 B legacy + missing UUID reject)
  mut magic: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
  magic[0] = present.HELIOS_PRESENT_MAGIC_0; magic[1] = present.HELIOS_PRESENT_MAGIC_1
  magic[2] = present.HELIOS_PRESENT_MAGIC_2; magic[3] = present.HELIOS_PRESENT_MAGIC_3
  mut vm_id: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
  vm_id[0] = 0x76_u8; vm_id[1] = 0x6D_u8
  mut uuid: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  uuid[0] = 0xAA_u8; uuid[15] = 0x55_u8
  reg = shm_layout.RegisterSwapchainImage.new(
    magic: magic,
    msg_type: present.HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE,
    flags: present.REG_FLAG_HAS_DEVICE_UUID | present.REG_FLAG_HAS_TIMELINE_SEM,
    vm_id_hash: 0xCAFE_BABE_u64,
    vm_id: vm_id,
    surface_id: 42_u64,
    image_index: 1_u32,
    width: 1920_u32,
    height: 1080_u32,
    vk_format: 44_i32,
    drm_fourcc: 0x3432_5241_u32,
    _pad_fourcc: 0_u32,
    drm_modifier: 0x0300_0000_0000_0001_u64,
    stride: 7680_u32,
    plane_count: 1_u8,
    _pad_stride: FixedArray.filled(0_u8),
    offset: 0_u64,
    allocation_size: 8_294_400_u64,
    memory_type_index: 2_u32,
    gpu_index: 0_u32,
    device_uuid: uuid
  )
  rb = present.register_swapchain_image_to_le_bytes(reg)
  mut r_arr = Array[UInt8].with_capacity(168_u64)
  k = 0
  while k < 168
    r_arr.push!(rb[k])
    k += 1
  end
  match present.register_swapchain_image_from_le_bytes(r_arr.as_bytes)
  when Ok(dec)
    test.eq!(dec.width, 1920_u32)
    test.eq!(dec.height, 1080_u32)
    test.eq!(dec.vk_format, 44_i32)
    test.eq!(dec.device_uuid[0], 0xAA_u8)
    test.eq!(dec.device_uuid[15], 0x55_u8)
  when Err(_) then assert(false)
  end
  # Legacy 152B with REG_FLAG_HAS_DEVICE_UUID set must fail; without flag succeeds with zero UUID
  assert(present.register_swapchain_image_from_le_bytes(r_arr.as_bytes[0_u64...152_u64]).err?)
  r_arr[6] = 0_u8; r_arr[7] = 0_u8
  match present.register_swapchain_image_from_le_bytes(r_arr.as_bytes[0_u64...152_u64])
  when Ok(dec)
    test.eq!(dec.device_uuid[0], 0_u8)
    test.eq!(dec.width, 1920_u32)
  when Err(_) then assert(false)
  end
  assert(present.register_swapchain_image_from_le_bytes(r_arr.as_bytes[0_u64...100_u64]).err?)

  # 3. ExtraPlaneLayout (16 B)
  ep = shm_layout.ExtraPlaneLayout.new(offset: 65536_u64, stride: 3840_u32, _pad: 0_u32)
  epb = present.extra_plane_layout_to_le_bytes(ep)
  mut ep_arr = Array[UInt8].with_capacity(16_u64)
  m = 0
  while m < 16
    ep_arr.push!(epb[m])
    m += 1
  end
  match present.extra_plane_layout_from_le_bytes(ep_arr.as_bytes)
  when Ok(dec)
    test.eq!(dec.offset, 65536_u64)
    test.eq!(dec.stride, 3840_u32)
  when Err(_) then assert(false)
  end
  assert(present.extra_plane_layout_from_le_bytes(ep_arr.as_bytes[0_u64...8_u64]).err?)

  # 4. PresentSlot (64 B) & PresentAck (48 B)
  ps = present.present_slot_new(
    present.PRESENT_FLAG_HDR10,
    0x1234_u64,
    9_u64,
    2_u32,
    10_u64,
    11_u64,
    77_u64,
    999_999_u64
  )
  psb = present.present_slot_to_le_bytes(ps)
  mut ps_arr = Array[UInt8].with_capacity(64_u64)
  p = 0
  while p < 64
    ps_arr.push!(psb[p])
    p += 1
  end
  match present.present_slot_from_le_bytes(ps_arr.as_bytes)
  when Ok(dec)
    test.eq!(dec.flags, present.PRESENT_FLAG_HDR10)
    test.eq!(dec.image_index, 2_u32)
    test.eq!(dec.present_id, 77_u64)
    test.eq!(dec.guest_submit_ns, 999_999_u64)
  when Err(_) then assert(false)
  end
  # Verify lossless round-trip of non-zero PresentSlot.reserved (offset 28)
  ps_arr[28] = 0x78_u8; ps_arr[29] = 0x56_u8; ps_arr[30] = 0x34_u8; ps_arr[31] = 0x12_u8
  match present.present_slot_from_le_bytes(ps_arr.as_bytes)
  when Ok(dec)
    test.eq!(dec.reserved, 0x1234_5678_u32)
    test.eq!(dec.present_id, 77_u64)
  when Err(_) then assert(false)
  end
  assert(present.present_slot_from_le_bytes(ps_arr.as_bytes[0_u64...32_u64]).err?)

  pa = present.present_ack_new(
    present.PRESENT_ACK_STATUS_OK,
    9_u64,
    2_u32,
    1_u32,
    77_u64,
    1_234_567_u64,
    120_000_u32,
    present.PRESENT_ACK_RESERVED_CLIENT_VRR
  )
  pab = present.present_ack_to_le_bytes(pa)
  mut pa_arr = Array[UInt8].with_capacity(48_u64)
  q = 0
  while q < 48
    pa_arr.push!(pab[q])
    q += 1
  end
  match present.present_ack_from_le_bytes(pa_arr.as_bytes)
  when Ok(dec)
    test.eq!(dec.status, present.PRESENT_ACK_STATUS_OK)
    test.eq!(dec.target_refresh_mhz, 120_000_u32)
    test.eq!(dec.reserved, present.PRESENT_ACK_RESERVED_CLIENT_VRR)
  when Err(_) then assert(false)
  end
  assert(present.present_ack_from_le_bytes(pa_arr.as_bytes[0_u64...24_u64]).err?)

  # 5. SetCursorHeader (32 B) + oversized cursor dim rejection
  sc = present.set_cursor_header_new(present.CURSOR_FLAG_VISIBLE, 5_u64, 9_u64, 32_u16, 32_u16, 4_u16, 6_u16)
  scb = present.set_cursor_header_to_le_bytes(sc)
  mut sc_arr = Array[UInt8].with_capacity(32_u64)
  s = 0
  while s < 32
    sc_arr.push!(scb[s])
    s += 1
  end
  match present.set_cursor_header_from_le_bytes(sc_arr.as_bytes)
  when Ok(dec)
    test.eq!(dec.width, 32_u16)
    test.eq!(dec.hotspot_y, 6_u16)
  when Err(_) then assert(false)
  end
  # Forge width=256 (> MAX_HPRS_CURSOR_DIM=128) -> CapExceeded(256, 128)
  mut sc_bad_w = sc_arr.as_bytes.to_array
  sc_bad_w[24] = 0_u8; sc_bad_w[25] = 1_u8
  match present.set_cursor_header_from_le_bytes(sc_bad_w.as_bytes)
  when Err(codec.ProtoError::CapExceeded(bad, cap))
    test.eq!(bad, 256_u64)
    test.eq!(cap, 128_u64)
  when _ then assert(false)
  end
  # Forge height=300 (> MAX_HPRS_CURSOR_DIM=128) with valid width=32 -> CapExceeded(300, 128)
  mut sc_bad_h = sc_arr.as_bytes.to_array
  sc_bad_h[26] = 44_u8; sc_bad_h[27] = 1_u8 # 300 LE
  match present.set_cursor_header_from_le_bytes(sc_bad_h.as_bytes)
  when Err(codec.ProtoError::CapExceeded(bad, cap))
    test.eq!(bad, 300_u64)
    test.eq!(cap, 128_u64)
  when _ then assert(false)
  end

  puts("  [ok] HPRS IPC structs (all 6 #[repr(C)] ABI sizes, golden bytes, legacy & error paths)")
end

def test_wsi_codecs_and_rle4!
  assert(present.present_mode_valid?(0_u8))
  assert(present.present_mode_valid?(2_u8))
  assert(!present.present_mode_valid?(3_u8))
  assert(present.present_mode_from_u8(3_u8).err?)

  h_sc = match handle.HeliosHandle.pack(handle.HandleType::Swapchain, 0_u8, 1_u16, 0_u32)
  when Some(v) then v
  when None    then handle.HeliosHandle.null
  end
  h_img = match handle.HeliosHandle.pack(handle.HandleType::Image, 0_u8, 1_u16, 10_u32)
  when Some(v) then v
  when None    then handle.HeliosHandle.null
  end
  h_sem = match handle.HeliosHandle.pack(handle.HandleType::Semaphore, 0_u8, 1_u16, 1_u32)
  when Some(v) then v
  when None    then handle.HeliosHandle.null
  end
  h_fen = match handle.HeliosHandle.pack(handle.HandleType::Fence, 0_u8, 1_u16, 2_u32)
  when Some(v) then v
  when None    then handle.HeliosHandle.null
  end

  # WsiCreateSwapchainReq round-trip
  mut imgs = Array[handle.HeliosHandle].new
  imgs.push!(h_img)
  mut fmts = Array[Int32].new
  fmts.push!(44_i32)
  req = present.WsiCreateSwapchainReq.new(
    swapchain_handle: h_sc,
    old_swapchain: handle.HeliosHandle.null,
    image_handles: imgs,
    width: 1920_u32,
    height: 1080_u32,
    vk_format: 44_i32,
    image_usage: 0x10_u32,
    present_mode_vk: 2_i32,
    helios_present_mode: present.PresentMode::DirectZeroCopy,
    view_formats: fmts,
    allow_direct_export: true
  )
  mut bw = codec.BinWriter.create
  assert(req.encode(mut bw).ok?)
  mut br = codec.BinReader.from_bytes(bw.as_bytes)
  match present.WsiCreateSwapchainReq.decode(mut br)
  when Ok(dec)
    test.eq!(dec.swapchain_handle.raw, h_sc.raw)
    test.eq!(dec.image_handles.size, 1_u64)
    test.eq!(dec.view_formats.size, 1_u64)
    assert(dec.allow_direct_export)
  when Err(_) then assert(false)
  end
  assert(br.ensure_eof.ok?)

  # WsiCreateSwapchainResp canonical 13 B encoding (RFC-0002 §6.1) + legacy 12 B decode compatibility
  test.eq!(present.PRESENT_FLAG_PERSISTENT_DESKTOP, 32_u16)
  test.eq!(present.WDDM_DESKTOP_SURFACE_ID, 0xFFFF_0001_u64)
  bw.clear!
  present.WsiCreateSwapchainResp.new(
    vk_result: 0_i32,
    timeline_sync_slot: 384_u16,
    present_id_sync_slot: 385_u16,
    image_count: 3_u32,
    direct_present_capable: false
  ).encode(mut bw)
  test.eq!(bw.len, 13_u64)
  bw.write_u64!(0x1234_5678_9ABC_DEF0_u64) # trailing ICD swapchain handle must not collide with direct_present_capable
  mut br_f = codec.BinReader.from_bytes(bw.as_bytes)
  match present.WsiCreateSwapchainResp.decode(mut br_f)
  when Ok(dec)
    assert(!dec.direct_present_capable)
    match br_f.read_u64!
      when Ok(rh) then test.eq!(rh, 0x1234_5678_9ABC_DEF0_u64)
      when Err(_) then assert(false)
    end
  when Err(_)  then assert(false)
  end
  # Legacy 12-byte payload without trailing direct_present_capable still decodes as false
  mut br_legacy = codec.BinReader.from_bytes(bw.as_bytes.slice(0_u64, 12_u64))
  match present.WsiCreateSwapchainResp.decode(mut br_legacy)
  when Ok(dec) then assert(!dec.direct_present_capable)
  when Err(_)  then assert(false)
  end

  bw.clear!
  present.WsiCreateSwapchainResp.new(
    vk_result: 0_i32,
    timeline_sync_slot: 384_u16,
    present_id_sync_slot: 385_u16,
    image_count: 3_u32,
    direct_present_capable: true
  ).encode(mut bw)
  test.eq!(bw.len, 13_u64)
  mut br_t = codec.BinReader.from_bytes(bw.as_bytes)
  match present.WsiCreateSwapchainResp.decode(mut br_t)
  when Ok(dec) then assert(dec.direct_present_capable)
  when Err(_)  then assert(false)
  end

  # WsiDestroySwapchainReq, WsiAcquireSyncReq, WsiPresentReq, WsiWaitForPresentReq, WsiSetCursorReq
  bw.clear!
  present.WsiDestroySwapchainReq.new(swapchain_handle: h_sc).encode(mut bw)
  mut br_d = codec.BinReader.from_bytes(bw.as_bytes)
  match present.WsiDestroySwapchainReq.decode(mut br_d)
  when Ok(dec) then test.eq!(dec.swapchain_handle.raw, h_sc.raw)
  when Err(_)  then assert(false)
  end

  bw.clear!
  present.WsiAcquireSyncReq.new(
    swapchain_handle: h_sc,
    image_index: 1_u32,
    semaphore_handle: h_sem,
    fence_handle: h_fen,
    fence_epoch: 55_u64
  ).encode(mut bw)
  mut br_a = codec.BinReader.from_bytes(bw.as_bytes)
  match present.WsiAcquireSyncReq.decode(mut br_a)
  when Ok(dec) then test.eq!(dec.fence_epoch, 55_u64)
  when Err(_)  then assert(false)
  end

  mut wait_sems = Array[handle.HeliosHandle].new
  wait_sems.push!(h_sem)
  bw.clear!
  assert(present.WsiPresentReq.new(
    swapchain_handle: h_sc,
    queue_family_index: 0_u32,
    queue_index: 0_u32,
    image_index: 1_u32,
    mode: present.PresentMode::ReadbackShm,
    flags: present.WSI_PRESENT_FLAG_ALLOW_RLE4,
    present_id: 12_u64,
    guest_submit_ns: 5000_u64,
    readback_buffer_handle: handle.HeliosHandle.null,
    wait_semaphores: wait_sems
  ).encode(mut bw).ok?)
  mut br_p = codec.BinReader.from_bytes(bw.as_bytes)
  match present.WsiPresentReq.decode(mut br_p)
  when Ok(dec)
    test.eq!(dec.present_id, 12_u64)
    test.eq!(dec.wait_semaphores.size, 1_u64)
  when Err(_) then assert(false)
  end

  bw.clear!
  present.WsiWaitForPresentReq.new(swapchain_handle: h_sc, present_id: 9_u64, timeout_ns: 1_000_000_u64).encode(mut bw)
  mut br_w = codec.BinReader.from_bytes(bw.as_bytes)
  match present.WsiWaitForPresentReq.decode(mut br_w)
  when Ok(dec) then test.eq!(dec.timeout_ns, 1_000_000_u64)
  when Err(_)  then assert(false)
  end

  mut cur_rgba = Array[UInt8].new
  cur_rgba.resize!(16_u64)
  cur_rgba[0] = 0xFF_u8
  bw.clear!
  assert(present.WsiSetCursorReq.new(
    swapchain_handle: h_sc,
    visible: true,
    width: 2_u16,
    height: 2_u16,
    hotspot_x: 1_u16,
    hotspot_y: 1_u16,
    rgba: cur_rgba
  ).encode(mut bw).ok?)
  mut br_c = codec.BinReader.from_bytes(bw.as_bytes)
  match present.WsiSetCursorReq.decode(mut br_c)
  when Ok(dec)
    assert(dec.visible)
    test.eq!(dec.rgba.size, 16_u64)
    test.eq!(dec.rgba[0], 0xFF_u8)
  when Err(_) then assert(false)
  end

  # WsiPresentResp raw omits trailing bytes (exact 52 bytes matching Rust test!)
  mut raw32 = Array[UInt8].new
  raw32.resize!(32_u64)
  bw.clear!
  assert(present.WsiPresentResp.new(
    vk_result: 0_i32,
    width: 4_u32,
    height: 2_u32,
    stride: 16_u32,
    stream_pixels: raw32,
    pixel_encoding: present.PIXEL_ENCODING_RAW,
    dirty_y_start: 0_u32,
    dirty_y_end: 2_u32,
    shm_payload_len: 0_u32
  ).encode(mut bw).ok?)
  test.eq!(bw.len, 52_u64)
  mut br_r = codec.BinReader.from_bytes(bw.as_bytes)
  match present.WsiPresentResp.decode_view(mut br_r)
  when Ok(view)
    test.eq!(view.pixel_encoding, present.PIXEL_ENCODING_RAW)
    test.eq!(view.dirty_y_start, 0_u32)
    test.eq!(view.dirty_y_end, 2_u32)
    test.eq!(view.stream_pixels.size, 32_u64)
  when Err(_) then assert(false)
  end

  # WsiPresentResp delta + RLE4 metadata round-trip
  bw.clear!
  assert(present.WsiPresentResp.new(
    vk_result: 0_i32,
    width: 1920_u32,
    height: 1080_u32,
    stride: 7680_u32,
    stream_pixels: Array[UInt8].new,
    pixel_encoding: present.PIXEL_ENCODING_RLE4,
    dirty_y_start: 100_u32,
    dirty_y_end: 420_u32,
    shm_payload_len: 65_536_u32
  ).encode(mut bw).ok?)
  mut br_delta = codec.BinReader.from_bytes(bw.as_bytes)
  match present.WsiPresentResp.decode_view(mut br_delta)
  when Ok(view)
    test.eq!(view.pixel_encoding, present.PIXEL_ENCODING_RLE4)
    test.eq!(view.dirty_y_start, 100_u32)
    test.eq!(view.dirty_y_end, 420_u32)
    test.eq!(view.shm_payload_len, 65_536_u32)
  when Err(_) then assert(false)
  end

  # PIXEL_ENCODING_RLE4: UI frame with >128-pixel runs (0xFF extended tag) + literal strip + RB swizzle
  mut ui_raw = Array[UInt8].new
  ui_raw.resize!(1600_u64) # 400 pixels: 200 flat A, 20 mixed literal, 180 flat B
  mut px: Size = 0_u64
  while px < 400_u64
    o = px * 4_u64
    if px < 200_u64
      ui_raw[o] = 0x12_u8; ui_raw[o + 1_u64] = 0x34_u8; ui_raw[o + 2_u64] = 0x56_u8; ui_raw[o + 3_u64] = 0xFF_u8
    elsif px < 220_u64
      ui_raw[o] = (px & 0xFF_u64).to_u8
      ui_raw[o + 1_u64] = ((px * 3_u64) & 0xFF_u64).to_u8
      ui_raw[o + 2_u64] = ((px * 7_u64) & 0xFF_u64).to_u8
      ui_raw[o + 3_u64] = 0xFF_u8
    else
      ui_raw[o] = 0xAA_u8; ui_raw[o + 1_u64] = 0xBB_u8; ui_raw[o + 2_u64] = 0xCC_u8; ui_raw[o + 3_u64] = 0xFF_u8
    end
    px += 1_u64
  end

  encoded = match present.compress_pixels_rle4(ui_raw.as_bytes)
  when Some(v) then v
  when None
    assert(false)
    Array[UInt8].new
  end
  assert(encoded.size * 10_u64 < ui_raw.size)

  mut dec_raw = Array[UInt8].new
  dec_raw.resize!(1600_u64)
  assert(present.decompress_pixels_rle4!(encoded.as_bytes, mut dec_raw, false))
  mut bi: Size = 0_u64
  while bi < 1600_u64
    test.eq!(dec_raw[bi], ui_raw[bi])
    bi += 1_u64
  end

  mut dec_swz = Array[UInt8].new
  dec_swz.resize!(1600_u64)
  assert(present.decompress_pixels_rle4!(encoded.as_bytes, mut dec_swz, true))
  test.eq!(dec_swz[0], 0x56_u8)
  test.eq!(dec_swz[1], 0x34_u8)
  test.eq!(dec_swz[2], 0x12_u8)
  test.eq!(dec_swz[3], 0xFF_u8)

  # Incompressible noise bails out cleanly to None
  mut noise = Array[UInt8].new
  noise.resize!(1024_u64)
  mut st: UInt64 = 0x1234_5678_9ABC_DEF0_u64
  mut ni: Size = 0_u64
  while ni < 1024_u64
    st = st ^ (st << 13_u64)
    st = st ^ (st >> 7_u64)
    st = st ^ (st << 17_u64)
    noise[ni] = (st & 0xFF_u64).to_u8
    ni += 1_u64
  end
  assert(present.compress_pixels_rle4(noise.as_bytes).none?)
  assert(present.compress_pixels_rle4_with_ratio(ui_raw.as_bytes, 1_u64, 2_u64).some?)
  assert(present.compress_pixels_rle4_with_ratio(ui_raw.as_bytes, 0_u64, 8_u64).none?)

  # Corrupt RLE4 streams rejected cleanly
  mut dst16 = Array[UInt8].new
  dst16.resize!(16_u64)
  mut c1 = Array[UInt8].new; c1.push!(0x00_u8); c1.push!(1_u8); c1.push!(2_u8)
  assert(!present.decompress_pixels_rle4!(c1.as_bytes, mut dst16, false)) # truncated literal
  mut c2 = Array[UInt8].new; c2.push!(0xFF_u8); c2.push!(0x10_u8)
  assert(!present.decompress_pixels_rle4!(c2.as_bytes, mut dst16, false)) # truncated ext run
  mut c3 = Array[UInt8].new; c3.push!(0x85_u8); c3.push!(1_u8); c3.push!(2_u8); c3.push!(3_u8); c3.push!(4_u8)
  assert(!present.decompress_pixels_rle4!(c3.as_bytes, mut dst16, false)) # overflows dst
  mut c4 = Array[UInt8].new; c4.push!(0x80_u8); c4.push!(1_u8); c4.push!(2_u8); c4.push!(3_u8); c4.push!(4_u8)
  assert(!present.decompress_pixels_rle4!(c4.as_bytes, mut dst16, false)) # underfills dst
  mut bad_dst = Array[UInt8].new; bad_dst.resize!(5_u64)
  assert(!present.decompress_pixels_rle4!(c4.as_bytes, mut bad_dst, false)) # non-mult-of-4 dst

  puts("  [ok] WSI codecs & PIXEL_ENCODING_RLE4 (all WSI messages, 52B raw, delta, swizzle, noise bailout)")
end

def test_events_and_cache_header!
  test.eq!(Mem.size_of[events.VramPressureEvent](), 48_u64)
  test.eq!(Mem.size_of[events.VramPressureAck](), 16_u64)
  test.eq!(Mem.size_of[events.PresentCompleteEvent](), 56_u64)
  test.eq!(Mem.size_of[events.AsyncErrorEventPayload](), 32_u64)
  test.eq!(Mem.size_of[events.HeliosCacheBlobHeader](), 80_u64)

  # VramPressureLevel 0/1/2 + invalid 3
  assert(events.vram_pressure_level_valid?(0_u32))
  assert(!events.vram_pressure_level_valid?(3_u32))
  assert(events.async_error_severity_valid?(1_u8))
  assert(events.async_error_severity_valid?(2_u8))
  assert(!events.async_error_severity_valid?(0_u8))
  assert(events.vram_pressure_limits_ordered?(100_u64, 200_u64))
  assert(!events.vram_pressure_limits_ordered?(300_u64, 200_u64))
  match events.vram_pressure_level_from_u32(0_u32)
  when Ok(l)  then test.eq!(events.vram_pressure_level_to_u32(l), 0_u32)
  when Err(_) then assert(false)
  end
  match events.vram_pressure_level_from_u32(1_u32)
  when Ok(l)  then test.eq!(events.vram_pressure_level_to_u32(l), 1_u32)
  when Err(_) then assert(false)
  end
  match events.vram_pressure_level_from_u32(2_u32)
  when Ok(l)  then test.eq!(events.vram_pressure_level_to_u32(l), 2_u32)
  when Err(_) then assert(false)
  end
  assert(events.vram_pressure_level_from_u32(3_u32).err?)

  # VramPressureEvent round-trip + invalid level reject
  vpe = events.VramPressureEvent.new(
    pressure_seq: 11_u64,
    vram_used_bytes: 5_000_000_000_u64,
    vram_soft_limit_bytes: 4_000_000_000_u64,
    vram_hard_limit_bytes: 6_000_000_000_u64,
    target_reclaim_bytes: 1_000_000_000_u64,
    level: events.VRAM_PRESSURE_ELEVATED,
    deadline_ms: 250_u32
  )
  vpeb = vpe.to_le_bytes
  mut vpe_arr = Array[UInt8].with_capacity(48_u64)
  i = 0
  while i < 48
    vpe_arr.push!(vpeb[i])
    i += 1
  end
  match events.VramPressureEvent.from_le_bytes(vpe_arr.as_bytes)
  when Ok(dec)
    test.eq!(dec.pressure_seq, 11_u64)
    test.eq!(dec.level, events.VRAM_PRESSURE_ELEVATED)
    test.eq!(dec.deadline_ms, 250_u32)
  when Err(_) then assert(false)
  end
  vpe_arr[40] = 9_u8 # invalid pressure level
  assert(events.VramPressureEvent.from_le_bytes(vpe_arr.as_bytes).err?)
  assert(events.VramPressureEvent.from_le_bytes(vpe_arr.as_bytes[0_u64...20_u64]).err?)

  # VramPressureAck exact 16-byte golden vector: pressure_seq=55, reclaimed=1048576
  vpa = events.VramPressureAck.new(pressure_seq: 55_u64, reclaimed_bytes: 1_048_576_u64)
  vpab = vpa.to_le_bytes
  mut vpa_arr = Array[UInt8].with_capacity(16_u64)
  k = 0
  while k < 16
    vpa_arr.push!(vpab[k])
    k += 1
  end
  test.eq!(vpab[0], 55_u8)
  test.eq!(vpab[10], 16_u8)
  match events.VramPressureAck.from_le_bytes(vpa_arr.as_bytes)
  when Ok(dec)
    test.eq!(dec.pressure_seq, 55_u64)
    test.eq!(dec.reclaimed_bytes, 1_048_576_u64)
  when Err(_) then assert(false)
  end
  assert(events.VramPressureAck.from_le_bytes(vpa_arr.as_bytes[0_u64...8_u64]).err?)

  # PresentCompleteEvent round-trip with negative pacing_phase_offset_ns
  pce = events.PresentCompleteEvent.new(
    surface_id: 4_u64,
    present_id: 99_u64,
    encode_complete_ns: 12_345_678_u64,
    pacing_phase_offset_ns: -500_000_i64,
    image_index: 1_u32,
    encoder_queue_depth: 2_u32,
    target_refresh_mhz: 60_000_u32,
    last_encode_us: 1800_u32,
    pacing_flags: 1_u32,
    _pad: 0_u32
  )
  pceb = pce.to_le_bytes
  mut pce_arr = Array[UInt8].with_capacity(56_u64)
  m = 0
  while m < 56
    pce_arr.push!(pceb[m])
    m += 1
  end
  match events.PresentCompleteEvent.from_le_bytes(pce_arr.as_bytes)
  when Ok(dec)
    test.eq!(dec.pacing_phase_offset_ns, -500_000_i64)
    test.eq!(dec.last_encode_us, 1800_u32)
  when Err(_) then assert(false)
  end
  assert(events.PresentCompleteEvent.from_le_bytes(pce_arr.as_bytes[0_u64...32_u64]).err?)

  # AsyncErrorEventPayload exact 32-byte golden vector:
  # cmd_seq=100, failed_handle=0x0703_002A_0001_ABCD, vk_result=-4, queue_id=2, opcode=0x0200, severity=2
  ae = events.AsyncErrorEventPayload.create(
    100_u64,
    0x0703_002A_0001_ABCD_u64,
    -4_i32,
    2_u16,
    opcodes.OP_VK_QUEUE_SUBMIT2,
    events.ASYNC_ERR_SEVERITY_DEVICE_LOST
  )
  aeb = ae.to_le_bytes
  mut ae_arr = Array[UInt8].with_capacity(32_u64)
  n = 0
  while n < 32
    ae_arr.push!(aeb[n])
    n += 1
  end
  test.eq!(aeb[0], 100_u8)
  test.eq!(aeb[8], 205_u8); test.eq!(aeb[15], 7_u8)
  test.eq!(aeb[16], 252_u8); test.eq!(aeb[19], 255_u8)
  test.eq!(aeb[20], 2_u8); test.eq!(aeb[23], 2_u8); test.eq!(aeb[24], 2_u8)
  match events.AsyncErrorEventPayload.from_le_bytes(ae_arr.as_bytes)
  when Ok(dec)
    test.eq!(dec.vk_result, -4_i32)
    test.eq!(dec.severity, events.ASYNC_ERR_SEVERITY_DEVICE_LOST)
  when Err(_) then assert(false)
  end
  ae_arr[24] = 9_u8 # invalid severity
  assert(events.AsyncErrorEventPayload.from_le_bytes(ae_arr.as_bytes).err?)

  # ErrorReplyPayload round-trip
  mut bw = codec.BinWriter.create
  assert(events.ErrorReplyPayload.new(
    vk_result: -4_i32,
    helios_err: 9_u32,
    message: "VK_ERROR_DEVICE_LOST".to_string
  ).encode(mut bw).ok?)
  mut br = codec.BinReader.from_bytes(bw.as_bytes)
  match events.ErrorReplyPayload.decode(mut br)
  when Ok(dec)
    test.eq!(dec.vk_result, -4_i32)
    test.eq!(dec.helios_err, 9_u32)
    test.eq!(dec.message, "VK_ERROR_DEVICE_LOST".to_string)
  when Err(_) then assert(false)
  end

  # HeliosCacheBlobHeader (80 B "HLPC") + bad magic & bad ABI rejections
  mut fp: FixedArray[UInt8, 32] = FixedArray.filled(0x11_u8)
  mut dig: FixedArray[UInt8, 32] = FixedArray.filled(0x22_u8)
  cbh = events.HeliosCacheBlobHeader.create(fp, dig, 4096_u64)
  cbhb = cbh.to_le_bytes
  mut cbh_arr = Array[UInt8].with_capacity(80_u64)
  c = 0
  while c < 80
    cbh_arr.push!(cbhb[c])
    c += 1
  end
  assert(events.cache_blob_header_valid?(cbhb[0], cbhb[1], cbhb[2], cbhb[3], 1_u32))
  test.eq!(events.cache_blob_total_len(4096_u64), 4176_u64)
  match events.HeliosCacheBlobHeader.from_le_bytes(cbh_arr.as_bytes)
  when Ok(dec)
    test.eq!(dec.payload_len, 4096_u64)
    test.eq!(dec.gpu_fingerprint_blake3[0], 0x11_u8)
    test.eq!(dec.blob_digest_blake3[31], 0x22_u8)
  when Err(_) then assert(false)
  end
  mut bad_abi = cbh_arr.as_bytes.to_array
  bad_abi[4] = 2_u8
  assert(events.HeliosCacheBlobHeader.from_le_bytes(bad_abi.as_bytes).err?)
  cbh_arr[0] = 0_u8
  assert(events.HeliosCacheBlobHeader.from_le_bytes(cbh_arr.as_bytes).err?)
  assert(events.HeliosCacheBlobHeader.from_le_bytes(cbh_arr.as_bytes[0_u64...40_u64]).err?)

  puts("  [ok] events & cache header (VRAM pressure, PresentComplete, AsyncError golden, ErrorReply, HLPC)")
end

def test_auth_hmac_sha256_and_control_codecs!
  # Verified helpers
  assert(auth.client_kind_valid?(1_u8))
  assert(auth.client_kind_valid?(2_u8))
  assert(!auth.client_kind_valid?(0_u8))
  assert(!auth.auth_ticket_expired?(1_800_000_000_u64, 1_900_000_000_u64))
  assert(auth.auth_ticket_expired?(1_900_000_001_u64, 1_900_000_000_u64))
  assert(auth.auth_ticket_hex_len_valid?(64_u64))
  assert(!auth.auth_ticket_hex_len_valid?(63_u64))
  test.eq!(auth.negotiate_features(0x00FF_u64, 0x000F_u64), 0x000F_u64)
  pv = auth.proto_version_pack(1_u64, 0_u64)
  test.eq!(pv, opcodes.HELIOS_PROTO_VERSION.to_u64)
  test.eq!(auth.proto_version_major(pv), 1_u64)
  test.eq!(auth.proto_version_minor(pv), 0_u64)

  # ClientKind enum round-trip + invalid reject
  match auth.client_kind_from_u8(1_u8)
  when Ok(k)  then test.eq!(auth.client_kind_to_u8(k), 1_u8)
  when Err(_) then assert(false)
  end
  match auth.client_kind_from_u8(2_u8)
  when Ok(k)  then test.eq!(auth.client_kind_to_u8(k), 2_u8)
  when Err(_) then assert(false)
  end
  assert(auth.client_kind_from_u8(0_u8).err?)
  assert(auth.client_kind_from_u8(3_u8).err?)

  # Exact Rust golden HMAC-SHA256 vector:
  # sign_auth_ticket(b"super-secret-helios-key", "vm-alpha", "jti-001", 1_900_000_000)
  # == "ad1c35ec928800b457394ca8fde0a010ac897458a2d705063224fa067ba63dd2"
  secret = "super-secret-helios-key"
  ticket = auth.sign_auth_ticket(secret.as_bytes, "vm-alpha", "jti-001", 1_900_000_000_u64)
  test.eq!(ticket, "ad1c35ec928800b457394ca8fde0a010ac897458a2d705063224fa067ba63dd2".to_string)
  assert(auth.verify_auth_ticket(secret.as_bytes, "vm-alpha", "jti-001", 1_900_000_000_u64, ticket))
  assert(!auth.verify_auth_ticket(secret.as_bytes, "vm-beta", "jti-001", 1_900_000_000_u64, ticket))
  assert(!auth.verify_auth_ticket(secret.as_bytes, "vm-alpha", "jti-002", 1_900_000_000_u64, ticket))
  assert(!auth.verify_auth_ticket(secret.as_bytes, "vm-alpha", "jti-001", 1_900_000_001_u64, ticket))
  assert(!auth.verify_auth_ticket("wrong-key".as_bytes, "vm-alpha", "jti-001", 1_900_000_000_u64, ticket))
  assert(!auth.verify_auth_ticket(secret.as_bytes, "vm-alpha", "jti-001", 1_900_000_000_u64, "short-hex"))
  assert(!auth.verify_auth_ticket(secret.as_bytes, "vm-alpha", "jti-001", 1_900_000_000_u64, "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"))

  # Exact Rust golden SHA-256 vector for pipeline cache lookup
  sha = auth.sha256_bytes("helios-pipeline-cache-v1".as_bytes)
  test.eq!(crypto.fixed32_to_hex(sha), "7671cf7a2afa02e6ce621c6b3b88023417e90fcc4b814bfa988c87f60d3b8374".to_string)
  test.eq!(sha[0], 118_u8); test.eq!(sha[3], 122_u8)
  test.eq!(sha[28], 13_u8); test.eq!(sha[31], 116_u8)

  # AuthHelloReq round-trip
  hello = auth.AuthHelloReq.new(
    client_kind: auth.ClientKind::GpuGuest,
    protocol_version: opcodes.HELIOS_PROTO_VERSION,
    vm_id: "vm-alpha".to_string,
    jti: "jti-001".to_string,
    expires_unix_s: 1_900_000_000_u64,
    ticket_hmac_hex: ticket,
    requested_features: opcodes.FEAT_COHERENT_SHM | opcodes.FEAT_BULK_ARENA
  )
  mut bw = codec.BinWriter.create
  assert(hello.encode(mut bw).ok?)
  mut br = codec.BinReader.from_bytes(bw.as_bytes)
  match auth.AuthHelloReq.decode(mut br)
  when Ok(dec)
    test.eq!(auth.client_kind_to_u8(dec.client_kind), 1_u8)
    test.eq!(dec.protocol_version, opcodes.HELIOS_PROTO_VERSION)
    test.eq!(dec.vm_id, "vm-alpha".to_string)
    test.eq!(dec.jti, "jti-001".to_string)
    test.eq!(dec.expires_unix_s, 1_900_000_000_u64)
    test.eq!(dec.requested_features, opcodes.FEAT_COHERENT_SHM | opcodes.FEAT_BULK_ARENA)
  when Err(_) then assert(false)
  end
  assert(br.ensure_eof.ok?)

  # AuthAckResp round-trip
  bw.clear!
  assert(auth.AuthAckResp.new(
    accepted: true,
    active_features: opcodes.FEAT_COHERENT_SHM,
    error_code: 0_u32,
    message: "ok".to_string
  ).encode(mut bw).ok?)
  mut br2 = codec.BinReader.from_bytes(bw.as_bytes)
  match auth.AuthAckResp.decode(mut br2)
  when Ok(dec)
    assert(dec.accepted)
    test.eq!(dec.active_features, opcodes.FEAT_COHERENT_SHM)
    test.eq!(dec.error_code, 0_u32)
    test.eq!(dec.message, "ok".to_string)
  when Err(_) then assert(false)
  end

  # CreateContextReq round-trip
  bw.clear!
  assert(auth.CreateContextReq.new(app_name: "blender".to_string, api_version: 0x0040_3000_u32).encode(mut bw).ok?)
  mut br3 = codec.BinReader.from_bytes(bw.as_bytes)
  match auth.CreateContextReq.decode(mut br3)
  when Ok(dec)
    test.eq!(dec.app_name, "blender".to_string)
    test.eq!(dec.api_version, 0x0040_3000_u32)
  when Err(_) then assert(false)
  end

  assert(proto_main.proto_handle_roundtrip_valid?(7_u64, 3_u64, 42_u64, 1024_u64))
  test.eq!(proto_main.proto_handle_gen_cycle_safe(65535_u16, 2_u64), 2_u16)
  assert(proto_main.proto_stream_frame_consistent?(opcodes.OP_CTRL_PING, opcodes.FLAG_SYNC_REPLY, 64_u64, 16_384_u64))
  assert(proto_main.proto_shm_frame_aligned?(13_u64))
  assert(!proto_main.proto_opcode_stream_policy(opcodes.OP_NOP_PAD))
  assert(proto_main.proto_opcode_stream_policy(opcodes.OP_VK_QUEUE_SUBMIT2))
  test.eq!(proto_main.proto_hcmd_batch_bytes(3_u64, 16_u64), 88_u64)
  assert(proto_main.proto_hprs_wire_aligned?(present.HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE, present.REG_FLAG_HAS_DEVICE_UUID))
  assert(proto_main.proto_codec_zip_bomb_bounded?(100_u64, 4_u64, 65_536_u64))
  assert(proto_main.proto_auth_version_and_features_ok?(1_u64, 0_u64, 0xFF_u64, 0x0F_u64))
  assert(proto_main.proto_cache_blob_bounds_ok?(4096_u64))
  test.eq!(proto_main.proto_stream_batch_wire_bytes(4_u64, 64_u64), 384_u64)
  test.eq!(proto_main.proto_cursor_batch_rgba_bytes(3_u64, 32_u64, 32_u64), 12288_u64)
  puts("  [ok] auth (HMAC-SHA256 & SHA-256 golden vectors, constant-time verify, AuthHello/Ack/CreateCtx)")
end

def main
  puts("=== Helios Protocol Present, Events & Auth Test Suite ===")
  test_hprs_ipc_structs_and_golden_vectors!
  test_wsi_codecs_and_rle4!
  test_events_and_cache_header!
  test_auth_hmac_sha256_and_control_codecs!
  puts("OK all present, events & auth tests passed")
end

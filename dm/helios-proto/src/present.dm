# Helios Protocol — HPRS Present IPC Wire Structs & WSI Swapchain Codecs
# Owns:    RegisterSwapchainImage (168B), PresentSlot (64B), PresentAck (48B), SetCursor
# Flow:    helios-host <-> HPRS Unix socket <-> infinigpu-host
# Failure: enforces exact HPRS wire sizes and bounded RGBA cursor dimensions
# Debug:   HELIOS_DEBUG=wsi (verified by tests/present_events_auth_test.dm)

module HeliosProtoPresent

import std.core.endian as endian
import std.os.ffi as ffi
import helios_shm.layout as shm_layout
import handle as handle
import codec as codec

# ============================================================================
# HPRS Present IPC Constants & Flags (Specs 04 §2.5 & 05 §4.3)
# ============================================================================

# "HPRS" (0x48, 0x50, 0x52, 0x53)
pub const HELIOS_PRESENT_MAGIC_0: UInt8 = 0x48_u8
pub const HELIOS_PRESENT_MAGIC_1: UInt8 = 0x50_u8
pub const HELIOS_PRESENT_MAGIC_2: UInt8 = 0x52_u8
pub const HELIOS_PRESENT_MAGIC_3: UInt8 = 0x53_u8

pub const HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE: UInt16 = 1_u16
pub const HPRS_MSG_PRESENT_SLOT: UInt16 = 2_u16
pub const HPRS_MSG_PRESENT_ACK: UInt16 = 3_u16
pub const HPRS_MSG_UNREGISTER_SURFACE: UInt16 = 4_u16
pub const HPRS_MSG_SET_CURSOR: UInt16 = 5_u16

pub const CURSOR_FLAG_VISIBLE: UInt16 = 1_u16
pub const MAX_HPRS_CURSOR_DIM: UInt16 = 128_u16
pub const MAX_HPRS_CURSOR_RGBA_BYTES: UInt64 = 65_536_u64 # 128 * 128 * 4

pub const REG_FLAG_OPAQUE_FD: UInt16 = 1_u16
pub const REG_FLAG_HAS_TIMELINE_SEM: UInt16 = 2_u16
pub const REG_FLAG_MULTI_PLANE: UInt16 = 4_u16
pub const REG_FLAG_HAS_DEVICE_UUID: UInt16 = 8_u16

pub const PRESENT_FLAG_FORCE_IDR: UInt16 = 1_u16
pub const PRESENT_FLAG_RESIZE_PENDING: UInt16 = 2_u16
pub const PRESENT_FLAG_HAS_SYNC_FD: UInt16 = 4_u16
pub const PRESENT_FLAG_HDR10: UInt16 = 8_u16
pub const PRESENT_FLAG_DEMOTE_DESKTOP: UInt16 = 16_u16
pub const PRESENT_FLAG_PERSISTENT_DESKTOP: UInt16 = 32_u16
pub const WDDM_DESKTOP_SURFACE_ID: UInt64 = 0xFFFF_0001_u64

pub const PRESENT_ACK_STATUS_OK: UInt16 = 0_u16
pub const PRESENT_ACK_STATUS_FALLBACK_STAGING: UInt16 = 1_u16
pub const PRESENT_ACK_STATUS_SURFACE_NOT_FOUND: UInt16 = 2_u16
pub const PRESENT_ACK_RESERVED_CLIENT_VRR: UInt32 = 1_u32

# Exact HPRS wire struct sizes
pub const HPRS_REGISTER_IMAGE_SIZE: UInt64 = 168_u64
pub const HPRS_REGISTER_IMAGE_LEGACY_SIZE: UInt64 = 152_u64
pub const HPRS_EXTRA_PLANE_SIZE: UInt64 = 16_u64
pub const HPRS_PRESENT_SLOT_SIZE: UInt64 = 64_u64
pub const HPRS_PRESENT_ACK_SIZE: UInt64 = 48_u64
pub const HPRS_UNREGISTER_SURFACE_SIZE: UInt64 = 24_u64
pub const HPRS_SET_CURSOR_HEADER_SIZE: UInt64 = 32_u64

# WSI pixel encoding & flags
pub const PIXEL_ENCODING_RAW: UInt8 = 0_u8
pub const PIXEL_ENCODING_RLE4: UInt8 = 1_u8

pub const WSI_PRESENT_FLAG_ASYNC_READBACK: UInt16 = 4096_u16
pub const WSI_PRESENT_FLAG_ALLOW_SHM_DELTA: UInt16 = 8192_u16
pub const WSI_PRESENT_FLAG_FULL_FRAME: UInt16 = 16384_u16
pub const WSI_PRESENT_FLAG_ALLOW_RLE4: UInt16 = 32768_u16

pub const MAX_WSI_STREAM_FRAME_BYTES: UInt64 = 67_108_864_u64

# ============================================================================
# Formally Verified HPRS Packet Length, Cursor & RLE4 Invariants
# ============================================================================

pub verified total def hprs_magic_valid?(m0: UInt8, m1: UInt8, m2: UInt8, m3: UInt8) -> res: Bool
  ensures res == (m0 == 0x48_u8 && m1 == 0x50_u8 && m2 == 0x52_u8 && m3 == 0x53_u8)

  m0 == 0x48_u8 && m1 == 0x50_u8 && m2 == 0x52_u8 && m3 == 0x53_u8
end

pub verified total def hprs_msg_type_valid?(msg_type: UInt16) -> res: Bool
  ensures res == (msg_type >= 1_u16 && msg_type <= 5_u16)

  msg_type >= 1_u16 && msg_type <= 5_u16
end

pub verified total def hprs_expected_wire_len(msg_type: UInt16, flags: UInt16) -> res: UInt64
  ensures (msg_type == 1_u16 && (flags & 8_u16) != 0_u16 ==> res == 168)
  ensures (msg_type == 1_u16 && (flags & 8_u16) == 0_u16 ==> res == 152)
  ensures (msg_type == 2_u16 ==> res == 64)
  ensures (msg_type == 3_u16 ==> res == 48)
  ensures (msg_type == 4_u16 ==> res == 24)
  ensures (msg_type == 5_u16 ==> res == 32)
  ensures (!hprs_msg_type_valid?(msg_type) ==> res == 0)

  case msg_type
  when 1_u16 then if (flags & 8_u16) != 0_u16 then 168_u64 else 152_u64 end
  when 2_u16 then 64_u64
  when 3_u16 then 48_u64
  when 4_u16 then 24_u64
  when 5_u16 then 32_u64
  when _     then 0_u64
  end
end

pub verified total def cursor_dims_valid?(width: UInt16, height: UInt16) -> res: Bool
  ensures res == (width <= 128_u16 && height <= 128_u16)

  width <= 128_u16 && height <= 128_u16
end

pub verified total def cursor_rgba_byte_len(width: UInt64, height: UInt64) -> res: UInt64
  requires width <= 128 && height <= 128
  ensures  res <= 65536
  ensures  (res % 4) == 0

  width * height * 4_u64
end

pub verified total def present_mode_valid?(raw: UInt8) -> res: Bool
  ensures res == (raw <= 2_u8)

  raw <= 2_u8
end

pub verified total def wsi_dirty_rows_valid?(y_start: UInt32, y_end: UInt32, height: UInt32) -> res: Bool
  ensures res == (y_start <= y_end && y_end <= height)

  y_start <= y_end && y_end <= height
end

# Proves exact pixel count range decoded from any PIXEL_ENCODING_RLE4 tag byte + optional u16.
pub verified total def rle4_tag_pixel_count(tag: UInt8, ext_u16: UInt16) -> res: UInt64
  ensures res >= 1 && res <= 65537
  ensures (tag < 128_u8 ==> res == tag.to_u64 + 1 && res <= 128)
  ensures ((tag >= 128_u8 && tag < 255_u8) ==> res == (tag.to_u64 - 128) + 2 && res >= 2 && res <= 128)
  ensures (tag == 255_u8 ==> res == ext_u16.to_u64 + 2 && res >= 2 && res <= 65537)

  if tag < 128_u8
    tag.to_u64 + 1_u64
  elsif tag == 255_u8
    ext_u16.to_u64 + 2_u64
  else
    (tag.to_u64 - 128_u64) + 2_u64
  end
end

# ============================================================================
# HPRS IPC Wire Codecs (Reusing Canonical #[repr(C)] Structs from `helios_shm.layout`)
# ============================================================================

pub def register_swapchain_image_to_le_bytes(r: shm_layout.RegisterSwapchainImage) -> FixedArray[UInt8, 168]
  out: FixedArray[UInt8, 168] = FixedArray.filled(0_u8)
  out[0] = r.magic[0]; out[1] = r.magic[1]; out[2] = r.magic[2]; out[3] = r.magic[3]
  b_mt = endian.write_le_u16(r.msg_type)
  b_fl = endian.write_le_u16(r.flags)
  b_vh = endian.write_le_u64(r.vm_id_hash)
  out[4] = b_mt[0]; out[5] = b_mt[1]
  out[6] = b_fl[0]; out[7] = b_fl[1]
  i = 0
  while i < 8
    out[8 + i] = b_vh[i]
    i += 1
  end
  v = 0
  while v < 64
    out[16 + v] = r.vm_id[v]
    v += 1
  end
  b_sid = endian.write_le_u64(r.surface_id)
  b_idx = endian.write_le_u32(r.image_index)
  b_w   = endian.write_le_u32(r.width)
  b_h   = endian.write_le_u32(r.height)
  b_fmt = endian.write_le_u32(r.vk_format.to_u32)
  b_4cc = endian.write_le_u32(r.drm_fourcc)
  b_p4  = endian.write_le_u32(r._pad_fourcc)
  b_mod = endian.write_le_u64(r.drm_modifier)
  b_str = endian.write_le_u32(r.stride)
  b_off = endian.write_le_u64(r.offset)
  b_asz = endian.write_le_u64(r.allocation_size)
  b_mti = endian.write_le_u32(r.memory_type_index)
  b_gpu = endian.write_le_u32(r.gpu_index)

  k = 0
  while k < 8
    out[80 + k]  = b_sid[k]
    out[112 + k] = b_mod[k]
    out[128 + k] = b_off[k]
    out[136 + k] = b_asz[k]
    k += 1
  end
  m = 0
  while m < 4
    out[88 + m]  = b_idx[m]
    out[92 + m]  = b_w[m]
    out[96 + m]  = b_h[m]
    out[100 + m] = b_fmt[m]
    out[104 + m] = b_4cc[m]
    out[108 + m] = b_p4[m]
    out[120 + m] = b_str[m]
    out[144 + m] = b_mti[m]
    out[148 + m] = b_gpu[m]
    m += 1
  end
  out[124] = r.plane_count
  out[125] = r._pad_stride[0]; out[126] = r._pad_stride[1]; out[127] = r._pad_stride[2]
  u = 0
  while u < 16
    out[152 + u] = r.device_uuid[u]
    u += 1
  end
  out
end

const HPRS_HDR_OFF_MSG_TYPE: UInt64      = 4_u64
const HPRS_HDR_OFF_FLAGS: UInt64         = 6_u64
const HPRS_HDR_OFF_VM_ID_HASH: UInt64    = 8_u64

const HPRS_REG_OFF_SURFACE_ID: UInt64    = 80_u64
const HPRS_REG_OFF_IMAGE_INDEX: UInt64   = 88_u64
const HPRS_REG_OFF_WIDTH: UInt64         = 92_u64
const HPRS_REG_OFF_HEIGHT: UInt64        = 96_u64
const HPRS_REG_OFF_VK_FORMAT: UInt64     = 100_u64
const HPRS_REG_OFF_DRM_FOURCC: UInt64    = 104_u64
const HPRS_REG_OFF_PAD_FOURCC: UInt64    = 108_u64
const HPRS_REG_OFF_DRM_MODIFIER: UInt64  = 112_u64
const HPRS_REG_OFF_STRIDE: UInt64        = 120_u64
const HPRS_REG_OFF_PLANE_COUNT: UInt64   = 124_u64
const HPRS_REG_OFF_OFFSET: UInt64        = 128_u64
const HPRS_REG_OFF_ALLOC_SIZE: UInt64    = 136_u64
const HPRS_REG_OFF_MEM_TYPE: UInt64      = 144_u64
const HPRS_REG_OFF_GPU_INDEX: UInt64     = 148_u64

const HPRS_PLANE_OFF_OFFSET: UInt64      = 0_u64
const HPRS_PLANE_OFF_STRIDE: UInt64      = 8_u64
const HPRS_PLANE_OFF_PAD: UInt64         = 12_u64

const HPRS_SLOT_OFF_SURFACE_ID: UInt64   = 16_u64
const HPRS_SLOT_OFF_IMAGE_INDEX: UInt64  = 24_u64
const HPRS_SLOT_OFF_RESERVED: UInt64     = 28_u64
const HPRS_SLOT_OFF_WAIT_TL: UInt64      = 32_u64
const HPRS_SLOT_OFF_SIGNAL_TL: UInt64    = 40_u64
const HPRS_SLOT_OFF_PRESENT_ID: UInt64   = 48_u64
const HPRS_SLOT_OFF_SUBMIT_NS: UInt64    = 56_u64

const HPRS_ACK_OFF_STATUS: UInt64        = 6_u64
const HPRS_ACK_OFF_SURFACE_ID: UInt64    = 8_u64
const HPRS_ACK_OFF_IMAGE_INDEX: UInt64   = 16_u64
const HPRS_ACK_OFF_QUEUE_DEPTH: UInt64   = 20_u64
const HPRS_ACK_OFF_PRESENT_ID: UInt64    = 24_u64
const HPRS_ACK_OFF_ENCODE_NS: UInt64     = 32_u64
const HPRS_ACK_OFF_REFRESH_MHZ: UInt64   = 40_u64
const HPRS_ACK_OFF_RESERVED: UInt64      = 44_u64

const HPRS_UNREG_OFF_SURFACE_ID: UInt64  = 16_u64

const HPRS_CUR_OFF_SURFACE_ID: UInt64    = 16_u64
const HPRS_CUR_OFF_WIDTH: UInt64         = 24_u64
const HPRS_CUR_OFF_HEIGHT: UInt64        = 26_u64
const HPRS_CUR_OFF_HOTSPOT_X: UInt64     = 28_u64
const HPRS_CUR_OFF_HOTSPOT_Y: UInt64     = 30_u64

const RLE4_LONG_PIXEL_OFF: Int64         = 3
const RLE4_UNROLL_LANE_1: UInt64         = 8_u64
const RLE4_UNROLL_LANE_2: UInt64         = 16_u64
const RLE4_UNROLL_LANE_3: UInt64         = 24_u64

pub def register_swapchain_image_from_le_bytes(b: Bytes) -> Result[shm_layout.RegisterSwapchainImage, codec.ProtoError]
  if b.size < 152_u64
    return Err(codec.ProtoError::UnexpectedEof(152_u64, b.size))
  end
  m0 = b.byte_at(0_u64); m1 = b.byte_at(1_u64); m2 = b.byte_at(2_u64); m3 = b.byte_at(3_u64)
  if !hprs_magic_valid?(m0, m1, m2, m3)
    return Err(codec.ProtoError::InvalidMagic)
  end
  mt = endian.read_le_u16(b, HPRS_HDR_OFF_MSG_TYPE)
  if mt != HPRS_MSG_REGISTER_SWAPCHAIN_IMAGE
    return Err(codec.ProtoError::InvalidEnumValue(mt.to_u64))
  end
  fl = endian.read_le_u16(b, HPRS_HDR_OFF_FLAGS)
  if (fl & REG_FLAG_HAS_DEVICE_UUID) != 0_u16 && b.size < 168_u64
    return Err(codec.ProtoError::UnexpectedEof(168_u64, b.size))
  end
  mut magic: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
  magic[0] = m0; magic[1] = m1; magic[2] = m2; magic[3] = m3
  mut vm_id: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
  v = 0
  while v < 64
    vm_id[v] = b.byte_at((16 + v).to_size)
    v += 1
  end
  mut pad_stride: FixedArray[UInt8, 3] = FixedArray.filled(0_u8)
  pad_stride[0] = b.byte_at(125_u64)
  pad_stride[1] = b.byte_at(126_u64)
  pad_stride[2] = b.byte_at(127_u64)
  mut uuid: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  if b.size >= 168_u64
    u = 0
    while u < 16
      uuid[u] = b.byte_at((152 + u).to_size)
      u += 1
    end
  end
  Ok(shm_layout.RegisterSwapchainImage.new(
    magic: magic,
    msg_type: mt,
    flags: fl,
    vm_id_hash: endian.read_le_u64(b, HPRS_HDR_OFF_VM_ID_HASH),
    vm_id: vm_id,
    surface_id: endian.read_le_u64(b, HPRS_REG_OFF_SURFACE_ID),
    image_index: endian.read_le_u32(b, HPRS_REG_OFF_IMAGE_INDEX),
    width: endian.read_le_u32(b, HPRS_REG_OFF_WIDTH),
    height: endian.read_le_u32(b, HPRS_REG_OFF_HEIGHT),
    vk_format: endian.read_le_i32(b, HPRS_REG_OFF_VK_FORMAT),
    drm_fourcc: endian.read_le_u32(b, HPRS_REG_OFF_DRM_FOURCC),
    _pad_fourcc: endian.read_le_u32(b, HPRS_REG_OFF_PAD_FOURCC),
    drm_modifier: endian.read_le_u64(b, HPRS_REG_OFF_DRM_MODIFIER),
    stride: endian.read_le_u32(b, HPRS_REG_OFF_STRIDE),
    plane_count: b.byte_at(HPRS_REG_OFF_PLANE_COUNT),
    _pad_stride: pad_stride,
    offset: endian.read_le_u64(b, HPRS_REG_OFF_OFFSET),
    allocation_size: endian.read_le_u64(b, HPRS_REG_OFF_ALLOC_SIZE),
    memory_type_index: endian.read_le_u32(b, HPRS_REG_OFF_MEM_TYPE),
    gpu_index: endian.read_le_u32(b, HPRS_REG_OFF_GPU_INDEX),
    device_uuid: uuid
  ))
end

pub def extra_plane_layout_to_le_bytes(p: shm_layout.ExtraPlaneLayout) -> FixedArray[UInt8, 16]
  out: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  b0 = endian.write_le_u64(p.offset)
  b1 = endian.write_le_u32(p.stride)
  b2 = endian.write_le_u32(p._pad)
  i = 0
  while i < 8
    out[i] = b0[i]
    i += 1
  end
  out[8] = b1[0]; out[9] = b1[1]; out[10] = b1[2]; out[11] = b1[3]
  out[12] = b2[0]; out[13] = b2[1]; out[14] = b2[2]; out[15] = b2[3]
  out
end

pub def extra_plane_layout_from_le_bytes(b: Bytes) -> Result[shm_layout.ExtraPlaneLayout, codec.ProtoError]
  if b.size < 16_u64
    return Err(codec.ProtoError::UnexpectedEof(16_u64, b.size))
  end
  Ok(shm_layout.ExtraPlaneLayout.new(
    offset: endian.read_le_u64(b, HPRS_PLANE_OFF_OFFSET),
    stride: endian.read_le_u32(b, HPRS_PLANE_OFF_STRIDE),
    _pad: endian.read_le_u32(b, HPRS_PLANE_OFF_PAD)
  ))
end

pub def present_slot_new(
  flags: UInt16,
  vm_id_hash: UInt64,
  surface_id: UInt64,
  image_index: UInt32,
  wait_timeline_value: UInt64,
  signal_timeline_value: UInt64,
  present_id: UInt64,
  guest_submit_ns: UInt64
) -> shm_layout.PresentSlot
  mut m: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
  m[0] = HELIOS_PRESENT_MAGIC_0; m[1] = HELIOS_PRESENT_MAGIC_1
  m[2] = HELIOS_PRESENT_MAGIC_2; m[3] = HELIOS_PRESENT_MAGIC_3
  shm_layout.PresentSlot.new(
    magic: m,
    msg_type: HPRS_MSG_PRESENT_SLOT,
    flags: flags,
    vm_id_hash: vm_id_hash,
    surface_id: surface_id,
    image_index: image_index,
    reserved: 0_u32,
    wait_timeline_value: wait_timeline_value,
    signal_timeline_value: signal_timeline_value,
    present_id: present_id,
    guest_submit_ns: guest_submit_ns
  )
end

pub def present_slot_to_le_bytes(p: shm_layout.PresentSlot) -> FixedArray[UInt8, 64]
  out: FixedArray[UInt8, 64] = FixedArray.filled(0_u8)
  out[0] = p.magic[0]; out[1] = p.magic[1]; out[2] = p.magic[2]; out[3] = p.magic[3]
  b_mt = endian.write_le_u16(p.msg_type)
  b_fl = endian.write_le_u16(p.flags)
  b_vh = endian.write_le_u64(p.vm_id_hash)
  b_si = endian.write_le_u64(p.surface_id)
  b_ii = endian.write_le_u32(p.image_index)
  b_rs = endian.write_le_u32(p.reserved)
  b_wt = endian.write_le_u64(p.wait_timeline_value)
  b_st = endian.write_le_u64(p.signal_timeline_value)
  b_pi = endian.write_le_u64(p.present_id)
  b_gs = endian.write_le_u64(p.guest_submit_ns)
  out[4] = b_mt[0]; out[5] = b_mt[1]
  out[6] = b_fl[0]; out[7] = b_fl[1]
  i = 0
  while i < 8
    out[8 + i]  = b_vh[i]
    out[16 + i] = b_si[i]
    out[32 + i] = b_wt[i]
    out[40 + i] = b_st[i]
    out[48 + i] = b_pi[i]
    out[56 + i] = b_gs[i]
    i += 1
  end
  out[24] = b_ii[0]; out[25] = b_ii[1]; out[26] = b_ii[2]; out[27] = b_ii[3]
  out[28] = b_rs[0]; out[29] = b_rs[1]; out[30] = b_rs[2]; out[31] = b_rs[3]
  out
end

pub def present_slot_from_le_bytes(b: Bytes) -> Result[shm_layout.PresentSlot, codec.ProtoError]
  if b.size < 64_u64
    return Err(codec.ProtoError::UnexpectedEof(64_u64, b.size))
  end
  if !hprs_magic_valid?(b.byte_at(0_u64), b.byte_at(1_u64), b.byte_at(2_u64), b.byte_at(3_u64))
    return Err(codec.ProtoError::InvalidMagic)
  end
  mt = endian.read_le_u16(b, HPRS_HDR_OFF_MSG_TYPE)
  if mt != HPRS_MSG_PRESENT_SLOT
    return Err(codec.ProtoError::InvalidEnumValue(mt.to_u64))
  end
  mut m: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
  m[0] = HELIOS_PRESENT_MAGIC_0; m[1] = HELIOS_PRESENT_MAGIC_1
  m[2] = HELIOS_PRESENT_MAGIC_2; m[3] = HELIOS_PRESENT_MAGIC_3
  Ok(shm_layout.PresentSlot.new(
    magic: m,
    msg_type: mt,
    flags: endian.read_le_u16(b, HPRS_HDR_OFF_FLAGS),
    vm_id_hash: endian.read_le_u64(b, HPRS_HDR_OFF_VM_ID_HASH),
    surface_id: endian.read_le_u64(b, HPRS_SLOT_OFF_SURFACE_ID),
    image_index: endian.read_le_u32(b, HPRS_SLOT_OFF_IMAGE_INDEX),
    reserved: endian.read_le_u32(b, HPRS_SLOT_OFF_RESERVED),
    wait_timeline_value: endian.read_le_u64(b, HPRS_SLOT_OFF_WAIT_TL),
    signal_timeline_value: endian.read_le_u64(b, HPRS_SLOT_OFF_SIGNAL_TL),
    present_id: endian.read_le_u64(b, HPRS_SLOT_OFF_PRESENT_ID),
    guest_submit_ns: endian.read_le_u64(b, HPRS_SLOT_OFF_SUBMIT_NS)
  ))
end

pub def present_ack_new(
  status: UInt16,
  surface_id: UInt64,
  image_index: UInt32,
  encoder_queue_depth: UInt32,
  present_id: UInt64,
  encode_complete_ns: UInt64,
  target_refresh_mhz: UInt32,
  reserved: UInt32
) -> shm_layout.PresentAck
  mut m: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
  m[0] = HELIOS_PRESENT_MAGIC_0; m[1] = HELIOS_PRESENT_MAGIC_1
  m[2] = HELIOS_PRESENT_MAGIC_2; m[3] = HELIOS_PRESENT_MAGIC_3
  shm_layout.PresentAck.new(
    magic: m,
    msg_type: HPRS_MSG_PRESENT_ACK,
    status: status,
    surface_id: surface_id,
    image_index: image_index,
    encoder_queue_depth: encoder_queue_depth,
    present_id: present_id,
    encode_complete_ns: encode_complete_ns,
    target_refresh_mhz: target_refresh_mhz,
    reserved: reserved
  )
end

pub def present_ack_to_le_bytes(p: shm_layout.PresentAck) -> FixedArray[UInt8, 48]
  out: FixedArray[UInt8, 48] = FixedArray.filled(0_u8)
  out[0] = p.magic[0]; out[1] = p.magic[1]; out[2] = p.magic[2]; out[3] = p.magic[3]
  b_mt = endian.write_le_u16(p.msg_type)
  b_st = endian.write_le_u16(p.status)
  b_si = endian.write_le_u64(p.surface_id)
  b_ii = endian.write_le_u32(p.image_index)
  b_qd = endian.write_le_u32(p.encoder_queue_depth)
  b_pi = endian.write_le_u64(p.present_id)
  b_ec = endian.write_le_u64(p.encode_complete_ns)
  b_rf = endian.write_le_u32(p.target_refresh_mhz)
  b_rs = endian.write_le_u32(p.reserved)
  out[4] = b_mt[0]; out[5] = b_mt[1]
  out[6] = b_st[0]; out[7] = b_st[1]
  i = 0
  while i < 8
    out[8 + i]  = b_si[i]
    out[24 + i] = b_pi[i]
    out[32 + i] = b_ec[i]
    i += 1
  end
  j = 0
  while j < 4
    out[16 + j] = b_ii[j]
    out[20 + j] = b_qd[j]
    out[40 + j] = b_rf[j]
    out[44 + j] = b_rs[j]
    j += 1
  end
  out
end

pub def present_ack_from_le_bytes(b: Bytes) -> Result[shm_layout.PresentAck, codec.ProtoError]
  if b.size < 48_u64
    return Err(codec.ProtoError::UnexpectedEof(48_u64, b.size))
  end
  if !hprs_magic_valid?(b.byte_at(0_u64), b.byte_at(1_u64), b.byte_at(2_u64), b.byte_at(3_u64))
    return Err(codec.ProtoError::InvalidMagic)
  end
  mt = endian.read_le_u16(b, HPRS_HDR_OFF_MSG_TYPE)
  if mt != HPRS_MSG_PRESENT_ACK
    return Err(codec.ProtoError::InvalidEnumValue(mt.to_u64))
  end
  Ok(present_ack_new(
    endian.read_le_u16(b, HPRS_ACK_OFF_STATUS),
    endian.read_le_u64(b, HPRS_ACK_OFF_SURFACE_ID),
    endian.read_le_u32(b, HPRS_ACK_OFF_IMAGE_INDEX),
    endian.read_le_u32(b, HPRS_ACK_OFF_QUEUE_DEPTH),
    endian.read_le_u64(b, HPRS_ACK_OFF_PRESENT_ID),
    endian.read_le_u64(b, HPRS_ACK_OFF_ENCODE_NS),
    endian.read_le_u32(b, HPRS_ACK_OFF_REFRESH_MHZ),
    endian.read_le_u32(b, HPRS_ACK_OFF_RESERVED)
  ))
end

pub def unregister_surface_new(flags: UInt16, vm_id_hash: UInt64, surface_id: UInt64) -> shm_layout.UnregisterSurface
  mut m: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
  m[0] = HELIOS_PRESENT_MAGIC_0; m[1] = HELIOS_PRESENT_MAGIC_1
  m[2] = HELIOS_PRESENT_MAGIC_2; m[3] = HELIOS_PRESENT_MAGIC_3
  shm_layout.UnregisterSurface.new(
    magic: m,
    msg_type: HPRS_MSG_UNREGISTER_SURFACE,
    flags: flags,
    vm_id_hash: vm_id_hash,
    surface_id: surface_id
  )
end

pub def unregister_surface_to_le_bytes(u: shm_layout.UnregisterSurface) -> FixedArray[UInt8, 24]
  out: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
  out[0] = u.magic[0]; out[1] = u.magic[1]; out[2] = u.magic[2]; out[3] = u.magic[3]
  b_mt = endian.write_le_u16(u.msg_type)
  b_fl = endian.write_le_u16(u.flags)
  b_vh = endian.write_le_u64(u.vm_id_hash)
  b_si = endian.write_le_u64(u.surface_id)
  out[4] = b_mt[0]; out[5] = b_mt[1]
  out[6] = b_fl[0]; out[7] = b_fl[1]
  i = 0
  while i < 8
    out[8 + i]  = b_vh[i]
    out[16 + i] = b_si[i]
    i += 1
  end
  out
end

pub def unregister_surface_from_le_bytes(b: Bytes) -> Result[shm_layout.UnregisterSurface, codec.ProtoError]
  if b.size < 24_u64
    return Err(codec.ProtoError::UnexpectedEof(24_u64, b.size))
  end
  if !hprs_magic_valid?(b.byte_at(0_u64), b.byte_at(1_u64), b.byte_at(2_u64), b.byte_at(3_u64))
    return Err(codec.ProtoError::InvalidMagic)
  end
  mt = endian.read_le_u16(b, HPRS_HDR_OFF_MSG_TYPE)
  if mt != HPRS_MSG_UNREGISTER_SURFACE
    return Err(codec.ProtoError::InvalidEnumValue(mt.to_u64))
  end
  Ok(unregister_surface_new(
    endian.read_le_u16(b, HPRS_HDR_OFF_FLAGS),
    endian.read_le_u64(b, HPRS_HDR_OFF_VM_ID_HASH),
    endian.read_le_u64(b, HPRS_UNREG_OFF_SURFACE_ID)
  ))
end

pub def set_cursor_header_new(
  flags: UInt16,
  vm_id_hash: UInt64,
  surface_id: UInt64,
  width: UInt16,
  height: UInt16,
  hotspot_x: UInt16,
  hotspot_y: UInt16
) -> shm_layout.SetCursorHeader
  mut m: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
  m[0] = HELIOS_PRESENT_MAGIC_0; m[1] = HELIOS_PRESENT_MAGIC_1
  m[2] = HELIOS_PRESENT_MAGIC_2; m[3] = HELIOS_PRESENT_MAGIC_3
  shm_layout.SetCursorHeader.new(
    magic: m,
    msg_type: HPRS_MSG_SET_CURSOR,
    flags: flags,
    vm_id_hash: vm_id_hash,
    surface_id: surface_id,
    width: width,
    height: height,
    hotspot_x: hotspot_x,
    hotspot_y: hotspot_y
  )
end

pub def set_cursor_header_to_le_bytes(c: shm_layout.SetCursorHeader) -> FixedArray[UInt8, 32]
  out: FixedArray[UInt8, 32] = FixedArray.filled(0_u8)
  out[0] = c.magic[0]; out[1] = c.magic[1]; out[2] = c.magic[2]; out[3] = c.magic[3]
  b_mt = endian.write_le_u16(c.msg_type)
  b_fl = endian.write_le_u16(c.flags)
  b_vh = endian.write_le_u64(c.vm_id_hash)
  b_si = endian.write_le_u64(c.surface_id)
  b_w  = endian.write_le_u16(c.width)
  b_h  = endian.write_le_u16(c.height)
  b_hx = endian.write_le_u16(c.hotspot_x)
  b_hy = endian.write_le_u16(c.hotspot_y)
  out[4] = b_mt[0]; out[5] = b_mt[1]
  out[6] = b_fl[0]; out[7] = b_fl[1]
  i = 0
  while i < 8
    out[8 + i]  = b_vh[i]
    out[16 + i] = b_si[i]
    i += 1
  end
  out[24] = b_w[0];  out[25] = b_w[1]
  out[26] = b_h[0];  out[27] = b_h[1]
  out[28] = b_hx[0]; out[29] = b_hx[1]
  out[30] = b_hy[0]; out[31] = b_hy[1]
  out
end

pub def set_cursor_header_from_le_bytes(b: Bytes) -> Result[shm_layout.SetCursorHeader, codec.ProtoError]
  if b.size < 32_u64
    return Err(codec.ProtoError::UnexpectedEof(32_u64, b.size))
  end
  if !hprs_magic_valid?(b.byte_at(0_u64), b.byte_at(1_u64), b.byte_at(2_u64), b.byte_at(3_u64))
    return Err(codec.ProtoError::InvalidMagic)
  end
  mt = endian.read_le_u16(b, HPRS_HDR_OFF_MSG_TYPE)
  if mt != HPRS_MSG_SET_CURSOR
    return Err(codec.ProtoError::InvalidEnumValue(mt.to_u64))
  end
  w = endian.read_le_u16(b, HPRS_CUR_OFF_WIDTH)
  h = endian.read_le_u16(b, HPRS_CUR_OFF_HEIGHT)
  if !cursor_dims_valid?(w, h)
    bad_dim = if w > MAX_HPRS_CURSOR_DIM then w.to_u64 else h.to_u64 end
    return Err(codec.ProtoError::CapExceeded(bad_dim, MAX_HPRS_CURSOR_DIM.to_u64))
  end
  Ok(set_cursor_header_new(
    endian.read_le_u16(b, HPRS_HDR_OFF_FLAGS),
    endian.read_le_u64(b, HPRS_HDR_OFF_VM_ID_HASH),
    endian.read_le_u64(b, HPRS_CUR_OFF_SURFACE_ID),
    w,
    h,
    endian.read_le_u16(b, HPRS_CUR_OFF_HOTSPOT_X),
    endian.read_le_u16(b, HPRS_CUR_OFF_HOTSPOT_Y)
  ))
end

# ============================================================================
# PresentMode & WSI Wire Payloads (`0x0801..=0x0806`)
# ============================================================================

pub enum PresentMode = DirectZeroCopy | ReadbackShm | ReadbackStream

pub def present_mode_from_u8(raw: UInt8) -> Result[PresentMode, codec.ProtoError]
  case raw
  when 0_u8 then Ok(PresentMode::DirectZeroCopy)
  when 1_u8 then Ok(PresentMode::ReadbackShm)
  when 2_u8 then Ok(PresentMode::ReadbackStream)
  when _    then Err(codec.ProtoError::InvalidEnumValue(raw.to_u64))
  end
end

pub def present_mode_to_u8(mode: PresentMode) -> UInt8
  match mode
  when PresentMode::DirectZeroCopy then 0_u8
  when PresentMode::ReadbackShm    then 1_u8
  when PresentMode::ReadbackStream then 2_u8
  end
end

pub struct WsiCreateSwapchainReq
  swapchain_handle: handle.HeliosHandle
  old_swapchain: handle.HeliosHandle
  image_handles: Array[handle.HeliosHandle]
  width: UInt32
  height: UInt32
  vk_format: Int32
  image_usage: UInt32
  present_mode_vk: Int32
  helios_present_mode: PresentMode
  view_formats: Array[Int32]
  allow_direct_export: Bool
end

impl WsiCreateSwapchainReq
  pub def encode(mut w: codec.BinWriter) -> Result[Unit, codec.ProtoError]
    w.write_handle!(@swapchain_handle)
    w.write_handle!(@old_swapchain)
    try w.write_handle_array!(@image_handles)
    w.write_u32!(@width)
    w.write_u32!(@height)
    w.write_i32!(@vk_format)
    w.write_u32!(@image_usage)
    w.write_i32!(@present_mode_vk)
    w.write_u8!(present_mode_to_u8(@helios_present_mode))
    try w.write_i32_array!(@view_formats)
    w.write_bool!(@allow_direct_export)
    Ok(Unit)
  end

  pub def decode(mut r: codec.BinReader) -> Result[WsiCreateSwapchainReq, codec.ProtoError]
    swapchain_handle = try r.read_handle!
    old_swapchain = try r.read_handle!
    image_handles = try r.read_handle_array_capped!(16_u64)
    width = try r.read_u32!
    height = try r.read_u32!
    vk_format = try r.read_i32!
    image_usage = try r.read_u32!
    present_mode_vk = try r.read_i32!
    helios_present_mode = try present_mode_from_u8(try r.read_u8!)
    view_formats = if r.remaining >= 4_u64
      try r.read_i32_array_capped!(64_u64)
    else
      Array[Int32].new
    end
    allow_direct_export = if r.remaining >= 1_u64
      try r.read_bool!
    else
      present_mode_to_u8(helios_present_mode) == 0_u8
    end
    Ok(WsiCreateSwapchainReq.new(
      swapchain_handle: swapchain_handle,
      old_swapchain: old_swapchain,
      image_handles: image_handles,
      width: width,
      height: height,
      vk_format: vk_format,
      image_usage: image_usage,
      present_mode_vk: present_mode_vk,
      helios_present_mode: helios_present_mode,
      view_formats: view_formats,
      allow_direct_export: allow_direct_export
    ))
  end
end

pub struct WsiCreateSwapchainResp
  vk_result: Int32
  timeline_sync_slot: UInt16
  present_id_sync_slot: UInt16
  image_count: UInt32
  direct_present_capable: Bool
end

impl WsiCreateSwapchainResp
  pub def encode(mut w: codec.BinWriter)
    w.write_i32!(@vk_result)
    w.write_u16!(@timeline_sync_slot)
    w.write_u16!(@present_id_sync_slot)
    w.write_u32!(@image_count)
    w.write_bool!(@direct_present_capable)
  end

  pub def decode(mut r: codec.BinReader) -> Result[WsiCreateSwapchainResp, codec.ProtoError]
    vk_result = try r.read_i32!
    timeline_sync_slot = try r.read_u16!
    present_id_sync_slot = try r.read_u16!
    image_count = try r.read_u32!
    direct_present_capable = if r.remaining >= 1_u64
      try r.read_bool!
    else
      false
    end
    Ok(WsiCreateSwapchainResp.new(
      vk_result: vk_result,
      timeline_sync_slot: timeline_sync_slot,
      present_id_sync_slot: present_id_sync_slot,
      image_count: image_count,
      direct_present_capable: direct_present_capable
    ))
  end
end

pub struct WsiDestroySwapchainReq
  swapchain_handle: handle.HeliosHandle
end

impl WsiDestroySwapchainReq
  pub def encode(mut w: codec.BinWriter)
    w.write_handle!(@swapchain_handle)
  end

  pub def decode(mut r: codec.BinReader) -> Result[WsiDestroySwapchainReq, codec.ProtoError]
    Ok(WsiDestroySwapchainReq.new(swapchain_handle: try r.read_handle!))
  end
end

pub struct WsiAcquireSyncReq
  swapchain_handle: handle.HeliosHandle
  image_index: UInt32
  semaphore_handle: handle.HeliosHandle
  fence_handle: handle.HeliosHandle
  fence_epoch: UInt64
end

impl WsiAcquireSyncReq
  pub def encode(mut w: codec.BinWriter)
    w.write_handle!(@swapchain_handle)
    w.write_u32!(@image_index)
    w.write_handle!(@semaphore_handle)
    w.write_handle!(@fence_handle)
    w.write_u64!(@fence_epoch)
  end

  pub def decode(mut r: codec.BinReader) -> Result[WsiAcquireSyncReq, codec.ProtoError]
    Ok(WsiAcquireSyncReq.new(
      swapchain_handle: try r.read_handle!,
      image_index: try r.read_u32!,
      semaphore_handle: try r.read_handle!,
      fence_handle: try r.read_handle!,
      fence_epoch: try r.read_u64!
    ))
  end
end

pub struct WsiPresentReq
  swapchain_handle: handle.HeliosHandle
  queue_family_index: UInt32
  queue_index: UInt32
  image_index: UInt32
  mode: PresentMode
  flags: UInt16
  present_id: UInt64
  guest_submit_ns: UInt64
  readback_buffer_handle: handle.HeliosHandle
  wait_semaphores: Array[handle.HeliosHandle]
end

impl WsiPresentReq
  pub def encode(mut w: codec.BinWriter) -> Result[Unit, codec.ProtoError]
    w.write_handle!(@swapchain_handle)
    w.write_u32!(@queue_family_index)
    w.write_u32!(@queue_index)
    w.write_u32!(@image_index)
    w.write_u8!(present_mode_to_u8(@mode))
    w.write_u16!(@flags)
    w.write_u64!(@present_id)
    w.write_u64!(@guest_submit_ns)
    w.write_handle!(@readback_buffer_handle)
    w.write_handle_array!(@wait_semaphores)
  end

  pub def decode(mut r: codec.BinReader) -> Result[WsiPresentReq, codec.ProtoError]
    Ok(WsiPresentReq.new(
      swapchain_handle: try r.read_handle!,
      queue_family_index: try r.read_u32!,
      queue_index: try r.read_u32!,
      image_index: try r.read_u32!,
      mode: try present_mode_from_u8(try r.read_u8!),
      flags: try r.read_u16!,
      present_id: try r.read_u64!,
      guest_submit_ns: try r.read_u64!,
      readback_buffer_handle: try r.read_handle!,
      wait_semaphores: try r.read_handle_array_capped!(64_u64)
    ))
  end
end

pub struct WsiPresentResp
  vk_result: Int32
  width: UInt32
  height: UInt32
  stride: UInt32
  stream_pixels: Array[UInt8]
  pixel_encoding: UInt8
  dirty_y_start: UInt32
  dirty_y_end: UInt32
  shm_payload_len: UInt32
end

pub view struct WsiPresentRespView
  vk_result: Int32
  width: UInt32
  height: UInt32
  stride: UInt32
  stream_pixels: Bytes
  pixel_encoding: UInt8
  dirty_y_start: UInt32
  dirty_y_end: UInt32
  shm_payload_len: UInt32
end

impl WsiPresentResp
  pub def encode(mut w: codec.BinWriter) -> Result[Unit, codec.ProtoError]
    w.write_i32!(@vk_result)
    w.write_u32!(@width)
    w.write_u32!(@height)
    w.write_u32!(@stride)
    try w.write_bytes!(@stream_pixels.as_bytes)
    has_delta = @shm_payload_len != 0_u32 || @dirty_y_start != 0_u32 || @dirty_y_end != @height
    if @pixel_encoding != PIXEL_ENCODING_RAW || has_delta
      w.write_u8!(@pixel_encoding)
    end
    if has_delta
      w.write_u32!(@dirty_y_start)
      w.write_u32!(@dirty_y_end)
      w.write_u32!(@shm_payload_len)
    end
    Ok(Unit)
  end

  pub def decode_view(mut r: codec.BinReader) -> Result[WsiPresentRespView, codec.ProtoError]
    vk_result = try r.read_i32!
    width = try r.read_u32!
    height = try r.read_u32!
    stride = try r.read_u32!
    stream_pixels = try r.read_bytes_capped!(MAX_WSI_STREAM_FRAME_BYTES)
    pixel_encoding = if r.remaining >= 1_u64
      try r.read_u8!
    else
      PIXEL_ENCODING_RAW
    end
    mut dirty_y_start = 0_u32
    mut dirty_y_end = height
    mut shm_payload_len = 0_u32
    if r.remaining >= 12_u64
      dirty_y_start = try r.read_u32!
      dirty_y_end = try r.read_u32!
      shm_payload_len = try r.read_u32!
    end
    Ok(WsiPresentRespView.new(
      vk_result: vk_result,
      width: width,
      height: height,
      stride: stride,
      stream_pixels: stream_pixels,
      pixel_encoding: pixel_encoding,
      dirty_y_start: dirty_y_start,
      dirty_y_end: dirty_y_end,
      shm_payload_len: shm_payload_len
    ))
  end
end

pub struct WsiWaitForPresentReq
  swapchain_handle: handle.HeliosHandle
  present_id: UInt64
  timeout_ns: UInt64
end

impl WsiWaitForPresentReq
  pub def encode(mut w: codec.BinWriter)
    w.write_handle!(@swapchain_handle)
    w.write_u64!(@present_id)
    w.write_u64!(@timeout_ns)
  end

  pub def decode(mut r: codec.BinReader) -> Result[WsiWaitForPresentReq, codec.ProtoError]
    Ok(WsiWaitForPresentReq.new(
      swapchain_handle: try r.read_handle!,
      present_id: try r.read_u64!,
      timeout_ns: try r.read_u64!
    ))
  end
end

pub struct WsiSetCursorReq
  swapchain_handle: handle.HeliosHandle
  visible: Bool
  width: UInt16
  height: UInt16
  hotspot_x: UInt16
  hotspot_y: UInt16
  rgba: Array[UInt8]
end

impl WsiSetCursorReq
  pub def encode(mut w: codec.BinWriter) -> Result[Unit, codec.ProtoError]
    w.write_handle!(@swapchain_handle)
    w.write_u8!(if @visible then 1_u8 else 0_u8 end)
    w.write_u8!(0_u8)
    w.write_u16!(@width)
    w.write_u16!(@height)
    w.write_u16!(@hotspot_x)
    w.write_u16!(@hotspot_y)
    w.write_u16!(0_u16)
    w.write_bytes!(@rgba.as_bytes)
  end

  pub def decode(mut r: codec.BinReader) -> Result[WsiSetCursorReq, codec.ProtoError]
    swapchain_handle = try r.read_handle!
    visible = (try r.read_u8!) != 0_u8
    _pad0 = try r.read_u8!
    width = try r.read_u16!
    height = try r.read_u16!
    hotspot_x = try r.read_u16!
    hotspot_y = try r.read_u16!
    _pad1 = try r.read_u16!
    rgba_view = try r.read_bytes_capped!(MAX_HPRS_CURSOR_RGBA_BYTES)
    Ok(WsiSetCursorReq.new(
      swapchain_handle: swapchain_handle,
      visible: visible,
      width: width,
      height: height,
      hotspot_x: hotspot_x,
      hotspot_y: hotspot_y,
      rgba: rgba_view.to_array
    ))
  end
end

# ============================================================================
# Fast 32-Bit Pixel RLE Codec (`PIXEL_ENCODING_RLE4`, exact Rust parity)
# ============================================================================

def rle4_px_ptr(base: RawPtr, idx: Size) -> UInt32
  Mem.volatile_read_u32(Ffi.ptr_add(base, (idx * 4_u64).to_i64))
end

pub def compress_pixels_rle4(src: Bytes) -> Option[Array[UInt8]]
  compress_pixels_rle4_with_ratio(src, 7_u64, 8_u64)
end

pub def compress_pixels_rle4_with_ratio(src: Bytes, max_num: UInt64, max_den: UInt64) -> Option[Array[UInt8]]
  n = src.size
  return None if n < 64_u64 || (n % 4_u64) != 0_u64 || max_den == 0_u64 || max_num == 0_u64
  px_count = n / 4_u64
  max_out_raw = (n.to_u128 * max_num.to_u128) / max_den.to_u128
  max_out = if max_out_raw > n.to_u128 then n else max_out_raw.to_u64 end

  cap_hint = if n / 8_u64 < 256_u64
    256_u64
  elsif n / 8_u64 > 262_144_u64
    262_144_u64
  else
    n / 8_u64
  end
  mut out = Array[UInt8].with_capacity(cap_hint)
  src_ptr = src.as_ptr

  mut i: Size = 0_u64
  while i < px_count
    cur = rle4_px_ptr(src_ptr, i)
    if i + 1_u64 < px_count && rle4_px_ptr(src_ptr, i + 1_u64) == cur
      max_end = if i + 65_537_u64 < px_count then i + 65_537_u64 else px_count end
      mut j = i + 2_u64
      cur64 = cur.to_u64 | (cur.to_u64 << 32_u64)
      while j + 2_u64 <= max_end && Mem.volatile_read_u64(Ffi.ptr_add(src_ptr, (j * 4_u64).to_i64)) == cur64
        j += 2_u64
      end
      while j < max_end && rle4_px_ptr(src_ptr, j) == cur
        j += 1_u64
      end
      run = j - i
      old_len = out.size
      if run <= 128_u64
        out.resize!(old_len + 5_u64)
        dst = Ffi.ptr_add(out.as_mut_ptr, old_len.to_i64)
        Mem.volatile_write_u8(dst, 0x80_u8 | (run - 2_u64).to_u8)
        Mem.volatile_write_u32(Ffi.ptr_add(dst, 1), cur)
      else
        out.resize!(old_len + 7_u64)
        dst = Ffi.ptr_add(out.as_mut_ptr, old_len.to_i64)
        Mem.volatile_write_u8(dst, 0xFF_u8)
        Mem.volatile_write_u16(Ffi.ptr_add(dst, 1), (run - 2_u64).to_u16)
        Mem.volatile_write_u32(Ffi.ptr_add(dst, RLE4_LONG_PIXEL_OFF), cur)
      end
      i = j
    else
      max_end = if i + 128_u64 < px_count then i + 128_u64 else px_count end
      mut j = i + 1_u64
      if j + 2_u64 < px_count
        mut p0 = rle4_px_ptr(src_ptr, j)
        mut p1 = rle4_px_ptr(src_ptr, j + 1_u64)
        while j < max_end
          if j + 2_u64 < px_count
            p2 = rle4_px_ptr(src_ptr, j + 2_u64)
            break if p0 == p1 && p1 == p2
            p0 = p1
            p1 = p2
          end
          j += 1_u64
        end
      else
        j = max_end
      end
      lit_len = j - i
      out.push!((lit_len - 1_u64).to_u8)
      out.extend_bytes!(src.slice(i * 4_u64, j * 4_u64))
      i = j
    end
    return None if out.size >= max_out
  end

  if out.size < max_out
    Some(out)
  else
    None
  end
end

pub def decompress_pixels_rle4!(encoded: Bytes, mut dst: Array[UInt8], swizzle_rb: Bool) -> Bool
  dst_len = dst.size
  return false if (dst_len % 4_u64) != 0_u64
  enc_len = encoded.size
  enc_ptr = encoded.as_ptr
  dst_ptr = dst.as_mut_ptr
  mut in_pos: Size = 0_u64
  mut out_pos: Size = 0_u64

  while in_pos < enc_len
    tag = Mem.volatile_read_u8(Ffi.ptr_add(enc_ptr, in_pos.to_i64))
    in_pos += 1_u64
    if tag < 0x80_u8
      px_cnt = rle4_tag_pixel_count(tag, 0_u16)
      byte_len = px_cnt * 4_u64
      return false if !codec.reader_can_advance?(enc_len, in_pos, byte_len)
      return false if !codec.reader_can_advance?(dst_len, out_pos, byte_len)
      if !swizzle_rb
        trusted(reason: "bounds-checked RLE4 literal run copy into dst") do
          ffi.memmove!(Ffi.ptr_add(dst_ptr, out_pos.to_i64), Ffi.ptr_add(enc_ptr, in_pos.to_i64), byte_len)
        end
      else
        src_p = Ffi.ptr_add(enc_ptr, in_pos.to_i64)
        out_p = Ffi.ptr_add(dst_ptr, out_pos.to_i64)
        mut k: Size = 0_u64
        while k < byte_len
          px = Mem.volatile_read_u32(Ffi.ptr_add(src_p, k.to_i64))
          sw = (px & 0xFF00FF00_u32) | ((px & 0x00FF0000_u32) >> 16_u32) | ((px & 0x000000FF_u32) << 16_u32)
          Mem.volatile_write_u32(Ffi.ptr_add(out_p, k.to_i64), sw)
          k += 4_u64
        end
      end
      in_pos += byte_len
      out_pos += byte_len
    else
      mut ext: UInt16 = 0_u16
      if tag == 0xFF_u8
        return false if !codec.reader_can_advance?(enc_len, in_pos, 2_u64)
        ext = Mem.volatile_read_u16(Ffi.ptr_add(enc_ptr, in_pos.to_i64))
        in_pos += 2_u64
      end
      return false if !codec.reader_can_advance?(enc_len, in_pos, 4_u64)
      px_cnt = rle4_tag_pixel_count(tag, ext)
      byte_len = px_cnt * 4_u64
      return false if !codec.reader_can_advance?(dst_len, out_pos, byte_len)
      raw_px = Mem.volatile_read_u32(Ffi.ptr_add(enc_ptr, in_pos.to_i64))
      in_pos += 4_u64
      px32 = if swizzle_rb
        (raw_px & 0xFF00FF00_u32) | ((raw_px & 0x00FF0000_u32) >> 16_u32) | ((raw_px & 0x000000FF_u32) << 16_u32)
      else
        raw_px
      end
      px64 = px32.to_u64 | (px32.to_u64 << 32_u64)
      out_p = Ffi.ptr_add(dst_ptr, out_pos.to_i64)
      mut k: Size = 0_u64
      while k + 32_u64 <= byte_len
        Mem.volatile_write_u64(Ffi.ptr_add(out_p, k.to_i64), px64)
        Mem.volatile_write_u64(Ffi.ptr_add(out_p, (k + RLE4_UNROLL_LANE_1).to_i64), px64)
        Mem.volatile_write_u64(Ffi.ptr_add(out_p, (k + RLE4_UNROLL_LANE_2).to_i64), px64)
        Mem.volatile_write_u64(Ffi.ptr_add(out_p, (k + RLE4_UNROLL_LANE_3).to_i64), px64)
        k += 32_u64
      end
      while k + 8_u64 <= byte_len
        Mem.volatile_write_u64(Ffi.ptr_add(out_p, k.to_i64), px64)
        k += 8_u64
      end
      if k < byte_len
        Mem.volatile_write_u32(Ffi.ptr_add(out_p, k.to_i64), px32)
      end
      out_pos += byte_len
    end
  end

  out_pos == dst_len
end

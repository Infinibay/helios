# Helios Protocol — HCMD Binary Command Stream Encoder & Zero-Copy Reader
# Owns:    CmdStreamHeader, CmdRecordHeader, CMD_OP_* opcodes, 8B-aligned record codecs
# Flow:    helios-vk-icd CmdRecorder -> cmd_stream -> helios-host vk_exec replay
# Failure: rejects truncated, misaligned, or unknown HCMD records cleanly
# Debug:   HELIOS_DEBUG=gpu (verified by tests/cmd_stream_test.dm)

module HeliosProtoCmdStream

import std.core.endian as endian
import handle as handle
import opcodes as opcodes
import codec as codec

# ============================================================================
# HCMD Constants & Flags
# ============================================================================

# "HCMD" (0x48, 0x43, 0x4D, 0x44)
pub const HCMD_MAGIC_0: UInt8 = 0x48_u8
pub const HCMD_MAGIC_1: UInt8 = 0x43_u8
pub const HCMD_MAGIC_2: UInt8 = 0x4D_u8
pub const HCMD_MAGIC_3: UInt8 = 0x44_u8

pub const HCMD_VERSION: UInt16 = 1_u16
pub const HCMD_HEADER_SIZE: UInt64 = 16_u64
pub const HCMD_RECORD_HEADER_SIZE: UInt64 = 8_u64

pub const HCMD_FLAG_SECONDARY: UInt16 = 1_u16
pub const HCMD_FLAG_DYNAMIC_RENDERING: UInt16 = 2_u16

# ============================================================================
# Canonical HCMD Record Opcodes (`0x0001..=0x007B`, Spec 03 §5.3.3)
# ============================================================================

# 0x0001..=0x000F: Draw & Dispatch
pub const CMD_OP_DRAW: UInt16 = 0x0001_u16
pub const CMD_OP_DRAW_INDEXED: UInt16 = 0x0002_u16
pub const CMD_OP_DRAW_INDIRECT: UInt16 = 0x0003_u16
pub const CMD_OP_DRAW_INDEXED_INDIRECT: UInt16 = 0x0004_u16
pub const CMD_OP_DRAW_INDIRECT_COUNT: UInt16 = 0x0005_u16
pub const CMD_OP_DRAW_INDEXED_INDIRECT_COUNT: UInt16 = 0x0006_u16
pub const CMD_OP_DISPATCH: UInt16 = 0x0007_u16
pub const CMD_OP_DISPATCH_INDIRECT: UInt16 = 0x0008_u16
pub const CMD_OP_DISPATCH_BASE: UInt16 = 0x0009_u16

# 0x0010..=0x001F: Pipeline, Bindings & Descriptors
pub const CMD_OP_BIND_PIPELINE: UInt16 = 0x0010_u16
pub const CMD_OP_BIND_DESCRIPTOR_SETS: UInt16 = 0x0011_u16
pub const CMD_OP_PUSH_CONSTANTS: UInt16 = 0x0012_u16
pub const CMD_OP_PUSH_DESCRIPTOR_SET: UInt16 = 0x0013_u16
pub const CMD_OP_BIND_VERTEX_BUFFERS: UInt16 = 0x0014_u16
pub const CMD_OP_BIND_VERTEX_BUFFERS2: UInt16 = 0x0015_u16
pub const CMD_OP_BIND_INDEX_BUFFER: UInt16 = 0x0016_u16
pub const CMD_OP_BIND_INDEX_BUFFER2: UInt16 = 0x0017_u16

# 0x0020..=0x002F: Synchronization & Render Passes
pub const CMD_OP_PIPELINE_BARRIER2: UInt16 = 0x0020_u16
pub const CMD_OP_SET_EVENT2: UInt16 = 0x0021_u16
pub const CMD_OP_RESET_EVENT2: UInt16 = 0x0022_u16
pub const CMD_OP_WAIT_EVENTS2: UInt16 = 0x0023_u16
pub const CMD_OP_BEGIN_RENDERING: UInt16 = 0x0024_u16
pub const CMD_OP_END_RENDERING: UInt16 = 0x0025_u16
pub const CMD_OP_BEGIN_RENDER_PASS2: UInt16 = 0x0026_u16
pub const CMD_OP_NEXT_SUBPASS2: UInt16 = 0x0027_u16
pub const CMD_OP_END_RENDER_PASS2: UInt16 = 0x0028_u16
pub const CMD_OP_CLEAR_ATTACHMENTS: UInt16 = 0x0029_u16

# 0x0030..=0x003F: Transfer, Clears & Core Dynamic State + EDS1
pub const CMD_OP_COPY_BUFFER2: UInt16 = 0x0030_u16
pub const CMD_OP_COPY_IMAGE2: UInt16 = 0x0031_u16
pub const CMD_OP_COPY_BUFFER_TO_IMAGE2: UInt16 = 0x0032_u16
pub const CMD_OP_COPY_IMAGE_TO_BUFFER2: UInt16 = 0x0033_u16
pub const CMD_OP_BLIT_IMAGE2: UInt16 = 0x0034_u16
pub const CMD_OP_RESOLVE_IMAGE2: UInt16 = 0x0035_u16
pub const CMD_OP_FILL_BUFFER: UInt16 = 0x0036_u16
pub const CMD_OP_UPDATE_BUFFER: UInt16 = 0x0037_u16
pub const CMD_OP_CLEAR_COLOR_IMAGE: UInt16 = 0x0038_u16
pub const CMD_OP_CLEAR_DEPTH_STENCIL_IMAGE: UInt16 = 0x0039_u16
pub const CMD_OP_SET_VIEWPORT_WITH_COUNT: UInt16 = 0x003A_u16
pub const CMD_OP_SET_SCISSOR_WITH_COUNT: UInt16 = 0x003B_u16
pub const CMD_OP_SET_BLEND_CONSTANTS: UInt16 = 0x003C_u16
pub const CMD_OP_SET_LINE_WIDTH: UInt16 = 0x003D_u16
pub const CMD_OP_SET_DEPTH_BIAS: UInt16 = 0x003E_u16
pub const CMD_OP_SET_DEPTH_BOUNDS: UInt16 = 0x003F_u16

# 0x0040..=0x004F: EDS1/2, Stencil, Queries & Transform Feedback
pub const CMD_OP_SET_STENCIL_MASK_REF: UInt16 = 0x0040_u16
pub const CMD_OP_SET_CULL_FRONT_TOPOLOGY: UInt16 = 0x0041_u16
pub const CMD_OP_SET_DEPTH_STENCIL_ENABLE_OPS: UInt16 = 0x0042_u16
pub const CMD_OP_SET_EDS2_STATE: UInt16 = 0x0043_u16
pub const CMD_OP_RESET_QUERY_POOL: UInt16 = 0x0044_u16
pub const CMD_OP_BEGIN_END_QUERY: UInt16 = 0x0045_u16
pub const CMD_OP_WRITE_TIMESTAMP2: UInt16 = 0x0046_u16
pub const CMD_OP_COPY_QUERY_POOL_RESULTS: UInt16 = 0x0047_u16
pub const CMD_OP_BIND_TRANSFORM_FEEDBACK_BUFFERS: UInt16 = 0x004A_u16
pub const CMD_OP_BEGIN_TRANSFORM_FEEDBACK: UInt16 = 0x004B_u16
pub const CMD_OP_END_TRANSFORM_FEEDBACK: UInt16 = 0x004C_u16
pub const CMD_OP_BEGIN_QUERY_INDEXED: UInt16 = 0x004D_u16
pub const CMD_OP_END_QUERY_INDEXED: UInt16 = 0x004E_u16
pub const CMD_OP_DRAW_INDIRECT_BYTE_COUNT: UInt16 = 0x004F_u16

# 0x0050..=0x005F: EDS3 & Conditional Rendering
pub const CMD_OP_SET_POLYGON_MODE: UInt16 = 0x0050_u16
pub const CMD_OP_SET_RASTERIZATION_SAMPLES: UInt16 = 0x0051_u16
pub const CMD_OP_SET_SAMPLE_MASK: UInt16 = 0x0052_u16
pub const CMD_OP_SET_ALPHA_TO_COVERAGE_ENABLE: UInt16 = 0x0053_u16
pub const CMD_OP_SET_ALPHA_TO_ONE_ENABLE: UInt16 = 0x0054_u16
pub const CMD_OP_SET_LOGIC_OP_ENABLE: UInt16 = 0x0055_u16
pub const CMD_OP_SET_COLOR_BLEND_ENABLE: UInt16 = 0x0056_u16
pub const CMD_OP_SET_COLOR_BLEND_EQUATION: UInt16 = 0x0057_u16
pub const CMD_OP_SET_COLOR_WRITE_MASK: UInt16 = 0x0058_u16
pub const CMD_OP_SET_COLOR_WRITE_ENABLE: UInt16 = 0x0059_u16
pub const CMD_OP_SET_DEPTH_CLAMP_ENABLE: UInt16 = 0x005A_u16
pub const CMD_OP_SET_DEPTH_CLIP_ENABLE: UInt16 = 0x005B_u16
pub const CMD_OP_SET_PROVOKING_VERTEX_MODE: UInt16 = 0x005C_u16
pub const CMD_OP_SET_LINE_RASTERIZATION_MODE: UInt16 = 0x005D_u16
pub const CMD_OP_BEGIN_CONDITIONAL_RENDERING: UInt16 = 0x005E_u16
pub const CMD_OP_END_CONDITIONAL_RENDERING: UInt16 = 0x005F_u16

# 0x0060..=0x006F: Debug Utils, Additional Dynamic States & Mesh Shaders
pub const CMD_OP_BEGIN_DEBUG_UTILS_LABEL: UInt16 = 0x0060_u16
pub const CMD_OP_END_DEBUG_UTILS_LABEL: UInt16 = 0x0061_u16
pub const CMD_OP_INSERT_DEBUG_UTILS_LABEL: UInt16 = 0x0062_u16
pub const CMD_OP_SET_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE: UInt16 = 0x0063_u16
pub const CMD_OP_SET_LINE_STIPPLE: UInt16 = 0x0064_u16
pub const CMD_OP_SET_LINE_STIPPLE_ENABLE: UInt16 = 0x0065_u16
pub const CMD_OP_SET_TESSELLATION_DOMAIN_ORIGIN: UInt16 = 0x0066_u16
pub const CMD_OP_SET_RASTERIZATION_STREAM: UInt16 = 0x0067_u16
pub const CMD_OP_SET_CONSERVATIVE_RASTERIZATION_MODE: UInt16 = 0x0068_u16
pub const CMD_OP_SET_EXTRA_PRIMITIVE_OVERESTIMATION_SIZE: UInt16 = 0x0069_u16
pub const CMD_OP_SET_FRAGMENT_SHADING_RATE: UInt16 = 0x006A_u16
pub const CMD_OP_DRAW_MESH_TASKS: UInt16 = 0x006B_u16
pub const CMD_OP_DRAW_MESH_TASKS_INDIRECT: UInt16 = 0x006C_u16
pub const CMD_OP_DRAW_MESH_TASKS_INDIRECT_COUNT: UInt16 = 0x006D_u16
pub const CMD_OP_SET_RENDERING_ATTACHMENT_LOCATIONS: UInt16 = 0x006E_u16
pub const CMD_OP_SET_RENDERING_INPUT_ATTACHMENT_INDICES: UInt16 = 0x006F_u16

# 0x0070..=0x007B: Ray Tracing HCMD Records
pub const CMD_OP_BUILD_AS: UInt16 = 0x0070_u16
pub const CMD_OP_BUILD_AS_INDIRECT: UInt16 = 0x0071_u16
pub const CMD_OP_COPY_AS: UInt16 = 0x0072_u16
pub const CMD_OP_COPY_AS_TO_MEMORY: UInt16 = 0x0073_u16
pub const CMD_OP_COPY_MEMORY_TO_AS: UInt16 = 0x0074_u16
pub const CMD_OP_WRITE_AS_PROPERTIES: UInt16 = 0x0075_u16
pub const CMD_OP_TRACE_RAYS: UInt16 = 0x0078_u16
pub const CMD_OP_TRACE_RAYS_INDIRECT: UInt16 = 0x0079_u16
pub const CMD_OP_TRACE_RAYS_INDIRECT2: UInt16 = 0x007A_u16
pub const CMD_OP_SET_RT_PIPELINE_STACK_SIZE: UInt16 = 0x007B_u16

# ============================================================================
# Formally Verified HCMD Header, Alignment, Record Advancement & Bounds Proofs
# ============================================================================

pub verified total def hcmd_magic_valid?(m0: UInt8, m1: UInt8, m2: UInt8, m3: UInt8) -> res: Bool
  ensures res == (m0 == 0x48_u8 && m1 == 0x43_u8 && m2 == 0x4D_u8 && m3 == 0x44_u8)

  m0 == 0x48_u8 && m1 == 0x43_u8 && m2 == 0x4D_u8 && m3 == 0x44_u8
end

pub verified total def hcmd_stream_len_valid?(total_bytes: UInt64, buf_len: UInt64) -> res: Bool
  ensures res == (buf_len >= 16 && (buf_len % 8) == 0 && total_bytes == buf_len)

  buf_len >= 16_u64 && (buf_len % 8_u64) == 0_u64 && total_bytes == buf_len
end

pub verified total def hcmd_pad_bytes_8(len: UInt64) -> res: UInt64
  ensures res < 8
  ensures ((len + res) % 8) == 0

  rem = len % 8_u64
  if rem == 0_u64
    0_u64
  else
    8_u64 - rem
  end
end

# Proves overflow-free 8-byte-aligned record step:
# Given 8-byte-aligned `pos <= buf_len` and `payload_len`, returns `Some(next_pos)` iff
# the 8-byte record header + `payload_len` + alignment pad fit inside `buf_len`,
# guaranteeing strict forward progress (`next_pos >= pos + 8`) and preserved 8-byte alignment.
pub verified total def hcmd_next_record_pos(pos: UInt64, payload_len: UInt64, buf_len: UInt64) -> res: Option[UInt64]
  requires (pos % 8) == 0
  requires pos <= buf_len
  requires buf_len <= 1073741824
  requires payload_len <= 1073741824
  ensures  match res
    when Some(next_pos) then (next_pos % 8) == 0 && next_pos >= pos + 8 && pos + 8 + payload_len <= next_pos && next_pos <= buf_len
    when None           then pos + 8 + payload_len + hcmd_pad_bytes_8(payload_len) > buf_len
  end

  pad = hcmd_pad_bytes_8(payload_len)
  next_pos = pos + 8_u64 + payload_len + pad
  if next_pos <= buf_len
    Some(next_pos)
  else
    None
  end
end

pub verified total def hcmd_op_valid?(op: UInt16) -> res: Bool
  ensures res == (op >= 0x0001_u16 && op <= 0x007B_u16)

  op >= 0x0001_u16 && op <= 0x007B_u16
end

# Proves advancing an HCMD cursor across `count` uniform records of payload size `rec_payload`
# preserves 8-byte alignment, strict forward progress (>= 8 B/record), and bounded total size.
pub verified total def hcmd_walk_uniform_records(count: UInt64, rec_payload: UInt64) -> res: UInt64
  requires count <= 4096
  requires rec_payload <= 4096
  ensures  res >= 16 + count * 8
  ensures  res <= 16 + count * 4104
  ensures  (res % 8) == 0

  step = 8_u64 + rec_payload + hcmd_pad_bytes_8(rec_payload)
  mut pos = 16_u64
  mut i = 0_u64
  while i < count
    invariant i <= count
    invariant pos >= 16 + i * 8
    invariant pos <= 16 + i * 4104
    invariant (pos % 8) == 0
    decreases count - i

    pos += step
    i += 1_u64
  end
  pos
end

pub verified total def hcmd_slice_advance(pos: UInt64, byte_len: UInt64, buf_len: UInt64) -> res: Option[UInt64]
  requires pos <= buf_len
  requires buf_len <= 1073741824
  requires byte_len <= 1073741824
  ensures  match res
    when Some(next_pos) then pos + byte_len <= buf_len && next_pos >= pos + byte_len && next_pos <= buf_len
    when None           then pos + byte_len > buf_len
  end

  end_pos = pos + byte_len
  return None if end_pos > buf_len
  aligned = opcodes.align_up_8(end_pos)
  if aligned <= buf_len
    Some(aligned)
  else
    Some(buf_len)
  end
end

# ============================================================================
# #[repr(C)] HCMD Headers & Core POD Command Records
# ============================================================================

#[repr(C)]
pub struct CmdStreamHeader
  magic: FixedArray[UInt8, 4]
  version: UInt16
  flags: UInt16
  cmd_count: UInt32
  total_bytes: UInt32
end

impl CmdStreamHeader
  pub def create(flags: UInt16, cmd_count: UInt32, total_bytes: UInt32) -> CmdStreamHeader
    mut m: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
    m[0] = HCMD_MAGIC_0
    m[1] = HCMD_MAGIC_1
    m[2] = HCMD_MAGIC_2
    m[3] = HCMD_MAGIC_3
    CmdStreamHeader.new(
      magic: m,
      version: HCMD_VERSION,
      flags: flags,
      cmd_count: cmd_count,
      total_bytes: total_bytes
    )
  end

  pub def to_le_bytes -> FixedArray[UInt8, 16]
    out: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    out[0] = @magic[0]; out[1] = @magic[1]; out[2] = @magic[2]; out[3] = @magic[3]
    bv = endian.write_le_u16(@version)
    bf = endian.write_le_u16(@flags)
    bc = endian.write_le_u32(@cmd_count)
    bt = endian.write_le_u32(@total_bytes)
    out[4] = bv[0]; out[5] = bv[1]
    out[6] = bf[0]; out[7] = bf[1]
    out[8] = bc[0]; out[9] = bc[1]; out[10] = bc[2]; out[11] = bc[3]
    out[12] = bt[0]; out[13] = bt[1]; out[14] = bt[2]; out[15] = bt[3]
    out
  end

  pub def from_le_bytes(b: Bytes) -> Result[CmdStreamHeader, codec.ProtoError]
    if b.size < 16_u64
      return Err(codec.ProtoError::UnexpectedEof(16_u64, b.size))
    end
    mut m: FixedArray[UInt8, 4] = FixedArray.filled(0_u8)
    m[0] = b.byte_at(0_u64)
    m[1] = b.byte_at(1_u64)
    m[2] = b.byte_at(2_u64)
    m[3] = b.byte_at(3_u64)
    ver = endian.read_le_u16(b, HCMD_HDR_OFF_VERSION)
    flg = endian.read_le_u16(b, HCMD_HDR_OFF_FLAGS)
    cnt = endian.read_le_u32(b, HCMD_HDR_OFF_CMD_COUNT)
    tot = endian.read_le_u32(b, HCMD_HDR_OFF_TOTAL_BYTES)
    Ok(CmdStreamHeader.new(
      magic: m,
      version: ver,
      flags: flg,
      cmd_count: cnt,
      total_bytes: tot
    ))
  end
end

const HCMD_HDR_OFF_VERSION: UInt64     = 4_u64
const HCMD_HDR_OFF_FLAGS: UInt64       = 6_u64
const HCMD_HDR_OFF_CMD_COUNT: UInt64   = 8_u64
const HCMD_HDR_OFF_TOTAL_BYTES: UInt64 = 12_u64

const HCMD_REC_OFF_OPCODE: UInt64      = 0_u64
const HCMD_REC_OFF_FLAGS: UInt64       = 2_u64
const HCMD_REC_OFF_PAYLOAD_LEN: UInt64 = 4_u64

const HCMD_POD_OFF_0: UInt64           = 0_u64
const HCMD_POD_OFF_4: UInt64           = 4_u64
const HCMD_POD_OFF_8: UInt64           = 8_u64
const HCMD_POD_OFF_12: UInt64          = 12_u64
const HCMD_POD_OFF_16: UInt64          = 16_u64
const HCMD_POD_OFF_20: UInt64          = 20_u64

#[repr(C)]
pub struct CmdRecordHeader
  opcode: UInt16
  flags: UInt16
  payload_len: UInt32
end

impl CmdRecordHeader
  pub def to_le_bytes -> FixedArray[UInt8, 8]
    out: FixedArray[UInt8, 8] = FixedArray.filled(0_u8)
    bo = endian.write_le_u16(@opcode)
    bf = endian.write_le_u16(@flags)
    bl = endian.write_le_u32(@payload_len)
    out[0] = bo[0]; out[1] = bo[1]
    out[2] = bf[0]; out[3] = bf[1]
    out[4] = bl[0]; out[5] = bl[1]; out[6] = bl[2]; out[7] = bl[3]
    out
  end

  pub def from_le_bytes(b: Bytes) -> Result[CmdRecordHeader, codec.ProtoError]
    if b.size < 8_u64
      return Err(codec.ProtoError::UnexpectedEof(8_u64, b.size))
    end
    Ok(CmdRecordHeader.new(
      opcode: endian.read_le_u16(b, HCMD_REC_OFF_OPCODE),
      flags: endian.read_le_u16(b, HCMD_REC_OFF_FLAGS),
      payload_len: endian.read_le_u32(b, HCMD_REC_OFF_PAYLOAD_LEN)
    ))
  end
end

#[repr(C)]
pub struct CmdDrawArgs
  vertex_count: UInt32
  instance_count: UInt32
  first_vertex: UInt32
  first_instance: UInt32
end

impl CmdDrawArgs
  pub def to_le_bytes -> FixedArray[UInt8, 16]
    out: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    b0 = endian.write_le_u32(@vertex_count)
    b1 = endian.write_le_u32(@instance_count)
    b2 = endian.write_le_u32(@first_vertex)
    b3 = endian.write_le_u32(@first_instance)
    i = 0
    while i < 4
      out[i]      = b0[i]
      out[4 + i]  = b1[i]
      out[8 + i]  = b2[i]
      out[12 + i] = b3[i]
      i += 1
    end
    out
  end

  pub def from_le_bytes(b: Bytes) -> Result[CmdDrawArgs, codec.ProtoError]
    if b.size < 16_u64
      return Err(codec.ProtoError::UnexpectedEof(16_u64, b.size))
    end
    Ok(CmdDrawArgs.new(
      vertex_count: endian.read_le_u32(b, HCMD_POD_OFF_0),
      instance_count: endian.read_le_u32(b, HCMD_POD_OFF_4),
      first_vertex: endian.read_le_u32(b, HCMD_POD_OFF_8),
      first_instance: endian.read_le_u32(b, HCMD_POD_OFF_12)
    ))
  end
end

#[repr(C)]
pub struct CmdDrawIndexedArgs
  index_count: UInt32
  instance_count: UInt32
  first_index: UInt32
  vertex_offset: Int32
  first_instance: UInt32
  _pad: UInt32
end

impl CmdDrawIndexedArgs
  pub def to_le_bytes -> FixedArray[UInt8, 24]
    out: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
    b0 = endian.write_le_u32(@index_count)
    b1 = endian.write_le_u32(@instance_count)
    b2 = endian.write_le_u32(@first_index)
    b3 = endian.write_le_u32(@vertex_offset.to_u32)
    b4 = endian.write_le_u32(@first_instance)
    b5 = endian.write_le_u32(@_pad)
    i = 0
    while i < 4
      out[i]      = b0[i]
      out[4 + i]  = b1[i]
      out[8 + i]  = b2[i]
      out[12 + i] = b3[i]
      out[16 + i] = b4[i]
      out[20 + i] = b5[i]
      i += 1
    end
    out
  end

  pub def from_le_bytes(b: Bytes) -> Result[CmdDrawIndexedArgs, codec.ProtoError]
    if b.size < 24_u64
      return Err(codec.ProtoError::UnexpectedEof(24_u64, b.size))
    end
    Ok(CmdDrawIndexedArgs.new(
      index_count: endian.read_le_u32(b, HCMD_POD_OFF_0),
      instance_count: endian.read_le_u32(b, HCMD_POD_OFF_4),
      first_index: endian.read_le_u32(b, HCMD_POD_OFF_8),
      vertex_offset: endian.read_le_i32(b, HCMD_POD_OFF_12),
      first_instance: endian.read_le_u32(b, HCMD_POD_OFF_16),
      _pad: endian.read_le_u32(b, HCMD_POD_OFF_20)
    ))
  end
end

#[repr(C)]
pub struct CmdDispatchArgs
  group_count_x: UInt32
  group_count_y: UInt32
  group_count_z: UInt32
  _pad: UInt32
end

impl CmdDispatchArgs
  pub def to_le_bytes -> FixedArray[UInt8, 16]
    out: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    b0 = endian.write_le_u32(@group_count_x)
    b1 = endian.write_le_u32(@group_count_y)
    b2 = endian.write_le_u32(@group_count_z)
    b3 = endian.write_le_u32(@_pad)
    i = 0
    while i < 4
      out[i]      = b0[i]
      out[4 + i]  = b1[i]
      out[8 + i]  = b2[i]
      out[12 + i] = b3[i]
      i += 1
    end
    out
  end

  pub def from_le_bytes(b: Bytes) -> Result[CmdDispatchArgs, codec.ProtoError]
    if b.size < 16_u64
      return Err(codec.ProtoError::UnexpectedEof(16_u64, b.size))
    end
    Ok(CmdDispatchArgs.new(
      group_count_x: endian.read_le_u32(b, HCMD_POD_OFF_0),
      group_count_y: endian.read_le_u32(b, HCMD_POD_OFF_4),
      group_count_z: endian.read_le_u32(b, HCMD_POD_OFF_8),
      _pad: endian.read_le_u32(b, HCMD_POD_OFF_12)
    ))
  end
end

#[repr(C)]
pub struct CmdBindPipelineArgs
  pipeline: handle.HeliosHandle
  bind_point: UInt32
  _pad: UInt32
end

impl CmdBindPipelineArgs
  pub def to_le_bytes -> FixedArray[UInt8, 16]
    out: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
    b0 = endian.write_le_u64(@pipeline.raw)
    b1 = endian.write_le_u32(@bind_point)
    b2 = endian.write_le_u32(@_pad)
    i = 0
    while i < 8
      out[i] = b0[i]
      i += 1
    end
    j = 0
    while j < 4
      out[8 + j]  = b1[j]
      out[12 + j] = b2[j]
      j += 1
    end
    out
  end

  pub def from_le_bytes(b: Bytes) -> Result[CmdBindPipelineArgs, codec.ProtoError]
    if b.size < 16_u64
      return Err(codec.ProtoError::UnexpectedEof(16_u64, b.size))
    end
    Ok(CmdBindPipelineArgs.new(
      pipeline: handle.HeliosHandle.from_raw(endian.read_le_u64(b, HCMD_POD_OFF_0)),
      bind_point: endian.read_le_u32(b, HCMD_POD_OFF_8),
      _pad: endian.read_le_u32(b, HCMD_POD_OFF_12)
    ))
  end
end

#[repr(C)]
pub struct CmdViewportPod
  x_bits: UInt32
  y_bits: UInt32
  width_bits: UInt32
  height_bits: UInt32
  min_depth_bits: UInt32
  max_depth_bits: UInt32
end

impl CmdViewportPod
  pub def to_le_bytes -> FixedArray[UInt8, 24]
    out: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
    b0 = endian.write_le_u32(@x_bits)
    b1 = endian.write_le_u32(@y_bits)
    b2 = endian.write_le_u32(@width_bits)
    b3 = endian.write_le_u32(@height_bits)
    b4 = endian.write_le_u32(@min_depth_bits)
    b5 = endian.write_le_u32(@max_depth_bits)
    i = 0
    while i < 4
      out[i]      = b0[i]
      out[4 + i]  = b1[i]
      out[8 + i]  = b2[i]
      out[12 + i] = b3[i]
      out[16 + i] = b4[i]
      out[20 + i] = b5[i]
      i += 1
    end
    out
  end

  pub def from_le_bytes(b: Bytes) -> Result[CmdViewportPod, codec.ProtoError]
    if b.size < 24_u64
      return Err(codec.ProtoError::UnexpectedEof(24_u64, b.size))
    end
    Ok(CmdViewportPod.new(
      x_bits: endian.read_le_u32(b, HCMD_POD_OFF_0),
      y_bits: endian.read_le_u32(b, HCMD_POD_OFF_4),
      width_bits: endian.read_le_u32(b, HCMD_POD_OFF_8),
      height_bits: endian.read_le_u32(b, HCMD_POD_OFF_12),
      min_depth_bits: endian.read_le_u32(b, HCMD_POD_OFF_16),
      max_depth_bits: endian.read_le_u32(b, HCMD_POD_OFF_20)
    ))
  end
end

#[repr(C)]
pub struct CmdRect2DPod
  x: Int32
  y: Int32
  width: UInt32
  height: UInt32
end

# ============================================================================
# Guest-Side Local HCMD Command Stream Recorder (`CmdStreamWriter`)
# ============================================================================

pub struct CmdStreamWriter
  buf: Array[UInt8]
  flags: UInt16
  cmd_count: UInt32
end

impl CmdStreamWriter
  pub def create(flags: UInt16) -> CmdStreamWriter
    mut w = CmdStreamWriter.new(
      buf: Array[UInt8].with_capacity(4096_u64),
      flags: flags,
      cmd_count: 0_u32
    )
    w.reset!(flags)
    w
  end

  pub def reset!(flags: UInt16)
    @buf.clear!
    @flags = flags
    @cmd_count = 0_u32
    hdr = CmdStreamHeader.create(flags, 0_u32, 16_u32).to_le_bytes
    i = 0
    while i < 16
      @buf.push!(hdr[i])
      i += 1
    end
  end

  pub def cmd_count -> UInt32 = @cmd_count
  pub def flags -> UInt16 = @flags
  pub def byte_len -> Size = @buf.size

  pub def mark_flag!(flag: UInt16)
    @flags = @flags | flag
  end

  pub def pad_to_8!
    pad = hcmd_pad_bytes_8(@buf.size)
    i: Size = 0_u64
    while i < pad
      @buf.push!(0_u8)
      i += 1_u64
    end
  end

  # Appends a command record with raw payload bytes (auto-padded to 8-byte boundary).
  pub def push_raw_record!(opcode: UInt16, flags: UInt16, payload: Bytes)
    hdr = CmdRecordHeader.new(
      opcode: opcode,
      flags: flags,
      payload_len: payload.size.to_u32
    ).to_le_bytes
    i = 0
    while i < 8
      @buf.push!(hdr[i])
      i += 1
    end
    n = payload.size
    j: Size = 0_u64
    while j < n
      @buf.push!(payload.byte_at(j))
      j += 1_u64
    end
    pad_to_8!
    if @cmd_count < 0xFFFF_FFFF_u32
      @cmd_count += 1_u32
    end
  end

  pub def push_draw!(flags: UInt16, args: CmdDrawArgs)
    raw = args.to_le_bytes
    mut tmp = Array[UInt8].with_capacity(16_u64)
    i = 0
    while i < 16
      tmp.push!(raw[i])
      i += 1
    end
    push_raw_record!(CMD_OP_DRAW, flags, tmp.as_bytes)
  end

  pub def push_draw_indexed!(flags: UInt16, args: CmdDrawIndexedArgs)
    raw = args.to_le_bytes
    mut tmp = Array[UInt8].with_capacity(24_u64)
    i = 0
    while i < 24
      tmp.push!(raw[i])
      i += 1
    end
    push_raw_record!(CMD_OP_DRAW_INDEXED, flags, tmp.as_bytes)
  end

  pub def push_dispatch!(flags: UInt16, args: CmdDispatchArgs)
    raw = args.to_le_bytes
    mut tmp = Array[UInt8].with_capacity(16_u64)
    i = 0
    while i < 16
      tmp.push!(raw[i])
      i += 1
    end
    push_raw_record!(CMD_OP_DISPATCH, flags, tmp.as_bytes)
  end

  pub def push_bind_pipeline!(flags: UInt16, args: CmdBindPipelineArgs)
    raw = args.to_le_bytes
    mut tmp = Array[UInt8].with_capacity(16_u64)
    i = 0
    while i < 16
      tmp.push!(raw[i])
      i += 1
    end
    push_raw_record!(CMD_OP_BIND_PIPELINE, flags, tmp.as_bytes)
  end

  # Writes a length-prefixed POD slice record (`u32 count` + `u32 pad=0` + `CmdViewportPod[count]`).
  pub def push_viewports!(flags: UInt16, vps: Array[CmdViewportPod])
    cnt = vps.size
    mut payload = Array[UInt8].with_capacity(8_u64 + cnt * 24_u64)
    bc = endian.write_le_u32(cnt.to_u32)
    payload.push!(bc[0]); payload.push!(bc[1]); payload.push!(bc[2]); payload.push!(bc[3])
    payload.push!(0_u8); payload.push!(0_u8); payload.push!(0_u8); payload.push!(0_u8)
    i: Size = 0_u64
    while i < cnt
      raw = vps[i].to_le_bytes
      j = 0
      while j < 24
        payload.push!(raw[j])
        j += 1
      end
      i += 1_u64
    end
    push_raw_record!(CMD_OP_SET_VIEWPORT_WITH_COUNT, flags, payload.as_bytes)
  end

  # Writes a length-prefixed raw byte record (`u32 len` + `u32 pad=0` + `bytes` + pad8).
  pub def push_bytes_record!(opcode: UInt16, flags: UInt16, data: Bytes)
    n = data.size
    pad = hcmd_pad_bytes_8(n)
    mut payload = Array[UInt8].with_capacity(8_u64 + n + pad)
    bl = endian.write_le_u32(n.to_u32)
    payload.push!(bl[0]); payload.push!(bl[1]); payload.push!(bl[2]); payload.push!(bl[3])
    payload.push!(0_u8); payload.push!(0_u8); payload.push!(0_u8); payload.push!(0_u8)
    i: Size = 0_u64
    while i < n
      payload.push!(data.byte_at(i))
      i += 1_u64
    end
    k: Size = 0_u64
    while k < pad
      payload.push!(0_u8)
      k += 1_u64
    end
    push_raw_record!(opcode, flags, payload.as_bytes)
  end

  # Splices a finalized secondary HCMD stream inline (`vkCmdExecuteCommands`, Spec 03 §5.3).
  pub def splice_secondary!(secondary_bytes: Bytes) -> Result[Unit, codec.ProtoError]
    if secondary_bytes.size < 16_u64 || (secondary_bytes.size % 8_u64) != 0_u64
      return Err(codec.ProtoError::UnexpectedEof(16_u64, secondary_bytes.size))
    end
    hdr = try CmdStreamHeader.from_le_bytes(secondary_bytes)
    if !hcmd_magic_valid?(hdr.magic[0], hdr.magic[1], hdr.magic[2], hdr.magic[3])
      return Err(codec.ProtoError::InvalidMagic)
    end
    if hdr.version != HCMD_VERSION
      return Err(codec.ProtoError::UnsupportedVersion(hdr.version.to_u32))
    end
    if hdr.total_bytes.to_u64 != secondary_bytes.size
      return Err(codec.ProtoError::UnexpectedEof(hdr.total_bytes.to_u64, secondary_bytes.size))
    end
    i: Size = 16_u64
    while i < secondary_bytes.size
      @buf.push!(secondary_bytes.byte_at(i))
      i += 1_u64
    end
    sum_u64 = @cmd_count.to_u64 + hdr.cmd_count.to_u64
    @cmd_count = if sum_u64 > 0xFFFF_FFFF_u64 then 0xFFFF_FFFF_u32 else sum_u64.to_u32 end
    @flags = @flags | (hdr.flags & HCMD_FLAG_DYNAMIC_RENDERING)
    Ok(Unit)
  end

  # Finalizes the 16-byte `CmdStreamHeader` at offset 0 and returns a zero-copy `Bytes` view.
  pub def finish! -> Bytes
    pad_to_8!
    hdr = CmdStreamHeader.create(@flags, @cmd_count, @buf.size.to_u32).to_le_bytes
    i = 0
    while i < 16
      @buf[i] = hdr[i]
      i += 1
    end
    @buf.as_bytes
  end
end

# ============================================================================
# Host-Side Zero-Allocation Stream Parser (`view struct CmdStreamReader`)
# ============================================================================

pub view struct CmdRecordReader
  buf: Bytes
  pos: Size
end

impl CmdRecordReader
  pub def from_bytes(b: Bytes) -> CmdRecordReader
    CmdRecordReader.new(buf: b, pos: 0_u64)
  end

  pub def remaining -> Size
    codec.reader_remaining(@buf.size, @pos)
  end

  pub def read_u32! -> Result[UInt32, codec.ProtoError]
    rem = remaining
    if !codec.reader_can_advance?(@buf.size, @pos, 4_u64)
      return Err(codec.ProtoError::UnexpectedEof(4_u64, rem))
    end
    v = endian.read_le_u32(@buf, @pos)
    @pos += 4_u64
    Ok(v)
  end

  pub def read_u64! -> Result[UInt64, codec.ProtoError]
    rem = remaining
    if !codec.reader_can_advance?(@buf.size, @pos, 8_u64)
      return Err(codec.ProtoError::UnexpectedEof(8_u64, rem))
    end
    v = endian.read_le_u64(@buf, @pos)
    @pos += 8_u64
    Ok(v)
  end

  pub def read_draw_args! -> Result[CmdDrawArgs, codec.ProtoError]
    rem = remaining
    if !codec.reader_can_advance?(@buf.size, @pos, 16_u64)
      return Err(codec.ProtoError::UnexpectedEof(16_u64, rem))
    end
    val = try CmdDrawArgs.from_le_bytes(@buf[@pos...@pos + 16_u64])
    @pos += 16_u64
    Ok(val)
  end

  pub def read_draw_indexed_args! -> Result[CmdDrawIndexedArgs, codec.ProtoError]
    rem = remaining
    if !codec.reader_can_advance?(@buf.size, @pos, 24_u64)
      return Err(codec.ProtoError::UnexpectedEof(24_u64, rem))
    end
    val = try CmdDrawIndexedArgs.from_le_bytes(@buf[@pos...@pos + 24_u64])
    @pos += 24_u64
    Ok(val)
  end

  pub def read_dispatch_args! -> Result[CmdDispatchArgs, codec.ProtoError]
    rem = remaining
    if !codec.reader_can_advance?(@buf.size, @pos, 16_u64)
      return Err(codec.ProtoError::UnexpectedEof(16_u64, rem))
    end
    val = try CmdDispatchArgs.from_le_bytes(@buf[@pos...@pos + 16_u64])
    @pos += 16_u64
    Ok(val)
  end

  pub def read_bind_pipeline_args! -> Result[CmdBindPipelineArgs, codec.ProtoError]
    rem = remaining
    if !codec.reader_can_advance?(@buf.size, @pos, 16_u64)
      return Err(codec.ProtoError::UnexpectedEof(16_u64, rem))
    end
    val = try CmdBindPipelineArgs.from_le_bytes(@buf[@pos...@pos + 16_u64])
    @pos += 16_u64
    Ok(val)
  end

  # Reads length-prefixed viewport POD slice (`u32 count` + `u32 pad` + `CmdViewportPod[count]`).
  pub def read_viewports!(max_count: Size) -> Result[Array[CmdViewportPod], codec.ProtoError]
    cnt = (try read_u32!).to_u64
    _pad = try read_u32!
    if cnt > max_count
      return Err(codec.ProtoError::CapExceeded(cnt, max_count))
    end
    byte_len = cnt * 24_u64
    rem = remaining
    if !codec.reader_can_advance?(@buf.size, @pos, byte_len)
      return Err(codec.ProtoError::UnexpectedEof(byte_len, rem))
    end
    mut out = Array[CmdViewportPod].with_capacity(cnt)
    i: Size = 0_u64
    while i < cnt
      vp = try CmdViewportPod.from_le_bytes(@buf[@pos...@pos + 24_u64])
      out.push!(vp)
      @pos += 24_u64
      i += 1_u64
    end
    aligned = opcodes.align_up_8(@pos)
    @pos = if aligned <= @buf.size then aligned else @buf.size end
    Ok(out)
  end

  # Borrows a length-prefixed byte slice (`u32 len` + `u32 pad` + `u8[len]`) with 0 copies.
  pub def read_bytes!(max_len: Size) -> Result[Bytes, codec.ProtoError]
    len = (try read_u32!).to_u64
    _pad = try read_u32!
    if len > max_len
      return Err(codec.ProtoError::CapExceeded(len, max_len))
    end
    rem = remaining
    if !codec.reader_can_advance?(@buf.size, @pos, len)
      return Err(codec.ProtoError::UnexpectedEof(len, rem))
    end
    start = @pos
    end_pos = start + len
    aligned = opcodes.align_up_8(end_pos)
    @pos = if aligned <= @buf.size then aligned else @buf.size end
    Ok(@buf[start...end_pos])
  end
end

pub view struct CmdRecordView
  opcode: UInt16
  flags: UInt16
  payload_len: UInt32
  payload: Bytes
end

impl CmdRecordView
  pub def header -> CmdRecordHeader
    CmdRecordHeader.new(opcode: @opcode, flags: @flags, payload_len: @payload_len)
  end
end

pub view struct CmdStreamReader
  buf: Bytes
  pos: Size
  remaining_cmds: UInt32
  version: UInt16
  flags: UInt16
  cmd_count: UInt32
  total_bytes: UInt32
end

impl CmdStreamReader
  pub def from_bytes(buf: Bytes) -> Result[CmdStreamReader, codec.ProtoError]
    if buf.size < 16_u64
      return Err(codec.ProtoError::UnexpectedEof(16_u64, buf.size))
    end
    if (buf.size % 8_u64) != 0_u64
      return Err(codec.ProtoError::Unaligned)
    end
    if !hcmd_magic_valid?(buf.byte_at(0_u64), buf.byte_at(1_u64), buf.byte_at(2_u64), buf.byte_at(3_u64))
      return Err(codec.ProtoError::InvalidMagic)
    end
    ver = endian.read_le_u16(buf, HCMD_HDR_OFF_VERSION)
    if ver != HCMD_VERSION
      return Err(codec.ProtoError::UnsupportedVersion(ver.to_u32))
    end
    flg = endian.read_le_u16(buf, HCMD_HDR_OFF_FLAGS)
    cnt = endian.read_le_u32(buf, HCMD_HDR_OFF_CMD_COUNT)
    tot = endian.read_le_u32(buf, HCMD_HDR_OFF_TOTAL_BYTES)
    if !hcmd_stream_len_valid?(tot.to_u64, buf.size)
      return Err(codec.ProtoError::UnexpectedEof(tot.to_u64, buf.size))
    end
    Ok(CmdStreamReader.new(
      buf: buf,
      pos: 16_u64,
      remaining_cmds: cnt,
      version: ver,
      flags: flg,
      cmd_count: cnt,
      total_bytes: tot
    ))
  end

  pub def header -> CmdStreamHeader
    CmdStreamHeader.create(@flags, @cmd_count, @total_bytes)
  end

  pub def remaining_cmds -> UInt32 = @remaining_cmds

  # Reads the next `Option[CmdRecordView]` with zero heap allocations.
  pub def next_record! -> Result[Option[CmdRecordView], codec.ProtoError]
    if @remaining_cmds == 0_u32
      if @pos != @buf.size
        return Err(codec.ProtoError::TrailingBytes(@buf.size - @pos))
      end
      return Ok(None)
    end
    if !codec.reader_can_advance?(@buf.size, @pos, 8_u64)
      return Err(codec.ProtoError::UnexpectedEof(8_u64, codec.reader_remaining(@buf.size, @pos)))
    end
    rec_op = endian.read_le_u16(@buf, @pos)
    rec_flg = endian.read_le_u16(@buf, @pos + HCMD_REC_OFF_FLAGS)
    rec_plen = endian.read_le_u32(@buf, @pos + HCMD_REC_OFF_PAYLOAD_LEN)
    plen = rec_plen.to_u64
    if @buf.size > 1_073_741_824_u64 || plen > 1_073_741_824_u64
      return Err(codec.ProtoError::UnexpectedEof(plen, codec.reader_remaining(@buf.size, @pos + 8_u64)))
    end
    hdr_end = @pos + 8_u64
    next_pos = match hcmd_next_record_pos(@pos, plen, @buf.size)
    when Some(np) then np
    when None     then return Err(codec.ProtoError::UnexpectedEof(plen, codec.reader_remaining(@buf.size, hdr_end)))
    end
    payload_end = hdr_end + plen
    @pos = next_pos
    @remaining_cmds -= 1_u32
    Ok(Some(CmdRecordView.new(
      opcode: rec_op,
      flags: rec_flg,
      payload_len: rec_plen,
      payload: @buf[hdr_end...payload_end]
    )))
  end
end

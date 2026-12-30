# Helios OpenGL 4.6 WGL ICD — HCMD Command Recorder, COHERENT_SHM Ring & WDDM Present Bridge (`no_alloc`)
# Owns:    Fixed-buffer HCMD stream encoder (matches helios-proto cmd_stream.dm),
#          COHERENT_SHM staging/Push-UBO ring allocator, and WDDM 48B HeliosDmaPrivateData present bridge.
# Safety:  100% pure no_alloc; NEVER emits OP_WSI_PRESENT under WDDM!

module HeliosGlWire
no_alloc

import ogl_abi as oabi

# ============================================================================
# 1. Canonical Helios Wire & HCMD Constants (Matching helios-proto)
# ============================================================================

pub const HCMD_MAGIC_0: UInt8 = 0x48_u8  # 'H'
pub const HCMD_MAGIC_1: UInt8 = 0x43_u8  # 'C'
pub const HCMD_MAGIC_2: UInt8 = 0x4D_u8  # 'M'
pub const HCMD_MAGIC_3: UInt8 = 0x44_u8  # 'D'
pub const HCMD_VERSION: UInt16 = 1_u16
pub const HCMD_HEADER_SIZE: UInt64 = 16_u64
pub const HCMD_RECORD_HEADER_SIZE: UInt64 = 8_u64
pub const HCMD_FLAG_DYNAMIC_RENDERING: UInt16 = 2_u16

# HCMD opcodes (matching helios-proto/src/cmd_stream.dm)
pub const CMD_OP_DRAW: UInt16 = 0x0001_u16
pub const CMD_OP_DRAW_INDEXED: UInt16 = 0x0002_u16
pub const CMD_OP_DRAW_INDIRECT: UInt16 = 0x0003_u16
pub const CMD_OP_DRAW_INDEXED_INDIRECT: UInt16 = 0x0004_u16
pub const CMD_OP_DRAW_INDIRECT_COUNT: UInt16 = 0x0005_u16
pub const CMD_OP_DRAW_INDEXED_INDIRECT_COUNT: UInt16 = 0x0006_u16
pub const CMD_OP_DISPATCH: UInt16 = 0x0007_u16
pub const CMD_OP_DISPATCH_INDIRECT: UInt16 = 0x0008_u16
pub const CMD_OP_BIND_PIPELINE: UInt16 = 0x0010_u16
pub const CMD_OP_BIND_DESCRIPTOR_SETS: UInt16 = 0x0011_u16
pub const CMD_OP_PUSH_CONSTANTS: UInt16 = 0x0012_u16
pub const CMD_OP_BIND_VERTEX_BUFFERS: UInt16 = 0x0014_u16
pub const CMD_OP_BIND_INDEX_BUFFER: UInt16 = 0x0016_u16
pub const CMD_OP_PIPELINE_BARRIER2: UInt16 = 0x0020_u16
pub const CMD_OP_BEGIN_RENDERING: UInt16 = 0x0024_u16
pub const CMD_OP_END_RENDERING: UInt16 = 0x0025_u16
pub const CMD_OP_CLEAR_ATTACHMENTS: UInt16 = 0x0029_u16
pub const CMD_OP_COPY_BUFFER2: UInt16 = 0x0030_u16
pub const CMD_OP_COPY_IMAGE2: UInt16 = 0x0031_u16
pub const CMD_OP_COPY_BUFFER_TO_IMAGE2: UInt16 = 0x0032_u16
pub const CMD_OP_COPY_IMAGE_TO_BUFFER2: UInt16 = 0x0033_u16
pub const CMD_OP_BLIT_IMAGE2: UInt16 = 0x0034_u16
pub const CMD_OP_FILL_BUFFER: UInt16 = 0x0036_u16
pub const CMD_OP_SET_VIEWPORT_WITH_COUNT: UInt16 = 0x003A_u16
pub const CMD_OP_SET_SCISSOR_WITH_COUNT: UInt16 = 0x003B_u16
pub const CMD_OP_SET_CULL_FRONT_TOPOLOGY: UInt16 = 0x0041_u16
pub const CMD_OP_SET_DEPTH_STENCIL_ENABLE_OPS: UInt16 = 0x0042_u16
pub const CMD_OP_BEGIN_END_QUERY: UInt16 = 0x0045_u16
pub const CMD_OP_BIND_TRANSFORM_FEEDBACK_BUFFERS: UInt16 = 0x004A_u16
pub const CMD_OP_BEGIN_TRANSFORM_FEEDBACK: UInt16 = 0x004B_u16
pub const CMD_OP_END_TRANSFORM_FEEDBACK: UInt16 = 0x004C_u16
pub const CMD_OP_SET_PROVOKING_VERTEX_MODE: UInt16 = 0x005C_u16
pub const CMD_OP_SET_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE: UInt16 = 0x0063_u16
pub const CMD_OP_SET_LINE_STIPPLE: UInt16 = 0x0064_u16
pub const CMD_OP_SET_LINE_STIPPLE_ENABLE: UInt16 = 0x0065_u16

# Shared surface / sync / CAS wire opcodes (RFC-0003 §1.2)
pub const OP_VK_EXPORT_SHARED_SURFACE: UInt16 = 0x0160_u16
pub const OP_VK_IMPORT_SHARED_SURFACE: UInt16 = 0x0161_u16
pub const OP_VK_SYNC_SHARED_SURFACE: UInt16 = 0x0162_u16
pub const OP_VK_EXPORT_SHARED_SYNC: UInt16 = 0x0163_u16
pub const OP_VK_IMPORT_SHARED_SYNC: UInt16 = 0x0164_u16
pub const OP_VK_CREATE_SHADER_MODULE_BY_HASH: UInt16 = 0x0181_u16
pub const OP_WSI_PRESENT_FORBIDDEN: UInt16 = 0x0804_u16

pub const GL_HCMD_BUF_CAP: UInt64 = 1024_u64
pub const GL_STREAM_RING_CAP: UInt64 = 4194304_u64 # 4 MiB default COHERENT_SHM sub-ring

# ============================================================================
# 2. Formally Verified HCMD Alignment, Ring Wrap & WDDM Present Guard
# ============================================================================

pub verified total def gl_align_up_8(n: UInt64) -> res: UInt64
  requires n <= 16777216_u64
  ensures  res >= n
  ensures  res - n < 8_u64
  ensures  (res % 8_u64) == 0_u64

  ((n + 7_u64) / 8_u64) * 8_u64
end

pub verified total def gl_align_up_256(n: UInt64) -> res: UInt64
  requires n <= 16777216_u64
  ensures  res >= n
  ensures  res - n < 256_u64
  ensures  (res % 256_u64) == 0_u64

  ((n + 255_u64) / 256_u64) * 256_u64
end

# Proves a record write of `payload_bytes` fits inside `cap` with 8B header and 8B alignment.
pub verified total def gl_hcmd_record_fits?(
  cursor: UInt64,
  payload_bytes: UInt64,
  cap: UInt64
) -> res: Bool
  requires cursor <= cap && cap <= 16777216_u64
  requires payload_bytes <= 65536_u64
  ensures  res == (gl_align_up_8(8_u64 + payload_bytes) <= cap - cursor)

  rec_sz = gl_align_up_8(HCMD_RECORD_HEADER_SIZE + payload_bytes)
  rec_sz <= cap - cursor
end

# Proves COHERENT_SHM ring suballocator wrap-around stays strictly within [0, ring_cap).
pub verified total def gl_ring_alloc_offset(
  head: UInt64,
  alloc_bytes: UInt64,
  ring_cap: UInt64
) -> res: UInt64
  requires ring_cap >= 4096_u64 && ring_cap <= 67108864_u64
  requires head <= ring_cap
  requires alloc_bytes > 0_u64 && alloc_bytes <= ring_cap
  ensures  res + alloc_bytes <= ring_cap

  if alloc_bytes <= ring_cap - head
    head
  else
    0_u64
  end
end

# Proves WDDM OpenGL ICD presentation NEVER emits OP_WSI_PRESENT (0x0804).
pub verified total def gl_wddm_present_opcode_allowed?(wire_opcode: UInt16) -> res: Bool
  ensures (wire_opcode == 0x0804_u16 ==> res == false)
  ensures (wire_opcode == 0x0162_u16 ==> res == true)

  wire_opcode != OP_WSI_PRESENT_FORBIDDEN
end

# ============================================================================
# 3. Fixed-Capacity no_alloc HCMD Stream Buffer & COHERENT_SHM Stream Ring
# ============================================================================

pub struct GlHcmdBuffer
  data: FixedArray[UInt8, 1024]
  cursor: UInt64
  record_count: UInt32
  flush_count: UInt32
  overflowed: Bool
end

impl GlHcmdBuffer
  pub def init -> GlHcmdBuffer
    mut buf = GlHcmdBuffer.new(
      data: FixedArray.filled(0_u8),
      cursor: HCMD_HEADER_SIZE,
      record_count: 0_u32,
      flush_count: 0_u32,
      overflowed: false
    )
    buf.write_header!
    buf
  end

  pub def write_header!
    @data[0] = HCMD_MAGIC_0
    @data[1] = HCMD_MAGIC_1
    @data[2] = HCMD_MAGIC_2
    @data[3] = HCMD_MAGIC_3
    @data[4] = (HCMD_VERSION & 0xFF_u16).to_u8
    @data[5] = ((HCMD_VERSION >> 8_u16) & 0xFF_u16).to_u8
    @data[6] = (HCMD_FLAG_DYNAMIC_RENDERING & 0xFF_u16).to_u8
    @data[7] = ((HCMD_FLAG_DYNAMIC_RENDERING >> 8_u16) & 0xFF_u16).to_u8
    write_u32_at!(8_u64, @cursor.to_u32)
    write_u32_at!(12_u64, @record_count)
  end

  pub def reset!
    @cursor = HCMD_HEADER_SIZE
    @record_count = 0_u32
    @overflowed = false
    write_header!
  end

  pub def mark_flushed!
    @flush_count += 1_u32
    reset!
  end

  pub def write_u16_at!(off: UInt64, v: UInt16)
    return if off + 2_u64 > GL_HCMD_BUF_CAP
    i = off.to_i64
    @data[i] = (v & 0xFF_u16).to_u8
    @data[i + 1] = ((v >> 8_u16) & 0xFF_u16).to_u8
  end

  pub def write_u32_at!(off: UInt64, v: UInt32)
    return if off + 4_u64 > GL_HCMD_BUF_CAP
    i = off.to_i64
    @data[i] = (v & 0xFF_u32).to_u8
    @data[i + 1] = ((v >> 8_u32) & 0xFF_u32).to_u8
    @data[i + 2] = ((v >> 16_u32) & 0xFF_u32).to_u8
    @data[i + 3] = ((v >> 24_u32) & 0xFF_u32).to_u8
  end

  pub def write_u64_at!(off: UInt64, v: UInt64)
    write_u32_at!(off, (v & 0xFFFFFFFF_u64).to_u32)
    write_u32_at!(off + 4_u64, ((v >> 32_u64) & 0xFFFFFFFF_u64).to_u32)
  end

  # Appends an 8B-aligned HCMD record carrying up to 4 u32 words (16B payload).
  pub def push_rec4!(op: UInt16, a: UInt32, b: UInt32, c: UInt32, d: UInt32) -> Bool
    rec_sz: UInt64 = 24_u64 # 8B header + 16B payload
    if @cursor > GL_HCMD_BUF_CAP || rec_sz > GL_HCMD_BUF_CAP - @cursor
      @overflowed = true
      return false
    end
    base = @cursor
    write_u16_at!(base, op)
    write_u16_at!(base + 2_u64, 0_u16)
    write_u32_at!(base + 4_u64, 16_u32)
    write_u32_at!(base + 8_u64, a)
    write_u32_at!(base + 12_u64, b)
    write_u32_at!(base + 16_u64, c)
    write_u32_at!(base + 20_u64, d)
    @cursor = base + rec_sz
    @record_count += 1_u32
    write_u32_at!(8_u64, @cursor.to_u32)
    write_u32_at!(12_u64, @record_count)
    true
  end

  # Appends an 8B-aligned HCMD record carrying two u64 words (16B payload).
  pub def push_rec_u64x2!(op: UInt16, x: UInt64, y: UInt64) -> Bool
    rec_sz: UInt64 = 24_u64
    if @cursor > GL_HCMD_BUF_CAP || rec_sz > GL_HCMD_BUF_CAP - @cursor
      @overflowed = true
      return false
    end
    base = @cursor
    write_u16_at!(base, op)
    write_u16_at!(base + 2_u64, 0_u16)
    write_u32_at!(base + 4_u64, 16_u32)
    write_u64_at!(base + 8_u64, x)
    write_u64_at!(base + 16_u64, y)
    @cursor = base + rec_sz
    @record_count += 1_u32
    write_u32_at!(8_u64, @cursor.to_u32)
    write_u32_at!(12_u64, @record_count)
    true
  end

  pub def header_valid? -> Bool
    @data[0] == HCMD_MAGIC_0 &&
    @data[1] == HCMD_MAGIC_1 &&
    @data[2] == HCMD_MAGIC_2 &&
    @data[3] == HCMD_MAGIC_3 &&
    @cursor >= HCMD_HEADER_SIZE &&
    (@cursor % 8_u64) == 0_u64
  end
end

# COHERENT_SHM lock-free dynamic staging / Push-UBO sub-ring tracker
pub struct GlStreamRing
  capacity: UInt64
  head: UInt64
  epoch: UInt64
  total_bytes_written: UInt64
end

impl GlStreamRing
  pub def init(cap: UInt64) -> GlStreamRing
    eff_cap = if cap < 4096_u64 then 4096_u64 elsif cap > 67108864_u64 then 67108864_u64 else cap end
    GlStreamRing.new(capacity: eff_cap, head: 0_u64, epoch: 1_u64, total_bytes_written: 0_u64)
  end

  pub def alloc_aligned_256!(bytes: UInt64) -> UInt64
    return 0_u64 if bytes == 0_u64 || bytes > 16777216_u64
    aligned = gl_align_up_256(bytes)
    return 0_u64 if aligned > @capacity
    off = gl_ring_alloc_offset(@head, aligned, @capacity)
    if off == 0_u64 && @head > 0_u64
      @epoch += 1_u64
    end
    @head = off + aligned
    @total_bytes_written += aligned
    off
  end
end

# Builds a WDDM D3DKMTPresent / DrvPresentBuffers sync descriptor (NEVER OP_WSI_PRESENT).
pub def build_wddm_present_info(
  surface_handle: UInt32,
  sync_handle: UInt32,
  width: Int32,
  height: Int32,
  swap_interval: Int32,
  allow_tearing: Bool,
  host_sem_id: UInt64,
  target_val: UInt64,
  global_surf_id: UInt64,
  sync_slot: UInt32,
  context_id: UInt32
) -> oabi.DrvPresentBuffersInfo
  dma_flags: UInt32 = oabi.DMA_FLAG_WAIT_SEM | oabi.DMA_FLAG_SIGNAL_SLOT |
    if swap_interval == 0_i32 || (swap_interval < 0_i32 && allow_tearing)
      oabi.DMA_FLAG_FLIP_IMMEDIATE
    else
      oabi.DMA_FLAG_VSYNC
    end
  tok = oabi.make_wddm_dma_token(
    oabi.DMA_OP_PRESENT_PRIMARY,
    dma_flags,
    host_sem_id,
    target_val,
    global_surf_id,
    sync_slot,
    context_id
  )
  oabi.DrvPresentBuffersInfo.new(
    cb_size: 80_u32,
    h_surface: surface_handle,
    h_sync: sync_handle,
    present_flags: dma_flags,
    rect: oabi.WinRect.new(left: 0_i32, top: 0_i32, right: width, bottom: height),
    dma_token: tok
  )
end

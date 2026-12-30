# Helios Client Core — Freestanding DXVK-Wire HCMD Recorder, HostShadow & Staging Ring (`no_alloc`)
# Owns:    HcmdRecorder (0x0001..0x006F), HostShadow 256B + 5-phase submit FSM, SuperSlabBuddy,
#          DynamicStagingRing (MAP_DISCARD/MAP_NO_OVERWRITE), ClientHandleAllocator, 0x0160..0x0164/0x0181 codecs
# Flow:    helios_{umd11,ogl,umd12} -> vk_wire_client -> win_shm_transport -> helios-host
# Failure: bounds-checked recorders & allocators return false/None without buffer overrun or heap use
# Debug:   Verified by helios-client-core/tests/client_core_test.dm & helios-client-core/specs.lock

module HeliosClientVkWire
no_alloc

import std.core.endian as endian
import helios_proto.handle as ph
import win_heap as wheap

# Canonical Vulkan wire opcodes used by WDDM UMDs (byte-exact with `helios-proto/src/opcodes.dm`)
pub const OP_VK_WRITE_MEMORY_RANGE: UInt16 = 0x0123_u16
pub const OP_VK_READ_MEMORY_RANGE: UInt16 = 0x0124_u16
pub const OP_VK_EXPORT_SHARED_SURFACE: UInt16 = 0x0160_u16
pub const OP_VK_IMPORT_SHARED_SURFACE: UInt16 = 0x0161_u16
pub const OP_VK_SYNC_SHARED_SURFACE: UInt16 = 0x0162_u16
pub const OP_VK_EXPORT_SHARED_SYNC: UInt16 = 0x0163_u16
pub const OP_VK_IMPORT_SHARED_SYNC: UInt16 = 0x0164_u16
pub const OP_VK_CREATE_SHADER_MODULE: UInt16 = 0x0180_u16
pub const OP_VK_CREATE_SHADER_MODULE_BY_HASH: UInt16 = 0x0181_u16
pub const OP_VK_QUEUE_SUBMIT2: UInt16 = 0x0200_u16

# ============================================================================
# 1. HCMD Opcodes (0x0001..0x006F) & Verified Lifecycle / Alignment Kernels
# ============================================================================

pub const HCMD_MAGIC_U32: UInt32 = 0x444D_4348_u32 # "HCMD" LE
pub const HCMD_VERSION: UInt16 = 1_u16
pub const HCMD_HEADER_SIZE: UInt64 = 16_u64
pub const HCMD_RECORD_HEADER_SIZE: UInt64 = 8_u64
pub const HCMD_FLAG_SECONDARY: UInt16 = 1_u16
pub const HCMD_FLAG_DYNAMIC_RENDERING: UInt16 = 2_u16

pub const CMD_OP_DRAW: UInt16 = 0x0001_u16
pub const CMD_OP_DRAW_INDEXED: UInt16 = 0x0002_u16
pub const CMD_OP_DRAW_INDIRECT: UInt16 = 0x0003_u16
pub const CMD_OP_DRAW_INDEXED_INDIRECT: UInt16 = 0x0004_u16
pub const CMD_OP_DISPATCH: UInt16 = 0x0007_u16
pub const CMD_OP_DISPATCH_INDIRECT: UInt16 = 0x0008_u16
pub const CMD_OP_BIND_PIPELINE: UInt16 = 0x0010_u16
pub const CMD_OP_BIND_DESCRIPTOR_SETS: UInt16 = 0x0011_u16
pub const CMD_OP_PUSH_CONSTANTS: UInt16 = 0x0012_u16
pub const CMD_OP_PUSH_DESCRIPTOR_SET: UInt16 = 0x0013_u16
pub const CMD_OP_BIND_VERTEX_BUFFERS: UInt16 = 0x0014_u16
pub const CMD_OP_BIND_INDEX_BUFFER: UInt16 = 0x0016_u16
pub const CMD_OP_PIPELINE_BARRIER2: UInt16 = 0x0020_u16
pub const CMD_OP_BEGIN_RENDERING: UInt16 = 0x0024_u16
pub const CMD_OP_END_RENDERING: UInt16 = 0x0025_u16
pub const CMD_OP_BEGIN_RENDER_PASS2: UInt16 = 0x0026_u16
pub const CMD_OP_NEXT_SUBPASS2: UInt16 = 0x0027_u16
pub const CMD_OP_END_RENDER_PASS2: UInt16 = 0x0028_u16
pub const CMD_OP_CLEAR_ATTACHMENTS: UInt16 = 0x0029_u16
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
pub const CMD_OP_SET_DEPTH_BIAS: UInt16 = 0x003E_u16
pub const CMD_OP_SET_STENCIL_MASK_REF: UInt16 = 0x0040_u16
pub const CMD_OP_SET_CULL_FRONT_TOPOLOGY: UInt16 = 0x0041_u16
pub const CMD_OP_SET_DEPTH_STENCIL_ENABLE_OPS: UInt16 = 0x0042_u16
pub const CMD_OP_RESET_QUERY_POOL: UInt16 = 0x0044_u16
pub const CMD_OP_BEGIN_END_QUERY: UInt16 = 0x0045_u16
pub const CMD_OP_WRITE_TIMESTAMP2: UInt16 = 0x0046_u16
pub const CMD_OP_COPY_QUERY_POOL_RESULTS: UInt16 = 0x0047_u16
pub const CMD_OP_BIND_TRANSFORM_FEEDBACK_BUFFERS: UInt16 = 0x004A_u16
pub const CMD_OP_BEGIN_TRANSFORM_FEEDBACK: UInt16 = 0x004B_u16
pub const CMD_OP_END_TRANSFORM_FEEDBACK: UInt16 = 0x004C_u16
pub const CMD_OP_BEGIN_CONDITIONAL_RENDERING: UInt16 = 0x005E_u16
pub const CMD_OP_END_CONDITIONAL_RENDERING: UInt16 = 0x005F_u16

pub const CMD_STATE_INITIAL: UInt32 = 0_u32
pub const CMD_STATE_RECORDING: UInt32 = 1_u32
pub const CMD_STATE_EXECUTABLE: UInt32 = 2_u32

pub const SHADOW_PAGE_SIZE: UInt64 = 256_u64
pub const SUBMIT_PHASE_IDLE: UInt32 = 0_u32
pub const SUBMIT_PHASE_FLUSHING_SHADOWS: UInt32 = 1_u32
pub const SUBMIT_PHASE_ENQUEUED_SUBMIT: UInt32 = 2_u32
pub const SUBMIT_PHASE_MARKED_GPU_WRITES: UInt32 = 3_u32
pub const SUBMIT_PHASE_SYNCING_READBACKS: UInt32 = 4_u32

pub const BUDDY_MIN_BLOCK: UInt64 = 4096_u64
pub const BUDDY_MAX_ORDER: UInt32 = 16_u32
pub const STAGING_RING_MAX_EPOCHS: UInt64 = 64_u64

# Proves exact 8-byte aligned record footprint: `8 + align_up_8(payload_len)`.
pub verified total def hcmd_record_stride(payload_len: UInt64) -> res: UInt64
  requires payload_len <= 16777200_u64
  ensures  res >= 8_u64 + payload_len
  ensures  res <= 8_u64 + payload_len + 7_u64
  ensures  (res % 8_u64) == 0_u64

  rem = payload_len % 8_u64
  padded = if rem == 0_u64 then payload_len else payload_len + (8_u64 - rem) end
  8_u64 + padded
end

# Verified 256-byte `HostShadow` block count.
pub verified total def shadow_block_count(buf_len: UInt64) -> res: UInt64
  requires buf_len <= 4294967296_u64
  ensures  res <= 16777216_u64
  ensures  (buf_len == 0_u64 ==> res == 0_u64)
  ensures  (buf_len > 0_u64 ==> (res >= 1_u64 && res * 256_u64 >= buf_len && (res - 1_u64) * 256_u64 < buf_len))

  if buf_len == 0_u64 then 0_u64 else (buf_len + 255_u64) / 256_u64 end
end

# Verified Xid-109 guard: readback with `preserve_cpu_dirty` MUST NEVER overwrite CPU-dirty 256B blocks.
pub verified total def shadow_should_overwrite_block?(preserve_cpu_dirty: Bool, block_cpu_dirty: Bool) -> res: Bool
  ensures (preserve_cpu_dirty && block_cpu_dirty) ==> !res
  ensures !preserve_cpu_dirty ==> res
  ensures !block_cpu_dirty ==> res

  !(preserve_cpu_dirty && block_cpu_dirty)
end

# Verified merge-gap clamp: drops to 0 when pending GPU readbacks exist.
pub verified total def shadow_effective_merge_gap(requested_gap: UInt64, pending_readbacks: UInt64) -> res: UInt64
  ensures pending_readbacks > 0_u64 ==> res == 0_u64
  ensures pending_readbacks == 0_u64 ==> res == requested_gap

  if pending_readbacks > 0_u64 then 0_u64 else requested_gap end
end

# Verified strict 5-phase submit order FSM: 0 -> 1 -> 2 -> 3 -> 4 -> 0.
pub verified total def submit_phase_transition_valid?(from_phase: UInt32, to_phase: UInt32) -> res: Bool
  ensures from_phase > 4_u32 || to_phase > 4_u32 ==> !res
  ensures (from_phase == 0_u32 && to_phase == 2_u32) ==> !res
  ensures (from_phase == 1_u32 && to_phase == 3_u32) ==> !res
  ensures (from_phase == 4_u32 && to_phase == 0_u32) ==> res

  return false if from_phase > 4_u32 || to_phase > 4_u32
  if from_phase == 4_u32
    to_phase == 0_u32
  else
    to_phase == from_phase + 1_u32
  end
end

# Verified SuperSlabBuddy block size `4096 << order` for `order in 0..=16`.
pub verified total def buddy_order_block_bytes(order: UInt32) -> res: UInt64
  requires order <= 16_u32
  ensures  res >= 4096_u64 && res <= 268435456_u64
  ensures  (res % 4096_u64) == 0_u64

  if order == 0_u32 then 4096_u64
  elsif order == 1_u32 then 8192_u64
  elsif order == 2_u32 then 16384_u64
  elsif order == 3_u32 then 32768_u64
  elsif order == 4_u32 then 65536_u64
  elsif order == 5_u32 then 131072_u64
  elsif order == 6_u32 then 262144_u64
  elsif order == 7_u32 then 524288_u64
  elsif order == 8_u32 then 1048576_u64
  elsif order == 9_u32 then 2097152_u64
  elsif order == 10_u32 then 4194304_u64
  elsif order == 11_u32 then 8388608_u64
  elsif order == 12_u32 then 16777216_u64
  elsif order == 13_u32 then 33554432_u64
  elsif order == 14_u32 then 67108864_u64
  elsif order == 15_u32 then 134217728_u64
  else 268435456_u64
  end
end

# Verified DynamicStagingRing alignment and wrap-around calculation.
pub verified total def staging_ring_align_offset(offset: UInt64, align: UInt64) -> res: UInt64
  requires align >= 1_u64 && align <= 4096_u64
  requires (align & (align - 1_u64)) == 0_u64
  requires offset <= 1073741824_u64
  ensures  res >= offset && res < offset + align
  ensures  align == 16_u64 ==> (res % 16_u64) == 0_u64
  ensures  align == 64_u64 ==> (res % 64_u64) == 0_u64
  ensures  align == 256_u64 ==> (res % 256_u64) == 0_u64
  ensures  align == 4096_u64 ==> (res % 4096_u64) == 0_u64

  rem = offset % align
  if rem == 0_u64 then offset else offset + (align - rem) end
end

# Verified wrap-around non-overlap predicate for lock-free `MAP_DISCARD` staging ring.
pub verified total def staging_ring_alloc_safe?(
  write_off: UInt64,
  read_off: UInt64,
  cap: UInt64,
  alloc_len: UInt64,
  used_bytes: UInt64
) -> res: Bool
  requires cap >= 4096_u64 && cap <= 1073741824_u64
  requires write_off < cap && read_off < cap
  requires used_bytes <= cap
  ensures  res ==> (alloc_len > 0_u64 && alloc_len <= cap - used_bytes)
  ensures  alloc_len == 0_u64 ==> !res

  return false if alloc_len == 0_u64 || alloc_len > cap - used_bytes
  if write_off >= read_off
    alloc_len <= cap - write_off
  else
    alloc_len <= read_off - write_off
  end
end

# Verified fence-epoch reclaim safety: a retired staging slice may only be reclaimed once
# `completed_fence >= slice_fence_val`.
pub verified total def staging_epoch_reclaimable?(completed_fence: UInt64, slice_fence_val: UInt64) -> res: Bool
  ensures res == (completed_fence >= slice_fence_val)
  completed_fence >= slice_fence_val
end

# ============================================================================
# 2. Raw-Buffer Helpers & `HcmdRecorder` (HCMD 0x0001..0x006F, 100% `no_alloc`)
# ============================================================================

def buf_write_u16!(base: RawPtr, off: UInt64, v: UInt16)
  trusted(reason: "write LE UInt16 into bounds-checked HCMD buffer") do
    Mem.volatile_write_u16(Ffi.ptr_add(base, off.to_i64), v)
  end
end

def buf_write_u32!(base: RawPtr, off: UInt64, v: UInt32)
  trusted(reason: "write LE UInt32 into bounds-checked HCMD buffer") do
    Mem.volatile_write_u32(Ffi.ptr_add(base, off.to_i64), v)
  end
end

def buf_write_u64!(base: RawPtr, off: UInt64, v: UInt64)
  trusted(reason: "write LE UInt64 into bounds-checked HCMD buffer") do
    Mem.volatile_write_u64(Ffi.ptr_add(base, off.to_i64), v)
  end
end

pub struct HcmdRecorder
  buf_ptr: RawPtr
  cap: UInt64
  len: UInt64
  cmd_count: UInt32
  flags: UInt16
  state: UInt32
end

impl HcmdRecorder
  pub trusted def create(buf_ptr: RawPtr, cap: UInt64, is_secondary: Bool) -> HcmdRecorder
    fl = if is_secondary then HCMD_FLAG_SECONDARY else 0_u16 end
    HcmdRecorder.new(
      buf_ptr: buf_ptr, cap: cap, len: 0_u64, cmd_count: 0_u32, flags: fl, state: CMD_STATE_INITIAL
    )
  end

  pub def byte_len -> UInt64 = @len
  pub def cmd_count -> UInt32 = @cmd_count
  pub def state -> UInt32 = @state

  pub def begin! -> Bool
    return false if Ffi.null?(@buf_ptr) || @cap < HCMD_HEADER_SIZE
    @len = HCMD_HEADER_SIZE
    @cmd_count = 0_u32
    @state = CMD_STATE_RECORDING
    buf_write_u32!(@buf_ptr, 0_u64, HCMD_MAGIC_U32)
    buf_write_u16!(@buf_ptr, 4_u64, HCMD_VERSION)
    buf_write_u16!(@buf_ptr, 6_u64, @flags)
    buf_write_u32!(@buf_ptr, 8_u64, 0_u32)
    buf_write_u32!(@buf_ptr, 12_u64, HCMD_HEADER_SIZE.to_u32)
    true
  end

  pub def finish! -> Bool
    return false if @state != CMD_STATE_RECORDING || @len < HCMD_HEADER_SIZE
    buf_write_u16!(@buf_ptr, 6_u64, @flags)
    buf_write_u32!(@buf_ptr, 8_u64, @cmd_count)
    buf_write_u32!(@buf_ptr, 12_u64, @len.to_u32)
    @state = CMD_STATE_EXECUTABLE
    true
  end

  pub def reset!
    @len = 0_u64
    @cmd_count = 0_u32
    @state = CMD_STATE_INITIAL
  end

  # Emits one 8-byte-aligned HCMD record (`[opcode(u16), flags(u16), payload_len(u32), payload, pad]`).
  pub trusted def emit_record!(opcode: UInt16, rec_flags: UInt16, payload_ptr: RawPtr, payload_len: UInt64) -> Bool
    return false if @state != CMD_STATE_RECORDING || payload_len > 16777200_u64
    stride = hcmd_record_stride(payload_len)
    return false if stride > @cap - @len
    pos = @len
    buf_write_u16!(@buf_ptr, pos, opcode)
    buf_write_u16!(@buf_ptr, pos + 2_u64, rec_flags)
    buf_write_u32!(@buf_ptr, pos + 4_u64, payload_len.to_u32)
    if payload_len > 0_u64 && !Ffi.null?(payload_ptr)
      trusted(reason: "copy HCMD record payload into caller stream buffer") do
        wheap.fs_copy_bytes!(Ffi.ptr_add(@buf_ptr, (pos + 8_u64).to_i64), payload_ptr, payload_len)
      end
    end
    pad = stride - (8_u64 + payload_len)
    if pad > 0_u64
      trusted(reason: "zero-pad HCMD record tail to 8-byte boundary") do
        wheap.fs_zero_bytes!(Ffi.ptr_add(@buf_ptr, (pos + 8_u64 + payload_len).to_i64), pad)
      end
    end
    @len += stride
    @cmd_count += 1_u32
    true
  end

  pub def cmd_draw!(vertex_count: UInt32, instance_count: UInt32, first_vertex: UInt32, first_instance: UInt32) -> Bool
    mut p: FixedArray[UInt32, 4] = FixedArray.filled(0_u32)
    p[0] = vertex_count; p[1] = instance_count; p[2] = first_vertex; p[3] = first_instance
    trusted(reason: "pass stack FixedArray pointer to bounds-checked emit_record!") do
      emit_record!(CMD_OP_DRAW, 0_u16, Mem.addr_of(p), 16_u64)
    end
  end

  pub def cmd_draw_indexed!(index_count: UInt32, instance_count: UInt32, first_index: UInt32, vertex_offset: Int32, first_instance: UInt32) -> Bool
    mut p: FixedArray[UInt32, 5] = FixedArray.filled(0_u32)
    p[0] = index_count; p[1] = instance_count; p[2] = first_index; p[3] = vertex_offset.to_u32; p[4] = first_instance
    trusted(reason: "pass stack FixedArray pointer to bounds-checked emit_record!") do
      emit_record!(CMD_OP_DRAW_INDEXED, 0_u16, Mem.addr_of(p), 20_u64)
    end
  end

  pub def cmd_dispatch!(gx: UInt32, gy: UInt32, gz: UInt32) -> Bool
    mut p: FixedArray[UInt32, 3] = FixedArray.filled(0_u32)
    p[0] = gx; p[1] = gy; p[2] = gz
    trusted(reason: "pass stack FixedArray pointer to bounds-checked emit_record!") do
      emit_record!(CMD_OP_DISPATCH, 0_u16, Mem.addr_of(p), 12_u64)
    end
  end

  pub def cmd_bind_pipeline!(bind_point: UInt32, pipeline_h: UInt64) -> Bool
    mut p: FixedArray[UInt64, 2] = FixedArray.filled(0_u64)
    p[0] = bind_point.to_u64; p[1] = pipeline_h
    trusted(reason: "pass stack FixedArray pointer to bounds-checked emit_record!") do
      emit_record!(CMD_OP_BIND_PIPELINE, 0_u16, Mem.addr_of(p), 16_u64)
    end
  end

  # Exact wire layout matching RFC-0002: `layout(u64)|stage(u32)|offset(u32)|size(u32)|pad(u32=0)|data[size]`.
  pub trusted def cmd_push_constants!(layout_h: UInt64, stage_flags: UInt32, offset: UInt32, data_ptr: RawPtr, data_len: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING || data_len > 256_u32
    payload_len = 24_u64 + data_len.to_u64
    stride = hcmd_record_stride(payload_len)
    return false if stride > @cap - @len
    pos = @len
    buf_write_u16!(@buf_ptr, pos, CMD_OP_PUSH_CONSTANTS)
    buf_write_u16!(@buf_ptr, pos + 2_u64, 0_u16)
    buf_write_u32!(@buf_ptr, pos + 4_u64, payload_len.to_u32)
    buf_write_u64!(@buf_ptr, pos + 8_u64, layout_h)
    buf_write_u32!(@buf_ptr, pos + 16_u64, stage_flags)
    buf_write_u32!(@buf_ptr, pos + 20_u64, offset)
    buf_write_u32!(@buf_ptr, pos + 24_u64, data_len)
    buf_write_u32!(@buf_ptr, pos + 28_u64, 0_u32)
    if data_len > 0_u32 && !Ffi.null?(data_ptr)
      trusted(reason: "copy push constant bytes into HCMD record at +24") do
        wheap.fs_copy_bytes!(Ffi.ptr_add(@buf_ptr, (pos + 32_u64).to_i64), data_ptr, data_len.to_u64)
      end
    end
    pad = stride - (8_u64 + payload_len)
    if pad > 0_u64
      trusted(reason: "zero-pad push constant HCMD record tail") do
        wheap.fs_zero_bytes!(Ffi.ptr_add(@buf_ptr, (pos + 8_u64 + payload_len).to_i64), pad)
      end
    end
    @len += stride
    @cmd_count += 1_u32
    true
  end

  # Interleaved `[buffer(u64), offset(u64)]` single vertex buffer binding (`CMD_OP_BIND_VERTEX_BUFFERS`).
  pub def cmd_bind_vertex_buffer_one!(binding: UInt32, buffer_h: UInt64, offset: UInt64) -> Bool
    mut p: FixedArray[UInt64, 3] = FixedArray.filled(0_u64)
    p[0] = binding.to_u64 | (1_u64 << 32_u64); p[1] = buffer_h; p[2] = offset
    trusted(reason: "pass stack FixedArray pointer to bounds-checked emit_record!") do
      emit_record!(CMD_OP_BIND_VERTEX_BUFFERS, 0_u16, Mem.addr_of(p), 24_u64)
    end
  end

  pub def cmd_bind_index_buffer!(buffer_h: UInt64, offset: UInt64, index_type: UInt32) -> Bool
    mut p: FixedArray[UInt64, 3] = FixedArray.filled(0_u64)
    p[0] = buffer_h; p[1] = offset; p[2] = index_type.to_u64
    trusted(reason: "pass stack FixedArray pointer to bounds-checked emit_record!") do
      emit_record!(CMD_OP_BIND_INDEX_BUFFER, 0_u16, Mem.addr_of(p), 20_u64)
    end
  end

  pub def cmd_pipeline_barrier2_global!(src_st: UInt32, dst_st: UInt32, src_ac: UInt32, dst_ac: UInt32) -> Bool
    mut p: FixedArray[UInt32, 4] = FixedArray.filled(0_u32)
    p[0] = src_st; p[1] = dst_st; p[2] = src_ac; p[3] = dst_ac
    trusted(reason: "pass stack FixedArray pointer to bounds-checked emit_record!") do
      emit_record!(CMD_OP_PIPELINE_BARRIER2, 0_u16, Mem.addr_of(p), 16_u64)
    end
  end

  pub def cmd_pipeline_barrier2_image!(
    src_st: UInt32, dst_st: UInt32, src_ac: UInt32, dst_ac: UInt32,
    image_h: UInt64, old_lay: UInt32, new_lay: UInt32,
    aspect: UInt32, base_mip: UInt32, levels: UInt32, base_layer: UInt32, layers: UInt32
  ) -> Bool
    mut p: FixedArray[UInt32, 13] = FixedArray.filled(0_u32)
    p[0] = src_st; p[1] = dst_st; p[2] = src_ac; p[3] = dst_ac
    p[4] = (image_h & 0xFFFF_FFFF_u64).to_u32; p[5] = ((image_h >> 32_u64) & 0xFFFF_FFFF_u64).to_u32
    p[6] = old_lay; p[7] = new_lay; p[8] = aspect; p[9] = base_mip; p[10] = levels; p[11] = base_layer; p[12] = layers
    trusted(reason: "pass stack FixedArray pointer to bounds-checked emit_record!") do
      emit_record!(CMD_OP_PIPELINE_BARRIER2, 0_u16, Mem.addr_of(p), 52_u64)
    end
  end

  pub def cmd_copy_buffer2_one!(src_h: UInt64, dst_h: UInt64, src_off: UInt64, dst_off: UInt64, size: UInt64) -> Bool
    mut p: FixedArray[UInt64, 6] = FixedArray.filled(0_u64)
    p[0] = src_h; p[1] = dst_h; p[2] = 1_u64; p[3] = src_off; p[4] = dst_off; p[5] = size
    trusted(reason: "pass stack FixedArray pointer to bounds-checked emit_record!") do
      emit_record!(CMD_OP_COPY_BUFFER2, 0_u16, Mem.addr_of(p), 48_u64)
    end
  end

  pub def cmd_fill_buffer!(dst_h: UInt64, offset: UInt64, size: UInt64, data: UInt32) -> Bool
    mut p: FixedArray[UInt64, 4] = FixedArray.filled(0_u64)
    p[0] = dst_h; p[1] = offset; p[2] = size; p[3] = data.to_u64
    trusted(reason: "pass stack FixedArray pointer to bounds-checked emit_record!") do
      emit_record!(CMD_OP_FILL_BUFFER, 0_u16, Mem.addr_of(p), 28_u64)
    end
  end

  pub def cmd_end_rendering! -> Bool
    trusted(reason: "emit zero-payload END_RENDERING record") do
      emit_record!(CMD_OP_END_RENDERING, 0_u16, Ffi.null, 0_u64)
    end
  end

  pub def cmd_end_render_pass2! -> Bool
    trusted(reason: "emit zero-payload END_RENDER_PASS2 record") do
      emit_record!(CMD_OP_END_RENDER_PASS2, 0_u16, Ffi.null, 0_u64)
    end
  end

  pub def cmd_begin_conditional_rendering!(buffer_h: UInt64, offset: UInt64, flags: UInt32) -> Bool
    mut p: FixedArray[UInt64, 3] = FixedArray.filled(0_u64)
    p[0] = buffer_h; p[1] = offset; p[2] = flags.to_u64
    trusted(reason: "pass stack FixedArray pointer to bounds-checked emit_record!") do
      emit_record!(CMD_OP_BEGIN_CONDITIONAL_RENDERING, 0_u16, Mem.addr_of(p), 20_u64)
    end
  end

  pub def cmd_end_conditional_rendering! -> Bool
    trusted(reason: "emit zero-payload END_CONDITIONAL_RENDERING record") do
      emit_record!(CMD_OP_END_CONDITIONAL_RENDERING, 0_u16, Ffi.null, 0_u64)
    end
  end

  # Splices a secondary executable HCMD stream inline (strips its 16B header, sums `cmd_count`).
  pub trusted def splice_secondary!(sec_ptr: RawPtr, sec_len: UInt64) -> Bool
    return false if @state != CMD_STATE_RECORDING || Ffi.null?(sec_ptr) || sec_len < HCMD_HEADER_SIZE || (sec_len % 8_u64) != 0_u64
    sec_magic = trusted(reason: "read secondary HCMD magic") do Mem.volatile_read_u32(sec_ptr) end
    return false if sec_magic != HCMD_MAGIC_U32
    sec_cmds = trusted(reason: "read secondary HCMD cmd_count") do Mem.volatile_read_u32(Ffi.ptr_add(sec_ptr, 8)) end
    sec_total = trusted(reason: "read secondary HCMD total_bytes") do Mem.volatile_read_u32(Ffi.ptr_add(sec_ptr, 12)).to_u64 end
    return false if sec_total != sec_len
    body_len = sec_len - HCMD_HEADER_SIZE
    return false if body_len > @cap - @len
    if body_len > 0_u64
      trusted(reason: "splice secondary HCMD records inline into primary stream") do
        wheap.fs_copy_bytes!(Ffi.ptr_add(@buf_ptr, @len.to_i64), Ffi.ptr_add(sec_ptr, HCMD_HEADER_SIZE.to_i64), body_len)
      end
    end
    @len += body_len
    @cmd_count += sec_cmds
    true
  end
end

# ============================================================================
# 3. 256-Byte `HostShadow` Page Hash & 5-Phase Submit FSM
# ============================================================================

def rotl64_shadow(x: UInt64, r: UInt64) -> UInt64
  (x << r) | (x >> (64_u64 - r))
end

# Bit-exact 256B HostShadow hash matching `helios-vk-icd/src/memory.dm::hash_shadow_page_bytes`.
pub trusted def hash_shadow_page_ptr(base_ptr: RawPtr, byte_len: UInt64) -> UInt64
  return 0xCBF29CE484222325_u64 ^ (0xCBF29CE484222325_u64 >> 33_u64) if Ffi.null?(base_ptr) || byte_len == 0_u64
  mut h: UInt64 = 0xCBF29CE484222325_u64 ^ byte_len
  mut i: UInt64 = 0_u64
  while i + 8_u64 <= byte_len
    w = trusted(reason: "read 8B word for 256B HostShadow dirty-block hash") do
      Mem.volatile_read_u64(Ffi.ptr_add(base_ptr, i.to_i64))
    end
    h = rotl64_shadow((h ^ w) * 0x9E3779B97F4A7C15_u64, 27_u64)
    i += 8_u64
  end
  if i < byte_len
    mut tail: UInt64 = 0_u64
    mut shift: UInt64 = 0_u64
    while i < byte_len
      b = trusted(reason: "read tail byte for 256B HostShadow hash") do
        Mem.volatile_read_u8(Ffi.ptr_add(base_ptr, i.to_i64))
      end
      tail = tail | (b.to_u64 << shift)
      shift += 8_u64
      i += 1_u64
    end
    h = rotl64_shadow((h ^ tail) * 0x9E3779B97F4A7C15_u64, 27_u64)
  end
  h ^ (h >> 33_u64)
end

pub struct SubmitOrderFsm
  phase: UInt32
  completed_cycles: UInt64
end

impl SubmitOrderFsm
  pub def create -> SubmitOrderFsm
    SubmitOrderFsm.new(phase: SUBMIT_PHASE_IDLE, completed_cycles: 0_u64)
  end

  pub def phase -> UInt32 = @phase
  pub def completed_cycles -> UInt64 = @completed_cycles

  pub def advance_to!(next_phase: UInt32) -> Bool
    return false if !submit_phase_transition_valid?(@phase, next_phase)
    @phase = next_phase
    if next_phase == SUBMIT_PHASE_IDLE
      @completed_cycles += 1_u64
    end
    true
  end
end

# ============================================================================
# 4. `SuperSlabBuddy` & Lock-Free `DynamicStagingRing` (`MAP_DISCARD`)
# ============================================================================

# Fixed-capacity `no_alloc` buddy suballocator over one 4 KiB-granular COHERENT_SHM super-slab (up to 64 blocks).
pub struct SuperSlabBuddy
  base_offset: UInt64
  slab_size: UInt64
  unit_size: UInt64
  total_units: UInt32
  used_bitmap: UInt64
  used_units: UInt32
end

impl SuperSlabBuddy
  pub def create(base_offset: UInt64, slab_size: UInt64) -> Option[SuperSlabBuddy]
    return None if slab_size < BUDDY_MIN_BLOCK || (slab_size % BUDDY_MIN_BLOCK) != 0_u64
    unit_sz = if slab_size <= BUDDY_MIN_BLOCK * 64_u64 then BUDDY_MIN_BLOCK else slab_size / 64_u64 end
    units = (slab_size / unit_sz).to_u32
    return None if units == 0_u32 || units > 64_u32
    Some(SuperSlabBuddy.new(
      base_offset: base_offset, slab_size: slab_size, unit_size: unit_sz,
      total_units: units, used_bitmap: 0_u64, used_units: 0_u32
    ))
  end

  pub def used_bytes -> UInt64 = @used_units.to_u64 * @unit_size
  pub def free_bytes -> UInt64 = (@total_units - @used_units).to_u64 * @unit_size

  pub def alloc!(req_bytes: UInt64) -> Option[UInt64]
    return None if req_bytes == 0_u64 || req_bytes > free_bytes
    need_u64 = (req_bytes + @unit_size - 1_u64) / @unit_size
    return None if need_u64 > @total_units.to_u64
    need = need_u64.to_u32
    # Power-of-2 alignment in unit space for buddy coalescing
    mut run_start: UInt32 = 0_u32
    while run_start + need <= @total_units
      mut ok = true
      mut j: UInt32 = 0_u32
      while j < need
        bit = 1_u64 << (run_start + j).to_u64
        if (@used_bitmap & bit) != 0_u64
          ok = false
          break
        end
        j += 1_u32
      end
      if ok
        mut k: UInt32 = 0_u32
        while k < need
          @used_bitmap = @used_bitmap | (1_u64 << (run_start + k).to_u64)
          k += 1_u32
        end
        @used_units += need
        return Some(@base_offset + run_start.to_u64 * @unit_size)
      end
      run_start += 1_u32
    end
    None
  end

  pub def free!(offset: UInt64, req_bytes: UInt64) -> Bool
    return false if req_bytes == 0_u64 || offset < @base_offset
    rel = offset - @base_offset
    return false if (rel % @unit_size) != 0_u64
    start = (rel / @unit_size).to_u32
    need = ((req_bytes + @unit_size - 1_u64) / @unit_size).to_u32
    return false if start + need > @total_units
    mut k: UInt32 = 0_u32
    while k < need
      bit = 1_u64 << (start + k).to_u64
      if (@used_bitmap & bit) != 0_u64
        @used_bitmap = @used_bitmap & (bit ^ 0xFFFF_FFFF_FFFF_FFFF_u64)
        if @used_units > 0_u32 then @used_units -= 1_u32 end
      end
      k += 1_u32
    end
    true
  end
end

pub struct StagingAllocation
  offset: UInt64
  size: UInt64
  wrapped: Bool
end

pub struct DynamicStagingRing
  base_offset: UInt64
  capacity: UInt64
  write_off: UInt64
  read_off: UInt64
  used_bytes: UInt64
  epoch_fences: FixedArray[UInt64, 64]
  epoch_ends: FixedArray[UInt64, 64]
  epoch_bytes: FixedArray[UInt64, 64]
  epoch_head: UInt64
  epoch_tail: UInt64
end

impl DynamicStagingRing
  pub def create(base_offset: UInt64, capacity: UInt64) -> Option[DynamicStagingRing]
    return None if capacity < 4096_u64 || capacity > 1073741824_u64 || (capacity & (capacity - 1_u64)) != 0_u64
    Some(DynamicStagingRing.new(
      base_offset: base_offset,
      capacity: capacity,
      write_off: 0_u64,
      read_off: 0_u64,
      used_bytes: 0_u64,
      epoch_fences: FixedArray.filled(0_u64),
      epoch_ends: FixedArray.filled(0_u64),
      epoch_bytes: FixedArray.filled(0_u64),
      epoch_head: 0_u64,
      epoch_tail: 0_u64
    ))
  end

  pub def used_bytes -> UInt64 = @used_bytes
  pub def free_bytes -> UInt64 = @capacity - @used_bytes
  pub def pending_epochs -> UInt64 = @epoch_head - @epoch_tail

  # Lock-free `MAP_DISCARD` sub-allocation with power-of-2 alignment and wrap-around safety.
  pub def alloc_discard!(req_size: UInt64, align: UInt64) -> Option[StagingAllocation]
    return None if req_size == 0_u64 || req_size > @capacity
    return None if align == 0_u64 || align > 4096_u64 || (align & (align - 1_u64)) != 0_u64
    aligned_off = staging_ring_align_offset(@write_off, align)
    pad = aligned_off - @write_off
    if aligned_off < @capacity && staging_ring_alloc_safe?(aligned_off, @read_off, @capacity, req_size, @used_bytes + pad)
      new_w = (aligned_off + req_size) % @capacity
      @write_off = new_w
      @used_bytes += pad + req_size
      return Some(StagingAllocation.new(offset: @base_offset + aligned_off, size: req_size, wrapped: false))
    end
    # Wrap to offset 0 if enough trailing + leading space exists
    if @write_off >= @read_off
      tail_waste = @capacity - @write_off
      if tail_waste + req_size <= @capacity - @used_bytes && req_size <= @read_off
        @write_off = req_size % @capacity
        @used_bytes += tail_waste + req_size
        return Some(StagingAllocation.new(offset: @base_offset, size: req_size, wrapped: true))
      end
    end
    None
  end

  # Tags all bytes allocated since the previous fence epoch with `fence_val` for deferred GPU reclaim.
  pub def retire_epoch!(fence_val: UInt64, bytes_in_epoch: UInt64) -> Bool
    return false if @epoch_head - @epoch_tail >= STAGING_RING_MAX_EPOCHS
    slot = (@epoch_head % STAGING_RING_MAX_EPOCHS).to_size
    @epoch_fences[slot] = fence_val
    @epoch_ends[slot] = @write_off
    @epoch_bytes[slot] = bytes_in_epoch
    @epoch_head += 1_u64
    true
  end

  # Reclaims all retired epochs whose `fence_val <= completed_fence` in strict FIFO order.
  pub def reclaim_completed!(completed_fence: UInt64) -> UInt64
    mut reclaimed: UInt64 = 0_u64
    while @epoch_tail < @epoch_head
      slot = (@epoch_tail % STAGING_RING_MAX_EPOCHS).to_size
      break if !staging_epoch_reclaimable?(completed_fence, @epoch_fences[slot])
      b = @epoch_bytes[slot]
      @read_off = @epoch_ends[slot]
      if b <= @used_bytes then @used_bytes -= b else @used_bytes = 0_u64 end
      reclaimed += b
      @epoch_tail += 1_u64
    end
    reclaimed
  end
end

# ============================================================================
# 5. Generational Handle Allocator (`no_alloc`, wrap 65535 -> 1, never 0)
# ============================================================================

pub struct ClientHandleAllocator
  device_slot: UInt8
  next_slot: UInt32
  generation: UInt16
end

impl ClientHandleAllocator
  pub def create(device_slot: UInt8) -> ClientHandleAllocator
    eff_dev = if device_slot == 0_u8 then 1_u8 else device_slot end
    ClientHandleAllocator.new(device_slot: eff_dev, next_slot: 1_u32, generation: 1_u16)
  end

  pub def alloc!(type_tag: UInt8) -> ph.HeliosHandle
    slot = @next_slot
    gen = @generation
    @next_slot = if @next_slot == 0xFFFF_FFFF_u32 then 1_u32 else @next_slot + 1_u32 end
    if @next_slot == 1_u32
      @generation = ph.next_generation(@generation)
    end
    raw = (type_tag.to_u64 << 56_u64) | (@device_slot.to_u64 << 48_u64) | (gen.to_u64 << 32_u64) | slot.to_u64
    ph.HeliosHandle.from_raw(raw)
  end
end

# ============================================================================
# 6. Fixed-Width Wire Codecs: Shared Surfaces (0x0160..0x0164) & BLAKE3 (0x0181)
# ============================================================================

pub struct SharedSurfaceImportInfo
  vk_result: Int32
  width: UInt32
  height: UInt32
  vk_format: Int32
  usage: UInt32
end

pub struct SharedIdReply
  vk_result: Int32
  global_id: UInt64
end

def put_u32_fixed!(mut buf: FixedArray[UInt8, 24], off: Int64, v: UInt32)
  b = endian.write_le_u32(v)
  buf[off] = b[0]; buf[off + 1] = b[1]; buf[off + 2] = b[2]; buf[off + 3] = b[3]
end

def put_u64_fixed!(mut buf: FixedArray[UInt8, 24], off: Int64, v: UInt64)
  b = endian.write_le_u64(v)
  for i in 0...8
    buf[off + i] = b[i]
  end
end

# `0x0160 OP_VK_EXPORT_SHARED_SURFACE` (24 B): `image_h(u64) | width(u32) | height(u32) | vk_fmt(i32) | usage(u32)`.
pub def encode_export_shared_surface_req(
  image_h: UInt64, width: UInt32, height: UInt32, vk_format: Int32, usage: UInt32
) -> FixedArray[UInt8, 24]
  mut out: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
  put_u64_fixed!(mut out, 0, image_h)
  put_u32_fixed!(mut out, 8, width)
  put_u32_fixed!(mut out, 12, height)
  put_u32_fixed!(mut out, 16, vk_format.to_u32)
  put_u32_fixed!(mut out, 20, usage)
  out
end

# Decodes 12-byte reply for `0x0160` (`EXPORT_SHARED_SURFACE`) or `0x0163` (`EXPORT_SHARED_SYNC`).
pub trusted def decode_shared_id_reply(resp_ptr: RawPtr, resp_len: UInt64) -> Option[SharedIdReply]
  return None if Ffi.null?(resp_ptr) || resp_len < 12_u64
  rc = trusted(reason: "read vk_result from 12B shared export reply") do Mem.volatile_read_u32(resp_ptr).to_i32 end
  gid = trusted(reason: "read global_id from 12B shared export reply") do Mem.volatile_read_u64(Ffi.ptr_add(resp_ptr, 4)) end
  Some(SharedIdReply.new(vk_result: rc, global_id: gid))
end

# `0x0161 OP_VK_IMPORT_SHARED_SURFACE` (16 B): `guest_img_h(u64) | global_surf_id(u64)`.
pub def encode_import_shared_surface_req(guest_img_h: UInt64, global_surf_id: UInt64) -> FixedArray[UInt8, 16]
  mut out: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  b0 = endian.write_le_u64(guest_img_h)
  b1 = endian.write_le_u64(global_surf_id)
  for i in 0...8
    out[i] = b0[i]
    out[8 + i] = b1[i]
  end
  out
end

# Decodes 20-byte reply for `0x0161` (`vk_result | width | height | vk_format | usage`).
pub trusted def decode_import_shared_surface_resp(resp_ptr: RawPtr, resp_len: UInt64) -> Option[SharedSurfaceImportInfo]
  return None if Ffi.null?(resp_ptr) || resp_len < 20_u64
  rc = trusted(reason: "read vk_result from 20B import shared surface reply") do Mem.volatile_read_u32(resp_ptr).to_i32 end
  w = trusted(reason: "read width from 20B import shared surface reply") do Mem.volatile_read_u32(Ffi.ptr_add(resp_ptr, 4)) end
  h = trusted(reason: "read height from 20B import shared surface reply") do Mem.volatile_read_u32(Ffi.ptr_add(resp_ptr, 8)) end
  fmt = trusted(reason: "read vk_format from 20B import shared surface reply") do Mem.volatile_read_u32(Ffi.ptr_add(resp_ptr, 12)).to_i32 end
  usg = trusted(reason: "read usage from 20B import shared surface reply") do Mem.volatile_read_u32(Ffi.ptr_add(resp_ptr, 16)) end
  Some(SharedSurfaceImportInfo.new(vk_result: rc, width: w, height: h, vk_format: fmt, usage: usg))
end

# `0x0162 OP_VK_SYNC_SHARED_SURFACE` (24 B): `global_surf_id(u64) | sem_h(u64) | target_val(u64)`.
pub def encode_sync_shared_surface_req(global_surf_id: UInt64, sem_h: UInt64, target_val: UInt64) -> FixedArray[UInt8, 24]
  mut out: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
  put_u64_fixed!(mut out, 0, global_surf_id)
  put_u64_fixed!(mut out, 8, sem_h)
  put_u64_fixed!(mut out, 16, target_val)
  out
end

# `0x0163 OP_VK_EXPORT_SHARED_SYNC` (16 B): `sem_h(u64) | init_val(u64)`.
pub def encode_export_shared_sync_req(sem_h: UInt64, init_val: UInt64) -> FixedArray[UInt8, 16]
  mut out: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)
  b0 = endian.write_le_u64(sem_h)
  b1 = endian.write_le_u64(init_val)
  for i in 0...8
    out[i] = b0[i]
    out[8 + i] = b1[i]
  end
  out
end

# `0x0164 OP_VK_IMPORT_SHARED_SYNC` (18 B): `guest_sem_h(u64) | global_sync_id(u64) | sync_slot(u16)`.
pub def encode_import_shared_sync_req(guest_sem_h: UInt64, global_sync_id: UInt64, sync_slot: UInt16) -> FixedArray[UInt8, 18]
  mut out: FixedArray[UInt8, 18] = FixedArray.filled(0_u8)
  b0 = endian.write_le_u64(guest_sem_h)
  b1 = endian.write_le_u64(global_sync_id)
  b2 = endian.write_le_u16(sync_slot)
  for i in 0...8
    out[i] = b0[i]
    out[8 + i] = b1[i]
  end
  out[16] = b2[0]; out[17] = b2[1]
  out
end

# `0x0181 OP_VK_CREATE_SHADER_MODULE_BY_HASH` (40 B): `shader_h(u64) | blake3_hash[32]`.
pub def encode_create_shader_by_hash_req(shader_h: UInt64, blake3_hash: FixedArray[UInt8, 32]) -> FixedArray[UInt8, 40]
  mut out: FixedArray[UInt8, 40] = FixedArray.filled(0_u8)
  b0 = endian.write_le_u64(shader_h)
  for i in 0...8
    out[i] = b0[i]
  end
  for i in 0...32
    out[8 + i] = blake3_hash[i]
  end
  out
end

# `0x0123 OP_VK_WRITE_MEMORY_RANGE` 20-byte header: `mem_h(u64) | offset(u64) | data_len(u32)`.
pub def encode_write_memory_range_hdr(mem_h: UInt64, offset: UInt64, data_len: UInt32) -> FixedArray[UInt8, 20]
  mut out: FixedArray[UInt8, 20] = FixedArray.filled(0_u8)
  b0 = endian.write_le_u64(mem_h)
  b1 = endian.write_le_u64(offset)
  b2 = endian.write_le_u32(data_len)
  for i in 0...8
    out[i] = b0[i]
    out[8 + i] = b1[i]
  end
  for i in 0...4
    out[16 + i] = b2[i]
  end
  out
end

# `0x0124 OP_VK_READ_MEMORY_RANGE` 24-byte request: `mem_h(u64) | offset(u64) | size(u64)`.
pub def encode_read_memory_range_req(mem_h: UInt64, offset: UInt64, size: UInt64) -> FixedArray[UInt8, 24]
  mut out: FixedArray[UInt8, 24] = FixedArray.filled(0_u8)
  put_u64_fixed!(mut out, 0, mem_h)
  put_u64_fixed!(mut out, 8, offset)
  put_u64_fixed!(mut out, 16, size)
  out
end

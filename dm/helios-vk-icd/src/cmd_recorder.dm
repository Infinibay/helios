# Owns: Local HCMD command buffer recording, lifecycle state machine, and exact GPU write-range tracking.
# Flow: vkCmd* calls -> CmdRecorder validates state -> appends HCMD opcodes + tracks GpuWriteRange -> Submit flushes.
# Failure: Invalid lifecycle transitions or unsupported timestamp queues return Err without corrupting command stream.
# Debug: Inspect HCMD byte count and GpuWriteRange list via HELIOS_DEBUG=rpc,gpu or cmd_recorder_test.dm.
#
# Helios Vulkan 1.3 ICD — Local HCMD Command Recorder & Exact GPU Write-Range Tracker
#
# Faithfully ports `helios/crates/helios-vk-icd/src/cmd_recorder/{mod.rs, transfer.rs}`:
# - Reuses `helios_proto.cmd_stream.CmdStreamWriter` (zero duplicate wire structs!)
# - Formally verified Vulkan command buffer lifecycle state machine
# - Tracks exact `GpuWriteRange`s for transfers (`copy_buffer`, `fill_buffer`, `update_buffer`,
#   `copy_query_pool_results`) and bound `STORAGE_BUFFER` / `STORAGE_TEXEL_BUFFER` descriptors
# - Gates `vkCmdWriteTimestamp2` strictly on `queue_supports_timestamps?` (`GRAPHICS | COMPUTE`)
# - Splices secondary HCMD streams inline and merges secondary GPU write ranges

module HeliosVkIcdCmdRecorder

import std.core.endian as endian
import helios_proto.cmd_stream as cs
import helios_proto.handle as hp
import shadow_core as sc
import memory as mem

# ============================================================================
# 1. Formally Verified Vulkan Command Buffer Lifecycle State Machine
# ============================================================================

pub const CMD_STATE_INITIAL: UInt32 = 0_u32
pub const CMD_STATE_RECORDING: UInt32 = 1_u32
pub const CMD_STATE_EXECUTABLE: UInt32 = 2_u32
pub const CMD_STATE_PENDING: UInt32 = 3_u32
pub const CMD_STATE_INVALID: UInt32 = 4_u32

# Enforces valid Vulkan 1.3 command buffer lifecycle transitions (Spec §6.1):
#   Initial -> Recording
#   Recording -> Executable | Initial (reset) | Invalid
#   Executable -> Pending | Initial (reset) | Recording (implicit reset) | Invalid
#   Pending -> Executable (completion) | Invalid
#   Invalid -> Initial (reset)
pub verified total def cmd_lifecycle_transition_valid?(
  from_state: UInt32,
  to_state: UInt32
) -> res: Bool
  ensures from_state > 4_u32 || to_state > 4_u32 ==> !res
  ensures (from_state == 0_u32 && to_state == 2_u32) ==> !res
  ensures (from_state == 0_u32 && to_state == 3_u32) ==> !res
  ensures (from_state == 1_u32 && to_state == 3_u32) ==> !res

  return false if from_state > 4_u32 || to_state > 4_u32
  if from_state == CMD_STATE_INITIAL
    to_state == CMD_STATE_RECORDING || to_state == CMD_STATE_INITIAL
  elsif from_state == CMD_STATE_RECORDING
    to_state == CMD_STATE_EXECUTABLE || to_state == CMD_STATE_INITIAL || to_state == CMD_STATE_INVALID
  elsif from_state == CMD_STATE_EXECUTABLE
    to_state == CMD_STATE_PENDING || to_state == CMD_STATE_INITIAL || to_state == CMD_STATE_RECORDING || to_state == CMD_STATE_INVALID
  elsif from_state == CMD_STATE_PENDING
    to_state == CMD_STATE_EXECUTABLE || to_state == CMD_STATE_INVALID
  else
    to_state == CMD_STATE_INITIAL
  end
end

# Proves that `cycles` repeated command-buffer record/submit/complete/reset cycles strictly
# preserve valid Vulkan 1.3 lifecycle transitions and terminate back in `CMD_STATE_INITIAL`.
pub verified total def verify_cmd_lifecycle_cycles(cycles: UInt64) -> res: Bool
  requires cycles <= 256_u64
  ensures  res

  cur: UInt32 = CMD_STATE_INITIAL
  ok = true
  i: UInt64 = 0_u64
  while i < cycles
    invariant i <= cycles
    invariant cur == CMD_STATE_INITIAL
    invariant ok
    decreases cycles - i

    step1 = cmd_lifecycle_transition_valid?(cur, CMD_STATE_RECORDING)
    step2 = cmd_lifecycle_transition_valid?(CMD_STATE_RECORDING, CMD_STATE_EXECUTABLE)
    step3 = cmd_lifecycle_transition_valid?(CMD_STATE_EXECUTABLE, CMD_STATE_PENDING)
    step4 = cmd_lifecycle_transition_valid?(CMD_STATE_PENDING, CMD_STATE_EXECUTABLE)
    step5 = cmd_lifecycle_transition_valid?(CMD_STATE_EXECUTABLE, CMD_STATE_INITIAL)
    if !(step1 && step2 && step3 && step4 && step5)
      ok = false
    end
    cur = CMD_STATE_INITIAL
    i += 1_u64
  end
  ok && cur == CMD_STATE_INITIAL
end

# ============================================================================
# 2. Exact GPU Write-Range & Storage Descriptor Tracking
# ============================================================================

pub struct GpuWriteRange
  mem_handle_raw: UInt64
  offset: UInt64
  size: UInt64
end

pub struct StorageDescriptorRange
  set_handle_raw: UInt64
  binding: UInt32
  mem_handle_raw: UInt64
  offset: UInt64
  size: UInt64
end

def push_u32_le!(mut out: Array[UInt8], v: UInt32)
  b = endian.write_le_u32(v)
  out.push!(b[0]); out.push!(b[1]); out.push!(b[2]); out.push!(b[3])
end

def push_u64_le!(mut out: Array[UInt8], v: UInt64)
  b = endian.write_le_u64(v)
  out.push!(b[0]); out.push!(b[1]); out.push!(b[2]); out.push!(b[3])
  out.push!(b[4]); out.push!(b[5]); out.push!(b[6]); out.push!(b[7])
end

# ============================================================================
# 3. `CmdRecorder` — Guest-Side Local HCMD Batch Recorder
# ============================================================================

pub struct CmdRecorder
  state: UInt32
  is_secondary: Bool
  queue_flags: UInt32
  writer: cs.CmdStreamWriter
  gpu_write_ranges: Array[GpuWriteRange]
  storage_descriptors: Array[StorageDescriptorRange]
  timestamps_skipped: UInt64
end

impl CmdRecorder
  pub def create(is_secondary: Bool, queue_flags: UInt32) -> CmdRecorder
    init_flags = if is_secondary then cs.HCMD_FLAG_SECONDARY else 0_u16 end
    CmdRecorder.new(
      state: CMD_STATE_INITIAL,
      is_secondary: is_secondary,
      queue_flags: queue_flags,
      writer: cs.CmdStreamWriter.create(init_flags),
      gpu_write_ranges: Array[GpuWriteRange].new,
      storage_descriptors: Array[StorageDescriptorRange].new,
      timestamps_skipped: 0_u64
    )
  end

  pub def state -> UInt32 = @state
  pub def cmd_count -> UInt32 = @writer.cmd_count
  pub def byte_len -> Size = @writer.byte_len
  pub def flags -> UInt16 = @writer.flags
  pub def gpu_write_range_count -> UInt64 = @gpu_write_ranges.size.to_u64
  pub def storage_descriptor_count -> UInt64 = @storage_descriptors.size.to_u64
  pub def timestamps_skipped -> UInt64 = @timestamps_skipped

  pub def gpu_write_range_at(idx: Size) -> Option[GpuWriteRange]
    return None if idx >= @gpu_write_ranges.size
    Some(@gpu_write_ranges[idx])
  end

  pub def transition!(to_state: UInt32) -> Bool
    return false if !cmd_lifecycle_transition_valid?(@state, to_state)
    @state = to_state
    true
  end

  pub def begin!(extra_flags: UInt16) -> Bool
    return false if !transition!(CMD_STATE_RECORDING)
    base_flags = if @is_secondary then cs.HCMD_FLAG_SECONDARY else 0_u16 end
    @writer.reset!(base_flags | extra_flags)
    @gpu_write_ranges.clear!
    @storage_descriptors.clear!
    @timestamps_skipped = 0_u64
    true
  end

  pub def reset! -> Bool
    return false if !transition!(CMD_STATE_INITIAL)
    base_flags = if @is_secondary then cs.HCMD_FLAG_SECONDARY else 0_u16 end
    @writer.reset!(base_flags)
    @gpu_write_ranges.clear!
    @storage_descriptors.clear!
    @timestamps_skipped = 0_u64
    true
  end

  pub def record_gpu_write!(mem_handle_raw: UInt64, offset: UInt64, size: UInt64)
    return if mem_handle_raw == 0_u64 || size == 0_u64
    @gpu_write_ranges.push!(GpuWriteRange.new(
      mem_handle_raw: mem_handle_raw,
      offset: offset,
      size: size
    ))
  end

  # Tracks a `STORAGE_BUFFER` or `STORAGE_TEXEL_BUFFER` descriptor bound for shader writes.
  pub def bind_storage_descriptor_range!(
    set_handle_raw: UInt64,
    binding: UInt32,
    mem_handle_raw: UInt64,
    offset: UInt64,
    size: UInt64
  )
    return if mem_handle_raw == 0_u64 || size == 0_u64
    @storage_descriptors.push!(StorageDescriptorRange.new(
      set_handle_raw: set_handle_raw,
      binding: binding,
      mem_handle_raw: mem_handle_raw,
      offset: offset,
      size: size
    ))
  end

  def mark_bound_storage_descriptors_written!
    i: Size = 0_u64
    while i < @storage_descriptors.size
      d = @storage_descriptors[i]
      record_gpu_write!(d.mem_handle_raw, d.offset, d.size)
      i += 1_u64
    end
  end

  pub def bind_pipeline!(bind_point: UInt32, pipeline_handle: UInt64) -> Bool
    return false if @state != CMD_STATE_RECORDING
    args = cs.CmdBindPipelineArgs.new(
      pipeline: hp.HeliosHandle.from_raw(pipeline_handle),
      bind_point: bind_point,
      _pad: 0_u32
    )
    @writer.push_bind_pipeline!(0_u16, args)
    true
  end

  # Layout matches `helios-host/src/vk_exec.dm`: u32 bind_point, u32 first_set, u64 layout_h, u32 set_count, u32 pad, u64[set_count]
  pub def bind_descriptor_sets!(
    bind_point: UInt32,
    first_set: UInt32,
    layout_h: UInt64,
    set_handle: UInt64
  ) -> Bool
    return false if @state != CMD_STATE_RECORDING || layout_h == 0_u64 || set_handle == 0_u64
    mut payload = Array[UInt8].with_capacity(32_u64)
    push_u32_le!(mut payload, bind_point)
    push_u32_le!(mut payload, first_set)
    push_u64_le!(mut payload, layout_h)
    push_u32_le!(mut payload, 1_u32)
    push_u32_le!(mut payload, 0_u32)
    push_u64_le!(mut payload, set_handle)
    @writer.push_raw_record!(cs.CMD_OP_BIND_DESCRIPTOR_SETS, 0_u16, payload.as_bytes)
    true
  end

  # Layout matches `helios-host/src/vk_replay.dm`:
  #   u32 bind_point, u32 first_set, u64 layout_h, u32 set_cnt(1), u32 dyn_cnt, u64 set_h, u32 dyn_offsets[dyn_cnt]
  pub def bind_descriptor_sets_dyn!(
    bind_point: UInt32,
    first_set: UInt32,
    layout_h: UInt64,
    desc_set_h: UInt64,
    dyn_offsets: Array[UInt32]
  ) -> Bool
    return false if @state != CMD_STATE_RECORDING || layout_h == 0_u64 || desc_set_h == 0_u64
    dcnt = if dyn_offsets.size > 32_u64 then 32_u32 else dyn_offsets.size.to_u32 end
    mut payload = Array[UInt8].with_capacity(32_u64 + dcnt.to_u64 * 4_u64)
    push_u32_le!(mut payload, bind_point)
    push_u32_le!(mut payload, first_set)
    push_u64_le!(mut payload, layout_h)
    push_u32_le!(mut payload, 1_u32)
    push_u32_le!(mut payload, dcnt)
    push_u64_le!(mut payload, desc_set_h)
    for di in 0...dcnt.to_i64
      push_u32_le!(mut payload, dyn_offsets[di])
    end
    @writer.push_raw_record!(cs.CMD_OP_BIND_DESCRIPTOR_SETS, 0_u16, payload.as_bytes)
    true
  end

  pub def dispatch_indirect!(buf_h: UInt64, offset: UInt64) -> Bool
    return false if @state != CMD_STATE_RECORDING || buf_h == 0_u64
    mut payload = Array[UInt8].with_capacity(16_u64)
    push_u64_le!(mut payload, buf_h)
    push_u64_le!(mut payload, offset)
    @writer.push_raw_record!(cs.CMD_OP_DISPATCH_INDIRECT, 0_u16, payload.as_bytes)
    mark_bound_storage_descriptors_written!
    true
  end

  # Layout matches `helios-host/src/vk_replay.dm:411`: u64 qp_h, u32 stage, u32 query (16B)
  pub def write_timestamp_replay!(qp_h: UInt64, stage: UInt32, query: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING || qp_h == 0_u64
    if !sc.queue_supports_timestamps?(@queue_flags.to_u64)
      @timestamps_skipped += 1_u64
      return false
    end
    mut payload = Array[UInt8].with_capacity(16_u64)
    push_u64_le!(mut payload, qp_h)
    push_u32_le!(mut payload, stage)
    push_u32_le!(mut payload, query)
    @writer.push_raw_record!(cs.CMD_OP_WRITE_TIMESTAMP2, 0_u16, payload.as_bytes)
    true
  end

  # Layout matches `helios-host/src/vk_exec.dm`: u64 layout_h, u32 stage_flags, u32 offset, u32 size, u32 pad, bytes[size]
  pub def push_constants!(
    layout_h: UInt64,
    stage_flags: UInt32,
    offset: UInt32,
    data: Bytes
  ) -> Bool
    return false if @state != CMD_STATE_RECORDING || layout_h == 0_u64 || data.size == 0_u64
    mut payload = Array[UInt8].with_capacity(24_u64 + data.size)
    push_u64_le!(mut payload, layout_h)
    push_u32_le!(mut payload, stage_flags)
    push_u32_le!(mut payload, offset)
    push_u32_le!(mut payload, data.size.to_u32)
    push_u32_le!(mut payload, 0_u32)
    payload.extend_bytes!(data)
    @writer.push_raw_record!(cs.CMD_OP_PUSH_CONSTANTS, 0_u16, payload.as_bytes)
    true
  end

  pub def draw!(
    vertex_count: UInt32,
    instance_count: UInt32,
    first_vertex: UInt32,
    first_instance: UInt32
  ) -> Bool
    return false if @state != CMD_STATE_RECORDING
    args = cs.CmdDrawArgs.new(
      vertex_count: vertex_count,
      instance_count: instance_count,
      first_vertex: first_vertex,
      first_instance: first_instance
    )
    @writer.push_draw!(0_u16, args)
    mark_bound_storage_descriptors_written!
    true
  end

  pub def draw_indexed!(
    index_count: UInt32,
    instance_count: UInt32,
    first_index: UInt32,
    vertex_offset: Int32,
    first_instance: UInt32
  ) -> Bool
    return false if @state != CMD_STATE_RECORDING
    args = cs.CmdDrawIndexedArgs.new(
      index_count: index_count,
      instance_count: instance_count,
      first_index: first_index,
      vertex_offset: vertex_offset,
      first_instance: first_instance,
      _pad: 0_u32
    )
    @writer.push_draw_indexed!(0_u16, args)
    mark_bound_storage_descriptors_written!
    true
  end

  pub def dispatch!(group_x: UInt32, group_y: UInt32, group_z: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING
    args = cs.CmdDispatchArgs.new(
      group_count_x: group_x,
      group_count_y: group_y,
      group_count_z: group_z,
      _pad: 0_u32
    )
    @writer.push_dispatch!(0_u16, args)
    mark_bound_storage_descriptors_written!
    true
  end

  pub def copy_buffer!(
    src_buf: UInt64,
    dst_buf: UInt64,
    dst_mem_raw: UInt64,
    src_off: UInt64,
    dst_off: UInt64,
    copy_size: UInt64
  ) -> Bool
    return false if @state != CMD_STATE_RECORDING
    mut payload = Array[UInt8].with_capacity(48_u64)
    push_u64_le!(mut payload, src_buf)
    push_u64_le!(mut payload, dst_buf)
    push_u32_le!(mut payload, 1_u32)
    push_u32_le!(mut payload, 0_u32)
    push_u64_le!(mut payload, src_off)
    push_u64_le!(mut payload, dst_off)
    push_u64_le!(mut payload, copy_size)
    @writer.push_raw_record!(cs.CMD_OP_COPY_BUFFER2, 0_u16, payload.as_bytes)
    record_gpu_write!(dst_mem_raw, dst_off, copy_size)
    true
  end

  # Layout matches `helios-host/src/vk_replay.dm`: 16B global or 32B image barrier
  pub def pipeline_barrier_global!(src_st: UInt32, dst_st: UInt32, src_ac: UInt32, dst_ac: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING
    mut p = Array[UInt8].with_capacity(16_u64)
    push_u32_le!(mut p, src_st)
    push_u32_le!(mut p, dst_st)
    push_u32_le!(mut p, src_ac)
    push_u32_le!(mut p, dst_ac)
    @writer.push_raw_record!(cs.CMD_OP_PIPELINE_BARRIER2, 0_u16, p.as_bytes)
    true
  end

  pub def pipeline_barrier_image!(
    src_st: UInt32, dst_st: UInt32, src_ac: UInt32, dst_ac: UInt32,
    img_h: UInt64, old_lay: UInt32, new_lay: UInt32
  ) -> Bool
    return false if @state != CMD_STATE_RECORDING || img_h == 0_u64
    mut p = Array[UInt8].with_capacity(32_u64)
    push_u32_le!(mut p, src_st)
    push_u32_le!(mut p, dst_st)
    push_u32_le!(mut p, src_ac)
    push_u32_le!(mut p, dst_ac)
    push_u64_le!(mut p, img_h)
    push_u32_le!(mut p, old_lay)
    push_u32_le!(mut p, new_lay)
    @writer.push_raw_record!(cs.CMD_OP_PIPELINE_BARRIER2, 0_u16, p.as_bytes)
    true
  end

  pub def copy_buffer_to_image!(src_buf: UInt64, dst_img: UInt64, dst_lay: UInt32, w: UInt32, h: UInt32, aspect: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING || src_buf == 0_u64 || dst_img == 0_u64
    mut p = Array[UInt8].with_capacity(32_u64)
    push_u64_le!(mut p, src_buf)
    push_u64_le!(mut p, dst_img)
    push_u32_le!(mut p, dst_lay)
    push_u32_le!(mut p, w)
    push_u32_le!(mut p, h)
    push_u32_le!(mut p, aspect)
    @writer.push_raw_record!(cs.CMD_OP_COPY_BUFFER_TO_IMAGE2, 0_u16, p.as_bytes)
    true
  end

  pub def copy_image_to_buffer!(src_img: UInt64, dst_buf: UInt64, dst_mem_raw: UInt64, src_lay: UInt32, w: UInt32, h: UInt32, aspect: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING || src_img == 0_u64 || dst_buf == 0_u64
    mut p = Array[UInt8].with_capacity(32_u64)
    push_u64_le!(mut p, src_img)
    push_u64_le!(mut p, dst_buf)
    push_u32_le!(mut p, src_lay)
    push_u32_le!(mut p, w)
    push_u32_le!(mut p, h)
    push_u32_le!(mut p, aspect)
    @writer.push_raw_record!(cs.CMD_OP_COPY_IMAGE_TO_BUFFER2, 0_u16, p.as_bytes)
    record_gpu_write!(dst_mem_raw, 0_u64, w.to_u64 * h.to_u64 * 16_u64)
    true
  end

  pub def copy_image!(src_img: UInt64, dst_img: UInt64, src_lay: UInt32, dst_lay: UInt32, w: UInt32, h: UInt32, aspect: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING || src_img == 0_u64 || dst_img == 0_u64
    mut p = Array[UInt8].with_capacity(32_u64)
    push_u64_le!(mut p, src_img)
    push_u64_le!(mut p, dst_img)
    push_u32_le!(mut p, src_lay)
    push_u32_le!(mut p, dst_lay)
    push_u32_le!(mut p, w)
    push_u32_le!(mut p, h)
    push_u32_le!(mut p, aspect)
    push_u32_le!(mut p, 0_u32)
    @writer.push_raw_record!(cs.CMD_OP_COPY_IMAGE2, 0_u16, p.as_bytes)
    true
  end

  pub def blit_image!(src_img: UInt64, dst_img: UInt64, src_lay: UInt32, dst_lay: UInt32, sw: UInt32, sh: UInt32, dw: UInt32, dh: UInt32, aspect: UInt32, filter: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING || src_img == 0_u64 || dst_img == 0_u64
    mut p = Array[UInt8].with_capacity(40_u64)
    push_u64_le!(mut p, src_img)
    push_u64_le!(mut p, dst_img)
    push_u32_le!(mut p, src_lay)
    push_u32_le!(mut p, dst_lay)
    push_u32_le!(mut p, sw)
    push_u32_le!(mut p, sh)
    push_u32_le!(mut p, dw)
    push_u32_le!(mut p, dh)
    push_u32_le!(mut p, aspect)
    push_u32_le!(mut p, filter)
    @writer.push_raw_record!(cs.CMD_OP_BLIT_IMAGE2, 0_u16, p.as_bytes)
    true
  end

  pub def clear_color_image!(img_h: UInt64, layout: UInt32, c0: UInt32, c1: UInt32, c2: UInt32, c3: UInt32, aspect: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING || img_h == 0_u64
    mut p = Array[UInt8].with_capacity(32_u64)
    push_u64_le!(mut p, img_h)
    push_u32_le!(mut p, layout)
    push_u32_le!(mut p, c0)
    push_u32_le!(mut p, c1)
    push_u32_le!(mut p, c2)
    push_u32_le!(mut p, c3)
    push_u32_le!(mut p, aspect)
    @writer.push_raw_record!(cs.CMD_OP_CLEAR_COLOR_IMAGE, 0_u16, p.as_bytes)
    true
  end

  pub def begin_render_pass!(rp_h: UInt64, fb_h: UInt64, w: UInt32, h: UInt32, c0: UInt32, c1: UInt32, c2: UInt32, c3: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING || rp_h == 0_u64 || fb_h == 0_u64
    mut p = Array[UInt8].with_capacity(40_u64)
    push_u64_le!(mut p, rp_h)
    push_u64_le!(mut p, fb_h)
    push_u32_le!(mut p, w)
    push_u32_le!(mut p, h)
    push_u32_le!(mut p, c0)
    push_u32_le!(mut p, c1)
    push_u32_le!(mut p, c2)
    push_u32_le!(mut p, c3)
    @writer.push_raw_record!(cs.CMD_OP_BEGIN_RENDER_PASS2, 0_u16, p.as_bytes)
    true
  end

  pub def end_render_pass! -> Bool
    return false if @state != CMD_STATE_RECORDING
    empty = Array[UInt8].new
    @writer.push_raw_record!(cs.CMD_OP_END_RENDER_PASS2, 0_u16, empty.as_bytes)
    true
  end

  pub def set_viewport_raw!(x: UInt32, y: UInt32, w: UInt32, h: UInt32, min_d: UInt32, max_d: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING
    mut p = Array[UInt8].with_capacity(32_u64)
    push_u32_le!(mut p, 1_u32)
    push_u32_le!(mut p, 0_u32)
    push_u32_le!(mut p, x)
    push_u32_le!(mut p, y)
    push_u32_le!(mut p, w)
    push_u32_le!(mut p, h)
    push_u32_le!(mut p, min_d)
    push_u32_le!(mut p, max_d)
    @writer.push_raw_record!(cs.CMD_OP_SET_VIEWPORT_WITH_COUNT, 0_u16, p.as_bytes)
    true
  end

  pub def set_scissor_raw!(x: UInt32, y: UInt32, w: UInt32, h: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING
    mut p = Array[UInt8].with_capacity(24_u64)
    push_u32_le!(mut p, 1_u32)
    push_u32_le!(mut p, 0_u32)
    push_u32_le!(mut p, x)
    push_u32_le!(mut p, y)
    push_u32_le!(mut p, w)
    push_u32_le!(mut p, h)
    @writer.push_raw_record!(cs.CMD_OP_SET_SCISSOR_WITH_COUNT, 0_u16, p.as_bytes)
    true
  end

  pub def bind_vertex_buffer!(first: UInt32, buf_h: UInt64, offset: UInt64) -> Bool
    return false if @state != CMD_STATE_RECORDING || buf_h == 0_u64
    mut p = Array[UInt8].with_capacity(24_u64)
    push_u32_le!(mut p, first)
    push_u32_le!(mut p, 1_u32)
    push_u64_le!(mut p, buf_h)
    push_u64_le!(mut p, offset)
    @writer.push_raw_record!(cs.CMD_OP_BIND_VERTEX_BUFFERS, 0_u16, p.as_bytes)
    true
  end

  pub def bind_index_buffer!(buf_h: UInt64, offset: UInt64, idx_type: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING || buf_h == 0_u64
    mut p = Array[UInt8].with_capacity(24_u64)
    push_u64_le!(mut p, buf_h)
    push_u64_le!(mut p, offset)
    push_u32_le!(mut p, idx_type)
    push_u32_le!(mut p, 0_u32)
    @writer.push_raw_record!(cs.CMD_OP_BIND_INDEX_BUFFER, 0_u16, p.as_bytes)
    true
  end

  pub def reset_query_pool!(qp_h: UInt64, first: UInt32, count: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING || qp_h == 0_u64
    mut p = Array[UInt8].with_capacity(16_u64)
    push_u64_le!(mut p, qp_h)
    push_u32_le!(mut p, first)
    push_u32_le!(mut p, count)
    @writer.push_raw_record!(cs.CMD_OP_RESET_QUERY_POOL, 0_u16, p.as_bytes)
    true
  end

  pub def set_event!(ev_h: UInt64, stage: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING || ev_h == 0_u64
    mut p = Array[UInt8].with_capacity(16_u64)
    push_u64_le!(mut p, ev_h)
    push_u32_le!(mut p, stage)
    push_u32_le!(mut p, 0_u32)
    @writer.push_raw_record!(cs.CMD_OP_SET_EVENT2, 0_u16, p.as_bytes)
    true
  end

  pub def reset_event!(ev_h: UInt64, stage: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING || ev_h == 0_u64
    mut p = Array[UInt8].with_capacity(16_u64)
    push_u64_le!(mut p, ev_h)
    push_u32_le!(mut p, stage)
    push_u32_le!(mut p, 0_u32)
    @writer.push_raw_record!(cs.CMD_OP_RESET_EVENT2, 0_u16, p.as_bytes)
    true
  end

  pub def wait_event!(ev_h: UInt64, src_st: UInt32, dst_st: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING || ev_h == 0_u64
    mut p = Array[UInt8].with_capacity(16_u64)
    push_u64_le!(mut p, ev_h)
    push_u32_le!(mut p, src_st)
    push_u32_le!(mut p, dst_st)
    @writer.push_raw_record!(cs.CMD_OP_WAIT_EVENTS2, 0_u16, p.as_bytes)
    true
  end

  # `#379` `CMD_OP_BEGIN_END_QUERY (0x0045)`: bit31=0 BeginQuery, bit31=1 EndQuery.
  pub def begin_end_query!(qp_h: UInt64, query: UInt32, flags_op: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING || qp_h == 0_u64
    mut p = Array[UInt8].with_capacity(16_u64)
    push_u64_le!(mut p, qp_h)
    push_u32_le!(mut p, query)
    push_u32_le!(mut p, flags_op)
    @writer.push_raw_record!(cs.CMD_OP_BEGIN_END_QUERY, 0_u16, p.as_bytes)
    true
  end

  pub def pipeline_barrier_image_ext!(
    src_st: UInt32, dst_st: UInt32, src_ac: UInt32, dst_ac: UInt32,
    img_h: UInt64, old_lay: UInt32, new_lay: UInt32,
    aspect: UInt32, base_mip: UInt32, level_cnt: UInt32, base_layer: UInt32, layer_cnt: UInt32
  ) -> Bool
    return false if @state != CMD_STATE_RECORDING || img_h == 0_u64
    mut p = Array[UInt8].with_capacity(52_u64)
    push_u32_le!(mut p, src_st); push_u32_le!(mut p, dst_st)
    push_u32_le!(mut p, src_ac); push_u32_le!(mut p, dst_ac)
    push_u64_le!(mut p, img_h)
    push_u32_le!(mut p, old_lay); push_u32_le!(mut p, new_lay)
    push_u32_le!(mut p, aspect); push_u32_le!(mut p, base_mip)
    push_u32_le!(mut p, level_cnt); push_u32_le!(mut p, base_layer); push_u32_le!(mut p, layer_cnt)
    @writer.push_raw_record!(cs.CMD_OP_PIPELINE_BARRIER2, 0_u16, p.as_bytes)
    true
  end

  pub def begin_render_pass_ext!(
    rp_h: UInt64, fb_h: UInt64, w: UInt32, h: UInt32,
    c0: UInt32, c1: UInt32, c2: UInt32, c3: UInt32,
    has_depth_clear: UInt32, depth_bits: UInt32, stencil_u32: UInt32
  ) -> Bool
    return false if @state != CMD_STATE_RECORDING || rp_h == 0_u64 || fb_h == 0_u64
    mut p = Array[UInt8].with_capacity(52_u64)
    push_u64_le!(mut p, rp_h); push_u64_le!(mut p, fb_h)
    push_u32_le!(mut p, w); push_u32_le!(mut p, h)
    push_u32_le!(mut p, c0); push_u32_le!(mut p, c1); push_u32_le!(mut p, c2); push_u32_le!(mut p, c3)
    push_u32_le!(mut p, has_depth_clear); push_u32_le!(mut p, depth_bits); push_u32_le!(mut p, stencil_u32)
    @writer.push_raw_record!(cs.CMD_OP_BEGIN_RENDER_PASS2, 0_u16, p.as_bytes)
    true
  end

  pub def copy_buffer_to_image_ext!(
    src_buf: UInt64, dst_img: UInt64, dst_lay: UInt32, w: UInt32, h: UInt32, aspect: UInt32,
    buf_off: UInt64, row_len: UInt32, img_h: UInt32, mip: UInt32, base_layer: UInt32, layer_cnt: UInt32,
    ox: UInt32, oy: UInt32, oz: UInt32, depth: UInt32
  ) -> Bool
    return false if @state != CMD_STATE_RECORDING || src_buf == 0_u64 || dst_img == 0_u64
    mut p = Array[UInt8].with_capacity(76_u64)
    push_u64_le!(mut p, src_buf); push_u64_le!(mut p, dst_img)
    push_u32_le!(mut p, dst_lay); push_u32_le!(mut p, w); push_u32_le!(mut p, h); push_u32_le!(mut p, aspect)
    push_u64_le!(mut p, buf_off); push_u32_le!(mut p, row_len); push_u32_le!(mut p, img_h)
    push_u32_le!(mut p, mip); push_u32_le!(mut p, base_layer); push_u32_le!(mut p, layer_cnt)
    push_u32_le!(mut p, ox); push_u32_le!(mut p, oy); push_u32_le!(mut p, oz); push_u32_le!(mut p, depth)
    @writer.push_raw_record!(cs.CMD_OP_COPY_BUFFER_TO_IMAGE2, 0_u16, p.as_bytes)
    true
  end

  pub def copy_image_to_buffer_ext!(
    src_img: UInt64, src_lay: UInt32, dst_buf: UInt64, dst_mem_raw: UInt64, w: UInt32, h: UInt32, aspect: UInt32,
    buf_off: UInt64, row_len: UInt32, img_h: UInt32, mip: UInt32, base_layer: UInt32, layer_cnt: UInt32,
    ox: UInt32, oy: UInt32, oz: UInt32, depth: UInt32
  ) -> Bool
    return false if @state != CMD_STATE_RECORDING || src_img == 0_u64 || dst_buf == 0_u64
    mut p = Array[UInt8].with_capacity(76_u64)
    push_u64_le!(mut p, src_img); push_u64_le!(mut p, dst_buf)
    push_u32_le!(mut p, src_lay); push_u32_le!(mut p, w); push_u32_le!(mut p, h); push_u32_le!(mut p, aspect)
    push_u64_le!(mut p, buf_off); push_u32_le!(mut p, row_len); push_u32_le!(mut p, img_h)
    push_u32_le!(mut p, mip); push_u32_le!(mut p, base_layer); push_u32_le!(mut p, layer_cnt)
    push_u32_le!(mut p, ox); push_u32_le!(mut p, oy); push_u32_le!(mut p, oz); push_u32_le!(mut p, depth)
    @writer.push_raw_record!(cs.CMD_OP_COPY_IMAGE_TO_BUFFER2, 0_u16, p.as_bytes)
    eff_d = if depth == 0_u32 then 1_u64 else depth.to_u64 end
    eff_l = if layer_cnt == 0_u32 then 1_u64 else layer_cnt.to_u64 end
    record_gpu_write!(dst_mem_raw, buf_off, w.to_u64 * h.to_u64 * eff_d * eff_l * 4_u64)
    true
  end

  pub def copy_image_ext!(
    src_img: UInt64, dst_img: UInt64, src_lay: UInt32, dst_lay: UInt32, w: UInt32, h: UInt32, aspect: UInt32,
    depth: UInt32, smip: UInt32, sbase: UInt32, slayers: UInt32, sx: UInt32, sy: UInt32, sz: UInt32,
    dmip: UInt32, dbase: UInt32, dlayers: UInt32, dx: UInt32, dy: UInt32, dz: UInt32
  ) -> Bool
    return false if @state != CMD_STATE_RECORDING || src_img == 0_u64 || dst_img == 0_u64
    mut p = Array[UInt8].with_capacity(88_u64)
    push_u64_le!(mut p, src_img); push_u64_le!(mut p, dst_img)
    push_u32_le!(mut p, src_lay); push_u32_le!(mut p, dst_lay)
    push_u32_le!(mut p, w); push_u32_le!(mut p, h); push_u32_le!(mut p, aspect); push_u32_le!(mut p, depth)
    push_u32_le!(mut p, smip); push_u32_le!(mut p, sbase); push_u32_le!(mut p, slayers)
    push_u32_le!(mut p, sx); push_u32_le!(mut p, sy); push_u32_le!(mut p, sz)
    push_u32_le!(mut p, dmip); push_u32_le!(mut p, dbase); push_u32_le!(mut p, dlayers)
    push_u32_le!(mut p, dx); push_u32_le!(mut p, dy); push_u32_le!(mut p, dz)
    @writer.push_raw_record!(cs.CMD_OP_COPY_IMAGE2, 0_u16, p.as_bytes)
    true
  end

  pub def blit_image_ext!(
    src_img: UInt64, dst_img: UInt64, src_lay: UInt32, dst_lay: UInt32,
    sw: UInt32, sh: UInt32, dw: UInt32, dh: UInt32, aspect: UInt32, filter: UInt32,
    sx0: UInt32, sy0: UInt32, sz0: UInt32, sx1: UInt32, sy1: UInt32, sz1: UInt32,
    dx0: UInt32, dy0: UInt32, dz0: UInt32, dx1: UInt32, dy1: UInt32, dz1: UInt32,
    smip: UInt32, dmip: UInt32, slayer: UInt32, dlayer: UInt32, layer_cnt: UInt32
  ) -> Bool
    return false if @state != CMD_STATE_RECORDING || src_img == 0_u64 || dst_img == 0_u64
    mut p = Array[UInt8].with_capacity(116_u64)
    push_u64_le!(mut p, src_img); push_u64_le!(mut p, dst_img)
    push_u32_le!(mut p, src_lay); push_u32_le!(mut p, dst_lay)
    push_u32_le!(mut p, sw); push_u32_le!(mut p, sh); push_u32_le!(mut p, dw); push_u32_le!(mut p, dh)
    push_u32_le!(mut p, aspect); push_u32_le!(mut p, filter)
    push_u32_le!(mut p, sx0); push_u32_le!(mut p, sy0); push_u32_le!(mut p, sz0)
    push_u32_le!(mut p, sx1); push_u32_le!(mut p, sy1); push_u32_le!(mut p, sz1)
    push_u32_le!(mut p, dx0); push_u32_le!(mut p, dy0); push_u32_le!(mut p, dz0)
    push_u32_le!(mut p, dx1); push_u32_le!(mut p, dy1); push_u32_le!(mut p, dz1)
    push_u32_le!(mut p, smip); push_u32_le!(mut p, dmip)
    push_u32_le!(mut p, slayer); push_u32_le!(mut p, dlayer); push_u32_le!(mut p, layer_cnt)
    @writer.push_raw_record!(cs.CMD_OP_BLIT_IMAGE2, 0_u16, p.as_bytes)
    true
  end

  pub def clear_color_image_ext!(
    img_h: UInt64, lay: UInt32, c0: UInt32, c1: UInt32, c2: UInt32, c3: UInt32,
    aspect: UInt32, base_mip: UInt32, level_cnt: UInt32, base_layer: UInt32, layer_cnt: UInt32
  ) -> Bool
    return false if @state != CMD_STATE_RECORDING || img_h == 0_u64
    mut p = Array[UInt8].with_capacity(48_u64)
    push_u64_le!(mut p, img_h); push_u32_le!(mut p, lay)
    push_u32_le!(mut p, c0); push_u32_le!(mut p, c1); push_u32_le!(mut p, c2); push_u32_le!(mut p, c3)
    push_u32_le!(mut p, aspect); push_u32_le!(mut p, base_mip); push_u32_le!(mut p, level_cnt)
    push_u32_le!(mut p, base_layer); push_u32_le!(mut p, layer_cnt)
    @writer.push_raw_record!(cs.CMD_OP_CLEAR_COLOR_IMAGE, 0_u16, p.as_bytes)
    true
  end

  pub def draw_indirect!(buf_h: UInt64, offset: UInt64, draw_cnt: UInt32, stride: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING || buf_h == 0_u64
    mut p = Array[UInt8].with_capacity(24_u64)
    push_u64_le!(mut p, buf_h); push_u64_le!(mut p, offset)
    push_u32_le!(mut p, draw_cnt); push_u32_le!(mut p, stride)
    @writer.push_raw_record!(cs.CMD_OP_DRAW_INDIRECT, 0_u16, p.as_bytes)
    true
  end

  pub def draw_indexed_indirect!(buf_h: UInt64, offset: UInt64, draw_cnt: UInt32, stride: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING || buf_h == 0_u64
    mut p = Array[UInt8].with_capacity(24_u64)
    push_u64_le!(mut p, buf_h); push_u64_le!(mut p, offset)
    push_u32_le!(mut p, draw_cnt); push_u32_le!(mut p, stride)
    @writer.push_raw_record!(cs.CMD_OP_DRAW_INDEXED_INDIRECT, 0_u16, p.as_bytes)
    true
  end

  pub def set_depth_bias!(const_bits: UInt32, clamp_bits: UInt32, slope_bits: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING
    mut p = Array[UInt8].with_capacity(12_u64)
    push_u32_le!(mut p, const_bits); push_u32_le!(mut p, clamp_bits); push_u32_le!(mut p, slope_bits)
    @writer.push_raw_record!(cs.CMD_OP_SET_DEPTH_BIAS, 0_u16, p.as_bytes)
    true
  end

  pub def set_blend_constants!(c0: UInt32, c1: UInt32, c2: UInt32, c3: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING
    mut p = Array[UInt8].with_capacity(16_u64)
    push_u32_le!(mut p, c0); push_u32_le!(mut p, c1); push_u32_le!(mut p, c2); push_u32_le!(mut p, c3)
    @writer.push_raw_record!(cs.CMD_OP_SET_BLEND_CONSTANTS, 0_u16, p.as_bytes)
    true
  end

  pub def set_stencil_mask_ref!(kind: UInt32, face: UInt32, val: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING
    mut p = Array[UInt8].with_capacity(12_u64)
    push_u32_le!(mut p, kind); push_u32_le!(mut p, face); push_u32_le!(mut p, val)
    @writer.push_raw_record!(cs.CMD_OP_SET_STENCIL_MASK_REF, 0_u16, p.as_bytes)
    true
  end

  pub def set_line_width!(width_bits: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING
    mut p = Array[UInt8].with_capacity(4_u64)
    push_u32_le!(mut p, width_bits)
    @writer.push_raw_record!(cs.CMD_OP_SET_LINE_WIDTH, 0_u16, p.as_bytes)
    true
  end

  # Emits a pre-encoded HCMD record payload verbatim (used by staged extended transfer/blit/barrier/RP records).
  pub def push_raw_hcmd_record!(opcode: UInt16, payload: Bytes, dst_mem_raw: UInt64, write_len: UInt64) -> Bool
    return false if @state != CMD_STATE_RECORDING
    @writer.push_raw_record!(opcode, 0_u16, payload)
    if dst_mem_raw != 0_u64 && write_len > 0_u64
      record_gpu_write!(dst_mem_raw, 0_u64, write_len)
    end
    true
  end

  pub def fill_buffer!(
    dst_buf: UInt64,
    dst_mem_raw: UInt64,
    dst_off: UInt64,
    fill_size: UInt64,
    data: UInt32
  ) -> Bool
    return false if @state != CMD_STATE_RECORDING
    mut payload = Array[UInt8].with_capacity(32_u64)
    push_u64_le!(mut payload, dst_buf)
    push_u64_le!(mut payload, dst_off)
    push_u64_le!(mut payload, fill_size)
    push_u32_le!(mut payload, data)
    push_u32_le!(mut payload, 0_u32)
    @writer.push_raw_record!(cs.CMD_OP_FILL_BUFFER, 0_u16, payload.as_bytes)
    record_gpu_write!(dst_mem_raw, dst_off, fill_size)
    true
  end

  pub def update_buffer!(
    dst_buf: UInt64,
    dst_mem_raw: UInt64,
    dst_off: UInt64,
    data: Array[UInt8]
  ) -> Bool
    return false if @state != CMD_STATE_RECORDING
    # Vulkan spec limit: vkCmdUpdateBuffer <= 65536 bytes, multiple of 4
    return false if data.size > 65536_u64 || (data.size % 4_u64) != 0_u64
    mut payload = Array[UInt8].with_capacity(24_u64 + data.size)
    push_u64_le!(mut payload, dst_buf)
    push_u64_le!(mut payload, dst_off)
    push_u32_le!(mut payload, data.size.to_u32)
    push_u32_le!(mut payload, 0_u32)
    i: Size = 0_u64
    while i < data.size
      payload.push!(data[i])
      i += 1_u64
    end
    @writer.push_raw_record!(cs.CMD_OP_UPDATE_BUFFER, 0_u16, payload.as_bytes)
    record_gpu_write!(dst_mem_raw, dst_off, data.size.to_u64)
    true
  end

  pub def copy_query_pool_results!(
    query_pool: UInt64,
    first_query: UInt32,
    query_count: UInt32,
    dst_buf: UInt64,
    dst_mem_raw: UInt64,
    dst_off: UInt64,
    stride: UInt64,
    flags: UInt32
  ) -> Bool
    return false if @state != CMD_STATE_RECORDING
    mut payload = Array[UInt8].with_capacity(48_u64)
    push_u64_le!(mut payload, query_pool)
    push_u32_le!(mut payload, first_query)
    push_u32_le!(mut payload, query_count)
    push_u64_le!(mut payload, dst_buf)
    push_u64_le!(mut payload, dst_off)
    push_u64_le!(mut payload, stride)
    push_u32_le!(mut payload, flags)
    push_u32_le!(mut payload, 0_u32)
    @writer.push_raw_record!(cs.CMD_OP_COPY_QUERY_POOL_RESULTS, 0_u16, payload.as_bytes)
    write_bytes = if query_count > 0_u32 && stride > 0_u64
      query_count.to_u64 * stride
    else
      query_count.to_u64 * 8_u64
    end
    record_gpu_write!(dst_mem_raw, dst_off, write_bytes)
    true
  end

  # Gated on `sc.queue_supports_timestamps?(@queue_flags)` (`GRAPHICS | COMPUTE`).
  # On transfer-only queues, skips emitting the HCMD record and increments `timestamps_skipped`!
  pub def write_timestamp2!(stage_mask: UInt64, query_pool: UInt64, query: UInt32) -> Bool
    return false if @state != CMD_STATE_RECORDING
    if !sc.queue_supports_timestamps?(@queue_flags.to_u64)
      @timestamps_skipped += 1_u64
      return false
    end
    mut payload = Array[UInt8].with_capacity(24_u64)
    push_u64_le!(mut payload, stage_mask)
    push_u64_le!(mut payload, query_pool)
    push_u32_le!(mut payload, query)
    push_u32_le!(mut payload, 0_u32)
    @writer.push_raw_record!(cs.CMD_OP_WRITE_TIMESTAMP2, 0_u16, payload.as_bytes)
    true
  end

  pub def begin_rendering!(
    flags: UInt32,
    area_x: Int32,
    area_y: Int32,
    area_w: UInt32,
    area_h: UInt32,
    layer_count: UInt32
  ) -> Bool
    return false if @state != CMD_STATE_RECORDING
    @writer.mark_flag!(cs.HCMD_FLAG_DYNAMIC_RENDERING)
    mut payload = Array[UInt8].with_capacity(24_u64)
    push_u32_le!(mut payload, flags)
    push_u32_le!(mut payload, area_x.to_u32)
    push_u32_le!(mut payload, area_y.to_u32)
    push_u32_le!(mut payload, area_w)
    push_u32_le!(mut payload, area_h)
    push_u32_le!(mut payload, layer_count)
    @writer.push_raw_record!(cs.CMD_OP_BEGIN_RENDERING, 0_u16, payload.as_bytes)
    true
  end

  pub def end_rendering! -> Bool
    return false if @state != CMD_STATE_RECORDING
    empty = Array[UInt8].new
    @writer.push_raw_record!(cs.CMD_OP_END_RENDERING, 0_u16, empty.as_bytes)
    true
  end

  pub def set_viewports!(vps: Array[cs.CmdViewportPod]) -> Bool
    return false if @state != CMD_STATE_RECORDING
    @writer.push_viewports!(0_u16, vps)
    true
  end

  pub def splice_secondary!(
    secondary_hcmd: Bytes,
    secondary_writes: Array[GpuWriteRange]
  ) -> Result[Unit, String]
    return Err("recorder not in Recording state") if @state != CMD_STATE_RECORDING
    return Err("cannot execute secondary inside secondary") if @is_secondary
    match @writer.splice_secondary!(secondary_hcmd)
      when Ok(_) then
        i: Size = 0_u64
        while i < secondary_writes.size
          w = secondary_writes[i]
          record_gpu_write!(w.mem_handle_raw, w.offset, w.size)
          i += 1_u64
        end
        Ok(Unit)
      when Err(_) then
        Err("invalid secondary HCMD stream")
    end
  end

  # Transitions Recording -> Executable and returns a copy of the finalized HCMD byte buffer.
  pub def end_recording! -> Result[Array[UInt8], String]
    return Err("command buffer not recording") if @state != CMD_STATE_RECORDING
    return Err("lifecycle transition rejected") if !transition!(CMD_STATE_EXECUTABLE)
    finalized = @writer.finish!
    mut out = Array[UInt8].with_capacity(finalized.size)
    i: Size = 0_u64
    while i < finalized.size
      out.push!(finalized.byte_at(i))
      i += 1_u64
    end
    Ok(out)
  end

  # Applies all recorded exact GPU write ranges to the guest `GuestMemoryManager`.
  pub def apply_recorded_writes_to_memory!(mut mgr: mem.GuestMemoryManager) -> UInt64
    applied: UInt64 = 0_u64
    i: Size = 0_u64
    while i < @gpu_write_ranges.size
      w = @gpu_write_ranges[i]
      if mgr.mark_shadow_gpu_written!(w.mem_handle_raw, w.offset, w.size)
        applied += 1_u64
      end
      i += 1_u64
    end
    applied
  end
end

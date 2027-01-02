# Helios D3D12 UMD — Command Lists (3D/Compute/Copy) & Command Queue Execution (`no_alloc`)
# Owns:    UMD12-04 COMMAND_LIST_FUNCS_{3D,COMPUTE,COPY}, COMMAND_QUEUE_FUNCS_CORE
#          (ExecuteCommandLists flushing COHERENT_SHM + OP_VK_QUEUE_SUBMIT2 + 48B HeliosDmaPrivateData,
#          GetClockCalibration, GetTimestampFrequency).

module HeliosUmd12CmdList
no_alloc

import abi_types as uabi
import gpuva_tree as gva
import descriptors as desc
import barriers_render as br

# ============================================================================
# 1. Command List Types, Lifecycle States & Recorded Op Codes
# ============================================================================

pub const CMD_LIST_TYPE_DIRECT: UInt32 = 0_u32
pub const CMD_LIST_TYPE_BUNDLE: UInt32 = 1_u32
pub const CMD_LIST_TYPE_COMPUTE: UInt32 = 2_u32
pub const CMD_LIST_TYPE_COPY: UInt32 = 3_u32

pub const CMD_STATE_CLOSED: UInt32 = 0_u32
pub const CMD_STATE_RECORDING: UInt32 = 1_u32
pub const CMD_STATE_ERROR: UInt32 = 2_u32

pub const CMD_OP_NONE: UInt16 = 0_u16
pub const CMD_OP_DRAW: UInt16 = 1_u16
pub const CMD_OP_DRAW_INDEXED: UInt16 = 2_u16
pub const CMD_OP_DISPATCH: UInt16 = 3_u16
pub const CMD_OP_EXECUTE_INDIRECT: UInt16 = 4_u16
pub const CMD_OP_EXECUTE_BUNDLE: UInt16 = 5_u16
pub const CMD_OP_BARRIER: UInt16 = 6_u16
pub const CMD_OP_CLEAR_RTV: UInt16 = 7_u16
pub const CMD_OP_CLEAR_DSV: UInt16 = 8_u16
pub const CMD_OP_CLEAR_UAV: UInt16 = 9_u16
pub const CMD_OP_COPY_BUFFER: UInt16 = 10_u16
pub const CMD_OP_COPY_TEXTURE: UInt16 = 11_u16
pub const CMD_OP_COPY_RESOURCE: UInt16 = 12_u16
pub const CMD_OP_RESOLVE: UInt16 = 13_u16
pub const CMD_OP_BEGIN_RP: UInt16 = 14_u16
pub const CMD_OP_END_RP: UInt16 = 15_u16
pub const CMD_OP_PUSH_ROOT_VIEW: UInt16 = 16_u16
pub const CMD_OP_PUSH_CONSTANTS: UInt16 = 17_u16
pub const CMD_OP_QUERY: UInt16 = 18_u16
pub const CMD_OP_PREDICATION: UInt16 = 19_u16
pub const CMD_OP_SET_STATE: UInt16 = 20_u16

pub const CMD_LIST_RING_CAP: Int64 = 128
pub const HELIOS_TIMESTAMP_FREQ_HZ: UInt64 = 1_000_000_000_u64 # 1 GHz (1 ns ticks)

# ============================================================================
# 2. Formally Verified Command-List Capability & Submission Proofs
# ============================================================================

# Proves command opcode legality per D3D12 command list type (3D vs Compute vs Copy).
pub verified total def cmd_op_allowed_for_list_type?(list_type: UInt32, cmd_op: UInt16) -> ok: Bool
  ensures (list_type > CMD_LIST_TYPE_COPY ==> !ok)
  ensures ((list_type == CMD_LIST_TYPE_COPY && (cmd_op == CMD_OP_DRAW || cmd_op == CMD_OP_DISPATCH)) ==> !ok)
  ensures ((list_type == CMD_LIST_TYPE_COMPUTE && (cmd_op == CMD_OP_DRAW || cmd_op == CMD_OP_DRAW_INDEXED || cmd_op == CMD_OP_BEGIN_RP)) ==> !ok)

  return false if list_type > CMD_LIST_TYPE_COPY || cmd_op == CMD_OP_NONE
  if list_type == CMD_LIST_TYPE_DIRECT || list_type == CMD_LIST_TYPE_BUNDLE
    return true
  elsif list_type == CMD_LIST_TYPE_COMPUTE
    return cmd_op != CMD_OP_DRAW && cmd_op != CMD_OP_DRAW_INDEXED &&
           cmd_op != CMD_OP_CLEAR_RTV && cmd_op != CMD_OP_CLEAR_DSV &&
           cmd_op != CMD_OP_BEGIN_RP && cmd_op != CMD_OP_END_RP &&
           cmd_op != CMD_OP_RESOLVE
  end
  # CMD_LIST_TYPE_COPY
  cmd_op == CMD_OP_COPY_BUFFER || cmd_op == CMD_OP_COPY_TEXTURE ||
  cmd_op == CMD_OP_COPY_RESOURCE || cmd_op == CMD_OP_BARRIER ||
  cmd_op == CMD_OP_QUERY
end

# Proves monotonic host timeline semaphore milestone advancement on ExecuteCommandLists.
pub verified total def next_timeline_milestone(cur_val: UInt64) -> next_val: UInt64
  requires cur_val < UInt64::MAX
  ensures  next_val == cur_val + 1_u64
  ensures  next_val > cur_val

  cur_val + 1_u64
end

# ============================================================================
# 3. Command List & Command Queue State Structs (`no_alloc`)
# ============================================================================

pub struct RecordedCmd
  op: UInt16
  flags: UInt16
  arg0: UInt32
  arg1: UInt32
  arg2: UInt32
  arg3: UInt64
end

pub def empty_recorded_cmd -> RecordedCmd
  RecordedCmd.new(op: CMD_OP_NONE, flags: 0_u16, arg0: 0_u32, arg1: 0_u32, arg2: 0_u32, arg3: 0_u64)
end

pub struct CommandListState
  list_id: UInt32
  list_type: UInt32
  state: UInt32
  allocator_id: UInt32
  bound_pso_id: UInt32
  bound_gfx_root_sig: UInt32
  bound_comp_root_sig: UInt32
  bound_cbv_heap_id: UInt32
  bound_sampler_heap_id: UInt32
  primitive_topology: UInt32
  stencil_ref: UInt32
  predication_active: Bool
  split_barrier_active: Bool
  coherent_shm_dirty_bytes: UInt64
  render_pass: br.DynamicRenderPassState
  cmd_count: UInt32
  cmds: FixedArray[RecordedCmd, 128]
end

pub def command_list_new(list_id: UInt32, list_type: UInt32, allocator_id: UInt32) -> CommandListState
  CommandListState.new(
    list_id: list_id,
    list_type: list_type,
    state: CMD_STATE_RECORDING,
    allocator_id: allocator_id,
    bound_pso_id: 0_u32,
    bound_gfx_root_sig: 0_u32,
    bound_comp_root_sig: 0_u32,
    bound_cbv_heap_id: 0_u32,
    bound_sampler_heap_id: 0_u32,
    primitive_topology: 4_u32, # TRIANGLELIST
    stencil_ref: 0_u32,
    predication_active: false,
    split_barrier_active: false,
    coherent_shm_dirty_bytes: 0_u64,
    render_pass: br.dynamic_render_pass_idle,
    cmd_count: 0_u32,
    cmds: FixedArray.filled(empty_recorded_cmd)
  )
end

def push_cmd!(mut cl: CommandListState, op: UInt16, a0: UInt32, a1: UInt32, a2: UInt32, a3: UInt64) -> Bool
  return false if cl.state != CMD_STATE_RECORDING
  return false if !cmd_op_allowed_for_list_type?(cl.list_type, op)
  return false if cl.cmd_count.to_i64 >= CMD_LIST_RING_CAP
  cl.cmds[cl.cmd_count.to_i64] = RecordedCmd.new(op: op, flags: 0_u16, arg0: a0, arg1: a1, arg2: a2, arg3: a3)
  cl.cmd_count += 1_u32
  true
end

pub def cmd_list_reset!(mut cl: CommandListState, allocator_id: UInt32, initial_pso: UInt32) -> Bool
  return false if cl.state == CMD_STATE_RECORDING
  cl.state = CMD_STATE_RECORDING
  cl.allocator_id = allocator_id
  cl.bound_pso_id = initial_pso
  cl.cmd_count = 0_u32
  cl.coherent_shm_dirty_bytes = 0_u64
  cl.split_barrier_active = false
  cl.predication_active = false
  cl.render_pass = br.dynamic_render_pass_idle
  true
end

pub def cmd_list_close!(mut cl: CommandListState) -> Int32
  return uabi.E_INVALIDARG if cl.state != CMD_STATE_RECORDING
  return uabi.E_INVALIDARG if cl.render_pass.active
  cl.state = CMD_STATE_CLOSED
  uabi.S_OK
end

# ============================================================================
# 4. 3D, Compute & Copy Recording Operations (Zero BDA — GPUVA Tree Resolved)
# ============================================================================

pub def cmd_set_pipeline_state!(mut cl: CommandListState, pso_id: UInt32) -> Bool
  return false if !push_cmd!(mut cl, CMD_OP_SET_STATE, 1_u32, pso_id, 0_u32, 0_u64)
  cl.bound_pso_id = pso_id
  true
end

pub def cmd_set_descriptor_heaps!(mut cl: CommandListState, cbv_heap_id: UInt32, sampler_heap_id: UInt32) -> Bool
  return false if !push_cmd!(mut cl, CMD_OP_SET_STATE, 2_u32, cbv_heap_id, sampler_heap_id, 0_u64)
  cl.bound_cbv_heap_id = cbv_heap_id
  cl.bound_sampler_heap_id = sampler_heap_id
  true
end

pub def cmd_set_root_signature!(mut cl: CommandListState, is_compute: Bool, rs_id: UInt32) -> Bool
  return false if !push_cmd!(mut cl, CMD_OP_SET_STATE, 3_u32, rs_id, if is_compute then 1_u32 else 0_u32 end, 0_u64)
  if is_compute
    cl.bound_comp_root_sig = rs_id
  else
    cl.bound_gfx_root_sig = rs_id
  end
  true
end

# Resolves inline Root CBV/SRV/UAV via GPUVA AVL interval tree into Set 2 push_descriptor!
pub def cmd_set_inline_root_view!(
  mut cl: CommandListState,
  rs: desc.RootSignatureLayout,
  tree: gva.GpuVaIntervalTree,
  root_param_idx: UInt32,
  gpu_va: UInt64
) -> Bool
  upd = desc.resolve_inline_root_view(rs, tree, root_param_idx, gpu_va)
  return false if !upd.valid
  push_cmd!(mut cl, CMD_OP_PUSH_ROOT_VIEW, upd.set_index, upd.binding_index, upd.offset.to_u32, upd.vk_buffer)
end

pub def cmd_set_root_32bit_constants!(
  mut cl: CommandListState,
  root_param_idx: UInt32,
  num_values: UInt32,
  dest_offset_dwords: UInt32
) -> Bool
  return false if num_values == 0_u32 || num_values > desc.MAX_ROOT_SIGNATURE_DWORDS || dest_offset_dwords > desc.MAX_ROOT_SIGNATURE_DWORDS - num_values
  push_cmd!(mut cl, CMD_OP_PUSH_CONSTANTS, root_param_idx, num_values, dest_offset_dwords, 0_u64)
end

pub def cmd_draw_instanced!(mut cl: CommandListState, vertex_count: UInt32, instance_count: UInt32, start_v: UInt32) -> Bool
  push_cmd!(mut cl, CMD_OP_DRAW, vertex_count, instance_count, start_v, 0_u64)
end

pub def cmd_draw_indexed_instanced!(mut cl: CommandListState, index_count: UInt32, instance_count: UInt32, start_idx: UInt32) -> Bool
  push_cmd!(mut cl, CMD_OP_DRAW_INDEXED, index_count, instance_count, start_idx, 0_u64)
end

pub def cmd_dispatch!(mut cl: CommandListState, gx: UInt32, gy: UInt32, gz: UInt32) -> Bool
  return false if gx == 0_u32 || gy == 0_u32 || gz == 0_u32
  push_cmd!(mut cl, CMD_OP_DISPATCH, gx, gy, gz, 0_u64)
end

pub def cmd_execute_indirect!(
  mut cl: CommandListState,
  tree: gva.GpuVaIntervalTree,
  sig_id: UInt32,
  max_cmd_count: UInt32,
  arg_buf_va: UInt64
) -> Bool
  res = gva.gpuva_resolve(tree, arg_buf_va, 4_u64)
  return false if !res.found || max_cmd_count == 0_u32
  push_cmd!(mut cl, CMD_OP_EXECUTE_INDIRECT, sig_id, max_cmd_count, res.offset.to_u32, res.vk_buffer)
end

pub def cmd_execute_bundle!(mut cl: CommandListState, bundle_id: UInt32) -> Bool
  return false if cl.list_type != CMD_LIST_TYPE_DIRECT || bundle_id == 0_u32
  push_cmd!(mut cl, CMD_OP_EXECUTE_BUNDLE, bundle_id, 0_u32, 0_u32, 0_u64)
end

pub def cmd_resource_barrier!(
  mut cl: CommandListState,
  barrier_type: UInt32,
  flags: UInt32,
  resource_id: UInt32,
  subresource: UInt32,
  state_before: UInt32,
  state_after: UInt32
) -> br.Sync2BarrierDesc
  mut b = br.translate_resource_barrier(
    barrier_type, flags, resource_id, subresource, state_before, state_after, cl.split_barrier_active
  )
  return b if !b.valid
  if !push_cmd!(mut cl, CMD_OP_BARRIER, resource_id, b.old_layout, b.new_layout, b.dst_stage_mask)
    b.valid = false
    return b
  end
  if flags == br.BARRIER_FLAG_BEGIN_ONLY
    cl.split_barrier_active = true
  elsif flags == br.BARRIER_FLAG_END_ONLY
    cl.split_barrier_active = false
  end
  b
end

pub def cmd_begin_render_pass!(
  mut cl: CommandListState,
  color_count: UInt32,
  has_dsv: Bool,
  dsv_id: UInt32,
  width: UInt32,
  height: UInt32
) -> Bool
  return false if cl.state != CMD_STATE_RECORDING || !cmd_op_allowed_for_list_type?(cl.list_type, CMD_OP_BEGIN_RP) || cl.cmd_count.to_i64 >= CMD_LIST_RING_CAP
  return false if !br.begin_dynamic_render_pass!(mut cl.render_pass, color_count, has_dsv, dsv_id, width, height, 1_u32)
  push_cmd!(mut cl, CMD_OP_BEGIN_RP, color_count, width, height, dsv_id.to_u64)
end

pub def cmd_end_render_pass!(mut cl: CommandListState) -> Bool
  return false if cl.state != CMD_STATE_RECORDING || !cmd_op_allowed_for_list_type?(cl.list_type, CMD_OP_END_RP) || cl.cmd_count.to_i64 >= CMD_LIST_RING_CAP
  return false if !br.end_dynamic_render_pass!(mut cl.render_pass)
  push_cmd!(mut cl, CMD_OP_END_RP, 0_u32, 0_u32, 0_u32, 0_u64)
end

pub def cmd_copy_buffer_region!(
  mut cl: CommandListState,
  dst_res_id: UInt32,
  src_res_id: UInt32,
  byte_len: UInt64
) -> Bool
  return false if byte_len == 0_u64
  return false if !push_cmd!(mut cl, CMD_OP_COPY_BUFFER, dst_res_id, src_res_id, 0_u32, byte_len)
  cl.coherent_shm_dirty_bytes += byte_len
  true
end

pub def cmd_copy_texture_region!(mut cl: CommandListState, dst_res_id: UInt32, src_res_id: UInt32, byte_len: UInt64) -> Bool
  return false if byte_len == 0_u64
  return false if !push_cmd!(mut cl, CMD_OP_COPY_TEXTURE, dst_res_id, src_res_id, 0_u32, byte_len)
  cl.coherent_shm_dirty_bytes += byte_len
  true
end

pub def cmd_resolve_subresource!(mut cl: CommandListState, dst_res_id: UInt32, src_res_id: UInt32, dxgi_fmt: UInt32) -> Bool
  push_cmd!(mut cl, CMD_OP_RESOLVE, dst_res_id, src_res_id, dxgi_fmt, 0_u64)
end

pub def cmd_clear_rtv!(mut cl: CommandListState, rtv_id: UInt32) -> Bool
  push_cmd!(mut cl, CMD_OP_CLEAR_RTV, rtv_id, 0_u32, 0_u32, 0_u64)
end

pub def cmd_clear_dsv!(mut cl: CommandListState, dsv_id: UInt32, clear_flags: UInt32) -> Bool
  push_cmd!(mut cl, CMD_OP_CLEAR_DSV, dsv_id, clear_flags, 0_u32, 0_u64)
end

pub def cmd_clear_uav!(mut cl: CommandListState, uav_id: UInt32) -> Bool
  push_cmd!(mut cl, CMD_OP_CLEAR_UAV, uav_id, 0_u32, 0_u32, 0_u64)
end

pub def cmd_set_predication!(mut cl: CommandListState, enable: Bool, buf_id: UInt32) -> Bool
  return false if !push_cmd!(mut cl, CMD_OP_PREDICATION, if enable then 1_u32 else 0_u32 end, buf_id, 0_u32, 0_u64)
  cl.predication_active = enable
  true
end

# ============================================================================
# 5. Command Queue Execution (COHERENT_SHM Flush + OP_VK_QUEUE_SUBMIT2 + 48B Token)
# ============================================================================

pub struct CommandQueueState
  queue_id: UInt32
  queue_type: UInt32
  context_id: UInt32
  host_sem_id: UInt64
  timeline_value: UInt64
  kmd_sync_slot: UInt32
  total_submissions: UInt64
  total_shm_flushed_bytes: UInt64
  last_wire_opcode: UInt16
end

pub struct QueueSubmitPacket
  ok: Bool
  wire_opcode: UInt16
  flushed_shm_bytes: UInt64
  submitted_cmds: UInt32
  dma_token: uabi.HeliosDmaPrivateData
end

pub def command_queue_new(
  queue_id: UInt32,
  queue_type: UInt32,
  context_id: UInt32,
  host_sem_id: UInt64,
  kmd_sync_slot: UInt32
) -> CommandQueueState
  CommandQueueState.new(
    queue_id: queue_id,
    queue_type: queue_type,
    context_id: context_id,
    host_sem_id: host_sem_id,
    timeline_value: 0_u64,
    kmd_sync_slot: kmd_sync_slot,
    total_submissions: 0_u64,
    total_shm_flushed_bytes: 0_u64,
    last_wire_opcode: 0_u16
  )
end

# Executes a closed command list: flushes dirty COHERENT_SHM ranges, records OP_VK_QUEUE_SUBMIT2 (0x0200),
# advances timeline milestone, and emits the 48-byte HeliosDmaPrivateData token for KMD submission!
pub def queue_execute_command_list!(mut q: CommandQueueState, cl: CommandListState) -> QueueSubmitPacket
  empty_tok = uabi.HeliosDmaPrivateData.new(
    magic: uabi.HELIOS_DMA_PRIVATE_DATA_MAGIC,
    version: uabi.HELIOS_DMA_PRIVATE_DATA_VERSION,
    opcode: uabi.DMA_OP_SUBMIT_DMA_BATCH,
    flags: 0_u32,
    host_sem_id: 0_u64,
    target_val: 0_u64,
    global_surf_id: 0_u64,
    sync_slot: uabi.SYNC_SLOT_INVALID,
    context_id: q.context_id
  )
  if cl.state != CMD_STATE_CLOSED || q.timeline_value == UInt64::MAX
    return QueueSubmitPacket.new(ok: false, wire_opcode: 0_u16, flushed_shm_bytes: 0_u64, submitted_cmds: 0_u32, dma_token: empty_tok)
  end
  # D3D12 forbids submitting Bundles directly to any CommandQueue; Compute queues cannot execute Direct lists; Copy queues only execute Copy lists.
  if cl.list_type == CMD_LIST_TYPE_BUNDLE ||
     (q.queue_type == CMD_LIST_TYPE_COPY && cl.list_type != CMD_LIST_TYPE_COPY) ||
     (q.queue_type == CMD_LIST_TYPE_COMPUTE && cl.list_type == CMD_LIST_TYPE_DIRECT)
    return QueueSubmitPacket.new(ok: false, wire_opcode: 0_u16, flushed_shm_bytes: 0_u64, submitted_cmds: 0_u32, dma_token: empty_tok)
  end

  milestone = next_timeline_milestone(q.timeline_value)
  q.timeline_value = milestone
  q.total_submissions += 1_u64
  q.total_shm_flushed_bytes += cl.coherent_shm_dirty_bytes
  q.last_wire_opcode = uabi.OP_VK_QUEUE_SUBMIT2

  slot = if q.kmd_sync_slot >= uabi.SYNC_SLOT_KMD_MIN && q.kmd_sync_slot <= uabi.SYNC_SLOT_KMD_MAX
    q.kmd_sync_slot
  else
    uabi.SYNC_SLOT_INVALID
  end
  tok_flags = uabi.DMA_FLAG_WAIT_SEM | (if slot != uabi.SYNC_SLOT_INVALID then uabi.DMA_FLAG_SIGNAL_SLOT else 0_u32 end)
  tok = uabi.HeliosDmaPrivateData.new(
    magic: uabi.HELIOS_DMA_PRIVATE_DATA_MAGIC,
    version: uabi.HELIOS_DMA_PRIVATE_DATA_VERSION,
    opcode: uabi.DMA_OP_SUBMIT_DMA_BATCH,
    flags: tok_flags,
    host_sem_id: q.host_sem_id,
    target_val: milestone,
    global_surf_id: 0_u64,
    sync_slot: slot,
    context_id: q.context_id
  )
  QueueSubmitPacket.new(
    ok: true,
    wire_opcode: uabi.OP_VK_QUEUE_SUBMIT2,
    flushed_shm_bytes: cl.coherent_shm_dirty_bytes,
    submitted_cmds: cl.cmd_count,
    dma_token: tok
  )
end

pub def queue_get_timestamp_frequency(q: CommandQueueState) -> UInt64
  return 0_u64 if q.queue_id == 0_u32
  HELIOS_TIMESTAMP_FREQ_HZ
end

pub struct ClockCalibrationPair
  gpu_timestamp: UInt64
  cpu_timestamp: UInt64
end

pub def queue_get_clock_calibration(q: CommandQueueState, cpu_qpc: UInt64) -> ClockCalibrationPair
  gpu_ts = cpu_qpc + q.total_submissions * 1000_u64
  ClockCalibrationPair.new(gpu_timestamp: gpu_ts, cpu_timestamp: cpu_qpc)
end

# Helios D3D12 UMD — Monitored Fences, Cross-Process NT Handles & Separate DXGI 1.6.1 DDI (`no_alloc`)
# Owns:    UMD12-05 D3DDDI_MONITORED_FENCE + host VK_KHR_timeline_semaphore (0x0163/0x0164),
#          O(1) SHM GetCompletedValue, SetEventOnCompletion, OpenHeapAndResource (0x0160..0x0162),
#          and D3D12's separate DXGI1_6_1_DDI_BASE_FUNCTIONS (NEVER calling OP_WSI_PRESENT!).

module HeliosUmd12SyncDxgi
no_alloc

import abi_types as uabi
import caps_formats as caps
import device_funcs as devf
import cmd_list as cl

# ============================================================================
# 1. Monitored Fence State (KMD D3DDDI_MONITORED_FENCE + VK_KHR_timeline_semaphore)
# ============================================================================

pub struct MonitoredFenceState
  fence_id: UInt32
  sync_slot: UInt32
  host_sem_id: UInt64
  global_sync_id: UInt64
  shm_completed_value: UInt64
  pending_signal_value: UInt64
  pending_event_value: UInt64
  event_armed: Bool
  shared: Bool
  last_wire_opcode: UInt16
end

pub def monitored_fence_new(
  fence_id: UInt32,
  sync_slot: UInt32,
  host_sem_id: UInt64,
  initial_val: UInt64,
  shared: Bool
) -> MonitoredFenceState
  MonitoredFenceState.new(
    fence_id: fence_id,
    sync_slot: sync_slot,
    host_sem_id: host_sem_id,
    global_sync_id: 0_u64,
    shm_completed_value: initial_val,
    pending_signal_value: initial_val,
    pending_event_value: 0_u64,
    event_armed: false,
    shared: shared,
    last_wire_opcode: 0_u16
  )
end

# Verified KMD/UMD sync slot range check (0..319 UMD, 320..383 KMD monitored fences; never >= 384 WSI).
pub verified total def monitored_fence_slot_valid?(sync_slot: UInt32) -> ok: Bool
  ensures ok == (sync_slot <= uabi.SYNC_SLOT_KMD_MAX)

  sync_slot <= uabi.SYNC_SLOT_KMD_MAX
end

# Verified O(1) fence completion check & monotonic advance predicate.
pub verified total def fence_value_reached?(completed: UInt64, target: UInt64) -> reached: Bool
  ensures reached == (completed >= target)

  completed >= target
end

pub verified total def fence_signal_monotonic?(current_val: UInt64, new_val: UInt64) -> ok: Bool
  ensures ok == (new_val >= current_val)

  new_val >= current_val
end

# O(1) SHM read of completed value (0 host RPCs!).
pub def fence_get_completed_value(f: MonitoredFenceState) -> UInt64
  f.shm_completed_value
end

pub def fence_signal_cpu!(mut f: MonitoredFenceState, value: UInt64) -> Int32
  return uabi.E_INVALIDARG if !fence_signal_monotonic?(f.shm_completed_value, value)
  f.shm_completed_value = value
  if value > f.pending_signal_value
    f.pending_signal_value = value
  end
  if f.event_armed && fence_value_reached?(f.shm_completed_value, f.pending_event_value)
    f.event_armed = false
  end
  uabi.S_OK
end

pub def fence_signal_gpu!(mut f: MonitoredFenceState, value: UInt64) -> uabi.HeliosDmaPrivateData
  if value > f.pending_signal_value
    f.pending_signal_value = value
  end
  slot = if f.sync_slot >= uabi.SYNC_SLOT_KMD_MIN && f.sync_slot <= uabi.SYNC_SLOT_KMD_MAX
    f.sync_slot
  else
    uabi.SYNC_SLOT_INVALID
  end
  uabi.HeliosDmaPrivateData.new(
    magic: uabi.HELIOS_DMA_PRIVATE_DATA_MAGIC,
    version: uabi.HELIOS_DMA_PRIVATE_DATA_VERSION,
    opcode: uabi.DMA_OP_SIGNAL_FENCE,
    flags: uabi.DMA_FLAG_WAIT_SEM | (if slot != uabi.SYNC_SLOT_INVALID then uabi.DMA_FLAG_SIGNAL_SLOT else 0_u32 end),
    host_sem_id: f.host_sem_id,
    target_val: value,
    global_surf_id: 0_u64,
    sync_slot: slot,
    context_id: f.fence_id
  )
end

# Returns true if event should fire immediately (already reached), false if armed for async wakeup.
pub def fence_set_event_on_completion!(mut f: MonitoredFenceState, target_val: UInt64) -> Bool
  if fence_value_reached?(f.shm_completed_value, target_val)
    f.event_armed = false
    return true
  end
  f.pending_event_value = target_val
  f.event_armed = true
  false
end

# Exports or imports a shared fence via SharedSyncTable opcodes 0x0163 / 0x0164.
pub def fence_export_shared_sync!(mut f: MonitoredFenceState, global_sync_id: UInt64) -> UInt16
  return 0_u16 if !f.shared || global_sync_id == 0_u64
  f.global_sync_id = global_sync_id
  f.last_wire_opcode = uabi.OP_VK_EXPORT_SHARED_SYNC
  uabi.OP_VK_EXPORT_SHARED_SYNC
end

pub def fence_import_shared_sync!(mut f: MonitoredFenceState, global_sync_id: UInt64) -> UInt16
  return 0_u16 if global_sync_id == 0_u64
  f.shared = true
  f.global_sync_id = global_sync_id
  f.last_wire_opcode = uabi.OP_VK_IMPORT_SHARED_SYNC
  uabi.OP_VK_IMPORT_SHARED_SYNC
end

# ============================================================================
# 2. Cross-Process NT Handle OpenHeapAndResource (SharedResourceTable 0x0160..0x0162)
# ============================================================================

pub struct SharedOpenResult
  hr: Int32
  resource_id: UInt32
  wire_opcode: UInt16
  global_surf_id: UInt64
end

# Opens a cross-process NT-handle shared resource using the frozen 64B HeliosUmdPrivateDriverData.
pub def open_shared_heap_and_resource!(
  mut dev: devf.DeviceState,
  priv: uabi.HeliosUmdPrivateDriverData
) -> SharedOpenResult
  fail = SharedOpenResult.new(hr: uabi.E_INVALIDARG, resource_id: 0_u32, wire_opcode: 0_u16, global_surf_id: 0_u64)
  if !uabi.umd_private_data_valid?(priv.magic, priv.version, priv.width, priv.height, priv.sample_count, priv.allocation_size)
    return fail
  end
  return fail if priv.global_surf_id == 0_u64 || caps.dxgi_format_to_vk(priv.dxgi_format) == 0_u32
  rid = devf.device_create_resource!(
    mut dev,
    0_u32,
    devf.RES_DIM_TEXTURE2D,
    priv.width.to_u64,
    priv.height,
    if priv.depth_or_layers == 0_u32 then 1_u32 else priv.depth_or_layers end,
    if priv.mip_levels == 0_u32 then 1_u32 else priv.mip_levels end,
    priv.dxgi_format,
    priv.sample_count,
    0_u32,
    priv.global_surf_id
  )
  return SharedOpenResult.new(hr: uabi.E_OUTOFMEMORY, resource_id: 0_u32, wire_opcode: 0_u16, global_surf_id: 0_u64) if rid == 0_u32
  SharedOpenResult.new(
    hr: uabi.S_OK,
    resource_id: rid,
    wire_opcode: uabi.OP_VK_IMPORT_SHARED_SURFACE,
    global_surf_id: priv.global_surf_id
  )
end

# ============================================================================
# 3. Separate D3D12 DXGI 1.6.1 DDI Base Functions (NEVER OP_WSI_PRESENT!)
# ============================================================================

pub const DXGI_RESIDENCY_FULLY_RESIDENT: UInt32 = 1_u32
pub const DXGI_OFFER_DISCARDED: UInt32 = 1_u32
pub const DXGI_OFFER_NOT_DISCARDED: UInt32 = 0_u32

pub struct Dxgi161State
  present_count: UInt64
  blt_count: UInt64
  mpo_present_count: UInt64
  rotate_count: UInt64
  resolve_shared_count: UInt64
  offered_resources: UInt32
  residency_trim_count: UInt32
  last_sync_opcode: UInt16
end

pub def dxgi161_state_new -> Dxgi161State
  Dxgi161State.new(
    present_count: 0_u64,
    blt_count: 0_u64,
    mpo_present_count: 0_u64,
    rotate_count: 0_u64,
    resolve_shared_count: 0_u64,
    offered_resources: 0_u32,
    residency_trim_count: 0_u32,
    last_sync_opcode: 0_u16
  )
end

pub struct DxgiPresentOutcome
  hr: Int32
  wire_opcode: UInt16
  dma_token: uabi.HeliosDmaPrivateData
end

# Formally proves WDDM UMD present path NEVER emits OP_WSI_PRESENT (0x0804);
# KMD is the sole owner of HPRS scanout (0xFFFF_0001) via HeliosDmaPrivateData!
pub verified total def dxgi_present_wire_opcode(has_shared_sync: Bool) -> op: UInt16
  ensures op != uabi.OP_WSI_PRESENT_FORBIDDEN
  ensures (has_shared_sync ==> op == uabi.OP_VK_SYNC_SHARED_SURFACE)
  ensures (!has_shared_sync ==> op == uabi.OP_VK_QUEUE_SUBMIT2)

  if has_shared_sync
    uabi.OP_VK_SYNC_SHARED_SURFACE
  else
    uabi.OP_VK_QUEUE_SUBMIT2
  end
end

pub def dxgi_present1!(
  mut dxgi: Dxgi161State,
  mut q: cl.CommandQueueState,
  global_surf_id: UInt64,
  flip_interval: UInt32,
  allow_tearing: Bool,
  is_mpo: Bool
) -> DxgiPresentOutcome
  if global_surf_id == 0_u64 || q.timeline_value == UInt64::MAX
    bad_tok = uabi.HeliosDmaPrivateData.new(
      magic: uabi.HELIOS_DMA_PRIVATE_DATA_MAGIC, version: uabi.HELIOS_DMA_PRIVATE_DATA_VERSION,
      opcode: uabi.DMA_OP_PRESENT_PRIMARY, flags: 0_u32,
      host_sem_id: 0_u64, target_val: 0_u64, global_surf_id: 0_u64,
      sync_slot: uabi.SYNC_SLOT_INVALID, context_id: q.context_id
    )
    return DxgiPresentOutcome.new(hr: uabi.E_INVALIDARG, wire_opcode: 0_u16, dma_token: bad_tok)
  end

  milestone = cl.next_timeline_milestone(q.timeline_value)
  q.timeline_value = milestone
  dxgi.present_count += 1_u64
  if is_mpo
    dxgi.mpo_present_count += 1_u64
  end
  wire_op = dxgi_present_wire_opcode(true)
  dxgi.last_sync_opcode = wire_op

  pflags = uabi.DMA_FLAG_WAIT_SEM |
           (if flip_interval == 0_u32 || allow_tearing then uabi.DMA_FLAG_FLIP_IMMEDIATE else uabi.DMA_FLAG_VSYNC end)
  tok = uabi.HeliosDmaPrivateData.new(
    magic: uabi.HELIOS_DMA_PRIVATE_DATA_MAGIC,
    version: uabi.HELIOS_DMA_PRIVATE_DATA_VERSION,
    opcode: uabi.DMA_OP_PRESENT_PRIMARY,
    flags: pflags,
    host_sem_id: q.host_sem_id,
    target_val: milestone,
    global_surf_id: global_surf_id,
    sync_slot: uabi.SYNC_SLOT_INVALID,
    context_id: q.context_id
  )
  DxgiPresentOutcome.new(hr: uabi.S_OK, wire_opcode: wire_op, dma_token: tok)
end

pub def dxgi_blt!(mut dxgi: Dxgi161State, src_res: UInt32, dst_res: UInt32) -> Int32
  return uabi.E_INVALIDARG if src_res == 0_u32 || dst_res == 0_u32
  dxgi.blt_count += 1_u64
  uabi.S_OK
end

# Atomically rotates swapchain backbuffer backing IDs in place (2..16 buffers).
pub def dxgi_rotate_resource_identities!(
  mut dxgi: Dxgi161State,
  mut handles: FixedArray[UInt64, 16],
  count: UInt32
) -> Int32
  return uabi.E_INVALIDARG if count < 2_u32 || count > 16_u32
  first = handles[0]
  i: UInt32 = 0_u32
  while i < count - 1_u32
    handles[i.to_i64] = handles[(i + 1_u32).to_i64]
    i += 1_u32
  end
  handles[(count - 1_u32).to_i64] = first
  dxgi.rotate_count += 1_u64
  uabi.S_OK
end

pub def dxgi_resolve_shared_resource!(mut dxgi: Dxgi161State, global_surf_id: UInt64) -> UInt16
  return 0_u16 if global_surf_id == 0_u64
  dxgi.resolve_shared_count += 1_u64
  dxgi.last_sync_opcode = uabi.OP_VK_SYNC_SHARED_SURFACE
  uabi.OP_VK_SYNC_SHARED_SURFACE
end

pub def dxgi_offer_resources1!(mut dxgi: Dxgi161State, count: UInt32) -> Int32
  return uabi.E_INVALIDARG if count == 0_u32
  dxgi.offered_resources += count
  uabi.S_OK
end

pub def dxgi_reclaim_resources1!(mut dxgi: Dxgi161State, count: UInt32) -> UInt32
  if count <= dxgi.offered_resources
    dxgi.offered_resources -= count
  else
    dxgi.offered_resources = 0_u32
  end
  DXGI_OFFER_NOT_DISCARDED
end

pub def dxgi_trim_residency_set!(mut dxgi: Dxgi161State) -> Int32
  dxgi.residency_trim_count += 1_u32
  uabi.S_OK
end

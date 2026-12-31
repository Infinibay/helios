# Helios Host — Real Headless Vulkan 1.3 Execution Engine Facade
# Owns:    VkExecDevice lifecycle, multi-queue/deferred out-of-order timeline submit, persistent HOST_VISIBLE maps, CB/fence ring, readback staging
# Flow:    session -> vk_exec -> {vk_device_init, vk_exec_objs, vk_exec_sync, vk_exec_wsi, vk_replay} -> libvulkan.so.1
# Failure: returns exact Vulkan VkResult codes on driver failure; always defers unmet timeline waits so queues & HTTP health never deadlock
# Debug:   HELIOS_DEBUG=gpu traces Vulkan execution, queue submit, and device fault diagnostics

module HeliosHostVkExec

import std.core.endian as endian
import std.os.ffi as ffi
import std.os.time as time
import helios_proto.codec as codec
import gpu_backend as gpu
import vk_abi as abi
import vk_structs as vs
import vk_device_init as dev_init
import vk_snapshot as vk_snap
import vk_exec_mem as vmem
import vk_exec_objs as vobjs
import vk_exec_sync as vsync
import vk_exec_wsi as vwsi
import vk_replay as replay
import vk_dxvk_replay as dxreplay

# ============================================================================
# 1. Public Re-Exports (`vk_abi`, `vk_structs`, `vk_replay`)
# ============================================================================

pub const VK_SUCCESS: Int32 = abi.VK_SUCCESS
pub const VK_NOT_READY: Int32 = abi.VK_NOT_READY
pub const VK_TIMEOUT: Int32 = abi.VK_TIMEOUT
pub const VK_EVENT_SET: Int32 = abi.VK_EVENT_SET
pub const VK_EVENT_RESET: Int32 = abi.VK_EVENT_RESET
pub const VK_INCOMPLETE: Int32 = abi.VK_INCOMPLETE
pub const VK_ERROR_OUT_OF_HOST_MEMORY: Int32 = abi.VK_ERROR_OUT_OF_HOST_MEMORY
pub const VK_ERROR_OUT_OF_DEVICE_MEMORY: Int32 = abi.VK_ERROR_OUT_OF_DEVICE_MEMORY
pub const VK_ERROR_INITIALIZATION_FAILED: Int32 = abi.VK_ERROR_INITIALIZATION_FAILED
pub const VK_ERROR_DEVICE_LOST: Int32 = abi.VK_ERROR_DEVICE_LOST
pub const VK_ERROR_EXTENSION_NOT_PRESENT: Int32 = abi.VK_ERROR_EXTENSION_NOT_PRESENT
pub const VK_ERROR_UNKNOWN: Int32 = abi.VK_ERROR_UNKNOWN

pub const VK_MEM_PROP_DEVICE_LOCAL: UInt32 = abi.VK_MEM_PROP_DEVICE_LOCAL
pub const VK_MEM_PROP_HOST_VISIBLE: UInt32 = abi.VK_MEM_PROP_HOST_VISIBLE
pub const VK_MEM_PROP_HOST_COHERENT: UInt32 = abi.VK_MEM_PROP_HOST_COHERENT
pub const VK_MEM_PROP_HOST_CACHED: UInt32 = abi.VK_MEM_PROP_HOST_CACHED
pub const VK_BUFFER_USAGE_TRANSFER_SRC: UInt32 = abi.VK_BUFFER_USAGE_TRANSFER_SRC
pub const VK_BUFFER_USAGE_TRANSFER_DST: UInt32 = abi.VK_BUFFER_USAGE_TRANSFER_DST
pub const VK_BUFFER_USAGE_UNIFORM_BUFFER: UInt32 = abi.VK_BUFFER_USAGE_UNIFORM_BUFFER
pub const VK_BUFFER_USAGE_STORAGE_BUFFER: UInt32 = abi.VK_BUFFER_USAGE_STORAGE_BUFFER
pub const VK_BUFFER_USAGE_INDEX_BUFFER: UInt32 = abi.VK_BUFFER_USAGE_INDEX_BUFFER
pub const VK_BUFFER_USAGE_VERTEX_BUFFER: UInt32 = abi.VK_BUFFER_USAGE_VERTEX_BUFFER
pub const VK_IMAGE_TILING_OPTIMAL: UInt32 = abi.VK_IMAGE_TILING_OPTIMAL
pub const VK_IMAGE_TILING_LINEAR: UInt32 = abi.VK_IMAGE_TILING_LINEAR
pub const VK_IMAGE_USAGE_TRANSFER_SRC: UInt32 = abi.VK_IMAGE_USAGE_TRANSFER_SRC
pub const VK_IMAGE_USAGE_TRANSFER_DST: UInt32 = abi.VK_IMAGE_USAGE_TRANSFER_DST
pub const VK_IMAGE_USAGE_SAMPLED: UInt32 = abi.VK_IMAGE_USAGE_SAMPLED
pub const VK_IMAGE_USAGE_STORAGE: UInt32 = abi.VK_IMAGE_USAGE_STORAGE
pub const VK_IMAGE_USAGE_COLOR_ATTACHMENT: UInt32 = abi.VK_IMAGE_USAGE_COLOR_ATTACHMENT
pub const VK_IMAGE_LAYOUT_UNDEFINED: UInt32 = abi.VK_IMAGE_LAYOUT_UNDEFINED
pub const VK_IMAGE_LAYOUT_GENERAL: UInt32 = abi.VK_IMAGE_LAYOUT_GENERAL
pub const VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL: UInt32 = abi.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
pub const VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL: UInt32 = abi.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
pub const VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: UInt32 = abi.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
pub const VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: UInt32 = abi.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL
pub const VK_IMAGE_ASPECT_COLOR_BIT: UInt32 = abi.VK_IMAGE_ASPECT_COLOR_BIT
pub const VK_FORMAT_R8G8B8A8_UNORM: UInt32 = abi.VK_FORMAT_R8G8B8A8_UNORM
pub const VK_FORMAT_B8G8R8A8_UNORM: UInt32 = abi.VK_FORMAT_B8G8R8A8_UNORM
pub const VK_SHADER_STAGE_VERTEX_BIT: UInt32 = abi.VK_SHADER_STAGE_VERTEX_BIT
pub const VK_SHADER_STAGE_FRAGMENT_BIT: UInt32 = abi.VK_SHADER_STAGE_FRAGMENT_BIT
pub const VK_SHADER_STAGE_COMPUTE_BIT: UInt32 = abi.VK_SHADER_STAGE_COMPUTE_BIT
pub const VK_PIPELINE_BIND_POINT_GRAPHICS: UInt32 = abi.VK_PIPELINE_BIND_POINT_GRAPHICS
pub const VK_PIPELINE_BIND_POINT_COMPUTE: UInt32 = abi.VK_PIPELINE_BIND_POINT_COMPUTE
pub const VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: UInt32 = abi.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
pub const VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: UInt32 = abi.VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
pub const VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: UInt32 = abi.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
pub const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: UInt32 = abi.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
pub const VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: UInt32 = abi.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
pub const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: UInt32 = abi.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC
pub const VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: UInt32 = abi.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
pub const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: UInt32 = abi.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
pub const VK_PIPELINE_STAGE_TRANSFER_BIT: UInt32 = abi.VK_PIPELINE_STAGE_TRANSFER_BIT
pub const VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: UInt32 = abi.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT
pub const VK_PIPELINE_STAGE_HOST_BIT: UInt32 = abi.VK_PIPELINE_STAGE_HOST_BIT
pub const VK_PIPELINE_STAGE_ALL_COMMANDS_BIT: UInt32 = abi.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT
pub const VK_ACCESS_SHADER_READ_BIT: UInt32 = abi.VK_ACCESS_SHADER_READ_BIT
pub const VK_ACCESS_SHADER_WRITE_BIT: UInt32 = abi.VK_ACCESS_SHADER_WRITE_BIT
pub const VK_ACCESS_TRANSFER_READ_BIT: UInt32 = abi.VK_ACCESS_TRANSFER_READ_BIT
pub const VK_ACCESS_TRANSFER_WRITE_BIT: UInt32 = abi.VK_ACCESS_TRANSFER_WRITE_BIT
pub const VK_ACCESS_HOST_READ_BIT: UInt32 = abi.VK_ACCESS_HOST_READ_BIT
pub const VK_ACCESS_MEMORY_READ_BIT: UInt32 = abi.VK_ACCESS_MEMORY_READ_BIT
pub const VK_ACCESS_MEMORY_WRITE_BIT: UInt32 = abi.VK_ACCESS_MEMORY_WRITE_BIT
pub const VK_SEMAPHORE_TYPE_BINARY: UInt32 = abi.VK_SEMAPHORE_TYPE_BINARY
pub const VK_SEMAPHORE_TYPE_TIMELINE: UInt32 = abi.VK_SEMAPHORE_TYPE_TIMELINE
pub const VK_SEMAPHORE_WAIT_ANY_BIT: UInt32 = abi.VK_SEMAPHORE_WAIT_ANY_BIT
pub const VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT: UInt32 = abi.VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT
pub const VK_QUERY_TYPE_OCCLUSION: UInt32 = abi.VK_QUERY_TYPE_OCCLUSION
pub const VK_QUERY_TYPE_TIMESTAMP: UInt32 = abi.VK_QUERY_TYPE_TIMESTAMP
pub const VK_GPIP_EXT_MAGIC: UInt32 = abi.VK_GPIP_EXT_MAGIC
pub const F32_MAX_LOD_1000_BITS: UInt32 = abi.F32_MAX_LOD_1000_BITS
pub const VK_WHOLE_SIZE: UInt64 = abi.VK_WHOLE_SIZE
pub const VK_HOST_WAIT_SLICE_NS: UInt64 = abi.VK_HOST_WAIT_SLICE_NS
pub const VK_MAX_HOST_QUEUES: UInt32 = abi.VK_MAX_HOST_QUEUES
pub const SUBMIT_RING_SIZE: UInt64 = abi.SUBMIT_RING_SIZE

pub type VkMemRequirements = abi.VkMemRequirements
pub type VkDeviceFaultSnapshot = abi.VkDeviceFaultSnapshot
pub type VkDescLayoutBinding = abi.VkDescLayoutBinding
pub type VkHandleMapEntry = abi.VkHandleMapEntry
pub type ExportedLinearSurface = abi.ExportedLinearSurface
pub type HcmdReplayStats = abi.HcmdReplayStats
pub type VkSemSubmitEntry = abi.VkSemSubmitEntry
pub type VkReplayTable = replay.VkReplayTable
pub type VkImageDesc = vs.VkImageDesc
pub type VkImageViewDesc = vs.VkImageViewDesc
pub type VkSamplerDesc = vs.VkSamplerDesc
pub type VkRenderPassDesc = vs.VkRenderPassDesc
pub type VkSpecMapEntry = vs.VkSpecMapEntry
pub type VkVertexBindingDesc = vs.VkVertexBindingDesc
pub type VkVertexAttrDesc = vs.VkVertexAttrDesc
pub type VkStencilOpDesc = vs.VkStencilOpDesc
pub type VkGraphicsPipelineDesc = vs.VkGraphicsPipelineDesc

pub def vk_buffer_copy_in_bounds?(src_off: UInt64, dst_off: UInt64, copy_size: UInt64, src_total: UInt64, dst_total: UInt64) -> Bool = abi.vk_buffer_copy_in_bounds?(src_off, dst_off, copy_size, src_total, dst_total)
pub def vk_image_extent_valid?(width: UInt32, height: UInt32, depth: UInt32) -> Bool = abi.vk_image_extent_valid?(width, height, depth)
pub def vk_dispatch_groups_valid?(gx: UInt32, gy: UInt32, gz: UInt32) -> Bool = abi.vk_dispatch_groups_valid?(gx, gy, gz)
pub def vk_memory_type_matches?(type_bits: UInt32, type_idx: UInt32, props: UInt32, req_flags: UInt32) -> Bool = abi.vk_memory_type_matches?(type_bits, type_idx, props, req_flags)
pub def vk_readback_buffer_bytes(width: UInt32, height: UInt32, bpp: UInt32) -> UInt64 = abi.vk_readback_buffer_bytes(width, height, bpp)
pub def vk_host_ptr_aligned?(addr: UInt64, min_align: UInt64) -> Bool = abi.vk_host_ptr_aligned?(addr, min_align)
pub def vk_stage_mask_nonzero(mask: UInt32) -> UInt32 = abi.vk_stage_mask_nonzero(mask)
pub def vk_select_memory_type(type_bits: UInt32, props: FixedArray[UInt32, 32], type_count: Size, req_flags: UInt32) -> Option[Size] = abi.vk_select_memory_type(type_bits, props, type_count, req_flags)
pub def vk_readback_rows_bytes(height: UInt32, row_bytes: UInt64) -> UInt64 = abi.vk_readback_rows_bytes(height, row_bytes)
pub def vk_driver_id_for_vendor(vendor_id: UInt32) -> Int32 = abi.vk_driver_id_for_vendor(vendor_id)
pub def vk_submit_ring_next(cursor: UInt64) -> UInt64 = abi.vk_submit_ring_next(cursor)
pub def vk_clamp_wait_slice_ns(timeout_ns: UInt64) -> UInt64 = abi.vk_clamp_wait_slice_ns(timeout_ns)
pub def vk_clamp_host_queue_count(avail: UInt32) -> UInt32 = abi.vk_clamp_host_queue_count(avail)
pub def vk_resolve_shm_host_ptr(shm_base: UInt64, shm_min_off: UInt64, shm_len: UInt64, raw_ptr_or_off: UInt64, size: UInt64) -> UInt64 = abi.vk_resolve_shm_host_ptr(shm_base, shm_min_off, shm_len, raw_ptr_or_off, size)

# ============================================================================
# 2. Core Device, Buffer, Memory & Command-Pool FFI (`libvulkan.so.1`)
# ============================================================================

extern_spec("vkexec", link: "vulkan")
  def destroy_instance(inst: RawPtr, p_alloc: RawPtr) as "vkDestroyInstance"
  def destroy_device(dev: RawPtr, p_alloc: RawPtr) as "vkDestroyDevice"
  def destroy_cmd_pool(dev: RawPtr, pool: UInt64, p_alloc: RawPtr) as "vkDestroyCommandPool"
  def alloc_cmd_buffers(dev: RawPtr, p_ai: RawPtr, p_cbs: RawPtr) -> Int32 as "vkAllocateCommandBuffers"
  def free_cmd_buffers(dev: RawPtr, pool: UInt64, cnt: UInt32, p_cbs: RawPtr) as "vkFreeCommandBuffers"
  def reset_cmd_buffer(cb: RawPtr, flags: UInt32) -> Int32 as "vkResetCommandBuffer"
end

# ============================================================================
# 3. `VkExecDevice` State & Lifecycle
# ============================================================================

struct PendingTlSubmit
  q_idx: UInt32
  cbs: Array[UInt64]
  waits: Array[abi.VkSemSubmitEntry]
  signals: Array[abi.VkSemSubmitEntry]
  guest_fence: UInt64
  ring_fence: UInt64
end

pub struct VkExecDevice
  alive: Bool
  gpu_index: UInt32
  device_name: String
  vendor_id: UInt32
  device_id: UInt32
  device_type: Int32
  driver_version: UInt32
  api_version: UInt32
  pipeline_cache_uuid: FixedArray[UInt8, 16]
  device_uuid: FixedArray[UInt8, 16]
  subgroup_size: UInt32
  min_imported_host_ptr_align: UInt64
  instance_raw: UInt64
  phys_dev_raw: UInt64
  device_raw: UInt64
  queue_raw: UInt64
  queue_count: UInt32
  queues_raw: FixedArray[UInt64, 4]
  queue_family_index: UInt32
  queue_flags: UInt32
  timestamp_valid_bits: UInt32
  queue_family_count: UInt32
  queue_family_flags: FixedArray[UInt32, 16]
  queue_family_counts: FixedArray[UInt32, 16]
  queue_family_ts_bits: FixedArray[UInt32, 16]
  cmd_pool: UInt64
  mem_type_count: UInt32
  mem_type_props: FixedArray[UInt32, 32]
  mem_type_heaps: FixedArray[UInt32, 32]
  mem_heap_count: UInt32
  mem_heap_sizes: FixedArray[UInt64, 16]
  mem_heap_flags: FixedArray[UInt32, 16]
  ext_memory_host_enabled: Bool
  ext_memory_fd_enabled: Bool
  ext_memory_dma_buf_enabled: Bool
  device_fault_enabled: Bool
  robustness2_enabled: Bool
  pfn_get_device_fault_info: UInt64
  pfn_get_mem_host_ptr_props: UInt64
  pfn_get_mem_fd_khr: UInt64
  coherent_shm_mem_type_index: UInt32
  coherent_mem_handles: Array[UInt64]
  mapped_mem_handles: Array[UInt64]
  mapped_mem_ptrs: Array[UInt64]
  timeline_sem_handles: Array[UInt64]
  pending_tl_submits: Array[PendingTlSubmit]
  submit_cbs: FixedArray[UInt64, 16]
  submit_fences: FixedArray[UInt64, 16]
  submit_owner_fence: FixedArray[UInt64, 16]
  submit_in_flight: FixedArray[Bool, 16]
  submit_cursor: UInt64
  readback_stg_buf: FixedArray[UInt64, 2]
  readback_stg_mem: FixedArray[UInt64, 2]
  readback_stg_cap: FixedArray[UInt64, 2]
  readback_fences: FixedArray[UInt64, 2]
  readback_in_flight: FixedArray[Bool, 2]
  bda_allowed: Bool
  conditional_rendering_enabled: Bool
  snapshot_data: vk_snap.VkHostSnapshotData
end

def copy_u64_arr(src: Array[UInt64]) -> Array[UInt64]
  mut out = Array[UInt64].with_capacity(src.size.to_u64)
  for i in 0_u64...src.size.to_u64
    out.push!(src[i])
  end
  out
end

def copy_sem_arr(src: Array[abi.VkSemSubmitEntry]) -> Array[abi.VkSemSubmitEntry]
  mut out = Array[abi.VkSemSubmitEntry].with_capacity(src.size.to_u64)
  for i in 0_u64...src.size.to_u64
    e = src[i]
    out.push!(abi.VkSemSubmitEntry.new(semaphore: e.semaphore, value: e.value, stage_mask: e.stage_mask))
  end
  out
end

impl VkExecDevice
  pub def empty -> VkExecDevice
    VkExecDevice.new(
      alive: false, gpu_index: 0_u32, device_name: "", vendor_id: 0_u32, device_id: 0_u32, device_type: 0_i32,
      driver_version: 0_u32, api_version: gpu.VK_API_VERSION_1_3, pipeline_cache_uuid: FixedArray.filled(0_u8),
      device_uuid: FixedArray.filled(0_u8), subgroup_size: 32_u32, min_imported_host_ptr_align: 4096_u64,
      instance_raw: 0_u64, phys_dev_raw: 0_u64, device_raw: 0_u64, queue_raw: 0_u64, queue_count: 1_u32,
      queues_raw: FixedArray.filled(0_u64), queue_family_index: 0_u32, queue_flags: 0_u32, timestamp_valid_bits: 0_u32,
      queue_family_count: 0_u32, queue_family_flags: FixedArray.filled(0_u32), queue_family_counts: FixedArray.filled(0_u32),
      queue_family_ts_bits: FixedArray.filled(0_u32), cmd_pool: 0_u64, mem_type_count: 0_u32,
      mem_type_props: FixedArray.filled(0_u32), mem_type_heaps: FixedArray.filled(0_u32), mem_heap_count: 0_u32,
      mem_heap_sizes: FixedArray.filled(0_u64), mem_heap_flags: FixedArray.filled(0_u32),
      ext_memory_host_enabled: false, ext_memory_fd_enabled: false, ext_memory_dma_buf_enabled: false,
      device_fault_enabled: false, robustness2_enabled: false,
      pfn_get_device_fault_info: 0_u64, pfn_get_mem_host_ptr_props: 0_u64, pfn_get_mem_fd_khr: 0_u64,
      coherent_shm_mem_type_index: 0_u32, coherent_mem_handles: Array[UInt64].new,
      mapped_mem_handles: Array[UInt64].new, mapped_mem_ptrs: Array[UInt64].new,
      timeline_sem_handles: Array[UInt64].new, pending_tl_submits: Array[PendingTlSubmit].new,
      submit_cbs: FixedArray.filled(0_u64), submit_fences: FixedArray.filled(0_u64),
      submit_owner_fence: FixedArray.filled(0_u64),
      submit_in_flight: FixedArray.filled(false), submit_cursor: 0_u64,
      readback_stg_buf: FixedArray.filled(0_u64), readback_stg_mem: FixedArray.filled(0_u64),
      readback_stg_cap: FixedArray.filled(0_u64), readback_fences: FixedArray.filled(0_u64),
      readback_in_flight: FixedArray.filled(false), bda_allowed: false, conditional_rendering_enabled: false,
      snapshot_data: vk_snap.VkHostSnapshotData.empty
    )
  end

  pub def open(requested_gpu_index: Option[UInt32], bda_allowed: Bool) -> Result[VkExecDevice, Int32]
    init = match dev_init.open_headless_vk_device(requested_gpu_index, bda_allowed)
      when Ok(r)   then r
      when Err(rc) then return Err(rc)
    end
    Ok(VkExecDevice.new(
      alive: true, gpu_index: init.gpu_index, device_name: init.device_name, vendor_id: init.vendor_id,
      device_id: init.device_id, device_type: init.device_type, driver_version: init.driver_version,
      api_version: init.api_version, pipeline_cache_uuid: init.pipeline_cache_uuid,
      device_uuid: init.device_uuid, subgroup_size: init.subgroup_size,
      min_imported_host_ptr_align: init.min_imported_host_ptr_align,
      instance_raw: init.instance_raw, phys_dev_raw: init.phys_dev_raw, device_raw: init.device_raw,
      queue_raw: init.queue_raw, queue_count: init.queue_count, queues_raw: init.queues_raw,
      queue_family_index: init.queue_family_index, queue_flags: init.queue_flags,
      timestamp_valid_bits: init.timestamp_valid_bits, queue_family_count: init.queue_family_count,
      queue_family_flags: init.queue_family_flags, queue_family_counts: init.queue_family_counts,
      queue_family_ts_bits: init.queue_family_ts_bits, cmd_pool: init.cmd_pool,
      mem_type_count: init.mem_type_count, mem_type_props: init.mem_type_props, mem_type_heaps: init.mem_type_heaps,
      mem_heap_count: init.mem_heap_count, mem_heap_sizes: init.mem_heap_sizes, mem_heap_flags: init.mem_heap_flags,
      ext_memory_host_enabled: init.ext_memory_host_enabled, ext_memory_fd_enabled: init.ext_memory_fd_enabled,
      ext_memory_dma_buf_enabled: init.ext_memory_dma_buf_enabled,
      device_fault_enabled: init.device_fault_enabled, robustness2_enabled: init.robustness2_enabled,
      pfn_get_device_fault_info: init.pfn_get_device_fault_info, pfn_get_mem_host_ptr_props: init.pfn_get_mem_host_ptr_props,
      pfn_get_mem_fd_khr: init.pfn_get_mem_fd_khr, coherent_shm_mem_type_index: init.coherent_shm_mem_type_index,
      coherent_mem_handles: Array[UInt64].new, mapped_mem_handles: Array[UInt64].new, mapped_mem_ptrs: Array[UInt64].new,
      timeline_sem_handles: Array[UInt64].new, pending_tl_submits: Array[PendingTlSubmit].new,
      submit_cbs: FixedArray.filled(0_u64), submit_fences: FixedArray.filled(0_u64),
      submit_owner_fence: FixedArray.filled(0_u64),
      submit_in_flight: FixedArray.filled(false), submit_cursor: 0_u64,
      readback_stg_buf: FixedArray.filled(0_u64), readback_stg_mem: FixedArray.filled(0_u64),
      readback_stg_cap: FixedArray.filled(0_u64), readback_fences: FixedArray.filled(0_u64),
      readback_in_flight: FixedArray.filled(false), bda_allowed: bda_allowed, conditional_rendering_enabled: init.conditional_rendering_enabled,
      snapshot_data: init.snapshot_data
    ))
  end

  pub def alive? -> Bool = @alive
  pub def device_name -> StrView = @device_name.as_str
  pub def gpu_index -> UInt32 = @gpu_index
  pub def device_uuid -> FixedArray[UInt8, 16] = @device_uuid
  pub def subgroup_size -> UInt32 = @subgroup_size
  pub def min_imported_host_ptr_align -> UInt64 = @min_imported_host_ptr_align
  pub def host_queue_count -> UInt32 = @queue_count
  pub def is_integrated_gpu? -> Bool = @alive && @device_type == gpu.VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU.to_i32
  pub def supports_timestamps? -> Bool = gpu.queue_supports_timestamps?(@queue_flags, @timestamp_valid_bits)
  pub def supports_external_memory_host? -> Bool = @ext_memory_host_enabled
  pub def supports_external_memory_fd? -> Bool = @ext_memory_fd_enabled && @pfn_get_mem_fd_khr != 0_u64
  pub def supports_device_fault? -> Bool = @device_fault_enabled && @pfn_get_device_fault_info != 0_u64
  pub def supports_conditional_rendering? -> Bool = @conditional_rendering_enabled
  pub def coherent_shm_memory_type_index -> UInt32 = @coherent_shm_mem_type_index

  pub def memory_type_flags(mem_type_idx: UInt32) -> UInt32
    if @alive && mem_type_idx < @mem_type_count && mem_type_idx < 32_u32 then @mem_type_props[mem_type_idx.to_int]
    elsif mem_type_idx == 0_u32 then abi.VK_MEM_PROP_DEVICE_LOCAL
    else abi.VK_MEM_PROP_HOST_VISIBLE | abi.VK_MEM_PROP_HOST_COHERENT end
  end

  pub def probed_format_count -> UInt64 = @snapshot_data.format_properties.size.to_u64
  pub def probed_extension_count -> UInt64 = @snapshot_data.supported_extensions.size.to_u64
  pub def probed_raw_limits_len -> UInt64 = @snapshot_data.raw_limits_bytes.size.to_u64

  pub def encode_physical_device_snapshot(mut w: codec.BinWriter, coherent_shm_enabled: Bool)
    dev_init.encode_physical_device_snapshot(
      mut w, @alive, @api_version, @driver_version, @vendor_id, @device_id, @device_type,
      @device_name.as_str, @pipeline_cache_uuid, @device_uuid, @subgroup_size,
      @min_imported_host_ptr_align,
      coherent_shm_enabled, @ext_memory_host_enabled,
      @coherent_shm_mem_type_index, @bda_allowed, @robustness2_enabled,
      @queue_family_count, @queue_family_flags, @queue_family_counts, @queue_family_ts_bits,
      @mem_type_count, @mem_type_props, @mem_type_heaps,
      @mem_heap_count, @mem_heap_sizes, @mem_heap_flags,
      @snapshot_data
    )
  end

  pub def device_ptr -> RawPtr = dev_ptr
  def dev_ptr -> RawPtr = abi.u64_to_raw(@device_raw)
  def queue_ptr -> RawPtr = abi.u64_to_raw(@queue_raw)

  def queue_ptr_for(q_idx: UInt32) -> RawPtr
    if @queue_count >= 2_u32
      q_u64 = @queues_raw[(q_idx % @queue_count).to_int]
      if q_u64 != 0_u64 then return abi.u64_to_raw(q_u64) end
    end
    queue_ptr
  end

  pub def destroy!
    return if !@alive
    @alive = false
    had_pending = @pending_tl_submits.size > 0
    @pending_tl_submits = Array[PendingTlSubmit].new
    dp = dev_ptr
    ip = abi.u64_to_raw(@instance_raw)
    if !had_pending
      _ = vsync.device_wait_idle!(dp)
    else
      for si in 0...16
        if @submit_in_flight[si]
          owner = if @submit_owner_fence[si] != 0_u64 then @submit_owner_fence[si] else @submit_fences[si] end
          if owner != 0_u64 then _ = vsync.wait_for_fence!(dp, owner, abi.VK_HOST_WAIT_SLICE_NS) end
        end
      end
    end
    trusted(reason: "destroying persistent maps, fences, staging buffers, command pool, VkDevice, and VkInstance") do
      for mi in 0_u64...@mapped_mem_handles.size.to_u64
        vmem.unmap_memory_raw!(dp, @mapped_mem_handles[mi])
      end
      for si in 0...16
        vsync.destroy_fence!(dp, @submit_fences[si])
      end
      for ri in 0...2
        vsync.destroy_fence!(dp, @readback_fences[ri])
        vmem.free_memory_raw!(dp, @readback_stg_mem[ri])
        vmem.destroy_buffer_raw!(dp, @readback_stg_buf[ri])
      end
      if @cmd_pool != 0_u64 then vkexec.destroy_cmd_pool(dp, @cmd_pool, Ffi.null) end
      vkexec.destroy_device(dp, Ffi.null)
      vkexec.destroy_instance(ip, Ffi.null)
    end
    @mapped_mem_handles = Array[UInt64].new; @mapped_mem_ptrs = Array[UInt64].new
    @submit_cbs = FixedArray.filled(0_u64); @submit_fences = FixedArray.filled(0_u64)
    @submit_owner_fence = FixedArray.filled(0_u64)
    @submit_in_flight = FixedArray.filled(false); @submit_cursor = 0_u64
    @readback_stg_buf = FixedArray.filled(0_u64); @readback_stg_mem = FixedArray.filled(0_u64)
    @readback_stg_cap = FixedArray.filled(0_u64); @readback_fences = FixedArray.filled(0_u64)
    @readback_in_flight = FixedArray.filled(false); @coherent_mem_handles = Array[UInt64].new
    @timeline_sem_handles = Array[UInt64].new; @queues_raw = FixedArray.filled(0_u64)
    @cmd_pool = 0_u64; @device_raw = 0_u64; @queue_raw = 0_u64; @instance_raw = 0_u64
  end

  # ---- Persistent Maps, Device Fault & Buffers/Memory ----

  def find_mapped_ptr(mem: UInt64) -> UInt64
    for i in 0_u64...@mapped_mem_handles.size.to_u64
      return @mapped_mem_ptrs[i] if @mapped_mem_handles[i] == mem
    end
    0_u64
  end

  def get_or_map_memory_ptr!(mem: UInt64) -> Result[UInt64, Int32]
    cached = find_mapped_ptr(mem)
    return Ok(cached) if cached != 0_u64
    mapped_u64 = match vmem.map_memory_whole_raw!(dev_ptr, mem) when Ok(p) then p when Err(e) then return Err(e) end
    if mapped_u64 != 0_u64
      @mapped_mem_handles.push!(mem); @mapped_mem_ptrs.push!(mapped_u64)
    end
    Ok(mapped_u64)
  end

  def unmap_cached_memory!(mem: UInt64)
    n = @mapped_mem_handles.size.to_u64
    for i in 0_u64...n
      if @mapped_mem_handles[i] == mem
        vmem.unmap_memory_raw!(dev_ptr, mem)
        last = n - 1_u64
        if i != last
          @mapped_mem_handles[i] = @mapped_mem_handles[last]
          @mapped_mem_ptrs[i] = @mapped_mem_ptrs[last]
        end
        _ = @mapped_mem_handles.pop!; _ = @mapped_mem_ptrs.pop!
        return
      end
    end
  end

  def is_memory_coherent?(mem: UInt64) -> Bool
    for i in 0_u64...@coherent_mem_handles.size.to_u64
      return true if @coherent_mem_handles[i] == mem
    end
    false
  end

  pub def find_memory_type_index(type_bits: UInt32, required_props: UInt32) -> Option[UInt32]
    match abi.vk_select_memory_type(type_bits, @mem_type_props, @mem_type_count.to_u64, required_props)
      when Some(idx) then Some(idx.to_u32)
      when None      then None
    end
  end

  pub def queue_wait_idle! -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    _ = flush_ready_deferred_submits!
    mut rc = vsync.queue_wait_idle!(queue_ptr)
    if rc == abi.VK_SUCCESS && @queue_count >= 2_u32
      for qi in 1_u32...@queue_count
        q_u64 = @queues_raw[qi.to_int]
        if q_u64 != 0_u64
          r_q = vsync.queue_wait_idle!(abi.u64_to_raw(q_u64))
          if r_q != abi.VK_SUCCESS then rc = r_q end
        end
      end
    end
    _ = retire_completed_submits!
    rc
  end

  pub def device_wait_idle! -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    _ = flush_ready_deferred_submits!
    vsync.device_wait_idle!(dev_ptr)
  end

  pub def query_device_fault_info! -> Result[abi.VkDeviceFaultSnapshot, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    return Err(abi.VK_ERROR_EXTENSION_NOT_PRESENT) if !supports_device_fault?
    Ok(vmem.query_device_fault_info_raw!(dev_ptr, @pfn_get_device_fault_info))
  end

  pub def query_host_pointer_memory_type_bits(host_ptr: UInt64) -> Result[UInt32, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    return Err(abi.VK_ERROR_EXTENSION_NOT_PRESENT) if !@ext_memory_host_enabled || @pfn_get_mem_host_ptr_props == 0_u64
    vmem.query_host_ptr_mem_type_bits_raw(dev_ptr, @pfn_get_mem_host_ptr_props, @min_imported_host_ptr_align, host_ptr)
  end

  pub def create_buffer!(size: UInt64, raw_usage: UInt32, flags: UInt32) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    vmem.create_buffer_raw!(dev_ptr, size, gpu.sanitize_buffer_usage(raw_usage, @conditional_rendering_enabled, @bda_allowed), flags)
  end

  pub def create_buffer_ext_shm!(size: UInt64, raw_usage: UInt32, flags: UInt32) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    vmem.create_buffer_ext_shm_raw!(dev_ptr, size, gpu.sanitize_buffer_usage(raw_usage, @conditional_rendering_enabled, @bda_allowed), flags)
  end

  pub def destroy_buffer!(buf: UInt64)
    if @alive && buf != 0_u64
      wait_in_flight_submits_if_busy!
      vmem.destroy_buffer_raw!(dev_ptr, buf)
    end
  end
  pub def get_buffer_mem_reqs(buf: UInt64) -> abi.VkMemRequirements = if @alive then vmem.get_buffer_mem_reqs_raw(dev_ptr, buf) else abi.VkMemRequirements.new(size: 0_u64, alignment: 1_u64, memory_type_bits: 0_u32) end

  pub def get_buffer_device_address(buf: UInt64) -> UInt64
    return 0_u64 if !@alive || !@bda_allowed || buf == 0_u64 || @api_version < abi.VK_API_VERSION_1_2
    vmem.get_buffer_device_address_raw(dev_ptr, buf)
  end

  def finish_allocated_memory!(mem_h: UInt64, mt_idx: UInt32, alloc_sz: UInt64, is_shm_import: Bool) -> UInt64
    mt_flags = @mem_type_props[mt_idx.to_int]
    if (mt_flags & abi.VK_MEM_PROP_HOST_COHERENT) != 0_u32 then @coherent_mem_handles.push!(mem_h) end
    if gpu.memory_requires_zero_init?((mt_flags & abi.VK_MEM_PROP_HOST_VISIBLE) != 0_u32, is_shm_import) && alloc_sz > 0_u64
      match get_or_map_memory_ptr!(mem_h)
        when Ok(mp)
          if mp != 0_u64
            trusted(reason: "zero-init HOST_VISIBLE allocation") do ffi.memset!(ffi.u64_to_ptr(mp), 0_u8, alloc_sz) end
            if !is_memory_coherent?(mem_h) then vmem.flush_mapped_range_raw!(dev_ptr, mem_h) end
          end
        when Err(_) then ()
      end
    end
    mem_h
  end

  pub def allocate_memory_with_flags!(size: UInt64, type_bits: UInt32, required_props: UInt32, host_import_ptr: UInt64, alloc_flags: UInt32) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    alloc_sz = if size == 0_u64 then 4096_u64 else size end
    mt_idx = match find_memory_type_index(type_bits, required_props)
      when Some(i) then i
      when None
        match find_memory_type_index(type_bits, 0_u32) when Some(j) then j when None then return Err(abi.VK_ERROR_OUT_OF_DEVICE_MEMORY) end
    end
    eff_align = if @min_imported_host_ptr_align >= 4096_u64 && @min_imported_host_ptr_align <= 65536_u64 then @min_imported_host_ptr_align else 4096_u64 end
    if host_import_ptr != 0_u64
      return Err(abi.VK_ERROR_EXTENSION_NOT_PRESENT) if !@ext_memory_host_enabled
      return Err(abi.VK_ERROR_UNKNOWN) if !abi.vk_host_ptr_aligned?(host_import_ptr, eff_align)
    end
    eff_flags = if @bda_allowed then alloc_flags else (alloc_flags & (0xFFFF_FFFF_u32 ^ abi.VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT)) end
    mem_h = match vmem.allocate_memory_raw!(dev_ptr, alloc_sz, mt_idx, host_import_ptr, eff_flags) when Ok(m) then m when Err(rc) then return Err(rc) end
    Ok(finish_allocated_memory!(mem_h, mt_idx, alloc_sz, host_import_ptr != 0_u64))
  end

  pub def allocate_memory!(size: UInt64, type_bits: UInt32, required_props: UInt32, host_import_ptr: UInt64) -> Result[UInt64, Int32]
    allocate_memory_with_flags!(size, type_bits, required_props, host_import_ptr, 0_u32)
  end

  pub def allocate_memory_dedicated_by_type!(size: UInt64, mem_type_idx: UInt32, alloc_flags: UInt32, ded_img: UInt64, ded_buf: UInt64) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    alloc_sz = if size == 0_u64 then 4096_u64 else size end
    mt_idx = if mem_type_idx < @mem_type_count && mem_type_idx < 32_u32 then mem_type_idx
    else match find_memory_type_index(0xFFFF_FFFF_u32, abi.VK_MEM_PROP_HOST_VISIBLE | abi.VK_MEM_PROP_HOST_COHERENT) when Some(i) then i when None then return Err(abi.VK_ERROR_OUT_OF_DEVICE_MEMORY) end end
    eff_flags = if @bda_allowed then alloc_flags else (alloc_flags & (0xFFFF_FFFF_u32 ^ abi.VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT)) end
    mem_h = match vmem.allocate_memory_dedicated_raw!(dev_ptr, alloc_sz, mt_idx, 0_u64, eff_flags, ded_img, ded_buf) when Ok(m) then m when Err(rc) then return Err(rc) end
    Ok(finish_allocated_memory!(mem_h, mt_idx, alloc_sz, false))
  end

  pub def allocate_memory_by_type_with_flags!(size: UInt64, mem_type_idx: UInt32, alloc_flags: UInt32) -> Result[UInt64, Int32]
    allocate_memory_dedicated_by_type!(size, mem_type_idx, alloc_flags, 0_u64, 0_u64)
  end

  pub def allocate_memory_by_type!(size: UInt64, mem_type_idx: UInt32) -> Result[UInt64, Int32] = allocate_memory_by_type_with_flags!(size, mem_type_idx, 0_u32)

  pub def free_memory!(mem: UInt64)
    return if !@alive || mem == 0_u64
    wait_in_flight_submits_if_busy!
    unmap_cached_memory!(mem)
    n = @coherent_mem_handles.size.to_u64
    for i in 0_u64...n
      if @coherent_mem_handles[i] == mem
        last = n - 1_u64
        if i != last then @coherent_mem_handles[i] = @coherent_mem_handles[last] end
        _ = @coherent_mem_handles.pop!
        break
      end
    end
    vmem.free_memory_raw!(dev_ptr, mem)
  end

  pub def bind_buffer_memory!(buf: UInt64, mem: UInt64, offset: UInt64) -> Int32 = if @alive then vmem.bind_buffer_memory_raw!(dev_ptr, buf, mem, offset) else abi.VK_ERROR_DEVICE_LOST end
  pub def bind_buffer_memory2!(buf: UInt64, mem: UInt64, offset: UInt64) -> Int32 = if @alive then vmem.bind_buffer_memory2_raw!(dev_ptr, buf, mem, offset) else abi.VK_ERROR_DEVICE_LOST end

  pub def write_memory_range_raw!(mem: UInt64, offset: UInt64, src_ptr: RawPtr, byte_len: UInt64) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    return abi.VK_SUCCESS if byte_len == 0_u64
    mp = match get_or_map_memory_ptr!(mem) when Ok(p) then p when Err(e) then return e end
    if mp != 0_u64
      trusted(reason: "zero-copy write to mapped VkDeviceMemory") do ffi.memmove!(ffi.u64_to_ptr(mp + offset), src_ptr, byte_len) end
      if !is_memory_coherent?(mem) then vmem.flush_mapped_range_raw!(dev_ptr, mem) end
    end
    abi.VK_SUCCESS
  end

  pub def write_memory_range!(mem: UInt64, offset: UInt64, data: Bytes) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    return abi.VK_SUCCESS if data.size == 0_u64
    write_memory_range_raw!(mem, offset, data.as_ptr, data.size)
  end

  pub def read_memory_range_raw_ptr!(mem: UInt64, offset: UInt64) -> Result[RawPtr, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    mp = match get_or_map_memory_ptr!(mem) when Ok(p) then p when Err(e) then return Err(e) end
    return Err(abi.VK_ERROR_UNKNOWN) if mp == 0_u64
    if !is_memory_coherent?(mem) then vmem.invalidate_mapped_range_raw!(dev_ptr, mem) end
    Ok(abi.u64_to_raw(mp + offset))
  end

  pub def read_memory_range!(mem: UInt64, offset: UInt64, byte_len: UInt64) -> Result[Array[UInt8], Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    return Ok(Array[UInt8].new) if byte_len == 0_u64
    mp = match get_or_map_memory_ptr!(mem) when Ok(p) then p when Err(e) then return Err(e) end
    if !is_memory_coherent?(mem) then vmem.invalidate_mapped_range_raw!(dev_ptr, mem) end
    mut out = Array[UInt8].filled(byte_len, 0_u8)
    if mp != 0_u64 then trusted(reason: "copying from mapped VkDeviceMemory") do ffi.memmove!(out.as_mut_ptr, ffi.u64_to_ptr(mp + offset), byte_len) end end
    Ok(take out)
  end

  # ---- Delegated Objects, Pipelines, RenderPasses & Framebuffers (`vk_exec_objs`) ----

  pub def create_image_ext!(desc: vs.VkImageDesc) -> Result[UInt64, Int32] = if @alive then vobjs.create_image_ext!(dev_ptr, desc) else Err(abi.VK_ERROR_DEVICE_LOST) end
  pub def create_image_2d!(width: UInt32, height: UInt32, vk_format: UInt32, usage: UInt32, tiling: UInt32) -> Result[UInt64, Int32]
    create_image_ext!(vs.VkImageDesc.new(width: width, height: height, depth: 1_u32, image_type: abi.VK_IMAGE_TYPE_2D, vk_format: vk_format, mip_levels: 1_u32, array_layers: 1_u32, samples: 1_u32, tiling: tiling, usage: usage, flags: 0_u32))
  end
  pub def destroy_image!(img: UInt64) = if @alive && img != 0_u64 then wait_in_flight_submits_if_busy!; vobjs.destroy_image!(dev_ptr, img) end
  pub def get_image_mem_reqs(img: UInt64) -> abi.VkMemRequirements = if @alive then vobjs.get_image_mem_reqs(dev_ptr, img) else abi.VkMemRequirements.new(size: 0_u64, alignment: 1_u64, memory_type_bits: 0_u32) end
  pub def bind_image_memory!(img: UInt64, mem: UInt64, offset: UInt64) -> Int32 = if @alive then vobjs.bind_image_memory!(dev_ptr, img, mem, offset) else abi.VK_ERROR_DEVICE_LOST end
  pub def bind_image_memory2!(img: UInt64, mem: UInt64, offset: UInt64) -> Int32 = if @alive then vobjs.bind_image_memory2!(dev_ptr, img, mem, offset) else abi.VK_ERROR_DEVICE_LOST end
  pub def create_image_view_ext!(desc: vs.VkImageViewDesc) -> Result[UInt64, Int32] = if @alive then vobjs.create_image_view_ext!(dev_ptr, desc) else Err(abi.VK_ERROR_DEVICE_LOST) end
  pub def create_image_view_2d!(img: UInt64, vk_format: UInt32, aspect_mask: UInt32) -> Result[UInt64, Int32]
    create_image_view_ext!(vs.VkImageViewDesc.new(image: img, view_type: abi.VK_IMAGE_VIEW_TYPE_2D, vk_format: vk_format, aspect_mask: aspect_mask, base_mip: 0_u32, level_count: 1_u32, base_layer: 0_u32, layer_count: 1_u32, swizzle_r: 0_u32, swizzle_g: 0_u32, swizzle_b: 0_u32, swizzle_a: 0_u32))
  end
  pub def destroy_image_view!(view: UInt64) = if @alive && view != 0_u64 then wait_in_flight_submits_if_busy!; vobjs.destroy_image_view!(dev_ptr, view) end
  pub def create_sampler_ext!(desc: vs.VkSamplerDesc) -> Result[UInt64, Int32] = if @alive then vobjs.create_sampler_ext!(dev_ptr, desc) else Err(abi.VK_ERROR_DEVICE_LOST) end
  pub def create_sampler_basic!(mag_filter: UInt32, min_filter: UInt32, addr_mode: UInt32) -> Result[UInt64, Int32]
    create_sampler_ext!(vs.VkSamplerDesc.new(mag_filter: mag_filter, min_filter: min_filter, addr_mode: addr_mode, mipmap_mode: 0_u32, min_lod_bits: 0_u32, max_lod_bits: abi.F32_MAX_LOD_1000_BITS))
  end
  pub def destroy_sampler!(samp: UInt64) = if @alive && samp != 0_u64 then wait_in_flight_submits_if_busy!; vobjs.destroy_sampler!(dev_ptr, samp) end
  pub def create_shader_module!(spirv_bytes: Bytes) -> Result[UInt64, Int32] = if @alive then vobjs.create_shader_module!(dev_ptr, spirv_bytes) else Err(abi.VK_ERROR_DEVICE_LOST) end
  pub def destroy_shader_module!(shmod: UInt64) = if @alive then vobjs.destroy_shader_module!(dev_ptr, shmod) end
  pub def create_descriptor_set_layout!(bindings: Array[abi.VkDescLayoutBinding]) -> Result[UInt64, Int32] = if @alive then vobjs.create_descriptor_set_layout!(dev_ptr, bindings) else Err(abi.VK_ERROR_DEVICE_LOST) end
  pub def destroy_descriptor_set_layout!(dsl: UInt64) = if @alive then vobjs.destroy_descriptor_set_layout!(dev_ptr, dsl) end
  pub def create_descriptor_pool!(max_sets: UInt32, desc_type: UInt32, desc_count: UInt32) -> Result[UInt64, Int32] = if @alive then vobjs.create_descriptor_pool!(dev_ptr, max_sets, desc_type, desc_count) else Err(abi.VK_ERROR_DEVICE_LOST) end
  pub def destroy_descriptor_pool!(pool: UInt64) = if @alive && pool != 0_u64 then wait_in_flight_submits_if_busy!; vobjs.destroy_descriptor_pool!(dev_ptr, pool) end
  pub def reset_descriptor_pool!(pool: UInt64) -> Int32 = if @alive then wait_in_flight_submits_if_busy!; vobjs.reset_descriptor_pool!(dev_ptr, pool) else abi.VK_ERROR_DEVICE_LOST end
  pub def allocate_descriptor_set!(pool: UInt64, set_layout: UInt64) -> Result[UInt64, Int32] = if @alive then vobjs.allocate_descriptor_set!(dev_ptr, pool, set_layout) else Err(abi.VK_ERROR_DEVICE_LOST) end
  pub def update_descriptor_set_buffer!(dst_set: UInt64, dst_binding: UInt32, desc_type: UInt32, buf: UInt64, offset: UInt64, range: UInt64) = if @alive then vobjs.update_descriptor_set_buffer!(dev_ptr, dst_set, dst_binding, desc_type, buf, offset, range) end
  pub def update_descriptor_set_image!(dst_set: UInt64, dst_binding: UInt32, desc_type: UInt32, sampler: UInt64, image_view: UInt64, image_layout: UInt32) = if @alive then vobjs.update_descriptor_set_image!(dev_ptr, dst_set, dst_binding, desc_type, sampler, image_view, image_layout) end
  pub def create_pipeline_layout!(set_layouts: Array[UInt64], push_stage_flags: UInt32, push_size: UInt32) -> Result[UInt64, Int32] = if @alive then vobjs.create_pipeline_layout!(dev_ptr, set_layouts, push_stage_flags, push_size) else Err(abi.VK_ERROR_DEVICE_LOST) end
  pub def destroy_pipeline_layout!(pl: UInt64) = if @alive && pl != 0_u64 then wait_in_flight_submits_if_busy!; vobjs.destroy_pipeline_layout!(dev_ptr, pl) end
  pub def create_compute_pipeline_ext!(shader_mod: UInt64, entry_name: StrView, layout: UInt64, spec_entries: Array[vs.VkSpecMapEntry], spec_data: Array[UInt8]) -> Result[UInt64, Int32] = if @alive then vobjs.create_compute_pipeline_ext!(dev_ptr, shader_mod, entry_name, layout, spec_entries, spec_data) else Err(abi.VK_ERROR_DEVICE_LOST) end
  pub def create_compute_pipeline!(shader_mod: UInt64, entry_name: StrView, layout: UInt64) -> Result[UInt64, Int32] = create_compute_pipeline_ext!(shader_mod, entry_name, layout, Array[vs.VkSpecMapEntry].new, Array[UInt8].new)
  pub def create_graphics_pipeline_ext!(desc: vs.VkGraphicsPipelineDesc) -> Result[UInt64, Int32] = if @alive then vobjs.create_graphics_pipeline_ext!(dev_ptr, desc) else Err(abi.VK_ERROR_DEVICE_LOST) end
  pub def create_graphics_pipeline!(vert_mod: UInt64, frag_mod: UInt64, entry_name: StrView, layout: UInt64, render_pass: UInt64) -> Result[UInt64, Int32] = create_graphics_pipeline_ext!(vs.default_graphics_pipeline_desc(vert_mod, frag_mod, entry_name, layout, render_pass))
  pub def destroy_pipeline!(pipe: UInt64) = if @alive && pipe != 0_u64 then wait_in_flight_submits_if_busy!; vobjs.destroy_pipeline!(dev_ptr, pipe) end
  pub def create_render_pass_ext!(desc: vs.VkRenderPassDesc) -> Result[UInt64, Int32] = if @alive then vobjs.create_render_pass_ext!(dev_ptr, desc) else Err(abi.VK_ERROR_DEVICE_LOST) end
  pub def create_color_render_pass!(vk_format: UInt32, final_layout: UInt32) -> Result[UInt64, Int32]
    create_render_pass_ext!(vs.VkRenderPassDesc.new(color_format: vk_format, color_final_layout: final_layout, color_load_op: 1_u32, color_store_op: 0_u32, color_initial_layout: abi.VK_IMAGE_LAYOUT_UNDEFINED, depth_format: 0_u32, depth_load_op: 1_u32, depth_store_op: 0_u32, stencil_load_op: 2_u32, stencil_store_op: 1_u32, samples: 1_u32, depth_final_layout: abi.VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL))
  end
  pub def destroy_render_pass!(rp: UInt64) = if @alive && rp != 0_u64 then wait_in_flight_submits_if_busy!; vobjs.destroy_render_pass!(dev_ptr, rp) end
  pub def create_framebuffer_ext!(render_pass: UInt64, attachment_views: Array[UInt64], width: UInt32, height: UInt32, layers: UInt32) -> Result[UInt64, Int32] = if @alive then vobjs.create_framebuffer_ext!(dev_ptr, render_pass, attachment_views, width, height, layers) else Err(abi.VK_ERROR_DEVICE_LOST) end
  pub def create_framebuffer!(render_pass: UInt64, attachment_view: UInt64, width: UInt32, height: UInt32) -> Result[UInt64, Int32]
    mut av = Array[UInt64].with_capacity(1_u64); av.push!(attachment_view)
    create_framebuffer_ext!(render_pass, av, width, height, 1_u32)
  end
  pub def destroy_framebuffer!(fb: UInt64) = if @alive && fb != 0_u64 then wait_in_flight_submits_if_busy!; vobjs.destroy_framebuffer!(dev_ptr, fb) end

  # ---- Fences, Semaphores (Always-Defer Unmet Timeline DAG), Events & QueryPools ----

  pub def create_fence!(signaled: Bool) -> Result[UInt64, Int32] = if @alive then vsync.create_fence!(dev_ptr, signaled) else Err(abi.VK_ERROR_DEVICE_LOST) end
  pub def destroy_fence!(fence: UInt64) = if @alive then vsync.destroy_fence!(dev_ptr, fence) end
  pub def reset_fence!(fence: UInt64) -> Int32 = if @alive then vsync.reset_fence!(dev_ptr, fence) else abi.VK_ERROR_DEVICE_LOST end
  pub def get_fence_status(fence: UInt64) -> Int32 = if @alive then vsync.get_fence_status(dev_ptr, fence) else abi.VK_ERROR_DEVICE_LOST end

  pub def wait_for_fence!(fence: UInt64, timeout_ns: UInt64) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    mut arr = Array[UInt64].with_capacity(1_u64); arr.push!(fence)
    wait_for_fences!(arr, true, timeout_ns)
  end

  pub def wait_for_fences!(fences: Array[UInt64], wait_all: Bool, timeout_ns: UInt64) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    _ = flush_ready_deferred_submits!
    return vsync.wait_for_fences!(dev_ptr, fences, wait_all, timeout_ns) if @pending_tl_submits.size == 0
    deadline = time.monotonic_ns + timeout_ns.to_int
    while true
      _ = flush_ready_deferred_submits!
      now = time.monotonic_ns
      rem = if now >= deadline then 0_u64 else (deadline - now).to_u64 end
      slice = if @pending_tl_submits.size > 0 && rem > 1_000_000_u64 then 1_000_000_u64 else rem end
      rc = vsync.wait_for_fences!(dev_ptr, fences, wait_all, slice)
      return rc if rc != abi.VK_TIMEOUT || now >= deadline
    end
    abi.VK_TIMEOUT
  end

  pub def create_semaphore_typed!(is_timeline: Bool, initial_val: UInt64) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    sh = match vsync.create_semaphore_typed!(dev_ptr, is_timeline, initial_val) when Ok(s) then s when Err(e) then return Err(e) end
    if is_timeline && sh != 0_u64 then @timeline_sem_handles.push!(sh) end
    Ok(sh)
  end

  pub def create_semaphore! -> Result[UInt64, Int32] = create_semaphore_typed!(false, 0_u64)

  pub def destroy_semaphore!(sem: UInt64)
    return if !@alive || sem == 0_u64
    n = @timeline_sem_handles.size.to_u64
    for i in 0_u64...n
      if @timeline_sem_handles[i] == sem
        last = n - 1_u64
        if i != last then @timeline_sem_handles[i] = @timeline_sem_handles[last] end
        _ = @timeline_sem_handles.pop!
        break
      end
    end
    vsync.destroy_semaphore!(dev_ptr, sem)
  end

  def is_timeline_semaphore?(sem: UInt64) -> Bool
    for i in 0_u64...@timeline_sem_handles.size.to_u64
      return true if @timeline_sem_handles[i] == sem
    end
    false
  end

  def has_unmet_timeline_wait?(waits: Array[abi.VkSemSubmitEntry]) -> Bool
    for i in 0_u64...waits.size.to_u64
      sh = waits[i].semaphore
      if is_timeline_semaphore?(sh)
        match vsync.get_semaphore_counter_value(dev_ptr, sh)
          when Ok(cur) then return true if cur < waits[i].value
          when Err(_)  then ()
        end
      end
    end
    false
  end

  pub def flush_ready_deferred_submits! -> UInt64
    return 0_u64 if !@alive || @pending_tl_submits.size == 0
    mut flushed: UInt64 = 0_u64
    mut progress = true
    while progress && @pending_tl_submits.size > 0
      progress = false
      mut keep = Array[PendingTlSubmit].new
      for i in 0_u64...@pending_tl_submits.size.to_u64
        if !has_unmet_timeline_wait?(@pending_tl_submits[i].waits)
          q_ptr = queue_ptr_for(@pending_tl_submits[i].q_idx)
          gf = @pending_tl_submits[i].guest_fence
          rf = @pending_tl_submits[i].ring_fence
          if gf != 0_u64
            r1 = vsync.submit_cbs_with_semaphores_on_queue_raw!(@api_version, q_ptr, @pending_tl_submits[i].cbs, @pending_tl_submits[i].waits, @pending_tl_submits[i].signals, gf)
            if r1 == abi.VK_SUCCESS && rf != 0_u64 then _ = vsync.submit_cbs_with_semaphores_on_queue_raw!(@api_version, q_ptr, Array[UInt64].new, Array[abi.VkSemSubmitEntry].new, Array[abi.VkSemSubmitEntry].new, rf) end
          else
            _ = vsync.submit_cbs_with_semaphores_on_queue_raw!(@api_version, q_ptr, @pending_tl_submits[i].cbs, @pending_tl_submits[i].waits, @pending_tl_submits[i].signals, rf)
          end
          flushed += 1_u64
          progress = true
        else
          keep.push!(PendingTlSubmit.new(
            q_idx: @pending_tl_submits[i].q_idx, cbs: copy_u64_arr(@pending_tl_submits[i].cbs),
            waits: copy_sem_arr(@pending_tl_submits[i].waits), signals: copy_sem_arr(@pending_tl_submits[i].signals),
            guest_fence: @pending_tl_submits[i].guest_fence, ring_fence: @pending_tl_submits[i].ring_fence
          ))
        end
      end
      @pending_tl_submits = take keep
    end
    flushed
  end

  pub def signal_semaphore!(sem: UInt64, val: UInt64) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    rc = vsync.signal_semaphore!(dev_ptr, sem, val)
    if rc == abi.VK_SUCCESS then _ = flush_ready_deferred_submits! end
    rc
  end

  pub def wait_semaphores!(sems: Array[UInt64], vals: Array[UInt64], flags: UInt32, timeout_ns: UInt64) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    _ = flush_ready_deferred_submits!
    return vsync.wait_semaphores_once!(dev_ptr, sems, vals, flags, timeout_ns) if @pending_tl_submits.size == 0
    deadline = time.monotonic_ns + timeout_ns.to_int
    while true
      _ = flush_ready_deferred_submits!
      now = time.monotonic_ns
      rem = if now >= deadline then 0_u64 else (deadline - now).to_u64 end
      slice = if @pending_tl_submits.size > 0 && rem > 1_000_000_u64 then 1_000_000_u64 else rem end
      rc = vsync.wait_semaphores_once!(dev_ptr, sems, vals, flags, slice)
      return rc if rc != abi.VK_TIMEOUT || now >= deadline
    end
    abi.VK_TIMEOUT
  end

  pub def get_semaphore_counter_value(sem: UInt64) -> Result[UInt64, Int32] = if @alive then vsync.get_semaphore_counter_value(dev_ptr, sem) else Err(abi.VK_ERROR_DEVICE_LOST) end
  pub def create_event! -> Result[UInt64, Int32] = if @alive then vsync.create_event!(dev_ptr) else Err(abi.VK_ERROR_DEVICE_LOST) end
  pub def destroy_event!(ev: UInt64) = if @alive && ev != 0_u64 then wait_in_flight_submits_if_busy!; vsync.destroy_event!(dev_ptr, ev) end
  pub def set_event!(ev: UInt64) -> Int32 = if @alive then vsync.set_event!(dev_ptr, ev) else abi.VK_ERROR_DEVICE_LOST end
  pub def reset_event!(ev: UInt64) -> Int32 = if @alive then vsync.reset_event!(dev_ptr, ev) else abi.VK_ERROR_DEVICE_LOST end
  pub def get_event_status(ev: UInt64) -> Int32 = if @alive then vsync.get_event_status(dev_ptr, ev) else abi.VK_ERROR_DEVICE_LOST end

  pub def create_query_pool_typed!(query_type: UInt32, query_count: UInt32) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    if query_type == abi.VK_QUERY_TYPE_TIMESTAMP && !supports_timestamps? then return Err(abi.VK_ERROR_EXTENSION_NOT_PRESENT) end
    vsync.create_query_pool_typed!(dev_ptr, query_type, query_count)
  end

  pub def create_timestamp_query_pool!(query_count: UInt32) -> Result[UInt64, Int32] = create_query_pool_typed!(abi.VK_QUERY_TYPE_TIMESTAMP, query_count)
  pub def destroy_query_pool!(qp: UInt64) = if @alive && qp != 0_u64 then wait_in_flight_submits_if_busy!; vsync.destroy_query_pool!(dev_ptr, qp) end
  pub def reset_query_pool!(qp: UInt64, first: UInt32, cnt: UInt32) = if @alive then vsync.reset_query_pool!(dev_ptr, qp, first, cnt) end
  pub def get_query_pool_results_raw!(qp: UInt64, first: UInt32, cnt: UInt32, data_sz: UInt64, stride: UInt64, flags: UInt32) -> (Int32, Array[UInt8])
    return (abi.VK_ERROR_DEVICE_LOST, Array[UInt8].new) if !@alive
    _ = flush_ready_deferred_submits!
    vsync.get_query_pool_results_bounded!(dev_ptr, qp, first, cnt, data_sz, stride, flags)
  end

  pub def read_timestamp_u64!(qp: UInt64, query_index: UInt32) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    return Err(abi.VK_ERROR_EXTENSION_NOT_PRESENT) if !supports_timestamps?
    (rc, data) = vsync.get_query_pool_results_bounded!(dev_ptr, qp, query_index, 1_u32, 8_u64, 8_u64, abi.VK_QUERY_RESULT_64_WAIT_BITS)
    if rc == abi.VK_SUCCESS && data.size >= 8_u64 then Ok(endian.read_le_u64(data.as_bytes, 0_u64)) else Err(rc) end
  end

  # ---- 16-Slot Reusable CB/Fence Ring & Async HCMD Submission ----

  def alloc_one_cmd_buffer! -> Result[UInt64, Int32]
    mut ai = Array[UInt8].filled(32_u64, 0_u8)
    abi.put_u32!(mut ai, abi.VK_OFF_STYPE, abi.VK_STYPE_COMMAND_BUFFER_ALLOCATE_INFO)
    abi.put_u64!(mut ai, 16, @cmd_pool); abi.put_u32!(mut ai, 28, 1_u32)
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "vkAllocateCommandBuffers") do vkexec.alloc_cmd_buffers(dev_ptr, ai.as_ptr, out.as_mut_ptr) end
    if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
  end

  def retire_slots_for_fence!(done_fence: UInt64)
    return if done_fence == 0_u64
    for j in 0...16
      if @submit_in_flight[j] && (@submit_owner_fence[j] == done_fence || (@submit_owner_fence[j] == 0_u64 && @submit_fences[j] == done_fence))
        @submit_in_flight[j] = false
        @submit_owner_fence[j] = 0_u64
      end
    end
  end

  pub def retire_completed_submits! -> UInt64
    return 0_u64 if !@alive
    mut retired: UInt64 = 0_u64
    for i in 0...16
      if @submit_in_flight[i]
        owner = if @submit_owner_fence[i] != 0_u64 then @submit_owner_fence[i] else @submit_fences[i] end
        if owner != 0_u64 && get_fence_status(owner) == abi.VK_SUCCESS
          @submit_in_flight[i] = false; @submit_owner_fence[i] = 0_u64; retired += 1_u64
        end
      end
    end
    retired
  end

  # Drains any still-in-flight async CBs before destroying Vulkan handles (prevents NVIDIA ICD UAF).
  pub def wait_in_flight_submits_if_busy!
    return if !@alive
    _ = retire_completed_submits!
    mut any_busy = @readback_in_flight[0] || @readback_in_flight[1]
    for i in 0...16
      if @submit_in_flight[i] then any_busy = true; break end
    end
    if any_busy
      _ = device_wait_idle!
      for j in 0...16
        @submit_in_flight[j] = false; @submit_owner_fence[j] = 0_u64
      end
      @readback_in_flight[0] = false; @readback_in_flight[1] = false
    end
  end

  def acquire_submit_slot! -> Result[UInt64, Int32]
    slot = @submit_cursor & 15_u64
    @submit_cursor = abi.vk_submit_ring_next(slot)
    si = slot.to_int
    if @submit_cbs[si] == 0_u64
      cb_h = match alloc_one_cmd_buffer! when Ok(c) then c when Err(e) then return Err(e) end
      fen_h = match create_fence!(false)
        when Ok(f) then f
        when Err(e)
          mut cbuf = Array[UInt8].filled(8_u64, 0_u8); abi.put_u64!(mut cbuf, 0, cb_h)
          trusted(reason: "free CB after fence alloc failure") do vkexec.free_cmd_buffers(dev_ptr, @cmd_pool, 1_u32, cbuf.as_ptr) end
          return Err(e)
      end
      @submit_cbs[si] = cb_h; @submit_fences[si] = fen_h; @submit_owner_fence[si] = 0_u64; @submit_in_flight[si] = false
      return Ok(slot)
    end
    if @submit_in_flight[si]
      owner = if @submit_owner_fence[si] != 0_u64 then @submit_owner_fence[si] else @submit_fences[si] end
      if owner != 0_u64
        rc_w = wait_for_fence!(owner, abi.VK_FENCE_WAIT_TIMEOUT_NS)
        return Err(rc_w) if rc_w != abi.VK_SUCCESS
        retire_slots_for_fence!(owner)
      else
        @submit_in_flight[si] = false
      end
    end
    my_fen = @submit_fences[si]
    mut fen_busy = false
    for j in 0...16
      if @submit_in_flight[j] && @submit_owner_fence[j] == my_fen then fen_busy = true end
    end
    if fen_busy && my_fen != 0_u64
      rc_wf = wait_for_fence!(my_fen, abi.VK_FENCE_WAIT_TIMEOUT_NS)
      return Err(rc_wf) if rc_wf != abi.VK_SUCCESS
      retire_slots_for_fence!(my_fen)
    end
    rc_rf = reset_fence!(my_fen)
    return Err(rc_rf) if rc_rf != abi.VK_SUCCESS
    rc_rcb = trusted(reason: "vkResetCommandBuffer") do vkexec.reset_cmd_buffer(abi.u64_to_raw(@submit_cbs[si]), 0_u32) end
    if rc_rcb == abi.VK_SUCCESS then Ok(slot) else Err(rc_rcb) end
  end

  def submit_and_wait!(cb_u64: UInt64, fence: UInt64) -> Int32
    mut cbs = Array[UInt64].with_capacity(1_u64); cbs.push!(cb_u64)
    rc_s = vsync.submit_cbs_with_semaphores_on_queue_raw!(@api_version, queue_ptr, cbs, Array[abi.VkSemSubmitEntry].new, Array[abi.VkSemSubmitEntry].new, fence)
    return rc_s if rc_s != abi.VK_SUCCESS
    wait_for_fence!(fence, abi.VK_FENCE_WAIT_TIMEOUT_NS)
  end

  pub def replay_hcmd_and_submit_with_fence!(hcmd_bytes: Bytes, table: replay.VkReplayTable, fence_vk_handle: UInt64) -> abi.HcmdReplayStats
    return abi.HcmdReplayStats.new(vk_result: abi.VK_ERROR_DEVICE_LOST, records_replayed: 0_u64, dispatches_executed: 0_u64, draws_executed: 0_u64, copies_executed: 0_u64, clears_executed: 0_u64) if !@alive
    _ = retire_completed_submits!
    slot = match acquire_submit_slot! when Ok(s) then s when Err(e) then return abi.HcmdReplayStats.new(vk_result: e, records_replayed: 0_u64, dispatches_executed: 0_u64, draws_executed: 0_u64, copies_executed: 0_u64, clears_executed: 0_u64) end
    cb_u64 = @submit_cbs[slot.to_int]
    st = replay.record_hcmd_into_cb!(abi.u64_to_raw(cb_u64), hcmd_bytes, table, supports_timestamps?)
    return st if st.vk_result != abi.VK_SUCCESS
    wait_fen = if fence_vk_handle != 0_u64 then fence_vk_handle else @submit_fences[slot.to_int] end
    rc_sub = submit_and_wait!(cb_u64, wait_fen)
    abi.HcmdReplayStats.new(vk_result: rc_sub, records_replayed: st.records_replayed, dispatches_executed: st.dispatches_executed, draws_executed: st.draws_executed, copies_executed: st.copies_executed, clears_executed: st.clears_executed)
  end

  def replay_hcmd_batch_async_mode!(
    q_idx: UInt32,
    streams: Array[Bytes],
    table: replay.VkReplayTable,
    waits: Array[abi.VkSemSubmitEntry],
    signals: Array[abi.VkSemSubmitEntry],
    guest_fence_vk: UInt64,
    dxvk_mode: Bool
  ) -> abi.HcmdReplayStats
    return abi.HcmdReplayStats.new(vk_result: abi.VK_ERROR_DEVICE_LOST, records_replayed: 0_u64, dispatches_executed: 0_u64, draws_executed: 0_u64, copies_executed: 0_u64, clears_executed: 0_u64) if !@alive
    _ = flush_ready_deferred_submits!
    _ = retire_completed_submits!
    unmet_tl = has_unmet_timeline_wait?(waits)
    q_ptr = queue_ptr_for(q_idx)
    total_streams = streams.size.to_u64
    if total_streams == 0_u64
      if unmet_tl
        @pending_tl_submits.push!(PendingTlSubmit.new(q_idx: q_idx, cbs: Array[UInt64].new, waits: copy_sem_arr(waits), signals: copy_sem_arr(signals), guest_fence: guest_fence_vk, ring_fence: 0_u64))
        return abi.HcmdReplayStats.new(vk_result: abi.VK_SUCCESS, records_replayed: 0_u64, dispatches_executed: 0_u64, draws_executed: 0_u64, copies_executed: 0_u64, clears_executed: 0_u64)
      end
      rc_e = if guest_fence_vk != 0_u64 || waits.size > 0 || signals.size > 0
        vsync.submit_cbs_with_semaphores_on_queue_raw!(@api_version, q_ptr, Array[UInt64].new, waits, signals, guest_fence_vk)
      else abi.VK_SUCCESS end
      if rc_e == abi.VK_SUCCESS then _ = flush_ready_deferred_submits! end
      return abi.HcmdReplayStats.new(vk_result: rc_e, records_replayed: 0_u64, dispatches_executed: 0_u64, draws_executed: 0_u64, copies_executed: 0_u64, clears_executed: 0_u64)
    end
    mut recs: UInt64 = 0_u64; mut dispatches: UInt64 = 0_u64; mut draws: UInt64 = 0_u64; mut copies: UInt64 = 0_u64; mut clears: UInt64 = 0_u64
    mut offset: UInt64 = 0_u64
    empty_sems = Array[abi.VkSemSubmitEntry].new
    while offset < total_streams
      is_first_chunk = (offset == 0_u64)
      rem = total_streams - offset
      chunk_n = if rem > abi.SUBMIT_RING_SIZE then abi.SUBMIT_RING_SIZE else rem end
      is_last_chunk = (offset + chunk_n) == total_streams
      mut batch_cbs = Array[UInt64].with_capacity(chunk_n)
      mut batch_slots = Array[UInt64].with_capacity(chunk_n)
      for bi in 0_u64...chunk_n
        slot = match acquire_submit_slot! when Ok(s) then s when Err(e) then return abi.HcmdReplayStats.new(vk_result: e, records_replayed: recs, dispatches_executed: dispatches, draws_executed: draws, copies_executed: copies, clears_executed: clears) end
        cb_u64 = @submit_cbs[slot.to_int]
        st = if dxvk_mode
          dxreplay.record_dxvk_hcmd_into_cb!(dev_ptr, abi.u64_to_raw(cb_u64), streams[offset + bi], table, supports_timestamps?)
        else
          replay.record_hcmd_into_cb!(abi.u64_to_raw(cb_u64), streams[offset + bi], table, supports_timestamps?)
        end
        return abi.HcmdReplayStats.new(vk_result: st.vk_result, records_replayed: recs, dispatches_executed: dispatches, draws_executed: draws, copies_executed: copies, clears_executed: clears) if st.vk_result != abi.VK_SUCCESS
        recs += st.records_replayed; dispatches += st.dispatches_executed; draws += st.draws_executed; copies += st.copies_executed; clears += st.clears_executed
        batch_cbs.push!(cb_u64); batch_slots.push!(slot)
      end
      last_slot = batch_slots[batch_slots.size.to_u64 - 1_u64].to_int
      ring_fence = @submit_fences[last_slot]
      chunk_waits = if is_first_chunk then waits else empty_sems end
      chunk_sigs = if is_last_chunk then signals else empty_sems end
      if is_first_chunk && unmet_tl
        gf_eff = if is_last_chunk then guest_fence_vk else 0_u64 end
        @pending_tl_submits.push!(PendingTlSubmit.new(q_idx: q_idx, cbs: copy_u64_arr(batch_cbs), waits: copy_sem_arr(chunk_waits), signals: copy_sem_arr(chunk_sigs), guest_fence: gf_eff, ring_fence: ring_fence))
        for si in 0_u64...batch_slots.size.to_u64
          s_idx = batch_slots[si].to_int
          @submit_in_flight[s_idx] = true; @submit_owner_fence[s_idx] = ring_fence
        end
      else
        rc_sub = if is_last_chunk && guest_fence_vk != 0_u64
          r1 = vsync.submit_cbs_with_semaphores_on_queue_raw!(@api_version, q_ptr, batch_cbs, chunk_waits, chunk_sigs, guest_fence_vk)
          if r1 == abi.VK_SUCCESS then vsync.submit_cbs_with_semaphores_on_queue_raw!(@api_version, q_ptr, Array[UInt64].new, empty_sems, empty_sems, ring_fence) else r1 end
        else
          vsync.submit_cbs_with_semaphores_on_queue_raw!(@api_version, q_ptr, batch_cbs, chunk_waits, chunk_sigs, ring_fence)
        end
        return abi.HcmdReplayStats.new(vk_result: rc_sub, records_replayed: recs, dispatches_executed: dispatches, draws_executed: draws, copies_executed: copies, clears_executed: clears) if rc_sub != abi.VK_SUCCESS
        for si in 0_u64...batch_slots.size.to_u64
          s_idx = batch_slots[si].to_int
          @submit_in_flight[s_idx] = true; @submit_owner_fence[s_idx] = ring_fence
        end
      end
      offset += chunk_n
    end
    _ = flush_ready_deferred_submits!
    abi.HcmdReplayStats.new(vk_result: abi.VK_SUCCESS, records_replayed: recs, dispatches_executed: dispatches, draws_executed: draws, copies_executed: copies, clears_executed: clears)
  end

  pub def replay_hcmd_batch_async_on_queue!(
    q_idx: UInt32,
    streams: Array[Bytes],
    table: replay.VkReplayTable,
    waits: Array[abi.VkSemSubmitEntry],
    signals: Array[abi.VkSemSubmitEntry],
    guest_fence_vk: UInt64
  ) -> abi.HcmdReplayStats
    replay_hcmd_batch_async_mode!(q_idx, streams, table, waits, signals, guest_fence_vk, false)
  end

  pub def replay_dxvk_hcmd_batch_async_on_queue!(
    q_idx: UInt32,
    streams: Array[Bytes],
    table: replay.VkReplayTable,
    waits: Array[abi.VkSemSubmitEntry],
    signals: Array[abi.VkSemSubmitEntry],
    guest_fence_vk: UInt64
  ) -> abi.HcmdReplayStats
    replay_hcmd_batch_async_mode!(q_idx, streams, table, waits, signals, guest_fence_vk, true)
  end

  pub def replay_hcmd_batch_async_with_semaphores!(streams: Array[Bytes], table: replay.VkReplayTable, waits: Array[abi.VkSemSubmitEntry], signals: Array[abi.VkSemSubmitEntry], guest_fence_vk: UInt64) -> abi.HcmdReplayStats
    replay_hcmd_batch_async_on_queue!(0_u32, streams, table, waits, signals, guest_fence_vk)
  end

  pub def replay_hcmd_batch_async!(streams: Array[Bytes], table: replay.VkReplayTable, guest_fence_vk: UInt64) -> abi.HcmdReplayStats
    replay_hcmd_batch_async_on_queue!(0_u32, streams, table, Array[abi.VkSemSubmitEntry].new, Array[abi.VkSemSubmitEntry].new, guest_fence_vk)
  end

  pub def signal_acquire_sync!(vk_sem: UInt64, vk_fence: UInt64) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    return abi.VK_SUCCESS if vk_sem == 0_u64 && vk_fence == 0_u64
    mut sigs = Array[abi.VkSemSubmitEntry].new
    if vk_sem != 0_u64
      sigs.push!(abi.VkSemSubmitEntry.new(semaphore: vk_sem, value: 0_u64, stage_mask: abi.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT.to_u64))
    end
    vsync.submit_cbs_with_semaphores_on_queue_raw!(@api_version, queue_ptr, Array[UInt64].new, Array[abi.VkSemSubmitEntry].new, sigs, vk_fence)
  end

  pub def replay_hcmd_and_submit!(hcmd_bytes: Bytes, table: replay.VkReplayTable) -> abi.HcmdReplayStats
    replay_hcmd_and_submit_with_fence!(hcmd_bytes, table, 0_u64)
  end

  # ---- WSI Linear Export & Host-Cached Readback (`vk_exec_wsi`) ----

  pub def create_exported_linear_surface!(width: UInt32, height: UInt32, bpp: UInt32) -> Result[abi.ExportedLinearSurface, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    return Err(abi.VK_ERROR_EXTENSION_NOT_PRESENT) if !supports_external_memory_fd?
    vwsi.create_exported_linear_surface_raw!(dev_ptr, @pfn_get_mem_fd_khr, @ext_memory_dma_buf_enabled, @mem_type_props, @mem_type_count, width, height, bpp)
  end

  pub def destroy_exported_linear_surface!(buf: UInt64, mem: UInt64)
    return if !@alive
    if mem != 0_u64 then free_memory!(mem) end
    if buf != 0_u64 then destroy_buffer!(buf) end
  end

  pub def copy_image_to_exported_surface!(img: UInt64, dst_buf: UInt64, width: UInt32, height: UInt32, current_layout: UInt32) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    return abi.VK_ERROR_UNKNOWN if !abi.vk_image_extent_valid?(width, height, 1_u32) || img == 0_u64 || dst_buf == 0_u64
    _ = retire_completed_submits!
    slot = match acquire_submit_slot! when Ok(s) then s when Err(e) then return e end
    cb_u64 = @submit_cbs[slot.to_int]
    rc_rec = vwsi.record_image_to_buffer_copy_cb!(abi.u64_to_raw(cb_u64), img, dst_buf, width, height, current_layout)
    return rc_rec if rc_rec != abi.VK_SUCCESS
    submit_and_wait!(cb_u64, @submit_fences[slot.to_int])
  end

  def ensure_readback_staging_slot!(slot: Int64, byte_len: UInt64) -> Result[Unit, Int32]
    s = slot & 1
    return Ok(Unit) if @readback_stg_buf[s] != 0_u64 && @readback_stg_mem[s] != 0_u64 && @readback_stg_cap[s] >= byte_len
    if @readback_in_flight[s] && @readback_fences[s] != 0_u64
      _ = wait_for_fence!(@readback_fences[s], abi.VK_FENCE_WAIT_TIMEOUT_NS)
      @readback_in_flight[s] = false
    end
    if @readback_stg_mem[s] != 0_u64 then free_memory!(@readback_stg_mem[s]); @readback_stg_mem[s] = 0_u64 end
    if @readback_stg_buf[s] != 0_u64 then destroy_buffer!(@readback_stg_buf[s]); @readback_stg_buf[s] = 0_u64 end
    @readback_stg_cap[s] = 0_u64
    stg_buf = match create_buffer!(byte_len, abi.VK_BUFFER_USAGE_TRANSFER_DST, 0_u32) when Ok(b) then b when Err(e) then return Err(e) end
    reqs = get_buffer_mem_reqs(stg_buf)
    stg_mt = match find_memory_type_index(reqs.memory_type_bits, abi.VK_MEM_PROP_HOST_VISIBLE | abi.VK_MEM_PROP_HOST_COHERENT | abi.VK_MEM_PROP_HOST_CACHED)
      when Some(i) then i
      when None
        match find_memory_type_index(reqs.memory_type_bits, abi.VK_MEM_PROP_HOST_VISIBLE | abi.VK_MEM_PROP_HOST_CACHED)
          when Some(j) then j
          when None
            match find_memory_type_index(reqs.memory_type_bits, abi.VK_MEM_PROP_HOST_VISIBLE | abi.VK_MEM_PROP_HOST_COHERENT)
              when Some(k) then k
              when None then destroy_buffer!(stg_buf); return Err(abi.VK_ERROR_OUT_OF_DEVICE_MEMORY)
            end
        end
    end
    stg_mem = match vmem.allocate_memory_raw!(dev_ptr, reqs.size, stg_mt, 0_u64, 0_u32) when Ok(m) then m when Err(rc_m) then destroy_buffer!(stg_buf); return Err(rc_m) end
    if (@mem_type_props[stg_mt.to_int] & abi.VK_MEM_PROP_HOST_COHERENT) != 0_u32 then @coherent_mem_handles.push!(stg_mem) end
    rc_bind = bind_buffer_memory!(stg_buf, stg_mem, 0_u64)
    if rc_bind != abi.VK_SUCCESS then free_memory!(stg_mem); destroy_buffer!(stg_buf); return Err(rc_bind) end
    if @readback_fences[s] == 0_u64
      @readback_fences[s] = match create_fence!(false) when Ok(f) then f when Err(e) then free_memory!(stg_mem); destroy_buffer!(stg_buf); return Err(e) end
    end
    @readback_stg_buf[s] = stg_buf; @readback_stg_mem[s] = stg_mem; @readback_stg_cap[s] = byte_len
    Ok(Unit)
  end

  pub def kick_readback_image_async!(slot: Int64, img: UInt64, width: UInt32, height: UInt32, bpp: UInt32, current_layout: UInt32) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    return abi.VK_ERROR_UNKNOWN if !abi.vk_image_extent_valid?(width, height, 1_u32) || bpp < 1_u32 || bpp > 16_u32
    s = slot & 1
    byte_len = abi.vk_readback_buffer_bytes(width, height, bpp)
    match ensure_readback_staging_slot!(s, byte_len) when Ok(_) then () when Err(e) then return e end
    if @readback_in_flight[s]
      rc_w = wait_for_fence!(@readback_fences[s], abi.VK_FENCE_WAIT_TIMEOUT_NS)
      return rc_w if rc_w != abi.VK_SUCCESS
      @readback_in_flight[s] = false
    end
    rc_rf = reset_fence!(@readback_fences[s])
    return rc_rf if rc_rf != abi.VK_SUCCESS
    _ = retire_completed_submits!
    cb_slot = match acquire_submit_slot! when Ok(cs) then cs when Err(e) then return e end
    cb_u64 = @submit_cbs[cb_slot.to_int]
    rc_rec = vwsi.record_image_to_buffer_copy_cb!(abi.u64_to_raw(cb_u64), img, @readback_stg_buf[s], width, height, current_layout)
    return rc_rec if rc_rec != abi.VK_SUCCESS
    mut cbs = Array[UInt64].with_capacity(1_u64); cbs.push!(cb_u64)
    empty_sems = Array[abi.VkSemSubmitEntry].new
    rc_sub = vsync.submit_cbs_with_semaphores_on_queue_raw!(@api_version, queue_ptr, cbs, empty_sems, empty_sems, @readback_fences[s])
    return rc_sub if rc_sub != abi.VK_SUCCESS
    rc_sen = vsync.submit_cbs_with_semaphores_on_queue_raw!(@api_version, queue_ptr, Array[UInt64].new, empty_sems, empty_sems, @submit_fences[cb_slot.to_int])
    return rc_sen if rc_sen != abi.VK_SUCCESS
    @submit_in_flight[cb_slot.to_int] = true
    @submit_owner_fence[cb_slot.to_int] = @submit_fences[cb_slot.to_int]
    @readback_in_flight[s] = true
    abi.VK_SUCCESS
  end

  pub def collect_readback_image!(slot: Int64, byte_len: UInt64) -> Result[Array[UInt8], Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    s = slot & 1
    return Err(abi.VK_ERROR_UNKNOWN) if @readback_stg_mem[s] == 0_u64
    if @readback_in_flight[s]
      rc_w = wait_for_fence!(@readback_fences[s], abi.VK_FENCE_WAIT_TIMEOUT_NS)
      @readback_in_flight[s] = false
      return Err(rc_w) if rc_w != abi.VK_SUCCESS
    end
    read_memory_range!(@readback_stg_mem[s], 0_u64, byte_len)
  end

  pub def copy_image_to_buffer_with_waits!(
    img: UInt64,
    dst_buf: UInt64,
    width: UInt32,
    height: UInt32,
    current_layout: UInt32,
    waits: Array[abi.VkSemSubmitEntry]
  ) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    return abi.VK_ERROR_UNKNOWN if !abi.vk_image_extent_valid?(width, height, 1_u32) || img == 0_u64 || dst_buf == 0_u64
    _ = retire_completed_submits!
    slot = match acquire_submit_slot! when Ok(s) then s when Err(e) then return e end
    cb_u64 = @submit_cbs[slot.to_int]
    rc_rec = vwsi.record_image_to_buffer_copy_preserve_layout_cb!(abi.u64_to_raw(cb_u64), img, dst_buf, width, height, current_layout)
    return rc_rec if rc_rec != abi.VK_SUCCESS
    fence = @submit_fences[slot.to_int]
    mut cbs = Array[UInt64].with_capacity(1_u64); cbs.push!(cb_u64)
    rc_sub = vsync.submit_cbs_with_semaphores_on_queue_raw!(@api_version, queue_ptr, cbs, waits, Array[abi.VkSemSubmitEntry].new, fence)
    return rc_sub if rc_sub != abi.VK_SUCCESS
    wait_for_fence!(fence, abi.VK_FENCE_WAIT_TIMEOUT_NS)
  end

  pub def readback_image_rgba_with_waits!(
    img: UInt64,
    width: UInt32,
    height: UInt32,
    bpp: UInt32,
    current_layout: UInt32,
    waits: Array[abi.VkSemSubmitEntry]
  ) -> Result[Array[UInt8], Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    return Err(abi.VK_ERROR_UNKNOWN) if !abi.vk_image_extent_valid?(width, height, 1_u32) || bpp < 1_u32 || bpp > 16_u32
    byte_len = abi.vk_readback_buffer_bytes(width, height, bpp)
    match ensure_readback_staging_slot!(0, byte_len) when Ok(_) then () when Err(e) then return Err(e) end
    rc_cp = copy_image_to_buffer_with_waits!(img, @readback_stg_buf[0], width, height, current_layout, waits)
    return Err(rc_cp) if rc_cp != abi.VK_SUCCESS
    read_memory_range!(@readback_stg_mem[0], 0_u64, byte_len)
  end

  pub def readback_image_rgba!(img: UInt64, width: UInt32, height: UInt32, bpp: UInt32, current_layout: UInt32) -> Result[Array[UInt8], Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    return Err(abi.VK_ERROR_UNKNOWN) if !abi.vk_image_extent_valid?(width, height, 1_u32) || bpp < 1_u32 || bpp > 16_u32
    _ = abi.vk_readback_rows_bytes(height, width.to_u64 * bpp.to_u64)
    rc_k = kick_readback_image_async!(0, img, width, height, bpp, current_layout)
    return Err(rc_k) if rc_k != abi.VK_SUCCESS
    collect_readback_image!(0, abi.vk_readback_buffer_bytes(width, height, bpp))
  end
end

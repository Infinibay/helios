# Helios Host — Pure Demantoid Headless Vulkan 1.3 Execution Engine (`VkExecDevice`)
# Owns:    VkExecDevice facade, persistent memory map cache, Vulkan object/pipeline ops, 16-slot async submit ring, HPRS VRAM export & WSI readback
# Flow:    session_{vk_mem,vk_objs,wsi} -> vk_exec.VkExecDevice -> {vk_abi, vk_device_init, vk_replay} -> libvulkan.so.1
# Failure: enforces every helios-ops invariant (no VK_KHR_swapchain, buffer sanitization, zero-init non-SHM HOST_VISIBLE, gated timestamps)
# Debug:   HELIOS_DEBUG=gpu traces Vulkan device fault queries, memory/submit failures, and HPRS export via helios_proto.debug_trace

module HeliosHostVkExec

import std.core.endian as endian
import std.os.ffi as ffi
import gpu_backend as gpu
import helios_proto.codec as codec
import helios_proto.debug_trace as dt
import vk_abi as abi
import vk_replay as replay
import vk_device_init as dev_init

# ============================================================================
# 1. Public Facade Re-Exports (`vk_abi` + `vk_replay`)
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

pub const VK_IMAGE_TYPE_2D: UInt32 = abi.VK_IMAGE_TYPE_2D
pub const VK_IMAGE_VIEW_TYPE_2D: UInt32 = abi.VK_IMAGE_VIEW_TYPE_2D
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
pub const VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: UInt32 = abi.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
pub const VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: UInt32 = abi.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL

pub const VK_IMAGE_ASPECT_COLOR_BIT: UInt32 = abi.VK_IMAGE_ASPECT_COLOR_BIT
pub const VK_FORMAT_R8G8B8A8_UNORM: UInt32 = abi.VK_FORMAT_R8G8B8A8_UNORM
pub const VK_FORMAT_B8G8R8A8_UNORM: UInt32 = abi.VK_FORMAT_B8G8R8A8_UNORM
pub const VK_SHADER_STAGE_VERTEX_BIT: UInt32 = abi.VK_SHADER_STAGE_VERTEX_BIT
pub const VK_SHADER_STAGE_FRAGMENT_BIT: UInt32 = abi.VK_SHADER_STAGE_FRAGMENT_BIT
pub const VK_SHADER_STAGE_COMPUTE_BIT: UInt32 = abi.VK_SHADER_STAGE_COMPUTE_BIT
pub const VK_QUERY_TYPE_TIMESTAMP: UInt32 = abi.VK_QUERY_TYPE_TIMESTAMP
pub const VK_PIPELINE_BIND_POINT_GRAPHICS: UInt32 = abi.VK_PIPELINE_BIND_POINT_GRAPHICS
pub const VK_PIPELINE_BIND_POINT_COMPUTE: UInt32 = abi.VK_PIPELINE_BIND_POINT_COMPUTE
pub const VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: UInt32 = abi.VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
pub const VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: UInt32 = abi.VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
pub const VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: UInt32 = abi.VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
pub const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: UInt32 = abi.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
pub const VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: UInt32 = abi.VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
pub const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: UInt32 = abi.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC
pub const VK_SEMAPHORE_TYPE_BINARY: UInt32 = abi.VK_SEMAPHORE_TYPE_BINARY
pub const VK_SEMAPHORE_TYPE_TIMELINE: UInt32 = abi.VK_SEMAPHORE_TYPE_TIMELINE
pub const VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT: UInt32 = abi.VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT
pub const VK_HOST_WAIT_SLICE_NS: UInt64 = abi.VK_HOST_WAIT_SLICE_NS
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
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT: UInt32 = abi.VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT: UInt32 = abi.VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT
pub const VK_QUEUE_FAMILY_IGNORED: UInt32 = abi.VK_QUEUE_FAMILY_IGNORED
pub const VK_WHOLE_SIZE: UInt64 = abi.VK_WHOLE_SIZE
pub const SUBMIT_RING_SIZE: UInt64 = abi.SUBMIT_RING_SIZE
pub const MAX_VK_IMAGE_DIM: UInt32 = abi.MAX_VK_IMAGE_DIM
pub const MAX_VK_IMAGE_DEPTH: UInt32 = abi.MAX_VK_IMAGE_DEPTH
pub const MAX_VK_DISPATCH_GROUPS: UInt32 = abi.MAX_VK_DISPATCH_GROUPS
pub const MAX_HCMD_REPLAY_RECORDS: UInt64 = abi.MAX_HCMD_REPLAY_RECORDS

pub type VkMemRequirements = abi.VkMemRequirements
pub type VkDeviceFaultSnapshot = abi.VkDeviceFaultSnapshot
pub type VkDescLayoutBinding = abi.VkDescLayoutBinding
pub type VkHandleMapEntry = abi.VkHandleMapEntry
pub type ExportedLinearSurface = abi.ExportedLinearSurface
pub type HcmdReplayStats = abi.HcmdReplayStats
pub type VkSemSubmitEntry = abi.VkSemSubmitEntry
pub type VkReplayTable = replay.VkReplayTable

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

# ============================================================================
# 2. Vulkan 1.3 Runtime FFI (`libvulkan.so.1`)
# ============================================================================

extern_spec("vkexec", link: "vulkan")
  def destroy_instance(inst: RawPtr, p_alloc: RawPtr) as "vkDestroyInstance"
  def destroy_device(dev: RawPtr, p_alloc: RawPtr) as "vkDestroyDevice"
  def queue_submit(queue: RawPtr, cnt: UInt32, p_submits: RawPtr, fence: UInt64) -> Int32 as "vkQueueSubmit"
  def queue_submit2(queue: RawPtr, cnt: UInt32, p_submits: RawPtr, fence: UInt64) -> Int32 as "vkQueueSubmit2"
  def queue_wait_idle(queue: RawPtr) -> Int32 as "vkQueueWaitIdle"
  def device_wait_idle(dev: RawPtr) -> Int32 as "vkDeviceWaitIdle"

  def create_buffer(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_buf: RawPtr) -> Int32 as "vkCreateBuffer"
  def destroy_buffer(dev: RawPtr, buf: UInt64, p_alloc: RawPtr) as "vkDestroyBuffer"
  def get_buffer_mem_reqs(dev: RawPtr, buf: UInt64, p_reqs: RawPtr) as "vkGetBufferMemoryRequirements"
  def get_buffer_device_address(dev: RawPtr, p_info: RawPtr) -> UInt64 as "vkGetBufferDeviceAddress"
  def allocate_memory(dev: RawPtr, p_ai: RawPtr, p_alloc: RawPtr, p_mem: RawPtr) -> Int32 as "vkAllocateMemory"
  def free_memory(dev: RawPtr, mem: UInt64, p_alloc: RawPtr) as "vkFreeMemory"
  def bind_buffer_memory(dev: RawPtr, buf: UInt64, mem: UInt64, off: UInt64) -> Int32 as "vkBindBufferMemory"
  def bind_buffer_memory2(dev: RawPtr, cnt: UInt32, p_infos: RawPtr) -> Int32 as "vkBindBufferMemory2"
  def map_memory(dev: RawPtr, mem: UInt64, off: UInt64, size: UInt64, flags: UInt32, pp_data: RawPtr) -> Int32 as "vkMapMemory"
  def unmap_memory(dev: RawPtr, mem: UInt64) as "vkUnmapMemory"
  def flush_mapped_ranges(dev: RawPtr, cnt: UInt32, p_ranges: RawPtr) -> Int32 as "vkFlushMappedMemoryRanges"
  def invalidate_mapped_ranges(dev: RawPtr, cnt: UInt32, p_ranges: RawPtr) -> Int32 as "vkInvalidateMappedMemoryRanges"

  def create_image(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_img: RawPtr) -> Int32 as "vkCreateImage"
  def destroy_image(dev: RawPtr, img: UInt64, p_alloc: RawPtr) as "vkDestroyImage"
  def get_image_mem_reqs(dev: RawPtr, img: UInt64, p_reqs: RawPtr) as "vkGetImageMemoryRequirements"
  def bind_image_memory(dev: RawPtr, img: UInt64, mem: UInt64, off: UInt64) -> Int32 as "vkBindImageMemory"
  def bind_image_memory2(dev: RawPtr, cnt: UInt32, p_infos: RawPtr) -> Int32 as "vkBindImageMemory2"
  def create_image_view(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_view: RawPtr) -> Int32 as "vkCreateImageView"
  def destroy_image_view(dev: RawPtr, view: UInt64, p_alloc: RawPtr) as "vkDestroyImageView"
  def create_sampler(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_samp: RawPtr) -> Int32 as "vkCreateSampler"
  def destroy_sampler(dev: RawPtr, samp: UInt64, p_alloc: RawPtr) as "vkDestroySampler"

  def create_shader_module(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_mod: RawPtr) -> Int32 as "vkCreateShaderModule"
  def destroy_shader_module(dev: RawPtr, shmod: UInt64, p_alloc: RawPtr) as "vkDestroyShaderModule"
  def create_desc_set_layout(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_dsl: RawPtr) -> Int32 as "vkCreateDescriptorSetLayout"
  def destroy_desc_set_layout(dev: RawPtr, dsl: UInt64, p_alloc: RawPtr) as "vkDestroyDescriptorSetLayout"
  def create_desc_pool(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_pool: RawPtr) -> Int32 as "vkCreateDescriptorPool"
  def destroy_desc_pool(dev: RawPtr, pool: UInt64, p_alloc: RawPtr) as "vkDestroyDescriptorPool"
  def reset_desc_pool(dev: RawPtr, pool: UInt64, flags: UInt32) -> Int32 as "vkResetDescriptorPool"
  def allocate_desc_sets(dev: RawPtr, p_ai: RawPtr, p_sets: RawPtr) -> Int32 as "vkAllocateDescriptorSets"
  def update_desc_sets(dev: RawPtr, w_cnt: UInt32, p_writes: RawPtr, c_cnt: UInt32, p_copies: RawPtr) as "vkUpdateDescriptorSets"
  def create_pipeline_layout(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_pl: RawPtr) -> Int32 as "vkCreatePipelineLayout"
  def destroy_pipeline_layout(dev: RawPtr, pl: UInt64, p_alloc: RawPtr) as "vkDestroyPipelineLayout"
  def create_compute_pipelines(dev: RawPtr, cache: UInt64, cnt: UInt32, p_cis: RawPtr, p_alloc: RawPtr, p_pipes: RawPtr) -> Int32 as "vkCreateComputePipelines"
  def create_graphics_pipelines(dev: RawPtr, cache: UInt64, cnt: UInt32, p_cis: RawPtr, p_alloc: RawPtr, p_pipes: RawPtr) -> Int32 as "vkCreateGraphicsPipelines"
  def destroy_pipeline(dev: RawPtr, pipe: UInt64, p_alloc: RawPtr) as "vkDestroyPipeline"

  def create_render_pass(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_rp: RawPtr) -> Int32 as "vkCreateRenderPass"
  def destroy_render_pass(dev: RawPtr, rp: UInt64, p_alloc: RawPtr) as "vkDestroyRenderPass"
  def create_framebuffer(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_fb: RawPtr) -> Int32 as "vkCreateFramebuffer"
  def destroy_framebuffer(dev: RawPtr, fb: UInt64, p_alloc: RawPtr) as "vkDestroyFramebuffer"

  def create_fence(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_fence: RawPtr) -> Int32 as "vkCreateFence"
  def destroy_fence(dev: RawPtr, fence: UInt64, p_alloc: RawPtr) as "vkDestroyFence"
  def wait_for_fences(dev: RawPtr, cnt: UInt32, p_fences: RawPtr, wait_all: UInt32, timeout: UInt64) -> Int32 as "vkWaitForFences"
  def reset_fences(dev: RawPtr, cnt: UInt32, p_fences: RawPtr) -> Int32 as "vkResetFences"
  def get_fence_status(dev: RawPtr, fence: UInt64) -> Int32 as "vkGetFenceStatus"
  def create_semaphore(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_sem: RawPtr) -> Int32 as "vkCreateSemaphore"
  def destroy_semaphore(dev: RawPtr, sem: UInt64, p_alloc: RawPtr) as "vkDestroySemaphore"
  def signal_semaphore(dev: RawPtr, p_info: RawPtr) -> Int32 as "vkSignalSemaphore"
  def wait_semaphores(dev: RawPtr, p_info: RawPtr, timeout: UInt64) -> Int32 as "vkWaitSemaphores"
  def get_semaphore_counter_value(dev: RawPtr, sem: UInt64, p_val: RawPtr) -> Int32 as "vkGetSemaphoreCounterValue"
  def create_event(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_ev: RawPtr) -> Int32 as "vkCreateEvent"
  def destroy_event(dev: RawPtr, ev: UInt64, p_alloc: RawPtr) as "vkDestroyEvent"
  def set_event(dev: RawPtr, ev: UInt64) -> Int32 as "vkSetEvent"
  def reset_event(dev: RawPtr, ev: UInt64) -> Int32 as "vkResetEvent"
  def get_event_status(dev: RawPtr, ev: UInt64) -> Int32 as "vkGetEventStatus"
  def create_query_pool(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_qp: RawPtr) -> Int32 as "vkCreateQueryPool"
  def destroy_query_pool(dev: RawPtr, qp: UInt64, p_alloc: RawPtr) as "vkDestroyQueryPool"
  def reset_query_pool(dev: RawPtr, qp: UInt64, first: UInt32, cnt: UInt32) as "vkResetQueryPool"
  def get_query_pool_results(dev: RawPtr, qp: UInt64, first: UInt32, cnt: UInt32, data_sz: UInt64, p_data: RawPtr, stride: UInt64, flags: UInt32) -> Int32 as "vkGetQueryPoolResults"

  def destroy_cmd_pool(dev: RawPtr, pool: UInt64, p_alloc: RawPtr) as "vkDestroyCommandPool"
  def alloc_cmd_buffers(dev: RawPtr, p_ai: RawPtr, p_cbs: RawPtr) -> Int32 as "vkAllocateCommandBuffers"
  def free_cmd_buffers(dev: RawPtr, pool: UInt64, cnt: UInt32, p_cbs: RawPtr) as "vkFreeCommandBuffers"
  def begin_cmd_buffer(cb: RawPtr, p_bi: RawPtr) -> Int32 as "vkBeginCommandBuffer"
  def end_cmd_buffer(cb: RawPtr) -> Int32 as "vkEndCommandBuffer"
  def reset_cmd_buffer(cb: RawPtr, flags: UInt32) -> Int32 as "vkResetCommandBuffer"
  def cmd_copy_img_to_buf(cb: RawPtr, src_img: UInt64, src_layout: UInt32, dst_buf: UInt64, cnt: UInt32, p_regs: RawPtr) as "vkCmdCopyImageToBuffer"
  def cmd_pipeline_barrier(cb: RawPtr, src_st: UInt32, dst_st: UInt32, dep: UInt32, mc: UInt32, pm: RawPtr, bc: UInt32, pb: RawPtr, ic: UInt32, pi: RawPtr) as "vkCmdPipelineBarrier"
end

# ============================================================================
# 3. `VkExecDevice` — Lifecycle, Persistent Maps & Extensions
# ============================================================================

struct PendingTlSubmit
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
  submit_in_flight: FixedArray[Bool, 16]
  submit_cursor: UInt64
  readback_stg_buf: FixedArray[UInt64, 2]
  readback_stg_mem: FixedArray[UInt64, 2]
  readback_stg_cap: FixedArray[UInt64, 2]
  readback_fences: FixedArray[UInt64, 2]
  readback_in_flight: FixedArray[Bool, 2]
  bda_allowed: Bool
  conditional_rendering_enabled: Bool
end

impl VkExecDevice
  pub def empty -> VkExecDevice
    VkExecDevice.new(
      alive: false, gpu_index: 0_u32, device_name: "", vendor_id: 0_u32, device_id: 0_u32,
      device_type: 0_i32, driver_version: 0_u32, api_version: 0_u32,
      pipeline_cache_uuid: FixedArray.filled(0_u8), device_uuid: FixedArray.filled(0_u8),
      subgroup_size: 32_u32, min_imported_host_ptr_align: 4096_u64,
      instance_raw: 0_u64, phys_dev_raw: 0_u64, device_raw: 0_u64,
      queue_raw: 0_u64, queue_count: 1_u32, queues_raw: FixedArray.filled(0_u64),
      queue_family_index: 0_u32, queue_flags: 0_u32, timestamp_valid_bits: 0_u32,
      queue_family_count: 0_u32, queue_family_flags: FixedArray.filled(0_u32),
      queue_family_counts: FixedArray.filled(0_u32), queue_family_ts_bits: FixedArray.filled(0_u32),
      cmd_pool: 0_u64, mem_type_count: 0_u32, mem_type_props: FixedArray.filled(0_u32),
      mem_type_heaps: FixedArray.filled(0_u32), mem_heap_count: 0_u32,
      mem_heap_sizes: FixedArray.filled(0_u64), mem_heap_flags: FixedArray.filled(0_u32),
      ext_memory_host_enabled: false, ext_memory_fd_enabled: false, ext_memory_dma_buf_enabled: false,
      device_fault_enabled: false, robustness2_enabled: false,
      pfn_get_device_fault_info: 0_u64, pfn_get_mem_host_ptr_props: 0_u64, pfn_get_mem_fd_khr: 0_u64,
      coherent_shm_mem_type_index: 0_u32, coherent_mem_handles: Array[UInt64].new,
      mapped_mem_handles: Array[UInt64].new, mapped_mem_ptrs: Array[UInt64].new,
      timeline_sem_handles: Array[UInt64].new, pending_tl_submits: Array[PendingTlSubmit].new,
      submit_cbs: FixedArray.filled(0_u64), submit_fences: FixedArray.filled(0_u64),
      submit_in_flight: FixedArray.filled(false), submit_cursor: 0_u64,
      readback_stg_buf: FixedArray.filled(0_u64), readback_stg_mem: FixedArray.filled(0_u64),
      readback_stg_cap: FixedArray.filled(0_u64), readback_fences: FixedArray.filled(0_u64),
      readback_in_flight: FixedArray.filled(false), bda_allowed: false, conditional_rendering_enabled: false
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
      submit_in_flight: FixedArray.filled(false), submit_cursor: 0_u64,
      readback_stg_buf: FixedArray.filled(0_u64), readback_stg_mem: FixedArray.filled(0_u64),
      readback_stg_cap: FixedArray.filled(0_u64), readback_fences: FixedArray.filled(0_u64),
      readback_in_flight: FixedArray.filled(false), bda_allowed: bda_allowed, conditional_rendering_enabled: false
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
  pub def coherent_shm_memory_type_index -> UInt32 = @coherent_shm_mem_type_index

  pub def memory_type_flags(mem_type_idx: UInt32) -> UInt32
    if @alive && mem_type_idx < @mem_type_count && mem_type_idx < 32_u32
      @mem_type_props[mem_type_idx.to_int]
    elsif mem_type_idx == 0_u32
      abi.VK_MEM_PROP_DEVICE_LOCAL
    else
      abi.VK_MEM_PROP_HOST_VISIBLE | abi.VK_MEM_PROP_HOST_COHERENT
    end
  end

  pub def encode_physical_device_snapshot(mut w: codec.BinWriter, coherent_shm_enabled: Bool)
    dev_init.encode_physical_device_snapshot(
      mut w, @alive, @api_version, @driver_version, @vendor_id, @device_id, @device_type,
      @device_name.as_str, @pipeline_cache_uuid, @device_uuid, @subgroup_size,
      coherent_shm_enabled, @ext_memory_host_enabled,
      @coherent_shm_mem_type_index, @bda_allowed, @robustness2_enabled,
      @queue_family_count, @queue_family_flags, @queue_family_counts, @queue_family_ts_bits,
      @mem_type_count, @mem_type_props, @mem_type_heaps,
      @mem_heap_count, @mem_heap_sizes, @mem_heap_flags
    )
  end

  def dev_ptr -> RawPtr = abi.u64_to_raw(@device_raw)
  def queue_ptr -> RawPtr = abi.u64_to_raw(@queue_raw)

  def queue_ptr_for(q_idx: UInt32, prefer_secondary: Bool) -> RawPtr
    if @queue_count >= 2_u32
      eff = if prefer_secondary && q_idx == 0_u32 then 1_u32 else (q_idx % @queue_count) end
      q_u64 = @queues_raw[eff.to_int]
      if q_u64 != 0_u64 then return abi.u64_to_raw(q_u64) end
    end
    queue_ptr
  end

  pub def destroy!
    return if !@alive
    @alive = false
    dp = dev_ptr
    ip = abi.u64_to_raw(@instance_raw)
    trusted(reason: "draining queue and destroying persistent maps, CB/fence ring, staging buffers, command pool, VkDevice, and VkInstance") do
      _ = vkexec.device_wait_idle(dp)
      for mi in 0_u64...@mapped_mem_handles.size.to_u64
        if @mapped_mem_handles[mi] != 0_u64 then vkexec.unmap_memory(dp, @mapped_mem_handles[mi]) end
      end
      for si in 0...16
        if @submit_fences[si] != 0_u64 then vkexec.destroy_fence(dp, @submit_fences[si], Ffi.null) end
      end
      for ri in 0...2
        if @readback_fences[ri] != 0_u64 then vkexec.destroy_fence(dp, @readback_fences[ri], Ffi.null) end
        if @readback_stg_mem[ri] != 0_u64 then vkexec.free_memory(dp, @readback_stg_mem[ri], Ffi.null) end
        if @readback_stg_buf[ri] != 0_u64 then vkexec.destroy_buffer(dp, @readback_stg_buf[ri], Ffi.null) end
      end
      if @cmd_pool != 0_u64 then vkexec.destroy_cmd_pool(dp, @cmd_pool, Ffi.null) end
      vkexec.destroy_device(dp, Ffi.null)
      vkexec.destroy_instance(ip, Ffi.null)
    end
    @mapped_mem_handles = Array[UInt64].new
    @mapped_mem_ptrs = Array[UInt64].new
    @submit_cbs = FixedArray.filled(0_u64)
    @submit_fences = FixedArray.filled(0_u64)
    @submit_in_flight = FixedArray.filled(false)
    @submit_cursor = 0_u64
    @readback_stg_buf = FixedArray.filled(0_u64)
    @readback_stg_mem = FixedArray.filled(0_u64)
    @readback_stg_cap = FixedArray.filled(0_u64)
    @readback_fences = FixedArray.filled(0_u64)
    @readback_in_flight = FixedArray.filled(false)
    @coherent_mem_handles = Array[UInt64].new
    @timeline_sem_handles = Array[UInt64].new
    @pending_tl_submits = Array[PendingTlSubmit].new
    @queues_raw = FixedArray.filled(0_u64)
    @cmd_pool = 0_u64
    @device_raw = 0_u64
    @queue_raw = 0_u64
    @instance_raw = 0_u64
  end

  def find_mapped_ptr(mem: UInt64) -> UInt64
    for i in 0_u64...@mapped_mem_handles.size.to_u64
      return @mapped_mem_ptrs[i] if @mapped_mem_handles[i] == mem
    end
    0_u64
  end

  def get_or_map_memory_ptr!(mem: UInt64) -> Result[UInt64, Int32]
    cached = find_mapped_ptr(mem)
    return Ok(cached) if cached != 0_u64
    mut pp = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "persistently mapping HOST_VISIBLE VkDeviceMemory (0..VK_WHOLE_SIZE)") do
      vkexec.map_memory(dev_ptr, mem, 0_u64, abi.VK_WHOLE_SIZE, 0_u32, pp.as_mut_ptr)
    end
    return Err(rc) if rc != abi.VK_SUCCESS
    mapped_u64 = endian.read_le_u64(pp.as_bytes, 0_u64)
    if mapped_u64 != 0_u64
      @mapped_mem_handles.push!(mem)
      @mapped_mem_ptrs.push!(mapped_u64)
    end
    Ok(mapped_u64)
  end

  def unmap_cached_memory!(mem: UInt64)
    n = @mapped_mem_handles.size.to_u64
    for i in 0_u64...n
      if @mapped_mem_handles[i] == mem
        trusted(reason: "unmapping persistently mapped VkDeviceMemory before free") do vkexec.unmap_memory(dev_ptr, mem) end
        last = n - 1_u64
        if i != last
          @mapped_mem_handles[i] = @mapped_mem_handles[last]
          @mapped_mem_ptrs[i] = @mapped_mem_ptrs[last]
        end
        _ = @mapped_mem_handles.pop!
        _ = @mapped_mem_ptrs.pop!
        return
      end
    end
  end

  def mark_memory_coherent!(mem: UInt64) = @coherent_mem_handles.push!(mem)

  def unmark_memory_coherent!(mem: UInt64)
    n = @coherent_mem_handles.size.to_u64
    for i in 0_u64...n
      if @coherent_mem_handles[i] == mem
        last = n - 1_u64
        if i != last then @coherent_mem_handles[i] = @coherent_mem_handles[last] end
        _ = @coherent_mem_handles.pop!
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
    trusted(reason: "calling vkQueueWaitIdle on live VkQueue") do vkexec.queue_wait_idle(queue_ptr) end
  end

  pub def device_wait_idle! -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    trusted(reason: "calling vkDeviceWaitIdle on live VkDevice") do vkexec.device_wait_idle(dev_ptr) end
  end

  # ---- Dynamic Device Extensions (`VK_EXT_device_fault` & `VK_EXT_external_memory_host`) ----

  pub def query_device_fault_info! -> Result[abi.VkDeviceFaultSnapshot, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    return Err(abi.VK_ERROR_EXTENSION_NOT_PRESENT) if !supports_device_fault?
    pfn = abi.u64_to_raw(@pfn_get_device_fault_info)
    mut counts = Array[UInt8].filled(32_u64, 0_u8)
    abi.put_u32!(mut counts, abi.VK_OFF_STYPE, abi.VK_STYPE_DEVICE_FAULT_COUNTS_EXT)
    rc1 = trusted(reason: "step 1 vkGetDeviceFaultInfoEXT counts query via Ffi.call") do Ffi.call[Int32](pfn, dev_ptr, counts.as_mut_ptr, Ffi.null) end
    if rc1 != abi.VK_SUCCESS && rc1 != abi.VK_INCOMPLETE
      return Ok(abi.VkDeviceFaultSnapshot.new(vk_result: rc1, description: "", address_info_count: 0_u32, vendor_info_count: 0_u32, vendor_binary_size: 0_u64))
    end
    cb = counts.as_bytes
    addr_cnt = gpu.clamp_device_fault_count(endian.read_le_u32(cb, 16_u64))
    vend_cnt = gpu.clamp_device_fault_count(endian.read_le_u32(cb, 20_u64))
    raw_vbin = endian.read_le_u64(cb, 24_u64)
    vbin_sz = if raw_vbin > 65536_u64 then 65536_u64 else raw_vbin end
    abi.put_u32!(mut counts, 16, addr_cnt)
    abi.put_u32!(mut counts, 20, vend_cnt)
    abi.put_u64!(mut counts, 24, vbin_sz)

    mut addr_buf = Array[UInt8].filled(if addr_cnt > 0_u32 then addr_cnt.to_u64 * 24_u64 else 24_u64 end, 0_u8)
    mut vend_buf = Array[UInt8].filled(if vend_cnt > 0_u32 then vend_cnt.to_u64 * 272_u64 else 272_u64 end, 0_u8)
    mut vbin_buf = Array[UInt8].filled(if vbin_sz > 0_u64 then vbin_sz else 8_u64 end, 0_u8)
    mut info = Array[UInt8].filled(296_u64, 0_u8)
    abi.put_u32!(mut info, abi.VK_OFF_STYPE, abi.VK_STYPE_DEVICE_FAULT_INFO_EXT)
    if addr_cnt > 0_u32 then abi.put_u64!(mut info, 272, ffi.ptr_to_u64(addr_buf.as_mut_ptr)) end
    if vend_cnt > 0_u32 then abi.put_u64!(mut info, 280, ffi.ptr_to_u64(vend_buf.as_mut_ptr)) end
    if vbin_sz > 0_u64 then abi.put_u64!(mut info, 288, ffi.ptr_to_u64(vbin_buf.as_mut_ptr)) end

    rc2 = trusted(reason: "step 2 vkGetDeviceFaultInfoEXT with sized non-null buffers via Ffi.call") do Ffi.call[Int32](pfn, dev_ptr, counts.as_mut_ptr, info.as_mut_ptr) end
    desc = abi.read_cstr(info.as_bytes, 16_u64, 256_u64)
    Ok(abi.VkDeviceFaultSnapshot.new(vk_result: rc2, description: take desc, address_info_count: addr_cnt, vendor_info_count: vend_cnt, vendor_binary_size: vbin_sz))
  end

  pub def query_host_pointer_memory_type_bits(host_ptr: UInt64) -> Result[UInt32, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    return Err(abi.VK_ERROR_EXTENSION_NOT_PRESENT) if !@ext_memory_host_enabled || @pfn_get_mem_host_ptr_props == 0_u64
    eff_align = if @min_imported_host_ptr_align >= 4096_u64 && @min_imported_host_ptr_align <= 65536_u64 then @min_imported_host_ptr_align else 4096_u64 end
    return Err(abi.VK_ERROR_UNKNOWN) if !abi.vk_host_ptr_aligned?(host_ptr, eff_align)
    mut props = Array[UInt8].filled(24_u64, 0_u8)
    abi.put_u32!(mut props, abi.VK_OFF_STYPE, abi.VK_STYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT)
    rc = trusted(reason: "calling vkGetMemoryHostPointerPropertiesEXT via Ffi.call") do
      Ffi.call[Int32](abi.u64_to_raw(@pfn_get_mem_host_ptr_props), dev_ptr, abi.VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, abi.u64_to_raw(host_ptr), props.as_mut_ptr)
    end
    if rc == abi.VK_SUCCESS then Ok(endian.read_le_u32(props.as_bytes, 16_u64)) else Err(rc) end
  end

  # ---- Buffers & Device Memory ----

  pub def create_buffer!(size: UInt64, raw_usage: UInt32, flags: UInt32) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    safe_usage = gpu.sanitize_buffer_usage(raw_usage, @conditional_rendering_enabled, @bda_allowed)
    ci = abi.build_buffer_create_info(size, safe_usage, flags, 0_u64)
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "calling vkCreateBuffer with sanitized usage flags") do vkexec.create_buffer(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
    if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
  end

  pub def destroy_buffer!(buf: UInt64)
    return if !@alive || buf == 0_u64
    trusted(reason: "destroying live VkBuffer handle") do vkexec.destroy_buffer(dev_ptr, buf, Ffi.null) end
  end

  pub def get_buffer_mem_reqs(buf: UInt64) -> abi.VkMemRequirements
    return abi.VkMemRequirements.new(size: 0_u64, alignment: 1_u64, memory_type_bits: 0_u32) if !@alive || buf == 0_u64
    mut reqs = Array[UInt8].filled(24_u64, 0_u8)
    trusted(reason: "querying VkMemoryRequirements for live VkBuffer") do vkexec.get_buffer_mem_reqs(dev_ptr, buf, reqs.as_mut_ptr) end
    rb = reqs.as_bytes
    abi.VkMemRequirements.new(size: endian.read_le_u64(rb, 0_u64), alignment: endian.read_le_u64(rb, 8_u64), memory_type_bits: endian.read_le_u32(rb, 16_u64))
  end

  pub def get_buffer_device_address(buf: UInt64) -> UInt64
    return 0_u64 if !@alive || !@bda_allowed || buf == 0_u64 || @api_version < abi.VK_API_VERSION_1_2
    mut info = Array[UInt8].filled(24_u64, 0_u8)
    abi.put_u32!(mut info, abi.VK_OFF_STYPE, abi.VK_STYPE_BUFFER_DEVICE_ADDRESS_INFO)
    abi.put_u64!(mut info, 16, buf)
    trusted(reason: "querying 64-bit GPU virtual address via vkGetBufferDeviceAddress") do
      vkexec.get_buffer_device_address(dev_ptr, info.as_ptr)
    end
  end

  def finish_allocated_memory!(mem_h: UInt64, mt_idx: UInt32, alloc_sz: UInt64, is_shm_import: Bool) -> UInt64
    mt_flags = @mem_type_props[mt_idx.to_int]
    if (mt_flags & abi.VK_MEM_PROP_HOST_COHERENT) != 0_u32 then mark_memory_coherent!(mem_h) end
    is_host_vis = (mt_flags & abi.VK_MEM_PROP_HOST_VISIBLE) != 0_u32
    if gpu.memory_requires_zero_init?(is_host_vis, is_shm_import) then _ = zero_fill_host_memory!(mem_h, alloc_sz) end
    mem_h
  end

  pub def allocate_memory!(size: UInt64, type_bits: UInt32, required_props: UInt32, host_import_ptr: UInt64) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    alloc_sz = if size == 0_u64 then 4096_u64 else size end
    mt_idx = match find_memory_type_index(type_bits, required_props)
      when Some(i) then i
      when None
        match find_memory_type_index(type_bits, 0_u32)
          when Some(j) then j
          when None    then return Err(abi.VK_ERROR_OUT_OF_DEVICE_MEMORY)
        end
    end
    eff_align = if @min_imported_host_ptr_align >= 4096_u64 && @min_imported_host_ptr_align <= 65536_u64 then @min_imported_host_ptr_align else 4096_u64 end
    if host_import_ptr != 0_u64
      return Err(abi.VK_ERROR_EXTENSION_NOT_PRESENT) if !@ext_memory_host_enabled
      return Err(abi.VK_ERROR_UNKNOWN) if !abi.vk_host_ptr_aligned?(host_import_ptr, eff_align)
    end
    is_shm_import = host_import_ptr != 0_u64
    mut imp_info = Array[UInt8].filled(32_u64, 0_u8)
    p_next = if is_shm_import
      abi.put_u32!(mut imp_info, abi.VK_OFF_STYPE, abi.VK_STYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT)
      abi.put_u32!(mut imp_info, 16, abi.VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT)
      abi.put_u64!(mut imp_info, 24, host_import_ptr)
      ffi.ptr_to_u64(imp_info.as_ptr)
    else
      0_u64
    end
    ai = abi.build_memory_allocate_info(alloc_sz, mt_idx, p_next)
    mut mem_out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "allocating real VkDeviceMemory via vkAllocateMemory") do vkexec.allocate_memory(dev_ptr, ai.as_ptr, Ffi.null, mem_out.as_mut_ptr) end
    return Err(rc) if rc != abi.VK_SUCCESS
    Ok(finish_allocated_memory!(endian.read_le_u64(mem_out.as_bytes, 0_u64), mt_idx, alloc_sz, is_shm_import))
  end

  pub def allocate_memory_by_type_with_flags!(size: UInt64, mem_type_idx: UInt32, alloc_flags: UInt32) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    alloc_sz = if size == 0_u64 then 4096_u64 else size end
    mt_idx = if mem_type_idx < @mem_type_count && mem_type_idx < 32_u32
      mem_type_idx
    else
      match find_memory_type_index(0xFFFF_FFFF_u32, abi.VK_MEM_PROP_HOST_VISIBLE | abi.VK_MEM_PROP_HOST_COHERENT)
        when Some(i) then i
        when None    then return Err(abi.VK_ERROR_OUT_OF_DEVICE_MEMORY)
      end
    end
    eff_flags = if @bda_allowed then alloc_flags else (alloc_flags & (0xFFFF_FFFF_u32 ^ abi.VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT)) end
    mut fl_info = Array[UInt8].filled(24_u64, 0_u8)
    p_next = if eff_flags != 0_u32
      abi.put_u32!(mut fl_info, abi.VK_OFF_STYPE, abi.VK_STYPE_MEMORY_ALLOCATE_FLAGS_INFO)
      abi.put_u32!(mut fl_info, 16, eff_flags)
      ffi.ptr_to_u64(fl_info.as_ptr)
    else
      0_u64
    end
    ai = abi.build_memory_allocate_info(alloc_sz, mt_idx, p_next)
    mut mem_out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "allocating real VkDeviceMemory by explicit memoryTypeIndex and optional VkMemoryAllocateFlagsInfo") do vkexec.allocate_memory(dev_ptr, ai.as_ptr, Ffi.null, mem_out.as_mut_ptr) end
    return Err(rc) if rc != abi.VK_SUCCESS
    Ok(finish_allocated_memory!(endian.read_le_u64(mem_out.as_bytes, 0_u64), mt_idx, alloc_sz, false))
  end

  pub def allocate_memory_by_type!(size: UInt64, mem_type_idx: UInt32) -> Result[UInt64, Int32]
    allocate_memory_by_type_with_flags!(size, mem_type_idx, 0_u32)
  end

  pub def free_memory!(mem: UInt64)
    return if !@alive || mem == 0_u64
    unmap_cached_memory!(mem)
    unmark_memory_coherent!(mem)
    trusted(reason: "freeing live VkDeviceMemory handle") do vkexec.free_memory(dev_ptr, mem, Ffi.null) end
  end

  pub def bind_buffer_memory!(buf: UInt64, mem: UInt64, offset: UInt64) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    trusted(reason: "binding VkDeviceMemory to VkBuffer") do vkexec.bind_buffer_memory(dev_ptr, buf, mem, offset) end
  end

  pub def bind_buffer_memory2!(buf: UInt64, mem: UInt64, offset: UInt64) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    bi = abi.build_bind_memory_info(abi.VK_STYPE_BIND_BUFFER_MEMORY_INFO, buf, mem, offset)
    trusted(reason: "binding VkDeviceMemory to VkBuffer via vkBindBufferMemory2") do vkexec.bind_buffer_memory2(dev_ptr, 1_u32, bi.as_ptr) end
  end

  def zero_fill_host_memory!(mem: UInt64, size: UInt64) -> Int32
    return abi.VK_SUCCESS if size == 0_u64
    mapped_u64 = match get_or_map_memory_ptr!(mem) when Ok(p) then p when Err(e) then return e end
    if mapped_u64 != 0_u64
      trusted(reason: "zero-initializing persistently mapped non-SHM HOST_VISIBLE allocation") do ffi.memset!(ffi.u64_to_ptr(mapped_u64), 0_u8, size) end
      if !is_memory_coherent?(mem)
        mr = abi.build_mapped_memory_range(mem)
        trusted(reason: "flushing non-coherent VkDeviceMemory after zero-init") do _ = vkexec.flush_mapped_ranges(dev_ptr, 1_u32, mr.as_ptr) end
      end
    end
    abi.VK_SUCCESS
  end

  pub def write_memory_range_raw!(mem: UInt64, offset: UInt64, src_ptr: RawPtr, byte_len: UInt64) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    return abi.VK_SUCCESS if byte_len == 0_u64
    mapped_u64 = match get_or_map_memory_ptr!(mem) when Ok(p) then p when Err(e) then return e end
    if mapped_u64 != 0_u64
      trusted(reason: "zero-copy memmove from pinned BulkArena raw pointer into persistently mapped VkDeviceMemory") do
        ffi.memmove!(ffi.u64_to_ptr(mapped_u64 + offset), src_ptr, byte_len)
      end
      if !is_memory_coherent?(mem)
        mr = abi.build_mapped_memory_range(mem)
        trusted(reason: "flushing non-coherent VkDeviceMemory (full-map VUID 00684 compliant)") do _ = vkexec.flush_mapped_ranges(dev_ptr, 1_u32, mr.as_ptr) end
      end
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
    mapped_u64 = match get_or_map_memory_ptr!(mem) when Ok(p) then p when Err(e) then return Err(e) end
    return Err(abi.VK_ERROR_UNKNOWN) if mapped_u64 == 0_u64
    if !is_memory_coherent?(mem)
      mr = abi.build_mapped_memory_range(mem)
      trusted(reason: "invalidating non-coherent VkDeviceMemory before zero-copy raw readback") do _ = vkexec.invalidate_mapped_ranges(dev_ptr, 1_u32, mr.as_ptr) end
    end
    Ok(abi.u64_to_raw(mapped_u64 + offset))
  end

  pub def read_memory_range!(mem: UInt64, offset: UInt64, byte_len: UInt64) -> Result[Array[UInt8], Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    return Ok(Array[UInt8].new) if byte_len == 0_u64
    mapped_u64 = match get_or_map_memory_ptr!(mem) when Ok(p) then p when Err(e) then return Err(e) end
    if !is_memory_coherent?(mem)
      mr = abi.build_mapped_memory_range(mem)
      trusted(reason: "invalidating non-coherent VkDeviceMemory (full-map VUID 00684 compliant)") do _ = vkexec.invalidate_mapped_ranges(dev_ptr, 1_u32, mr.as_ptr) end
    end
    mut out = Array[UInt8].filled(byte_len, 0_u8)
    if mapped_u64 != 0_u64
      trusted(reason: "copying bytes out of persistently mapped VkDeviceMemory into owned buffer") do
        ffi.memmove!(out.as_mut_ptr, ffi.u64_to_ptr(mapped_u64 + offset), byte_len)
      end
    end
    Ok(take out)
  end

  # ---- Images, Views, Samplers, Shaders, Descriptors & Pipelines ----

  pub def create_image_2d!(width: UInt32, height: UInt32, vk_format: UInt32, usage: UInt32, tiling: UInt32) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    return Err(abi.VK_ERROR_UNKNOWN) if !abi.vk_image_extent_valid?(width, height, 1_u32)
    mut ci = Array[UInt8].filled(88_u64, 0_u8)
    abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_IMAGE_CREATE_INFO)
    abi.put_u32!(mut ci, 20, abi.VK_IMAGE_TYPE_2D)
    abi.put_u32!(mut ci, 24, vk_format)
    abi.put_u32!(mut ci, 28, width)
    abi.put_u32!(mut ci, 32, height)
    abi.put_u32!(mut ci, 36, 1_u32)
    abi.put_u32!(mut ci, 40, 1_u32)
    abi.put_u32!(mut ci, 44, 1_u32)
    abi.put_u32!(mut ci, 48, 1_u32)
    abi.put_u32!(mut ci, 52, tiling)
    abi.put_u32!(mut ci, 56, usage)
    abi.put_u32!(mut ci, 80, abi.VK_IMAGE_LAYOUT_UNDEFINED)
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating 2D VkImage via vkCreateImage") do vkexec.create_image(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
    if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
  end

  pub def destroy_image!(img: UInt64)
    return if !@alive || img == 0_u64
    trusted(reason: "destroying live VkImage handle") do vkexec.destroy_image(dev_ptr, img, Ffi.null) end
  end

  pub def get_image_mem_reqs(img: UInt64) -> abi.VkMemRequirements
    return abi.VkMemRequirements.new(size: 0_u64, alignment: 1_u64, memory_type_bits: 0_u32) if !@alive || img == 0_u64
    mut reqs = Array[UInt8].filled(24_u64, 0_u8)
    trusted(reason: "querying VkMemoryRequirements for live VkImage") do vkexec.get_image_mem_reqs(dev_ptr, img, reqs.as_mut_ptr) end
    rb = reqs.as_bytes
    abi.VkMemRequirements.new(size: endian.read_le_u64(rb, 0_u64), alignment: endian.read_le_u64(rb, 8_u64), memory_type_bits: endian.read_le_u32(rb, 16_u64))
  end

  pub def bind_image_memory!(img: UInt64, mem: UInt64, offset: UInt64) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    trusted(reason: "binding VkDeviceMemory to VkImage") do vkexec.bind_image_memory(dev_ptr, img, mem, offset) end
  end

  pub def bind_image_memory2!(img: UInt64, mem: UInt64, offset: UInt64) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    bi = abi.build_bind_memory_info(abi.VK_STYPE_BIND_IMAGE_MEMORY_INFO, img, mem, offset)
    trusted(reason: "binding VkDeviceMemory to VkImage via vkBindImageMemory2") do vkexec.bind_image_memory2(dev_ptr, 1_u32, bi.as_ptr) end
  end

  pub def create_image_view_2d!(img: UInt64, vk_format: UInt32, aspect_mask: UInt32) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    mut ci = Array[UInt8].filled(80_u64, 0_u8)
    abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_IMAGE_VIEW_CREATE_INFO)
    abi.put_u64!(mut ci, 24, img)
    abi.put_u32!(mut ci, 32, abi.VK_IMAGE_VIEW_TYPE_2D)
    abi.put_u32!(mut ci, 36, vk_format)
    abi.put_u32!(mut ci, 56, aspect_mask)
    abi.put_u32!(mut ci, 64, 1_u32)
    abi.put_u32!(mut ci, 72, 1_u32)
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating 2D VkImageView via vkCreateImageView") do vkexec.create_image_view(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
    if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
  end

  pub def destroy_image_view!(view: UInt64)
    return if !@alive || view == 0_u64
    trusted(reason: "destroying live VkImageView handle") do vkexec.destroy_image_view(dev_ptr, view, Ffi.null) end
  end

  pub def create_sampler_basic!(mag_filter: UInt32, min_filter: UInt32, addr_mode: UInt32) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    mut ci = Array[UInt8].filled(80_u64, 0_u8)
    abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_SAMPLER_CREATE_INFO)
    abi.put_u32!(mut ci, 20, mag_filter)
    abi.put_u32!(mut ci, 24, min_filter)
    abi.put_u32!(mut ci, 32, addr_mode)
    abi.put_u32!(mut ci, 36, addr_mode)
    abi.put_u32!(mut ci, 40, addr_mode)
    abi.put_u32!(mut ci, 68, abi.F32_ONE_BITS)
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating VkSampler via vkCreateSampler") do vkexec.create_sampler(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
    if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
  end

  pub def destroy_sampler!(samp: UInt64)
    return if !@alive || samp == 0_u64
    trusted(reason: "destroying live VkSampler handle") do vkexec.destroy_sampler(dev_ptr, samp, Ffi.null) end
  end

  pub def create_shader_module!(spirv_bytes: Bytes) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    return Err(abi.VK_ERROR_UNKNOWN) if spirv_bytes.size < 20_u64 || (spirv_bytes.size % 4_u64) != 0_u64
    mut ci = Array[UInt8].filled(40_u64, 0_u8)
    abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_SHADER_MODULE_CREATE_INFO)
    abi.put_u64!(mut ci, 24, spirv_bytes.size)
    abi.put_u64!(mut ci, 32, ffi.ptr_to_u64(spirv_bytes.as_ptr))
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating VkShaderModule from validated SPIR-V bytes") do vkexec.create_shader_module(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
    if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
  end

  pub def destroy_shader_module!(shmod: UInt64)
    return if !@alive || shmod == 0_u64
    trusted(reason: "destroying live VkShaderModule handle") do vkexec.destroy_shader_module(dev_ptr, shmod, Ffi.null) end
  end

  pub def create_descriptor_set_layout!(bindings: Array[abi.VkDescLayoutBinding]) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    bc = bindings.size.to_u64
    mut b_buf = Array[UInt8].filled(if bc == 0_u64 then 24_u64 else bc * 24_u64 end, 0_u8)
    for i in 0_u64...bc
      off = i.to_int * 24
      abi.put_u32!(mut b_buf, off, bindings[i].binding)
      abi.put_u32!(mut b_buf, off + 4, bindings[i].descriptor_type)
      abi.put_u32!(mut b_buf, off + 8, bindings[i].descriptor_count)
      abi.put_u32!(mut b_buf, off + 12, bindings[i].stage_flags)
    end
    mut ci = Array[UInt8].filled(32_u64, 0_u8)
    abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO)
    abi.put_u32!(mut ci, 20, bc.to_u32)
    if bc > 0_u64 then abi.put_u64!(mut ci, 24, ffi.ptr_to_u64(b_buf.as_ptr)) end
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating VkDescriptorSetLayout via vkCreateDescriptorSetLayout") do vkexec.create_desc_set_layout(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
    if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
  end

  pub def destroy_descriptor_set_layout!(dsl: UInt64)
    return if !@alive || dsl == 0_u64
    trusted(reason: "destroying live VkDescriptorSetLayout handle") do vkexec.destroy_desc_set_layout(dev_ptr, dsl, Ffi.null) end
  end

  pub def create_descriptor_pool!(max_sets: UInt32, desc_type: UInt32, desc_count: UInt32) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    mut ps = Array[UInt8].filled(8_u64, 0_u8)
    abi.put_u32!(mut ps, 0, desc_type)
    abi.put_u32!(mut ps, 4, if desc_count == 0_u32 then 1_u32 else desc_count end)
    mut ci = Array[UInt8].filled(40_u64, 0_u8)
    abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_DESCRIPTOR_POOL_CREATE_INFO)
    abi.put_u32!(mut ci, abi.VK_OFF_FLAGS, abi.VK_DESC_POOL_CREATE_FREE_SET_BIT)
    abi.put_u32!(mut ci, 20, if max_sets == 0_u32 then 1_u32 else max_sets end)
    abi.put_u32!(mut ci, 24, 1_u32)
    abi.put_u64!(mut ci, 32, ffi.ptr_to_u64(ps.as_ptr))
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating VkDescriptorPool via vkCreateDescriptorPool") do vkexec.create_desc_pool(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
    if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
  end

  pub def destroy_descriptor_pool!(pool: UInt64)
    return if !@alive || pool == 0_u64
    trusted(reason: "destroying live VkDescriptorPool handle") do vkexec.destroy_desc_pool(dev_ptr, pool, Ffi.null) end
  end

  pub def reset_descriptor_pool!(pool: UInt64) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive || pool == 0_u64
    trusted(reason: "resetting live VkDescriptorPool via vkResetDescriptorPool") do vkexec.reset_desc_pool(dev_ptr, pool, 0_u32) end
  end

  pub def allocate_descriptor_set!(pool: UInt64, set_layout: UInt64) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    mut sl_buf = Array[UInt8].filled(8_u64, 0_u8)
    abi.put_u64!(mut sl_buf, 0, set_layout)
    mut ai = Array[UInt8].filled(40_u64, 0_u8)
    abi.put_u32!(mut ai, abi.VK_OFF_STYPE, abi.VK_STYPE_DESCRIPTOR_SET_ALLOCATE_INFO)
    abi.put_u64!(mut ai, 16, pool)
    abi.put_u32!(mut ai, 24, 1_u32)
    abi.put_u64!(mut ai, 32, ffi.ptr_to_u64(sl_buf.as_ptr))
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "allocating VkDescriptorSet via vkAllocateDescriptorSets") do vkexec.allocate_desc_sets(dev_ptr, ai.as_ptr, out.as_mut_ptr) end
    if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
  end

  pub def update_descriptor_set_buffer!(dst_set: UInt64, dst_binding: UInt32, desc_type: UInt32, buf: UInt64, offset: UInt64, range: UInt64)
    return if !@alive
    mut binfo = Array[UInt8].filled(24_u64, 0_u8)
    abi.put_u64!(mut binfo, 0, buf)
    abi.put_u64!(mut binfo, 8, offset)
    abi.put_u64!(mut binfo, 16, range)
    mut wr = Array[UInt8].filled(64_u64, 0_u8)
    abi.put_u32!(mut wr, abi.VK_OFF_STYPE, abi.VK_STYPE_WRITE_DESCRIPTOR_SET)
    abi.put_u64!(mut wr, 16, dst_set)
    abi.put_u32!(mut wr, 24, dst_binding)
    abi.put_u32!(mut wr, 32, 1_u32)
    abi.put_u32!(mut wr, 36, desc_type)
    abi.put_u64!(mut wr, 48, ffi.ptr_to_u64(binfo.as_ptr))
    trusted(reason: "updating VkDescriptorSet buffer binding via vkUpdateDescriptorSets") do vkexec.update_desc_sets(dev_ptr, 1_u32, wr.as_ptr, 0_u32, Ffi.null) end
  end

  pub def update_descriptor_set_image!(dst_set: UInt64, dst_binding: UInt32, desc_type: UInt32, sampler: UInt64, image_view: UInt64, image_layout: UInt32)
    return if !@alive
    mut iinfo = Array[UInt8].filled(24_u64, 0_u8)
    abi.put_u64!(mut iinfo, 0, sampler)
    abi.put_u64!(mut iinfo, 8, image_view)
    abi.put_u32!(mut iinfo, 16, image_layout)
    mut wr = Array[UInt8].filled(64_u64, 0_u8)
    abi.put_u32!(mut wr, abi.VK_OFF_STYPE, abi.VK_STYPE_WRITE_DESCRIPTOR_SET)
    abi.put_u64!(mut wr, 16, dst_set)
    abi.put_u32!(mut wr, 24, dst_binding)
    abi.put_u32!(mut wr, 32, 1_u32)
    abi.put_u32!(mut wr, 36, desc_type)
    abi.put_u64!(mut wr, 40, ffi.ptr_to_u64(iinfo.as_ptr))
    trusted(reason: "updating VkDescriptorSet image/sampler binding via vkUpdateDescriptorSets") do vkexec.update_desc_sets(dev_ptr, 1_u32, wr.as_ptr, 0_u32, Ffi.null) end
  end

  pub def create_pipeline_layout!(set_layouts: Array[UInt64], push_stage_flags: UInt32, push_size: UInt32) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    sc = set_layouts.size.to_u64
    mut sl_buf = Array[UInt8].filled(if sc == 0_u64 then 8_u64 else sc * 8_u64 end, 0_u8)
    for i in 0_u64...sc
      abi.put_u64!(mut sl_buf, i.to_int * 8, set_layouts[i])
    end
    mut pc_buf = Array[UInt8].filled(12_u64, 0_u8)
    abi.put_u32!(mut pc_buf, 0, push_stage_flags)
    abi.put_u32!(mut pc_buf, 8, push_size)
    mut ci = Array[UInt8].filled(48_u64, 0_u8)
    abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_PIPELINE_LAYOUT_CREATE_INFO)
    abi.put_u32!(mut ci, 20, sc.to_u32)
    if sc > 0_u64 then abi.put_u64!(mut ci, 24, ffi.ptr_to_u64(sl_buf.as_ptr)) end
    if push_size > 0_u32
      abi.put_u32!(mut ci, 32, 1_u32)
      abi.put_u64!(mut ci, 40, ffi.ptr_to_u64(pc_buf.as_ptr))
    end
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating VkPipelineLayout via vkCreatePipelineLayout") do vkexec.create_pipeline_layout(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
    if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
  end

  pub def destroy_pipeline_layout!(pl: UInt64)
    return if !@alive || pl == 0_u64
    trusted(reason: "destroying live VkPipelineLayout handle") do vkexec.destroy_pipeline_layout(dev_ptr, pl, Ffi.null) end
  end

  pub def create_compute_pipeline!(shader_mod: UInt64, entry_name: StrView, layout: UInt64) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    ep = entry_name.to_string
    mut ci = Array[UInt8].filled(96_u64, 0_u8)
    abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_COMPUTE_PIPELINE_CREATE_INFO)
    abi.put_u32!(mut ci, 24, abi.VK_STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
    abi.put_u32!(mut ci, 44, abi.VK_SHADER_STAGE_COMPUTE_BIT)
    abi.put_u64!(mut ci, 48, shader_mod)
    abi.put_u64!(mut ci, 56, ffi.ptr_to_u64(ep.as_bytes.as_ptr))
    abi.put_u64!(mut ci, 72, layout)
    abi.put_i32!(mut ci, 88, -1_i32)
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating real VkPipeline (compute) via vkCreateComputePipelines") do
      vkexec.create_compute_pipelines(dev_ptr, 0_u64, 1_u32, ci.as_ptr, Ffi.null, out.as_mut_ptr)
    end
    if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
  end

  pub def create_graphics_pipeline!(vert_mod: UInt64, frag_mod: UInt64, entry_name: StrView, layout: UInt64, render_pass: UInt64) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    ep = entry_name.to_string
    ep_u64 = ffi.ptr_to_u64(ep.as_bytes.as_ptr)
    mut stages = Array[UInt8].filled(96_u64, 0_u8)
    abi.put_u32!(mut stages, 0, abi.VK_STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
    abi.put_u32!(mut stages, 20, abi.VK_SHADER_STAGE_VERTEX_BIT)
    abi.put_u64!(mut stages, 24, vert_mod)
    abi.put_u64!(mut stages, 32, ep_u64)
    abi.put_u32!(mut stages, 48, abi.VK_STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
    abi.put_u32!(mut stages, 68, abi.VK_SHADER_STAGE_FRAGMENT_BIT)
    abi.put_u64!(mut stages, 72, frag_mod)
    abi.put_u64!(mut stages, 80, ep_u64)

    mut vtx = Array[UInt8].filled(48_u64, 0_u8)
    abi.put_u32!(mut vtx, 0, abi.VK_STYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO)
    mut ia = Array[UInt8].filled(32_u64, 0_u8)
    abi.put_u32!(mut ia, 0, abi.VK_STYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO)
    abi.put_u32!(mut ia, 20, abi.VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST)
    mut vp = Array[UInt8].filled(48_u64, 0_u8)
    abi.put_u32!(mut vp, 0, abi.VK_STYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO)
    abi.put_u32!(mut vp, 20, 1_u32)
    abi.put_u32!(mut vp, 32, 1_u32)
    mut rast = Array[UInt8].filled(64_u64, 0_u8)
    abi.put_u32!(mut rast, 0, abi.VK_STYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO)
    abi.put_u32!(mut rast, 56, abi.F32_ONE_BITS)
    mut ms = Array[UInt8].filled(48_u64, 0_u8)
    abi.put_u32!(mut ms, 0, abi.VK_STYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO)
    abi.put_u32!(mut ms, 20, 1_u32)
    mut cb_att = Array[UInt8].filled(32_u64, 0_u8)
    abi.put_u32!(mut cb_att, 28, abi.VK_COLOR_COMPONENT_RGBA_BITS)
    mut cb_st = Array[UInt8].filled(56_u64, 0_u8)
    abi.put_u32!(mut cb_st, 0, abi.VK_STYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO)
    abi.put_u32!(mut cb_st, 28, 1_u32)
    abi.put_u64!(mut cb_st, 32, ffi.ptr_to_u64(cb_att.as_ptr))
    mut dyn_arr = Array[UInt8].filled(8_u64, 0_u8)
    abi.put_u32!(mut dyn_arr, 4, 1_u32)
    mut dyn_st = Array[UInt8].filled(32_u64, 0_u8)
    abi.put_u32!(mut dyn_st, 0, abi.VK_STYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO)
    abi.put_u32!(mut dyn_st, 20, 2_u32)
    abi.put_u64!(mut dyn_st, 24, ffi.ptr_to_u64(dyn_arr.as_ptr))

    mut ci = Array[UInt8].filled(144_u64, 0_u8)
    abi.put_u32!(mut ci, 0, abi.VK_STYPE_GRAPHICS_PIPELINE_CREATE_INFO)
    abi.put_u32!(mut ci, 20, 2_u32)
    abi.put_u64!(mut ci, 24, ffi.ptr_to_u64(stages.as_ptr))
    abi.put_u64!(mut ci, 32, ffi.ptr_to_u64(vtx.as_ptr))
    abi.put_u64!(mut ci, 40, ffi.ptr_to_u64(ia.as_ptr))
    abi.put_u64!(mut ci, 56, ffi.ptr_to_u64(vp.as_ptr))
    abi.put_u64!(mut ci, 64, ffi.ptr_to_u64(rast.as_ptr))
    abi.put_u64!(mut ci, 72, ffi.ptr_to_u64(ms.as_ptr))
    abi.put_u64!(mut ci, 88, ffi.ptr_to_u64(cb_st.as_ptr))
    abi.put_u64!(mut ci, 96, ffi.ptr_to_u64(dyn_st.as_ptr))
    abi.put_u64!(mut ci, 104, layout)
    abi.put_u64!(mut ci, 112, render_pass)
    abi.put_i32!(mut ci, 136, -1_i32)

    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating real VkPipeline (graphics) via vkCreateGraphicsPipelines") do
      vkexec.create_graphics_pipelines(dev_ptr, 0_u64, 1_u32, ci.as_ptr, Ffi.null, out.as_mut_ptr)
    end
    if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
  end

  pub def destroy_pipeline!(pipe: UInt64)
    return if !@alive || pipe == 0_u64
    trusted(reason: "destroying live VkPipeline handle") do vkexec.destroy_pipeline(dev_ptr, pipe, Ffi.null) end
  end

  pub def create_color_render_pass!(vk_format: UInt32, final_layout: UInt32) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    mut att = Array[UInt8].filled(36_u64, 0_u8)
    abi.put_u32!(mut att, 4, vk_format)
    abi.put_u32!(mut att, 8, 1_u32)
    abi.put_u32!(mut att, 12, 1_u32)
    abi.put_u32!(mut att, 20, 2_u32)
    abi.put_u32!(mut att, 24, 1_u32)
    abi.put_u32!(mut att, 28, abi.VK_IMAGE_LAYOUT_UNDEFINED)
    abi.put_u32!(mut att, 32, final_layout)
    mut aref = Array[UInt8].filled(8_u64, 0_u8)
    abi.put_u32!(mut aref, 4, abi.VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)
    mut sub = Array[UInt8].filled(72_u64, 0_u8)
    abi.put_u32!(mut sub, 4, abi.VK_PIPELINE_BIND_POINT_GRAPHICS)
    abi.put_u32!(mut sub, 24, 1_u32)
    abi.put_u64!(mut sub, 32, ffi.ptr_to_u64(aref.as_ptr))
    mut ci = Array[UInt8].filled(64_u64, 0_u8)
    abi.put_u32!(mut ci, 0, abi.VK_STYPE_RENDER_PASS_CREATE_INFO)
    abi.put_u32!(mut ci, 20, 1_u32)
    abi.put_u64!(mut ci, 24, ffi.ptr_to_u64(att.as_ptr))
    abi.put_u32!(mut ci, 32, 1_u32)
    abi.put_u64!(mut ci, 40, ffi.ptr_to_u64(sub.as_ptr))
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating VkRenderPass via vkCreateRenderPass") do vkexec.create_render_pass(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
    if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
  end

  pub def destroy_render_pass!(rp: UInt64)
    return if !@alive || rp == 0_u64
    trusted(reason: "destroying live VkRenderPass handle") do vkexec.destroy_render_pass(dev_ptr, rp, Ffi.null) end
  end

  pub def create_framebuffer!(render_pass: UInt64, attachment_view: UInt64, width: UInt32, height: UInt32) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    return Err(abi.VK_ERROR_UNKNOWN) if !abi.vk_image_extent_valid?(width, height, 1_u32)
    mut av = Array[UInt8].filled(8_u64, 0_u8)
    abi.put_u64!(mut av, 0, attachment_view)
    mut ci = Array[UInt8].filled(64_u64, 0_u8)
    abi.put_u32!(mut ci, 0, abi.VK_STYPE_FRAMEBUFFER_CREATE_INFO)
    abi.put_u64!(mut ci, 24, render_pass)
    abi.put_u32!(mut ci, 32, 1_u32)
    abi.put_u64!(mut ci, 40, ffi.ptr_to_u64(av.as_ptr))
    abi.put_u32!(mut ci, 48, width)
    abi.put_u32!(mut ci, 52, height)
    abi.put_u32!(mut ci, 56, 1_u32)
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating VkFramebuffer via vkCreateFramebuffer") do vkexec.create_framebuffer(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
    if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
  end

  pub def destroy_framebuffer!(fb: UInt64)
    return if !@alive || fb == 0_u64
    trusted(reason: "destroying live VkFramebuffer handle") do vkexec.destroy_framebuffer(dev_ptr, fb, Ffi.null) end
  end

  # ---- Fences, Semaphores & Timestamp Query Pools ----

  pub def create_fence!(signaled: Bool) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    mut ci = Array[UInt8].filled(24_u64, 0_u8)
    abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_FENCE_CREATE_INFO)
    if signaled then abi.put_u32!(mut ci, abi.VK_OFF_FLAGS, 1_u32) end
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating VkFence via vkCreateFence") do vkexec.create_fence(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
    if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
  end

  pub def destroy_fence!(fence: UInt64)
    return if !@alive || fence == 0_u64
    trusted(reason: "destroying live VkFence handle") do vkexec.destroy_fence(dev_ptr, fence, Ffi.null) end
  end

  pub def wait_for_fence!(fence: UInt64, timeout_ns: UInt64) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    mut fbuf = Array[UInt8].filled(8_u64, 0_u8)
    abi.put_u64!(mut fbuf, 0, fence)
    trusted(reason: "waiting on VkFence via vkWaitForFences") do vkexec.wait_for_fences(dev_ptr, 1_u32, fbuf.as_ptr, 1_u32, timeout_ns) end
  end

  pub def wait_for_fences!(fences: Array[UInt64], wait_all: Bool, timeout_ns: UInt64) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    cnt = fences.size.to_u32
    return abi.VK_SUCCESS if cnt == 0_u32
    mut fbuf = Array[UInt8].filled(cnt.to_u64 * 8_u64, 0_u8)
    for i in 0_u32...cnt
      abi.put_u64!(mut fbuf, i.to_int * 8, fences[i.to_u64])
    end
    wa = if wait_all then 1_u32 else 0_u32 end
    trusted(reason: "waiting on multi-fence array via vkWaitForFences") do vkexec.wait_for_fences(dev_ptr, cnt, fbuf.as_ptr, wa, timeout_ns) end
  end

  pub def reset_fence!(fence: UInt64) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    mut fbuf = Array[UInt8].filled(8_u64, 0_u8)
    abi.put_u64!(mut fbuf, 0, fence)
    trusted(reason: "resetting VkFence via vkResetFences") do vkexec.reset_fences(dev_ptr, 1_u32, fbuf.as_ptr) end
  end

  pub def get_fence_status(fence: UInt64) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    trusted(reason: "querying VkFence status via vkGetFenceStatus") do vkexec.get_fence_status(dev_ptr, fence) end
  end

  pub def create_semaphore_typed!(is_timeline: Bool, initial_val: UInt64) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    mut tci = Array[UInt8].filled(32_u64, 0_u8)
    mut ci = Array[UInt8].filled(24_u64, 0_u8)
    abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_SEMAPHORE_CREATE_INFO)
    if is_timeline
      abi.put_u32!(mut tci, abi.VK_OFF_STYPE, abi.VK_STYPE_SEMAPHORE_TYPE_CREATE_INFO)
      abi.put_u32!(mut tci, 16, abi.VK_SEMAPHORE_TYPE_TIMELINE)
      abi.put_u64!(mut tci, 24, initial_val)
      abi.put_u64!(mut ci, abi.VK_OFF_PNEXT, ffi.ptr_to_u64(tci.as_ptr))
    end
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating binary/timeline VkSemaphore via vkCreateSemaphore") do vkexec.create_semaphore(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
    return Err(rc) if rc != abi.VK_SUCCESS
    sh = endian.read_le_u64(out.as_bytes, 0_u64)
    if is_timeline && sh != 0_u64 then @timeline_sem_handles.push!(sh) end
    Ok(sh)
  end

  pub def create_semaphore! -> Result[UInt64, Int32]
    create_semaphore_typed!(false, 0_u64)
  end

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
    trusted(reason: "destroying live VkSemaphore handle") do vkexec.destroy_semaphore(dev_ptr, sem, Ffi.null) end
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
        match get_semaphore_counter_value(sh)
          when Ok(cur)
            return true if cur < waits[i].value
          when Err(_) then ()
        end
      end
    end
    false
  end

  def copy_u64_array(src: Array[UInt64]) -> Array[UInt64]
    mut out = Array[UInt64].with_capacity(src.size.to_u64)
    for i in 0_u64...src.size.to_u64
      out.push!(src[i])
    end
    out
  end

  def copy_sem_array(src: Array[abi.VkSemSubmitEntry]) -> Array[abi.VkSemSubmitEntry]
    mut out = Array[abi.VkSemSubmitEntry].with_capacity(src.size.to_u64)
    for i in 0_u64...src.size.to_u64
      e = src[i]
      out.push!(abi.VkSemSubmitEntry.new(semaphore: e.semaphore, value: e.value, stage_mask: e.stage_mask))
    end
    out
  end

  pub def flush_ready_deferred_submits! -> UInt64
    return 0_u64 if !@alive || @pending_tl_submits.size == 0
    mut flushed: UInt64 = 0_u64
    mut progress = true
    while progress && @pending_tl_submits.size > 0
      progress = false
      mut keep = Array[PendingTlSubmit].new
      for i in 0_u64...@pending_tl_submits.size.to_u64
        p_waits = @pending_tl_submits[i].waits
        if !has_unmet_timeline_wait?(p_waits)
          gf = @pending_tl_submits[i].guest_fence
          rf = @pending_tl_submits[i].ring_fence
          if gf != 0_u64
            r1 = submit_cbs_with_semaphores_on_queue_raw!(queue_ptr, @pending_tl_submits[i].cbs, @pending_tl_submits[i].waits, @pending_tl_submits[i].signals, gf)
            if r1 == abi.VK_SUCCESS && rf != 0_u64 then _ = submit_cbs_raw!(Array[UInt64].new, rf) end
          else
            _ = submit_cbs_with_semaphores_on_queue_raw!(queue_ptr, @pending_tl_submits[i].cbs, @pending_tl_submits[i].waits, @pending_tl_submits[i].signals, rf)
          end
          flushed += 1_u64
          progress = true
        else
          keep.push!(PendingTlSubmit.new(
            cbs: copy_u64_array(@pending_tl_submits[i].cbs),
            waits: copy_sem_array(@pending_tl_submits[i].waits),
            signals: copy_sem_array(@pending_tl_submits[i].signals),
            guest_fence: @pending_tl_submits[i].guest_fence,
            ring_fence: @pending_tl_submits[i].ring_fence
          ))
        end
      end
      @pending_tl_submits = take keep
    end
    flushed
  end

  pub def signal_semaphore!(sem: UInt64, val: UInt64) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    mut si = Array[UInt8].filled(32_u64, 0_u8)
    abi.put_u32!(mut si, abi.VK_OFF_STYPE, abi.VK_STYPE_SEMAPHORE_SIGNAL_INFO)
    abi.put_u64!(mut si, 16, sem)
    abi.put_u64!(mut si, 24, val)
    rc = trusted(reason: "signaling timeline VkSemaphore via vkSignalSemaphore") do vkexec.signal_semaphore(dev_ptr, si.as_ptr) end
    if rc == abi.VK_SUCCESS then _ = flush_ready_deferred_submits! end
    rc
  end

  pub def wait_semaphores!(sems: Array[UInt64], vals: Array[UInt64], flags: UInt32, timeout_ns: UInt64) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    cnt = sems.size.to_u32
    return abi.VK_SUCCESS if cnt == 0_u32
    return abi.VK_ERROR_UNKNOWN if vals.size != sems.size
    mut sbuf = Array[UInt8].filled(cnt.to_u64 * 8_u64, 0_u8)
    mut vbuf = Array[UInt8].filled(cnt.to_u64 * 8_u64, 0_u8)
    for i in 0_u32...cnt
      abi.put_u64!(mut sbuf, i.to_int * 8, sems[i.to_u64])
      abi.put_u64!(mut vbuf, i.to_int * 8, vals[i.to_u64])
    end
    mut wi = Array[UInt8].filled(40_u64, 0_u8)
    abi.put_u32!(mut wi, abi.VK_OFF_STYPE, abi.VK_STYPE_SEMAPHORE_WAIT_INFO)
    abi.put_u32!(mut wi, 16, flags)
    abi.put_u32!(mut wi, 20, cnt)
    abi.put_u64!(mut wi, 24, ffi.ptr_to_u64(sbuf.as_ptr))
    abi.put_u64!(mut wi, 32, ffi.ptr_to_u64(vbuf.as_ptr))
    trusted(reason: "waiting on timeline VkSemaphores via vkWaitSemaphores") do vkexec.wait_semaphores(dev_ptr, wi.as_ptr, timeout_ns) end
  end

  pub def get_semaphore_counter_value(sem: UInt64) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "reading timeline VkSemaphore counter via vkGetSemaphoreCounterValue") do vkexec.get_semaphore_counter_value(dev_ptr, sem, out.as_mut_ptr) end
    if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
  end

  pub def create_event! -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    mut ci = Array[UInt8].filled(24_u64, 0_u8)
    abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_EVENT_CREATE_INFO)
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating VkEvent via vkCreateEvent") do vkexec.create_event(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
    if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
  end

  pub def destroy_event!(ev: UInt64)
    return if !@alive || ev == 0_u64
    trusted(reason: "destroying live VkEvent handle") do vkexec.destroy_event(dev_ptr, ev, Ffi.null) end
  end

  pub def set_event!(ev: UInt64) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    trusted(reason: "setting VkEvent via vkSetEvent") do vkexec.set_event(dev_ptr, ev) end
  end

  pub def reset_event!(ev: UInt64) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    trusted(reason: "resetting VkEvent via vkResetEvent") do vkexec.reset_event(dev_ptr, ev) end
  end

  pub def get_event_status(ev: UInt64) -> Int32
    return abi.VK_ERROR_DEVICE_LOST if !@alive
    trusted(reason: "querying VkEvent status via vkGetEventStatus") do vkexec.get_event_status(dev_ptr, ev) end
  end

  pub def create_timestamp_query_pool!(query_count: UInt32) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    return Err(abi.VK_ERROR_EXTENSION_NOT_PRESENT) if !supports_timestamps?
    return Err(abi.VK_ERROR_UNKNOWN) if query_count == 0_u32 || query_count > 4096_u32
    mut ci = Array[UInt8].filled(32_u64, 0_u8)
    abi.put_u32!(mut ci, abi.VK_OFF_STYPE, abi.VK_STYPE_QUERY_POOL_CREATE_INFO)
    abi.put_u32!(mut ci, 20, abi.VK_QUERY_TYPE_TIMESTAMP)
    abi.put_u32!(mut ci, 24, query_count)
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating timestamp VkQueryPool on GRAPHICS|COMPUTE queue") do vkexec.create_query_pool(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr) end
    if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
  end

  pub def destroy_query_pool!(qp: UInt64)
    return if !@alive || qp == 0_u64
    trusted(reason: "destroying live VkQueryPool handle") do vkexec.destroy_query_pool(dev_ptr, qp, Ffi.null) end
  end

  pub def reset_query_pool!(qp: UInt64, first: UInt32, cnt: UInt32)
    return if !@alive || qp == 0_u64 || cnt == 0_u32
    trusted(reason: "resetting host VkQueryPool via vkResetQueryPool") do vkexec.reset_query_pool(dev_ptr, qp, first, cnt) end
  end

  pub def get_query_pool_results_raw!(qp: UInt64, first: UInt32, cnt: UInt32, data_sz: UInt64, stride: UInt64, flags: UInt32) -> (Int32, Array[UInt8])
    return (abi.VK_ERROR_DEVICE_LOST, Array[UInt8].new) if !@alive
    return (abi.VK_ERROR_UNKNOWN, Array[UInt8].new) if data_sz == 0_u64 || data_sz > 1_048_576_u64
    mut out = Array[UInt8].filled(data_sz, 0_u8)
    rc = trusted(reason: "reading VkQueryPool results via vkGetQueryPoolResults") do
      vkexec.get_query_pool_results(dev_ptr, qp, first, cnt, data_sz, out.as_mut_ptr, stride, flags)
    end
    (rc, take out)
  end

  pub def read_timestamp_u64!(qp: UInt64, query_index: UInt32) -> Result[UInt64, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    return Err(abi.VK_ERROR_EXTENSION_NOT_PRESENT) if !supports_timestamps?
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "reading 64-bit GPU timestamp via vkGetQueryPoolResults") do
      vkexec.get_query_pool_results(dev_ptr, qp, query_index, 1_u32, 8_u64, out.as_mut_ptr, 8_u64, abi.VK_QUERY_RESULT_64_WAIT_BITS)
    end
    if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
  end

  # ---- 16-Slot Reusable (VkCommandBuffer, VkFence) Ring & Async HCMD Submission ----

  def alloc_one_cmd_buffer! -> Result[UInt64, Int32]
    mut ai = Array[UInt8].filled(32_u64, 0_u8)
    abi.put_u32!(mut ai, abi.VK_OFF_STYPE, abi.VK_STYPE_COMMAND_BUFFER_ALLOCATE_INFO)
    abi.put_u64!(mut ai, 16, @cmd_pool)
    abi.put_u32!(mut ai, 28, 1_u32)
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "allocating primary VkCommandBuffer from device pool") do vkexec.alloc_cmd_buffers(dev_ptr, ai.as_ptr, out.as_mut_ptr) end
    if rc == abi.VK_SUCCESS then Ok(endian.read_le_u64(out.as_bytes, 0_u64)) else Err(rc) end
  end

  def free_one_cmd_buffer!(cb_u64: UInt64)
    return if cb_u64 == 0_u64
    mut cbuf = Array[UInt8].filled(8_u64, 0_u8)
    abi.put_u64!(mut cbuf, 0, cb_u64)
    trusted(reason: "freeing temporary VkCommandBuffer back to pool") do vkexec.free_cmd_buffers(dev_ptr, @cmd_pool, 1_u32, cbuf.as_ptr) end
  end

  pub def retire_completed_submits! -> UInt64
    return 0_u64 if !@alive
    mut retired: UInt64 = 0_u64
    for i in 0...16
      if @submit_in_flight[i] && @submit_fences[i] != 0_u64
        if get_fence_status(@submit_fences[i]) == abi.VK_SUCCESS
          @submit_in_flight[i] = false
          retired += 1_u64
        end
      end
    end
    retired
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
          free_one_cmd_buffer!(cb_h)
          return Err(e)
      end
      @submit_cbs[si] = cb_h
      @submit_fences[si] = fen_h
      @submit_in_flight[si] = false
      return Ok(slot)
    end
    if @submit_in_flight[si]
      rc_w = wait_for_fence!(@submit_fences[si], abi.VK_FENCE_WAIT_TIMEOUT_NS)
      return Err(rc_w) if rc_w != abi.VK_SUCCESS
      @submit_in_flight[si] = false
    end
    rc_rf = reset_fence!(@submit_fences[si])
    return Err(rc_rf) if rc_rf != abi.VK_SUCCESS
    rc_rcb = trusted(reason: "resetting reusable VkCommandBuffer from submit ring") do vkexec.reset_cmd_buffer(abi.u64_to_raw(@submit_cbs[si]), 0_u32) end
    return Err(rc_rcb) if rc_rcb != abi.VK_SUCCESS
    Ok(slot)
  end

  def pack_sem_submit_infos(entries: Array[abi.VkSemSubmitEntry]) -> Array[UInt8]
    n = entries.size.to_u64
    mut buf = Array[UInt8].filled(if n == 0_u64 then 48_u64 else n * 48_u64 end, 0_u8)
    for i in 0_u64...n
      off = i.to_int * 48
      abi.put_u32!(mut buf, off, abi.VK_STYPE_SEMAPHORE_SUBMIT_INFO)
      abi.put_u64!(mut buf, off + 16, entries[i].semaphore)
      abi.put_u64!(mut buf, off + 24, entries[i].value)
      sm = entries[i].stage_mask
      abi.put_u64!(mut buf, off + 32, if sm == 0_u64 then abi.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT.to_u64 else sm end)
    end
    buf
  end

  def submit_cbs_with_semaphores_on_queue_raw!(
    q_ptr: RawPtr,
    cbs: Array[UInt64],
    waits: Array[abi.VkSemSubmitEntry],
    signals: Array[abi.VkSemSubmitEntry],
    fence: UInt64
  ) -> Int32
    cnt = cbs.size.to_u32
    w_cnt = waits.size.to_u32
    s_cnt = signals.size.to_u32
    if cnt == 0_u32 && w_cnt == 0_u32 && s_cnt == 0_u32
      return abi.VK_SUCCESS if fence == 0_u64
      if @api_version >= gpu.VK_API_VERSION_1_3
        return trusted(reason: "queue-order 0-CB sentinel vkQueueSubmit2 for async ring retirement") do vkexec.queue_submit2(q_ptr, 0_u32, Ffi.null, fence) end
      else
        return trusted(reason: "queue-order 0-CB sentinel vkQueueSubmit for async ring retirement") do vkexec.queue_submit(q_ptr, 0_u32, Ffi.null, fence) end
      end
    end
    if @api_version >= gpu.VK_API_VERSION_1_3
      mut cbsis = Array[UInt8].filled(if cnt == 0_u32 then 32_u64 else cnt.to_u64 * 32_u64 end, 0_u8)
      for i in 0_u32...cnt
        off = i.to_int * 32
        abi.put_u32!(mut cbsis, off, abi.VK_STYPE_COMMAND_BUFFER_SUBMIT_INFO)
        abi.put_u64!(mut cbsis, off + 16, cbs[i.to_u64])
      end
      w_buf = pack_sem_submit_infos(waits)
      s_buf = pack_sem_submit_infos(signals)
      mut si2 = Array[UInt8].filled(64_u64, 0_u8)
      abi.put_u32!(mut si2, abi.VK_OFF_STYPE, abi.VK_STYPE_SUBMIT_INFO_2)
      if w_cnt > 0_u32
        abi.put_u32!(mut si2, 20, w_cnt)
        abi.put_u64!(mut si2, 24, ffi.ptr_to_u64(w_buf.as_ptr))
      end
      if cnt > 0_u32
        abi.put_u32!(mut si2, 32, cnt)
        abi.put_u64!(mut si2, 40, ffi.ptr_to_u64(cbsis.as_ptr))
      end
      if s_cnt > 0_u32
        abi.put_u32!(mut si2, 48, s_cnt)
        abi.put_u64!(mut si2, 56, ffi.ptr_to_u64(s_buf.as_ptr))
      end
      trusted(reason: "submitting batched VkCommandBuffers + wait/signal semaphores via Vulkan 1.3 vkQueueSubmit2") do vkexec.queue_submit2(q_ptr, 1_u32, si2.as_ptr, fence) end
    else
      mut cbuf = Array[UInt8].filled(if cnt == 0_u32 then 8_u64 else cnt.to_u64 * 8_u64 end, 0_u8)
      for i in 0_u32...cnt
        abi.put_u64!(mut cbuf, i.to_int * 8, cbs[i.to_u64])
      end
      mut si = Array[UInt8].filled(72_u64, 0_u8)
      abi.put_u32!(mut si, abi.VK_OFF_STYPE, abi.VK_STYPE_SUBMIT_INFO)
      abi.put_u32!(mut si, 40, cnt)
      if cnt > 0_u32 then abi.put_u64!(mut si, 48, ffi.ptr_to_u64(cbuf.as_ptr)) end
      trusted(reason: "submitting batched VkCommandBuffers via vkQueueSubmit") do vkexec.queue_submit(q_ptr, 1_u32, si.as_ptr, fence) end
    end
  end

  def submit_cbs_raw!(cbs: Array[UInt64], fence: UInt64) -> Int32
    submit_cbs_with_semaphores_on_queue_raw!(queue_ptr, cbs, Array[abi.VkSemSubmitEntry].new, Array[abi.VkSemSubmitEntry].new, fence)
  end

  def submit_and_wait!(cb_u64: UInt64, fence: UInt64) -> Int32
    mut cbs = Array[UInt64].with_capacity(1_u64)
    cbs.push!(cb_u64)
    rc_s = submit_cbs_raw!(cbs, fence)
    return rc_s if rc_s != abi.VK_SUCCESS
    if fence != 0_u64 then wait_for_fence!(fence, abi.VK_FENCE_WAIT_TIMEOUT_NS) else queue_wait_idle! end
  end

  pub def replay_hcmd_and_submit!(hcmd_bytes: Bytes, table: replay.VkReplayTable) -> abi.HcmdReplayStats
    replay_hcmd_and_submit_with_fence!(hcmd_bytes, table, 0_u64)
  end

  pub def replay_hcmd_and_submit_with_fence!(hcmd_bytes: Bytes, table: replay.VkReplayTable, fence_vk_handle: UInt64) -> abi.HcmdReplayStats
    return abi.HcmdReplayStats.new(vk_result: abi.VK_ERROR_DEVICE_LOST, records_replayed: 0_u64, dispatches_executed: 0_u64, draws_executed: 0_u64, copies_executed: 0_u64, clears_executed: 0_u64) if !@alive
    _ = retire_completed_submits!
    slot = match acquire_submit_slot!
      when Ok(s)  then s
      when Err(e) then return abi.HcmdReplayStats.new(vk_result: e, records_replayed: 0_u64, dispatches_executed: 0_u64, draws_executed: 0_u64, copies_executed: 0_u64, clears_executed: 0_u64)
    end
    cb_u64 = @submit_cbs[slot.to_int]
    st = replay.record_hcmd_into_cb!(abi.u64_to_raw(cb_u64), hcmd_bytes, table, supports_timestamps?)
    return st if st.vk_result != abi.VK_SUCCESS
    wait_fen = if fence_vk_handle != 0_u64 then fence_vk_handle else @submit_fences[slot.to_int] end
    rc_sub = submit_and_wait!(cb_u64, wait_fen)
    abi.HcmdReplayStats.new(
      vk_result: rc_sub, records_replayed: st.records_replayed, dispatches_executed: st.dispatches_executed,
      draws_executed: st.draws_executed, copies_executed: st.copies_executed, clears_executed: st.clears_executed
    )
  end

  pub def replay_hcmd_batch_async_on_queue!(
    q_idx: UInt32,
    streams: Array[Bytes],
    table: replay.VkReplayTable,
    waits: Array[abi.VkSemSubmitEntry],
    signals: Array[abi.VkSemSubmitEntry],
    guest_fence_vk: UInt64
  ) -> abi.HcmdReplayStats
    return abi.HcmdReplayStats.new(vk_result: abi.VK_ERROR_DEVICE_LOST, records_replayed: 0_u64, dispatches_executed: 0_u64, draws_executed: 0_u64, copies_executed: 0_u64, clears_executed: 0_u64) if !@alive
    _ = flush_ready_deferred_submits!
    _ = retire_completed_submits!
    unmet_tl = has_unmet_timeline_wait?(waits)
    q_ptr = queue_ptr_for(q_idx, unmet_tl)
    total_streams = streams.size.to_u64
    if total_streams == 0_u64
      if unmet_tl && @queue_count == 1_u32
        @pending_tl_submits.push!(PendingTlSubmit.new(cbs: Array[UInt64].new, waits: copy_sem_array(waits), signals: copy_sem_array(signals), guest_fence: guest_fence_vk, ring_fence: 0_u64))
        return abi.HcmdReplayStats.new(vk_result: abi.VK_SUCCESS, records_replayed: 0_u64, dispatches_executed: 0_u64, draws_executed: 0_u64, copies_executed: 0_u64, clears_executed: 0_u64)
      end
      rc_e = if guest_fence_vk != 0_u64 || waits.size > 0 || signals.size > 0
        submit_cbs_with_semaphores_on_queue_raw!(q_ptr, Array[UInt64].new, waits, signals, guest_fence_vk)
      else
        abi.VK_SUCCESS
      end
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
        slot = match acquire_submit_slot!
          when Ok(s)  then s
          when Err(e) then return abi.HcmdReplayStats.new(vk_result: e, records_replayed: recs, dispatches_executed: dispatches, draws_executed: draws, copies_executed: copies, clears_executed: clears)
        end
        cb_u64 = @submit_cbs[slot.to_int]
        st = replay.record_hcmd_into_cb!(abi.u64_to_raw(cb_u64), streams[offset + bi], table, supports_timestamps?)
        return abi.HcmdReplayStats.new(vk_result: st.vk_result, records_replayed: recs, dispatches_executed: dispatches, draws_executed: draws, copies_executed: copies, clears_executed: clears) if st.vk_result != abi.VK_SUCCESS
        recs += st.records_replayed; dispatches += st.dispatches_executed; draws += st.draws_executed; copies += st.copies_executed; clears += st.clears_executed
        batch_cbs.push!(cb_u64)
        batch_slots.push!(slot)
      end
      last_slot = batch_slots[batch_slots.size.to_u64 - 1_u64].to_int
      ring_fence = @submit_fences[last_slot]
      chunk_waits = if is_first_chunk then waits else empty_sems end
      chunk_sigs = if is_last_chunk then signals else empty_sems end
      if is_first_chunk && unmet_tl && @queue_count == 1_u32
        gf_eff = if is_last_chunk then guest_fence_vk else 0_u64 end
        @pending_tl_submits.push!(PendingTlSubmit.new(cbs: copy_u64_array(batch_cbs), waits: copy_sem_array(chunk_waits), signals: copy_sem_array(chunk_sigs), guest_fence: gf_eff, ring_fence: ring_fence))
        @submit_in_flight[last_slot] = true
      else
        rc_sub = if is_last_chunk && guest_fence_vk != 0_u64
          r1 = submit_cbs_with_semaphores_on_queue_raw!(q_ptr, batch_cbs, chunk_waits, chunk_sigs, guest_fence_vk)
          if r1 == abi.VK_SUCCESS then submit_cbs_with_semaphores_on_queue_raw!(q_ptr, Array[UInt64].new, empty_sems, empty_sems, ring_fence) else r1 end
        else
          submit_cbs_with_semaphores_on_queue_raw!(q_ptr, batch_cbs, chunk_waits, chunk_sigs, ring_fence)
        end
        return abi.HcmdReplayStats.new(vk_result: rc_sub, records_replayed: recs, dispatches_executed: dispatches, draws_executed: draws, copies_executed: copies, clears_executed: clears) if rc_sub != abi.VK_SUCCESS
        for si in 0_u64...batch_slots.size.to_u64
          s_idx = batch_slots[si].to_int
          @submit_in_flight[s_idx] = (s_idx == last_slot)
        end
      end
      offset += chunk_n
    end
    _ = flush_ready_deferred_submits!
    abi.HcmdReplayStats.new(vk_result: abi.VK_SUCCESS, records_replayed: recs, dispatches_executed: dispatches, draws_executed: draws, copies_executed: copies, clears_executed: clears)
  end

  pub def replay_hcmd_batch_async_with_semaphores!(
    streams: Array[Bytes],
    table: replay.VkReplayTable,
    waits: Array[abi.VkSemSubmitEntry],
    signals: Array[abi.VkSemSubmitEntry],
    guest_fence_vk: UInt64
  ) -> abi.HcmdReplayStats
    replay_hcmd_batch_async_on_queue!(0_u32, streams, table, waits, signals, guest_fence_vk)
  end

  pub def replay_hcmd_batch_async!(streams: Array[Bytes], table: replay.VkReplayTable, guest_fence_vk: UInt64) -> abi.HcmdReplayStats
    replay_hcmd_batch_async_with_semaphores!(streams, table, Array[abi.VkSemSubmitEntry].new, Array[abi.VkSemSubmitEntry].new, guest_fence_vk)
  end

  # ---- Zero-Copy HPRS Linear VRAM Export & Pipelined WSI Readback ----

  def record_image_to_buffer_copy_cb!(cb_ptr: RawPtr, img: UInt64, dst_buf: UInt64, width: UInt32, height: UInt32, current_layout: UInt32) -> Int32
    bi = abi.build_cmd_buf_begin_one_time
    rc_beg = trusted(reason: "beginning CB for image-to-buffer copy") do vkexec.begin_cmd_buffer(cb_ptr, bi.as_ptr) end
    return rc_beg if rc_beg != abi.VK_SUCCESS
    ib1 = abi.build_image_memory_barrier(img, abi.VK_ACCESS_MEMORY_WRITE_BIT, abi.VK_ACCESS_TRANSFER_READ_BIT, current_layout, abi.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
    bic = abi.build_buffer_image_copy(width, height, abi.VK_IMAGE_ASPECT_COLOR_BIT)
    restore_layout = if current_layout == abi.VK_IMAGE_LAYOUT_UNDEFINED then abi.VK_IMAGE_LAYOUT_GENERAL else current_layout end
    ib2 = abi.build_image_memory_barrier(img, abi.VK_ACCESS_TRANSFER_READ_BIT, abi.VK_ACCESS_MEMORY_WRITE_BIT | abi.VK_ACCESS_MEMORY_READ_BIT, abi.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, restore_layout)
    trusted(reason: "recording barrier + vkCmdCopyImageToBuffer + restore barrier") do
      vkexec.cmd_pipeline_barrier(cb_ptr, abi.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, abi.VK_PIPELINE_STAGE_TRANSFER_BIT, 0_u32, 0_u32, Ffi.null, 0_u32, Ffi.null, 1_u32, ib1.as_ptr)
      vkexec.cmd_copy_img_to_buf(cb_ptr, img, abi.VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_buf, 1_u32, bic.as_ptr)
      vkexec.cmd_pipeline_barrier(cb_ptr, abi.VK_PIPELINE_STAGE_TRANSFER_BIT, abi.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0_u32, 0_u32, Ffi.null, 0_u32, Ffi.null, 1_u32, ib2.as_ptr)
    end
    trusted(reason: "ending image-to-buffer copy CB") do vkexec.end_cmd_buffer(cb_ptr) end
  end

  pub def create_exported_linear_surface!(width: UInt32, height: UInt32, bpp: UInt32) -> Result[abi.ExportedLinearSurface, Int32]
    return Err(abi.VK_ERROR_DEVICE_LOST) if !@alive
    return Err(abi.VK_ERROR_EXTENSION_NOT_PRESENT) if !supports_external_memory_fd?
    return Err(abi.VK_ERROR_UNKNOWN) if !abi.vk_image_extent_valid?(width, height, 1_u32) || bpp < 1_u32 || bpp > 16_u32
    byte_len = abi.vk_readback_buffer_bytes(width, height, bpp)
    handle_types = abi.VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT | (if @ext_memory_dma_buf_enabled then abi.VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT else 0_u32 end)
    mut ext_bi = Array[UInt8].filled(24_u64, 0_u8)
    abi.put_u32!(mut ext_bi, abi.VK_OFF_STYPE, abi.VK_STYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO)
    abi.put_u32!(mut ext_bi, 16, handle_types)
    ci = abi.build_buffer_create_info(byte_len, abi.VK_BUFFER_USAGE_TRANSFER_DST | abi.VK_BUFFER_USAGE_TRANSFER_SRC, 0_u32, ffi.ptr_to_u64(ext_bi.as_ptr))
    mut buf_out = Array[UInt8].filled(8_u64, 0_u8)
    rc_b = trusted(reason: "creating exportable linear VkBuffer for HPRS zero-copy NVENC/VA-API") do vkexec.create_buffer(dev_ptr, ci.as_ptr, Ffi.null, buf_out.as_mut_ptr) end
    return Err(rc_b) if rc_b != abi.VK_SUCCESS
    buf_h = endian.read_le_u64(buf_out.as_bytes, 0_u64)

    reqs = get_buffer_mem_reqs(buf_h)
    mt_idx = match find_memory_type_index(reqs.memory_type_bits, abi.VK_MEM_PROP_DEVICE_LOCAL)
      when Some(i) then i
      when None
        match find_memory_type_index(reqs.memory_type_bits, 0_u32)
          when Some(j) then j
          when None
            destroy_buffer!(buf_h)
            return Err(abi.VK_ERROR_OUT_OF_DEVICE_MEMORY)
        end
    end
    mut ded_ai = Array[UInt8].filled(32_u64, 0_u8)
    abi.put_u32!(mut ded_ai, abi.VK_OFF_STYPE, abi.VK_STYPE_MEMORY_DEDICATED_ALLOCATE_INFO)
    abi.put_u64!(mut ded_ai, 24, buf_h)
    mut exp_ai = Array[UInt8].filled(24_u64, 0_u8)
    abi.put_u32!(mut exp_ai, abi.VK_OFF_STYPE, abi.VK_STYPE_EXPORT_MEMORY_ALLOCATE_INFO)
    abi.put_u64!(mut exp_ai, abi.VK_OFF_PNEXT, ffi.ptr_to_u64(ded_ai.as_ptr))
    abi.put_u32!(mut exp_ai, 16, handle_types)
    ai = abi.build_memory_allocate_info(reqs.size, mt_idx, ffi.ptr_to_u64(exp_ai.as_ptr))
    mut mem_out = Array[UInt8].filled(8_u64, 0_u8)
    rc_m = trusted(reason: "allocating exportable DEVICE_LOCAL VkDeviceMemory (OPAQUE_FD)") do vkexec.allocate_memory(dev_ptr, ai.as_ptr, Ffi.null, mem_out.as_mut_ptr) end
    if rc_m != abi.VK_SUCCESS
      destroy_buffer!(buf_h)
      return Err(rc_m)
    end
    mem_h = endian.read_le_u64(mem_out.as_bytes, 0_u64)
    rc_bind = bind_buffer_memory!(buf_h, mem_h, 0_u64)
    if rc_bind != abi.VK_SUCCESS
      free_memory!(mem_h)
      destroy_buffer!(buf_h)
      return Err(rc_bind)
    end
    mut gfi = Array[UInt8].filled(32_u64, 0_u8)
    abi.put_u32!(mut gfi, abi.VK_OFF_STYPE, abi.VK_STYPE_MEMORY_GET_FD_INFO_KHR)
    abi.put_u64!(mut gfi, 16, mem_h)
    abi.put_u32!(mut gfi, 24, abi.VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT)
    mut fd_out = Array[UInt8].filled(4_u64, 0_u8)
    rc_fd = trusted(reason: "exporting OPAQUE_FD via vkGetMemoryFdKHR (Ffi.call)") do
      Ffi.call[Int32](abi.u64_to_raw(@pfn_get_mem_fd_khr), dev_ptr, gfi.as_ptr, fd_out.as_mut_ptr)
    end
    if rc_fd != abi.VK_SUCCESS
      dt.log_error_line(dt.format_vk_error("helios-host/vk-exec", 0_u64, "vkGetMemoryFdKHR", rc_fd, "OPAQUE_FD export failed"))
      free_memory!(mem_h)
      destroy_buffer!(buf_h)
      return Err(rc_fd)
    end
    Ok(abi.ExportedLinearSurface.new(
      buf: buf_h, mem: mem_h, fd: endian.read_le_i32(fd_out.as_bytes, 0_u64),
      width: width, height: height, stride: width * bpp, allocation_size: reqs.size, memory_type_index: mt_idx
    ))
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
    rc_rec = record_image_to_buffer_copy_cb!(abi.u64_to_raw(cb_u64), img, dst_buf, width, height, current_layout)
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
    if @readback_stg_mem[s] != 0_u64
      free_memory!(@readback_stg_mem[s])
      @readback_stg_mem[s] = 0_u64
    end
    if @readback_stg_buf[s] != 0_u64
      destroy_buffer!(@readback_stg_buf[s])
      @readback_stg_buf[s] = 0_u64
    end
    @readback_stg_cap[s] = 0_u64

    stg_buf = match create_buffer!(byte_len, abi.VK_BUFFER_USAGE_TRANSFER_DST, 0_u32) when Ok(b) then b when Err(e) then return Err(e) end
    reqs = get_buffer_mem_reqs(stg_buf)
    cached_coh = abi.VK_MEM_PROP_HOST_VISIBLE | abi.VK_MEM_PROP_HOST_COHERENT | abi.VK_MEM_PROP_HOST_CACHED
    cached_nc = abi.VK_MEM_PROP_HOST_VISIBLE | abi.VK_MEM_PROP_HOST_CACHED
    coh_props = abi.VK_MEM_PROP_HOST_VISIBLE | abi.VK_MEM_PROP_HOST_COHERENT
    stg_mt = match find_memory_type_index(reqs.memory_type_bits, cached_coh)
      when Some(i) then i
      when None
        match find_memory_type_index(reqs.memory_type_bits, cached_nc)
          when Some(j) then j
          when None
            match find_memory_type_index(reqs.memory_type_bits, coh_props)
              when Some(k) then k
              when None
                destroy_buffer!(stg_buf)
                return Err(abi.VK_ERROR_OUT_OF_DEVICE_MEMORY)
            end
        end
    end
    ai = abi.build_memory_allocate_info(reqs.size, stg_mt, 0_u64)
    mut mem_out = Array[UInt8].filled(8_u64, 0_u8)
    rc_alloc = trusted(reason: "allocating reusable CPU-cached WSI readback staging VkDeviceMemory") do vkexec.allocate_memory(dev_ptr, ai.as_ptr, Ffi.null, mem_out.as_mut_ptr) end
    if rc_alloc != abi.VK_SUCCESS
      destroy_buffer!(stg_buf)
      return Err(rc_alloc)
    end
    stg_mem = endian.read_le_u64(mem_out.as_bytes, 0_u64)
    if (@mem_type_props[stg_mt.to_int] & abi.VK_MEM_PROP_HOST_COHERENT) != 0_u32 then mark_memory_coherent!(stg_mem) end
    rc_bind = bind_buffer_memory!(stg_buf, stg_mem, 0_u64)
    if rc_bind != abi.VK_SUCCESS
      free_memory!(stg_mem)
      destroy_buffer!(stg_buf)
      return Err(rc_bind)
    end
    if @readback_fences[s] == 0_u64
      match create_fence!(false)
        when Ok(f) then @readback_fences[s] = f
        when Err(e)
          free_memory!(stg_mem)
          destroy_buffer!(stg_buf)
          return Err(e)
      end
    end
    _ = get_or_map_memory_ptr!(stg_mem)
    @readback_stg_buf[s] = stg_buf
    @readback_stg_mem[s] = stg_mem
    @readback_stg_cap[s] = byte_len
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
    rc_rec = record_image_to_buffer_copy_cb!(abi.u64_to_raw(cb_u64), img, @readback_stg_buf[s], width, height, current_layout)
    return rc_rec if rc_rec != abi.VK_SUCCESS
    mut cbs = Array[UInt64].with_capacity(1_u64)
    cbs.push!(cb_u64)
    rc_sub = submit_cbs_raw!(cbs, @readback_fences[s])
    return rc_sub if rc_sub != abi.VK_SUCCESS
    rc_sen = submit_cbs_raw!(Array[UInt64].new, @submit_fences[cb_slot.to_int])
    return rc_sen if rc_sen != abi.VK_SUCCESS
    @submit_in_flight[cb_slot.to_int] = true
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

  pub def readback_image_rgba!(img: UInt64, width: UInt32, height: UInt32, bpp: UInt32, current_layout: UInt32) -> Result[Array[UInt8], Int32]
    rc_k = kick_readback_image_async!(0, img, width, height, bpp, current_layout)
    return Err(rc_k) if rc_k != abi.VK_SUCCESS
    collect_readback_image!(0, abi.vk_readback_buffer_bytes(width, height, bpp))
  end
end

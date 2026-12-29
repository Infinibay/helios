# Helios Host — Pure Demantoid Headless Vulkan 1.3 Execution Engine
#
# Executes real Vulkan 1.3 device creation, buffers, memory (with COHERENT_SHM
# `VK_EXT_external_memory_host` import and mandatory zero-init of fallback
# `HOST_VISIBLE` allocations), images/views/samplers, SPIR-V shader modules,
# descriptor layouts/pools/sets, compute pipelines, render passes, framebuffers,
# fences/semaphores, HCMD command-stream replay onto real `VkCommandBuffer` +
# `vkQueueSubmit`, and real `VkImage` RGBA/BGRA readback for WSI Present.
#
# 100% pure Demantoid (ZERO custom C files) and 100% vendor-neutral (`libvulkan.so.1`).
# Enforces EVERY `helios-ops` safety invariant:
# - NEVER enables `VK_KHR_swapchain` / surface extensions on headless host
# - Sanitizes buffer usage via `gpu_backend.sanitize_buffer_usage`
# - Zero-initializes non-SHM `HOST_VISIBLE` allocations via `gpu_backend.memory_requires_zero_init?`
# - Gates timestamps via `gpu_backend.queue_supports_timestamps?`
# - Bounds `VK_EXT_device_fault` query counts via `gpu_backend.clamp_device_fault_count`

module HeliosHostVkExec

import std.core.endian as endian
import std.os.ffi as ffi
import gpu_backend as gpu
import helios_proto.cmd_stream as cmd_stream
import helios_proto.codec as codec
import helios_proto.handle as handle

# ============================================================================
# 1. Vulkan 1.3 Constants (x86_64 LP64 ABI)
# ============================================================================

pub const VK_SUCCESS: Int32 = 0_i32
pub const VK_NOT_READY: Int32 = 1_i32
pub const VK_TIMEOUT: Int32 = 2_i32
pub const VK_INCOMPLETE: Int32 = 5_i32
pub const VK_ERROR_OUT_OF_HOST_MEMORY: Int32 = -1_i32
pub const VK_ERROR_OUT_OF_DEVICE_MEMORY: Int32 = -2_i32
pub const VK_ERROR_INITIALIZATION_FAILED: Int32 = -3_i32
pub const VK_ERROR_DEVICE_LOST: Int32 = -4_i32
pub const VK_ERROR_EXTENSION_NOT_PRESENT: Int32 = -7_i32
pub const VK_ERROR_UNKNOWN: Int32 = -13_i32

# VkStructureType
pub const VK_STYPE_APPLICATION_INFO: UInt32 = 0_u32
pub const VK_STYPE_INSTANCE_CREATE_INFO: UInt32 = 1_u32
pub const VK_STYPE_DEVICE_QUEUE_CREATE_INFO: UInt32 = 2_u32
pub const VK_STYPE_DEVICE_CREATE_INFO: UInt32 = 3_u32
pub const VK_STYPE_SUBMIT_INFO: UInt32 = 4_u32
pub const VK_STYPE_MEMORY_ALLOCATE_INFO: UInt32 = 5_u32
pub const VK_STYPE_MAPPED_MEMORY_RANGE: UInt32 = 6_u32
pub const VK_STYPE_FENCE_CREATE_INFO: UInt32 = 8_u32
pub const VK_STYPE_SEMAPHORE_CREATE_INFO: UInt32 = 9_u32
pub const VK_STYPE_QUERY_POOL_CREATE_INFO: UInt32 = 11_u32
pub const VK_STYPE_BUFFER_CREATE_INFO: UInt32 = 12_u32
pub const VK_STYPE_IMAGE_CREATE_INFO: UInt32 = 14_u32
pub const VK_STYPE_IMAGE_VIEW_CREATE_INFO: UInt32 = 15_u32
pub const VK_STYPE_SHADER_MODULE_CREATE_INFO: UInt32 = 16_u32
pub const VK_STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: UInt32 = 18_u32
pub const VK_STYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO: UInt32 = 19_u32
pub const VK_STYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO: UInt32 = 20_u32
pub const VK_STYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO: UInt32 = 22_u32
pub const VK_STYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO: UInt32 = 23_u32
pub const VK_STYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO: UInt32 = 24_u32
pub const VK_STYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO: UInt32 = 26_u32
pub const VK_STYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO: UInt32 = 27_u32
pub const VK_STYPE_GRAPHICS_PIPELINE_CREATE_INFO: UInt32 = 28_u32
pub const VK_STYPE_COMPUTE_PIPELINE_CREATE_INFO: UInt32 = 29_u32
pub const VK_STYPE_PIPELINE_LAYOUT_CREATE_INFO: UInt32 = 30_u32
pub const VK_STYPE_SAMPLER_CREATE_INFO: UInt32 = 31_u32
pub const VK_STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: UInt32 = 32_u32
pub const VK_STYPE_DESCRIPTOR_POOL_CREATE_INFO: UInt32 = 33_u32
pub const VK_STYPE_DESCRIPTOR_SET_ALLOCATE_INFO: UInt32 = 34_u32
pub const VK_STYPE_WRITE_DESCRIPTOR_SET: UInt32 = 35_u32
pub const VK_STYPE_FRAMEBUFFER_CREATE_INFO: UInt32 = 37_u32
pub const VK_STYPE_RENDER_PASS_CREATE_INFO: UInt32 = 38_u32
pub const VK_STYPE_COMMAND_POOL_CREATE_INFO: UInt32 = 39_u32
pub const VK_STYPE_COMMAND_BUFFER_ALLOCATE_INFO: UInt32 = 40_u32
pub const VK_STYPE_COMMAND_BUFFER_BEGIN_INFO: UInt32 = 42_u32
pub const VK_STYPE_RENDER_PASS_BEGIN_INFO: UInt32 = 43_u32
pub const VK_STYPE_IMAGE_MEMORY_BARRIER: UInt32 = 45_u32
pub const VK_STYPE_MEMORY_BARRIER: UInt32 = 46_u32
pub const VK_STYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO: UInt32 = 1000072000_u32
pub const VK_STYPE_EXPORT_MEMORY_ALLOCATE_INFO: UInt32 = 1000072002_u32
pub const VK_STYPE_MEMORY_GET_FD_INFO_KHR: UInt32 = 1000074002_u32
pub const VK_STYPE_BIND_BUFFER_MEMORY_INFO: UInt32 = 1000157000_u32
pub const VK_STYPE_BIND_IMAGE_MEMORY_INFO: UInt32 = 1000157001_u32
pub const VK_STYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT: UInt32 = 1000178000_u32
pub const VK_STYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT: UInt32 = 1000178001_u32
pub const VK_STYPE_SYNCHRONIZATION2_FEATURES: UInt32 = 1000314002_u32
pub const VK_STYPE_SUBMIT_INFO_2: UInt32 = 1000314004_u32
pub const VK_STYPE_COMMAND_BUFFER_SUBMIT_INFO: UInt32 = 1000314006_u32
pub const VK_STYPE_DEVICE_FAULT_COUNTS_EXT: UInt32 = 1000341001_u32
pub const VK_STYPE_DEVICE_FAULT_INFO_EXT: UInt32 = 1000341002_u32

# Memory properties & usage flags
pub const VK_MEM_PROP_DEVICE_LOCAL: UInt32 = 0x0000_0001_u32
pub const VK_MEM_PROP_HOST_VISIBLE: UInt32 = 0x0000_0002_u32
pub const VK_MEM_PROP_HOST_COHERENT: UInt32 = 0x0000_0004_u32
pub const VK_MEM_PROP_HOST_CACHED: UInt32 = 0x0000_0008_u32

pub const VK_BUFFER_USAGE_TRANSFER_SRC: UInt32 = 0x0000_0001_u32
pub const VK_BUFFER_USAGE_TRANSFER_DST: UInt32 = 0x0000_0002_u32
pub const VK_BUFFER_USAGE_UNIFORM_BUFFER: UInt32 = 0x0000_0010_u32
pub const VK_BUFFER_USAGE_STORAGE_BUFFER: UInt32 = 0x0000_0020_u32
pub const VK_BUFFER_USAGE_INDEX_BUFFER: UInt32 = 0x0000_0040_u32
pub const VK_BUFFER_USAGE_VERTEX_BUFFER: UInt32 = 0x0000_0080_u32

pub const VK_IMAGE_TYPE_2D: UInt32 = 1_u32
pub const VK_IMAGE_VIEW_TYPE_2D: UInt32 = 1_u32
pub const VK_IMAGE_TILING_OPTIMAL: UInt32 = 0_u32
pub const VK_IMAGE_TILING_LINEAR: UInt32 = 1_u32
pub const VK_IMAGE_USAGE_TRANSFER_SRC: UInt32 = 0x0000_0001_u32
pub const VK_IMAGE_USAGE_TRANSFER_DST: UInt32 = 0x0000_0002_u32
pub const VK_IMAGE_USAGE_SAMPLED: UInt32 = 0x0000_0004_u32
pub const VK_IMAGE_USAGE_STORAGE: UInt32 = 0x0000_0008_u32
pub const VK_IMAGE_USAGE_COLOR_ATTACHMENT: UInt32 = 0x0000_0010_u32

pub const VK_IMAGE_LAYOUT_UNDEFINED: UInt32 = 0_u32
pub const VK_IMAGE_LAYOUT_GENERAL: UInt32 = 1_u32
pub const VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL: UInt32 = 2_u32
pub const VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: UInt32 = 6_u32
pub const VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: UInt32 = 7_u32

pub const VK_IMAGE_ASPECT_COLOR_BIT: UInt32 = 0x0000_0001_u32
pub const VK_FORMAT_R8G8B8A8_UNORM: UInt32 = 37_u32
pub const VK_FORMAT_B8G8R8A8_UNORM: UInt32 = 44_u32

pub const VK_SHADER_STAGE_VERTEX_BIT: UInt32 = 0x0000_0001_u32
pub const VK_SHADER_STAGE_FRAGMENT_BIT: UInt32 = 0x0000_0010_u32
pub const VK_SHADER_STAGE_COMPUTE_BIT: UInt32 = 0x0000_0020_u32
pub const VK_QUERY_TYPE_TIMESTAMP: UInt32 = 2_u32
pub const VK_PIPELINE_BIND_POINT_GRAPHICS: UInt32 = 0_u32
pub const VK_PIPELINE_BIND_POINT_COMPUTE: UInt32 = 1_u32
pub const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: UInt32 = 7_u32

pub const VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT: UInt32 = 0x0000_0001_u32
pub const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: UInt32 = 0x0000_0800_u32
pub const VK_PIPELINE_STAGE_TRANSFER_BIT: UInt32 = 0x0000_1000_u32
pub const VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: UInt32 = 0x0000_2000_u32
pub const VK_PIPELINE_STAGE_HOST_BIT: UInt32 = 0x0000_4000_u32
pub const VK_PIPELINE_STAGE_ALL_COMMANDS_BIT: UInt32 = 0x0001_0000_u32

pub const VK_ACCESS_SHADER_READ_BIT: UInt32 = 0x0000_0020_u32
pub const VK_ACCESS_SHADER_WRITE_BIT: UInt32 = 0x0000_0040_u32
pub const VK_ACCESS_TRANSFER_READ_BIT: UInt32 = 0x0000_0800_u32
pub const VK_ACCESS_TRANSFER_WRITE_BIT: UInt32 = 0x0000_1000_u32
pub const VK_ACCESS_HOST_READ_BIT: UInt32 = 0x0000_2000_u32
pub const VK_ACCESS_MEMORY_READ_BIT: UInt32 = 0x0000_8000_u32
pub const VK_ACCESS_MEMORY_WRITE_BIT: UInt32 = 0x0001_0000_u32

pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT: UInt32 = 0x0000_0001_u32
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT: UInt32 = 0x0000_0080_u32
pub const VK_QUEUE_FAMILY_IGNORED: UInt32 = 0xFFFF_FFFF_u32
pub const VK_WHOLE_SIZE: UInt64 = 0xFFFF_FFFF_FFFF_FFFF_u64
pub const SUBMIT_RING_SIZE: UInt64 = 16_u64

pub const MAX_VK_IMAGE_DIM: UInt32 = 16384_u32
pub const MAX_VK_IMAGE_DEPTH: UInt32 = 2048_u32
pub const MAX_VK_DISPATCH_GROUPS: UInt32 = 65535_u32
pub const MAX_HCMD_REPLAY_RECORDS: UInt64 = 65536_u64

# ============================================================================
# 2. Formally Verified Vulkan 1.3 Execution Safety Contracts
# ============================================================================

pub verified total def vk_buffer_copy_in_bounds?(
  src_off: UInt64,
  dst_off: UInt64,
  copy_size: UInt64,
  src_total: UInt64,
  dst_total: UInt64
) -> res: Bool
  ensures res == (copy_size > 0_u64 && src_off <= src_total && copy_size <= src_total - src_off && dst_off <= dst_total && copy_size <= dst_total - dst_off)

  copy_size > 0_u64 && src_off <= src_total && copy_size <= src_total - src_off && dst_off <= dst_total && copy_size <= dst_total - dst_off
end

pub verified total def vk_image_extent_valid?(width: UInt32, height: UInt32, depth: UInt32) -> res: Bool
  ensures res == (width >= 1_u32 && width <= 16384_u32 && height >= 1_u32 && height <= 16384_u32 && depth >= 1_u32 && depth <= 2048_u32)

  width >= 1_u32 && width <= MAX_VK_IMAGE_DIM && height >= 1_u32 && height <= MAX_VK_IMAGE_DIM && depth >= 1_u32 && depth <= MAX_VK_IMAGE_DEPTH
end

pub verified total def vk_dispatch_groups_valid?(gx: UInt32, gy: UInt32, gz: UInt32) -> res: Bool
  ensures res == (gx >= 1_u32 && gx <= 65535_u32 && gy >= 1_u32 && gy <= 65535_u32 && gz >= 1_u32 && gz <= 65535_u32)

  gx >= 1_u32 && gx <= MAX_VK_DISPATCH_GROUPS && gy >= 1_u32 && gy <= MAX_VK_DISPATCH_GROUPS && gz >= 1_u32 && gz <= MAX_VK_DISPATCH_GROUPS
end

pub verified total def vk_memory_type_matches?(
  type_bits: UInt32,
  type_idx: UInt32,
  props: UInt32,
  req_flags: UInt32
) -> res: Bool
  ensures (type_idx >= 32_u32 ==> res == false)
  ensures (type_idx < 32_u32 ==> res == ((((type_bits >> type_idx) & 1_u32) == 1_u32) && ((props & req_flags) == req_flags)))

  return false if type_idx >= 32_u32
  (((type_bits >> type_idx) & 1_u32) == 1_u32) && ((props & req_flags) == req_flags)
end

pub verified total def vk_readback_buffer_bytes(width: UInt32, height: UInt32, bpp: UInt32) -> res: UInt64
  requires width >= 1_u32 && width <= 16384_u32
  requires height >= 1_u32 && height <= 16384_u32
  requires bpp >= 1_u32 && bpp <= 16_u32
  ensures  res == width.to_u64 * height.to_u64 * bpp.to_u64
  ensures  res >= 1_u64 && res <= 4294967296_u64

  width.to_u64 * height.to_u64 * bpp.to_u64
end

pub verified total def vk_host_ptr_aligned?(addr: UInt64, min_align: UInt64) -> res: Bool
  requires min_align >= 4096_u64 && min_align <= 65536_u64
  ensures  res == (addr != 0_u64 && (addr % min_align) == 0_u64)

  addr != 0_u64 && (addr % min_align) == 0_u64
end

pub verified total def vk_stage_mask_nonzero(mask: UInt32) -> res: UInt32
  ensures res != 0_u32
  ensures (mask != 0_u32 ==> res == mask)
  ensures (mask == 0_u32 ==> res == 0x0001_0000_u32)

  if mask == 0_u32
    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT
  else
    mask
  end
end

# Formally verified Vulkan memory-type selector: returns the FIRST memory type index
# `idx < min(type_count, 32)` matching `vk_memory_type_matches?`.
pub verified total def vk_select_memory_type(
  type_bits: UInt32,
  props: FixedArray[UInt32, 32],
  type_count: Size,
  req_flags: UInt32
) -> res: Option[Size]
  ensures match res
    when Some(idx)
      idx < 32_u64 && idx < type_count &&
      vk_memory_type_matches?(type_bits, idx.to_u32, props[idx], req_flags)
    when None
      true
  end

  limit: Size = if type_count > 32_u64 then 32_u64 else type_count end
  mut i: Size = 0_u64
  while i < limit
    invariant i <= limit
    invariant limit <= 32_u64
    invariant limit <= type_count
    decreases limit - i

    if vk_memory_type_matches?(type_bits, i.to_u32, props[i], req_flags)
      return Some(i)
    end
    i += 1_u64
  end
  None
end

# Formally verified WSI readback row-stride accumulation loop proving exact overflow-free bounds.
pub verified total def vk_readback_rows_bytes(height: UInt32, row_bytes: UInt64) -> res: UInt64
  requires height >= 1_u32 && height <= 16384_u32
  requires row_bytes >= 1_u64 && row_bytes <= 262144_u64
  ensures  res >= height.to_u64
  ensures  res <= height.to_u64 * 262144_u64

  mut total: UInt64 = 0_u64
  mut r: UInt64 = 0_u64
  h_u64 = height.to_u64
  while r < h_u64
    invariant r <= h_u64
    invariant total >= r
    invariant total <= r * 262144_u64
    decreases h_u64 - r

    total += row_bytes
    r += 1_u64
  end
  total
end

# Formally verified vendor-to-VkDriverId mapping (NVIDIA=4, AMD RADV=3, Intel Mesa=6, unknown=0).
pub verified total def vk_driver_id_for_vendor(vendor_id: UInt32) -> res: Int32
  ensures (vendor_id == 0x10DE_u32 ==> res == 4_i32)
  ensures (vendor_id == 0x1002_u32 ==> res == 3_i32)
  ensures (vendor_id == 0x8086_u32 ==> res == 6_i32)
  ensures (vendor_id != 0x10DE_u32 && vendor_id != 0x1002_u32 && vendor_id != 0x8086_u32 ==> res == 0_i32)

  if vendor_id == 0x10DE_u32
    4_i32
  elsif vendor_id == 0x1002_u32
    3_i32
  elsif vendor_id == 0x8086_u32
    6_i32
  else
    0_i32
  end
end

# Formally verified ring cursor advance for the 16-slot reusable (VkCommandBuffer, VkFence) submit ring.
pub verified total def vk_submit_ring_next(cursor: UInt64) -> res: UInt64
  ensures res < 16_u64
  ensures ((cursor & 15_u64) == 15_u64 ==> res == 0_u64)
  ensures ((cursor & 15_u64) < 15_u64 ==> res == (cursor & 15_u64) + 1_u64)

  c = cursor & 15_u64
  if c == 15_u64 then 0_u64 else c + 1_u64 end
end

# ============================================================================
# 3. Vendor-Neutral Vulkan 1.3 Loader FFI (`libvulkan.so.1`)
# ============================================================================

extern_spec("vkexec", link: "vulkan")
  def create_instance(p_ci: RawPtr, p_alloc: RawPtr, p_inst: RawPtr) -> Int32 as "vkCreateInstance"
  def destroy_instance(inst: RawPtr, p_alloc: RawPtr) as "vkDestroyInstance"
  def enum_phys_devs(inst: RawPtr, p_cnt: RawPtr, p_devs: RawPtr) -> Int32 as "vkEnumeratePhysicalDevices"
  def get_phys_dev_props(pdev: RawPtr, p_props: RawPtr) as "vkGetPhysicalDeviceProperties"
  def get_phys_dev_mem_props(pdev: RawPtr, p_mem: RawPtr) as "vkGetPhysicalDeviceMemoryProperties"
  def get_phys_dev_queue_props(pdev: RawPtr, p_cnt: RawPtr, p_props: RawPtr) as "vkGetPhysicalDeviceQueueFamilyProperties"
  def enum_dev_exts(pdev: RawPtr, p_layer: RawPtr, p_cnt: RawPtr, p_exts: RawPtr) -> Int32 as "vkEnumerateDeviceExtensionProperties"
  def get_dev_proc_addr(dev: RawPtr, name: ffi.CStr) -> RawPtr as "vkGetDeviceProcAddr"
  def create_device(pdev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_dev: RawPtr) -> Int32 as "vkCreateDevice"
  def destroy_device(dev: RawPtr, p_alloc: RawPtr) as "vkDestroyDevice"
  def get_device_queue(dev: RawPtr, qfi: UInt32, qi: UInt32, p_queue: RawPtr) as "vkGetDeviceQueue"
  def queue_submit(queue: RawPtr, cnt: UInt32, p_submits: RawPtr, fence: UInt64) -> Int32 as "vkQueueSubmit"
  def queue_submit2(queue: RawPtr, cnt: UInt32, p_submits: RawPtr, fence: UInt64) -> Int32 as "vkQueueSubmit2"
  def queue_wait_idle(queue: RawPtr) -> Int32 as "vkQueueWaitIdle"
  def device_wait_idle(dev: RawPtr) -> Int32 as "vkDeviceWaitIdle"

  # Buffers & Memory
  def create_buffer(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_buf: RawPtr) -> Int32 as "vkCreateBuffer"
  def destroy_buffer(dev: RawPtr, buf: UInt64, p_alloc: RawPtr) as "vkDestroyBuffer"
  def get_buffer_mem_reqs(dev: RawPtr, buf: UInt64, p_reqs: RawPtr) as "vkGetBufferMemoryRequirements"
  def allocate_memory(dev: RawPtr, p_ai: RawPtr, p_alloc: RawPtr, p_mem: RawPtr) -> Int32 as "vkAllocateMemory"
  def free_memory(dev: RawPtr, mem: UInt64, p_alloc: RawPtr) as "vkFreeMemory"
  def bind_buffer_memory(dev: RawPtr, buf: UInt64, mem: UInt64, off: UInt64) -> Int32 as "vkBindBufferMemory"
  def bind_buffer_memory2(dev: RawPtr, cnt: UInt32, p_infos: RawPtr) -> Int32 as "vkBindBufferMemory2"
  def map_memory(dev: RawPtr, mem: UInt64, off: UInt64, size: UInt64, flags: UInt32, pp_data: RawPtr) -> Int32 as "vkMapMemory"
  def unmap_memory(dev: RawPtr, mem: UInt64) as "vkUnmapMemory"
  def flush_mapped_ranges(dev: RawPtr, cnt: UInt32, p_ranges: RawPtr) -> Int32 as "vkFlushMappedMemoryRanges"
  def invalidate_mapped_ranges(dev: RawPtr, cnt: UInt32, p_ranges: RawPtr) -> Int32 as "vkInvalidateMappedMemoryRanges"

  # Images, Views & Samplers
  def create_image(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_img: RawPtr) -> Int32 as "vkCreateImage"
  def destroy_image(dev: RawPtr, img: UInt64, p_alloc: RawPtr) as "vkDestroyImage"
  def get_image_mem_reqs(dev: RawPtr, img: UInt64, p_reqs: RawPtr) as "vkGetImageMemoryRequirements"
  def bind_image_memory(dev: RawPtr, img: UInt64, mem: UInt64, off: UInt64) -> Int32 as "vkBindImageMemory"
  def bind_image_memory2(dev: RawPtr, cnt: UInt32, p_infos: RawPtr) -> Int32 as "vkBindImageMemory2"
  def create_image_view(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_view: RawPtr) -> Int32 as "vkCreateImageView"
  def destroy_image_view(dev: RawPtr, view: UInt64, p_alloc: RawPtr) as "vkDestroyImageView"
  def create_sampler(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_samp: RawPtr) -> Int32 as "vkCreateSampler"
  def destroy_sampler(dev: RawPtr, samp: UInt64, p_alloc: RawPtr) as "vkDestroySampler"

  # Shaders, Descriptors & Pipelines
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

  # Render Passes & Framebuffers
  def create_render_pass(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_rp: RawPtr) -> Int32 as "vkCreateRenderPass"
  def destroy_render_pass(dev: RawPtr, rp: UInt64, p_alloc: RawPtr) as "vkDestroyRenderPass"
  def create_framebuffer(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_fb: RawPtr) -> Int32 as "vkCreateFramebuffer"
  def destroy_framebuffer(dev: RawPtr, fb: UInt64, p_alloc: RawPtr) as "vkDestroyFramebuffer"

  # Sync & Timestamp Query Pools
  def create_fence(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_fence: RawPtr) -> Int32 as "vkCreateFence"
  def destroy_fence(dev: RawPtr, fence: UInt64, p_alloc: RawPtr) as "vkDestroyFence"
  def wait_for_fences(dev: RawPtr, cnt: UInt32, p_fences: RawPtr, wait_all: UInt32, timeout: UInt64) -> Int32 as "vkWaitForFences"
  def reset_fences(dev: RawPtr, cnt: UInt32, p_fences: RawPtr) -> Int32 as "vkResetFences"
  def get_fence_status(dev: RawPtr, fence: UInt64) -> Int32 as "vkGetFenceStatus"
  def create_semaphore(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_sem: RawPtr) -> Int32 as "vkCreateSemaphore"
  def destroy_semaphore(dev: RawPtr, sem: UInt64, p_alloc: RawPtr) as "vkDestroySemaphore"
  def create_query_pool(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_qp: RawPtr) -> Int32 as "vkCreateQueryPool"
  def destroy_query_pool(dev: RawPtr, qp: UInt64, p_alloc: RawPtr) as "vkDestroyQueryPool"
  def get_query_pool_results(dev: RawPtr, qp: UInt64, first: UInt32, cnt: UInt32, data_sz: UInt64, p_data: RawPtr, stride: UInt64, flags: UInt32) -> Int32 as "vkGetQueryPoolResults"

  # Command Pool, Buffers & Recording
  def create_cmd_pool(dev: RawPtr, p_ci: RawPtr, p_alloc: RawPtr, p_pool: RawPtr) -> Int32 as "vkCreateCommandPool"
  def destroy_cmd_pool(dev: RawPtr, pool: UInt64, p_alloc: RawPtr) as "vkDestroyCommandPool"
  def alloc_cmd_buffers(dev: RawPtr, p_ai: RawPtr, p_cbs: RawPtr) -> Int32 as "vkAllocateCommandBuffers"
  def free_cmd_buffers(dev: RawPtr, pool: UInt64, cnt: UInt32, p_cbs: RawPtr) as "vkFreeCommandBuffers"
  def begin_cmd_buffer(cb: RawPtr, p_bi: RawPtr) -> Int32 as "vkBeginCommandBuffer"
  def end_cmd_buffer(cb: RawPtr) -> Int32 as "vkEndCommandBuffer"
  def reset_cmd_buffer(cb: RawPtr, flags: UInt32) -> Int32 as "vkResetCommandBuffer"
  def cmd_bind_pipeline(cb: RawPtr, bp: UInt32, pipe: UInt64) as "vkCmdBindPipeline"
  def cmd_bind_desc_sets(cb: RawPtr, bp: UInt32, layout: UInt64, first: UInt32, cnt: UInt32, p_sets: RawPtr, dyn_cnt: UInt32, p_dyn: RawPtr) as "vkCmdBindDescriptorSets"
  def cmd_push_constants(cb: RawPtr, layout: UInt64, stages: UInt32, off: UInt32, size: UInt32, p_vals: RawPtr) as "vkCmdPushConstants"
  def cmd_dispatch(cb: RawPtr, gx: UInt32, gy: UInt32, gz: UInt32) as "vkCmdDispatch"
  def cmd_copy_buffer(cb: RawPtr, src: UInt64, dst: UInt64, cnt: UInt32, p_regs: RawPtr) as "vkCmdCopyBuffer"
  def cmd_copy_buf_to_img(cb: RawPtr, src_buf: UInt64, dst_img: UInt64, dst_layout: UInt32, cnt: UInt32, p_regs: RawPtr) as "vkCmdCopyBufferToImage"
  def cmd_copy_img_to_buf(cb: RawPtr, src_img: UInt64, src_layout: UInt32, dst_buf: UInt64, cnt: UInt32, p_regs: RawPtr) as "vkCmdCopyImageToBuffer"
  def cmd_pipeline_barrier(cb: RawPtr, src_st: UInt32, dst_st: UInt32, dep: UInt32, mc: UInt32, pm: RawPtr, bc: UInt32, pb: RawPtr, ic: UInt32, pi: RawPtr) as "vkCmdPipelineBarrier"
  def cmd_begin_render_pass(cb: RawPtr, p_bi: RawPtr, contents: UInt32) as "vkCmdBeginRenderPass"
  def cmd_end_render_pass(cb: RawPtr) as "vkCmdEndRenderPass"
  def cmd_draw(cb: RawPtr, vc: UInt32, ic: UInt32, fv: UInt32, fi: UInt32) as "vkCmdDraw"
  def cmd_draw_indexed(cb: RawPtr, ic: UInt32, instc: UInt32, fi: UInt32, vo: Int32, finst: UInt32) as "vkCmdDrawIndexed"
  def cmd_fill_buffer(cb: RawPtr, dst: UInt64, off: UInt64, size: UInt64, data: UInt32) as "vkCmdFillBuffer"
  def cmd_clear_color_image(cb: RawPtr, img: UInt64, layout: UInt32, p_col: RawPtr, rc: UInt32, p_ranges: RawPtr) as "vkCmdClearColorImage"
  def cmd_set_viewport(cb: RawPtr, first: UInt32, cnt: UInt32, p_vps: RawPtr) as "vkCmdSetViewport"
  def cmd_set_scissor(cb: RawPtr, first: UInt32, cnt: UInt32, p_scs: RawPtr) as "vkCmdSetScissor"
  def cmd_reset_query_pool(cb: RawPtr, qp: UInt64, first: UInt32, cnt: UInt32) as "vkCmdResetQueryPool"
  def cmd_write_timestamp(cb: RawPtr, stage: UInt32, qp: UInt64, query: UInt32) as "vkCmdWriteTimestamp"
end

# ============================================================================
# 4. Internal Little-Endian C-Struct Buffer Helpers
# ============================================================================

def put_u32!(mut buf: Array[UInt8], off: Int64, v: UInt32)
  le = endian.write_le_u32(v)
  buf[off]     = le[0]
  buf[off + 1] = le[1]
  buf[off + 2] = le[2]
  buf[off + 3] = le[3]
end

def put_i32!(mut buf: Array[UInt8], off: Int64, v: Int32)
  put_u32!(mut buf, off, v.to_u32)
end

def put_u64!(mut buf: Array[UInt8], off: Int64, v: UInt64)
  le = endian.write_le_u64(v)
  for i in 0...8
    buf[off + i] = le[i]
  end
end

def read_cstr(buf: Bytes, start: UInt64, max_len: UInt64) -> String
  mut out = String.with_capacity(64)
  mut i: UInt64 = 0_u64
  while i < max_len && (start + i) < buf.size
    b = buf[start + i]
    break if b == 0_u8
    out.push_byte!(b)
    i += 1_u64
  end
  out
end

def u64_to_raw(addr: UInt64) -> RawPtr
  trusted(reason: "converting non-zero opaque Vulkan dispatchable handle u64 to RawPtr") do
    ffi.u64_to_ptr(addr)
  end
end

# ============================================================================
# 5. Vulkan Resource Descriptors & Handle Resolver for HCMD Replay
# ============================================================================

pub struct VkMemRequirements
  size: UInt64
  alignment: UInt64
  memory_type_bits: UInt32
end

pub struct VkDeviceFaultSnapshot
  vk_result: Int32
  description: String
  address_info_count: UInt32
  vendor_info_count: UInt32
  vendor_binary_size: UInt64
end

pub struct VkDescLayoutBinding
  binding: UInt32
  descriptor_type: UInt32
  descriptor_count: UInt32
  stage_flags: UInt32
end

pub struct VkHandleMapEntry
  guest_handle: UInt64
  host_handle: UInt64
end

impl Clone for VkHandleMapEntry
  pub def clone -> VkHandleMapEntry
    VkHandleMapEntry.new(guest_handle: @guest_handle, host_handle: @host_handle)
  end
end

# O(1) open-addressed power-of-2 hash map for guest HeliosHandle -> host VkHandle lookup during HCMD replay.
struct VkHandleMap
  cap: UInt64
  count: UInt64
  keys: Array[UInt64]
  vals: Array[UInt64]
end

def vk_handle_hash(k: UInt64, mask: UInt64) -> UInt64
  ((k ^ (k >> 16_u64) ^ (k >> 32_u64)) * 11400714819323198485_u64) & mask
end

impl VkHandleMap
  def create -> VkHandleMap
    VkHandleMap.new(
      cap: 0_u64,
      count: 0_u64,
      keys: Array[UInt64].new,
      vals: Array[UInt64].new
    )
  end

  def grow!(new_cap: UInt64)
    mut nk = Array[UInt64].filled(new_cap, 0_u64)
    mut nv = Array[UInt64].filled(new_cap, 0_u64)
    mask = new_cap - 1_u64
    for i in 0_u64...@cap
      k = @keys[i]
      if k != 0_u64
        mut idx = vk_handle_hash(k, mask)
        while nk[idx] != 0_u64
          idx = (idx + 1_u64) & mask
        end
        nk[idx] = k
        nv[idx] = @vals[i]
      end
    end
    @cap = new_cap
    @keys = take nk
    @vals = take nv
  end

  def put!(guest_h: UInt64, host_h: UInt64)
    return if guest_h == 0_u64
    if @cap == 0_u64
      grow!(32_u64)
    elsif (@count + 1_u64) * 2_u64 >= @cap
      grow!(@cap * 2_u64)
    end
    mask = @cap - 1_u64
    mut idx = vk_handle_hash(guest_h, mask)
    while true
      cur = @keys[idx]
      if cur == 0_u64
        @keys[idx] = guest_h
        @vals[idx] = host_h
        @count += 1_u64
        return
      elsif cur == guest_h
        @vals[idx] = host_h
        return
      end
      idx = (idx + 1_u64) & mask
    end
  end

  def get(guest_h: UInt64) -> UInt64
    return 0_u64 if guest_h == 0_u64 || @cap == 0_u64
    mask = @cap - 1_u64
    mut idx = vk_handle_hash(guest_h, mask)
    mut probes: UInt64 = 0_u64
    while probes < @cap
      cur = @keys[idx]
      return 0_u64 if cur == 0_u64
      return @vals[idx] if cur == guest_h
      idx = (idx + 1_u64) & mask
      probes += 1_u64
    end
    0_u64
  end
end

# O(1) bidirectional guest HeliosHandle -> host VkHandle lookup table passed into HCMD replay.
pub struct VkReplayTable
  pipelines: VkHandleMap
  pipeline_layouts: VkHandleMap
  desc_sets: VkHandleMap
  buffers: VkHandleMap
  images: VkHandleMap
  render_passes: VkHandleMap
  framebuffers: VkHandleMap
  query_pools: VkHandleMap
end

def lookup_vk_handle(entries: VkHandleMap, guest_h: UInt64) -> UInt64
  entries.get(guest_h)
end

impl VkReplayTable
  pub def create -> VkReplayTable
    VkReplayTable.new(
      pipelines: VkHandleMap.create,
      pipeline_layouts: VkHandleMap.create,
      desc_sets: VkHandleMap.create,
      buffers: VkHandleMap.create,
      images: VkHandleMap.create,
      render_passes: VkHandleMap.create,
      framebuffers: VkHandleMap.create,
      query_pools: VkHandleMap.create
    )
  end

  pub def add_pipeline!(guest_h: UInt64, host_h: UInt64)
    @pipelines.put!(guest_h, host_h)
  end

  pub def add_pipeline_layout!(guest_h: UInt64, host_h: UInt64)
    @pipeline_layouts.put!(guest_h, host_h)
  end

  pub def add_desc_set!(guest_h: UInt64, host_h: UInt64)
    @desc_sets.put!(guest_h, host_h)
  end

  pub def add_buffer!(guest_h: UInt64, host_h: UInt64)
    @buffers.put!(guest_h, host_h)
  end

  pub def add_image!(guest_h: UInt64, host_h: UInt64)
    @images.put!(guest_h, host_h)
  end

  pub def add_render_pass!(guest_h: UInt64, host_h: UInt64)
    @render_passes.put!(guest_h, host_h)
  end

  pub def add_framebuffer!(guest_h: UInt64, host_h: UInt64)
    @framebuffers.put!(guest_h, host_h)
  end

  pub def add_query_pool!(guest_h: UInt64, host_h: UInt64)
    @query_pools.put!(guest_h, host_h)
  end
end

pub struct ExportedLinearSurface
  buf: UInt64
  mem: UInt64
  fd: Int32
  width: UInt32
  height: UInt32
  stride: UInt32
  allocation_size: UInt64
  memory_type_index: UInt32
end

pub struct HcmdReplayStats
  vk_result: Int32
  records_replayed: UInt64
  dispatches_executed: UInt64
  draws_executed: UInt64
  copies_executed: UInt64
  clears_executed: UInt64
end

# ============================================================================
# 6. `VkExecDevice` — Real Headless Vulkan 1.3 Physical/Logical GPU Engine
# ============================================================================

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
  instance_raw: UInt64
  phys_dev_raw: UInt64
  device_raw: UInt64
  queue_raw: UInt64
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
  device_fault_enabled: Bool
  robustness2_enabled: Bool
  pfn_get_device_fault_info: UInt64
  pfn_get_mem_host_ptr_props: UInt64
  pfn_get_mem_fd_khr: UInt64
  coherent_shm_mem_type_index: UInt32
  coherent_mem_handles: Array[UInt64]
  mapped_mem_handles: Array[UInt64]
  mapped_mem_ptrs: Array[UInt64]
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
  # Creates an inactive placeholder `VkExecDevice` (`alive? == false`, zero native handles).
  pub def empty -> VkExecDevice
    VkExecDevice.new(
      alive: false,
      gpu_index: 0_u32,
      device_name: "",
      vendor_id: 0_u32,
      device_id: 0_u32,
      device_type: 0_i32,
      driver_version: 0_u32,
      api_version: 0_u32,
      pipeline_cache_uuid: FixedArray.filled(0_u8),
      instance_raw: 0_u64,
      phys_dev_raw: 0_u64,
      device_raw: 0_u64,
      queue_raw: 0_u64,
      queue_family_index: 0_u32,
      queue_flags: 0_u32,
      timestamp_valid_bits: 0_u32,
      queue_family_count: 0_u32,
      queue_family_flags: FixedArray.filled(0_u32),
      queue_family_counts: FixedArray.filled(0_u32),
      queue_family_ts_bits: FixedArray.filled(0_u32),
      cmd_pool: 0_u64,
      mem_type_count: 0_u32,
      mem_type_props: FixedArray.filled(0_u32),
      mem_type_heaps: FixedArray.filled(0_u32),
      mem_heap_count: 0_u32,
      mem_heap_sizes: FixedArray.filled(0_u64),
      mem_heap_flags: FixedArray.filled(0_u32),
      ext_memory_host_enabled: false,
      ext_memory_fd_enabled: false,
      device_fault_enabled: false,
      robustness2_enabled: false,
      pfn_get_device_fault_info: 0_u64,
      pfn_get_mem_host_ptr_props: 0_u64,
      pfn_get_mem_fd_khr: 0_u64,
      coherent_shm_mem_type_index: 0_u32,
      coherent_mem_handles: Array[UInt64].new,
      mapped_mem_handles: Array[UInt64].new,
      mapped_mem_ptrs: Array[UInt64].new,
      submit_cbs: FixedArray.filled(0_u64),
      submit_fences: FixedArray.filled(0_u64),
      submit_in_flight: FixedArray.filled(false),
      submit_cursor: 0_u64,
      readback_stg_buf: FixedArray.filled(0_u64),
      readback_stg_mem: FixedArray.filled(0_u64),
      readback_stg_cap: FixedArray.filled(0_u64),
      readback_fences: FixedArray.filled(0_u64),
      readback_in_flight: FixedArray.filled(false),
      bda_allowed: false,
      conditional_rendering_enabled: false
    )
  end

  # Opens a real headless Vulkan 1.3 logical device on `requested_gpu_index` (or best discrete GPU).
  # Strictly applies `gpu.filter_host_device_extensions` so `VK_KHR_swapchain` is NEVER enabled.
  pub def open(requested_gpu_index: Option[UInt32], bda_allowed: Bool) -> Result[VkExecDevice, Int32]
    mut app_info = Array[UInt8].filled(48_u64, 0_u8)
    put_u32!(mut app_info, 0, VK_STYPE_APPLICATION_INFO)
    put_u32!(mut app_info, 44, gpu.VK_API_VERSION_1_3)

    mut inst_ci = Array[UInt8].filled(64_u64, 0_u8)
    put_u32!(mut inst_ci, 0, VK_STYPE_INSTANCE_CREATE_INFO)
    put_u64!(mut inst_ci, 24, ffi.ptr_to_u64(app_info.as_ptr))

    mut inst_out = Array[UInt8].filled(8_u64, 0_u8)
    rc_i = trusted(reason: "calling vkCreateInstance with valid C-ABI VkInstanceCreateInfo") do
      vkexec.create_instance(inst_ci.as_ptr, Ffi.null, inst_out.as_mut_ptr)
    end
    return Err(rc_i) if rc_i != VK_SUCCESS

    inst_u64 = endian.read_le_u64(inst_out.as_bytes, 0_u64)
    return Err(VK_ERROR_INITIALIZATION_FAILED) if inst_u64 == 0_u64
    inst_ptr = u64_to_raw(inst_u64)

    mut cnt_buf = Array[UInt8].filled(4_u64, 0_u8)
    rc_cnt = trusted(reason: "querying physical device count on live VkInstance") do
      vkexec.enum_phys_devs(inst_ptr, cnt_buf.as_mut_ptr, Ffi.null)
    end
    mut dev_cnt = if rc_cnt == VK_SUCCESS || rc_cnt == VK_INCOMPLETE
      endian.read_le_u32(cnt_buf.as_bytes, 0_u64)
    else
      0_u32
    end
    if dev_cnt == 0_u32
      trusted(reason: "destroying VkInstance when no physical devices are present") do
        vkexec.destroy_instance(inst_ptr, Ffi.null)
      end
      return Err(VK_ERROR_INITIALIZATION_FAILED)
    end
    if dev_cnt > gpu.MAX_ENUMERATED_GPUS
      dev_cnt = gpu.MAX_ENUMERATED_GPUS
      put_u32!(mut cnt_buf, 0, dev_cnt)
    end

    mut devs_buf = Array[UInt8].filled(dev_cnt.to_u64 * 8_u64, 0_u8)
    rc_enum = trusted(reason: "enumerating VkPhysicalDevice handles into sized buffer") do
      vkexec.enum_phys_devs(inst_ptr, cnt_buf.as_mut_ptr, devs_buf.as_mut_ptr)
    end
    if rc_enum != VK_SUCCESS && rc_enum != VK_INCOMPLETE
      trusted(reason: "destroying VkInstance after failed physical device enumeration") do
        vkexec.destroy_instance(inst_ptr, Ffi.null)
      end
      return Err(rc_enum)
    end

    actual_cnt = endian.read_le_u32(cnt_buf.as_bytes, 0_u64)
    limit = if actual_cnt < dev_cnt then actual_cnt else dev_cnt end

    # Select target physical device (explicit index or highest gpu_type_rank + VRAM)
    mut chosen_idx: UInt32 = 0_u32
    mut found = false
    mut best_rank: UInt32 = 0_u32
    mut best_vram: UInt64 = 0_u64
    mut chosen_name = String.new
    mut chosen_vid: UInt32 = 0_u32
    mut chosen_did: UInt32 = 0_u32
    mut chosen_dtype: Int32 = 0_i32
    mut chosen_drv: UInt32 = 0_u32
    mut chosen_api: UInt32 = 0_u32
    mut chosen_uuid: FixedArray[UInt8, 16] = FixedArray.filled(0_u8)

    mut props_buf = Array[UInt8].filled(824_u64, 0_u8)
    mut mem_buf = Array[UInt8].filled(520_u64, 0_u8)
    for idx in 0_u32...limit
      pd_u64 = endian.read_le_u64(devs_buf.as_bytes, idx.to_u64 * 8_u64)
      if pd_u64 != 0_u64
        pd_ptr = u64_to_raw(pd_u64)
        trusted(reason: "reading VkPhysicalDeviceProperties and memory properties") do
          vkexec.get_phys_dev_props(pd_ptr, props_buf.as_mut_ptr)
          vkexec.get_phys_dev_mem_props(pd_ptr, mem_buf.as_mut_ptr)
        end
        pb = props_buf.as_bytes
        api_v = endian.read_le_u32(pb, 0_u64)
        drv_v = endian.read_le_u32(pb, 4_u64)
        vid   = endian.read_le_u32(pb, 8_u64)
        did   = endian.read_le_u32(pb, 12_u64)
        dtype = endian.read_le_u32(pb, 16_u64)
        dname = read_cstr(pb, 20_u64, 256_u64)

        mb = mem_buf.as_bytes
        raw_hc = endian.read_le_u32(mb, 260_u64)
        hc = if raw_hc > 16_u32 then 16_u32 else raw_hc end
        mut vram: UInt64 = 0_u64
        for hi in 0_u32...hc
          hoff = 264_u64 + hi.to_u64 * 16_u64
          hsz = endian.read_le_u64(mb, hoff)
          hfl = endian.read_le_u32(mb, hoff + 8_u64)
          if (hfl & gpu.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0_u32
            vram += hsz
          end
        end

        rank = gpu.gpu_type_rank(dtype)
        match requested_gpu_index
          when Some(req_i)
            if idx == req_i
              chosen_idx = idx
              chosen_name = dname.clone
              chosen_vid = vid
              chosen_did = did
              chosen_dtype = dtype.to_i32
              chosen_drv = drv_v
              chosen_api = api_v
              for ui in 0...16
                chosen_uuid[ui] = pb[276_u64 + ui.to_u64]
              end
              found = true
              break
            end
          when None
            if !found || rank > best_rank || (rank == best_rank && vram > best_vram)
              chosen_idx = idx
              best_rank = rank
              best_vram = vram
              chosen_name = dname.clone
              chosen_vid = vid
              chosen_did = did
              chosen_dtype = dtype.to_i32
              chosen_drv = drv_v
              chosen_api = api_v
              for ui in 0...16
                chosen_uuid[ui] = pb[276_u64 + ui.to_u64]
              end
              found = true
            end
        end
      end
    end

    if !found
      trusted(reason: "destroying VkInstance when requested GPU index not found") do
        vkexec.destroy_instance(inst_ptr, Ffi.null)
      end
      return Err(VK_ERROR_INITIALIZATION_FAILED)
    end

    pdev_u64 = endian.read_le_u64(devs_buf.as_bytes, chosen_idx.to_u64 * 8_u64)
    pdev_ptr = u64_to_raw(pdev_u64)

    # Refresh memory properties for chosen physical device
    trusted(reason: "fetching VkPhysicalDeviceMemoryProperties for chosen GPU") do
      vkexec.get_phys_dev_mem_props(pdev_ptr, mem_buf.as_mut_ptr)
    end
    mb_sel = mem_buf.as_bytes
    raw_mtc = endian.read_le_u32(mb_sel, 0_u64)
    mtc = if raw_mtc > 32_u32 then 32_u32 else raw_mtc end
    mut mt_props: FixedArray[UInt32, 32] = FixedArray.filled(0_u32)
    mut mt_heaps: FixedArray[UInt32, 32] = FixedArray.filled(0_u32)
    for mti in 0_u32...mtc
      mt_props[mti.to_int] = endian.read_le_u32(mb_sel, 4_u64 + mti.to_u64 * 8_u64)
      mt_heaps[mti.to_int] = endian.read_le_u32(mb_sel, 8_u64 + mti.to_u64 * 8_u64)
    end
    raw_mhc = endian.read_le_u32(mb_sel, 260_u64)
    mhc = if raw_mhc > 16_u32 then 16_u32 else raw_mhc end
    mut mh_sizes: FixedArray[UInt64, 16] = FixedArray.filled(0_u64)
    mut mh_flags: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
    for mhi in 0_u32...mhc
      hoff = 264_u64 + mhi.to_u64 * 16_u64
      mh_sizes[mhi.to_int] = endian.read_le_u64(mb_sel, hoff)
      mh_flags[mhi.to_int] = endian.read_le_u32(mb_sel, hoff + 8_u64)
    end

    # Select best queue family (prefer GRAPHICS | COMPUTE, else COMPUTE)
    mut qcnt_buf = Array[UInt8].filled(4_u64, 0_u8)
    trusted(reason: "querying queue family count on chosen physical device") do
      vkexec.get_phys_dev_queue_props(pdev_ptr, qcnt_buf.as_mut_ptr, Ffi.null)
    end
    raw_qc = endian.read_le_u32(qcnt_buf.as_bytes, 0_u64)
    qc = if raw_qc > 16_u32 then 16_u32 else raw_qc end
    if qc == 0_u32
      trusted(reason: "destroying VkInstance when chosen GPU has no queue families") do
        vkexec.destroy_instance(inst_ptr, Ffi.null)
      end
      return Err(VK_ERROR_INITIALIZATION_FAILED)
    end
    put_u32!(mut qcnt_buf, 0, qc)
    mut qprops_buf = Array[UInt8].filled(qc.to_u64 * 24_u64, 0_u8)
    trusted(reason: "fetching VkQueueFamilyProperties array for chosen GPU") do
      vkexec.get_phys_dev_queue_props(pdev_ptr, qcnt_buf.as_mut_ptr, qprops_buf.as_mut_ptr)
    end

    mut chosen_qfi: UInt32 = 0_u32
    mut chosen_qflags: UInt32 = 0_u32
    mut chosen_ts_bits: UInt32 = 0_u32
    mut qf_flags: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
    mut qf_counts: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
    mut qf_ts_bits: FixedArray[UInt32, 16] = FixedArray.filled(0_u32)
    mut q_found = false
    mut q_both_found = false
    qb = qprops_buf.as_bytes
    for qi in 0_u32...qc
      qoff = qi.to_u64 * 24_u64
      qfl = endian.read_le_u32(qb, qoff)
      qcnt_fam = endian.read_le_u32(qb, qoff + 4_u64)
      tsb = endian.read_le_u32(qb, qoff + 8_u64)
      qf_flags[qi.to_int] = qfl
      qf_counts[qi.to_int] = qcnt_fam
      qf_ts_bits[qi.to_int] = tsb
      if qcnt_fam > 0_u32
        both = (qfl & (gpu.VK_QUEUE_GRAPHICS_BIT | gpu.VK_QUEUE_COMPUTE_BIT)) == (gpu.VK_QUEUE_GRAPHICS_BIT | gpu.VK_QUEUE_COMPUTE_BIT)
        cmp = (qfl & gpu.VK_QUEUE_COMPUTE_BIT) != 0_u32
        if both && !q_both_found
          chosen_qfi = qi
          chosen_qflags = qfl
          chosen_ts_bits = tsb
          q_found = true
          q_both_found = true
        elsif cmp && !q_found
          chosen_qfi = qi
          chosen_qflags = qfl
          chosen_ts_bits = tsb
          q_found = true
        end
      end
    end

    if !q_found
      trusted(reason: "destroying VkInstance when no compute/graphics queue exists") do
        vkexec.destroy_instance(inst_ptr, Ffi.null)
      end
      return Err(VK_ERROR_INITIALIZATION_FAILED)
    end

    # Enumerate device extensions and strictly filter through `gpu.filter_host_device_extensions`
    mut available_exts = Array[String].new
    mut ec_buf = Array[UInt8].filled(4_u64, 0_u8)
    rc_ec = trusted(reason: "querying device extension count") do
      vkexec.enum_dev_exts(pdev_ptr, Ffi.null, ec_buf.as_mut_ptr, Ffi.null)
    end
    if rc_ec == VK_SUCCESS || rc_ec == VK_INCOMPLETE
      raw_ec = endian.read_le_u32(ec_buf.as_bytes, 0_u64)
      ec = if raw_ec > 1024_u32 then 1024_u32 else raw_ec end
      if ec > 0_u32
        put_u32!(mut ec_buf, 0, ec)
        mut ebuf = Array[UInt8].filled(ec.to_u64 * 260_u64, 0_u8)
        rc_ee = trusted(reason: "enumerating VkExtensionProperties on chosen GPU") do
          vkexec.enum_dev_exts(pdev_ptr, Ffi.null, ec_buf.as_mut_ptr, ebuf.as_mut_ptr)
        end
        if rc_ee == VK_SUCCESS || rc_ee == VK_INCOMPLETE
          got = endian.read_le_u32(ec_buf.as_bytes, 0_u64)
          el = if got < ec then got else ec end
          eb = ebuf.as_bytes
          for ei in 0_u32...el
            available_exts.push!(read_cstr(eb, ei.to_u64 * 260_u64, 256_u64))
          end
        end
      end
    end

    mut req_exts = Array[String].new
    req_exts.push!("VK_EXT_external_memory_host")
    req_exts.push!("VK_KHR_external_memory")
    req_exts.push!("VK_KHR_external_memory_fd")
    req_exts.push!("VK_EXT_device_fault")
    req_exts.push!("VK_EXT_robustness2")
    enabled_exts = gpu.filter_host_device_extensions(available_exts, req_exts, bda_allowed)

    mut ext_mem_host_on = false
    mut ext_mem_fd_on = false
    mut dev_fault_on = false
    mut robust2_on = false
    mut ext_ptrs = Array[UInt8].filled(enabled_exts.size.to_u64 * 8_u64 + 8_u64, 0_u8)
    for exi in 0_u64...enabled_exts.size.to_u64
      en = enabled_exts[exi]
      if en == "VK_EXT_external_memory_host" then ext_mem_host_on = true end
      if en == "VK_KHR_external_memory_fd" then ext_mem_fd_on = true end
      if en == "VK_EXT_device_fault" then dev_fault_on = true end
      if en == "VK_EXT_robustness2" then robust2_on = true end
      p_en = ffi.ptr_to_u64(en.as_bytes.as_ptr)
      put_u64!(mut ext_ptrs, exi.to_int * 8, p_en)
    end

    # VkDeviceQueueCreateInfo (40B) + priority 1.0f (0x3F800000)
    mut prio_buf = Array[UInt8].filled(4_u64, 0_u8)
    put_u32!(mut prio_buf, 0, 0x3F80_0000_u32)
    mut qci = Array[UInt8].filled(40_u64, 0_u8)
    put_u32!(mut qci, 0, VK_STYPE_DEVICE_QUEUE_CREATE_INFO)
    put_u32!(mut qci, 20, chosen_qfi)
    put_u32!(mut qci, 24, 1_u32)
    put_u64!(mut qci, 32, ffi.ptr_to_u64(prio_buf.as_ptr))

    # Enable Vulkan 1.3 synchronization2 feature so vkQueueSubmit2 is 100% spec-compliant
    mut sync2_feat = Array[UInt8].filled(24_u64, 0_u8)
    put_u32!(mut sync2_feat, 0, VK_STYPE_SYNCHRONIZATION2_FEATURES)
    put_u32!(mut sync2_feat, 16, 1_u32) # synchronization2 = VK_TRUE

    # VkDeviceCreateInfo (72B)
    mut dci = Array[UInt8].filled(72_u64, 0_u8)
    put_u32!(mut dci, 0, VK_STYPE_DEVICE_CREATE_INFO)
    if chosen_api >= gpu.VK_API_VERSION_1_3
      put_u64!(mut dci, 8, ffi.ptr_to_u64(sync2_feat.as_ptr))
    end
    put_u32!(mut dci, 20, 1_u32)
    put_u64!(mut dci, 24, ffi.ptr_to_u64(qci.as_ptr))
    put_u32!(mut dci, 48, enabled_exts.size.to_u32)
    if enabled_exts.size > 0
      put_u64!(mut dci, 56, ffi.ptr_to_u64(ext_ptrs.as_ptr))
    end

    mut dev_out = Array[UInt8].filled(8_u64, 0_u8)
    rc_dev = trusted(reason: "creating headless VkDevice with filtered non-swapchain extensions") do
      vkexec.create_device(pdev_ptr, dci.as_ptr, Ffi.null, dev_out.as_mut_ptr)
    end
    if rc_dev != VK_SUCCESS
      trusted(reason: "destroying VkInstance after failed vkCreateDevice") do
        vkexec.destroy_instance(inst_ptr, Ffi.null)
      end
      return Err(rc_dev)
    end

    dev_u64 = endian.read_le_u64(dev_out.as_bytes, 0_u64)
    dev_ptr = u64_to_raw(dev_u64)

    mut q_out = Array[UInt8].filled(8_u64, 0_u8)
    trusted(reason: "fetching primary VkQueue from live VkDevice") do
      vkexec.get_device_queue(dev_ptr, chosen_qfi, 0_u32, q_out.as_mut_ptr)
    end
    queue_u64 = endian.read_le_u64(q_out.as_bytes, 0_u64)

    # Create primary resettable VkCommandPool for HCMD replay & WSI readback
    mut cp_ci = Array[UInt8].filled(24_u64, 0_u8)
    put_u32!(mut cp_ci, 0, VK_STYPE_COMMAND_POOL_CREATE_INFO)
    put_u32!(mut cp_ci, 16, 2_u32) # VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT
    put_u32!(mut cp_ci, 20, chosen_qfi)
    mut cp_out = Array[UInt8].filled(8_u64, 0_u8)
    rc_cp = trusted(reason: "creating primary VkCommandPool for execution engine") do
      vkexec.create_cmd_pool(dev_ptr, cp_ci.as_ptr, Ffi.null, cp_out.as_mut_ptr)
    end
    if rc_cp != VK_SUCCESS
      trusted(reason: "destroying VkDevice and VkInstance after failed vkCreateCommandPool") do
        vkexec.destroy_device(dev_ptr, Ffi.null)
        vkexec.destroy_instance(inst_ptr, Ffi.null)
      end
      return Err(rc_cp)
    end
    cmd_pool = endian.read_le_u64(cp_out.as_bytes, 0_u64)

    # Resolve optional extension function pointers via vkGetDeviceProcAddr
    s_df = "vkGetDeviceFaultInfoEXT"
    pfn_df = if dev_fault_on
      trusted(reason: "resolving vkGetDeviceFaultInfoEXT via vkGetDeviceProcAddr") do
        ffi.ptr_to_u64(vkexec.get_dev_proc_addr(dev_ptr, s_df.as_cstr))
      end
    else
      0_u64
    end

    s_hp = "vkGetMemoryHostPointerPropertiesEXT"
    pfn_hp = if ext_mem_host_on
      trusted(reason: "resolving vkGetMemoryHostPointerPropertiesEXT via vkGetDeviceProcAddr") do
        ffi.ptr_to_u64(vkexec.get_dev_proc_addr(dev_ptr, s_hp.as_cstr))
      end
    else
      0_u64
    end

    s_fd = "vkGetMemoryFdKHR"
    pfn_fd = if ext_mem_fd_on
      trusted(reason: "resolving vkGetMemoryFdKHR via vkGetDeviceProcAddr") do
        ffi.ptr_to_u64(vkexec.get_dev_proc_addr(dev_ptr, s_fd.as_cstr))
      end
    else
      0_u64
    end

    # Probe real `coherent_shm_mem_type_index` via `vkGetMemoryHostPointerPropertiesEXT`
    # (critical on AMD RADV where type 0 is DEVICE_LOCAL VRAM and NOT host-pointer importable!)
    mut coh_shm_idx: UInt32 = 0_u32
    match vk_select_memory_type(0xFFFF_FFFF_u32, mt_props, mtc.to_u64, VK_MEM_PROP_HOST_VISIBLE | VK_MEM_PROP_HOST_COHERENT | VK_MEM_PROP_HOST_CACHED)
      when Some(ci) then coh_shm_idx = ci.to_u32
      when None
        match vk_select_memory_type(0xFFFF_FFFF_u32, mt_props, mtc.to_u64, VK_MEM_PROP_HOST_VISIBLE | VK_MEM_PROP_HOST_COHERENT)
          when Some(ci2) then coh_shm_idx = ci2.to_u32
          when None      then ()
        end
    end
    if ext_mem_host_on && pfn_hp != 0_u64
      probe_buf = Array[UInt8].filled(8192_u64, 0_u8)
      raw_addr = ffi.ptr_to_u64(probe_buf.as_ptr)
      aligned_addr = (raw_addr + 4095_u64) & 0xFFFF_FFFF_FFFF_F000_u64
      mut hp_props = Array[UInt8].filled(24_u64, 0_u8)
      put_u32!(mut hp_props, 0, VK_STYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT)
      rc_hp = trusted(reason: "probing compatible COHERENT_SHM memoryTypeBits via vkGetMemoryHostPointerPropertiesEXT") do
        Ffi.call[Int32](u64_to_raw(pfn_hp), dev_ptr, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, u64_to_raw(aligned_addr), hp_props.as_mut_ptr)
      end
      if rc_hp == VK_SUCCESS
        hp_bits = endian.read_le_u32(hp_props.as_bytes, 16_u64)
        match vk_select_memory_type(hp_bits, mt_props, mtc.to_u64, VK_MEM_PROP_HOST_VISIBLE | VK_MEM_PROP_HOST_COHERENT | VK_MEM_PROP_HOST_CACHED)
          when Some(hi) then coh_shm_idx = hi.to_u32
          when None
            match vk_select_memory_type(hp_bits, mt_props, mtc.to_u64, VK_MEM_PROP_HOST_VISIBLE | VK_MEM_PROP_HOST_COHERENT)
              when Some(hi2) then coh_shm_idx = hi2.to_u32
              when None
                match vk_select_memory_type(hp_bits, mt_props, mtc.to_u64, 0_u32)
                  when Some(hi3) then coh_shm_idx = hi3.to_u32
                  when None      then ()
                end
            end
        end
      end
    end

    Ok(VkExecDevice.new(
      alive: true,
      gpu_index: chosen_idx,
      device_name: take chosen_name,
      vendor_id: chosen_vid,
      device_id: chosen_did,
      device_type: chosen_dtype,
      driver_version: chosen_drv,
      api_version: chosen_api,
      pipeline_cache_uuid: chosen_uuid,
      instance_raw: inst_u64,
      phys_dev_raw: pdev_u64,
      device_raw: dev_u64,
      queue_raw: queue_u64,
      queue_family_index: chosen_qfi,
      queue_flags: chosen_qflags,
      timestamp_valid_bits: chosen_ts_bits,
      queue_family_count: qc,
      queue_family_flags: qf_flags,
      queue_family_counts: qf_counts,
      queue_family_ts_bits: qf_ts_bits,
      cmd_pool: cmd_pool,
      mem_type_count: mtc,
      mem_type_props: mt_props,
      mem_type_heaps: mt_heaps,
      mem_heap_count: mhc,
      mem_heap_sizes: mh_sizes,
      mem_heap_flags: mh_flags,
      ext_memory_host_enabled: ext_mem_host_on,
      ext_memory_fd_enabled: ext_mem_fd_on,
      device_fault_enabled: dev_fault_on,
      robustness2_enabled: robust2_on,
      pfn_get_device_fault_info: pfn_df,
      pfn_get_mem_host_ptr_props: pfn_hp,
      pfn_get_mem_fd_khr: pfn_fd,
      coherent_shm_mem_type_index: coh_shm_idx,
      coherent_mem_handles: Array[UInt64].new,
      mapped_mem_handles: Array[UInt64].new,
      mapped_mem_ptrs: Array[UInt64].new,
      submit_cbs: FixedArray.filled(0_u64),
      submit_fences: FixedArray.filled(0_u64),
      submit_in_flight: FixedArray.filled(false),
      submit_cursor: 0_u64,
      readback_stg_buf: FixedArray.filled(0_u64),
      readback_stg_mem: FixedArray.filled(0_u64),
      readback_stg_cap: FixedArray.filled(0_u64),
      readback_fences: FixedArray.filled(0_u64),
      readback_in_flight: FixedArray.filled(false),
      bda_allowed: bda_allowed,
      conditional_rendering_enabled: false
    ))
  end

  pub def alive? -> Bool = @alive
  pub def device_name -> StrView = @device_name.as_str
  pub def gpu_index -> UInt32 = @gpu_index
  pub def device_uuid -> FixedArray[UInt8, 16] = @pipeline_cache_uuid
  pub def supports_timestamps? -> Bool = gpu.queue_supports_timestamps?(@queue_flags, @timestamp_valid_bits)
  pub def supports_external_memory_host? -> Bool = @ext_memory_host_enabled
  pub def supports_external_memory_fd? -> Bool = @ext_memory_fd_enabled && @pfn_get_mem_fd_khr != 0_u64
  pub def supports_device_fault? -> Bool = @device_fault_enabled && @pfn_get_device_fault_info != 0_u64
  pub def coherent_shm_memory_type_index -> UInt32 = @coherent_shm_mem_type_index

  # Returns the Vulkan `VkMemoryPropertyFlags` for `mem_type_idx` (or virtual fallback when offline).
  pub def memory_type_flags(mem_type_idx: UInt32) -> UInt32
    if @alive && mem_type_idx < @mem_type_count && mem_type_idx < 32_u32
      @mem_type_props[mem_type_idx.to_int]
    elsif mem_type_idx == 0_u32
      VK_MEM_PROP_DEVICE_LOCAL
    else
      VK_MEM_PROP_HOST_VISIBLE | VK_MEM_PROP_HOST_COHERENT
    end
  end

  # Encodes the canonical `PhysicalDeviceSnapshot` payload (wire-compatible with Rust
  # `helios-proto/src/vulkan/capabilities/mod.rs` and `helios-vk-icd/src/vk_session.dm`).
  pub def encode_physical_device_snapshot(mut w: codec.BinWriter, coherent_shm_enabled: Bool)
    eff_api = if @alive && @api_version != 0_u32 then @api_version else gpu.VK_API_VERSION_1_3 end
    eff_drv = if @alive then @driver_version else 1_u32 end
    eff_vid = if @alive && @vendor_id != 0_u32 then @vendor_id else 0x10DE_u32 end
    eff_did = if @alive then @device_id else 0x0001_u32 end
    eff_dtype = if @alive then @device_type else gpu.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU.to_i32 end
    eff_name = if @alive && @device_name.size > 0 then @device_name.as_str else "Helios Virtual Vulkan GPU" end
    w.write_u32!(eff_api)
    w.write_u32!(eff_drv)
    w.write_u32!(eff_vid)
    w.write_u32!(eff_did)
    w.write_i32!(eff_dtype)
    _ = w.write_str!(eff_name)
    mut uuid16 = Array[UInt8].with_capacity(16_u64)
    for ui in 0...16
      uuid16.push!(@pipeline_cache_uuid[ui])
    end
    w.write_raw_bytes!(uuid16.as_bytes) # pipeline_cache_uuid (16B)
    w.write_raw_bytes!(uuid16.as_bytes) # device_uuid (16B)
    drv_id = vk_driver_id_for_vendor(eff_vid)
    w.write_i32!(drv_id)
    _ = w.write_str!("Helios Host Vulkan")
    _ = w.write_str!("helios-host-dm")
    mut conf4 = Array[UInt8].with_capacity(4_u64)
    conf4.push!(1_u8)
    conf4.push!(3_u8)
    conf4.push!(0_u8)
    conf4.push!(0_u8)
    w.write_raw_bytes!(conf4.as_bytes)  # conformance_version (4B)
    w.write_u32!(32_u32)                # subgroup_size
    w.write_f32_bits!(0x3F80_0000_u32)  # timestamp_period = 1.0f
    w.write_u32!(4096_u32)              # max_memory_allocation_count
    w.write_u64!(64_u64)                # min_memory_map_alignment
    w.write_u64!(256_u64)               # min_uniform_buffer_offset_alignment
    w.write_u64!(64_u64)                # min_storage_buffer_offset_alignment
    w.write_u64!(4096_u64)              # min_imported_host_pointer_alignment
    w.write_u64!(16_u64)                # robust_ubo_access_size_alignment
    w.write_u64!(4_u64)                 # robust_ssbo_access_size_alignment
    coh_ok = coherent_shm_enabled && @ext_memory_host_enabled
    w.write_bool!(coh_ok)
    w.write_u32!(@coherent_shm_mem_type_index) # probed coherent_shm_memory_type_index
    w.write_bool!(@bda_allowed)
    w.write_bool!(@robustness2_enabled)

    # queue_families: u32 len + len * (6 * u32 = 24B)
    if @alive && @queue_family_count > 0_u32
      qcnt = if @queue_family_count > 16_u32 then 16_u32 else @queue_family_count end
      w.write_u32!(qcnt)
      for qi in 0_u32...qcnt
        w.write_u32!(@queue_family_flags[qi.to_int])
        w.write_u32!(@queue_family_counts[qi.to_int])
        w.write_u32!(@queue_family_ts_bits[qi.to_int])
        w.write_u32!(1_u32)
        w.write_u32!(1_u32)
        w.write_u32!(1_u32)
      end
    else
      w.write_u32!(1_u32)
      w.write_u32!(gpu.VK_QUEUE_GRAPHICS_BIT | gpu.VK_QUEUE_COMPUTE_BIT | gpu.VK_QUEUE_TRANSFER_BIT)
      w.write_u32!(1_u32)
      w.write_u32!(64_u32)
      w.write_u32!(1_u32)
      w.write_u32!(1_u32)
      w.write_u32!(1_u32)
    end

    # memory_types: u32 len + len * (property_flags: u32, heap_index: u32)
    if @alive && @mem_type_count > 0_u32
      mtc = if @mem_type_count > 32_u32 then 32_u32 else @mem_type_count end
      w.write_u32!(mtc)
      for mti in 0_u32...mtc
        w.write_u32!(@mem_type_props[mti.to_int])
        w.write_u32!(@mem_type_heaps[mti.to_int])
      end
    else
      w.write_u32!(2_u32)
      w.write_u32!(VK_MEM_PROP_DEVICE_LOCAL)
      w.write_u32!(0_u32)
      w.write_u32!(VK_MEM_PROP_HOST_VISIBLE | VK_MEM_PROP_HOST_COHERENT)
      w.write_u32!(1_u32)
    end

    # memory_heaps: u32 len + len * (size: u64, flags: u32)
    if @alive && @mem_heap_count > 0_u32
      mhc = if @mem_heap_count > 16_u32 then 16_u32 else @mem_heap_count end
      w.write_u32!(mhc)
      for mhi in 0_u32...mhc
        w.write_u64!(@mem_heap_sizes[mhi.to_int])
        w.write_u32!(@mem_heap_flags[mhi.to_int])
      end
    else
      w.write_u32!(2_u32)
      w.write_u64!(8_589_934_592_u64)
      w.write_u32!(gpu.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
      w.write_u64!(4_294_967_296_u64)
      w.write_u32!(0_u32)
    end
    # Empty trailing vectors for forward compatibility
    w.write_u32!(0_u32) # format_properties
    w.write_u32!(0_u32) # supported_extensions
    w.write_u32!(0_u32) # raw_limits_bytes
  end

  def dev_ptr -> RawPtr = u64_to_raw(@device_raw)
  def queue_ptr -> RawPtr = u64_to_raw(@queue_raw)

  pub def destroy!
    return if !@alive
    @alive = false
    dp = dev_ptr
    ip = u64_to_raw(@instance_raw)
    trusted(reason: "draining queue and destroying persistent maps, CB/fence ring, staging buffers, command pool, VkDevice, and VkInstance") do
      _ = vkexec.device_wait_idle(dp)
      for mi in 0_u64...@mapped_mem_handles.size.to_u64
        mh = @mapped_mem_handles[mi]
        if mh != 0_u64
          vkexec.unmap_memory(dp, mh)
        end
      end
      for si in 0...16
        if @submit_fences[si] != 0_u64
          vkexec.destroy_fence(dp, @submit_fences[si], Ffi.null)
        end
      end
      for ri in 0...2
        if @readback_fences[ri] != 0_u64
          vkexec.destroy_fence(dp, @readback_fences[ri], Ffi.null)
        end
        if @readback_stg_mem[ri] != 0_u64
          vkexec.free_memory(dp, @readback_stg_mem[ri], Ffi.null)
        end
        if @readback_stg_buf[ri] != 0_u64
          vkexec.destroy_buffer(dp, @readback_stg_buf[ri], Ffi.null)
        end
      end
      if @cmd_pool != 0_u64
        vkexec.destroy_cmd_pool(dp, @cmd_pool, Ffi.null)
      end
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
    @cmd_pool = 0_u64
    @device_raw = 0_u64
    @queue_raw = 0_u64
    @instance_raw = 0_u64
  end

  def find_mapped_ptr(mem: UInt64) -> UInt64
    n = @mapped_mem_handles.size.to_u64
    for i in 0_u64...n
      return @mapped_mem_ptrs[i] if @mapped_mem_handles[i] == mem
    end
    0_u64
  end

  def get_or_map_memory_ptr!(mem: UInt64) -> Result[UInt64, Int32]
    cached = find_mapped_ptr(mem)
    return Ok(cached) if cached != 0_u64
    mut pp = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "persistently mapping HOST_VISIBLE VkDeviceMemory (0..VK_WHOLE_SIZE)") do
      vkexec.map_memory(dev_ptr, mem, 0_u64, VK_WHOLE_SIZE, 0_u32, pp.as_mut_ptr)
    end
    return Err(rc) if rc != VK_SUCCESS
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
        trusted(reason: "unmapping persistently mapped VkDeviceMemory before free") do
          vkexec.unmap_memory(dev_ptr, mem)
        end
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

  def mark_memory_coherent!(mem: UInt64)
    @coherent_mem_handles.push!(mem)
  end

  def unmark_memory_coherent!(mem: UInt64)
    n = @coherent_mem_handles.size.to_u64
    for i in 0_u64...n
      if @coherent_mem_handles[i] == mem
        last = n - 1_u64
        if i != last
          @coherent_mem_handles[i] = @coherent_mem_handles[last]
        end
        _ = @coherent_mem_handles.pop!
        return
      end
    end
  end

  def is_memory_coherent?(mem: UInt64) -> Bool
    n = @coherent_mem_handles.size.to_u64
    for i in 0_u64...n
      return true if @coherent_mem_handles[i] == mem
    end
    false
  end

  pub def find_memory_type_index(type_bits: UInt32, required_props: UInt32) -> Option[UInt32]
    match vk_select_memory_type(type_bits, @mem_type_props, @mem_type_count.to_u64, required_props)
      when Some(idx) then Some(idx.to_u32)
      when None      then None
    end
  end

  pub def queue_wait_idle! -> Int32
    return VK_ERROR_DEVICE_LOST if !@alive
    trusted(reason: "calling vkQueueWaitIdle on live VkQueue") do
      vkexec.queue_wait_idle(queue_ptr)
    end
  end

  pub def device_wait_idle! -> Int32
    return VK_ERROR_DEVICE_LOST if !@alive
    trusted(reason: "calling vkDeviceWaitIdle on live VkDevice") do
      vkexec.device_wait_idle(dev_ptr)
    end
  end

  # ---- Dynamic Device Extensions (`VK_EXT_device_fault` & `VK_EXT_external_memory_host`) ----

  # Safe two-step `vkGetDeviceFaultInfoEXT` query via native `Ffi.call[Int32]`.
  # Enforces `helios-ops` invariant: ALWAYS allocates non-null `addr_infos`/`vendor_infos`
  # matching clamped counts before the second call (never NULL with non-zero counts).
  pub def query_device_fault_info! -> Result[VkDeviceFaultSnapshot, Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    return Err(VK_ERROR_EXTENSION_NOT_PRESENT) if !supports_device_fault?
    pfn = u64_to_raw(@pfn_get_device_fault_info)
    mut counts = Array[UInt8].filled(32_u64, 0_u8)
    put_u32!(mut counts, 0, VK_STYPE_DEVICE_FAULT_COUNTS_EXT)

    rc1 = trusted(reason: "step 1 vkGetDeviceFaultInfoEXT counts query via Ffi.call") do
      Ffi.call[Int32](pfn, dev_ptr, counts.as_mut_ptr, Ffi.null)
    end
    if rc1 != VK_SUCCESS && rc1 != VK_INCOMPLETE
      return Ok(VkDeviceFaultSnapshot.new(
        vk_result: rc1,
        description: "",
        address_info_count: 0_u32,
        vendor_info_count: 0_u32,
        vendor_binary_size: 0_u64
      ))
    end

    cb = counts.as_bytes
    addr_cnt = gpu.clamp_device_fault_count(endian.read_le_u32(cb, 16_u64))
    vend_cnt = gpu.clamp_device_fault_count(endian.read_le_u32(cb, 20_u64))
    raw_vbin = endian.read_le_u64(cb, 24_u64)
    vbin_sz = if raw_vbin > 65536_u64 then 65536_u64 else raw_vbin end
    put_u32!(mut counts, 16, addr_cnt)
    put_u32!(mut counts, 20, vend_cnt)
    put_u64!(mut counts, 24, vbin_sz)

    mut addr_buf = Array[UInt8].filled(if addr_cnt > 0_u32 then addr_cnt.to_u64 * 24_u64 else 24_u64 end, 0_u8)
    mut vend_buf = Array[UInt8].filled(if vend_cnt > 0_u32 then vend_cnt.to_u64 * 272_u64 else 272_u64 end, 0_u8)
    mut vbin_buf = Array[UInt8].filled(if vbin_sz > 0_u64 then vbin_sz else 8_u64 end, 0_u8)

    mut info = Array[UInt8].filled(296_u64, 0_u8)
    put_u32!(mut info, 0, VK_STYPE_DEVICE_FAULT_INFO_EXT)
    if addr_cnt > 0_u32
      put_u64!(mut info, 272, ffi.ptr_to_u64(addr_buf.as_mut_ptr))
    end
    if vend_cnt > 0_u32
      put_u64!(mut info, 280, ffi.ptr_to_u64(vend_buf.as_mut_ptr))
    end
    if vbin_sz > 0_u64
      put_u64!(mut info, 288, ffi.ptr_to_u64(vbin_buf.as_mut_ptr))
    end

    rc2 = trusted(reason: "step 2 vkGetDeviceFaultInfoEXT with sized non-null buffers via Ffi.call") do
      Ffi.call[Int32](pfn, dev_ptr, counts.as_mut_ptr, info.as_mut_ptr)
    end
    desc = read_cstr(info.as_bytes, 16_u64, 256_u64)
    Ok(VkDeviceFaultSnapshot.new(
      vk_result: rc2,
      description: take desc,
      address_info_count: addr_cnt,
      vendor_info_count: vend_cnt,
      vendor_binary_size: vbin_sz
    ))
  end

  # Queries `memoryTypeBits` compatible with importing a 4 KiB-aligned COHERENT_SHM host pointer
  # via `vkGetMemoryHostPointerPropertiesEXT` (`Ffi.call[Int32]`).
  pub def query_host_pointer_memory_type_bits(host_ptr: UInt64) -> Result[UInt32, Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    return Err(VK_ERROR_EXTENSION_NOT_PRESENT) if !@ext_memory_host_enabled || @pfn_get_mem_host_ptr_props == 0_u64
    return Err(VK_ERROR_UNKNOWN) if !vk_host_ptr_aligned?(host_ptr, 4096_u64)
    pfn = u64_to_raw(@pfn_get_mem_host_ptr_props)
    mut props = Array[UInt8].filled(24_u64, 0_u8)
    put_u32!(mut props, 0, VK_STYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT)
    rc = trusted(reason: "calling vkGetMemoryHostPointerPropertiesEXT via Ffi.call") do
      Ffi.call[Int32](pfn, dev_ptr, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, u64_to_raw(host_ptr), props.as_mut_ptr)
    end
    if rc == VK_SUCCESS
      Ok(endian.read_le_u32(props.as_bytes, 16_u64))
    else
      Err(rc)
    end
  end

  # ---- Buffers & Device Memory ----

  pub def create_buffer!(size: UInt64, raw_usage: UInt32, flags: UInt32) -> Result[UInt64, Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    safe_usage = gpu.sanitize_buffer_usage(raw_usage, @conditional_rendering_enabled, @bda_allowed)
    mut ci = Array[UInt8].filled(56_u64, 0_u8)
    put_u32!(mut ci, 0, VK_STYPE_BUFFER_CREATE_INFO)
    put_u32!(mut ci, 16, flags)
    put_u64!(mut ci, 24, if size == 0_u64 then 1_u64 else size end)
    put_u32!(mut ci, 32, safe_usage)
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "calling vkCreateBuffer with sanitized usage flags") do
      vkexec.create_buffer(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr)
    end
    if rc == VK_SUCCESS
      Ok(endian.read_le_u64(out.as_bytes, 0_u64))
    else
      Err(rc)
    end
  end

  pub def destroy_buffer!(buf: UInt64)
    return if !@alive || buf == 0_u64
    trusted(reason: "destroying live VkBuffer handle") do
      vkexec.destroy_buffer(dev_ptr, buf, Ffi.null)
    end
  end

  pub def get_buffer_mem_reqs(buf: UInt64) -> VkMemRequirements
    if !@alive || buf == 0_u64
      return VkMemRequirements.new(size: 0_u64, alignment: 1_u64, memory_type_bits: 0_u32)
    end
    mut reqs = Array[UInt8].filled(24_u64, 0_u8)
    trusted(reason: "querying VkMemoryRequirements for live VkBuffer") do
      vkexec.get_buffer_mem_reqs(dev_ptr, buf, reqs.as_mut_ptr)
    end
    rb = reqs.as_bytes
    VkMemRequirements.new(
      size: endian.read_le_u64(rb, 0_u64),
      alignment: endian.read_le_u64(rb, 8_u64),
      memory_type_bits: endian.read_le_u32(rb, 16_u64)
    )
  end

  # Allocates real Vulkan device memory. Automatically enforces `gpu.memory_requires_zero_init?`
  # so fallback non-SHM `HOST_VISIBLE` allocations are zero-filled before returning to guest!
  pub def allocate_memory!(
    size: UInt64,
    type_bits: UInt32,
    required_props: UInt32,
    host_import_ptr: UInt64
  ) -> Result[UInt64, Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    alloc_sz = if size == 0_u64 then 4096_u64 else size end
    mt_idx = match find_memory_type_index(type_bits, required_props)
      when Some(i) then i
      when None
        match find_memory_type_index(type_bits, 0_u32)
          when Some(j) then j
          when None    then return Err(VK_ERROR_OUT_OF_DEVICE_MEMORY)
        end
    end

    is_shm_import = host_import_ptr != 0_u64 && @ext_memory_host_enabled && vk_host_ptr_aligned?(host_import_ptr, 4096_u64)
    mut imp_info = Array[UInt8].filled(32_u64, 0_u8)
    mut ai = Array[UInt8].filled(32_u64, 0_u8)
    put_u32!(mut ai, 0, VK_STYPE_MEMORY_ALLOCATE_INFO)
    if is_shm_import
      put_u32!(mut imp_info, 0, VK_STYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT)
      put_u32!(mut imp_info, 16, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT)
      put_u64!(mut imp_info, 24, host_import_ptr)
      put_u64!(mut ai, 8, ffi.ptr_to_u64(imp_info.as_ptr))
    end
    put_u64!(mut ai, 16, alloc_sz)
    put_u32!(mut ai, 24, mt_idx)

    mut mem_out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "allocating real VkDeviceMemory via vkAllocateMemory") do
      vkexec.allocate_memory(dev_ptr, ai.as_ptr, Ffi.null, mem_out.as_mut_ptr)
    end
    return Err(rc) if rc != VK_SUCCESS

    mem_h = endian.read_le_u64(mem_out.as_bytes, 0_u64)
    mt_flags = @mem_type_props[mt_idx.to_int]
    if (mt_flags & VK_MEM_PROP_HOST_COHERENT) != 0_u32
      mark_memory_coherent!(mem_h)
    end
    is_host_vis = (mt_flags & VK_MEM_PROP_HOST_VISIBLE) != 0_u32
    if gpu.memory_requires_zero_init?(is_host_vis, is_shm_import)
      _ = zero_fill_host_memory!(mem_h, alloc_sz)
    end
    Ok(mem_h)
  end

  # Allocates real Vulkan device memory using an explicit guest-selected `mem_type_idx`
  # (used by ICD wire `OP_VK_ALLOCATE_MEMORY`). Enforces `gpu.memory_requires_zero_init?`.
  pub def allocate_memory_by_type!(size: UInt64, mem_type_idx: UInt32) -> Result[UInt64, Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    alloc_sz = if size == 0_u64 then 4096_u64 else size end
    mt_idx = if mem_type_idx < @mem_type_count && mem_type_idx < 32_u32
      mem_type_idx
    else
      match find_memory_type_index(0xFFFF_FFFF_u32, VK_MEM_PROP_HOST_VISIBLE | VK_MEM_PROP_HOST_COHERENT)
        when Some(i) then i
        when None    then return Err(VK_ERROR_OUT_OF_DEVICE_MEMORY)
      end
    end
    mut ai = Array[UInt8].filled(32_u64, 0_u8)
    put_u32!(mut ai, 0, VK_STYPE_MEMORY_ALLOCATE_INFO)
    put_u64!(mut ai, 16, alloc_sz)
    put_u32!(mut ai, 24, mt_idx)
    mut mem_out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "allocating real VkDeviceMemory by explicit memoryTypeIndex") do
      vkexec.allocate_memory(dev_ptr, ai.as_ptr, Ffi.null, mem_out.as_mut_ptr)
    end
    return Err(rc) if rc != VK_SUCCESS
    mem_h = endian.read_le_u64(mem_out.as_bytes, 0_u64)
    mt_flags = @mem_type_props[mt_idx.to_int]
    if (mt_flags & VK_MEM_PROP_HOST_COHERENT) != 0_u32
      mark_memory_coherent!(mem_h)
    end
    is_host_vis = (mt_flags & VK_MEM_PROP_HOST_VISIBLE) != 0_u32
    if gpu.memory_requires_zero_init?(is_host_vis, false)
      _ = zero_fill_host_memory!(mem_h, alloc_sz)
    end
    Ok(mem_h)
  end

  pub def free_memory!(mem: UInt64)
    return if !@alive || mem == 0_u64
    unmap_cached_memory!(mem)
    unmark_memory_coherent!(mem)
    trusted(reason: "freeing live VkDeviceMemory handle") do
      vkexec.free_memory(dev_ptr, mem, Ffi.null)
    end
  end

  pub def bind_buffer_memory!(buf: UInt64, mem: UInt64, offset: UInt64) -> Int32
    return VK_ERROR_DEVICE_LOST if !@alive
    trusted(reason: "binding VkDeviceMemory to VkBuffer") do
      vkexec.bind_buffer_memory(dev_ptr, buf, mem, offset)
    end
  end

  pub def bind_buffer_memory2!(buf: UInt64, mem: UInt64, offset: UInt64) -> Int32
    return VK_ERROR_DEVICE_LOST if !@alive
    mut bi = Array[UInt8].filled(40_u64, 0_u8)
    put_u32!(mut bi, 0, VK_STYPE_BIND_BUFFER_MEMORY_INFO)
    put_u64!(mut bi, 16, buf)
    put_u64!(mut bi, 24, mem)
    put_u64!(mut bi, 32, offset)
    trusted(reason: "binding VkDeviceMemory to VkBuffer via vkBindBufferMemory2") do
      vkexec.bind_buffer_memory2(dev_ptr, 1_u32, bi.as_ptr)
    end
  end

  def zero_fill_host_memory!(mem: UInt64, size: UInt64) -> Int32
    return VK_SUCCESS if size == 0_u64
    mapped_u64 = match get_or_map_memory_ptr!(mem)
      when Ok(p)  then p
      when Err(e) then return e
    end
    if mapped_u64 != 0_u64
      trusted(reason: "zero-initializing persistently mapped non-SHM HOST_VISIBLE allocation") do
        ffi.memset!(ffi.u64_to_ptr(mapped_u64), 0_u8, size)
      end
      if !is_memory_coherent?(mem)
        mut mr = Array[UInt8].filled(40_u64, 0_u8)
        put_u32!(mut mr, 0, VK_STYPE_MAPPED_MEMORY_RANGE)
        put_u64!(mut mr, 16, mem)
        put_u64!(mut mr, 24, 0_u64)
        put_u64!(mut mr, 32, VK_WHOLE_SIZE)
        trusted(reason: "flushing non-coherent VkDeviceMemory after zero-init") do
          _ = vkexec.flush_mapped_ranges(dev_ptr, 1_u32, mr.as_ptr)
        end
      end
    end
    VK_SUCCESS
  end

  pub def write_memory_range_raw!(mem: UInt64, offset: UInt64, src_ptr: RawPtr, byte_len: UInt64) -> Int32
    return VK_ERROR_DEVICE_LOST if !@alive
    return VK_SUCCESS if byte_len == 0_u64
    mapped_u64 = match get_or_map_memory_ptr!(mem)
      when Ok(p)  then p
      when Err(e) then return e
    end
    if mapped_u64 != 0_u64
      trusted(reason: "zero-copy memmove from pinned BulkArena raw pointer into persistently mapped VkDeviceMemory") do
        ffi.memmove!(ffi.u64_to_ptr(mapped_u64 + offset), src_ptr, byte_len)
      end
      if !is_memory_coherent?(mem)
        mut mr = Array[UInt8].filled(40_u64, 0_u8)
        put_u32!(mut mr, 0, VK_STYPE_MAPPED_MEMORY_RANGE)
        put_u64!(mut mr, 16, mem)
        put_u64!(mut mr, 24, 0_u64)
        put_u64!(mut mr, 32, VK_WHOLE_SIZE)
        trusted(reason: "flushing non-coherent VkDeviceMemory (full-map VUID 00684 compliant)") do
          _ = vkexec.flush_mapped_ranges(dev_ptr, 1_u32, mr.as_ptr)
        end
      end
    end
    VK_SUCCESS
  end

  pub def write_memory_range!(mem: UInt64, offset: UInt64, data: Bytes) -> Int32
    return VK_ERROR_DEVICE_LOST if !@alive
    return VK_SUCCESS if data.size == 0_u64
    write_memory_range_raw!(mem, offset, data.as_ptr, data.size)
  end

  pub def read_memory_range!(mem: UInt64, offset: UInt64, byte_len: UInt64) -> Result[Array[UInt8], Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    if byte_len == 0_u64
      return Ok(Array[UInt8].new)
    end
    mapped_u64 = match get_or_map_memory_ptr!(mem)
      when Ok(p)  then p
      when Err(e) then return Err(e)
    end
    if !is_memory_coherent?(mem)
      mut mr = Array[UInt8].filled(40_u64, 0_u8)
      put_u32!(mut mr, 0, VK_STYPE_MAPPED_MEMORY_RANGE)
      put_u64!(mut mr, 16, mem)
      put_u64!(mut mr, 24, 0_u64)
      put_u64!(mut mr, 32, VK_WHOLE_SIZE)
      trusted(reason: "invalidating non-coherent VkDeviceMemory (full-map VUID 00684 compliant)") do
        _ = vkexec.invalidate_mapped_ranges(dev_ptr, 1_u32, mr.as_ptr)
      end
    end
    mut out = Array[UInt8].filled(byte_len, 0_u8)
    if mapped_u64 != 0_u64
      trusted(reason: "copying bytes out of persistently mapped VkDeviceMemory into owned buffer") do
        ffi.memmove!(out.as_mut_ptr, ffi.u64_to_ptr(mapped_u64 + offset), byte_len)
      end
    end
    Ok(take out)
  end

  # ---- Images, Views & Samplers ----

  pub def create_image_2d!(
    width: UInt32,
    height: UInt32,
    vk_format: UInt32,
    usage: UInt32,
    tiling: UInt32
  ) -> Result[UInt64, Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    return Err(VK_ERROR_UNKNOWN) if !vk_image_extent_valid?(width, height, 1_u32)
    mut ci = Array[UInt8].filled(88_u64, 0_u8)
    put_u32!(mut ci, 0, VK_STYPE_IMAGE_CREATE_INFO)
    put_u32!(mut ci, 20, VK_IMAGE_TYPE_2D)
    put_u32!(mut ci, 24, vk_format)
    put_u32!(mut ci, 28, width)
    put_u32!(mut ci, 32, height)
    put_u32!(mut ci, 36, 1_u32)
    put_u32!(mut ci, 40, 1_u32) # mipLevels
    put_u32!(mut ci, 44, 1_u32) # arrayLayers
    put_u32!(mut ci, 48, 1_u32) # samples = 1
    put_u32!(mut ci, 52, tiling)
    put_u32!(mut ci, 56, usage)
    put_u32!(mut ci, 80, VK_IMAGE_LAYOUT_UNDEFINED)
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating 2D VkImage via vkCreateImage") do
      vkexec.create_image(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr)
    end
    if rc == VK_SUCCESS
      Ok(endian.read_le_u64(out.as_bytes, 0_u64))
    else
      Err(rc)
    end
  end

  pub def destroy_image!(img: UInt64)
    return if !@alive || img == 0_u64
    trusted(reason: "destroying live VkImage handle") do
      vkexec.destroy_image(dev_ptr, img, Ffi.null)
    end
  end

  pub def get_image_mem_reqs(img: UInt64) -> VkMemRequirements
    if !@alive || img == 0_u64
      return VkMemRequirements.new(size: 0_u64, alignment: 1_u64, memory_type_bits: 0_u32)
    end
    mut reqs = Array[UInt8].filled(24_u64, 0_u8)
    trusted(reason: "querying VkMemoryRequirements for live VkImage") do
      vkexec.get_image_mem_reqs(dev_ptr, img, reqs.as_mut_ptr)
    end
    rb = reqs.as_bytes
    VkMemRequirements.new(
      size: endian.read_le_u64(rb, 0_u64),
      alignment: endian.read_le_u64(rb, 8_u64),
      memory_type_bits: endian.read_le_u32(rb, 16_u64)
    )
  end

  pub def bind_image_memory!(img: UInt64, mem: UInt64, offset: UInt64) -> Int32
    return VK_ERROR_DEVICE_LOST if !@alive
    trusted(reason: "binding VkDeviceMemory to VkImage") do
      vkexec.bind_image_memory(dev_ptr, img, mem, offset)
    end
  end

  pub def bind_image_memory2!(img: UInt64, mem: UInt64, offset: UInt64) -> Int32
    return VK_ERROR_DEVICE_LOST if !@alive
    mut bi = Array[UInt8].filled(40_u64, 0_u8)
    put_u32!(mut bi, 0, VK_STYPE_BIND_IMAGE_MEMORY_INFO)
    put_u64!(mut bi, 16, img)
    put_u64!(mut bi, 24, mem)
    put_u64!(mut bi, 32, offset)
    trusted(reason: "binding VkDeviceMemory to VkImage via vkBindImageMemory2") do
      vkexec.bind_image_memory2(dev_ptr, 1_u32, bi.as_ptr)
    end
  end

  pub def create_image_view_2d!(img: UInt64, vk_format: UInt32, aspect_mask: UInt32) -> Result[UInt64, Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    mut ci = Array[UInt8].filled(80_u64, 0_u8)
    put_u32!(mut ci, 0, VK_STYPE_IMAGE_VIEW_CREATE_INFO)
    put_u64!(mut ci, 24, img)
    put_u32!(mut ci, 32, VK_IMAGE_VIEW_TYPE_2D)
    put_u32!(mut ci, 36, vk_format)
    put_u32!(mut ci, 56, aspect_mask)
    put_u32!(mut ci, 64, 1_u32) # levelCount
    put_u32!(mut ci, 72, 1_u32) # layerCount
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating 2D VkImageView via vkCreateImageView") do
      vkexec.create_image_view(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr)
    end
    if rc == VK_SUCCESS
      Ok(endian.read_le_u64(out.as_bytes, 0_u64))
    else
      Err(rc)
    end
  end

  pub def destroy_image_view!(view: UInt64)
    return if !@alive || view == 0_u64
    trusted(reason: "destroying live VkImageView handle") do
      vkexec.destroy_image_view(dev_ptr, view, Ffi.null)
    end
  end

  pub def create_sampler_basic!(mag_filter: UInt32, min_filter: UInt32, addr_mode: UInt32) -> Result[UInt64, Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    mut ci = Array[UInt8].filled(80_u64, 0_u8)
    put_u32!(mut ci, 0, VK_STYPE_SAMPLER_CREATE_INFO)
    put_u32!(mut ci, 20, mag_filter)
    put_u32!(mut ci, 24, min_filter)
    put_u32!(mut ci, 32, addr_mode)
    put_u32!(mut ci, 36, addr_mode)
    put_u32!(mut ci, 40, addr_mode)
    put_u32!(mut ci, 68, 0x3F80_0000_u32) # maxLod = 1.0f
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating VkSampler via vkCreateSampler") do
      vkexec.create_sampler(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr)
    end
    if rc == VK_SUCCESS
      Ok(endian.read_le_u64(out.as_bytes, 0_u64))
    else
      Err(rc)
    end
  end

  pub def destroy_sampler!(samp: UInt64)
    return if !@alive || samp == 0_u64
    trusted(reason: "destroying live VkSampler handle") do
      vkexec.destroy_sampler(dev_ptr, samp, Ffi.null)
    end
  end

  # ---- Shaders, Descriptors & Compute Pipelines ----

  pub def create_shader_module!(spirv_bytes: Bytes) -> Result[UInt64, Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    return Err(VK_ERROR_UNKNOWN) if spirv_bytes.size < 20_u64 || (spirv_bytes.size % 4_u64) != 0_u64
    mut ci = Array[UInt8].filled(40_u64, 0_u8)
    put_u32!(mut ci, 0, VK_STYPE_SHADER_MODULE_CREATE_INFO)
    put_u64!(mut ci, 24, spirv_bytes.size)
    put_u64!(mut ci, 32, ffi.ptr_to_u64(spirv_bytes.as_ptr))
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating VkShaderModule from validated SPIR-V bytes") do
      vkexec.create_shader_module(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr)
    end
    if rc == VK_SUCCESS
      Ok(endian.read_le_u64(out.as_bytes, 0_u64))
    else
      Err(rc)
    end
  end

  pub def destroy_shader_module!(shmod: UInt64)
    return if !@alive || shmod == 0_u64
    trusted(reason: "destroying live VkShaderModule handle") do
      vkexec.destroy_shader_module(dev_ptr, shmod, Ffi.null)
    end
  end

  pub def create_descriptor_set_layout!(bindings: Array[VkDescLayoutBinding]) -> Result[UInt64, Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    bc = bindings.size.to_u64
    mut b_buf = Array[UInt8].filled(if bc == 0_u64 then 24_u64 else bc * 24_u64 end, 0_u8)
    for i in 0_u64...bc
      off = i.to_int * 24
      put_u32!(mut b_buf, off, bindings[i].binding)
      put_u32!(mut b_buf, off + 4, bindings[i].descriptor_type)
      put_u32!(mut b_buf, off + 8, bindings[i].descriptor_count)
      put_u32!(mut b_buf, off + 12, bindings[i].stage_flags)
    end
    mut ci = Array[UInt8].filled(32_u64, 0_u8)
    put_u32!(mut ci, 0, VK_STYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO)
    put_u32!(mut ci, 20, bc.to_u32)
    if bc > 0_u64
      put_u64!(mut ci, 24, ffi.ptr_to_u64(b_buf.as_ptr))
    end
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating VkDescriptorSetLayout via vkCreateDescriptorSetLayout") do
      vkexec.create_desc_set_layout(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr)
    end
    if rc == VK_SUCCESS
      Ok(endian.read_le_u64(out.as_bytes, 0_u64))
    else
      Err(rc)
    end
  end

  pub def destroy_descriptor_set_layout!(dsl: UInt64)
    return if !@alive || dsl == 0_u64
    trusted(reason: "destroying live VkDescriptorSetLayout handle") do
      vkexec.destroy_desc_set_layout(dev_ptr, dsl, Ffi.null)
    end
  end

  pub def create_descriptor_pool!(max_sets: UInt32, desc_type: UInt32, desc_count: UInt32) -> Result[UInt64, Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    mut ps = Array[UInt8].filled(8_u64, 0_u8)
    put_u32!(mut ps, 0, desc_type)
    put_u32!(mut ps, 4, if desc_count == 0_u32 then 1_u32 else desc_count end)
    mut ci = Array[UInt8].filled(40_u64, 0_u8)
    put_u32!(mut ci, 0, VK_STYPE_DESCRIPTOR_POOL_CREATE_INFO)
    put_u32!(mut ci, 16, 1_u32) # VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT
    put_u32!(mut ci, 20, if max_sets == 0_u32 then 1_u32 else max_sets end)
    put_u32!(mut ci, 24, 1_u32)
    put_u64!(mut ci, 32, ffi.ptr_to_u64(ps.as_ptr))
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating VkDescriptorPool via vkCreateDescriptorPool") do
      vkexec.create_desc_pool(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr)
    end
    if rc == VK_SUCCESS
      Ok(endian.read_le_u64(out.as_bytes, 0_u64))
    else
      Err(rc)
    end
  end

  pub def destroy_descriptor_pool!(pool: UInt64)
    return if !@alive || pool == 0_u64
    trusted(reason: "destroying live VkDescriptorPool handle") do
      vkexec.destroy_desc_pool(dev_ptr, pool, Ffi.null)
    end
  end

  pub def reset_descriptor_pool!(pool: UInt64) -> Int32
    return VK_ERROR_DEVICE_LOST if !@alive || pool == 0_u64
    trusted(reason: "resetting live VkDescriptorPool via vkResetDescriptorPool") do
      vkexec.reset_desc_pool(dev_ptr, pool, 0_u32)
    end
  end

  pub def allocate_descriptor_set!(pool: UInt64, set_layout: UInt64) -> Result[UInt64, Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    mut sl_buf = Array[UInt8].filled(8_u64, 0_u8)
    put_u64!(mut sl_buf, 0, set_layout)
    mut ai = Array[UInt8].filled(40_u64, 0_u8)
    put_u32!(mut ai, 0, VK_STYPE_DESCRIPTOR_SET_ALLOCATE_INFO)
    put_u64!(mut ai, 16, pool)
    put_u32!(mut ai, 24, 1_u32)
    put_u64!(mut ai, 32, ffi.ptr_to_u64(sl_buf.as_ptr))
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "allocating VkDescriptorSet via vkAllocateDescriptorSets") do
      vkexec.allocate_desc_sets(dev_ptr, ai.as_ptr, out.as_mut_ptr)
    end
    if rc == VK_SUCCESS
      Ok(endian.read_le_u64(out.as_bytes, 0_u64))
    else
      Err(rc)
    end
  end

  pub def update_descriptor_set_buffer!(
    dst_set: UInt64,
    dst_binding: UInt32,
    desc_type: UInt32,
    buf: UInt64,
    offset: UInt64,
    range: UInt64
  )
    return if !@alive
    mut binfo = Array[UInt8].filled(24_u64, 0_u8)
    put_u64!(mut binfo, 0, buf)
    put_u64!(mut binfo, 8, offset)
    put_u64!(mut binfo, 16, range)
    mut wr = Array[UInt8].filled(64_u64, 0_u8)
    put_u32!(mut wr, 0, VK_STYPE_WRITE_DESCRIPTOR_SET)
    put_u64!(mut wr, 16, dst_set)
    put_u32!(mut wr, 24, dst_binding)
    put_u32!(mut wr, 28, 0_u32)
    put_u32!(mut wr, 32, 1_u32)
    put_u32!(mut wr, 36, desc_type)
    put_u64!(mut wr, 48, ffi.ptr_to_u64(binfo.as_ptr))
    trusted(reason: "updating VkDescriptorSet buffer binding via vkUpdateDescriptorSets") do
      vkexec.update_desc_sets(dev_ptr, 1_u32, wr.as_ptr, 0_u32, Ffi.null)
    end
  end

  pub def create_pipeline_layout!(set_layouts: Array[UInt64], push_stage_flags: UInt32, push_size: UInt32) -> Result[UInt64, Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    sc = set_layouts.size.to_u64
    mut sl_buf = Array[UInt8].filled(if sc == 0_u64 then 8_u64 else sc * 8_u64 end, 0_u8)
    for i in 0_u64...sc
      put_u64!(mut sl_buf, i.to_int * 8, set_layouts[i])
    end
    mut pc_buf = Array[UInt8].filled(12_u64, 0_u8)
    put_u32!(mut pc_buf, 0, push_stage_flags)
    put_u32!(mut pc_buf, 4, 0_u32)
    put_u32!(mut pc_buf, 8, push_size)

    mut ci = Array[UInt8].filled(48_u64, 0_u8)
    put_u32!(mut ci, 0, VK_STYPE_PIPELINE_LAYOUT_CREATE_INFO)
    put_u32!(mut ci, 20, sc.to_u32)
    if sc > 0_u64
      put_u64!(mut ci, 24, ffi.ptr_to_u64(sl_buf.as_ptr))
    end
    if push_size > 0_u32
      put_u32!(mut ci, 32, 1_u32)
      put_u64!(mut ci, 40, ffi.ptr_to_u64(pc_buf.as_ptr))
    end
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating VkPipelineLayout via vkCreatePipelineLayout") do
      vkexec.create_pipeline_layout(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr)
    end
    if rc == VK_SUCCESS
      Ok(endian.read_le_u64(out.as_bytes, 0_u64))
    else
      Err(rc)
    end
  end

  pub def destroy_pipeline_layout!(pl: UInt64)
    return if !@alive || pl == 0_u64
    trusted(reason: "destroying live VkPipelineLayout handle") do
      vkexec.destroy_pipeline_layout(dev_ptr, pl, Ffi.null)
    end
  end

  pub def create_compute_pipeline!(shader_mod: UInt64, entry_name: StrView, layout: UInt64) -> Result[UInt64, Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    ep = entry_name.to_string
    mut ci = Array[UInt8].filled(96_u64, 0_u8)
    put_u32!(mut ci, 0, VK_STYPE_COMPUTE_PIPELINE_CREATE_INFO)
    # Embedded VkPipelineShaderStageCreateInfo at byte offset 24
    put_u32!(mut ci, 24, VK_STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
    put_u32!(mut ci, 44, VK_SHADER_STAGE_COMPUTE_BIT)
    put_u64!(mut ci, 48, shader_mod)
    put_u64!(mut ci, 56, ffi.ptr_to_u64(ep.as_bytes.as_ptr))
    put_u64!(mut ci, 72, layout)
    put_i32!(mut ci, 88, -1_i32) # basePipelineIndex = -1
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating real VkPipeline (compute) via vkCreateComputePipelines") do
      vkexec.create_compute_pipelines(dev_ptr, 0_u64, 1_u32, ci.as_ptr, Ffi.null, out.as_mut_ptr)
    end
    if rc == VK_SUCCESS
      Ok(endian.read_le_u64(out.as_bytes, 0_u64))
    else
      Err(rc)
    end
  end

  pub def create_graphics_pipeline!(
    vert_mod: UInt64,
    frag_mod: UInt64,
    entry_name: StrView,
    layout: UInt64,
    render_pass: UInt64
  ) -> Result[UInt64, Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    ep = entry_name.to_string
    ep_u64 = ffi.ptr_to_u64(ep.as_bytes.as_ptr)

    # 2 x VkPipelineShaderStageCreateInfo (48B each = 96B)
    mut stages = Array[UInt8].filled(96_u64, 0_u8)
    put_u32!(mut stages, 0, VK_STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
    put_u32!(mut stages, 20, VK_SHADER_STAGE_VERTEX_BIT)
    put_u64!(mut stages, 24, vert_mod)
    put_u64!(mut stages, 32, ep_u64)
    put_u32!(mut stages, 48, VK_STYPE_PIPELINE_SHADER_STAGE_CREATE_INFO)
    put_u32!(mut stages, 68, VK_SHADER_STAGE_FRAGMENT_BIT)
    put_u64!(mut stages, 72, frag_mod)
    put_u64!(mut stages, 80, ep_u64)

    mut vtx = Array[UInt8].filled(48_u64, 0_u8)
    put_u32!(mut vtx, 0, VK_STYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO)

    mut ia = Array[UInt8].filled(32_u64, 0_u8)
    put_u32!(mut ia, 0, VK_STYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO)
    put_u32!(mut ia, 20, 3_u32) # VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST

    mut vp = Array[UInt8].filled(48_u64, 0_u8)
    put_u32!(mut vp, 0, VK_STYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO)
    put_u32!(mut vp, 20, 1_u32) # viewportCount
    put_u32!(mut vp, 32, 1_u32) # scissorCount

    mut rast = Array[UInt8].filled(64_u64, 0_u8)
    put_u32!(mut rast, 0, VK_STYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO)
    put_u32!(mut rast, 56, 0x3F80_0000_u32) # lineWidth = 1.0f

    mut ms = Array[UInt8].filled(48_u64, 0_u8)
    put_u32!(mut ms, 0, VK_STYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO)
    put_u32!(mut ms, 20, 1_u32) # rasterizationSamples = 1

    mut cb_att = Array[UInt8].filled(32_u64, 0_u8)
    put_u32!(mut cb_att, 28, 0xF_u32) # RGBA write mask

    mut cb_st = Array[UInt8].filled(56_u64, 0_u8)
    put_u32!(mut cb_st, 0, VK_STYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO)
    put_u32!(mut cb_st, 28, 1_u32)
    put_u64!(mut cb_st, 32, ffi.ptr_to_u64(cb_att.as_ptr))

    mut dyn_arr = Array[UInt8].filled(8_u64, 0_u8)
    put_u32!(mut dyn_arr, 0, 0_u32) # VK_DYNAMIC_STATE_VIEWPORT
    put_u32!(mut dyn_arr, 4, 1_u32) # VK_DYNAMIC_STATE_SCISSOR

    mut dyn_st = Array[UInt8].filled(32_u64, 0_u8)
    put_u32!(mut dyn_st, 0, VK_STYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO)
    put_u32!(mut dyn_st, 20, 2_u32)
    put_u64!(mut dyn_st, 24, ffi.ptr_to_u64(dyn_arr.as_ptr))

    mut ci = Array[UInt8].filled(144_u64, 0_u8)
    put_u32!(mut ci, 0, VK_STYPE_GRAPHICS_PIPELINE_CREATE_INFO)
    put_u32!(mut ci, 20, 2_u32) # stageCount
    put_u64!(mut ci, 24, ffi.ptr_to_u64(stages.as_ptr))
    put_u64!(mut ci, 32, ffi.ptr_to_u64(vtx.as_ptr))
    put_u64!(mut ci, 40, ffi.ptr_to_u64(ia.as_ptr))
    put_u64!(mut ci, 56, ffi.ptr_to_u64(vp.as_ptr))
    put_u64!(mut ci, 64, ffi.ptr_to_u64(rast.as_ptr))
    put_u64!(mut ci, 72, ffi.ptr_to_u64(ms.as_ptr))
    put_u64!(mut ci, 88, ffi.ptr_to_u64(cb_st.as_ptr))
    put_u64!(mut ci, 96, ffi.ptr_to_u64(dyn_st.as_ptr))
    put_u64!(mut ci, 104, layout)
    put_u64!(mut ci, 112, render_pass)
    put_i32!(mut ci, 136, -1_i32) # basePipelineIndex = -1

    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating real VkPipeline (graphics) via vkCreateGraphicsPipelines") do
      vkexec.create_graphics_pipelines(dev_ptr, 0_u64, 1_u32, ci.as_ptr, Ffi.null, out.as_mut_ptr)
    end
    if rc == VK_SUCCESS
      Ok(endian.read_le_u64(out.as_bytes, 0_u64))
    else
      Err(rc)
    end
  end

  pub def destroy_pipeline!(pipe: UInt64)
    return if !@alive || pipe == 0_u64
    trusted(reason: "destroying live VkPipeline handle") do
      vkexec.destroy_pipeline(dev_ptr, pipe, Ffi.null)
    end
  end

  # ---- Render Passes & Framebuffers ----

  pub def create_color_render_pass!(vk_format: UInt32, final_layout: UInt32) -> Result[UInt64, Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    # VkAttachmentDescription (36B)
    mut att = Array[UInt8].filled(36_u64, 0_u8)
    put_u32!(mut att, 4, vk_format)
    put_u32!(mut att, 8, 1_u32)  # samples = 1
    put_u32!(mut att, 12, 1_u32) # loadOp = CLEAR
    put_u32!(mut att, 16, 0_u32) # storeOp = STORE
    put_u32!(mut att, 20, 2_u32) # stencilLoadOp = DONT_CARE
    put_u32!(mut att, 24, 1_u32) # stencilStoreOp = DONT_CARE
    put_u32!(mut att, 28, VK_IMAGE_LAYOUT_UNDEFINED)
    put_u32!(mut att, 32, final_layout)

    # VkAttachmentReference (8B)
    mut aref = Array[UInt8].filled(8_u64, 0_u8)
    put_u32!(mut aref, 0, 0_u32)
    put_u32!(mut aref, 4, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)

    # VkSubpassDescription (72B)
    mut sub = Array[UInt8].filled(72_u64, 0_u8)
    put_u32!(mut sub, 4, VK_PIPELINE_BIND_POINT_GRAPHICS)
    put_u32!(mut sub, 24, 1_u32) # colorAttachmentCount
    put_u64!(mut sub, 32, ffi.ptr_to_u64(aref.as_ptr))

    # VkRenderPassCreateInfo (64B)
    mut ci = Array[UInt8].filled(64_u64, 0_u8)
    put_u32!(mut ci, 0, VK_STYPE_RENDER_PASS_CREATE_INFO)
    put_u32!(mut ci, 20, 1_u32)
    put_u64!(mut ci, 24, ffi.ptr_to_u64(att.as_ptr))
    put_u32!(mut ci, 32, 1_u32)
    put_u64!(mut ci, 40, ffi.ptr_to_u64(sub.as_ptr))

    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating VkRenderPass via vkCreateRenderPass") do
      vkexec.create_render_pass(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr)
    end
    if rc == VK_SUCCESS
      Ok(endian.read_le_u64(out.as_bytes, 0_u64))
    else
      Err(rc)
    end
  end

  pub def destroy_render_pass!(rp: UInt64)
    return if !@alive || rp == 0_u64
    trusted(reason: "destroying live VkRenderPass handle") do
      vkexec.destroy_render_pass(dev_ptr, rp, Ffi.null)
    end
  end

  pub def create_framebuffer!(render_pass: UInt64, attachment_view: UInt64, width: UInt32, height: UInt32) -> Result[UInt64, Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    return Err(VK_ERROR_UNKNOWN) if !vk_image_extent_valid?(width, height, 1_u32)
    mut av = Array[UInt8].filled(8_u64, 0_u8)
    put_u64!(mut av, 0, attachment_view)
    mut ci = Array[UInt8].filled(64_u64, 0_u8)
    put_u32!(mut ci, 0, VK_STYPE_FRAMEBUFFER_CREATE_INFO)
    put_u64!(mut ci, 24, render_pass)
    put_u32!(mut ci, 32, 1_u32)
    put_u64!(mut ci, 40, ffi.ptr_to_u64(av.as_ptr))
    put_u32!(mut ci, 48, width)
    put_u32!(mut ci, 52, height)
    put_u32!(mut ci, 56, 1_u32)
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating VkFramebuffer via vkCreateFramebuffer") do
      vkexec.create_framebuffer(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr)
    end
    if rc == VK_SUCCESS
      Ok(endian.read_le_u64(out.as_bytes, 0_u64))
    else
      Err(rc)
    end
  end

  pub def destroy_framebuffer!(fb: UInt64)
    return if !@alive || fb == 0_u64
    trusted(reason: "destroying live VkFramebuffer handle") do
      vkexec.destroy_framebuffer(dev_ptr, fb, Ffi.null)
    end
  end

  # ---- Fences & Semaphores ----

  pub def create_fence!(signaled: Bool) -> Result[UInt64, Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    mut ci = Array[UInt8].filled(24_u64, 0_u8)
    put_u32!(mut ci, 0, VK_STYPE_FENCE_CREATE_INFO)
    if signaled then put_u32!(mut ci, 16, 1_u32) end
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating VkFence via vkCreateFence") do
      vkexec.create_fence(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr)
    end
    if rc == VK_SUCCESS
      Ok(endian.read_le_u64(out.as_bytes, 0_u64))
    else
      Err(rc)
    end
  end

  pub def destroy_fence!(fence: UInt64)
    return if !@alive || fence == 0_u64
    trusted(reason: "destroying live VkFence handle") do
      vkexec.destroy_fence(dev_ptr, fence, Ffi.null)
    end
  end

  pub def wait_for_fence!(fence: UInt64, timeout_ns: UInt64) -> Int32
    return VK_ERROR_DEVICE_LOST if !@alive
    mut fbuf = Array[UInt8].filled(8_u64, 0_u8)
    put_u64!(mut fbuf, 0, fence)
    trusted(reason: "waiting on VkFence via vkWaitForFences") do
      vkexec.wait_for_fences(dev_ptr, 1_u32, fbuf.as_ptr, 1_u32, timeout_ns)
    end
  end

  pub def reset_fence!(fence: UInt64) -> Int32
    return VK_ERROR_DEVICE_LOST if !@alive
    mut fbuf = Array[UInt8].filled(8_u64, 0_u8)
    put_u64!(mut fbuf, 0, fence)
    trusted(reason: "resetting VkFence via vkResetFences") do
      vkexec.reset_fences(dev_ptr, 1_u32, fbuf.as_ptr)
    end
  end

  pub def get_fence_status(fence: UInt64) -> Int32
    return VK_ERROR_DEVICE_LOST if !@alive
    trusted(reason: "querying VkFence status via vkGetFenceStatus") do
      vkexec.get_fence_status(dev_ptr, fence)
    end
  end

  pub def create_semaphore! -> Result[UInt64, Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    mut ci = Array[UInt8].filled(24_u64, 0_u8)
    put_u32!(mut ci, 0, VK_STYPE_SEMAPHORE_CREATE_INFO)
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating VkSemaphore via vkCreateSemaphore") do
      vkexec.create_semaphore(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr)
    end
    if rc == VK_SUCCESS
      Ok(endian.read_le_u64(out.as_bytes, 0_u64))
    else
      Err(rc)
    end
  end

  pub def destroy_semaphore!(sem: UInt64)
    return if !@alive || sem == 0_u64
    trusted(reason: "destroying live VkSemaphore handle") do
      vkexec.destroy_semaphore(dev_ptr, sem, Ffi.null)
    end
  end

  # ---- Timestamp Query Pools (Gated Strictly on `GRAPHICS | COMPUTE` per `helios-ops`) ----

  pub def create_timestamp_query_pool!(query_count: UInt32) -> Result[UInt64, Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    return Err(VK_ERROR_EXTENSION_NOT_PRESENT) if !supports_timestamps?
    return Err(VK_ERROR_UNKNOWN) if query_count == 0_u32 || query_count > 4096_u32
    mut ci = Array[UInt8].filled(32_u64, 0_u8)
    put_u32!(mut ci, 0, VK_STYPE_QUERY_POOL_CREATE_INFO)
    put_u32!(mut ci, 20, VK_QUERY_TYPE_TIMESTAMP)
    put_u32!(mut ci, 24, query_count)
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "creating timestamp VkQueryPool on GRAPHICS|COMPUTE queue") do
      vkexec.create_query_pool(dev_ptr, ci.as_ptr, Ffi.null, out.as_mut_ptr)
    end
    if rc == VK_SUCCESS
      Ok(endian.read_le_u64(out.as_bytes, 0_u64))
    else
      Err(rc)
    end
  end

  pub def destroy_query_pool!(qp: UInt64)
    return if !@alive || qp == 0_u64
    trusted(reason: "destroying live VkQueryPool handle") do
      vkexec.destroy_query_pool(dev_ptr, qp, Ffi.null)
    end
  end

  pub def read_timestamp_u64!(qp: UInt64, query_index: UInt32) -> Result[UInt64, Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    return Err(VK_ERROR_EXTENSION_NOT_PRESENT) if !supports_timestamps?
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    # VK_QUERY_RESULT_64_BIT (1) | VK_QUERY_RESULT_WAIT_BIT (2) = 3
    rc = trusted(reason: "reading 64-bit GPU timestamp via vkGetQueryPoolResults") do
      vkexec.get_query_pool_results(dev_ptr, qp, query_index, 1_u32, 8_u64, out.as_mut_ptr, 8_u64, 3_u32)
    end
    if rc == VK_SUCCESS
      Ok(endian.read_le_u64(out.as_bytes, 0_u64))
    else
      Err(rc)
    end
  end

  # ---- Real Command Buffer Alloc / Submit / Free ----

  def alloc_one_cmd_buffer! -> Result[UInt64, Int32]
    mut ai = Array[UInt8].filled(32_u64, 0_u8)
    put_u32!(mut ai, 0, VK_STYPE_COMMAND_BUFFER_ALLOCATE_INFO)
    put_u64!(mut ai, 16, @cmd_pool)
    put_u32!(mut ai, 24, 0_u32) # PRIMARY
    put_u32!(mut ai, 28, 1_u32)
    mut out = Array[UInt8].filled(8_u64, 0_u8)
    rc = trusted(reason: "allocating primary VkCommandBuffer from device pool") do
      vkexec.alloc_cmd_buffers(dev_ptr, ai.as_ptr, out.as_mut_ptr)
    end
    if rc == VK_SUCCESS
      Ok(endian.read_le_u64(out.as_bytes, 0_u64))
    else
      Err(rc)
    end
  end

  def free_one_cmd_buffer!(cb_u64: UInt64)
    return if cb_u64 == 0_u64
    mut cbuf = Array[UInt8].filled(8_u64, 0_u8)
    put_u64!(mut cbuf, 0, cb_u64)
    trusted(reason: "freeing temporary VkCommandBuffer back to pool") do
      vkexec.free_cmd_buffers(dev_ptr, @cmd_pool, 1_u32, cbuf.as_ptr)
    end
  end

  # ---- Reusable 16-Slot (VkCommandBuffer, VkFence) Ring & Async Batched Submission ----

  pub def retire_completed_submits! -> UInt64
    return 0_u64 if !@alive
    mut retired: UInt64 = 0_u64
    for i in 0...16
      if @submit_in_flight[i] && @submit_fences[i] != 0_u64
        if get_fence_status(@submit_fences[i]) == VK_SUCCESS
          @submit_in_flight[i] = false
          retired += 1_u64
        end
      end
    end
    retired
  end

  def acquire_submit_slot! -> Result[UInt64, Int32]
    slot = @submit_cursor & 15_u64
    @submit_cursor = vk_submit_ring_next(slot)
    si = slot.to_int
    if @submit_cbs[si] == 0_u64
      cb_h = match alloc_one_cmd_buffer!
        when Ok(c)  then c
        when Err(e) then return Err(e)
      end
      fen_h = match create_fence!(false)
        when Ok(f)  then f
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
      rc_w = wait_for_fence!(@submit_fences[si], 10000000000_u64)
      return Err(rc_w) if rc_w != VK_SUCCESS
      @submit_in_flight[si] = false
    end
    rc_rf = reset_fence!(@submit_fences[si])
    return Err(rc_rf) if rc_rf != VK_SUCCESS
    rc_rcb = trusted(reason: "resetting reusable VkCommandBuffer from submit ring") do
      vkexec.reset_cmd_buffer(u64_to_raw(@submit_cbs[si]), 0_u32)
    end
    return Err(rc_rcb) if rc_rcb != VK_SUCCESS
    Ok(slot)
  end

  def submit_cbs_raw!(cbs: Array[UInt64], fence: UInt64) -> Int32
    cnt = cbs.size.to_u32
    if cnt == 0_u32
      if fence == 0_u64 then return VK_SUCCESS end
      if @api_version >= gpu.VK_API_VERSION_1_3
        return trusted(reason: "queue-order 0-CB sentinel vkQueueSubmit2 for async ring retirement") do
          vkexec.queue_submit2(queue_ptr, 0_u32, Ffi.null, fence)
        end
      else
        return trusted(reason: "queue-order 0-CB sentinel vkQueueSubmit for async ring retirement") do
          vkexec.queue_submit(queue_ptr, 0_u32, Ffi.null, fence)
        end
      end
    end
    if @api_version >= gpu.VK_API_VERSION_1_3
      mut cbsis = Array[UInt8].filled(cnt.to_u64 * 32_u64, 0_u8)
      for i in 0_u32...cnt
        off = i.to_int * 32
        put_u32!(mut cbsis, off, VK_STYPE_COMMAND_BUFFER_SUBMIT_INFO)
        put_u64!(mut cbsis, off + 16, cbs[i.to_u64])
      end
      mut si2 = Array[UInt8].filled(64_u64, 0_u8)
      put_u32!(mut si2, 0, VK_STYPE_SUBMIT_INFO_2)
      put_u32!(mut si2, 32, cnt)
      put_u64!(mut si2, 40, ffi.ptr_to_u64(cbsis.as_ptr))
      trusted(reason: "submitting batched VkCommandBuffers via Vulkan 1.3 vkQueueSubmit2") do
        vkexec.queue_submit2(queue_ptr, 1_u32, si2.as_ptr, fence)
      end
    else
      mut cbuf = Array[UInt8].filled(cnt.to_u64 * 8_u64, 0_u8)
      for i in 0_u32...cnt
        put_u64!(mut cbuf, i.to_int * 8, cbs[i.to_u64])
      end
      mut si = Array[UInt8].filled(72_u64, 0_u8)
      put_u32!(mut si, 0, VK_STYPE_SUBMIT_INFO)
      put_u32!(mut si, 40, cnt)
      put_u64!(mut si, 48, ffi.ptr_to_u64(cbuf.as_ptr))
      trusted(reason: "submitting batched VkCommandBuffers via vkQueueSubmit") do
        vkexec.queue_submit(queue_ptr, 1_u32, si.as_ptr, fence)
      end
    end
  end

  def submit_and_wait!(cb_u64: UInt64, fence: UInt64) -> Int32
    mut cbs = Array[UInt64].with_capacity(1_u64)
    cbs.push!(cb_u64)
    rc_s = submit_cbs_raw!(cbs, fence)
    return rc_s if rc_s != VK_SUCCESS
    if fence != 0_u64
      wait_for_fence!(fence, 10000000000_u64) # 10s timeout
    else
      queue_wait_idle!
    end
  end

  # ---- Real HCMD Command-Stream Replay Engine ----
  # Decodes an HCMD binary command stream (`helios_proto.cmd_stream.CmdStreamReader`),
  # translates every guest `HeliosHandle` through O(1) `VkReplayTable`, and records genuine
  # Vulkan commands into `cb_ptr`.
  def record_hcmd_into_cb!(cb_ptr: RawPtr, hcmd_bytes: Bytes, table: VkReplayTable) -> HcmdReplayStats
    mut sr = match cmd_stream.CmdStreamReader.from_bytes(hcmd_bytes)
      when Ok(r)  then r
      when Err(_) then return HcmdReplayStats.new(vk_result: VK_ERROR_UNKNOWN, records_replayed: 0_u64, dispatches_executed: 0_u64, draws_executed: 0_u64, copies_executed: 0_u64, clears_executed: 0_u64)
    end

    mut bi = Array[UInt8].filled(32_u64, 0_u8)
    put_u32!(mut bi, 0, VK_STYPE_COMMAND_BUFFER_BEGIN_INFO)
    put_u32!(mut bi, 16, 1_u32) # ONE_TIME_SUBMIT_BIT
    rc_beg = trusted(reason: "beginning primary VkCommandBuffer for HCMD replay") do
      vkexec.begin_cmd_buffer(cb_ptr, bi.as_ptr)
    end
    if rc_beg != VK_SUCCESS
      return HcmdReplayStats.new(vk_result: rc_beg, records_replayed: 0_u64, dispatches_executed: 0_u64, draws_executed: 0_u64, copies_executed: 0_u64, clears_executed: 0_u64)
    end

    mut recs: UInt64 = 0_u64
    mut dispatches: UInt64 = 0_u64
    mut draws: UInt64 = 0_u64
    mut copies: UInt64 = 0_u64
    mut clears: UInt64 = 0_u64
    mut err_rc: Int32 = VK_SUCCESS

    while recs < MAX_HCMD_REPLAY_RECORDS
      match sr.next_record!
        when Err(_)
          err_rc = VK_ERROR_UNKNOWN
          break
        when Ok(opt)
          match opt
            when None then break
            when Some(rec)
              recs += 1_u64
              opc = rec.header.opcode
              p = rec.payload

              if opc == cmd_stream.CMD_OP_BIND_PIPELINE
                match cmd_stream.CmdBindPipelineArgs.from_le_bytes(p)
                  when Ok(args)
                    host_p = lookup_vk_handle(table.pipelines, args.pipeline.raw)
                    if host_p != 0_u64
                      trusted(reason: "recording vkCmdBindPipeline onto live VkCommandBuffer") do
                        vkexec.cmd_bind_pipeline(cb_ptr, args.bind_point, host_p)
                      end
                    end
                  when Err(_) then err_rc = VK_ERROR_UNKNOWN
                end

              elsif opc == cmd_stream.CMD_OP_BIND_DESCRIPTOR_SETS
                # Layout: u32 bind_point, u32 first_set, u64 layout_h, u32 set_count, u32 pad, u64[set_count] sets
                if p.size >= 24_u64
                  bp = endian.read_le_u32(p, 0_u64)
                  first_set = endian.read_le_u32(p, 4_u64)
                  guest_pl = endian.read_le_u64(p, 8_u64)
                  set_cnt = endian.read_le_u32(p, 16_u64)
                  host_pl = lookup_vk_handle(table.pipeline_layouts, guest_pl)
                  if host_pl != 0_u64 && set_cnt > 0_u32 && set_cnt <= 16_u32 && p.size >= 24_u64 + set_cnt.to_u64 * 8_u64
                    mut hs_buf = Array[UInt8].filled(set_cnt.to_u64 * 8_u64, 0_u8)
                    mut all_ok = true
                    for si in 0_u32...set_cnt
                      gs = endian.read_le_u64(p, 24_u64 + si.to_u64 * 8_u64)
                      hs = lookup_vk_handle(table.desc_sets, gs)
                      if hs == 0_u64 then all_ok = false end
                      put_u64!(mut hs_buf, si.to_int * 8, hs)
                    end
                    if all_ok
                      trusted(reason: "recording vkCmdBindDescriptorSets onto live VkCommandBuffer") do
                        vkexec.cmd_bind_desc_sets(cb_ptr, bp, host_pl, first_set, set_cnt, hs_buf.as_ptr, 0_u32, Ffi.null)
                      end
                    end
                  end
                end

              elsif opc == cmd_stream.CMD_OP_PUSH_CONSTANTS
                # Layout: u64 layout_h, u32 stage_flags, u32 offset, u32 size, u32 pad, bytes[size]
                if p.size >= 24_u64
                  guest_pl = endian.read_le_u64(p, 0_u64)
                  stages = endian.read_le_u32(p, 8_u64)
                  poff = endian.read_le_u32(p, 12_u64)
                  psize = endian.read_le_u32(p, 16_u64)
                  host_pl = lookup_vk_handle(table.pipeline_layouts, guest_pl)
                  if host_pl != 0_u64 && psize > 0_u32 && p.size >= 24_u64 + psize.to_u64
                    mut pc_data = Array[UInt8].with_capacity(psize.to_u64)
                    for pi in 0_u64...psize.to_u64
                      pc_data.push!(p[24_u64 + pi])
                    end
                    trusted(reason: "recording vkCmdPushConstants onto live VkCommandBuffer") do
                      vkexec.cmd_push_constants(cb_ptr, host_pl, stages, poff, psize, pc_data.as_ptr)
                    end
                  end
                end

              elsif opc == cmd_stream.CMD_OP_DISPATCH
                match cmd_stream.CmdDispatchArgs.from_le_bytes(p)
                  when Ok(args)
                    if vk_dispatch_groups_valid?(args.group_count_x, args.group_count_y, args.group_count_z)
                      trusted(reason: "recording vkCmdDispatch onto live VkCommandBuffer") do
                        vkexec.cmd_dispatch(cb_ptr, args.group_count_x, args.group_count_y, args.group_count_z)
                      end
                      dispatches += 1_u64
                    else
                      err_rc = VK_ERROR_UNKNOWN
                    end
                  when Err(_) then err_rc = VK_ERROR_UNKNOWN
                end

              elsif opc == cmd_stream.CMD_OP_DRAW
                match cmd_stream.CmdDrawArgs.from_le_bytes(p)
                  when Ok(args)
                    trusted(reason: "recording vkCmdDraw onto live VkCommandBuffer") do
                      vkexec.cmd_draw(cb_ptr, args.vertex_count, args.instance_count, args.first_vertex, args.first_instance)
                    end
                    draws += 1_u64
                  when Err(_) then err_rc = VK_ERROR_UNKNOWN
                end

              elsif opc == cmd_stream.CMD_OP_DRAW_INDEXED
                match cmd_stream.CmdDrawIndexedArgs.from_le_bytes(p)
                  when Ok(args)
                    trusted(reason: "recording vkCmdDrawIndexed onto live VkCommandBuffer") do
                      vkexec.cmd_draw_indexed(cb_ptr, args.index_count, args.instance_count, args.first_index, args.vertex_offset, args.first_instance)
                    end
                    draws += 1_u64
                  when Err(_) then err_rc = VK_ERROR_UNKNOWN
                end

              elsif opc == cmd_stream.CMD_OP_COPY_BUFFER2
                # Supports both 48B ICD layout (src, dst, region_count, pad, src_off, dst_off, size)
                # and 40B compact layout (src, dst, src_off, dst_off, size)
                if p.size >= 48_u64
                  h_src = lookup_vk_handle(table.buffers, endian.read_le_u64(p, 0_u64))
                  h_dst = lookup_vk_handle(table.buffers, endian.read_le_u64(p, 8_u64))
                  s_off = endian.read_le_u64(p, 24_u64)
                  d_off = endian.read_le_u64(p, 32_u64)
                  c_sz  = endian.read_le_u64(p, 40_u64)
                  if h_src != 0_u64 && h_dst != 0_u64 && c_sz > 0_u64
                    mut reg = Array[UInt8].filled(24_u64, 0_u8)
                    put_u64!(mut reg, 0, s_off)
                    put_u64!(mut reg, 8, d_off)
                    put_u64!(mut reg, 16, c_sz)
                    trusted(reason: "recording vkCmdCopyBuffer (48B ICD layout) onto live VkCommandBuffer") do
                      vkexec.cmd_copy_buffer(cb_ptr, h_src, h_dst, 1_u32, reg.as_ptr)
                    end
                    copies += 1_u64
                  end
                elsif p.size >= 40_u64
                  h_src = lookup_vk_handle(table.buffers, endian.read_le_u64(p, 0_u64))
                  h_dst = lookup_vk_handle(table.buffers, endian.read_le_u64(p, 8_u64))
                  s_off = endian.read_le_u64(p, 16_u64)
                  d_off = endian.read_le_u64(p, 24_u64)
                  c_sz  = endian.read_le_u64(p, 32_u64)
                  if h_src != 0_u64 && h_dst != 0_u64 && c_sz > 0_u64
                    mut reg = Array[UInt8].filled(24_u64, 0_u8)
                    put_u64!(mut reg, 0, s_off)
                    put_u64!(mut reg, 8, d_off)
                    put_u64!(mut reg, 16, c_sz)
                    trusted(reason: "recording vkCmdCopyBuffer onto live VkCommandBuffer") do
                      vkexec.cmd_copy_buffer(cb_ptr, h_src, h_dst, 1_u32, reg.as_ptr)
                    end
                    copies += 1_u64
                  end
                end

              elsif opc == cmd_stream.CMD_OP_FILL_BUFFER
                # Layout: u64 dst_buf, u64 dst_off, u64 size, u32 data, u32 pad
                if p.size >= 28_u64
                  h_dst = lookup_vk_handle(table.buffers, endian.read_le_u64(p, 0_u64))
                  d_off = endian.read_le_u64(p, 8_u64)
                  f_sz  = endian.read_le_u64(p, 16_u64)
                  f_val = endian.read_le_u32(p, 24_u64)
                  if h_dst != 0_u64 && f_sz > 0_u64
                    trusted(reason: "recording vkCmdFillBuffer onto live VkCommandBuffer") do
                      vkexec.cmd_fill_buffer(cb_ptr, h_dst, d_off, f_sz, f_val)
                    end
                    clears += 1_u64
                  end
                end

              elsif opc == cmd_stream.CMD_OP_CLEAR_COLOR_IMAGE
                # Layout: u64 img_h, u32 layout, u32 r_bits, u32 g_bits, u32 b_bits, u32 a_bits, u32 aspect
                if p.size >= 32_u64
                  h_img = lookup_vk_handle(table.images, endian.read_le_u64(p, 0_u64))
                  lay   = endian.read_le_u32(p, 8_u64)
                  rb    = endian.read_le_u32(p, 12_u64)
                  gb    = endian.read_le_u32(p, 16_u64)
                  bb    = endian.read_le_u32(p, 20_u64)
                  ab    = endian.read_le_u32(p, 24_u64)
                  asp   = endian.read_le_u32(p, 28_u64)
                  if h_img != 0_u64
                    mut col = Array[UInt8].filled(16_u64, 0_u8)
                    put_u32!(mut col, 0, rb)
                    put_u32!(mut col, 4, gb)
                    put_u32!(mut col, 8, bb)
                    put_u32!(mut col, 12, ab)
                    mut rng = Array[UInt8].filled(20_u64, 0_u8)
                    put_u32!(mut rng, 0, if asp == 0_u32 then VK_IMAGE_ASPECT_COLOR_BIT else asp end)
                    put_u32!(mut rng, 8, 1_u32)  # levelCount
                    put_u32!(mut rng, 16, 1_u32) # layerCount
                    trusted(reason: "recording vkCmdClearColorImage onto live VkCommandBuffer") do
                      vkexec.cmd_clear_color_image(cb_ptr, h_img, lay, col.as_ptr, 1_u32, rng.as_ptr)
                    end
                    clears += 1_u64
                  end
                end

              elsif opc == cmd_stream.CMD_OP_PIPELINE_BARRIER2
                # Layout: u32 src_stage, u32 dst_stage, u32 src_access, u32 dst_access,
                #         optional image barrier: u64 img_h, u32 old_layout, u32 new_layout
                if p.size >= 16_u64
                  src_st = vk_stage_mask_nonzero(endian.read_le_u32(p, 0_u64))
                  dst_st = vk_stage_mask_nonzero(endian.read_le_u32(p, 4_u64))
                  src_ac = endian.read_le_u32(p, 8_u64)
                  dst_ac = endian.read_le_u32(p, 12_u64)
                  if p.size >= 32_u64
                    h_img = lookup_vk_handle(table.images, endian.read_le_u64(p, 16_u64))
                    old_l = endian.read_le_u32(p, 24_u64)
                    new_l = endian.read_le_u32(p, 28_u64)
                    if h_img != 0_u64
                      mut ib = Array[UInt8].filled(72_u64, 0_u8)
                      put_u32!(mut ib, 0, VK_STYPE_IMAGE_MEMORY_BARRIER)
                      put_u32!(mut ib, 16, src_ac)
                      put_u32!(mut ib, 20, dst_ac)
                      put_u32!(mut ib, 24, old_l)
                      put_u32!(mut ib, 28, new_l)
                      put_u32!(mut ib, 32, VK_QUEUE_FAMILY_IGNORED)
                      put_u32!(mut ib, 36, VK_QUEUE_FAMILY_IGNORED)
                      put_u64!(mut ib, 40, h_img)
                      put_u32!(mut ib, 48, VK_IMAGE_ASPECT_COLOR_BIT)
                      put_u32!(mut ib, 56, 1_u32)
                      put_u32!(mut ib, 64, 1_u32)
                      trusted(reason: "recording image memory vkCmdPipelineBarrier") do
                        vkexec.cmd_pipeline_barrier(cb_ptr, src_st, dst_st, 0_u32, 0_u32, Ffi.null, 0_u32, Ffi.null, 1_u32, ib.as_ptr)
                      end
                    end
                  else
                    mut mb = Array[UInt8].filled(24_u64, 0_u8)
                    put_u32!(mut mb, 0, VK_STYPE_MEMORY_BARRIER)
                    put_u32!(mut mb, 16, src_ac)
                    put_u32!(mut mb, 20, dst_ac)
                    trusted(reason: "recording global memory vkCmdPipelineBarrier") do
                      vkexec.cmd_pipeline_barrier(cb_ptr, src_st, dst_st, 0_u32, 1_u32, mb.as_ptr, 0_u32, Ffi.null, 0_u32, Ffi.null)
                    end
                  end
                end

              elsif opc == cmd_stream.CMD_OP_BEGIN_RENDER_PASS2
                # Layout: u64 rp_h, u64 fb_h, u32 width, u32 height, u32 r_bits, u32 g_bits, u32 b_bits, u32 a_bits
                if p.size >= 40_u64
                  h_rp = lookup_vk_handle(table.render_passes, endian.read_le_u64(p, 0_u64))
                  h_fb = lookup_vk_handle(table.framebuffers, endian.read_le_u64(p, 8_u64))
                  rw = endian.read_le_u32(p, 16_u64)
                  rh = endian.read_le_u32(p, 20_u64)
                  if h_rp != 0_u64 && h_fb != 0_u64
                    mut cv = Array[UInt8].filled(16_u64, 0_u8)
                    put_u32!(mut cv, 0, endian.read_le_u32(p, 24_u64))
                    put_u32!(mut cv, 4, endian.read_le_u32(p, 28_u64))
                    put_u32!(mut cv, 8, endian.read_le_u32(p, 32_u64))
                    put_u32!(mut cv, 12, endian.read_le_u32(p, 36_u64))
                    mut rpbi = Array[UInt8].filled(64_u64, 0_u8)
                    put_u32!(mut rpbi, 0, VK_STYPE_RENDER_PASS_BEGIN_INFO)
                    put_u64!(mut rpbi, 16, h_rp)
                    put_u64!(mut rpbi, 24, h_fb)
                    put_u32!(mut rpbi, 40, rw)
                    put_u32!(mut rpbi, 44, rh)
                    put_u32!(mut rpbi, 48, 1_u32)
                    put_u64!(mut rpbi, 56, ffi.ptr_to_u64(cv.as_ptr))
                    trusted(reason: "recording vkCmdBeginRenderPass onto live VkCommandBuffer") do
                      vkexec.cmd_begin_render_pass(cb_ptr, rpbi.as_ptr, 0_u32)
                    end
                  end
                end

              elsif opc == cmd_stream.CMD_OP_END_RENDER_PASS2
                trusted(reason: "recording vkCmdEndRenderPass onto live VkCommandBuffer") do
                  vkexec.cmd_end_render_pass(cb_ptr)
                end

              elsif opc == cmd_stream.CMD_OP_COPY_BUFFER_TO_IMAGE2
                # Layout: u64 src_buf, u64 dst_img, u32 dst_layout, u32 width, u32 height, u32 aspect
                if p.size >= 32_u64
                  h_src = lookup_vk_handle(table.buffers, endian.read_le_u64(p, 0_u64))
                  h_img = lookup_vk_handle(table.images, endian.read_le_u64(p, 8_u64))
                  d_lay = endian.read_le_u32(p, 16_u64)
                  cw = endian.read_le_u32(p, 20_u64)
                  ch = endian.read_le_u32(p, 24_u64)
                  asp = endian.read_le_u32(p, 28_u64)
                  if h_src != 0_u64 && h_img != 0_u64 && vk_image_extent_valid?(cw, ch, 1_u32)
                    mut bic = Array[UInt8].filled(56_u64, 0_u8)
                    put_u32!(mut bic, 16, if asp == 0_u32 then VK_IMAGE_ASPECT_COLOR_BIT else asp end)
                    put_u32!(mut bic, 28, 1_u32)
                    put_u32!(mut bic, 44, cw)
                    put_u32!(mut bic, 48, ch)
                    put_u32!(mut bic, 52, 1_u32)
                    trusted(reason: "recording vkCmdCopyBufferToImage onto live VkCommandBuffer") do
                      vkexec.cmd_copy_buf_to_img(cb_ptr, h_src, h_img, d_lay, 1_u32, bic.as_ptr)
                    end
                    copies += 1_u64
                  end
                end

              elsif opc == cmd_stream.CMD_OP_COPY_IMAGE_TO_BUFFER2
                # Layout: u64 src_img, u64 dst_buf, u32 src_layout, u32 width, u32 height, u32 aspect
                if p.size >= 32_u64
                  h_img = lookup_vk_handle(table.images, endian.read_le_u64(p, 0_u64))
                  h_dst = lookup_vk_handle(table.buffers, endian.read_le_u64(p, 8_u64))
                  s_lay = endian.read_le_u32(p, 16_u64)
                  cw = endian.read_le_u32(p, 20_u64)
                  ch = endian.read_le_u32(p, 24_u64)
                  asp = endian.read_le_u32(p, 28_u64)
                  if h_img != 0_u64 && h_dst != 0_u64 && vk_image_extent_valid?(cw, ch, 1_u32)
                    mut bic = Array[UInt8].filled(56_u64, 0_u8)
                    put_u32!(mut bic, 16, if asp == 0_u32 then VK_IMAGE_ASPECT_COLOR_BIT else asp end)
                    put_u32!(mut bic, 28, 1_u32)
                    put_u32!(mut bic, 44, cw)
                    put_u32!(mut bic, 48, ch)
                    put_u32!(mut bic, 52, 1_u32)
                    trusted(reason: "recording vkCmdCopyImageToBuffer onto live VkCommandBuffer") do
                      vkexec.cmd_copy_img_to_buf(cb_ptr, h_img, s_lay, h_dst, 1_u32, bic.as_ptr)
                    end
                    copies += 1_u64
                  end
                end

              elsif opc == cmd_stream.CMD_OP_SET_VIEWPORT_WITH_COUNT
                # Layout: u32 count, u32 pad, VkViewport[count] (24B each)
                if p.size >= 32_u64
                  vcnt = endian.read_le_u32(p, 0_u64)
                  if vcnt > 0_u32 && vcnt <= 16_u32 && p.size >= 8_u64 + vcnt.to_u64 * 24_u64
                    mut vp_buf = Array[UInt8].with_capacity(vcnt.to_u64 * 24_u64)
                    for vi in 0_u64...vcnt.to_u64 * 24_u64
                      vp_buf.push!(p[8_u64 + vi])
                    end
                    trusted(reason: "recording vkCmdSetViewport onto live VkCommandBuffer") do
                      vkexec.cmd_set_viewport(cb_ptr, 0_u32, vcnt, vp_buf.as_ptr)
                    end
                  end
                end

              elsif opc == cmd_stream.CMD_OP_SET_SCISSOR_WITH_COUNT
                # Layout: u32 count, u32 pad, VkRect2D[count] (16B each)
                if p.size >= 24_u64
                  scnt = endian.read_le_u32(p, 0_u64)
                  if scnt > 0_u32 && scnt <= 16_u32 && p.size >= 8_u64 + scnt.to_u64 * 16_u64
                    mut sc_buf = Array[UInt8].with_capacity(scnt.to_u64 * 16_u64)
                    for sci in 0_u64...scnt.to_u64 * 16_u64
                      sc_buf.push!(p[8_u64 + sci])
                    end
                    trusted(reason: "recording vkCmdSetScissor onto live VkCommandBuffer") do
                      vkexec.cmd_set_scissor(cb_ptr, 0_u32, scnt, sc_buf.as_ptr)
                    end
                  end
                end

              elsif opc == cmd_stream.CMD_OP_RESET_QUERY_POOL
                # Strictly gated by `supports_timestamps?` (`GRAPHICS | COMPUTE` only per `helios-ops`)
                if supports_timestamps? && p.size >= 16_u64
                  h_qp = lookup_vk_handle(table.query_pools, endian.read_le_u64(p, 0_u64))
                  first_q = endian.read_le_u32(p, 8_u64)
                  cnt_q = endian.read_le_u32(p, 12_u64)
                  if h_qp != 0_u64 && cnt_q > 0_u32
                    trusted(reason: "recording vkCmdResetQueryPool on GRAPHICS|COMPUTE queue") do
                      vkexec.cmd_reset_query_pool(cb_ptr, h_qp, first_q, cnt_q)
                    end
                  end
                end

              elsif opc == cmd_stream.CMD_OP_WRITE_TIMESTAMP2
                # Strictly gated by `supports_timestamps?` (`GRAPHICS | COMPUTE` only per `helios-ops`)
                if supports_timestamps? && p.size >= 16_u64
                  h_qp = lookup_vk_handle(table.query_pools, endian.read_le_u64(p, 0_u64))
                  stage = vk_stage_mask_nonzero(endian.read_le_u32(p, 8_u64))
                  q_idx = endian.read_le_u32(p, 12_u64)
                  if h_qp != 0_u64
                    trusted(reason: "recording vkCmdWriteTimestamp on GRAPHICS|COMPUTE queue") do
                      vkexec.cmd_write_timestamp(cb_ptr, stage, h_qp, q_idx)
                    end
                  end
                end
              end
          end
      end
      break if err_rc != VK_SUCCESS
    end

    rc_end = trusted(reason: "ending primary VkCommandBuffer after HCMD replay") do
      vkexec.end_cmd_buffer(cb_ptr)
    end
    final_rc = if err_rc != VK_SUCCESS
      err_rc
    else
      rc_end
    end

    HcmdReplayStats.new(
      vk_result: final_rc,
      records_replayed: recs,
      dispatches_executed: dispatches,
      draws_executed: draws,
      copies_executed: copies,
      clears_executed: clears
    )
  end

  # Synchronous HCMD replay + GPU wait (used by legacy non-ICD mode and direct unit tests).
  pub def replay_hcmd_and_submit!(hcmd_bytes: Bytes, table: VkReplayTable) -> HcmdReplayStats
    replay_hcmd_and_submit_with_fence!(hcmd_bytes, table, 0_u64)
  end

  pub def replay_hcmd_and_submit_with_fence!(
    hcmd_bytes: Bytes,
    table: VkReplayTable,
    fence_vk_handle: UInt64
  ) -> HcmdReplayStats
    if !@alive
      return HcmdReplayStats.new(vk_result: VK_ERROR_DEVICE_LOST, records_replayed: 0_u64, dispatches_executed: 0_u64, draws_executed: 0_u64, copies_executed: 0_u64, clears_executed: 0_u64)
    end
    _ = retire_completed_submits!
    slot = match acquire_submit_slot!
      when Ok(s)  then s
      when Err(e) then return HcmdReplayStats.new(vk_result: e, records_replayed: 0_u64, dispatches_executed: 0_u64, draws_executed: 0_u64, copies_executed: 0_u64, clears_executed: 0_u64)
    end
    cb_u64 = @submit_cbs[slot.to_int]
    st = record_hcmd_into_cb!(u64_to_raw(cb_u64), hcmd_bytes, table)
    if st.vk_result != VK_SUCCESS
      return st
    end
    wait_fen = if fence_vk_handle != 0_u64 then fence_vk_handle else @submit_fences[slot.to_int] end
    rc_sub = submit_and_wait!(cb_u64, wait_fen)
    HcmdReplayStats.new(
      vk_result: rc_sub,
      records_replayed: st.records_replayed,
      dispatches_executed: st.dispatches_executed,
      draws_executed: st.draws_executed,
      copies_executed: st.copies_executed,
      clears_executed: st.clears_executed
    )
  end

  # True non-blocking batched async HCMD submission:
  # - Records ALL `streams` into reusable ring `VkCommandBuffer`s (zero alloc/free churn)
  # - Submits ALL CBs in a SINGLE `vkQueueSubmit2` call (zero mid-batch `vkQueueWaitIdle`!)
  # - Returns immediately without blocking on GPU completion; ring slots retire lazily via `vkGetFenceStatus`.
  pub def replay_hcmd_batch_async!(
    streams: Array[Bytes],
    table: VkReplayTable,
    guest_fence_vk: UInt64
  ) -> HcmdReplayStats
    if !@alive
      return HcmdReplayStats.new(vk_result: VK_ERROR_DEVICE_LOST, records_replayed: 0_u64, dispatches_executed: 0_u64, draws_executed: 0_u64, copies_executed: 0_u64, clears_executed: 0_u64)
    end
    _ = retire_completed_submits!
    total_streams = streams.size.to_u64
    if total_streams == 0_u64
      rc_e = if guest_fence_vk != 0_u64 then submit_cbs_raw!(Array[UInt64].new, guest_fence_vk) else VK_SUCCESS end
      return HcmdReplayStats.new(vk_result: rc_e, records_replayed: 0_u64, dispatches_executed: 0_u64, draws_executed: 0_u64, copies_executed: 0_u64, clears_executed: 0_u64)
    end

    mut recs: UInt64 = 0_u64
    mut dispatches: UInt64 = 0_u64
    mut draws: UInt64 = 0_u64
    mut copies: UInt64 = 0_u64
    mut clears: UInt64 = 0_u64

    # Chunk into batches <= 16 (ring capacity) so every CB in the batch stays live until its sentinel fence signals
    mut offset: UInt64 = 0_u64
    while offset < total_streams
      rem = total_streams - offset
      chunk_n = if rem > SUBMIT_RING_SIZE then SUBMIT_RING_SIZE else rem end
      is_last_chunk = (offset + chunk_n) == total_streams
      mut batch_cbs = Array[UInt64].with_capacity(chunk_n)
      mut batch_slots = Array[UInt64].with_capacity(chunk_n)
      for bi in 0_u64...chunk_n
        slot = match acquire_submit_slot!
          when Ok(s)  then s
          when Err(e) then return HcmdReplayStats.new(vk_result: e, records_replayed: recs, dispatches_executed: dispatches, draws_executed: draws, copies_executed: copies, clears_executed: clears)
        end
        cb_u64 = @submit_cbs[slot.to_int]
        st = record_hcmd_into_cb!(u64_to_raw(cb_u64), streams[offset + bi], table)
        if st.vk_result != VK_SUCCESS
          return HcmdReplayStats.new(vk_result: st.vk_result, records_replayed: recs, dispatches_executed: dispatches, draws_executed: draws, copies_executed: copies, clears_executed: clears)
        end
        recs += st.records_replayed
        dispatches += st.dispatches_executed
        draws += st.draws_executed
        copies += st.copies_executed
        clears += st.clears_executed
        batch_cbs.push!(cb_u64)
        batch_slots.push!(slot)
      end

      last_slot = batch_slots[batch_slots.size.to_u64 - 1_u64].to_int
      ring_fence = @submit_fences[last_slot]
      rc_sub = if is_last_chunk && guest_fence_vk != 0_u64
        r1 = submit_cbs_raw!(batch_cbs, guest_fence_vk)
        if r1 == VK_SUCCESS
          # Queue-order 0-CB sentinel fence keeps ring retirement 100% decoupled from guest vkResetFences/vkDestroyFence
          submit_cbs_raw!(Array[UInt64].new, ring_fence)
        else
          r1
        end
      else
        submit_cbs_raw!(batch_cbs, ring_fence)
      end
      if rc_sub != VK_SUCCESS
        return HcmdReplayStats.new(vk_result: rc_sub, records_replayed: recs, dispatches_executed: dispatches, draws_executed: draws, copies_executed: copies, clears_executed: clears)
      end
      # Mark the sentinel slot in-flight; all earlier slots in this batch complete strictly before `ring_fence`
      for si in 0_u64...batch_slots.size.to_u64
        s_idx = batch_slots[si].to_int
        @submit_in_flight[s_idx] = (s_idx == last_slot)
      end
      offset += chunk_n
    end

    HcmdReplayStats.new(
      vk_result: VK_SUCCESS,
      records_replayed: recs,
      dispatches_executed: dispatches,
      draws_executed: draws,
      copies_executed: copies,
      clears_executed: clears
    )
  end

  # ---- Zero-Copy HPRS Linear VRAM Export (`VK_KHR_external_memory_fd` OPAQUE_FD) ----
  # Allocates a `DEVICE_LOCAL` linear `VkBuffer` + exportable `VkDeviceMemory` and exports
  # its `OPAQUE_FD` via `vkGetMemoryFdKHR` so `infinigpu-host` imports it once via
  # `cuImportExternalMemory` -> `nvEncRegisterResource(CUDADEVICEPTR)` (0 PCIe readback!).
  pub def create_exported_linear_surface!(width: UInt32, height: UInt32, bpp: UInt32) -> Result[ExportedLinearSurface, Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    return Err(VK_ERROR_EXTENSION_NOT_PRESENT) if !supports_external_memory_fd?
    return Err(VK_ERROR_UNKNOWN) if !vk_image_extent_valid?(width, height, 1_u32) || bpp < 1_u32 || bpp > 16_u32
    byte_len = vk_readback_buffer_bytes(width, height, bpp)
    stride = width * bpp

    # VkExternalMemoryBufferCreateInfo (24B) chained onto VkBufferCreateInfo (56B)
    mut ext_bi = Array[UInt8].filled(24_u64, 0_u8)
    put_u32!(mut ext_bi, 0, VK_STYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO)
    put_u32!(mut ext_bi, 16, VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT)
    mut ci = Array[UInt8].filled(56_u64, 0_u8)
    put_u32!(mut ci, 0, VK_STYPE_BUFFER_CREATE_INFO)
    put_u64!(mut ci, 8, ffi.ptr_to_u64(ext_bi.as_ptr))
    put_u64!(mut ci, 24, byte_len)
    put_u32!(mut ci, 32, VK_BUFFER_USAGE_TRANSFER_DST | VK_BUFFER_USAGE_TRANSFER_SRC)
    mut buf_out = Array[UInt8].filled(8_u64, 0_u8)
    rc_b = trusted(reason: "creating exportable linear VkBuffer for HPRS zero-copy NVENC") do
      vkexec.create_buffer(dev_ptr, ci.as_ptr, Ffi.null, buf_out.as_mut_ptr)
    end
    return Err(rc_b) if rc_b != VK_SUCCESS
    buf_h = endian.read_le_u64(buf_out.as_bytes, 0_u64)

    reqs = get_buffer_mem_reqs(buf_h)
    mt_idx = match find_memory_type_index(reqs.memory_type_bits, VK_MEM_PROP_DEVICE_LOCAL)
      when Some(i) then i
      when None
        match find_memory_type_index(reqs.memory_type_bits, 0_u32)
          when Some(j) then j
          when None
            destroy_buffer!(buf_h)
            return Err(VK_ERROR_OUT_OF_DEVICE_MEMORY)
        end
    end

    # VkExportMemoryAllocateInfo (24B) chained onto VkMemoryAllocateInfo (32B)
    mut exp_ai = Array[UInt8].filled(24_u64, 0_u8)
    put_u32!(mut exp_ai, 0, VK_STYPE_EXPORT_MEMORY_ALLOCATE_INFO)
    put_u32!(mut exp_ai, 16, VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT)
    mut ai = Array[UInt8].filled(32_u64, 0_u8)
    put_u32!(mut ai, 0, VK_STYPE_MEMORY_ALLOCATE_INFO)
    put_u64!(mut ai, 8, ffi.ptr_to_u64(exp_ai.as_ptr))
    put_u64!(mut ai, 16, reqs.size)
    put_u32!(mut ai, 24, mt_idx)
    mut mem_out = Array[UInt8].filled(8_u64, 0_u8)
    rc_m = trusted(reason: "allocating exportable DEVICE_LOCAL VkDeviceMemory (OPAQUE_FD)") do
      vkexec.allocate_memory(dev_ptr, ai.as_ptr, Ffi.null, mem_out.as_mut_ptr)
    end
    if rc_m != VK_SUCCESS
      destroy_buffer!(buf_h)
      return Err(rc_m)
    end
    mem_h = endian.read_le_u64(mem_out.as_bytes, 0_u64)

    rc_bind = bind_buffer_memory!(buf_h, mem_h, 0_u64)
    if rc_bind != VK_SUCCESS
      free_memory!(mem_h)
      destroy_buffer!(buf_h)
      return Err(rc_bind)
    end

    # VkMemoryGetFdInfoKHR (32B): sType@0, pNext@8, memory@16, handleType@24
    mut gfi = Array[UInt8].filled(32_u64, 0_u8)
    put_u32!(mut gfi, 0, VK_STYPE_MEMORY_GET_FD_INFO_KHR)
    put_u64!(mut gfi, 16, mem_h)
    put_u32!(mut gfi, 24, VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT)
    mut fd_out = Array[UInt8].filled(4_u64, 0_u8)
    rc_fd = trusted(reason: "exporting OPAQUE_FD via vkGetMemoryFdKHR (Ffi.call)") do
      Ffi.call[Int32](u64_to_raw(@pfn_get_mem_fd_khr), dev_ptr, gfi.as_ptr, fd_out.as_mut_ptr)
    end
    if rc_fd != VK_SUCCESS
      free_memory!(mem_h)
      destroy_buffer!(buf_h)
      return Err(rc_fd)
    end
    exp_fd = endian.read_le_i32(fd_out.as_bytes, 0_u64)
    Ok(ExportedLinearSurface.new(
      buf: buf_h,
      mem: mem_h,
      fd: exp_fd,
      width: width,
      height: height,
      stride: stride,
      allocation_size: reqs.size,
      memory_type_index: mt_idx
    ))
  end

  pub def destroy_exported_linear_surface!(buf: UInt64, mem: UInt64)
    return if !@alive
    if mem != 0_u64 then free_memory!(mem) end
    if buf != 0_u64 then destroy_buffer!(buf) end
  end

  # GPU-to-GPU VRAM copy of swapchain `VkImage` into linear exported VRAM buffer (~0.05 ms, 0 PCIe bytes).
  pub def copy_image_to_exported_surface!(
    img: UInt64,
    dst_buf: UInt64,
    width: UInt32,
    height: UInt32,
    current_layout: UInt32
  ) -> Int32
    return VK_ERROR_DEVICE_LOST if !@alive
    return VK_ERROR_UNKNOWN if !vk_image_extent_valid?(width, height, 1_u32) || img == 0_u64 || dst_buf == 0_u64
    _ = retire_completed_submits!
    slot = match acquire_submit_slot!
      when Ok(s)  then s
      when Err(e) then return e
    end
    cb_u64 = @submit_cbs[slot.to_int]
    cb_ptr = u64_to_raw(cb_u64)

    mut bi = Array[UInt8].filled(32_u64, 0_u8)
    put_u32!(mut bi, 0, VK_STYPE_COMMAND_BUFFER_BEGIN_INFO)
    put_u32!(mut bi, 16, 1_u32)
    rc_beg = trusted(reason: "beginning CB for GPU-to-GPU DirectPresent linear copy") do
      vkexec.begin_cmd_buffer(cb_ptr, bi.as_ptr)
    end
    return rc_beg if rc_beg != VK_SUCCESS

    mut ib1 = Array[UInt8].filled(72_u64, 0_u8)
    put_u32!(mut ib1, 0, VK_STYPE_IMAGE_MEMORY_BARRIER)
    put_u32!(mut ib1, 16, VK_ACCESS_MEMORY_WRITE_BIT)
    put_u32!(mut ib1, 20, VK_ACCESS_TRANSFER_READ_BIT)
    put_u32!(mut ib1, 24, current_layout)
    put_u32!(mut ib1, 28, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
    put_u32!(mut ib1, 32, VK_QUEUE_FAMILY_IGNORED)
    put_u32!(mut ib1, 36, VK_QUEUE_FAMILY_IGNORED)
    put_u64!(mut ib1, 40, img)
    put_u32!(mut ib1, 48, VK_IMAGE_ASPECT_COLOR_BIT)
    put_u32!(mut ib1, 56, 1_u32)
    put_u32!(mut ib1, 64, 1_u32)

    mut bic = Array[UInt8].filled(56_u64, 0_u8)
    put_u32!(mut bic, 16, VK_IMAGE_ASPECT_COLOR_BIT)
    put_u32!(mut bic, 28, 1_u32)
    put_u32!(mut bic, 44, width)
    put_u32!(mut bic, 48, height)
    put_u32!(mut bic, 52, 1_u32)

    restore_layout = if current_layout == VK_IMAGE_LAYOUT_UNDEFINED then VK_IMAGE_LAYOUT_GENERAL else current_layout end
    mut ib2 = Array[UInt8].filled(72_u64, 0_u8)
    put_u32!(mut ib2, 0, VK_STYPE_IMAGE_MEMORY_BARRIER)
    put_u32!(mut ib2, 16, VK_ACCESS_TRANSFER_READ_BIT)
    put_u32!(mut ib2, 20, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT)
    put_u32!(mut ib2, 24, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
    put_u32!(mut ib2, 28, restore_layout)
    put_u32!(mut ib2, 32, VK_QUEUE_FAMILY_IGNORED)
    put_u32!(mut ib2, 36, VK_QUEUE_FAMILY_IGNORED)
    put_u64!(mut ib2, 40, img)
    put_u32!(mut ib2, 48, VK_IMAGE_ASPECT_COLOR_BIT)
    put_u32!(mut ib2, 56, 1_u32)
    put_u32!(mut ib2, 64, 1_u32)

    trusted(reason: "recording GPU-to-GPU VRAM copy into exported HPRS linear buffer") do
      vkexec.cmd_pipeline_barrier(cb_ptr, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0_u32, 0_u32, Ffi.null, 0_u32, Ffi.null, 1_u32, ib1.as_ptr)
      vkexec.cmd_copy_img_to_buf(cb_ptr, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_buf, 1_u32, bic.as_ptr)
      vkexec.cmd_pipeline_barrier(cb_ptr, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0_u32, 0_u32, Ffi.null, 0_u32, Ffi.null, 1_u32, ib2.as_ptr)
    end
    rc_end = trusted(reason: "ending DirectPresent VRAM copy CB") do
      vkexec.end_cmd_buffer(cb_ptr)
    end
    return rc_end if rc_end != VK_SUCCESS
    submit_and_wait!(cb_u64, @submit_fences[slot.to_int])
  end

  # Ensures a double-buffered CPU-cached (`HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` preferred,
  # preventing AMD RDNA 4 uncached ReBAR readback stalls!) persistently mapped staging buffer at `slot` (0 or 1).
  def ensure_readback_staging_slot!(slot: Int64, byte_len: UInt64) -> Result[Unit, Int32]
    s = slot & 1
    if @readback_stg_buf[s] != 0_u64 && @readback_stg_mem[s] != 0_u64 && @readback_stg_cap[s] >= byte_len
      return Ok(Unit)
    end
    if @readback_in_flight[s] && @readback_fences[s] != 0_u64
      _ = wait_for_fence!(@readback_fences[s], 10000000000_u64)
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

    stg_buf = match create_buffer!(byte_len, VK_BUFFER_USAGE_TRANSFER_DST, 0_u32)
      when Ok(b)  then b
      when Err(e) then return Err(e)
    end
    reqs = get_buffer_mem_reqs(stg_buf)
    cached_props = VK_MEM_PROP_HOST_VISIBLE | VK_MEM_PROP_HOST_COHERENT | VK_MEM_PROP_HOST_CACHED
    coh_props = VK_MEM_PROP_HOST_VISIBLE | VK_MEM_PROP_HOST_COHERENT
    stg_mt = match find_memory_type_index(reqs.memory_type_bits, cached_props)
      when Some(i) then i
      when None
        match find_memory_type_index(reqs.memory_type_bits, coh_props)
          when Some(j) then j
          when None
            destroy_buffer!(stg_buf)
            return Err(VK_ERROR_OUT_OF_DEVICE_MEMORY)
        end
    end
    mut ai = Array[UInt8].filled(32_u64, 0_u8)
    put_u32!(mut ai, 0, VK_STYPE_MEMORY_ALLOCATE_INFO)
    put_u64!(mut ai, 16, reqs.size)
    put_u32!(mut ai, 24, stg_mt)
    mut mem_out = Array[UInt8].filled(8_u64, 0_u8)
    rc_alloc = trusted(reason: "allocating reusable CPU-cached WSI readback staging VkDeviceMemory") do
      vkexec.allocate_memory(dev_ptr, ai.as_ptr, Ffi.null, mem_out.as_mut_ptr)
    end
    if rc_alloc != VK_SUCCESS
      destroy_buffer!(stg_buf)
      return Err(rc_alloc)
    end
    stg_mem = endian.read_le_u64(mem_out.as_bytes, 0_u64)
    if (@mem_type_props[stg_mt.to_int] & VK_MEM_PROP_HOST_COHERENT) != 0_u32
      mark_memory_coherent!(stg_mem)
    end
    rc_bind = bind_buffer_memory!(stg_buf, stg_mem, 0_u64)
    if rc_bind != VK_SUCCESS
      free_memory!(stg_mem)
      destroy_buffer!(stg_buf)
      return Err(rc_bind)
    end
    if @readback_fences[s] == 0_u64
      match create_fence!(false)
        when Ok(f)  then @readback_fences[s] = f
        when Err(e)
          free_memory!(stg_mem)
          destroy_buffer!(stg_buf)
          return Err(e)
      end
    end
    # Pre-warm persistent mapping once on allocation
    _ = get_or_map_memory_ptr!(stg_mem)
    @readback_stg_buf[s] = stg_buf
    @readback_stg_mem[s] = stg_mem
    @readback_stg_cap[s] = byte_len
    Ok(Unit)
  end

  # Async double-buffered readback kick (frame N GPU copy overlaps CPU read of frame N-1).
  pub def kick_readback_image_async!(
    slot: Int64,
    img: UInt64,
    width: UInt32,
    height: UInt32,
    bpp: UInt32,
    current_layout: UInt32
  ) -> Int32
    return VK_ERROR_DEVICE_LOST if !@alive
    return VK_ERROR_UNKNOWN if !vk_image_extent_valid?(width, height, 1_u32) || bpp < 1_u32 || bpp > 16_u32
    s = slot & 1
    byte_len = vk_readback_buffer_bytes(width, height, bpp)
    match ensure_readback_staging_slot!(s, byte_len)
      when Ok(_)  then ()
      when Err(e) then return e
    end
    if @readback_in_flight[s]
      rc_w = wait_for_fence!(@readback_fences[s], 10000000000_u64)
      return rc_w if rc_w != VK_SUCCESS
      @readback_in_flight[s] = false
    end
    rc_rf = reset_fence!(@readback_fences[s])
    return rc_rf if rc_rf != VK_SUCCESS

    _ = retire_completed_submits!
    cb_slot = match acquire_submit_slot!
      when Ok(cs) then cs
      when Err(e) then return e
    end
    cb_u64 = @submit_cbs[cb_slot.to_int]
    cb_ptr = u64_to_raw(cb_u64)
    stg_buf = @readback_stg_buf[s]

    mut bi = Array[UInt8].filled(32_u64, 0_u8)
    put_u32!(mut bi, 0, VK_STYPE_COMMAND_BUFFER_BEGIN_INFO)
    put_u32!(mut bi, 16, 1_u32)
    rc_beg = trusted(reason: "beginning reusable CB for pipelined WSI readback") do
      vkexec.begin_cmd_buffer(cb_ptr, bi.as_ptr)
    end
    return rc_beg if rc_beg != VK_SUCCESS

    mut ib1 = Array[UInt8].filled(72_u64, 0_u8)
    put_u32!(mut ib1, 0, VK_STYPE_IMAGE_MEMORY_BARRIER)
    put_u32!(mut ib1, 16, VK_ACCESS_MEMORY_WRITE_BIT)
    put_u32!(mut ib1, 20, VK_ACCESS_TRANSFER_READ_BIT)
    put_u32!(mut ib1, 24, current_layout)
    put_u32!(mut ib1, 28, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
    put_u32!(mut ib1, 32, VK_QUEUE_FAMILY_IGNORED)
    put_u32!(mut ib1, 36, VK_QUEUE_FAMILY_IGNORED)
    put_u64!(mut ib1, 40, img)
    put_u32!(mut ib1, 48, VK_IMAGE_ASPECT_COLOR_BIT)
    put_u32!(mut ib1, 56, 1_u32)
    put_u32!(mut ib1, 64, 1_u32)

    mut bic = Array[UInt8].filled(56_u64, 0_u8)
    put_u32!(mut bic, 16, VK_IMAGE_ASPECT_COLOR_BIT)
    put_u32!(mut bic, 28, 1_u32)
    put_u32!(mut bic, 44, width)
    put_u32!(mut bic, 48, height)
    put_u32!(mut bic, 52, 1_u32)

    restore_layout = if current_layout == VK_IMAGE_LAYOUT_UNDEFINED then VK_IMAGE_LAYOUT_GENERAL else current_layout end
    mut ib2 = Array[UInt8].filled(72_u64, 0_u8)
    put_u32!(mut ib2, 0, VK_STYPE_IMAGE_MEMORY_BARRIER)
    put_u32!(mut ib2, 16, VK_ACCESS_TRANSFER_READ_BIT)
    put_u32!(mut ib2, 20, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT)
    put_u32!(mut ib2, 24, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
    put_u32!(mut ib2, 28, restore_layout)
    put_u32!(mut ib2, 32, VK_QUEUE_FAMILY_IGNORED)
    put_u32!(mut ib2, 36, VK_QUEUE_FAMILY_IGNORED)
    put_u64!(mut ib2, 40, img)
    put_u32!(mut ib2, 48, VK_IMAGE_ASPECT_COLOR_BIT)
    put_u32!(mut ib2, 56, 1_u32)
    put_u32!(mut ib2, 64, 1_u32)

    trusted(reason: "recording WSI readback barrier, vkCmdCopyImageToBuffer, and restore barrier") do
      vkexec.cmd_pipeline_barrier(cb_ptr, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0_u32, 0_u32, Ffi.null, 0_u32, Ffi.null, 1_u32, ib1.as_ptr)
      vkexec.cmd_copy_img_to_buf(cb_ptr, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stg_buf, 1_u32, bic.as_ptr)
      vkexec.cmd_pipeline_barrier(cb_ptr, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0_u32, 0_u32, Ffi.null, 0_u32, Ffi.null, 1_u32, ib2.as_ptr)
    end
    rc_end = trusted(reason: "ending WSI readback command buffer") do
      vkexec.end_cmd_buffer(cb_ptr)
    end
    return rc_end if rc_end != VK_SUCCESS

    mut cbs = Array[UInt64].with_capacity(1_u64)
    cbs.push!(cb_u64)
    rc_sub = submit_cbs_raw!(cbs, @readback_fences[s])
    return rc_sub if rc_sub != VK_SUCCESS
    rc_sen = submit_cbs_raw!(Array[UInt64].new, @submit_fences[cb_slot.to_int])
    return rc_sen if rc_sen != VK_SUCCESS
    @submit_in_flight[cb_slot.to_int] = true
    @readback_in_flight[s] = true
    VK_SUCCESS
  end

  pub def collect_readback_image!(slot: Int64, byte_len: UInt64) -> Result[Array[UInt8], Int32]
    return Err(VK_ERROR_DEVICE_LOST) if !@alive
    s = slot & 1
    return Err(VK_ERROR_UNKNOWN) if @readback_stg_mem[s] == 0_u64
    if @readback_in_flight[s]
      rc_w = wait_for_fence!(@readback_fences[s], 10000000000_u64)
      @readback_in_flight[s] = false
      return Err(rc_w) if rc_w != VK_SUCCESS
    end
    read_memory_range!(@readback_stg_mem[s], 0_u64, byte_len)
  end

  # ---- Real WSI `VkImage` GPU Readback (`OP_WSI_PRESENT` ReadbackStream / ReadbackShm) ----
  # Uses persistently mapped `HOST_CACHED` staging memory and the reusable CB/fence ring.
  pub def readback_image_rgba!(
    img: UInt64,
    width: UInt32,
    height: UInt32,
    bpp: UInt32,
    current_layout: UInt32
  ) -> Result[Array[UInt8], Int32]
    rc_k = kick_readback_image_async!(0, img, width, height, bpp, current_layout)
    return Err(rc_k) if rc_k != VK_SUCCESS
    byte_len = vk_readback_buffer_bytes(width, height, bpp)
    collect_readback_image!(0, byte_len)
  end
end

# Helios Host — Vulkan 1.3 LP64 ABI Constants, Named Struct Builders & Verified Contracts
# Owns:    Vulkan constants, x86_64 LP64 struct sizes/field offsets, LE struct builders, 11 verified Vulkan safety contracts
# Flow:    vk_device_init / vk_replay / vk_exec -> vk_abi.{constants, build_*, verified contracts}
# Failure: all struct builders zero-initialize exact LP64 byte sizes; all 11 safety contracts are total/panic-free and Z3-verified
# Debug:   named constants eliminate raw numeric struct offsets across the entire Vulkan execution engine

module HeliosHostVkAbi

import std.core.endian as endian
import std.os.ffi as ffi

# ============================================================================
# 1. Vulkan 1.3 Result Codes, Structure Types & Flags (x86_64 LP64 ABI)
# ============================================================================

pub const VK_SUCCESS: Int32 = 0_i32
pub const VK_NOT_READY: Int32 = 1_i32
pub const VK_TIMEOUT: Int32 = 2_i32
pub const VK_EVENT_SET: Int32 = 3_i32
pub const VK_EVENT_RESET: Int32 = 4_i32
pub const VK_INCOMPLETE: Int32 = 5_i32
pub const VK_API_VERSION_1_2: UInt32 = 0x0040_2000_u32
pub const VK_API_VERSION_1_3_290: UInt32 = 0x0040_3122_u32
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
pub const VK_STYPE_EVENT_CREATE_INFO: UInt32 = 10_u32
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
pub const VK_STYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO: UInt32 = 25_u32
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
pub const VK_STYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: UInt32 = 49_u32
pub const VK_STYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES: UInt32 = 51_u32
pub const VK_STYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: UInt32 = 53_u32
pub const VK_STYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT: UInt32 = 1000028000_u32
pub const VK_STYPE_PHYSICAL_DEVICE_FEATURES_2: UInt32 = 1000059000_u32
pub const VK_STYPE_PHYSICAL_DEVICE_PROPERTIES_2: UInt32 = 1000059001_u32
pub const VK_STYPE_FORMAT_PROPERTIES_2: UInt32 = 1000059002_u32
pub const VK_STYPE_MEMORY_ALLOCATE_FLAGS_INFO: UInt32 = 1000060000_u32
pub const VK_STYPE_PHYSICAL_DEVICE_ID_PROPERTIES: UInt32 = 1000071004_u32
pub const VK_STYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO: UInt32 = 1000072000_u32
pub const VK_STYPE_EXPORT_MEMORY_ALLOCATE_INFO: UInt32 = 1000072002_u32
pub const VK_STYPE_MEMORY_GET_FD_INFO_KHR: UInt32 = 1000074002_u32
pub const VK_STYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: UInt32 = 1000094000_u32
pub const VK_STYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT: UInt32 = 1000102000_u32
pub const VK_STYPE_MEMORY_DEDICATED_ALLOCATE_INFO: UInt32 = 1000127001_u32
pub const VK_STYPE_BIND_BUFFER_MEMORY_INFO: UInt32 = 1000157000_u32
pub const VK_STYPE_BIND_IMAGE_MEMORY_INFO: UInt32 = 1000157001_u32
pub const VK_STYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES: UInt32 = 1000161002_u32
pub const VK_STYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT: UInt32 = 1000178000_u32
pub const VK_STYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT: UInt32 = 1000178001_u32
pub const VK_STYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT: UInt32 = 1000178002_u32
pub const VK_STYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_KHR: UInt32 = 1000190002_u32
pub const VK_STYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES: UInt32 = 1000196000_u32
pub const VK_STYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES: UInt32 = 1000197000_u32
pub const VK_STYPE_SEMAPHORE_TYPE_CREATE_INFO: UInt32 = 1000207002_u32
pub const VK_STYPE_SEMAPHORE_WAIT_INFO: UInt32 = 1000207004_u32
pub const VK_STYPE_SEMAPHORE_SIGNAL_INFO: UInt32 = 1000207005_u32
pub const VK_STYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES: UInt32 = 1000225000_u32
pub const VK_STYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR: UInt32 = 1000232000_u32
pub const VK_STYPE_BUFFER_DEVICE_ADDRESS_INFO: UInt32 = 1000244001_u32
pub const VK_STYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT: UInt32 = 1000254000_u32
pub const VK_STYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR: UInt32 = 1000259000_u32
pub const VK_STYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT: UInt32 = 1000286000_u32
pub const VK_STYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_PROPERTIES_EXT: UInt32 = 1000286001_u32
pub const VK_STYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT: UInt32 = 1000287002_u32
pub const VK_STYPE_SYNCHRONIZATION2_FEATURES: UInt32 = 1000314002_u32
pub const VK_STYPE_SUBMIT_INFO_2: UInt32 = 1000314004_u32
pub const VK_STYPE_SEMAPHORE_SUBMIT_INFO: UInt32 = 1000314005_u32
pub const VK_STYPE_COMMAND_BUFFER_SUBMIT_INFO: UInt32 = 1000314006_u32
pub const VK_STYPE_PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT: UInt32 = 1000339000_u32
pub const VK_STYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT: UInt32 = 1000340000_u32
pub const VK_STYPE_DEVICE_FAULT_COUNTS_EXT: UInt32 = 1000341001_u32
pub const VK_STYPE_DEVICE_FAULT_INFO_EXT: UInt32 = 1000341002_u32
pub const VK_STYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT: UInt32 = 1000351000_u32
pub const VK_STYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT: UInt32 = 1000355000_u32
pub const VK_STYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT: UInt32 = 1000356000_u32
pub const VK_STYPE_FORMAT_PROPERTIES_3: UInt32 = 1000360000_u32
pub const VK_STYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT: UInt32 = 1000377000_u32
pub const VK_STYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT: UInt32 = 1000381000_u32
pub const VK_STYPE_PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT: UInt32 = 1000391000_u32
pub const VK_STYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT: UInt32 = 1000393000_u32
pub const VK_STYPE_PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT: UInt32 = 1000411000_u32
pub const VK_STYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT: UInt32 = 1000455000_u32
pub const VK_STYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_PROPERTIES_EXT: UInt32 = 1000455001_u32
pub const VK_STYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR: UInt32 = 1000470000_u32
pub const VK_STYPE_PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR: UInt32 = 1000545000_u32

pub const VK_SEMAPHORE_TYPE_BINARY: UInt32 = 0_u32
pub const VK_SEMAPHORE_TYPE_TIMELINE: UInt32 = 1_u32
pub const VK_SEMAPHORE_WAIT_ANY_BIT: UInt32 = 1_u32
pub const VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT: UInt32 = 2_u32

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
pub const VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL: UInt32 = 3_u32
pub const VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL: UInt32 = 6_u32
pub const VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL: UInt32 = 7_u32

pub const VK_IMAGE_ASPECT_COLOR_BIT: UInt32 = 0x0000_0001_u32
pub const VK_FORMAT_R8G8B8A8_UNORM: UInt32 = 37_u32
pub const VK_FORMAT_B8G8R8A8_UNORM: UInt32 = 44_u32

pub const VK_SHADER_STAGE_VERTEX_BIT: UInt32 = 0x0000_0001_u32
pub const VK_SHADER_STAGE_FRAGMENT_BIT: UInt32 = 0x0000_0010_u32
pub const VK_SHADER_STAGE_COMPUTE_BIT: UInt32 = 0x0000_0020_u32
pub const VK_QUERY_TYPE_OCCLUSION: UInt32 = 0_u32
pub const VK_QUERY_TYPE_PIPELINE_STATISTICS: UInt32 = 1_u32
pub const VK_QUERY_TYPE_TIMESTAMP: UInt32 = 2_u32
pub const VK_PIPELINE_BIND_POINT_GRAPHICS: UInt32 = 0_u32
pub const VK_PIPELINE_BIND_POINT_COMPUTE: UInt32 = 1_u32
pub const VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: UInt32 = 1_u32
pub const VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: UInt32 = 2_u32
pub const VK_DESCRIPTOR_TYPE_STORAGE_IMAGE: UInt32 = 3_u32
pub const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: UInt32 = 7_u32
pub const VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: UInt32 = 8_u32
pub const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: UInt32 = 9_u32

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
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT: UInt32 = 0x0000_0200_u32
pub const VK_HOST_WAIT_SLICE_NS: UInt64 = 25_000_000_u64
pub const VK_MAX_HOST_QUEUES: UInt32 = 4_u32
pub const VK_QUEUE_FAMILY_IGNORED: UInt32 = 0xFFFF_FFFF_u32
pub const VK_REMAINING_MIP_LEVELS: UInt32 = 0xFFFF_FFFF_u32
pub const VK_REMAINING_ARRAY_LAYERS: UInt32 = 0xFFFF_FFFF_u32
pub const VK_WHOLE_SIZE: UInt64 = 0xFFFF_FFFF_FFFF_FFFF_u64
pub const F32_ONE_BITS: UInt32 = 0x3F80_0000_u32
pub const F32_MAX_LOD_1000_BITS: UInt32 = 0x447A_0000_u32
pub const VK_GPIP_EXT_MAGIC: UInt32 = 0x4750_4950_u32

pub const VK_CMD_POOL_CREATE_RESET_CB_BIT: UInt32 = 0x0000_0002_u32
pub const VK_CMD_BUF_USAGE_ONE_TIME_SUBMIT_BIT: UInt32 = 0x0000_0001_u32
pub const VK_DESC_POOL_CREATE_FREE_SET_BIT: UInt32 = 0x0000_0001_u32
pub const VK_QUERY_RESULT_WAIT_BIT: UInt32 = 2_u32
pub const VK_QUERY_RESULT_64_WAIT_BITS: UInt32 = 3_u32
pub const VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST: UInt32 = 3_u32
pub const VK_COLOR_COMPONENT_RGBA_BITS: UInt32 = 0x0000_000F_u32
pub const VK_FENCE_WAIT_TIMEOUT_NS: UInt64 = 10_000_000_000_u64

pub const SUBMIT_RING_SIZE: UInt64 = 16_u64
pub const MAX_VK_IMAGE_DIM: UInt32 = 16384_u32
pub const MAX_VK_IMAGE_DEPTH: UInt32 = 2048_u32
pub const MAX_VK_DISPATCH_GROUPS: UInt32 = 65535_u32
pub const MAX_HCMD_REPLAY_RECORDS: UInt64 = 65536_u64

# Common LP64 Vulkan struct header field offsets
pub const VK_OFF_STYPE: Int64 = 0
pub const VK_OFF_PNEXT: Int64 = 8
pub const VK_OFF_FLAGS: Int64 = 16

# Physical device & memory property struct layouts
pub const VK_PHYS_PROPS_SIZE: UInt64 = 824_u64
pub const VK_PHYS_PROPS_API_VER: UInt64 = 0_u64
pub const VK_PHYS_PROPS_DRV_VER: UInt64 = 4_u64
pub const VK_PHYS_PROPS_VENDOR_ID: UInt64 = 8_u64
pub const VK_PHYS_PROPS_DEVICE_ID: UInt64 = 12_u64
pub const VK_PHYS_PROPS_DEVICE_TYPE: UInt64 = 16_u64
pub const VK_PHYS_PROPS_DEVICE_NAME: UInt64 = 20_u64
pub const VK_PHYS_PROPS_UUID: UInt64 = 276_u64
pub const VK_PHYS_PROPS_LIMITS_OFF: UInt64 = 296_u64
pub const VK_PHYS_PROPS_LIMITS_SIZE: UInt64 = 504_u64
pub const VK_PHYS_PROPS_SPARSE_OFF: UInt64 = 800_u64

pub const VK_MEM_PROPS_SIZE: UInt64 = 520_u64
pub const VK_MEM_PROPS_TYPE_COUNT: UInt64 = 0_u64
pub const VK_MEM_PROPS_TYPES_BASE: UInt64 = 4_u64
pub const VK_MEM_PROPS_HEAP_COUNT: UInt64 = 260_u64
pub const VK_MEM_PROPS_HEAPS_BASE: UInt64 = 264_u64

pub const VK_QFP_STRIDE: UInt64 = 24_u64
pub const VK_EXT_PROP_STRIDE: UInt64 = 260_u64

# ============================================================================
# 2. Formally Verified Vulkan 1.3 Execution Safety Contracts (11 Theorems)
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

  if mask == 0_u32 then VK_PIPELINE_STAGE_ALL_COMMANDS_BIT else mask end
end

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

    return Some(i) if vk_memory_type_matches?(type_bits, i.to_u32, props[i], req_flags)
    i += 1_u64
  end
  None
end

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

pub verified total def vk_driver_id_for_vendor(vendor_id: UInt32) -> res: Int32
  ensures (vendor_id == 0x10DE_u32 ==> res == 4_i32)
  ensures (vendor_id == 0x1002_u32 ==> res == 3_i32)
  ensures (vendor_id == 0x8086_u32 ==> res == 6_i32)
  ensures (vendor_id != 0x10DE_u32 && vendor_id != 0x1002_u32 && vendor_id != 0x8086_u32 ==> res == 0_i32)

  if vendor_id == 0x10DE_u32 then 4_i32
  elsif vendor_id == 0x1002_u32 then 3_i32
  elsif vendor_id == 0x8086_u32 then 6_i32
  else 0_i32
  end
end

pub verified total def vk_submit_ring_next(cursor: UInt64) -> res: UInt64
  ensures res < 16_u64
  ensures ((cursor & 15_u64) == 15_u64 ==> res == 0_u64)
  ensures ((cursor & 15_u64) < 15_u64 ==> res == (cursor & 15_u64) + 1_u64)

  c = cursor & 15_u64
  if c == 15_u64 then 0_u64 else c + 1_u64 end
end

pub verified total def vk_clamp_wait_slice_ns(timeout_ns: UInt64) -> res: UInt64
  ensures res <= 25000000_u64
  ensures res <= timeout_ns
  ensures (timeout_ns <= 25000000_u64 ==> res == timeout_ns)
  ensures (timeout_ns > 25000000_u64 ==> res == 25000000_u64)

  if timeout_ns > VK_HOST_WAIT_SLICE_NS then VK_HOST_WAIT_SLICE_NS else timeout_ns end
end

pub verified total def vk_clamp_host_queue_count(avail: UInt32) -> res: UInt32
  ensures res >= 1_u32 && res <= 4_u32
  ensures (avail == 0_u32 ==> res == 1_u32)
  ensures (avail > 4_u32 ==> res == 4_u32)

  if avail == 0_u32 then 1_u32
  elsif avail > VK_MAX_HOST_QUEUES then VK_MAX_HOST_QUEUES
  else avail
  end
end

pub verified total def vk_resolve_shm_host_ptr(
  shm_base: UInt64,
  shm_min_off: UInt64,
  shm_len: UInt64,
  raw_ptr_or_off: UInt64,
  size: UInt64
) -> res: UInt64
  ensures (size == 0_u64 ==> res == 0_u64)
  ensures (shm_base != 0_u64 && raw_ptr_or_off < shm_min_off ==> res == 0_u64)
  ensures (shm_base != 0_u64 && raw_ptr_or_off >= shm_len ==> res == 0_u64)
  ensures (shm_base != 0_u64 && raw_ptr_or_off < shm_len && size > shm_len - raw_ptr_or_off ==> res == 0_u64)
  ensures (shm_base != 0_u64 && res != 0_u64 ==> res >= shm_base)
  ensures (shm_base == 0_u64 && size > 0_u64 ==> res == raw_ptr_or_off)

  if size == 0_u64 then return 0_u64 end
  if shm_base != 0_u64
    if raw_ptr_or_off < shm_min_off || raw_ptr_or_off >= shm_len || size > shm_len - raw_ptr_or_off then return 0_u64 end
    if shm_base > 0xFFFF_FFFF_FFFF_FFFF_u64 - raw_ptr_or_off then return 0_u64 end
    shm_base + raw_ptr_or_off
  else
    raw_ptr_or_off
  end
end

# ============================================================================
# 3. Public Vulkan Descriptor & Result Structs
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

pub struct VkSemSubmitEntry
  semaphore: UInt64
  value: UInt64
  stage_mask: UInt64
end

# ============================================================================
# 4. Little-Endian Buffer Helpers & Typed LP64 C-Struct Builders
# ============================================================================

pub def put_u32!(mut buf: Array[UInt8], off: Int64, v: UInt32)
  le = endian.write_le_u32(v)
  buf[off]     = le[0]
  buf[off + 1] = le[1]
  buf[off + 2] = le[2]
  buf[off + 3] = le[3]
end

pub def put_i32!(mut buf: Array[UInt8], off: Int64, v: Int32)
  put_u32!(mut buf, off, v.to_u32)
end

pub def put_u64!(mut buf: Array[UInt8], off: Int64, v: UInt64)
  le = endian.write_le_u64(v)
  for i in 0...8
    buf[off + i] = le[i]
  end
end

pub def read_cstr(buf: Bytes, start: UInt64, max_len: UInt64) -> String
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

pub def u64_to_raw(addr: UInt64) -> RawPtr
  trusted(reason: "converting non-zero opaque Vulkan dispatchable handle u64 to RawPtr") do
    ffi.u64_to_ptr(addr)
  end
end

pub def build_mapped_memory_range(mem: UInt64) -> Array[UInt8]
  mut mr = Array[UInt8].filled(40_u64, 0_u8)
  put_u32!(mut mr, VK_OFF_STYPE, VK_STYPE_MAPPED_MEMORY_RANGE)
  put_u64!(mut mr, 16, mem)
  put_u64!(mut mr, 24, 0_u64)
  put_u64!(mut mr, 32, VK_WHOLE_SIZE)
  mr
end

pub def build_cmd_buf_begin_one_time -> Array[UInt8]
  mut bi = Array[UInt8].filled(32_u64, 0_u8)
  put_u32!(mut bi, VK_OFF_STYPE, VK_STYPE_COMMAND_BUFFER_BEGIN_INFO)
  put_u32!(mut bi, VK_OFF_FLAGS, VK_CMD_BUF_USAGE_ONE_TIME_SUBMIT_BIT)
  bi
end

pub def build_image_memory_barrier(
  img: UInt64,
  src_access: UInt32,
  dst_access: UInt32,
  old_layout: UInt32,
  new_layout: UInt32
) -> Array[UInt8]
  mut ib = Array[UInt8].filled(72_u64, 0_u8)
  put_u32!(mut ib, VK_OFF_STYPE, VK_STYPE_IMAGE_MEMORY_BARRIER)
  put_u32!(mut ib, 16, src_access)
  put_u32!(mut ib, 20, dst_access)
  put_u32!(mut ib, 24, old_layout)
  put_u32!(mut ib, 28, new_layout)
  put_u32!(mut ib, 32, VK_QUEUE_FAMILY_IGNORED)
  put_u32!(mut ib, 36, VK_QUEUE_FAMILY_IGNORED)
  put_u64!(mut ib, 40, img)
  put_u32!(mut ib, 48, VK_IMAGE_ASPECT_COLOR_BIT)
  put_u32!(mut ib, 56, 1_u32) # levelCount
  put_u32!(mut ib, 64, 1_u32) # layerCount
  ib
end

pub def build_buffer_image_copy(width: UInt32, height: UInt32, aspect: UInt32) -> Array[UInt8]
  mut bic = Array[UInt8].filled(56_u64, 0_u8)
  put_u32!(mut bic, 16, if aspect == 0_u32 then VK_IMAGE_ASPECT_COLOR_BIT else aspect end)
  put_u32!(mut bic, 28, 1_u32) # layerCount
  put_u32!(mut bic, 44, width)
  put_u32!(mut bic, 48, height)
  put_u32!(mut bic, 52, 1_u32) # depth
  bic
end

pub def build_memory_allocate_info(size: UInt64, mem_type_idx: UInt32, p_next_ptr: UInt64) -> Array[UInt8]
  mut ai = Array[UInt8].filled(32_u64, 0_u8)
  put_u32!(mut ai, VK_OFF_STYPE, VK_STYPE_MEMORY_ALLOCATE_INFO)
  if p_next_ptr != 0_u64 then put_u64!(mut ai, VK_OFF_PNEXT, p_next_ptr) end
  put_u64!(mut ai, 16, size)
  put_u32!(mut ai, 24, mem_type_idx)
  ai
end

pub def build_buffer_create_info(size: UInt64, usage: UInt32, flags: UInt32, p_next_ptr: UInt64) -> Array[UInt8]
  mut ci = Array[UInt8].filled(56_u64, 0_u8)
  put_u32!(mut ci, VK_OFF_STYPE, VK_STYPE_BUFFER_CREATE_INFO)
  if p_next_ptr != 0_u64 then put_u64!(mut ci, VK_OFF_PNEXT, p_next_ptr) end
  put_u32!(mut ci, VK_OFF_FLAGS, flags)
  put_u64!(mut ci, 24, if size == 0_u64 then 1_u64 else size end)
  put_u32!(mut ci, 32, usage)
  ci
end

pub def build_bind_memory_info(stype: UInt32, obj_handle: UInt64, mem_handle: UInt64, offset: UInt64) -> Array[UInt8]
  mut bi = Array[UInt8].filled(40_u64, 0_u8)
  put_u32!(mut bi, VK_OFF_STYPE, stype)
  put_u64!(mut bi, 16, obj_handle)
  put_u64!(mut bi, 24, mem_handle)
  put_u64!(mut bi, 32, offset)
  bi
end

pub def build_image_copy(width: UInt32, height: UInt32, aspect: UInt32) -> Array[UInt8]
  eff_asp = if aspect == 0_u32 then VK_IMAGE_ASPECT_COLOR_BIT else aspect end
  mut ic = Array[UInt8].filled(68_u64, 0_u8)
  put_u32!(mut ic, 0, eff_asp)
  put_u32!(mut ic, 12, 1_u32) # srcSubresource.layerCount
  put_u32!(mut ic, 28, eff_asp)
  put_u32!(mut ic, 40, 1_u32) # dstSubresource.layerCount
  put_u32!(mut ic, 56, width)
  put_u32!(mut ic, 60, height)
  put_u32!(mut ic, 64, 1_u32) # extent.depth
  ic
end

pub def build_image_blit(sw: UInt32, sh: UInt32, dw: UInt32, dh: UInt32, aspect: UInt32) -> Array[UInt8]
  eff_asp = if aspect == 0_u32 then VK_IMAGE_ASPECT_COLOR_BIT else aspect end
  mut ib = Array[UInt8].filled(80_u64, 0_u8)
  put_u32!(mut ib, 0, eff_asp)
  put_u32!(mut ib, 12, 1_u32)  # srcSubresource.layerCount
  put_i32!(mut ib, 28, sw.to_i32)
  put_i32!(mut ib, 32, sh.to_i32)
  put_i32!(mut ib, 36, 1_i32)
  put_u32!(mut ib, 40, eff_asp)
  put_u32!(mut ib, 52, 1_u32)  # dstSubresource.layerCount
  put_i32!(mut ib, 68, dw.to_i32)
  put_i32!(mut ib, 72, dh.to_i32)
  put_i32!(mut ib, 76, 1_i32)
  ib
end

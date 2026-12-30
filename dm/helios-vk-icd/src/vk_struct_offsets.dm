# Helios Vulkan ICD — Named Vulkan 1.3 C-ABI Struct Offsets & Constants (`no_alloc`)
# Owns:    LP64/ILP32 Vulkan struct sizes, named field offsets, sType IDs, and PCI/flag constants
# Flow:    icd_abi.dm (Win64/Win32 freestanding) & cdylib_vk*.dm (Linux live ICD) -> vk_struct_offsets
# Failure: pure constants & total arithmetic helpers; never allocates or fails
# Debug:   HELIOS_DEBUG=gpu (offsets verified by tests/cdylib_vk_test.dm & tests/transport_abi_test.dm)

module HeliosVkStructOffsets
no_alloc

# ============================================================================
# Common Vulkan ABI Constants & Structure Types
# ============================================================================

pub const VK_ICD_LOADER_MAGIC: UInt64 = 0x01CDC0DE_u64
pub const VK_API_VERSION_1_3_296: UInt32 = 4206888_u32
pub const VK_F32_ONE_BITS: UInt32 = 0x3F800000_u32
pub const VK_MAX_PNEXT_DEPTH: Int64 = 64
pub const VK_DISPATCH_HANDLE_ID_OFF: Int64 = 8

# Vulkan Structure Type (`VkStructureType`) values inspected in pNext chains
pub const VK_STYPE_PHYS_DEV_VULKAN_1_1_FEATURES: UInt32 = 49_u32
pub const VK_STYPE_PHYS_DEV_VULKAN_1_1_PROPS: UInt32 = 50_u32
pub const VK_STYPE_PHYS_DEV_VULKAN_1_2_FEATURES: UInt32 = 51_u32
pub const VK_STYPE_PHYS_DEV_VULKAN_1_2_PROPS: UInt32 = 52_u32
pub const VK_STYPE_PHYS_DEV_VULKAN_1_3_FEATURES: UInt32 = 53_u32
pub const VK_STYPE_PHYS_DEV_VULKAN_1_3_PROPS: UInt32 = 54_u32
pub const VK_STYPE_PHYS_DEV_ID_PROPS: UInt32 = 1000071004_u32
pub const VK_STYPE_PHYS_DEV_SUBGROUP_PROPS: UInt32 = 1000094000_u32
pub const VK_STYPE_PHYS_DEV_DRIVER_PROPS: UInt32 = 1000196000_u32
pub const VK_STYPE_TIMELINE_SEM_FEATURES: UInt32 = 1000207000_u32
pub const VK_STYPE_TIMELINE_SEM_PROPS: UInt32 = 1000207001_u32
pub const VK_STYPE_SEM_TYPE_CI: UInt32 = 1000207002_u32
pub const VK_STYPE_TIMELINE_SEM_SUBMIT_INFO: UInt32 = 1000207003_u32
pub const VK_STYPE_BDA_FEATURES: UInt32 = 1000257000_u32
pub const VK_STYPE_HOST_QUERY_RESET_FEATURES: UInt32 = 1000261000_u32
pub const VK_STYPE_SYNC2_FEATURES: UInt32 = 1000314007_u32
pub const VK_STYPE_DYNAMIC_RENDERING_FEATURES: UInt32 = 1000044003_u32
pub const VK_STYPE_MAINTENANCE4_FEATURES: UInt32 = 1000413000_u32

# `VkPhysicalDeviceFeatures` field offsets (220B = 55 x VkBool32)
pub const VK_FEAT_OFF_ROBUST_BUFFER_ACCESS: Int64 = 0
pub const VK_FEAT_OFF_FULL_DRAW_INDEX_U32: Int64 = 4
pub const VK_FEAT_OFF_INDEPENDENT_BLEND: Int64 = 12
pub const VK_FEAT_OFF_DEPTH_CLAMP: Int64 = 44
pub const VK_FEAT_OFF_FILL_MODE_NON_SOLID: Int64 = 52
pub const VK_FEAT_OFF_WIDE_LINES: Int64 = 60
pub const VK_FEAT_OFF_SAMPLER_ANISOTROPY: Int64 = 76
pub const VK_FEAT_OFF_VERTEX_STORES_ATOMICS: Int64 = 100
pub const VK_FEAT_OFF_FRAGMENT_STORES_ATOMICS: Int64 = 104
pub const VK_FEAT_OFF_SHADER_INT64: Int64 = 160
pub const VK_FEAT_OFF_SHADER_INT16: Int64 = 164

# Vulkan 1.2 / 1.3 Features & Properties payload offsets (relative to payload start after sType+pNext)
pub const VK_VK12_FEAT_OFF_DESC_INDEXING: Int64 = 36
pub const VK_VK12_FEAT_OFF_SCALAR_BLOCK: Int64 = 124
pub const VK_VK12_FEAT_OFF_IMAGELESS_FB: Int64 = 128
pub const VK_VK12_FEAT_OFF_UBO_STD_LAYOUT: Int64 = 132
pub const VK_VK12_FEAT_OFF_SEP_DS_LAYOUTS: Int64 = 140
pub const VK_VK12_FEAT_OFF_HOST_QUERY_RESET: Int64 = 144
pub const VK_VK12_FEAT_OFF_TIMELINE_SEM: Int64 = 148
pub const VK_VK12_FEAT_OFF_BDA: Int64 = 152
pub const VK_VK12_PROPS_OFF_MAX_TIMELINE_DIFF: Int64 = 704
pub const VK_VK13_FEAT_OFF_INLINE_UBO: Int64 = 4
pub const VK_VK13_FEAT_OFF_DEMOTE_HELPER: Int64 = 20
pub const VK_VK13_FEAT_OFF_SYNC2: Int64 = 36
pub const VK_VK13_FEAT_OFF_DYNAMIC_RENDERING: Int64 = 48
pub const VK_VK13_FEAT_OFF_MAINTENANCE4: Int64 = 56
pub const VK_SUBGROUP_PROPS_OFF_SIZE: Int64 = 0
pub const VK_SUBGROUP_PROPS_OFF_STAGES: Int64 = 4
pub const VK_SUBGROUP_PROPS_OFF_OPS: Int64 = 8

# `VkExtensionProperties` (260B): extensionName[256] + specVersion(u32)
pub const VK_EXT_PROP_STRIDE: Int64 = 260
pub const VK_EXT_PROP_NAME_LEN: Int64 = 256
pub const VK_EXT_PROP_OFF_SPEC_VERSION: Int64 = 256

# `VkPhysicalDeviceProperties` (824B) + `VkPhysicalDeviceLimits` (starts at +292)
pub const VK_PHYS_PROPS_SIZE: UInt64 = 824_u64
pub const VK_PHYS_PROPS_OFF_API_VERSION: Int64 = 0
pub const VK_PHYS_PROPS_OFF_DRIVER_VERSION: Int64 = 4
pub const VK_PHYS_PROPS_OFF_VENDOR_ID: Int64 = 8
pub const VK_PHYS_PROPS_OFF_DEVICE_ID: Int64 = 12
pub const VK_PHYS_PROPS_OFF_DEVICE_TYPE: Int64 = 16
pub const VK_PHYS_PROPS_OFF_DEVICE_NAME: Int64 = 20
pub const VK_PHYS_PROPS_OFF_PIPELINE_CACHE_UUID: Int64 = 276
pub const VK_LIMITS_OFF_MAX_IMG_DIM_1D: Int64 = 292
pub const VK_LIMITS_OFF_MAX_IMG_DIM_2D: Int64 = 296
pub const VK_LIMITS_OFF_MAX_IMG_DIM_3D: Int64 = 300
pub const VK_LIMITS_OFF_MAX_IMG_DIM_CUBE: Int64 = 304
pub const VK_LIMITS_OFF_MAX_IMG_ARRAY_LAYERS: Int64 = 308
pub const VK_LIMITS_OFF_MAX_UBO_RANGE: Int64 = 316
pub const VK_LIMITS_OFF_MAX_SSBO_RANGE: Int64 = 320
pub const VK_LIMITS_OFF_MAX_PUSH_CONSTANTS: Int64 = 324
pub const VK_LIMITS_OFF_MAX_MEM_ALLOCS: Int64 = 328
pub const VK_LIMITS_OFF_MAX_SAMPLER_ALLOCS: Int64 = 332
pub const VK_LIMITS_OFF_BUF_IMG_GRANULARITY: Int64 = 336
pub const VK_LIMITS_OFF_MAX_BOUND_DESC_SETS: Int64 = 352
pub const VK_LIMITS_OFF_MAX_COMPUTE_SHARED_MEM: Int64 = 456
pub const VK_LIMITS_OFF_MAX_COMPUTE_WG_COUNT_X: Int64 = 460
pub const VK_LIMITS_OFF_MAX_COMPUTE_WG_COUNT_Y: Int64 = 464
pub const VK_LIMITS_OFF_MAX_COMPUTE_WG_COUNT_Z: Int64 = 468
pub const VK_LIMITS_OFF_MAX_COMPUTE_WG_INVOC: Int64 = 472
pub const VK_LIMITS_OFF_MAX_COMPUTE_WG_SIZE_X: Int64 = 476
pub const VK_LIMITS_OFF_MAX_COMPUTE_WG_SIZE_Y: Int64 = 480
pub const VK_LIMITS_OFF_MAX_COMPUTE_WG_SIZE_Z: Int64 = 484
pub const VK_LIMITS_OFF_MIN_MEM_MAP_ALIGN: Int64 = 544
pub const VK_LIMITS_OFF_MIN_TEXEL_BUF_ALIGN: Int64 = 552
pub const VK_LIMITS_OFF_MIN_UBO_ALIGN: Int64 = 560
pub const VK_LIMITS_OFF_MIN_SSBO_ALIGN: Int64 = 568
pub const VK_LIMITS_OFF_TIMESTAMP_PERIOD: Int64 = 664
pub const VK_LIMITS_OFF_NON_COHERENT_ATOM_SIZE: Int64 = 784

# `VkPhysicalDeviceDriverProperties` / `VkPhysicalDeviceIDProperties` payload offsets (relative to payload start)
pub const VK_DRV_PROPS_OFF_DRIVER_ID: Int64 = 0
pub const VK_DRV_PROPS_OFF_DRIVER_NAME: Int64 = 4
pub const VK_DRV_PROPS_OFF_DRIVER_INFO: Int64 = 260
pub const VK_DRV_PROPS_OFF_CONFORMANCE_VER: Int64 = 516
pub const VK_ID_PROPS_OFF_DEVICE_UUID: Int64 = 0
pub const VK_ID_PROPS_OFF_DRIVER_UUID: Int64 = 16

# `VkPhysicalDeviceFeatures` (220B) & `VkPhysicalDeviceMemoryProperties` (520B)
pub const VK_PHYS_FEATURES_SIZE: UInt64 = 220_u64
pub const VK_PHYS_MEM_PROPS_SIZE: UInt64 = 520_u64
pub const VK_PHYS_MEM_OFF_TYPE_COUNT: Int64 = 0
pub const VK_PHYS_MEM_OFF_TYPES: Int64 = 4
pub const VK_PHYS_MEM_TYPE_STRIDE: Int64 = 8
pub const VK_PHYS_MEM_TYPE_OFF_FLAGS: Int64 = 0
pub const VK_PHYS_MEM_TYPE_OFF_HEAP_IDX: Int64 = 4
pub const VK_PHYS_MEM_OFF_HEAP_COUNT: Int64 = 260
pub const VK_PHYS_MEM_OFF_HEAPS: Int64 = 264
pub const VK_PHYS_MEM_HEAP_STRIDE: Int64 = 16
pub const VK_PHYS_MEM_HEAP_OFF_SIZE: Int64 = 0
pub const VK_PHYS_MEM_HEAP_OFF_FLAGS: Int64 = 8

# `VkQueueFamilyProperties` (24B = 6 x u32)
pub const VK_QF_PROPS_STRIDE: Int64 = 24
pub const VK_QF_OFF_FLAGS: Int64 = 0
pub const VK_QF_OFF_COUNT: Int64 = 4
pub const VK_QF_OFF_TIMESTAMP_BITS: Int64 = 8
pub const VK_QF_OFF_GRAN_X: Int64 = 12
pub const VK_QF_OFF_GRAN_Y: Int64 = 16
pub const VK_QF_OFF_GRAN_Z: Int64 = 20

# Memory allocation, mapping, flush/invalidate, buffer, bind, fence, copy, and requirements offsets
pub const VK_ALLOC_INFO_OFF_SIZE: Int64 = 0
pub const VK_ALLOC_INFO_OFF_MEM_TYPE_IDX: Int64 = 8
pub const VK_MAP_INFO_OFF_MEMORY: Int64 = 8
pub const VK_MAP_INFO_OFF_OFFSET: Int64 = 16
pub const VK_MAP_INFO_OFF_SIZE: Int64 = 24
pub const VK_MAPPED_RANGE_PAYLOAD_SIZE: Int64 = 24
pub const VK_MAPPED_RANGE_OFF_MEMORY: Int64 = 0
pub const VK_MAPPED_RANGE_OFF_OFFSET: Int64 = 8
pub const VK_MAPPED_RANGE_OFF_SIZE: Int64 = 16
pub const VK_BUF_CI_OFF_FLAGS: Int64 = 0
pub const VK_BUF_CI_OFF_SIZE: Int64 = 8
pub const VK_BUF_CI_OFF_USAGE: Int64 = 16
pub const VK_BUF_CI_OFF_SHARING_MODE: Int64 = 20
pub const VK_BIND_BUF_PAYLOAD_SIZE: Int64 = 24
pub const VK_BIND_BUF_OFF_BUFFER: Int64 = 0
pub const VK_BIND_BUF_OFF_MEMORY: Int64 = 8
pub const VK_BIND_BUF_OFF_MEMORY_OFF: Int64 = 16
pub const VK_FENCE_CI_OFF_FLAGS: Int64 = 0
pub const VK_FENCE_CREATE_SIGNALED_BIT: UInt32 = 1_u32
pub const VK_BUFFER_COPY_STRIDE: Int64 = 24
pub const VK_BUFFER_COPY_OFF_SRC: Int64 = 0
pub const VK_BUFFER_COPY_OFF_DST: Int64 = 8
pub const VK_BUFFER_COPY_OFF_SIZE: Int64 = 16
pub const VK_MEM_REQS_OFF_SIZE: Int64 = 0
pub const VK_MEM_REQS_OFF_ALIGN: Int64 = 8
pub const VK_MEM_REQS_OFF_TYPE_BITS: Int64 = 16
pub const VK_CMD_ALLOC_OFF_COUNT_REL: Int64 = 12 # after sType+pNext: commandPool(8)+level(4)

# WSI Surface Capabilities, Formats, Present Modes, and Format/Image Properties
pub const VK_SURF_CAPS_OFF_MIN_IMG_COUNT: Int64 = 0
pub const VK_SURF_CAPS_OFF_MAX_IMG_COUNT: Int64 = 4
pub const VK_SURF_CAPS_OFF_CUR_EXT_W: Int64 = 8
pub const VK_SURF_CAPS_OFF_CUR_EXT_H: Int64 = 12
pub const VK_SURF_CAPS_OFF_MIN_EXT_W: Int64 = 16
pub const VK_SURF_CAPS_OFF_MIN_EXT_H: Int64 = 20
pub const VK_SURF_CAPS_OFF_MAX_EXT_W: Int64 = 24
pub const VK_SURF_CAPS_OFF_MAX_EXT_H: Int64 = 28
pub const VK_SURF_CAPS_OFF_MAX_LAYERS: Int64 = 32
pub const VK_SURF_CAPS_OFF_TRANSFORMS: Int64 = 36
pub const VK_SURF_CAPS_OFF_CUR_TRANSFORM: Int64 = 40
pub const VK_SURF_CAPS_OFF_COMPOSITE_ALPHA: Int64 = 44
pub const VK_SURF_CAPS_OFF_USAGE_FLAGS: Int64 = 48
pub const VK_SURF_FMT_STRIDE: Int64 = 8
pub const VK_SURF_FMT_OFF_FORMAT: Int64 = 0
pub const VK_SURF_FMT_OFF_COLOR_SPACE: Int64 = 4
pub const VK_FORMAT_B8G8R8A8_UNORM: UInt32 = 44_u32
pub const VK_FORMAT_B8G8R8A8_SRGB: UInt32 = 50_u32
pub const VK_PRESENT_MODE_IMMEDIATE: UInt32 = 0_u32
pub const VK_PRESENT_MODE_MAILBOX: UInt32 = 1_u32
pub const VK_PRESENT_MODE_FIFO: UInt32 = 2_u32
pub const VK_FMT_PROPS_OFF_LINEAR: Int64 = 0
pub const VK_FMT_PROPS_OFF_OPTIMAL: Int64 = 4
pub const VK_FMT_PROPS_OFF_BUFFER: Int64 = 8
pub const VK_IMG_FMT_PROPS_OFF_MAX_W: Int64 = 0
pub const VK_IMG_FMT_PROPS_OFF_MAX_H: Int64 = 4
pub const VK_IMG_FMT_PROPS_OFF_MAX_D: Int64 = 8
pub const VK_IMG_FMT_PROPS_OFF_MAX_MIPS: Int64 = 12
pub const VK_IMG_FMT_PROPS_OFF_MAX_LAYERS: Int64 = 16
pub const VK_IMG_FMT_PROPS_OFF_SAMPLES: Int64 = 20
pub const VK_IMG_FMT_PROPS_OFF_MAX_SIZE: Int64 = 24

# Compute pipeline, shader module, descriptor set layout/pool/alloc/write, and pipeline layout (LP64)
# All payload offsets below are relative to payload start `vk_chain_payload_offset(ptr_size)`!
pub const VK_SHADER_MOD_CI_OFF_CODE_SIZE: Int64 = 8    # flags(4)+pad(4), codeSize(8)
pub const VK_SHADER_MOD_CI_OFF_PCODE: Int64 = 16       # pCode(ptr)
pub const VK_DSL_CI_OFF_BINDING_COUNT: Int64 = 4       # flags(4), bindingCount(4)
pub const VK_DSL_CI_OFF_PBINDINGS: Int64 = 8           # pBindings(ptr)
pub const VK_DSL_BINDING_STRIDE: Int64 = 24            # binding(4), type(4), count(4), stages(4), pImmut(8)
pub const VK_DSL_BINDING_OFF_BINDING: Int64 = 0
pub const VK_DSL_BINDING_OFF_TYPE: Int64 = 4
pub const VK_DSL_BINDING_OFF_COUNT: Int64 = 8
pub const VK_DSL_BINDING_OFF_STAGES: Int64 = 12
pub const VK_DP_CI_OFF_MAX_SETS: Int64 = 4             # flags(4), maxSets(4)
pub const VK_DP_CI_OFF_POOL_SIZE_COUNT: Int64 = 8      # poolSizeCount(4)+pad(4)
pub const VK_DP_CI_OFF_PPOOL_SIZES: Int64 = 16         # pPoolSizes(ptr)
pub const VK_DP_SIZE_OFF_TYPE: Int64 = 0               # type(4), descriptorCount(4)
pub const VK_DP_SIZE_OFF_COUNT: Int64 = 4
pub const VK_DS_ALLOC_OFF_POOL: Int64 = 0              # descriptorPool(8)
pub const VK_DS_ALLOC_OFF_SET_COUNT: Int64 = 8         # descriptorSetCount(4)+pad(4)
pub const VK_DS_ALLOC_OFF_PSET_LAYOUTS: Int64 = 16     # pSetLayouts(ptr)
pub const VK_WRITE_DS_STRIDE: Int64 = 64               # LP64 VkWriteDescriptorSet (64B)
pub const VK_WRITE_DS_OFF_DST_SET: Int64 = 0           # dstSet(8)
pub const VK_WRITE_DS_OFF_DST_BINDING: Int64 = 8       # dstBinding(4)
pub const VK_WRITE_DS_OFF_DESC_COUNT: Int64 = 16       # descriptorCount(4)
pub const VK_WRITE_DS_OFF_DESC_TYPE: Int64 = 20        # descriptorType(4)
pub const VK_WRITE_DS_OFF_PBUF_INFO: Int64 = 32        # pImageInfo(8), pBufferInfo(8)
pub const VK_DESC_BUF_INFO_OFF_BUFFER: Int64 = 0       # buffer(8), offset(8), range(8)
pub const VK_DESC_BUF_INFO_OFF_OFFSET: Int64 = 8
pub const VK_DESC_BUF_INFO_OFF_RANGE: Int64 = 16
pub const VK_PL_CI_OFF_SET_LAYOUT_COUNT: Int64 = 4     # flags(4), setLayoutCount(4)
pub const VK_PL_CI_OFF_PSET_LAYOUTS: Int64 = 8         # pSetLayouts(ptr)
pub const VK_PL_CI_OFF_PUSH_COUNT: Int64 = 16          # pushConstantRangeCount(4)+pad(4)
pub const VK_PL_CI_OFF_PPUSH_RANGES: Int64 = 24        # pPushConstantRanges(ptr)
pub const VK_PUSH_RANGE_OFF_STAGES: Int64 = 0          # stageFlags(4), offset(4), size(4)
pub const VK_PUSH_RANGE_OFF_SIZE: Int64 = 8
# VkComputePipelineCreateInfo (LP64: sType+pNext=16, flags(4)+pad(4)=24, stage(48B: 24..72), layout(72), base(80), idx(88))
pub const VK_COMPUTE_PIPE_CI_STRIDE: Int64 = 96
pub const VK_COMPUTE_PIPE_CI_OFF_STAGE_MODULE: Int64 = 32  # relative to payload start: 8 + 24 (stage.module)
pub const VK_COMPUTE_PIPE_CI_OFF_STAGE_PNAME: Int64 = 40   # relative to payload start: 8 + 32 (stage.pName)
pub const VK_COMPUTE_PIPE_CI_OFF_LAYOUT: Int64 = 56        # relative to payload start: 8 + 48 (layout)

# VkImageCreateInfo, VkImageViewCreateInfo, VkSamplerCreateInfo (LP64, relative to payload start = 16)
pub const VK_IMG_CI_OFF_FLAGS: Int64 = 0
pub const VK_IMG_CI_OFF_TYPE: Int64 = 4
pub const VK_IMG_CI_OFF_FORMAT: Int64 = 8
pub const VK_IMG_CI_OFF_EXTENT_W: Int64 = 12
pub const VK_IMG_CI_OFF_EXTENT_H: Int64 = 16
pub const VK_IMG_CI_OFF_EXTENT_D: Int64 = 20
pub const VK_IMG_CI_OFF_MIP_LEVELS: Int64 = 24
pub const VK_IMG_CI_OFF_ARRAY_LAYERS: Int64 = 28
pub const VK_IMG_CI_OFF_SAMPLES: Int64 = 32
pub const VK_IMG_CI_OFF_TILING: Int64 = 36
pub const VK_IMG_CI_OFF_USAGE: Int64 = 40
pub const VK_BIND_IMG_STRIDE: Int64 = 40
pub const VK_BIND_IMG_OFF_IMAGE: Int64 = 0
pub const VK_BIND_IMG_OFF_MEMORY: Int64 = 8
pub const VK_BIND_IMG_OFF_MEMORY_OFF: Int64 = 16
pub const VK_IV_CI_OFF_IMAGE: Int64 = 8
pub const VK_IV_CI_OFF_FORMAT: Int64 = 20
pub const VK_IV_CI_OFF_ASPECT: Int64 = 40
pub const VK_SAMP_CI_OFF_MAG: Int64 = 4
pub const VK_SAMP_CI_OFF_MIN: Int64 = 8
pub const VK_SAMP_CI_OFF_ADDR_U: Int64 = 16
pub const VK_WRITE_DS_OFF_PIMG_INFO: Int64 = 24
pub const VK_DESC_IMG_INFO_OFF_SAMPLER: Int64 = 0
pub const VK_DESC_IMG_INFO_OFF_IMAGE_VIEW: Int64 = 8
pub const VK_DESC_IMG_INFO_OFF_IMAGE_LAYOUT: Int64 = 16

# RenderPass, Framebuffer, GraphicsPipeline, QueryPool, Semaphore, Submit (LP64, relative to payload start)
pub const VK_RP_CI_OFF_ATT_COUNT: Int64 = 4
pub const VK_RP_CI_OFF_PATT: Int64 = 8
pub const VK_ATT_DESC_OFF_FORMAT: Int64 = 4
pub const VK_ATT_DESC_OFF_FINAL_LAYOUT: Int64 = 32
pub const VK_ATT_DESC2_OFF_FORMAT: Int64 = 20
pub const VK_ATT_DESC2_OFF_FINAL_LAYOUT: Int64 = 48
pub const VK_FB_CI_OFF_RP: Int64 = 8
pub const VK_FB_CI_OFF_ATT_COUNT: Int64 = 16
pub const VK_FB_CI_OFF_PATT: Int64 = 24
pub const VK_FB_CI_OFF_WIDTH: Int64 = 32
pub const VK_FB_CI_OFF_HEIGHT: Int64 = 36
pub const VK_GFX_PIPE_CI_STRIDE: Int64 = 144
pub const VK_GFX_PIPE_CI_OFF_STAGE_COUNT: Int64 = 4
pub const VK_GFX_PIPE_CI_OFF_PSTAGES: Int64 = 8
pub const VK_GFX_PIPE_CI_OFF_LAYOUT: Int64 = 88
pub const VK_GFX_PIPE_CI_OFF_RP: Int64 = 96
pub const VK_SHADER_STAGE_CI_STRIDE: Int64 = 48
pub const VK_SHADER_STAGE_CI_OFF_STAGE: Int64 = 20
pub const VK_SHADER_STAGE_CI_OFF_MODULE: Int64 = 24
pub const VK_SHADER_STAGE_CI_OFF_PNAME: Int64 = 32
pub const VK_QP_CI_OFF_TYPE: Int64 = 4
pub const VK_QP_CI_OFF_COUNT: Int64 = 8
pub const VK_SEM_TYPE_CI_OFF_TYPE: Int64 = 0
pub const VK_SEM_TYPE_CI_OFF_INIT_VAL: Int64 = 8
pub const VK_SEM_SIG_OFF_SEM: Int64 = 0
pub const VK_SEM_SIG_OFF_VAL: Int64 = 8
pub const VK_SEM_WAIT_OFF_FLAGS: Int64 = 0
pub const VK_SEM_WAIT_OFF_COUNT: Int64 = 4
pub const VK_SEM_WAIT_OFF_PSEMS: Int64 = 8
pub const VK_SEM_WAIT_OFF_PVALS: Int64 = 16

# VkSubmitInfo / VkSubmitInfo2 / VkTimelineSemaphoreSubmitInfo
pub const VK_SUBMIT_INFO_STRIDE: Int64 = 72
pub const VK_SUBMIT_OFF_WAIT_CNT: Int64 = 0
pub const VK_SUBMIT_OFF_PWAIT_SEMS: Int64 = 8
pub const VK_SUBMIT_OFF_PWAIT_STAGES: Int64 = 16
pub const VK_SUBMIT_OFF_CB_CNT: Int64 = 24
pub const VK_SUBMIT_OFF_PCBS: Int64 = 32
pub const VK_SUBMIT_OFF_SIG_CNT: Int64 = 40
pub const VK_SUBMIT_OFF_PSIG_SEMS: Int64 = 48
pub const VK_TL_SUBMIT_OFF_WAIT_CNT: Int64 = 0
pub const VK_TL_SUBMIT_OFF_PWAIT_VALS: Int64 = 8
pub const VK_TL_SUBMIT_OFF_SIG_CNT: Int64 = 16
pub const VK_TL_SUBMIT_OFF_PSIG_VALS: Int64 = 24
pub const VK_SUBMIT2_INFO_STRIDE: Int64 = 64
pub const VK_SUBMIT2_OFF_WAIT_CNT: Int64 = 4
pub const VK_SUBMIT2_OFF_PWAIT_INFOS: Int64 = 8
pub const VK_SUBMIT2_OFF_CB_CNT: Int64 = 16
pub const VK_SUBMIT2_OFF_PCB_INFOS: Int64 = 24
pub const VK_SUBMIT2_OFF_SIG_CNT: Int64 = 32
pub const VK_SUBMIT2_OFF_PSIG_INFOS: Int64 = 40
pub const VK_SEM_SUBMIT_INFO_STRIDE: Int64 = 48
pub const VK_SEM_SUBMIT_OFF_SEM: Int64 = 0
pub const VK_SEM_SUBMIT_OFF_VAL: Int64 = 8
pub const VK_SEM_SUBMIT_OFF_STAGE: Int64 = 16
pub const VK_CB_SUBMIT_INFO_STRIDE: Int64 = 32
pub const VK_CB_SUBMIT_OFF_CB: Int64 = 0

# Copy, Blit, Barrier, DependencyInfo & RenderPassBeginInfo (LP64)
pub const VK_BIC_STRIDE: Int64 = 56
pub const VK_BIC_OFF_ASPECT: Int64 = 16
pub const VK_BIC_OFF_EXTENT_W: Int64 = 44
pub const VK_BIC_OFF_EXTENT_H: Int64 = 48
pub const VK_BIC2_STRIDE: Int64 = 72
pub const VK_BIC2_OFF_ASPECT: Int64 = 32
pub const VK_BIC2_OFF_EXTENT_W: Int64 = 60
pub const VK_BIC2_OFF_EXTENT_H: Int64 = 64
pub const VK_IMG_COPY_STRIDE: Int64 = 68
pub const VK_IMG_COPY_OFF_ASPECT: Int64 = 0
pub const VK_IMG_COPY_OFF_EXTENT_W: Int64 = 56
pub const VK_IMG_COPY_OFF_EXTENT_H: Int64 = 60
pub const VK_IMG_BLIT_STRIDE: Int64 = 80
pub const VK_IMG_BLIT_OFF_ASPECT: Int64 = 0
pub const VK_IMG_BLIT_OFF_SRC1_X: Int64 = 28
pub const VK_IMG_BLIT_OFF_SRC1_Y: Int64 = 32
pub const VK_IMG_BLIT_OFF_DST1_X: Int64 = 68
pub const VK_IMG_BLIT_OFF_DST1_Y: Int64 = 72
pub const VK_MEM_BAR_STRIDE: Int64 = 24
pub const VK_MEM_BAR_OFF_SRC_AC: Int64 = 0
pub const VK_MEM_BAR_OFF_DST_AC: Int64 = 4
pub const VK_IMG_BAR_STRIDE: Int64 = 72
pub const VK_IMG_BAR_OFF_SRC_AC: Int64 = 0
pub const VK_IMG_BAR_OFF_DST_AC: Int64 = 4
pub const VK_IMG_BAR_OFF_OLD_LAY: Int64 = 8
pub const VK_IMG_BAR_OFF_NEW_LAY: Int64 = 12
pub const VK_IMG_BAR_OFF_IMG: Int64 = 24
pub const VK_DEP_INFO_OFF_MEM_CNT: Int64 = 4
pub const VK_DEP_INFO_OFF_PMEM: Int64 = 8
pub const VK_DEP_INFO_OFF_IMG_CNT: Int64 = 32
pub const VK_DEP_INFO_OFF_PIMG: Int64 = 40
pub const VK_MEM_BAR2_STRIDE: Int64 = 48
pub const VK_MEM_BAR2_OFF_SRC_ST: Int64 = 0
pub const VK_MEM_BAR2_OFF_SRC_AC: Int64 = 8
pub const VK_MEM_BAR2_OFF_DST_ST: Int64 = 16
pub const VK_MEM_BAR2_OFF_DST_AC: Int64 = 24
pub const VK_IMG_BAR2_STRIDE: Int64 = 96
pub const VK_IMG_BAR2_OFF_SRC_ST: Int64 = 0
pub const VK_IMG_BAR2_OFF_SRC_AC: Int64 = 8
pub const VK_IMG_BAR2_OFF_DST_ST: Int64 = 16
pub const VK_IMG_BAR2_OFF_DST_AC: Int64 = 24
pub const VK_IMG_BAR2_OFF_OLD_LAY: Int64 = 32
pub const VK_IMG_BAR2_OFF_NEW_LAY: Int64 = 36
pub const VK_IMG_BAR2_OFF_IMG: Int64 = 48
pub const VK_RP_BEGIN_OFF_RP: Int64 = 0
pub const VK_RP_BEGIN_OFF_FB: Int64 = 8
pub const VK_RP_BEGIN_OFF_EXT_W: Int64 = 24
pub const VK_RP_BEGIN_OFF_EXT_H: Int64 = 28
pub const VK_RP_BEGIN_OFF_CLR_CNT: Int64 = 32
pub const VK_RP_BEGIN_OFF_PCLRS: Int64 = 40
pub const VK_COPY_BUF2_OFF_SRC: Int64 = 0
pub const VK_COPY_BUF2_OFF_DST: Int64 = 8
pub const VK_COPY_BUF2_OFF_CNT: Int64 = 16
pub const VK_COPY_BUF2_OFF_PREG: Int64 = 24
pub const VK_BUF_COPY2_STRIDE: Int64 = 40
pub const VK_COPY_BTI2_OFF_SRC: Int64 = 0
pub const VK_COPY_BTI2_OFF_DST: Int64 = 8
pub const VK_COPY_BTI2_OFF_LAY: Int64 = 16
pub const VK_COPY_BTI2_OFF_CNT: Int64 = 20
pub const VK_COPY_BTI2_OFF_PREG: Int64 = 24
pub const VK_COPY_ITB2_OFF_SRC: Int64 = 0
pub const VK_COPY_ITB2_OFF_LAY: Int64 = 8
pub const VK_COPY_ITB2_OFF_DST: Int64 = 16
pub const VK_COPY_ITB2_OFF_CNT: Int64 = 24
pub const VK_COPY_ITB2_OFF_PREG: Int64 = 32

# Formally verified safe BulkArena chunk size bounded by half of min(g2h_cap, h2g_cap) minus 256B header headroom.
pub verified total def vk_shm_safe_chunk_bytes(g2h_cap: UInt64, h2g_cap: UInt64) -> res: UInt64
  ensures res >= 4096_u64
  ensures res <= 4194304_u64

  m = if g2h_cap < h2g_cap then g2h_cap else h2g_cap end
  half = m / 2_u64
  raw = if half > 256_u64 then half - 256_u64 else 4096_u64 end
  if raw < 4096_u64
    4096_u64
  elsif raw > 4194304_u64
    4194304_u64
  else
    raw
  end
end

# ============================================================================
# Architecture-Aware Vulkan pNext Chain Header Offsets (ILP32 vs LP64)
# ============================================================================

# Byte offset of `pNext` inside any `VkBaseInStructure` / `VkBaseOutStructure` (4B on ILP32, 8B on LP64).
pub verified total def vk_pnext_offset(ptr_size: UInt64) -> res: Int64
  requires ptr_size == 4_u64 || ptr_size == 8_u64
  ensures  res == 4 || res == 8
  ensures  (ptr_size == 4_u64 ==> res == 4)
  ensures  (ptr_size == 8_u64 ==> res == 8)

  if ptr_size == 4_u64 then 4 else 8 end
end

# Byte offset of the first payload field after `{ sType, pNext }` (8B on ILP32, 16B on LP64).
pub verified total def vk_chain_payload_offset(ptr_size: UInt64) -> res: Int64
  requires ptr_size == 4_u64 || ptr_size == 8_u64
  ensures  res == 8 || res == 16
  ensures  (ptr_size == 4_u64 ==> res == 8)
  ensures  (ptr_size == 8_u64 ==> res == 16)

  if ptr_size == 4_u64 then 8 else 16 end
end

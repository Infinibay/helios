//! Core Vulkan 1.0/1.1/1.2/1.3 feature bitmask constants (`f10_bit`..`f13_bit`).

/// Bit positions for `PhysicalDeviceSnapshot::features10_bits` (55 Vulkan 1.0 core features).
pub mod f10_bit {
    pub const ROBUST_BUFFER_ACCESS: u64 = 1 << 0;
    pub const FULL_DRAW_INDEX_UINT32: u64 = 1 << 1;
    pub const IMAGE_CUBE_ARRAY: u64 = 1 << 2;
    pub const INDEPENDENT_BLEND: u64 = 1 << 3;
    pub const GEOMETRY_SHADER: u64 = 1 << 4;
    pub const TESSELLATION_SHADER: u64 = 1 << 5;
    pub const SAMPLE_RATE_SHADING: u64 = 1 << 6;
    pub const DUAL_SRC_BLEND: u64 = 1 << 7;
    pub const LOGIC_OP: u64 = 1 << 8;
    pub const MULTI_DRAW_INDIRECT: u64 = 1 << 9;
    pub const DRAW_INDIRECT_FIRST_INSTANCE: u64 = 1 << 10;
    pub const DEPTH_CLAMP: u64 = 1 << 11;
    pub const DEPTH_BIAS_CLAMP: u64 = 1 << 12;
    pub const FILL_MODE_NON_SOLID: u64 = 1 << 13;
    pub const DEPTH_BOUNDS: u64 = 1 << 14;
    pub const WIDE_LINES: u64 = 1 << 15;
    pub const LARGE_POINTS: u64 = 1 << 16;
    pub const ALPHA_TO_ONE: u64 = 1 << 17;
    pub const MULTI_VIEWPORT: u64 = 1 << 18;
    pub const SAMPLER_ANISOTROPY: u64 = 1 << 19;
    pub const TEXTURE_COMPRESSION_ETC2: u64 = 1 << 20;
    pub const TEXTURE_COMPRESSION_ASTC_LDR: u64 = 1 << 21;
    pub const TEXTURE_COMPRESSION_BC: u64 = 1 << 22;
    pub const OCCLUSION_QUERY_PRECISE: u64 = 1 << 23;
    pub const PIPELINE_STATISTICS_QUERY: u64 = 1 << 24;
    pub const VERTEX_PIPELINE_STORES_AND_ATOMICS: u64 = 1 << 25;
    pub const FRAGMENT_STORES_AND_ATOMICS: u64 = 1 << 26;
    pub const SHADER_TESSELLATION_AND_GEOMETRY_POINT_SIZE: u64 = 1 << 27;
    pub const SHADER_IMAGE_GATHER_EXTENDED: u64 = 1 << 28;
    pub const SHADER_STORAGE_IMAGE_EXTENDED_FORMATS: u64 = 1 << 29;
    pub const SHADER_STORAGE_IMAGE_MULTISAMPLE: u64 = 1 << 30;
    pub const SHADER_STORAGE_IMAGE_READ_WITHOUT_FORMAT: u64 = 1 << 31;
    pub const SHADER_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u64 = 1 << 32;
    pub const SHADER_UNIFORM_BUFFER_ARRAY_DYNAMIC_INDEXING: u64 = 1 << 33;
    pub const SHADER_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING: u64 = 1 << 34;
    pub const SHADER_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING: u64 = 1 << 35;
    pub const SHADER_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING: u64 = 1 << 36;
    pub const SHADER_CLIP_DISTANCE: u64 = 1 << 37;
    pub const SHADER_CULL_DISTANCE: u64 = 1 << 38;
    pub const SHADER_FLOAT64: u64 = 1 << 39;
    pub const SHADER_INT64: u64 = 1 << 40;
    pub const SHADER_INT16: u64 = 1 << 41;
    pub const SHADER_RESOURCE_RESIDENCY: u64 = 1 << 42;
    pub const SHADER_RESOURCE_MIN_LOD: u64 = 1 << 43;
    pub const SPARSE_BINDING: u64 = 1 << 44;
    pub const SPARSE_RESIDENCY_BUFFER: u64 = 1 << 45;
    pub const SPARSE_RESIDENCY_IMAGE2D: u64 = 1 << 46;
    pub const SPARSE_RESIDENCY_IMAGE3D: u64 = 1 << 47;
    pub const SPARSE_RESIDENCY_2_SAMPLES: u64 = 1 << 48;
    pub const SPARSE_RESIDENCY_4_SAMPLES: u64 = 1 << 49;
    pub const SPARSE_RESIDENCY_8_SAMPLES: u64 = 1 << 50;
    pub const SPARSE_RESIDENCY_16_SAMPLES: u64 = 1 << 51;
    pub const SPARSE_RESIDENCY_ALIASED: u64 = 1 << 52;
    pub const VARIABLE_MULTISAMPLE_RATE: u64 = 1 << 53;
    pub const INHERITED_QUERIES: u64 = 1 << 54;
}

/// Bit positions for `PhysicalDeviceSnapshot::features11_bits` (12 Vulkan 1.1 features).
pub mod f11_bit {
    pub const STORAGE_BUFFER_16BIT_ACCESS: u32 = 1 << 0;
    pub const UNIFORM_AND_STORAGE_BUFFER_16BIT_ACCESS: u32 = 1 << 1;
    pub const STORAGE_PUSH_CONSTANT_16: u32 = 1 << 2;
    pub const STORAGE_INPUT_OUTPUT_16: u32 = 1 << 3;
    pub const MULTIVIEW: u32 = 1 << 4;
    pub const MULTIVIEW_GEOMETRY_SHADER: u32 = 1 << 5;
    pub const MULTIVIEW_TESSELLATION_SHADER: u32 = 1 << 6;
    pub const VARIABLE_POINTERS_STORAGE_BUFFER: u32 = 1 << 7;
    pub const VARIABLE_POINTERS: u32 = 1 << 8;
    pub const PROTECTED_MEMORY: u32 = 1 << 9;
    pub const SAMPLER_YCBCR_CONVERSION: u32 = 1 << 10;
    pub const SHADER_DRAW_PARAMETERS: u32 = 1 << 11;
}

/// Bit positions for `PhysicalDeviceSnapshot::features12_bits` (47 Vulkan 1.2 features).
pub mod f12_bit {
    pub const SAMPLER_MIRROR_CLAMP_TO_EDGE: u64 = 1 << 0;
    pub const DRAW_INDIRECT_COUNT: u64 = 1 << 1;
    pub const STORAGE_BUFFER_8BIT_ACCESS: u64 = 1 << 2;
    pub const UNIFORM_AND_STORAGE_BUFFER_8BIT_ACCESS: u64 = 1 << 3;
    pub const STORAGE_PUSH_CONSTANT_8: u64 = 1 << 4;
    pub const SHADER_BUFFER_INT64_ATOMICS: u64 = 1 << 5;
    pub const SHADER_SHARED_INT64_ATOMICS: u64 = 1 << 6;
    pub const SHADER_FLOAT16: u64 = 1 << 7;
    pub const SHADER_INT8: u64 = 1 << 8;
    pub const DESCRIPTOR_INDEXING: u64 = 1 << 9;
    pub const SHADER_INPUT_ATTACHMENT_ARRAY_DYNAMIC_INDEXING: u64 = 1 << 10;
    pub const SHADER_UNIFORM_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING: u64 = 1 << 11;
    pub const SHADER_STORAGE_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING: u64 = 1 << 12;
    pub const SHADER_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u64 = 1 << 13;
    pub const SHADER_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u64 = 1 << 14;
    pub const SHADER_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u64 = 1 << 15;
    pub const SHADER_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING: u64 = 1 << 16;
    pub const SHADER_INPUT_ATTACHMENT_ARRAY_NON_UNIFORM_INDEXING: u64 = 1 << 17;
    pub const SHADER_UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u64 = 1 << 18;
    pub const SHADER_STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING: u64 = 1 << 19;
    pub const DESCRIPTOR_BINDING_UNIFORM_BUFFER_UPDATE_AFTER_BIND: u64 = 1 << 20;
    pub const DESCRIPTOR_BINDING_SAMPLED_IMAGE_UPDATE_AFTER_BIND: u64 = 1 << 21;
    pub const DESCRIPTOR_BINDING_STORAGE_IMAGE_UPDATE_AFTER_BIND: u64 = 1 << 22;
    pub const DESCRIPTOR_BINDING_STORAGE_BUFFER_UPDATE_AFTER_BIND: u64 = 1 << 23;
    pub const DESCRIPTOR_BINDING_UNIFORM_TEXEL_BUFFER_UPDATE_AFTER_BIND: u64 = 1 << 24;
    pub const DESCRIPTOR_BINDING_STORAGE_TEXEL_BUFFER_UPDATE_AFTER_BIND: u64 = 1 << 25;
    pub const DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING: u64 = 1 << 26;
    pub const DESCRIPTOR_BINDING_PARTIALLY_BOUND: u64 = 1 << 27;
    pub const DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT: u64 = 1 << 28;
    pub const RUNTIME_DESCRIPTOR_ARRAY: u64 = 1 << 29;
    pub const SAMPLER_FILTER_MINMAX: u64 = 1 << 30;
    pub const SCALAR_BLOCK_LAYOUT: u64 = 1 << 31;
    pub const IMAGELESS_FRAMEBUFFER: u64 = 1 << 32;
    pub const UNIFORM_BUFFER_STANDARD_LAYOUT: u64 = 1 << 33;
    pub const SHADER_SUBGROUP_EXTENDED_TYPES: u64 = 1 << 34;
    pub const SEPARATE_DEPTH_STENCIL_LAYOUTS: u64 = 1 << 35;
    pub const HOST_QUERY_RESET: u64 = 1 << 36;
    pub const TIMELINE_SEMAPHORE: u64 = 1 << 37;
    pub const BUFFER_DEVICE_ADDRESS: u64 = 1 << 38;
    pub const BUFFER_DEVICE_ADDRESS_CAPTURE_REPLAY: u64 = 1 << 39;
    pub const BUFFER_DEVICE_ADDRESS_MULTI_DEVICE: u64 = 1 << 40;
    pub const VULKAN_MEMORY_MODEL: u64 = 1 << 41;
    pub const VULKAN_MEMORY_MODEL_DEVICE_SCOPE: u64 = 1 << 42;
    pub const VULKAN_MEMORY_MODEL_AVAILABILITY_VISIBILITY_CHAINS: u64 = 1 << 43;
    pub const SHADER_OUTPUT_VIEWPORT_INDEX: u64 = 1 << 44;
    pub const SHADER_OUTPUT_LAYER: u64 = 1 << 45;
    pub const SUBGROUP_BROADCAST_DYNAMIC_ID: u64 = 1 << 46;
}

/// Bit positions for `PhysicalDeviceSnapshot::features13_bits` (15 Vulkan 1.3 features).
pub mod f13_bit {
    pub const ROBUST_IMAGE_ACCESS: u32 = 1 << 0;
    pub const INLINE_UNIFORM_BLOCK: u32 = 1 << 1;
    pub const DESCRIPTOR_BINDING_INLINE_UNIFORM_BLOCK_UPDATE_AFTER_BIND: u32 = 1 << 2;
    pub const PIPELINE_CREATION_CACHE_CONTROL: u32 = 1 << 3;
    pub const PRIVATE_DATA: u32 = 1 << 4;
    pub const SHADER_DEMOTE_TO_HELPER_INVOCATION: u32 = 1 << 5;
    pub const SHADER_TERMINATE_INVOCATION: u32 = 1 << 6;
    pub const SUBGROUP_SIZE_CONTROL: u32 = 1 << 7;
    pub const COMPUTE_FULL_SUBGROUPS: u32 = 1 << 8;
    pub const SYNCHRONIZATION2: u32 = 1 << 9;
    pub const TEXTURE_COMPRESSION_ASTC_HDR: u32 = 1 << 10;
    pub const SHADER_ZERO_INITIALIZE_WORKGROUP_MEMORY: u32 = 1 << 11;
    pub const DYNAMIC_RENDERING: u32 = 1 << 12;
    pub const SHADER_INTEGER_DOT_PRODUCT: u32 = 1 << 13;
    pub const MAINTENANCE4: u32 = 1 << 14;
}

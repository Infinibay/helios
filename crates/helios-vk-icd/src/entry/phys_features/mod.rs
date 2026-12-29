//! Physical device Vulkan 1.0–1.3 and extension feature queries (`vkGetPhysicalDeviceFeatures*`).

mod ext;

use crate::*;

pub(crate) fn fill_physical_device_features(
    snap: &PhysicalDeviceSnapshot,
) -> vk::PhysicalDeviceFeatures {
    if snap.has_core_feature_bits {
        let bits = snap.features10_bits;
        let bit = |m: u64| if (bits & m) != 0 { vk::TRUE } else { vk::FALSE };
        return vk::PhysicalDeviceFeatures {
            robust_buffer_access: bit(f10_bit::ROBUST_BUFFER_ACCESS),
            full_draw_index_uint32: bit(f10_bit::FULL_DRAW_INDEX_UINT32),
            image_cube_array: bit(f10_bit::IMAGE_CUBE_ARRAY),
            independent_blend: bit(f10_bit::INDEPENDENT_BLEND),
            geometry_shader: bit(f10_bit::GEOMETRY_SHADER),
            tessellation_shader: bit(f10_bit::TESSELLATION_SHADER),
            sample_rate_shading: bit(f10_bit::SAMPLE_RATE_SHADING),
            dual_src_blend: bit(f10_bit::DUAL_SRC_BLEND),
            logic_op: bit(f10_bit::LOGIC_OP),
            multi_draw_indirect: bit(f10_bit::MULTI_DRAW_INDIRECT),
            draw_indirect_first_instance: bit(f10_bit::DRAW_INDIRECT_FIRST_INSTANCE),
            depth_clamp: bit(f10_bit::DEPTH_CLAMP),
            depth_bias_clamp: bit(f10_bit::DEPTH_BIAS_CLAMP),
            fill_mode_non_solid: bit(f10_bit::FILL_MODE_NON_SOLID),
            depth_bounds: bit(f10_bit::DEPTH_BOUNDS),
            wide_lines: bit(f10_bit::WIDE_LINES),
            large_points: bit(f10_bit::LARGE_POINTS),
            alpha_to_one: bit(f10_bit::ALPHA_TO_ONE),
            multi_viewport: bit(f10_bit::MULTI_VIEWPORT),
            sampler_anisotropy: bit(f10_bit::SAMPLER_ANISOTROPY),
            texture_compression_etc2: bit(f10_bit::TEXTURE_COMPRESSION_ETC2),
            texture_compression_astc_ldr: bit(f10_bit::TEXTURE_COMPRESSION_ASTC_LDR),
            texture_compression_bc: bit(f10_bit::TEXTURE_COMPRESSION_BC),
            occlusion_query_precise: bit(f10_bit::OCCLUSION_QUERY_PRECISE),
            pipeline_statistics_query: bit(f10_bit::PIPELINE_STATISTICS_QUERY),
            vertex_pipeline_stores_and_atomics: bit(f10_bit::VERTEX_PIPELINE_STORES_AND_ATOMICS),
            fragment_stores_and_atomics: bit(f10_bit::FRAGMENT_STORES_AND_ATOMICS),
            shader_tessellation_and_geometry_point_size: bit(
                f10_bit::SHADER_TESSELLATION_AND_GEOMETRY_POINT_SIZE,
            ),
            shader_image_gather_extended: bit(f10_bit::SHADER_IMAGE_GATHER_EXTENDED),
            shader_storage_image_extended_formats: bit(
                f10_bit::SHADER_STORAGE_IMAGE_EXTENDED_FORMATS,
            ),
            shader_storage_image_multisample: bit(f10_bit::SHADER_STORAGE_IMAGE_MULTISAMPLE),
            shader_storage_image_read_without_format: bit(
                f10_bit::SHADER_STORAGE_IMAGE_READ_WITHOUT_FORMAT,
            ),
            shader_storage_image_write_without_format: bit(
                f10_bit::SHADER_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT,
            ),
            shader_uniform_buffer_array_dynamic_indexing: bit(
                f10_bit::SHADER_UNIFORM_BUFFER_ARRAY_DYNAMIC_INDEXING,
            ),
            shader_sampled_image_array_dynamic_indexing: bit(
                f10_bit::SHADER_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING,
            ),
            shader_storage_buffer_array_dynamic_indexing: bit(
                f10_bit::SHADER_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING,
            ),
            shader_storage_image_array_dynamic_indexing: bit(
                f10_bit::SHADER_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING,
            ),
            shader_clip_distance: bit(f10_bit::SHADER_CLIP_DISTANCE),
            shader_cull_distance: bit(f10_bit::SHADER_CULL_DISTANCE),
            shader_float64: bit(f10_bit::SHADER_FLOAT64),
            shader_int64: bit(f10_bit::SHADER_INT64),
            shader_int16: bit(f10_bit::SHADER_INT16),
            shader_resource_residency: bit(f10_bit::SHADER_RESOURCE_RESIDENCY),
            shader_resource_min_lod: bit(f10_bit::SHADER_RESOURCE_MIN_LOD),
            sparse_binding: bit(f10_bit::SPARSE_BINDING),
            sparse_residency_buffer: bit(f10_bit::SPARSE_RESIDENCY_BUFFER),
            sparse_residency_image2_d: bit(f10_bit::SPARSE_RESIDENCY_IMAGE2D),
            sparse_residency_image3_d: bit(f10_bit::SPARSE_RESIDENCY_IMAGE3D),
            sparse_residency2_samples: bit(f10_bit::SPARSE_RESIDENCY_2_SAMPLES),
            sparse_residency4_samples: bit(f10_bit::SPARSE_RESIDENCY_4_SAMPLES),
            sparse_residency8_samples: bit(f10_bit::SPARSE_RESIDENCY_8_SAMPLES),
            sparse_residency16_samples: bit(f10_bit::SPARSE_RESIDENCY_16_SAMPLES),
            sparse_residency_aliased: bit(f10_bit::SPARSE_RESIDENCY_ALIASED),
            variable_multisample_rate: bit(f10_bit::VARIABLE_MULTISAMPLE_RATE),
            inherited_queries: bit(f10_bit::INHERITED_QUERIES),
        };
    }
    vk::PhysicalDeviceFeatures {
        robust_buffer_access: vk::TRUE,
        full_draw_index_uint32: vk::TRUE,
        image_cube_array: vk::TRUE,
        independent_blend: vk::TRUE,
        geometry_shader: vk::TRUE,
        tessellation_shader: vk::TRUE,
        sample_rate_shading: vk::TRUE,
        dual_src_blend: vk::TRUE,
        logic_op: vk::TRUE,
        multi_draw_indirect: vk::TRUE,
        draw_indirect_first_instance: vk::TRUE,
        depth_clamp: vk::TRUE,
        depth_bias_clamp: vk::TRUE,
        fill_mode_non_solid: vk::TRUE,
        depth_bounds: vk::TRUE,
        wide_lines: vk::TRUE,
        large_points: vk::TRUE,
        alpha_to_one: vk::TRUE,
        multi_viewport: vk::TRUE,
        sampler_anisotropy: vk::TRUE,
        texture_compression_bc: vk::TRUE,
        occlusion_query_precise: vk::TRUE,
        pipeline_statistics_query: vk::TRUE,
        vertex_pipeline_stores_and_atomics: vk::TRUE,
        fragment_stores_and_atomics: vk::TRUE,
        shader_tessellation_and_geometry_point_size: vk::TRUE,
        shader_image_gather_extended: vk::TRUE,
        shader_storage_image_extended_formats: vk::TRUE,
        shader_storage_image_multisample: vk::TRUE,
        shader_storage_image_read_without_format: vk::TRUE,
        shader_storage_image_write_without_format: vk::TRUE,
        shader_uniform_buffer_array_dynamic_indexing: vk::TRUE,
        shader_sampled_image_array_dynamic_indexing: vk::TRUE,
        shader_storage_buffer_array_dynamic_indexing: vk::TRUE,
        shader_storage_image_array_dynamic_indexing: vk::TRUE,
        shader_clip_distance: vk::TRUE,
        shader_cull_distance: vk::TRUE,
        shader_float64: vk::TRUE,
        shader_int64: vk::TRUE,
        shader_int16: vk::TRUE,
        shader_resource_min_lod: vk::TRUE,
        variable_multisample_rate: vk::TRUE,
        inherited_queries: vk::TRUE,
        ..Default::default()
    }
}

pub(crate) unsafe extern "system" fn vk_get_physical_device_features(
    physical_device: vk::PhysicalDevice,
    p_features: *mut vk::PhysicalDeviceFeatures,
) {
    ffi_guard((), || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_features.is_null() {
            return;
        }
        // SAFETY: Both pointers verified non-null above.
        let pd = unsafe { &*raw };
        unsafe {
            *p_features = fill_physical_device_features(&pd.snapshot);
        }
    });
}

pub(crate) unsafe extern "system" fn vk_get_physical_device_features2(
    physical_device: vk::PhysicalDevice,
    p_features: *mut vk::PhysicalDeviceFeatures2<'_>,
) {
    ffi_guard((), || {
        let raw = physical_device.as_raw() as usize as *const IcdPhysicalDevice;
        if raw.is_null() || p_features.is_null() {
            return;
        }
        // SAFETY: Both pointers verified non-null above.
        let pd = unsafe { &*raw };
        let f2 = unsafe { &mut *p_features };
        f2.features = fill_physical_device_features(&pd.snapshot);
        let bda_flag = if pd.snapshot.bda_supported {
            vk::TRUE
        } else {
            vk::FALSE
        };
        let r2_flag = if pd.snapshot.robustness2_enabled {
            vk::TRUE
        } else {
            vk::FALSE
        };
        let ef = &pd.snapshot.ext_features;
        let b = |v: bool| if v { vk::TRUE } else { vk::FALSE };
        let has_core = pd.snapshot.has_core_feature_bits;
        let f11_b = |mask: u32, fallback: bool| {
            b(if has_core {
                (pd.snapshot.features11_bits & mask) != 0
            } else {
                fallback
            })
        };
        let f12_b = |mask: u64, fallback: bool| {
            b(if has_core {
                (pd.snapshot.features12_bits & mask) != 0
            } else {
                fallback
            })
        };
        let f13_b = |mask: u32, fallback: bool| {
            b(if has_core {
                (pd.snapshot.features13_bits & mask) != 0
            } else {
                fallback
            })
        };

        // SAFETY: Valid Vulkan `pNext` output chain.
        unsafe {
            if let Some(f11) = find_pnext_mut::<vk::PhysicalDeviceVulkan11Features<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
            ) {
                f11.storage_buffer16_bit_access = f11_b(f11_bit::STORAGE_BUFFER_16BIT_ACCESS, true);
                f11.uniform_and_storage_buffer16_bit_access = f11_b(
                    f11_bit::UNIFORM_AND_STORAGE_BUFFER_16BIT_ACCESS,
                    ef.uniform_and_storage_buffer_16bit_access,
                );
                f11.storage_push_constant16 = f11_b(
                    f11_bit::STORAGE_PUSH_CONSTANT_16,
                    ef.storage_push_constant_16,
                );
                f11.storage_input_output16 = f11_b(f11_bit::STORAGE_INPUT_OUTPUT_16, false);
                f11.multiview = f11_b(f11_bit::MULTIVIEW, true);
                f11.multiview_geometry_shader = f11_b(
                    f11_bit::MULTIVIEW_GEOMETRY_SHADER,
                    ef.multiview_geometry_shader,
                );
                f11.multiview_tessellation_shader = f11_b(
                    f11_bit::MULTIVIEW_TESSELLATION_SHADER,
                    ef.multiview_tessellation_shader,
                );
                f11.variable_pointers_storage_buffer =
                    f11_b(f11_bit::VARIABLE_POINTERS_STORAGE_BUFFER, true);
                f11.variable_pointers = f11_b(f11_bit::VARIABLE_POINTERS, true);
                f11.protected_memory = vk::FALSE;
                f11.sampler_ycbcr_conversion = f11_b(f11_bit::SAMPLER_YCBCR_CONVERSION, true);
                f11.shader_draw_parameters = f11_b(f11_bit::SHADER_DRAW_PARAMETERS, true);
            }
            if let Some(f12) = find_pnext_mut::<vk::PhysicalDeviceVulkan12Features<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            ) {
                f12.sampler_mirror_clamp_to_edge =
                    f12_b(f12_bit::SAMPLER_MIRROR_CLAMP_TO_EDGE, true);
                f12.draw_indirect_count = f12_b(f12_bit::DRAW_INDIRECT_COUNT, true);
                f12.storage_buffer8_bit_access = f12_b(f12_bit::STORAGE_BUFFER_8BIT_ACCESS, true);
                f12.uniform_and_storage_buffer8_bit_access =
                    f12_b(f12_bit::UNIFORM_AND_STORAGE_BUFFER_8BIT_ACCESS, true);
                f12.storage_push_constant8 = f12_b(f12_bit::STORAGE_PUSH_CONSTANT_8, true);
                f12.shader_buffer_int64_atomics =
                    f12_b(f12_bit::SHADER_BUFFER_INT64_ATOMICS, false);
                f12.shader_shared_int64_atomics =
                    f12_b(f12_bit::SHADER_SHARED_INT64_ATOMICS, false);
                f12.shader_float16 = f12_b(f12_bit::SHADER_FLOAT16, false);
                f12.shader_int8 = f12_b(f12_bit::SHADER_INT8, true);
                f12.descriptor_indexing = f12_b(f12_bit::DESCRIPTOR_INDEXING, true);
                f12.shader_input_attachment_array_dynamic_indexing = f12_b(
                    f12_bit::SHADER_INPUT_ATTACHMENT_ARRAY_DYNAMIC_INDEXING,
                    true,
                );
                f12.shader_uniform_texel_buffer_array_dynamic_indexing = f12_b(
                    f12_bit::SHADER_UNIFORM_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING,
                    true,
                );
                f12.shader_storage_texel_buffer_array_dynamic_indexing = f12_b(
                    f12_bit::SHADER_STORAGE_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING,
                    true,
                );
                f12.shader_uniform_buffer_array_non_uniform_indexing = f12_b(
                    f12_bit::SHADER_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
                    true,
                );
                f12.shader_sampled_image_array_non_uniform_indexing = f12_b(
                    f12_bit::SHADER_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
                    true,
                );
                f12.shader_storage_buffer_array_non_uniform_indexing = f12_b(
                    f12_bit::SHADER_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
                    true,
                );
                f12.shader_storage_image_array_non_uniform_indexing = f12_b(
                    f12_bit::SHADER_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
                    true,
                );
                f12.shader_input_attachment_array_non_uniform_indexing = f12_b(
                    f12_bit::SHADER_INPUT_ATTACHMENT_ARRAY_NON_UNIFORM_INDEXING,
                    true,
                );
                f12.shader_uniform_texel_buffer_array_non_uniform_indexing = f12_b(
                    f12_bit::SHADER_UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
                    true,
                );
                f12.shader_storage_texel_buffer_array_non_uniform_indexing = f12_b(
                    f12_bit::SHADER_STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
                    true,
                );
                f12.descriptor_binding_uniform_buffer_update_after_bind = f12_b(
                    f12_bit::DESCRIPTOR_BINDING_UNIFORM_BUFFER_UPDATE_AFTER_BIND,
                    true,
                );
                f12.descriptor_binding_sampled_image_update_after_bind = f12_b(
                    f12_bit::DESCRIPTOR_BINDING_SAMPLED_IMAGE_UPDATE_AFTER_BIND,
                    true,
                );
                f12.descriptor_binding_storage_image_update_after_bind = f12_b(
                    f12_bit::DESCRIPTOR_BINDING_STORAGE_IMAGE_UPDATE_AFTER_BIND,
                    true,
                );
                f12.descriptor_binding_storage_buffer_update_after_bind = f12_b(
                    f12_bit::DESCRIPTOR_BINDING_STORAGE_BUFFER_UPDATE_AFTER_BIND,
                    true,
                );
                f12.descriptor_binding_uniform_texel_buffer_update_after_bind = f12_b(
                    f12_bit::DESCRIPTOR_BINDING_UNIFORM_TEXEL_BUFFER_UPDATE_AFTER_BIND,
                    true,
                );
                f12.descriptor_binding_storage_texel_buffer_update_after_bind = f12_b(
                    f12_bit::DESCRIPTOR_BINDING_STORAGE_TEXEL_BUFFER_UPDATE_AFTER_BIND,
                    true,
                );
                f12.descriptor_binding_update_unused_while_pending = f12_b(
                    f12_bit::DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING,
                    true,
                );
                f12.descriptor_binding_partially_bound =
                    f12_b(f12_bit::DESCRIPTOR_BINDING_PARTIALLY_BOUND, true);
                f12.descriptor_binding_variable_descriptor_count =
                    f12_b(f12_bit::DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT, true);
                f12.runtime_descriptor_array = f12_b(f12_bit::RUNTIME_DESCRIPTOR_ARRAY, true);
                f12.sampler_filter_minmax = f12_b(f12_bit::SAMPLER_FILTER_MINMAX, true);
                f12.scalar_block_layout = f12_b(f12_bit::SCALAR_BLOCK_LAYOUT, true);
                f12.imageless_framebuffer = vk::FALSE;
                f12.uniform_buffer_standard_layout =
                    f12_b(f12_bit::UNIFORM_BUFFER_STANDARD_LAYOUT, true);
                f12.shader_subgroup_extended_types =
                    f12_b(f12_bit::SHADER_SUBGROUP_EXTENDED_TYPES, true);
                f12.separate_depth_stencil_layouts =
                    f12_b(f12_bit::SEPARATE_DEPTH_STENCIL_LAYOUTS, true);
                f12.host_query_reset = f12_b(f12_bit::HOST_QUERY_RESET, true);
                f12.timeline_semaphore = f12_b(f12_bit::TIMELINE_SEMAPHORE, true);
                f12.buffer_device_address = bda_flag;
                f12.buffer_device_address_capture_replay = if bda_flag == vk::TRUE {
                    f12_b(f12_bit::BUFFER_DEVICE_ADDRESS_CAPTURE_REPLAY, false)
                } else {
                    vk::FALSE
                };
                f12.buffer_device_address_multi_device = if bda_flag == vk::TRUE {
                    f12_b(f12_bit::BUFFER_DEVICE_ADDRESS_MULTI_DEVICE, false)
                } else {
                    vk::FALSE
                };
                f12.vulkan_memory_model = f12_b(f12_bit::VULKAN_MEMORY_MODEL, true);
                f12.vulkan_memory_model_device_scope =
                    f12_b(f12_bit::VULKAN_MEMORY_MODEL_DEVICE_SCOPE, true);
                f12.vulkan_memory_model_availability_visibility_chains = f12_b(
                    f12_bit::VULKAN_MEMORY_MODEL_AVAILABILITY_VISIBILITY_CHAINS,
                    false,
                );
                f12.shader_output_viewport_index =
                    f12_b(f12_bit::SHADER_OUTPUT_VIEWPORT_INDEX, true);
                f12.shader_output_layer = f12_b(f12_bit::SHADER_OUTPUT_LAYER, true);
                f12.subgroup_broadcast_dynamic_id =
                    f12_b(f12_bit::SUBGROUP_BROADCAST_DYNAMIC_ID, true);
            }
            if let Some(f13) = find_pnext_mut::<vk::PhysicalDeviceVulkan13Features<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            ) {
                f13.robust_image_access = f13_b(f13_bit::ROBUST_IMAGE_ACCESS, true);
                f13.inline_uniform_block = f13_b(f13_bit::INLINE_UNIFORM_BLOCK, true);
                f13.descriptor_binding_inline_uniform_block_update_after_bind = f13_b(
                    f13_bit::DESCRIPTOR_BINDING_INLINE_UNIFORM_BLOCK_UPDATE_AFTER_BIND,
                    true,
                );
                // Intentionally VK_FALSE: Helios compiles pipelines asynchronously with zero RTT,
                // so synchronous `VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT` probes
                // are not advertised (and stripped as defense-in-depth before async forwarding).
                f13.pipeline_creation_cache_control = vk::FALSE;
                f13.private_data = f13_b(f13_bit::PRIVATE_DATA, true);
                f13.shader_demote_to_helper_invocation =
                    f13_b(f13_bit::SHADER_DEMOTE_TO_HELPER_INVOCATION, true);
                f13.shader_terminate_invocation = f13_b(f13_bit::SHADER_TERMINATE_INVOCATION, true);
                f13.subgroup_size_control = f13_b(f13_bit::SUBGROUP_SIZE_CONTROL, true);
                f13.compute_full_subgroups =
                    f13_b(f13_bit::COMPUTE_FULL_SUBGROUPS, ef.compute_full_subgroups);
                f13.synchronization2 = f13_b(f13_bit::SYNCHRONIZATION2, true);
                f13.texture_compression_astc_hdr =
                    f13_b(f13_bit::TEXTURE_COMPRESSION_ASTC_HDR, false);
                f13.shader_zero_initialize_workgroup_memory =
                    f13_b(f13_bit::SHADER_ZERO_INITIALIZE_WORKGROUP_MEMORY, true);
                f13.dynamic_rendering = f13_b(f13_bit::DYNAMIC_RENDERING, true);
                f13.shader_integer_dot_product = f13_b(f13_bit::SHADER_INTEGER_DOT_PRODUCT, true);
                f13.maintenance4 = f13_b(f13_bit::MAINTENANCE4, true);
            }
            // Standalone KHR/EXT feature structs queried directly by Mesa Zink, DXVK, and VKD3D:
            if let Some(s16) = find_pnext_mut::<vk::PhysicalDevice16BitStorageFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
            ) {
                s16.storage_buffer16_bit_access = f11_b(f11_bit::STORAGE_BUFFER_16BIT_ACCESS, true);
                s16.uniform_and_storage_buffer16_bit_access = f11_b(
                    f11_bit::UNIFORM_AND_STORAGE_BUFFER_16BIT_ACCESS,
                    ef.uniform_and_storage_buffer_16bit_access,
                );
                s16.storage_push_constant16 = f11_b(
                    f11_bit::STORAGE_PUSH_CONSTANT_16,
                    ef.storage_push_constant_16,
                );
                s16.storage_input_output16 = f11_b(f11_bit::STORAGE_INPUT_OUTPUT_16, false);
            }
            if let Some(s8) = find_pnext_mut::<vk::PhysicalDevice8BitStorageFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES,
            ) {
                s8.storage_buffer8_bit_access = f12_b(f12_bit::STORAGE_BUFFER_8BIT_ACCESS, true);
                s8.uniform_and_storage_buffer8_bit_access =
                    f12_b(f12_bit::UNIFORM_AND_STORAGE_BUFFER_8BIT_ACCESS, true);
                s8.storage_push_constant8 = f12_b(f12_bit::STORAGE_PUSH_CONSTANT_8, true);
            }
            if let Some(f16i8) = find_pnext_mut::<vk::PhysicalDeviceShaderFloat16Int8Features<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
            ) {
                f16i8.shader_float16 = f12_b(f12_bit::SHADER_FLOAT16, false);
                f16i8.shader_int8 = f12_b(f12_bit::SHADER_INT8, true);
            }
            if let Some(i64a) = find_pnext_mut::<vk::PhysicalDeviceShaderAtomicInt64Features<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES,
            ) {
                i64a.shader_buffer_int64_atomics =
                    f12_b(f12_bit::SHADER_BUFFER_INT64_ATOMICS, false);
                i64a.shader_shared_int64_atomics =
                    f12_b(f12_bit::SHADER_SHARED_INT64_ATOMICS, false);
            }
            if let Some(vmm) = find_pnext_mut::<vk::PhysicalDeviceVulkanMemoryModelFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES,
            ) {
                vmm.vulkan_memory_model = f12_b(f12_bit::VULKAN_MEMORY_MODEL, true);
                vmm.vulkan_memory_model_device_scope =
                    f12_b(f12_bit::VULKAN_MEMORY_MODEL_DEVICE_SCOPE, true);
                vmm.vulkan_memory_model_availability_visibility_chains = f12_b(
                    f12_bit::VULKAN_MEMORY_MODEL_AVAILABILITY_VISIBILITY_CHAINS,
                    false,
                );
            }
            if let Some(set) =
                find_pnext_mut::<vk::PhysicalDeviceShaderSubgroupExtendedTypesFeatures<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES,
                )
            {
                set.shader_subgroup_extended_types =
                    f12_b(f12_bit::SHADER_SUBGROUP_EXTENDED_TYPES, true);
            }
            if let Some(im) = find_pnext_mut::<vk::PhysicalDeviceImagelessFramebufferFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES,
            ) {
                im.imageless_framebuffer = vk::FALSE;
            }
            if let Some(tl) = find_pnext_mut::<vk::PhysicalDeviceTimelineSemaphoreFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
            ) {
                tl.timeline_semaphore = f12_b(f12_bit::TIMELINE_SEMAPHORE, true);
            }
            if let Some(dr) = find_pnext_mut::<vk::PhysicalDeviceDynamicRenderingFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES,
            ) {
                dr.dynamic_rendering = f13_b(f13_bit::DYNAMIC_RENDERING, true);
            }
            if let Some(s2) = find_pnext_mut::<vk::PhysicalDeviceSynchronization2Features<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
            ) {
                s2.synchronization2 = f13_b(f13_bit::SYNCHRONIZATION2, true);
            }
            if let Some(m4) = find_pnext_mut::<vk::PhysicalDeviceMaintenance4Features<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES,
            ) {
                m4.maintenance4 = f13_b(f13_bit::MAINTENANCE4, true);
            }
            if let Some(sbl) = find_pnext_mut::<vk::PhysicalDeviceScalarBlockLayoutFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES,
            ) {
                sbl.scalar_block_layout = f12_b(f12_bit::SCALAR_BLOCK_LAYOUT, true);
            }
            if let Some(sdsl) =
                find_pnext_mut::<vk::PhysicalDeviceSeparateDepthStencilLayoutsFeatures<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES,
                )
            {
                sdsl.separate_depth_stencil_layouts =
                    f12_b(f12_bit::SEPARATE_DEPTH_STENCIL_LAYOUTS, true);
            }
            if let Some(hqr) = find_pnext_mut::<vk::PhysicalDeviceHostQueryResetFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES,
            ) {
                hqr.host_query_reset = f12_b(f12_bit::HOST_QUERY_RESET, true);
            }
            if let Some(sdp) = find_pnext_mut::<vk::PhysicalDeviceShaderDrawParametersFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES,
            ) {
                sdp.shader_draw_parameters = f11_b(f11_bit::SHADER_DRAW_PARAMETERS, true);
            }
            if let Some(mv) = find_pnext_mut::<vk::PhysicalDeviceMultiviewFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_MULTIVIEW_FEATURES,
            ) {
                mv.multiview = f11_b(f11_bit::MULTIVIEW, true);
                mv.multiview_geometry_shader = f11_b(
                    f11_bit::MULTIVIEW_GEOMETRY_SHADER,
                    ef.multiview_geometry_shader,
                );
                mv.multiview_tessellation_shader = f11_b(
                    f11_bit::MULTIVIEW_TESSELLATION_SHADER,
                    ef.multiview_tessellation_shader,
                );
            }
            if let Some(di) = find_pnext_mut::<vk::PhysicalDeviceDescriptorIndexingFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES,
            ) {
                di.shader_input_attachment_array_dynamic_indexing = f12_b(
                    f12_bit::SHADER_INPUT_ATTACHMENT_ARRAY_DYNAMIC_INDEXING,
                    true,
                );
                di.shader_uniform_texel_buffer_array_dynamic_indexing = f12_b(
                    f12_bit::SHADER_UNIFORM_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING,
                    true,
                );
                di.shader_storage_texel_buffer_array_dynamic_indexing = f12_b(
                    f12_bit::SHADER_STORAGE_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING,
                    true,
                );
                di.shader_uniform_buffer_array_non_uniform_indexing = f12_b(
                    f12_bit::SHADER_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
                    true,
                );
                di.shader_sampled_image_array_non_uniform_indexing = f12_b(
                    f12_bit::SHADER_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
                    true,
                );
                di.shader_storage_buffer_array_non_uniform_indexing = f12_b(
                    f12_bit::SHADER_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
                    true,
                );
                di.shader_storage_image_array_non_uniform_indexing = f12_b(
                    f12_bit::SHADER_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
                    true,
                );
                di.shader_input_attachment_array_non_uniform_indexing = f12_b(
                    f12_bit::SHADER_INPUT_ATTACHMENT_ARRAY_NON_UNIFORM_INDEXING,
                    true,
                );
                di.shader_uniform_texel_buffer_array_non_uniform_indexing = f12_b(
                    f12_bit::SHADER_UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
                    true,
                );
                di.shader_storage_texel_buffer_array_non_uniform_indexing = f12_b(
                    f12_bit::SHADER_STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
                    true,
                );
                di.descriptor_binding_uniform_buffer_update_after_bind = f12_b(
                    f12_bit::DESCRIPTOR_BINDING_UNIFORM_BUFFER_UPDATE_AFTER_BIND,
                    true,
                );
                di.descriptor_binding_sampled_image_update_after_bind = f12_b(
                    f12_bit::DESCRIPTOR_BINDING_SAMPLED_IMAGE_UPDATE_AFTER_BIND,
                    true,
                );
                di.descriptor_binding_storage_image_update_after_bind = f12_b(
                    f12_bit::DESCRIPTOR_BINDING_STORAGE_IMAGE_UPDATE_AFTER_BIND,
                    true,
                );
                di.descriptor_binding_storage_buffer_update_after_bind = f12_b(
                    f12_bit::DESCRIPTOR_BINDING_STORAGE_BUFFER_UPDATE_AFTER_BIND,
                    true,
                );
                di.descriptor_binding_uniform_texel_buffer_update_after_bind = f12_b(
                    f12_bit::DESCRIPTOR_BINDING_UNIFORM_TEXEL_BUFFER_UPDATE_AFTER_BIND,
                    true,
                );
                di.descriptor_binding_storage_texel_buffer_update_after_bind = f12_b(
                    f12_bit::DESCRIPTOR_BINDING_STORAGE_TEXEL_BUFFER_UPDATE_AFTER_BIND,
                    true,
                );
                di.descriptor_binding_update_unused_while_pending = f12_b(
                    f12_bit::DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING,
                    true,
                );
                di.descriptor_binding_partially_bound =
                    f12_b(f12_bit::DESCRIPTOR_BINDING_PARTIALLY_BOUND, true);
                di.descriptor_binding_variable_descriptor_count =
                    f12_b(f12_bit::DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT, true);
                di.runtime_descriptor_array = f12_b(f12_bit::RUNTIME_DESCRIPTOR_ARRAY, true);
            }
            if let Some(mdt) =
                find_pnext_mut::<vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT,
                )
            {
                mdt.mutable_descriptor_type = b(ef.mutable_descriptor_type);
            }
            if let Some(ub) =
                find_pnext_mut::<vk::PhysicalDeviceUniformBufferStandardLayoutFeatures<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES,
                )
            {
                ub.uniform_buffer_standard_layout =
                    f12_b(f12_bit::UNIFORM_BUFFER_STANDARD_LAYOUT, true);
            }
            if let Some(bda) = find_pnext_mut::<vk::PhysicalDeviceBufferDeviceAddressFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
            ) {
                bda.buffer_device_address = bda_flag;
            }
            if let Some(iub) = find_pnext_mut::<vk::PhysicalDeviceInlineUniformBlockFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES,
            ) {
                iub.inline_uniform_block = f13_b(f13_bit::INLINE_UNIFORM_BLOCK, true);
                iub.descriptor_binding_inline_uniform_block_update_after_bind = f13_b(
                    f13_bit::DESCRIPTOR_BINDING_INLINE_UNIFORM_BLOCK_UPDATE_AFTER_BIND,
                    true,
                );
            }
            if let Some(pd_f) = find_pnext_mut::<vk::PhysicalDevicePrivateDataFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES,
            ) {
                pd_f.private_data = f13_b(f13_bit::PRIVATE_DATA, true);
            }
            if let Some(pcc) =
                find_pnext_mut::<vk::PhysicalDevicePipelineCreationCacheControlFeatures<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES,
                )
            {
                // Matches `PhysicalDeviceVulkan13Features::pipeline_creation_cache_control = VK_FALSE`.
                pcc.pipeline_creation_cache_control = vk::FALSE;
            }
            if let Some(ssc) = find_pnext_mut::<vk::PhysicalDeviceSubgroupSizeControlFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
            ) {
                ssc.subgroup_size_control = f13_b(f13_bit::SUBGROUP_SIZE_CONTROL, true);
                ssc.compute_full_subgroups =
                    f13_b(f13_bit::COMPUTE_FULL_SUBGROUPS, ef.compute_full_subgroups);
            }
            if let Some(dem) =
                find_pnext_mut::<vk::PhysicalDeviceShaderDemoteToHelperInvocationFeatures<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES,
                )
            {
                dem.shader_demote_to_helper_invocation =
                    f13_b(f13_bit::SHADER_DEMOTE_TO_HELPER_INVOCATION, true);
            }
            ext::fill_extension_features(pd, f2.p_next, r2_flag);
        }
    });
}

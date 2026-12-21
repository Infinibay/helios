//! Probes host physical devices, Vulkan 1.1/1.2/1.3 features, extensions, and formats.

use super::*;

fn cstr_from_i8_array(arr: &[std::ffi::c_char]) -> String {
    // SAFETY: Vulkan strings are NUL-terminated fixed-size `c_char` buffers.
    unsafe { CStr::from_ptr(arr.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

pub(super) fn probe_physical_device(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    gpu_index: u32,
) -> HostGpuCapabilities {
    // SAFETY: `pdev` belongs to `instance`.
    let base_props = unsafe { instance.get_physical_device_properties(pdev) };
    // SAFETY: `pdev` belongs to `instance`.
    let memory_properties = unsafe { instance.get_physical_device_memory_properties(pdev) };
    // SAFETY: `pdev` belongs to `instance`.
    let queue_families = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
    // SAFETY: `pdev` belongs to `instance`.
    let ext_props = unsafe {
        instance
            .enumerate_device_extension_properties(pdev)
            .unwrap_or_default()
    };

    let mut host_extensions = HashSet::with_capacity(ext_props.len());
    let mut host_extension_versions = Vec::with_capacity(ext_props.len());
    for ext in &ext_props {
        let name = cstr_from_i8_array(&ext.extension_name);
        host_extensions.insert(name.clone());
        host_extension_versions.push((name, ext.spec_version));
    }

    let supports_1_2 = base_props.api_version >= vk::API_VERSION_1_2;
    let supports_1_3 = base_props.api_version >= vk::API_VERSION_1_3;
    let supports_external_memory_host = host_extensions.contains("VK_EXT_external_memory_host");
    let supports_robustness2 = host_extensions.contains("VK_EXT_robustness2");
    let supports_memory_budget = host_extensions.contains("VK_EXT_memory_budget");
    let supports_device_fault = host_extensions.contains("VK_EXT_device_fault");
    let supports_video_encode_queue = host_extensions.contains("VK_KHR_video_encode_queue");
    let supports_drm_format_modifier = host_extensions.contains("VK_EXT_image_drm_format_modifier");
    let supports_external_memory_dma_buf =
        host_extensions.contains("VK_EXT_external_memory_dma_buf");
    let supports_external_memory_fd = host_extensions.contains("VK_KHR_external_memory_fd");
    let supports_external_semaphore_fd = host_extensions.contains("VK_KHR_external_semaphore_fd");
    let supports_swapchain = host_extensions.contains("VK_KHR_swapchain");
    let supports_push_descriptor = host_extensions.contains("VK_KHR_push_descriptor");
    let supports_extended_dynamic_state = host_extensions.contains("VK_EXT_extended_dynamic_state");
    let supports_extended_dynamic_state2 =
        host_extensions.contains("VK_EXT_extended_dynamic_state2");
    let supports_extended_dynamic_state3 =
        host_extensions.contains("VK_EXT_extended_dynamic_state3");
    let supports_color_write_enable = host_extensions.contains("VK_EXT_color_write_enable");
    let supports_maintenance5 = host_extensions.contains("VK_KHR_maintenance5");
    let supports_custom_border_color = host_extensions.contains("VK_EXT_custom_border_color");
    let supports_transform_feedback = host_extensions.contains("VK_EXT_transform_feedback");

    // Query extended properties2 chain.
    let mut id_props = vk::PhysicalDeviceIDProperties::default();
    let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
    let mut driver_props = vk::PhysicalDeviceDriverProperties::default();
    let mut desc_idx_props = vk::PhysicalDeviceDescriptorIndexingProperties::default();
    let mut ext_mem_host_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
    let mut rob2_props = vk::PhysicalDeviceRobustness2PropertiesEXT::default();

    let mut props2 = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut id_props)
        .push_next(&mut subgroup_props);
    if supports_1_2 {
        props2 = props2
            .push_next(&mut driver_props)
            .push_next(&mut desc_idx_props);
    } else if host_extensions.contains("VK_EXT_descriptor_indexing") {
        props2 = props2.push_next(&mut desc_idx_props);
    }
    if supports_external_memory_host {
        props2 = props2.push_next(&mut ext_mem_host_props);
    }
    if supports_robustness2 {
        props2 = props2.push_next(&mut rob2_props);
    }
    // SAFETY: All structs in the `p_next` chain live on the stack for the duration of the call.
    unsafe {
        instance.get_physical_device_properties2(pdev, &mut props2);
    }

    // Query extended features2 chain.
    let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut rob2_feats = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
    let mut fault_feats = vk::PhysicalDeviceFaultFeaturesEXT::default();
    let mut cwe_feats = vk::PhysicalDeviceColorWriteEnableFeaturesEXT::default();
    let mut cbc_feats = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
    let has_idx_u8 = host_extensions.contains("VK_KHR_index_type_uint8")
        || host_extensions.contains("VK_EXT_index_type_uint8");
    let mut idx_u8_feats = vk::PhysicalDeviceIndexTypeUint8FeaturesKHR::default();
    let has_dcc = host_extensions.contains("VK_EXT_depth_clip_control");
    let mut dcc_feats = vk::PhysicalDeviceDepthClipControlFeaturesEXT::default();
    let has_dcz = host_extensions.contains("VK_KHR_depth_clamp_zero_one")
        || host_extensions.contains("VK_EXT_depth_clamp_zero_one");
    let mut dcz_feats = vk::PhysicalDeviceDepthClampZeroOneFeaturesEXT::default();
    let has_nscm = host_extensions.contains("VK_EXT_non_seamless_cube_map");
    let mut nscm_feats = vk::PhysicalDeviceNonSeamlessCubeMapFeaturesEXT::default();
    let has_drua = host_extensions.contains("VK_EXT_dynamic_rendering_unused_attachments");
    let mut drua_feats = vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default();
    let has_afll = host_extensions.contains("VK_EXT_attachment_feedback_loop_layout");
    let mut afll_feats = vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT::default();
    let has_i2d3d = host_extensions.contains("VK_EXT_image_2d_view_of_3d");
    let mut i2d3d_feats = vk::PhysicalDeviceImage2DViewOf3DFeaturesEXT::default();
    let has_min_lod = host_extensions.contains("VK_EXT_image_view_min_lod");
    let mut min_lod_feats = vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default();
    let has_bcs = host_extensions.contains("VK_EXT_border_color_swizzle");
    let mut bcs_feats = vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT::default();
    let has_m6 = host_extensions.contains("VK_KHR_maintenance6");
    let mut m6_feats = vk::PhysicalDeviceMaintenance6FeaturesKHR::default();
    let has_drlr = host_extensions.contains("VK_KHR_dynamic_rendering_local_read");
    let mut drlr_feats = vk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR::default();
    let has_ptlr = host_extensions.contains("VK_EXT_primitive_topology_list_restart");
    let mut ptlr_feats = vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT::default();
    let has_4444 = host_extensions.contains("VK_EXT_4444_formats");
    let mut f4444_feats = vk::PhysicalDevice4444FormatsFeaturesEXT::default();
    let has_mutable_desc = host_extensions.contains("VK_EXT_mutable_descriptor_type")
        || host_extensions.contains("VK_VALVE_mutable_descriptor_type");
    let mut mutable_desc_feats = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default();
    let mut tf_feats = vk::PhysicalDeviceTransformFeedbackFeaturesEXT::default();
    let mut eds2_feats = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default();
    let mut eds3_feats = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
    let mut m5_feats = vk::PhysicalDeviceMaintenance5FeaturesKHR::default();
    let has_vad = host_extensions.contains("VK_KHR_vertex_attribute_divisor")
        || host_extensions.contains("VK_EXT_vertex_attribute_divisor");
    let mut vad_feats = vk::PhysicalDeviceVertexAttributeDivisorFeaturesKHR::default();
    let has_line_rast = host_extensions.contains("VK_KHR_line_rasterization")
        || host_extensions.contains("VK_EXT_line_rasterization");
    let mut line_rast_feats = vk::PhysicalDeviceLineRasterizationFeaturesKHR::default();
    let has_dce = host_extensions.contains("VK_EXT_depth_clip_enable");
    let mut dce_feats = vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default();
    let has_pv = host_extensions.contains("VK_EXT_provoking_vertex");
    let mut pv_feats = vk::PhysicalDeviceProvokingVertexFeaturesEXT::default();
    let has_fsb = host_extensions.contains("VK_KHR_fragment_shader_barycentric");
    let mut fsb_feats = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default();
    if supports_1_2 {
        features2 = features2.push_next(&mut f11).push_next(&mut f12);
    }
    if supports_1_3 {
        features2 = features2.push_next(&mut f13);
    }
    if supports_robustness2 {
        features2 = features2.push_next(&mut rob2_feats);
    }
    if supports_device_fault {
        features2 = features2.push_next(&mut fault_feats);
    }
    if supports_color_write_enable {
        features2 = features2.push_next(&mut cwe_feats);
    }
    if supports_custom_border_color {
        features2 = features2.push_next(&mut cbc_feats);
    }
    if has_idx_u8 {
        features2 = features2.push_next(&mut idx_u8_feats);
    }
    if has_dcc {
        features2 = features2.push_next(&mut dcc_feats);
    }
    if has_dcz {
        features2 = features2.push_next(&mut dcz_feats);
    }
    if has_nscm {
        features2 = features2.push_next(&mut nscm_feats);
    }
    if has_drua {
        features2 = features2.push_next(&mut drua_feats);
    }
    if has_afll {
        features2 = features2.push_next(&mut afll_feats);
    }
    if has_i2d3d {
        features2 = features2.push_next(&mut i2d3d_feats);
    }
    if has_min_lod {
        features2 = features2.push_next(&mut min_lod_feats);
    }
    if has_bcs {
        features2 = features2.push_next(&mut bcs_feats);
    }
    if has_m6 {
        features2 = features2.push_next(&mut m6_feats);
    }
    if has_drlr {
        features2 = features2.push_next(&mut drlr_feats);
    }
    if has_ptlr {
        features2 = features2.push_next(&mut ptlr_feats);
    }
    if has_4444 {
        features2 = features2.push_next(&mut f4444_feats);
    }
    if supports_transform_feedback {
        features2 = features2.push_next(&mut tf_feats);
    }
    if has_mutable_desc {
        features2 = features2.push_next(&mut mutable_desc_feats);
    }
    if supports_extended_dynamic_state2 {
        features2 = features2.push_next(&mut eds2_feats);
    }
    if supports_extended_dynamic_state3 {
        features2 = features2.push_next(&mut eds3_feats);
    }
    if supports_maintenance5 {
        features2 = features2.push_next(&mut m5_feats);
    }
    if has_vad {
        features2 = features2.push_next(&mut vad_feats);
    }
    if has_line_rast {
        features2 = features2.push_next(&mut line_rast_feats);
    }
    if has_dce {
        features2 = features2.push_next(&mut dce_feats);
    }
    if has_pv {
        features2 = features2.push_next(&mut pv_feats);
    }
    if has_fsb {
        features2 = features2.push_next(&mut fsb_feats);
    }
    // SAFETY: All feature structs live on the stack for the duration of the call.
    unsafe {
        instance.get_physical_device_features2(pdev, &mut features2);
    }
    let supported_features10 = features2.features;

    let supported_features11 = SupportedVulkan11Features {
        shader_draw_parameters: supports_1_2 && f11.shader_draw_parameters != 0,
        multiview: supports_1_2 && f11.multiview != 0,
        multiview_geometry_shader: supports_1_2 && f11.multiview_geometry_shader != 0,
        multiview_tessellation_shader: supports_1_2 && f11.multiview_tessellation_shader != 0,
        storage_buffer16_bit_access: supports_1_2 && f11.storage_buffer16_bit_access != 0,
        uniform_and_storage_buffer16_bit_access: supports_1_2
            && f11.uniform_and_storage_buffer16_bit_access != 0,
        storage_push_constant16: supports_1_2 && f11.storage_push_constant16 != 0,
        variable_pointers: supports_1_2 && f11.variable_pointers != 0,
        variable_pointers_storage_buffer: supports_1_2 && f11.variable_pointers_storage_buffer != 0,
        sampler_ycbcr_conversion: supports_1_2 && f11.sampler_ycbcr_conversion != 0,
    };
    let supported_features12 = SupportedVulkan12Features {
        timeline_semaphore: supports_1_2 && f12.timeline_semaphore != 0,
        buffer_device_address: supports_1_2 && f12.buffer_device_address != 0,
        descriptor_indexing: supports_1_2 && f12.descriptor_indexing != 0,
        shader_input_attachment_array_dynamic_indexing: supports_1_2
            && f12.shader_input_attachment_array_dynamic_indexing != 0,
        shader_uniform_texel_buffer_array_dynamic_indexing: supports_1_2
            && f12.shader_uniform_texel_buffer_array_dynamic_indexing != 0,
        shader_storage_texel_buffer_array_dynamic_indexing: supports_1_2
            && f12.shader_storage_texel_buffer_array_dynamic_indexing != 0,
        shader_uniform_buffer_array_non_uniform_indexing: supports_1_2
            && f12.shader_uniform_buffer_array_non_uniform_indexing != 0,
        shader_sampled_image_array_non_uniform_indexing: supports_1_2
            && f12.shader_sampled_image_array_non_uniform_indexing != 0,
        shader_storage_buffer_array_non_uniform_indexing: supports_1_2
            && f12.shader_storage_buffer_array_non_uniform_indexing != 0,
        shader_storage_image_array_non_uniform_indexing: supports_1_2
            && f12.shader_storage_image_array_non_uniform_indexing != 0,
        shader_input_attachment_array_non_uniform_indexing: supports_1_2
            && f12.shader_input_attachment_array_non_uniform_indexing != 0,
        shader_uniform_texel_buffer_array_non_uniform_indexing: supports_1_2
            && f12.shader_uniform_texel_buffer_array_non_uniform_indexing != 0,
        shader_storage_texel_buffer_array_non_uniform_indexing: supports_1_2
            && f12.shader_storage_texel_buffer_array_non_uniform_indexing != 0,
        descriptor_binding_uniform_buffer_update_after_bind: supports_1_2
            && f12.descriptor_binding_uniform_buffer_update_after_bind != 0,
        descriptor_binding_sampled_image_update_after_bind: supports_1_2
            && f12.descriptor_binding_sampled_image_update_after_bind != 0,
        descriptor_binding_storage_image_update_after_bind: supports_1_2
            && f12.descriptor_binding_storage_image_update_after_bind != 0,
        descriptor_binding_storage_buffer_update_after_bind: supports_1_2
            && f12.descriptor_binding_storage_buffer_update_after_bind != 0,
        descriptor_binding_uniform_texel_buffer_update_after_bind: supports_1_2
            && f12.descriptor_binding_uniform_texel_buffer_update_after_bind != 0,
        descriptor_binding_storage_texel_buffer_update_after_bind: supports_1_2
            && f12.descriptor_binding_storage_texel_buffer_update_after_bind != 0,
        descriptor_binding_partially_bound: supports_1_2
            && f12.descriptor_binding_partially_bound != 0,
        descriptor_binding_update_unused_while_pending: supports_1_2
            && f12.descriptor_binding_update_unused_while_pending != 0,
        descriptor_binding_variable_descriptor_count: supports_1_2
            && f12.descriptor_binding_variable_descriptor_count != 0,
        runtime_descriptor_array: supports_1_2 && f12.runtime_descriptor_array != 0,
        scalar_block_layout: supports_1_2 && f12.scalar_block_layout != 0,
        uniform_buffer_standard_layout: supports_1_2 && f12.uniform_buffer_standard_layout != 0,
        host_query_reset: supports_1_2 && f12.host_query_reset != 0,
        draw_indirect_count: supports_1_2 && f12.draw_indirect_count != 0,
        separate_depth_stencil_layouts: supports_1_2 && f12.separate_depth_stencil_layouts != 0,
        imageless_framebuffer: supports_1_2 && f12.imageless_framebuffer != 0,
        sampler_mirror_clamp_to_edge: supports_1_2 && f12.sampler_mirror_clamp_to_edge != 0,
        shader_float16: supports_1_2 && f12.shader_float16 != 0,
        shader_int8: supports_1_2 && f12.shader_int8 != 0,
        storage_buffer_8bit_access: supports_1_2 && f12.storage_buffer8_bit_access != 0,
        uniform_and_storage_buffer_8bit_access: supports_1_2
            && f12.uniform_and_storage_buffer8_bit_access != 0,
        storage_push_constant_8: supports_1_2 && f12.storage_push_constant8 != 0,
        vulkan_memory_model: supports_1_2 && f12.vulkan_memory_model != 0,
        vulkan_memory_model_device_scope: supports_1_2 && f12.vulkan_memory_model_device_scope != 0,
        shader_buffer_int64_atomics: supports_1_2 && f12.shader_buffer_int64_atomics != 0,
        shader_shared_int64_atomics: supports_1_2 && f12.shader_shared_int64_atomics != 0,
        shader_output_viewport_index: supports_1_2 && f12.shader_output_viewport_index != 0,
        shader_output_layer: supports_1_2 && f12.shader_output_layer != 0,
        sampler_filter_minmax: supports_1_2 && f12.sampler_filter_minmax != 0,
        shader_subgroup_extended_types: supports_1_2 && f12.shader_subgroup_extended_types != 0,
        subgroup_broadcast_dynamic_id: supports_1_2 && f12.subgroup_broadcast_dynamic_id != 0,
    };
    let supported_features13 = SupportedVulkan13Features {
        dynamic_rendering: supports_1_3 && f13.dynamic_rendering != 0,
        synchronization2: supports_1_3 && f13.synchronization2 != 0,
        maintenance4: supports_1_3 && f13.maintenance4 != 0,
        inline_uniform_block: supports_1_3 && f13.inline_uniform_block != 0,
        descriptor_binding_inline_uniform_block_update_after_bind: supports_1_3
            && f13.descriptor_binding_inline_uniform_block_update_after_bind != 0,
        pipeline_creation_cache_control: supports_1_3 && f13.pipeline_creation_cache_control != 0,
        subgroup_size_control: supports_1_3 && f13.subgroup_size_control != 0,
        compute_full_subgroups: supports_1_3 && f13.compute_full_subgroups != 0,
        shader_demote_to_helper_invocation: supports_1_3
            && f13.shader_demote_to_helper_invocation != 0,
        shader_terminate_invocation: supports_1_3 && f13.shader_terminate_invocation != 0,
        shader_zero_initialize_workgroup_memory: supports_1_3
            && f13.shader_zero_initialize_workgroup_memory != 0,
        shader_integer_dot_product: supports_1_3 && f13.shader_integer_dot_product != 0,
        robust_image_access: supports_1_3 && f13.robust_image_access != 0,
        private_data: supports_1_3 && f13.private_data != 0,
    };

    let descriptor_indexing_limits = DescriptorIndexingLimitsSnapshot {
        max_update_after_bind_descriptors_in_all_pools: desc_idx_props
            .max_update_after_bind_descriptors_in_all_pools,
        max_per_stage_descriptor_update_after_bind_samplers: desc_idx_props
            .max_per_stage_descriptor_update_after_bind_samplers,
        max_per_stage_descriptor_update_after_bind_uniform_buffers: desc_idx_props
            .max_per_stage_descriptor_update_after_bind_uniform_buffers,
        max_per_stage_descriptor_update_after_bind_storage_buffers: desc_idx_props
            .max_per_stage_descriptor_update_after_bind_storage_buffers,
        max_per_stage_descriptor_update_after_bind_sampled_images: desc_idx_props
            .max_per_stage_descriptor_update_after_bind_sampled_images,
        max_per_stage_descriptor_update_after_bind_storage_images: desc_idx_props
            .max_per_stage_descriptor_update_after_bind_storage_images,
        max_per_stage_descriptor_update_after_bind_input_attachments: desc_idx_props
            .max_per_stage_descriptor_update_after_bind_input_attachments,
        max_per_stage_update_after_bind_resources: desc_idx_props
            .max_per_stage_update_after_bind_resources,
        max_descriptor_set_update_after_bind_samplers: desc_idx_props
            .max_descriptor_set_update_after_bind_samplers,
        max_descriptor_set_update_after_bind_uniform_buffers: desc_idx_props
            .max_descriptor_set_update_after_bind_uniform_buffers,
        max_descriptor_set_update_after_bind_uniform_buffers_dynamic: desc_idx_props
            .max_descriptor_set_update_after_bind_uniform_buffers_dynamic,
        max_descriptor_set_update_after_bind_storage_buffers: desc_idx_props
            .max_descriptor_set_update_after_bind_storage_buffers,
        max_descriptor_set_update_after_bind_storage_buffers_dynamic: desc_idx_props
            .max_descriptor_set_update_after_bind_storage_buffers_dynamic,
        max_descriptor_set_update_after_bind_sampled_images: desc_idx_props
            .max_descriptor_set_update_after_bind_sampled_images,
        max_descriptor_set_update_after_bind_storage_images: desc_idx_props
            .max_descriptor_set_update_after_bind_storage_images,
        max_descriptor_set_update_after_bind_input_attachments: desc_idx_props
            .max_descriptor_set_update_after_bind_input_attachments,
    };

    // Sum DEVICE_LOCAL heaps to get host physical VRAM capacity (fallback to largest heap on UMA/CPU).
    let mut vram_bytes = 0u64;
    let mut max_heap = 0u64;
    for h in &memory_properties.memory_heaps[..memory_properties.memory_heap_count as usize] {
        max_heap = max_heap.max(h.size);
        if h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            vram_bytes = vram_bytes.saturating_add(h.size);
        }
    }
    if vram_bytes == 0 {
        vram_bytes = max_heap.max(512 * 1024 * 1024);
    }

    // Copy raw VkPhysicalDeviceLimits bytes for 1:1 guest reporting.
    let limits_size = core::mem::size_of::<vk::PhysicalDeviceLimits>();
    // SAFETY: `base_props.limits` is a plain C struct initialized by `get_physical_device_properties`.
    let raw_limits_bytes = unsafe {
        std::slice::from_raw_parts(
            (&base_props.limits as *const vk::PhysicalDeviceLimits).cast::<u8>(),
            limits_size,
        )
        .to_vec()
    };

    let mut eds3_mask = 0u32;
    if supports_extended_dynamic_state3 {
        if eds3_feats.extended_dynamic_state3_polygon_mode != 0 {
            eds3_mask |= eds3_bit::POLYGON_MODE;
        }
        if eds3_feats.extended_dynamic_state3_rasterization_samples != 0 {
            eds3_mask |= eds3_bit::RASTERIZATION_SAMPLES;
        }
        if eds3_feats.extended_dynamic_state3_sample_mask != 0 {
            eds3_mask |= eds3_bit::SAMPLE_MASK;
        }
        if eds3_feats.extended_dynamic_state3_alpha_to_coverage_enable != 0 {
            eds3_mask |= eds3_bit::ALPHA_TO_COVERAGE_ENABLE;
        }
        if eds3_feats.extended_dynamic_state3_alpha_to_one_enable != 0 {
            eds3_mask |= eds3_bit::ALPHA_TO_ONE_ENABLE;
        }
        if eds3_feats.extended_dynamic_state3_logic_op_enable != 0 {
            eds3_mask |= eds3_bit::LOGIC_OP_ENABLE;
        }
        if eds3_feats.extended_dynamic_state3_color_blend_enable != 0 {
            eds3_mask |= eds3_bit::COLOR_BLEND_ENABLE;
        }
        if eds3_feats.extended_dynamic_state3_color_blend_equation != 0 {
            eds3_mask |= eds3_bit::COLOR_BLEND_EQUATION;
        }
        if eds3_feats.extended_dynamic_state3_color_write_mask != 0 {
            eds3_mask |= eds3_bit::COLOR_WRITE_MASK;
        }
        if eds3_feats.extended_dynamic_state3_depth_clamp_enable != 0 {
            eds3_mask |= eds3_bit::DEPTH_CLAMP_ENABLE;
        }
        if eds3_feats.extended_dynamic_state3_depth_clip_enable != 0 {
            eds3_mask |= eds3_bit::DEPTH_CLIP_ENABLE;
        }
        if eds3_feats.extended_dynamic_state3_provoking_vertex_mode != 0 {
            eds3_mask |= eds3_bit::PROVOKING_VERTEX_MODE;
        }
        if eds3_feats.extended_dynamic_state3_line_rasterization_mode != 0 {
            eds3_mask |= eds3_bit::LINE_RASTERIZATION_MODE;
        }
        if eds3_feats.extended_dynamic_state3_line_stipple_enable != 0 {
            eds3_mask |= eds3_bit::LINE_STIPPLE_ENABLE;
        }
        if eds3_feats.extended_dynamic_state3_depth_clip_negative_one_to_one != 0 {
            eds3_mask |= eds3_bit::DEPTH_CLIP_NEGATIVE_ONE_TO_ONE;
        }
        if eds3_feats.extended_dynamic_state3_tessellation_domain_origin != 0 {
            eds3_mask |= eds3_bit::TESSELLATION_DOMAIN_ORIGIN;
        }
        if eds3_feats.extended_dynamic_state3_rasterization_stream != 0 {
            eds3_mask |= eds3_bit::RASTERIZATION_STREAM;
        }
    }

    let ext_features = HostExtensionFeaturesSnapshot {
        eds2: supports_extended_dynamic_state2 && eds2_feats.extended_dynamic_state2 != 0,
        eds2_logic_op: supports_extended_dynamic_state2
            && eds2_feats.extended_dynamic_state2_logic_op != 0,
        eds2_patch_control_points: supports_extended_dynamic_state2
            && eds2_feats.extended_dynamic_state2_patch_control_points != 0,
        eds3_mask,
        maintenance5: supports_maintenance5 && m5_feats.maintenance5 != 0,
        maintenance6: has_m6 && m6_feats.maintenance6 != 0,
        vertex_attribute_instance_rate_divisor: has_vad
            && vad_feats.vertex_attribute_instance_rate_divisor != 0,
        vertex_attribute_instance_rate_zero_divisor: has_vad
            && vad_feats.vertex_attribute_instance_rate_zero_divisor != 0,
        rectangular_lines: has_line_rast && line_rast_feats.rectangular_lines != 0,
        bresenham_lines: has_line_rast && line_rast_feats.bresenham_lines != 0,
        smooth_lines: has_line_rast && line_rast_feats.smooth_lines != 0,
        stippled_rectangular_lines: has_line_rast
            && line_rast_feats.stippled_rectangular_lines != 0,
        stippled_bresenham_lines: has_line_rast && line_rast_feats.stippled_bresenham_lines != 0,
        stippled_smooth_lines: has_line_rast && line_rast_feats.stippled_smooth_lines != 0,
        depth_clip_enable: has_dce && dce_feats.depth_clip_enable != 0,
        depth_clip_control: has_dcc && dcc_feats.depth_clip_control != 0,
        provoking_vertex_last: has_pv && pv_feats.provoking_vertex_last != 0,
        transform_feedback_preserves_provoking_vertex: has_pv
            && pv_feats.transform_feedback_preserves_provoking_vertex != 0,
        fragment_shader_barycentric: has_fsb && fsb_feats.fragment_shader_barycentric != 0,
        color_write_enable: supports_color_write_enable && cwe_feats.color_write_enable != 0,
        transform_feedback: supports_transform_feedback && tf_feats.transform_feedback != 0,
        geometry_streams: supports_transform_feedback && tf_feats.geometry_streams != 0,
        custom_border_color: supports_custom_border_color && cbc_feats.custom_border_colors != 0,
        custom_border_color_without_format: supports_custom_border_color
            && cbc_feats.custom_border_color_without_format != 0,
        border_color_swizzle: has_bcs && bcs_feats.border_color_swizzle != 0,
        border_color_swizzle_from_image: has_bcs && bcs_feats.border_color_swizzle_from_image != 0,
        image_2d_view_of_3d: has_i2d3d && i2d3d_feats.image2_d_view_of3_d != 0,
        sampler_2d_view_of_3d: has_i2d3d && i2d3d_feats.sampler2_d_view_of3_d != 0,
        image_view_min_lod: has_min_lod && min_lod_feats.min_lod != 0,
        attachment_feedback_loop_layout: has_afll
            && afll_feats.attachment_feedback_loop_layout != 0,
        dynamic_rendering_local_read: has_drlr && drlr_feats.dynamic_rendering_local_read != 0,
        primitive_topology_list_restart: has_ptlr
            && ptlr_feats.primitive_topology_list_restart != 0,
        format_a4r4g4b4: has_4444 && f4444_feats.format_a4r4g4b4 != 0,
        format_a4b4g4r4: has_4444 && f4444_feats.format_a4b4g4r4 != 0,
        mutable_descriptor_type: has_mutable_desc
            && mutable_desc_feats.mutable_descriptor_type != 0,
        compute_full_subgroups: supported_features13.compute_full_subgroups,
        multiview_geometry_shader: supported_features11.multiview_geometry_shader,
        multiview_tessellation_shader: supported_features11.multiview_tessellation_shader,
        uniform_and_storage_buffer_16bit_access: supported_features11
            .uniform_and_storage_buffer16_bit_access,
        storage_push_constant_16: supported_features11.storage_push_constant16,
    };

    let vendor = GpuVendor::from_vendor_id(base_props.vendor_id, base_props.device_type);

    HostGpuCapabilities {
        physical_device: pdev,
        gpu_index,
        vendor,
        api_version: base_props.api_version,
        driver_version: base_props.driver_version,
        vendor_id: base_props.vendor_id,
        device_id: base_props.device_id,
        device_type: base_props.device_type,
        device_name: cstr_from_i8_array(&base_props.device_name),
        pipeline_cache_uuid: base_props.pipeline_cache_uuid,
        device_uuid: id_props.device_uuid,
        driver_id: if supports_1_2 {
            driver_props.driver_id.as_raw()
        } else {
            0
        },
        driver_name: if supports_1_2 {
            cstr_from_i8_array(&driver_props.driver_name)
        } else {
            String::new()
        },
        driver_info: if supports_1_2 {
            cstr_from_i8_array(&driver_props.driver_info)
        } else {
            String::new()
        },
        conformance_version: if supports_1_2 {
            let cv = driver_props.conformance_version;
            [cv.major, cv.minor, cv.subminor, cv.patch]
        } else {
            [0; 4]
        },
        subgroup_size: subgroup_props.subgroup_size.max(1),
        timestamp_period: base_props.limits.timestamp_period,
        max_memory_allocation_count: base_props.limits.max_memory_allocation_count,
        min_memory_map_alignment: base_props.limits.min_memory_map_alignment as u64,
        min_uniform_buffer_offset_alignment: base_props.limits.min_uniform_buffer_offset_alignment,
        min_storage_buffer_offset_alignment: base_props.limits.min_storage_buffer_offset_alignment,
        device_local_vram_bytes: vram_bytes,
        supports_external_memory_host,
        min_imported_host_pointer_alignment: if supports_external_memory_host {
            ext_mem_host_props
                .min_imported_host_pointer_alignment
                .max(4096)
        } else {
            4096
        },
        supports_robustness2,
        robust_buffer_access2: supports_robustness2 && rob2_feats.robust_buffer_access2 != 0,
        robust_image_access2: supports_robustness2 && rob2_feats.robust_image_access2 != 0,
        null_descriptor: supports_robustness2 && rob2_feats.null_descriptor != 0,
        robust_ubo_access_size_alignment: if supports_robustness2 {
            rob2_props
                .robust_uniform_buffer_access_size_alignment
                .max(1)
        } else {
            1
        },
        robust_ssbo_access_size_alignment: if supports_robustness2 {
            rob2_props
                .robust_storage_buffer_access_size_alignment
                .max(1)
        } else {
            1
        },
        supports_memory_budget,
        supports_device_fault,
        supports_timeline_semaphore: supports_1_2 && f12.timeline_semaphore != 0,
        supports_dynamic_rendering: supports_1_3 && f13.dynamic_rendering != 0,
        supports_synchronization2: supports_1_3 && f13.synchronization2 != 0,
        supports_bda: supports_1_2 && f12.buffer_device_address != 0,
        supports_video_encode_queue,
        supports_drm_format_modifier,
        supports_external_memory_dma_buf,
        supports_external_memory_fd,
        supports_external_semaphore_fd,
        supports_swapchain,
        supports_push_descriptor,
        supports_extended_dynamic_state,
        supports_extended_dynamic_state2,
        supports_extended_dynamic_state3,
        supports_color_write_enable,
        supports_color_write_enable_feature: supports_color_write_enable
            && cwe_feats.color_write_enable != 0,
        supports_maintenance5,
        supports_custom_border_color,
        supports_custom_border_color_feature: supports_custom_border_color
            && cbc_feats.custom_border_colors != 0,
        supports_custom_border_color_without_format: supports_custom_border_color
            && cbc_feats.custom_border_color_without_format != 0,
        supports_index_type_uint8_feature: has_idx_u8 && idx_u8_feats.index_type_uint8 != 0,
        supports_depth_clip_control_feature: has_dcc && dcc_feats.depth_clip_control != 0,
        supports_depth_clamp_zero_one_feature: has_dcz && dcz_feats.depth_clamp_zero_one != 0,
        supports_non_seamless_cube_map_feature: has_nscm && nscm_feats.non_seamless_cube_map != 0,
        supports_dynamic_rendering_unused_attachments_feature: has_drua
            && drua_feats.dynamic_rendering_unused_attachments != 0,
        supports_attachment_feedback_loop_layout_feature: has_afll
            && afll_feats.attachment_feedback_loop_layout != 0,
        supports_image_2d_view_of_3d_feature: has_i2d3d && i2d3d_feats.image2_d_view_of3_d != 0,
        supports_image_view_min_lod_feature: has_min_lod && min_lod_feats.min_lod != 0,
        supports_border_color_swizzle_feature: has_bcs && bcs_feats.border_color_swizzle != 0,
        supports_border_color_swizzle_from_image: has_bcs
            && bcs_feats.border_color_swizzle_from_image != 0,
        supports_maintenance6_feature: has_m6 && m6_feats.maintenance6 != 0,
        supports_dynamic_rendering_local_read_feature: has_drlr
            && drlr_feats.dynamic_rendering_local_read != 0,
        supports_primitive_topology_list_restart_feature: has_ptlr
            && ptlr_feats.primitive_topology_list_restart != 0,
        supports_4444_formats_a4r4g4b4: has_4444 && f4444_feats.format_a4r4g4b4 != 0,
        supports_4444_formats_a4b4g4r4: has_4444 && f4444_feats.format_a4b4g4r4 != 0,
        supports_transform_feedback: supports_transform_feedback
            && tf_feats.transform_feedback != 0,
        supports_geometry_streams: supports_transform_feedback && tf_feats.geometry_streams != 0,
        supports_mutable_descriptor_type_feature: has_mutable_desc
            && mutable_desc_feats.mutable_descriptor_type != 0,
        supports_device_fault_feature: supports_device_fault && fault_feats.device_fault != 0,
        ext_features,
        descriptor_indexing_limits,
        supported_features10,
        supported_features11,
        supported_features12,
        supported_features13,
        host_extensions,
        host_extension_versions,
        memory_properties,
        queue_families,
        raw_limits_bytes,
    }
}

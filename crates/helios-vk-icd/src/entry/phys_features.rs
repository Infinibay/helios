//! Physical device Vulkan 1.0–1.3 and extension feature queries (`vkGetPhysicalDeviceFeatures*`).

use crate::*;

pub(crate) fn fill_physical_device_features() -> vk::PhysicalDeviceFeatures {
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
        if physical_device == vk::PhysicalDevice::null() || p_features.is_null() {
            return;
        }
        // SAFETY: `p_features` checked non-null above.
        unsafe {
            *p_features = fill_physical_device_features();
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
        f2.features = fill_physical_device_features();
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

        // SAFETY: Valid Vulkan `pNext` output chain.
        unsafe {
            if let Some(f11) = find_pnext_mut::<vk::PhysicalDeviceVulkan11Features<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
            ) {
                f11.storage_buffer16_bit_access = vk::TRUE;
                f11.uniform_and_storage_buffer16_bit_access =
                    b(ef.uniform_and_storage_buffer_16bit_access);
                f11.storage_push_constant16 = b(ef.storage_push_constant_16);
                f11.multiview = vk::TRUE;
                f11.multiview_geometry_shader = b(ef.multiview_geometry_shader);
                f11.multiview_tessellation_shader = b(ef.multiview_tessellation_shader);
                f11.variable_pointers_storage_buffer = vk::TRUE;
                f11.variable_pointers = vk::TRUE;
                f11.sampler_ycbcr_conversion = vk::TRUE;
                f11.shader_draw_parameters = vk::TRUE;
            }
            if let Some(f12) = find_pnext_mut::<vk::PhysicalDeviceVulkan12Features<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            ) {
                f12.sampler_mirror_clamp_to_edge = vk::TRUE;
                f12.draw_indirect_count = vk::TRUE;
                f12.storage_buffer8_bit_access = vk::TRUE;
                f12.uniform_and_storage_buffer8_bit_access = vk::TRUE;
                f12.storage_push_constant8 = vk::TRUE;
                f12.shader_int8 = vk::TRUE;
                f12.descriptor_indexing = vk::TRUE;
                f12.shader_input_attachment_array_dynamic_indexing = vk::TRUE;
                f12.shader_uniform_texel_buffer_array_dynamic_indexing = vk::TRUE;
                f12.shader_storage_texel_buffer_array_dynamic_indexing = vk::TRUE;
                f12.shader_uniform_buffer_array_non_uniform_indexing = vk::TRUE;
                f12.shader_sampled_image_array_non_uniform_indexing = vk::TRUE;
                f12.shader_storage_buffer_array_non_uniform_indexing = vk::TRUE;
                f12.shader_storage_image_array_non_uniform_indexing = vk::TRUE;
                f12.shader_input_attachment_array_non_uniform_indexing = vk::TRUE;
                f12.shader_uniform_texel_buffer_array_non_uniform_indexing = vk::TRUE;
                f12.shader_storage_texel_buffer_array_non_uniform_indexing = vk::TRUE;
                f12.descriptor_binding_uniform_buffer_update_after_bind = vk::TRUE;
                f12.descriptor_binding_sampled_image_update_after_bind = vk::TRUE;
                f12.descriptor_binding_storage_image_update_after_bind = vk::TRUE;
                f12.descriptor_binding_storage_buffer_update_after_bind = vk::TRUE;
                f12.descriptor_binding_uniform_texel_buffer_update_after_bind = vk::TRUE;
                f12.descriptor_binding_storage_texel_buffer_update_after_bind = vk::TRUE;
                f12.descriptor_binding_update_unused_while_pending = vk::TRUE;
                f12.descriptor_binding_partially_bound = vk::TRUE;
                f12.descriptor_binding_variable_descriptor_count = vk::TRUE;
                f12.runtime_descriptor_array = vk::TRUE;
                f12.sampler_filter_minmax = vk::TRUE;
                f12.scalar_block_layout = vk::TRUE;
                f12.imageless_framebuffer = vk::FALSE;
                f12.uniform_buffer_standard_layout = vk::TRUE;
                f12.shader_subgroup_extended_types = vk::TRUE;
                f12.separate_depth_stencil_layouts = vk::TRUE;
                f12.host_query_reset = vk::TRUE;
                f12.timeline_semaphore = vk::TRUE;
                f12.buffer_device_address = bda_flag;
                f12.vulkan_memory_model = vk::TRUE;
                f12.vulkan_memory_model_device_scope = vk::TRUE;
                f12.shader_output_viewport_index = vk::TRUE;
                f12.shader_output_layer = vk::TRUE;
                f12.subgroup_broadcast_dynamic_id = vk::TRUE;
            }
            if let Some(f13) = find_pnext_mut::<vk::PhysicalDeviceVulkan13Features<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            ) {
                f13.robust_image_access = vk::TRUE;
                f13.inline_uniform_block = vk::TRUE;
                f13.descriptor_binding_inline_uniform_block_update_after_bind = vk::TRUE;
                f13.pipeline_creation_cache_control = vk::TRUE;
                f13.private_data = vk::TRUE;
                f13.shader_demote_to_helper_invocation = vk::TRUE;
                f13.shader_terminate_invocation = vk::TRUE;
                f13.subgroup_size_control = vk::TRUE;
                f13.compute_full_subgroups = b(ef.compute_full_subgroups);
                f13.synchronization2 = vk::TRUE;
                f13.shader_zero_initialize_workgroup_memory = vk::TRUE;
                f13.dynamic_rendering = vk::TRUE;
                f13.shader_integer_dot_product = vk::TRUE;
                f13.maintenance4 = vk::TRUE;
            }
            // Standalone KHR/EXT feature structs queried directly by Mesa Zink, DXVK, and VKD3D:
            if let Some(s16) = find_pnext_mut::<vk::PhysicalDevice16BitStorageFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
            ) {
                s16.storage_buffer16_bit_access = vk::TRUE;
                s16.uniform_and_storage_buffer16_bit_access =
                    b(ef.uniform_and_storage_buffer_16bit_access);
                s16.storage_push_constant16 = b(ef.storage_push_constant_16);
                s16.storage_input_output16 = vk::FALSE;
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
                tl.timeline_semaphore = vk::TRUE;
            }
            if let Some(dr) = find_pnext_mut::<vk::PhysicalDeviceDynamicRenderingFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES,
            ) {
                dr.dynamic_rendering = vk::TRUE;
            }
            if let Some(s2) = find_pnext_mut::<vk::PhysicalDeviceSynchronization2Features<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
            ) {
                s2.synchronization2 = vk::TRUE;
            }
            if let Some(m4) = find_pnext_mut::<vk::PhysicalDeviceMaintenance4Features<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES,
            ) {
                m4.maintenance4 = vk::TRUE;
            }
            if let Some(sbl) = find_pnext_mut::<vk::PhysicalDeviceScalarBlockLayoutFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES,
            ) {
                sbl.scalar_block_layout = vk::TRUE;
            }
            if let Some(sdsl) =
                find_pnext_mut::<vk::PhysicalDeviceSeparateDepthStencilLayoutsFeatures<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES,
                )
            {
                sdsl.separate_depth_stencil_layouts = vk::TRUE;
            }
            if let Some(hqr) = find_pnext_mut::<vk::PhysicalDeviceHostQueryResetFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES,
            ) {
                hqr.host_query_reset = vk::TRUE;
            }
            if let Some(sdp) = find_pnext_mut::<vk::PhysicalDeviceShaderDrawParametersFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES,
            ) {
                sdp.shader_draw_parameters = vk::TRUE;
            }
            if let Some(mv) = find_pnext_mut::<vk::PhysicalDeviceMultiviewFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_MULTIVIEW_FEATURES,
            ) {
                mv.multiview = vk::TRUE;
                mv.multiview_geometry_shader = b(ef.multiview_geometry_shader);
                mv.multiview_tessellation_shader = b(ef.multiview_tessellation_shader);
            }
            if let Some(di) = find_pnext_mut::<vk::PhysicalDeviceDescriptorIndexingFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES,
            ) {
                di.shader_input_attachment_array_dynamic_indexing = vk::TRUE;
                di.shader_uniform_texel_buffer_array_dynamic_indexing = vk::TRUE;
                di.shader_storage_texel_buffer_array_dynamic_indexing = vk::TRUE;
                di.shader_uniform_buffer_array_non_uniform_indexing = vk::TRUE;
                di.shader_sampled_image_array_non_uniform_indexing = vk::TRUE;
                di.shader_storage_buffer_array_non_uniform_indexing = vk::TRUE;
                di.shader_storage_image_array_non_uniform_indexing = vk::TRUE;
                di.shader_input_attachment_array_non_uniform_indexing = vk::TRUE;
                di.shader_uniform_texel_buffer_array_non_uniform_indexing = vk::TRUE;
                di.shader_storage_texel_buffer_array_non_uniform_indexing = vk::TRUE;
                di.descriptor_binding_uniform_buffer_update_after_bind = vk::TRUE;
                di.descriptor_binding_sampled_image_update_after_bind = vk::TRUE;
                di.descriptor_binding_storage_image_update_after_bind = vk::TRUE;
                di.descriptor_binding_storage_buffer_update_after_bind = vk::TRUE;
                di.descriptor_binding_uniform_texel_buffer_update_after_bind = vk::TRUE;
                di.descriptor_binding_storage_texel_buffer_update_after_bind = vk::TRUE;
                di.descriptor_binding_update_unused_while_pending = vk::TRUE;
                di.descriptor_binding_partially_bound = vk::TRUE;
                di.descriptor_binding_variable_descriptor_count = vk::TRUE;
                di.runtime_descriptor_array = vk::TRUE;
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
                ub.uniform_buffer_standard_layout = vk::TRUE;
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
                iub.inline_uniform_block = vk::TRUE;
                iub.descriptor_binding_inline_uniform_block_update_after_bind = vk::TRUE;
            }
            if let Some(pd_f) = find_pnext_mut::<vk::PhysicalDevicePrivateDataFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES,
            ) {
                pd_f.private_data = vk::TRUE;
            }
            if let Some(pcc) =
                find_pnext_mut::<vk::PhysicalDevicePipelineCreationCacheControlFeatures<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES,
                )
            {
                pcc.pipeline_creation_cache_control = vk::TRUE;
            }
            if let Some(ssc) = find_pnext_mut::<vk::PhysicalDeviceSubgroupSizeControlFeatures<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
            ) {
                ssc.subgroup_size_control = vk::TRUE;
                ssc.compute_full_subgroups = b(ef.compute_full_subgroups);
            }
            if let Some(dem) =
                find_pnext_mut::<vk::PhysicalDeviceShaderDemoteToHelperInvocationFeatures<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES,
                )
            {
                dem.shader_demote_to_helper_invocation = vk::TRUE;
            }
            if let Some(eds1) =
                find_pnext_mut::<vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT,
                )
            {
                eds1.extended_dynamic_state = vk::TRUE;
            }
            if let Some(eds2) =
                find_pnext_mut::<vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT,
                )
            {
                eds2.extended_dynamic_state2 = b(ef.eds2);
                eds2.extended_dynamic_state2_logic_op = b(ef.eds2_logic_op);
                eds2.extended_dynamic_state2_patch_control_points = b(ef.eds2_patch_control_points);
            }
            if let Some(eds3) =
                find_pnext_mut::<vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT,
                )
            {
                // Explicitly zero all unimplemented EDS3 bits while preserving `s_type`/`p_next`.
                let (s_type, p_next) = (eds3.s_type, eds3.p_next);
                *eds3 = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
                eds3.s_type = s_type;
                eds3.p_next = p_next;
                let has_bit = |bit: u32| b((ef.eds3_mask & bit) != 0);
                eds3.extended_dynamic_state3_polygon_mode = has_bit(eds3_bit::POLYGON_MODE);
                eds3.extended_dynamic_state3_rasterization_samples =
                    has_bit(eds3_bit::RASTERIZATION_SAMPLES);
                eds3.extended_dynamic_state3_sample_mask = has_bit(eds3_bit::SAMPLE_MASK);
                eds3.extended_dynamic_state3_alpha_to_coverage_enable =
                    has_bit(eds3_bit::ALPHA_TO_COVERAGE_ENABLE);
                eds3.extended_dynamic_state3_alpha_to_one_enable =
                    has_bit(eds3_bit::ALPHA_TO_ONE_ENABLE);
                eds3.extended_dynamic_state3_logic_op_enable = has_bit(eds3_bit::LOGIC_OP_ENABLE);
                eds3.extended_dynamic_state3_color_blend_enable =
                    has_bit(eds3_bit::COLOR_BLEND_ENABLE);
                eds3.extended_dynamic_state3_color_blend_equation =
                    has_bit(eds3_bit::COLOR_BLEND_EQUATION);
                eds3.extended_dynamic_state3_color_write_mask = has_bit(eds3_bit::COLOR_WRITE_MASK);
                eds3.extended_dynamic_state3_depth_clamp_enable =
                    has_bit(eds3_bit::DEPTH_CLAMP_ENABLE);
                eds3.extended_dynamic_state3_depth_clip_enable =
                    has_bit(eds3_bit::DEPTH_CLIP_ENABLE);
                eds3.extended_dynamic_state3_provoking_vertex_mode =
                    has_bit(eds3_bit::PROVOKING_VERTEX_MODE);
                eds3.extended_dynamic_state3_line_rasterization_mode =
                    has_bit(eds3_bit::LINE_RASTERIZATION_MODE);
                eds3.extended_dynamic_state3_line_stipple_enable =
                    has_bit(eds3_bit::LINE_STIPPLE_ENABLE);
                eds3.extended_dynamic_state3_depth_clip_negative_one_to_one =
                    has_bit(eds3_bit::DEPTH_CLIP_NEGATIVE_ONE_TO_ONE);
                eds3.extended_dynamic_state3_tessellation_domain_origin =
                    has_bit(eds3_bit::TESSELLATION_DOMAIN_ORIGIN);
                eds3.extended_dynamic_state3_rasterization_stream =
                    has_bit(eds3_bit::RASTERIZATION_STREAM);
            }
            if let Some(cwe) = find_pnext_mut::<vk::PhysicalDeviceColorWriteEnableFeaturesEXT<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT,
            ) {
                cwe.color_write_enable = b(ef.color_write_enable);
            }
            if let Some(cbc) = find_pnext_mut::<vk::PhysicalDeviceCustomBorderColorFeaturesEXT<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT,
            ) {
                cbc.custom_border_colors = b(ef.custom_border_color);
                cbc.custom_border_color_without_format = b(ef.custom_border_color_without_format);
            }
            if let Some(vad) =
                find_pnext_mut::<vk::PhysicalDeviceVertexAttributeDivisorFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT,
                )
            {
                vad.vertex_attribute_instance_rate_divisor =
                    b(ef.vertex_attribute_instance_rate_divisor);
                vad.vertex_attribute_instance_rate_zero_divisor =
                    b(ef.vertex_attribute_instance_rate_zero_divisor);
            }
            if let Some(pv) = find_pnext_mut::<vk::PhysicalDeviceProvokingVertexFeaturesEXT<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT,
            ) {
                pv.provoking_vertex_last = b(ef.provoking_vertex_last);
                pv.transform_feedback_preserves_provoking_vertex =
                    b(ef.transform_feedback_preserves_provoking_vertex);
            }
            if let Some(fsb) =
                find_pnext_mut::<vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR,
                )
            {
                fsb.fragment_shader_barycentric = b(ef.fragment_shader_barycentric);
            }
            if let Some(lr) = find_pnext_mut::<vk::PhysicalDeviceLineRasterizationFeaturesEXT<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_EXT,
            ) {
                lr.rectangular_lines = b(ef.rectangular_lines);
                lr.bresenham_lines = b(ef.bresenham_lines);
                lr.smooth_lines = b(ef.smooth_lines);
                lr.stippled_rectangular_lines = b(ef.stippled_rectangular_lines);
                lr.stippled_bresenham_lines = b(ef.stippled_bresenham_lines);
                lr.stippled_smooth_lines = b(ef.stippled_smooth_lines);
            }
            if let Some(tf) = find_pnext_mut::<vk::PhysicalDeviceTransformFeedbackFeaturesEXT<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT,
            ) {
                tf.transform_feedback = b(ef.transform_feedback);
                tf.geometry_streams = b(ef.geometry_streams);
            }
            if let Some(dce) = find_pnext_mut::<vk::PhysicalDeviceDepthClipEnableFeaturesEXT<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT,
            ) {
                dce.depth_clip_enable = b(ef.depth_clip_enable);
            }
            if let Some(cr) = find_pnext_mut::<vk::PhysicalDeviceConditionalRenderingFeaturesEXT<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT,
            ) {
                cr.conditional_rendering = vk::FALSE;
                cr.inherited_conditional_rendering = vk::FALSE;
            }
            if let Some(r2) = find_pnext_mut::<vk::PhysicalDeviceRobustness2FeaturesEXT<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT,
            ) {
                r2.robust_buffer_access2 = r2_flag;
                r2.robust_image_access2 = r2_flag;
                r2.null_descriptor = r2_flag;
            }
            if let Some(pid) = find_pnext_mut::<vk::PhysicalDevicePresentIdFeaturesKHR<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR,
            ) {
                pid.present_id = vk::TRUE;
            }
            if let Some(pw) = find_pnext_mut::<vk::PhysicalDevicePresentWaitFeaturesKHR<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR,
            ) {
                pw.present_wait = vk::TRUE;
            }
            if let Some(m5) = find_pnext_mut::<vk::PhysicalDeviceMaintenance5FeaturesKHR<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR,
            ) {
                m5.maintenance5 = b(ef.maintenance5);
            }
            let has_ext = |name: &str| {
                pd.snapshot
                    .supported_extensions
                    .iter()
                    .any(|e| e.name == name)
            };
            if let Some(vad_khr) =
                find_pnext_mut::<vk::PhysicalDeviceVertexAttributeDivisorFeaturesKHR<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_KHR,
                )
            {
                vad_khr.vertex_attribute_instance_rate_divisor =
                    b(ef.vertex_attribute_instance_rate_divisor);
                vad_khr.vertex_attribute_instance_rate_zero_divisor =
                    b(ef.vertex_attribute_instance_rate_zero_divisor);
            }
            if let Some(lr_khr) = find_pnext_mut::<vk::PhysicalDeviceLineRasterizationFeaturesKHR<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR,
            ) {
                lr_khr.rectangular_lines = b(ef.rectangular_lines);
                lr_khr.bresenham_lines = b(ef.bresenham_lines);
                lr_khr.smooth_lines = b(ef.smooth_lines);
                lr_khr.stippled_rectangular_lines = b(ef.stippled_rectangular_lines);
                lr_khr.stippled_bresenham_lines = b(ef.stippled_bresenham_lines);
                lr_khr.stippled_smooth_lines = b(ef.stippled_smooth_lines);
            }
            if let Some(u8f) = find_pnext_mut::<vk::PhysicalDeviceIndexTypeUint8FeaturesKHR<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_KHR,
            ) {
                u8f.index_type_uint8 = vk::Bool32::from(
                    has_ext("VK_KHR_index_type_uint8") || has_ext("VK_EXT_index_type_uint8"),
                );
            }
            if let Some(dcc) = find_pnext_mut::<vk::PhysicalDeviceDepthClipControlFeaturesEXT<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT,
            ) {
                dcc.depth_clip_control = b(ef.depth_clip_control);
            }
            if let Some(dcz) = find_pnext_mut::<vk::PhysicalDeviceDepthClampZeroOneFeaturesEXT<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT,
            ) {
                dcz.depth_clamp_zero_one = vk::Bool32::from(
                    has_ext("VK_KHR_depth_clamp_zero_one")
                        || has_ext("VK_EXT_depth_clamp_zero_one"),
                );
            }
            if let Some(nscm) = find_pnext_mut::<vk::PhysicalDeviceNonSeamlessCubeMapFeaturesEXT<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT,
            ) {
                nscm.non_seamless_cube_map =
                    vk::Bool32::from(has_ext("VK_EXT_non_seamless_cube_map"));
            }
            if let Some(drua) =
                find_pnext_mut::<vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT,
                )
            {
                drua.dynamic_rendering_unused_attachments =
                    vk::Bool32::from(has_ext("VK_EXT_dynamic_rendering_unused_attachments"));
            }
            if let Some(afll) =
                find_pnext_mut::<vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT,
                )
            {
                afll.attachment_feedback_loop_layout = b(ef.attachment_feedback_loop_layout);
            }
            if let Some(i2d3d) = find_pnext_mut::<vk::PhysicalDeviceImage2DViewOf3DFeaturesEXT<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT,
            ) {
                i2d3d.image2_d_view_of3_d = b(ef.image_2d_view_of_3d);
                i2d3d.sampler2_d_view_of3_d = b(ef.sampler_2d_view_of_3d);
            }
            if let Some(mlod) = find_pnext_mut::<vk::PhysicalDeviceImageViewMinLodFeaturesEXT<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT,
            ) {
                mlod.min_lod = b(ef.image_view_min_lod);
            }
            if let Some(bcs) = find_pnext_mut::<vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT,
            ) {
                bcs.border_color_swizzle = b(ef.border_color_swizzle);
                bcs.border_color_swizzle_from_image = b(ef.border_color_swizzle_from_image);
            }
            if let Some(m6) = find_pnext_mut::<vk::PhysicalDeviceMaintenance6FeaturesKHR<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR,
            ) {
                m6.maintenance6 = b(ef.maintenance6);
            }
            if let Some(drlr) =
                find_pnext_mut::<vk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR,
                )
            {
                drlr.dynamic_rendering_local_read = b(ef.dynamic_rendering_local_read);
            }
            if let Some(ptlr) =
                find_pnext_mut::<vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT,
                )
            {
                ptlr.primitive_topology_list_restart = b(ef.primitive_topology_list_restart);
            }
            if let Some(f4444) = find_pnext_mut::<vk::PhysicalDevice4444FormatsFeaturesEXT<'_>>(
                f2.p_next,
                vk::StructureType::PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT,
            ) {
                f4444.format_a4r4g4b4 = b(ef.format_a4r4g4b4);
                f4444.format_a4b4g4r4 = b(ef.format_a4b4g4r4);
            }
            if let Some(gpl) =
                find_pnext_mut::<vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT<'_>>(
                    f2.p_next,
                    vk::StructureType::PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT,
                )
            {
                gpl.graphics_pipeline_library = vk::FALSE;
            }
        }
    });
}

//! Extension-specific `VkPhysicalDevice*Properties*` pNext chain population.

use crate::*;

pub(super) unsafe fn fill_extension_properties(pd: &IcdPhysicalDevice, p_next: *mut c_void) {
    let sg_snap = &pd.snapshot.subgroup_properties;
    let sg_size = if sg_snap.subgroup_size != 0 {
        sg_snap.subgroup_size
    } else {
        pd.snapshot.subgroup_size.max(32)
    };
    let sg_min = if sg_snap.min_subgroup_size != 0 {
        sg_snap.min_subgroup_size
    } else {
        sg_size
    };
    let sg_max = if sg_snap.max_subgroup_size != 0 {
        sg_snap.max_subgroup_size
    } else {
        sg_size
    };
    let sg_max_wg = if sg_snap.max_compute_workgroup_subgroups != 0 {
        sg_snap.max_compute_workgroup_subgroups
    } else {
        32
    };
    let sg_req_stages = if sg_snap.required_subgroup_size_stages != 0 {
        vk::ShaderStageFlags::from_raw(sg_snap.required_subgroup_size_stages)
    } else {
        vk::ShaderStageFlags::ALL
    };
    let fc = &pd.snapshot.float_controls_properties;
    let fc_has =
        fc.flags != 0 || fc.denorm_behavior_independence != 0 || fc.rounding_mode_independence != 0;
    let fc_bit = |bit: u32, fallback: bool| -> vk::Bool32 {
        if fc_has {
            vk::Bool32::from((fc.flags & (1u32 << bit)) != 0)
        } else {
            vk::Bool32::from(fallback)
        }
    };
    // SAFETY: Caller guarantees `p_next` is a valid mutable Vulkan `pNext` chain.
    unsafe {
        if let Some(iub) = find_pnext_mut::<vk::PhysicalDeviceInlineUniformBlockProperties<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_PROPERTIES,
        ) {
            iub.max_inline_uniform_block_size = 256;
            iub.max_per_stage_descriptor_inline_uniform_blocks = 32;
            iub.max_per_stage_descriptor_update_after_bind_inline_uniform_blocks = 32;
            iub.max_descriptor_set_inline_uniform_blocks = 32;
            iub.max_descriptor_set_update_after_bind_inline_uniform_blocks = 32;
        }
        if let Some(ssc) = find_pnext_mut::<vk::PhysicalDeviceSubgroupSizeControlProperties<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES,
        ) {
            ssc.min_subgroup_size = sg_min;
            ssc.max_subgroup_size = sg_max;
            ssc.max_compute_workgroup_subgroups = sg_max_wg;
            ssc.required_subgroup_size_stages = sg_req_stages;
        }
        if let Some(fcp) = find_pnext_mut::<vk::PhysicalDeviceFloatControlsProperties<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES,
        ) {
            fcp.denorm_behavior_independence = if fc_has {
                vk::ShaderFloatControlsIndependence::from_raw(fc.denorm_behavior_independence)
            } else {
                vk::ShaderFloatControlsIndependence::ALL
            };
            fcp.rounding_mode_independence = if fc_has {
                vk::ShaderFloatControlsIndependence::from_raw(fc.rounding_mode_independence)
            } else {
                vk::ShaderFloatControlsIndependence::ALL
            };
            fcp.shader_signed_zero_inf_nan_preserve_float16 = fc_bit(0, false);
            fcp.shader_signed_zero_inf_nan_preserve_float32 = fc_bit(1, true);
            fcp.shader_signed_zero_inf_nan_preserve_float64 = fc_bit(2, true);
            fcp.shader_denorm_preserve_float16 = fc_bit(3, false);
            fcp.shader_denorm_preserve_float32 = fc_bit(4, true);
            fcp.shader_denorm_preserve_float64 = fc_bit(5, true);
            fcp.shader_denorm_flush_to_zero_float16 = fc_bit(6, false);
            fcp.shader_denorm_flush_to_zero_float32 = fc_bit(7, true);
            fcp.shader_denorm_flush_to_zero_float64 = fc_bit(8, false);
            fcp.shader_rounding_mode_rte_float16 = fc_bit(9, false);
            fcp.shader_rounding_mode_rte_float32 = fc_bit(10, true);
            fcp.shader_rounding_mode_rte_float64 = fc_bit(11, true);
            fcp.shader_rounding_mode_rtz_float16 = fc_bit(12, false);
            fcp.shader_rounding_mode_rtz_float32 = fc_bit(13, true);
            fcp.shader_rounding_mode_rtz_float64 = fc_bit(14, true);
        }
        if let Some(pc) = find_pnext_mut::<vk::PhysicalDevicePointClippingProperties<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_POINT_CLIPPING_PROPERTIES,
        ) {
            pc.point_clipping_behavior = vk::PointClippingBehavior::ALL_CLIP_PLANES;
        }
        if let Some(vad) = find_pnext_mut::<vk::PhysicalDeviceVertexAttributeDivisorPropertiesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_EXT,
        ) {
            vad.max_vertex_attrib_divisor = u32::MAX;
        }
        if let Some(vad_khr) =
            find_pnext_mut::<vk::PhysicalDeviceVertexAttributeDivisorPropertiesKHR<'_>>(
                p_next,
                vk::StructureType::PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_PROPERTIES_KHR,
            )
        {
            vad_khr.max_vertex_attrib_divisor = u32::MAX;
            vad_khr.supports_non_zero_first_instance = vk::TRUE;
        }
        if let Some(cbc) = find_pnext_mut::<vk::PhysicalDeviceCustomBorderColorPropertiesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_PROPERTIES_EXT,
        ) {
            let has_cbc = pd
                .snapshot
                .supported_extensions
                .iter()
                .any(|e| e.name == "VK_EXT_custom_border_color");
            cbc.max_custom_border_color_samplers = if has_cbc { 4096 } else { 0 };
        }
        if let Some(pv) = find_pnext_mut::<vk::PhysicalDeviceProvokingVertexPropertiesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_PROVOKING_VERTEX_PROPERTIES_EXT,
        ) {
            pv.provoking_vertex_mode_per_pipeline = vk::TRUE;
            pv.transform_feedback_preserves_triangle_fan_provoking_vertex = vk::FALSE;
        }
        if let Some(lr) = find_pnext_mut::<vk::PhysicalDeviceLineRasterizationPropertiesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES_EXT,
        ) {
            lr.line_sub_pixel_precision_bits = 8;
        }
        if let Some(lr_khr) = find_pnext_mut::<vk::PhysicalDeviceLineRasterizationPropertiesKHR<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_LINE_RASTERIZATION_PROPERTIES_KHR,
        ) {
            lr_khr.line_sub_pixel_precision_bits = 8;
        }
        if let Some(m6p) = find_pnext_mut::<vk::PhysicalDeviceMaintenance6PropertiesKHR<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_6_PROPERTIES_KHR,
        ) {
            m6p.block_texel_view_compatible_multiple_layers = vk::TRUE;
            m6p.max_combined_image_sampler_descriptor_count = 1;
            m6p.fragment_shading_rate_clamp_combiner_inputs = vk::FALSE;
        }
        if let Some(tf) = find_pnext_mut::<vk::PhysicalDeviceTransformFeedbackPropertiesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT,
        ) {
            let has_tf = pd
                .snapshot
                .supported_extensions
                .iter()
                .any(|e| e.name == "VK_EXT_transform_feedback");
            if has_tf {
                tf.max_transform_feedback_streams = 4;
                tf.max_transform_feedback_buffers = 4;
                tf.max_transform_feedback_buffer_size = u32::MAX as u64;
                tf.max_transform_feedback_stream_data_size = 2048;
                tf.max_transform_feedback_buffer_data_size = 512;
                tf.max_transform_feedback_buffer_data_stride = 2048;
                tf.transform_feedback_queries = vk::TRUE;
                tf.transform_feedback_streams_lines_triangles = vk::FALSE;
                tf.transform_feedback_rasterization_stream_select = vk::TRUE;
                tf.transform_feedback_draw = vk::TRUE;
            } else {
                tf.max_transform_feedback_streams = 0;
                tf.max_transform_feedback_buffers = 0;
                tf.max_transform_feedback_buffer_size = 0;
                tf.max_transform_feedback_stream_data_size = 0;
                tf.max_transform_feedback_buffer_data_size = 0;
                tf.max_transform_feedback_buffer_data_stride = 0;
                tf.transform_feedback_queries = vk::FALSE;
                tf.transform_feedback_streams_lines_triangles = vk::FALSE;
                tf.transform_feedback_rasterization_stream_select = vk::FALSE;
                tf.transform_feedback_draw = vk::FALSE;
            }
        }
        if let Some(eds3) = find_pnext_mut::<vk::PhysicalDeviceExtendedDynamicState3PropertiesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_PROPERTIES_EXT,
        ) {
            eds3.dynamic_primitive_topology_unrestricted =
                vk::Bool32::from(pd.snapshot.dynamic_primitive_topology_unrestricted);
        }
        if let Some(pd_push) = find_pnext_mut::<vk::PhysicalDevicePushDescriptorPropertiesKHR<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR,
        ) {
            pd_push.max_push_descriptors = 32;
        }
        if let Some(r2p) = find_pnext_mut::<vk::PhysicalDeviceRobustness2PropertiesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_ROBUSTNESS_2_PROPERTIES_EXT,
        ) {
            r2p.robust_storage_buffer_access_size_alignment =
                pd.snapshot.robust_ssbo_access_size_alignment.max(1);
            r2p.robust_uniform_buffer_access_size_alignment =
                if pd.snapshot.robust_ubo_access_size_alignment != 0 {
                    pd.snapshot.robust_ubo_access_size_alignment
                } else {
                    256
                };
        }
        if let Some(crp) =
            find_pnext_mut::<vk::PhysicalDeviceConservativeRasterizationPropertiesEXT<'_>>(
                p_next,
                vk::StructureType::PHYSICAL_DEVICE_CONSERVATIVE_RASTERIZATION_PROPERTIES_EXT,
            )
        {
            let c = &pd.snapshot.conservative_rasterization_properties;
            let cb = |bit: u32| vk::Bool32::from((c.flags & (1u32 << bit)) != 0);
            crp.primitive_overestimation_size = c.primitive_overestimation_size;
            crp.max_extra_primitive_overestimation_size = c.max_extra_primitive_overestimation_size;
            crp.extra_primitive_overestimation_size_granularity =
                c.extra_primitive_overestimation_size_granularity;
            crp.primitive_underestimation = cb(0);
            crp.conservative_point_and_line_rasterization = cb(1);
            crp.degenerate_triangles_rasterized = cb(2);
            crp.degenerate_lines_rasterized = cb(3);
            crp.fully_covered_fragment_shader_input_variable = cb(4);
            crp.conservative_rasterization_post_depth_coverage = cb(5);
        }
        if let Some(fsrp) = find_pnext_mut::<vk::PhysicalDeviceFragmentShadingRatePropertiesKHR<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_PROPERTIES_KHR,
        ) {
            let f = &pd.snapshot.fragment_shading_rate_properties;
            let fb = |bit: u32| vk::Bool32::from((f.flags & (1u32 << bit)) != 0);
            fsrp.min_fragment_shading_rate_attachment_texel_size = vk::Extent2D {
                width: f.min_attachment_texel_size[0],
                height: f.min_attachment_texel_size[1],
            };
            fsrp.max_fragment_shading_rate_attachment_texel_size = vk::Extent2D {
                width: f.max_attachment_texel_size[0],
                height: f.max_attachment_texel_size[1],
            };
            fsrp.max_fragment_shading_rate_attachment_texel_size_aspect_ratio =
                f.max_attachment_texel_size_aspect_ratio;
            fsrp.primitive_fragment_shading_rate_with_multiple_viewports = fb(0);
            fsrp.layered_shading_rate_attachments = fb(1);
            fsrp.fragment_shading_rate_non_trivial_combiner_ops = fb(2);
            fsrp.max_fragment_size = vk::Extent2D {
                width: f.max_fragment_size[0],
                height: f.max_fragment_size[1],
            };
            fsrp.max_fragment_size_aspect_ratio = f.max_fragment_size_aspect_ratio;
            fsrp.max_fragment_shading_rate_coverage_samples = f.max_coverage_samples;
            fsrp.max_fragment_shading_rate_rasterization_samples =
                vk::SampleCountFlags::from_raw(f.max_rasterization_samples);
            fsrp.fragment_shading_rate_with_shader_depth_stencil_writes = fb(3);
            fsrp.fragment_shading_rate_with_sample_mask = fb(4);
            fsrp.fragment_shading_rate_with_shader_sample_mask = fb(5);
            fsrp.fragment_shading_rate_with_conservative_rasterization = fb(6);
            fsrp.fragment_shading_rate_with_fragment_shader_interlock = fb(7);
            fsrp.fragment_shading_rate_with_custom_sample_locations = fb(8);
            fsrp.fragment_shading_rate_strict_multiply_combiner = fb(9);
        }
        if let Some(msp) = find_pnext_mut::<vk::PhysicalDeviceMeshShaderPropertiesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT,
        ) {
            let m = &pd.snapshot.mesh_shader_properties;
            let mb = |bit: u8| vk::Bool32::from((m.pref_flags & (1u8 << bit)) != 0);
            msp.max_task_work_group_total_count = m.max_task_work_group_total_count;
            msp.max_task_work_group_count = m.max_task_work_group_count;
            msp.max_task_work_group_invocations = m.max_task_work_group_invocations;
            msp.max_task_work_group_size = m.max_task_work_group_size;
            msp.max_task_payload_size = m.max_task_payload_size;
            msp.max_task_shared_memory_size = m.max_task_shared_memory_size;
            msp.max_task_payload_and_shared_memory_size = m.max_task_payload_and_shared_memory_size;
            msp.max_mesh_work_group_total_count = m.max_mesh_work_group_total_count;
            msp.max_mesh_work_group_count = m.max_mesh_work_group_count;
            msp.max_mesh_work_group_invocations = m.max_mesh_work_group_invocations;
            msp.max_mesh_work_group_size = m.max_mesh_work_group_size;
            msp.max_mesh_shared_memory_size = m.max_mesh_shared_memory_size;
            msp.max_mesh_payload_and_shared_memory_size = m.max_mesh_payload_and_shared_memory_size;
            msp.max_mesh_output_memory_size = m.max_mesh_output_memory_size;
            msp.max_mesh_payload_and_output_memory_size = m.max_mesh_payload_and_output_memory_size;
            msp.max_mesh_output_components = m.max_mesh_output_components;
            msp.max_mesh_output_vertices = m.max_mesh_output_vertices;
            msp.max_mesh_output_primitives = m.max_mesh_output_primitives;
            msp.max_mesh_output_layers = m.max_mesh_output_layers;
            msp.max_mesh_multiview_view_count = m.max_mesh_multiview_view_count;
            msp.mesh_output_per_vertex_granularity = m.mesh_output_per_vertex_granularity;
            msp.mesh_output_per_primitive_granularity = m.mesh_output_per_primitive_granularity;
            msp.max_preferred_task_work_group_invocations =
                m.max_preferred_task_work_group_invocations;
            msp.max_preferred_mesh_work_group_invocations =
                m.max_preferred_mesh_work_group_invocations;
            msp.prefers_local_invocation_vertex_output = mb(0);
            msp.prefers_local_invocation_primitive_output = mb(1);
            msp.prefers_compact_vertex_output = mb(2);
            msp.prefers_compact_primitive_output = mb(3);
        }
        if let Some(gplp) =
            find_pnext_mut::<vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT<'_>>(
                p_next,
                vk::StructureType::PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_PROPERTIES_EXT,
            )
        {
            gplp.graphics_pipeline_library_fast_linking = vk::FALSE;
            gplp.graphics_pipeline_library_independent_interpolation_decoration = vk::FALSE;
        }
        if let Some(m5p) = find_pnext_mut::<vk::PhysicalDeviceMaintenance5PropertiesKHR<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_5_PROPERTIES_KHR,
        ) {
            m5p.early_fragment_multisample_coverage_after_sample_counting = vk::TRUE;
            m5p.early_fragment_sample_mask_test_before_sample_counting = vk::TRUE;
            m5p.depth_stencil_swizzle_one_support = vk::TRUE;
            m5p.polygon_mode_point_size = vk::TRUE;
            m5p.non_strict_single_pixel_wide_lines_use_parallelogram = vk::FALSE;
            m5p.non_strict_wide_lines_use_parallelogram = vk::FALSE;
        }
        let rt = &pd.snapshot.ray_tracing;
        if let Some(asp) = find_pnext_mut::<vk::PhysicalDeviceAccelerationStructurePropertiesKHR<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR,
        ) {
            asp.max_geometry_count = rt.max_geometry_count;
            asp.max_instance_count = rt.max_instance_count;
            asp.max_primitive_count = rt.max_primitive_count;
            asp.max_per_stage_descriptor_acceleration_structures =
                rt.max_per_stage_descriptor_acceleration_structures;
            asp.max_per_stage_descriptor_update_after_bind_acceleration_structures =
                rt.max_per_stage_descriptor_update_after_bind_acceleration_structures;
            asp.max_descriptor_set_acceleration_structures =
                rt.max_descriptor_set_acceleration_structures;
            asp.max_descriptor_set_update_after_bind_acceleration_structures =
                rt.max_descriptor_set_update_after_bind_acceleration_structures;
            asp.min_acceleration_structure_scratch_offset_alignment =
                rt.min_acceleration_structure_scratch_offset_alignment;
        }
        if let Some(rtp) = find_pnext_mut::<vk::PhysicalDeviceRayTracingPipelinePropertiesKHR<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR,
        ) {
            rtp.shader_group_handle_size = rt.shader_group_handle_size;
            rtp.max_ray_recursion_depth = rt.max_ray_recursion_depth;
            rtp.max_shader_group_stride = rt.max_shader_group_stride;
            rtp.shader_group_base_alignment = rt.shader_group_base_alignment;
            rtp.shader_group_handle_capture_replay_size =
                rt.shader_group_handle_capture_replay_size;
            rtp.max_ray_dispatch_invocation_count = rt.max_ray_dispatch_invocation_count;
            rtp.shader_group_handle_alignment = rt.shader_group_handle_alignment;
            rtp.max_ray_hit_attribute_size = rt.max_ray_hit_attribute_size;
        }
    }
}

//! Extension-specific `VkPhysicalDevice*Features*` pNext chain population.

use crate::*;

pub(super) unsafe fn fill_extension_features(
    pd: &IcdPhysicalDevice,
    p_next: *mut c_void,
    r2_flag: vk::Bool32,
) {
    let ef = &pd.snapshot.ext_features;
    let b = |v: bool| if v { vk::TRUE } else { vk::FALSE };
    let bda_flag = if pd.snapshot.bda_supported {
        vk::TRUE
    } else {
        vk::FALSE
    };
    let _ = bda_flag;
    let has_ext = |name: &str| {
        pd.snapshot
            .supported_extensions
            .iter()
            .any(|e| e.name == name)
    };
    // SAFETY: Caller guarantees `p_next` is a valid mutable Vulkan `pNext` chain.
    unsafe {
        if let Some(eds1) = find_pnext_mut::<vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT,
        ) {
            eds1.extended_dynamic_state = b(has_ext("VK_EXT_extended_dynamic_state"));
        }
        if let Some(eds2) = find_pnext_mut::<vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT,
        ) {
            eds2.extended_dynamic_state2 = b(ef.eds2);
            eds2.extended_dynamic_state2_logic_op = b(ef.eds2_logic_op);
            eds2.extended_dynamic_state2_patch_control_points = b(ef.eds2_patch_control_points);
        }
        if let Some(eds3) = find_pnext_mut::<vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT,
        ) {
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
            eds3.extended_dynamic_state3_color_blend_enable = has_bit(eds3_bit::COLOR_BLEND_ENABLE);
            eds3.extended_dynamic_state3_color_blend_equation =
                has_bit(eds3_bit::COLOR_BLEND_EQUATION);
            eds3.extended_dynamic_state3_color_write_mask = has_bit(eds3_bit::COLOR_WRITE_MASK);
            eds3.extended_dynamic_state3_depth_clamp_enable = has_bit(eds3_bit::DEPTH_CLAMP_ENABLE);
            eds3.extended_dynamic_state3_depth_clip_enable = has_bit(eds3_bit::DEPTH_CLIP_ENABLE);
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
            eds3.extended_dynamic_state3_conservative_rasterization_mode =
                has_bit(eds3_bit::CONSERVATIVE_RASTERIZATION_MODE);
            eds3.extended_dynamic_state3_extra_primitive_overestimation_size =
                has_bit(eds3_bit::EXTRA_PRIMITIVE_OVERESTIMATION_SIZE);
        }
        if let Some(cwe) = find_pnext_mut::<vk::PhysicalDeviceColorWriteEnableFeaturesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT,
        ) {
            cwe.color_write_enable = b(ef.color_write_enable);
        }
        if let Some(cbc) = find_pnext_mut::<vk::PhysicalDeviceCustomBorderColorFeaturesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT,
        ) {
            cbc.custom_border_colors = b(ef.custom_border_color);
            cbc.custom_border_color_without_format = b(ef.custom_border_color_without_format);
        }
        if let Some(vad) = find_pnext_mut::<vk::PhysicalDeviceVertexAttributeDivisorFeaturesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT,
        ) {
            vad.vertex_attribute_instance_rate_divisor =
                b(ef.vertex_attribute_instance_rate_divisor);
            vad.vertex_attribute_instance_rate_zero_divisor =
                b(ef.vertex_attribute_instance_rate_zero_divisor);
        }
        if let Some(pv) = find_pnext_mut::<vk::PhysicalDeviceProvokingVertexFeaturesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT,
        ) {
            pv.provoking_vertex_last = b(ef.provoking_vertex_last);
            pv.transform_feedback_preserves_provoking_vertex =
                b(ef.transform_feedback_preserves_provoking_vertex);
        }
        if let Some(fsb) =
            find_pnext_mut::<vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR<'_>>(
                p_next,
                vk::StructureType::PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR,
            )
        {
            fsb.fragment_shader_barycentric = b(ef.fragment_shader_barycentric);
        }
        if let Some(lr) = find_pnext_mut::<vk::PhysicalDeviceLineRasterizationFeaturesEXT<'_>>(
            p_next,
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
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT,
        ) {
            tf.transform_feedback = b(ef.transform_feedback);
            tf.geometry_streams = b(ef.geometry_streams);
        }
        if let Some(dce) = find_pnext_mut::<vk::PhysicalDeviceDepthClipEnableFeaturesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT,
        ) {
            dce.depth_clip_enable = b(ef.depth_clip_enable);
        }
        if let Some(cr) = find_pnext_mut::<vk::PhysicalDeviceConditionalRenderingFeaturesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT,
        ) {
            cr.conditional_rendering = b(ef.conditional_rendering);
            cr.inherited_conditional_rendering = b(ef.inherited_conditional_rendering);
        }
        if let Some(r2) = find_pnext_mut::<vk::PhysicalDeviceRobustness2FeaturesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT,
        ) {
            r2.robust_buffer_access2 = r2_flag;
            r2.robust_image_access2 = r2_flag;
            r2.null_descriptor = r2_flag;
        }
        if let Some(pid) = find_pnext_mut::<vk::PhysicalDevicePresentIdFeaturesKHR<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR,
        ) {
            pid.present_id = vk::TRUE;
        }
        if let Some(pw) = find_pnext_mut::<vk::PhysicalDevicePresentWaitFeaturesKHR<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR,
        ) {
            pw.present_wait = vk::TRUE;
        }
        if let Some(m5) = find_pnext_mut::<vk::PhysicalDeviceMaintenance5FeaturesKHR<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR,
        ) {
            m5.maintenance5 = b(ef.maintenance5);
        }
        if let Some(vad_khr) =
            find_pnext_mut::<vk::PhysicalDeviceVertexAttributeDivisorFeaturesKHR<'_>>(
                p_next,
                vk::StructureType::PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_KHR,
            )
        {
            vad_khr.vertex_attribute_instance_rate_divisor =
                b(ef.vertex_attribute_instance_rate_divisor);
            vad_khr.vertex_attribute_instance_rate_zero_divisor =
                b(ef.vertex_attribute_instance_rate_zero_divisor);
        }
        if let Some(lr_khr) = find_pnext_mut::<vk::PhysicalDeviceLineRasterizationFeaturesKHR<'_>>(
            p_next,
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
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_KHR,
        ) {
            u8f.index_type_uint8 = vk::Bool32::from(
                has_ext("VK_KHR_index_type_uint8") || has_ext("VK_EXT_index_type_uint8"),
            );
        }
        if let Some(dcc) = find_pnext_mut::<vk::PhysicalDeviceDepthClipControlFeaturesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT,
        ) {
            dcc.depth_clip_control = b(ef.depth_clip_control);
        }
        if let Some(dcz) = find_pnext_mut::<vk::PhysicalDeviceDepthClampZeroOneFeaturesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT,
        ) {
            dcz.depth_clamp_zero_one = vk::Bool32::from(
                has_ext("VK_KHR_depth_clamp_zero_one") || has_ext("VK_EXT_depth_clamp_zero_one"),
            );
        }
        if let Some(nscm) = find_pnext_mut::<vk::PhysicalDeviceNonSeamlessCubeMapFeaturesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT,
        ) {
            nscm.non_seamless_cube_map = vk::Bool32::from(has_ext("VK_EXT_non_seamless_cube_map"));
        }
        if let Some(drua) = find_pnext_mut::<
            vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT<'_>,
        >(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT,
        ) {
            drua.dynamic_rendering_unused_attachments =
                vk::Bool32::from(has_ext("VK_EXT_dynamic_rendering_unused_attachments"));
        }
        if let Some(afll) =
            find_pnext_mut::<vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT<'_>>(
                p_next,
                vk::StructureType::PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT,
            )
        {
            afll.attachment_feedback_loop_layout = b(ef.attachment_feedback_loop_layout);
        }
        if let Some(i2d3d) = find_pnext_mut::<vk::PhysicalDeviceImage2DViewOf3DFeaturesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT,
        ) {
            i2d3d.image2_d_view_of3_d = b(ef.image_2d_view_of_3d);
            i2d3d.sampler2_d_view_of3_d = b(ef.sampler_2d_view_of_3d);
        }
        if let Some(mlod) = find_pnext_mut::<vk::PhysicalDeviceImageViewMinLodFeaturesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT,
        ) {
            mlod.min_lod = b(ef.image_view_min_lod);
        }
        if let Some(bcs) = find_pnext_mut::<vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT,
        ) {
            bcs.border_color_swizzle = b(ef.border_color_swizzle);
            bcs.border_color_swizzle_from_image = b(ef.border_color_swizzle_from_image);
        }
        if let Some(m6) = find_pnext_mut::<vk::PhysicalDeviceMaintenance6FeaturesKHR<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR,
        ) {
            m6.maintenance6 = b(ef.maintenance6);
        }
        if let Some(drlr) =
            find_pnext_mut::<vk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR<'_>>(
                p_next,
                vk::StructureType::PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR,
            )
        {
            drlr.dynamic_rendering_local_read = b(ef.dynamic_rendering_local_read);
        }
        if let Some(ptlr) =
            find_pnext_mut::<vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT<'_>>(
                p_next,
                vk::StructureType::PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT,
            )
        {
            ptlr.primitive_topology_list_restart = b(ef.primitive_topology_list_restart);
        }
        if let Some(f4444) = find_pnext_mut::<vk::PhysicalDevice4444FormatsFeaturesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT,
        ) {
            f4444.format_a4r4g4b4 = b(ef.format_a4r4g4b4);
            f4444.format_a4b4g4r4 = b(ef.format_a4b4g4r4);
        }
        if let Some(gpl) = find_pnext_mut::<vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT,
        ) {
            gpl.graphics_pipeline_library = vk::FALSE;
        }
        if let Some(fsi) = find_pnext_mut::<vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT,
        ) {
            fsi.fragment_shader_sample_interlock = b(ef.fragment_shader_sample_interlock);
            fsi.fragment_shader_pixel_interlock = b(ef.fragment_shader_pixel_interlock);
            fsi.fragment_shader_shading_rate_interlock =
                b(ef.fragment_shader_shading_rate_interlock);
        }
        if let Some(wmel) =
            find_pnext_mut::<vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR<'_>>(
                p_next,
                vk::StructureType::PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR,
            )
        {
            wmel.workgroup_memory_explicit_layout = b(ef.workgroup_memory_explicit_layout);
            wmel.workgroup_memory_explicit_layout_scalar_block_layout =
                b(ef.workgroup_memory_explicit_layout_scalar_block_layout);
            wmel.workgroup_memory_explicit_layout8_bit_access =
                b(ef.workgroup_memory_explicit_layout_8bit_access);
            wmel.workgroup_memory_explicit_layout16_bit_access =
                b(ef.workgroup_memory_explicit_layout_16bit_access);
        }
        if let Some(siai64) =
            find_pnext_mut::<vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT<'_>>(
                p_next,
                vk::StructureType::PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT,
            )
        {
            siai64.shader_image_int64_atomics = b(ef.shader_image_int64_atomics);
            siai64.sparse_image_int64_atomics = b(ef.sparse_image_int64_atomics);
        }
        // Note: `VK_KHR_compute_shader_derivatives` shares sType `1000201000` and exact ABI
        // with `VkPhysicalDeviceComputeShaderDerivativesFeaturesNV`.
        if let Some(csd) = find_pnext_mut::<vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_NV,
        ) {
            csd.compute_derivative_group_quads = b(ef.compute_derivative_group_quads);
            csd.compute_derivative_group_linear = b(ef.compute_derivative_group_linear);
        }
        if let Some(sucf) = find_pnext_mut::<
            vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR<'_>,
        >(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR,
        ) {
            sucf.shader_subgroup_uniform_control_flow = b(ef.shader_subgroup_uniform_control_flow);
        }
        if let Some(smr) =
            find_pnext_mut::<vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR<'_>>(
                p_next,
                vk::StructureType::PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR,
            )
        {
            smr.shader_maximal_reconvergence = b(ef.shader_maximal_reconvergence);
        }
        if let Some(sqc) = find_pnext_mut::<vk::PhysicalDeviceShaderQuadControlFeaturesKHR<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR,
        ) {
            sqc.shader_quad_control = b(ef.shader_quad_control);
        }
        if let Some(ssr) = find_pnext_mut::<vk::PhysicalDeviceShaderSubgroupRotateFeaturesKHR<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR,
        ) {
            ssr.shader_subgroup_rotate = b(ef.shader_subgroup_rotate);
            ssr.shader_subgroup_rotate_clustered = b(ef.shader_subgroup_rotate_clustered);
        }
        if let Some(sclk) = find_pnext_mut::<vk::PhysicalDeviceShaderClockFeaturesKHR<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR,
        ) {
            sclk.shader_subgroup_clock = b(ef.shader_subgroup_clock);
            sclk.shader_device_clock = b(ef.shader_device_clock);
        }
        if let Some(saf) = find_pnext_mut::<vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT,
        ) {
            saf.shader_buffer_float32_atomics = b(ef.shader_buffer_float32_atomics);
            saf.shader_buffer_float32_atomic_add = b(ef.shader_buffer_float32_atomic_add);
            saf.shader_buffer_float64_atomics = b(ef.shader_buffer_float64_atomics);
            saf.shader_buffer_float64_atomic_add = b(ef.shader_buffer_float64_atomic_add);
            saf.shader_shared_float32_atomics = b(ef.shader_shared_float32_atomics);
            saf.shader_shared_float32_atomic_add = b(ef.shader_shared_float32_atomic_add);
            saf.shader_shared_float64_atomics = b(ef.shader_shared_float64_atomics);
            saf.shader_shared_float64_atomic_add = b(ef.shader_shared_float64_atomic_add);
            saf.shader_image_float32_atomics = b(ef.shader_image_float32_atomics);
            saf.shader_image_float32_atomic_add = b(ef.shader_image_float32_atomic_add);
            saf.sparse_image_float32_atomics = b(ef.sparse_image_float32_atomics);
            saf.sparse_image_float32_atomic_add = b(ef.sparse_image_float32_atomic_add);
        }
        if let Some(fsr) = find_pnext_mut::<vk::PhysicalDeviceFragmentShadingRateFeaturesKHR<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR,
        ) {
            fsr.pipeline_fragment_shading_rate = b(ef.pipeline_fragment_shading_rate);
            fsr.primitive_fragment_shading_rate = b(ef.primitive_fragment_shading_rate);
            fsr.attachment_fragment_shading_rate = b(ef.attachment_fragment_shading_rate);
        }
        if let Some(ms) = find_pnext_mut::<vk::PhysicalDeviceMeshShaderFeaturesEXT<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
        ) {
            ms.task_shader = b(ef.task_shader);
            ms.mesh_shader = b(ef.mesh_shader);
            ms.multiview_mesh_shader = b(ef.multiview_mesh_shader);
            ms.primitive_fragment_shading_rate_mesh_shader =
                b(ef.primitive_fragment_shading_rate_mesh_shader);
            ms.mesh_shader_queries = b(ef.mesh_shader_queries);
        }
        let rt = &pd.snapshot.ray_tracing;
        if let Some(asf) = find_pnext_mut::<vk::PhysicalDeviceAccelerationStructureFeaturesKHR<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
        ) {
            asf.acceleration_structure = b(rt.feat_acceleration_structure);
            asf.acceleration_structure_capture_replay = b(rt.feat_as_capture_replay);
            asf.acceleration_structure_indirect_build = b(rt.feat_as_indirect_build);
            asf.acceleration_structure_host_commands = b(rt.feat_as_host_commands);
            asf.descriptor_binding_acceleration_structure_update_after_bind =
                b(rt.feat_descriptor_binding_as_update_after_bind);
        }
        if let Some(rqf) = find_pnext_mut::<vk::PhysicalDeviceRayQueryFeaturesKHR<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
        ) {
            rqf.ray_query = b(rt.feat_ray_query);
        }
        if let Some(rtf) = find_pnext_mut::<vk::PhysicalDeviceRayTracingPipelineFeaturesKHR<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,
        ) {
            rtf.ray_tracing_pipeline = b(rt.feat_ray_tracing_pipeline);
            rtf.ray_tracing_pipeline_shader_group_handle_capture_replay =
                b(rt.feat_rt_shader_group_handle_capture_replay);
            rtf.ray_tracing_pipeline_shader_group_handle_capture_replay_mixed =
                b(rt.feat_rt_shader_group_handle_capture_replay_mixed);
            rtf.ray_tracing_pipeline_trace_rays_indirect = b(rt.feat_rt_trace_rays_indirect);
            rtf.ray_traversal_primitive_culling = b(rt.feat_ray_traversal_primitive_culling);
        }
        if let Some(rtm) = find_pnext_mut::<vk::PhysicalDeviceRayTracingMaintenance1FeaturesKHR<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR,
        ) {
            rtm.ray_tracing_maintenance1 = b(rt.feat_ray_tracing_maintenance1);
            rtm.ray_tracing_pipeline_trace_rays_indirect2 =
                b(rt.feat_ray_tracing_pipeline_trace_rays_indirect2);
        }
        if let Some(rtpf) = find_pnext_mut::<vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR,
        ) {
            rtpf.ray_tracing_position_fetch = b(rt.feat_ray_tracing_position_fetch);
        }
        if let Some(plgh) =
            find_pnext_mut::<vk::PhysicalDevicePipelineLibraryGroupHandlesFeaturesEXT<'_>>(
                p_next,
                vk::StructureType::PHYSICAL_DEVICE_PIPELINE_LIBRARY_GROUP_HANDLES_FEATURES_EXT,
            )
        {
            plgh.pipeline_library_group_handles = b(rt.feat_pipeline_library_group_handles);
        }
    }
}

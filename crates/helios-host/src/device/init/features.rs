//! Host logical `VkDevice` feature-chain assembly and `vkCreateDevice` invocation.

use super::super::*;

pub(super) struct DeviceFeatureFlags {
    pub robustness2_active: bool,
    pub device_fault_active: bool,
    pub color_write_enable_active: bool,
    pub eds2_active: bool,
    pub eds3_active: bool,
    pub active_eds3_mask: u32,
    pub m5_active: bool,
    pub m6_active: bool,
    pub vad_active: bool,
    pub line_rast_active: bool,
    pub dcc_active: bool,
    pub dce_active: bool,
    pub tf_active: bool,
    pub pv_active: bool,
    pub min_lod_active: bool,
    pub bcs_active: bool,
    pub conservative_rast_active: bool,
    pub fsr_active: bool,
    pub mesh_active: bool,
    pub cond_render_active: bool,
    pub drlr_active: bool,
    pub as_active: bool,
    pub rt_pipe_active: bool,
    pub rt_maint1_active: bool,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn create_logical_device(
    instance: &ash::Instance,
    caps: &HostGpuCapabilities,
    enabled_ext_set: &HashSet<String>,
    supports_1_2: bool,
    supports_1_3: bool,
    bda_active: bool,
    q_infos: &[vk::DeviceQueueCreateInfo<'_>],
    ext_ptrs: &[*const std::ffi::c_char],
) -> Result<(Arc<ash::Device>, DeviceFeatureFlags), vk::Result> {
    // Feature chains: strictly gate every feature bit on queried host GPU support (M1 + Zink + vkd3d-proton)!
    // Enable all host-supported Vulkan 1.0 features, including sparse binding / residency for DX12 tiled resources.
    let f10 = caps.supported_features10;

    let sf11 = caps.supported_features11;
    let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
    if supports_1_2 {
        f11.shader_draw_parameters = vk::Bool32::from(sf11.shader_draw_parameters);
        f11.multiview = vk::Bool32::from(sf11.multiview);
        f11.multiview_geometry_shader = vk::Bool32::from(sf11.multiview_geometry_shader);
        f11.multiview_tessellation_shader = vk::Bool32::from(sf11.multiview_tessellation_shader);
        f11.storage_buffer16_bit_access = vk::Bool32::from(sf11.storage_buffer16_bit_access);
        f11.uniform_and_storage_buffer16_bit_access =
            vk::Bool32::from(sf11.uniform_and_storage_buffer16_bit_access);
        f11.storage_push_constant16 = vk::Bool32::from(sf11.storage_push_constant16);
        f11.variable_pointers = vk::Bool32::from(sf11.variable_pointers);
        f11.variable_pointers_storage_buffer =
            vk::Bool32::from(sf11.variable_pointers_storage_buffer);
        f11.sampler_ycbcr_conversion = vk::Bool32::from(sf11.sampler_ycbcr_conversion);
    }
    let sf12 = caps.supported_features12;
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    if supports_1_2 {
        f12.timeline_semaphore = vk::Bool32::from(sf12.timeline_semaphore);
        f12.buffer_device_address = vk::Bool32::from(bda_active && sf12.buffer_device_address);
        f12.buffer_device_address_capture_replay =
            vk::Bool32::from(bda_active && sf12.buffer_device_address_capture_replay);
        f12.descriptor_indexing = vk::Bool32::from(sf12.descriptor_indexing);
        f12.shader_input_attachment_array_dynamic_indexing =
            vk::Bool32::from(sf12.shader_input_attachment_array_dynamic_indexing);
        f12.shader_uniform_texel_buffer_array_dynamic_indexing =
            vk::Bool32::from(sf12.shader_uniform_texel_buffer_array_dynamic_indexing);
        f12.shader_storage_texel_buffer_array_dynamic_indexing =
            vk::Bool32::from(sf12.shader_storage_texel_buffer_array_dynamic_indexing);
        f12.shader_uniform_buffer_array_non_uniform_indexing =
            vk::Bool32::from(sf12.shader_uniform_buffer_array_non_uniform_indexing);
        f12.shader_sampled_image_array_non_uniform_indexing =
            vk::Bool32::from(sf12.shader_sampled_image_array_non_uniform_indexing);
        f12.shader_storage_buffer_array_non_uniform_indexing =
            vk::Bool32::from(sf12.shader_storage_buffer_array_non_uniform_indexing);
        f12.shader_storage_image_array_non_uniform_indexing =
            vk::Bool32::from(sf12.shader_storage_image_array_non_uniform_indexing);
        f12.shader_input_attachment_array_non_uniform_indexing =
            vk::Bool32::from(sf12.shader_input_attachment_array_non_uniform_indexing);
        f12.shader_uniform_texel_buffer_array_non_uniform_indexing =
            vk::Bool32::from(sf12.shader_uniform_texel_buffer_array_non_uniform_indexing);
        f12.shader_storage_texel_buffer_array_non_uniform_indexing =
            vk::Bool32::from(sf12.shader_storage_texel_buffer_array_non_uniform_indexing);
        f12.descriptor_binding_uniform_buffer_update_after_bind =
            vk::Bool32::from(sf12.descriptor_binding_uniform_buffer_update_after_bind);
        f12.descriptor_binding_sampled_image_update_after_bind =
            vk::Bool32::from(sf12.descriptor_binding_sampled_image_update_after_bind);
        f12.descriptor_binding_storage_image_update_after_bind =
            vk::Bool32::from(sf12.descriptor_binding_storage_image_update_after_bind);
        f12.descriptor_binding_storage_buffer_update_after_bind =
            vk::Bool32::from(sf12.descriptor_binding_storage_buffer_update_after_bind);
        f12.descriptor_binding_uniform_texel_buffer_update_after_bind =
            vk::Bool32::from(sf12.descriptor_binding_uniform_texel_buffer_update_after_bind);
        f12.descriptor_binding_storage_texel_buffer_update_after_bind =
            vk::Bool32::from(sf12.descriptor_binding_storage_texel_buffer_update_after_bind);
        f12.descriptor_binding_partially_bound =
            vk::Bool32::from(sf12.descriptor_binding_partially_bound);
        f12.descriptor_binding_update_unused_while_pending =
            vk::Bool32::from(sf12.descriptor_binding_update_unused_while_pending);
        f12.descriptor_binding_variable_descriptor_count =
            vk::Bool32::from(sf12.descriptor_binding_variable_descriptor_count);
        f12.runtime_descriptor_array = vk::Bool32::from(sf12.runtime_descriptor_array);
        f12.scalar_block_layout = vk::Bool32::from(sf12.scalar_block_layout);
        f12.uniform_buffer_standard_layout = vk::Bool32::from(sf12.uniform_buffer_standard_layout);
        f12.host_query_reset = vk::Bool32::from(sf12.host_query_reset);
        f12.draw_indirect_count = vk::Bool32::from(sf12.draw_indirect_count);
        f12.separate_depth_stencil_layouts = vk::Bool32::from(sf12.separate_depth_stencil_layouts);
        // Explicitly disable imagelessFramebuffer on host so Zink/DXVK use normal framebuffers
        // or dynamic rendering instead of unforwarded VkFramebufferAttachmentsCreateInfo.
        f12.imageless_framebuffer = vk::FALSE;
        f12.sampler_mirror_clamp_to_edge = vk::Bool32::from(sf12.sampler_mirror_clamp_to_edge);
        f12.shader_float16 = vk::Bool32::from(sf12.shader_float16);
        f12.shader_int8 = vk::Bool32::from(sf12.shader_int8);
        f12.storage_buffer8_bit_access = vk::Bool32::from(sf12.storage_buffer_8bit_access);
        f12.uniform_and_storage_buffer8_bit_access =
            vk::Bool32::from(sf12.uniform_and_storage_buffer_8bit_access);
        f12.storage_push_constant8 = vk::Bool32::from(sf12.storage_push_constant_8);
        f12.vulkan_memory_model = vk::Bool32::from(sf12.vulkan_memory_model);
        f12.vulkan_memory_model_device_scope =
            vk::Bool32::from(sf12.vulkan_memory_model_device_scope);
        f12.shader_buffer_int64_atomics = vk::Bool32::from(sf12.shader_buffer_int64_atomics);
        f12.shader_shared_int64_atomics = vk::Bool32::from(sf12.shader_shared_int64_atomics);
        f12.shader_output_viewport_index = vk::Bool32::from(sf12.shader_output_viewport_index);
        f12.shader_output_layer = vk::Bool32::from(sf12.shader_output_layer);
        f12.sampler_filter_minmax = vk::Bool32::from(sf12.sampler_filter_minmax);
        f12.shader_subgroup_extended_types = vk::Bool32::from(sf12.shader_subgroup_extended_types);
        f12.subgroup_broadcast_dynamic_id = vk::Bool32::from(sf12.subgroup_broadcast_dynamic_id);
    }
    let sf13 = caps.supported_features13;
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    if supports_1_3 {
        f13.synchronization2 = vk::Bool32::from(sf13.synchronization2);
        f13.dynamic_rendering = vk::Bool32::from(sf13.dynamic_rendering);
        f13.maintenance4 = vk::Bool32::from(sf13.maintenance4);
        f13.inline_uniform_block = vk::Bool32::from(sf13.inline_uniform_block);
        f13.descriptor_binding_inline_uniform_block_update_after_bind =
            vk::Bool32::from(sf13.descriptor_binding_inline_uniform_block_update_after_bind);
        f13.pipeline_creation_cache_control =
            vk::Bool32::from(sf13.pipeline_creation_cache_control);
        f13.subgroup_size_control = vk::Bool32::from(sf13.subgroup_size_control);
        f13.compute_full_subgroups = vk::Bool32::from(sf13.compute_full_subgroups);
        f13.shader_demote_to_helper_invocation =
            vk::Bool32::from(sf13.shader_demote_to_helper_invocation);
        f13.shader_terminate_invocation = vk::Bool32::from(sf13.shader_terminate_invocation);
        f13.shader_zero_initialize_workgroup_memory =
            vk::Bool32::from(sf13.shader_zero_initialize_workgroup_memory);
        f13.shader_integer_dot_product = vk::Bool32::from(sf13.shader_integer_dot_product);
        f13.robust_image_access = vk::Bool32::from(sf13.robust_image_access);
        f13.private_data = vk::Bool32::from(sf13.private_data);
    }
    let robustness2_active = caps.supports_robustness2;
    let mut rob2 = vk::PhysicalDeviceRobustness2FeaturesEXT::default()
        .robust_buffer_access2(caps.robust_buffer_access2)
        .robust_image_access2(caps.robust_image_access2)
        .null_descriptor(caps.null_descriptor);
    let device_fault_active =
        enabled_ext_set.contains("VK_EXT_device_fault") && caps.supports_device_fault_feature;
    let mut fault_feats = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true);
    let color_write_enable_active = enabled_ext_set.contains("VK_EXT_color_write_enable")
        && caps.supports_color_write_enable_feature;
    let mut cwe_feats =
        vk::PhysicalDeviceColorWriteEnableFeaturesEXT::default().color_write_enable(true);
    let custom_border_color_active = enabled_ext_set.contains("VK_EXT_custom_border_color")
        && caps.supports_custom_border_color_feature;
    let mut cbc_feats = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default()
        .custom_border_colors(true)
        .custom_border_color_without_format(caps.supports_custom_border_color_without_format);
    let idx_u8_active = (enabled_ext_set.contains("VK_KHR_index_type_uint8")
        || enabled_ext_set.contains("VK_EXT_index_type_uint8"))
        && caps.supports_index_type_uint8_feature;
    let mut idx_u8_feats =
        vk::PhysicalDeviceIndexTypeUint8FeaturesKHR::default().index_type_uint8(true);
    let dcc_active = enabled_ext_set.contains("VK_EXT_depth_clip_control")
        && caps.supports_depth_clip_control_feature;
    let mut dcc_feats =
        vk::PhysicalDeviceDepthClipControlFeaturesEXT::default().depth_clip_control(true);
    let dcz_active = (enabled_ext_set.contains("VK_KHR_depth_clamp_zero_one")
        || enabled_ext_set.contains("VK_EXT_depth_clamp_zero_one"))
        && caps.supports_depth_clamp_zero_one_feature;
    let mut dcz_feats =
        vk::PhysicalDeviceDepthClampZeroOneFeaturesEXT::default().depth_clamp_zero_one(true);
    let nscm_active = enabled_ext_set.contains("VK_EXT_non_seamless_cube_map")
        && caps.supports_non_seamless_cube_map_feature;
    let mut nscm_feats =
        vk::PhysicalDeviceNonSeamlessCubeMapFeaturesEXT::default().non_seamless_cube_map(true);
    let drua_active = enabled_ext_set.contains("VK_EXT_dynamic_rendering_unused_attachments")
        && caps.supports_dynamic_rendering_unused_attachments_feature;
    let mut drua_feats = vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default()
        .dynamic_rendering_unused_attachments(true);
    let afll_active = enabled_ext_set.contains("VK_EXT_attachment_feedback_loop_layout")
        && caps.supports_attachment_feedback_loop_layout_feature;
    let mut afll_feats = vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT::default()
        .attachment_feedback_loop_layout(true);
    let ef = caps.ext_features;
    let i2d3d_active = enabled_ext_set.contains("VK_EXT_image_2d_view_of_3d")
        && (ef.image_2d_view_of_3d || ef.sampler_2d_view_of_3d);
    let mut i2d3d_feats = vk::PhysicalDeviceImage2DViewOf3DFeaturesEXT::default()
        .image2_d_view_of3_d(ef.image_2d_view_of_3d)
        .sampler2_d_view_of3_d(ef.sampler_2d_view_of_3d);
    let min_lod_active = enabled_ext_set.contains("VK_EXT_image_view_min_lod")
        && caps.supports_image_view_min_lod_feature;
    let mut min_lod_feats = vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default().min_lod(true);
    let bcs_active = enabled_ext_set.contains("VK_EXT_border_color_swizzle")
        && caps.supports_border_color_swizzle_feature;
    let mut bcs_feats = vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT::default()
        .border_color_swizzle(true)
        .border_color_swizzle_from_image(caps.supports_border_color_swizzle_from_image);
    let m6_active =
        enabled_ext_set.contains("VK_KHR_maintenance6") && caps.supports_maintenance6_feature;
    let mut m6_feats = vk::PhysicalDeviceMaintenance6FeaturesKHR::default().maintenance6(true);
    let drlr_active = enabled_ext_set.contains("VK_KHR_dynamic_rendering_local_read")
        && caps.supports_dynamic_rendering_local_read_feature;
    let mut drlr_feats = vk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR::default()
        .dynamic_rendering_local_read(true);
    let ptlr_active = enabled_ext_set.contains("VK_EXT_primitive_topology_list_restart")
        && caps.supports_primitive_topology_list_restart_feature;
    let mut ptlr_feats = vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT::default()
        .primitive_topology_list_restart(true);
    let f4444_active = enabled_ext_set.contains("VK_EXT_4444_formats")
        && (caps.supports_4444_formats_a4r4g4b4 || caps.supports_4444_formats_a4b4g4r4);
    let mut f4444_feats = vk::PhysicalDevice4444FormatsFeaturesEXT::default()
        .format_a4r4g4b4(caps.supports_4444_formats_a4r4g4b4)
        .format_a4b4g4r4(caps.supports_4444_formats_a4b4g4r4);
    let tf_active =
        enabled_ext_set.contains("VK_EXT_transform_feedback") && caps.supports_transform_feedback;
    let mut tf_feats = vk::PhysicalDeviceTransformFeedbackFeaturesEXT::default()
        .transform_feedback(true)
        .geometry_streams(caps.supports_geometry_streams);
    let mutable_desc_active = (enabled_ext_set.contains("VK_EXT_mutable_descriptor_type")
        || enabled_ext_set.contains("VK_VALVE_mutable_descriptor_type"))
        && caps.supports_mutable_descriptor_type_feature;
    let mut mutable_desc_feats =
        vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default().mutable_descriptor_type(true);

    let eds2_active = enabled_ext_set.contains("VK_EXT_extended_dynamic_state2")
        && (ef.eds2 || ef.eds2_logic_op || ef.eds2_patch_control_points);
    let mut eds2_feats = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default()
        .extended_dynamic_state2(ef.eds2)
        .extended_dynamic_state2_logic_op(ef.eds2_logic_op)
        .extended_dynamic_state2_patch_control_points(ef.eds2_patch_control_points);

    let eds3_active =
        enabled_ext_set.contains("VK_EXT_extended_dynamic_state3") && ef.eds3_mask != 0;
    let active_eds3_mask = if eds3_active { ef.eds3_mask } else { 0 };
    let mut eds3_feats = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default()
        .extended_dynamic_state3_polygon_mode((active_eds3_mask & eds3_bit::POLYGON_MODE) != 0)
        .extended_dynamic_state3_rasterization_samples(
            (active_eds3_mask & eds3_bit::RASTERIZATION_SAMPLES) != 0,
        )
        .extended_dynamic_state3_sample_mask((active_eds3_mask & eds3_bit::SAMPLE_MASK) != 0)
        .extended_dynamic_state3_alpha_to_coverage_enable(
            (active_eds3_mask & eds3_bit::ALPHA_TO_COVERAGE_ENABLE) != 0,
        )
        .extended_dynamic_state3_alpha_to_one_enable(
            (active_eds3_mask & eds3_bit::ALPHA_TO_ONE_ENABLE) != 0,
        )
        .extended_dynamic_state3_logic_op_enable(
            (active_eds3_mask & eds3_bit::LOGIC_OP_ENABLE) != 0,
        )
        .extended_dynamic_state3_color_blend_enable(
            (active_eds3_mask & eds3_bit::COLOR_BLEND_ENABLE) != 0,
        )
        .extended_dynamic_state3_color_blend_equation(
            (active_eds3_mask & eds3_bit::COLOR_BLEND_EQUATION) != 0,
        )
        .extended_dynamic_state3_color_write_mask(
            (active_eds3_mask & eds3_bit::COLOR_WRITE_MASK) != 0,
        )
        .extended_dynamic_state3_depth_clamp_enable(
            (active_eds3_mask & eds3_bit::DEPTH_CLAMP_ENABLE) != 0,
        )
        .extended_dynamic_state3_depth_clip_enable(
            (active_eds3_mask & eds3_bit::DEPTH_CLIP_ENABLE) != 0,
        )
        .extended_dynamic_state3_provoking_vertex_mode(
            (active_eds3_mask & eds3_bit::PROVOKING_VERTEX_MODE) != 0,
        )
        .extended_dynamic_state3_line_rasterization_mode(
            (active_eds3_mask & eds3_bit::LINE_RASTERIZATION_MODE) != 0,
        )
        .extended_dynamic_state3_line_stipple_enable(
            (active_eds3_mask & eds3_bit::LINE_STIPPLE_ENABLE) != 0,
        )
        .extended_dynamic_state3_depth_clip_negative_one_to_one(
            (active_eds3_mask & eds3_bit::DEPTH_CLIP_NEGATIVE_ONE_TO_ONE) != 0,
        )
        .extended_dynamic_state3_tessellation_domain_origin(
            (active_eds3_mask & eds3_bit::TESSELLATION_DOMAIN_ORIGIN) != 0,
        )
        .extended_dynamic_state3_rasterization_stream(
            (active_eds3_mask & eds3_bit::RASTERIZATION_STREAM) != 0,
        )
        .extended_dynamic_state3_conservative_rasterization_mode(
            (active_eds3_mask & eds3_bit::CONSERVATIVE_RASTERIZATION_MODE) != 0,
        )
        .extended_dynamic_state3_extra_primitive_overestimation_size(
            (active_eds3_mask & eds3_bit::EXTRA_PRIMITIVE_OVERESTIMATION_SIZE) != 0,
        );

    let m5_active = enabled_ext_set.contains("VK_KHR_maintenance5") && ef.maintenance5;
    let mut m5_feats = vk::PhysicalDeviceMaintenance5FeaturesKHR::default().maintenance5(true);

    let vad_active = (enabled_ext_set.contains("VK_KHR_vertex_attribute_divisor")
        || enabled_ext_set.contains("VK_EXT_vertex_attribute_divisor"))
        && (ef.vertex_attribute_instance_rate_divisor
            || ef.vertex_attribute_instance_rate_zero_divisor);
    let mut vad_feats = vk::PhysicalDeviceVertexAttributeDivisorFeaturesKHR::default()
        .vertex_attribute_instance_rate_divisor(ef.vertex_attribute_instance_rate_divisor)
        .vertex_attribute_instance_rate_zero_divisor(
            ef.vertex_attribute_instance_rate_zero_divisor,
        );

    let line_rast_active = (enabled_ext_set.contains("VK_KHR_line_rasterization")
        || enabled_ext_set.contains("VK_EXT_line_rasterization"))
        && (ef.rectangular_lines
            || ef.bresenham_lines
            || ef.smooth_lines
            || ef.stippled_rectangular_lines
            || ef.stippled_bresenham_lines
            || ef.stippled_smooth_lines);
    let mut line_rast_feats = vk::PhysicalDeviceLineRasterizationFeaturesKHR::default()
        .rectangular_lines(ef.rectangular_lines)
        .bresenham_lines(ef.bresenham_lines)
        .smooth_lines(ef.smooth_lines)
        .stippled_rectangular_lines(ef.stippled_rectangular_lines)
        .stippled_bresenham_lines(ef.stippled_bresenham_lines)
        .stippled_smooth_lines(ef.stippled_smooth_lines);

    let dce_active = enabled_ext_set.contains("VK_EXT_depth_clip_enable") && ef.depth_clip_enable;
    let mut dce_feats =
        vk::PhysicalDeviceDepthClipEnableFeaturesEXT::default().depth_clip_enable(true);

    let pv_active = enabled_ext_set.contains("VK_EXT_provoking_vertex")
        && (ef.provoking_vertex_last || ef.transform_feedback_preserves_provoking_vertex);
    let mut pv_feats = vk::PhysicalDeviceProvokingVertexFeaturesEXT::default()
        .provoking_vertex_last(ef.provoking_vertex_last)
        .transform_feedback_preserves_provoking_vertex(
            ef.transform_feedback_preserves_provoking_vertex,
        );

    let fsb_active = enabled_ext_set.contains("VK_KHR_fragment_shader_barycentric")
        && ef.fragment_shader_barycentric;
    let mut fsb_feats = vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR::default()
        .fragment_shader_barycentric(true);

    let conservative_rast_active = enabled_ext_set.contains("VK_EXT_conservative_rasterization");

    let interlock_active = enabled_ext_set.contains("VK_EXT_fragment_shader_interlock")
        && (ef.fragment_shader_sample_interlock
            || ef.fragment_shader_pixel_interlock
            || ef.fragment_shader_shading_rate_interlock);
    let mut interlock_feats = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default()
        .fragment_shader_sample_interlock(ef.fragment_shader_sample_interlock)
        .fragment_shader_pixel_interlock(ef.fragment_shader_pixel_interlock)
        .fragment_shader_shading_rate_interlock(ef.fragment_shader_shading_rate_interlock);

    let wmel_active = enabled_ext_set.contains("VK_KHR_workgroup_memory_explicit_layout")
        && ef.workgroup_memory_explicit_layout;
    let mut wmel_feats = vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR::default()
        .workgroup_memory_explicit_layout(ef.workgroup_memory_explicit_layout)
        .workgroup_memory_explicit_layout_scalar_block_layout(
            ef.workgroup_memory_explicit_layout_scalar_block_layout,
        )
        .workgroup_memory_explicit_layout8_bit_access(
            ef.workgroup_memory_explicit_layout_8bit_access,
        )
        .workgroup_memory_explicit_layout16_bit_access(
            ef.workgroup_memory_explicit_layout_16bit_access,
        );

    let img_atomic_i64_active = enabled_ext_set.contains("VK_EXT_shader_image_atomic_int64")
        && (ef.shader_image_int64_atomics || ef.sparse_image_int64_atomics);
    let mut img_atomic_i64_feats = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default()
        .shader_image_int64_atomics(ef.shader_image_int64_atomics)
        .sparse_image_int64_atomics(ef.sparse_image_int64_atomics);

    let compute_deriv_active = (enabled_ext_set.contains("VK_KHR_compute_shader_derivatives")
        || enabled_ext_set.contains("VK_NV_compute_shader_derivatives"))
        && (ef.compute_derivative_group_quads || ef.compute_derivative_group_linear);
    let mut compute_deriv_feats = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default()
        .compute_derivative_group_quads(ef.compute_derivative_group_quads)
        .compute_derivative_group_linear(ef.compute_derivative_group_linear);

    let subgroup_ucf_active = enabled_ext_set
        .contains("VK_KHR_shader_subgroup_uniform_control_flow")
        && ef.shader_subgroup_uniform_control_flow;
    let mut subgroup_ucf_feats =
        vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR::default()
            .shader_subgroup_uniform_control_flow(true);

    let max_reconv_active = enabled_ext_set.contains("VK_KHR_shader_maximal_reconvergence")
        && ef.shader_maximal_reconvergence;
    let mut max_reconv_feats = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default()
        .shader_maximal_reconvergence(true);

    let quad_ctrl_active =
        enabled_ext_set.contains("VK_KHR_shader_quad_control") && ef.shader_quad_control;
    let mut quad_ctrl_feats =
        vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default().shader_quad_control(true);

    let subgroup_rotate_active = enabled_ext_set.contains("VK_KHR_shader_subgroup_rotate")
        && (ef.shader_subgroup_rotate || ef.shader_subgroup_rotate_clustered);
    let mut subgroup_rotate_feats = vk::PhysicalDeviceShaderSubgroupRotateFeaturesKHR::default()
        .shader_subgroup_rotate(ef.shader_subgroup_rotate)
        .shader_subgroup_rotate_clustered(ef.shader_subgroup_rotate_clustered);

    let shader_clock_active = enabled_ext_set.contains("VK_KHR_shader_clock")
        && (ef.shader_subgroup_clock || ef.shader_device_clock);
    let mut shader_clock_feats = vk::PhysicalDeviceShaderClockFeaturesKHR::default()
        .shader_subgroup_clock(ef.shader_subgroup_clock)
        .shader_device_clock(ef.shader_device_clock);

    let atomic_float_active = enabled_ext_set.contains("VK_EXT_shader_atomic_float")
        && (ef.shader_buffer_float32_atomics
            || ef.shader_buffer_float32_atomic_add
            || ef.shader_buffer_float64_atomics
            || ef.shader_buffer_float64_atomic_add
            || ef.shader_shared_float32_atomics
            || ef.shader_shared_float32_atomic_add
            || ef.shader_shared_float64_atomics
            || ef.shader_shared_float64_atomic_add
            || ef.shader_image_float32_atomics
            || ef.shader_image_float32_atomic_add
            || ef.sparse_image_float32_atomics
            || ef.sparse_image_float32_atomic_add);
    let mut atomic_float_feats = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default()
        .shader_buffer_float32_atomics(ef.shader_buffer_float32_atomics)
        .shader_buffer_float32_atomic_add(ef.shader_buffer_float32_atomic_add)
        .shader_buffer_float64_atomics(ef.shader_buffer_float64_atomics)
        .shader_buffer_float64_atomic_add(ef.shader_buffer_float64_atomic_add)
        .shader_shared_float32_atomics(ef.shader_shared_float32_atomics)
        .shader_shared_float32_atomic_add(ef.shader_shared_float32_atomic_add)
        .shader_shared_float64_atomics(ef.shader_shared_float64_atomics)
        .shader_shared_float64_atomic_add(ef.shader_shared_float64_atomic_add)
        .shader_image_float32_atomics(ef.shader_image_float32_atomics)
        .shader_image_float32_atomic_add(ef.shader_image_float32_atomic_add)
        .sparse_image_float32_atomics(ef.sparse_image_float32_atomics)
        .sparse_image_float32_atomic_add(ef.sparse_image_float32_atomic_add);

    let cond_render_active =
        enabled_ext_set.contains("VK_EXT_conditional_rendering") && ef.conditional_rendering;
    let mut cond_render_feats = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default()
        .conditional_rendering(ef.conditional_rendering)
        .inherited_conditional_rendering(ef.inherited_conditional_rendering);

    let fsr_active = enabled_ext_set.contains("VK_KHR_fragment_shading_rate")
        && (ef.pipeline_fragment_shading_rate
            || ef.primitive_fragment_shading_rate
            || ef.attachment_fragment_shading_rate);
    let mut fsr_feats = vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default()
        .pipeline_fragment_shading_rate(ef.pipeline_fragment_shading_rate)
        .primitive_fragment_shading_rate(ef.primitive_fragment_shading_rate)
        .attachment_fragment_shading_rate(ef.attachment_fragment_shading_rate);

    let mesh_active =
        enabled_ext_set.contains("VK_EXT_mesh_shader") && (ef.task_shader || ef.mesh_shader);
    let mut mesh_feats = vk::PhysicalDeviceMeshShaderFeaturesEXT::default()
        .task_shader(ef.task_shader)
        .mesh_shader(ef.mesh_shader)
        .multiview_mesh_shader(ef.multiview_mesh_shader)
        .primitive_fragment_shading_rate_mesh_shader(
            fsr_active && ef.primitive_fragment_shading_rate_mesh_shader,
        )
        .mesh_shader_queries(ef.mesh_shader_queries);

    let rt = &caps.ray_tracing;
    let bda_capture_replay_active =
        supports_1_2 && bda_active && sf12.buffer_device_address_capture_replay;
    let as_active = supports_1_2
        && bda_active
        && sf12.buffer_device_address
        && sf12.descriptor_indexing
        && enabled_ext_set.contains("VK_KHR_acceleration_structure")
        && rt.feat_acceleration_structure;
    // VUID-VkPhysicalDeviceAccelerationStructureFeaturesKHR-accelerationStructureCaptureReplay-03579:
    // requires `bufferDeviceAddressCaptureReplay == VK_TRUE`.
    let mut as_feats = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
        .acceleration_structure(true)
        .acceleration_structure_capture_replay(
            bda_capture_replay_active && rt.feat_as_capture_replay,
        )
        .acceleration_structure_indirect_build(rt.feat_as_indirect_build)
        .acceleration_structure_host_commands(false)
        .descriptor_binding_acceleration_structure_update_after_bind(
            sf12.descriptor_indexing && rt.feat_descriptor_binding_as_update_after_bind,
        );

    let ray_query_active =
        as_active && enabled_ext_set.contains("VK_KHR_ray_query") && rt.feat_ray_query;
    let mut rq_feats = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);

    let rt_pipe_active = as_active
        && enabled_ext_set.contains("VK_KHR_pipeline_library")
        && enabled_ext_set.contains("VK_KHR_ray_tracing_pipeline")
        && rt.feat_ray_tracing_pipeline;
    let rt_cr_active = rt.feat_rt_shader_group_handle_capture_replay;
    let mut rt_pipe_feats = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default()
        .ray_tracing_pipeline(true)
        .ray_tracing_pipeline_shader_group_handle_capture_replay(rt_cr_active)
        .ray_tracing_pipeline_shader_group_handle_capture_replay_mixed(
            rt_cr_active && rt.feat_rt_shader_group_handle_capture_replay_mixed,
        )
        .ray_tracing_pipeline_trace_rays_indirect(rt.feat_rt_trace_rays_indirect)
        .ray_traversal_primitive_culling(rt.feat_ray_traversal_primitive_culling);

    let rt_maint1_active = as_active
        && enabled_ext_set.contains("VK_KHR_ray_tracing_maintenance1")
        && rt.feat_ray_tracing_maintenance1;
    let mut rt_maint1_feats = vk::PhysicalDeviceRayTracingMaintenance1FeaturesKHR::default()
        .ray_tracing_maintenance1(true)
        .ray_tracing_pipeline_trace_rays_indirect2(
            rt_pipe_active && rt.feat_ray_tracing_pipeline_trace_rays_indirect2,
        );

    let rt_pos_fetch_active = as_active
        && (ray_query_active || rt_pipe_active)
        && enabled_ext_set.contains("VK_KHR_ray_tracing_position_fetch")
        && rt.feat_ray_tracing_position_fetch;
    let mut rt_pos_fetch_feats = vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR::default()
        .ray_tracing_position_fetch(true);

    let pl_gh_active = rt_pipe_active
        && enabled_ext_set.contains("VK_EXT_pipeline_library_group_handles")
        && rt.feat_pipeline_library_group_handles;
    let mut pl_gh_feats = vk::PhysicalDevicePipelineLibraryGroupHandlesFeaturesEXT::default()
        .pipeline_library_group_handles(true);

    let mut features2 = vk::PhysicalDeviceFeatures2::default().features(f10);
    if supports_1_2 {
        features2 = features2.push_next(&mut f11).push_next(&mut f12);
    }
    if supports_1_3 {
        features2 = features2.push_next(&mut f13);
    }
    if robustness2_active {
        features2 = features2.push_next(&mut rob2);
    }
    if device_fault_active {
        features2 = features2.push_next(&mut fault_feats);
    }
    if color_write_enable_active {
        features2 = features2.push_next(&mut cwe_feats);
    }
    if custom_border_color_active {
        features2 = features2.push_next(&mut cbc_feats);
    }
    if idx_u8_active {
        features2 = features2.push_next(&mut idx_u8_feats);
    }
    if dcc_active {
        features2 = features2.push_next(&mut dcc_feats);
    }
    if dcz_active {
        features2 = features2.push_next(&mut dcz_feats);
    }
    if nscm_active {
        features2 = features2.push_next(&mut nscm_feats);
    }
    if drua_active {
        features2 = features2.push_next(&mut drua_feats);
    }
    if afll_active {
        features2 = features2.push_next(&mut afll_feats);
    }
    if i2d3d_active {
        features2 = features2.push_next(&mut i2d3d_feats);
    }
    if min_lod_active {
        features2 = features2.push_next(&mut min_lod_feats);
    }
    if bcs_active {
        features2 = features2.push_next(&mut bcs_feats);
    }
    if m6_active {
        features2 = features2.push_next(&mut m6_feats);
    }
    if drlr_active {
        features2 = features2.push_next(&mut drlr_feats);
    }
    if ptlr_active {
        features2 = features2.push_next(&mut ptlr_feats);
    }
    if f4444_active {
        features2 = features2.push_next(&mut f4444_feats);
    }
    if tf_active {
        features2 = features2.push_next(&mut tf_feats);
    }
    if mutable_desc_active {
        features2 = features2.push_next(&mut mutable_desc_feats);
    }
    if eds2_active {
        features2 = features2.push_next(&mut eds2_feats);
    }
    if eds3_active {
        features2 = features2.push_next(&mut eds3_feats);
    }
    if m5_active {
        features2 = features2.push_next(&mut m5_feats);
    }
    if vad_active {
        features2 = features2.push_next(&mut vad_feats);
    }
    if line_rast_active {
        features2 = features2.push_next(&mut line_rast_feats);
    }
    if dce_active {
        features2 = features2.push_next(&mut dce_feats);
    }
    if pv_active {
        features2 = features2.push_next(&mut pv_feats);
    }
    if fsb_active {
        features2 = features2.push_next(&mut fsb_feats);
    }
    if interlock_active {
        features2 = features2.push_next(&mut interlock_feats);
    }
    if wmel_active {
        features2 = features2.push_next(&mut wmel_feats);
    }
    if img_atomic_i64_active {
        features2 = features2.push_next(&mut img_atomic_i64_feats);
    }
    if compute_deriv_active {
        features2 = features2.push_next(&mut compute_deriv_feats);
    }
    if subgroup_ucf_active {
        features2 = features2.push_next(&mut subgroup_ucf_feats);
    }
    if max_reconv_active {
        features2 = features2.push_next(&mut max_reconv_feats);
    }
    if quad_ctrl_active {
        features2 = features2.push_next(&mut quad_ctrl_feats);
    }
    if subgroup_rotate_active {
        features2 = features2.push_next(&mut subgroup_rotate_feats);
    }
    if shader_clock_active {
        features2 = features2.push_next(&mut shader_clock_feats);
    }
    if atomic_float_active {
        features2 = features2.push_next(&mut atomic_float_feats);
    }
    if cond_render_active {
        features2 = features2.push_next(&mut cond_render_feats);
    }
    if fsr_active {
        features2 = features2.push_next(&mut fsr_feats);
    }
    if mesh_active {
        features2 = features2.push_next(&mut mesh_feats);
    }
    if as_active {
        features2 = features2.push_next(&mut as_feats);
    }
    if ray_query_active {
        features2 = features2.push_next(&mut rq_feats);
    }
    if rt_pipe_active {
        features2 = features2.push_next(&mut rt_pipe_feats);
    }
    if rt_maint1_active {
        features2 = features2.push_next(&mut rt_maint1_feats);
    }
    if rt_pos_fetch_active {
        features2 = features2.push_next(&mut rt_pos_fetch_feats);
    }
    if pl_gh_active {
        features2 = features2.push_next(&mut pl_gh_feats);
    }

    let dev_ci = vk::DeviceCreateInfo::default()
        .queue_create_infos(q_infos)
        .enabled_extension_names(ext_ptrs)
        .push_next(&mut features2);

    // SAFETY: All feature/extension pointers live on the stack for `create_device`.
    let device = Arc::new(unsafe { instance.create_device(caps.physical_device, &dev_ci, None)? });
    Ok((
        device,
        DeviceFeatureFlags {
            robustness2_active,
            device_fault_active,
            color_write_enable_active,
            eds2_active,
            eds3_active,
            active_eds3_mask,
            m5_active,
            m6_active,
            vad_active,
            line_rast_active,
            dcc_active,
            dce_active,
            tf_active,
            pv_active,
            min_lod_active,
            bcs_active,
            conservative_rast_active,
            fsr_active,
            mesh_active,
            cond_render_active,
            drlr_active,
            as_active,
            rt_pipe_active,
            rt_maint1_active,
        },
    ))
}

//! Probes physical device features2 chains, extension features, and ray tracing snapshots.

use super::super::*;

pub(super) struct ProbedFeatures {
    pub supported_features10: vk::PhysicalDeviceFeatures,
    pub supported_features11: SupportedVulkan11Features,
    pub supported_features12: SupportedVulkan12Features,
    pub supported_features13: SupportedVulkan13Features,
    pub ext_features: HostExtensionFeaturesSnapshot,
    pub ray_tracing: RayTracingSnapshot,
    pub robust_buffer_access2: bool,
    pub robust_image_access2: bool,
    pub null_descriptor: bool,
    pub supports_timeline_semaphore: bool,
    pub supports_dynamic_rendering: bool,
    pub supports_synchronization2: bool,
    pub supports_bda: bool,
    pub supports_color_write_enable_feature: bool,
    pub supports_custom_border_color_feature: bool,
    pub supports_custom_border_color_without_format: bool,
    pub supports_index_type_uint8_feature: bool,
    pub supports_depth_clip_control_feature: bool,
    pub supports_depth_clamp_zero_one_feature: bool,
    pub supports_non_seamless_cube_map_feature: bool,
    pub supports_dynamic_rendering_unused_attachments_feature: bool,
    pub supports_attachment_feedback_loop_layout_feature: bool,
    pub supports_image_2d_view_of_3d_feature: bool,
    pub supports_image_view_min_lod_feature: bool,
    pub supports_border_color_swizzle_feature: bool,
    pub supports_border_color_swizzle_from_image: bool,
    pub supports_maintenance6_feature: bool,
    pub supports_dynamic_rendering_local_read_feature: bool,
    pub supports_primitive_topology_list_restart_feature: bool,
    pub supports_4444_formats_a4r4g4b4: bool,
    pub supports_4444_formats_a4b4g4r4: bool,
    pub supports_transform_feedback: bool,
    pub supports_geometry_streams: bool,
    pub supports_mutable_descriptor_type_feature: bool,
    pub supports_device_fault_feature: bool,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn probe_device_features(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    host_extensions: &HashSet<String>,
    supports_1_2: bool,
    supports_1_3: bool,
    as_props: &vk::PhysicalDeviceAccelerationStructurePropertiesKHR<'_>,
    rt_pipe_props: &vk::PhysicalDeviceRayTracingPipelinePropertiesKHR<'_>,
) -> ProbedFeatures {
    let supports_robustness2 = host_extensions.contains("VK_EXT_robustness2");
    let supports_device_fault = host_extensions.contains("VK_EXT_device_fault");
    let supports_extended_dynamic_state2 =
        host_extensions.contains("VK_EXT_extended_dynamic_state2");
    let supports_extended_dynamic_state3 =
        host_extensions.contains("VK_EXT_extended_dynamic_state3");
    let supports_color_write_enable = host_extensions.contains("VK_EXT_color_write_enable");
    let supports_maintenance5 = host_extensions.contains("VK_KHR_maintenance5");
    let supports_custom_border_color = host_extensions.contains("VK_EXT_custom_border_color");
    let supports_transform_feedback = host_extensions.contains("VK_EXT_transform_feedback");
    let has_conservative_rast = host_extensions.contains("VK_EXT_conservative_rasterization");
    let has_fsr = host_extensions.contains("VK_KHR_fragment_shading_rate");
    let has_mesh_shader = host_extensions.contains("VK_EXT_mesh_shader");
    let has_interlock = host_extensions.contains("VK_EXT_fragment_shader_interlock");
    let has_wmel = host_extensions.contains("VK_KHR_workgroup_memory_explicit_layout");
    let has_img_atomic_i64 = host_extensions.contains("VK_EXT_shader_image_atomic_int64");
    let has_compute_deriv = host_extensions.contains("VK_KHR_compute_shader_derivatives")
        || host_extensions.contains("VK_NV_compute_shader_derivatives");
    let has_subgroup_ucf = host_extensions.contains("VK_KHR_shader_subgroup_uniform_control_flow");
    let has_max_reconv = host_extensions.contains("VK_KHR_shader_maximal_reconvergence");
    let has_quad_ctrl = host_extensions.contains("VK_KHR_shader_quad_control");
    let has_subgroup_rotate = host_extensions.contains("VK_KHR_shader_subgroup_rotate");
    let has_shader_clock = host_extensions.contains("VK_KHR_shader_clock");
    let has_atomic_float = host_extensions.contains("VK_EXT_shader_atomic_float");
    let has_cond_render = host_extensions.contains("VK_EXT_conditional_rendering");
    let has_calibrated_ts = host_extensions.contains("VK_KHR_calibrated_timestamps")
        || host_extensions.contains("VK_EXT_calibrated_timestamps");
    let has_deferred_host_ops = host_extensions.contains("VK_KHR_deferred_host_operations");
    let has_accel_struct =
        has_deferred_host_ops && host_extensions.contains("VK_KHR_acceleration_structure");
    let has_ray_query = has_accel_struct && host_extensions.contains("VK_KHR_ray_query");
    let has_pipeline_library = host_extensions.contains("VK_KHR_pipeline_library");
    let has_rt_pipeline = has_accel_struct
        && has_pipeline_library
        && host_extensions.contains("VK_KHR_ray_tracing_pipeline");
    let has_rt_maint1 =
        has_accel_struct && host_extensions.contains("VK_KHR_ray_tracing_maintenance1");
    let has_rt_pos_fetch = has_accel_struct
        && (has_ray_query || has_rt_pipeline)
        && host_extensions.contains("VK_KHR_ray_tracing_position_fetch");
    let has_pl_group_handles = has_rt_pipeline
        && has_pipeline_library
        && host_extensions.contains("VK_EXT_pipeline_library_group_handles");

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
    let mut interlock_feats = vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT::default();
    let mut wmel_feats = vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR::default();
    let mut img_atomic_i64_feats = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
    // `VK_KHR_compute_shader_derivatives` shares the exact same sType (1000201000) & ABI layout
    // as `VkPhysicalDeviceComputeShaderDerivativesFeaturesNV`.
    let mut compute_deriv_feats = vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV::default();
    let mut subgroup_ucf_feats =
        vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR::default();
    let mut max_reconv_feats = vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR::default();
    let mut quad_ctrl_feats = vk::PhysicalDeviceShaderQuadControlFeaturesKHR::default();
    let mut subgroup_rotate_feats = vk::PhysicalDeviceShaderSubgroupRotateFeaturesKHR::default();
    let mut shader_clock_feats = vk::PhysicalDeviceShaderClockFeaturesKHR::default();
    let mut atomic_float_feats = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default();
    let mut cond_render_feats = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default();
    let mut fsr_feats = vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default();
    let mut mesh_feats = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
    let mut as_feats = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
    let mut rq_feats = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
    let mut rt_pipe_feats = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default();
    let mut rt_maint1_feats = vk::PhysicalDeviceRayTracingMaintenance1FeaturesKHR::default();
    let mut rt_pos_fetch_feats = vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR::default();
    let mut pl_gh_feats = vk::PhysicalDevicePipelineLibraryGroupHandlesFeaturesEXT::default();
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
    if has_interlock {
        features2 = features2.push_next(&mut interlock_feats);
    }
    if has_wmel {
        features2 = features2.push_next(&mut wmel_feats);
    }
    if has_img_atomic_i64 {
        features2 = features2.push_next(&mut img_atomic_i64_feats);
    }
    if has_compute_deriv {
        features2 = features2.push_next(&mut compute_deriv_feats);
    }
    if has_subgroup_ucf {
        features2 = features2.push_next(&mut subgroup_ucf_feats);
    }
    if has_max_reconv {
        features2 = features2.push_next(&mut max_reconv_feats);
    }
    if has_quad_ctrl {
        features2 = features2.push_next(&mut quad_ctrl_feats);
    }
    if has_subgroup_rotate {
        features2 = features2.push_next(&mut subgroup_rotate_feats);
    }
    if has_shader_clock {
        features2 = features2.push_next(&mut shader_clock_feats);
    }
    if has_atomic_float {
        features2 = features2.push_next(&mut atomic_float_feats);
    }
    if has_cond_render {
        features2 = features2.push_next(&mut cond_render_feats);
    }
    if has_fsr {
        features2 = features2.push_next(&mut fsr_feats);
    }
    if has_mesh_shader {
        features2 = features2.push_next(&mut mesh_feats);
    }
    if has_accel_struct {
        features2 = features2.push_next(&mut as_feats);
    }
    if has_ray_query {
        features2 = features2.push_next(&mut rq_feats);
    }
    if has_rt_pipeline {
        features2 = features2.push_next(&mut rt_pipe_feats);
    }
    if has_rt_maint1 {
        features2 = features2.push_next(&mut rt_maint1_feats);
    }
    if has_rt_pos_fetch {
        features2 = features2.push_next(&mut rt_pos_fetch_feats);
    }
    if has_pl_group_handles {
        features2 = features2.push_next(&mut pl_gh_feats);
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
        buffer_device_address_capture_replay: supports_1_2
            && f12.buffer_device_address_capture_replay != 0,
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
        if has_conservative_rast
            && eds3_feats.extended_dynamic_state3_conservative_rasterization_mode != 0
        {
            eds3_mask |= eds3_bit::CONSERVATIVE_RASTERIZATION_MODE;
        }
        if has_conservative_rast
            && eds3_feats.extended_dynamic_state3_extra_primitive_overestimation_size != 0
        {
            eds3_mask |= eds3_bit::EXTRA_PRIMITIVE_OVERESTIMATION_SIZE;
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
        fragment_shader_sample_interlock: has_interlock
            && interlock_feats.fragment_shader_sample_interlock != 0,
        fragment_shader_pixel_interlock: has_interlock
            && interlock_feats.fragment_shader_pixel_interlock != 0,
        fragment_shader_shading_rate_interlock: has_interlock
            && interlock_feats.fragment_shader_shading_rate_interlock != 0,
        workgroup_memory_explicit_layout: has_wmel
            && wmel_feats.workgroup_memory_explicit_layout != 0,
        workgroup_memory_explicit_layout_scalar_block_layout: has_wmel
            && wmel_feats.workgroup_memory_explicit_layout_scalar_block_layout != 0,
        workgroup_memory_explicit_layout_8bit_access: has_wmel
            && wmel_feats.workgroup_memory_explicit_layout8_bit_access != 0,
        workgroup_memory_explicit_layout_16bit_access: has_wmel
            && wmel_feats.workgroup_memory_explicit_layout16_bit_access != 0,
        shader_image_int64_atomics: has_img_atomic_i64
            && img_atomic_i64_feats.shader_image_int64_atomics != 0,
        sparse_image_int64_atomics: has_img_atomic_i64
            && img_atomic_i64_feats.sparse_image_int64_atomics != 0,
        compute_derivative_group_quads: has_compute_deriv
            && compute_deriv_feats.compute_derivative_group_quads != 0,
        compute_derivative_group_linear: has_compute_deriv
            && compute_deriv_feats.compute_derivative_group_linear != 0,
        shader_subgroup_uniform_control_flow: has_subgroup_ucf
            && subgroup_ucf_feats.shader_subgroup_uniform_control_flow != 0,
        shader_maximal_reconvergence: has_max_reconv
            && max_reconv_feats.shader_maximal_reconvergence != 0,
        shader_quad_control: has_quad_ctrl && quad_ctrl_feats.shader_quad_control != 0,
        shader_subgroup_rotate: has_subgroup_rotate
            && subgroup_rotate_feats.shader_subgroup_rotate != 0,
        shader_subgroup_rotate_clustered: has_subgroup_rotate
            && subgroup_rotate_feats.shader_subgroup_rotate_clustered != 0,
        shader_subgroup_clock: has_shader_clock && shader_clock_feats.shader_subgroup_clock != 0,
        shader_device_clock: has_shader_clock && shader_clock_feats.shader_device_clock != 0,
        shader_buffer_float32_atomics: has_atomic_float
            && atomic_float_feats.shader_buffer_float32_atomics != 0,
        shader_buffer_float32_atomic_add: has_atomic_float
            && atomic_float_feats.shader_buffer_float32_atomic_add != 0,
        shader_buffer_float64_atomics: has_atomic_float
            && atomic_float_feats.shader_buffer_float64_atomics != 0,
        shader_buffer_float64_atomic_add: has_atomic_float
            && atomic_float_feats.shader_buffer_float64_atomic_add != 0,
        shader_shared_float32_atomics: has_atomic_float
            && atomic_float_feats.shader_shared_float32_atomics != 0,
        shader_shared_float32_atomic_add: has_atomic_float
            && atomic_float_feats.shader_shared_float32_atomic_add != 0,
        shader_shared_float64_atomics: has_atomic_float
            && atomic_float_feats.shader_shared_float64_atomics != 0,
        shader_shared_float64_atomic_add: has_atomic_float
            && atomic_float_feats.shader_shared_float64_atomic_add != 0,
        shader_image_float32_atomics: has_atomic_float
            && atomic_float_feats.shader_image_float32_atomics != 0,
        shader_image_float32_atomic_add: has_atomic_float
            && atomic_float_feats.shader_image_float32_atomic_add != 0,
        sparse_image_float32_atomics: has_atomic_float
            && atomic_float_feats.sparse_image_float32_atomics != 0,
        sparse_image_float32_atomic_add: has_atomic_float
            && atomic_float_feats.sparse_image_float32_atomic_add != 0,
        conditional_rendering: has_cond_render && cond_render_feats.conditional_rendering != 0,
        inherited_conditional_rendering: has_cond_render
            && cond_render_feats.inherited_conditional_rendering != 0,
        pipeline_fragment_shading_rate: has_fsr && fsr_feats.pipeline_fragment_shading_rate != 0,
        primitive_fragment_shading_rate: has_fsr && fsr_feats.primitive_fragment_shading_rate != 0,
        attachment_fragment_shading_rate: has_fsr
            && fsr_feats.attachment_fragment_shading_rate != 0,
        task_shader: has_mesh_shader && mesh_feats.task_shader != 0,
        mesh_shader: has_mesh_shader && mesh_feats.mesh_shader != 0,
        multiview_mesh_shader: has_mesh_shader && mesh_feats.multiview_mesh_shader != 0,
        primitive_fragment_shading_rate_mesh_shader: has_mesh_shader
            && mesh_feats.primitive_fragment_shading_rate_mesh_shader != 0,
        mesh_shader_queries: has_mesh_shader && mesh_feats.mesh_shader_queries != 0,
        calibrated_timestamps: has_calibrated_ts,
        conservative_rasterization: has_conservative_rast,
    };

    let rt_as_ok = has_accel_struct && as_feats.acceleration_structure != 0;
    let rt_rq_ok = rt_as_ok && has_ray_query && rq_feats.ray_query != 0;
    let rt_pipe_ok = rt_as_ok && has_rt_pipeline && rt_pipe_feats.ray_tracing_pipeline != 0;
    let rt_maint1_ok = rt_as_ok && has_rt_maint1 && rt_maint1_feats.ray_tracing_maintenance1 != 0;
    let rt_pos_fetch_ok = rt_as_ok
        && (rt_rq_ok || rt_pipe_ok)
        && has_rt_pos_fetch
        && rt_pos_fetch_feats.ray_tracing_position_fetch != 0;
    let rt_pl_gh_ok =
        rt_pipe_ok && has_pl_group_handles && pl_gh_feats.pipeline_library_group_handles != 0;

    let ray_tracing = RayTracingSnapshot {
        supports_deferred_host_operations: has_deferred_host_ops,
        supports_acceleration_structure: rt_as_ok,
        supports_ray_query: rt_rq_ok,
        supports_pipeline_library: has_pipeline_library,
        supports_ray_tracing_pipeline: rt_pipe_ok,
        supports_ray_tracing_maintenance1: rt_maint1_ok,
        supports_ray_tracing_position_fetch: rt_pos_fetch_ok,
        supports_pipeline_library_group_handles: rt_pl_gh_ok,
        feat_acceleration_structure: rt_as_ok,
        feat_as_capture_replay: rt_as_ok
            && supported_features12.buffer_device_address_capture_replay
            && as_feats.acceleration_structure_capture_replay != 0,
        feat_as_indirect_build: rt_as_ok && as_feats.acceleration_structure_indirect_build != 0,
        // Device-side builds only; never expose raw host-pointer AS commands across VM boundary.
        feat_as_host_commands: false,
        feat_descriptor_binding_as_update_after_bind: rt_as_ok
            && as_feats.descriptor_binding_acceleration_structure_update_after_bind != 0,
        feat_ray_query: rt_rq_ok,
        feat_ray_tracing_pipeline: rt_pipe_ok,
        feat_rt_shader_group_handle_capture_replay: rt_pipe_ok
            && rt_pipe_feats.ray_tracing_pipeline_shader_group_handle_capture_replay != 0,
        feat_rt_shader_group_handle_capture_replay_mixed: rt_pipe_ok
            && rt_pipe_feats.ray_tracing_pipeline_shader_group_handle_capture_replay_mixed != 0,
        feat_rt_trace_rays_indirect: rt_pipe_ok
            && rt_pipe_feats.ray_tracing_pipeline_trace_rays_indirect != 0,
        feat_ray_traversal_primitive_culling: rt_pipe_ok
            && rt_pipe_feats.ray_traversal_primitive_culling != 0,
        feat_ray_tracing_maintenance1: rt_maint1_ok,
        feat_ray_tracing_pipeline_trace_rays_indirect2: rt_maint1_ok
            && rt_pipe_ok
            && rt_maint1_feats.ray_tracing_pipeline_trace_rays_indirect2 != 0,
        feat_ray_tracing_position_fetch: rt_pos_fetch_ok,
        feat_pipeline_library_group_handles: rt_pl_gh_ok,
        max_geometry_count: as_props.max_geometry_count,
        max_instance_count: as_props.max_instance_count,
        max_primitive_count: as_props.max_primitive_count,
        max_per_stage_descriptor_acceleration_structures: as_props
            .max_per_stage_descriptor_acceleration_structures,
        max_per_stage_descriptor_update_after_bind_acceleration_structures: as_props
            .max_per_stage_descriptor_update_after_bind_acceleration_structures,
        max_descriptor_set_acceleration_structures: as_props
            .max_descriptor_set_acceleration_structures,
        max_descriptor_set_update_after_bind_acceleration_structures: as_props
            .max_descriptor_set_update_after_bind_acceleration_structures,
        min_acceleration_structure_scratch_offset_alignment: as_props
            .min_acceleration_structure_scratch_offset_alignment,
        shader_group_handle_size: rt_pipe_props.shader_group_handle_size,
        max_ray_recursion_depth: rt_pipe_props.max_ray_recursion_depth,
        max_shader_group_stride: rt_pipe_props.max_shader_group_stride,
        shader_group_base_alignment: rt_pipe_props.shader_group_base_alignment,
        shader_group_handle_capture_replay_size: rt_pipe_props
            .shader_group_handle_capture_replay_size,
        max_ray_dispatch_invocation_count: rt_pipe_props.max_ray_dispatch_invocation_count,
        shader_group_handle_alignment: rt_pipe_props.shader_group_handle_alignment,
        max_ray_hit_attribute_size: rt_pipe_props.max_ray_hit_attribute_size,
    };

    ProbedFeatures {
        supported_features10,
        supported_features11,
        supported_features12,
        supported_features13,
        ext_features,
        ray_tracing,
        robust_buffer_access2: supports_robustness2 && rob2_feats.robust_buffer_access2 != 0,
        robust_image_access2: supports_robustness2 && rob2_feats.robust_image_access2 != 0,
        null_descriptor: supports_robustness2 && rob2_feats.null_descriptor != 0,
        supports_timeline_semaphore: supports_1_2 && f12.timeline_semaphore != 0,
        supports_dynamic_rendering: supports_1_3 && f13.dynamic_rendering != 0,
        supports_synchronization2: supports_1_3 && f13.synchronization2 != 0,
        supports_bda: supports_1_2 && f12.buffer_device_address != 0,
        supports_color_write_enable_feature: supports_color_write_enable
            && cwe_feats.color_write_enable != 0,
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
    }
}

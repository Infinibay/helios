//! Host logical `VkDevice` creation, feature/extension negotiation, device-lost diagnostics, and test helpers.

use super::*;

impl VmVkDevice {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        vm_id: impl Into<String>,
        device_slot: u8,
        vk_instance: Arc<HostVulkanInstance>,
        gpu_index: u32,
        sandbox_mode: SandboxMode,
        multi_tenant: bool,
        request_bda: bool,
        vram_ledger: Arc<HeliosVramLedger>,
        scheduler: Arc<DrrScheduler>,
        spirv_cas: Arc<SpirvCas>,
        pipeline_cas: Arc<PipelineCas>,
        present_ipc: PresentIpcClient,
        shm_attachment: Option<(ShmRegion, u64, u64)>,
    ) -> Result<Self, vk::Result> {
        Self::new_with_extensions(
            vm_id,
            device_slot,
            vk_instance,
            gpu_index,
            sandbox_mode,
            multi_tenant,
            request_bda,
            &[],
            vram_ledger,
            scheduler,
            spirv_cas,
            pipeline_cas,
            present_ipc,
            shm_attachment,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_extensions(
        vm_id: impl Into<String>,
        device_slot: u8,
        vk_instance: Arc<HostVulkanInstance>,
        gpu_index: u32,
        sandbox_mode: SandboxMode,
        multi_tenant: bool,
        request_bda: bool,
        requested_extensions: &[String],
        vram_ledger: Arc<HeliosVramLedger>,
        scheduler: Arc<DrrScheduler>,
        spirv_cas: Arc<SpirvCas>,
        pipeline_cas: Arc<PipelineCas>,
        present_ipc: PresentIpcClient,
        shm_attachment: Option<(ShmRegion, u64, u64)>,
    ) -> Result<Self, vk::Result> {
        // C1: Slot 0 is reserved for instance/null handles; logical devices MUST use 1..=255.
        if device_slot == 0 {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }
        let vm_id = vm_id.into();
        let caps = vk_instance.select_gpu(gpu_index).clone();
        let instance = vk_instance.instance();

        let supports_1_2 = caps.api_version >= vk::API_VERSION_1_2;
        let supports_1_3 = caps.api_version >= vk::API_VERSION_1_3;

        // Enforce BDA isolation policy (Spec 03 §3.1 & 00-SPEC-REVIEW-SIGN-OFF.md F2).
        let bda_active = request_bda && caps.bda_allowed(sandbox_mode, multi_tenant);
        if request_bda && !bda_active {
            log::warn!(
                "VM '{vm_id}': VK_KHR_buffer_device_address disabled by policy (sandbox={sandbox_mode:?}, multi_tenant={multi_tenant})"
            );
        }

        // Collect host device extensions: host-required + allowlisted guest-requested intersection (M1).
        let guest_allow: HashSet<&str> = GUEST_ALLOWED_DEVICE_EXTENSIONS.iter().copied().collect();
        let mut enabled_ext_set: HashSet<String> = HashSet::new();
        for ext in [
            "VK_EXT_external_memory_host",
            "VK_EXT_robustness2",
            "VK_EXT_device_fault",
            "VK_KHR_external_memory_fd",
            "VK_KHR_external_semaphore_fd",
            "VK_EXT_external_memory_dma_buf",
            "VK_EXT_image_drm_format_modifier",
            "VK_EXT_memory_budget",
            "VK_KHR_push_descriptor",
            "VK_EXT_extended_dynamic_state2",
            "VK_EXT_extended_dynamic_state3",
            "VK_EXT_color_write_enable",
            "VK_EXT_custom_border_color",
            "VK_KHR_load_store_op_none",
            "VK_EXT_load_store_op_none",
            "VK_KHR_index_type_uint8",
            "VK_KHR_line_rasterization",
            "VK_KHR_vertex_attribute_divisor",
            "VK_KHR_maintenance5",
            "VK_KHR_maintenance6",
            "VK_KHR_map_memory2",
            "VK_KHR_dynamic_rendering_local_read",
            "VK_EXT_transform_feedback",
            "VK_EXT_mutable_descriptor_type",
            "VK_EXT_depth_clip_enable",
            "VK_EXT_depth_clip_control",
            "VK_EXT_provoking_vertex",
            "VK_KHR_fragment_shader_barycentric",
        ] {
            if caps.host_extensions.contains(ext) {
                enabled_ext_set.insert(ext.to_owned());
            }
        }
        // Multi-vendor fallback for drivers exposing EXT rather than promoted KHR variants.
        if !enabled_ext_set.contains("VK_KHR_line_rasterization")
            && caps.host_extensions.contains("VK_EXT_line_rasterization")
        {
            enabled_ext_set.insert("VK_EXT_line_rasterization".to_owned());
        }
        if !enabled_ext_set.contains("VK_KHR_vertex_attribute_divisor")
            && caps
                .host_extensions
                .contains("VK_EXT_vertex_attribute_divisor")
        {
            enabled_ext_set.insert("VK_EXT_vertex_attribute_divisor".to_owned());
        }
        for req_ext in requested_extensions {
            // WSI swapchain extensions are emulated guest-side via ReadbackShm/DMA-BUF and
            // require `VK_KHR_surface` on the host VkInstance, which headless host omits.
            if req_ext == "VK_KHR_swapchain" || req_ext == "VK_KHR_swapchain_mutable_format" {
                continue;
            }
            if req_ext == "VK_KHR_buffer_device_address" && !bda_active {
                continue;
            }
            if guest_allow.contains(req_ext.as_str()) && caps.host_extensions.contains(req_ext) {
                enabled_ext_set.insert(req_ext.clone());
            }
        }
        let ext_names: Vec<CString> = enabled_ext_set
            .iter()
            .filter_map(|s| CString::new(s.as_str()).ok())
            .collect();
        let ext_ptrs: Vec<*const std::ffi::c_char> = ext_names.iter().map(|s| s.as_ptr()).collect();

        // Build queue create infos (up to 4 queues per non-empty queue family).
        let priorities = [1.0f32; 4];
        let mut q_infos = Vec::new();
        let mut created_families = Vec::new();
        for (idx, qf) in caps.queue_families.iter().enumerate() {
            if qf.queue_count == 0 {
                continue;
            }
            let cnt = qf.queue_count.min(4);
            q_infos.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(idx as u32)
                    .queue_priorities(&priorities[..cnt as usize]),
            );
            created_families.push((idx as u32, cnt));
        }
        let primary_queue_family = caps
            .queue_families
            .iter()
            .enumerate()
            .find(|(_, q)| {
                q.queue_count > 0
                    && q.queue_flags
                        .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            })
            .or_else(|| {
                caps.queue_families.iter().enumerate().find(|(_, q)| {
                    q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                })
            })
            .or_else(|| {
                caps.queue_families
                    .iter()
                    .enumerate()
                    .find(|(_, q)| q.queue_count > 0)
            })
            .map(|(i, _)| i as u32)
            .ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;

        // Feature chains: strictly gate every feature bit on queried host GPU support (M1 + Zink)!
        // Enable all host-supported Vulkan 1.0 features except sparse residency (not virtualized).
        let mut f10 = caps.supported_features10;
        f10.sparse_binding = 0;
        f10.sparse_residency_buffer = 0;
        f10.sparse_residency_image2_d = 0;
        f10.sparse_residency_image3_d = 0;
        f10.sparse_residency2_samples = 0;
        f10.sparse_residency4_samples = 0;
        f10.sparse_residency8_samples = 0;
        f10.sparse_residency16_samples = 0;
        f10.sparse_residency_aliased = 0;

        let sf11 = caps.supported_features11;
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        if supports_1_2 {
            f11.shader_draw_parameters = vk::Bool32::from(sf11.shader_draw_parameters);
            f11.multiview = vk::Bool32::from(sf11.multiview);
            f11.multiview_geometry_shader = vk::Bool32::from(sf11.multiview_geometry_shader);
            f11.multiview_tessellation_shader =
                vk::Bool32::from(sf11.multiview_tessellation_shader);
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
            f12.uniform_buffer_standard_layout =
                vk::Bool32::from(sf12.uniform_buffer_standard_layout);
            f12.host_query_reset = vk::Bool32::from(sf12.host_query_reset);
            f12.draw_indirect_count = vk::Bool32::from(sf12.draw_indirect_count);
            f12.separate_depth_stencil_layouts =
                vk::Bool32::from(sf12.separate_depth_stencil_layouts);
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
            f12.shader_subgroup_extended_types =
                vk::Bool32::from(sf12.shader_subgroup_extended_types);
            f12.subgroup_broadcast_dynamic_id =
                vk::Bool32::from(sf12.subgroup_broadcast_dynamic_id);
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
        let mut drua_feats =
            vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT::default()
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
        let mut min_lod_feats =
            vk::PhysicalDeviceImageViewMinLodFeaturesEXT::default().min_lod(true);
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
        let tf_active = enabled_ext_set.contains("VK_EXT_transform_feedback")
            && caps.supports_transform_feedback;
        let mut tf_feats = vk::PhysicalDeviceTransformFeedbackFeaturesEXT::default()
            .transform_feedback(true)
            .geometry_streams(caps.supports_geometry_streams);
        let mutable_desc_active = (enabled_ext_set.contains("VK_EXT_mutable_descriptor_type")
            || enabled_ext_set.contains("VK_VALVE_mutable_descriptor_type"))
            && caps.supports_mutable_descriptor_type_feature;
        let mut mutable_desc_feats = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default()
            .mutable_descriptor_type(true);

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

        let dce_active =
            enabled_ext_set.contains("VK_EXT_depth_clip_enable") && ef.depth_clip_enable;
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

        let dev_ci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&q_infos)
            .enabled_extension_names(&ext_ptrs)
            .push_next(&mut features2);

        // SAFETY: All feature/extension pointers live on the stack for `create_device`.
        let device =
            Arc::new(unsafe { instance.create_device(caps.physical_device, &dev_ci, None)? });

        let push_descriptor_ext = enabled_ext_set
            .contains("VK_KHR_push_descriptor")
            .then(|| ash::khr::push_descriptor::Device::new(instance, &device));
        let eds2_ext =
            eds2_active.then(|| ash::ext::extended_dynamic_state2::Device::new(instance, &device));
        let eds3_ext =
            eds3_active.then(|| ash::ext::extended_dynamic_state3::Device::new(instance, &device));
        let color_write_enable_ext = color_write_enable_active
            .then(|| ash::ext::color_write_enable::Device::new(instance, &device));
        let maintenance5_ext =
            m5_active.then(|| ash::khr::maintenance5::Device::new(instance, &device));
        let transform_feedback_ext =
            tf_active.then(|| ash::ext::transform_feedback::Device::new(instance, &device));
        let line_rasterization_ext = if line_rast_active {
            if enabled_ext_set.contains("VK_KHR_line_rasterization") {
                Some(LineRasterizationDevice::Khr(
                    ash::khr::line_rasterization::Device::new(instance, &device),
                ))
            } else if enabled_ext_set.contains("VK_EXT_line_rasterization") {
                Some(LineRasterizationDevice::Ext(
                    ash::ext::line_rasterization::Device::new(instance, &device),
                ))
            } else {
                None
            }
        } else {
            None
        };
        let device_fault_ext =
            device_fault_active.then(|| ash::ext::device_fault::Device::new(instance, &device));

        // Create per-queue 64-slot recycled command buffer rings + internal timeline semaphores.
        // Clean up all partially created Vulkan objects and `device` on any error path!
        let mut queues: HashMap<(u32, u32), QueueState> = HashMap::new();
        let mut queue_init_err: Option<vk::Result> = None;
        'outer_q: for &(qfi, cnt) in &created_families {
            // Require GRAPHICS or COMPUTE so we NEVER inject illegal `vkCmdResetQueryPool` into
            // transfer-only DMA / Copy Engine queues (VUID-vkCmdResetQueryPool-commandBuffer-cmdpool).
            let ts_supported = caps.queue_families.get(qfi as usize).is_some_and(|qf| {
                qf.timestamp_valid_bits > 0
                    && qf
                        .queue_flags
                        .intersects(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            });
            for qi in 0..cnt {
                // SAFETY: `(qfi, qi)` was requested in `q_infos`.
                let queue = unsafe { device.get_device_queue(qfi, qi) };
                let pool_ci = vk::CommandPoolCreateInfo::default()
                    .queue_family_index(qfi)
                    .flags(
                        vk::CommandPoolCreateFlags::TRANSIENT
                            | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                    );
                // SAFETY: `device` is valid.
                let cmd_pool = match unsafe { device.create_command_pool(&pool_ci, None) } {
                    Ok(p) => p,
                    Err(e) => {
                        queue_init_err = Some(e);
                        break 'outer_q;
                    }
                };
                let alloc_ci = vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(CMD_RING_SLOTS as u32);
                // SAFETY: `cmd_pool` belongs to `device`.
                let cbs = match unsafe { device.allocate_command_buffers(&alloc_ci) } {
                    Ok(c) => c,
                    Err(e) => {
                        unsafe {
                            device.destroy_command_pool(cmd_pool, None);
                        }
                        queue_init_err = Some(e);
                        break 'outer_q;
                    }
                };
                let cmd_ring = cbs.into_iter().map(|cb| (cb, 0u64)).collect();

                let mut sem_type = vk::SemaphoreTypeCreateInfo::default()
                    .semaphore_type(vk::SemaphoreType::TIMELINE)
                    .initial_value(0);
                let sem_ci = if caps.supports_timeline_semaphore {
                    vk::SemaphoreCreateInfo::default().push_next(&mut sem_type)
                } else {
                    vk::SemaphoreCreateInfo::default()
                };
                // SAFETY: `device` is valid.
                let recycle_sem = match unsafe { device.create_semaphore(&sem_ci, None) } {
                    Ok(s) => s,
                    Err(e) => {
                        unsafe {
                            device.destroy_command_pool(cmd_pool, None);
                        }
                        queue_init_err = Some(e);
                        break 'outer_q;
                    }
                };

                // H2: Allocate `2 * CMD_RING_SLOTS` per-slot timestamps gated on `timestamp_valid_bits > 0`.
                let ts_query_pool = if ts_supported {
                    let ts_ci = vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count((CMD_RING_SLOTS * 2) as u32);
                    // SAFETY: `device` is valid.
                    unsafe { device.create_query_pool(&ts_ci, None) }
                        .unwrap_or(vk::QueryPool::null())
                } else {
                    vk::QueryPool::null()
                };

                queues.insert(
                    (qfi, qi),
                    QueueState {
                        queue,
                        cmd_pool,
                        recycle_sem,
                        cmd_ring,
                        next_slot: 0,
                        next_retire_val: 1,
                        ts_query_pool,
                        ts_slot_busy: Arc::new(core::array::from_fn(|_| AtomicBool::new(false))),
                    },
                );
            }
        }
        if let Some(e) = queue_init_err {
            for (_, qs) in queues.drain() {
                unsafe {
                    if qs.ts_query_pool != vk::QueryPool::null() {
                        device.destroy_query_pool(qs.ts_query_pool, None);
                    }
                    device.destroy_semaphore(qs.recycle_sem, None);
                    device.destroy_command_pool(qs.cmd_pool, None);
                }
            }
            unsafe {
                device.destroy_device(None);
            }
            return Err(e);
        }

        // Probe & pre-import COHERENT_SHM super-slabs if SHM is attached.
        let (coherent_shm, shm_keepalive) = match shm_attachment {
            Some((region, heap_off, heap_size)) => {
                let keepalive = region.clone();
                let importer = CoherentShmImporter::try_probe_and_import(
                    instance, &device, &caps, region, heap_off, heap_size, bda_active,
                );
                (importer, Some(keepalive))
            }
            None => (None, None),
        };

        let (host_device_local_mem_type, host_visible_cached_mem_type) =
            select_host_memory_types(&caps.memory_properties);
        let host_visible_cached_is_coherent = caps
            .memory_properties
            .memory_types
            .get(host_visible_cached_mem_type as usize)
            .is_some_and(|mt| {
                mt.property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
            });
        let non_coherent_atom_size =
            if caps.raw_limits_bytes.len() == core::mem::size_of::<vk::PhysicalDeviceLimits>() {
                // SAFETY: Exact byte size of `vk::PhysicalDeviceLimits`; unaligned read avoids alignment assumptions.
                let lim = unsafe {
                    core::ptr::read_unaligned(
                        caps.raw_limits_bytes
                            .as_ptr()
                            .cast::<vk::PhysicalDeviceLimits>(),
                    )
                };
                lim.non_coherent_atom_size.max(1)
            } else {
                256
            };

        // Probe BufferMemoryReqTable at size = 1 AND size = 4097 (Spec 03 §2.1.3 & F12).
        let buffer_req_table = probe_buffer_memory_req_table(
            &device,
            &caps,
            supports_1_3,
            host_device_local_mem_type,
            host_visible_cached_mem_type,
            coherent_shm.as_ref().map(|c| c.host_memory_type_index),
            coherent_shm.as_ref().is_some_and(|c| c.is_host_cached),
            coherent_shm.as_ref().is_some_and(|c| c.bda_compatible),
        );

        // Initialize VM-private read-only host VkPipelineCache from host-validated PipelineCas.
        let initial_cache_data = pipeline_cas.read_initial_data();
        let pc_ci = vk::PipelineCacheCreateInfo::default().initial_data(&initial_cache_data);
        // SAFETY: `initial_cache_data` was generated exclusively by the trusted host driver.
        let shared_pipeline_cache = unsafe { device.create_pipeline_cache(&pc_ci, None) }
            .unwrap_or(vk::PipelineCache::null());

        let max_host_device_memory = caps
            .max_memory_allocation_count
            .min(handle_caps::MAX_HOST_DEVICE_MEMORY as u32);
        // H7: Use canonical `handle_caps::MAX_DEVICE_MEMORY` (16_384) for memory slab cap.
        let mem_slab_cap = handle_caps::MAX_DEVICE_MEMORY as u32;

        let supports_sync2 = supports_1_3 && caps.supports_synchronization2;
        let supports_timeline_sem = supports_1_2 && caps.supports_timeline_semaphore;
        let supports_dynamic_rendering = supports_1_3 && caps.supports_dynamic_rendering;

        let retire_poller = supports_timeline_sem.then(|| {
            RetirePoller::spawn(
                vm_id.clone(),
                Arc::clone(&device),
                shm_keepalive.clone(),
                Arc::clone(&scheduler),
                caps.timestamp_period,
            )
        });

        Ok(Self {
            vm_id,
            device_slot,
            vk_instance,
            caps,
            device,
            push_descriptor_ext,
            eds2_ext,
            eds3_ext,
            color_write_enable_ext,
            maintenance5_ext,
            transform_feedback_ext,
            line_rasterization_ext,
            device_fault_ext,
            active_eds2_logic_op: eds2_active && ef.eds2_logic_op,
            active_eds2_patch_control_points: eds2_active && ef.eds2_patch_control_points,
            active_eds3_mask,
            active_maintenance6: m6_active,
            active_vertex_divisor: vad_active,
            active_depth_clip_control: dcc_active,
            active_depth_clip_enable: dce_active,
            active_geometry_streams: tf_active && ef.geometry_streams,
            active_provoking_vertex: pv_active,
            active_image_view_min_lod: min_lod_active,
            active_border_color_swizzle: bcs_active,
            bda_active,
            robustness2_active,
            supports_1_3,
            supports_sync2,
            supports_timeline_sem,
            supports_dynamic_rendering,
            device_lost: false,
            destroyed: false,
            async_error_count: 0,
            retire_poller,
            vram_ledger,
            scheduler,
            spirv_cas,
            pipeline_cas,
            present_ipc: Arc::new(present_ipc),
            coherent_shm,
            shm_keepalive,
            buffer_req_table,
            host_device_local_mem_type,
            host_visible_cached_mem_type,
            host_visible_cached_is_coherent,
            non_coherent_atom_size,
            host_device_memory_count: 0,
            max_host_device_memory,
            primary_queue_family,
            queues,
            scratch: ReplayScratch::default(),
            shared_pipeline_cache,
            wsi_pool: Arc::new(Mutex::new(WsiSyncSlotPool::default())),
            memories: GenSlab::new(HandleType::DeviceMemory, device_slot, mem_slab_cap),
            buffers: GenSlab::new(
                HandleType::Buffer,
                device_slot,
                handle_caps::MAX_BUFFERS as u32,
            ),
            buffer_views: GenSlab::new(
                HandleType::BufferView,
                device_slot,
                handle_caps::MAX_BUFFER_VIEWS as u32,
            ),
            images: GenSlab::new(
                HandleType::Image,
                device_slot,
                handle_caps::MAX_IMAGES as u32,
            ),
            image_views: GenSlab::new(
                HandleType::ImageView,
                device_slot,
                handle_caps::MAX_IMAGE_VIEWS as u32,
            ),
            samplers: GenSlab::new(
                HandleType::Sampler,
                device_slot,
                handle_caps::MAX_SAMPLERS as u32,
            ),
            ycbcr_conversions: GenSlab::new(HandleType::SamplerYcbcrConversion, device_slot, 1024),
            shader_modules: GenSlab::new(
                HandleType::ShaderModule,
                device_slot,
                handle_caps::MAX_SHADER_MODULES as u32,
            ),
            descriptor_set_layouts: GenSlab::new(
                HandleType::DescriptorSetLayout,
                device_slot,
                handle_caps::MAX_DESCRIPTOR_SET_LAYOUTS as u32,
            ),
            descriptor_pools: GenSlab::new(
                HandleType::DescriptorPool,
                device_slot,
                handle_caps::MAX_DESCRIPTOR_POOLS as u32,
            ),
            descriptor_sets: GenSlab::new(
                HandleType::DescriptorSet,
                device_slot,
                handle_caps::MAX_DESCRIPTOR_SETS as u32,
            ),
            pipeline_layouts: GenSlab::new(
                HandleType::PipelineLayout,
                device_slot,
                handle_caps::MAX_PIPELINE_LAYOUTS as u32,
            ),
            pipeline_caches: GenSlab::new(HandleType::PipelineCache, device_slot, 1024),
            pipelines: GenSlab::new(
                HandleType::Pipeline,
                device_slot,
                handle_caps::MAX_PIPELINES as u32,
            ),
            render_passes: GenSlab::new(
                HandleType::RenderPass,
                device_slot,
                handle_caps::MAX_RENDER_PASSES as u32,
            ),
            framebuffers: GenSlab::new(
                HandleType::Framebuffer,
                device_slot,
                handle_caps::MAX_FRAMEBUFFERS as u32,
            ),
            fences: GenSlab::new(
                HandleType::Fence,
                device_slot,
                handle_caps::MAX_FENCES as u32,
            ),
            semaphores: GenSlab::new(
                HandleType::Semaphore,
                device_slot,
                handle_caps::MAX_SEMAPHORES as u32,
            ),
            events: GenSlab::new(HandleType::Event, device_slot, 4096),
            query_pools: GenSlab::new(
                HandleType::QueryPool,
                device_slot,
                handle_caps::MAX_QUERY_POOLS as u32,
            ),
            swapchains: GenSlab::new(
                HandleType::Swapchain,
                device_slot,
                handle_caps::MAX_SWAPCHAINS as u32,
            ),
        })
    }
}

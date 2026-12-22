//! Vulkan 1.1–1.3 core, driver, ID, subgroup, and descriptor indexing `pNext` properties.

use crate::*;

pub(super) unsafe fn fill_core_properties(pd: &IcdPhysicalDevice, p_next: *mut c_void) {
    let driver_uuid = if pd.snapshot.driver_uuid != [0u8; 16] {
        pd.snapshot.driver_uuid
    } else {
        pd.snapshot.pipeline_cache_uuid
    };
    let sg_snap = &pd.snapshot.subgroup_properties;
    let sg_size = if sg_snap.subgroup_size != 0 {
        sg_snap.subgroup_size
    } else {
        pd.snapshot.subgroup_size.max(32)
    };
    let sg_stages = if sg_snap.supported_stages != 0 {
        vk::ShaderStageFlags::from_raw(sg_snap.supported_stages)
    } else {
        vk::ShaderStageFlags::ALL
    };
    let sg_ops = if sg_snap.supported_operations != 0 {
        vk::SubgroupFeatureFlags::from_raw(sg_snap.supported_operations)
    } else {
        vk::SubgroupFeatureFlags::BASIC
            | vk::SubgroupFeatureFlags::VOTE
            | vk::SubgroupFeatureFlags::ARITHMETIC
            | vk::SubgroupFeatureFlags::BALLOT
            | vk::SubgroupFeatureFlags::SHUFFLE
            | vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE
            | vk::SubgroupFeatureFlags::CLUSTERED
            | vk::SubgroupFeatureFlags::QUAD
    };
    let sg_quad_all = if sg_snap.subgroup_size != 0 {
        vk::Bool32::from(sg_snap.quad_operations_in_all_stages)
    } else {
        vk::TRUE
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

    // SAFETY: Valid Vulkan `pNext` output chain.
    unsafe {
        if let Some(drv) = find_pnext_mut::<vk::PhysicalDeviceDriverProperties<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_DRIVER_PROPERTIES,
        ) {
            drv.driver_id = vk::DriverId::from_raw(pd.snapshot.driver_id);
            write_vk_cstr(&mut drv.driver_name, &pd.snapshot.driver_name);
            write_vk_cstr(&mut drv.driver_info, &pd.snapshot.driver_info);
            drv.conformance_version = vk::ConformanceVersion {
                major: pd.snapshot.conformance_version[0],
                minor: pd.snapshot.conformance_version[1],
                subminor: pd.snapshot.conformance_version[2],
                patch: pd.snapshot.conformance_version[3],
            };
        }
        let device_luid = device_luid_from_uuid(&pd.snapshot.device_uuid);
        if let Some(id_props) = find_pnext_mut::<vk::PhysicalDeviceIDProperties<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_ID_PROPERTIES,
        ) {
            id_props.device_uuid = pd.snapshot.device_uuid;
            id_props.driver_uuid = driver_uuid;
            id_props.device_luid = device_luid;
            id_props.device_luid_valid = vk::TRUE;
            id_props.device_node_mask = 1;
        }
        if let Some(sg) = find_pnext_mut::<vk::PhysicalDeviceSubgroupProperties<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
        ) {
            sg.subgroup_size = sg_size;
            sg.supported_stages = sg_stages;
            sg.supported_operations = sg_ops;
            sg.quad_operations_in_all_stages = sg_quad_all;
        }
        if let Some(host_ext) =
            find_pnext_mut::<vk::PhysicalDeviceExternalMemoryHostPropertiesEXT<'_>>(
                p_next,
                vk::StructureType::PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT,
            )
        {
            host_ext.min_imported_host_pointer_alignment =
                pd.snapshot.min_imported_host_pointer_alignment.max(4096);
        }
        if let Some(p11) = find_pnext_mut::<vk::PhysicalDeviceVulkan11Properties<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES,
        ) {
            p11.device_uuid = pd.snapshot.device_uuid;
            p11.driver_uuid = driver_uuid;
            p11.device_luid = device_luid;
            p11.device_luid_valid = vk::TRUE;
            p11.device_node_mask = 1;
            p11.subgroup_size = sg_size;
            p11.subgroup_supported_stages = sg_stages;
            p11.subgroup_supported_operations = sg_ops;
            p11.subgroup_quad_operations_in_all_stages = sg_quad_all;
            p11.point_clipping_behavior = vk::PointClippingBehavior::ALL_CLIP_PLANES;
            p11.max_multiview_view_count = 32;
            p11.max_multiview_instance_index = i32::MAX as u32;
            p11.max_per_set_descriptors = 1024;
            p11.max_memory_allocation_size = 4 * 1024 * 1024 * 1024;
        }
        if let Some(p12) = find_pnext_mut::<vk::PhysicalDeviceVulkan12Properties<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES,
        ) {
            p12.driver_id = vk::DriverId::from_raw(pd.snapshot.driver_id);
            write_vk_cstr(&mut p12.driver_name, &pd.snapshot.driver_name);
            write_vk_cstr(&mut p12.driver_info, &pd.snapshot.driver_info);
            p12.conformance_version = vk::ConformanceVersion {
                major: pd.snapshot.conformance_version[0],
                minor: pd.snapshot.conformance_version[1],
                subminor: pd.snapshot.conformance_version[2],
                patch: pd.snapshot.conformance_version[3],
            };
            p12.denorm_behavior_independence = if fc_has {
                vk::ShaderFloatControlsIndependence::from_raw(fc.denorm_behavior_independence)
            } else {
                vk::ShaderFloatControlsIndependence::ALL
            };
            p12.rounding_mode_independence = if fc_has {
                vk::ShaderFloatControlsIndependence::from_raw(fc.rounding_mode_independence)
            } else {
                vk::ShaderFloatControlsIndependence::ALL
            };
            p12.shader_signed_zero_inf_nan_preserve_float16 = fc_bit(0, false);
            p12.shader_signed_zero_inf_nan_preserve_float32 = fc_bit(1, true);
            p12.shader_signed_zero_inf_nan_preserve_float64 = fc_bit(2, true);
            p12.shader_denorm_preserve_float16 = fc_bit(3, false);
            p12.shader_denorm_preserve_float32 = fc_bit(4, true);
            p12.shader_denorm_preserve_float64 = fc_bit(5, true);
            p12.shader_denorm_flush_to_zero_float16 = fc_bit(6, false);
            p12.shader_denorm_flush_to_zero_float32 = fc_bit(7, true);
            p12.shader_denorm_flush_to_zero_float64 = fc_bit(8, false);
            p12.shader_rounding_mode_rte_float16 = fc_bit(9, false);
            p12.shader_rounding_mode_rte_float32 = fc_bit(10, true);
            p12.shader_rounding_mode_rte_float64 = fc_bit(11, true);
            p12.shader_rounding_mode_rtz_float16 = fc_bit(12, false);
            p12.shader_rounding_mode_rtz_float32 = fc_bit(13, true);
            p12.shader_rounding_mode_rtz_float64 = fc_bit(14, true);
            let dil = pd.snapshot.descriptor_indexing_limits;
            let nz = |v: u32, fallback: u32| if v != 0 { v } else { fallback };
            p12.max_update_after_bind_descriptors_in_all_pools = nz(
                dil.max_update_after_bind_descriptors_in_all_pools,
                1_048_576,
            );
            p12.shader_uniform_buffer_array_non_uniform_indexing_native = vk::TRUE;
            p12.shader_sampled_image_array_non_uniform_indexing_native = vk::TRUE;
            p12.shader_storage_buffer_array_non_uniform_indexing_native = vk::TRUE;
            p12.shader_storage_image_array_non_uniform_indexing_native = vk::TRUE;
            p12.shader_input_attachment_array_non_uniform_indexing_native = vk::TRUE;
            p12.robust_buffer_access_update_after_bind = vk::TRUE;
            p12.quad_divergent_implicit_lod = vk::TRUE;
            p12.max_per_stage_descriptor_update_after_bind_samplers = nz(
                dil.max_per_stage_descriptor_update_after_bind_samplers,
                500_000,
            );
            p12.max_per_stage_descriptor_update_after_bind_uniform_buffers = nz(
                dil.max_per_stage_descriptor_update_after_bind_uniform_buffers,
                500_000,
            );
            p12.max_per_stage_descriptor_update_after_bind_storage_buffers = nz(
                dil.max_per_stage_descriptor_update_after_bind_storage_buffers,
                500_000,
            );
            p12.max_per_stage_descriptor_update_after_bind_sampled_images = nz(
                dil.max_per_stage_descriptor_update_after_bind_sampled_images,
                500_000,
            );
            p12.max_per_stage_descriptor_update_after_bind_storage_images = nz(
                dil.max_per_stage_descriptor_update_after_bind_storage_images,
                500_000,
            );
            p12.max_per_stage_descriptor_update_after_bind_input_attachments = nz(
                dil.max_per_stage_descriptor_update_after_bind_input_attachments,
                500_000,
            );
            p12.max_per_stage_update_after_bind_resources =
                nz(dil.max_per_stage_update_after_bind_resources, 1_048_576);
            p12.max_descriptor_set_update_after_bind_samplers =
                nz(dil.max_descriptor_set_update_after_bind_samplers, 500_000);
            p12.max_descriptor_set_update_after_bind_uniform_buffers = nz(
                dil.max_descriptor_set_update_after_bind_uniform_buffers,
                500_000,
            );
            p12.max_descriptor_set_update_after_bind_uniform_buffers_dynamic = nz(
                dil.max_descriptor_set_update_after_bind_uniform_buffers_dynamic,
                15,
            );
            p12.max_descriptor_set_update_after_bind_storage_buffers = nz(
                dil.max_descriptor_set_update_after_bind_storage_buffers,
                500_000,
            );
            p12.max_descriptor_set_update_after_bind_storage_buffers_dynamic = nz(
                dil.max_descriptor_set_update_after_bind_storage_buffers_dynamic,
                16,
            );
            p12.max_descriptor_set_update_after_bind_sampled_images = nz(
                dil.max_descriptor_set_update_after_bind_sampled_images,
                500_000,
            );
            p12.max_descriptor_set_update_after_bind_storage_images = nz(
                dil.max_descriptor_set_update_after_bind_storage_images,
                500_000,
            );
            p12.max_descriptor_set_update_after_bind_input_attachments = nz(
                dil.max_descriptor_set_update_after_bind_input_attachments,
                500_000,
            );
            p12.supported_depth_resolve_modes = vk::ResolveModeFlags::SAMPLE_ZERO
                | vk::ResolveModeFlags::AVERAGE
                | vk::ResolveModeFlags::MIN
                | vk::ResolveModeFlags::MAX;
            p12.supported_stencil_resolve_modes = vk::ResolveModeFlags::SAMPLE_ZERO
                | vk::ResolveModeFlags::MIN
                | vk::ResolveModeFlags::MAX;
            p12.independent_resolve_none = vk::TRUE;
            p12.independent_resolve = vk::TRUE;
            p12.filter_minmax_single_component_formats = vk::TRUE;
            p12.filter_minmax_image_component_mapping = vk::TRUE;
            p12.max_timeline_semaphore_value_difference = i64::MAX as u64;
            p12.framebuffer_integer_color_sample_counts =
                vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4;
        }
        if let Some(p13) = find_pnext_mut::<vk::PhysicalDeviceVulkan13Properties<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES,
        ) {
            p13.min_subgroup_size = sg_min;
            p13.max_subgroup_size = sg_max;
            p13.max_compute_workgroup_subgroups = sg_max_wg;
            p13.required_subgroup_size_stages = sg_req_stages;
            p13.max_inline_uniform_block_size = 256;
            p13.max_per_stage_descriptor_inline_uniform_blocks = 32;
            p13.max_per_stage_descriptor_update_after_bind_inline_uniform_blocks = 32;
            p13.max_descriptor_set_inline_uniform_blocks = 32;
            p13.max_descriptor_set_update_after_bind_inline_uniform_blocks = 32;
            p13.max_inline_uniform_total_size = 3584;
            p13.storage_texel_buffer_offset_alignment_bytes = 16;
            p13.storage_texel_buffer_offset_single_texel_alignment = vk::TRUE;
            p13.uniform_texel_buffer_offset_alignment_bytes = 16;
            p13.uniform_texel_buffer_offset_single_texel_alignment = vk::TRUE;
            p13.max_buffer_size = u32::MAX as u64;
        }
        if let Some(m3) = find_pnext_mut::<vk::PhysicalDeviceMaintenance3Properties<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES,
        ) {
            m3.max_per_set_descriptors = 1024;
            m3.max_memory_allocation_size = 4 * 1024 * 1024 * 1024;
        }
        if let Some(m4) = find_pnext_mut::<vk::PhysicalDeviceMaintenance4Properties<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES,
        ) {
            m4.max_buffer_size = u32::MAX as u64;
        }
        if let Some(mv) = find_pnext_mut::<vk::PhysicalDeviceMultiviewProperties<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_MULTIVIEW_PROPERTIES,
        ) {
            mv.max_multiview_view_count = 32;
            mv.max_multiview_instance_index = i32::MAX as u32;
        }
        if let Some(dsr) = find_pnext_mut::<vk::PhysicalDeviceDepthStencilResolveProperties<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_DEPTH_STENCIL_RESOLVE_PROPERTIES,
        ) {
            dsr.supported_depth_resolve_modes = vk::ResolveModeFlags::SAMPLE_ZERO
                | vk::ResolveModeFlags::AVERAGE
                | vk::ResolveModeFlags::MIN
                | vk::ResolveModeFlags::MAX;
            dsr.supported_stencil_resolve_modes = vk::ResolveModeFlags::SAMPLE_ZERO
                | vk::ResolveModeFlags::MIN
                | vk::ResolveModeFlags::MAX;
            dsr.independent_resolve_none = vk::TRUE;
            dsr.independent_resolve = vk::TRUE;
        }
        if let Some(tl) = find_pnext_mut::<vk::PhysicalDeviceTimelineSemaphoreProperties<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_PROPERTIES,
        ) {
            tl.max_timeline_semaphore_value_difference = i64::MAX as u64;
        }
        if let Some(di) = find_pnext_mut::<vk::PhysicalDeviceDescriptorIndexingProperties<'_>>(
            p_next,
            vk::StructureType::PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES,
        ) {
            let dil = pd.snapshot.descriptor_indexing_limits;
            let nz = |v: u32, fallback: u32| if v != 0 { v } else { fallback };
            di.max_update_after_bind_descriptors_in_all_pools = nz(
                dil.max_update_after_bind_descriptors_in_all_pools,
                1_048_576,
            );
            di.shader_uniform_buffer_array_non_uniform_indexing_native = vk::TRUE;
            di.shader_sampled_image_array_non_uniform_indexing_native = vk::TRUE;
            di.shader_storage_buffer_array_non_uniform_indexing_native = vk::TRUE;
            di.shader_storage_image_array_non_uniform_indexing_native = vk::TRUE;
            di.shader_input_attachment_array_non_uniform_indexing_native = vk::TRUE;
            di.robust_buffer_access_update_after_bind = vk::TRUE;
            di.quad_divergent_implicit_lod = vk::TRUE;
            di.max_per_stage_descriptor_update_after_bind_samplers = nz(
                dil.max_per_stage_descriptor_update_after_bind_samplers,
                500_000,
            );
            di.max_per_stage_descriptor_update_after_bind_uniform_buffers = nz(
                dil.max_per_stage_descriptor_update_after_bind_uniform_buffers,
                500_000,
            );
            di.max_per_stage_descriptor_update_after_bind_storage_buffers = nz(
                dil.max_per_stage_descriptor_update_after_bind_storage_buffers,
                500_000,
            );
            di.max_per_stage_descriptor_update_after_bind_sampled_images = nz(
                dil.max_per_stage_descriptor_update_after_bind_sampled_images,
                500_000,
            );
            di.max_per_stage_descriptor_update_after_bind_storage_images = nz(
                dil.max_per_stage_descriptor_update_after_bind_storage_images,
                500_000,
            );
            di.max_per_stage_descriptor_update_after_bind_input_attachments = nz(
                dil.max_per_stage_descriptor_update_after_bind_input_attachments,
                500_000,
            );
            di.max_per_stage_update_after_bind_resources =
                nz(dil.max_per_stage_update_after_bind_resources, 1_048_576);
            di.max_descriptor_set_update_after_bind_samplers =
                nz(dil.max_descriptor_set_update_after_bind_samplers, 500_000);
            di.max_descriptor_set_update_after_bind_uniform_buffers = nz(
                dil.max_descriptor_set_update_after_bind_uniform_buffers,
                500_000,
            );
            di.max_descriptor_set_update_after_bind_uniform_buffers_dynamic = nz(
                dil.max_descriptor_set_update_after_bind_uniform_buffers_dynamic,
                15,
            );
            di.max_descriptor_set_update_after_bind_storage_buffers = nz(
                dil.max_descriptor_set_update_after_bind_storage_buffers,
                500_000,
            );
            di.max_descriptor_set_update_after_bind_storage_buffers_dynamic = nz(
                dil.max_descriptor_set_update_after_bind_storage_buffers_dynamic,
                16,
            );
            di.max_descriptor_set_update_after_bind_sampled_images = nz(
                dil.max_descriptor_set_update_after_bind_sampled_images,
                500_000,
            );
            di.max_descriptor_set_update_after_bind_storage_images = nz(
                dil.max_descriptor_set_update_after_bind_storage_images,
                500_000,
            );
            di.max_descriptor_set_update_after_bind_input_attachments = nz(
                dil.max_descriptor_set_update_after_bind_input_attachments,
                500_000,
            );
        }
    }
}

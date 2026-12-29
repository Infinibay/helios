//! Probes physical device properties2 chains and builds property snapshots.

use super::super::*;

pub(super) struct ProbedProperties {
    pub id_props: vk::PhysicalDeviceIDProperties<'static>,
    pub subgroup_props: vk::PhysicalDeviceSubgroupProperties<'static>,
    pub driver_props: vk::PhysicalDeviceDriverProperties<'static>,
    pub ext_mem_host_props: vk::PhysicalDeviceExternalMemoryHostPropertiesEXT<'static>,
    pub rob2_props: vk::PhysicalDeviceRobustness2PropertiesEXT<'static>,
    pub as_props: vk::PhysicalDeviceAccelerationStructurePropertiesKHR<'static>,
    pub rt_pipe_props: vk::PhysicalDeviceRayTracingPipelinePropertiesKHR<'static>,
    pub pci_bus_info: Option<(u32, u32, u32, u32)>,
    pub dynamic_primitive_topology_unrestricted: bool,
    pub descriptor_indexing_limits: DescriptorIndexingLimitsSnapshot,
    pub sparse_properties: SparsePropertiesSnapshot,
    pub subgroup_properties: SubgroupPropertiesSnapshot,
    pub float_controls_properties: FloatControlsPropertiesSnapshot,
    pub conservative_rasterization_properties: ConservativeRasterizationPropertiesSnapshot,
    pub fragment_shading_rate_properties: FragmentShadingRatePropertiesSnapshot,
    pub mesh_shader_properties: MeshShaderPropertiesSnapshot,
}

pub(super) fn probe_device_properties(
    entry: &ash::Entry,
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    base_props: &vk::PhysicalDeviceProperties,
    host_extensions: &HashSet<String>,
    supports_1_2: bool,
    supports_1_3: bool,
) -> ProbedProperties {
    let supports_external_memory_host = host_extensions.contains("VK_EXT_external_memory_host");
    let supports_robustness2 = host_extensions.contains("VK_EXT_robustness2");
    let has_conservative_rast = host_extensions.contains("VK_EXT_conservative_rasterization");
    let has_fsr = host_extensions.contains("VK_KHR_fragment_shading_rate");
    let has_mesh_shader = host_extensions.contains("VK_EXT_mesh_shader");
    let has_subgroup_size_ctrl =
        supports_1_3 || host_extensions.contains("VK_EXT_subgroup_size_control");
    let has_float_controls =
        supports_1_2 || host_extensions.contains("VK_KHR_shader_float_controls");
    let has_deferred_host_ops = host_extensions.contains("VK_KHR_deferred_host_operations");
    let has_accel_struct =
        has_deferred_host_ops && host_extensions.contains("VK_KHR_acceleration_structure");
    let has_pipeline_library = host_extensions.contains("VK_KHR_pipeline_library");
    let has_rt_pipeline = has_accel_struct
        && has_pipeline_library
        && host_extensions.contains("VK_KHR_ray_tracing_pipeline");
    let has_pci_bus_info = host_extensions.contains("VK_EXT_pci_bus_info");
    let has_eds3 = host_extensions.contains("VK_EXT_extended_dynamic_state3");

    // Query extended properties2 chain.
    let mut id_props = vk::PhysicalDeviceIDProperties::default();
    let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
    let mut subgroup_size_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut float_ctrl_props = vk::PhysicalDeviceFloatControlsProperties::default();
    let mut driver_props = vk::PhysicalDeviceDriverProperties::default();
    let mut desc_idx_props = vk::PhysicalDeviceDescriptorIndexingProperties::default();
    let mut ext_mem_host_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
    let mut rob2_props = vk::PhysicalDeviceRobustness2PropertiesEXT::default();
    let mut cons_rast_props = vk::PhysicalDeviceConservativeRasterizationPropertiesEXT::default();
    let mut fsr_props = vk::PhysicalDeviceFragmentShadingRatePropertiesKHR::default();
    let mut mesh_props = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
    let mut as_props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
    let mut rt_pipe_props = vk::PhysicalDeviceRayTracingPipelinePropertiesKHR::default();
    let mut pci_bus_props = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
    let mut eds3_props = vk::PhysicalDeviceExtendedDynamicState3PropertiesEXT::default();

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
    if has_subgroup_size_ctrl {
        props2 = props2.push_next(&mut subgroup_size_props);
    }
    if has_float_controls {
        props2 = props2.push_next(&mut float_ctrl_props);
    }
    if supports_external_memory_host {
        props2 = props2.push_next(&mut ext_mem_host_props);
    }
    if supports_robustness2 {
        props2 = props2.push_next(&mut rob2_props);
    }
    if has_conservative_rast {
        props2 = props2.push_next(&mut cons_rast_props);
    }
    if has_fsr {
        props2 = props2.push_next(&mut fsr_props);
    }
    if has_mesh_shader {
        props2 = props2.push_next(&mut mesh_props);
    }
    if has_accel_struct {
        props2 = props2.push_next(&mut as_props);
    }
    if has_rt_pipeline {
        props2 = props2.push_next(&mut rt_pipe_props);
    }
    if has_pci_bus_info {
        props2 = props2.push_next(&mut pci_bus_props);
    }
    if has_eds3 {
        props2 = props2.push_next(&mut eds3_props);
    }
    // SAFETY: All structs in the `p_next` chain live on the stack for the duration of the call.
    unsafe {
        instance.get_physical_device_properties2(pdev, &mut props2);
    }
    let pci_bus_info = if has_pci_bus_info {
        Some((
            pci_bus_props.pci_domain,
            pci_bus_props.pci_bus,
            pci_bus_props.pci_device,
            pci_bus_props.pci_function,
        ))
    } else {
        None
    };
    let dynamic_primitive_topology_unrestricted =
        has_eds3 && eds3_props.dynamic_primitive_topology_unrestricted != 0;

    // Query supported fragment shading rate table once at probe time for Class A zero-RTT guest queries.
    let mut fsr_supported_rates = Vec::new();
    if has_fsr {
        let fsr_inst = ash::khr::fragment_shading_rate::Instance::new(entry, instance);
        let mut count = 0u32;
        // SAFETY: `pdev` belongs to `instance` and `VK_KHR_fragment_shading_rate` is supported.
        let r1 = unsafe {
            (fsr_inst.fp().get_physical_device_fragment_shading_rates_khr)(
                pdev,
                &mut count,
                std::ptr::null_mut(),
            )
        };
        if (r1 == vk::Result::SUCCESS || r1 == vk::Result::INCOMPLETE) && count > 0 {
            let mut raw_rates =
                vec![vk::PhysicalDeviceFragmentShadingRateKHR::default(); count.min(64) as usize];
            let mut cap = raw_rates.len() as u32;
            // SAFETY: `raw_rates` has `cap` initialized structs with valid `sType`.
            let r2 = unsafe {
                (fsr_inst.fp().get_physical_device_fragment_shading_rates_khr)(
                    pdev,
                    &mut cap,
                    raw_rates.as_mut_ptr(),
                )
            };
            if r2 == vk::Result::SUCCESS || r2 == vk::Result::INCOMPLETE {
                for rate in raw_rates.into_iter().take(cap as usize) {
                    fsr_supported_rates.push(FragmentShadingRateEntry {
                        sample_counts: rate.sample_counts.as_raw(),
                        width: rate.fragment_size.width,
                        height: rate.fragment_size.height,
                    });
                }
            }
        }
    }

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

    let sparse_properties = SparsePropertiesSnapshot {
        residency_standard_2d_block_shape: base_props
            .sparse_properties
            .residency_standard2_d_block_shape
            != 0,
        residency_standard_2d_multisample_block_shape: base_props
            .sparse_properties
            .residency_standard2_d_multisample_block_shape
            != 0,
        residency_standard_3d_block_shape: base_props
            .sparse_properties
            .residency_standard3_d_block_shape
            != 0,
        residency_aligned_mip_size: base_props.sparse_properties.residency_aligned_mip_size != 0,
        residency_non_resident_strict: base_props.sparse_properties.residency_non_resident_strict
            != 0,
    };

    let subgroup_properties = SubgroupPropertiesSnapshot {
        subgroup_size: subgroup_props.subgroup_size.max(1),
        supported_stages: subgroup_props.supported_stages.as_raw(),
        supported_operations: subgroup_props.supported_operations.as_raw(),
        quad_operations_in_all_stages: subgroup_props.quad_operations_in_all_stages != 0,
        min_subgroup_size: if has_subgroup_size_ctrl && subgroup_size_props.min_subgroup_size > 0 {
            subgroup_size_props.min_subgroup_size
        } else {
            subgroup_props.subgroup_size.max(1)
        },
        max_subgroup_size: if has_subgroup_size_ctrl && subgroup_size_props.max_subgroup_size > 0 {
            subgroup_size_props.max_subgroup_size
        } else {
            subgroup_props.subgroup_size.max(1)
        },
        max_compute_workgroup_subgroups: if has_subgroup_size_ctrl
            && subgroup_size_props.max_compute_workgroup_subgroups > 0
        {
            subgroup_size_props.max_compute_workgroup_subgroups
        } else {
            32
        },
        required_subgroup_size_stages: if has_subgroup_size_ctrl {
            subgroup_size_props.required_subgroup_size_stages.as_raw()
        } else {
            0
        },
    };

    let mut fc_flags = 0u32;
    if has_float_controls {
        let fc_bits = [
            float_ctrl_props.shader_signed_zero_inf_nan_preserve_float16 != 0,
            float_ctrl_props.shader_signed_zero_inf_nan_preserve_float32 != 0,
            float_ctrl_props.shader_signed_zero_inf_nan_preserve_float64 != 0,
            float_ctrl_props.shader_denorm_preserve_float16 != 0,
            float_ctrl_props.shader_denorm_preserve_float32 != 0,
            float_ctrl_props.shader_denorm_preserve_float64 != 0,
            float_ctrl_props.shader_denorm_flush_to_zero_float16 != 0,
            float_ctrl_props.shader_denorm_flush_to_zero_float32 != 0,
            float_ctrl_props.shader_denorm_flush_to_zero_float64 != 0,
            float_ctrl_props.shader_rounding_mode_rte_float16 != 0,
            float_ctrl_props.shader_rounding_mode_rte_float32 != 0,
            float_ctrl_props.shader_rounding_mode_rte_float64 != 0,
            float_ctrl_props.shader_rounding_mode_rtz_float16 != 0,
            float_ctrl_props.shader_rounding_mode_rtz_float32 != 0,
            float_ctrl_props.shader_rounding_mode_rtz_float64 != 0,
        ];
        for (i, &b) in fc_bits.iter().enumerate() {
            if b {
                fc_flags |= 1u32 << i;
            }
        }
    }
    let float_controls_properties = FloatControlsPropertiesSnapshot {
        denorm_behavior_independence: float_ctrl_props.denorm_behavior_independence.as_raw(),
        rounding_mode_independence: float_ctrl_props.rounding_mode_independence.as_raw(),
        flags: fc_flags,
    };

    let mut cr_flags = 0u32;
    if has_conservative_rast {
        let cr_bits = [
            cons_rast_props.primitive_underestimation != 0,
            cons_rast_props.conservative_point_and_line_rasterization != 0,
            cons_rast_props.degenerate_triangles_rasterized != 0,
            cons_rast_props.degenerate_lines_rasterized != 0,
            cons_rast_props.fully_covered_fragment_shader_input_variable != 0,
            cons_rast_props.conservative_rasterization_post_depth_coverage != 0,
        ];
        for (i, &b) in cr_bits.iter().enumerate() {
            if b {
                cr_flags |= 1u32 << i;
            }
        }
    }
    let conservative_rasterization_properties = ConservativeRasterizationPropertiesSnapshot {
        primitive_overestimation_size: cons_rast_props.primitive_overestimation_size,
        max_extra_primitive_overestimation_size: cons_rast_props
            .max_extra_primitive_overestimation_size,
        extra_primitive_overestimation_size_granularity: cons_rast_props
            .extra_primitive_overestimation_size_granularity,
        flags: cr_flags,
    };

    let mut fsr_flags = 0u32;
    if has_fsr {
        let fsr_bits = [
            fsr_props.primitive_fragment_shading_rate_with_multiple_viewports != 0,
            fsr_props.layered_shading_rate_attachments != 0,
            fsr_props.fragment_shading_rate_non_trivial_combiner_ops != 0,
            fsr_props.fragment_shading_rate_with_shader_depth_stencil_writes != 0,
            fsr_props.fragment_shading_rate_with_sample_mask != 0,
            fsr_props.fragment_shading_rate_with_shader_sample_mask != 0,
            fsr_props.fragment_shading_rate_with_conservative_rasterization != 0,
            fsr_props.fragment_shading_rate_with_fragment_shader_interlock != 0,
            fsr_props.fragment_shading_rate_with_custom_sample_locations != 0,
            fsr_props.fragment_shading_rate_strict_multiply_combiner != 0,
        ];
        for (i, &b) in fsr_bits.iter().enumerate() {
            if b {
                fsr_flags |= 1u32 << i;
            }
        }
    }
    let fragment_shading_rate_properties = FragmentShadingRatePropertiesSnapshot {
        min_attachment_texel_size: [
            fsr_props
                .min_fragment_shading_rate_attachment_texel_size
                .width,
            fsr_props
                .min_fragment_shading_rate_attachment_texel_size
                .height,
        ],
        max_attachment_texel_size: [
            fsr_props
                .max_fragment_shading_rate_attachment_texel_size
                .width,
            fsr_props
                .max_fragment_shading_rate_attachment_texel_size
                .height,
        ],
        max_attachment_texel_size_aspect_ratio: fsr_props
            .max_fragment_shading_rate_attachment_texel_size_aspect_ratio,
        max_fragment_size: [
            fsr_props.max_fragment_size.width,
            fsr_props.max_fragment_size.height,
        ],
        max_fragment_size_aspect_ratio: fsr_props.max_fragment_size_aspect_ratio,
        max_coverage_samples: fsr_props.max_fragment_shading_rate_coverage_samples,
        max_rasterization_samples: fsr_props
            .max_fragment_shading_rate_rasterization_samples
            .as_raw(),
        flags: fsr_flags,
        supported_rates: fsr_supported_rates,
    };

    let mut mesh_pref = 0u8;
    if has_mesh_shader {
        if mesh_props.prefers_local_invocation_vertex_output != 0 {
            mesh_pref |= 1 << 0;
        }
        if mesh_props.prefers_local_invocation_primitive_output != 0 {
            mesh_pref |= 1 << 1;
        }
        if mesh_props.prefers_compact_vertex_output != 0 {
            mesh_pref |= 1 << 2;
        }
        if mesh_props.prefers_compact_primitive_output != 0 {
            mesh_pref |= 1 << 3;
        }
    }
    let mesh_shader_properties = MeshShaderPropertiesSnapshot {
        max_task_work_group_total_count: mesh_props.max_task_work_group_total_count,
        max_task_work_group_count: mesh_props.max_task_work_group_count,
        max_task_work_group_invocations: mesh_props.max_task_work_group_invocations,
        max_task_work_group_size: mesh_props.max_task_work_group_size,
        max_task_payload_size: mesh_props.max_task_payload_size,
        max_task_shared_memory_size: mesh_props.max_task_shared_memory_size,
        max_task_payload_and_shared_memory_size: mesh_props.max_task_payload_and_shared_memory_size,
        max_mesh_work_group_total_count: mesh_props.max_mesh_work_group_total_count,
        max_mesh_work_group_count: mesh_props.max_mesh_work_group_count,
        max_mesh_work_group_invocations: mesh_props.max_mesh_work_group_invocations,
        max_mesh_work_group_size: mesh_props.max_mesh_work_group_size,
        max_mesh_shared_memory_size: mesh_props.max_mesh_shared_memory_size,
        max_mesh_payload_and_shared_memory_size: mesh_props.max_mesh_payload_and_shared_memory_size,
        max_mesh_output_memory_size: mesh_props.max_mesh_output_memory_size,
        max_mesh_payload_and_output_memory_size: mesh_props.max_mesh_payload_and_output_memory_size,
        max_mesh_output_components: mesh_props.max_mesh_output_components,
        max_mesh_output_vertices: mesh_props.max_mesh_output_vertices,
        max_mesh_output_primitives: mesh_props.max_mesh_output_primitives,
        max_mesh_output_layers: mesh_props.max_mesh_output_layers,
        max_mesh_multiview_view_count: mesh_props.max_mesh_multiview_view_count,
        mesh_output_per_vertex_granularity: mesh_props.mesh_output_per_vertex_granularity,
        mesh_output_per_primitive_granularity: mesh_props.mesh_output_per_primitive_granularity,
        max_preferred_task_work_group_invocations: mesh_props
            .max_preferred_task_work_group_invocations,
        max_preferred_mesh_work_group_invocations: mesh_props
            .max_preferred_mesh_work_group_invocations,
        pref_flags: mesh_pref,
    };

    ProbedProperties {
        id_props,
        subgroup_props,
        driver_props,
        ext_mem_host_props,
        rob2_props,
        as_props,
        rt_pipe_props,
        pci_bus_info,
        dynamic_primitive_topology_unrestricted,
        descriptor_indexing_limits,
        sparse_properties,
        subgroup_properties,
        float_controls_properties,
        conservative_rasterization_properties,
        fragment_shading_rate_properties,
        mesh_shader_properties,
    }
}

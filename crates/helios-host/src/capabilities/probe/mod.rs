//! Probes host physical devices, Vulkan 1.1/1.2/1.3 features, extensions, and formats.

mod features;
mod properties;

use super::*;

fn cstr_from_i8_array(arr: &[std::ffi::c_char]) -> String {
    // SAFETY: Vulkan strings are NUL-terminated fixed-size `c_char` buffers.
    unsafe { CStr::from_ptr(arr.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

pub(super) fn probe_physical_device(
    entry: &ash::Entry,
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

    let p = properties::probe_device_properties(
        entry,
        instance,
        pdev,
        &base_props,
        &host_extensions,
        supports_1_2,
        supports_1_3,
    );
    let f = features::probe_device_features(
        instance,
        pdev,
        &host_extensions,
        supports_1_2,
        supports_1_3,
        &p.as_props,
        &p.rt_pipe_props,
    );

    // Sum DEVICE_LOCAL heaps to get host physical VRAM capacity & live free budget
    // (VK_EXT_memory_budget when supported; fallback to total heap capacity on UMA/CPU).
    let (vram_bytes, vram_free_bytes) =
        probe_device_local_vram(instance, pdev, &memory_properties, supports_memory_budget);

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

    let vendor = GpuVendor::from_vendor_id(base_props.vendor_id, base_props.device_type);
    let include_4444 = f.ext_features.format_a4r4g4b4 || f.ext_features.format_a4b4g4r4;
    let format_properties = formats::probe_format_properties(
        instance,
        pdev,
        supports_1_3,
        &host_extensions,
        include_4444,
    );
    let sparse_image_format_properties = formats::probe_sparse_image_format_properties(
        instance,
        pdev,
        &format_properties,
        &f.supported_features10,
    );
    let calibrateable_time_domains =
        formats::probe_calibrateable_time_domains(entry, instance, pdev, &host_extensions);

    HostGpuCapabilities {
        physical_device: pdev,
        gpu_index,
        pci_bus_info: p.pci_bus_info,
        dynamic_primitive_topology_unrestricted: p.dynamic_primitive_topology_unrestricted,
        vendor,
        api_version: base_props.api_version,
        driver_version: base_props.driver_version,
        vendor_id: base_props.vendor_id,
        device_id: base_props.device_id,
        device_type: base_props.device_type,
        device_name: cstr_from_i8_array(&base_props.device_name),
        pipeline_cache_uuid: base_props.pipeline_cache_uuid,
        device_uuid: p.id_props.device_uuid,
        driver_uuid: p.id_props.driver_uuid,
        driver_id: if supports_1_2 {
            p.driver_props.driver_id.as_raw()
        } else {
            0
        },
        driver_name: if supports_1_2 {
            cstr_from_i8_array(&p.driver_props.driver_name)
        } else {
            String::new()
        },
        driver_info: if supports_1_2 {
            cstr_from_i8_array(&p.driver_props.driver_info)
        } else {
            String::new()
        },
        conformance_version: if supports_1_2 {
            let cv = p.driver_props.conformance_version;
            [cv.major, cv.minor, cv.subminor, cv.patch]
        } else {
            [0; 4]
        },
        subgroup_size: p.subgroup_props.subgroup_size.max(1),
        timestamp_period: base_props.limits.timestamp_period,
        max_memory_allocation_count: base_props.limits.max_memory_allocation_count,
        min_memory_map_alignment: base_props.limits.min_memory_map_alignment as u64,
        min_uniform_buffer_offset_alignment: base_props.limits.min_uniform_buffer_offset_alignment,
        min_storage_buffer_offset_alignment: base_props.limits.min_storage_buffer_offset_alignment,
        device_local_vram_bytes: vram_bytes,
        device_local_vram_free_bytes: vram_free_bytes,
        supports_external_memory_host,
        min_imported_host_pointer_alignment: if supports_external_memory_host {
            p.ext_mem_host_props
                .min_imported_host_pointer_alignment
                .max(4096)
        } else {
            4096
        },
        supports_robustness2,
        robust_buffer_access2: f.robust_buffer_access2,
        robust_image_access2: f.robust_image_access2,
        null_descriptor: f.null_descriptor,
        robust_ubo_access_size_alignment: if supports_robustness2 {
            p.rob2_props
                .robust_uniform_buffer_access_size_alignment
                .max(1)
        } else {
            1
        },
        robust_ssbo_access_size_alignment: if supports_robustness2 {
            p.rob2_props
                .robust_storage_buffer_access_size_alignment
                .max(1)
        } else {
            1
        },
        supports_memory_budget,
        supports_device_fault,
        supports_timeline_semaphore: f.supports_timeline_semaphore,
        supports_dynamic_rendering: f.supports_dynamic_rendering,
        supports_synchronization2: f.supports_synchronization2,
        supports_bda: f.supports_bda,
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
        supports_color_write_enable_feature: f.supports_color_write_enable_feature,
        supports_maintenance5,
        supports_custom_border_color,
        supports_custom_border_color_feature: f.supports_custom_border_color_feature,
        supports_custom_border_color_without_format: f.supports_custom_border_color_without_format,
        supports_index_type_uint8_feature: f.supports_index_type_uint8_feature,
        supports_depth_clip_control_feature: f.supports_depth_clip_control_feature,
        supports_depth_clamp_zero_one_feature: f.supports_depth_clamp_zero_one_feature,
        supports_non_seamless_cube_map_feature: f.supports_non_seamless_cube_map_feature,
        supports_dynamic_rendering_unused_attachments_feature: f
            .supports_dynamic_rendering_unused_attachments_feature,
        supports_attachment_feedback_loop_layout_feature: f
            .supports_attachment_feedback_loop_layout_feature,
        supports_image_2d_view_of_3d_feature: f.supports_image_2d_view_of_3d_feature,
        supports_image_view_min_lod_feature: f.supports_image_view_min_lod_feature,
        supports_border_color_swizzle_feature: f.supports_border_color_swizzle_feature,
        supports_border_color_swizzle_from_image: f.supports_border_color_swizzle_from_image,
        supports_maintenance6_feature: f.supports_maintenance6_feature,
        supports_dynamic_rendering_local_read_feature: f
            .supports_dynamic_rendering_local_read_feature,
        supports_primitive_topology_list_restart_feature: f
            .supports_primitive_topology_list_restart_feature,
        supports_4444_formats_a4r4g4b4: f.supports_4444_formats_a4r4g4b4,
        supports_4444_formats_a4b4g4r4: f.supports_4444_formats_a4b4g4r4,
        supports_transform_feedback: f.supports_transform_feedback,
        supports_geometry_streams: f.supports_geometry_streams,
        supports_mutable_descriptor_type_feature: f.supports_mutable_descriptor_type_feature,
        supports_device_fault_feature: f.supports_device_fault_feature,
        ext_features: f.ext_features,
        descriptor_indexing_limits: p.descriptor_indexing_limits,
        sparse_properties: p.sparse_properties,
        subgroup_properties: p.subgroup_properties,
        float_controls_properties: p.float_controls_properties,
        conservative_rasterization_properties: p.conservative_rasterization_properties,
        fragment_shading_rate_properties: p.fragment_shading_rate_properties,
        mesh_shader_properties: p.mesh_shader_properties,
        ray_tracing: f.ray_tracing,
        supported_features10: f.supported_features10,
        supported_features11: f.supported_features11,
        supported_features12: f.supported_features12,
        supported_features13: f.supported_features13,
        host_extensions,
        host_extension_versions,
        memory_properties,
        queue_families,
        raw_limits_bytes,
        format_properties,
        sparse_image_format_properties,
        calibrateable_time_domains,
    }
}

/// Queries total and currently free device-local VRAM bytes via `VK_EXT_memory_budget`
/// (multi-vendor; falls back to total heap capacity when `VK_EXT_memory_budget` is unavailable).
pub(super) fn probe_device_local_vram(
    instance: &ash::Instance,
    pdev: vk::PhysicalDevice,
    memory_properties: &vk::PhysicalDeviceMemoryProperties,
    supports_memory_budget: bool,
) -> (u64, u64) {
    let heap_count =
        (memory_properties.memory_heap_count as usize).min(memory_properties.memory_heaps.len());
    let mut total_dev_local = 0u64;
    let mut max_heap = 0u64;
    let mut max_heap_idx = 0usize;
    for (idx, h) in memory_properties.memory_heaps[..heap_count]
        .iter()
        .enumerate()
    {
        if h.size > max_heap {
            max_heap = h.size;
            max_heap_idx = idx;
        }
        if h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            total_dev_local = total_dev_local.saturating_add(h.size);
        }
    }
    let has_dev_local = total_dev_local > 0;
    let total_bytes = if has_dev_local {
        total_dev_local
    } else {
        max_heap.max(512 * 1024 * 1024)
    };

    if !supports_memory_budget {
        return (total_bytes, total_bytes);
    }

    let mut budget_props = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut mem_props2 =
        vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget_props);
    // SAFETY: `pdev` belongs to `instance` and `VK_EXT_memory_budget` is supported.
    unsafe {
        instance.get_physical_device_memory_properties2(pdev, &mut mem_props2);
    }
    let mut budget_sum = 0u64;
    let mut free_sum = 0u64;
    for (idx, h) in memory_properties.memory_heaps[..heap_count]
        .iter()
        .enumerate()
    {
        let include = if has_dev_local {
            h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        } else {
            idx == max_heap_idx
        };
        if include {
            let b = budget_props.heap_budget[idx];
            let u = budget_props.heap_usage[idx];
            budget_sum = budget_sum.saturating_add(b);
            free_sum = free_sum.saturating_add(b.saturating_sub(u));
        }
    }
    let free_bytes = if budget_sum > 0 {
        free_sum.min(total_bytes)
    } else {
        total_bytes
    };
    (total_bytes, free_bytes)
}

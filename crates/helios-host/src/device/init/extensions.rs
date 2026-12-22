//! Host logical device extension selection and ash extension table loading.

use super::super::*;
use super::features::DeviceFeatureFlags;

pub(super) fn collect_enabled_extensions(
    caps: &HostGpuCapabilities,
    bda_active: bool,
    requested_extensions: &[String],
) -> HashSet<String> {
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
        "VK_EXT_conservative_rasterization",
        "VK_EXT_fragment_shader_interlock",
        "VK_KHR_workgroup_memory_explicit_layout",
        "VK_EXT_shader_image_atomic_int64",
        "VK_KHR_compute_shader_derivatives",
        "VK_KHR_shader_subgroup_uniform_control_flow",
        "VK_KHR_shader_maximal_reconvergence",
        "VK_KHR_shader_quad_control",
        "VK_KHR_shader_subgroup_rotate",
        "VK_KHR_shader_clock",
        "VK_EXT_shader_atomic_float",
        "VK_EXT_conditional_rendering",
        "VK_KHR_calibrated_timestamps",
        "VK_KHR_fragment_shading_rate",
        "VK_EXT_mesh_shader",
        "VK_EXT_shader_subgroup_ballot",
        "VK_EXT_shader_subgroup_vote",
    ] {
        if caps.host_extensions.contains(ext) {
            enabled_ext_set.insert(ext.to_owned());
        }
    }
    if !enabled_ext_set.contains("VK_KHR_calibrated_timestamps")
        && caps
            .host_extensions
            .contains("VK_EXT_calibrated_timestamps")
    {
        enabled_ext_set.insert("VK_EXT_calibrated_timestamps".to_owned());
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
    // Enable host Ray Tracing extensions whenever BDA is active and the GPU supports them.
    if bda_active {
        let rt = &caps.ray_tracing;
        if rt.supports_deferred_host_operations {
            enabled_ext_set.insert("VK_KHR_deferred_host_operations".to_owned());
        }
        if rt.supports_acceleration_structure {
            enabled_ext_set.insert("VK_KHR_acceleration_structure".to_owned());
        }
        if rt.supports_ray_query {
            enabled_ext_set.insert("VK_KHR_ray_query".to_owned());
        }
        if rt.supports_pipeline_library {
            enabled_ext_set.insert("VK_KHR_pipeline_library".to_owned());
        }
        if rt.supports_ray_tracing_pipeline {
            enabled_ext_set.insert("VK_KHR_ray_tracing_pipeline".to_owned());
        }
        if rt.supports_ray_tracing_maintenance1 {
            enabled_ext_set.insert("VK_KHR_ray_tracing_maintenance1".to_owned());
        }
        if rt.supports_ray_tracing_position_fetch {
            enabled_ext_set.insert("VK_KHR_ray_tracing_position_fetch".to_owned());
        }
        if rt.supports_pipeline_library_group_handles {
            enabled_ext_set.insert("VK_EXT_pipeline_library_group_handles".to_owned());
        }
    }
    for req_ext in requested_extensions {
        // WSI swapchain extensions are emulated guest-side via ReadbackShm/DMA-BUF and
        // require `VK_KHR_surface` on the host VkInstance, which headless host omits.
        if req_ext == "VK_KHR_swapchain" || req_ext == "VK_KHR_swapchain_mutable_format" {
            continue;
        }
        if (req_ext == "VK_KHR_buffer_device_address"
            || req_ext == "VK_KHR_acceleration_structure"
            || req_ext == "VK_KHR_ray_query"
            || req_ext == "VK_KHR_ray_tracing_pipeline"
            || req_ext == "VK_KHR_ray_tracing_maintenance1"
            || req_ext == "VK_KHR_ray_tracing_position_fetch"
            || req_ext == "VK_EXT_pipeline_library_group_handles")
            && !bda_active
        {
            continue;
        }
        if guest_allow.contains(req_ext.as_str()) && caps.host_extensions.contains(req_ext) {
            enabled_ext_set.insert(req_ext.clone());
        }
    }
    enabled_ext_set
}

pub(super) struct LoadedDeviceExtensions {
    pub push_descriptor_ext: Option<ash::khr::push_descriptor::Device>,
    pub eds2_ext: Option<ash::ext::extended_dynamic_state2::Device>,
    pub eds3_ext: Option<ash::ext::extended_dynamic_state3::Device>,
    pub color_write_enable_ext: Option<ash::ext::color_write_enable::Device>,
    pub maintenance5_ext: Option<ash::khr::maintenance5::Device>,
    pub transform_feedback_ext: Option<ash::ext::transform_feedback::Device>,
    pub line_rasterization_ext: Option<LineRasterizationDevice>,
    pub device_fault_ext: Option<ash::ext::device_fault::Device>,
    pub conditional_rendering_ext: Option<ash::ext::conditional_rendering::Device>,
    pub fragment_shading_rate_ext: Option<ash::khr::fragment_shading_rate::Device>,
    pub mesh_shader_ext: Option<ash::ext::mesh_shader::Device>,
    pub calibrated_timestamps_ext: Option<CalibratedTimestampsDevice>,
    pub dynamic_rendering_local_read_ext: Option<ash::khr::dynamic_rendering_local_read::Device>,
    pub acceleration_structure_ext: Option<ash::khr::acceleration_structure::Device>,
    pub ray_tracing_pipeline_ext: Option<ash::khr::ray_tracing_pipeline::Device>,
    pub ray_tracing_maintenance1_ext: Option<ash::khr::ray_tracing_maintenance1::Device>,
}

pub(super) fn load_device_extensions(
    instance: &ash::Instance,
    device: &ash::Device,
    enabled_ext_set: &HashSet<String>,
    flags: &DeviceFeatureFlags,
) -> LoadedDeviceExtensions {
    let eds2_active = flags.eds2_active;
    let eds3_active = flags.eds3_active;
    let color_write_enable_active = flags.color_write_enable_active;
    let m5_active = flags.m5_active;
    let tf_active = flags.tf_active;
    let line_rast_active = flags.line_rast_active;
    let device_fault_active = flags.device_fault_active;
    let cond_render_active = flags.cond_render_active;
    let fsr_active = flags.fsr_active;
    let mesh_active = flags.mesh_active;
    let drlr_active = flags.drlr_active;
    let as_active = flags.as_active;
    let rt_pipe_active = flags.rt_pipe_active;
    let rt_maint1_active = flags.rt_maint1_active;
    let push_descriptor_ext = enabled_ext_set
        .contains("VK_KHR_push_descriptor")
        .then(|| ash::khr::push_descriptor::Device::new(instance, device));
    let eds2_ext =
        eds2_active.then(|| ash::ext::extended_dynamic_state2::Device::new(instance, device));
    let eds3_ext =
        eds3_active.then(|| ash::ext::extended_dynamic_state3::Device::new(instance, device));
    let color_write_enable_ext = color_write_enable_active
        .then(|| ash::ext::color_write_enable::Device::new(instance, device));
    let maintenance5_ext = m5_active.then(|| ash::khr::maintenance5::Device::new(instance, device));
    let transform_feedback_ext =
        tf_active.then(|| ash::ext::transform_feedback::Device::new(instance, device));
    let line_rasterization_ext = if line_rast_active {
        if enabled_ext_set.contains("VK_KHR_line_rasterization") {
            Some(LineRasterizationDevice::Khr(
                ash::khr::line_rasterization::Device::new(instance, device),
            ))
        } else if enabled_ext_set.contains("VK_EXT_line_rasterization") {
            Some(LineRasterizationDevice::Ext(
                ash::ext::line_rasterization::Device::new(instance, device),
            ))
        } else {
            None
        }
    } else {
        None
    };
    let device_fault_ext =
        device_fault_active.then(|| ash::ext::device_fault::Device::new(instance, device));
    let conditional_rendering_ext =
        cond_render_active.then(|| ash::ext::conditional_rendering::Device::new(instance, device));
    let fragment_shading_rate_ext =
        fsr_active.then(|| ash::khr::fragment_shading_rate::Device::new(instance, device));
    let mesh_shader_ext = mesh_active.then(|| ash::ext::mesh_shader::Device::new(instance, device));
    let calibrated_timestamps_ext = if enabled_ext_set.contains("VK_KHR_calibrated_timestamps") {
        Some(CalibratedTimestampsDevice::Khr(
            ash::khr::calibrated_timestamps::Device::new(instance, device),
        ))
    } else if enabled_ext_set.contains("VK_EXT_calibrated_timestamps") {
        Some(CalibratedTimestampsDevice::Ext(
            ash::ext::calibrated_timestamps::Device::new(instance, device),
        ))
    } else {
        None
    };
    let dynamic_rendering_local_read_ext =
        drlr_active.then(|| ash::khr::dynamic_rendering_local_read::Device::new(instance, device));
    let acceleration_structure_ext =
        as_active.then(|| ash::khr::acceleration_structure::Device::new(instance, device));
    let ray_tracing_pipeline_ext =
        rt_pipe_active.then(|| ash::khr::ray_tracing_pipeline::Device::new(instance, device));
    let ray_tracing_maintenance1_ext =
        rt_maint1_active.then(|| ash::khr::ray_tracing_maintenance1::Device::new(instance, device));
    LoadedDeviceExtensions {
        push_descriptor_ext,
        eds2_ext,
        eds3_ext,
        color_write_enable_ext,
        maintenance5_ext,
        transform_feedback_ext,
        line_rasterization_ext,
        device_fault_ext,
        conditional_rendering_ext,
        fragment_shading_rate_ext,
        mesh_shader_ext,
        calibrated_timestamps_ext,
        dynamic_rendering_local_read_ext,
        acceleration_structure_ext,
        ray_tracing_pipeline_ext,
        ray_tracing_maintenance1_ext,
    }
}

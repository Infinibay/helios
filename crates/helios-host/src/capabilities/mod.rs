//! Multi-vendor host Vulkan 1.3 instance and `HostGpuCapabilities` probe (Specs 03 & 05).
//!
//! Works uniformly across NVIDIA (`0x10DE`), AMD (`0x1002`), Intel (`0x8086`), and CPU
//! (`llvmpipe`) physical devices with zero NVIDIA-only assumptions in core logic.

use ash::vk;
use helios_proto::vulkan::{
    eds3_bit, f10_bit, f11_bit, f12_bit, f13_bit, ConservativeRasterizationPropertiesSnapshot,
    DescriptorIndexingLimitsSnapshot, ExtensionSnapshot, FloatControlsPropertiesSnapshot,
    FormatPropertiesEntry, FragmentShadingRateEntry, FragmentShadingRatePropertiesSnapshot,
    HostExtensionFeaturesSnapshot, MemoryHeapSnapshot, MemoryTypeSnapshot,
    MeshShaderPropertiesSnapshot, PhysicalDeviceSnapshot, QueueFamilySnapshot, RayTracingSnapshot,
    SparseImageFormatEntry, SparseImageFormatPropsDesc, SparsePropertiesSnapshot,
    SubgroupPropertiesSnapshot,
};
use std::collections::HashSet;
use std::ffi::{CStr, CString};

mod formats;
mod probe;
mod snapshot;

/// Isolation mode for `helios-host` VM execution (Specs 03 §3.1 & 05 §1.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SandboxMode {
    /// All VMs share the `helios-host` process (BDA forbidden for untrusted multi-tenant VMs).
    InProcess,
    /// Dedicated worker process per VM (`PR_SET_NO_NEW_PRIVS`, isolated DRM FD / PPGTT).
    ProcessPerVm,
}

impl SandboxMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "in-process" | "in_process" => Ok(Self::InProcess),
            "process-per-vm" | "process_per_vm" => Ok(Self::ProcessPerVm),
            other => Err(format!(
                "invalid sandbox mode '{other}' (expected 'in-process' or 'process-per-vm')"
            )),
        }
    }
}

/// Vendor classification derived from PCI vendor ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Cpu,
    Other(u32),
}

impl GpuVendor {
    pub fn from_vendor_id(vendor_id: u32, device_type: vk::PhysicalDeviceType) -> Self {
        if device_type == vk::PhysicalDeviceType::CPU {
            return Self::Cpu;
        }
        match vendor_id {
            0x10DE => Self::Nvidia,
            0x1002 => Self::Amd,
            0x8086 => Self::Intel,
            other => Self::Other(other),
        }
    }
}

/// Canonical device extension allowlist exposed to guests when also supported by the host GPU
/// (Spec 03 §3.1–§3.2). External-memory FD extensions are strictly host-internal.
pub const GUEST_ALLOWED_DEVICE_EXTENSIONS: &[&str] = &[
    "VK_KHR_swapchain",
    "VK_KHR_swapchain_mutable_format",
    "VK_KHR_dynamic_rendering",
    "VK_KHR_synchronization2",
    "VK_KHR_timeline_semaphore",
    "VK_KHR_external_semaphore",
    "VK_KHR_external_memory",
    "VK_KHR_external_fence",
    "VK_KHR_sampler_ycbcr_conversion",
    "VK_KHR_load_store_op_none",
    "VK_EXT_load_store_op_none",
    "VK_KHR_index_type_uint8",
    "VK_EXT_index_type_uint8",
    "VK_KHR_line_rasterization",
    "VK_KHR_vertex_attribute_divisor",
    "VK_KHR_maintenance5",
    "VK_KHR_maintenance6",
    "VK_KHR_map_memory2",
    "VK_KHR_dynamic_rendering_local_read",
    "VK_KHR_robustness2",
    "VK_KHR_zero_initialize_workgroup_memory",
    "VK_KHR_shader_integer_dot_product",
    "VK_KHR_format_feature_flags2",
    "VK_KHR_shader_subgroup_extended_types",
    "VK_KHR_shader_terminate_invocation",
    "VK_KHR_shader_non_semantic_info",
    "VK_KHR_vulkan_memory_model",
    "VK_KHR_shader_atomic_int64",
    "VK_KHR_depth_clamp_zero_one",
    "VK_EXT_depth_clamp_zero_one",
    "VK_EXT_depth_clip_control",
    "VK_EXT_non_seamless_cube_map",
    "VK_EXT_4444_formats",
    "VK_EXT_image_robustness",
    "VK_EXT_image_2d_view_of_3d",
    "VK_EXT_image_view_min_lod",
    "VK_EXT_border_color_swizzle",
    "VK_EXT_dynamic_rendering_unused_attachments",
    "VK_EXT_attachment_feedback_loop_layout",
    "VK_EXT_primitive_topology_list_restart",
    "VK_EXT_transform_feedback",
    "VK_EXT_shader_stencil_export",
    "VK_EXT_shader_viewport_index_layer",
    "VK_EXT_sampler_filter_minmax",
    "VK_EXT_texel_buffer_alignment",
    "VK_EXT_separate_stencil_usage",
    "VK_EXT_depth_range_unrestricted",
    "VK_EXT_post_depth_coverage",
    "VK_EXT_pipeline_creation_feedback",
    "VK_EXT_private_data",
    "VK_EXT_descriptor_indexing",
    "VK_EXT_mutable_descriptor_type",
    "VK_VALVE_mutable_descriptor_type",
    "VK_KHR_buffer_device_address",
    "VK_EXT_extended_dynamic_state",
    "VK_EXT_extended_dynamic_state2",
    "VK_EXT_extended_dynamic_state3",
    "VK_KHR_push_descriptor",
    "VK_EXT_robustness2",
    "VK_KHR_shader_draw_parameters",
    "VK_EXT_memory_budget",
    "VK_KHR_maintenance1",
    "VK_KHR_maintenance2",
    "VK_KHR_maintenance3",
    "VK_KHR_maintenance4",
    "VK_KHR_scalar_block_layout",
    "VK_KHR_uniform_buffer_standard_layout",
    "VK_KHR_shader_float16_int8",
    "VK_KHR_8bit_storage",
    "VK_KHR_16bit_storage",
    "VK_KHR_storage_buffer_storage_class",
    "VK_KHR_separate_depth_stencil_layouts",
    "VK_KHR_depth_stencil_resolve",
    "VK_KHR_create_renderpass2",
    "VK_KHR_copy_commands2",
    "VK_KHR_spirv_1_4",
    "VK_KHR_shader_float_controls",
    "VK_KHR_get_memory_requirements2",
    "VK_KHR_bind_memory2",
    "VK_KHR_dedicated_allocation",
    "VK_KHR_descriptor_update_template",
    "VK_KHR_image_format_list",
    "VK_KHR_sampler_mirror_clamp_to_edge",
    "VK_KHR_variable_pointers",
    "VK_KHR_multiview",
    "VK_KHR_relaxed_block_layout",
    "VK_KHR_driver_properties",
    "VK_KHR_draw_indirect_count",
    "VK_EXT_host_query_reset",
    "VK_EXT_subgroup_size_control",
    "VK_EXT_inline_uniform_block",
    "VK_EXT_pipeline_creation_cache_control",
    "VK_EXT_shader_demote_to_helper_invocation",
    "VK_EXT_vertex_attribute_divisor",
    "VK_EXT_line_rasterization",
    "VK_EXT_provoking_vertex",
    "VK_EXT_depth_clip_enable",
    "VK_EXT_color_write_enable",
    "VK_EXT_custom_border_color",
    "VK_EXT_conservative_rasterization",
    "VK_KHR_fragment_shader_barycentric",
    // Wave 1: SM 6.6, FL 12_0/12_1, VRS, Mesh Shaders, Conditional Rendering, Calibrated Timestamps, Subgroup Ballot/Vote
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
    "VK_EXT_calibrated_timestamps",
    "VK_KHR_fragment_shading_rate",
    "VK_EXT_mesh_shader",
    "VK_EXT_shader_subgroup_ballot",
    "VK_EXT_shader_subgroup_vote",
    // Ray Tracing (DX12 Ultimate / Vulkan RT: Solar Bay, Speed Way, Port Royal)
    "VK_KHR_deferred_host_operations",
    "VK_KHR_acceleration_structure",
    "VK_KHR_ray_query",
    "VK_KHR_pipeline_library",
    "VK_KHR_ray_tracing_pipeline",
    "VK_KHR_ray_tracing_maintenance1",
    "VK_KHR_ray_tracing_position_fetch",
    "VK_EXT_pipeline_library_group_handles",
    "VK_KHR_present_id",
    "VK_KHR_present_wait",
    "VK_GOOGLE_display_timing",
];

/// Queried host Vulkan 1.1 feature support flags (plain POD, no lifetime pointers).
#[derive(Clone, Copy, Debug, Default)]
pub struct SupportedVulkan11Features {
    pub shader_draw_parameters: bool,
    pub multiview: bool,
    pub multiview_geometry_shader: bool,
    pub multiview_tessellation_shader: bool,
    pub storage_buffer16_bit_access: bool,
    pub uniform_and_storage_buffer16_bit_access: bool,
    pub storage_push_constant16: bool,
    pub variable_pointers: bool,
    pub variable_pointers_storage_buffer: bool,
    pub sampler_ycbcr_conversion: bool,
}

/// Queried host Vulkan 1.2 feature support flags (plain POD, no lifetime pointers).
#[derive(Clone, Copy, Debug, Default)]
pub struct SupportedVulkan12Features {
    pub timeline_semaphore: bool,
    pub buffer_device_address: bool,
    pub buffer_device_address_capture_replay: bool,
    pub descriptor_indexing: bool,
    pub shader_input_attachment_array_dynamic_indexing: bool,
    pub shader_uniform_texel_buffer_array_dynamic_indexing: bool,
    pub shader_storage_texel_buffer_array_dynamic_indexing: bool,
    pub shader_uniform_buffer_array_non_uniform_indexing: bool,
    pub shader_sampled_image_array_non_uniform_indexing: bool,
    pub shader_storage_buffer_array_non_uniform_indexing: bool,
    pub shader_storage_image_array_non_uniform_indexing: bool,
    pub shader_input_attachment_array_non_uniform_indexing: bool,
    pub shader_uniform_texel_buffer_array_non_uniform_indexing: bool,
    pub shader_storage_texel_buffer_array_non_uniform_indexing: bool,
    pub descriptor_binding_uniform_buffer_update_after_bind: bool,
    pub descriptor_binding_sampled_image_update_after_bind: bool,
    pub descriptor_binding_storage_image_update_after_bind: bool,
    pub descriptor_binding_storage_buffer_update_after_bind: bool,
    pub descriptor_binding_uniform_texel_buffer_update_after_bind: bool,
    pub descriptor_binding_storage_texel_buffer_update_after_bind: bool,
    pub descriptor_binding_partially_bound: bool,
    pub descriptor_binding_update_unused_while_pending: bool,
    pub descriptor_binding_variable_descriptor_count: bool,
    pub runtime_descriptor_array: bool,
    pub scalar_block_layout: bool,
    pub uniform_buffer_standard_layout: bool,
    pub host_query_reset: bool,
    pub draw_indirect_count: bool,
    pub separate_depth_stencil_layouts: bool,
    pub imageless_framebuffer: bool,
    pub sampler_mirror_clamp_to_edge: bool,
    pub shader_float16: bool,
    pub shader_int8: bool,
    pub storage_buffer_8bit_access: bool,
    pub uniform_and_storage_buffer_8bit_access: bool,
    pub storage_push_constant_8: bool,
    pub vulkan_memory_model: bool,
    pub vulkan_memory_model_device_scope: bool,
    pub shader_buffer_int64_atomics: bool,
    pub shader_shared_int64_atomics: bool,
    pub shader_output_viewport_index: bool,
    pub shader_output_layer: bool,
    pub sampler_filter_minmax: bool,
    pub shader_subgroup_extended_types: bool,
    pub subgroup_broadcast_dynamic_id: bool,
}

/// Queried host Vulkan 1.3 feature support flags (plain POD, no lifetime pointers).
#[derive(Clone, Copy, Debug, Default)]
pub struct SupportedVulkan13Features {
    pub dynamic_rendering: bool,
    pub synchronization2: bool,
    pub maintenance4: bool,
    pub inline_uniform_block: bool,
    pub descriptor_binding_inline_uniform_block_update_after_bind: bool,
    pub pipeline_creation_cache_control: bool,
    pub subgroup_size_control: bool,
    pub compute_full_subgroups: bool,
    pub shader_demote_to_helper_invocation: bool,
    pub shader_terminate_invocation: bool,
    pub shader_zero_initialize_workgroup_memory: bool,
    pub shader_integer_dot_product: bool,
    pub robust_image_access: bool,
    pub private_data: bool,
}

/// Runtime-probed physical GPU capabilities (multi-vendor, zero hardcoded assumptions).
#[derive(Clone, Debug)]
pub struct HostGpuCapabilities {
    pub physical_device: vk::PhysicalDevice,
    pub gpu_index: u32,
    /// PCI bus address `(domain, bus, device, function)` from `VK_EXT_pci_bus_info`, when exposed.
    pub pci_bus_info: Option<(u32, u32, u32, u32)>,
    /// Probed `VkPhysicalDeviceExtendedDynamicState3PropertiesEXT::dynamicPrimitiveTopologyUnrestricted`.
    pub dynamic_primitive_topology_unrestricted: bool,
    pub vendor: GpuVendor,
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: vk::PhysicalDeviceType,
    pub device_name: String,
    pub pipeline_cache_uuid: [u8; 16],
    pub device_uuid: [u8; 16],
    pub driver_uuid: [u8; 16],
    pub driver_id: i32,
    pub driver_name: String,
    pub driver_info: String,
    pub conformance_version: [u8; 4],
    pub subgroup_size: u32,
    pub timestamp_period: f32,
    pub max_memory_allocation_count: u32,
    pub min_memory_map_alignment: u64,
    pub min_uniform_buffer_offset_alignment: u64,
    pub min_storage_buffer_offset_alignment: u64,
    pub device_local_vram_bytes: u64,
    /// Live free device-local VRAM bytes queried via `VK_EXT_memory_budget` at probe time
    /// (falls back to `device_local_vram_bytes` when `VK_EXT_memory_budget` is unavailable).
    pub device_local_vram_free_bytes: u64,

    // Probed extensions & features
    pub supports_external_memory_host: bool,
    pub min_imported_host_pointer_alignment: u64,
    pub supports_robustness2: bool,
    pub robust_buffer_access2: bool,
    pub robust_image_access2: bool,
    pub null_descriptor: bool,
    pub robust_ubo_access_size_alignment: u64,
    pub robust_ssbo_access_size_alignment: u64,
    pub supports_memory_budget: bool,
    pub supports_device_fault: bool,
    pub supports_timeline_semaphore: bool,
    pub supports_dynamic_rendering: bool,
    pub supports_synchronization2: bool,
    pub supports_bda: bool,
    pub supports_video_encode_queue: bool,
    pub supports_drm_format_modifier: bool,
    pub supports_external_memory_dma_buf: bool,
    pub supports_external_memory_fd: bool,
    pub supports_external_semaphore_fd: bool,
    pub supports_swapchain: bool,
    pub supports_push_descriptor: bool,
    pub supports_extended_dynamic_state: bool,
    pub supports_extended_dynamic_state2: bool,
    pub supports_extended_dynamic_state3: bool,
    pub supports_color_write_enable: bool,
    pub supports_color_write_enable_feature: bool,
    pub supports_maintenance5: bool,
    pub supports_custom_border_color: bool,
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
    pub ext_features: HostExtensionFeaturesSnapshot,
    pub descriptor_indexing_limits: DescriptorIndexingLimitsSnapshot,
    pub sparse_properties: SparsePropertiesSnapshot,
    pub subgroup_properties: SubgroupPropertiesSnapshot,
    pub float_controls_properties: FloatControlsPropertiesSnapshot,
    pub conservative_rasterization_properties: ConservativeRasterizationPropertiesSnapshot,
    pub fragment_shading_rate_properties: FragmentShadingRatePropertiesSnapshot,
    pub mesh_shader_properties: MeshShaderPropertiesSnapshot,
    pub ray_tracing: RayTracingSnapshot,
    pub supported_features10: vk::PhysicalDeviceFeatures,
    pub supported_features11: SupportedVulkan11Features,
    pub supported_features12: SupportedVulkan12Features,
    pub supported_features13: SupportedVulkan13Features,

    pub host_extensions: HashSet<String>,
    pub host_extension_versions: Vec<(String, u32)>,
    pub memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub queue_families: Vec<vk::QueueFamilyProperties>,
    pub raw_limits_bytes: Vec<u8>,
    pub format_properties: Vec<FormatPropertiesEntry>,
    pub sparse_image_format_properties: Vec<SparseImageFormatEntry>,
    pub calibrateable_time_domains: Vec<i32>,
}

/// Shared host Vulkan 1.3 instance owning the loaded `ash::Entry`, `ash::Instance`, and probed GPUs.
pub struct HostVulkanInstance {
    _entry: ash::Entry,
    instance: ash::Instance,
    gpus: Vec<HostGpuCapabilities>,
}

impl HostVulkanInstance {
    /// Loads the host Vulkan loader and probes every available physical device.
    pub fn new() -> Result<Self, String> {
        // SAFETY: Loading the system Vulkan loader (`libvulkan.so.1` / `vulkan-1.dll`) is standard FFI.
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| format!("failed to load Vulkan loader: {e}"))?;

        let app_name = CString::new("helios-host").expect("valid CStr");
        let engine_name = CString::new("Helios").expect("valid CStr");
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(&engine_name)
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::API_VERSION_1_3);

        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        // SAFETY: `create_info` references valid stack structs for the duration of `create_instance`.
        let instance = unsafe { entry.create_instance(&create_info, None) }
            .map_err(|e| format!("vkCreateInstance failed: {e:?}"))?;

        // SAFETY: `instance` is valid.
        let pdevs = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| format!("vkEnumeratePhysicalDevices failed: {e:?}"))?;
        if pdevs.is_empty() {
            return Err("no Vulkan physical devices found on host".into());
        }

        let mut gpus: Vec<HostGpuCapabilities> = pdevs
            .into_iter()
            .enumerate()
            .map(|(i, pdev)| probe::probe_physical_device(&entry, &instance, pdev, i as u32))
            .collect();

        // Sort discrete GPUs first, then integrated, virtual, CPU; within each tier, sort
        // deterministically by PCI bus `(domain, bus, device, function)` (ascending) so multi-GPU
        // `gpu_index` ordering never depends on arbitrary ICD enumeration order.
        gpus.sort_by_key(|g| gpu_sort_key(g.device_type, g.pci_bus_info));
        for (idx, g) in gpus.iter_mut().enumerate() {
            g.gpu_index = idx as u32;
        }

        Ok(Self {
            _entry: entry,
            instance,
            gpus,
        })
    }

    pub fn entry(&self) -> &ash::Entry {
        &self._entry
    }

    pub fn instance(&self) -> &ash::Instance {
        &self.instance
    }

    pub fn gpus(&self) -> &[HostGpuCapabilities] {
        &self.gpus
    }

    pub fn select_gpu(&self, index: u32) -> &HostGpuCapabilities {
        self.gpus
            .get(index as usize)
            .unwrap_or_else(|| &self.gpus[0])
    }

    /// Resolves a per-VM `gpu_index`: matches `pci_bus` first (if provided), then explicit
    /// `gpu_index` (if provided), then `default_index`.
    pub fn resolve_gpu_index(
        &self,
        pci_bus: Option<&str>,
        gpu_index: Option<u32>,
        default_index: u32,
    ) -> Result<u32, String> {
        let entries: Vec<(u32, Option<(u32, u32, u32, u32)>)> = self
            .gpus
            .iter()
            .map(|g| (g.gpu_index, g.pci_bus_info))
            .collect();
        resolve_gpu_index_from_slice(&entries, pci_bus, gpu_index, default_index)
    }

    /// Queries live free device-local VRAM bytes for `gpu` via `VK_EXT_memory_budget`
    /// (multi-vendor; falls back to total `device_local_vram_bytes` when unsupported).
    pub fn query_gpu_free_vram_bytes(&self, gpu: &HostGpuCapabilities) -> u64 {
        probe::probe_device_local_vram(
            &self.instance,
            gpu.physical_device,
            &gpu.memory_properties,
            gpu.supports_memory_budget,
        )
        .1
    }

    /// Selects the optimal GPU index automatically when `HELIOS_GPU_INDEX` is not explicitly set:
    /// prefers the highest hardware class (Discrete > Integrated > Virtual > CPU) and within that
    /// class picks the GPU with the most free device-local VRAM, breaking ties within
    /// `AUTO_GPU_FREE_VRAM_TIE_BYTES` (1 GiB) deterministically by ascending PCI bus order.
    pub fn select_best_gpu_index(&self) -> u32 {
        let candidates: Vec<(u32, vk::PhysicalDeviceType, u64)> = self
            .gpus
            .iter()
            .map(|g| {
                (
                    g.gpu_index,
                    g.device_type,
                    self.query_gpu_free_vram_bytes(g),
                )
            })
            .collect();
        pick_best_gpu_index(&candidates)
    }
}

/// Free-VRAM tie-breaking window (1 GiB) for multi-GPU auto-selection: candidate GPUs within 1 GiB
/// of the maximum free VRAM break ties deterministically by lowest PCI-sorted `gpu_index`.
pub const AUTO_GPU_FREE_VRAM_TIE_BYTES: u64 = 1024 * 1024 * 1024;

#[inline]
fn device_type_rank(device_type: vk::PhysicalDeviceType) -> u8 {
    match device_type {
        vk::PhysicalDeviceType::DISCRETE_GPU => 0u8,
        vk::PhysicalDeviceType::INTEGRATED_GPU => 1u8,
        vk::PhysicalDeviceType::VIRTUAL_GPU => 2u8,
        vk::PhysicalDeviceType::CPU => 3u8,
        _ => 4u8,
    }
}

/// Pure multi-vendor free-VRAM GPU selector operating on PCI-sorted `(gpu_index, device_type,
/// free_vram_bytes)` candidates.
pub(crate) fn pick_best_gpu_index(candidates: &[(u32, vk::PhysicalDeviceType, u64)]) -> u32 {
    let Some(best_rank) = candidates
        .iter()
        .map(|&(_, ty, _)| device_type_rank(ty))
        .min()
    else {
        return 0;
    };
    let max_free = candidates
        .iter()
        .filter(|&&(_, ty, _)| device_type_rank(ty) == best_rank)
        .map(|&(_, _, free)| free)
        .max()
        .unwrap_or(0);
    let threshold = max_free.saturating_sub(AUTO_GPU_FREE_VRAM_TIE_BYTES);
    candidates
        .iter()
        .filter(|&&(_, ty, free)| device_type_rank(ty) == best_rank && free >= threshold)
        .min_by_key(|&&(idx, _, _)| idx)
        .map(|&(idx, _, _)| idx)
        .unwrap_or(0)
}

impl Drop for HostVulkanInstance {
    fn drop(&mut self) {
        // SAFETY: All child `VkDevice`s must be destroyed before `HostVulkanInstance` is dropped.
        unsafe {
            self.instance.destroy_instance(None);
        }
    }
}

/// Formats a PCI bus tuple `(domain, bus, device, function)` as `"0000:41:00.0"`.
pub fn format_pci_bus(pci: (u32, u32, u32, u32)) -> String {
    format!("{:04x}:{:02x}:{:02x}.{}", pci.0, pci.1, pci.2, pci.3)
}

/// Parses a PCI BDF string (`"0000:41:00.0"` or `"41:00.0"`) into `(domain, bus, device, func)`.
pub fn parse_pci_bus_str(raw: &str) -> Option<(u32, u32, u32, u32)> {
    let s = raw.trim();
    let (head, func_str) = s.rsplit_once('.')?;
    let func = u32::from_str_radix(func_str, 16).ok()?;
    let parts: Vec<&str> = head.split(':').collect();
    match parts.as_slice() {
        [bus_s, dev_s] => {
            let bus = u32::from_str_radix(bus_s, 16).ok()?;
            let dev = u32::from_str_radix(dev_s, 16).ok()?;
            Some((0, bus, dev, func))
        }
        [dom_s, bus_s, dev_s] => {
            let dom = u32::from_str_radix(dom_s, 16).ok()?;
            let bus = u32::from_str_radix(bus_s, 16).ok()?;
            let dev = u32::from_str_radix(dev_s, 16).ok()?;
            Some((dom, bus, dev, func))
        }
        _ => None,
    }
}

/// Pure multi-GPU resolver: matches `pci_bus` first, then explicit `gpu_index`, then `default_index`.
pub(crate) fn resolve_gpu_index_from_slice(
    gpus: &[(u32, Option<(u32, u32, u32, u32)>)],
    pci_bus: Option<&str>,
    gpu_index: Option<u32>,
    default_index: u32,
) -> Result<u32, String> {
    if let Some(raw) = pci_bus.map(str::trim).filter(|s| !s.is_empty()) {
        if let Some(target) = parse_pci_bus_str(raw) {
            if let Some(&(idx, _)) = gpus.iter().find(|&&(_, pci)| pci == Some(target)) {
                return Ok(idx);
            }
        }
        if let Some(idx) = gpu_index {
            if gpus.iter().any(|&(g, _)| g == idx) {
                return Ok(idx);
            }
            return Err(format!(
                "pci_bus '{raw}' not found and gpu_index {idx} out of range (gpus={})",
                gpus.len()
            ));
        }
        return Err(format!("no host GPU matched pci_bus '{raw}'"));
    }
    if let Some(idx) = gpu_index {
        if gpus.iter().any(|&(g, _)| g == idx) {
            return Ok(idx);
        }
        return Err(format!(
            "gpu_index {idx} out of range (gpus={})",
            gpus.len()
        ));
    }
    Ok(gpus
        .iter()
        .find(|&&(g, _)| g == default_index)
        .or_else(|| gpus.first())
        .map_or(0, |&(g, _)| g))
}

/// Deterministic physical-device sort key: hardware class first (discrete -> integrated -> virtual
/// -> CPU -> other), then ascending PCI bus `(domain, bus, device, function)` from
/// `VK_EXT_pci_bus_info` (devices without PCI bus info sort after PCI devices of the same class).
pub(crate) fn gpu_sort_key(
    device_type: vk::PhysicalDeviceType,
    pci_bus_info: Option<(u32, u32, u32, u32)>,
) -> (u8, (u32, u32, u32, u32)) {
    let type_rank = device_type_rank(device_type);
    let pci_key = pci_bus_info.unwrap_or((u32::MAX, u32::MAX, u32::MAX, u32::MAX));
    (type_rank, pci_key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_sort_key_orders_multi_gpu_by_pci_bus_and_hardware_class() {
        let mut devs = [
            ("cpu", vk::PhysicalDeviceType::CPU, None),
            (
                "gpu-41",
                vk::PhysicalDeviceType::DISCRETE_GPU,
                Some((0, 0x41, 0, 0)),
            ),
            (
                "igpu",
                vk::PhysicalDeviceType::INTEGRATED_GPU,
                Some((0, 0x00, 2, 0)),
            ),
            (
                "discrete-no-pci",
                vk::PhysicalDeviceType::DISCRETE_GPU,
                None,
            ),
            (
                "gpu-21",
                vk::PhysicalDeviceType::DISCRETE_GPU,
                Some((0, 0x21, 0, 0)),
            ),
        ];
        devs.sort_by_key(|&(_, ty, pci)| gpu_sort_key(ty, pci));
        let names: Vec<&str> = devs.iter().map(|d| d.0).collect();
        assert_eq!(
            names,
            vec!["gpu-21", "gpu-41", "discrete-no-pci", "igpu", "cpu"]
        );
    }

    #[test]
    fn pick_best_gpu_index_prefers_idle_discrete_gpu_and_tie_breaks_by_pci_order() {
        const GIB: u64 = 1024 * 1024 * 1024;
        // GPU 0 heavily occupied by external workload (3.2 GiB free), GPU 1 idle (18.8 GiB free).
        assert_eq!(
            pick_best_gpu_index(&[
                (0, vk::PhysicalDeviceType::DISCRETE_GPU, 3 * GIB),
                (1, vk::PhysicalDeviceType::DISCRETE_GPU, 19 * GIB),
                (2, vk::PhysicalDeviceType::CPU, 64 * GIB),
            ]),
            1
        );
        // Both discrete GPUs within 1 GiB of each other -> deterministic PCI bus tie-break to GPU 0.
        assert_eq!(
            pick_best_gpu_index(&[
                (0, vk::PhysicalDeviceType::DISCRETE_GPU, 22 * GIB),
                (
                    1,
                    vk::PhysicalDeviceType::DISCRETE_GPU,
                    22 * GIB + 512 * 1024 * 1024
                ),
            ]),
            0
        );
        // Discrete GPU always beats integrated/CPU even when integrated reports more shared RAM.
        assert_eq!(
            pick_best_gpu_index(&[
                (0, vk::PhysicalDeviceType::DISCRETE_GPU, 4 * GIB),
                (1, vk::PhysicalDeviceType::INTEGRATED_GPU, 32 * GIB),
            ]),
            0
        );
    }

    #[test]
    fn resolve_gpu_index_matches_pci_bus_then_explicit_then_default() {
        assert_eq!(parse_pci_bus_str("0000:41:00.0"), Some((0, 0x41, 0, 0)));
        assert_eq!(parse_pci_bus_str("41:00.0"), Some((0, 0x41, 0, 0)));
        assert_eq!(parse_pci_bus_str("0001:0a:1f.3"), Some((1, 0x0a, 0x1f, 3)));
        assert_eq!(parse_pci_bus_str("not-a-pci-bus"), None);
        assert_eq!(format_pci_bus((0, 0x41, 0, 0)), "0000:41:00.0");

        let gpus = [
            (0, Some((0, 0x21, 0, 0))),
            (1, Some((0, 0x41, 0, 0))),
            (2, None),
        ];
        // PCI bus match wins over explicit gpu_index and default.
        assert_eq!(
            resolve_gpu_index_from_slice(&gpus, Some("0000:41:00.0"), Some(0), 0),
            Ok(1)
        );
        assert_eq!(
            resolve_gpu_index_from_slice(&gpus, Some("21:00.0"), None, 1),
            Ok(0)
        );
        // Explicit gpu_index used when pci_bus is omitted.
        assert_eq!(resolve_gpu_index_from_slice(&gpus, None, Some(2), 0), Ok(2));
        // Default used when both are omitted.
        assert_eq!(resolve_gpu_index_from_slice(&gpus, None, None, 1), Ok(1));
        // Unknown pci_bus without fallback gpu_index returns Err.
        assert!(resolve_gpu_index_from_slice(&gpus, Some("0000:99:00.0"), None, 0).is_err());
        // Out-of-range explicit gpu_index returns Err.
        assert!(resolve_gpu_index_from_slice(&gpus, None, Some(5), 0).is_err());
    }
}

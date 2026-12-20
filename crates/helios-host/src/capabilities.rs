//! Multi-vendor host Vulkan 1.3 instance and `HostGpuCapabilities` probe (Specs 03 & 05).
//!
//! Works uniformly across NVIDIA (`0x10DE`), AMD (`0x1002`), Intel (`0x8086`), and CPU
//! (`llvmpipe`) physical devices with zero NVIDIA-only assumptions in core logic.

use ash::vk;
use helios_proto::vulkan::{
    ExtensionSnapshot, FormatPropertiesEntry, MemoryHeapSnapshot, MemoryTypeSnapshot,
    PhysicalDeviceSnapshot, QueueFamilySnapshot,
};
use std::collections::HashSet;
use std::ffi::{CStr, CString};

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
    "VK_KHR_dynamic_rendering",
    "VK_KHR_synchronization2",
    "VK_KHR_timeline_semaphore",
    "VK_KHR_external_semaphore",
    "VK_KHR_external_memory",
    "VK_KHR_external_fence",
    "VK_KHR_sampler_ycbcr_conversion",
    "VK_KHR_maintenance5",
    "VK_EXT_descriptor_indexing",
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
    "VK_KHR_present_id",
    "VK_KHR_present_wait",
    "VK_GOOGLE_display_timing",
];

/// Queried host Vulkan 1.1 feature support flags (plain POD, no lifetime pointers).
#[derive(Clone, Copy, Debug, Default)]
pub struct SupportedVulkan11Features {
    pub shader_draw_parameters: bool,
    pub multiview: bool,
    pub storage_buffer16_bit_access: bool,
    pub variable_pointers: bool,
    pub variable_pointers_storage_buffer: bool,
    pub sampler_ycbcr_conversion: bool,
}

/// Queried host Vulkan 1.2 feature support flags (plain POD, no lifetime pointers).
#[derive(Clone, Copy, Debug, Default)]
pub struct SupportedVulkan12Features {
    pub timeline_semaphore: bool,
    pub buffer_device_address: bool,
    pub descriptor_indexing: bool,
    pub descriptor_binding_partially_bound: bool,
    pub descriptor_binding_update_unused_while_pending: bool,
    pub descriptor_binding_variable_descriptor_count: bool,
    pub runtime_descriptor_array: bool,
    pub shader_sampled_image_array_non_uniform_indexing: bool,
    pub shader_storage_buffer_array_non_uniform_indexing: bool,
    pub shader_storage_image_array_non_uniform_indexing: bool,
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
    pub storage_push_constant_8: bool,
}

/// Queried host Vulkan 1.3 feature support flags (plain POD, no lifetime pointers).
#[derive(Clone, Copy, Debug, Default)]
pub struct SupportedVulkan13Features {
    pub dynamic_rendering: bool,
    pub synchronization2: bool,
    pub maintenance4: bool,
    pub inline_uniform_block: bool,
    pub pipeline_creation_cache_control: bool,
    pub subgroup_size_control: bool,
    pub shader_demote_to_helper_invocation: bool,
    pub private_data: bool,
}

/// Runtime-probed physical GPU capabilities (multi-vendor, zero hardcoded assumptions).
#[derive(Clone, Debug)]
pub struct HostGpuCapabilities {
    pub physical_device: vk::PhysicalDevice,
    pub gpu_index: u32,
    pub vendor: GpuVendor,
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: vk::PhysicalDeviceType,
    pub device_name: String,
    pub pipeline_cache_uuid: [u8; 16],
    pub device_uuid: [u8; 16],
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
    pub supports_transform_feedback: bool,
    pub supports_device_fault_feature: bool,
    pub supported_features10: vk::PhysicalDeviceFeatures,
    pub supported_features11: SupportedVulkan11Features,
    pub supported_features12: SupportedVulkan12Features,
    pub supported_features13: SupportedVulkan13Features,

    pub host_extensions: HashSet<String>,
    pub host_extension_versions: Vec<(String, u32)>,
    pub memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub queue_families: Vec<vk::QueueFamilyProperties>,
    pub raw_limits_bytes: Vec<u8>,
}

impl HostGpuCapabilities {
    /// Returns true if `VK_KHR_buffer_device_address` may be exposed under the active sandbox policy
    /// (Spec 03 §3.1: mandatory `--sandbox-mode=process-per-vm` for untrusted multi-tenant VMs).
    pub fn bda_allowed(&self, sandbox_mode: SandboxMode, multi_tenant: bool) -> bool {
        if !self.supports_bda {
            return false;
        }
        match sandbox_mode {
            SandboxMode::ProcessPerVm => true,
            SandboxMode::InProcess => !multi_tenant,
        }
    }

    /// Synthesizes a clean guest-facing `PhysicalDeviceSnapshot` (Spec 03 §1.2 & §2.1.2).
    #[allow(clippy::too_many_arguments)]
    pub fn build_guest_snapshot(
        &self,
        instance: &ash::Instance,
        vm_vram_hard_limit: u64,
        coherent_shm_size: u64,
        coherent_shm_enabled: bool,
        coherent_shm_cached: bool,
        sandbox_mode: SandboxMode,
        multi_tenant: bool,
    ) -> PhysicalDeviceSnapshot {
        let bda_ok = self.bda_allowed(sandbox_mode, multi_tenant);
        let advertised_api = self.api_version.min(vk::make_api_version(0, 1, 3, 290));

        // Core Vulkan 1.0–1.3 formats (1..=184) bulk-probed once for Class A local cache.
        let mut format_properties = Vec::with_capacity(184);
        for fmt in 1..=184i32 {
            // SAFETY: `self.physical_device` belongs to `instance`.
            let fp = unsafe {
                instance.get_physical_device_format_properties(
                    self.physical_device,
                    vk::Format::from_raw(fmt),
                )
            };
            if fp.linear_tiling_features != vk::FormatFeatureFlags::empty()
                || fp.optimal_tiling_features != vk::FormatFeatureFlags::empty()
                || fp.buffer_features != vk::FormatFeatureFlags::empty()
            {
                format_properties.push(FormatPropertiesEntry {
                    format: fmt,
                    linear_tiling_features: fp.linear_tiling_features.as_raw(),
                    optimal_tiling_features: fp.optimal_tiling_features.as_raw(),
                    buffer_features: fp.buffer_features.as_raw(),
                });
            }
        }

        // Intersect host extensions with guest allowlist; gate BDA on sandbox policy.
        let allow: HashSet<&str> = GUEST_ALLOWED_DEVICE_EXTENSIONS.iter().copied().collect();
        let mut supported_extensions = Vec::new();
        let mut has_swapchain = false;
        for (name, ver) in &self.host_extension_versions {
            if !allow.contains(name.as_str()) {
                continue;
            }
            if name == "VK_KHR_buffer_device_address" && !bda_ok {
                continue;
            }
            if name == "VK_KHR_swapchain" {
                has_swapchain = true;
            }
            supported_extensions.push(ExtensionSnapshot {
                name: name.clone(),
                spec_version: *ver,
            });
        }
        // Offscreen/zero-copy swapchain is always supported even on headless GPUs.
        if !has_swapchain {
            supported_extensions.push(ExtensionSnapshot {
                name: "VK_KHR_swapchain".to_owned(),
                spec_version: 70,
            });
        }

        let queue_families = self
            .queue_families
            .iter()
            .map(|q| QueueFamilySnapshot {
                queue_flags: q.queue_flags.as_raw(),
                queue_count: q.queue_count.min(4),
                timestamp_valid_bits: q.timestamp_valid_bits,
                min_image_transfer_granularity: [
                    q.min_image_transfer_granularity.width,
                    q.min_image_transfer_granularity.height,
                    q.min_image_transfer_granularity.depth,
                ],
            })
            .collect();

        // Synthetic guest memory hierarchy (Spec 03 §2.1.2).
        let heap1_size = if coherent_shm_enabled && coherent_shm_size > 0 {
            coherent_shm_size
        } else {
            512 * 1024 * 1024
        };
        let memory_heaps = vec![
            MemoryHeapSnapshot {
                size: vm_vram_hard_limit,
                flags: vk::MemoryHeapFlags::DEVICE_LOCAL.as_raw(),
            },
            MemoryHeapSnapshot {
                size: heap1_size,
                flags: 0,
            },
            MemoryHeapSnapshot {
                size: 512 * 1024 * 1024,
                flags: 0,
            },
        ];

        let mut memory_types = vec![
            // Type 0: DEVICE_LOCAL VRAM
            MemoryTypeSnapshot {
                property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL.as_raw(),
                heap_index: 0,
            },
            // Type 1: HOST_VISIBLE | HOST_COHERENT (COHERENT_SHM primary or fallback)
            MemoryTypeSnapshot {
                property_flags: (vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT)
                    .as_raw(),
                heap_index: 1,
            },
        ];
        if coherent_shm_cached || !coherent_shm_enabled {
            // Type 2: HOST_VISIBLE | HOST_COHERENT | HOST_CACHED
            memory_types.push(MemoryTypeSnapshot {
                property_flags: (vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED)
                    .as_raw(),
                heap_index: 1,
            });
        }
        // Type 3 (or 2 if uncached): Host fallback staging heap (for linear images / overflow).
        memory_types.push(MemoryTypeSnapshot {
            property_flags: (vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT)
                .as_raw(),
            heap_index: 2,
        });

        let brand = std::env::var("HELIOS_DEVICE_BRAND")
            .unwrap_or_else(|_| "Infinibay Helios".to_owned());
        let brand = brand.trim();
        let advertised_device_name = if brand.is_empty()
            || self
                .device_name
                .to_ascii_lowercase()
                .contains(&brand.to_ascii_lowercase())
        {
            self.device_name.clone()
        } else {
            let mut s = format!("{brand} ({})", self.device_name);
            s.truncate(255);
            s
        };
        let advertised_driver_name = if brand.is_empty() {
            self.driver_name.clone()
        } else {
            brand.to_owned()
        };
        let advertised_driver_info = if brand.is_empty() {
            self.driver_info.clone()
        } else {
            let mut s = format!(
                "Helios {} ({} {})",
                env!("CARGO_PKG_VERSION"),
                self.driver_name,
                self.driver_info
            );
            s.truncate(255);
            s
        };

        PhysicalDeviceSnapshot {
            api_version: advertised_api,
            driver_version: self.driver_version,
            vendor_id: self.vendor_id,
            device_id: self.device_id,
            device_type: self.device_type.as_raw(),
            device_name: advertised_device_name,
            pipeline_cache_uuid: self.pipeline_cache_uuid,
            device_uuid: self.device_uuid,
            driver_id: self.driver_id,
            driver_name: advertised_driver_name,
            driver_info: advertised_driver_info,
            conformance_version: self.conformance_version,
            subgroup_size: self.subgroup_size,
            timestamp_period: self.timestamp_period,
            max_memory_allocation_count: self
                .max_memory_allocation_count
                .min(helios_proto::handle::handle_caps::MAX_HOST_DEVICE_MEMORY as u32),
            min_memory_map_alignment: self.min_memory_map_alignment.max(64),
            min_uniform_buffer_offset_alignment: self.min_uniform_buffer_offset_alignment.max(16),
            min_storage_buffer_offset_alignment: self.min_storage_buffer_offset_alignment.max(16),
            min_imported_host_pointer_alignment: self.min_imported_host_pointer_alignment,
            robust_ubo_access_size_alignment: self.robust_ubo_access_size_alignment,
            robust_ssbo_access_size_alignment: self.robust_ssbo_access_size_alignment,
            coherent_shm_enabled,
            coherent_shm_memory_type_index: 1,
            bda_supported: bda_ok,
            robustness2_enabled: self.supports_robustness2
                && (self.robust_buffer_access2 || self.robust_image_access2),
            queue_families,
            memory_types,
            memory_heaps,
            format_properties,
            supported_extensions,
            raw_limits_bytes: self.raw_limits_bytes.clone(),
        }
    }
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
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("failed to load Vulkan loader: {e}"))?;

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
            .map(|(i, pdev)| probe_physical_device(&instance, pdev, i as u32))
            .collect();

        // Sort discrete GPUs first, then integrated, then CPU, keeping original index tie-break.
        gpus.sort_by_key(|g| match g.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => 0u8,
            vk::PhysicalDeviceType::INTEGRATED_GPU => 1u8,
            vk::PhysicalDeviceType::VIRTUAL_GPU => 2u8,
            vk::PhysicalDeviceType::CPU => 3u8,
            _ => 4u8,
        });
        for (idx, g) in gpus.iter_mut().enumerate() {
            g.gpu_index = idx as u32;
        }

        Ok(Self {
            _entry: entry,
            instance,
            gpus,
        })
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
}

impl Drop for HostVulkanInstance {
    fn drop(&mut self) {
        // SAFETY: All child `VkDevice`s must be destroyed before `HostVulkanInstance` is dropped.
        unsafe {
            self.instance.destroy_instance(None);
        }
    }
}

fn cstr_from_i8_array(arr: &[std::ffi::c_char]) -> String {
    // SAFETY: Vulkan strings are NUL-terminated fixed-size `c_char` buffers.
    unsafe { CStr::from_ptr(arr.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

fn probe_physical_device(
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
    let supports_extended_dynamic_state =
        host_extensions.contains("VK_EXT_extended_dynamic_state");
    let supports_extended_dynamic_state2 =
        host_extensions.contains("VK_EXT_extended_dynamic_state2");
    let supports_extended_dynamic_state3 =
        host_extensions.contains("VK_EXT_extended_dynamic_state3");
    let supports_color_write_enable = host_extensions.contains("VK_EXT_color_write_enable");
    let supports_maintenance5 = host_extensions.contains("VK_KHR_maintenance5");
    let supports_custom_border_color = host_extensions.contains("VK_EXT_custom_border_color");
    let supports_transform_feedback = host_extensions.contains("VK_EXT_transform_feedback");

    // Query extended properties2 chain.
    let mut id_props = vk::PhysicalDeviceIDProperties::default();
    let mut subgroup_props = vk::PhysicalDeviceSubgroupProperties::default();
    let mut driver_props = vk::PhysicalDeviceDriverProperties::default();
    let mut ext_mem_host_props = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
    let mut rob2_props = vk::PhysicalDeviceRobustness2PropertiesEXT::default();

    let mut props2 = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut id_props)
        .push_next(&mut subgroup_props);
    if supports_1_2 {
        props2 = props2.push_next(&mut driver_props);
    }
    if supports_external_memory_host {
        props2 = props2.push_next(&mut ext_mem_host_props);
    }
    if supports_robustness2 {
        props2 = props2.push_next(&mut rob2_props);
    }
    // SAFETY: All structs in the `p_next` chain live on the stack for the duration of the call.
    unsafe {
        instance.get_physical_device_properties2(pdev, &mut props2);
    }

    // Query extended features2 chain.
    let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut rob2_feats = vk::PhysicalDeviceRobustness2FeaturesEXT::default();
    let mut fault_feats = vk::PhysicalDeviceFaultFeaturesEXT::default();
    let mut cwe_feats = vk::PhysicalDeviceColorWriteEnableFeaturesEXT::default();
    let mut cbc_feats = vk::PhysicalDeviceCustomBorderColorFeaturesEXT::default();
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
    // SAFETY: All feature structs live on the stack for the duration of the call.
    unsafe {
        instance.get_physical_device_features2(pdev, &mut features2);
    }
    let supported_features10 = features2.features;

    let supported_features11 = SupportedVulkan11Features {
        shader_draw_parameters: supports_1_2 && f11.shader_draw_parameters != 0,
        multiview: supports_1_2 && f11.multiview != 0,
        storage_buffer16_bit_access: supports_1_2 && f11.storage_buffer16_bit_access != 0,
        variable_pointers: supports_1_2 && f11.variable_pointers != 0,
        variable_pointers_storage_buffer: supports_1_2
            && f11.variable_pointers_storage_buffer != 0,
        sampler_ycbcr_conversion: supports_1_2 && f11.sampler_ycbcr_conversion != 0,
    };
    let supported_features12 = SupportedVulkan12Features {
        timeline_semaphore: supports_1_2 && f12.timeline_semaphore != 0,
        buffer_device_address: supports_1_2 && f12.buffer_device_address != 0,
        descriptor_indexing: supports_1_2 && f12.descriptor_indexing != 0,
        descriptor_binding_partially_bound: supports_1_2
            && f12.descriptor_binding_partially_bound != 0,
        descriptor_binding_update_unused_while_pending: supports_1_2
            && f12.descriptor_binding_update_unused_while_pending != 0,
        descriptor_binding_variable_descriptor_count: supports_1_2
            && f12.descriptor_binding_variable_descriptor_count != 0,
        runtime_descriptor_array: supports_1_2 && f12.runtime_descriptor_array != 0,
        shader_sampled_image_array_non_uniform_indexing: supports_1_2
            && f12.shader_sampled_image_array_non_uniform_indexing != 0,
        shader_storage_buffer_array_non_uniform_indexing: supports_1_2
            && f12.shader_storage_buffer_array_non_uniform_indexing != 0,
        shader_storage_image_array_non_uniform_indexing: supports_1_2
            && f12.shader_storage_image_array_non_uniform_indexing != 0,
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
        storage_push_constant_8: supports_1_2 && f12.storage_push_constant8 != 0,
    };
    let supported_features13 = SupportedVulkan13Features {
        dynamic_rendering: supports_1_3 && f13.dynamic_rendering != 0,
        synchronization2: supports_1_3 && f13.synchronization2 != 0,
        maintenance4: supports_1_3 && f13.maintenance4 != 0,
        inline_uniform_block: supports_1_3 && f13.inline_uniform_block != 0,
        pipeline_creation_cache_control: supports_1_3 && f13.pipeline_creation_cache_control != 0,
        subgroup_size_control: supports_1_3 && f13.subgroup_size_control != 0,
        shader_demote_to_helper_invocation: supports_1_3
            && f13.shader_demote_to_helper_invocation != 0,
        private_data: supports_1_3 && f13.private_data != 0,
    };

    // Sum DEVICE_LOCAL heaps to get host physical VRAM capacity (fallback to largest heap on UMA/CPU).
    let mut vram_bytes = 0u64;
    let mut max_heap = 0u64;
    for h in &memory_properties.memory_heaps[..memory_properties.memory_heap_count as usize] {
        max_heap = max_heap.max(h.size);
        if h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            vram_bytes = vram_bytes.saturating_add(h.size);
        }
    }
    if vram_bytes == 0 {
        vram_bytes = max_heap.max(512 * 1024 * 1024);
    }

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

    HostGpuCapabilities {
        physical_device: pdev,
        gpu_index,
        vendor,
        api_version: base_props.api_version,
        driver_version: base_props.driver_version,
        vendor_id: base_props.vendor_id,
        device_id: base_props.device_id,
        device_type: base_props.device_type,
        device_name: cstr_from_i8_array(&base_props.device_name),
        pipeline_cache_uuid: base_props.pipeline_cache_uuid,
        device_uuid: id_props.device_uuid,
        driver_id: if supports_1_2 {
            driver_props.driver_id.as_raw()
        } else {
            0
        },
        driver_name: if supports_1_2 {
            cstr_from_i8_array(&driver_props.driver_name)
        } else {
            String::new()
        },
        driver_info: if supports_1_2 {
            cstr_from_i8_array(&driver_props.driver_info)
        } else {
            String::new()
        },
        conformance_version: if supports_1_2 {
            let cv = driver_props.conformance_version;
            [cv.major, cv.minor, cv.subminor, cv.patch]
        } else {
            [0; 4]
        },
        subgroup_size: subgroup_props.subgroup_size.max(1),
        timestamp_period: base_props.limits.timestamp_period,
        max_memory_allocation_count: base_props.limits.max_memory_allocation_count,
        min_memory_map_alignment: base_props.limits.min_memory_map_alignment as u64,
        min_uniform_buffer_offset_alignment: base_props.limits.min_uniform_buffer_offset_alignment,
        min_storage_buffer_offset_alignment: base_props.limits.min_storage_buffer_offset_alignment,
        device_local_vram_bytes: vram_bytes,
        supports_external_memory_host,
        min_imported_host_pointer_alignment: if supports_external_memory_host {
            ext_mem_host_props.min_imported_host_pointer_alignment.max(4096)
        } else {
            4096
        },
        supports_robustness2,
        robust_buffer_access2: supports_robustness2 && rob2_feats.robust_buffer_access2 != 0,
        robust_image_access2: supports_robustness2 && rob2_feats.robust_image_access2 != 0,
        null_descriptor: supports_robustness2 && rob2_feats.null_descriptor != 0,
        robust_ubo_access_size_alignment: if supports_robustness2 {
            rob2_props.robust_uniform_buffer_access_size_alignment.max(1)
        } else {
            1
        },
        robust_ssbo_access_size_alignment: if supports_robustness2 {
            rob2_props.robust_storage_buffer_access_size_alignment.max(1)
        } else {
            1
        },
        supports_memory_budget,
        supports_device_fault,
        supports_timeline_semaphore: supports_1_2 && f12.timeline_semaphore != 0,
        supports_dynamic_rendering: supports_1_3 && f13.dynamic_rendering != 0,
        supports_synchronization2: supports_1_3 && f13.synchronization2 != 0,
        supports_bda: supports_1_2 && f12.buffer_device_address != 0,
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
        supports_color_write_enable_feature: supports_color_write_enable
            && cwe_feats.color_write_enable != 0,
        supports_maintenance5,
        supports_custom_border_color,
        supports_custom_border_color_feature: supports_custom_border_color
            && cbc_feats.custom_border_colors != 0,
        supports_custom_border_color_without_format: supports_custom_border_color
            && cbc_feats.custom_border_color_without_format != 0,
        supports_transform_feedback,
        supports_device_fault_feature: supports_device_fault && fault_feats.device_fault != 0,
        supported_features10,
        supported_features11,
        supported_features12,
        supported_features13,
        host_extensions,
        host_extension_versions,
        memory_properties,
        queue_families,
        raw_limits_bytes,
    }
}

//! Builds the guest-facing `PhysicalDeviceSnapshot` from probed `HostGpuCapabilities`.

use super::*;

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
        // Also probe VK_EXT_4444_formats (`A4R4G4B4` = 1000340000, `A4B4G4R4` = 1000340001) when supported.
        if self.ext_features.format_a4r4g4b4 || self.ext_features.format_a4b4g4r4 {
            for fmt in [1_000_340_000i32, 1_000_340_001i32] {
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

        let brand =
            std::env::var("HELIOS_DEVICE_BRAND").unwrap_or_else(|_| "Infinibay Helios".to_owned());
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
            descriptor_indexing_limits: self.descriptor_indexing_limits,
            ext_features: self.ext_features,
        }
    }
}

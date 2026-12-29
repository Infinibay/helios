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
        _instance: &ash::Instance,
        vm_vram_hard_limit: u64,
        coherent_shm_size: u64,
        coherent_shm_enabled: bool,
        coherent_shm_cached: bool,
        sandbox_mode: SandboxMode,
        multi_tenant: bool,
    ) -> PhysicalDeviceSnapshot {
        let bda_ok = self.bda_allowed(sandbox_mode, multi_tenant);
        let advertised_api = self.api_version.min(vk::make_api_version(0, 1, 3, 290));
        let format_properties = self.format_properties.clone();

        // Intersect host extensions with guest allowlist; gate BDA and Ray Tracing on sandbox policy.
        let allow: HashSet<&str> = GUEST_ALLOWED_DEVICE_EXTENSIONS.iter().copied().collect();
        let rt_snap = if bda_ok {
            self.ray_tracing.clone()
        } else {
            RayTracingSnapshot::default()
        };
        let mut supported_extensions = Vec::new();
        let mut has_swapchain = false;
        for (name, ver) in &self.host_extension_versions {
            if !allow.contains(name.as_str()) {
                continue;
            }
            if name == "VK_KHR_buffer_device_address" && !bda_ok {
                continue;
            }
            match name.as_str() {
                "VK_KHR_deferred_host_operations" if !rt_snap.supports_deferred_host_operations => {
                    continue
                }
                "VK_KHR_acceleration_structure" if !rt_snap.supports_acceleration_structure => {
                    continue
                }
                "VK_KHR_ray_query" if !rt_snap.supports_ray_query => continue,
                "VK_KHR_pipeline_library" if !rt_snap.supports_pipeline_library => continue,
                "VK_KHR_ray_tracing_pipeline" if !rt_snap.supports_ray_tracing_pipeline => continue,
                "VK_KHR_ray_tracing_maintenance1" if !rt_snap.supports_ray_tracing_maintenance1 => {
                    continue
                }
                "VK_KHR_ray_tracing_position_fetch"
                    if !rt_snap.supports_ray_tracing_position_fetch =>
                {
                    continue
                }
                "VK_EXT_pipeline_library_group_handles"
                    if !rt_snap.supports_pipeline_library_group_handles =>
                {
                    continue
                }
                _ => {}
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
        // Heap 2 (HOST_VISIBLE fallback / shared system memory) defaults to 4 GiB (env-overridable
        // via `HELIOS_HOST_VISIBLE_HEAP_MIB`) so DXGI SharedSystemMemory meets modern DX12/3DMark
        // budgets without inflating BAR2 SHM.
        let heap2_mib: u64 = std::env::var("HELIOS_HOST_VISIBLE_HEAP_MIB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(4096)
            .clamp(512, 32_768);
        let heap2_size = heap2_mib * 1024 * 1024;
        let heap1_size = if coherent_shm_enabled && coherent_shm_size > 0 {
            coherent_shm_size
        } else {
            heap2_size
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
                size: heap2_size,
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
        // Always emit the canonical 4-type guest memory layout so `map_host_bits_to_guest_bits`
        // and `snapshot.rs` stay 100% consistent across NVIDIA, AMD RADV, and Intel ANV:
        //   Type 0 = Heap 0 (`DEVICE_LOCAL` VRAM)
        //   Type 1 = Heap 1 (`HOST_VISIBLE | HOST_COHERENT`, `COHERENT_SHM` primary)
        //   Type 2 = Heap 1 (`HOST_VISIBLE | HOST_COHERENT [| HOST_CACHED]`)
        //   Type 3 = Heap 2 (`HOST_VISIBLE | HOST_COHERENT`, 4 GiB non-SHM fallback staging)
        memory_types.push(MemoryTypeSnapshot {
            property_flags: if coherent_shm_cached || !coherent_shm_enabled {
                (vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED)
                    .as_raw()
            } else {
                (vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)
                    .as_raw()
            },
            heap_index: 1,
        });
        // Type 3: Host fallback staging heap (for linear images / BDA / SHM overflow).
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

        let features10_bits = pack_features10_bits(&self.supported_features10);
        let features11_bits = pack_features11_bits(&self.supported_features11);
        let features12_bits = pack_features12_bits(&self.supported_features12, bda_ok);
        let features13_bits = pack_features13_bits(&self.supported_features13);

        PhysicalDeviceSnapshot {
            api_version: advertised_api,
            driver_version: self.driver_version,
            vendor_id: self.vendor_id,
            device_id: self.device_id,
            device_type: self.device_type.as_raw(),
            device_name: advertised_device_name,
            pipeline_cache_uuid: self.pipeline_cache_uuid,
            device_uuid: self.device_uuid,
            driver_uuid: self.driver_uuid,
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
            has_core_feature_bits: true,
            features10_bits,
            features11_bits,
            features12_bits,
            features13_bits,
            sparse_properties: self.sparse_properties,
            subgroup_properties: self.subgroup_properties,
            float_controls_properties: self.float_controls_properties,
            conservative_rasterization_properties: self.conservative_rasterization_properties,
            fragment_shading_rate_properties: self.fragment_shading_rate_properties.clone(),
            mesh_shader_properties: self.mesh_shader_properties,
            ray_tracing: rt_snap,
            sparse_image_format_properties: self.sparse_image_format_properties.clone(),
            calibrateable_time_domains: self.calibrateable_time_domains.clone(),
            dynamic_primitive_topology_unrestricted: self.dynamic_primitive_topology_unrestricted,
        }
    }
}

fn pack_features10_bits(f: &vk::PhysicalDeviceFeatures) -> u64 {
    let mut m = 0u64;
    let pairs: [(vk::Bool32, u64); 55] = [
        (f.robust_buffer_access, f10_bit::ROBUST_BUFFER_ACCESS),
        (f.full_draw_index_uint32, f10_bit::FULL_DRAW_INDEX_UINT32),
        (f.image_cube_array, f10_bit::IMAGE_CUBE_ARRAY),
        (f.independent_blend, f10_bit::INDEPENDENT_BLEND),
        (f.geometry_shader, f10_bit::GEOMETRY_SHADER),
        (f.tessellation_shader, f10_bit::TESSELLATION_SHADER),
        (f.sample_rate_shading, f10_bit::SAMPLE_RATE_SHADING),
        (f.dual_src_blend, f10_bit::DUAL_SRC_BLEND),
        (f.logic_op, f10_bit::LOGIC_OP),
        (f.multi_draw_indirect, f10_bit::MULTI_DRAW_INDIRECT),
        (
            f.draw_indirect_first_instance,
            f10_bit::DRAW_INDIRECT_FIRST_INSTANCE,
        ),
        (f.depth_clamp, f10_bit::DEPTH_CLAMP),
        (f.depth_bias_clamp, f10_bit::DEPTH_BIAS_CLAMP),
        (f.fill_mode_non_solid, f10_bit::FILL_MODE_NON_SOLID),
        (f.depth_bounds, f10_bit::DEPTH_BOUNDS),
        (f.wide_lines, f10_bit::WIDE_LINES),
        (f.large_points, f10_bit::LARGE_POINTS),
        (f.alpha_to_one, f10_bit::ALPHA_TO_ONE),
        (f.multi_viewport, f10_bit::MULTI_VIEWPORT),
        (f.sampler_anisotropy, f10_bit::SAMPLER_ANISOTROPY),
        (
            f.texture_compression_etc2,
            f10_bit::TEXTURE_COMPRESSION_ETC2,
        ),
        (
            f.texture_compression_astc_ldr,
            f10_bit::TEXTURE_COMPRESSION_ASTC_LDR,
        ),
        (f.texture_compression_bc, f10_bit::TEXTURE_COMPRESSION_BC),
        (f.occlusion_query_precise, f10_bit::OCCLUSION_QUERY_PRECISE),
        (
            f.pipeline_statistics_query,
            f10_bit::PIPELINE_STATISTICS_QUERY,
        ),
        (
            f.vertex_pipeline_stores_and_atomics,
            f10_bit::VERTEX_PIPELINE_STORES_AND_ATOMICS,
        ),
        (
            f.fragment_stores_and_atomics,
            f10_bit::FRAGMENT_STORES_AND_ATOMICS,
        ),
        (
            f.shader_tessellation_and_geometry_point_size,
            f10_bit::SHADER_TESSELLATION_AND_GEOMETRY_POINT_SIZE,
        ),
        (
            f.shader_image_gather_extended,
            f10_bit::SHADER_IMAGE_GATHER_EXTENDED,
        ),
        (
            f.shader_storage_image_extended_formats,
            f10_bit::SHADER_STORAGE_IMAGE_EXTENDED_FORMATS,
        ),
        (
            f.shader_storage_image_multisample,
            f10_bit::SHADER_STORAGE_IMAGE_MULTISAMPLE,
        ),
        (
            f.shader_storage_image_read_without_format,
            f10_bit::SHADER_STORAGE_IMAGE_READ_WITHOUT_FORMAT,
        ),
        (
            f.shader_storage_image_write_without_format,
            f10_bit::SHADER_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT,
        ),
        (
            f.shader_uniform_buffer_array_dynamic_indexing,
            f10_bit::SHADER_UNIFORM_BUFFER_ARRAY_DYNAMIC_INDEXING,
        ),
        (
            f.shader_sampled_image_array_dynamic_indexing,
            f10_bit::SHADER_SAMPLED_IMAGE_ARRAY_DYNAMIC_INDEXING,
        ),
        (
            f.shader_storage_buffer_array_dynamic_indexing,
            f10_bit::SHADER_STORAGE_BUFFER_ARRAY_DYNAMIC_INDEXING,
        ),
        (
            f.shader_storage_image_array_dynamic_indexing,
            f10_bit::SHADER_STORAGE_IMAGE_ARRAY_DYNAMIC_INDEXING,
        ),
        (f.shader_clip_distance, f10_bit::SHADER_CLIP_DISTANCE),
        (f.shader_cull_distance, f10_bit::SHADER_CULL_DISTANCE),
        (f.shader_float64, f10_bit::SHADER_FLOAT64),
        (f.shader_int64, f10_bit::SHADER_INT64),
        (f.shader_int16, f10_bit::SHADER_INT16),
        (
            f.shader_resource_residency,
            f10_bit::SHADER_RESOURCE_RESIDENCY,
        ),
        (f.shader_resource_min_lod, f10_bit::SHADER_RESOURCE_MIN_LOD),
        (f.sparse_binding, f10_bit::SPARSE_BINDING),
        (f.sparse_residency_buffer, f10_bit::SPARSE_RESIDENCY_BUFFER),
        (
            f.sparse_residency_image2_d,
            f10_bit::SPARSE_RESIDENCY_IMAGE2D,
        ),
        (
            f.sparse_residency_image3_d,
            f10_bit::SPARSE_RESIDENCY_IMAGE3D,
        ),
        (
            f.sparse_residency2_samples,
            f10_bit::SPARSE_RESIDENCY_2_SAMPLES,
        ),
        (
            f.sparse_residency4_samples,
            f10_bit::SPARSE_RESIDENCY_4_SAMPLES,
        ),
        (
            f.sparse_residency8_samples,
            f10_bit::SPARSE_RESIDENCY_8_SAMPLES,
        ),
        (
            f.sparse_residency16_samples,
            f10_bit::SPARSE_RESIDENCY_16_SAMPLES,
        ),
        (
            f.sparse_residency_aliased,
            f10_bit::SPARSE_RESIDENCY_ALIASED,
        ),
        (
            f.variable_multisample_rate,
            f10_bit::VARIABLE_MULTISAMPLE_RATE,
        ),
        (f.inherited_queries, f10_bit::INHERITED_QUERIES),
    ];
    for (v, bit) in pairs {
        if v != 0 {
            m |= bit;
        }
    }
    m
}

fn pack_features11_bits(f: &SupportedVulkan11Features) -> u32 {
    let mut m = 0u32;
    let pairs: [(bool, u32); 10] = [
        (
            f.storage_buffer16_bit_access,
            f11_bit::STORAGE_BUFFER_16BIT_ACCESS,
        ),
        (
            f.uniform_and_storage_buffer16_bit_access,
            f11_bit::UNIFORM_AND_STORAGE_BUFFER_16BIT_ACCESS,
        ),
        (f.storage_push_constant16, f11_bit::STORAGE_PUSH_CONSTANT_16),
        (f.multiview, f11_bit::MULTIVIEW),
        (
            f.multiview_geometry_shader,
            f11_bit::MULTIVIEW_GEOMETRY_SHADER,
        ),
        (
            f.multiview_tessellation_shader,
            f11_bit::MULTIVIEW_TESSELLATION_SHADER,
        ),
        (
            f.variable_pointers_storage_buffer,
            f11_bit::VARIABLE_POINTERS_STORAGE_BUFFER,
        ),
        (f.variable_pointers, f11_bit::VARIABLE_POINTERS),
        (
            f.sampler_ycbcr_conversion,
            f11_bit::SAMPLER_YCBCR_CONVERSION,
        ),
        (f.shader_draw_parameters, f11_bit::SHADER_DRAW_PARAMETERS),
    ];
    for (v, bit) in pairs {
        if v {
            m |= bit;
        }
    }
    m
}

fn pack_features12_bits(f: &SupportedVulkan12Features, bda_ok: bool) -> u64 {
    let mut m = 0u64;
    let pairs: [(bool, u64); 45] = [
        (
            f.sampler_mirror_clamp_to_edge,
            f12_bit::SAMPLER_MIRROR_CLAMP_TO_EDGE,
        ),
        (f.draw_indirect_count, f12_bit::DRAW_INDIRECT_COUNT),
        (
            f.storage_buffer_8bit_access,
            f12_bit::STORAGE_BUFFER_8BIT_ACCESS,
        ),
        (
            f.uniform_and_storage_buffer_8bit_access,
            f12_bit::UNIFORM_AND_STORAGE_BUFFER_8BIT_ACCESS,
        ),
        (f.storage_push_constant_8, f12_bit::STORAGE_PUSH_CONSTANT_8),
        (
            f.shader_buffer_int64_atomics,
            f12_bit::SHADER_BUFFER_INT64_ATOMICS,
        ),
        (
            f.shader_shared_int64_atomics,
            f12_bit::SHADER_SHARED_INT64_ATOMICS,
        ),
        (f.shader_float16, f12_bit::SHADER_FLOAT16),
        (f.shader_int8, f12_bit::SHADER_INT8),
        (f.descriptor_indexing, f12_bit::DESCRIPTOR_INDEXING),
        (
            f.shader_input_attachment_array_dynamic_indexing,
            f12_bit::SHADER_INPUT_ATTACHMENT_ARRAY_DYNAMIC_INDEXING,
        ),
        (
            f.shader_uniform_texel_buffer_array_dynamic_indexing,
            f12_bit::SHADER_UNIFORM_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING,
        ),
        (
            f.shader_storage_texel_buffer_array_dynamic_indexing,
            f12_bit::SHADER_STORAGE_TEXEL_BUFFER_ARRAY_DYNAMIC_INDEXING,
        ),
        (
            f.shader_uniform_buffer_array_non_uniform_indexing,
            f12_bit::SHADER_UNIFORM_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
        ),
        (
            f.shader_sampled_image_array_non_uniform_indexing,
            f12_bit::SHADER_SAMPLED_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
        ),
        (
            f.shader_storage_buffer_array_non_uniform_indexing,
            f12_bit::SHADER_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
        ),
        (
            f.shader_storage_image_array_non_uniform_indexing,
            f12_bit::SHADER_STORAGE_IMAGE_ARRAY_NON_UNIFORM_INDEXING,
        ),
        (
            f.shader_input_attachment_array_non_uniform_indexing,
            f12_bit::SHADER_INPUT_ATTACHMENT_ARRAY_NON_UNIFORM_INDEXING,
        ),
        (
            f.shader_uniform_texel_buffer_array_non_uniform_indexing,
            f12_bit::SHADER_UNIFORM_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
        ),
        (
            f.shader_storage_texel_buffer_array_non_uniform_indexing,
            f12_bit::SHADER_STORAGE_TEXEL_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
        ),
        (
            f.descriptor_binding_uniform_buffer_update_after_bind,
            f12_bit::DESCRIPTOR_BINDING_UNIFORM_BUFFER_UPDATE_AFTER_BIND,
        ),
        (
            f.descriptor_binding_sampled_image_update_after_bind,
            f12_bit::DESCRIPTOR_BINDING_SAMPLED_IMAGE_UPDATE_AFTER_BIND,
        ),
        (
            f.descriptor_binding_storage_image_update_after_bind,
            f12_bit::DESCRIPTOR_BINDING_STORAGE_IMAGE_UPDATE_AFTER_BIND,
        ),
        (
            f.descriptor_binding_storage_buffer_update_after_bind,
            f12_bit::DESCRIPTOR_BINDING_STORAGE_BUFFER_UPDATE_AFTER_BIND,
        ),
        (
            f.descriptor_binding_uniform_texel_buffer_update_after_bind,
            f12_bit::DESCRIPTOR_BINDING_UNIFORM_TEXEL_BUFFER_UPDATE_AFTER_BIND,
        ),
        (
            f.descriptor_binding_storage_texel_buffer_update_after_bind,
            f12_bit::DESCRIPTOR_BINDING_STORAGE_TEXEL_BUFFER_UPDATE_AFTER_BIND,
        ),
        (
            f.descriptor_binding_update_unused_while_pending,
            f12_bit::DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING,
        ),
        (
            f.descriptor_binding_partially_bound,
            f12_bit::DESCRIPTOR_BINDING_PARTIALLY_BOUND,
        ),
        (
            f.descriptor_binding_variable_descriptor_count,
            f12_bit::DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT,
        ),
        (
            f.runtime_descriptor_array,
            f12_bit::RUNTIME_DESCRIPTOR_ARRAY,
        ),
        (f.sampler_filter_minmax, f12_bit::SAMPLER_FILTER_MINMAX),
        (f.scalar_block_layout, f12_bit::SCALAR_BLOCK_LAYOUT),
        (
            f.uniform_buffer_standard_layout,
            f12_bit::UNIFORM_BUFFER_STANDARD_LAYOUT,
        ),
        (
            f.shader_subgroup_extended_types,
            f12_bit::SHADER_SUBGROUP_EXTENDED_TYPES,
        ),
        (
            f.separate_depth_stencil_layouts,
            f12_bit::SEPARATE_DEPTH_STENCIL_LAYOUTS,
        ),
        (f.host_query_reset, f12_bit::HOST_QUERY_RESET),
        (f.timeline_semaphore, f12_bit::TIMELINE_SEMAPHORE),
        (
            bda_ok && f.buffer_device_address,
            f12_bit::BUFFER_DEVICE_ADDRESS,
        ),
        (
            bda_ok && f.buffer_device_address_capture_replay,
            f12_bit::BUFFER_DEVICE_ADDRESS_CAPTURE_REPLAY,
        ),
        (f.vulkan_memory_model, f12_bit::VULKAN_MEMORY_MODEL),
        (
            f.vulkan_memory_model_device_scope,
            f12_bit::VULKAN_MEMORY_MODEL_DEVICE_SCOPE,
        ),
        (
            f.shader_output_viewport_index,
            f12_bit::SHADER_OUTPUT_VIEWPORT_INDEX,
        ),
        (f.shader_output_layer, f12_bit::SHADER_OUTPUT_LAYER),
        (
            f.subgroup_broadcast_dynamic_id,
            f12_bit::SUBGROUP_BROADCAST_DYNAMIC_ID,
        ),
        // imageless_framebuffer intentionally false (matches host VkDevice creation).
        (false, f12_bit::IMAGELESS_FRAMEBUFFER),
    ];
    for (v, bit) in pairs {
        if v {
            m |= bit;
        }
    }
    m
}

fn pack_features13_bits(f: &SupportedVulkan13Features) -> u32 {
    let mut m = 0u32;
    let pairs: [(bool, u32); 14] = [
        (f.robust_image_access, f13_bit::ROBUST_IMAGE_ACCESS),
        (f.inline_uniform_block, f13_bit::INLINE_UNIFORM_BLOCK),
        (
            f.descriptor_binding_inline_uniform_block_update_after_bind,
            f13_bit::DESCRIPTOR_BINDING_INLINE_UNIFORM_BLOCK_UPDATE_AFTER_BIND,
        ),
        // pipelineCreationCacheControl intentionally false: Helios creates pipelines asynchronously
        // with zero RTT, so synchronous `FAIL_ON_PIPELINE_COMPILE_REQUIRED` probes are not advertised.
        (false, f13_bit::PIPELINE_CREATION_CACHE_CONTROL),
        (f.private_data, f13_bit::PRIVATE_DATA),
        (
            f.shader_demote_to_helper_invocation,
            f13_bit::SHADER_DEMOTE_TO_HELPER_INVOCATION,
        ),
        (
            f.shader_terminate_invocation,
            f13_bit::SHADER_TERMINATE_INVOCATION,
        ),
        (f.subgroup_size_control, f13_bit::SUBGROUP_SIZE_CONTROL),
        (f.compute_full_subgroups, f13_bit::COMPUTE_FULL_SUBGROUPS),
        (f.synchronization2, f13_bit::SYNCHRONIZATION2),
        (
            f.shader_zero_initialize_workgroup_memory,
            f13_bit::SHADER_ZERO_INITIALIZE_WORKGROUP_MEMORY,
        ),
        (f.dynamic_rendering, f13_bit::DYNAMIC_RENDERING),
        (
            f.shader_integer_dot_product,
            f13_bit::SHADER_INTEGER_DOT_PRODUCT,
        ),
        (f.maintenance4, f13_bit::MAINTENANCE4),
    ];
    for (v, bit) in pairs {
        if v {
            m |= bit;
        }
    }
    m
}

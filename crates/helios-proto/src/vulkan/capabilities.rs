//! `PhysicalDeviceSnapshot`, extension feature snapshots, and `BufferMemoryReqTable`.

use crate::codec::{BinReader, BinWriter, ProtoError};

// ---------------------------------------------------------------------------
// 2. PhysicalDeviceSnapshot & BufferMemoryReqTable (Spec 03 §1.2 & §2.1.3)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct QueueFamilySnapshot {
    pub queue_flags: u32,
    pub queue_count: u32,
    pub timestamp_valid_bits: u32,
    pub min_image_transfer_granularity: [u32; 3],
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryTypeSnapshot {
    pub property_flags: u32,
    pub heap_index: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryHeapSnapshot {
    pub size: u64,
    pub flags: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FormatPropertiesEntry {
    pub format: i32,
    pub linear_tiling_features: u32,
    pub optimal_tiling_features: u32,
    pub buffer_features: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExtensionSnapshot {
    pub name: String,
    pub spec_version: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DescriptorIndexingLimitsSnapshot {
    pub max_update_after_bind_descriptors_in_all_pools: u32,
    pub max_per_stage_descriptor_update_after_bind_samplers: u32,
    pub max_per_stage_descriptor_update_after_bind_uniform_buffers: u32,
    pub max_per_stage_descriptor_update_after_bind_storage_buffers: u32,
    pub max_per_stage_descriptor_update_after_bind_sampled_images: u32,
    pub max_per_stage_descriptor_update_after_bind_storage_images: u32,
    pub max_per_stage_descriptor_update_after_bind_input_attachments: u32,
    pub max_per_stage_update_after_bind_resources: u32,
    pub max_descriptor_set_update_after_bind_samplers: u32,
    pub max_descriptor_set_update_after_bind_uniform_buffers: u32,
    pub max_descriptor_set_update_after_bind_uniform_buffers_dynamic: u32,
    pub max_descriptor_set_update_after_bind_storage_buffers: u32,
    pub max_descriptor_set_update_after_bind_storage_buffers_dynamic: u32,
    pub max_descriptor_set_update_after_bind_sampled_images: u32,
    pub max_descriptor_set_update_after_bind_storage_images: u32,
    pub max_descriptor_set_update_after_bind_input_attachments: u32,
}

impl DescriptorIndexingLimitsSnapshot {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_u32(self.max_update_after_bind_descriptors_in_all_pools);
        w.write_u32(self.max_per_stage_descriptor_update_after_bind_samplers);
        w.write_u32(self.max_per_stage_descriptor_update_after_bind_uniform_buffers);
        w.write_u32(self.max_per_stage_descriptor_update_after_bind_storage_buffers);
        w.write_u32(self.max_per_stage_descriptor_update_after_bind_sampled_images);
        w.write_u32(self.max_per_stage_descriptor_update_after_bind_storage_images);
        w.write_u32(self.max_per_stage_descriptor_update_after_bind_input_attachments);
        w.write_u32(self.max_per_stage_update_after_bind_resources);
        w.write_u32(self.max_descriptor_set_update_after_bind_samplers);
        w.write_u32(self.max_descriptor_set_update_after_bind_uniform_buffers);
        w.write_u32(self.max_descriptor_set_update_after_bind_uniform_buffers_dynamic);
        w.write_u32(self.max_descriptor_set_update_after_bind_storage_buffers);
        w.write_u32(self.max_descriptor_set_update_after_bind_storage_buffers_dynamic);
        w.write_u32(self.max_descriptor_set_update_after_bind_sampled_images);
        w.write_u32(self.max_descriptor_set_update_after_bind_storage_images);
        w.write_u32(self.max_descriptor_set_update_after_bind_input_attachments);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            max_update_after_bind_descriptors_in_all_pools: r.read_u32()?,
            max_per_stage_descriptor_update_after_bind_samplers: r.read_u32()?,
            max_per_stage_descriptor_update_after_bind_uniform_buffers: r.read_u32()?,
            max_per_stage_descriptor_update_after_bind_storage_buffers: r.read_u32()?,
            max_per_stage_descriptor_update_after_bind_sampled_images: r.read_u32()?,
            max_per_stage_descriptor_update_after_bind_storage_images: r.read_u32()?,
            max_per_stage_descriptor_update_after_bind_input_attachments: r.read_u32()?,
            max_per_stage_update_after_bind_resources: r.read_u32()?,
            max_descriptor_set_update_after_bind_samplers: r.read_u32()?,
            max_descriptor_set_update_after_bind_uniform_buffers: r.read_u32()?,
            max_descriptor_set_update_after_bind_uniform_buffers_dynamic: r.read_u32()?,
            max_descriptor_set_update_after_bind_storage_buffers: r.read_u32()?,
            max_descriptor_set_update_after_bind_storage_buffers_dynamic: r.read_u32()?,
            max_descriptor_set_update_after_bind_sampled_images: r.read_u32()?,
            max_descriptor_set_update_after_bind_storage_images: r.read_u32()?,
            max_descriptor_set_update_after_bind_input_attachments: r.read_u32()?,
        })
    }
}

/// Host-probed extension feature flags mirrored 1:1 from the physical GPU into `PhysicalDeviceSnapshot`
/// so the guest ICD never advertises a feature that the host `VkDevice` did not probe and enable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostExtensionFeaturesSnapshot {
    // EDS2 (VK_EXT_extended_dynamic_state2)
    pub eds2: bool,
    pub eds2_logic_op: bool,
    pub eds2_patch_control_points: bool,
    // EDS3 (VK_EXT_extended_dynamic_state3) — 32-bit bitmask matching enabled EDS3 features
    pub eds3_mask: u32,
    // Maintenance5 & Maintenance6
    pub maintenance5: bool,
    pub maintenance6: bool,
    // Vertex attribute divisor (VK_KHR_vertex_attribute_divisor / EXT)
    pub vertex_attribute_instance_rate_divisor: bool,
    pub vertex_attribute_instance_rate_zero_divisor: bool,
    // Line rasterization (VK_KHR_line_rasterization / EXT)
    pub rectangular_lines: bool,
    pub bresenham_lines: bool,
    pub smooth_lines: bool,
    pub stippled_rectangular_lines: bool,
    pub stippled_bresenham_lines: bool,
    pub stippled_smooth_lines: bool,
    // Depth clip enable / depth clip control / provoking vertex / barycentric / color write / transform feedback
    pub depth_clip_enable: bool,
    pub depth_clip_control: bool,
    pub provoking_vertex_last: bool,
    pub transform_feedback_preserves_provoking_vertex: bool,
    pub fragment_shader_barycentric: bool,
    pub color_write_enable: bool,
    pub transform_feedback: bool,
    pub geometry_streams: bool,
    pub custom_border_color: bool,
    pub custom_border_color_without_format: bool,
    pub border_color_swizzle: bool,
    pub border_color_swizzle_from_image: bool,
    pub image_2d_view_of_3d: bool,
    pub sampler_2d_view_of_3d: bool,
    pub image_view_min_lod: bool,
    pub attachment_feedback_loop_layout: bool,
    pub dynamic_rendering_local_read: bool,
    pub primitive_topology_list_restart: bool,
    pub format_a4r4g4b4: bool,
    pub format_a4b4g4r4: bool,
    pub mutable_descriptor_type: bool,
    pub compute_full_subgroups: bool,
    pub multiview_geometry_shader: bool,
    pub multiview_tessellation_shader: bool,
    pub uniform_and_storage_buffer_16bit_access: bool,
    pub storage_push_constant_16: bool,
}

/// Bit positions for `HostExtensionFeaturesSnapshot::eds3_mask`.
pub mod eds3_bit {
    pub const POLYGON_MODE: u32 = 1 << 0;
    pub const RASTERIZATION_SAMPLES: u32 = 1 << 1;
    pub const SAMPLE_MASK: u32 = 1 << 2;
    pub const ALPHA_TO_COVERAGE_ENABLE: u32 = 1 << 3;
    pub const ALPHA_TO_ONE_ENABLE: u32 = 1 << 4;
    pub const LOGIC_OP_ENABLE: u32 = 1 << 5;
    pub const COLOR_BLEND_ENABLE: u32 = 1 << 6;
    pub const COLOR_BLEND_EQUATION: u32 = 1 << 7;
    pub const COLOR_WRITE_MASK: u32 = 1 << 8;
    pub const DEPTH_CLAMP_ENABLE: u32 = 1 << 9;
    pub const DEPTH_CLIP_ENABLE: u32 = 1 << 10;
    pub const PROVOKING_VERTEX_MODE: u32 = 1 << 11;
    pub const LINE_RASTERIZATION_MODE: u32 = 1 << 12;
    pub const LINE_STIPPLE_ENABLE: u32 = 1 << 13;
    pub const DEPTH_CLIP_NEGATIVE_ONE_TO_ONE: u32 = 1 << 14;
    pub const TESSELLATION_DOMAIN_ORIGIN: u32 = 1 << 15;
    pub const RASTERIZATION_STREAM: u32 = 1 << 16;
}

impl HostExtensionFeaturesSnapshot {
    pub fn pack_flags(&self) -> u64 {
        let mut f = 0u64;
        let bits = [
            self.eds2,
            self.eds2_logic_op,
            self.eds2_patch_control_points,
            self.maintenance5,
            self.maintenance6,
            self.vertex_attribute_instance_rate_divisor,
            self.vertex_attribute_instance_rate_zero_divisor,
            self.rectangular_lines,
            self.bresenham_lines,
            self.smooth_lines,
            self.stippled_rectangular_lines,
            self.stippled_bresenham_lines,
            self.stippled_smooth_lines,
            self.depth_clip_enable,
            self.depth_clip_control,
            self.provoking_vertex_last,
            self.transform_feedback_preserves_provoking_vertex,
            self.fragment_shader_barycentric,
            self.color_write_enable,
            self.transform_feedback,
            self.geometry_streams,
            self.custom_border_color,
            self.custom_border_color_without_format,
            self.border_color_swizzle,
            self.border_color_swizzle_from_image,
            self.image_2d_view_of_3d,
            self.sampler_2d_view_of_3d,
            self.image_view_min_lod,
            self.attachment_feedback_loop_layout,
            self.dynamic_rendering_local_read,
            self.primitive_topology_list_restart,
            self.format_a4r4g4b4,
            self.format_a4b4g4r4,
            self.mutable_descriptor_type,
            self.compute_full_subgroups,
            self.multiview_geometry_shader,
            self.multiview_tessellation_shader,
            self.uniform_and_storage_buffer_16bit_access,
            self.storage_push_constant_16,
        ];
        for (i, &b) in bits.iter().enumerate() {
            if b {
                f |= 1u64 << i;
            }
        }
        f
    }

    pub fn unpack(flags: u64, eds3_mask: u32) -> Self {
        let b = |i: u32| ((flags >> i) & 1) != 0;
        Self {
            eds2: b(0),
            eds2_logic_op: b(1),
            eds2_patch_control_points: b(2),
            eds3_mask,
            maintenance5: b(3),
            maintenance6: b(4),
            vertex_attribute_instance_rate_divisor: b(5),
            vertex_attribute_instance_rate_zero_divisor: b(6),
            rectangular_lines: b(7),
            bresenham_lines: b(8),
            smooth_lines: b(9),
            stippled_rectangular_lines: b(10),
            stippled_bresenham_lines: b(11),
            stippled_smooth_lines: b(12),
            depth_clip_enable: b(13),
            depth_clip_control: b(14),
            provoking_vertex_last: b(15),
            transform_feedback_preserves_provoking_vertex: b(16),
            fragment_shader_barycentric: b(17),
            color_write_enable: b(18),
            transform_feedback: b(19),
            geometry_streams: b(20),
            custom_border_color: b(21),
            custom_border_color_without_format: b(22),
            border_color_swizzle: b(23),
            border_color_swizzle_from_image: b(24),
            image_2d_view_of_3d: b(25),
            sampler_2d_view_of_3d: b(26),
            image_view_min_lod: b(27),
            attachment_feedback_loop_layout: b(28),
            dynamic_rendering_local_read: b(29),
            primitive_topology_list_restart: b(30),
            format_a4r4g4b4: b(31),
            format_a4b4g4r4: b(32),
            mutable_descriptor_type: b(33),
            compute_full_subgroups: b(34),
            multiview_geometry_shader: b(35),
            multiview_tessellation_shader: b(36),
            uniform_and_storage_buffer_16bit_access: b(37),
            storage_push_constant_16: b(38),
        }
    }

    pub fn encode(&self, w: &mut BinWriter) {
        w.write_u64(self.pack_flags());
        w.write_u32(self.eds3_mask);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let flags = r.read_u64()?;
        let eds3_mask = r.read_u32()?;
        Ok(Self::unpack(flags, eds3_mask))
    }
}

/// Complete physical device snapshot sent once at instance/context creation (`Class A` local cache).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PhysicalDeviceSnapshot {
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: i32,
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
    pub min_imported_host_pointer_alignment: u64,
    pub robust_ubo_access_size_alignment: u64,
    pub robust_ssbo_access_size_alignment: u64,
    pub coherent_shm_enabled: bool,
    pub coherent_shm_memory_type_index: u32,
    pub bda_supported: bool,
    pub robustness2_enabled: bool,
    pub queue_families: Vec<QueueFamilySnapshot>,
    pub memory_types: Vec<MemoryTypeSnapshot>,
    pub memory_heaps: Vec<MemoryHeapSnapshot>,
    pub format_properties: Vec<FormatPropertiesEntry>,
    pub supported_extensions: Vec<ExtensionSnapshot>,
    /// Optional raw `VkPhysicalDeviceLimits` byte blob for exact 1:1 guest reporting.
    pub raw_limits_bytes: Vec<u8>,
    /// Host-probed Vulkan 1.2 / `VK_EXT_descriptor_indexing` limits (multi-vendor).
    pub descriptor_indexing_limits: DescriptorIndexingLimitsSnapshot,
    /// Host-probed extension feature booleans mirrored into `vkGetPhysicalDeviceFeatures2`.
    pub ext_features: HostExtensionFeaturesSnapshot,
}

impl PhysicalDeviceSnapshot {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_u32(self.api_version);
        w.write_u32(self.driver_version);
        w.write_u32(self.vendor_id);
        w.write_u32(self.device_id);
        w.write_i32(self.device_type);
        w.write_str(&self.device_name)?;
        w.write_raw_bytes(&self.pipeline_cache_uuid);
        w.write_raw_bytes(&self.device_uuid);
        w.write_i32(self.driver_id);
        w.write_str(&self.driver_name)?;
        w.write_str(&self.driver_info)?;
        w.write_raw_bytes(&self.conformance_version);
        w.write_u32(self.subgroup_size);
        w.write_f32(self.timestamp_period);
        w.write_u32(self.max_memory_allocation_count);
        w.write_u64(self.min_memory_map_alignment);
        w.write_u64(self.min_uniform_buffer_offset_alignment);
        w.write_u64(self.min_storage_buffer_offset_alignment);
        w.write_u64(self.min_imported_host_pointer_alignment);
        w.write_u64(self.robust_ubo_access_size_alignment);
        w.write_u64(self.robust_ssbo_access_size_alignment);
        w.write_bool(self.coherent_shm_enabled);
        w.write_u32(self.coherent_shm_memory_type_index);
        w.write_bool(self.bda_supported);
        w.write_bool(self.robustness2_enabled);

        w.write_slice_with(&self.queue_families, |w, q| {
            w.write_u32(q.queue_flags);
            w.write_u32(q.queue_count);
            w.write_u32(q.timestamp_valid_bits);
            for d in q.min_image_transfer_granularity {
                w.write_u32(d);
            }
            Ok(())
        })?;
        w.write_slice_with(&self.memory_types, |w, m| {
            w.write_u32(m.property_flags);
            w.write_u32(m.heap_index);
            Ok(())
        })?;
        w.write_slice_with(&self.memory_heaps, |w, h| {
            w.write_u64(h.size);
            w.write_u32(h.flags);
            Ok(())
        })?;
        w.write_slice_with(&self.format_properties, |w, f| {
            w.write_i32(f.format);
            w.write_u32(f.linear_tiling_features);
            w.write_u32(f.optimal_tiling_features);
            w.write_u32(f.buffer_features);
            Ok(())
        })?;
        w.write_slice_with(&self.supported_extensions, |w, e| {
            w.write_str(&e.name)?;
            w.write_u32(e.spec_version);
            Ok(())
        })?;
        w.write_bytes(&self.raw_limits_bytes)?;
        self.descriptor_indexing_limits.encode(w);
        self.ext_features.encode(w);
        Ok(())
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            api_version: r.read_u32()?,
            driver_version: r.read_u32()?,
            vendor_id: r.read_u32()?,
            device_id: r.read_u32()?,
            device_type: r.read_i32()?,
            device_name: r.read_str_capped(256)?.to_owned(),
            pipeline_cache_uuid: r.read_array::<16>()?,
            device_uuid: r.read_array::<16>()?,
            driver_id: r.read_i32()?,
            driver_name: r.read_str_capped(256)?.to_owned(),
            driver_info: r.read_str_capped(256)?.to_owned(),
            conformance_version: r.read_array::<4>()?,
            subgroup_size: r.read_u32()?,
            timestamp_period: r.read_f32()?,
            max_memory_allocation_count: r.read_u32()?,
            min_memory_map_alignment: r.read_u64()?,
            min_uniform_buffer_offset_alignment: r.read_u64()?,
            min_storage_buffer_offset_alignment: r.read_u64()?,
            min_imported_host_pointer_alignment: r.read_u64()?,
            robust_ubo_access_size_alignment: r.read_u64()?,
            robust_ssbo_access_size_alignment: r.read_u64()?,
            coherent_shm_enabled: r.read_bool()?,
            coherent_shm_memory_type_index: r.read_u32()?,
            bda_supported: r.read_bool()?,
            robustness2_enabled: r.read_bool()?,
            queue_families: r.read_vec_capped(64, |r| {
                Ok(QueueFamilySnapshot {
                    queue_flags: r.read_u32()?,
                    queue_count: r.read_u32()?,
                    timestamp_valid_bits: r.read_u32()?,
                    min_image_transfer_granularity: [r.read_u32()?, r.read_u32()?, r.read_u32()?],
                })
            })?,
            memory_types: r.read_vec_capped(32, |r| {
                Ok(MemoryTypeSnapshot {
                    property_flags: r.read_u32()?,
                    heap_index: r.read_u32()?,
                })
            })?,
            memory_heaps: r.read_vec_capped(16, |r| {
                Ok(MemoryHeapSnapshot {
                    size: r.read_u64()?,
                    flags: r.read_u32()?,
                })
            })?,
            format_properties: r.read_vec_capped(1024, |r| {
                Ok(FormatPropertiesEntry {
                    format: r.read_i32()?,
                    linear_tiling_features: r.read_u32()?,
                    optimal_tiling_features: r.read_u32()?,
                    buffer_features: r.read_u32()?,
                })
            })?,
            supported_extensions: r.read_vec_capped(1024, |r| {
                Ok(ExtensionSnapshot {
                    name: r.read_str_capped(256)?.to_owned(),
                    spec_version: r.read_u32()?,
                })
            })?,
            raw_limits_bytes: r.read_bytes_capped(4096)?.to_vec(),
            descriptor_indexing_limits: if r.remaining() > 0 {
                DescriptorIndexingLimitsSnapshot::decode(r)?
            } else {
                DescriptorIndexingLimitsSnapshot::default()
            },
            ext_features: if r.remaining() > 0 {
                HostExtensionFeaturesSnapshot::decode(r)?
            } else {
                HostExtensionFeaturesSnapshot::default()
            },
        })
    }
}

/// Entry in `BufferMemoryReqTable` probed at `vkCreateDevice` with `size = 1` and `size = 4097`
/// (Spec 03 §2.1.3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BufferMemoryReqEntry {
    pub usage_mask: u32,
    pub alignment: u64,
    pub size_granularity: u64,
    pub memory_type_bits: u32,
    pub sync_fallback: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BufferMemoryReqTable {
    pub entries: Vec<BufferMemoryReqEntry>,
    pub max_coherent_buffer_alignment: u64,
    pub min_memory_map_alignment: u64,
}

impl BufferMemoryReqTable {
    /// Attempts a local O(1) Class A lookup for `vkGetBufferMemoryRequirements`.
    /// Returns `Some((aligned_size, alignment, memory_type_bits))` on a verified linear entry,
    /// or `None` if `SyncFallback` or unknown usage mask (forcing Class C Sync).
    pub fn lookup_local(&self, usage_mask: u32, requested_size: u64) -> Option<(u64, u64, u32)> {
        let mut combined_align = 1u64;
        let mut combined_gran = 1u64;
        let mut combined_bits = u32::MAX;
        let mut matched_mask = 0u32;

        for e in &self.entries {
            if (usage_mask & e.usage_mask) != 0 {
                if e.sync_fallback
                    || !e.alignment.is_power_of_two()
                    || !e.size_granularity.is_power_of_two()
                {
                    return None;
                }
                combined_align = combined_align.max(e.alignment);
                combined_gran = combined_gran.max(e.size_granularity);
                combined_bits &= e.memory_type_bits;
                matched_mask |= e.usage_mask;
            }
        }
        // If any requested usage bit wasn't covered by the probed table, fall back to Class C Sync.
        if (usage_mask & !matched_mask) != 0 || combined_bits == 0 {
            return None;
        }
        let aligned_size =
            requested_size.max(1).checked_add(combined_gran - 1)? & !(combined_gran - 1);
        Some((aligned_size, combined_align, combined_bits))
    }

    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_u64(self.max_coherent_buffer_alignment);
        w.write_u64(self.min_memory_map_alignment);
        w.write_slice_with(&self.entries, |w, e| {
            w.write_u32(e.usage_mask);
            w.write_u64(e.alignment);
            w.write_u64(e.size_granularity);
            w.write_u32(e.memory_type_bits);
            w.write_bool(e.sync_fallback);
            Ok(())
        })
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let max_coherent_buffer_alignment = r.read_u64()?;
        let min_memory_map_alignment = r.read_u64()?;
        let entries = r.read_vec_capped(128, |r| {
            Ok(BufferMemoryReqEntry {
                usage_mask: r.read_u32()?,
                alignment: r.read_u64()?,
                size_granularity: r.read_u64()?,
                memory_type_bits: r.read_u32()?,
                sync_fallback: r.read_bool()?,
            })
        })?;
        Ok(Self {
            entries,
            max_coherent_buffer_alignment,
            min_memory_map_alignment,
        })
    }
}

//! `PhysicalDeviceSnapshot`, extension feature snapshots, and `BufferMemoryReqTable`.

mod ext_features;
mod feature_bits;
mod props;

pub use ext_features::*;
pub use feature_bits::*;
pub use props::*;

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
    pub linear_tiling_features: u64,
    pub optimal_tiling_features: u64,
    pub buffer_features: u64,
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

/// Pre-probed Class A sparse image format properties for `(format, image_type, samples)`
/// under `VK_IMAGE_TILING_OPTIMAL` (only non-empty entries are serialized).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SparseImageFormatEntry {
    pub format: i32,
    pub image_type: i32,
    pub samples: u32,
    pub properties: Vec<super::sparse::SparseImageFormatPropsDesc>,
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
    /// Host `VkPhysicalDeviceIDProperties::driverUUID`.
    pub driver_uuid: [u8; 16],
    /// Exact host-enabled core Vulkan 1.0/1.1/1.2/1.3 feature bitmasks (`f10_bit`..`f13_bit`).
    pub has_core_feature_bits: bool,
    pub features10_bits: u64,
    pub features11_bits: u32,
    pub features12_bits: u64,
    pub features13_bits: u32,
    pub sparse_properties: SparsePropertiesSnapshot,
    pub subgroup_properties: SubgroupPropertiesSnapshot,
    pub float_controls_properties: FloatControlsPropertiesSnapshot,
    pub conservative_rasterization_properties: ConservativeRasterizationPropertiesSnapshot,
    pub fragment_shading_rate_properties: FragmentShadingRatePropertiesSnapshot,
    pub mesh_shader_properties: MeshShaderPropertiesSnapshot,
    pub ray_tracing: crate::vulkan::ray_tracing::RayTracingSnapshot,
    pub sparse_image_format_properties: Vec<SparseImageFormatEntry>,
    pub calibrateable_time_domains: Vec<i32>,
    /// Host `VkPhysicalDeviceExtendedDynamicState3PropertiesEXT::dynamicPrimitiveTopologyUnrestricted`.
    pub dynamic_primitive_topology_unrestricted: bool,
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
            w.write_u64(f.linear_tiling_features);
            w.write_u64(f.optimal_tiling_features);
            w.write_u64(f.buffer_features);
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
        w.write_raw_bytes(&self.driver_uuid);
        w.write_bool(self.has_core_feature_bits);
        w.write_u64(self.features10_bits);
        w.write_u32(self.features11_bits);
        w.write_u64(self.features12_bits);
        w.write_u32(self.features13_bits);
        self.sparse_properties.encode(w);
        self.subgroup_properties.encode(w);
        self.float_controls_properties.encode(w);
        self.conservative_rasterization_properties.encode(w);
        self.fragment_shading_rate_properties.encode(w)?;
        self.mesh_shader_properties.encode(w);
        self.ray_tracing.encode(w);
        w.write_slice_with(&self.sparse_image_format_properties, |w, e| {
            w.write_i32(e.format);
            w.write_i32(e.image_type);
            w.write_u32(e.samples);
            w.write_slice_with(&e.properties, |w, p| {
                p.encode(w);
                Ok(())
            })
        })?;
        w.write_slice_with(&self.calibrateable_time_domains, |w, &d| {
            w.write_i32(d);
            Ok(())
        })?;
        w.write_bool(self.dynamic_primitive_topology_unrestricted);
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
                    linear_tiling_features: r.read_u64()?,
                    optimal_tiling_features: r.read_u64()?,
                    buffer_features: r.read_u64()?,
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
            driver_uuid: if r.remaining() >= 16 {
                r.read_array::<16>()?
            } else {
                [0u8; 16]
            },
            has_core_feature_bits: if r.remaining() > 0 {
                r.read_bool()?
            } else {
                false
            },
            features10_bits: if r.remaining() >= 8 { r.read_u64()? } else { 0 },
            features11_bits: if r.remaining() >= 4 { r.read_u32()? } else { 0 },
            features12_bits: if r.remaining() >= 8 { r.read_u64()? } else { 0 },
            features13_bits: if r.remaining() >= 4 { r.read_u32()? } else { 0 },
            sparse_properties: if r.remaining() > 0 {
                SparsePropertiesSnapshot::decode(r)?
            } else {
                SparsePropertiesSnapshot::default()
            },
            subgroup_properties: if r.remaining() > 0 {
                SubgroupPropertiesSnapshot::decode(r)?
            } else {
                SubgroupPropertiesSnapshot::default()
            },
            float_controls_properties: if r.remaining() > 0 {
                FloatControlsPropertiesSnapshot::decode(r)?
            } else {
                FloatControlsPropertiesSnapshot::default()
            },
            conservative_rasterization_properties: if r.remaining() > 0 {
                ConservativeRasterizationPropertiesSnapshot::decode(r)?
            } else {
                ConservativeRasterizationPropertiesSnapshot::default()
            },
            fragment_shading_rate_properties: if r.remaining() > 0 {
                FragmentShadingRatePropertiesSnapshot::decode(r)?
            } else {
                FragmentShadingRatePropertiesSnapshot::default()
            },
            mesh_shader_properties: if r.remaining() > 0 {
                MeshShaderPropertiesSnapshot::decode(r)?
            } else {
                MeshShaderPropertiesSnapshot::default()
            },
            ray_tracing: if r.remaining() > 0 {
                crate::vulkan::ray_tracing::RayTracingSnapshot::decode(r)?
            } else {
                crate::vulkan::ray_tracing::RayTracingSnapshot::default()
            },
            sparse_image_format_properties: if r.remaining() > 0 {
                r.read_vec_capped(4096, |r| {
                    Ok(SparseImageFormatEntry {
                        format: r.read_i32()?,
                        image_type: r.read_i32()?,
                        samples: r.read_u32()?,
                        properties: r.read_vec_capped(
                            64,
                            super::sparse::SparseImageFormatPropsDesc::decode,
                        )?,
                    })
                })?
            } else {
                Vec::new()
            },
            calibrateable_time_domains: if r.remaining() > 0 {
                r.read_vec_capped(32, |r| r.read_i32())?
            } else {
                Vec::new()
            },
            dynamic_primitive_topology_unrestricted: if r.remaining() > 0 {
                r.read_bool()?
            } else {
                false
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

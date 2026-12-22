//! Sub-snapshots for sparse, subgroup, float controls, conservative rasterization, FSR, and mesh shaders.

use crate::codec::{BinReader, BinWriter, ProtoError};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SparsePropertiesSnapshot {
    pub residency_standard_2d_block_shape: bool,
    pub residency_standard_2d_multisample_block_shape: bool,
    pub residency_standard_3d_block_shape: bool,
    pub residency_aligned_mip_size: bool,
    pub residency_non_resident_strict: bool,
}

impl SparsePropertiesSnapshot {
    pub fn encode(&self, w: &mut BinWriter) {
        let mut mask = 0u8;
        if self.residency_standard_2d_block_shape {
            mask |= 1 << 0;
        }
        if self.residency_standard_2d_multisample_block_shape {
            mask |= 1 << 1;
        }
        if self.residency_standard_3d_block_shape {
            mask |= 1 << 2;
        }
        if self.residency_aligned_mip_size {
            mask |= 1 << 3;
        }
        if self.residency_non_resident_strict {
            mask |= 1 << 4;
        }
        w.write_u8(mask);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let m = r.read_u8()?;
        Ok(Self {
            residency_standard_2d_block_shape: (m & (1 << 0)) != 0,
            residency_standard_2d_multisample_block_shape: (m & (1 << 1)) != 0,
            residency_standard_3d_block_shape: (m & (1 << 2)) != 0,
            residency_aligned_mip_size: (m & (1 << 3)) != 0,
            residency_non_resident_strict: (m & (1 << 4)) != 0,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SubgroupPropertiesSnapshot {
    pub subgroup_size: u32,
    pub supported_stages: u32,
    pub supported_operations: u32,
    pub quad_operations_in_all_stages: bool,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub max_compute_workgroup_subgroups: u32,
    pub required_subgroup_size_stages: u32,
}

impl SubgroupPropertiesSnapshot {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_u32(self.subgroup_size);
        w.write_u32(self.supported_stages);
        w.write_u32(self.supported_operations);
        w.write_bool(self.quad_operations_in_all_stages);
        w.write_u32(self.min_subgroup_size);
        w.write_u32(self.max_subgroup_size);
        w.write_u32(self.max_compute_workgroup_subgroups);
        w.write_u32(self.required_subgroup_size_stages);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            subgroup_size: r.read_u32()?,
            supported_stages: r.read_u32()?,
            supported_operations: r.read_u32()?,
            quad_operations_in_all_stages: r.read_bool()?,
            min_subgroup_size: r.read_u32()?,
            max_subgroup_size: r.read_u32()?,
            max_compute_workgroup_subgroups: r.read_u32()?,
            required_subgroup_size_stages: r.read_u32()?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FloatControlsPropertiesSnapshot {
    pub denorm_behavior_independence: i32,
    pub rounding_mode_independence: i32,
    /// Bitmask of the 15 `VkPhysicalDeviceFloatControlsProperties` booleans:
    /// 0..3: signed_zero_inf_nan_preserve (f16, f32, f64),
    /// 3..6: denorm_preserve (f16, f32, f64),
    /// 6..9: denorm_flush_to_zero (f16, f32, f64),
    /// 9..12: rounding_mode_rte (f16, f32, f64),
    /// 12..15: rounding_mode_rtz (f16, f32, f64).
    pub flags: u32,
}

impl FloatControlsPropertiesSnapshot {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_i32(self.denorm_behavior_independence);
        w.write_i32(self.rounding_mode_independence);
        w.write_u32(self.flags);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            denorm_behavior_independence: r.read_i32()?,
            rounding_mode_independence: r.read_i32()?,
            flags: r.read_u32()?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ConservativeRasterizationPropertiesSnapshot {
    pub primitive_overestimation_size: f32,
    pub max_extra_primitive_overestimation_size: f32,
    pub extra_primitive_overestimation_size_granularity: f32,
    /// Bitmask of the 6 `VkPhysicalDeviceConservativeRasterizationPropertiesEXT` booleans.
    pub flags: u32,
}

impl ConservativeRasterizationPropertiesSnapshot {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_f32(self.primitive_overestimation_size);
        w.write_f32(self.max_extra_primitive_overestimation_size);
        w.write_f32(self.extra_primitive_overestimation_size_granularity);
        w.write_u32(self.flags);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            primitive_overestimation_size: r.read_f32()?,
            max_extra_primitive_overestimation_size: r.read_f32()?,
            extra_primitive_overestimation_size_granularity: r.read_f32()?,
            flags: r.read_u32()?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FragmentShadingRateEntry {
    pub sample_counts: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FragmentShadingRatePropertiesSnapshot {
    pub min_attachment_texel_size: [u32; 2],
    pub max_attachment_texel_size: [u32; 2],
    pub max_attachment_texel_size_aspect_ratio: u32,
    pub max_fragment_size: [u32; 2],
    pub max_fragment_size_aspect_ratio: u32,
    pub max_coverage_samples: u32,
    pub max_rasterization_samples: u32,
    /// Bitmask of the 10 `VkPhysicalDeviceFragmentShadingRatePropertiesKHR` booleans.
    pub flags: u32,
    pub supported_rates: Vec<FragmentShadingRateEntry>,
}

impl FragmentShadingRatePropertiesSnapshot {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_u32(self.min_attachment_texel_size[0]);
        w.write_u32(self.min_attachment_texel_size[1]);
        w.write_u32(self.max_attachment_texel_size[0]);
        w.write_u32(self.max_attachment_texel_size[1]);
        w.write_u32(self.max_attachment_texel_size_aspect_ratio);
        w.write_u32(self.max_fragment_size[0]);
        w.write_u32(self.max_fragment_size[1]);
        w.write_u32(self.max_fragment_size_aspect_ratio);
        w.write_u32(self.max_coverage_samples);
        w.write_u32(self.max_rasterization_samples);
        w.write_u32(self.flags);
        w.write_slice_with(&self.supported_rates, |w, r| {
            w.write_u32(r.sample_counts);
            w.write_u32(r.width);
            w.write_u32(r.height);
            Ok(())
        })
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            min_attachment_texel_size: [r.read_u32()?, r.read_u32()?],
            max_attachment_texel_size: [r.read_u32()?, r.read_u32()?],
            max_attachment_texel_size_aspect_ratio: r.read_u32()?,
            max_fragment_size: [r.read_u32()?, r.read_u32()?],
            max_fragment_size_aspect_ratio: r.read_u32()?,
            max_coverage_samples: r.read_u32()?,
            max_rasterization_samples: r.read_u32()?,
            flags: r.read_u32()?,
            supported_rates: r.read_vec_capped(64, |r| {
                Ok(FragmentShadingRateEntry {
                    sample_counts: r.read_u32()?,
                    width: r.read_u32()?,
                    height: r.read_u32()?,
                })
            })?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshShaderPropertiesSnapshot {
    pub max_task_work_group_total_count: u32,
    pub max_task_work_group_count: [u32; 3],
    pub max_task_work_group_invocations: u32,
    pub max_task_work_group_size: [u32; 3],
    pub max_task_payload_size: u32,
    pub max_task_shared_memory_size: u32,
    pub max_task_payload_and_shared_memory_size: u32,
    pub max_mesh_work_group_total_count: u32,
    pub max_mesh_work_group_count: [u32; 3],
    pub max_mesh_work_group_invocations: u32,
    pub max_mesh_work_group_size: [u32; 3],
    pub max_mesh_shared_memory_size: u32,
    pub max_mesh_payload_and_shared_memory_size: u32,
    pub max_mesh_output_memory_size: u32,
    pub max_mesh_payload_and_output_memory_size: u32,
    pub max_mesh_output_components: u32,
    pub max_mesh_output_vertices: u32,
    pub max_mesh_output_primitives: u32,
    pub max_mesh_output_layers: u32,
    pub max_mesh_multiview_view_count: u32,
    pub mesh_output_per_vertex_granularity: u32,
    pub mesh_output_per_primitive_granularity: u32,
    pub max_preferred_task_work_group_invocations: u32,
    pub max_preferred_mesh_work_group_invocations: u32,
    /// Bitmask of the 4 preference booleans (local vertex/prim output, compact vertex/prim output).
    pub pref_flags: u8,
}

impl MeshShaderPropertiesSnapshot {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_u32(self.max_task_work_group_total_count);
        for v in self.max_task_work_group_count {
            w.write_u32(v);
        }
        w.write_u32(self.max_task_work_group_invocations);
        for v in self.max_task_work_group_size {
            w.write_u32(v);
        }
        w.write_u32(self.max_task_payload_size);
        w.write_u32(self.max_task_shared_memory_size);
        w.write_u32(self.max_task_payload_and_shared_memory_size);
        w.write_u32(self.max_mesh_work_group_total_count);
        for v in self.max_mesh_work_group_count {
            w.write_u32(v);
        }
        w.write_u32(self.max_mesh_work_group_invocations);
        for v in self.max_mesh_work_group_size {
            w.write_u32(v);
        }
        w.write_u32(self.max_mesh_shared_memory_size);
        w.write_u32(self.max_mesh_payload_and_shared_memory_size);
        w.write_u32(self.max_mesh_output_memory_size);
        w.write_u32(self.max_mesh_payload_and_output_memory_size);
        w.write_u32(self.max_mesh_output_components);
        w.write_u32(self.max_mesh_output_vertices);
        w.write_u32(self.max_mesh_output_primitives);
        w.write_u32(self.max_mesh_output_layers);
        w.write_u32(self.max_mesh_multiview_view_count);
        w.write_u32(self.mesh_output_per_vertex_granularity);
        w.write_u32(self.mesh_output_per_primitive_granularity);
        w.write_u32(self.max_preferred_task_work_group_invocations);
        w.write_u32(self.max_preferred_mesh_work_group_invocations);
        w.write_u8(self.pref_flags);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            max_task_work_group_total_count: r.read_u32()?,
            max_task_work_group_count: [r.read_u32()?, r.read_u32()?, r.read_u32()?],
            max_task_work_group_invocations: r.read_u32()?,
            max_task_work_group_size: [r.read_u32()?, r.read_u32()?, r.read_u32()?],
            max_task_payload_size: r.read_u32()?,
            max_task_shared_memory_size: r.read_u32()?,
            max_task_payload_and_shared_memory_size: r.read_u32()?,
            max_mesh_work_group_total_count: r.read_u32()?,
            max_mesh_work_group_count: [r.read_u32()?, r.read_u32()?, r.read_u32()?],
            max_mesh_work_group_invocations: r.read_u32()?,
            max_mesh_work_group_size: [r.read_u32()?, r.read_u32()?, r.read_u32()?],
            max_mesh_shared_memory_size: r.read_u32()?,
            max_mesh_payload_and_shared_memory_size: r.read_u32()?,
            max_mesh_output_memory_size: r.read_u32()?,
            max_mesh_payload_and_output_memory_size: r.read_u32()?,
            max_mesh_output_components: r.read_u32()?,
            max_mesh_output_vertices: r.read_u32()?,
            max_mesh_output_primitives: r.read_u32()?,
            max_mesh_output_layers: r.read_u32()?,
            max_mesh_multiview_view_count: r.read_u32()?,
            mesh_output_per_vertex_granularity: r.read_u32()?,
            mesh_output_per_primitive_granularity: r.read_u32()?,
            max_preferred_task_work_group_invocations: r.read_u32()?,
            max_preferred_mesh_work_group_invocations: r.read_u32()?,
            pref_flags: r.read_u8()?,
        })
    }
}

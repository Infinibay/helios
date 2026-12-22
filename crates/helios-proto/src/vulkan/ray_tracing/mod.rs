//! Vulkan Ray Tracing (`VK_KHR_acceleration_structure`, `VK_KHR_ray_query`,
//! `VK_KHR_deferred_host_operations`, `VK_KHR_ray_tracing_pipeline`,
//! `VK_KHR_ray_tracing_maintenance1`, `VK_KHR_pipeline_library`,
//! `VK_KHR_ray_tracing_position_fetch`, `VK_EXT_pipeline_library_group_handles`)
//! RPC request/response codecs and physical-device capability snapshot structs.

use crate::codec::{BinReader, BinWriter, ProtoError, MAX_CODEC_ARRAY_LEN};

/// Reserved Ray Tracing RPC opcodes (`0x0220..=0x023F`).
pub mod rt_op {
    pub const OP_VK_GET_AS_BUILD_SIZES: u16 = 0x0220;
    pub const OP_VK_CREATE_AS: u16 = 0x0221;
    pub const OP_VK_DESTROY_AS: u16 = 0x0222;
    pub const OP_VK_GET_AS_DEVICE_ADDRESS: u16 = 0x0223;
    pub const OP_VK_GET_DEVICE_AS_COMPATIBILITY: u16 = 0x0224;
    pub const OP_VK_CREATE_RT_PIPELINES: u16 = 0x0228;
    pub const OP_VK_GET_RT_SHADER_GROUP_HANDLES: u16 = 0x0229;
    pub const OP_VK_GET_RT_CAPTURE_REPLAY_HANDLES: u16 = 0x022A;
    pub const OP_VK_GET_RT_SHADER_GROUP_STACK_SIZE: u16 = 0x022B;
}

/// Hard cap on ray tracing shader group handle byte queries (4 MiB).
pub const MAX_RT_SHADER_GROUP_HANDLE_BYTES: usize = 4 * 1024 * 1024;
/// Hard cap on shader stages / shader groups in a single RT pipeline create info.
pub const MAX_RT_STAGES_OR_GROUPS: usize = MAX_CODEC_ARRAY_LEN;
/// Hard cap on libraries linked into a single RT pipeline.
pub const MAX_RT_PIPELINE_LIBRARIES: usize = 4_096;

// ---------------------------------------------------------------------------
// Physical-Device Capability & Property Snapshot (Multi-Vendor Ready)
// ---------------------------------------------------------------------------

/// Host-probed Vulkan Ray Tracing features and properties embedded into `PhysicalDeviceSnapshot`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RayTracingSnapshot {
    // Supported extension availability (host GPU + Helios allowlist)
    pub supports_deferred_host_operations: bool,
    pub supports_acceleration_structure: bool,
    pub supports_ray_query: bool,
    pub supports_pipeline_library: bool,
    pub supports_ray_tracing_pipeline: bool,
    pub supports_ray_tracing_maintenance1: bool,
    pub supports_ray_tracing_position_fetch: bool,
    pub supports_pipeline_library_group_handles: bool,

    // VkPhysicalDeviceAccelerationStructureFeaturesKHR
    pub feat_acceleration_structure: bool,
    pub feat_as_capture_replay: bool,
    pub feat_as_indirect_build: bool,
    pub feat_as_host_commands: bool,
    pub feat_descriptor_binding_as_update_after_bind: bool,

    // VkPhysicalDeviceRayQueryFeaturesKHR
    pub feat_ray_query: bool,

    // VkPhysicalDeviceRayTracingPipelineFeaturesKHR
    pub feat_ray_tracing_pipeline: bool,
    pub feat_rt_shader_group_handle_capture_replay: bool,
    pub feat_rt_shader_group_handle_capture_replay_mixed: bool,
    pub feat_rt_trace_rays_indirect: bool,
    pub feat_ray_traversal_primitive_culling: bool,

    // VkPhysicalDeviceRayTracingMaintenance1FeaturesKHR
    pub feat_ray_tracing_maintenance1: bool,
    pub feat_ray_tracing_pipeline_trace_rays_indirect2: bool,

    // VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR
    pub feat_ray_tracing_position_fetch: bool,

    // VkPhysicalDevicePipelineLibraryGroupHandlesFeaturesEXT
    pub feat_pipeline_library_group_handles: bool,

    // VkPhysicalDeviceAccelerationStructurePropertiesKHR
    pub max_geometry_count: u64,
    pub max_instance_count: u64,
    pub max_primitive_count: u64,
    pub max_per_stage_descriptor_acceleration_structures: u32,
    pub max_per_stage_descriptor_update_after_bind_acceleration_structures: u32,
    pub max_descriptor_set_acceleration_structures: u32,
    pub max_descriptor_set_update_after_bind_acceleration_structures: u32,
    pub min_acceleration_structure_scratch_offset_alignment: u32,

    // VkPhysicalDeviceRayTracingPipelinePropertiesKHR
    pub shader_group_handle_size: u32,
    pub max_ray_recursion_depth: u32,
    pub max_shader_group_stride: u32,
    pub shader_group_base_alignment: u32,
    pub shader_group_handle_capture_replay_size: u32,
    pub max_ray_dispatch_invocation_count: u32,
    pub shader_group_handle_alignment: u32,
    pub max_ray_hit_attribute_size: u32,
}

impl RayTracingSnapshot {
    pub fn encode(&self, w: &mut BinWriter) {
        let mut ext_bits = 0u32;
        if self.supports_deferred_host_operations {
            ext_bits |= 1 << 0;
        }
        if self.supports_acceleration_structure {
            ext_bits |= 1 << 1;
        }
        if self.supports_ray_query {
            ext_bits |= 1 << 2;
        }
        if self.supports_pipeline_library {
            ext_bits |= 1 << 3;
        }
        if self.supports_ray_tracing_pipeline {
            ext_bits |= 1 << 4;
        }
        if self.supports_ray_tracing_maintenance1 {
            ext_bits |= 1 << 5;
        }
        if self.supports_ray_tracing_position_fetch {
            ext_bits |= 1 << 6;
        }
        if self.supports_pipeline_library_group_handles {
            ext_bits |= 1 << 7;
        }
        w.write_u32(ext_bits);

        let mut feat_bits = 0u32;
        if self.feat_acceleration_structure {
            feat_bits |= 1 << 0;
        }
        if self.feat_as_capture_replay {
            feat_bits |= 1 << 1;
        }
        if self.feat_as_indirect_build {
            feat_bits |= 1 << 2;
        }
        if self.feat_as_host_commands {
            feat_bits |= 1 << 3;
        }
        if self.feat_descriptor_binding_as_update_after_bind {
            feat_bits |= 1 << 4;
        }
        if self.feat_ray_query {
            feat_bits |= 1 << 5;
        }
        if self.feat_ray_tracing_pipeline {
            feat_bits |= 1 << 6;
        }
        if self.feat_rt_shader_group_handle_capture_replay {
            feat_bits |= 1 << 7;
        }
        if self.feat_rt_shader_group_handle_capture_replay_mixed {
            feat_bits |= 1 << 8;
        }
        if self.feat_rt_trace_rays_indirect {
            feat_bits |= 1 << 9;
        }
        if self.feat_ray_traversal_primitive_culling {
            feat_bits |= 1 << 10;
        }
        if self.feat_ray_tracing_maintenance1 {
            feat_bits |= 1 << 11;
        }
        if self.feat_ray_tracing_pipeline_trace_rays_indirect2 {
            feat_bits |= 1 << 12;
        }
        if self.feat_ray_tracing_position_fetch {
            feat_bits |= 1 << 13;
        }
        if self.feat_pipeline_library_group_handles {
            feat_bits |= 1 << 14;
        }
        w.write_u32(feat_bits);

        w.write_u64(self.max_geometry_count);
        w.write_u64(self.max_instance_count);
        w.write_u64(self.max_primitive_count);
        w.write_u32(self.max_per_stage_descriptor_acceleration_structures);
        w.write_u32(self.max_per_stage_descriptor_update_after_bind_acceleration_structures);
        w.write_u32(self.max_descriptor_set_acceleration_structures);
        w.write_u32(self.max_descriptor_set_update_after_bind_acceleration_structures);
        w.write_u32(self.min_acceleration_structure_scratch_offset_alignment);

        w.write_u32(self.shader_group_handle_size);
        w.write_u32(self.max_ray_recursion_depth);
        w.write_u32(self.max_shader_group_stride);
        w.write_u32(self.shader_group_base_alignment);
        w.write_u32(self.shader_group_handle_capture_replay_size);
        w.write_u32(self.max_ray_dispatch_invocation_count);
        w.write_u32(self.shader_group_handle_alignment);
        w.write_u32(self.max_ray_hit_attribute_size);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let ext_bits = r.read_u32()?;
        let feat_bits = r.read_u32()?;
        Ok(Self {
            supports_deferred_host_operations: (ext_bits & (1 << 0)) != 0,
            supports_acceleration_structure: (ext_bits & (1 << 1)) != 0,
            supports_ray_query: (ext_bits & (1 << 2)) != 0,
            supports_pipeline_library: (ext_bits & (1 << 3)) != 0,
            supports_ray_tracing_pipeline: (ext_bits & (1 << 4)) != 0,
            supports_ray_tracing_maintenance1: (ext_bits & (1 << 5)) != 0,
            supports_ray_tracing_position_fetch: (ext_bits & (1 << 6)) != 0,
            supports_pipeline_library_group_handles: (ext_bits & (1 << 7)) != 0,

            feat_acceleration_structure: (feat_bits & (1 << 0)) != 0,
            feat_as_capture_replay: (feat_bits & (1 << 1)) != 0,
            feat_as_indirect_build: (feat_bits & (1 << 2)) != 0,
            feat_as_host_commands: (feat_bits & (1 << 3)) != 0,
            feat_descriptor_binding_as_update_after_bind: (feat_bits & (1 << 4)) != 0,
            feat_ray_query: (feat_bits & (1 << 5)) != 0,
            feat_ray_tracing_pipeline: (feat_bits & (1 << 6)) != 0,
            feat_rt_shader_group_handle_capture_replay: (feat_bits & (1 << 7)) != 0,
            feat_rt_shader_group_handle_capture_replay_mixed: (feat_bits & (1 << 8)) != 0,
            feat_rt_trace_rays_indirect: (feat_bits & (1 << 9)) != 0,
            feat_ray_traversal_primitive_culling: (feat_bits & (1 << 10)) != 0,
            feat_ray_tracing_maintenance1: (feat_bits & (1 << 11)) != 0,
            feat_ray_tracing_pipeline_trace_rays_indirect2: (feat_bits & (1 << 12)) != 0,
            feat_ray_tracing_position_fetch: (feat_bits & (1 << 13)) != 0,
            feat_pipeline_library_group_handles: (feat_bits & (1 << 14)) != 0,

            max_geometry_count: r.read_u64()?,
            max_instance_count: r.read_u64()?,
            max_primitive_count: r.read_u64()?,
            max_per_stage_descriptor_acceleration_structures: r.read_u32()?,
            max_per_stage_descriptor_update_after_bind_acceleration_structures: r.read_u32()?,
            max_descriptor_set_acceleration_structures: r.read_u32()?,
            max_descriptor_set_update_after_bind_acceleration_structures: r.read_u32()?,
            min_acceleration_structure_scratch_offset_alignment: r.read_u32()?,

            shader_group_handle_size: r.read_u32()?,
            max_ray_recursion_depth: r.read_u32()?,
            max_shader_group_stride: r.read_u32()?,
            shader_group_base_alignment: r.read_u32()?,
            shader_group_handle_capture_replay_size: r.read_u32()?,
            max_ray_dispatch_invocation_count: r.read_u32()?,
            shader_group_handle_alignment: r.read_u32()?,
            max_ray_hit_attribute_size: r.read_u32()?,
        })
    }
}

mod as_codecs;
mod pipeline_codecs;
#[cfg(test)]
mod tests;

pub use as_codecs::*;
pub use pipeline_codecs::*;

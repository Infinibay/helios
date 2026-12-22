//! `VK_KHR_ray_tracing_pipeline` and `VK_KHR_pipeline_library` RPC request/response codecs.

use super::{MAX_RT_PIPELINE_LIBRARIES, MAX_RT_SHADER_GROUP_HANDLE_BYTES, MAX_RT_STAGES_OR_GROUPS};
use crate::codec::{BinReader, BinWriter, ProtoError};
use crate::handle::HeliosHandle;

// ---------------------------------------------------------------------------
// VK_KHR_ray_tracing_pipeline + VK_KHR_pipeline_library RPC Codecs
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RtSpecializationMapEntryDesc {
    pub constant_id: u32,
    pub offset: u32,
    pub size: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RtShaderStageDesc {
    pub flags: u32,
    pub stage: u32,
    pub module: HeliosHandle,
    pub entry_name: String,
    pub spec_map_entries: Vec<RtSpecializationMapEntryDesc>,
    pub spec_data: Vec<u8>,
    /// Optional `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo::requiredSubgroupSize`.
    pub required_subgroup_size: u32,
}

impl RtShaderStageDesc {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_u32(self.flags);
        w.write_u32(self.stage);
        w.write_handle(self.module);
        w.write_str(&self.entry_name)?;
        w.write_slice_with(&self.spec_map_entries, |w, e| {
            w.write_u32(e.constant_id);
            w.write_u32(e.offset);
            w.write_u32(e.size);
            Ok(())
        })?;
        w.write_bytes(&self.spec_data)?;
        w.write_u32(self.required_subgroup_size);
        Ok(())
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            flags: r.read_u32()?,
            stage: r.read_u32()?,
            module: r.read_handle()?,
            entry_name: r.read_str_capped(256)?.to_owned(),
            spec_map_entries: r.read_vec_capped(4096, |r| {
                Ok(RtSpecializationMapEntryDesc {
                    constant_id: r.read_u32()?,
                    offset: r.read_u32()?,
                    size: r.read_u32()?,
                })
            })?,
            spec_data: r.read_bytes_capped(65_536)?.to_vec(),
            required_subgroup_size: r.read_u32()?,
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RtShaderGroupDesc {
    pub ty: i32,
    pub general_shader: u32,
    pub closest_hit_shader: u32,
    pub any_hit_shader: u32,
    pub intersection_shader: u32,
    /// Optional `pShaderGroupCaptureReplayHandle` bytes (empty when NULL).
    pub capture_replay_handle: Vec<u8>,
}

impl RtShaderGroupDesc {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_i32(self.ty);
        w.write_u32(self.general_shader);
        w.write_u32(self.closest_hit_shader);
        w.write_u32(self.any_hit_shader);
        w.write_u32(self.intersection_shader);
        w.write_bytes(&self.capture_replay_handle)
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            ty: r.read_i32()?,
            general_shader: r.read_u32()?,
            closest_hit_shader: r.read_u32()?,
            any_hit_shader: r.read_u32()?,
            intersection_shader: r.read_u32()?,
            capture_replay_handle: r.read_bytes_capped(256)?.to_vec(),
        })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RayTracingPipelineDesc {
    pub pipeline_handle: HeliosHandle,
    pub flags: u32,
    pub has_flags2: bool,
    pub flags2: u64,
    pub stages: Vec<RtShaderStageDesc>,
    pub groups: Vec<RtShaderGroupDesc>,
    pub max_pipeline_ray_recursion_depth: u32,
    pub libraries: Vec<HeliosHandle>,
    pub has_library_interface: bool,
    pub max_pipeline_ray_payload_size: u32,
    pub max_pipeline_ray_hit_attribute_size: u32,
    pub dynamic_states: Vec<i32>,
    pub layout: HeliosHandle,
}

impl RayTracingPipelineDesc {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_handle(self.pipeline_handle);
        w.write_u32(self.flags);
        w.write_bool(self.has_flags2);
        if self.has_flags2 {
            w.write_u64(self.flags2);
        }
        w.write_slice_with(&self.stages, |w, s| s.encode(w))?;
        w.write_slice_with(&self.groups, |w, g| g.encode(w))?;
        w.write_u32(self.max_pipeline_ray_recursion_depth);
        w.write_slice_with(&self.libraries, |w, h| {
            w.write_handle(*h);
            Ok(())
        })?;
        w.write_bool(self.has_library_interface);
        if self.has_library_interface {
            w.write_u32(self.max_pipeline_ray_payload_size);
            w.write_u32(self.max_pipeline_ray_hit_attribute_size);
        }
        w.write_slice_with(&self.dynamic_states, |w, &d| {
            w.write_i32(d);
            Ok(())
        })?;
        w.write_handle(self.layout);
        Ok(())
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        let pipeline_handle = r.read_handle()?;
        let flags = r.read_u32()?;
        let has_flags2 = r.read_bool()?;
        let flags2 = if has_flags2 { r.read_u64()? } else { 0 };
        let stages = r.read_vec_capped(MAX_RT_STAGES_OR_GROUPS, RtShaderStageDesc::decode)?;
        let groups = r.read_vec_capped(MAX_RT_STAGES_OR_GROUPS, RtShaderGroupDesc::decode)?;
        let max_pipeline_ray_recursion_depth = r.read_u32()?;
        let libraries = r.read_vec_capped(MAX_RT_PIPELINE_LIBRARIES, |r| r.read_handle())?;
        let has_library_interface = r.read_bool()?;
        let (max_pipeline_ray_payload_size, max_pipeline_ray_hit_attribute_size) =
            if has_library_interface {
                (r.read_u32()?, r.read_u32()?)
            } else {
                (0, 0)
            };
        let dynamic_states = r.read_vec_capped(64, |r| r.read_i32())?;
        let layout = r.read_handle()?;
        Ok(Self {
            pipeline_handle,
            flags,
            has_flags2,
            flags2,
            stages,
            groups,
            max_pipeline_ray_recursion_depth,
            libraries,
            has_library_interface,
            max_pipeline_ray_payload_size,
            max_pipeline_ray_hit_attribute_size,
            dynamic_states,
            layout,
        })
    }
}

/// Request for `OP_VK_CREATE_RT_PIPELINES` (`vkCreateRayTracingPipelinesKHR`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CreateRayTracingPipelinesReq {
    pub pipeline_cache: HeliosHandle,
    pub pipelines: Vec<RayTracingPipelineDesc>,
}

impl CreateRayTracingPipelinesReq {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_handle(self.pipeline_cache);
        w.write_slice_with(&self.pipelines, |w, p| p.encode(w))
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            pipeline_cache: r.read_handle()?,
            pipelines: r.read_vec_capped(256, RayTracingPipelineDesc::decode)?,
        })
    }
}

/// Request for `OP_VK_GET_RT_SHADER_GROUP_HANDLES` and `OP_VK_GET_RT_CAPTURE_REPLAY_HANDLES`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GetRtShaderGroupHandlesReq {
    pub pipeline_handle: HeliosHandle,
    pub first_group: u32,
    pub group_count: u32,
    pub data_size: u32,
}

impl GetRtShaderGroupHandlesReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.pipeline_handle);
        w.write_u32(self.first_group);
        w.write_u32(self.group_count);
        w.write_u32(self.data_size);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            pipeline_handle: r.read_handle()?,
            first_group: r.read_u32()?,
            group_count: r.read_u32()?,
            data_size: r.read_u32()?,
        })
    }
}

/// Response for `OP_VK_GET_RT_SHADER_GROUP_HANDLES` and `OP_VK_GET_RT_CAPTURE_REPLAY_HANDLES`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GetRtShaderGroupHandlesResp {
    pub vk_result: i32,
    pub data: Vec<u8>,
}

impl GetRtShaderGroupHandlesResp {
    pub fn encode(&self, w: &mut BinWriter) -> Result<(), ProtoError> {
        w.write_i32(self.vk_result);
        w.write_bytes(&self.data)
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            vk_result: r.read_i32()?,
            data: r
                .read_bytes_capped(MAX_RT_SHADER_GROUP_HANDLE_BYTES)?
                .to_vec(),
        })
    }
}

/// Request for `OP_VK_GET_RT_SHADER_GROUP_STACK_SIZE` (`vkGetRayTracingShaderGroupStackSizeKHR`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GetRtShaderGroupStackSizeReq {
    pub pipeline_handle: HeliosHandle,
    pub group: u32,
    /// `VkShaderGroupShaderKHR`: `0 = GENERAL`, `1 = CLOSEST_HIT`, `2 = ANY_HIT`, `3 = INTERSECTION`.
    pub group_shader: i32,
}

impl GetRtShaderGroupStackSizeReq {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_handle(self.pipeline_handle);
        w.write_u32(self.group);
        w.write_i32(self.group_shader);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            pipeline_handle: r.read_handle()?,
            group: r.read_u32()?,
            group_shader: r.read_i32()?,
        })
    }
}

/// Response for `OP_VK_GET_RT_SHADER_GROUP_STACK_SIZE`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GetRtShaderGroupStackSizeResp {
    pub vk_result: i32,
    pub stack_size: u64,
}

impl GetRtShaderGroupStackSizeResp {
    pub fn encode(&self, w: &mut BinWriter) {
        w.write_i32(self.vk_result);
        w.write_u64(self.stack_size);
    }

    pub fn decode(r: &mut BinReader<'_>) -> Result<Self, ProtoError> {
        Ok(Self {
            vk_result: r.read_i32()?,
            stack_size: r.read_u64()?,
        })
    }
}

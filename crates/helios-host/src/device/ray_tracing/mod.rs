//! Host Vulkan Ray Tracing (`VK_KHR_acceleration_structure`, `VK_KHR_ray_tracing_pipeline`,
//! `VK_KHR_pipeline_library`, `VK_KHR_ray_tracing_maintenance1`) handlers for `VmVkDevice`.

use super::*;
use helios_proto::vulkan::ray_tracing::{
    rt_op, AsGeometryDesc, CreateAsReq, CreateAsResp, CreateRayTracingPipelinesReq,
    GetAsBuildSizesReq, GetAsBuildSizesResp, GetAsDeviceAddressReq, GetAsDeviceAddressResp,
    GetDeviceAsCompatibilityReq, GetDeviceAsCompatibilityResp, GetRtShaderGroupHandlesReq,
    GetRtShaderGroupHandlesResp, GetRtShaderGroupStackSizeReq, GetRtShaderGroupStackSizeResp,
    RayTracingPipelineDesc, RtSpecializationMapEntryDesc, MAX_RT_SHADER_GROUP_HANDLE_BYTES,
};

mod as_ops;
mod pipelines;
#[cfg(test)]
mod tests;

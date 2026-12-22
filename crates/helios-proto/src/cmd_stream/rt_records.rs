//! Zero-copy POD command argument records for Ray Tracing in the `HCMD` binary command stream
//! (`0x0070..=0x007F`).
//!
//! Covers:
//! - `VK_KHR_acceleration_structure`: `BUILD_AS`, `BUILD_AS_INDIRECT`, `COPY_AS`,
//!   `COPY_AS_TO_MEMORY`, `COPY_MEMORY_TO_AS`, `WRITE_AS_PROPERTIES`
//! - `VK_KHR_ray_tracing_pipeline`: `TRACE_RAYS`, `TRACE_RAYS_INDIRECT`, `SET_RT_PIPELINE_STACK_SIZE`
//! - `VK_KHR_ray_tracing_maintenance1`: `TRACE_RAYS_INDIRECT2`

use crate::handle::HeliosHandle;
use bytemuck::{Pod, Zeroable};
use core::mem::{align_of, size_of};

/// Reserved `HCMD` record opcodes `0x0070..=0x007F` exclusively for Vulkan Ray Tracing.
pub mod rt_cmd_op {
    pub const BUILD_AS: u16 = 0x0070;
    pub const BUILD_AS_INDIRECT: u16 = 0x0071;
    pub const COPY_AS: u16 = 0x0072;
    pub const COPY_AS_TO_MEMORY: u16 = 0x0073;
    pub const COPY_MEMORY_TO_AS: u16 = 0x0074;
    pub const WRITE_AS_PROPERTIES: u16 = 0x0075;
    pub const TRACE_RAYS: u16 = 0x0078;
    pub const TRACE_RAYS_INDIRECT: u16 = 0x0079;
    pub const TRACE_RAYS_INDIRECT2: u16 = 0x007A;
    pub const SET_RT_PIPELINE_STACK_SIZE: u16 = 0x007B;
}

/// Flattened 56-byte POD representation of `VkAccelerationStructureGeometryKHR`.
///
/// Field interpretation depends on `geometry_type` (`VkGeometryTypeKHR`):
/// - `0` (`TRIANGLES`): `addr0 = vertexData`, `addr1 = indexData`, `addr2 = transformData`,
///   `stride = vertexStride`, `format_or_aop = vertexFormat`, `max_vertex`, `index_type`.
/// - `1` (`AABBS`): `addr0 = data`, `stride = stride`.
/// - `2` (`INSTANCES`): `addr0 = data`, `format_or_aop = arrayOfPointers (0/1)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdAsGeometryPod {
    pub geometry_type: i32,
    pub flags: u32,
    pub addr0: u64,
    pub addr1: u64,
    pub addr2: u64,
    pub stride: u64,
    pub format_or_aop: i32,
    pub max_vertex: u32,
    pub index_type: i32,
    pub _pad: u32,
}

/// 16-byte POD mirror of `VkAccelerationStructureBuildRangeInfoKHR`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdAsBuildRangePod {
    pub primitive_count: u32,
    pub primitive_offset: u32,
    pub first_vertex: u32,
    pub transform_offset: u32,
}

/// Header for `BUILD_AS` (`0x0070`) and `BUILD_AS_INDIRECT` (`0x0071`).
///
/// Followed by:
/// - `BUILD_AS`:
///   1. `infos: [CmdBuildAsInfoPod; info_count]`
///   2. `geometries: [CmdAsGeometryPod; total_geometries]`
///   3. `ranges: [CmdAsBuildRangePod; total_geometries]`
/// - `BUILD_AS_INDIRECT`:
///   1. `infos: [CmdBuildAsInfoPod; info_count]`
///   2. `geometries: [CmdAsGeometryPod; total_geometries]`
///   3. `indirect_device_addresses: [u64; info_count]`
///   4. `indirect_strides: [u32; info_count]`
///   5. `max_primitive_counts: [u32; total_geometries]`
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdBuildAsHeader {
    pub info_count: u32,
    pub total_geometries: u32,
    pub _pad: u64,
}

/// Per-build-info entry (48 bytes) inside `BUILD_AS` / `BUILD_AS_INDIRECT`.
///
/// Slices into the flattened `geometries` / `ranges` / `max_primitive_counts` arrays via
/// `first_geometry..first_geometry + geometry_count`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdBuildAsInfoPod {
    pub ty: i32,
    pub flags: u32,
    pub mode: i32,
    pub geometry_count: u32,
    pub src_as: HeliosHandle,
    pub dst_as: HeliosHandle,
    pub scratch_data_addr: u64,
    pub first_geometry: u32,
    pub _pad: u32,
}

/// Payload for `COPY_AS` (`0x0072`, `vkCmdCopyAccelerationStructureKHR`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdCopyAsArgs {
    pub src: HeliosHandle,
    pub dst: HeliosHandle,
    pub mode: i32,
    pub _pad: u32,
}

/// Payload for `COPY_AS_TO_MEMORY` (`0x0073`, `vkCmdCopyAccelerationStructureToMemoryKHR`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdCopyAsToMemoryArgs {
    pub src: HeliosHandle,
    pub dst_device_address: u64,
    pub mode: i32,
    pub _pad: u32,
}

/// Payload for `COPY_MEMORY_TO_AS` (`0x0074`, `vkCmdCopyMemoryToAccelerationStructureKHR`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdCopyMemoryToAsArgs {
    pub src_device_address: u64,
    pub dst: HeliosHandle,
    pub mode: i32,
    pub _pad: u32,
}

/// Header for `WRITE_AS_PROPERTIES` (`0x0075`), followed by `acceleration_structures: [HeliosHandle]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdWriteAsPropertiesHeader {
    pub query_pool: HeliosHandle,
    pub query_type: i32,
    pub first_query: u32,
}

/// 24-byte POD mirror of `VkStridedDeviceAddressRegionKHR`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdStridedDeviceAddressRegionPod {
    pub device_address: u64,
    pub stride: u64,
    pub size: u64,
}

/// Payload for `TRACE_RAYS` (`0x0078`, `vkCmdTraceRaysKHR`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdTraceRaysArgs {
    pub raygen: CmdStridedDeviceAddressRegionPod,
    pub miss: CmdStridedDeviceAddressRegionPod,
    pub hit: CmdStridedDeviceAddressRegionPod,
    pub callable: CmdStridedDeviceAddressRegionPod,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub _pad: u32,
}

/// Payload for `TRACE_RAYS_INDIRECT` (`0x0079`, `vkCmdTraceRaysIndirectKHR`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdTraceRaysIndirectArgs {
    pub raygen: CmdStridedDeviceAddressRegionPod,
    pub miss: CmdStridedDeviceAddressRegionPod,
    pub hit: CmdStridedDeviceAddressRegionPod,
    pub callable: CmdStridedDeviceAddressRegionPod,
    pub indirect_device_address: u64,
}

/// Payload for `TRACE_RAYS_INDIRECT2` (`0x007A`, `vkCmdTraceRaysIndirect2KHR`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdTraceRaysIndirect2Args {
    pub indirect_device_address: u64,
}

/// Payload for `SET_RT_PIPELINE_STACK_SIZE` (`0x007B`, `vkCmdSetRayTracingPipelineStackSizeKHR`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct CmdSetRtPipelineStackSizeArgs {
    pub pipeline_stack_size: u32,
    pub _pad: u32,
}

const _: () = {
    assert!(size_of::<CmdAsGeometryPod>() == 56 && align_of::<CmdAsGeometryPod>() == 8);
    assert!(size_of::<CmdAsBuildRangePod>() == 16 && align_of::<CmdAsBuildRangePod>() == 4);
    assert!(size_of::<CmdBuildAsHeader>() == 16 && align_of::<CmdBuildAsHeader>() == 8);
    assert!(size_of::<CmdBuildAsInfoPod>() == 48 && align_of::<CmdBuildAsInfoPod>() == 8);
    assert!(size_of::<CmdCopyAsArgs>() == 24 && align_of::<CmdCopyAsArgs>() == 8);
    assert!(size_of::<CmdCopyAsToMemoryArgs>() == 24 && align_of::<CmdCopyAsToMemoryArgs>() == 8);
    assert!(size_of::<CmdCopyMemoryToAsArgs>() == 24 && align_of::<CmdCopyMemoryToAsArgs>() == 8);
    assert!(
        size_of::<CmdWriteAsPropertiesHeader>() == 16
            && align_of::<CmdWriteAsPropertiesHeader>() == 8
    );
    assert!(
        size_of::<CmdStridedDeviceAddressRegionPod>() == 24
            && align_of::<CmdStridedDeviceAddressRegionPod>() == 8
    );
    assert!(size_of::<CmdTraceRaysArgs>() == 112 && align_of::<CmdTraceRaysArgs>() == 8);
    assert!(
        size_of::<CmdTraceRaysIndirectArgs>() == 104 && align_of::<CmdTraceRaysIndirectArgs>() == 8
    );
    assert!(
        size_of::<CmdTraceRaysIndirect2Args>() == 8 && align_of::<CmdTraceRaysIndirect2Args>() == 8
    );
    assert!(
        size_of::<CmdSetRtPipelineStackSizeArgs>() == 8
            && align_of::<CmdSetRtPipelineStackSizeArgs>() == 4
    );
};

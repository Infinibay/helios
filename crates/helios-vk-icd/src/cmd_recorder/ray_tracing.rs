//! Local guest-side `HCMD` command recording for Vulkan Ray Tracing (`0x0070..=0x007F`)
//! with exact `HostShadow` GPU-write range tracking.

use super::*;
use helios_proto::cmd_stream::rt_records::{
    rt_cmd_op, CmdAsBuildRangePod, CmdAsGeometryPod, CmdBuildAsHeader, CmdBuildAsInfoPod,
    CmdCopyAsArgs, CmdCopyAsToMemoryArgs, CmdCopyMemoryToAsArgs, CmdSetRtPipelineStackSizeArgs,
    CmdStridedDeviceAddressRegionPod, CmdTraceRaysArgs, CmdTraceRaysIndirect2Args,
    CmdTraceRaysIndirectArgs, CmdWriteAsPropertiesHeader,
};

impl CmdRecorder {
    /// Records `vkCmdBuildAccelerationStructuresKHR` (`0x0070`).
    ///
    /// `dst_backing_ranges` carries the backing `(buffer, offset, size)` of each destination AS
    /// so `HostShadow` coherency tracks GPU writes to AS backing buffers accurately.
    pub fn cmd_build_acceleration_structures(
        &mut self,
        infos: &[CmdBuildAsInfoPod],
        geometries: &[CmdAsGeometryPod],
        ranges: &[CmdAsBuildRangePod],
        dst_backing_ranges: &[(HeliosHandle, u64, u64)],
    ) {
        self.gpu_write_ranges.extend_from_slice(dst_backing_ranges);
        self.has_compute_dispatch = true;
        let hdr = CmdBuildAsHeader {
            info_count: infos.len() as u32,
            total_geometries: geometries.len() as u32,
            _pad: 0,
        };
        self.writer.push_record_with(rt_cmd_op::BUILD_AS, 0, |rb| {
            rb.write_pod(&hdr);
            rb.write_pod_slice(infos);
            rb.write_pod_slice(geometries);
            rb.write_pod_slice(ranges);
        });
    }

    /// Records `vkCmdBuildAccelerationStructuresIndirectKHR` (`0x0071`).
    pub fn cmd_build_acceleration_structures_indirect(
        &mut self,
        infos: &[CmdBuildAsInfoPod],
        geometries: &[CmdAsGeometryPod],
        indirect_device_addresses: &[u64],
        indirect_strides: &[u32],
        max_primitive_counts: &[u32],
        dst_backing_ranges: &[(HeliosHandle, u64, u64)],
    ) {
        self.gpu_write_ranges.extend_from_slice(dst_backing_ranges);
        self.has_compute_dispatch = true;
        let hdr = CmdBuildAsHeader {
            info_count: infos.len() as u32,
            total_geometries: geometries.len() as u32,
            _pad: 0,
        };
        self.writer
            .push_record_with(rt_cmd_op::BUILD_AS_INDIRECT, 0, |rb| {
                rb.write_pod(&hdr);
                rb.write_pod_slice(infos);
                rb.write_pod_slice(geometries);
                rb.write_pod_slice(indirect_device_addresses);
                rb.write_pod_slice(indirect_strides);
                rb.write_pod_slice(max_primitive_counts);
            });
    }

    /// Records `vkCmdCopyAccelerationStructureKHR` (`0x0072`).
    pub fn cmd_copy_acceleration_structure(
        &mut self,
        src: vk::AccelerationStructureKHR,
        dst: vk::AccelerationStructureKHR,
        mode: vk::CopyAccelerationStructureModeKHR,
        dst_backing: Option<(HeliosHandle, u64, u64)>,
    ) {
        if let Some(range) = dst_backing {
            self.gpu_write_ranges.push(range);
        }
        let args = CmdCopyAsArgs {
            src: HeliosHandle(src.as_raw()),
            dst: HeliosHandle(dst.as_raw()),
            mode: mode.as_raw(),
            _pad: 0,
        };
        self.writer.push_pod(rt_cmd_op::COPY_AS, 0, &args);
    }

    /// Records `vkCmdCopyAccelerationStructureToMemoryKHR` (`0x0073`).
    pub fn cmd_copy_acceleration_structure_to_memory(
        &mut self,
        src: vk::AccelerationStructureKHR,
        dst_device_address: u64,
        mode: vk::CopyAccelerationStructureModeKHR,
        dst_buffer_range: Option<(HeliosHandle, u64, u64)>,
    ) {
        if let Some(range) = dst_buffer_range {
            self.gpu_write_ranges.push(range);
        }
        self.has_compute_dispatch = true;
        let args = CmdCopyAsToMemoryArgs {
            src: HeliosHandle(src.as_raw()),
            dst_device_address,
            mode: mode.as_raw(),
            _pad: 0,
        };
        self.writer.push_pod(rt_cmd_op::COPY_AS_TO_MEMORY, 0, &args);
    }

    /// Records `vkCmdCopyMemoryToAccelerationStructureKHR` (`0x0074`).
    pub fn cmd_copy_memory_to_acceleration_structure(
        &mut self,
        src_device_address: u64,
        dst: vk::AccelerationStructureKHR,
        mode: vk::CopyAccelerationStructureModeKHR,
        dst_backing: Option<(HeliosHandle, u64, u64)>,
    ) {
        if let Some(range) = dst_backing {
            self.gpu_write_ranges.push(range);
        }
        let args = CmdCopyMemoryToAsArgs {
            src_device_address,
            dst: HeliosHandle(dst.as_raw()),
            mode: mode.as_raw(),
            _pad: 0,
        };
        self.writer.push_pod(rt_cmd_op::COPY_MEMORY_TO_AS, 0, &args);
    }

    /// Records `vkCmdWriteAccelerationStructuresPropertiesKHR` (`0x0075`).
    pub fn cmd_write_acceleration_structures_properties(
        &mut self,
        acceleration_structures: &[HeliosHandle],
        query_type: vk::QueryType,
        query_pool: vk::QueryPool,
        first_query: u32,
    ) {
        let hdr = CmdWriteAsPropertiesHeader {
            query_pool: HeliosHandle(query_pool.as_raw()),
            query_type: query_type.as_raw(),
            first_query,
        };
        self.writer
            .push_record_with(rt_cmd_op::WRITE_AS_PROPERTIES, 0, |rb| {
                rb.write_pod(&hdr);
                rb.write_pod_slice(acceleration_structures);
            });
    }

    /// Records `vkCmdTraceRaysKHR` (`0x0078`).
    #[allow(clippy::too_many_arguments)]
    pub fn cmd_trace_rays(
        &mut self,
        raygen: CmdStridedDeviceAddressRegionPod,
        miss: CmdStridedDeviceAddressRegionPod,
        hit: CmdStridedDeviceAddressRegionPod,
        callable: CmdStridedDeviceAddressRegionPod,
        width: u32,
        height: u32,
        depth: u32,
    ) {
        self.has_compute_dispatch = true;
        let args = CmdTraceRaysArgs {
            raygen,
            miss,
            hit,
            callable,
            width,
            height,
            depth,
            _pad: 0,
        };
        self.writer.push_pod(rt_cmd_op::TRACE_RAYS, 0, &args);
    }

    /// Records `vkCmdTraceRaysIndirectKHR` (`0x0079`).
    pub fn cmd_trace_rays_indirect(
        &mut self,
        raygen: CmdStridedDeviceAddressRegionPod,
        miss: CmdStridedDeviceAddressRegionPod,
        hit: CmdStridedDeviceAddressRegionPod,
        callable: CmdStridedDeviceAddressRegionPod,
        indirect_device_address: u64,
    ) {
        self.has_compute_dispatch = true;
        let args = CmdTraceRaysIndirectArgs {
            raygen,
            miss,
            hit,
            callable,
            indirect_device_address,
        };
        self.writer
            .push_pod(rt_cmd_op::TRACE_RAYS_INDIRECT, 0, &args);
    }

    /// Records `vkCmdTraceRaysIndirect2KHR` (`0x007A`, `VK_KHR_ray_tracing_maintenance1`).
    pub fn cmd_trace_rays_indirect2(&mut self, indirect_device_address: u64) {
        self.has_compute_dispatch = true;
        let args = CmdTraceRaysIndirect2Args {
            indirect_device_address,
        };
        self.writer
            .push_pod(rt_cmd_op::TRACE_RAYS_INDIRECT2, 0, &args);
    }

    /// Records `vkCmdSetRayTracingPipelineStackSizeKHR` (`0x007B`).
    pub fn cmd_set_ray_tracing_pipeline_stack_size(&mut self, pipeline_stack_size: u32) {
        let args = CmdSetRtPipelineStackSizeArgs {
            pipeline_stack_size,
            _pad: 0,
        };
        self.writer
            .push_pod(rt_cmd_op::SET_RT_PIPELINE_STACK_SIZE, 0, &args);
    }
}

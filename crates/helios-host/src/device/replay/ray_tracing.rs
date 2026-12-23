//! HCMD Ray Tracing command stream replay (`0x0070..=0x007F`):
//! - `VK_KHR_acceleration_structure`: `BUILD_AS`, `BUILD_AS_INDIRECT`, `COPY_AS`,
//!   `COPY_AS_TO_MEMORY`, `COPY_MEMORY_TO_AS`, `WRITE_AS_PROPERTIES`
//! - `VK_KHR_ray_tracing_pipeline`: `TRACE_RAYS`, `TRACE_RAYS_INDIRECT`, `SET_RT_PIPELINE_STACK_SIZE`
//! - `VK_KHR_ray_tracing_maintenance1`: `TRACE_RAYS_INDIRECT2`

use super::*;
use helios_proto::cmd_stream::rt_records::{
    rt_cmd_op, CmdAsBuildRangePod, CmdAsGeometryPod, CmdBuildAsHeader, CmdBuildAsInfoPod,
    CmdCopyAsArgs, CmdCopyAsToMemoryArgs, CmdCopyMemoryToAsArgs, CmdSetRtPipelineStackSizeArgs,
    CmdStridedDeviceAddressRegionPod, CmdTraceRaysArgs, CmdTraceRaysIndirect2Args,
    CmdTraceRaysIndirectArgs, CmdWriteAsPropertiesHeader,
};
use helios_proto::cmd_stream::{CmdRecordHeader, CmdRecordReader};

const MAX_HCMD_AS_BUILD_INFOS: usize = 4_096;
const MAX_HCMD_AS_GEOMETRIES: usize = 65_536;
const MAX_HCMD_WRITE_AS_PROPS: usize = 4_096;

#[inline]
fn to_vk_strided_region(r: CmdStridedDeviceAddressRegionPod) -> vk::StridedDeviceAddressRegionKHR {
    vk::StridedDeviceAddressRegionKHR {
        device_address: r.device_address,
        stride: r.stride,
        size: r.size,
    }
}

fn cmd_as_geometry_to_vk(
    g: &CmdAsGeometryPod,
) -> Result<vk::AccelerationStructureGeometryKHR<'static>, String> {
    let geometry_type = vk::GeometryTypeKHR::from_raw(g.geometry_type);
    let geometry = match geometry_type {
        vk::GeometryTypeKHR::TRIANGLES => vk::AccelerationStructureGeometryDataKHR {
            triangles: vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                .vertex_format(vk::Format::from_raw(g.format_or_aop))
                .vertex_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: g.addr0,
                })
                .vertex_stride(g.stride)
                .max_vertex(g.max_vertex)
                .index_type(vk::IndexType::from_raw(g.index_type))
                .index_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: g.addr1,
                })
                .transform_data(vk::DeviceOrHostAddressConstKHR {
                    device_address: g.addr2,
                }),
        },
        vk::GeometryTypeKHR::AABBS => vk::AccelerationStructureGeometryDataKHR {
            aabbs: vk::AccelerationStructureGeometryAabbsDataKHR::default()
                .data(vk::DeviceOrHostAddressConstKHR {
                    device_address: g.addr0,
                })
                .stride(g.stride),
        },
        vk::GeometryTypeKHR::INSTANCES => vk::AccelerationStructureGeometryDataKHR {
            instances: vk::AccelerationStructureGeometryInstancesDataKHR::default()
                .array_of_pointers(g.format_or_aop != 0)
                .data(vk::DeviceOrHostAddressConstKHR {
                    device_address: g.addr0,
                }),
        },
        other => {
            return Err(format!(
                "HCMD BUILD_AS unsupported VkGeometryTypeKHR raw value {}",
                other.as_raw()
            ));
        }
    };
    Ok(vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(geometry_type)
        .geometry(geometry)
        .flags(vk::GeometryFlagsKHR::from_raw(g.flags)))
}

impl VmVkDevice {
    pub(super) fn replay_ray_tracing(
        &mut self,
        cmd_buf: vk::CommandBuffer,
        rec_hdr: CmdRecordHeader,
        mut rec: CmdRecordReader<'_>,
    ) -> Result<(), String> {
        match rec_hdr.opcode {
            rt_cmd_op::BUILD_AS => {
                let hdr: &CmdBuildAsHeader = rec.read_pod().map_err(|e| e.to_string())?;
                let infos: &[CmdBuildAsInfoPod] = rec
                    .read_pod_slice(MAX_HCMD_AS_BUILD_INFOS)
                    .map_err(|e| e.to_string())?;
                let geometries: &[CmdAsGeometryPod] = rec
                    .read_pod_slice(MAX_HCMD_AS_GEOMETRIES)
                    .map_err(|e| e.to_string())?;
                let ranges: &[CmdAsBuildRangePod] = rec
                    .read_pod_slice(MAX_HCMD_AS_GEOMETRIES)
                    .map_err(|e| e.to_string())?;

                if infos.len() != hdr.info_count as usize
                    || geometries.len() != hdr.total_geometries as usize
                    || ranges.len() != geometries.len()
                {
                    return Err("HCMD BUILD_AS slice length mismatch".to_owned());
                }
                if self.acceleration_structure_ext.is_none() || infos.is_empty() {
                    return Ok(());
                }

                self.scratch.rt_geoms.clear();
                self.scratch.rt_geoms.reserve(geometries.len());
                for g in geometries {
                    self.scratch.rt_geoms.push(cmd_as_geometry_to_vk(g)?);
                }
                self.scratch.rt_ranges.clear();
                self.scratch.rt_ranges.extend(ranges.iter().map(|r| {
                    vk::AccelerationStructureBuildRangeInfoKHR {
                        primitive_count: r.primitive_count,
                        primitive_offset: r.primitive_offset,
                        first_vertex: r.first_vertex,
                        transform_offset: r.transform_offset,
                    }
                }));

                let Some(ref as_ext) = self.acceleration_structure_ext else {
                    return Ok(());
                };
                let vk_geoms = &self.scratch.rt_geoms;
                let vk_ranges = &self.scratch.rt_ranges;

                const STACK_AS_INFOS: usize = 8;
                if infos.len() <= STACK_AS_INFOS {
                    let mut vk_infos =
                        [vk::AccelerationStructureBuildGeometryInfoKHR::default(); STACK_AS_INFOS];
                    let mut range_slices: [&[vk::AccelerationStructureBuildRangeInfoKHR];
                        STACK_AS_INFOS] = [&[]; STACK_AS_INFOS];
                    for (slot, info) in infos.iter().enumerate() {
                        let first = info.first_geometry as usize;
                        let count = info.geometry_count as usize;
                        let end = first
                            .checked_add(count)
                            .ok_or_else(|| "HCMD BUILD_AS geometry slice overflow".to_owned())?;
                        if end > vk_geoms.len() {
                            return Err("HCMD BUILD_AS geometry range out of bounds".to_owned());
                        }
                        let Ok(&dst_as) = self.acceleration_structures.get(info.dst_as) else {
                            return Ok(());
                        };
                        let src_as = if info.src_as.is_null() {
                            vk::AccelerationStructureKHR::null()
                        } else {
                            match self.acceleration_structures.get(info.src_as) {
                                Ok(&s) => s,
                                Err(_) => return Ok(()),
                            }
                        };
                        vk_infos[slot] = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                            .ty(vk::AccelerationStructureTypeKHR::from_raw(info.ty))
                            .flags(vk::BuildAccelerationStructureFlagsKHR::from_raw(info.flags))
                            .mode(vk::BuildAccelerationStructureModeKHR::from_raw(info.mode))
                            .src_acceleration_structure(src_as)
                            .dst_acceleration_structure(dst_as)
                            .geometries(&vk_geoms[first..end])
                            .scratch_data(vk::DeviceOrHostAddressKHR {
                                device_address: info.scratch_data_addr,
                            });
                        range_slices[slot] = &vk_ranges[first..end];
                    }
                    // SAFETY: All `vk_infos`, `vk_geoms`, `vk_ranges`, and AS handles are valid and live.
                    unsafe {
                        as_ext.cmd_build_acceleration_structures(
                            cmd_buf,
                            &vk_infos[..infos.len()],
                            &range_slices[..infos.len()],
                        );
                    }
                } else {
                    let mut vk_infos = Vec::with_capacity(infos.len());
                    let mut range_slices: Vec<&[vk::AccelerationStructureBuildRangeInfoKHR]> =
                        Vec::with_capacity(infos.len());

                    for info in infos {
                        let first = info.first_geometry as usize;
                        let count = info.geometry_count as usize;
                        let end = first
                            .checked_add(count)
                            .ok_or_else(|| "HCMD BUILD_AS geometry slice overflow".to_owned())?;
                        if end > vk_geoms.len() {
                            return Err("HCMD BUILD_AS geometry range out of bounds".to_owned());
                        }
                        let Ok(&dst_as) = self.acceleration_structures.get(info.dst_as) else {
                            return Ok(());
                        };
                        let src_as = if info.src_as.is_null() {
                            vk::AccelerationStructureKHR::null()
                        } else {
                            match self.acceleration_structures.get(info.src_as) {
                                Ok(&s) => s,
                                Err(_) => return Ok(()),
                            }
                        };
                        let bi = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                            .ty(vk::AccelerationStructureTypeKHR::from_raw(info.ty))
                            .flags(vk::BuildAccelerationStructureFlagsKHR::from_raw(info.flags))
                            .mode(vk::BuildAccelerationStructureModeKHR::from_raw(info.mode))
                            .src_acceleration_structure(src_as)
                            .dst_acceleration_structure(dst_as)
                            .geometries(&vk_geoms[first..end])
                            .scratch_data(vk::DeviceOrHostAddressKHR {
                                device_address: info.scratch_data_addr,
                            });
                        vk_infos.push(bi);
                        range_slices.push(&vk_ranges[first..end]);
                    }

                    // SAFETY: All `vk_infos`, `vk_geoms`, `vk_ranges`, and AS handles are valid and live.
                    unsafe {
                        as_ext.cmd_build_acceleration_structures(cmd_buf, &vk_infos, &range_slices);
                    }
                }
            }

            rt_cmd_op::BUILD_AS_INDIRECT => {
                let hdr: &CmdBuildAsHeader = rec.read_pod().map_err(|e| e.to_string())?;
                let infos: &[CmdBuildAsInfoPod] = rec
                    .read_pod_slice(MAX_HCMD_AS_BUILD_INFOS)
                    .map_err(|e| e.to_string())?;
                let geometries: &[CmdAsGeometryPod] = rec
                    .read_pod_slice(MAX_HCMD_AS_GEOMETRIES)
                    .map_err(|e| e.to_string())?;
                let indirect_addrs: &[u64] = rec
                    .read_pod_slice(MAX_HCMD_AS_BUILD_INFOS)
                    .map_err(|e| e.to_string())?;
                let indirect_strides: &[u32] = rec
                    .read_pod_slice(MAX_HCMD_AS_BUILD_INFOS)
                    .map_err(|e| e.to_string())?;
                let max_primitive_counts: &[u32] = rec
                    .read_pod_slice(MAX_HCMD_AS_GEOMETRIES)
                    .map_err(|e| e.to_string())?;

                if infos.len() != hdr.info_count as usize
                    || geometries.len() != hdr.total_geometries as usize
                    || indirect_addrs.len() != infos.len()
                    || indirect_strides.len() != infos.len()
                    || max_primitive_counts.len() != geometries.len()
                {
                    return Err("HCMD BUILD_AS_INDIRECT slice length mismatch".to_owned());
                }
                if self.acceleration_structure_ext.is_none() || infos.is_empty() {
                    return Ok(());
                }

                self.scratch.rt_geoms.clear();
                self.scratch.rt_geoms.reserve(geometries.len());
                for g in geometries {
                    self.scratch.rt_geoms.push(cmd_as_geometry_to_vk(g)?);
                }

                let Some(ref as_ext) = self.acceleration_structure_ext else {
                    return Ok(());
                };
                let vk_geoms = &self.scratch.rt_geoms;

                const STACK_AS_INFOS: usize = 8;
                if infos.len() <= STACK_AS_INFOS {
                    let mut vk_infos =
                        [vk::AccelerationStructureBuildGeometryInfoKHR::default(); STACK_AS_INFOS];
                    let mut max_prim_slices: [&[u32]; STACK_AS_INFOS] = [&[]; STACK_AS_INFOS];
                    for (slot, info) in infos.iter().enumerate() {
                        let first = info.first_geometry as usize;
                        let count = info.geometry_count as usize;
                        let end = first.checked_add(count).ok_or_else(|| {
                            "HCMD BUILD_AS_INDIRECT geometry slice overflow".to_owned()
                        })?;
                        if end > vk_geoms.len() {
                            return Err(
                                "HCMD BUILD_AS_INDIRECT geometry range out of bounds".to_owned()
                            );
                        }
                        let Ok(&dst_as) = self.acceleration_structures.get(info.dst_as) else {
                            return Ok(());
                        };
                        let src_as = if info.src_as.is_null() {
                            vk::AccelerationStructureKHR::null()
                        } else {
                            match self.acceleration_structures.get(info.src_as) {
                                Ok(&s) => s,
                                Err(_) => return Ok(()),
                            }
                        };
                        vk_infos[slot] = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                            .ty(vk::AccelerationStructureTypeKHR::from_raw(info.ty))
                            .flags(vk::BuildAccelerationStructureFlagsKHR::from_raw(info.flags))
                            .mode(vk::BuildAccelerationStructureModeKHR::from_raw(info.mode))
                            .src_acceleration_structure(src_as)
                            .dst_acceleration_structure(dst_as)
                            .geometries(&vk_geoms[first..end])
                            .scratch_data(vk::DeviceOrHostAddressKHR {
                                device_address: info.scratch_data_addr,
                            });
                        max_prim_slices[slot] = &max_primitive_counts[first..end];
                    }
                    // SAFETY: All slices have verified lengths and belong to `self.device`.
                    unsafe {
                        as_ext.cmd_build_acceleration_structures_indirect(
                            cmd_buf,
                            &vk_infos[..infos.len()],
                            indirect_addrs,
                            indirect_strides,
                            &max_prim_slices[..infos.len()],
                        );
                    }
                } else {
                    let mut vk_infos = Vec::with_capacity(infos.len());
                    let mut max_prim_slices: Vec<&[u32]> = Vec::with_capacity(infos.len());

                    for info in infos {
                        let first = info.first_geometry as usize;
                        let count = info.geometry_count as usize;
                        let end = first.checked_add(count).ok_or_else(|| {
                            "HCMD BUILD_AS_INDIRECT geometry slice overflow".to_owned()
                        })?;
                        if end > vk_geoms.len() {
                            return Err(
                                "HCMD BUILD_AS_INDIRECT geometry range out of bounds".to_owned()
                            );
                        }
                        let Ok(&dst_as) = self.acceleration_structures.get(info.dst_as) else {
                            return Ok(());
                        };
                        let src_as = if info.src_as.is_null() {
                            vk::AccelerationStructureKHR::null()
                        } else {
                            match self.acceleration_structures.get(info.src_as) {
                                Ok(&s) => s,
                                Err(_) => return Ok(()),
                            }
                        };
                        let bi = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                            .ty(vk::AccelerationStructureTypeKHR::from_raw(info.ty))
                            .flags(vk::BuildAccelerationStructureFlagsKHR::from_raw(info.flags))
                            .mode(vk::BuildAccelerationStructureModeKHR::from_raw(info.mode))
                            .src_acceleration_structure(src_as)
                            .dst_acceleration_structure(dst_as)
                            .geometries(&vk_geoms[first..end])
                            .scratch_data(vk::DeviceOrHostAddressKHR {
                                device_address: info.scratch_data_addr,
                            });
                        vk_infos.push(bi);
                        max_prim_slices.push(&max_primitive_counts[first..end]);
                    }

                    // SAFETY: All slices have verified lengths and belong to `self.device`.
                    unsafe {
                        as_ext.cmd_build_acceleration_structures_indirect(
                            cmd_buf,
                            &vk_infos,
                            indirect_addrs,
                            indirect_strides,
                            &max_prim_slices,
                        );
                    }
                }
            }

            rt_cmd_op::COPY_AS => {
                let a: &CmdCopyAsArgs = rec.read_pod().map_err(|e| e.to_string())?;
                if let Some(ref as_ext) = self.acceleration_structure_ext {
                    if let (Ok(&src), Ok(&dst)) = (
                        self.acceleration_structures.get(a.src),
                        self.acceleration_structures.get(a.dst),
                    ) {
                        let ci = vk::CopyAccelerationStructureInfoKHR::default()
                            .src(src)
                            .dst(dst)
                            .mode(vk::CopyAccelerationStructureModeKHR::from_raw(a.mode));
                        // SAFETY: `src` and `dst` belong to `self.device`.
                        unsafe {
                            as_ext.cmd_copy_acceleration_structure(cmd_buf, &ci);
                        }
                    }
                }
            }

            rt_cmd_op::COPY_AS_TO_MEMORY => {
                let a: &CmdCopyAsToMemoryArgs = rec.read_pod().map_err(|e| e.to_string())?;
                if let Some(ref as_ext) = self.acceleration_structure_ext {
                    if let Ok(&src) = self.acceleration_structures.get(a.src) {
                        let ci = vk::CopyAccelerationStructureToMemoryInfoKHR::default()
                            .src(src)
                            .dst(vk::DeviceOrHostAddressKHR {
                                device_address: a.dst_device_address,
                            })
                            .mode(vk::CopyAccelerationStructureModeKHR::from_raw(a.mode));
                        // SAFETY: `src` belongs to `self.device`.
                        unsafe {
                            as_ext.cmd_copy_acceleration_structure_to_memory(cmd_buf, &ci);
                        }
                    }
                }
            }

            rt_cmd_op::COPY_MEMORY_TO_AS => {
                let a: &CmdCopyMemoryToAsArgs = rec.read_pod().map_err(|e| e.to_string())?;
                if let Some(ref as_ext) = self.acceleration_structure_ext {
                    if let Ok(&dst) = self.acceleration_structures.get(a.dst) {
                        let ci = vk::CopyMemoryToAccelerationStructureInfoKHR::default()
                            .src(vk::DeviceOrHostAddressConstKHR {
                                device_address: a.src_device_address,
                            })
                            .dst(dst)
                            .mode(vk::CopyAccelerationStructureModeKHR::from_raw(a.mode));
                        // SAFETY: `dst` belongs to `self.device`.
                        unsafe {
                            as_ext.cmd_copy_memory_to_acceleration_structure(cmd_buf, &ci);
                        }
                    }
                }
            }

            rt_cmd_op::WRITE_AS_PROPERTIES => {
                let hdr: &CmdWriteAsPropertiesHeader = rec.read_pod().map_err(|e| e.to_string())?;
                let as_handles: &[HeliosHandle] = rec
                    .read_pod_slice(MAX_HCMD_WRITE_AS_PROPS)
                    .map_err(|e| e.to_string())?;
                if let Some(ref as_ext) = self.acceleration_structure_ext {
                    if let Ok(qp) = self.query_pools.get(hdr.query_pool) {
                        let vk_pool = qp.vk_pool;
                        let mut vk_ases = Vec::with_capacity(as_handles.len());
                        let mut all_valid = true;
                        for &ah in as_handles {
                            if let Ok(&a) = self.acceleration_structures.get(ah) {
                                vk_ases.push(a);
                            } else {
                                all_valid = false;
                                break;
                            }
                        }
                        if all_valid && !vk_ases.is_empty() {
                            // SAFETY: `vk_ases` and `vk_pool` belong to `self.device`.
                            unsafe {
                                as_ext.cmd_write_acceleration_structures_properties(
                                    cmd_buf,
                                    &vk_ases,
                                    vk::QueryType::from_raw(hdr.query_type),
                                    vk_pool,
                                    hdr.first_query,
                                );
                            }
                        }
                    }
                }
            }

            rt_cmd_op::TRACE_RAYS => {
                let a: &CmdTraceRaysArgs = rec.read_pod().map_err(|e| e.to_string())?;
                if let Some(ref rt_pipe_ext) = self.ray_tracing_pipeline_ext {
                    let raygen = to_vk_strided_region(a.raygen);
                    let miss = to_vk_strided_region(a.miss);
                    let hit = to_vk_strided_region(a.hit);
                    let callable = to_vk_strided_region(a.callable);
                    // SAFETY: `cmd_buf` is recording and `VK_KHR_ray_tracing_pipeline` is enabled.
                    unsafe {
                        rt_pipe_ext.cmd_trace_rays(
                            cmd_buf, &raygen, &miss, &hit, &callable, a.width, a.height, a.depth,
                        );
                    }
                }
            }

            rt_cmd_op::TRACE_RAYS_INDIRECT => {
                let a: &CmdTraceRaysIndirectArgs = rec.read_pod().map_err(|e| e.to_string())?;
                if let Some(ref rt_pipe_ext) = self.ray_tracing_pipeline_ext {
                    let raygen = to_vk_strided_region(a.raygen);
                    let miss = to_vk_strided_region(a.miss);
                    let hit = to_vk_strided_region(a.hit);
                    let callable = to_vk_strided_region(a.callable);
                    // SAFETY: `cmd_buf` is recording and `VK_KHR_ray_tracing_pipeline` is enabled.
                    unsafe {
                        rt_pipe_ext.cmd_trace_rays_indirect(
                            cmd_buf,
                            &raygen,
                            &miss,
                            &hit,
                            &callable,
                            a.indirect_device_address,
                        );
                    }
                }
            }

            rt_cmd_op::TRACE_RAYS_INDIRECT2 => {
                let a: &CmdTraceRaysIndirect2Args = rec.read_pod().map_err(|e| e.to_string())?;
                if let Some(ref rt_maint1_ext) = self.ray_tracing_maintenance1_ext {
                    // SAFETY: `cmd_buf` is recording and `VK_KHR_ray_tracing_maintenance1` is enabled.
                    unsafe {
                        rt_maint1_ext.cmd_trace_rays_indirect2(cmd_buf, a.indirect_device_address);
                    }
                }
            }

            rt_cmd_op::SET_RT_PIPELINE_STACK_SIZE => {
                let a: &CmdSetRtPipelineStackSizeArgs =
                    rec.read_pod().map_err(|e| e.to_string())?;
                if let Some(ref rt_pipe_ext) = self.ray_tracing_pipeline_ext {
                    // SAFETY: `cmd_buf` is recording and `VK_KHR_ray_tracing_pipeline` is enabled.
                    unsafe {
                        rt_pipe_ext.cmd_set_ray_tracing_pipeline_stack_size(
                            cmd_buf,
                            a.pipeline_stack_size,
                        );
                    }
                }
            }

            other => {
                return Err(format!("unknown ray tracing HCMD opcode {other:#06x}"));
            }
        }
        Ok(())
    }
}

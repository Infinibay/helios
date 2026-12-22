//! Guest ICD `VK_KHR_acceleration_structure` entrypoints and command recording.

use super::*;

// ---------------------------------------------------------------------------
// Conversion Helpers
// ---------------------------------------------------------------------------

#[inline]
unsafe fn vk_geometry_to_desc(g: &vk::AccelerationStructureGeometryKHR<'_>) -> AsGeometryDesc {
    match g.geometry_type {
        vk::GeometryTypeKHR::TRIANGLES => {
            // SAFETY: `g.geometry_type == TRIANGLES` selects the `triangles` union member.
            let t = unsafe { &g.geometry.triangles };
            AsGeometryDesc {
                geometry_type: g.geometry_type.as_raw(),
                flags: g.flags.as_raw(),
                // SAFETY: Device builds use `device_address` union field.
                addr0: unsafe { t.vertex_data.device_address },
                addr1: unsafe { t.index_data.device_address },
                addr2: unsafe { t.transform_data.device_address },
                stride: t.vertex_stride,
                format_or_aop: t.vertex_format.as_raw(),
                max_vertex: t.max_vertex,
                index_type: t.index_type.as_raw(),
            }
        }
        vk::GeometryTypeKHR::AABBS => {
            // SAFETY: `g.geometry_type == AABBS` selects the `aabbs` union member.
            let a = unsafe { &g.geometry.aabbs };
            AsGeometryDesc {
                geometry_type: g.geometry_type.as_raw(),
                flags: g.flags.as_raw(),
                // SAFETY: Device builds use `device_address` union field.
                addr0: unsafe { a.data.device_address },
                addr1: 0,
                addr2: 0,
                stride: a.stride,
                format_or_aop: 0,
                max_vertex: 0,
                index_type: 0,
            }
        }
        vk::GeometryTypeKHR::INSTANCES => {
            // SAFETY: `g.geometry_type == INSTANCES` selects the `instances` union member.
            let inst = unsafe { &g.geometry.instances };
            AsGeometryDesc {
                geometry_type: g.geometry_type.as_raw(),
                flags: g.flags.as_raw(),
                // SAFETY: Device builds use `device_address` union field.
                addr0: unsafe { inst.data.device_address },
                addr1: 0,
                addr2: 0,
                stride: 0,
                format_or_aop: i32::from(inst.array_of_pointers != vk::FALSE),
                max_vertex: 0,
                index_type: 0,
            }
        }
        other => AsGeometryDesc {
            geometry_type: other.as_raw(),
            flags: g.flags.as_raw(),
            ..Default::default()
        },
    }
}

#[inline]
fn desc_to_cmd_geometry_pod(d: AsGeometryDesc) -> CmdAsGeometryPod {
    CmdAsGeometryPod {
        geometry_type: d.geometry_type,
        flags: d.flags,
        addr0: d.addr0,
        addr1: d.addr1,
        addr2: d.addr2,
        stride: d.stride,
        format_or_aop: d.format_or_aop,
        max_vertex: d.max_vertex,
        index_type: d.index_type,
        _pad: 0,
    }
}

/// Extracts geometries from either `p_geometries` or `pp_geometries` (Vulkan allows either).
unsafe fn extract_build_geometries(
    info: &vk::AccelerationStructureBuildGeometryInfoKHR<'_>,
) -> Vec<AsGeometryDesc> {
    let count = info.geometry_count as usize;
    if count == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count);
    if !info.p_geometries.is_null() {
        // SAFETY: Caller supplies `geometry_count` contiguous geometries.
        let slice = unsafe { slice::from_raw_parts(info.p_geometries, count) };
        for g in slice {
            // SAFETY: Valid `VkAccelerationStructureGeometryKHR`.
            out.push(unsafe { vk_geometry_to_desc(g) });
        }
    } else if !info.pp_geometries.is_null() {
        // SAFETY: Caller supplies `geometry_count` pointers to geometries.
        let ptrs = unsafe { slice::from_raw_parts(info.pp_geometries, count) };
        for &gp in ptrs {
            if !gp.is_null() {
                // SAFETY: Valid non-null `VkAccelerationStructureGeometryKHR` pointer.
                out.push(unsafe { vk_geometry_to_desc(&*gp) });
            } else {
                out.push(AsGeometryDesc::default());
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// VK_KHR_acceleration_structure Entrypoints
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "system" fn vk_get_acceleration_structure_build_sizes_khr(
    device: vk::Device,
    build_type: vk::AccelerationStructureBuildTypeKHR,
    p_build_info: *const vk::AccelerationStructureBuildGeometryInfoKHR<'_>,
    p_max_primitive_counts: *const u32,
    p_size_info: *mut vk::AccelerationStructureBuildSizesInfoKHR<'_>,
) {
    ffi_guard((), || {
        if p_build_info.is_null() || p_size_info.is_null() {
            return;
        }
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        // SAFETY: Both pointers verified non-null above.
        let build_info = unsafe { &*p_build_info };
        let out = unsafe { &mut *p_size_info };
        let geometries = unsafe { extract_build_geometries(build_info) };
        let max_primitive_counts = if build_info.geometry_count > 0
            && !p_max_primitive_counts.is_null()
        {
            // SAFETY: Caller supplies `geometry_count` primitive counts.
            unsafe {
                slice::from_raw_parts(p_max_primitive_counts, build_info.geometry_count as usize)
            }
            .to_vec()
        } else {
            vec![0u32; geometries.len()]
        };

        let req = GetAsBuildSizesReq {
            build_type: build_type.as_raw(),
            as_type: build_info.ty.as_raw(),
            flags: build_info.flags.as_raw(),
            mode: build_info.mode.as_raw(),
            geometries,
            max_primitive_counts,
        };
        let mut w = BinWriter::with_capacity(128);
        if req.encode(&mut w).is_err() {
            return;
        }
        let q = dev.transport.select_thread_queue();
        if let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
            q,
            rt_op::OP_VK_GET_AS_BUILD_SIZES,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            let mut r = BinReader::new(&resp_bytes);
            if let Ok(resp) = GetAsBuildSizesResp::decode(&mut r) {
                if resp.vk_result == vk::Result::SUCCESS.as_raw() {
                    out.acceleration_structure_size = resp.acceleration_structure_size;
                    out.update_scratch_size = resp.update_scratch_size;
                    out.build_scratch_size = resp.build_scratch_size;
                }
            }
        }
    });
}

pub(crate) unsafe extern "system" fn vk_create_acceleration_structure_khr(
    device: vk::Device,
    p_create_info: *const vk::AccelerationStructureCreateInfoKHR<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_acceleration_structure: *mut vk::AccelerationStructureKHR,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_acceleration_structure.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let buffer_h = HeliosHandle(ci.buffer.as_raw());

        let as_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::AccelerationStructure, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };

        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[buffer_h]);

        let req = CreateAsReq {
            as_handle: as_h,
            create_flags: ci.create_flags.as_raw(),
            buffer_handle: buffer_h,
            offset: ci.offset,
            size: ci.size,
            as_type: ci.ty.as_raw(),
            device_address: ci.device_address,
        };
        let mut w = BinWriter::with_capacity(64);
        req.encode(&mut w);

        let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
            q,
            rt_op::OP_VK_CREATE_AS,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            dev.handles
                .lock()
                .free_quarantined(HandleType::AccelerationStructure, as_h, q, 0);
            return vk::Result::ERROR_DEVICE_LOST;
        };

        let mut r = BinReader::new(&resp_bytes);
        let Ok(resp) = CreateAsResp::decode(&mut r) else {
            dev.handles
                .lock()
                .free_quarantined(HandleType::AccelerationStructure, as_h, q, 0);
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let vr = vk::Result::from_raw(resp.vk_result);
        if vr != vk::Result::SUCCESS {
            dev.handles
                .lock()
                .free_quarantined(HandleType::AccelerationStructure, as_h, q, 0);
            return vr;
        }

        {
            let mut h = dev.handles.lock();
            h.acceleration_structures.insert(
                as_h.raw(),
                AccelerationStructureMeta {
                    buffer: buffer_h,
                    offset: ci.offset,
                    size: ci.size,
                    device_address: resp.device_address,
                },
            );
        }

        // SAFETY: `p_acceleration_structure` checked non-null above.
        unsafe {
            *p_acceleration_structure = vk::AccelerationStructureKHR::from_raw(as_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_acceleration_structure_khr(
    device: vk::Device,
    acceleration_structure: vk::AccelerationStructureKHR,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        if acceleration_structure.is_null() {
            return;
        }
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        if let Some(dev) = unsafe { device_inner_from_vk(device) } {
            dev.handles
                .lock()
                .acceleration_structures
                .remove(&acceleration_structure.as_raw());
        }
        destroy_simple_handle(
            device,
            HandleType::AccelerationStructure,
            rt_op::OP_VK_DESTROY_AS,
            acceleration_structure.as_raw(),
        );
    });
}

pub(crate) unsafe extern "system" fn vk_get_acceleration_structure_device_address_khr(
    device: vk::Device,
    p_info: *const vk::AccelerationStructureDeviceAddressInfoKHR<'_>,
) -> vk::DeviceAddress {
    ffi_guard(0, || {
        if p_info.is_null() {
            return 0;
        }
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return 0;
        };
        // SAFETY: `p_info` checked non-null above.
        let info = unsafe { &*p_info };
        let as_h = HeliosHandle(info.acceleration_structure.as_raw());
        if as_h.is_null() {
            return 0;
        }

        // Fast path: immutable device address piggybacked at `vkCreateAccelerationStructureKHR`.
        if let Some(meta) = dev.handles.lock().acceleration_structures.get(&as_h.raw()) {
            if meta.device_address != 0 {
                return meta.device_address;
            }
        }

        // Fallback sync RPC if uncached.
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[as_h]);
        let mut w = BinWriter::with_capacity(16);
        GetAsDeviceAddressReq { as_handle: as_h }.encode(&mut w);
        let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
            q,
            rt_op::OP_VK_GET_AS_DEVICE_ADDRESS,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return 0;
        };
        let mut r = BinReader::new(&resp_bytes);
        let Ok(resp) = GetAsDeviceAddressResp::decode(&mut r) else {
            return 0;
        };
        if resp.vk_result == vk::Result::SUCCESS.as_raw() && resp.device_address != 0 {
            if let Some(meta) = dev
                .handles
                .lock()
                .acceleration_structures
                .get_mut(&as_h.raw())
            {
                meta.device_address = resp.device_address;
            }
            resp.device_address
        } else {
            0
        }
    })
}

pub(crate) unsafe extern "system" fn vk_get_device_acceleration_structure_compatibility_khr(
    device: vk::Device,
    p_version_info: *const vk::AccelerationStructureVersionInfoKHR<'_>,
    p_compatibility: *mut vk::AccelerationStructureCompatibilityKHR,
) {
    ffi_guard((), || {
        if p_version_info.is_null() || p_compatibility.is_null() {
            return;
        }
        // SAFETY: `p_compatibility` checked non-null above.
        unsafe {
            *p_compatibility = vk::AccelerationStructureCompatibilityKHR::INCOMPATIBLE;
        }
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return;
        };
        // SAFETY: `p_version_info` checked non-null above.
        let vi = unsafe { &*p_version_info };
        if vi.p_version_data.is_null() {
            return;
        }
        // SAFETY: Vulkan spec guarantees `pVersionData` points to `2 * VK_UUID_SIZE` (32) bytes.
        let version_data = unsafe { *vi.p_version_data };
        let mut w = BinWriter::with_capacity(32);
        GetDeviceAsCompatibilityReq { version_data }.encode(&mut w);
        let q = dev.transport.select_thread_queue();
        if let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
            q,
            rt_op::OP_VK_GET_DEVICE_AS_COMPATIBILITY,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            let mut r = BinReader::new(&resp_bytes);
            if let Ok(resp) = GetDeviceAsCompatibilityResp::decode(&mut r) {
                if resp.vk_result == vk::Result::SUCCESS.as_raw() {
                    // SAFETY: `p_compatibility` checked non-null above.
                    unsafe {
                        *p_compatibility =
                            vk::AccelerationStructureCompatibilityKHR::from_raw(resp.compatibility);
                    }
                }
            }
        }
    });
}

// Host AS operations (unsupported because `accelerationStructureHostCommands == VK_FALSE`)

pub(super) unsafe extern "system" fn vk_build_acceleration_structures_host_unsupported(
    _device: vk::Device,
    _deferred_operation: vk::DeferredOperationKHR,
    _info_count: u32,
    _p_infos: *const vk::AccelerationStructureBuildGeometryInfoKHR<'_>,
    _pp_build_range_infos: *const *const vk::AccelerationStructureBuildRangeInfoKHR,
) -> vk::Result {
    vk::Result::ERROR_FEATURE_NOT_PRESENT
}

pub(super) unsafe extern "system" fn vk_copy_acceleration_structure_host_unsupported(
    _device: vk::Device,
    _deferred_operation: vk::DeferredOperationKHR,
    _p_info: *const vk::CopyAccelerationStructureInfoKHR<'_>,
) -> vk::Result {
    vk::Result::ERROR_FEATURE_NOT_PRESENT
}

pub(super) unsafe extern "system" fn vk_copy_acceleration_structure_to_memory_host_unsupported(
    _device: vk::Device,
    _deferred_operation: vk::DeferredOperationKHR,
    _p_info: *const vk::CopyAccelerationStructureToMemoryInfoKHR<'_>,
) -> vk::Result {
    vk::Result::ERROR_FEATURE_NOT_PRESENT
}

pub(super) unsafe extern "system" fn vk_copy_memory_to_acceleration_structure_host_unsupported(
    _device: vk::Device,
    _deferred_operation: vk::DeferredOperationKHR,
    _p_info: *const vk::CopyMemoryToAccelerationStructureInfoKHR<'_>,
) -> vk::Result {
    vk::Result::ERROR_FEATURE_NOT_PRESENT
}

pub(super) unsafe extern "system" fn vk_write_acceleration_structures_properties_host_unsupported(
    _device: vk::Device,
    _acceleration_structure_count: u32,
    _p_acceleration_structures: *const vk::AccelerationStructureKHR,
    _query_type: vk::QueryType,
    _data_size: usize,
    _p_data: *mut c_void,
    _stride: usize,
) -> vk::Result {
    vk::Result::ERROR_FEATURE_NOT_PRESENT
}

// ---------------------------------------------------------------------------
// VK_KHR_acceleration_structure Command Recording
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "system" fn vk_cmd_build_acceleration_structures_khr(
    command_buffer: vk::CommandBuffer,
    info_count: u32,
    p_infos: *const vk::AccelerationStructureBuildGeometryInfoKHR<'_>,
    pp_build_range_infos: *const *const vk::AccelerationStructureBuildRangeInfoKHR,
) {
    ffi_guard((), || {
        if info_count == 0 || p_infos.is_null() || pp_build_range_infos.is_null() {
            return;
        }
        // SAFETY: `command_buffer` is a valid dispatchable `IcdCommandBuffer`.
        let Some(cmd) = (unsafe { cb_ref(command_buffer) }) else {
            return;
        };
        let n = info_count as usize;
        // SAFETY: Caller supplies `info_count` build infos and range-info pointers.
        let raw_infos = unsafe { slice::from_raw_parts(p_infos, n) };
        let raw_range_ptrs = unsafe { slice::from_raw_parts(pp_build_range_infos, n) };

        let mut pod_infos = Vec::with_capacity(n);
        let mut pod_geoms = Vec::new();
        let mut pod_ranges = Vec::new();
        let mut dst_backing_ranges = Vec::new();

        {
            let handles = cmd.dev.handles.lock();
            for (info, &range_ptr) in raw_infos.iter().zip(raw_range_ptrs.iter()) {
                let first_geometry = pod_geoms.len() as u32;
                let geoms = unsafe { extract_build_geometries(info) };
                let gcount = geoms.len();
                for g in geoms {
                    pod_geoms.push(desc_to_cmd_geometry_pod(g));
                }
                if gcount > 0 && !range_ptr.is_null() {
                    // SAFETY: Caller supplies `geometry_count` build ranges for this info.
                    for r in unsafe { slice::from_raw_parts(range_ptr, gcount) } {
                        pod_ranges.push(CmdAsBuildRangePod {
                            primitive_count: r.primitive_count,
                            primitive_offset: r.primitive_offset,
                            first_vertex: r.first_vertex,
                            transform_offset: r.transform_offset,
                        });
                    }
                } else {
                    for _ in 0..gcount {
                        pod_ranges.push(CmdAsBuildRangePod::default());
                    }
                }

                let dst_h = HeliosHandle(info.dst_acceleration_structure.as_raw());
                if let Some(meta) = handles.acceleration_structures.get(&dst_h.raw()) {
                    dst_backing_ranges.push((meta.buffer, meta.offset, meta.size));
                }
                pod_infos.push(CmdBuildAsInfoPod {
                    ty: info.ty.as_raw(),
                    flags: info.flags.as_raw(),
                    mode: info.mode.as_raw(),
                    geometry_count: gcount as u32,
                    src_as: HeliosHandle(info.src_acceleration_structure.as_raw()),
                    dst_as: dst_h,
                    // SAFETY: Device command uses `device_address` union field.
                    scratch_data_addr: unsafe { info.scratch_data.device_address },
                    first_geometry,
                    _pad: 0,
                });
            }
        }

        cmd.recorder.lock().cmd_build_acceleration_structures(
            &pod_infos,
            &pod_geoms,
            &pod_ranges,
            &dst_backing_ranges,
        );
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_build_acceleration_structures_indirect_khr(
    command_buffer: vk::CommandBuffer,
    info_count: u32,
    p_infos: *const vk::AccelerationStructureBuildGeometryInfoKHR<'_>,
    p_indirect_device_addresses: *const vk::DeviceAddress,
    p_indirect_strides: *const u32,
    pp_max_primitive_counts: *const *const u32,
) {
    ffi_guard((), || {
        if info_count == 0
            || p_infos.is_null()
            || p_indirect_device_addresses.is_null()
            || p_indirect_strides.is_null()
            || pp_max_primitive_counts.is_null()
        {
            return;
        }
        // SAFETY: `command_buffer` is a valid dispatchable `IcdCommandBuffer`.
        let Some(cmd) = (unsafe { cb_ref(command_buffer) }) else {
            return;
        };
        let n = info_count as usize;
        // SAFETY: Caller supplies `info_count` entries for all four arrays.
        let raw_infos = unsafe { slice::from_raw_parts(p_infos, n) };
        let indirect_addrs = unsafe { slice::from_raw_parts(p_indirect_device_addresses, n) };
        let indirect_strides = unsafe { slice::from_raw_parts(p_indirect_strides, n) };
        let max_prim_ptrs = unsafe { slice::from_raw_parts(pp_max_primitive_counts, n) };

        let mut pod_infos = Vec::with_capacity(n);
        let mut pod_geoms = Vec::new();
        let mut max_prims = Vec::new();
        let mut dst_backing_ranges = Vec::new();

        {
            let handles = cmd.dev.handles.lock();
            for (info, &mp_ptr) in raw_infos.iter().zip(max_prim_ptrs.iter()) {
                let first_geometry = pod_geoms.len() as u32;
                let geoms = unsafe { extract_build_geometries(info) };
                let gcount = geoms.len();
                for g in geoms {
                    pod_geoms.push(desc_to_cmd_geometry_pod(g));
                }
                if gcount > 0 && !mp_ptr.is_null() {
                    // SAFETY: Caller supplies `geometry_count` max primitive counts.
                    max_prims.extend_from_slice(unsafe { slice::from_raw_parts(mp_ptr, gcount) });
                } else {
                    max_prims.resize(max_prims.len() + gcount, 0);
                }

                let dst_h = HeliosHandle(info.dst_acceleration_structure.as_raw());
                if let Some(meta) = handles.acceleration_structures.get(&dst_h.raw()) {
                    dst_backing_ranges.push((meta.buffer, meta.offset, meta.size));
                }
                pod_infos.push(CmdBuildAsInfoPod {
                    ty: info.ty.as_raw(),
                    flags: info.flags.as_raw(),
                    mode: info.mode.as_raw(),
                    geometry_count: gcount as u32,
                    src_as: HeliosHandle(info.src_acceleration_structure.as_raw()),
                    dst_as: dst_h,
                    // SAFETY: Device command uses `device_address` union field.
                    scratch_data_addr: unsafe { info.scratch_data.device_address },
                    first_geometry,
                    _pad: 0,
                });
            }
        }

        cmd.recorder
            .lock()
            .cmd_build_acceleration_structures_indirect(
                &pod_infos,
                &pod_geoms,
                indirect_addrs,
                indirect_strides,
                &max_prims,
                &dst_backing_ranges,
            );
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_copy_acceleration_structure_khr(
    command_buffer: vk::CommandBuffer,
    p_info: *const vk::CopyAccelerationStructureInfoKHR<'_>,
) {
    ffi_guard((), || {
        if p_info.is_null() {
            return;
        }
        // SAFETY: `command_buffer` is a valid dispatchable `IcdCommandBuffer`.
        let Some(cmd) = (unsafe { cb_ref(command_buffer) }) else {
            return;
        };
        // SAFETY: `p_info` checked non-null above.
        let info = unsafe { &*p_info };
        let dst_backing = cmd
            .dev
            .handles
            .lock()
            .acceleration_structures
            .get(&info.dst.as_raw())
            .map(|m| (m.buffer, m.offset, m.size));
        cmd.recorder.lock().cmd_copy_acceleration_structure(
            info.src,
            info.dst,
            info.mode,
            dst_backing,
        );
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_copy_acceleration_structure_to_memory_khr(
    command_buffer: vk::CommandBuffer,
    p_info: *const vk::CopyAccelerationStructureToMemoryInfoKHR<'_>,
) {
    ffi_guard((), || {
        if p_info.is_null() {
            return;
        }
        // SAFETY: `command_buffer` is a valid dispatchable `IcdCommandBuffer`.
        let Some(cmd) = (unsafe { cb_ref(command_buffer) }) else {
            return;
        };
        // SAFETY: `p_info` checked non-null above.
        let info = unsafe { &*p_info };
        // SAFETY: Device command uses `device_address` union field.
        let dst_addr = unsafe { info.dst.device_address };
        // Resolve BDA back to a tracked guest buffer if present so `HostShadow` readback stays coherent.
        let dst_buffer_range = {
            let handles = cmd.dev.handles.lock();
            handles.buffers.iter().find_map(|(&raw_h, b)| {
                let base = b.cached_device_address?;
                if dst_addr >= base && dst_addr < base.saturating_add(b.size) {
                    Some((HeliosHandle(raw_h), dst_addr - base, u64::MAX))
                } else {
                    None
                }
            })
        };
        cmd.recorder
            .lock()
            .cmd_copy_acceleration_structure_to_memory(
                info.src,
                dst_addr,
                info.mode,
                dst_buffer_range,
            );
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_copy_memory_to_acceleration_structure_khr(
    command_buffer: vk::CommandBuffer,
    p_info: *const vk::CopyMemoryToAccelerationStructureInfoKHR<'_>,
) {
    ffi_guard((), || {
        if p_info.is_null() {
            return;
        }
        // SAFETY: `command_buffer` is a valid dispatchable `IcdCommandBuffer`.
        let Some(cmd) = (unsafe { cb_ref(command_buffer) }) else {
            return;
        };
        // SAFETY: `p_info` checked non-null above.
        let info = unsafe { &*p_info };
        // SAFETY: Device command uses `device_address` union field.
        let src_addr = unsafe { info.src.device_address };
        let dst_backing = cmd
            .dev
            .handles
            .lock()
            .acceleration_structures
            .get(&info.dst.as_raw())
            .map(|m| (m.buffer, m.offset, m.size));
        cmd.recorder
            .lock()
            .cmd_copy_memory_to_acceleration_structure(src_addr, info.dst, info.mode, dst_backing);
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_write_acceleration_structures_properties_khr(
    command_buffer: vk::CommandBuffer,
    acceleration_structure_count: u32,
    p_acceleration_structures: *const vk::AccelerationStructureKHR,
    query_type: vk::QueryType,
    query_pool: vk::QueryPool,
    first_query: u32,
) {
    ffi_guard((), || {
        if acceleration_structure_count == 0 || p_acceleration_structures.is_null() {
            return;
        }
        // SAFETY: `command_buffer` is a valid dispatchable `IcdCommandBuffer`.
        let Some(cmd) = (unsafe { cb_ref(command_buffer) }) else {
            return;
        };
        // SAFETY: Caller supplies `acceleration_structure_count` AS handles.
        let handles: Vec<HeliosHandle> = unsafe {
            slice::from_raw_parts(
                p_acceleration_structures,
                acceleration_structure_count as usize,
            )
        }
        .iter()
        .map(|a| HeliosHandle(a.as_raw()))
        .collect();
        cmd.recorder
            .lock()
            .cmd_write_acceleration_structures_properties(
                &handles,
                query_type,
                query_pool,
                first_query,
            );
    });
}

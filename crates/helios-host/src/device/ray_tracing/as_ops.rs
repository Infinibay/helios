//! Host `VK_KHR_acceleration_structure` RPC handlers for `VmVkDevice`.

use super::*;

/// Converts a protocol [`AsGeometryDesc`] into an `ash` [`vk::AccelerationStructureGeometryKHR`].
pub(crate) fn as_geometry_desc_to_vk(
    g: &AsGeometryDesc,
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
                "unsupported VkGeometryTypeKHR raw value {}",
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
    // -----------------------------------------------------------------------
    // VK_KHR_acceleration_structure Handlers
    // -----------------------------------------------------------------------

    pub(crate) fn handle_get_as_build_sizes(&self, req: GetAsBuildSizesReq) -> DispatchOutcome {
        let Some(ref as_ext) = self.acceleration_structure_ext else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_EXTENSION_NOT_PRESENT.as_raw(),
                HeliosErrorCode::UnsupportedFeature,
                "VK_KHR_acceleration_structure not enabled on host device",
            );
        };
        if req.geometries.len() != req.max_primitive_counts.len() {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::MalformedPayload,
                format!(
                    "GetAsBuildSizes geometry_count ({}) != max_primitive_counts.len() ({})",
                    req.geometries.len(),
                    req.max_primitive_counts.len()
                ),
            );
        }

        let mut vk_geoms = Vec::with_capacity(req.geometries.len());
        for g in &req.geometries {
            match as_geometry_desc_to_vk(g) {
                Ok(vg) => vk_geoms.push(vg),
                Err(msg) => {
                    return DispatchOutcome::err_reply(
                        vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                        HeliosErrorCode::MalformedPayload,
                        msg,
                    );
                }
            }
        }

        let build_info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(vk::AccelerationStructureTypeKHR::from_raw(req.as_type))
            .flags(vk::BuildAccelerationStructureFlagsKHR::from_raw(req.flags))
            .mode(vk::BuildAccelerationStructureModeKHR::from_raw(req.mode))
            .geometries(&vk_geoms);
        let mut size_info = vk::AccelerationStructureBuildSizesInfoKHR::default();

        // SAFETY: `vk_geoms` and `req.max_primitive_counts` have matching lengths and remain live.
        unsafe {
            as_ext.get_acceleration_structure_build_sizes(
                vk::AccelerationStructureBuildTypeKHR::from_raw(req.build_type),
                &build_info,
                &req.max_primitive_counts,
                &mut size_info,
            );
        }

        let mut w = BinWriter::with_capacity(32);
        GetAsBuildSizesResp {
            vk_result: vk::Result::SUCCESS.as_raw(),
            acceleration_structure_size: size_info.acceleration_structure_size,
            update_scratch_size: size_info.update_scratch_size,
            build_scratch_size: size_info.build_scratch_size,
        }
        .encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    pub(crate) fn handle_create_as(
        &mut self,
        req: CreateAsReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let Some(ref as_ext) = self.acceleration_structure_ext else {
            let err = vk::Result::ERROR_EXTENSION_NOT_PRESENT.as_raw();
            let _ = self
                .acceleration_structures
                .insert_poisoned(req.as_handle, err);
            return self.fail_or_poison(
                wants_reply,
                seq_id,
                queue_id,
                rt_op::OP_VK_CREATE_AS,
                req.as_handle,
                err,
                HeliosErrorCode::UnsupportedFeature,
                "VK_KHR_acceleration_structure not enabled on host device",
                status_block,
            );
        };

        let (vk_buffer, buf_size) = match self.buffers.get(req.buffer_handle) {
            Ok(b) => match b.vk_buffer {
                Some(vb) => (vb, b.size),
                None => {
                    let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                    let _ = self
                        .acceleration_structures
                        .insert_poisoned(req.as_handle, err);
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        rt_op::OP_VK_CREATE_AS,
                        req.as_handle,
                        err,
                        HeliosErrorCode::InvalidHandle,
                        "acceleration structure backing buffer is not bound to memory",
                        status_block,
                    );
                }
            },
            Err(e) => {
                let _ = self
                    .acceleration_structures
                    .insert_poisoned(req.as_handle, e.vk_result());
                return self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    rt_op::OP_VK_CREATE_AS,
                    req.as_handle,
                    e.vk_result(),
                    HeliosErrorCode::InvalidHandle,
                    format!("unknown buffer handle in CreateAccelerationStructure: {e:?}"),
                    status_block,
                );
            }
        };

        if !req
            .offset
            .checked_add(req.size)
            .is_some_and(|end| end <= buf_size)
        {
            let err = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY.as_raw();
            let _ = self
                .acceleration_structures
                .insert_poisoned(req.as_handle, err);
            return self.fail_or_poison(
                wants_reply,
                seq_id,
                queue_id,
                rt_op::OP_VK_CREATE_AS,
                req.as_handle,
                err,
                HeliosErrorCode::InvalidArenaRef,
                format!(
                    "CreateAccelerationStructure offset ({}) + size ({}) exceeds buffer size ({})",
                    req.offset, req.size, buf_size
                ),
                status_block,
            );
        }

        let mut ci = vk::AccelerationStructureCreateInfoKHR::default()
            .create_flags(vk::AccelerationStructureCreateFlagsKHR::from_raw(
                req.create_flags,
            ))
            .buffer(vk_buffer)
            .offset(req.offset)
            .size(req.size)
            .ty(vk::AccelerationStructureTypeKHR::from_raw(req.as_type));
        if req.device_address != 0 {
            ci = ci.device_address(req.device_address);
        }

        // SAFETY: `vk_buffer` is valid, memory-bound, and bounds-checked above.
        match unsafe { as_ext.create_acceleration_structure(&ci, None) } {
            Ok(vk_as) => {
                let addr_info = vk::AccelerationStructureDeviceAddressInfoKHR::default()
                    .acceleration_structure(vk_as);
                // SAFETY: `vk_as` was just created on `self.device`.
                let device_address =
                    unsafe { as_ext.get_acceleration_structure_device_address(&addr_info) };

                if let Err(e) = self.acceleration_structures.insert(req.as_handle, vk_as) {
                    // SAFETY: Clean up created AS on slab insert failure.
                    unsafe {
                        as_ext.destroy_acceleration_structure(vk_as, None);
                    }
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        rt_op::OP_VK_CREATE_AS,
                        req.as_handle,
                        e.vk_result(),
                        HeliosErrorCode::InvalidHandle,
                        format!("CreateAccelerationStructure slab insert failed: {e:?}"),
                        status_block,
                    );
                }

                if wants_reply {
                    let mut w = BinWriter::with_capacity(16);
                    CreateAsResp {
                        vk_result: vk::Result::SUCCESS.as_raw(),
                        device_address,
                    }
                    .encode(&mut w);
                    DispatchOutcome::ok_reply(w.into_vec())
                } else {
                    DispatchOutcome::none()
                }
            }
            Err(e) => {
                let _ = self
                    .acceleration_structures
                    .insert_poisoned(req.as_handle, e.as_raw());
                self.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    rt_op::OP_VK_CREATE_AS,
                    req.as_handle,
                    e.as_raw(),
                    HeliosErrorCode::InternalError,
                    format!("vkCreateAccelerationStructureKHR failed: {e:?}"),
                    status_block,
                )
            }
        }
    }

    pub(crate) fn handle_destroy_as(
        &mut self,
        handle: HeliosHandle,
        wants_reply: bool,
    ) -> DispatchOutcome {
        if let Ok(Some(vk_as)) = self.acceleration_structures.remove(handle) {
            if let Some(ref as_ext) = self.acceleration_structure_ext {
                // SAFETY: `vk_as` belongs to `self.device`.
                unsafe {
                    as_ext.destroy_acceleration_structure(vk_as, None);
                }
            }
        }
        self.ok_if_sync(wants_reply)
    }

    pub(crate) fn handle_get_as_device_address(
        &self,
        req: GetAsDeviceAddressReq,
    ) -> DispatchOutcome {
        let Some(ref as_ext) = self.acceleration_structure_ext else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_EXTENSION_NOT_PRESENT.as_raw(),
                HeliosErrorCode::UnsupportedFeature,
                "VK_KHR_acceleration_structure not enabled on host device",
            );
        };
        let Ok(&vk_as) = self.acceleration_structures.get(req.as_handle) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "unknown acceleration structure handle",
            );
        };
        let info =
            vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(vk_as);
        // SAFETY: `vk_as` belongs to `self.device`.
        let device_address = unsafe { as_ext.get_acceleration_structure_device_address(&info) };
        let mut w = BinWriter::with_capacity(16);
        GetAsDeviceAddressResp {
            vk_result: vk::Result::SUCCESS.as_raw(),
            device_address,
        }
        .encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }

    pub(crate) fn handle_get_device_as_compatibility(
        &self,
        req: GetDeviceAsCompatibilityReq,
    ) -> DispatchOutcome {
        let Some(ref as_ext) = self.acceleration_structure_ext else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_EXTENSION_NOT_PRESENT.as_raw(),
                HeliosErrorCode::UnsupportedFeature,
                "VK_KHR_acceleration_structure not enabled on host device",
            );
        };
        let version_info =
            vk::AccelerationStructureVersionInfoKHR::default().version_data(&req.version_data);
        // SAFETY: `req.version_data` is a 32-byte (`2 * VK_UUID_SIZE`) array on stack.
        let compat =
            unsafe { as_ext.get_device_acceleration_structure_compatibility(&version_info) };
        let mut w = BinWriter::with_capacity(16);
        GetDeviceAsCompatibilityResp {
            vk_result: vk::Result::SUCCESS.as_raw(),
            compatibility: compat.as_raw(),
        }
        .encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }
}

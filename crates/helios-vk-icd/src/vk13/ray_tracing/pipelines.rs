//! Guest ICD `VK_KHR_ray_tracing_pipeline` and `VK_KHR_ray_tracing_maintenance1` entrypoints.

use super::*;

#[inline]
unsafe fn strided_region_from_ptr(
    p: *const vk::StridedDeviceAddressRegionKHR,
) -> CmdStridedDeviceAddressRegionPod {
    if p.is_null() {
        CmdStridedDeviceAddressRegionPod::default()
    } else {
        // SAFETY: Caller passes valid non-null `VkStridedDeviceAddressRegionKHR`.
        let r = unsafe { &*p };
        CmdStridedDeviceAddressRegionPod {
            device_address: r.device_address,
            stride: r.stride,
            size: r.size,
        }
    }
}

unsafe fn encode_rt_shader_stage(
    dev: &crate::IcdDeviceInner,
    q: u16,
    stage: &vk::PipelineShaderStageCreateInfo<'_>,
    temp_modules: &mut Vec<HeliosHandle>,
) -> Result<RtShaderStageDesc, vk::Result> {
    // SAFETY: `stage.p_name` is a valid NUL-terminated C string per Vulkan spec.
    let entry_name = unsafe { cstr_to_string(stage.p_name, "main") };
    let mut module_h = HeliosHandle(stage.module.as_raw());

    // `VK_KHR_maintenance5`: synthesize transient shader module when `stage.module == NULL`
    // and `VkShaderModuleCreateInfo` is chained in `stage.p_next`.
    if module_h.is_null() {
        // SAFETY: Valid Vulkan `pNext` chain.
        if let Some(sm_ci) = unsafe {
            find_pnext_const::<vk::ShaderModuleCreateInfo<'_>>(
                stage.p_next,
                vk::StructureType::SHADER_MODULE_CREATE_INFO,
            )
        } {
            if sm_ci.code_size > 0 && sm_ci.code_size.is_multiple_of(4) && !sm_ci.p_code.is_null() {
                // SAFETY: Caller supplies `code_size` valid bytes of SPIR-V.
                let spirv =
                    unsafe { slice::from_raw_parts(sm_ci.p_code.cast::<u8>(), sm_ci.code_size) };
                let tmp_h = {
                    let mut h = dev.handles.lock();
                    h.alloc(HandleType::ShaderModule, |qid| {
                        dev.transport.consumed_cmd_seq(qid)
                    })
                    .ok_or(vk::Result::ERROR_TOO_MANY_OBJECTS)?
                };
                let req = CreateShaderModuleReq {
                    shader_handle: tmp_h,
                    blake3_hash: [0u8; 32],
                    spirv_bytes: spirv.to_vec(),
                };
                let mut w = BinWriter::with_capacity(spirv.len() + 64);
                req.encode(&mut w)
                    .map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED)?;
                let (q_used, seq) = dev
                    .transport
                    .send_async_on_queue(
                        q,
                        OP_VK_CREATE_SHADER_MODULE,
                        0,
                        dev.context_id,
                        w.as_slice(),
                    )
                    .map_err(|_| vk::Result::ERROR_DEVICE_LOST)?;
                dev.handles.lock().stamp_origin(tmp_h, q_used, seq);
                module_h = tmp_h;
                temp_modules.push(tmp_h);
            }
        }
    }

    let mut spec_map_entries = Vec::new();
    let mut spec_data = Vec::new();
    if !stage.p_specialization_info.is_null() {
        // SAFETY: Non-null `VkSpecializationInfo`.
        let si = unsafe { &*stage.p_specialization_info };
        if si.map_entry_count > 0 && !si.p_map_entries.is_null() {
            // SAFETY: Caller supplies `map_entry_count` entries.
            for e in unsafe { slice::from_raw_parts(si.p_map_entries, si.map_entry_count as usize) }
            {
                spec_map_entries.push(RtSpecializationMapEntryDesc {
                    constant_id: e.constant_id,
                    offset: e.offset,
                    size: e.size as u32,
                });
            }
        }
        if si.data_size > 0 && !si.p_data.is_null() {
            // SAFETY: Caller supplies `data_size` valid bytes.
            spec_data.extend_from_slice(unsafe {
                slice::from_raw_parts(si.p_data.cast::<u8>(), si.data_size)
            });
        }
    }

    // `VK_EXT_subgroup_size_control` / Vulkan 1.3 core `requiredSubgroupSize`.
    // SAFETY: Valid Vulkan `pNext` chain.
    let required_subgroup_size = unsafe {
        find_pnext_const::<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'_>>(
            stage.p_next,
            vk::StructureType::PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        )
    }
    .map_or(0, |sg| sg.required_subgroup_size);

    Ok(RtShaderStageDesc {
        flags: stage.flags.as_raw(),
        stage: stage.stage.as_raw(),
        module: module_h,
        entry_name,
        spec_map_entries,
        spec_data,
        required_subgroup_size,
    })
}

// ---------------------------------------------------------------------------
// VK_KHR_ray_tracing_pipeline & VK_KHR_ray_tracing_maintenance1 Entrypoints
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "system" fn vk_create_ray_tracing_pipelines_khr(
    device: vk::Device,
    deferred_operation: vk::DeferredOperationKHR,
    pipeline_cache: vk::PipelineCache,
    create_info_count: u32,
    p_create_infos: *const vk::RayTracingPipelineCreateInfoKHR<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_pipelines: *mut vk::Pipeline,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if create_info_count == 0 {
            return if deferred_operation.is_null() {
                vk::Result::SUCCESS
            } else {
                vk::Result::OPERATION_NOT_DEFERRED_KHR
            };
        }
        if p_create_infos.is_null() || p_pipelines.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `create_info_count` RT pipeline create infos.
        let infos = unsafe { slice::from_raw_parts(p_create_infos, create_info_count as usize) };
        let q = dev.transport.select_thread_queue();
        let cache_h = HeliosHandle(pipeline_cache.as_raw());
        let cr_handle_size = dev
            .snapshot
            .ray_tracing
            .shader_group_handle_capture_replay_size as usize;

        let mut descs = Vec::with_capacity(infos.len());
        let mut handles_out = Vec::with_capacity(infos.len());
        let mut temp_modules = Vec::new();
        let mut deps = Vec::new();
        if !cache_h.is_null() {
            deps.push(cache_h);
        }

        for ci in infos {
            let pipe_h = {
                let mut h = dev.handles.lock();
                match h.alloc(HandleType::Pipeline, |qid| {
                    dev.transport.consumed_cmd_seq(qid)
                }) {
                    Some(handle) => handle,
                    None => {
                        for &ph in &handles_out {
                            h.free_quarantined(HandleType::Pipeline, ph, q, 0);
                        }
                        drop(h);
                        destroy_temp_shader_modules(&dev, q, &temp_modules);
                        return vk::Result::ERROR_TOO_MANY_OBJECTS;
                    }
                }
            };
            handles_out.push(pipe_h);

            let mut stages = Vec::with_capacity(ci.stage_count as usize);
            if ci.stage_count > 0 && !ci.p_stages.is_null() {
                // SAFETY: Caller supplies `stage_count` stages.
                for st in unsafe { slice::from_raw_parts(ci.p_stages, ci.stage_count as usize) } {
                    let sd = match unsafe { encode_rt_shader_stage(&dev, q, st, &mut temp_modules) }
                    {
                        Ok(sd) => sd,
                        Err(err) => {
                            let mut h = dev.handles.lock();
                            for &ph in &handles_out {
                                h.free_quarantined(HandleType::Pipeline, ph, q, 0);
                            }
                            drop(h);
                            destroy_temp_shader_modules(&dev, q, &temp_modules);
                            return err;
                        }
                    };
                    deps.push(sd.module);
                    stages.push(sd);
                }
            }

            let mut groups = Vec::with_capacity(ci.group_count as usize);
            if ci.group_count > 0 && !ci.p_groups.is_null() {
                // SAFETY: Caller supplies `group_count` shader group create infos.
                for g in unsafe { slice::from_raw_parts(ci.p_groups, ci.group_count as usize) } {
                    let capture_replay_handle = if !g.p_shader_group_capture_replay_handle.is_null()
                        && cr_handle_size > 0
                    {
                        // SAFETY: Caller supplies `shaderGroupHandleCaptureReplaySize` bytes.
                        unsafe {
                            slice::from_raw_parts(
                                g.p_shader_group_capture_replay_handle.cast::<u8>(),
                                cr_handle_size,
                            )
                        }
                        .to_vec()
                    } else {
                        Vec::new()
                    };
                    groups.push(RtShaderGroupDesc {
                        ty: g.ty.as_raw(),
                        general_shader: g.general_shader,
                        closest_hit_shader: g.closest_hit_shader,
                        any_hit_shader: g.any_hit_shader,
                        intersection_shader: g.intersection_shader,
                        capture_replay_handle,
                    });
                }
            }

            let mut libraries = Vec::new();
            if !ci.p_library_info.is_null() {
                // SAFETY: Non-null `VkPipelineLibraryCreateInfoKHR`.
                let li = unsafe { &*ci.p_library_info };
                if li.library_count > 0 && !li.p_libraries.is_null() {
                    // SAFETY: Caller supplies `library_count` pipeline handles.
                    for &lp in
                        unsafe { slice::from_raw_parts(li.p_libraries, li.library_count as usize) }
                    {
                        let lh = HeliosHandle(lp.as_raw());
                        deps.push(lh);
                        libraries.push(lh);
                    }
                }
            }

            let (
                has_library_interface,
                max_pipeline_ray_payload_size,
                max_pipeline_ray_hit_attribute_size,
            ) = if !ci.p_library_interface.is_null() {
                // SAFETY: Non-null `VkRayTracingPipelineInterfaceCreateInfoKHR`.
                let iface = unsafe { &*ci.p_library_interface };
                (
                    true,
                    iface.max_pipeline_ray_payload_size,
                    iface.max_pipeline_ray_hit_attribute_size,
                )
            } else {
                (false, 0, 0)
            };

            let mut dynamic_states = Vec::new();
            if !ci.p_dynamic_state.is_null() {
                // SAFETY: Non-null `VkPipelineDynamicStateCreateInfo`.
                let dy = unsafe { &*ci.p_dynamic_state };
                if dy.dynamic_state_count > 0 && !dy.p_dynamic_states.is_null() {
                    // SAFETY: Caller supplies `dynamic_state_count` dynamic states.
                    for &ds in unsafe {
                        slice::from_raw_parts(dy.p_dynamic_states, dy.dynamic_state_count as usize)
                    } {
                        dynamic_states.push(ds.as_raw());
                    }
                }
            }

            // Optional `VkPipelineCreateFlags2CreateInfoKHR` in `pNext`.
            // SAFETY: Valid Vulkan `pNext` chain.
            let (has_flags2, flags2) = unsafe {
                find_pnext_const::<vk::PipelineCreateFlags2CreateInfoKHR<'_>>(
                    ci.p_next,
                    vk::StructureType::PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR,
                )
            }
            .map_or((false, 0), |f2| (true, f2.flags.as_raw()));

            let layout_h = HeliosHandle(ci.layout.as_raw());
            if !layout_h.is_null() {
                deps.push(layout_h);
            }

            descs.push(RayTracingPipelineDesc {
                pipeline_handle: pipe_h,
                flags: ci.flags.as_raw(),
                has_flags2,
                flags2,
                stages,
                groups,
                max_pipeline_ray_recursion_depth: ci.max_pipeline_ray_recursion_depth,
                libraries,
                has_library_interface,
                max_pipeline_ray_payload_size,
                max_pipeline_ray_hit_attribute_size,
                dynamic_states,
                layout: layout_h,
            });
        }

        ensure_deps_on_queue(&dev, q, &deps);

        let req = CreateRayTracingPipelinesReq {
            pipeline_cache: cache_h,
            pipelines: descs,
        };
        let mut w = BinWriter::with_capacity(512);
        if req.encode(&mut w).is_err() {
            let mut h = dev.handles.lock();
            for &ph in &handles_out {
                h.free_quarantined(HandleType::Pipeline, ph, q, 0);
            }
            drop(h);
            destroy_temp_shader_modules(&dev, q, &temp_modules);
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }

        let call_res = dev.transport.call_sync_on_queue(
            q,
            rt_op::OP_VK_CREATE_RT_PIPELINES,
            0,
            dev.context_id,
            w.as_slice(),
        );
        destroy_temp_shader_modules(&dev, q, &temp_modules);

        let Ok((_, resp_bytes)) = call_res else {
            let mut h = dev.handles.lock();
            for (i, &ph) in handles_out.iter().enumerate() {
                h.free_quarantined(HandleType::Pipeline, ph, q, 0);
                // SAFETY: Caller supplies `create_info_count` output pipeline slots.
                unsafe {
                    *p_pipelines.add(i) = vk::Pipeline::null();
                }
            }
            return vk::Result::ERROR_DEVICE_LOST;
        };

        let mut r = BinReader::new(&resp_bytes);
        let vr = VkResultResp::decode(&mut r)
            .map(|resp| vk::Result::from_raw(resp.vk_result))
            .unwrap_or(vk::Result::ERROR_DEVICE_LOST);

        if vr != vk::Result::SUCCESS {
            let mut h = dev.handles.lock();
            for (i, &ph) in handles_out.iter().enumerate() {
                h.free_quarantined(HandleType::Pipeline, ph, q, 0);
                // SAFETY: Caller supplies `create_info_count` output pipeline slots.
                unsafe {
                    *p_pipelines.add(i) = vk::Pipeline::null();
                }
            }
            return vr;
        }

        for (i, &ph) in handles_out.iter().enumerate() {
            // SAFETY: Caller supplies `create_info_count` output pipeline slots.
            unsafe {
                *p_pipelines.add(i) = vk::Pipeline::from_raw(ph.raw());
            }
        }

        if deferred_operation.is_null() {
            vk::Result::SUCCESS
        } else {
            vk::Result::OPERATION_NOT_DEFERRED_KHR
        }
    })
}

unsafe fn get_rt_shader_group_handles_common(
    device: vk::Device,
    pipeline: vk::Pipeline,
    first_group: u32,
    group_count: u32,
    data_size: usize,
    p_data: *mut c_void,
    opcode: u16,
) -> vk::Result {
    // SAFETY: `device` is a valid dispatchable `IcdDevice`.
    let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
        return vk::Result::ERROR_DEVICE_LOST;
    };
    if data_size == 0 || group_count == 0 {
        return vk::Result::SUCCESS;
    }
    if p_data.is_null() {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    }
    let Ok(data_size_u32) = u32::try_from(data_size) else {
        return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
    };
    let pipe_h = HeliosHandle(pipeline.as_raw());
    let q = dev.transport.select_thread_queue();
    ensure_deps_on_queue(&dev, q, &[pipe_h]);

    let mut w = BinWriter::with_capacity(24);
    GetRtShaderGroupHandlesReq {
        pipeline_handle: pipe_h,
        first_group,
        group_count,
        data_size: data_size_u32,
    }
    .encode(&mut w);

    let Ok((_, resp_bytes)) =
        dev.transport
            .call_sync_on_queue(q, opcode, 0, dev.context_id, w.as_slice())
    else {
        return vk::Result::ERROR_DEVICE_LOST;
    };
    let mut r = BinReader::new(&resp_bytes);
    let Ok(resp) = GetRtShaderGroupHandlesResp::decode(&mut r) else {
        return vk::Result::ERROR_DEVICE_LOST;
    };
    let vr = vk::Result::from_raw(resp.vk_result);
    if vr != vk::Result::SUCCESS {
        return vr;
    }
    let n = data_size.min(resp.data.len());
    // SAFETY: Caller supplies `data_size` writable bytes in `p_data`.
    unsafe {
        ptr::copy_nonoverlapping(resp.data.as_ptr(), p_data.cast::<u8>(), n);
    }
    vk::Result::SUCCESS
}

pub(crate) unsafe extern "system" fn vk_get_ray_tracing_shader_group_handles_khr(
    device: vk::Device,
    pipeline: vk::Pipeline,
    first_group: u32,
    group_count: u32,
    data_size: usize,
    p_data: *mut c_void,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || unsafe {
        get_rt_shader_group_handles_common(
            device,
            pipeline,
            first_group,
            group_count,
            data_size,
            p_data,
            rt_op::OP_VK_GET_RT_SHADER_GROUP_HANDLES,
        )
    })
}

pub(crate) unsafe extern "system" fn vk_get_ray_tracing_capture_replay_shader_group_handles_khr(
    device: vk::Device,
    pipeline: vk::Pipeline,
    first_group: u32,
    group_count: u32,
    data_size: usize,
    p_data: *mut c_void,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || unsafe {
        get_rt_shader_group_handles_common(
            device,
            pipeline,
            first_group,
            group_count,
            data_size,
            p_data,
            rt_op::OP_VK_GET_RT_CAPTURE_REPLAY_HANDLES,
        )
    })
}

pub(crate) unsafe extern "system" fn vk_get_ray_tracing_shader_group_stack_size_khr(
    device: vk::Device,
    pipeline: vk::Pipeline,
    group: u32,
    group_shader: vk::ShaderGroupShaderKHR,
) -> vk::DeviceSize {
    ffi_guard(0, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return 0;
        };
        let pipe_h = HeliosHandle(pipeline.as_raw());
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[pipe_h]);

        let mut w = BinWriter::with_capacity(20);
        GetRtShaderGroupStackSizeReq {
            pipeline_handle: pipe_h,
            group,
            group_shader: group_shader.as_raw(),
        }
        .encode(&mut w);

        let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
            q,
            rt_op::OP_VK_GET_RT_SHADER_GROUP_STACK_SIZE,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return 0;
        };
        let mut r = BinReader::new(&resp_bytes);
        let Ok(resp) = GetRtShaderGroupStackSizeResp::decode(&mut r) else {
            return 0;
        };
        if resp.vk_result == vk::Result::SUCCESS.as_raw() {
            resp.stack_size
        } else {
            0
        }
    })
}

pub(crate) unsafe extern "system" fn vk_cmd_trace_rays_khr(
    command_buffer: vk::CommandBuffer,
    p_raygen_shader_binding_table: *const vk::StridedDeviceAddressRegionKHR,
    p_miss_shader_binding_table: *const vk::StridedDeviceAddressRegionKHR,
    p_hit_shader_binding_table: *const vk::StridedDeviceAddressRegionKHR,
    p_callable_shader_binding_table: *const vk::StridedDeviceAddressRegionKHR,
    width: u32,
    height: u32,
    depth: u32,
) {
    ffi_guard((), || {
        // SAFETY: `command_buffer` is a valid dispatchable `IcdCommandBuffer`.
        let Some(cmd) = (unsafe { cb_ref(command_buffer) }) else {
            return;
        };
        let raygen = unsafe { strided_region_from_ptr(p_raygen_shader_binding_table) };
        let miss = unsafe { strided_region_from_ptr(p_miss_shader_binding_table) };
        let hit = unsafe { strided_region_from_ptr(p_hit_shader_binding_table) };
        let callable = unsafe { strided_region_from_ptr(p_callable_shader_binding_table) };
        cmd.recorder
            .lock()
            .cmd_trace_rays(raygen, miss, hit, callable, width, height, depth);
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_trace_rays_indirect_khr(
    command_buffer: vk::CommandBuffer,
    p_raygen_shader_binding_table: *const vk::StridedDeviceAddressRegionKHR,
    p_miss_shader_binding_table: *const vk::StridedDeviceAddressRegionKHR,
    p_hit_shader_binding_table: *const vk::StridedDeviceAddressRegionKHR,
    p_callable_shader_binding_table: *const vk::StridedDeviceAddressRegionKHR,
    indirect_device_address: vk::DeviceAddress,
) {
    ffi_guard((), || {
        // SAFETY: `command_buffer` is a valid dispatchable `IcdCommandBuffer`.
        let Some(cmd) = (unsafe { cb_ref(command_buffer) }) else {
            return;
        };
        let raygen = unsafe { strided_region_from_ptr(p_raygen_shader_binding_table) };
        let miss = unsafe { strided_region_from_ptr(p_miss_shader_binding_table) };
        let hit = unsafe { strided_region_from_ptr(p_hit_shader_binding_table) };
        let callable = unsafe { strided_region_from_ptr(p_callable_shader_binding_table) };
        cmd.recorder.lock().cmd_trace_rays_indirect(
            raygen,
            miss,
            hit,
            callable,
            indirect_device_address,
        );
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_trace_rays_indirect2_khr(
    command_buffer: vk::CommandBuffer,
    indirect_device_address: vk::DeviceAddress,
) {
    ffi_guard((), || {
        // SAFETY: `command_buffer` is a valid dispatchable `IcdCommandBuffer`.
        let Some(cmd) = (unsafe { cb_ref(command_buffer) }) else {
            return;
        };
        cmd.recorder
            .lock()
            .cmd_trace_rays_indirect2(indirect_device_address);
    });
}

pub(crate) unsafe extern "system" fn vk_cmd_set_ray_tracing_pipeline_stack_size_khr(
    command_buffer: vk::CommandBuffer,
    pipeline_stack_size: u32,
) {
    ffi_guard((), || {
        // SAFETY: `command_buffer` is a valid dispatchable `IcdCommandBuffer`.
        let Some(cmd) = (unsafe { cb_ref(command_buffer) }) else {
            return;
        };
        cmd.recorder
            .lock()
            .cmd_set_ray_tracing_pipeline_stack_size(pipeline_stack_size);
    });
}

//! Host `VK_KHR_ray_tracing_pipeline` and `VK_KHR_pipeline_library` RPC handlers for `VmVkDevice`.

use super::*;

fn validate_rt_spec_map_entries(
    entries: &[RtSpecializationMapEntryDesc],
    spec_data_len: usize,
) -> bool {
    entries.iter().all(|e| {
        (e.offset as usize)
            .checked_add(e.size as usize)
            .is_some_and(|end| end <= spec_data_len)
    })
}

/// Lock-free host compilation of a single ray tracing pipeline (`vkCreateRayTracingPipelinesKHR`).
#[allow(clippy::too_many_arguments)]
fn compile_rt_pipeline_raw(
    device: &ash::Device,
    rt_pipe_ext: &ash::khr::ray_tracing_pipeline::Device,
    cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    stage_modules: &[vk::ShaderModule],
    libraries: &[vk::Pipeline],
    maintenance5_active: bool,
    desc: &RayTracingPipelineDesc,
) -> Result<vk::Pipeline, vk::Result> {
    let stage_names: Vec<CString> = desc
        .stages
        .iter()
        .map(|s| {
            CString::new(if s.entry_name.is_empty() {
                "main"
            } else {
                s.entry_name.as_str()
            })
            .unwrap_or_else(|_| CString::new("main").expect("valid CStr"))
        })
        .collect();

    let stage_spec_entries: Vec<Vec<vk::SpecializationMapEntry>> = desc
        .stages
        .iter()
        .map(|s| {
            s.spec_map_entries
                .iter()
                .map(|e| vk::SpecializationMapEntry {
                    constant_id: e.constant_id,
                    offset: e.offset,
                    size: e.size as usize,
                })
                .collect()
        })
        .collect();

    let spec_infos: Vec<Option<vk::SpecializationInfo<'_>>> = desc
        .stages
        .iter()
        .enumerate()
        .map(|(i, s)| {
            if stage_spec_entries[i].is_empty() {
                None
            } else {
                Some(
                    vk::SpecializationInfo::default()
                        .map_entries(&stage_spec_entries[i])
                        .data(&s.spec_data),
                )
            }
        })
        .collect();

    let mut subgroup_size_cis: Vec<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'_>> =
        desc.stages
            .iter()
            .map(|s| {
                vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                    .required_subgroup_size(s.required_subgroup_size)
            })
            .collect();

    let vk_stages: Vec<vk::PipelineShaderStageCreateInfo<'_>> = desc
        .stages
        .iter()
        .zip(subgroup_size_cis.iter_mut())
        .enumerate()
        .map(|(i, (s, sg_ci))| {
            let mut st = vk::PipelineShaderStageCreateInfo::default()
                .flags(vk::PipelineShaderStageCreateFlags::from_raw(s.flags))
                .stage(vk::ShaderStageFlags::from_raw(s.stage))
                .module(stage_modules[i])
                .name(&stage_names[i]);
            if let Some(ref si) = spec_infos[i] {
                st = st.specialization_info(si);
            }
            if s.required_subgroup_size > 0 {
                st = st.push_next(sg_ci);
            }
            st
        })
        .collect();

    let vk_groups: Vec<vk::RayTracingShaderGroupCreateInfoKHR<'_>> = desc
        .groups
        .iter()
        .map(|g| {
            let mut gi = vk::RayTracingShaderGroupCreateInfoKHR::default()
                .ty(vk::RayTracingShaderGroupTypeKHR::from_raw(g.ty))
                .general_shader(g.general_shader)
                .closest_hit_shader(g.closest_hit_shader)
                .any_hit_shader(g.any_hit_shader)
                .intersection_shader(g.intersection_shader);
            if !g.capture_replay_handle.is_empty() {
                gi.p_shader_group_capture_replay_handle = g.capture_replay_handle.as_ptr().cast();
            }
            gi
        })
        .collect();

    let library_info = vk::PipelineLibraryCreateInfoKHR::default().libraries(libraries);
    let library_interface = vk::RayTracingPipelineInterfaceCreateInfoKHR::default()
        .max_pipeline_ray_payload_size(desc.max_pipeline_ray_payload_size)
        .max_pipeline_ray_hit_attribute_size(desc.max_pipeline_ray_hit_attribute_size);

    let dynamic_states: Vec<vk::DynamicState> = desc
        .dynamic_states
        .iter()
        .map(|&d| vk::DynamicState::from_raw(d))
        .collect();
    let dynamic_state_ci =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    // Strip DERIVATIVE_BIT since basePipelineHandle is not forwarded across RPC.
    let flags =
        vk::PipelineCreateFlags::from_raw(desc.flags) & !vk::PipelineCreateFlags::DERIVATIVE;
    let flags2 = vk::PipelineCreateFlags2KHR::from_raw(desc.flags2)
        & !vk::PipelineCreateFlags2KHR::DERIVATIVE;
    let mut flags2_ci = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(flags2);

    let mut ci = vk::RayTracingPipelineCreateInfoKHR::default()
        .flags(flags)
        .stages(&vk_stages)
        .groups(&vk_groups)
        .max_pipeline_ray_recursion_depth(desc.max_pipeline_ray_recursion_depth)
        .layout(layout);

    if !libraries.is_empty() {
        ci = ci.library_info(&library_info);
    }
    if desc.has_library_interface {
        ci = ci.library_interface(&library_interface);
    }
    if !dynamic_states.is_empty() {
        ci = ci.dynamic_state(&dynamic_state_ci);
    }
    if desc.has_flags2 && maintenance5_active {
        ci = ci.push_next(&mut flags2_ci);
    }

    // SAFETY: All stage, group, library, interface, dynamic-state, and pNext pointers live on
    // this stack frame across `create_ray_tracing_pipelines`.
    match unsafe {
        rt_pipe_ext.create_ray_tracing_pipelines(
            vk::DeferredOperationKHR::null(),
            cache,
            &[ci],
            None,
        )
    } {
        Ok(pipes) => Ok(pipes[0]),
        Err((partial, e)) => {
            for p in partial {
                if p != vk::Pipeline::null() {
                    // SAFETY: Clean up any partial pipeline on error.
                    unsafe {
                        device.destroy_pipeline(p, None);
                    }
                }
            }
            Err(e)
        }
    }
}

impl VmVkDevice {
    // -----------------------------------------------------------------------
    // VK_KHR_ray_tracing_pipeline Handlers
    // -----------------------------------------------------------------------

    pub(crate) fn handle_create_rt_pipelines(
        &mut self,
        req: CreateRayTracingPipelinesReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let Some(rt_pipe_ext) = self.ray_tracing_pipeline_ext.clone() else {
            let err = vk::Result::ERROR_EXTENSION_NOT_PRESENT.as_raw();
            for desc in &req.pipelines {
                let _ = self.pipelines.insert_poisoned(desc.pipeline_handle, err);
            }
            return DispatchOutcome::err_reply(
                err,
                HeliosErrorCode::UnsupportedFeature,
                "VK_KHR_ray_tracing_pipeline not enabled on host device",
            );
        };
        let cache = if req.pipeline_cache.is_null() {
            self.shared_pipeline_cache
        } else {
            self.pipeline_caches
                .get(req.pipeline_cache)
                .copied()
                .unwrap_or(self.shared_pipeline_cache)
        };
        let maintenance5_active = self.maintenance5_ext.is_some();

        for desc in req.pipelines {
            let layout = if desc.layout.is_null() {
                vk::PipelineLayout::null()
            } else {
                match self.pipeline_layouts.get(desc.layout) {
                    Ok(&l) => l,
                    Err(_) => {
                        let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                        let _ = self.pipelines.insert_poisoned(desc.pipeline_handle, err);
                        return self.fail_or_poison(
                            wants_reply,
                            seq_id,
                            queue_id,
                            rt_op::OP_VK_CREATE_RT_PIPELINES,
                            desc.pipeline_handle,
                            err,
                            HeliosErrorCode::InvalidHandle,
                            "unknown pipeline layout in CreateRayTracingPipelines",
                            status_block,
                        );
                    }
                }
            };
            let mut stage_modules = Vec::with_capacity(desc.stages.len());
            for s in &desc.stages {
                let Ok(sh) = self.shader_modules.get(s.module) else {
                    let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                    let _ = self.pipelines.insert_poisoned(desc.pipeline_handle, err);
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        rt_op::OP_VK_CREATE_RT_PIPELINES,
                        desc.pipeline_handle,
                        err,
                        HeliosErrorCode::InvalidHandle,
                        "unknown shader module in CreateRayTracingPipelines",
                        status_block,
                    );
                };
                if !validate_rt_spec_map_entries(&s.spec_map_entries, s.spec_data.len()) {
                    let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                    let _ = self.pipelines.insert_poisoned(desc.pipeline_handle, err);
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        rt_op::OP_VK_CREATE_RT_PIPELINES,
                        desc.pipeline_handle,
                        err,
                        HeliosErrorCode::MalformedPayload,
                        "specialization map entry offset + size exceeds spec_data",
                        status_block,
                    );
                }
                stage_modules.push(sh.vk_module);
            }
            let mut libraries = Vec::with_capacity(desc.libraries.len());
            for &lh in &desc.libraries {
                let Ok(&lp) = self.pipelines.get(lh) else {
                    let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                    let _ = self.pipelines.insert_poisoned(desc.pipeline_handle, err);
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        rt_op::OP_VK_CREATE_RT_PIPELINES,
                        desc.pipeline_handle,
                        err,
                        HeliosErrorCode::InvalidHandle,
                        "unknown pipeline library handle in CreateRayTracingPipelines",
                        status_block,
                    );
                };
                libraries.push(lp);
            }

            match compile_rt_pipeline_raw(
                &self.device,
                &rt_pipe_ext,
                cache,
                layout,
                &stage_modules,
                &libraries,
                maintenance5_active,
                &desc,
            ) {
                Ok(vk_pipe) => {
                    if let Err(e) = self.pipelines.insert(desc.pipeline_handle, vk_pipe) {
                        // SAFETY: Clean up compiled pipeline on slab insert failure.
                        unsafe {
                            self.device.destroy_pipeline(vk_pipe, None);
                        }
                        return self.fail_or_poison(
                            wants_reply,
                            seq_id,
                            queue_id,
                            rt_op::OP_VK_CREATE_RT_PIPELINES,
                            desc.pipeline_handle,
                            e.vk_result(),
                            HeliosErrorCode::InvalidHandle,
                            format!("CreateRayTracingPipelines slab insert failed: {e:?}"),
                            status_block,
                        );
                    }
                }
                Err(e) => {
                    let _ = self
                        .pipelines
                        .insert_poisoned(desc.pipeline_handle, e.as_raw());
                    return self.fail_or_poison(
                        wants_reply,
                        seq_id,
                        queue_id,
                        rt_op::OP_VK_CREATE_RT_PIPELINES,
                        desc.pipeline_handle,
                        e.as_raw(),
                        HeliosErrorCode::InternalError,
                        format!("vkCreateRayTracingPipelinesKHR failed: {e:?}"),
                        status_block,
                    );
                }
            }
        }
        self.ok_if_sync(wants_reply)
    }

    /// Unlocked ray tracing pipeline compilation: resolves handles under `dev_mutex`, releases
    /// `dev_mutex` across driver compilation (caller holds `pipeline_dep_lock.read()`), then
    /// re-locks to insert created `VkPipeline` handles so sibling queues never stall.
    pub(crate) fn handle_create_rt_pipelines_with_mutex(
        dev_mutex: &parking_lot::Mutex<VmVkDevice>,
        req: CreateRayTracingPipelinesReq,
        wants_reply: bool,
        seq_id: u64,
        queue_id: u16,
        status_block: Option<StatusBlockRef<'_>>,
    ) -> DispatchOutcome {
        let (vk_dev, rt_pipe_ext, cache, maintenance5_active, resolved) = {
            let mut dev = dev_mutex.lock();
            if dev.is_device_lost() {
                return dev.device_lost_outcome(wants_reply);
            }
            let Some(rt_pipe_ext) = dev.ray_tracing_pipeline_ext.clone() else {
                let err = vk::Result::ERROR_EXTENSION_NOT_PRESENT.as_raw();
                for desc in &req.pipelines {
                    let _ = dev.pipelines.insert_poisoned(desc.pipeline_handle, err);
                }
                return DispatchOutcome::err_reply(
                    err,
                    HeliosErrorCode::UnsupportedFeature,
                    "VK_KHR_ray_tracing_pipeline not enabled on host device",
                );
            };
            let cache = if req.pipeline_cache.is_null() {
                dev.shared_pipeline_cache
            } else {
                dev.pipeline_caches
                    .get(req.pipeline_cache)
                    .copied()
                    .unwrap_or(dev.shared_pipeline_cache)
            };
            let maintenance5_active = dev.maintenance5_ext.is_some();
            let mut resolved = Vec::with_capacity(req.pipelines.len());

            for desc in req.pipelines {
                let layout = if desc.layout.is_null() {
                    vk::PipelineLayout::null()
                } else {
                    match dev.pipeline_layouts.get(desc.layout) {
                        Ok(&l) => l,
                        Err(_) => {
                            let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                            let _ = dev.pipelines.insert_poisoned(desc.pipeline_handle, err);
                            return dev.fail_or_poison(
                                wants_reply,
                                seq_id,
                                queue_id,
                                rt_op::OP_VK_CREATE_RT_PIPELINES,
                                desc.pipeline_handle,
                                err,
                                HeliosErrorCode::InvalidHandle,
                                "unknown pipeline layout in CreateRayTracingPipelines",
                                status_block,
                            );
                        }
                    }
                };
                let mut stage_modules = Vec::with_capacity(desc.stages.len());
                for s in &desc.stages {
                    let Ok(sh) = dev.shader_modules.get(s.module) else {
                        let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                        let _ = dev.pipelines.insert_poisoned(desc.pipeline_handle, err);
                        return dev.fail_or_poison(
                            wants_reply,
                            seq_id,
                            queue_id,
                            rt_op::OP_VK_CREATE_RT_PIPELINES,
                            desc.pipeline_handle,
                            err,
                            HeliosErrorCode::InvalidHandle,
                            "unknown shader module in CreateRayTracingPipelines",
                            status_block,
                        );
                    };
                    if !validate_rt_spec_map_entries(&s.spec_map_entries, s.spec_data.len()) {
                        let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                        let _ = dev.pipelines.insert_poisoned(desc.pipeline_handle, err);
                        return dev.fail_or_poison(
                            wants_reply,
                            seq_id,
                            queue_id,
                            rt_op::OP_VK_CREATE_RT_PIPELINES,
                            desc.pipeline_handle,
                            err,
                            HeliosErrorCode::MalformedPayload,
                            "specialization map entry offset + size exceeds spec_data",
                            status_block,
                        );
                    }
                    stage_modules.push(sh.vk_module);
                }
                let mut libraries = Vec::with_capacity(desc.libraries.len());
                for &lh in &desc.libraries {
                    let Ok(&lp) = dev.pipelines.get(lh) else {
                        let err = vk::Result::ERROR_INITIALIZATION_FAILED.as_raw();
                        let _ = dev.pipelines.insert_poisoned(desc.pipeline_handle, err);
                        return dev.fail_or_poison(
                            wants_reply,
                            seq_id,
                            queue_id,
                            rt_op::OP_VK_CREATE_RT_PIPELINES,
                            desc.pipeline_handle,
                            err,
                            HeliosErrorCode::InvalidHandle,
                            "unknown pipeline library handle in CreateRayTracingPipelines",
                            status_block,
                        );
                    };
                    libraries.push(lp);
                }
                resolved.push((layout, stage_modules, libraries, desc));
            }
            (
                Arc::clone(&dev.device),
                rt_pipe_ext,
                cache,
                maintenance5_active,
                resolved,
            )
        };

        let mut compiled = Vec::with_capacity(resolved.len());
        let mut first_err: Option<(HeliosHandle, vk::Result)> = None;
        for (layout, stage_modules, libraries, desc) in &resolved {
            match compile_rt_pipeline_raw(
                &vk_dev,
                &rt_pipe_ext,
                cache,
                *layout,
                stage_modules,
                libraries,
                maintenance5_active,
                desc,
            ) {
                Ok(vk_pipe) => compiled.push((desc.pipeline_handle, vk_pipe)),
                Err(e) => {
                    first_err = Some((desc.pipeline_handle, e));
                    break;
                }
            }
        }

        let mut dev = dev_mutex.lock();
        if let Some((bad_handle, e)) = first_err {
            for (_, p) in compiled {
                // SAFETY: Clean up already-compiled pipelines before returning error.
                unsafe {
                    dev.device.destroy_pipeline(p, None);
                }
            }
            let _ = dev.pipelines.insert_poisoned(bad_handle, e.as_raw());
            return dev.fail_or_poison(
                wants_reply,
                seq_id,
                queue_id,
                rt_op::OP_VK_CREATE_RT_PIPELINES,
                bad_handle,
                e.as_raw(),
                HeliosErrorCode::InternalError,
                format!("vkCreateRayTracingPipelinesKHR failed: {e:?}"),
                status_block,
            );
        }

        let mut iter = compiled.into_iter();
        while let Some((h, vk_pipe)) = iter.next() {
            if let Err(e) = dev.pipelines.insert(h, vk_pipe) {
                // SAFETY: Clean up this and any remaining uninserted pipelines.
                unsafe {
                    dev.device.destroy_pipeline(vk_pipe, None);
                    for (_, rem) in iter {
                        dev.device.destroy_pipeline(rem, None);
                    }
                }
                return dev.fail_or_poison(
                    wants_reply,
                    seq_id,
                    queue_id,
                    rt_op::OP_VK_CREATE_RT_PIPELINES,
                    h,
                    e.vk_result(),
                    HeliosErrorCode::InvalidHandle,
                    format!("CreateRayTracingPipelines slab insert failed: {e:?}"),
                    status_block,
                );
            }
        }
        dev.ok_if_sync(wants_reply)
    }

    pub(crate) fn handle_get_rt_shader_group_handles(
        &self,
        req: GetRtShaderGroupHandlesReq,
        capture_replay: bool,
    ) -> DispatchOutcome {
        let Some(ref rt_pipe_ext) = self.ray_tracing_pipeline_ext else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_EXTENSION_NOT_PRESENT.as_raw(),
                HeliosErrorCode::UnsupportedFeature,
                "VK_KHR_ray_tracing_pipeline not enabled on host device",
            );
        };
        let Ok(&vk_pipe) = self.pipelines.get(req.pipeline_handle) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "unknown ray tracing pipeline handle",
            );
        };
        let data_size = req.data_size as usize;
        if data_size > MAX_RT_SHADER_GROUP_HANDLE_BYTES {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_OUT_OF_HOST_MEMORY.as_raw(),
                HeliosErrorCode::MalformedPayload,
                format!("shader group handles data_size {data_size} exceeds cap"),
            );
        }

        // SAFETY: `vk_pipe` belongs to `self.device` and `data_size` is bounded above.
        let res = unsafe {
            if capture_replay {
                rt_pipe_ext.get_ray_tracing_capture_replay_shader_group_handles(
                    vk_pipe,
                    req.first_group,
                    req.group_count,
                    data_size,
                )
            } else {
                rt_pipe_ext.get_ray_tracing_shader_group_handles(
                    vk_pipe,
                    req.first_group,
                    req.group_count,
                    data_size,
                )
            }
        };

        match res {
            Ok(data) => {
                let mut w = BinWriter::with_capacity(data.len() + 16);
                let _ = GetRtShaderGroupHandlesResp {
                    vk_result: vk::Result::SUCCESS.as_raw(),
                    data,
                }
                .encode(&mut w);
                DispatchOutcome::ok_reply(w.into_vec())
            }
            Err(e) => DispatchOutcome::err_reply(
                e.as_raw(),
                HeliosErrorCode::InternalError,
                format!("vkGetRayTracingShaderGroupHandlesKHR failed: {e:?}"),
            ),
        }
    }

    pub(crate) fn handle_get_rt_shader_group_stack_size(
        &self,
        req: GetRtShaderGroupStackSizeReq,
    ) -> DispatchOutcome {
        let Some(ref rt_pipe_ext) = self.ray_tracing_pipeline_ext else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_EXTENSION_NOT_PRESENT.as_raw(),
                HeliosErrorCode::UnsupportedFeature,
                "VK_KHR_ray_tracing_pipeline not enabled on host device",
            );
        };
        let Ok(&vk_pipe) = self.pipelines.get(req.pipeline_handle) else {
            return DispatchOutcome::err_reply(
                vk::Result::ERROR_INITIALIZATION_FAILED.as_raw(),
                HeliosErrorCode::InvalidHandle,
                "unknown ray tracing pipeline handle",
            );
        };
        // SAFETY: `vk_pipe` belongs to `self.device`.
        let stack_size = unsafe {
            rt_pipe_ext.get_ray_tracing_shader_group_stack_size(
                vk_pipe,
                req.group,
                vk::ShaderGroupShaderKHR::from_raw(req.group_shader),
            )
        };
        let mut w = BinWriter::with_capacity(16);
        GetRtShaderGroupStackSizeResp {
            vk_result: vk::Result::SUCCESS.as_raw(),
            stack_size,
        }
        .encode(&mut w);
        DispatchOutcome::ok_reply(w.into_vec())
    }
}

//! Pipeline layouts, pipeline caches, and graphics/compute pipeline creation.

use super::*;

// ---------------------------------------------------------------------------
// Pipeline Layouts, Pipeline Caches, Graphics & Compute Pipelines
// ---------------------------------------------------------------------------

pub(crate) unsafe extern "system" fn vk_create_pipeline_layout(
    device: vk::Device,
    p_create_info: *const vk::PipelineLayoutCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_pipeline_layout: *mut vk::PipelineLayout,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_pipeline_layout.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let layout_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::PipelineLayout, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        let set_layouts: Vec<HeliosHandle> =
            if ci.set_layout_count > 0 && !ci.p_set_layouts.is_null() {
                // SAFETY: Caller supplies `set_layout_count` layouts.
                unsafe { slice::from_raw_parts(ci.p_set_layouts, ci.set_layout_count as usize) }
                    .iter()
                    .map(|l| HeliosHandle(l.as_raw()))
                    .collect()
            } else {
                Vec::new()
            };
        let push_constant_ranges =
            if ci.push_constant_range_count > 0 && !ci.p_push_constant_ranges.is_null() {
                // SAFETY: Caller supplies `push_constant_range_count` ranges.
                unsafe {
                    slice::from_raw_parts(
                        ci.p_push_constant_ranges,
                        ci.push_constant_range_count as usize,
                    )
                }
                .iter()
                .map(|r| PushConstantRangeDesc {
                    stage_flags: r.stage_flags.as_raw(),
                    offset: r.offset,
                    size: r.size,
                })
                .collect()
            } else {
                Vec::new()
            };

        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &set_layouts);

        let req = CreatePipelineLayoutReq {
            layout_handle: layout_h,
            flags: ci.flags.as_raw(),
            set_layouts,
            push_constant_ranges,
        };
        let mut w = BinWriter::with_capacity(64);
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_CREATE_PIPELINE_LAYOUT,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(layout_h, q_used, seq);
        // SAFETY: `p_pipeline_layout` checked non-null above.
        unsafe {
            *p_pipeline_layout = vk::PipelineLayout::from_raw(layout_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_pipeline_layout(
    device: vk::Device,
    pipeline_layout: vk::PipelineLayout,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::PipelineLayout,
            OP_VK_DESTROY_PIPELINE_LAYOUT,
            pipeline_layout.as_raw(),
        );
    });
}

pub(crate) unsafe extern "system" fn vk_create_pipeline_cache(
    device: vk::Device,
    p_create_info: *const vk::PipelineCacheCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_pipeline_cache: *mut vk::PipelineCache,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_create_info.is_null() || p_pipeline_cache.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: `p_create_info` checked non-null above.
        let ci = unsafe { &*p_create_info };
        let cache_h = {
            let mut h = dev.handles.lock();
            match h.alloc(HandleType::PipelineCache, |q| {
                dev.transport.consumed_cmd_seq(q)
            }) {
                Some(handle) => handle,
                None => return vk::Result::ERROR_TOO_MANY_OBJECTS,
            }
        };
        // Security invariant (Spec 03 §4): Guest `pInitialData` is NEVER sent to host!
        let mut w = BinWriter::with_capacity(16);
        CreatePipelineCacheReq {
            cache_handle: cache_h,
            flags: ci.flags.as_raw(),
        }
        .encode(&mut w);
        let Ok((q, seq)) =
            dev.transport
                .send_async(OP_VK_CREATE_PIPELINE_CACHE, 0, dev.context_id, w.as_slice())
        else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        dev.handles.lock().stamp_origin(cache_h, q, seq);
        // SAFETY: `p_pipeline_cache` checked non-null above.
        unsafe {
            *p_pipeline_cache = vk::PipelineCache::from_raw(cache_h.raw());
        }
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_pipeline_cache(
    device: vk::Device,
    pipeline_cache: vk::PipelineCache,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::PipelineCache,
            OP_VK_DESTROY_PIPELINE_CACHE,
            pipeline_cache.as_raw(),
        );
    });
}

pub(crate) unsafe extern "system" fn vk_get_pipeline_cache_data(
    device: vk::Device,
    pipeline_cache: vk::PipelineCache,
    p_data_size: *mut usize,
    p_data: *mut c_void,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if p_data_size.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let cache_h = HeliosHandle(pipeline_cache.as_raw());
        let q = dev.transport.select_thread_queue();
        ensure_deps_on_queue(&dev, q, &[cache_h]);
        // SAFETY: `p_data_size` checked non-null above.
        let cap = if p_data.is_null() {
            0u32
        } else {
            (unsafe { *p_data_size }).min(u32::MAX as usize) as u32
        };
        let mut w = BinWriter::with_capacity(16);
        GetPipelineCacheDataReq {
            cache_handle: cache_h,
            max_bytes: cap,
        }
        .encode(&mut w);
        let Ok((_, resp_bytes)) = dev.transport.call_sync_on_queue(
            q,
            OP_VK_GET_PIPELINE_CACHE_DATA,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let mut r = BinReader::new(&resp_bytes);
        let Ok(resp) = GetPipelineCacheDataResp::decode(&mut r) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        let vr = vk::Result::from_raw(resp.vk_result);
        if vr != vk::Result::SUCCESS && vr != vk::Result::INCOMPLETE {
            return vr;
        }
        if p_data.is_null() {
            // SAFETY: `p_data_size` checked non-null above.
            unsafe {
                *p_data_size = resp.data.len();
            }
            return vk::Result::SUCCESS;
        }
        // SAFETY: Caller supplies `*p_data_size` writable bytes in `p_data`.
        let out_cap = unsafe { *p_data_size };
        let n = out_cap.min(resp.data.len());
        unsafe {
            ptr::copy_nonoverlapping(resp.data.as_ptr(), p_data.cast::<u8>(), n);
            *p_data_size = n;
        }
        if n < resp.data.len() {
            vk::Result::INCOMPLETE
        } else {
            vk::Result::SUCCESS
        }
    })
}

pub(crate) unsafe extern "system" fn vk_merge_pipeline_caches(
    device: vk::Device,
    dst_cache: vk::PipelineCache,
    src_cache_count: u32,
    p_src_caches: *const vk::PipelineCache,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_DEVICE_LOST, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if src_cache_count == 0 || p_src_caches.is_null() {
            return vk::Result::SUCCESS;
        }
        let dst_h = HeliosHandle(dst_cache.as_raw());
        // SAFETY: Caller supplies `src_cache_count` caches.
        let src_caches: Vec<HeliosHandle> =
            unsafe { slice::from_raw_parts(p_src_caches, src_cache_count as usize) }
                .iter()
                .map(|c| HeliosHandle(c.as_raw()))
                .collect();
        let q = dev.transport.select_thread_queue();
        let mut deps = Vec::with_capacity(1 + src_caches.len());
        deps.push(dst_h);
        deps.extend_from_slice(&src_caches);
        ensure_deps_on_queue(&dev, q, &deps);

        let req = MergePipelineCachesReq {
            dst_cache: dst_h,
            src_caches,
        };
        let mut w = BinWriter::with_capacity(64);
        if req.encode(&mut w).is_err() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        match dev.transport.send_async_on_queue(
            q,
            OP_VK_MERGE_PIPELINE_CACHES,
            0,
            dev.context_id,
            w.as_slice(),
        ) {
            Ok((q_used, seq)) => {
                dev.handles.lock().stamp_origin(dst_h, q_used, seq);
                vk::Result::SUCCESS
            }
            Err(_) => vk::Result::ERROR_DEVICE_LOST,
        }
    })
}

pub(crate) unsafe extern "system" fn vk_create_graphics_pipelines(
    device: vk::Device,
    pipeline_cache: vk::PipelineCache,
    create_info_count: u32,
    p_create_infos: *const vk::GraphicsPipelineCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_pipelines: *mut vk::Pipeline,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if create_info_count == 0 {
            return vk::Result::SUCCESS;
        }
        if p_create_infos.is_null() || p_pipelines.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `create_info_count` graphics pipeline create infos.
        let infos = unsafe { slice::from_raw_parts(p_create_infos, create_info_count as usize) };
        let mut descs = Vec::with_capacity(infos.len());
        let q = dev.transport.select_thread_queue();
        let mut handles_out = Vec::with_capacity(infos.len());
        let mut temp_modules = Vec::new();
        let mut deps = Vec::new();
        let cache_h = HeliosHandle(pipeline_cache.as_raw());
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
                        destroy_temp_shader_modules(&dev, q, &temp_modules);
                        return vk::Result::ERROR_TOO_MANY_OBJECTS;
                    }
                }
            };
            handles_out.push(pipe_h);

            let mut stages = Vec::new();
            if ci.stage_count > 0 && !ci.p_stages.is_null() {
                // SAFETY: Caller supplies `stage_count` stages.
                for st in unsafe { slice::from_raw_parts(ci.p_stages, ci.stage_count as usize) } {
                    let sd = match unsafe { encode_shader_stage(&dev, q, st, &mut temp_modules) } {
                        Ok(sd) => sd,
                        Err(err) => {
                            destroy_temp_shader_modules(&dev, q, &temp_modules);
                            return err;
                        }
                    };
                    deps.push(sd.module);
                    stages.push(sd);
                }
            }

            let mut vertex_bindings = Vec::new();
            let mut vertex_attributes = Vec::new();
            let mut vertex_binding_divisors = Vec::new();
            if !ci.p_vertex_input_state.is_null() {
                // SAFETY: Non-null vertex input state.
                let vi = unsafe { &*ci.p_vertex_input_state };
                if vi.vertex_binding_description_count > 0
                    && !vi.p_vertex_binding_descriptions.is_null()
                {
                    for b in unsafe {
                        slice::from_raw_parts(
                            vi.p_vertex_binding_descriptions,
                            vi.vertex_binding_description_count as usize,
                        )
                    } {
                        vertex_bindings.push(VertexInputBindingDesc {
                            binding: b.binding,
                            stride: b.stride,
                            input_rate: b.input_rate.as_raw(),
                        });
                    }
                }
                if vi.vertex_attribute_description_count > 0
                    && !vi.p_vertex_attribute_descriptions.is_null()
                {
                    for a in unsafe {
                        slice::from_raw_parts(
                            vi.p_vertex_attribute_descriptions,
                            vi.vertex_attribute_description_count as usize,
                        )
                    } {
                        vertex_attributes.push(VertexInputAttributeDesc {
                            location: a.location,
                            binding: a.binding,
                            format: a.format.as_raw(),
                            offset: a.offset,
                        });
                    }
                }
                if let Some(div) = unsafe {
                    find_pnext_const::<vk::PipelineVertexInputDivisorStateCreateInfoKHR<'_>>(
                        vi.p_next,
                        vk::StructureType::PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_KHR,
                    )
                } {
                    if div.vertex_binding_divisor_count > 0
                        && !div.p_vertex_binding_divisors.is_null()
                    {
                        for d in unsafe {
                            slice::from_raw_parts(
                                div.p_vertex_binding_divisors,
                                div.vertex_binding_divisor_count as usize,
                            )
                        } {
                            vertex_binding_divisors.push((d.binding, d.divisor));
                        }
                    }
                }
            }

            let (topology, primitive_restart_enable) = if !ci.p_input_assembly_state.is_null() {
                let ia = unsafe { &*ci.p_input_assembly_state };
                (
                    ia.topology.as_raw(),
                    ia.primitive_restart_enable != vk::FALSE,
                )
            } else {
                (vk::PrimitiveTopology::TRIANGLE_LIST.as_raw(), false)
            };

            let has_tessellation_state = !ci.p_tessellation_state.is_null();
            let (patch_control_points, has_tess_domain_origin, tess_domain_origin) =
                if has_tessellation_state {
                    let ts = unsafe { &*ci.p_tessellation_state };
                    let (has_dom, dom_origin) = unsafe {
                        if let Some(tdo) =
                            find_pnext_const::<vk::PipelineTessellationDomainOriginStateCreateInfo<'_>>(
                                ts.p_next,
                                vk::StructureType::PIPELINE_TESSELLATION_DOMAIN_ORIGIN_STATE_CREATE_INFO,
                            )
                        {
                            (true, tdo.domain_origin.as_raw())
                        } else {
                            (false, 0)
                        }
                    };
                    (ts.patch_control_points, has_dom, dom_origin)
                } else {
                    (0, false, 0)
                };

            let mut viewports = Vec::new();
            let mut scissors = Vec::new();
            let mut viewport_count = 0u32;
            let mut scissor_count = 0u32;
            let mut negative_one_to_one = false;
            if !ci.p_viewport_state.is_null() {
                let vp = unsafe { &*ci.p_viewport_state };
                viewport_count = vp.viewport_count;
                scissor_count = vp.scissor_count;
                if vp.viewport_count > 0 && !vp.p_viewports.is_null() {
                    for v in
                        unsafe { slice::from_raw_parts(vp.p_viewports, vp.viewport_count as usize) }
                    {
                        viewports.push(CmdViewportPod {
                            x: v.x,
                            y: v.y,
                            width: v.width,
                            height: v.height,
                            min_depth: v.min_depth,
                            max_depth: v.max_depth,
                        });
                    }
                }
                if vp.scissor_count > 0 && !vp.p_scissors.is_null() {
                    for s in
                        unsafe { slice::from_raw_parts(vp.p_scissors, vp.scissor_count as usize) }
                    {
                        scissors.push(CmdRect2DPod {
                            x: s.offset.x,
                            y: s.offset.y,
                            width: s.extent.width,
                            height: s.extent.height,
                        });
                    }
                }
                if let Some(dcc) = unsafe {
                    find_pnext_const::<vk::PipelineViewportDepthClipControlCreateInfoEXT<'_>>(
                        vp.p_next,
                        vk::StructureType::PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT,
                    )
                } {
                    negative_one_to_one = dcc.negative_one_to_one != vk::FALSE;
                }
            }

            // Strip DERIVATIVE_BIT since basePipelineHandle is not forwarded across RPC.
            let clean_flags = ci.flags & !vk::PipelineCreateFlags::DERIVATIVE;
            let mut desc = GraphicsPipelineDesc {
                pipeline_handle: pipe_h,
                flags: clean_flags.as_raw(),
                stages,
                vertex_bindings,
                vertex_attributes,
                topology,
                primitive_restart_enable,
                patch_control_points,
                viewports,
                scissors,
                viewport_count,
                scissor_count,
                line_width: 1.0,
                rasterization_samples: 1,
                layout: HeliosHandle(ci.layout.as_raw()),
                render_pass: HeliosHandle(ci.render_pass.as_raw()),
                subpass: ci.subpass,
                vertex_binding_divisors,
                has_tess_domain_origin,
                tess_domain_origin,
                negative_one_to_one,
                has_tessellation_state,
                ..Default::default()
            };
            deps.push(desc.layout);
            if !desc.render_pass.is_null() {
                deps.push(desc.render_pass);
            }

            if !ci.p_rasterization_state.is_null() {
                let rs = unsafe { &*ci.p_rasterization_state };
                desc.depth_clamp_enable = rs.depth_clamp_enable != vk::FALSE;
                desc.rasterizer_discard_enable = rs.rasterizer_discard_enable != vk::FALSE;
                desc.polygon_mode = rs.polygon_mode.as_raw();
                desc.cull_mode = rs.cull_mode.as_raw();
                desc.front_face = rs.front_face.as_raw();
                desc.depth_bias_enable = rs.depth_bias_enable != vk::FALSE;
                desc.depth_bias_constant_factor = rs.depth_bias_constant_factor;
                desc.depth_bias_clamp = rs.depth_bias_clamp;
                desc.depth_bias_slope_factor = rs.depth_bias_slope_factor;
                desc.line_width = rs.line_width;
                if let Some(dc) = unsafe {
                    find_pnext_const::<vk::PipelineRasterizationDepthClipStateCreateInfoEXT<'_>>(
                        rs.p_next,
                        vk::StructureType::PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT,
                    )
                } {
                    desc.has_depth_clip_enable = true;
                    desc.depth_clip_enable = dc.depth_clip_enable != vk::FALSE;
                }
                if let Some(st) = unsafe {
                    find_pnext_const::<vk::PipelineRasterizationStateStreamCreateInfoEXT<'_>>(
                        rs.p_next,
                        vk::StructureType::PIPELINE_RASTERIZATION_STATE_STREAM_CREATE_INFO_EXT,
                    )
                } {
                    desc.has_rasterization_stream = true;
                    desc.rasterization_stream = st.rasterization_stream;
                }
                if let Some(pv) = unsafe {
                    find_pnext_const::<vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT<'_>>(
                        rs.p_next,
                        vk::StructureType::PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT,
                    )
                } {
                    desc.has_provoking_vertex = true;
                    desc.provoking_vertex_mode = pv.provoking_vertex_mode.as_raw();
                }
                if let Some(ls) = unsafe {
                    find_pnext_const::<vk::PipelineRasterizationLineStateCreateInfoKHR<'_>>(
                        rs.p_next,
                        vk::StructureType::PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_KHR,
                    )
                } {
                    desc.has_line_state = true;
                    desc.line_rasterization_mode = ls.line_rasterization_mode.as_raw();
                    desc.stippled_line_enable = ls.stippled_line_enable != vk::FALSE;
                    desc.line_stipple_factor = ls.line_stipple_factor;
                    desc.line_stipple_pattern = ls.line_stipple_pattern;
                }
            }

            if !ci.p_multisample_state.is_null() {
                let ms = unsafe { &*ci.p_multisample_state };
                desc.rasterization_samples = ms.rasterization_samples.as_raw().max(1);
                desc.sample_shading_enable = ms.sample_shading_enable != vk::FALSE;
                desc.min_sample_shading = ms.min_sample_shading;
                if !ms.p_sample_mask.is_null() {
                    let words = (desc.rasterization_samples as usize).div_ceil(32).max(1);
                    desc.sample_mask.extend_from_slice(unsafe {
                        slice::from_raw_parts(ms.p_sample_mask, words)
                    });
                }
                desc.alpha_to_coverage_enable = ms.alpha_to_coverage_enable != vk::FALSE;
                desc.alpha_to_one_enable = ms.alpha_to_one_enable != vk::FALSE;
            }

            if !ci.p_depth_stencil_state.is_null() {
                let ds = unsafe { &*ci.p_depth_stencil_state };
                desc.depth_test_enable = ds.depth_test_enable != vk::FALSE;
                desc.depth_write_enable = ds.depth_write_enable != vk::FALSE;
                desc.depth_compare_op = ds.depth_compare_op.as_raw();
                desc.depth_bounds_test_enable = ds.depth_bounds_test_enable != vk::FALSE;
                desc.stencil_test_enable = ds.stencil_test_enable != vk::FALSE;
                let cvt = |s: vk::StencilOpState| StencilOpStateDesc {
                    fail_op: s.fail_op.as_raw(),
                    pass_op: s.pass_op.as_raw(),
                    depth_fail_op: s.depth_fail_op.as_raw(),
                    compare_op: s.compare_op.as_raw(),
                    compare_mask: s.compare_mask,
                    write_mask: s.write_mask,
                    reference: s.reference,
                };
                desc.front_stencil = cvt(ds.front);
                desc.back_stencil = cvt(ds.back);
                desc.min_depth_bounds = ds.min_depth_bounds;
                desc.max_depth_bounds = ds.max_depth_bounds;
            }

            if !ci.p_color_blend_state.is_null() {
                let cb = unsafe { &*ci.p_color_blend_state };
                desc.logic_op_enable = cb.logic_op_enable != vk::FALSE;
                desc.logic_op = cb.logic_op.as_raw();
                desc.blend_constants = cb.blend_constants;
                if cb.attachment_count > 0 && !cb.p_attachments.is_null() {
                    for a in unsafe {
                        slice::from_raw_parts(cb.p_attachments, cb.attachment_count as usize)
                    } {
                        desc.color_blend_attachments
                            .push(PipelineColorBlendAttachmentDesc {
                                blend_enable: a.blend_enable != vk::FALSE,
                                src_color_blend_factor: a.src_color_blend_factor.as_raw(),
                                dst_color_blend_factor: a.dst_color_blend_factor.as_raw(),
                                color_blend_op: a.color_blend_op.as_raw(),
                                src_alpha_blend_factor: a.src_alpha_blend_factor.as_raw(),
                                dst_alpha_blend_factor: a.dst_alpha_blend_factor.as_raw(),
                                alpha_blend_op: a.alpha_blend_op.as_raw(),
                                color_write_mask: a.color_write_mask.as_raw(),
                            });
                    }
                }
                if let Some(cw) = unsafe {
                    find_pnext_const::<vk::PipelineColorWriteCreateInfoEXT<'_>>(
                        cb.p_next,
                        vk::StructureType::PIPELINE_COLOR_WRITE_CREATE_INFO_EXT,
                    )
                } {
                    if cw.attachment_count > 0 && !cw.p_color_write_enables.is_null() {
                        desc.color_write_enables.extend_from_slice(unsafe {
                            slice::from_raw_parts(
                                cw.p_color_write_enables,
                                cw.attachment_count as usize,
                            )
                        });
                    }
                }
            }

            if !ci.p_dynamic_state.is_null() {
                let dy = unsafe { &*ci.p_dynamic_state };
                if dy.dynamic_state_count > 0 && !dy.p_dynamic_states.is_null() {
                    for s in unsafe {
                        slice::from_raw_parts(dy.p_dynamic_states, dy.dynamic_state_count as usize)
                    } {
                        desc.dynamic_states.push(s.as_raw());
                    }
                }
            }

            // `VK_KHR_dynamic_rendering`: parse `VkPipelineRenderingCreateInfo` from `pNext`.
            // SAFETY: Valid Vulkan `pNext` chain.
            if let Some(pr) = unsafe {
                find_pnext_const::<vk::PipelineRenderingCreateInfo<'_>>(
                    ci.p_next,
                    vk::StructureType::PIPELINE_RENDERING_CREATE_INFO,
                )
            } {
                desc.rendering_view_mask = pr.view_mask;
                if pr.color_attachment_count > 0 && !pr.p_color_attachment_formats.is_null() {
                    for f in unsafe {
                        slice::from_raw_parts(
                            pr.p_color_attachment_formats,
                            pr.color_attachment_count as usize,
                        )
                    } {
                        desc.rendering_color_formats.push(f.as_raw());
                    }
                }
                desc.rendering_depth_format = pr.depth_attachment_format.as_raw();
                desc.rendering_stencil_format = pr.stencil_attachment_format.as_raw();
            }

            descs.push(desc);
        }

        ensure_deps_on_queue(&dev, q, &deps);

        let req = CreateGraphicsPipelinesReq {
            pipeline_cache: cache_h,
            pipelines: descs,
        };
        let mut w = BinWriter::with_capacity(512);
        if req.encode(&mut w).is_err() {
            destroy_temp_shader_modules(&dev, q, &temp_modules);
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_CREATE_GRAPHICS_PIPELINES,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            destroy_temp_shader_modules(&dev, q, &temp_modules);
            return vk::Result::ERROR_DEVICE_LOST;
        };
        {
            let mut h = dev.handles.lock();
            for (i, ph) in handles_out.iter().enumerate() {
                h.stamp_origin(*ph, q_used, seq);
                // SAFETY: Caller supplies array of `create_info_count` outputs.
                unsafe {
                    *p_pipelines.add(i) = vk::Pipeline::from_raw(ph.raw());
                }
            }
        }
        destroy_temp_shader_modules(&dev, q, &temp_modules);
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_create_compute_pipelines(
    device: vk::Device,
    pipeline_cache: vk::PipelineCache,
    create_info_count: u32,
    p_create_infos: *const vk::ComputePipelineCreateInfo<'_>,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
    p_pipelines: *mut vk::Pipeline,
) -> vk::Result {
    ffi_guard(vk::Result::ERROR_OUT_OF_HOST_MEMORY, || {
        // SAFETY: `device` is a valid dispatchable `IcdDevice`.
        let Some(dev) = (unsafe { device_inner_from_vk(device) }) else {
            return vk::Result::ERROR_DEVICE_LOST;
        };
        if create_info_count == 0 {
            return vk::Result::SUCCESS;
        }
        if p_create_infos.is_null() || p_pipelines.is_null() {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        // SAFETY: Caller supplies `create_info_count` compute pipeline create infos.
        let infos = unsafe { slice::from_raw_parts(p_create_infos, create_info_count as usize) };
        let q = dev.transport.select_thread_queue();
        let mut descs = Vec::with_capacity(infos.len());
        let mut handles_out = Vec::with_capacity(infos.len());
        let mut temp_modules = Vec::new();
        let mut deps = Vec::new();
        let cache_h = HeliosHandle(pipeline_cache.as_raw());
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
                        destroy_temp_shader_modules(&dev, q, &temp_modules);
                        return vk::Result::ERROR_TOO_MANY_OBJECTS;
                    }
                }
            };
            handles_out.push(pipe_h);
            let stage = match unsafe { encode_shader_stage(&dev, q, &ci.stage, &mut temp_modules) }
            {
                Ok(sd) => sd,
                Err(err) => {
                    destroy_temp_shader_modules(&dev, q, &temp_modules);
                    return err;
                }
            };
            let layout = HeliosHandle(ci.layout.as_raw());
            deps.push(stage.module);
            deps.push(layout);
            let clean_flags = ci.flags & !vk::PipelineCreateFlags::DERIVATIVE;
            descs.push(ComputePipelineDesc {
                pipeline_handle: pipe_h,
                flags: clean_flags.as_raw(),
                stage,
                layout,
            });
        }

        ensure_deps_on_queue(&dev, q, &deps);

        let req = CreateComputePipelinesReq {
            pipeline_cache: cache_h,
            pipelines: descs,
        };
        let mut w = BinWriter::with_capacity(256);
        if req.encode(&mut w).is_err() {
            destroy_temp_shader_modules(&dev, q, &temp_modules);
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let Ok((q_used, seq)) = dev.transport.send_async_on_queue(
            q,
            OP_VK_CREATE_COMPUTE_PIPELINES,
            0,
            dev.context_id,
            w.as_slice(),
        ) else {
            destroy_temp_shader_modules(&dev, q, &temp_modules);
            return vk::Result::ERROR_DEVICE_LOST;
        };
        {
            let mut h = dev.handles.lock();
            for (i, ph) in handles_out.iter().enumerate() {
                h.stamp_origin(*ph, q_used, seq);
                // SAFETY: Caller supplies array of `create_info_count` outputs.
                unsafe {
                    *p_pipelines.add(i) = vk::Pipeline::from_raw(ph.raw());
                }
            }
        }
        destroy_temp_shader_modules(&dev, q, &temp_modules);
        vk::Result::SUCCESS
    })
}

pub(crate) unsafe extern "system" fn vk_destroy_pipeline(
    device: vk::Device,
    pipeline: vk::Pipeline,
    _p_allocator: *const vk::AllocationCallbacks<'_>,
) {
    ffi_guard((), || {
        destroy_simple_handle(
            device,
            HandleType::Pipeline,
            OP_VK_DESTROY_PIPELINE,
            pipeline.as_raw(),
        );
    });
}

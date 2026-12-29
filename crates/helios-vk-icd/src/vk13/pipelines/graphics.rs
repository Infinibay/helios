//! `vkCreateGraphicsPipelines` entrypoint and pNext state extraction.

use super::super::*;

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

            // Strip DERIVATIVE_BIT (basePipelineHandle not forwarded) and cache-control fail bits
            // (Helios advertises `pipelineCreationCacheControl = VK_FALSE` for async creation).
            let clean_flags = super::sanitize_pipeline_create_flags(ci.flags);
            let flags2 = unsafe {
                find_pnext_const::<vk::PipelineCreateFlags2CreateInfoKHR<'_>>(
                    ci.p_next,
                    vk::StructureType::PIPELINE_CREATE_FLAGS_2_CREATE_INFO_KHR,
                )
                .map(|f2| super::sanitize_pipeline_create_flags2(f2.flags).as_raw())
                .unwrap_or(0)
            };
            let has_vertex_input_state = !ci.p_vertex_input_state.is_null();
            let has_input_assembly_state = !ci.p_input_assembly_state.is_null();
            let mut desc = GraphicsPipelineDesc {
                pipeline_handle: pipe_h,
                flags: clean_flags.as_raw(),
                flags2,
                stages,
                has_vertex_input_state,
                vertex_bindings,
                vertex_attributes,
                has_input_assembly_state,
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
                if let Some(cr) = unsafe {
                    find_pnext_const::<vk::PipelineRasterizationConservativeStateCreateInfoEXT<'_>>(
                        rs.p_next,
                        vk::StructureType::PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT,
                    )
                } {
                    desc.has_conservative_rast = true;
                    desc.conservative_rast_mode = cr.conservative_rasterization_mode.as_raw();
                    desc.extra_primitive_overestimation_size =
                        cr.extra_primitive_overestimation_size;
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

            // `VK_KHR_fragment_shading_rate`: parse `VkPipelineFragmentShadingRateStateCreateInfoKHR`.
            if let Some(fsr) = unsafe {
                find_pnext_const::<vk::PipelineFragmentShadingRateStateCreateInfoKHR<'_>>(
                    ci.p_next,
                    vk::StructureType::PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR,
                )
            } {
                desc.has_fsr = true;
                desc.fsr_fragment_size = [fsr.fragment_size.width, fsr.fragment_size.height];
                desc.fsr_combiner_ops =
                    [fsr.combiner_ops[0].as_raw(), fsr.combiner_ops[1].as_raw()];
            }

            // `VK_KHR_dynamic_rendering_local_read`: attachment locations & input attachment indices.
            if let Some(loc) = unsafe {
                find_pnext_const::<vk::RenderingAttachmentLocationInfoKHR<'_>>(
                    ci.p_next,
                    vk::StructureType::RENDERING_ATTACHMENT_LOCATION_INFO_KHR,
                )
            } {
                if !loc.p_color_attachment_locations.is_null() {
                    desc.has_rendering_attachment_locations = true;
                    if loc.color_attachment_count > 0 {
                        desc.rendering_attachment_locations
                            .extend_from_slice(unsafe {
                                slice::from_raw_parts(
                                    loc.p_color_attachment_locations,
                                    loc.color_attachment_count as usize,
                                )
                            });
                    }
                }
            }
            if let Some(idx) = unsafe {
                find_pnext_const::<vk::RenderingInputAttachmentIndexInfoKHR<'_>>(
                    ci.p_next,
                    vk::StructureType::RENDERING_INPUT_ATTACHMENT_INDEX_INFO_KHR,
                )
            } {
                desc.has_rendering_input_attachment_indices = true;
                if idx.color_attachment_count > 0 && !idx.p_color_attachment_input_indices.is_null()
                {
                    desc.rendering_input_attachment_indices
                        .extend_from_slice(unsafe {
                            slice::from_raw_parts(
                                idx.p_color_attachment_input_indices,
                                idx.color_attachment_count as usize,
                            )
                        });
                }
                desc.rendering_depth_input_index = if !idx.p_depth_input_attachment_index.is_null()
                {
                    Some(unsafe { *idx.p_depth_input_attachment_index })
                } else {
                    None
                };
                desc.rendering_stencil_input_index =
                    if !idx.p_stencil_input_attachment_index.is_null() {
                        Some(unsafe { *idx.p_stencil_input_attachment_index })
                    } else {
                        None
                    };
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

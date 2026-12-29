//! Raw lock-free Vulkan graphics and compute pipeline compilation helpers.

use super::*;

pub(super) fn compile_compute_pipeline_raw(
    device: &ash::Device,
    cache: vk::PipelineCache,
    vk_module: vk::ShaderModule,
    layout: vk::PipelineLayout,
    maintenance5_active: bool,
    subgroup_size_control_active: bool,
    desc: &helios_proto::vulkan::ComputePipelineDesc,
) -> Result<vk::Pipeline, vk::Result> {
    let entry_name = CString::new(if desc.stage.entry_name.is_empty() {
        "main"
    } else {
        desc.stage.entry_name.as_str()
    })
    .unwrap_or_else(|_| CString::new("main").expect("valid CStr"));
    let spec_entries: Vec<vk::SpecializationMapEntry> = desc
        .stage
        .spec_map_entries
        .iter()
        .map(|e| vk::SpecializationMapEntry {
            constant_id: e.constant_id,
            offset: e.offset,
            size: e.size as usize,
        })
        .collect();
    let spec_info = vk::SpecializationInfo::default()
        .map_entries(&spec_entries)
        .data(&desc.stage.spec_data);

    let mut req_sg_ci = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
        .required_subgroup_size(desc.stage.required_subgroup_size);
    let mut stage_ci = vk::PipelineShaderStageCreateInfo::default()
        .flags(vk::PipelineShaderStageCreateFlags::from_raw(
            desc.stage.flags,
        ))
        .stage(vk::ShaderStageFlags::from_raw(if desc.stage.stage == 0 {
            vk::ShaderStageFlags::COMPUTE.as_raw()
        } else {
            desc.stage.stage
        }))
        .module(vk_module)
        .name(&entry_name);
    if !spec_entries.is_empty() {
        stage_ci = stage_ci.specialization_info(&spec_info);
    }
    if desc.stage.required_subgroup_size != 0 && subgroup_size_control_active {
        stage_ci = stage_ci.push_next(&mut req_sg_ci);
    }

    // Strip DERIVATIVE_BIT (basePipelineHandle not forwarded) and cache-control fail bits
    // (Helios advertises `pipelineCreationCacheControl = VK_FALSE` for async pipeline creation).
    let stripped_flags = vk::PipelineCreateFlags::DERIVATIVE
        | vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
        | vk::PipelineCreateFlags::EARLY_RETURN_ON_FAILURE;
    let flags = vk::PipelineCreateFlags::from_raw(desc.flags) & !stripped_flags;
    let flags2_raw = desc.flags2 & !(stripped_flags.as_raw() as u64);
    let mut flags2_ci = vk::PipelineCreateFlags2CreateInfoKHR::default()
        .flags(vk::PipelineCreateFlags2KHR::from_raw(flags2_raw));
    let mut cp_ci = vk::ComputePipelineCreateInfo::default()
        .flags(flags)
        .stage(stage_ci)
        .layout(layout);
    if flags2_raw != 0 && maintenance5_active {
        cp_ci = cp_ci.push_next(&mut flags2_ci);
    }

    // SAFETY: All stage/specialization pointers live on the stack for `create_compute_pipelines`.
    match unsafe { device.create_compute_pipelines(cache, &[cp_ci], None) } {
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

#[derive(Clone, Copy)]
pub(super) struct GraphicsPipelineCaps {
    depth_clamp_supported: bool,
    supports_dynamic_rendering: bool,
    vertex_divisor_active: bool,
    depth_clip_control_active: bool,
    depth_clip_enable_active: bool,
    geometry_streams_active: bool,
    provoking_vertex_active: bool,
    line_rasterization_active: bool,
    color_write_enable_active: bool,
    maintenance5_active: bool,
    subgroup_size_control_active: bool,
    conservative_rast_active: bool,
    fsr_active: bool,
    dynamic_rendering_local_read_active: bool,
}

impl VmVkDevice {
    pub(super) fn graphics_pipeline_caps(&self) -> GraphicsPipelineCaps {
        GraphicsPipelineCaps {
            depth_clamp_supported: self.caps.supported_features10.depth_clamp != 0,
            supports_dynamic_rendering: self.supports_dynamic_rendering,
            vertex_divisor_active: self.active_vertex_divisor,
            depth_clip_control_active: self.active_depth_clip_control,
            depth_clip_enable_active: self.active_depth_clip_enable,
            geometry_streams_active: self.active_geometry_streams,
            provoking_vertex_active: self.active_provoking_vertex,
            line_rasterization_active: self.line_rasterization_ext.is_some(),
            color_write_enable_active: self.color_write_enable_ext.is_some(),
            maintenance5_active: self.maintenance5_ext.is_some(),
            subgroup_size_control_active: self.caps.supported_features13.subgroup_size_control,
            conservative_rast_active: self.active_conservative_rast,
            fsr_active: self.active_fsr,
            dynamic_rendering_local_read_active: self.active_dynamic_rendering_local_read,
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compile_graphics_pipeline_raw(
    device: &ash::Device,
    cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    render_pass: vk::RenderPass,
    stage_modules: &[vk::ShaderModule],
    pipe_caps: GraphicsPipelineCaps,
    desc: &helios_proto::vulkan::GraphicsPipelineDesc,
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
    let mut req_sg_cis: Vec<Option<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'_>>> =
        desc.stages
            .iter()
            .map(|s| {
                (s.required_subgroup_size != 0 && pipe_caps.subgroup_size_control_active).then(
                    || {
                        vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                            .required_subgroup_size(s.required_subgroup_size)
                    },
                )
            })
            .collect();
    let vk_stages: Vec<vk::PipelineShaderStageCreateInfo<'_>> = desc
        .stages
        .iter()
        .enumerate()
        .zip(req_sg_cis.iter_mut())
        .map(|((i, s), sg_opt)| {
            let mut st = vk::PipelineShaderStageCreateInfo::default()
                .flags(vk::PipelineShaderStageCreateFlags::from_raw(s.flags))
                .stage(vk::ShaderStageFlags::from_raw(s.stage))
                .module(stage_modules[i])
                .name(&stage_names[i]);
            if let Some(ref si) = spec_infos[i] {
                st = st.specialization_info(si);
            }
            if let Some(sg) = sg_opt.as_mut() {
                st = st.push_next(sg);
            }
            st
        })
        .collect();

    let vertex_bindings: Vec<vk::VertexInputBindingDescription> = desc
        .vertex_bindings
        .iter()
        .map(|b| vk::VertexInputBindingDescription {
            binding: b.binding,
            stride: b.stride,
            input_rate: vk::VertexInputRate::from_raw(b.input_rate),
        })
        .collect();
    let vertex_attrs: Vec<vk::VertexInputAttributeDescription> = desc
        .vertex_attributes
        .iter()
        .map(|a| vk::VertexInputAttributeDescription {
            location: a.location,
            binding: a.binding,
            format: vk::Format::from_raw(a.format),
            offset: a.offset,
        })
        .collect();
    let vertex_divisors: Vec<vk::VertexInputBindingDivisorDescriptionKHR> = desc
        .vertex_binding_divisors
        .iter()
        .map(|&(binding, divisor)| vk::VertexInputBindingDivisorDescriptionKHR { binding, divisor })
        .collect();
    let mut vertex_divisor_ci = vk::PipelineVertexInputDivisorStateCreateInfoKHR::default()
        .vertex_binding_divisors(&vertex_divisors);
    let mut vertex_input_ci = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&vertex_bindings)
        .vertex_attribute_descriptions(&vertex_attrs);
    if !vertex_divisors.is_empty() && pipe_caps.vertex_divisor_active {
        vertex_input_ci = vertex_input_ci.push_next(&mut vertex_divisor_ci);
    }

    let input_assembly_ci = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::from_raw(desc.topology))
        .primitive_restart_enable(desc.primitive_restart_enable);

    let dynamic_states: Vec<vk::DynamicState> = desc
        .dynamic_states
        .iter()
        .map(|&d| vk::DynamicState::from_raw(d))
        .collect();
    let has_dyn_vp_count = dynamic_states.contains(&vk::DynamicState::VIEWPORT_WITH_COUNT);
    let has_dyn_sc_count = dynamic_states.contains(&vk::DynamicState::SCISSOR_WITH_COUNT);
    let has_dyn_patch_cp = dynamic_states.contains(&vk::DynamicState::PATCH_CONTROL_POINTS_EXT);

    let patch_control_points = if has_dyn_patch_cp {
        desc.patch_control_points
    } else {
        desc.patch_control_points.max(1)
    };
    let mut tess_domain_origin_ci = vk::PipelineTessellationDomainOriginStateCreateInfo::default()
        .domain_origin(vk::TessellationDomainOrigin::from_raw(
            desc.tess_domain_origin,
        ));
    let mut tess_ci = vk::PipelineTessellationStateCreateInfo::default()
        .patch_control_points(patch_control_points);
    if desc.has_tess_domain_origin {
        tess_ci = tess_ci.push_next(&mut tess_domain_origin_ci);
    }

    let viewports: Vec<vk::Viewport> = desc
        .viewports
        .iter()
        .map(|vp| vk::Viewport {
            x: vp.x,
            y: vp.y,
            width: vp.width,
            height: vp.height,
            min_depth: vp.min_depth,
            max_depth: vp.max_depth,
        })
        .collect();
    let scissors: Vec<vk::Rect2D> = desc
        .scissors
        .iter()
        .map(|sc| vk::Rect2D {
            offset: vk::Offset2D { x: sc.x, y: sc.y },
            extent: vk::Extent2D {
                width: sc.width,
                height: sc.height,
            },
        })
        .collect();

    let mut depth_clip_ctrl_ci =
        vk::PipelineViewportDepthClipControlCreateInfoEXT::default().negative_one_to_one(true);
    let mut viewport_ci = vk::PipelineViewportStateCreateInfo::default();
    if !has_dyn_vp_count {
        if !viewports.is_empty() {
            viewport_ci = viewport_ci.viewports(&viewports);
        } else {
            viewport_ci = viewport_ci.viewport_count(desc.viewport_count.max(1));
        }
    }
    if !has_dyn_sc_count {
        if !scissors.is_empty() {
            viewport_ci = viewport_ci.scissors(&scissors);
        } else {
            viewport_ci = viewport_ci.scissor_count(desc.scissor_count.max(1));
        }
    }
    if desc.negative_one_to_one && pipe_caps.depth_clip_control_active {
        viewport_ci = viewport_ci.push_next(&mut depth_clip_ctrl_ci);
    }

    let mut depth_clip_ci = vk::PipelineRasterizationDepthClipStateCreateInfoEXT::default()
        .depth_clip_enable(desc.depth_clip_enable);
    let mut rast_stream_ci = vk::PipelineRasterizationStateStreamCreateInfoEXT::default()
        .rasterization_stream(desc.rasterization_stream);
    let mut provoking_ci = vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT::default()
        .provoking_vertex_mode(vk::ProvokingVertexModeEXT::from_raw(
            desc.provoking_vertex_mode,
        ));
    let mut line_state_ci = vk::PipelineRasterizationLineStateCreateInfoKHR::default()
        .line_rasterization_mode(vk::LineRasterizationModeKHR::from_raw(
            desc.line_rasterization_mode,
        ))
        .stippled_line_enable(desc.stippled_line_enable)
        .line_stipple_factor(if desc.stippled_line_enable {
            desc.line_stipple_factor.clamp(1, 256)
        } else {
            desc.line_stipple_factor
        })
        .line_stipple_pattern(desc.line_stipple_pattern);

    let mut raster_ci = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(desc.depth_clamp_enable && pipe_caps.depth_clamp_supported)
        .rasterizer_discard_enable(desc.rasterizer_discard_enable)
        .polygon_mode(vk::PolygonMode::from_raw(desc.polygon_mode))
        .cull_mode(vk::CullModeFlags::from_raw(desc.cull_mode))
        .front_face(vk::FrontFace::from_raw(desc.front_face))
        .depth_bias_enable(desc.depth_bias_enable)
        .depth_bias_constant_factor(desc.depth_bias_constant_factor)
        .depth_bias_clamp(desc.depth_bias_clamp)
        .depth_bias_slope_factor(desc.depth_bias_slope_factor)
        .line_width(if desc.line_width > 0.0 {
            desc.line_width
        } else {
            1.0
        });
    if desc.has_depth_clip_enable && pipe_caps.depth_clip_enable_active {
        raster_ci = raster_ci.push_next(&mut depth_clip_ci);
    }
    if desc.has_rasterization_stream && pipe_caps.geometry_streams_active {
        raster_ci = raster_ci.push_next(&mut rast_stream_ci);
    }
    if desc.has_provoking_vertex && pipe_caps.provoking_vertex_active {
        raster_ci = raster_ci.push_next(&mut provoking_ci);
    }
    let mut cons_rast_ci = vk::PipelineRasterizationConservativeStateCreateInfoEXT::default()
        .conservative_rasterization_mode(vk::ConservativeRasterizationModeEXT::from_raw(
            desc.conservative_rast_mode,
        ))
        .extra_primitive_overestimation_size(desc.extra_primitive_overestimation_size);
    if desc.has_line_state && pipe_caps.line_rasterization_active {
        raster_ci = raster_ci.push_next(&mut line_state_ci);
    }
    if desc.has_conservative_rast && pipe_caps.conservative_rast_active {
        raster_ci = raster_ci.push_next(&mut cons_rast_ci);
    }

    let raster_samples = desc.rasterization_samples.max(1);
    let mut ms_ci = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::from_raw(raster_samples))
        .sample_shading_enable(desc.sample_shading_enable)
        .min_sample_shading(desc.min_sample_shading)
        .alpha_to_coverage_enable(desc.alpha_to_coverage_enable)
        .alpha_to_one_enable(desc.alpha_to_one_enable);
    if !desc.sample_mask.is_empty() {
        ms_ci = ms_ci.sample_mask(&desc.sample_mask);
    }

    let to_stencil = |s: &helios_proto::vulkan::StencilOpStateDesc| vk::StencilOpState {
        fail_op: vk::StencilOp::from_raw(s.fail_op),
        pass_op: vk::StencilOp::from_raw(s.pass_op),
        depth_fail_op: vk::StencilOp::from_raw(s.depth_fail_op),
        compare_op: vk::CompareOp::from_raw(s.compare_op),
        compare_mask: s.compare_mask,
        write_mask: s.write_mask,
        reference: s.reference,
    };
    let ds_ci = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(desc.depth_test_enable)
        .depth_write_enable(desc.depth_write_enable)
        .depth_compare_op(vk::CompareOp::from_raw(desc.depth_compare_op))
        .depth_bounds_test_enable(desc.depth_bounds_test_enable)
        .stencil_test_enable(desc.stencil_test_enable)
        .front(to_stencil(&desc.front_stencil))
        .back(to_stencil(&desc.back_stencil))
        .min_depth_bounds(desc.min_depth_bounds)
        .max_depth_bounds(desc.max_depth_bounds);

    let blend_attachments: Vec<vk::PipelineColorBlendAttachmentState> = desc
        .color_blend_attachments
        .iter()
        .map(|a| vk::PipelineColorBlendAttachmentState {
            blend_enable: vk::Bool32::from(a.blend_enable),
            src_color_blend_factor: vk::BlendFactor::from_raw(a.src_color_blend_factor),
            dst_color_blend_factor: vk::BlendFactor::from_raw(a.dst_color_blend_factor),
            color_blend_op: vk::BlendOp::from_raw(a.color_blend_op),
            src_alpha_blend_factor: vk::BlendFactor::from_raw(a.src_alpha_blend_factor),
            dst_alpha_blend_factor: vk::BlendFactor::from_raw(a.dst_alpha_blend_factor),
            alpha_blend_op: vk::BlendOp::from_raw(a.alpha_blend_op),
            color_write_mask: vk::ColorComponentFlags::from_raw(a.color_write_mask),
        })
        .collect();
    let color_write_enables: Vec<vk::Bool32> = desc
        .color_write_enables
        .iter()
        .map(|&e| vk::Bool32::from(e != 0))
        .collect();
    let mut color_write_ci =
        vk::PipelineColorWriteCreateInfoEXT::default().color_write_enables(&color_write_enables);
    let mut blend_ci = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(desc.logic_op_enable)
        .logic_op(vk::LogicOp::from_raw(desc.logic_op))
        .attachments(&blend_attachments)
        .blend_constants(desc.blend_constants);
    if !color_write_enables.is_empty() && pipe_caps.color_write_enable_active {
        blend_ci = blend_ci.push_next(&mut color_write_ci);
    }

    let dyn_ci = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let rendering_color_fmts: Vec<vk::Format> = desc
        .rendering_color_formats
        .iter()
        .map(|&f| vk::Format::from_raw(f))
        .collect();
    let mut rendering_ci = vk::PipelineRenderingCreateInfo::default()
        .view_mask(desc.rendering_view_mask)
        .color_attachment_formats(&rendering_color_fmts)
        .depth_attachment_format(vk::Format::from_raw(desc.rendering_depth_format))
        .stencil_attachment_format(vk::Format::from_raw(desc.rendering_stencil_format));

    // Strip DERIVATIVE_BIT (basePipelineHandle not forwarded) and cache-control fail bits
    // (Helios advertises `pipelineCreationCacheControl = VK_FALSE` for async pipeline creation).
    let stripped_flags = vk::PipelineCreateFlags::DERIVATIVE
        | vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
        | vk::PipelineCreateFlags::EARLY_RETURN_ON_FAILURE;
    let flags = vk::PipelineCreateFlags::from_raw(desc.flags) & !stripped_flags;
    let flags2_raw = desc.flags2 & !(stripped_flags.as_raw() as u64);
    let mut flags2_ci = vk::PipelineCreateFlags2CreateInfoKHR::default()
        .flags(vk::PipelineCreateFlags2KHR::from_raw(flags2_raw));
    let mut fsr_ci = vk::PipelineFragmentShadingRateStateCreateInfoKHR::default()
        .fragment_size(vk::Extent2D {
            width: desc.fsr_fragment_size[0].max(1),
            height: desc.fsr_fragment_size[1].max(1),
        })
        .combiner_ops([
            vk::FragmentShadingRateCombinerOpKHR::from_raw(desc.fsr_combiner_ops[0]),
            vk::FragmentShadingRateCombinerOpKHR::from_raw(desc.fsr_combiner_ops[1]),
        ]);
    let mut att_loc_ci = vk::RenderingAttachmentLocationInfoKHR::default()
        .color_attachment_locations(&desc.rendering_attachment_locations);
    let depth_input_idx = desc.rendering_depth_input_index;
    let stencil_input_idx = desc.rendering_stencil_input_index;
    let mut input_idx_ci = vk::RenderingInputAttachmentIndexInfoKHR::default()
        .color_attachment_input_indices(&desc.rendering_input_attachment_indices);
    if let Some(ref d) = depth_input_idx {
        input_idx_ci = input_idx_ci.depth_input_attachment_index(d);
    }
    if let Some(ref s) = stencil_input_idx {
        input_idx_ci = input_idx_ci.stencil_input_attachment_index(s);
    }

    // Mesh shader pipelines MUST NOT specify vertexInputState or inputAssemblyState per Vulkan VUID.
    let is_mesh_pipeline = desc.stages.iter().any(|s| {
        (s.stage
            & (vk::ShaderStageFlags::MESH_EXT.as_raw() | vk::ShaderStageFlags::TASK_EXT.as_raw()))
            != 0
    });
    let mut gp_ci = vk::GraphicsPipelineCreateInfo::default()
        .flags(flags)
        .stages(&vk_stages)
        .viewport_state(&viewport_ci)
        .rasterization_state(&raster_ci)
        .multisample_state(&ms_ci)
        .depth_stencil_state(&ds_ci)
        .color_blend_state(&blend_ci)
        .dynamic_state(&dyn_ci)
        .layout(layout)
        .render_pass(render_pass)
        .subpass(desc.subpass);
    if !is_mesh_pipeline {
        gp_ci = gp_ci
            .vertex_input_state(&vertex_input_ci)
            .input_assembly_state(&input_assembly_ci);
    }
    if !is_mesh_pipeline && (desc.has_tessellation_state || desc.patch_control_points > 0) {
        gp_ci = gp_ci.tessellation_state(&tess_ci);
    }
    if flags2_raw != 0 && pipe_caps.maintenance5_active {
        gp_ci = gp_ci.push_next(&mut flags2_ci);
    }
    if desc.has_fsr && pipe_caps.fsr_active {
        gp_ci = gp_ci.push_next(&mut fsr_ci);
    }
    if render_pass == vk::RenderPass::null() && pipe_caps.supports_dynamic_rendering {
        gp_ci = gp_ci.push_next(&mut rendering_ci);
        if desc.has_rendering_attachment_locations && pipe_caps.dynamic_rendering_local_read_active
        {
            gp_ci = gp_ci.push_next(&mut att_loc_ci);
        }
        if desc.has_rendering_input_attachment_indices
            && pipe_caps.dynamic_rendering_local_read_active
        {
            gp_ci = gp_ci.push_next(&mut input_idx_ci);
        }
    }

    // SAFETY: All pipeline state structs and vectors live on the stack for `create_graphics_pipelines`.
    match unsafe { device.create_graphics_pipelines(cache, &[gp_ci], None) } {
        Ok(pipes) => Ok(pipes[0]),
        Err((partial, e)) => {
            for p in partial {
                if p != vk::Pipeline::null() {
                    // SAFETY: Clean up partial pipelines on error.
                    unsafe {
                        device.destroy_pipeline(p, None);
                    }
                }
            }
            Err(e)
        }
    }
}

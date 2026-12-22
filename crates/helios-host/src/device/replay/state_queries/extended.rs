//! HCMD EDS3, conditional rendering, conservative rasterization, VRS, mesh shaders, and debug labels.

use super::super::*;
use helios_proto::cmd_stream::{CmdRecordHeader, CmdRecordReader};

impl VmVkDevice {
    pub(super) fn replay_extended_dynamic_state(
        &mut self,
        cmd_buf: vk::CommandBuffer,
        rec_hdr: CmdRecordHeader,
        mut rec: CmdRecordReader<'_>,
    ) -> Result<(), String> {
        match rec_hdr.opcode {
            cmd_op::SET_POLYGON_MODE => {
                let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                if (self.active_eds3_mask & eds3_bit::POLYGON_MODE) != 0 {
                    if let Some(ref ext) = self.eds3_ext {
                        // SAFETY: EDS3 `polygonMode` feature is enabled on `self.device`.
                        unsafe {
                            ext.cmd_set_polygon_mode(
                                cmd_buf,
                                vk::PolygonMode::from_raw(a.value as i32),
                            );
                        }
                    }
                }
            }
            cmd_op::SET_RASTERIZATION_SAMPLES => {
                let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                if (self.active_eds3_mask & eds3_bit::RASTERIZATION_SAMPLES) != 0 {
                    if let Some(ref ext) = self.eds3_ext {
                        // SAFETY: EDS3 `rasterizationSamples` feature is enabled on `self.device`.
                        unsafe {
                            ext.cmd_set_rasterization_samples(
                                cmd_buf,
                                vk::SampleCountFlags::from_raw(a.value.max(1)),
                            );
                        }
                    }
                }
            }
            cmd_op::SET_SAMPLE_MASK => {
                let samples = *rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                let _pad = rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                let masks: &[u32] = rec.read_pod_slice(8).map_err(|e| e.to_string())?;
                if (self.active_eds3_mask & eds3_bit::SAMPLE_MASK) != 0 {
                    if let Some(ref ext) = self.eds3_ext {
                        let clamped_samples = samples.max(1);
                        let min_words = clamped_samples.div_ceil(32) as usize;
                        if masks.len() >= min_words {
                            // SAFETY: EDS3 `sampleMask` feature is enabled and `masks.len() >= ceil(samples/32)`.
                            unsafe {
                                ext.cmd_set_sample_mask(
                                    cmd_buf,
                                    vk::SampleCountFlags::from_raw(clamped_samples),
                                    masks,
                                );
                            }
                        }
                    }
                }
            }
            cmd_op::SET_ALPHA_TO_COVERAGE_ENABLE => {
                let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                if (self.active_eds3_mask & eds3_bit::ALPHA_TO_COVERAGE_ENABLE) != 0 {
                    if let Some(ref ext) = self.eds3_ext {
                        // SAFETY: EDS3 `alphaToCoverageEnable` feature is enabled on `self.device`.
                        unsafe {
                            ext.cmd_set_alpha_to_coverage_enable(cmd_buf, a.value != 0);
                        }
                    }
                }
            }
            cmd_op::SET_ALPHA_TO_ONE_ENABLE => {
                let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                if (self.active_eds3_mask & eds3_bit::ALPHA_TO_ONE_ENABLE) != 0 {
                    if let Some(ref ext) = self.eds3_ext {
                        // SAFETY: EDS3 `alphaToOneEnable` feature is enabled on `self.device`.
                        unsafe {
                            ext.cmd_set_alpha_to_one_enable(cmd_buf, a.value != 0);
                        }
                    }
                }
            }
            cmd_op::SET_LOGIC_OP_ENABLE => {
                let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                if (self.active_eds3_mask & eds3_bit::LOGIC_OP_ENABLE) != 0 {
                    if let Some(ref ext) = self.eds3_ext {
                        // SAFETY: EDS3 `logicOpEnable` feature is enabled on `self.device`.
                        unsafe {
                            ext.cmd_set_logic_op_enable(cmd_buf, a.value != 0);
                        }
                    }
                }
            }
            cmd_op::SET_COLOR_BLEND_ENABLE => {
                let first = *rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                let _pad = rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                let vals: &[u32] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                if (self.active_eds3_mask & eds3_bit::COLOR_BLEND_ENABLE) != 0 {
                    if let Some(ref ext) = self.eds3_ext {
                        if !vals.is_empty() {
                            let bools: Vec<vk::Bool32> =
                                vals.iter().map(|&v| vk::Bool32::from(v != 0)).collect();
                            // SAFETY: EDS3 `colorBlendEnable` feature is enabled on `self.device`.
                            unsafe {
                                ext.cmd_set_color_blend_enable(cmd_buf, first, &bools);
                            }
                        }
                    }
                }
            }
            cmd_op::SET_COLOR_BLEND_EQUATION => {
                let first = *rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                let _pad = rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                let eqs_pod: &[CmdSetColorBlendEquationPod] =
                    rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                if (self.active_eds3_mask & eds3_bit::COLOR_BLEND_EQUATION) != 0 {
                    if let Some(ref ext) = self.eds3_ext {
                        if !eqs_pod.is_empty() {
                            let eqs: Vec<vk::ColorBlendEquationEXT> = eqs_pod
                                .iter()
                                .map(|e| vk::ColorBlendEquationEXT {
                                    src_color_blend_factor: vk::BlendFactor::from_raw(
                                        e.src_color_blend_factor,
                                    ),
                                    dst_color_blend_factor: vk::BlendFactor::from_raw(
                                        e.dst_color_blend_factor,
                                    ),
                                    color_blend_op: vk::BlendOp::from_raw(e.color_blend_op),
                                    src_alpha_blend_factor: vk::BlendFactor::from_raw(
                                        e.src_alpha_blend_factor,
                                    ),
                                    dst_alpha_blend_factor: vk::BlendFactor::from_raw(
                                        e.dst_alpha_blend_factor,
                                    ),
                                    alpha_blend_op: vk::BlendOp::from_raw(e.alpha_blend_op),
                                })
                                .collect();
                            // SAFETY: EDS3 `colorBlendEquation` feature is enabled on `self.device`.
                            unsafe {
                                ext.cmd_set_color_blend_equation(cmd_buf, first, &eqs);
                            }
                        }
                    }
                }
            }
            cmd_op::SET_COLOR_WRITE_MASK => {
                let first = *rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                let _pad = rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                let masks: &[u32] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                if (self.active_eds3_mask & eds3_bit::COLOR_WRITE_MASK) != 0 {
                    if let Some(ref ext) = self.eds3_ext {
                        if !masks.is_empty() {
                            let vk_masks: Vec<vk::ColorComponentFlags> = masks
                                .iter()
                                .map(|&m| vk::ColorComponentFlags::from_raw(m))
                                .collect();
                            // SAFETY: EDS3 `colorWriteMask` feature is enabled on `self.device`.
                            unsafe {
                                ext.cmd_set_color_write_mask(cmd_buf, first, &vk_masks);
                            }
                        }
                    }
                }
            }
            cmd_op::SET_COLOR_WRITE_ENABLE => {
                let enables: &[u32] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                if let Some(ref ext) = self.color_write_enable_ext {
                    if !enables.is_empty() {
                        let vk_bools: Vec<vk::Bool32> =
                            enables.iter().map(|&v| vk::Bool32::from(v != 0)).collect();
                        // SAFETY: `VK_EXT_color_write_enable` is enabled on `self.device`.
                        unsafe {
                            (ext.fp().cmd_set_color_write_enable_ext)(
                                cmd_buf,
                                vk_bools.len() as u32,
                                vk_bools.as_ptr(),
                            );
                        }
                    }
                }
            }
            cmd_op::SET_DEPTH_CLAMP_ENABLE => {
                let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                if (self.active_eds3_mask & eds3_bit::DEPTH_CLAMP_ENABLE) != 0 {
                    if let Some(ref ext) = self.eds3_ext {
                        // SAFETY: EDS3 `depthClampEnable` feature is enabled on `self.device`.
                        unsafe {
                            ext.cmd_set_depth_clamp_enable(cmd_buf, a.value != 0);
                        }
                    }
                }
            }
            cmd_op::SET_DEPTH_CLIP_ENABLE => {
                let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                if (self.active_eds3_mask & eds3_bit::DEPTH_CLIP_ENABLE) != 0 {
                    if let Some(ref ext) = self.eds3_ext {
                        // SAFETY: EDS3 `depthClipEnable` feature is enabled on `self.device`.
                        unsafe {
                            ext.cmd_set_depth_clip_enable(cmd_buf, a.value != 0);
                        }
                    }
                }
            }
            cmd_op::SET_PROVOKING_VERTEX_MODE => {
                let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                if (self.active_eds3_mask & eds3_bit::PROVOKING_VERTEX_MODE) != 0 {
                    if let Some(ref ext) = self.eds3_ext {
                        // SAFETY: EDS3 `provokingVertexMode` feature is enabled on `self.device`.
                        unsafe {
                            ext.cmd_set_provoking_vertex_mode(
                                cmd_buf,
                                vk::ProvokingVertexModeEXT::from_raw(a.value as i32),
                            );
                        }
                    }
                }
            }
            cmd_op::SET_LINE_RASTERIZATION_MODE => {
                let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                if (self.active_eds3_mask & eds3_bit::LINE_RASTERIZATION_MODE) != 0 {
                    if let Some(ref ext) = self.eds3_ext {
                        // SAFETY: EDS3 `lineRasterizationMode` feature is enabled on `self.device`.
                        unsafe {
                            ext.cmd_set_line_rasterization_mode(
                                cmd_buf,
                                vk::LineRasterizationModeEXT::from_raw(a.value as i32),
                            );
                        }
                    }
                }
            }
            cmd_op::SET_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE => {
                let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                if (self.active_eds3_mask & eds3_bit::DEPTH_CLIP_NEGATIVE_ONE_TO_ONE) != 0 {
                    if let Some(ref ext) = self.eds3_ext {
                        // SAFETY: EDS3 `depthClipNegativeOneToOne` feature is enabled on `self.device`.
                        unsafe {
                            ext.cmd_set_depth_clip_negative_one_to_one(cmd_buf, a.value != 0);
                        }
                    }
                }
            }
            cmd_op::SET_LINE_STIPPLE => {
                let &[factor, pattern] = rec.read_pod::<[u32; 2]>().map_err(|e| e.to_string())?;
                if let Some(ref ext) = self.line_rasterization_ext {
                    // SAFETY: `VK_KHR_line_rasterization` or `VK_EXT_line_rasterization` is enabled on `self.device`.
                    unsafe {
                        ext.cmd_set_line_stipple(cmd_buf, factor.clamp(1, 256), pattern as u16);
                    }
                }
            }
            cmd_op::SET_LINE_STIPPLE_ENABLE => {
                let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                if (self.active_eds3_mask & eds3_bit::LINE_STIPPLE_ENABLE) != 0 {
                    if let Some(ref ext) = self.eds3_ext {
                        // SAFETY: EDS3 `lineStippleEnable` feature is enabled on `self.device`.
                        unsafe {
                            ext.cmd_set_line_stipple_enable(cmd_buf, a.value != 0);
                        }
                    }
                }
            }
            cmd_op::SET_TESSELLATION_DOMAIN_ORIGIN => {
                let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                if (self.active_eds3_mask & eds3_bit::TESSELLATION_DOMAIN_ORIGIN) != 0 {
                    if let Some(ref ext) = self.eds3_ext {
                        // SAFETY: EDS3 `tessellationDomainOrigin` feature is enabled on `self.device`.
                        unsafe {
                            ext.cmd_set_tessellation_domain_origin(
                                cmd_buf,
                                vk::TessellationDomainOrigin::from_raw(a.value as i32),
                            );
                        }
                    }
                }
            }
            cmd_op::SET_RASTERIZATION_STREAM => {
                let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                if (self.active_eds3_mask & eds3_bit::RASTERIZATION_STREAM) != 0 {
                    if let Some(ref ext) = self.eds3_ext {
                        // SAFETY: EDS3 `rasterizationStream` feature is enabled on `self.device`.
                        unsafe {
                            ext.cmd_set_rasterization_stream(cmd_buf, a.value);
                        }
                    }
                }
            }
            cmd_op::BEGIN_CONDITIONAL_RENDERING => {
                let a: &CmdBeginConditionalRenderingArgs =
                    rec.read_pod().map_err(|e| e.to_string())?;
                if let Some(ref ext) = self.conditional_rendering_ext {
                    if let Some(vb) = self.buffers.get(a.buffer).ok().and_then(|b| b.vk_buffer) {
                        let info = vk::ConditionalRenderingBeginInfoEXT::default()
                            .buffer(vb)
                            .offset(a.offset)
                            .flags(vk::ConditionalRenderingFlagsEXT::from_raw(a.flags));
                        // SAFETY: `VK_EXT_conditional_rendering` is enabled and `vb` belongs to `self.device`.
                        unsafe {
                            (ext.fp().cmd_begin_conditional_rendering_ext)(cmd_buf, &info);
                        }
                    }
                }
            }
            cmd_op::END_CONDITIONAL_RENDERING => {
                if let Some(ref ext) = self.conditional_rendering_ext {
                    // SAFETY: `VK_EXT_conditional_rendering` is enabled on `self.device`.
                    unsafe {
                        (ext.fp().cmd_end_conditional_rendering_ext)(cmd_buf);
                    }
                }
            }
            cmd_op::SET_CONSERVATIVE_RASTERIZATION_MODE => {
                let a: &CmdSetU32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                if (self.active_eds3_mask & eds3_bit::CONSERVATIVE_RASTERIZATION_MODE) != 0 {
                    if let Some(ref ext) = self.eds3_ext {
                        // SAFETY: EDS3 `conservativeRasterizationMode` feature is enabled on `self.device`.
                        unsafe {
                            ext.cmd_set_conservative_rasterization_mode(
                                cmd_buf,
                                vk::ConservativeRasterizationModeEXT::from_raw(a.value as i32),
                            );
                        }
                    }
                }
            }
            cmd_op::SET_EXTRA_PRIMITIVE_OVERESTIMATION_SIZE => {
                let a: &CmdSetF32Arg = rec.read_pod().map_err(|e| e.to_string())?;
                if (self.active_eds3_mask & eds3_bit::EXTRA_PRIMITIVE_OVERESTIMATION_SIZE) != 0 {
                    if let Some(ref ext) = self.eds3_ext {
                        // SAFETY: EDS3 `extraPrimitiveOverestimationSize` feature is enabled on `self.device`.
                        unsafe {
                            ext.cmd_set_extra_primitive_overestimation_size(cmd_buf, a.value);
                        }
                    }
                }
            }
            cmd_op::SET_FRAGMENT_SHADING_RATE => {
                let a: &CmdSetFragmentShadingRateArgs =
                    rec.read_pod().map_err(|e| e.to_string())?;
                if let Some(ref ext) = self.fragment_shading_rate_ext {
                    let size = vk::Extent2D {
                        width: a.width.max(1),
                        height: a.height.max(1),
                    };
                    let combiner_ops = [
                        vk::FragmentShadingRateCombinerOpKHR::from_raw(a.combiner_op_0),
                        vk::FragmentShadingRateCombinerOpKHR::from_raw(a.combiner_op_1),
                    ];
                    // SAFETY: `VK_KHR_fragment_shading_rate` is enabled on `self.device`.
                    unsafe {
                        (ext.fp().cmd_set_fragment_shading_rate_khr)(cmd_buf, &size, &combiner_ops);
                    }
                }
            }
            cmd_op::DRAW_MESH_TASKS => {
                let a: &CmdDrawMeshTasksArgs = rec.read_pod().map_err(|e| e.to_string())?;
                if let Some(ref ext) = self.mesh_shader_ext {
                    // SAFETY: `VK_EXT_mesh_shader` is enabled on `self.device`.
                    unsafe {
                        ext.cmd_draw_mesh_tasks(
                            cmd_buf,
                            a.group_count_x,
                            a.group_count_y,
                            a.group_count_z,
                        );
                    }
                }
            }
            cmd_op::DRAW_MESH_TASKS_INDIRECT => {
                let a: &CmdDrawMeshTasksIndirectArgs = rec.read_pod().map_err(|e| e.to_string())?;
                if let Some(ref ext) = self.mesh_shader_ext {
                    if let Some(vb) = self.buffers.get(a.buffer).ok().and_then(|b| b.vk_buffer) {
                        // SAFETY: `VK_EXT_mesh_shader` is enabled and `vb` belongs to `self.device`.
                        unsafe {
                            ext.cmd_draw_mesh_tasks_indirect(
                                cmd_buf,
                                vb,
                                a.offset,
                                a.draw_count,
                                a.stride,
                            );
                        }
                    }
                }
            }
            cmd_op::DRAW_MESH_TASKS_INDIRECT_COUNT => {
                let a: &CmdDrawMeshTasksIndirectCountArgs =
                    rec.read_pod().map_err(|e| e.to_string())?;
                if let Some(ref ext) = self.mesh_shader_ext {
                    if let (Some(vb), Some(cb)) = (
                        self.buffers.get(a.buffer).ok().and_then(|b| b.vk_buffer),
                        self.buffers
                            .get(a.count_buffer)
                            .ok()
                            .and_then(|b| b.vk_buffer),
                    ) {
                        // SAFETY: `VK_EXT_mesh_shader` is enabled and both buffers belong to `self.device`.
                        unsafe {
                            ext.cmd_draw_mesh_tasks_indirect_count(
                                cmd_buf,
                                vb,
                                a.offset,
                                cb,
                                a.count_buffer_offset,
                                a.max_draw_count,
                                a.stride,
                            );
                        }
                    }
                }
            }
            cmd_op::SET_RENDERING_ATTACHMENT_LOCATIONS => {
                let has_slice = *rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                let _pad = rec.read_pod::<u32>().map_err(|e| e.to_string())?;
                let locs: &[u32] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                if let Some(ref ext) = self.dynamic_rendering_local_read_ext {
                    let mut info = vk::RenderingAttachmentLocationInfoKHR::default();
                    if has_slice != 0 {
                        info = info.color_attachment_locations(locs);
                    }
                    // SAFETY: `VK_KHR_dynamic_rendering_local_read` is enabled on `self.device`.
                    unsafe {
                        ext.cmd_set_rendering_attachment_locations(cmd_buf, &info);
                    }
                }
            }
            cmd_op::SET_RENDERING_INPUT_ATTACHMENT_INDICES => {
                let h: &CmdSetRenderingInputAttachmentIndicesHeader =
                    rec.read_pod().map_err(|e| e.to_string())?;
                let color_indices: &[u32] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                if let Some(ref ext) = self.dynamic_rendering_local_read_ext {
                    let mut info = vk::RenderingInputAttachmentIndexInfoKHR::default();
                    if h.has_color_slice != 0 {
                        info = info.color_attachment_input_indices(color_indices);
                    }
                    let d_idx = h.depth_index;
                    let s_idx = h.stencil_index;
                    if h.has_depth != 0 {
                        info = info.depth_input_attachment_index(&d_idx);
                    }
                    if h.has_stencil != 0 {
                        info = info.stencil_input_attachment_index(&s_idx);
                    }
                    // SAFETY: `VK_KHR_dynamic_rendering_local_read` is enabled on `self.device`.
                    unsafe {
                        ext.cmd_set_rendering_input_attachment_indices(cmd_buf, &info);
                    }
                }
            }
            cmd_op::BEGIN_DEBUG_UTILS_LABEL
            | cmd_op::END_DEBUG_UTILS_LABEL
            | cmd_op::INSERT_DEBUG_UTILS_LABEL => {
                // No-op when debug utils disabled on host.
            }
            _ => {
                // Forward-compatible ignore of unimplemented optional records.
            }
        }
        Ok(())
    }
}

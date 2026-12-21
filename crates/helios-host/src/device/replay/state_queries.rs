//! HCMD dynamic state (Core + EDS1/2/3), queries, timestamps, and transform feedback replay (`0x003A..`).

use super::*;
use helios_proto::cmd_stream::{CmdRecordHeader, CmdRecordReader};

impl VmVkDevice {
    pub(super) fn replay_state_and_queries(
        &mut self,
        cmd_buf: vk::CommandBuffer,
        rec_hdr: CmdRecordHeader,
        mut rec: CmdRecordReader<'_>,
    ) -> Result<(), String> {
        match rec_hdr.opcode {
            // -----------------------------------------------------------
            // 0x003A..=0x0043: Core Dynamic State + EDS1 + EDS2
            // -----------------------------------------------------------
            cmd_op::SET_VIEWPORT_WITH_COUNT => {
                let vps: &[CmdViewportPod] = rec.read_pod_slice(16).map_err(|e| e.to_string())?;
                self.scratch.viewports.clear();
                for vp in vps {
                    self.scratch.viewports.push(vk::Viewport {
                        x: vp.x,
                        y: vp.y,
                        width: vp.width,
                        height: vp.height,
                        min_depth: vp.min_depth,
                        max_depth: vp.max_depth,
                    });
                }
                if !self.scratch.viewports.is_empty() {
                    // `rec_hdr.flags == 0xFFFF` signals `vkCmdSetViewportWithCount`; otherwise `first_viewport`.
                    if rec_hdr.flags == 0xFFFF && self.supports_1_3 {
                        // SAFETY: `cmd_buf` is recording and Vulkan 1.3 core supports `cmd_set_viewport_with_count`.
                        unsafe {
                            self.device
                                .cmd_set_viewport_with_count(cmd_buf, &self.scratch.viewports);
                        }
                    } else {
                        let first = if rec_hdr.flags == 0xFFFF {
                            0
                        } else {
                            u32::from(rec_hdr.flags)
                        };
                        // SAFETY: `cmd_buf` is recording.
                        unsafe {
                            self.device
                                .cmd_set_viewport(cmd_buf, first, &self.scratch.viewports);
                        }
                    }
                }
            }
            cmd_op::SET_SCISSOR_WITH_COUNT => {
                let scs: &[CmdRect2DPod] = rec.read_pod_slice(16).map_err(|e| e.to_string())?;
                self.scratch.scissors.clear();
                for sc in scs {
                    self.scratch.scissors.push(vk::Rect2D {
                        offset: vk::Offset2D { x: sc.x, y: sc.y },
                        extent: vk::Extent2D {
                            width: sc.width,
                            height: sc.height,
                        },
                    });
                }
                if !self.scratch.scissors.is_empty() {
                    if rec_hdr.flags == 0xFFFF && self.supports_1_3 {
                        // SAFETY: `cmd_buf` is recording and Vulkan 1.3 core supports `cmd_set_scissor_with_count`.
                        unsafe {
                            self.device
                                .cmd_set_scissor_with_count(cmd_buf, &self.scratch.scissors);
                        }
                    } else {
                        let first = if rec_hdr.flags == 0xFFFF {
                            0
                        } else {
                            u32::from(rec_hdr.flags)
                        };
                        // SAFETY: `cmd_buf` is recording.
                        unsafe {
                            self.device
                                .cmd_set_scissor(cmd_buf, first, &self.scratch.scissors);
                        }
                    }
                }
            }
            cmd_op::SET_BLEND_CONSTANTS => {
                let a: &CmdSetBlendConstantsArgs = rec.read_pod().map_err(|e| e.to_string())?;
                // SAFETY: `cmd_buf` is recording.
                unsafe {
                    self.device.cmd_set_blend_constants(cmd_buf, &a.constants);
                }
            }
            cmd_op::SET_LINE_WIDTH => {
                let a: &CmdSetLineWidthArgs = rec.read_pod().map_err(|e| e.to_string())?;
                // SAFETY: `cmd_buf` is recording.
                unsafe {
                    self.device.cmd_set_line_width(cmd_buf, a.line_width);
                }
            }
            cmd_op::SET_DEPTH_BIAS => {
                let a: &CmdSetDepthBiasArgs = rec.read_pod().map_err(|e| e.to_string())?;
                // SAFETY: `cmd_buf` is recording.
                unsafe {
                    self.device.cmd_set_depth_bias(
                        cmd_buf,
                        a.constant_factor,
                        a.clamp,
                        a.slope_factor,
                    );
                }
            }
            cmd_op::SET_DEPTH_BOUNDS => {
                let a: &CmdSetDepthBoundsArgs = rec.read_pod().map_err(|e| e.to_string())?;
                // SAFETY: `cmd_buf` is recording.
                unsafe {
                    self.device.cmd_set_depth_bounds(
                        cmd_buf,
                        a.min_depth_bounds,
                        a.max_depth_bounds,
                    );
                }
            }
            cmd_op::SET_STENCIL_MASK_REF => {
                let a: &CmdSetStencilRefMaskArgs = rec.read_pod().map_err(|e| e.to_string())?;
                let face = vk::StencilFaceFlags::from_raw(a.face_mask);
                // SAFETY: `cmd_buf` is recording.
                unsafe {
                    match a.kind {
                        0 => self
                            .device
                            .cmd_set_stencil_compare_mask(cmd_buf, face, a.value),
                        1 => self
                            .device
                            .cmd_set_stencil_write_mask(cmd_buf, face, a.value),
                        _ => self
                            .device
                            .cmd_set_stencil_reference(cmd_buf, face, a.value),
                    }
                }
            }
            cmd_op::SET_CULL_FRONT_TOPOLOGY => {
                let a: &CmdSetCullFrontTopologyArgs = rec.read_pod().map_err(|e| e.to_string())?;
                if self.supports_1_3 {
                    // SAFETY: Vulkan 1.3 core dynamic state commands on recording `cmd_buf`.
                    unsafe {
                        match a.field {
                            0 => self
                                .device
                                .cmd_set_cull_mode(cmd_buf, vk::CullModeFlags::from_raw(a.value)),
                            1 => self.device.cmd_set_front_face(
                                cmd_buf,
                                vk::FrontFace::from_raw(a.value as i32),
                            ),
                            _ => self.device.cmd_set_primitive_topology(
                                cmd_buf,
                                vk::PrimitiveTopology::from_raw(a.value as i32),
                            ),
                        }
                    }
                }
            }
            cmd_op::SET_DEPTH_STENCIL_ENABLE_OPS => {
                let a: &CmdSetDepthStencilEnableOpsArgs =
                    rec.read_pod().map_err(|e| e.to_string())?;
                if self.supports_1_3 {
                    // SAFETY: Vulkan 1.3 core dynamic state commands on recording `cmd_buf`.
                    unsafe {
                        match a.field {
                            0 => self
                                .device
                                .cmd_set_depth_test_enable(cmd_buf, a.value_or_face != 0),
                            1 => self
                                .device
                                .cmd_set_depth_write_enable(cmd_buf, a.value_or_face != 0),
                            2 => self.device.cmd_set_depth_compare_op(
                                cmd_buf,
                                vk::CompareOp::from_raw(a.value_or_face as i32),
                            ),
                            3 => self
                                .device
                                .cmd_set_depth_bounds_test_enable(cmd_buf, a.value_or_face != 0),
                            4 => self
                                .device
                                .cmd_set_stencil_test_enable(cmd_buf, a.value_or_face != 0),
                            _ => self.device.cmd_set_stencil_op(
                                cmd_buf,
                                vk::StencilFaceFlags::from_raw(a.value_or_face),
                                vk::StencilOp::from_raw(a.fail_op),
                                vk::StencilOp::from_raw(a.pass_op),
                                vk::StencilOp::from_raw(a.depth_fail_op),
                                vk::CompareOp::from_raw(a.compare_op),
                            ),
                        }
                    }
                }
            }
            cmd_op::SET_EDS2_STATE => {
                let a: &CmdSetEds2StateArgs = rec.read_pod().map_err(|e| e.to_string())?;
                // SAFETY: Vulkan 1.3 core / EDS2 dynamic state commands on recording `cmd_buf`.
                unsafe {
                    match a.field {
                        0 if self.supports_1_3 => self
                            .device
                            .cmd_set_rasterizer_discard_enable(cmd_buf, a.value != 0),
                        1 if self.supports_1_3 => {
                            self.device.cmd_set_depth_bias_enable(cmd_buf, a.value != 0)
                        }
                        2 if self.supports_1_3 => self
                            .device
                            .cmd_set_primitive_restart_enable(cmd_buf, a.value != 0),
                        3 if self.active_eds2_patch_control_points => {
                            if let Some(ref ext) = self.eds2_ext {
                                ext.cmd_set_patch_control_points(cmd_buf, a.value.max(1));
                            }
                        }
                        4 if self.active_eds2_logic_op => {
                            if let Some(ref ext) = self.eds2_ext {
                                ext.cmd_set_logic_op(
                                    cmd_buf,
                                    vk::LogicOp::from_raw(a.value as i32),
                                );
                            }
                        }
                        _ => {}
                    }
                }
            }

            // -----------------------------------------------------------
            // 0x0044..=0x0047: Queries & Timestamps
            // -----------------------------------------------------------
            cmd_op::RESET_QUERY_POOL => {
                let a: &CmdResetQueryPoolArgs = rec.read_pod().map_err(|e| e.to_string())?;
                if let Ok(qp) = self.query_pools.get(a.query_pool) {
                    if a.query_count > 0
                        && a.first_query
                            .checked_add(a.query_count)
                            .is_some_and(|end| end <= qp.query_count)
                    {
                        // SAFETY: `qp.vk_pool` belongs to `self.device` and range is validated.
                        unsafe {
                            self.device.cmd_reset_query_pool(
                                cmd_buf,
                                qp.vk_pool,
                                a.first_query,
                                a.query_count,
                            );
                        }
                    }
                }
            }
            cmd_op::BEGIN_END_QUERY => {
                // `rec_hdr.flags == 0` => BeginQuery; `rec_hdr.flags != 0` => EndQuery.
                if rec_hdr.flags == 0 {
                    let a: &CmdBeginQueryArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    if let Ok(qp) = self.query_pools.get(a.query_pool) {
                        if a.query < qp.query_count {
                            // SAFETY: `qp.vk_pool` belongs to `self.device` and `query` is in bounds.
                            unsafe {
                                self.device.cmd_begin_query(
                                    cmd_buf,
                                    qp.vk_pool,
                                    a.query,
                                    vk::QueryControlFlags::from_raw(a.flags),
                                );
                            }
                        }
                    }
                } else {
                    let a: &CmdEndQueryArgs = rec.read_pod().map_err(|e| e.to_string())?;
                    if let Ok(qp) = self.query_pools.get(a.query_pool) {
                        if a.query < qp.query_count {
                            // SAFETY: `qp.vk_pool` belongs to `self.device` and `query` is in bounds.
                            unsafe {
                                self.device.cmd_end_query(cmd_buf, qp.vk_pool, a.query);
                            }
                        }
                    }
                }
            }
            cmd_op::WRITE_TIMESTAMP2 => {
                let a: &CmdWriteTimestamp2Args = rec.read_pod().map_err(|e| e.to_string())?;
                if let Ok(qp) = self.query_pools.get(a.query_pool) {
                    if a.query < qp.query_count {
                        if self.supports_sync2 {
                            // SAFETY: `qp.vk_pool` belongs to `self.device` and `query` is in bounds.
                            unsafe {
                                self.device.cmd_write_timestamp2(
                                    cmd_buf,
                                    vk::PipelineStageFlags2::from_raw(a.stage_mask),
                                    qp.vk_pool,
                                    a.query,
                                );
                            }
                        } else {
                            // SAFETY: `qp.vk_pool` belongs to `self.device` and `query` is in bounds.
                            unsafe {
                                self.device.cmd_write_timestamp(
                                    cmd_buf,
                                    stage2_to_stage1(a.stage_mask),
                                    qp.vk_pool,
                                    a.query,
                                );
                            }
                        }
                    }
                }
            }
            cmd_op::COPY_QUERY_POOL_RESULTS => {
                let a: &CmdCopyQueryPoolResultsArgs = rec.read_pod().map_err(|e| e.to_string())?;
                if let (Ok(qp), Some(dst)) = (
                    self.query_pools.get(a.query_pool),
                    self.buffers
                        .get(a.dst_buffer)
                        .ok()
                        .and_then(|b| b.vk_buffer),
                ) {
                    if a.query_count > 0
                        && a.first_query
                            .checked_add(a.query_count)
                            .is_some_and(|end| end <= qp.query_count)
                    {
                        // SAFETY: `qp.vk_pool` and `dst` belong to `self.device` and range is validated.
                        unsafe {
                            self.device.cmd_copy_query_pool_results(
                                cmd_buf,
                                qp.vk_pool,
                                a.first_query,
                                a.query_count,
                                dst,
                                a.dst_offset,
                                a.stride,
                                vk::QueryResultFlags::from_raw(a.flags),
                            );
                        }
                    }
                }
            }
            cmd_op::BIND_TRANSFORM_FEEDBACK_BUFFERS => {
                let h: &CmdBindTransformFeedbackHeader =
                    rec.read_pod().map_err(|e| e.to_string())?;
                let buf_handles: &[HeliosHandle] =
                    rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                let offsets: &[u64] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                let sizes: &[u64] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                if let Some(ref ext) = self.transform_feedback_ext {
                    let mut vk_bufs = Vec::with_capacity(buf_handles.len());
                    let mut all_ok = true;
                    for &bh in buf_handles {
                        if let Some(vb) = self.buffers.get(bh).ok().and_then(|b| b.vk_buffer) {
                            vk_bufs.push(vb);
                        } else {
                            all_ok = false;
                            break;
                        }
                    }
                    if all_ok && !vk_bufs.is_empty() && offsets.len() == vk_bufs.len() {
                        let sz_ptr = if h.has_sizes != 0 && sizes.len() == vk_bufs.len() {
                            sizes.as_ptr()
                        } else {
                            std::ptr::null()
                        };
                        // SAFETY: Extension is enabled and all handles belong to `self.device`.
                        unsafe {
                            (ext.fp().cmd_bind_transform_feedback_buffers_ext)(
                                cmd_buf,
                                h.first_binding,
                                vk_bufs.len() as u32,
                                vk_bufs.as_ptr(),
                                offsets.as_ptr(),
                                sz_ptr,
                            );
                        }
                    }
                }
            }
            cmd_op::BEGIN_TRANSFORM_FEEDBACK => {
                let h: &CmdBeginEndTransformFeedbackHeader =
                    rec.read_pod().map_err(|e| e.to_string())?;
                let buf_handles: &[HeliosHandle] =
                    rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                let offsets: &[u64] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                if let Some(ref ext) = self.transform_feedback_ext {
                    let mut vk_bufs = Vec::with_capacity(buf_handles.len());
                    for &bh in buf_handles {
                        let vb = if bh.is_null() {
                            vk::Buffer::null()
                        } else {
                            self.buffers
                                .get(bh)
                                .ok()
                                .and_then(|b| b.vk_buffer)
                                .unwrap_or(vk::Buffer::null())
                        };
                        vk_bufs.push(vb);
                    }
                    let bufs_ptr = if vk_bufs.is_empty() {
                        std::ptr::null()
                    } else {
                        vk_bufs.as_ptr()
                    };
                    let off_ptr = if h.has_offsets != 0 && offsets.len() == vk_bufs.len() {
                        offsets.as_ptr()
                    } else {
                        std::ptr::null()
                    };
                    // SAFETY: Extension is enabled and all non-null handles belong to `self.device`.
                    unsafe {
                        (ext.fp().cmd_begin_transform_feedback_ext)(
                            cmd_buf,
                            h.first_counter_buffer,
                            vk_bufs.len() as u32,
                            bufs_ptr,
                            off_ptr,
                        );
                    }
                }
            }
            cmd_op::END_TRANSFORM_FEEDBACK => {
                let h: &CmdBeginEndTransformFeedbackHeader =
                    rec.read_pod().map_err(|e| e.to_string())?;
                let buf_handles: &[HeliosHandle] =
                    rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                let offsets: &[u64] = rec.read_pod_slice(32).map_err(|e| e.to_string())?;
                if let Some(ref ext) = self.transform_feedback_ext {
                    let mut vk_bufs = Vec::with_capacity(buf_handles.len());
                    for &bh in buf_handles {
                        let vb = if bh.is_null() {
                            vk::Buffer::null()
                        } else {
                            self.buffers
                                .get(bh)
                                .ok()
                                .and_then(|b| b.vk_buffer)
                                .unwrap_or(vk::Buffer::null())
                        };
                        vk_bufs.push(vb);
                    }
                    let bufs_ptr = if vk_bufs.is_empty() {
                        std::ptr::null()
                    } else {
                        vk_bufs.as_ptr()
                    };
                    let off_ptr = if h.has_offsets != 0 && offsets.len() == vk_bufs.len() {
                        offsets.as_ptr()
                    } else {
                        std::ptr::null()
                    };
                    // SAFETY: Extension is enabled and all non-null handles belong to `self.device`.
                    unsafe {
                        (ext.fp().cmd_end_transform_feedback_ext)(
                            cmd_buf,
                            h.first_counter_buffer,
                            vk_bufs.len() as u32,
                            bufs_ptr,
                            off_ptr,
                        );
                    }
                }
            }
            cmd_op::BEGIN_QUERY_INDEXED => {
                let a: &CmdQueryIndexedArgs = rec.read_pod().map_err(|e| e.to_string())?;
                if let Some(ref ext) = self.transform_feedback_ext {
                    if let Ok(qp) = self.query_pools.get(a.query_pool) {
                        if a.query < qp.query_count {
                            // SAFETY: Extension is enabled and `qp.vk_pool` belongs to `self.device`.
                            unsafe {
                                (ext.fp().cmd_begin_query_indexed_ext)(
                                    cmd_buf,
                                    qp.vk_pool,
                                    a.query,
                                    vk::QueryControlFlags::from_raw(a.flags),
                                    a.index,
                                );
                            }
                        }
                    }
                }
            }
            cmd_op::END_QUERY_INDEXED => {
                let a: &CmdQueryIndexedArgs = rec.read_pod().map_err(|e| e.to_string())?;
                if let Some(ref ext) = self.transform_feedback_ext {
                    if let Ok(qp) = self.query_pools.get(a.query_pool) {
                        if a.query < qp.query_count {
                            // SAFETY: Extension is enabled and `qp.vk_pool` belongs to `self.device`.
                            unsafe {
                                (ext.fp().cmd_end_query_indexed_ext)(
                                    cmd_buf, qp.vk_pool, a.query, a.index,
                                );
                            }
                        }
                    }
                }
            }
            cmd_op::DRAW_INDIRECT_BYTE_COUNT => {
                let a: &CmdDrawIndirectByteCountArgs = rec.read_pod().map_err(|e| e.to_string())?;
                if let Some(ref ext) = self.transform_feedback_ext {
                    if let Some(buf) = self
                        .buffers
                        .get(a.counter_buffer)
                        .ok()
                        .and_then(|b| b.vk_buffer)
                    {
                        // SAFETY: Extension is enabled and `buf` belongs to `self.device`.
                        unsafe {
                            (ext.fp().cmd_draw_indirect_byte_count_ext)(
                                cmd_buf,
                                a.instance_count,
                                a.first_instance,
                                buf,
                                a.counter_buffer_offset,
                                a.counter_offset,
                                a.vertex_stride,
                            );
                        }
                    }
                }
            }

            // -----------------------------------------------------------
            // 0x0050..=0x005D: VK_EXT_extended_dynamic_state3
            // -----------------------------------------------------------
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

//! Dynamic state (Core + EDS1/2/3), query, transform feedback, and secondary splicing recording.

use super::*;

impl CmdRecorder {
    // -----------------------------------------------------------------------
    // Dynamic State (Core + EDS1 / EDS2 / EDS3)
    // -----------------------------------------------------------------------

    pub fn cmd_set_viewports_raw(&mut self, flags: u16, viewports: &[vk::Viewport]) {
        let pods: Vec<CmdViewportPod> = viewports
            .iter()
            .map(|v| CmdViewportPod {
                x: v.x,
                y: v.y,
                width: v.width,
                height: v.height,
                min_depth: v.min_depth,
                max_depth: v.max_depth,
            })
            .collect();
        self.writer
            .push_record_with(cmd_op::SET_VIEWPORT_WITH_COUNT, flags, |rb| {
                rb.write_pod_slice(&pods);
            });
    }

    pub fn cmd_set_viewports(&mut self, first: u32, viewports: &[vk::Viewport]) {
        if first >= 0xFFFF {
            return;
        }
        self.cmd_set_viewports_raw(first as u16, viewports);
    }

    pub fn cmd_set_scissors_raw(&mut self, flags: u16, scissors: &[vk::Rect2D]) {
        let pods: Vec<CmdRect2DPod> = scissors
            .iter()
            .map(|s| CmdRect2DPod {
                x: s.offset.x,
                y: s.offset.y,
                width: s.extent.width,
                height: s.extent.height,
            })
            .collect();
        self.writer
            .push_record_with(cmd_op::SET_SCISSOR_WITH_COUNT, flags, |rb| {
                rb.write_pod_slice(&pods);
            });
    }

    pub fn cmd_set_scissors(&mut self, first: u32, scissors: &[vk::Rect2D]) {
        if first >= 0xFFFF {
            return;
        }
        self.cmd_set_scissors_raw(first as u16, scissors);
    }

    pub fn cmd_set_blend_constants(&mut self, constants: [f32; 4]) {
        let args = CmdSetBlendConstantsArgs { constants };
        self.writer.push_pod(cmd_op::SET_BLEND_CONSTANTS, 0, &args);
    }

    pub fn cmd_set_line_width(&mut self, line_width: f32) {
        let args = CmdSetLineWidthArgs {
            line_width,
            _pad: 0,
        };
        self.writer.push_pod(cmd_op::SET_LINE_WIDTH, 0, &args);
    }

    pub fn cmd_set_depth_bias(&mut self, constant_factor: f32, clamp: f32, slope_factor: f32) {
        let args = CmdSetDepthBiasArgs {
            constant_factor,
            clamp,
            slope_factor,
            _pad: 0,
        };
        self.writer.push_pod(cmd_op::SET_DEPTH_BIAS, 0, &args);
    }

    pub fn cmd_set_depth_bounds(&mut self, min_depth_bounds: f32, max_depth_bounds: f32) {
        let args = CmdSetDepthBoundsArgs {
            min_depth_bounds,
            max_depth_bounds,
        };
        self.writer.push_pod(cmd_op::SET_DEPTH_BOUNDS, 0, &args);
    }

    pub fn cmd_set_stencil_mask_ref(&mut self, face_mask: u32, value: u32, kind: u32) {
        let args = CmdSetStencilRefMaskArgs {
            face_mask,
            value,
            kind,
            _pad: 0,
        };
        self.writer.push_pod(cmd_op::SET_STENCIL_MASK_REF, 0, &args);
    }

    pub fn cmd_set_cull_front_topology(&mut self, field: u32, value: u32) {
        let args = CmdSetCullFrontTopologyArgs { field, value };
        self.writer
            .push_pod(cmd_op::SET_CULL_FRONT_TOPOLOGY, 0, &args);
    }

    pub fn cmd_set_depth_stencil_enable_ops(
        &mut self,
        field: u32,
        value_or_face: u32,
        fail_op: i32,
        pass_op: i32,
        depth_fail_op: i32,
        compare_op: i32,
    ) {
        let args = CmdSetDepthStencilEnableOpsArgs {
            field,
            value_or_face,
            fail_op,
            pass_op,
            depth_fail_op,
            compare_op,
        };
        self.writer
            .push_pod(cmd_op::SET_DEPTH_STENCIL_ENABLE_OPS, 0, &args);
    }

    pub fn cmd_set_eds2_state(&mut self, field: u32, value: u32) {
        let args = CmdSetEds2StateArgs { field, value };
        self.writer.push_pod(cmd_op::SET_EDS2_STATE, 0, &args);
    }

    pub fn cmd_set_u32_state(&mut self, opcode: u16, value: u32) {
        let args = CmdSetU32Arg { value, _pad: 0 };
        self.writer.push_pod(opcode, 0, &args);
    }

    pub fn cmd_set_color_blend_enable(&mut self, first_attachment: u32, enables: &[u32]) {
        self.writer
            .push_record_with(cmd_op::SET_COLOR_BLEND_ENABLE, 0, |rb| {
                rb.write_pod(&[first_attachment, 0u32]);
                rb.write_pod_slice(enables);
            });
    }

    pub fn cmd_set_color_blend_equation(
        &mut self,
        first_attachment: u32,
        equations: &[CmdSetColorBlendEquationPod],
    ) {
        self.writer
            .push_record_with(cmd_op::SET_COLOR_BLEND_EQUATION, 0, |rb| {
                rb.write_pod(&[first_attachment, 0u32]);
                rb.write_pod_slice(equations);
            });
    }

    pub fn cmd_set_color_write_mask(&mut self, first_attachment: u32, masks: &[u32]) {
        self.writer
            .push_record_with(cmd_op::SET_COLOR_WRITE_MASK, 0, |rb| {
                rb.write_pod(&[first_attachment, 0u32]);
                rb.write_pod_slice(masks);
            });
    }

    pub fn cmd_set_color_write_enable(&mut self, enables: &[u32]) {
        self.writer
            .push_record_with(cmd_op::SET_COLOR_WRITE_ENABLE, 0, |rb| {
                rb.write_pod_slice(enables)
            });
    }

    pub fn cmd_set_depth_clip_negative_one_to_one(&mut self, enable: bool) {
        let args = CmdSetU32Arg {
            value: u32::from(enable),
            _pad: 0,
        };
        self.writer
            .push_pod(cmd_op::SET_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE, 0, &args);
    }

    pub fn cmd_set_line_stipple(&mut self, factor: u32, pattern: u16) {
        let args = [factor, pattern as u32];
        self.writer.push_pod(cmd_op::SET_LINE_STIPPLE, 0, &args);
    }

    pub fn cmd_set_line_stipple_enable(&mut self, enable: bool) {
        let args = CmdSetU32Arg {
            value: u32::from(enable),
            _pad: 0,
        };
        self.writer
            .push_pod(cmd_op::SET_LINE_STIPPLE_ENABLE, 0, &args);
    }

    pub fn cmd_set_tessellation_domain_origin(&mut self, origin: i32) {
        let args = CmdSetU32Arg {
            value: origin as u32,
            _pad: 0,
        };
        self.writer
            .push_pod(cmd_op::SET_TESSELLATION_DOMAIN_ORIGIN, 0, &args);
    }

    pub fn cmd_set_rasterization_stream(&mut self, stream: u32) {
        let args = CmdSetU32Arg {
            value: stream,
            _pad: 0,
        };
        self.writer
            .push_pod(cmd_op::SET_RASTERIZATION_STREAM, 0, &args);
    }

    pub fn cmd_begin_conditional_rendering(&mut self, buffer: vk::Buffer, offset: u64, flags: u32) {
        let args = CmdBeginConditionalRenderingArgs {
            buffer: HeliosHandle(buffer.as_raw()),
            offset,
            flags,
            _pad: 0,
        };
        self.writer
            .push_pod(cmd_op::BEGIN_CONDITIONAL_RENDERING, 0, &args);
    }

    pub fn cmd_end_conditional_rendering(&mut self) {
        self.writer
            .push_raw_record(cmd_op::END_CONDITIONAL_RENDERING, 0, &[]);
    }

    pub fn cmd_set_conservative_rasterization_mode(&mut self, mode: i32) {
        let args = CmdSetU32Arg {
            value: mode as u32,
            _pad: 0,
        };
        self.writer
            .push_pod(cmd_op::SET_CONSERVATIVE_RASTERIZATION_MODE, 0, &args);
    }

    pub fn cmd_set_extra_primitive_overestimation_size(&mut self, size: f32) {
        let args = CmdSetF32Arg {
            value: size,
            _pad: 0,
        };
        self.writer
            .push_pod(cmd_op::SET_EXTRA_PRIMITIVE_OVERESTIMATION_SIZE, 0, &args);
    }

    pub fn cmd_set_fragment_shading_rate(
        &mut self,
        fragment_width: u32,
        fragment_height: u32,
        combiner_ops: [i32; 2],
    ) {
        let args = CmdSetFragmentShadingRateArgs {
            width: fragment_width,
            height: fragment_height,
            combiner_op_0: combiner_ops[0],
            combiner_op_1: combiner_ops[1],
        };
        self.writer
            .push_pod(cmd_op::SET_FRAGMENT_SHADING_RATE, 0, &args);
    }

    pub fn cmd_draw_mesh_tasks(
        &mut self,
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
    ) {
        let args = CmdDrawMeshTasksArgs {
            group_count_x,
            group_count_y,
            group_count_z,
            _pad: 0,
        };
        self.writer.push_pod(cmd_op::DRAW_MESH_TASKS, 0, &args);
    }

    pub fn cmd_draw_mesh_tasks_indirect(
        &mut self,
        buffer: vk::Buffer,
        offset: u64,
        draw_count: u32,
        stride: u32,
    ) {
        let args = CmdDrawMeshTasksIndirectArgs {
            buffer: HeliosHandle(buffer.as_raw()),
            offset,
            draw_count,
            stride,
        };
        self.writer
            .push_pod(cmd_op::DRAW_MESH_TASKS_INDIRECT, 0, &args);
    }

    pub fn cmd_draw_mesh_tasks_indirect_count(
        &mut self,
        buffer: vk::Buffer,
        offset: u64,
        count_buffer: vk::Buffer,
        count_buffer_offset: u64,
        max_draw_count: u32,
        stride: u32,
    ) {
        let args = CmdDrawMeshTasksIndirectCountArgs {
            buffer: HeliosHandle(buffer.as_raw()),
            offset,
            count_buffer: HeliosHandle(count_buffer.as_raw()),
            count_buffer_offset,
            max_draw_count,
            stride,
        };
        self.writer
            .push_pod(cmd_op::DRAW_MESH_TASKS_INDIRECT_COUNT, 0, &args);
    }

    pub fn cmd_set_rendering_attachment_locations(&mut self, locations: Option<&[u32]>) {
        let flags = u16::from(locations.is_some());
        let slice = locations.unwrap_or(&[]);
        self.writer
            .push_record_with(cmd_op::SET_RENDERING_ATTACHMENT_LOCATIONS, flags, |rb| {
                rb.write_pod_slice(slice);
            });
    }

    pub fn cmd_set_rendering_input_attachment_indices(
        &mut self,
        has_color: bool,
        color_indices: &[u32],
        depth_index: Option<u32>,
        stencil_index: Option<u32>,
    ) {
        let hdr = CmdSetRenderingInputAttachmentIndicesHeader {
            has_color_slice: u8::from(has_color),
            has_depth: u8::from(depth_index.is_some()),
            has_stencil: u8::from(stencil_index.is_some()),
            _pad: 0,
            depth_index: depth_index.unwrap_or(0),
            stencil_index: stencil_index.unwrap_or(0),
            _pad2: 0,
        };
        self.writer
            .push_record_with(cmd_op::SET_RENDERING_INPUT_ATTACHMENT_INDICES, 0, |rb| {
                rb.write_pod(&hdr);
                rb.write_pod_slice(color_indices);
            });
    }

    // -----------------------------------------------------------------------
    // Queries & Secondary Command Buffer Splicing
    // -----------------------------------------------------------------------

    pub fn cmd_begin_query(&mut self, query_pool: vk::QueryPool, query: u32, flags: u32) {
        let args = CmdBeginQueryArgs {
            query_pool: HeliosHandle(query_pool.as_raw()),
            query,
            flags,
        };
        self.writer.push_pod(cmd_op::BEGIN_END_QUERY, 0, &args);
    }

    pub fn cmd_end_query(&mut self, query_pool: vk::QueryPool, query: u32) {
        let args = CmdEndQueryArgs {
            query_pool: HeliosHandle(query_pool.as_raw()),
            query,
            _pad: 0,
        };
        self.writer.push_pod(cmd_op::BEGIN_END_QUERY, 1, &args);
    }

    pub fn cmd_bind_transform_feedback_buffers(
        &mut self,
        first_binding: u32,
        buffers: &[HeliosHandle],
        offsets: &[u64],
        sizes: &[u64],
    ) {
        for (i, &h) in buffers.iter().enumerate() {
            if !h.is_null() {
                let off = offsets.get(i).copied().unwrap_or(0);
                let sz = sizes.get(i).copied().unwrap_or(u64::MAX);
                self.gpu_write_ranges.push((h, off, sz));
            }
        }
        let hdr = helios_proto::cmd_stream::CmdBindTransformFeedbackHeader {
            first_binding,
            has_sizes: u32::from(!sizes.is_empty()),
        };
        self.writer
            .push_record_with(cmd_op::BIND_TRANSFORM_FEEDBACK_BUFFERS, 0, |rb| {
                rb.write_pod(&hdr);
                rb.write_pod_slice(buffers);
                rb.write_pod_slice(offsets);
                rb.write_pod_slice(sizes);
            });
    }

    pub fn cmd_begin_transform_feedback(
        &mut self,
        first_counter_buffer: u32,
        buffers: &[HeliosHandle],
        offsets: &[u64],
    ) {
        let hdr = helios_proto::cmd_stream::CmdBeginEndTransformFeedbackHeader {
            first_counter_buffer,
            has_offsets: u32::from(!offsets.is_empty()),
        };
        self.writer
            .push_record_with(cmd_op::BEGIN_TRANSFORM_FEEDBACK, 0, |rb| {
                rb.write_pod(&hdr);
                rb.write_pod_slice(buffers);
                rb.write_pod_slice(offsets);
            });
    }

    pub fn cmd_end_transform_feedback(
        &mut self,
        first_counter_buffer: u32,
        buffers: &[HeliosHandle],
        offsets: &[u64],
    ) {
        for (i, &h) in buffers.iter().enumerate() {
            if !h.is_null() {
                let off = offsets.get(i).copied().unwrap_or(0);
                self.gpu_write_ranges.push((h, off, 4));
            }
        }
        let hdr = helios_proto::cmd_stream::CmdBeginEndTransformFeedbackHeader {
            first_counter_buffer,
            has_offsets: u32::from(!offsets.is_empty()),
        };
        self.writer
            .push_record_with(cmd_op::END_TRANSFORM_FEEDBACK, 0, |rb| {
                rb.write_pod(&hdr);
                rb.write_pod_slice(buffers);
                rb.write_pod_slice(offsets);
            });
    }

    pub fn cmd_begin_query_indexed(
        &mut self,
        query_pool: vk::QueryPool,
        query: u32,
        flags: u32,
        index: u32,
    ) {
        let qph = HeliosHandle(query_pool.as_raw());
        let args = helios_proto::cmd_stream::CmdQueryIndexedArgs {
            query_pool: qph,
            query,
            flags,
            index,
            _pad: 0,
        };
        self.writer.push_pod(cmd_op::BEGIN_QUERY_INDEXED, 0, &args);
    }

    pub fn cmd_end_query_indexed(&mut self, query_pool: vk::QueryPool, query: u32, index: u32) {
        let qph = HeliosHandle(query_pool.as_raw());
        let args = helios_proto::cmd_stream::CmdQueryIndexedArgs {
            query_pool: qph,
            query,
            flags: 0,
            index,
            _pad: 0,
        };
        self.writer.push_pod(cmd_op::END_QUERY_INDEXED, 0, &args);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_draw_indirect_byte_count(
        &mut self,
        instance_count: u32,
        first_instance: u32,
        counter_buffer: vk::Buffer,
        counter_buffer_offset: u64,
        counter_offset: u32,
        vertex_stride: u32,
    ) {
        let bh = HeliosHandle(counter_buffer.as_raw());
        let args = helios_proto::cmd_stream::CmdDrawIndirectByteCountArgs {
            counter_buffer: bh,
            counter_buffer_offset,
            instance_count,
            first_instance,
            counter_offset,
            vertex_stride,
        };
        self.writer
            .push_pod(cmd_op::DRAW_INDIRECT_BYTE_COUNT, 0, &args);
    }

    pub fn cmd_reset_query_pool(
        &mut self,
        query_pool: vk::QueryPool,
        first_query: u32,
        query_count: u32,
    ) {
        let args = CmdResetQueryPoolArgs {
            query_pool: HeliosHandle(query_pool.as_raw()),
            first_query,
            query_count,
        };
        self.writer.push_pod(cmd_op::RESET_QUERY_POOL, 0, &args);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_copy_query_pool_results(
        &mut self,
        query_pool: vk::QueryPool,
        first_query: u32,
        query_count: u32,
        dst_buffer: vk::Buffer,
        dst_offset: vk::DeviceSize,
        stride: vk::DeviceSize,
        flags: u32,
    ) {
        let dst_h = HeliosHandle(dst_buffer.as_raw());
        let span = (query_count as u64).saturating_mul(stride.max(8));
        self.gpu_write_ranges.push((dst_h, dst_offset, span.max(8)));
        let args = CmdCopyQueryPoolResultsArgs {
            query_pool: HeliosHandle(query_pool.as_raw()),
            dst_buffer: dst_h,
            dst_offset,
            stride,
            first_query,
            query_count,
            flags,
            _pad: 0,
        };
        self.writer
            .push_pod(cmd_op::COPY_QUERY_POOL_RESULTS, 0, &args);
    }

    pub fn cmd_write_timestamp2(
        &mut self,
        stage: vk::PipelineStageFlags2,
        query_pool: vk::QueryPool,
        query: u32,
    ) {
        let args = CmdWriteTimestamp2Args {
            stage_mask: stage.as_raw(),
            query_pool: HeliosHandle(query_pool.as_raw()),
            query,
            _pad: 0,
        };
        self.writer.push_pod(cmd_op::WRITE_TIMESTAMP2, 0, &args);
    }

    pub fn cmd_execute_secondary(&mut self, secondary_stream: &[u8]) -> vk::Result {
        match self.writer.splice_secondary(secondary_stream) {
            Ok(()) => vk::Result::SUCCESS,
            Err(_) => vk::Result::ERROR_INITIALIZATION_FAILED,
        }
    }
}

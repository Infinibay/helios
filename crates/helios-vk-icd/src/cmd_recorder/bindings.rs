//! Pipeline, descriptor, push constant, vertex/index binding, and draw/dispatch recording.

use super::*;

impl CmdRecorder {
    // -----------------------------------------------------------------------
    // Pipelines, Descriptors, Push Constants, Vertex/Index Buffers
    // -----------------------------------------------------------------------

    pub fn cmd_bind_pipeline(&mut self, bind_point: vk::PipelineBindPoint, pipeline: vk::Pipeline) {
        let args = CmdBindPipelineArgs {
            pipeline: HeliosHandle(pipeline.as_raw()),
            bind_point: bind_point.as_raw() as u32,
            _pad: 0,
        };
        self.writer.push_pod(cmd_op::BIND_PIPELINE, 0, &args);
    }

    pub fn cmd_bind_descriptor_sets(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        first_set: u32,
        descriptor_sets: &[vk::DescriptorSet],
        dynamic_offsets: &[u32],
    ) {
        let hdr = CmdBindDescriptorSetsHeader {
            layout: HeliosHandle(layout.as_raw()),
            bind_point: bind_point.as_raw() as u32,
            first_set,
        };
        let sets: Vec<HeliosHandle> = descriptor_sets
            .iter()
            .map(|s| HeliosHandle(s.as_raw()))
            .collect();
        self.writer
            .push_record_with(cmd_op::BIND_DESCRIPTOR_SETS, 0, |rb| {
                rb.write_pod(&hdr);
                rb.write_pod_slice(&sets);
                rb.write_pod_slice(dynamic_offsets);
            });
    }

    pub fn cmd_push_constants(
        &mut self,
        layout: vk::PipelineLayout,
        stage_flags: vk::ShaderStageFlags,
        offset: u32,
        data: &[u8],
    ) {
        let hdr = CmdPushConstantsHeader {
            layout: HeliosHandle(layout.as_raw()),
            stage_flags: stage_flags.as_raw(),
            offset,
            size: data.len() as u32,
            _pad: 0,
        };
        self.writer
            .push_record_with(cmd_op::PUSH_CONSTANTS, 0, |rb| {
                rb.write_pod(&hdr);
                rb.write_bytes(data);
            });
    }

    pub fn cmd_push_descriptor_set(
        &mut self,
        bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set: u32,
        encoded_writes: &[u8],
    ) {
        let hdr = CmdPushDescriptorSetHeader {
            layout: HeliosHandle(layout.as_raw()),
            bind_point: bind_point.as_raw() as u32,
            set,
        };
        self.writer
            .push_record_with(cmd_op::PUSH_DESCRIPTOR_SET, 0, |rb| {
                rb.write_pod(&hdr);
                rb.write_bytes(encoded_writes);
            });
    }

    pub fn cmd_bind_vertex_buffers(
        &mut self,
        first_binding: u32,
        buffers: &[vk::Buffer],
        offsets: &[vk::DeviceSize],
    ) {
        let handles: Vec<HeliosHandle> = buffers.iter().map(|b| HeliosHandle(b.as_raw())).collect();
        self.writer
            .push_record_with(cmd_op::BIND_VERTEX_BUFFERS, 0, |rb| {
                rb.write_pod(&[first_binding, 0u32]);
                rb.write_pod_slice(&handles);
                rb.write_pod_slice(offsets);
            });
    }

    pub fn cmd_bind_vertex_buffers2(
        &mut self,
        first_binding: u32,
        buffers: &[vk::Buffer],
        offsets: &[vk::DeviceSize],
        sizes: &[vk::DeviceSize],
        strides: &[vk::DeviceSize],
    ) {
        let handles: Vec<HeliosHandle> = buffers.iter().map(|b| HeliosHandle(b.as_raw())).collect();
        self.writer
            .push_record_with(cmd_op::BIND_VERTEX_BUFFERS2, 0, |rb| {
                rb.write_pod(&[first_binding, 0u32]);
                rb.write_pod_slice(&handles);
                rb.write_pod_slice(offsets);
                rb.write_pod_slice(sizes);
                rb.write_pod_slice(strides);
            });
    }

    pub fn cmd_set_sample_mask(&mut self, samples: u32, masks: &[u32]) {
        self.writer
            .push_record_with(cmd_op::SET_SAMPLE_MASK, 0, |rb| {
                rb.write_pod(&[samples, 0u32]);
                rb.write_pod_slice(masks);
            });
    }

    pub fn cmd_bind_index_buffer2(
        &mut self,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        size: vk::DeviceSize,
        index_type: vk::IndexType,
    ) {
        let args = CmdBindIndexBufferArgs {
            buffer: HeliosHandle(buffer.as_raw()),
            offset,
            size,
            index_type: index_type.as_raw() as u32,
            _pad: 0,
        };
        self.writer.push_pod(cmd_op::BIND_INDEX_BUFFER2, 0, &args);
    }

    pub fn cmd_bind_index_buffer(
        &mut self,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        size: vk::DeviceSize,
        index_type: vk::IndexType,
    ) {
        let args = CmdBindIndexBufferArgs {
            buffer: HeliosHandle(buffer.as_raw()),
            offset,
            size,
            index_type: index_type.as_raw() as u32,
            _pad: 0,
        };
        self.writer.push_pod(cmd_op::BIND_INDEX_BUFFER, 0, &args);
    }

    // -----------------------------------------------------------------------
    // Draw & Dispatch (Direct + Indirect + IndirectCount)
    // -----------------------------------------------------------------------

    pub fn cmd_draw(
        &mut self,
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    ) {
        let args = CmdDrawArgs {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        };
        self.writer.push_pod(cmd_op::DRAW, 0, &args);
    }

    pub fn cmd_draw_indexed(
        &mut self,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    ) {
        let args = CmdDrawIndexedArgs {
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
            _pad: 0,
        };
        self.writer.push_pod(cmd_op::DRAW_INDEXED, 0, &args);
    }

    pub fn cmd_draw_indirect(
        &mut self,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        draw_count: u32,
        stride: u32,
    ) {
        let args = CmdDrawIndirectArgs {
            buffer: HeliosHandle(buffer.as_raw()),
            offset,
            draw_count,
            stride,
        };
        self.writer.push_pod(cmd_op::DRAW_INDIRECT, 0, &args);
    }

    pub fn cmd_draw_indexed_indirect(
        &mut self,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        draw_count: u32,
        stride: u32,
    ) {
        let args = CmdDrawIndexedIndirectArgs {
            buffer: HeliosHandle(buffer.as_raw()),
            offset,
            draw_count,
            stride,
        };
        self.writer
            .push_pod(cmd_op::DRAW_INDEXED_INDIRECT, 0, &args);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_draw_indirect_count(
        &mut self,
        indexed: bool,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        count_buffer: vk::Buffer,
        count_buffer_offset: vk::DeviceSize,
        max_draw_count: u32,
        stride: u32,
    ) {
        let args = CmdDrawIndirectCountArgs {
            buffer: HeliosHandle(buffer.as_raw()),
            offset,
            count_buffer: HeliosHandle(count_buffer.as_raw()),
            count_buffer_offset,
            max_draw_count,
            stride,
        };
        let op = if indexed {
            cmd_op::DRAW_INDEXED_INDIRECT_COUNT
        } else {
            cmd_op::DRAW_INDIRECT_COUNT
        };
        self.writer.push_pod(op, 0, &args);
    }

    pub fn cmd_dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.has_compute_dispatch = true;
        let args = CmdDispatchArgs {
            group_count_x: x,
            group_count_y: y,
            group_count_z: z,
            _pad: 0,
        };
        self.writer.push_pod(cmd_op::DISPATCH, 0, &args);
    }

    pub fn cmd_dispatch_base(
        &mut self,
        base_x: u32,
        base_y: u32,
        base_z: u32,
        count_x: u32,
        count_y: u32,
        count_z: u32,
    ) {
        self.has_compute_dispatch = true;
        let words = [base_x, base_y, base_z, count_x, count_y, count_z];
        self.writer
            .push_record_with(cmd_op::DISPATCH_BASE, 0, |rb| {
                rb.write_pod_slice(&words);
            });
    }

    pub fn cmd_dispatch_indirect(&mut self, buffer: vk::Buffer, offset: vk::DeviceSize) {
        self.has_compute_dispatch = true;
        let args = CmdDispatchIndirectArgs {
            buffer: HeliosHandle(buffer.as_raw()),
            offset,
        };
        self.writer.push_pod(cmd_op::DISPATCH_INDIRECT, 0, &args);
    }
}

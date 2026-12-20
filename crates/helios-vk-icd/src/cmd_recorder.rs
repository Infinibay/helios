//! Local guest-side `HCMD` Vulkan command buffer recorder (Class A Pure Local, 0 wire traffic
//! until `vkQueueSubmit` / `vkQueueSubmit2`, Spec 03 §1.2 & §5.3).

use ash::vk::{self, Handle};
use helios_proto::cmd_stream::{
    cmd_op, CmdBindDescriptorSetsHeader, CmdBindIndexBufferArgs, CmdBindPipelineArgs,
    CmdBufferBarrier2Pod, CmdBufferCopyRegion, CmdCopyBufferHeader, CmdDispatchArgs, CmdDrawArgs,
    CmdDrawIndexedArgs, CmdFillBufferArgs, CmdImageBarrier2Pod, CmdMemoryBarrier2Pod,
    CmdPushConstantsHeader, CmdRect2DPod, CmdStreamWriter, CmdViewportPod, CmdWriteTimestamp2Args,
    HCMD_FLAG_DYNAMIC_RENDERING, HCMD_FLAG_SECONDARY,
};
use helios_proto::handle::HeliosHandle;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CmdBufLifecycle {
    Initial,
    Recording,
    Executable,
}

/// Guest-side command buffer state embedded inside `IcdCommandBuffer`.
pub struct CmdRecorder {
    pub level: vk::CommandBufferLevel,
    pub state: CmdBufLifecycle,
    pub writer: CmdStreamWriter,
    pub finalized_bytes: Vec<u8>,
}

impl CmdRecorder {
    pub fn new(level: vk::CommandBufferLevel) -> Self {
        let flags = if level == vk::CommandBufferLevel::SECONDARY {
            HCMD_FLAG_SECONDARY
        } else {
            0
        };
        Self {
            level,
            state: CmdBufLifecycle::Initial,
            writer: CmdStreamWriter::new(flags),
            finalized_bytes: Vec::new(),
        }
    }

    pub fn begin(&mut self) {
        let flags = if self.level == vk::CommandBufferLevel::SECONDARY {
            HCMD_FLAG_SECONDARY
        } else {
            0
        };
        self.writer.reset(flags);
        self.finalized_bytes.clear();
        self.state = CmdBufLifecycle::Recording;
    }

    pub fn end(&mut self) -> vk::Result {
        if self.state != CmdBufLifecycle::Recording {
            return vk::Result::ERROR_INITIALIZATION_FAILED;
        }
        let finished = self.writer.finish();
        self.finalized_bytes.clear();
        self.finalized_bytes.extend_from_slice(finished);
        self.state = CmdBufLifecycle::Executable;
        vk::Result::SUCCESS
    }

    pub fn reset(&mut self) {
        let flags = if self.level == vk::CommandBufferLevel::SECONDARY {
            HCMD_FLAG_SECONDARY
        } else {
            0
        };
        self.writer.reset(flags);
        self.finalized_bytes.clear();
        self.state = CmdBufLifecycle::Initial;
    }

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

    pub fn cmd_dispatch(&mut self, x: u32, y: u32, z: u32) {
        let args = CmdDispatchArgs {
            group_count_x: x,
            group_count_y: y,
            group_count_z: z,
            _pad: 0,
        };
        self.writer.push_pod(cmd_op::DISPATCH, 0, &args);
    }

    pub fn cmd_copy_buffer(
        &mut self,
        src_buffer: vk::Buffer,
        dst_buffer: vk::Buffer,
        regions: &[vk::BufferCopy],
    ) {
        let hdr = CmdCopyBufferHeader {
            src_buffer: HeliosHandle(src_buffer.as_raw()),
            dst_buffer: HeliosHandle(dst_buffer.as_raw()),
        };
        let pods: Vec<CmdBufferCopyRegion> = regions
            .iter()
            .map(|r| CmdBufferCopyRegion {
                src_offset: r.src_offset,
                dst_offset: r.dst_offset,
                size: r.size,
            })
            .collect();
        self.writer
            .push_record_with(cmd_op::COPY_BUFFER2, 0, |rb| {
                rb.write_pod(&hdr);
                rb.write_pod_slice(&pods);
            });
    }

    pub fn cmd_fill_buffer(
        &mut self,
        dst_buffer: vk::Buffer,
        dst_offset: vk::DeviceSize,
        size: vk::DeviceSize,
        data: u32,
    ) {
        let args = CmdFillBufferArgs {
            dst_buffer: HeliosHandle(dst_buffer.as_raw()),
            dst_offset,
            size,
            data,
            _pad: 0,
        };
        self.writer.push_pod(cmd_op::FILL_BUFFER, 0, &args);
    }

    pub fn cmd_pipeline_barrier2(
        &mut self,
        mem_barriers: &[CmdMemoryBarrier2Pod],
        buf_barriers: &[CmdBufferBarrier2Pod],
        img_barriers: &[CmdImageBarrier2Pod],
    ) {
        self.writer
            .push_record_with(cmd_op::PIPELINE_BARRIER2, 0, |rb| {
                rb.write_pod_slice(mem_barriers);
                rb.write_pod_slice(buf_barriers);
                rb.write_pod_slice(img_barriers);
            });
    }

    pub fn cmd_set_viewports(&mut self, first: u32, viewports: &[vk::Viewport]) {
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
            .push_record_with(cmd_op::SET_VIEWPORT_WITH_COUNT, first as u16, |rb| {
                rb.write_pod_slice(&pods);
            });
    }

    pub fn cmd_set_scissors(&mut self, first: u32, scissors: &[vk::Rect2D]) {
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
            .push_record_with(cmd_op::SET_SCISSOR_WITH_COUNT, first as u16, |rb| {
                rb.write_pod_slice(&pods);
            });
    }

    pub fn cmd_begin_rendering(&mut self, render_area: vk::Rect2D, layer_count: u32, view_mask: u32) {
        self.writer.mark_flag(HCMD_FLAG_DYNAMIC_RENDERING);
        let rect = CmdRect2DPod {
            x: render_area.offset.x,
            y: render_area.offset.y,
            width: render_area.extent.width,
            height: render_area.extent.height,
        };
        self.writer
            .push_record_with(cmd_op::BEGIN_RENDERING, 0, |rb| {
                rb.write_pod(&rect);
                rb.write_pod(&[layer_count, view_mask]);
            });
    }

    pub fn cmd_end_rendering(&mut self) {
        self.writer.push_raw_record(cmd_op::END_RENDERING, 0, &[]);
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

#[cfg(test)]
mod tests {
    use super::*;
    use helios_proto::cmd_stream::{AlignedBuf, CmdStreamReader};
    use helios_proto::handle::HandleType;

    #[test]
    fn record_and_splice_hcmd_streams_zero_wire() {
        let mut sec = CmdRecorder::new(vk::CommandBufferLevel::SECONDARY);
        sec.begin();
        sec.cmd_draw(3, 1, 0, 0);
        assert_eq!(sec.end(), vk::Result::SUCCESS);

        let mut pri = CmdRecorder::new(vk::CommandBufferLevel::PRIMARY);
        pri.begin();
        let pipe = vk::Pipeline::from_raw(HeliosHandle::pack(HandleType::Pipeline, 0, 1, 7).raw());
        pri.cmd_bind_pipeline(vk::PipelineBindPoint::COMPUTE, pipe);
        pri.cmd_dispatch(4, 2, 1);
        assert_eq!(pri.cmd_execute_secondary(&sec.finalized_bytes), vk::Result::SUCCESS);
        assert_eq!(pri.end(), vk::Result::SUCCESS);

        let mut aligned = AlignedBuf::new();
        aligned.copy_from_slice(&pri.finalized_bytes);
        let mut reader = CmdStreamReader::new(aligned.as_bytes()).unwrap();
        assert_eq!(reader.header().cmd_count, 3);

        let (h1, mut r1) = reader.next_record().unwrap().unwrap();
        assert_eq!(h1.opcode, cmd_op::BIND_PIPELINE);
        let bp: CmdBindPipelineArgs = *r1.read_pod().unwrap();
        assert_eq!(bp.pipeline.raw(), pipe.as_raw());

        let (h2, mut r2) = reader.next_record().unwrap().unwrap();
        assert_eq!(h2.opcode, cmd_op::DISPATCH);
        let disp: CmdDispatchArgs = *r2.read_pod().unwrap();
        assert_eq!((disp.group_count_x, disp.group_count_y, disp.group_count_z), (4, 2, 1));

        let (h3, mut r3) = reader.next_record().unwrap().unwrap();
        assert_eq!(h3.opcode, cmd_op::DRAW);
        let draw: CmdDrawArgs = *r3.read_pod().unwrap();
        assert_eq!(draw.vertex_count, 3);
        assert!(reader.next_record().unwrap().is_none());
    }
}

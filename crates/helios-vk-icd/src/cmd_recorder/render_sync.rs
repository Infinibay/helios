//! Barrier, event, render pass, and dynamic rendering command recording.

use super::*;

impl CmdRecorder {
    // -----------------------------------------------------------------------
    // Synchronization, Render Passes & Dynamic Rendering
    // -----------------------------------------------------------------------

    pub fn cmd_pipeline_barrier2(
        &mut self,
        dependency_flags: u16,
        mem_barriers: &[CmdMemoryBarrier2Pod],
        buf_barriers: &[CmdBufferBarrier2Pod],
        img_barriers: &[CmdImageBarrier2Pod],
    ) {
        self.writer
            .push_record_with(cmd_op::PIPELINE_BARRIER2, dependency_flags, |rb| {
                rb.write_pod_slice(mem_barriers);
                rb.write_pod_slice(buf_barriers);
                rb.write_pod_slice(img_barriers);
            });
    }

    pub fn cmd_set_event2(
        &mut self,
        event: vk::Event,
        _dependency_flags: u32,
        mem_barriers: &[CmdMemoryBarrier2Pod],
        buf_barriers: &[CmdBufferBarrier2Pod],
        img_barriers: &[CmdImageBarrier2Pod],
    ) {
        let hdr = CmdSetEvent2Header {
            event: HeliosHandle(event.as_raw()),
        };
        self.writer.push_record_with(cmd_op::SET_EVENT2, 0, |rb| {
            rb.write_pod(&hdr);
            rb.write_pod_slice(mem_barriers);
            rb.write_pod_slice(buf_barriers);
            rb.write_pod_slice(img_barriers);
        });
    }

    pub fn cmd_reset_event2(&mut self, event: vk::Event, stage_mask: u64) {
        let args = CmdResetEvent2Args {
            event: HeliosHandle(event.as_raw()),
            stage_mask,
        };
        self.writer.push_pod(cmd_op::RESET_EVENT2, 0, &args);
    }

    pub fn cmd_wait_events2(
        &mut self,
        events: &[vk::Event],
        _dependency_flags: u32,
        mem_barriers: &[CmdMemoryBarrier2Pod],
        buf_barriers: &[CmdBufferBarrier2Pod],
        img_barriers: &[CmdImageBarrier2Pod],
    ) {
        let hdr = CmdWaitEvents2Header {
            dep_count: 1,
            _pad: 0,
        };
        let handles: Vec<HeliosHandle> = events.iter().map(|e| HeliosHandle(e.as_raw())).collect();
        self.writer.push_record_with(cmd_op::WAIT_EVENTS2, 0, |rb| {
            rb.write_pod(&hdr);
            rb.write_pod_slice(&handles);
            rb.write_pod_slice(mem_barriers);
            rb.write_pod_slice(buf_barriers);
            rb.write_pod_slice(img_barriers);
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cmd_begin_rendering(
        &mut self,
        flags: u32,
        render_area: vk::Rect2D,
        layer_count: u32,
        view_mask: u32,
        color_attachments: &[CmdRenderingAttachmentPod],
        depth_attachment: Option<CmdRenderingAttachmentPod>,
        stencil_attachment: Option<CmdRenderingAttachmentPod>,
        fsr_attachment: Option<CmdRenderingFsrPod>,
    ) {
        self.writer.mark_flag(HCMD_FLAG_DYNAMIC_RENDERING);
        let hdr = CmdBeginRenderingHeader {
            flags,
            layer_count,
            view_mask,
            has_depth: u8::from(depth_attachment.is_some()),
            has_stencil: u8::from(stencil_attachment.is_some()),
            has_fsr: u8::from(fsr_attachment.is_some()),
            _pad: 0,
            render_area: CmdRect2DPod {
                x: render_area.offset.x,
                y: render_area.offset.y,
                width: render_area.extent.width,
                height: render_area.extent.height,
            },
        };
        self.writer
            .push_record_with(cmd_op::BEGIN_RENDERING, 0, |rb| {
                rb.write_pod(&hdr);
                rb.write_pod_slice(color_attachments);
                if let Some(ref d) = depth_attachment {
                    rb.write_pod(d);
                }
                if let Some(ref s) = stencil_attachment {
                    rb.write_pod(s);
                }
                if let Some(ref fsr) = fsr_attachment {
                    rb.write_pod(fsr);
                }
            });
    }

    pub fn cmd_end_rendering(&mut self) {
        self.writer.push_raw_record(cmd_op::END_RENDERING, 0, &[]);
    }

    pub fn cmd_begin_render_pass2(
        &mut self,
        render_pass: vk::RenderPass,
        framebuffer: vk::Framebuffer,
        render_area: vk::Rect2D,
        contents: vk::SubpassContents,
        clear_values: &[CmdClearValuePod],
    ) {
        let hdr = CmdBeginRenderPassHeader {
            render_pass: HeliosHandle(render_pass.as_raw()),
            framebuffer: HeliosHandle(framebuffer.as_raw()),
            render_area: CmdRect2DPod {
                x: render_area.offset.x,
                y: render_area.offset.y,
                width: render_area.extent.width,
                height: render_area.extent.height,
            },
            contents: contents.as_raw(),
            _pad: 0,
        };
        self.writer
            .push_record_with(cmd_op::BEGIN_RENDER_PASS2, 0, |rb| {
                rb.write_pod(&hdr);
                rb.write_pod_slice(clear_values);
            });
    }

    pub fn cmd_next_subpass2(&mut self, contents: vk::SubpassContents) {
        let args = CmdNextSubpassArgs {
            contents: contents.as_raw(),
            _pad: 0,
        };
        self.writer.push_pod(cmd_op::NEXT_SUBPASS2, 0, &args);
    }

    pub fn cmd_end_render_pass2(&mut self) {
        self.writer
            .push_raw_record(cmd_op::END_RENDER_PASS2, 0, &[]);
    }
}
